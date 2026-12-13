"""Local Phase 2 Analysis for TCLG v2.0 (Phase Map + Syntrophy + Red Queen 200k vs 400k JSD).

Reads:
  - runs/phase2_v2/phase2_v2_grid.json
  - runs/phase2_v2/phase2_v2_telemetry.jsonl
  - runs/phase2_v2/phase2_v2_step200k.npz
  - runs/phase2_v2/phase2_v2_final.npz
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np

from src.tclg2_cpu import MON_MIN, PERM8, POPCOUNT4


def extract_fold_and_pair_dists(matter: np.ndarray, bonds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (key_hist[256], pair_hist[36]) for a single (H, W) world snapshot."""
    h, w = matter.shape
    key_hist = np.zeros(256, dtype=np.int64)
    pair_hist = np.zeros(36, dtype=np.int64)

    # Unordered pair index map for 0 <= r1 <= r2 <= 7
    pair_idx = np.zeros((8, 8), dtype=np.int32)
    idx = 0
    for a in range(8):
        for b in range(a, 8):
            pair_idx[a, b] = idx
            pair_idx[b, a] = idx
            idx += 1

    # Vectorized over all 4 directions d_cp = 0(N), 1(E), 2(S), 3(W)
    shifts = [(-1, 0), (0, 1), (1, 0), (0, -1)]
    is_mon = matter >= MON_MIN
    rc_all = np.where(is_mon, matter - np.uint8(MON_MIN), np.uint8(0))

    for d_cp, (dy, dx) in enumerate(shifts):
        bit = np.uint8(1 << d_cp)
        has_b = is_mon & ((bonds & bit) != 0)
        if not np.any(has_b):
            continue
        m_nbr = np.roll(np.roll(matter, -dy, axis=0), -dx, axis=1)
        rp_nbr = np.where(m_nbr >= MON_MIN, m_nbr - np.uint8(MON_MIN), np.uint8(0))

        rc = rc_all[has_b]
        rp = rp_nbr[has_b]
        bc = bonds[has_b]
        other = bc & np.uint8(~bit) & np.uint8(0x0F)
        pc = POPCOUNT4[other]
        opp_bit = np.uint8(1 << ((d_cp + 2) & 3))
        geo = np.where(pc == 0, np.uint8(0), np.where(pc >= 2, np.uint8(3), np.where(other == opp_bit, np.uint8(1), np.uint8(2))))
        raw = (rc.astype(np.int32) << 5) | (rp.astype(np.int32) << 2) | geo.astype(np.int32)
        ks = PERM8[raw]
        key_hist += np.bincount(ks, minlength=256)

        # Count each undirected bond once (E and S directions)
        if d_cp in (1, 2):
            p_ids = pair_idx[rc, rp]
            pair_hist += np.bincount(p_ids, minlength=36)

    return key_hist, pair_hist


def jsd_bits(c1: np.ndarray, c2: np.ndarray) -> float:
    """Jensen-Shannon divergence in bits (log2, range [0, 1]). Returns NaN if either is empty."""
    s1 = int(np.sum(c1))
    s2 = int(np.sum(c2))
    if s1 == 0 or s2 == 0:
        return float("nan")
    p = c1.astype(np.float64) / s1
    q = c2.astype(np.float64) / s2
    m = 0.5 * (p + q)
    mask_p = p > 0
    mask_q = q > 0
    kl_pm = float(np.sum(p[mask_p] * np.log2(p[mask_p] / m[mask_p])))
    kl_qm = float(np.sum(q[mask_q] * np.log2(q[mask_q] / m[mask_q])))
    return 0.5 * (kl_pm + kl_qm)


def classify_world(w_late: list[dict]) -> str:
    """Classify regime from late window (300k..400k)."""
    mean_bnd = float(np.mean([r["bond_count"] for r in w_late]))
    mean_poly = float(np.mean([r["flux_poly"] for r in w_late]))
    mean_eff_ch = float(np.mean([r["eff_cat_channels"] for r in w_late]))
    mean_sec = float(np.mean([r["secondary_cat_frac"] for r in w_late]))
    mean_pred = float(np.mean([r["flux_lyse"] + r["flux_bond_break"] for r in w_late]))
    mean_eff_k = float(np.mean([r["eff_fold_keys"] for r in w_late]))

    if mean_bnd < 10.0:
        return "DEAD"
    if mean_poly < 20.0:
        return "CRYSTAL"
    if (mean_eff_ch >= 2.5 or mean_sec >= 0.10) and mean_pred > 0.0 and mean_eff_k >= 12.0:
        return "ECOSYSTEM"
    return "SINGLE_NICHE"


def main() -> None:
    run_dir = Path("runs/phase2_v2")
    grid = json.loads((run_dir / "phase2_v2_grid.json").read_text())

    by_world: dict[int, list[dict]] = {i: [] for i in range(64)}
    with (run_dir / "phase2_v2_telemetry.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            by_world[r["world_id"]].append(r)

    d200 = np.load(run_dir / "phase2_v2_step200k.npz")
    d400 = np.load(run_dir / "phase2_v2_final.npz")
    m200, b200 = d200["matter"], d200["bonds"]
    m400, b400 = d400["matter"], d400["bonds"]

    print("=== p_copy_err(T) Table ===")
    for t in [0.0003, 0.0006, 0.0012, 0.0024]:
        p_err = min(0.25, 0.5 * t)
        print(f"  T={t:.4f} -> p_copy_err={p_err:.6f} ({p_err*100:.4f}%), mean monomer lifetime={1.0/t:.0f} steps")

    summaries = []
    regime_counts: dict[str, int] = {"DEAD": 0, "CRYSTAL": 0, "SINGLE_NICHE": 0, "ECOSYSTEM": 0}

    for b in range(64):
        rows = by_world[b]
        late = [r for r in rows if r["step"] >= 300_000]
        last = rows[-1]
        reg = classify_world(late)
        regime_counts[reg] += 1

        k200, p200 = extract_fold_and_pair_dists(m200[b], b200[b])
        k400, p400 = extract_fold_and_pair_dists(m400[b], b400[b])
        jsd_k = jsd_bits(k200, k400)
        jsd_p = jsd_bits(p200, p400)

        mean_poly = float(np.mean([r["flux_poly"] for r in late]))
        mean_lt = float(np.mean([r["flux_lig_tmpl"] for r in late]))
        mean_lg = float(np.mean([r["flux_lig_gen"] for r in late]))
        bndt = 100.0 * mean_lt / max(1.0, mean_lt + mean_lg)
        mean_cat = float(np.mean([r["flux_cat_total"] for r in late]))
        mean_sdec = float(np.mean([r["flux_sub_decay"] for r in late]))
        mean_lyse = float(np.mean([r["flux_lyse"] for r in late]))
        mean_brk = float(np.mean([r["flux_bond_break"] for r in late]))

        entry = {
            **grid[b],
            "regime": reg,
            "mon": float(np.mean([r["monomer_count"] for r in late])),
            "bnd": float(np.mean([r["bond_count"] for r in late])),
            "bmon_f": float(np.mean([r["bonded_monomer_fraction"] for r in late])),
            "cl4": float(np.mean([r["cl4_count"] for r in late])),
            "cl8": float(np.mean([r["cl8_count"] for r in late])),
            "cl12": float(np.mean([r["cl12_count"] for r in late])),
            "mean_cl": float(np.mean([r["mean_cl_size"] for r in late])),
            "p90_cl": float(np.mean([r["p90_cl_size"] for r in late])),
            "fCat": mean_cat,
            "fSubDec": mean_sdec,
            "fPoly": mean_poly,
            "fLigT": mean_lt,
            "fLigG": mean_lg,
            "bndT_pct": bndt,
            "fBrk": mean_brk,
            "fLyse": mean_lyse,
            "actCatCh": float(np.mean([r["active_cat_channels"] for r in late])),
            "effCatCh": float(np.mean([r["eff_cat_channels"] for r in late])),
            "primCat": float(np.mean([r["primary_cat_frac"] for r in late])),
            "secCat": float(np.mean([r["secondary_cat_frac"] for r in late])),
            "effR": float(np.mean([r["eff_residues"] for r in late])),
            "hydro": float(np.mean([r["hydro_frac"] for r in late])),
            "uniqK": float(np.mean([r["unique_fold_keys"] for r in late])),
            "effK": float(np.mean([r["eff_fold_keys"] for r in late])),
            "jsd_K": None if math.isnan(jsd_k) else round(jsd_k, 4),
            "jsd_pair": None if math.isnan(jsd_p) else round(jsd_p, 4),
            "top3": last["top3_channels"],
            "sub_dist": last["sub_dist"],
            "role_cov": last["role_coverage"],
            "zonal": last.get("zonal"),
        }
        summaries.append(entry)

    print("\n=== Regime Counts (64 Worlds, late window 300k..400k) ===")
    for k, v in regime_counts.items():
        print(f"  {k:14s}: {v:2d}/64")

    # ASCII Phase Map grouped by (light_width_frac, p_lig_gen_mult)
    short = {"DEAD": "DEAD", "CRYSTAL": "CRYS", "SINGLE_NICHE": "SING", "ECOSYSTEM": "ECO*"}
    print("\n=== Phase Map (rows=T, cols=photo_inflow, cell=rep0/rep1 [bnd]) ===")
    for lwf in [0.35, 1.00]:
        for lgm in [0.15, 0.60]:
            print(f"\n--- light_width_frac={lwf:.2f}, p_lig_gen_mult={lgm:.2f} ---")
            print(f"{'T':>8s} | {'photo=0.04 (rep0 / rep1)':^34s} | {'photo=0.20 (rep0 / rep1)':^34s}")
            print("-" * 82)
            for temp in [0.0003, 0.0006, 0.0012, 0.0024]:
                cells = []
                for photo in [0.04, 0.20]:
                    pair = [
                        s for s in summaries
                        if abs(s["temperature"] - temp) < 1e-9
                        and abs(s["photo_inflow"] - photo) < 1e-9
                        and abs(s["light_width_frac"] - lwf) < 1e-9
                        and abs(s["p_lig_gen_mult"] - lgm) < 1e-9
                    ]
                    pair.sort(key=lambda x: x["seed_rep"])
                    txt = " / ".join(f"W#{p['world_id']:02d}:{short[p['regime']]}({int(p['bnd'])})" for p in pair)
                    cells.append(f"{txt:^34s}")
                print(f"{temp:8.4f} | {cells[0]} | {cells[1]}")

    # Rank Top-8 candidate worlds
    alive = [s for s in summaries if s["regime"] != "DEAD"]
    alive.sort(
        key=lambda s: (
            1 if s["regime"] == "ECOSYSTEM" else 0,
            s["fPoly"] * math.log1p(s["effK"]) * (1.0 + s["secCat"] * 5.0 + (1.0 if s["fLyse"] > 0 else 0.0)),
        ),
        reverse=True,
    )

    print(f"\n=== Top-8 Surviving Worlds (out of {len(alive)}/64 non-DEAD) ===")
    hdr = (
        f"{'W#':>3s} {'Reg':>4s} {'T':>6s} {'ph':>4s} {'lw':>4s} {'lgm':>4s} | "
        f"{'mon':>5s} {'bnd':>5s} {'cl4':>4s} {'cl12':>4s} | "
        f"{'fPoly':>6s} {'bndT%':>5s} {'effCh':>5s} {'sec%':>5s} {'fLyse':>5s} {'fBrk':>4s} | "
        f"{'effK':>5s} {'effR':>4s} {'hyd%':>4s} | {'JSD_K':>5s} {'JSD_p':>5s}"
    )
    print(hdr)
    print("-" * len(hdr))
    for s in alive[:8]:
        jk = f"{s['jsd_K']:.3f}" if s["jsd_K"] is not None else "  nan"
        jp = f"{s['jsd_pair']:.3f}" if s["jsd_pair"] is not None else "  nan"
        print(
            f"W{s['world_id']:02d} {short[s['regime']]:>4s} {s['temperature']:6.4f} {s['photo_inflow']:4.2f} "
            f"{s['light_width_frac']:4.2f} {s['p_lig_gen_mult']:4.2f} | "
            f"{s['mon']:5.0f} {s['bnd']:5.0f} {s['cl4']:4.0f} {s['cl12']:4.0f} | "
            f"{s['fPoly']:6.0f} {s['bndT_pct']:5.1f} {s['effCatCh']:5.2f} {s['secCat']*100:5.1f} "
            f"{s['fLyse']:5.0f} {s['fBrk']:4.0f} | "
            f"{s['effK']:5.1f} {s['effR']:4.2f} {s['hydro']*100:4.1f} | {jk:>5s} {jp:>5s}"
        )
        print(f"    top3={s['top3']} | roles={s['role_cov']}")
        if s["zonal"] is not None:
            z = s["zonal"]
            print(
                f"    zonal: LIGHT(cl4={z['light_cl4']}, meanS={z['light_mean_S']}, hyd={z['light_hydro']*100:.1f}%, lead={z['light_lead_cat']}) "
                f"| DARK(cl4={z['dark_cl4']}, meanS={z['dark_mean_S']}, hyd={z['dark_hydro']*100:.1f}%, lead={z['dark_lead_cat']})"
            )

    (run_dir / "phase2_v2_analysis.json").write_text(json.dumps({"regime_counts": regime_counts, "worlds": summaries}, indent=2))
    print(f"\nSaved full analysis to {run_dir / 'phase2_v2_analysis.json'}")


if __name__ == "__main__":
    main()
