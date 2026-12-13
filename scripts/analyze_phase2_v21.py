"""Local Phase 2 Analysis for TCLG v2.1 (Phase Map + d=2->1->0 Darwinian Ascent + Syntrophy + Red Queen JSD).

Reads:
  - runs/phase2_v21/phase2_v21_grid.json
  - runs/phase2_v21/phase2_v21_telemetry.jsonl
  - runs/phase2_v21/phase2_v21_step200k.npz
  - runs/phase2_v21/phase2_v21_final.npz
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np

from scripts.analyze_phase2_v2 import classify_world, extract_fold_and_pair_dists, jsd_bits


def _d_fracs(rows: list[dict], key: str) -> tuple[float, float, float, int]:
    d0 = sum(r[key][0] for r in rows)
    d1 = sum(r[key][1] for r in rows)
    d2 = sum(r[key][2] for r in rows)
    tot = d0 + d1 + d2
    if tot == 0:
        return 0.0, 0.0, 0.0, 0
    return 100.0 * d0 / tot, 100.0 * d1 / tot, 100.0 * d2 / tot, tot


def main() -> None:
    run_dir = Path("runs/phase2_v21")
    grid = json.loads((run_dir / "phase2_v21_grid.json").read_text())

    by_world: dict[int, list[dict]] = {i: [] for i in range(64)}
    with (run_dir / "phase2_v21_telemetry.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            by_world[r["world_id"]].append(r)

    d200 = np.load(run_dir / "phase2_v21_step200k.npz")
    d400 = np.load(run_dir / "phase2_v21_final.npz")
    m200, b200 = d200["matter"], d200["bonds"]
    m400, b400 = d400["matter"], d400["bonds"]

    summaries = []
    regime_counts = {"DEAD": 0, "CRYSTAL": 0, "SINGLE_NICHE": 0, "ECOSYSTEM": 0}

    for b in range(64):
        rows = by_world[b]
        early = [r for r in rows if r["step"] <= 50_000]
        mid = [r for r in rows if 150_000 <= r["step"] <= 200_000]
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

        pe = _d_fracs(early, "poly_d")
        pm = _d_fracs(mid, "poly_d")
        pl = _d_fracs(late, "poly_d")
        lte = _d_fracs(early, "ligT_d")
        ltl = _d_fracs(late, "ligT_d")
        lge = _d_fracs(early, "ligG_d")
        lgl = _d_fracs(late, "ligG_d")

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
            "fCat": float(np.mean([r["flux_cat_total"] for r in late])),
            "fSubDec": float(np.mean([r["flux_sub_decay"] for r in late])),
            "fPoly": mean_poly,
            "fLigT": mean_lt,
            "fLigG": mean_lg,
            "bndT_pct": bndt,
            "fBrk": float(np.mean([r["flux_bond_break"] for r in late])),
            "fLyse": float(np.mean([r["flux_lyse"] for r in late])),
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
            "poly_d_early": [round(x, 1) for x in pe[:3]],
            "poly_d_mid": [round(x, 1) for x in pm[:3]],
            "poly_d_late": [round(x, 1) for x in pl[:3]],
            "ligT_d_late": [round(x, 1) for x in ltl[:3]],
            "ligG_d_late": [round(x, 1) for x in lgl[:3]],
            "top3": last["top3_channels"],
            "sub_dist": last["sub_dist"],
            "role_cov": last["role_coverage"],
            "zonal": last.get("zonal"),
        }
        summaries.append(entry)

    print("=== Regime Counts (64 Worlds, late window 300k..400k) ===")
    for k, v in regime_counts.items():
        print(f"  {k:14s}: {v:2d}/64")

    print("\n=== Survival Breakdown (non-DEAD at 300k..400k) ===")
    for axis, vals in [
        ("temperature", [0.0003, 0.0006, 0.0012, 0.0024]),
        ("light_width_frac", [0.35, 1.00]),
        ("photo_inflow", [0.04, 0.20]),
        ("p_copy_err", [0.005, 0.015]),
    ]:
        parts = []
        for v in vals:
            sub = [s for s in summaries if abs(s[axis] - v) < 1e-9]
            al = sum(1 for s in sub if s["regime"] != "DEAD")
            ec = sum(1 for s in sub if s["regime"] == "ECOSYSTEM")
            parts.append(f"{v}={al}/{len(sub)} (ECO={ec})")
        print(f"  {axis:18s}: " + " | ".join(parts))

    short = {"DEAD": "DEAD", "CRYSTAL": "CRYS", "SINGLE_NICHE": "SING", "ECOSYSTEM": "ECO*"}
    print("\n=== Phase Map (rows=T, cols=photo_inflow, grouped by light_width_frac & p_copy_err) ===")
    for lwf in [0.35, 1.00]:
        for pce in [0.005, 0.015]:
            print(f"\n--- light_width_frac={lwf:.2f}, p_copy_err={pce:.3f} ---")
            print(f"{'T':>8s} | {'photo=0.04 (rep0 / rep1)':^36s} | {'photo=0.20 (rep0 / rep1)':^36s}")
            print("-" * 86)
            for temp in [0.0003, 0.0006, 0.0012, 0.0024]:
                cells = []
                for photo in [0.04, 0.20]:
                    pair = [
                        s for s in summaries
                        if abs(s["temperature"] - temp) < 1e-9
                        and abs(s["photo_inflow"] - photo) < 1e-9
                        and abs(s["light_width_frac"] - lwf) < 1e-9
                        and abs(s["p_copy_err"] - pce) < 1e-9
                    ]
                    pair.sort(key=lambda x: x["seed_rep"])
                    txt = " / ".join(f"W#{p['world_id']:02d}:{short[p['regime']]}({int(p['bnd'])})" for p in pair)
                    cells.append(f"{txt:^36s}")
                print(f"{temp:8.4f} | {cells[0]} | {cells[1]}")

    alive = [s for s in summaries if s["regime"] != "DEAD"]
    if alive:
        # Aggregate Darwinian Ascent across surviving worlds
        e_rows = [r for s in alive for r in by_world[s["world_id"]] if r["step"] <= 50_000]
        m_rows = [r for s in alive for r in by_world[s["world_id"]] if 150_000 <= r["step"] <= 200_000]
        l_rows = [r for s in alive for r in by_world[s["world_id"]] if r["step"] >= 300_000]
        print(f"\n=== Darwinian Precision Ascent Across {len(alive)} Surviving Worlds (d=0% / d=1% / d=2%) ===")
        for label, key in [("POLY", "poly_d"), ("LIG_TMPL", "ligT_d"), ("LIG_GEN", "ligG_d")]:
            fe = _d_fracs(e_rows, key); fm = _d_fracs(m_rows, key); fl = _d_fracs(l_rows, key)
            print(
                f"  {label:8s}: early(<=50k)={fe[0]:4.1f}/{fe[1]:4.1f}/{fe[2]:4.1f}% (n={fe[3]}) -> "
                f"mid(150-200k)={fm[0]:4.1f}/{fm[1]:4.1f}/{fm[2]:4.1f}% (n={fm[3]}) -> "
                f"late(300-400k)={fl[0]:4.1f}/{fl[1]:4.1f}/{fl[2]:4.1f}% (n={fl[3]})"
            )

    alive.sort(
        key=lambda s: (
            1 if s["regime"] == "ECOSYSTEM" else 0,
            s["fPoly"] * math.log1p(s["effK"]) * (1.0 + s["secCat"] * 5.0 + (1.0 if s["fLyse"] > 0 else 0.0)),
        ),
        reverse=True,
    )

    print(f"\n=== Top-8 Surviving Worlds (out of {len(alive)}/64 non-DEAD) ===")
    hdr = (
        f"{'W#':>3s} {'Reg':>4s} {'T':>6s} {'lw':>4s} {'ph':>4s} {'err':>5s} | "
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
            f"W{s['world_id']:02d} {short[s['regime']]:>4s} {s['temperature']:6.4f} {s['light_width_frac']:4.2f} "
            f"{s['photo_inflow']:4.2f} {s['p_copy_err']:5.3f} | "
            f"{s['mon']:5.0f} {s['bnd']:5.0f} {s['cl4']:4.0f} {s['cl12']:4.0f} | "
            f"{s['fPoly']:6.0f} {s['bndT_pct']:5.1f} {s['effCatCh']:5.2f} {s['secCat']*100:5.1f} "
            f"{s['fLyse']:5.0f} {s['fBrk']:4.0f} | "
            f"{s['effK']:5.1f} {s['effR']:4.2f} {s['hydro']*100:4.1f} | {jk:>5s} {jp:>5s}"
        )
        print(
            f"    poly_d(E->L)={s['poly_d_early']}->{s['poly_d_late']} | ligT_d(L)={s['ligT_d_late']} | top3={s['top3']}"
        )
        if s["zonal"] is not None:
            z = s["zonal"]
            print(
                f"    zonal: LIGHT(cl4={z['light_cl4']}, meanS={z['light_mean_S']}, hyd={z['light_hydro']*100:.1f}%, lead={z['light_lead_cat']}) "
                f"| DARK(cl4={z['dark_cl4']}, meanS={z['dark_mean_S']}, hyd={z['dark_hydro']*100:.1f}%, lead={z['dark_lead_cat']})"
            )

    (run_dir / "phase2_v21_analysis.json").write_text(json.dumps({"regime_counts": regime_counts, "worlds": summaries}, indent=2))
    print(f"\nSaved full analysis to {run_dir / 'phase2_v21_analysis.json'}")


if __name__ == "__main__":
    main()
