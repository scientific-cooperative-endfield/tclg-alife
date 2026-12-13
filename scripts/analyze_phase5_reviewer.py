"""Local Analysis for Phase 5 — The "Angry Reviewer" Battery (Blocks 1, 2, 3, 4).

Reads:
  - runs/phase5_reviewer/block1_multiperm8.json
  - runs/phase5_reviewer/block2_ko_telemetry.jsonl + block2_ko_slices.npz
  - runs/phase5_reviewer/block3_fossil_tournament.json
  - runs/phase3_v21/phase3_v21_slices.npz (for Block 4 Anti-Bloat Functional Bedau & compressibility)

Generates:
  - runs/phase5_reviewer/phase5_reviewer_report.png
"""

from __future__ import annotations

from collections import Counter, deque
import json
import math
from pathlib import Path
import zlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.tclg2_cpu import (
    CAT_CHANNELS,
    LOCK_BOND,
    LOCK_CAT,
    LOCK_LIG,
    LOCK_LYSE,
    LOCK_POLY,
    MON_MIN,
    PERM8,
    POPCOUNT4,
    POPCOUNT8,
)
from scripts.analyze_phase3_v21 import bedau_packard_vs_shadow

# Precompute functional role bitmask / label per 256 fold keys (ignoring inert tails & geometry noise)
# Roles: CAT[0..14] (d<=1), POLY (d<=1), LIG (d<=1), LYSE[0..7] (d==0), BOND[0..35] (d==0)
_CAT_LOCKS = np.array([int(LOCK_CAT[hi, lo]) for hi, lo in CAT_CHANNELS], dtype=np.uint8)
_KEY_ROLES: list[tuple[int, ...]] = []
for _k in range(256):
    _rs = []
    if int(POPCOUNT8[_k ^ int(LOCK_POLY)]) <= 1:
        _rs.append(100)  # POLY
    if int(POPCOUNT8[_k ^ int(LOCK_LIG)]) <= 1:
        _rs.append(101)  # LIG
    _bd = 2; _bc = -1
    for _ch in range(15):
        _d = int(POPCOUNT8[_k ^ int(_CAT_LOCKS[_ch])])
        if _d < _bd:
            _bd = _d; _bc = _ch
    if _bc >= 0:
        _rs.append(200 + _bc)  # CAT[ch]
    for _r in range(8):
        if _k == int(LOCK_LYSE[_r]):
            _rs.append(300 + _r)  # LYSE[r]
            break
    _pidx = 0
    for _a in range(8):
        for _b in range(_a, 8):
            if _k == int(LOCK_BOND[_a, _b]):
                _rs.append(400 + _pidx)  # BOND[pidx]
            _pidx += 1
    _KEY_ROLES.append(tuple(_rs))


def extract_functional_phenotypes(matter: np.ndarray, bonds: np.ndarray, min_sz: int = 3) -> set[int]:
    """Hash each covalent cluster (size >= min_sz) strictly by its canonical multiset of active
    catalytic roles (ignoring inert tails and 2D geometry). Inert clusters (no active roles) are skipped."""
    H, W = matter.shape
    vis = np.zeros((H, W), dtype=bool)
    dy_a, dx_a = (-1, 0, 1, 0), (0, 1, 0, -1)
    phenos: set[int] = set()
    ys, xs = np.nonzero(bonds)

    for idx in range(len(ys)):
        y = int(ys[idx]); x = int(xs[idx])
        if vis[y, x]:
            continue
        q = deque([(y, x)])
        vis[y, x] = True
        cells = []
        while q:
            cy, cx = q.popleft()
            cb = int(bonds[cy, cx])
            cells.append((cy, cx, int(matter[cy, cx]), cb))
            for d in range(4):
                if cb & (1 << d):
                    ny, nx = (cy + dy_a[d]) % H, (cx + dx_a[d]) % W
                    if not vis[ny, nx]:
                        vis[ny, nx] = True
                        q.append((ny, nx))
        if len(cells) < min_sz:
            continue

        roles = []
        for cy, cx, mv, cb in cells:
            if mv < MON_MIN:
                continue
            rc = mv - MON_MIN
            for d_cp in range(4):
                bit = 1 << d_cp
                if cb & bit:
                    ny, nx = (cy + dy_a[d_cp]) % H, (cx + dx_a[d_cp]) % W
                    mp = int(matter[ny, nx])
                    rp = (mp - MON_MIN) if mp >= MON_MIN else 0
                    other = cb & (~bit) & 0x0F
                    pc = int(POPCOUNT4[other])
                    if pc == 0:
                        geo = 0
                    elif pc >= 2:
                        geo = 3
                    else:
                        opp = 1 << ((d_cp + 2) & 3)
                        geo = 1 if other == opp else 2
                    kv = int(PERM8[(rc << 5) | (rp << 2) | geo])
                    kr = _KEY_ROLES[kv]
                    if kr:
                        roles.extend(kr)
        if roles:
            roles.sort()
            phenos.add(hash(tuple(roles)))
    return phenos


def normalized_compressibility(matter: np.ndarray, bonds: np.ndarray) -> float:
    """Return zlib compressed bytes per active monomer (controls for noise bloat)."""
    n_mon = int(np.sum(matter >= MON_MIN))
    if n_mon == 0:
        return 0.0
    # Mask out substrates/vacuum noise so we measure structural complexity of monomers+bonds
    m_only = np.where(matter >= MON_MIN, matter, np.uint8(0))
    raw = m_only.tobytes() + bonds.tobytes()
    comp = zlib.compress(raw, level=6)
    return len(comp) / n_mon


def main() -> None:
    r_dir = Path("runs/phase5_reviewer")

    # ------------------------------------------------------------------
    # BLOCK 1: Multi-PERM8 Invariance (5 blind chemistry seeds)
    # ------------------------------------------------------------------
    print("=== BLOCK 1: MULTI-PERM8 INVARIANCE (5 blind chem_seeds x 12 worlds = 60 worlds, 400k steps) ===")
    b1 = json.loads((r_dir / "block1_multiperm8.json").read_text())
    n_abio = 0; n_spec = 0; n_syn = 0
    for c in b1:
        abio = c["alive_count"] >= 4
        spec = c["hydro_spread"] > 0.30
        syn = c["max_syn_eff_cat"] >= 3.0
        n_abio += int(abio); n_spec += int(spec); n_syn += int(syn)
        # Check d2->d1/d0 ascent across alive worlds
        ep = np.sum([w["poly_d_early"] for w in c["worlds"] if w["alive"]], axis=0) if c["alive_count"] > 0 else np.zeros(3)
        lp = np.sum([w["poly_d_late"] for w in c["worlds"] if w["alive"]], axis=0) if c["alive_count"] > 0 else np.zeros(3)
        ep_d01 = 100.0 * (ep[0] + ep[1]) / max(1, np.sum(ep))
        lp_d01 = 100.0 * (lp[0] + lp[1]) / max(1, np.sum(lp))
        lp_d0 = 100.0 * lp[0] / max(1, np.sum(lp))
        print(
            f"  chem={c['chem_seed']} ({c['poly_d0_loc']:16s} | {c['lig_d0_loc']:16s}): "
            f"alive={c['alive_count']:2d}/12 (SYN={c['syn_alive']}/6, FULL={c['full_alive']}/6) | "
            f"H_spread={c['hydro_spread']*100:4.1f}% ({'SPEC' if spec else 'mono'}) | "
            f"max_effCat={c['max_syn_eff_cat']:4.2f} | poly(d0+d1): {ep_d01:4.1f}%->{lp_d01:4.1f}% (d0={lp_d0:4.1f}%)"
        )
    print(f"  VERDICT: Abiogenesis={n_abio}/5 | H/P Speciation (>30% spread)={n_spec}/5 | Syntrophy (effCat>=3)={n_syn}/5")

    # ------------------------------------------------------------------
    # BLOCK 2: Causal Knockout Ablations (W#22 & W#14)
    # ------------------------------------------------------------------
    print("\n=== BLOCK 2: CAUSAL KNOCKOUT ABLATIONS (W#22 & W#14, 400k steps, late window 300k..400k) ===")
    ko_rows: dict[tuple[str, str], list[dict]] = {}
    with (r_dir / "block2_ko_telemetry.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            if r["step"] >= 300_000:
                ko_rows.setdefault((r["world"], r["ko"]), []).append(r)

    ko_npz = np.load(r_dir / "block2_ko_slices.npz", allow_pickle=False)
    ko_m, ko_b = ko_npz["matter"], ko_npz["bonds"]
    ko_meta = json.loads(str(ko_npz["meta_json"]))

    # Compute functional Bedau on INTACT vs KO_HBOND (80 slices)
    ko_func_bp = {}
    for wname in ("W22", "W14"):
        for ko in ("INTACT", "KO_HBOND"):
            slots = [x["slot"] for x in ko_meta if x["world"] == wname and x["ko"] == ko]
            anews = []
            zs = []
            for sl_i in slots:
                fsets = [extract_functional_phenotypes(ko_m[t, sl_i], ko_b[t, sl_i], 3) for t in range(ko_m.shape[0])]
                bp = bedau_packard_vs_shadow(fsets, a_star=4, n_shadow=10, seed=6000 + sl_i)
                anews.append(bp["a_new_2nd_real"])
                zs.append(bp["z_anew_2nd"])
            ko_func_bp[(wname, ko)] = (float(np.mean(anews)), float(np.mean(zs)))

    ko_summary = {}
    for wname in ("W22", "W14"):
        print(f"  --- {wname} ---")
        for ko in ("INTACT", "KO_PRED", "KO_DARK", "KO_HBOND"):
            rs = ko_rows[(wname, ko)]
            hyd = 100.0 * float(np.mean([r["hydro"] for r in rs]))
            effc = float(np.mean([r["eff_cat"] for r in rs]))
            secc = 100.0 * float(np.mean([r["sec_cat"] for r in rs]))
            cl8 = float(np.mean([r["cl8"] for r in rs]))
            cl12 = float(np.mean([r["cl12"] for r in rs]))
            bnt = float(np.mean([r["bndT_bonded"] for r in rs]))
            bnd = float(np.mean([r["bnd"] for r in rs]))
            ko_summary[(wname, ko)] = {"hyd": hyd, "effc": effc, "secc": secc, "cl8": cl8, "bnt": bnt, "bnd": bnd}
            extra = ""
            if (wname, ko) in ko_func_bp:
                an, zv = ko_func_bp[(wname, ko)]
                extra = f" | func_BP A_new(2nd)={an:.1f} (z={zv:+.1f})"
            print(f"    {ko:9s}: bnd={bnd:5.0f} | hyd={hyd:5.1f}% | effCat={effc:4.2f} (sec={secc:4.1f}%) | cl8={cl8:4.1f} cl12={cl12:4.1f} | bndT_b={bnt:4.1f}%{extra}")

    # ------------------------------------------------------------------
    # BLOCK 3: Cross-Epoch Fossil Tournament (48 arenas, passive iso_tag)
    # ------------------------------------------------------------------
    print("\n=== BLOCK 3: CROSS-EPOCH FOSSIL TOURNAMENT (48 arenas, 100k steps, passive iso_tag) ===")
    b3 = json.loads((r_dir / "block3_fossil_tournament.json").read_text())
    meta_t = b3["meta"]; final_t = b3["snaps"]["100000"]
    tot_later_wins = 0; tot_earlier_wins = 0; tot_ties = 0
    fossil_table = {}
    for wname in ("W22", "W05", "W13", "W14"):
        parts = []
        for ea, eb in (("E0", "E1"), ("E1", "E2"), ("E0", "E2")):
            idxs = [x["slot"] for x in meta_t if x["world"] == wname and x["epoch_1"] == ea and x["epoch_2"] == eb]
            w1 = sum(1 for i in idxs if final_t[i]["frac1"] > 0.60)
            w2 = sum(1 for i in idxs if final_t[i]["frac2"] > 0.60)
            dr = 4 - w1 - w2
            f2m = 100.0 * float(np.mean([final_t[i]["frac2"] for i in idxs]))
            tot_earlier_wins += w1; tot_later_wins += w2; tot_ties += dr
            fossil_table[(wname, f"{ea}v{eb}")] = f2m
            parts.append(f"{ea}v{eb}: {ea}={w1}/{eb}={w2}/tie={dr} ({eb}={f2m:4.1f}%)")
        print(f"  {wname}: " + " | ".join(parts))
    print(f"  OVERALL (48 arenas): Later-epoch wins={tot_later_wins}/48, Earlier-epoch wins={tot_earlier_wins}/48, Parity(40-60%)={tot_ties}/48")

    # ------------------------------------------------------------------
    # BLOCK 4: Anti-Bloat Functional Bedau & Normalized Compressibility (200 slices, 1.5M steps)
    # ------------------------------------------------------------------
    print("\n=== BLOCK 4: ANTI-BLOAT FUNCTIONAL BEDAU & NORMALIZED COMPRESSIBILITY (runs/phase3_v21, 1.5M steps) ===")
    p3 = np.load("runs/phase3_v21/phase3_v21_slices.npz", allow_pickle=False)
    p3_m, p3_b = p3["matter"], p3["bonds"]
    p3_names = [str(x) for x in p3["slot_names"]]

    fbp_results = {}
    comp_results = {}
    for sl_i in (0, 1, 2, 4):  # CONT_W22, CONT_W05, CONT_W13, CONT_W14
        fsets = [extract_functional_phenotypes(p3_m[t, sl_i], p3_b[t, sl_i], 3) for t in range(p3_m.shape[0])]
        bp = bedau_packard_vs_shadow(fsets, a_star=5, n_shadow=10, seed=7000 + sl_i)
        fbp_results[sl_i] = bp
        c_early = float(np.mean([normalized_compressibility(p3_m[t, sl_i], p3_b[t, sl_i]) for t in range(0, 40, 4)]))
        c_late = float(np.mean([normalized_compressibility(p3_m[t, sl_i], p3_b[t, sl_i]) for t in range(160, 200, 4)]))
        comp_results[sl_i] = (c_early, c_late)
        print(
            f"  {p3_names[sl_i]:9s} | FUNC_BP: N={bp['mean_n_comp']:4.0f}, "
            f"A_new(1st)={bp['a_new_1st_real']:4.0f}/{bp['a_new_1st_shad']:4.0f}, "
            f"A_new(2nd)={bp['a_new_2nd_real']:4.0f}/{bp['a_new_2nd_shad']:4.0f} "
            f"(dA={bp['delta_anew_2nd']:+5.0f}, z={bp['z_anew_2nd']:+5.1f}) | "
            f"zlib bytes/mon: early={c_early:.3f} -> late={c_late:.3f}"
        )

    # ------------------------------------------------------------------
    # Generate 2x2 Summary Report PNG: runs/phase5_reviewer/phase5_reviewer_report.png
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), dpi=140)
    fig.suptitle("TCLG v2.1 Phase 5 — The 'Angry Reviewer' Validation Battery", fontsize=13, fontweight="bold")

    # Panel 1: Multi-PERM8 Invariance
    ax = axes[0, 0]
    c_labels = [f"seed {c['chem_seed']}" for c in b1]
    x = np.arange(len(b1))
    ax.bar(x - 0.2, [100.0 * c["alive_count"] / 12.0 for c in b1], 0.35, label="Alive % (/12)", color="#1b9e77")
    ax.bar(x + 0.2, [100.0 * c["hydro_spread"] for c in b1], 0.35, label="H/P Spread %", color="#d95f02")
    ax.axhline(30.0, color="#d95f02", ls="--", lw=1, alpha=0.7)
    ax.set_xticks(x); ax.set_xticklabels(c_labels, fontsize=8)
    ax.set_ylabel("Percentage (%)"); ax.set_ylim(0, 105)
    ax.set_title(f"Block 1: Multi-PERM8 ({n_abio}/5 Abio, {n_spec}/5 Speciation, {n_syn}/5 Syntrophy)")
    ax.legend(fontsize=8); ax.grid(True, axis="y", alpha=0.3)

    # Panel 2: Causal Knockouts
    ax = axes[0, 1]
    kos = ["INTACT", "KO_PRED", "KO_DARK", "KO_HBOND"]
    xk = np.arange(len(kos))
    ax.bar(xk - 0.2, [ko_summary[("W14", k)]["hyd"] for k in kos], 0.35, label="W#14 Hydro %", color="#7570b3")
    ax.bar(xk + 0.2, [ko_summary[("W22", k)]["effc"] * 10.0 for k in kos], 0.35, label="W#22 effCat (×10)", color="#1b9e77")
    ax.set_xticks(xk); ax.set_xticklabels(kos, fontsize=8)
    ax.set_ylabel("Hydro % / effCat×10")
    ax.set_title("Block 2: Causal Knockout Ablations (400k steps)")
    ax.legend(fontsize=8); ax.grid(True, axis="y", alpha=0.3)

    # Panel 3: Cross-Epoch Fossil Tournament
    ax = axes[1, 0]
    wns = ["W22", "W05", "W13", "W14"]
    xw = np.arange(len(wns))
    ax.bar(xw - 0.25, [fossil_table[(w, "E0vE1")] for w in wns], 0.25, label="E1 vs E0 (% E1)", color="#377eb8")
    ax.bar(xw, [fossil_table[(w, "E1vE2")] for w in wns], 0.25, label="E2 vs E1 (% E2)", color="#4daf4a")
    ax.bar(xw + 0.25, [fossil_table[(w, "E0vE2")] for w in wns], 0.25, label="E2 vs E0 (% E2)", color="#e41a1c")
    ax.axhline(50.0, color="k", ls="--", lw=1, alpha=0.6)
    ax.set_xticks(xw); ax.set_xticklabels(wns)
    ax.set_ylabel("Later-Epoch Final Biomass Share (%)"); ax.set_ylim(0, 100)
    ax.set_title(f"Block 3: Fossil Tournament (Later={tot_later_wins}, Earlier={tot_earlier_wins}, Tie={tot_ties})")
    ax.legend(fontsize=8); ax.grid(True, axis="y", alpha=0.3)

    # Panel 4: Anti-Bloat Functional Bedau (W#22 & W#14)
    ax = axes[1, 1]
    t_ax = np.arange(1, p3_m.shape[0] + 1) * 7.5
    bp22 = fbp_results[0]; bp14 = fbp_results[4]
    ax.plot(t_ax, bp22["a_new_real"], "-", color="#984ea3", lw=1.6, label=f"W#22 Func A_new (z={bp22['z_anew_2nd']:+.1f})")
    ax.plot(t_ax, bp22["a_new_shad_mean"], "--", color="#984ea3", lw=1.1, alpha=0.7, label="W#22 shadow")
    ax.plot(t_ax, bp14["a_new_real"], "-", color="#d95f02", lw=1.6, label=f"W#14 Func A_new (z={bp14['z_anew_2nd']:+.1f})")
    ax.plot(t_ax, bp14["a_new_shad_mean"], "--", color="#d95f02", lw=1.1, alpha=0.7, label="W#14 shadow")
    ax.axvline(750, color="k", ls=":", lw=1, alpha=0.5)
    ax.set_xlabel("Steps (×1000)"); ax.set_ylabel("Functional A_new (crossing a*=5)")
    ax.set_title("Block 4: Anti-Bloat Functional Bedau vs 10× Shadow")
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fig_path = r_dir / "phase5_reviewer_report.png"
    plt.savefig(fig_path)
    print(f"\nSaved Phase 5 report figure to {fig_path}")


if __name__ == "__main__":
    main()
