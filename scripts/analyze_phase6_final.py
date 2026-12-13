"""Local Analysis for Final Phase 6 (Finite-Size Scaling 64/128/256 + Positive Control Fossil Tournament).

Reads:
  - runs/phase6_final/scaling_L{64,128,256}_telemetry.jsonl
  - runs/phase6_final/scaling_L{64,128,256}_slices.npz
  - runs/phase6_final/scaling_256_bands.json
  - runs/phase6_final/block2_fossil_posctrl.json

Generates:
  - runs/phase6_final/phase6_final_report.png
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.tclg2_cpu import MON_MIN
from scripts.analyze_phase3_v21 import bedau_packard_vs_shadow
from scripts.analyze_phase5_reviewer import extract_functional_phenotypes


def main() -> None:
    r_dir = Path("runs/phase6_final")
    scales = [64, 128, 256]

    print("=== BLOCK 1: FINITE-SIZE SCALING (L=64 B=8 | L=128 B=8 | L=256 B=4; 1M steps, 100 slices) ===")
    scale_summary = {}
    hdr = f"{'L':>4s} {'Alive':>5s} | {'mon':>6s} {'bnd':>6s} {'mCl':>4s} {'cl12':>5s} {'cl16':>5s} | {'effCat':>6s} {'sec%':>5s} {'p_d0':>5s} | {'D_func':>6s} {'D/1kM':>6s} | {'fBP_2nd':>7s} {'fBP_z':>6s}"
    print(hdr)
    print("-" * len(hdr))

    for L in scales:
        rows_by_w: dict[int, list[dict]] = {}
        with (r_dir / f"scaling_L{L}_telemetry.jsonl").open() as f:
            for line in f:
                r = json.loads(line)
                rows_by_w.setdefault(r["world"], []).append(r)

        npz = np.load(r_dir / f"scaling_L{L}_slices.npz", allow_pickle=False)
        sm, sb = npz["matter"], npz["bonds"]  # (100, B, L, L)
        B = sm.shape[1]

        alive_ws = []
        d_func_abs_list = []
        d_func_norm_list = []
        fbp_2nd_list = []
        fbp_z_list = []

        for b in range(B):
            late = [r for r in rows_by_w[b] if r["step"] >= 500_000]
            if float(np.mean([r["bnd"] for r in late])) >= 10.0:
                alive_ws.append((b, late))

            # Functional phenotypes across all 100 slices
            fsets = [extract_functional_phenotypes(sm[t, b], sb[t, b], 3) for t in range(sm.shape[0])]
            bp = bedau_packard_vs_shadow(fsets, a_star=4, n_shadow=10, seed=8000 + L + b)
            # 2nd half (slices 50..99, 500k..1.0M)
            d_abs = float(np.mean([len(fsets[t]) for t in range(50, 100)]))
            m_2nd = float(np.mean([int(np.sum(sm[t, b] >= MON_MIN)) for t in range(50, 100)]))
            d_norm = 1000.0 * d_abs / max(1.0, m_2nd)
            d_func_abs_list.append(d_abs)
            d_func_norm_list.append(d_norm)
            fbp_2nd_list.append(bp["a_new_2nd_real"])
            fbp_z_list.append(bp["z_anew_2nd"])

        mon_m = float(np.mean([np.mean([r["mon"] for r in l]) for _, l in alive_ws])) if alive_ws else 0.0
        bnd_m = float(np.mean([np.mean([r["bnd"] for r in l]) for _, l in alive_ws])) if alive_ws else 0.0
        mcl_m = float(np.mean([np.mean([r["mean_cl"] for r in l]) for _, l in alive_ws])) if alive_ws else 0.0
        cl12_m = float(np.mean([np.mean([r["cl12"] for r in l]) for _, l in alive_ws])) if alive_ws else 0.0
        cl16_m = float(np.mean([np.mean([r["cl16"] for r in l]) for _, l in alive_ws])) if alive_ws else 0.0
        effc_m = float(np.mean([np.mean([r["eff_cat"] for r in l]) for _, l in alive_ws])) if alive_ws else 0.0
        sec_m = 100.0 * float(np.mean([np.mean([r["sec_cat"] for r in l]) for _, l in alive_ws])) if alive_ws else 0.0
        pd0_sum = sum(r["poly_d"][0] for _, l in alive_ws for r in l)
        df_abs = float(np.mean(d_func_abs_list))
        df_norm = float(np.mean(d_func_norm_list))
        fbp_2 = float(np.mean(fbp_2nd_list))
        fbp_z = float(np.mean(fbp_z_list))
        fbp_z_max = float(np.max(fbp_z_list))

        scale_summary[L] = {
            "alive": len(alive_ws), "B": B, "mon": mon_m, "bnd": bnd_m, "mcl": mcl_m,
            "cl12": cl12_m, "cl16": cl16_m, "effc": effc_m, "sec": sec_m, "pd0": pd0_sum,
            "df_abs": df_abs, "df_norm": df_norm, "fbp_2nd": fbp_2, "fbp_z_mean": fbp_z, "fbp_z_max": fbp_z_max,
        }
        print(
            f"{L:4d} {len(alive_ws):2d}/{B:<2d} | {mon_m:6.0f} {bnd_m:6.0f} {mcl_m:4.2f} {cl12_m:5.1f} {cl16_m:5.2f} | "
            f"{effc_m:6.2f} {sec_m:5.1f} {pd0_sum:5d} | {df_abs:6.1f} {df_norm:6.1f} | {fbp_2:7.1f} {fbp_z:+6.1f} (max {fbp_z_max:+.1f})"
        )

    # 256x256 4-band spatial speciation
    bands_256 = json.loads((r_dir / "scaling_256_bands.json").read_text())
    print("\n=== 256x256 INTRA-WORLD 4-BAND SPATIAL COEXISTENCE (Band 0..3) ===")
    for st_k in ("500000", "1000000"):
        print(f"  step={int(st_k):7d}:")
        for bi, rec in enumerate(bands_256[st_k]):
            print(f"    world {bi}: band_hydro={rec['band_hydro']} | spread={rec['hydro_spread']*100:4.1f}% | max_band_JSD_key={rec['max_band_jsd_key']:.4f} bits")

    # Block 2: Positive Control Fossil Tournament (30k vs 400k)
    print("\n=== BLOCK 2: POSITIVE CONTROL FOSSIL TOURNAMENT (30k E_early vs 400k E_mature, 32 arenas) ===")
    b2 = json.loads((r_dir / "block2_fossil_posctrl.json").read_text())
    meta_t = b2["meta"]; fin = b2["snaps"]["100000"]
    tot_m = 0; tot_e = 0; tot_t = 0
    per_w = {}
    for wname in ("SYN_0", "SYN_1", "FULL_0", "FULL_1"):
        idxs = [x["slot"] for x in meta_t if x["world"] == wname]
        wm = sum(1 for i in idxs if fin[i]["frac_mature"] > 0.60)
        we = sum(1 for i in idxs if fin[i]["frac_early"] > 0.60)
        wt = len(idxs) - wm - we
        fm = 100.0 * float(np.mean([fin[i]["frac_mature"] for i in idxs]))
        tot_m += wm; tot_e += we; tot_t += wt
        per_w[wname] = (wm, we, wt, fm)
        print(f"  {wname:6s}: E_mature(400k)={wm}/8, E_early(30k)={we}/8, Tie={wt}/8 | mean E_mature={fm:5.1f}%")
    mean_all = 100.0 * float(np.mean([x["frac_mature"] for x in fin]))
    print(f"  OVERALL (32 arenas): E_mature wins={tot_m}/32, E_early wins={tot_e}/32, Parity={tot_t}/32 (mean E_mature={mean_all:.1f}%)")

    # ------------------------------------------------------------------
    # Generate 2x2 Summary PNG: runs/phase6_final/phase6_final_report.png
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.2), dpi=140)
    fig.suptitle("TCLG v2.1 Phase 6 — Finite-Size Scaling (64/128/256) & Fossil Positive Control", fontsize=13, fontweight="bold")

    # Panel 1: Functional Diversity Scaling D_func (abs & normalized)
    ax = axes[0, 0]
    xs = np.arange(3)
    ax.bar(xs - 0.18, [scale_summary[L]["df_abs"] for L in scales], 0.35, color="#1b9e77", label="D_func (unique active roles)")
    ax.set_xticks(xs); ax.set_xticklabels([f"{L}×{L}\n({scale_summary[L]['alive']}/{scale_summary[L]['B']})" for L in scales])
    ax.set_ylabel("Unique Functional Phenotypes (D_func)")
    ax2 = ax.twinx()
    ax2.plot(xs, [scale_summary[L]["df_norm"] for L in scales], "o-", color="#d95f02", lw=2.2, label="D_func / 1000 mon")
    ax2.set_ylabel("D_func per 1,000 monomers")
    ax.set_title("Finite-Size Scaling: Functional Diversity (500k–1.0M)")
    l1, lb1 = ax.get_legend_handles_labels(); l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, fontsize=8, loc="upper left")
    ax.grid(True, axis="y", alpha=0.3)

    # Panel 2: Anti-Bloat Functional Bedau z-score & Long Polymers (cl12/cl16)
    ax = axes[0, 1]
    ax.bar(xs - 0.18, [scale_summary[L]["fbp_2nd"] for L in scales], 0.35, color="#7570b3", label="Func A_new (500k–1.0M)")
    ax.set_xticks(xs); ax.set_xticklabels([f"{L}×{L}" for L in scales])
    ax.set_ylabel("Functional A_new (2nd half)")
    ax2 = ax.twinx()
    ax2.plot(xs, [scale_summary[L]["cl12"] for L in scales], "s-", color="#e41a1c", lw=2, label="cl12_count")
    ax2.plot(xs, [scale_summary[L]["fbp_z_max"] for L in scales], "^--", color="#4daf4a", lw=2, label="max Func BP z-score")
    ax2.set_ylabel("cl12 / max z-score")
    ax.set_title("Scaling of Functional Bedau Novelty & Long Polymers")
    l1, lb1 = ax.get_legend_handles_labels(); l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, fontsize=8, loc="upper left")
    ax.grid(True, axis="y", alpha=0.3)

    # Panel 3: 256x256 4-Band Spatial Divergence at 1.0M
    ax = axes[1, 0]
    b1m = bands_256["1000000"]
    xb = np.arange(len(b1m))
    for bi in range(4):
        ax.bar(xb + (bi - 1.5) * 0.18, [r["band_hydro"][bi] * 100 for r in b1m], 0.17, label=f"Band {bi}")
    ax.set_xticks(xb); ax.set_xticklabels([f"W{i}\n(JSD={b1m[i]['max_band_jsd_key']:.2f})" for i in range(len(b1m))], fontsize=8)
    ax.set_ylabel("Band Hydrophobic Fraction (%)"); ax.set_ylim(0, 105)
    ax.set_title("256×256 Intra-World 4-Band Coexistence (step 1.0M)")
    ax.legend(fontsize=8, ncol=2); ax.grid(True, axis="y", alpha=0.3)

    # Panel 4: Positive Control Fossil Tournament (30k vs 400k) vs Phase 5 Plateau (400k vs 1.9M)
    ax = axes[1, 1]
    labels_f = ["SYN_0", "SYN_1", "FULL_0", "FULL_1", "Phase5\n(400k v 1.9M)"]
    vals_f = [per_w[w][3] for w in ("SYN_0", "SYN_1", "FULL_0", "FULL_1")] + [50.9]
    cols_f = ["#1b9e77", "#1b9e77", "#377eb8", "#377eb8", "#888888"]
    ax.bar(np.arange(len(labels_f)), vals_f, color=cols_f, alpha=0.85)
    ax.axhline(50.0, color="k", ls="--", lw=1, alpha=0.6)
    ax.axhline(60.0, color="#e41a1c", ls=":", lw=1, alpha=0.7, label="Win threshold (60%)")
    ax.set_xticks(np.arange(len(labels_f))); ax.set_xticklabels(labels_f, fontsize=8)
    ax.set_ylabel("Later-Epoch Final Biomass Share (%)"); ax.set_ylim(0, 100)
    ax.set_title(f"Fossil Positive Control (30k vs 400k: {tot_m}/32 wins, mean {mean_all:.1f}%)")
    ax.legend(fontsize=8); ax.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    fig_path = r_dir / "phase6_final_report.png"
    plt.savefig(fig_path)
    print(f"\nSaved Phase 6 report figure to {fig_path}")


if __name__ == "__main__":
    main()
