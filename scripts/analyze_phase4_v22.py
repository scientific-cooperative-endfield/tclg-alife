"""Local Paired A/B Analysis for Phase 4 (TCLG v2.2 vs CTRL_V21).

Answers all 5 GO/NO-GO questions:
  1. Abiogenesis survival price across CTRL_V21 / V22_SOFT / V22_DIMER / V22_DIMER_STRICT.
  2. Paired A/B comparison on identical seeds: bndT_total, bndT_bonded, prebio_leak%, mean_cl, p90_cl, cl12.
  3. poly_d0 (R4-R4, geo=2) fixation over 400k -> 1.4M.
  4. Class 4 indicators (400k -> 1.4M, 200 slices): Bedau-Packard (10x shadow), JSD(t, t+dt), lag cross-corr.
  5. Generates runs/phase4_v22/phase4_v22_report.png.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scripts.analyze_phase3_v21 import (
    approx_p_value,
    bedau_packard_vs_shadow,
    extract_canonical_motifs,
    extract_fold_key_hist,
    jsd_bits,
    lag_crosscorr,
)


def main() -> None:
    run_dir = Path("runs/phase4_v22")
    grid = json.loads((run_dir / "phase4_v22_grid.json").read_text())

    by_w: dict[int, list[dict]] = {b: [] for b in range(64)}
    with (run_dir / "phase4_v22_sweep_telemetry.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            by_w[r["world_id"]].append(r)

    modes = ["CTRL_V21", "V22_SOFT", "V22_DIMER", "V22_DIMER_STRICT"]
    niches = ["SYN_COLD", "SYN_WARM", "FULL_COLD", "FULL_WARM"]

    # ------------------------------------------------------------------
    # 1 & 2. Block 1 Paired A/B Sweep Summary (300k..400k window)
    # ------------------------------------------------------------------
    print("=== 1. BLOCK 1 PAIRED A/B SWEEP (64 worlds, late window 300k..400k) ===")
    mode_stats = {}
    hdr = f"{'Mode':>16s} | {'Alive':>5s} | {'bnd':>5s} {'mCl':>4s} {'p90':>4s} {'cl12':>5s} | {'bndT_t%':>7s} {'bndT_b%':>7s} {'preLk%':>6s} | {'fPoly':>6s} {'p_d0':>5s} {'effK':>5s} {'hyd%':>5s}"
    print(hdr)
    print("-" * len(hdr))
    for m in modes:
        wids = [g["world_id"] for g in grid if g["mode"] == m]
        alive_rows = []
        n_alive = 0
        for b in wids:
            late = [r for r in by_w[b] if r["step"] >= 300_000]
            if float(np.mean([r["bnd"] for r in late])) >= 50.0:
                n_alive += 1
                alive_rows.append((b, late))

        if alive_rows:
            bnd = float(np.mean([np.mean([r["bnd"] for r in l]) for _, l in alive_rows]))
            mcl = float(np.mean([np.mean([r["mean_cl"] for r in l]) for _, l in alive_rows]))
            p90 = float(np.mean([np.mean([r["p90_cl"] for r in l]) for _, l in alive_rows]))
            cl12 = float(np.mean([np.mean([r["cl12"] for r in l]) for _, l in alive_rows]))
            lt = sum(r["flux_lig_tmpl"] for _, l in alive_rows for r in l)
            lgp = sum(r["flux_lig_gen_prebio"] for _, l in alive_rows for r in l)
            lgb = sum(r["flux_lig_gen_bonded"] for _, l in alive_rows for r in l)
            bndt_t = 100.0 * lt / max(1, lt + lgp + lgb)
            bndt_b = 100.0 * lt / max(1, lt + lgb)
            pre_lk = 100.0 * lgp / max(1, lt + lgp + lgb)
            fpoly = float(np.mean([np.mean([r["flux_poly"] for r in l]) for _, l in alive_rows]))
            pd0 = sum(r["poly_d"][0] for _, l in alive_rows for r in l)
            effk = float(np.mean([np.mean([r["eff_keys"] for r in l]) for _, l in alive_rows]))
            hyd = 100.0 * float(np.mean([np.mean([r["hydro_frac"] for r in l]) for _, l in alive_rows]))
        else:
            bnd = mcl = p90 = cl12 = bndt_t = bndt_b = pre_lk = fpoly = effk = hyd = 0.0
            pd0 = 0

        mode_stats[m] = {
            "alive": n_alive, "bnd": bnd, "mcl": mcl, "p90": p90, "cl12": cl12,
            "bndt_t": bndt_t, "bndt_b": bndt_b, "pre_lk": pre_lk, "fpoly": fpoly, "pd0": pd0,
        }
        print(
            f"{m:>16s} | {n_alive:2d}/16 | {bnd:5.0f} {mcl:4.2f} {p90:4.1f} {cl12:5.1f} | "
            f"{bndt_t:7.1f} {bndt_b:7.1f} {pre_lk:6.1f} | {fpoly:6.0f} {pd0:5d} {effk:5.1f} {hyd:5.1f}"
        )

    print("\n=== Survival by Niche x Mode (/4 seeds each) ===")
    print(f"{'Niche':>10s} | " + " | ".join(f"{m:^16s}" for m in modes))
    for n in niches:
        cells = []
        for m in modes:
            wids = [g["world_id"] for g in grid if g["niche"] == n and g["mode"] == m]
            al = sum(1 for b in wids if float(np.mean([r["bnd"] for r in by_w[b] if r["step"] >= 300_000])) >= 50.0)
            cells.append(f"{al}/4".center(16))
        print(f"{n:>10s} | " + " | ".join(cells))

    # ------------------------------------------------------------------
    # 3 & 4. Block 2 Deep Run (+1M steps, 400k -> 1.4M, 200 slices)
    # ------------------------------------------------------------------
    sl_npz = np.load(run_dir / "phase4_v22_deep_slices.npz", allow_pickle=False)
    slices_m = sl_npz["matter"]  # (200, B_d, 128, 128)
    slices_b = sl_npz["bonds"]
    deep_meta = json.loads(str(sl_npz["deep_meta_json"]))
    n_slices, B_d = slices_m.shape[0], slices_m.shape[1]

    by_slot: dict[int, list[dict]] = {b: [] for b in range(B_d)}
    with (run_dir / "phase4_v22_deep_telemetry.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            by_slot[r["slot"]].append(r)

    print(f"\n=== 2. BLOCK 2 DEEP RUN (+1M steps: 400k -> 1.4M, B={B_d}) ===")
    print(f"{'Sl':>2s} {'W#':>3s} {'Mode':>16s} {'Niche':>9s} | {'bnd':>5s} {'mCl':>4s} {'cl12':>5s} | {'p_d0':>6s} {'p_d0%':>5s} {'p_d1%':>5s} | {'bndTt%':>6s} {'bndTb%':>6s} {'preLk%':>6s} | {'hyd%':>5s} {'fLys':>4s} {'fBrk':>4s}")
    print("-" * 118)
    for b in range(B_d):
        rows = by_slot[b]
        late = rows[150:]
        tot_p0 = sum(r["poly_d"][0] for r in rows)
        lp0 = sum(r["poly_d"][0] for r in late)
        lp1 = sum(r["poly_d"][1] for r in late)
        lp2 = sum(r["poly_d"][2] for r in late)
        lpt = max(1, lp0 + lp1 + lp2)
        lt = sum(sum(r["ligT_d"]) for r in late)
        lgp = sum(r["flux_lig_gen_prebio"] for r in late)
        lgb = sum(r["flux_lig_gen_bonded"] for r in late)
        bt = 100.0 * lt / max(1, lt + lgp + lgb)
        bb = 100.0 * lt / max(1, lt + lgb)
        pl = 100.0 * lgp / max(1, lt + lgp + lgb)
        dm = deep_meta[b]
        print(
            f"{b:2d} W{dm['world_id']:02d} {dm['mode']:>16s} {dm['niche']:>9s} | "
            f"{np.mean([r['bnd'] for r in late]):5.0f} {np.mean([r['mean_cl'] for r in late]):4.2f} {np.mean([r['cl12'] for r in late]):5.1f} | "
            f"{tot_p0:6d} {100*lp0/lpt:5.2f} {100*lp1/lpt:5.1f} | "
            f"{bt:6.1f} {bb:6.1f} {pl:6.1f} | "
            f"{100*np.mean([r['hydro_frac'] for r in late]):5.1f} {np.mean([r['flux_lyse'] for r in late]):4.0f} {np.mean([r['flux_bond_break'] for r in late]):4.0f}"
        )

    print("\n=== 3. BEDAU-PACKARD (D4 motifs 3..16 vs 10x Shadow) & RED QUEEN JSD(t, t+dt) ===")
    dts = [1, 5, 10, 20, 40, 80, 120, 150]
    bp_all = {}
    rq_k_all = {}
    rq_p_all = {}
    for b in range(B_d):
        m_sets = []
        kh_list = []
        for sl in range(n_slices):
            ms = extract_canonical_motifs(slices_m[sl, b], slices_b[sl, b], 3, 16)
            m_sets.append(set(ms.keys()))
            kh_list.append(extract_fold_key_hist(slices_m[sl, b], slices_b[sl, b]))
        kh = np.array(kh_list)
        ph = np.array([r["pair_hist"] for r in by_slot[b]], dtype=np.int64)
        bpm = bedau_packard_vs_shadow(m_sets, a_star=5, n_shadow=10, seed=4026 + b)
        bp_all[b] = bpm

        vk = [float(np.mean([jsd_bits(kh[t], kh[t + dt]) for t in range(0, n_slices - dt, 3)])) for dt in dts]
        vp = [float(np.mean([jsd_bits(ph[t], ph[t + dt]) for t in range(0, n_slices - dt, 3)])) for dt in dts]
        rq_k_all[b] = vk; rq_p_all[b] = vp
        dm = deep_meta[b]
        print(
            f"  sl{b} {dm['mode']:16s} {dm['niche']:9s} | BP A_new(1st/2nd)={bpm['a_new_1st_real']:4.0f}/{bpm['a_new_2nd_real']:4.0f} "
            f"vs shad {bpm['a_new_2nd_shad']:4.0f} (dA={bpm['delta_anew_2nd']:+5.0f}, z={bpm['z_anew_2nd']:+5.1f}) | "
            f"JSD_K(dt1->150)={vk[0]:.3f}->{vk[-1]:.3f} | JSD_P={vp[0]:.3f}->{vp[-1]:.3f}"
        )

    print("\n=== 4. PREDATOR-PREY LAG CROSS-CORRELATION (lag >= 1 & lag >= 2) ===")
    for b in range(B_d):
        rows = by_slot[b]
        res_m = np.array([r["res_b_hist"] for r in rows], dtype=np.float64)
        res_f = res_m / np.maximum(1.0, np.sum(res_m, axis=1, keepdims=True))
        lys_m = np.array([r["lyse_sites"] for r in rows], dtype=np.float64)
        best_l = (0.0, 0, -1, 1.0)
        for rid in range(8):
            if np.max(lys_m[:, rid]) < 2:
                continue
            lags, cc = lag_crosscorr(res_f[:, rid], lys_m[:, rid], max_lag=10)
            pm = lags >= 2
            idx = int(np.argmax(cc[pm]))
            lp = int(lags[pm][idx]); vp = float(cc[pm][idx])
            if vp > best_l[0]:
                best_l = (vp, lp, rid, approx_p_value(vp, n_slices - lp))
        dm = deep_meta[b]
        print(f"  sl{b} {dm['mode']:16s} {dm['niche']:9s}: LYSE best lag>=2: R{best_l[2]} r={best_l[0]:+.3f} at lag=+{best_l[1]} (p={best_l[3]:.2e})")

    # ------------------------------------------------------------------
    # 5. Generate 2x2 Report PNG: runs/phase4_v22/phase4_v22_report.png
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.2), dpi=140)
    fig.suptitle("TCLG v2.2 Phase 4 — Paired A/B Experiment (prebio_lig_mode = 0, 1, 2)", fontsize=13, fontweight="bold")

    # Panel 1: Paired A/B Ligation Metrics
    ax = axes[0, 0]
    x = np.arange(len(modes))
    w_bar = 0.25
    ax.bar(x - w_bar, [mode_stats[m]["bndt_t"] for m in modes], w_bar, label="bndT_total (%)", color="#1b9e77")
    ax.bar(x, [mode_stats[m]["bndt_b"] for m in modes], w_bar, label="bndT_bonded (%)", color="#7570b3")
    ax.bar(x + w_bar, [mode_stats[m]["pre_lk"] for m in modes], w_bar, label="prebio_leak (%)", color="#d95f02")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{m}\n({mode_stats[m]['alive']}/16)" for m in modes], fontsize=8)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("Block 1: Templated Ligation vs Prebiotic Leak (300k–400k)")
    ax.legend(fontsize=8)
    ax.grid(True, axis="y", alpha=0.3)

    # Panel 2: Chain Length & Long Polymers (cl12)
    ax = axes[0, 1]
    ax.bar(x - 0.18, [mode_stats[m]["mcl"] for m in modes], 0.35, label="mean_cl_size", color="#377eb8")
    ax.bar(x + 0.18, [mode_stats[m]["p90"] for m in modes], 0.35, label="p90_cl_size", color="#4daf4a")
    ax.set_xticks(x)
    ax.set_xticklabels(modes, fontsize=8)
    ax.set_ylabel("Cluster Size (monomers)")
    ax2 = ax.twinx()
    ax2.plot(x, [mode_stats[m]["cl12"] for m in modes], "o-", color="#e41a1c", lw=2, label="cl12_count")
    ax2.set_ylabel("Polymers >= 12 (count)")
    ax.set_title("Block 1: Polymer Length Scaling Across Modes")
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, fontsize=8, loc="upper left")
    ax.grid(True, axis="y", alpha=0.3)

    # Panel 3: Red Queen JSD_K(t, t+dt)
    ax = axes[1, 0]
    dt_k = [d * 5.0 for d in dts]
    cols = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e", "#e6ab02", "#333333", "#888888"]
    for b in range(B_d):
        dm = deep_meta[b]
        ls = "--" if dm["mode"] == "CTRL_V21" else "-"
        ax.plot(dt_k, rq_k_all[b], ls, marker="o", ms=3, lw=1.8, color=cols[b % len(cols)], label=f"sl{b}:{dm['mode']}({dm['niche']})")
    ax.set_xlabel("Time Lag Δt (×1000 steps)")
    ax.set_ylabel("Mean JSD_K(t, t+Δt) [bits]")
    ax.set_title("Block 2 (+1M): Historical Fold-Key Distance")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(True, alpha=0.3)

    # Panel 4: Bedau-Packard A_new (top v2.2 vs CTRL_V21)
    ax = axes[1, 1]
    t_ax = 400.0 + np.arange(1, n_slices + 1) * 5.0
    v22_idx = 0
    ctrl_idx = B_d - 1
    ax.plot(t_ax, bp_all[v22_idx]["a_new_real"], "-", color="#1b9e77", lw=1.6, label=f"sl{v22_idx} {deep_meta[v22_idx]['mode']} real")
    ax.plot(t_ax, bp_all[v22_idx]["a_new_shad_mean"], "--", color="#1b9e77", lw=1.1, alpha=0.7, label="v2.2 shadow")
    ax.plot(t_ax, bp_all[ctrl_idx]["a_new_real"], "-", color="#333333", lw=1.5, label=f"sl{ctrl_idx} {deep_meta[ctrl_idx]['mode']} real")
    ax.plot(t_ax, bp_all[ctrl_idx]["a_new_shad_mean"], "--", color="#333333", lw=1.1, alpha=0.7, label="CTRL shadow")
    ax.set_xlabel("Steps (×1000)")
    ax.set_ylabel("A_new (D4 motifs crossing a*=5)")
    ax.set_title("Block 2 (+1M): Bedau-Packard Novelty Flow vs 10× Shadow")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fig_path = run_dir / "phase4_v22_report.png"
    plt.savefig(fig_path)
    print(f"\nSaved report figure to {fig_path}")


if __name__ == "__main__":
    main()
