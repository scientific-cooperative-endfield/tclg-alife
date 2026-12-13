"""Local Analysis for TCLG v3.1 Phase 1b (UV Photolysis + Biogenic Generator Balance).

Uses the exact proven finite empirical neutral shadow `bedau_packard_vs_shadow` from
scripts/analyze_phase3_v21.py for 100% apples-to-apples comparison against v2.1.

Produces:
  - runs/phase1b_v31/phase1b_v31_analysis.json
  - runs/phase1b_v31/phase1b_v31_report.png
  - Structured report answering all 5 Phase 1b questions.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
import zlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scripts.analyze_phase1_v3 import (
    _extract_k12_and_roles,
    _jsd,
    _max_cascade_depth,
)
from scripts.analyze_phase3_v21 import bedau_packard_vs_shadow
from src.tclg3_cpu import MON_MIN, SUB_MAX, SUB_TAG

RUN_DIR = Path("runs/phase1b_v31")
MODE_ORDER = [
    "CTRL_000",
    "CTRL_011",
    "V31_111_slow_low",
    "V31_111_slow_mid",
    "V31_111_fast_low",
    "V31_111_fast_mid",
]


def main() -> None:
    print("Loading Phase 1b telemetry & checkpoints...")
    b1_rows = [json.loads(l) for l in (RUN_DIR / "block1_telemetry.jsonl").open("r", encoding="utf-8")]
    ckpt400 = np.load(RUN_DIR / "block1_ckpt_400k.npz", allow_pickle=False)
    m400 = ckpt400["matter"]; b400 = ckpt400["bonds"]
    meta400 = json.loads(str(ckpt400["meta_json"]))

    win = [r for r in b1_rows if r["step"] >= 310_000]
    rows400 = {r["slot"]: r for r in b1_rows if r["step"] == 400_000}
    by_nm: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in win:
        by_nm[(r["niche"], r["mode"])].append(r)

    table_summary: dict[str, dict] = {}
    for niche in ("SYN_COLD", "FULL_COLD"):
        table_summary[niche] = {}
        print(f"\n=== Q1: Great Oxidation Fix — {niche} (window 300k–400k, 3 paired seeds) ===")
        hdr = (
            f"{'Mode':<17} {'Alv':<4} {'Mon':>5} {'mCl':>5} {'cl8':>5} {'cl12':>5} {'pD0%':>5} {'eK12':>6} "
            f"{'bio%':>6} {'lit%':>6} {'drk%':>6} {'eTag':>5} {'recyc':>6} {'photL':>7}"
        )
        print(hdr)
        print("-" * len(hdr))
        for mode in MODE_ORDER:
            mrows = by_nm[(niche, mode)]
            slots = sorted({r["slot"] for r in mrows})
            alive = [s for s in slots if rows400[s]["mon"] >= 500 and rows400[s]["bonds"] >= 200 and rows400[s]["flux_poly"] > 0]
            use = set(alive) if alive else set(slots)
            sub = [r for r in mrows if r["slot"] in use]

            def avg(fn):
                return float(np.mean([fn(r) for r in sub])) if sub else 0.0

            mon = avg(lambda r: r["mon"])
            mcl = avg(lambda r: r["mean_cl_size"])
            cl8 = avg(lambda r: r["cl8"])
            cl12 = avg(lambda r: r["cl12"])
            pd0 = avg(lambda r: r["flux_poly_d0"] / max(1, r["flux_poly"])) * 100.0
            ek12 = avg(lambda r: r["eff_K12"])
            bf = avg(lambda r: r["bio_sub_frac"]) * 100.0
            bfl = avg(lambda r: r["bio_sub_frac_light"]) * 100.0
            bfd = avg(lambda r: r["bio_sub_frac_dark"]) * 100.0
            etg = avg(lambda r: r["eff_bio_tags"])
            rec = avg(lambda r: r["recycle_ratio"])
            phl = avg(lambda r: r["flux_photolyse"])

            print(
                f"{mode:<17} {len(alive)}/3  {mon:5.0f} {mcl:5.2f} {cl8:5.1f} {cl12:5.1f} {pd0:5.1f} {ek12:6.1f} "
                f"{bf:5.1f}% {bfl:5.1f}% {bfd:5.1f}% {etg:5.2f} {rec:6.3f} {phl:7.0f}"
            )
            table_summary[niche][mode] = {
                "alive": len(alive), "mon": round(mon, 1), "mean_cl": round(mcl, 3),
                "cl8": round(cl8, 2), "cl12": round(cl12, 2), "poly_d0_pct": round(pd0, 2),
                "eff_K12": round(ek12, 2), "bio_pct": round(bf, 2),
                "bio_light_pct": round(bfl, 2), "bio_dark_pct": round(bfd, 2),
                "eff_bio_tags": round(etg, 3), "recycle_ratio": round(rec, 4),
                "flux_photolyse_10k": round(phl, 1),
            }

    # Q2: Biogenic Trophic Cascade Depth on 400k snapshots
    print("\n=== Q2: Biogenic Trophic Cascade Graph (400k snapshots, active BIO12 with substrate present) ===")
    cascade_summary: dict[str, dict] = {}
    for niche in ("SYN_COLD", "FULL_COLD"):
        for mode in MODE_ORDER[2:]:
            depths = []; active_tags_list = []; best_chain: list[int] = [0]; active_edges_cnt = []
            for slot, info in enumerate(meta400):
                if info["niche"] == niche and info["mode"] == mode and rows400[slot]["mon"] >= 500:
                    ext = _extract_k12_and_roles(m400[slot], b400[slot], use_bio=True, use_k12=True)
                    d, path = _max_cascade_depth(ext["bio_edges"])
                    depths.append(d)
                    active_edges_cnt.append(len(ext["bio_edges"]))
                    if len(path) > len(best_chain):
                        best_chain = path
                    bt = rows400[slot]["bio_tag_counts"][1:]
                    active_tags_list.append(sum(1 for x in bt if x >= 10))
            if depths:
                print(
                    f"  {niche:<9} {mode:<17}: mean_depth={np.mean(depths):.2f}, max_depth={max(depths)}, "
                    f"active_edges={np.mean(active_edges_cnt):.1f}, active_tags(>=10)={np.mean(active_tags_list):.1f}/7, "
                    f"chain={best_chain}"
                )
                cascade_summary[f"{niche}_{mode}"] = {
                    "mean_depth": round(float(np.mean(depths)), 2), "max_depth": int(max(depths)),
                    "mean_active_edges": round(float(np.mean(active_edges_cnt)), 1),
                    "mean_active_tags": round(float(np.mean(active_tags_list)), 2),
                    "example_chain": best_chain,
                }

    # Q3 & Q4: Block 2 (400k -> 1.0M, 120 slices) with EXACT v2.1 Finite Empirical Neutral Shadow!
    print("\n=== Q3 & Q4: Block 2 (400k -> 1.0M, 120 slices) — Exact Finite Bedau-Packard & Historical JSD ===")
    b2_npz = np.load(RUN_DIR / "block2_slices.npz", allow_pickle=False)
    b2_m = b2_npz["matter"]  # (120, 8, 128, 128)
    b2_b = b2_npz["bonds"]
    b2_meta = json.loads(str(b2_npz["meta_json"]))

    block2_summary = []
    # Use all 120 slices (or stride=1 for exact Bedau activity a_star=5 on 120 slices, identical scale to v2.1!)
    # Check speed: 120 slices x 8 worlds = 960 snapshots -> stride=2 (60 slices, a_star=3) takes ~20s, stride=1 (120 slices, a_star=5) takes ~40s.
    # Let's use stride=1 (ALL 120 slices, a_star=5, n_shadow=10) for maximum precision!
    for slot in range(8):
        info = b2_meta[slot]
        use_bio = bool(info["eb"]); use_k12 = bool(info["ek"])
        fsets: list[set[int]] = []
        k12_series: list[np.ndarray] = []
        role_series: list[Counter[str]] = []
        max_depth_1m = 0
        best_chain_1m: list[int] = [0]

        for si in range(b2_m.shape[0]):
            ext = _extract_k12_and_roles(b2_m[si, slot], b2_b[si, slot], use_bio=use_bio, use_k12=use_k12)
            # Hash functional species signatures to stable ints for bedau_packard_vs_shadow
            fsets.append({hash(sig) for sig in ext["func_species"].keys()})
            if si % 2 == 0:
                k12_series.append(ext["k12_hist"])
                role_series.append(ext["role_hist"])
            if use_bio and si == b2_m.shape[0] - 1:
                max_depth_1m, best_chain_1m = _max_cascade_depth(ext["bio_edges"])

        bp = bedau_packard_vs_shadow(fsets, a_star=5, n_shadow=10, seed=7100 + slot)

        # Historical JSD(t, t + dt) on 10k-spaced series (60 points -> lags 10=100k, 30=300k, 50=500k)
        def mean_jsd_k12(lag: int) -> float:
            vals = [_jsd(k12_series[i], k12_series[i + lag]) for i in range(len(k12_series) - lag)]
            return round(float(np.mean(vals)), 4) if vals else 0.0

        def mean_jsd_role(lag: int) -> float:
            vals = []
            for i in range(len(role_series) - lag):
                keys = sorted(set(role_series[i].keys()) | set(role_series[i + lag].keys()))
                if not keys:
                    continue
                p = np.array([role_series[i][k] for k in keys], dtype=np.float64)
                q = np.array([role_series[i + lag][k] for k in keys], dtype=np.float64)
                vals.append(_jsd(p, q))
            return round(float(np.mean(vals)), 4) if vals else 0.0

        def z_bpm(si: int) -> float:
            raw = b2_m[si, slot].tobytes() + b2_b[si, slot].tobytes()
            mon = max(1, int(np.sum(b2_m[si, slot] >= MON_MIN)))
            return round(len(zlib.compress(raw, level=6)) / mon, 3)

        zb_early = round(float(np.mean([z_bpm(i) for i in range(0, 20, 4)])), 3)
        zb_late = round(float(np.mean([z_bpm(i) for i in range(100, 120, 4)])), 3)

        rec = {
            "slot": slot, "niche": info["niche"], "mode": info["mode"], "seed_idx": info["seed_idx"],
            "D_func": round(float(bp["mean_n_comp"]), 1),
            "A_new_2nd_real": round(float(bp["a_new_2nd_real"]), 1),
            "A_new_2nd_shad": round(float(bp["a_new_2nd_shad"]), 1),
            "delta_A_new": round(float(bp["delta_anew_2nd"]), 1),
            "z_score": round(float(bp["z_anew_2nd"]), 2),
            "jsd_k12_100k": mean_jsd_k12(10), "jsd_k12_300k": mean_jsd_k12(30), "jsd_k12_500k": mean_jsd_k12(50),
            "jsd_role_100k": mean_jsd_role(10), "jsd_role_300k": mean_jsd_role(30), "jsd_role_500k": mean_jsd_role(50),
            "zlib_early": zb_early, "zlib_late": zb_late,
            "cascade_depth_1M": int(max_depth_1m), "chain_1M": best_chain_1m,
        }
        block2_summary.append(rec)
        print(
            f"  Sl{slot} ({info['niche']:<9} {info['mode']:<16} s{info['seed_idx']}): "
            f"D_func={rec['D_func']:5.1f}, A_new(2nd)={rec['A_new_2nd_real']:6.1f}/{rec['A_new_2nd_shad']:6.1f} "
            f"(z={rec['z_score']:+5.2f}σ) | JSD_K12={rec['jsd_k12_100k']:.3f}/{rec['jsd_k12_300k']:.3f}/{rec['jsd_k12_500k']:.3f} | "
            f"JSD_role={rec['jsd_role_100k']:.3f}/{rec['jsd_role_300k']:.3f}/{rec['jsd_role_500k']:.3f} | "
            f"zlib={zb_early:.2f}->{zb_late:.2f} | depth1M={max_depth_1m}"
        )

    out_json = RUN_DIR / "phase1b_v31_analysis.json"
    out_json.write_text(
        json.dumps({"block1_table": table_summary, "block1_cascade_400k": cascade_summary, "block2_1M": block2_summary}, indent=2) + "\n",
        encoding="utf-8",
    )

    # 4-panel Report PNG
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=135)
    x = np.arange(len(MODE_ORDER))
    wb = 0.36

    # Panel A: Survival & Biogenic Share (Light vs Dark)
    ax = axes[0, 0]
    ax.bar(x - wb / 2, [table_summary["SYN_COLD"][m]["bio_light_pct"] for m in MODE_ORDER], wb, label="SYN_COLD Light bio%", color="#f6ad55")
    ax.bar(x + wb / 2, [table_summary["SYN_COLD"][m]["bio_dark_pct"] for m in MODE_ORDER], wb, label="SYN_COLD Dark bio%", color="#2b6cb0")
    ax.set_xticks(x); ax.set_xticklabels([m.replace("V31_111_", "") for m in MODE_ORDER], rotation=20, fontsize=8)
    ax.set_ylabel("Biogenic Substrate Share (%)")
    ax.set_title("A. Pillar 1 Calibration: Light vs Dark Biogenic Gradient (SYN_COLD)")
    ax.legend(); ax.grid(axis="y", alpha=0.3)

    # Panel B: eff_K12 across all 6 modes
    ax = axes[0, 1]
    ax.bar(x - wb / 2, [table_summary["SYN_COLD"][m]["eff_K12"] for m in MODE_ORDER], wb, label="SYN_COLD", color="#2b6cb0")
    ax.bar(x + wb / 2, [table_summary["FULL_COLD"][m]["eff_K12"] for m in MODE_ORDER], wb, label="FULL_COLD", color="#dd6b20")
    ax.set_xticks(x); ax.set_xticklabels([m.replace("V31_111_", "") for m in MODE_ORDER], rotation=20, fontsize=8)
    ax.set_ylabel("Effective K12 Diversity (exp H)")
    ax.set_title("B. 12-bit Folding Diversity across Controls & v3.1 Modes")
    ax.legend(); ax.grid(axis="y", alpha=0.3)

    # Panel C: Corrected Finite-Shadow Functional Bedau z-score (700k-1.0M)
    ax = axes[1, 0]
    lbls = [f"{r['niche'][:3]}\n{r['mode'].replace('V31_111_', 'v31_')}\ns{r['seed_idx']}" for r in block2_summary]
    cols = ["#2b6cb0" if r["niche"] == "SYN_COLD" else "#dd6b20" for r in block2_summary]
    ax.bar(np.arange(8), [r["z_score"] for r in block2_summary], color=cols)
    ax.axhline(2.0, color="red", ls="--", lw=1, label="+2σ threshold")
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_xticks(np.arange(8)); ax.set_xticklabels(lbls, fontsize=8)
    ax.set_ylabel("Functional Bedau-Packard z-score (σ)")
    ax.set_title("C. Anti-Bloat Functional Novelty (Exact Finite Shadow, 700k–1.0M)")
    ax.legend(); ax.grid(axis="y", alpha=0.3)

    # Panel D: Historical JSD_K12(dt) trajectories
    ax = axes[1, 1]
    dts = [100, 300, 500]
    for r in block2_summary:
        ls = "-" if r["niche"] == "SYN_COLD" else "--"
        ax.plot(dts, [r["jsd_k12_100k"], r["jsd_k12_300k"], r["jsd_k12_500k"]], marker="o", ls=ls,
                label=f"{r['niche'][:3]}-{r['mode'].replace('V31_111_', 'v31_')}-s{r['seed_idx']}")
    ax.set_xlabel("Lag dt (k steps)"); ax.set_ylabel("Historical JSD_K12(t, t + dt)")
    ax.set_title("D. Historical Distance JSD_K12 (400k -> 1.0M)")
    ax.legend(ncol=2, fontsize=7.5); ax.grid(alpha=0.3)

    fig.suptitle("TCLG v3.1 Phase 1b: Biogenic Carbon-Cycle Balance & 1.0M Class-4 Probe", fontsize=13, fontweight="bold")
    fig.tight_layout()
    out_png = RUN_DIR / "phase1b_v31_report.png"
    fig.savefig(out_png)
    plt.close(fig)
    print(f"\nReport saved to {out_png} and {out_json}")


if __name__ == "__main__":
    main()
