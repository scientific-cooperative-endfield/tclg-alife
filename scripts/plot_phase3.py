"""Generate publication-grade Phase 3 visual summary (runs/phase3/phase3_report.png).

Panels:
  A: Spatial lattice map (128x128) of CONT_W51 at step 1.25M (bonded polymers + monomer roles).
  B: Bedau-Packard mean activity a(t) Real vs 10x Neutral Shadow for CONT_W51 (Z=+130.8).
  C: Heritability check (Donor A High-MEMB vs Donor B Low-MEMB at 50k sterile steps).
"""

from __future__ import annotations

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    base = Path("runs/phase3")
    fdata = np.load(base / "phase3_final.npz")
    bp = json.loads((base / "phase3_bp_results.json").read_text(encoding="utf-8"))
    tdata = json.loads((base / "phase3_transplants.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 3, figsize=(16, 5), dpi=150)
    fig.patch.set_facecolor("#0f1117")

    # --- Panel A: CONT_W51 (slot 2) spatial map ---
    ax = axes[0]
    m = fdata["matter"][2]
    b = fdata["bonds"][2]
    rgb = np.zeros((128, 128, 3), dtype=np.float32)
    rgb[:, :] = [0.06, 0.07, 0.10]                 # VACUUM
    rgb[m == 1] = [0.16, 0.19, 0.24]               # RAW_NUTRIENT
    # Color bonded functional monomers by role
    rgb[(m == 2) & (b != 0)] = [0.20, 0.78, 0.90]  # MEMB (cyan)
    rgb[(m == 3) & (b != 0)] = [0.55, 0.55, 0.65]  # ANCHOR (silver)
    rgb[(m == 4) & (b != 0)] = [0.98, 0.80, 0.15]  # HARV (gold)
    rgb[(m == 8) & (b != 0)] = [0.30, 0.85, 0.38]  # BOND (green)
    rgb[(m == 9) & (b != 0)] = [0.95, 0.30, 0.30]  # CLEAVE (red)
    rgb[(m == 7)] = [1.00, 0.10, 0.95]             # SYNTH (bright magenta)
    other = (m >= 5) & (m != 7) & (m != 8) & (m != 9) & (b != 0)
    rgb[other] = [0.55, 0.40, 0.95]                # WIRE/STORE/CTRL (violet)

    ax.imshow(rgb, interpolation="nearest")
    ax.set_title("A. CONT_W51 (step 1.25M)\nGold=HARV, Grn=BOND, Cyn=MEMB, Mag=SYNTH", color="white", fontsize=9)
    ax.set_xlabel("x (torus)", color="#cccccc", fontsize=8)
    ax.set_ylabel("y (hydrothermal zone at y~0/127)", color="#cccccc", fontsize=8)
    ax.tick_params(colors="#aaaaaa", labelsize=7)

    # --- Panel B: Bedau-Packard Real vs Neutral Shadow (CONT_W51) ---
    ax = axes[1]
    ax.set_facecolor("#161922")
    res = bp["2"]
    steps = np.arange(1, len(res["real_mean_a_curve"]) + 1) * 5.0  # in thousands of steps
    r_curve = np.array(res["real_mean_a_curve"])
    s_curve = np.array(res["shadow_mean_a_curve"])
    s_sd = np.array(res["shadow_sd_curve"])

    ax.plot(steps, r_curve, color="#ff6b6b", lw=1.6, label=f"Real CONT_W51 (Z={res['z_score']:+.1f})")
    ax.plot(steps, s_curve, color="#4ecdc4", lw=1.4, ls="--", label="10x Neutral Shadow")
    ax.fill_between(steps, s_curve - 3 * s_sd, s_curve + 3 * s_sd, color="#4ecdc4", alpha=0.25, label="Shadow ±3σ")
    ax.set_title("B. Bedau-Packard Mean Activity a(t)\n(D4-canonical motifs, size 3..16)", color="white", fontsize=9)
    ax.set_xlabel("Phase 3 steps (×1000)", color="#cccccc", fontsize=8)
    ax.set_ylabel("Mean motif age a(t) [slices]", color="#cccccc", fontsize=8)
    ax.legend(fontsize=7.5, facecolor="#1e222e", edgecolor="#444", labelcolor="white")
    ax.tick_params(colors="#aaaaaa", labelsize=7)
    ax.grid(alpha=0.2, color="#666")

    # --- Panel C: Sterile Heritability Check at step 50k ---
    ax = axes[2]
    ax.set_facecolor("#161922")
    jmeta = tdata["jobs_meta"]
    h_end = tdata["history"][-1]["jobs"]
    ha = [m["job_id"] for m in jmeta if m["group"] == "HERITABILITY_A_HIGH_MEMB"]
    hb = [m["job_id"] for m in jmeta if m["group"] == "HERITABILITY_B_LOW_MEMB"]

    cats = ["MEMB", "ANCH", "HARV", "BOND"]
    idxs = [0, 1, 2, 6]
    vals_a = [100.0 * np.mean([h_end[i]["type_counts"][k] / max(1, h_end[i]["monomers"]) for i in ha]) for k in idxs]
    errs_a = [100.0 * np.std([h_end[i]["type_counts"][k] / max(1, h_end[i]["monomers"]) for i in ha]) for k in idxs]
    vals_b = [100.0 * np.mean([h_end[i]["type_counts"][k] / max(1, h_end[i]["monomers"]) for i in hb]) for k in idxs]
    errs_b = [100.0 * np.std([h_end[i]["type_counts"][k] / max(1, h_end[i]["monomers"]) for i in hb]) for k in idxs]

    x = np.arange(len(cats))
    w = 0.36
    ax.bar(x - w / 2, vals_a, w, yerr=errs_a, capsize=3, color="#4ecdc4", label="Donor A (High MEMB)")
    ax.bar(x + w / 2, vals_b, w, yerr=errs_b, capsize=3, color="#f7b731", label="Donor B (Low MEMB)")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, color="#cccccc", fontsize=8)
    ax.set_ylabel("Monomer fraction at step 50k (%)", color="#cccccc", fontsize=8)
    ax.set_title("C. Sterile Heritability (p_abiotic=0, 50k)\n(Identical env, 4 reps each; Sy50k<=1)", color="white", fontsize=9)
    ax.legend(fontsize=7.5, facecolor="#1e222e", edgecolor="#444", labelcolor="white")
    ax.tick_params(colors="#aaaaaa", labelsize=7)
    ax.grid(axis="y", alpha=0.2, color="#666")

    plt.tight_layout()
    out_png = base / "phase3_report.png"
    plt.savefig(out_png, facecolor=fig.get_facecolor())
    print(f"Saved {out_png} ({out_png.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
