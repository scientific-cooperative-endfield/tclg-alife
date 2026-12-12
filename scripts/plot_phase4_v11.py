"""Generate Phase 4 (TCLG v1.1, p_abiotic=0) visual report -> runs/phase4_v11/phase4_v11_report.png."""

from __future__ import annotations

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    base = Path("runs/phase4_v11")
    fd = np.load(base / "phase4_deep_final.npz")
    bp = json.loads((base / "phase4_bp_results.json").read_text(encoding="utf-8"))
    td = json.loads((base / "phase4_transplants.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 3, figsize=(16, 5), dpi=150)
    fig.patch.set_facecolor("#0f1117")

    # Panel A: CONT_W61 (slot 2, step 1.25M, strict p_abiotic=0)
    ax = axes[0]
    m = fd["matter"][2]
    b = fd["bonds"][2]
    rgb = np.zeros((128, 128, 3), dtype=np.float32)
    rgb[:, :] = [0.06, 0.07, 0.10]
    rgb[m == 1] = [0.15, 0.18, 0.23]
    rgb[(m == 2) & (b != 0)] = [0.18, 0.82, 0.95]  # MEMB (cyan)
    rgb[(m == 4) & (b != 0)] = [0.98, 0.80, 0.15]  # HARV (gold)
    rgb[(m == 8) & (b != 0)] = [0.28, 0.85, 0.38]  # BOND (green)
    rgb[(m == 7) & (b != 0)] = [1.00, 0.20, 0.85]  # SYNTH (magenta)
    rgb[(m >= 2) & (b == 0)] = [0.35, 0.35, 0.45]  # unbonded monomers
    ax.imshow(rgb, interpolation="nearest")
    ax.set_title("A. TCLG v1.1 CONT_W61 (1.25M, p_abio=0)\nCyn=MEMB(46%) Grn=BOND Mag=SYNTH Gld=HARV", color="white", fontsize=8.5)
    ax.set_xlabel("x (torus)", color="#cccccc", fontsize=8)
    ax.set_ylabel("y (hydrothermal zone at y~0/127)", color="#cccccc", fontsize=8)
    ax.tick_params(colors="#aaaaaa", labelsize=7)

    # Panel B: Bedau-Packard Real vs 10x Neutral Shadow (CONT_W61, Z=+2171.7)
    ax = axes[1]
    ax.set_facecolor("#161922")
    res = bp["2"]
    steps = np.arange(1, len(res["real_mean_a_curve"]) + 1) * 5.0
    rc = np.array(res["real_mean_a_curve"])
    sc = np.array(res["shadow_mean_a_curve"])
    sd = np.array(res["shadow_sd_curve"])
    ax.plot(steps, rc, color="#ff5e7e", lw=1.7, label=f"Real CONT_W61 (Z={res['z_score']:+.0f}, Anew={res['real_a_new_late']:.2f})")
    ax.plot(steps, sc, color="#4ecdc4", lw=1.4, ls="--", label=f"10x Neutral Shadow (Anew={res['shadow_a_new_late']:.2f})")
    ax.fill_between(steps, sc - 3 * sd, sc + 3 * sd, color="#4ecdc4", alpha=0.25)
    ax.set_title("B. Bedau-Packard Mean Activity a(t)\n(p_abiotic=0.0, D4-canonical 3..16)", color="white", fontsize=9)
    ax.set_xlabel("Phase 4 steps (×1000)", color="#cccccc", fontsize=8)
    ax.set_ylabel("Mean motif age a(t) [slices]", color="#cccccc", fontsize=8)
    ax.legend(fontsize=7.5, facecolor="#1e222e", edgecolor="#444", labelcolor="white")
    ax.tick_params(colors="#aaaaaa", labelsize=7)
    ax.grid(alpha=0.2, color="#666")

    # Panel C: Sterile Transplantation Growth Curves (14 WITH_SYNTH vs 8 NO_SYNTH)
    ax = axes[2]
    ax.set_facecolor("#161922")
    jmeta = td["jobs_meta"]
    hist = td["history"]
    ts = [h["step"] / 1000.0 for h in hist]
    syn_ids = [m["job_id"] for m in jmeta if m["group"].startswith("WITH_SYNTH")]
    ctrl_ids = [m["job_id"] for m in jmeta if m["group"] == "NO_SYNTH_CONTROL"]

    syn_mon = np.array([[h["jobs"][i]["monomers"] for h in hist] for i in syn_ids])
    syn_s = np.array([[h["jobs"][i]["synth"] for h in hist] for i in syn_ids])
    ctrl_mon = np.array([[h["jobs"][i]["monomers"] for h in hist] for i in ctrl_ids])

    ax.plot(ts, syn_mon.mean(axis=0), color="#4ecdc4", lw=2.0, label="WITH_SYNTH (14/14 PASS): Monomers")
    ax.fill_between(ts, syn_mon.min(axis=0), syn_mon.max(axis=0), color="#4ecdc4", alpha=0.2)
    ax.plot(ts, syn_s.mean(axis=0), color="#ff5e7e", lw=2.0, label="WITH_SYNTH (14/14): SYNTH count")
    ax.plot(ts, ctrl_mon.mean(axis=0), color="#f7b731", lw=2.0, ls="--", label="NO_SYNTH Control (8/8 extinct)")
    ax.set_title("C. Sterile Transplantation (p_abiotic=0)\n(Single cluster -> 3300 mon, 400+ clusters)", color="white", fontsize=9)
    ax.set_xlabel("Steps after transplant (×1000)", color="#cccccc", fontsize=8)
    ax.set_ylabel("Count on 128×128 sterile lattice", color="#cccccc", fontsize=8)
    ax.legend(fontsize=7.5, facecolor="#1e222e", edgecolor="#444", labelcolor="white")
    ax.tick_params(colors="#aaaaaa", labelsize=7)
    ax.grid(alpha=0.2, color="#666")

    plt.tight_layout()
    out_png = base / "phase4_v11_report.png"
    plt.savefig(out_png, facecolor=fig.get_facecolor())
    print(f"Saved {out_png} ({out_png.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
