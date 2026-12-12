"""Local Termux blind analysis & visualization for Phase 7 (TCLG v1.4 vs v1.3 A/B + Heritability)."""

from __future__ import annotations

from collections import defaultdict
import json
import math
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.analyze_phase3 import (
    MONOMER_NAMES,
    extract_canonical_motifs,
    run_bedau_packard,
)

TYPE_NAMES = [MONOMER_NAMES[i] for i in range(2, 16)]


def jsd_bits(p: np.ndarray, q: np.ndarray) -> float:
    """Jensen-Shannon divergence in bits (range [0, 1])."""
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    sp, sq = p.sum(), q.sum()
    if sp == 0 or sq == 0:
        return 0.0
    p = p / sp
    q = q / sq
    m = 0.5 * (p + q)
    def _kl(a, b):
        mask = a > 0
        return float(np.sum(a[mask] * np.log2(a[mask] / b[mask])))
    return 0.5 * _kl(p, m) + 0.5 * _kl(q, m)


def group_jsd_stats(vecs_a: list[np.ndarray], vecs_b: list[np.ndarray]) -> tuple[float, float, float]:
    """Return (mean JSD_between, mean JSD_within, ratio between/within)."""
    bet = [jsd_bits(a, b) for a in vecs_a for b in vecs_b]
    wit = []
    for grp in (vecs_a, vecs_b):
        for i in range(len(grp)):
            for j in range(i + 1, len(grp)):
                wit.append(jsd_bits(grp[i], grp[j]))
    mb = float(np.mean(bet)) if bet else 0.0
    mw = float(np.mean(wit)) if wit else 0.0
    return mb, mw, mb / max(1e-6, mw)


def main() -> None:
    base = Path("runs/phase7_v14")

    # 1. A/B Sweep Analysis (v1.3 vs v1.4)
    sw_rows: dict[int, list[dict]] = defaultdict(list)
    with (base / "sweep_telemetry.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            sw_rows[int(r["world_id"])].append(r)

    sw_sum = []
    for wid in sorted(sw_rows.keys()):
        rows = sorted(sw_rows[wid], key=lambda x: x["step"])
        late = [r for r in rows if r["step"] >= 250_000]
        r0 = rows[0]
        bnd = float(np.mean([r["bond_count"] for r in late]))
        fs = float(np.mean([r["flux_synth"] for r in late]))
        fs_t = float(np.mean([r["flux_synth_templated"] for r in late]))
        fb = float(np.mean([r["flux_bond"] for r in late]))
        fb_t = float(np.mean([r["flux_bond_templated"] for r in late]))
        eff = float(np.mean([r["effective_types"] for r in late]))
        tf = np.mean([r["type_fracs"] for r in late], axis=0)
        alive = (bnd > 30) and (fs > 20)
        sw_sum.append({
            "wid": wid, "tm": r0["template_mode"], "puz": r0["p_unzip"],
            "day": r0["day_period"], "drift": r0["light_drift_period"], "T": r0["temperature"],
            "alive": alive, "bnd": bnd, "fs": fs, "syn_t_pct": 100.0 * fs_t / max(1.0, fs),
            "bnd_t_pct": 100.0 * fb_t / max(1.0, fb), "eff": eff, "tf": tf,
            "mcl": float(np.mean([r["mean_cl_size"] for r in late])),
            "p90": float(np.mean([r["p90_cl_size"] for r in late])),
            "cl8": float(np.mean([r["n_clusters_ge_8"] for r in late])),
            "cl12": float(np.mean([r["n_clusters_ge_12"] for r in late])),
        })

    print("=" * 126)
    print("1. PHASE 7 A/B SWEEP: v1.3 (template_mode=0, 16 worlds) vs v1.4 H-Bond Registry (template_mode=1, 48 worlds)")
    for label, flt in [
        ("v1.3 (tm=0, all)", lambda w: w["tm"] == 0),
        ("v1.4 (tm=1, all)", lambda w: w["tm"] == 1),
        ("v1.4 p_unzip=0.008", lambda w: w["tm"] == 1 and w["puz"] == 0.008),
        ("v1.4 p_unzip=0.020", lambda w: w["tm"] == 1 and w["puz"] == 0.02),
        ("v1.4 p_unzip=0.050", lambda w: w["tm"] == 1 and w["puz"] == 0.05),
        ("drift=0   (all)", lambda w: w["drift"] == 0),
        ("drift=200 (all)", lambda w: w["drift"] == 200),
        ("day=0     (all)", lambda w: w["day"] == 0),
        ("day=1600  (all)", lambda w: w["day"] == 1600),
    ]:
        sub = [w for w in sw_sum if flt(w)]
        al = [w for w in sub if w["alive"]]
        if al:
            print(
                f"  {label:<20s}: alive={len(al):2d}/{len(sub):2d} | synT={np.mean([w['syn_t_pct'] for w in al]):4.1f}% "
                f"bndT={np.mean([w['bnd_t_pct'] for w in al]):4.1f}% | meanCl={np.mean([w['mcl'] for w in al]):4.2f} "
                f"p90={np.mean([w['p90'] for w in al]):4.1f} cl8={np.mean([w['cl8'] for w in al]):5.1f} cl12={np.mean([w['cl12'] for w in al]):4.1f} | "
                f"eff={np.mean([w['eff'] for w in al]):4.2f} | STOR={100*np.mean([w['tf'][4] for w in al]):4.2f}% "
                f"WIRE={100*np.mean([w['tf'][3] for w in al]):4.2f}% MEMB={100*np.mean([w['tf'][0] for w in al]):4.1f}% CLVE={100*np.mean([w['tf'][7] for w in al]):4.1f}%"
            )
        else:
            print(f"  {label:<20s}: alive= 0/{len(sub):2d}")

    # 2. Deep Run (1M steps, 4 v1.4 + 2 paired v1.3)
    print("\n" + "=" * 126)
    print("2. PHASE 7 DEEP RUN (1,000,000 steps, B=6: 4 v1.4 + 2 paired v1.3 controls, STRICT p_abiotic=0, bg=0)")
    dp_rows: dict[int, list[dict]] = defaultdict(list)
    with (base / "phase7_deep_telemetry.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            dp_rows[int(r["slot"])].append(r)

    labels = {}
    print(
        f"{'Sl':>2s} {'Label':<10s} {'tm':>2s} {'pUz':>5s} {'Day':>4s} {'Drf':>3s} | "
        f"{'Bnd':>5s} {'EffT':>4s} {'synT%':>5s} {'bndT%':>5s} | {'mCl':>4s} {'p90':>4s} {'Cl8':>4s} {'Cl12':>4s} | Top-5 Bonded Monomers"
    )
    print("-" * 126)
    for s in range(6):
        rows = sorted(dp_rows[s], key=lambda x: x["step"])
        late = [r for r in rows if r["step"] > 800_000]
        r0 = rows[0]; labels[s] = r0["label"]
        fs = float(np.mean([r["flux_synth"] for r in late]))
        fst = float(np.mean([r["flux_synth_templated"] for r in late]))
        fb = float(np.mean([r["flux_bond"] for r in late]))
        fbt = float(np.mean([r["flux_bond_templated"] for r in late]))
        tf = np.mean([r["type_fracs"] for r in late], axis=0)
        pairs = sorted(zip(tf, TYPE_NAMES), reverse=True)
        tstr = ", ".join(f"{nm}:{100*v:.0f}%" for v, nm in pairs[:5] if v >= 0.01)
        print(
            f"{s:2d} {r0['label']:<10s} {r0['template_mode']:2d} {r0['p_unzip']:5.3f} {r0['day_period']:4d} {r0['light_drift_period']:3d} | "
            f"{np.mean([r['bond_count'] for r in late]):5.0f} {np.mean([r['effective_types'] for r in late]):4.2f} "
            f"{100*fst/max(1,fs):5.1f} {100*fbt/max(1,fb):5.1f} | "
            f"{np.mean([r['mean_cl_size'] for r in late]):4.2f} {np.mean([r['p90_cl_size'] for r in late]):4.1f} "
            f"{np.mean([r['n_clusters_ge_8'] for r in late]):4.0f} {np.mean([r['n_clusters_ge_12'] for r in late]):4.0f} | {tstr}"
        )

    # 3. Dual Heritability A/B Exam (JSD_between vs JSD_within)
    print("\n" + "=" * 126)
    print("3. DUAL HERITABILITY A/B EXAM (50,000 steps, p_abiotic=0, bg=0, identical sterile env)")
    hd = json.loads((base / "phase7_heritability.json").read_text(encoding="utf-8"))
    jm = hd["jobs_meta"]; hist = hd["history"]

    def get_ids(grp): return [m["job_id"] for m in jm if m["group"] == grp]

    herit_plot = {"steps": [5, 20, 50], "m0_bet": [], "m0_wit": [], "m1_bet": [], "m1_wit": []}
    for test_lbl, g1, g2, rec_key in [
        ("TEST A (Twin Species, template_mode=0 [v1.3]): STORE vs MEMB", "TWIN_M0_SP1_STORE", "TWIN_M0_SP2_MEMB", "m0"),
        ("TEST A (Twin Species, template_mode=1 [v1.4]): STORE vs MEMB", "TWIN_M1_SP1_STORE", "TWIN_M1_SP2_MEMB", "m1"),
        ("TEST B (Evolved v1.4 Donors, template_mode=1): HighM vs LowM", "EVO_HERIT_A_HIGHM", "EVO_HERIT_B_LOWM", None),
    ]:
        ids1, ids2 = get_ids(g1), get_ids(g2)
        if not ids1 or not ids2:
            continue
        print(f"\n--- {test_lbl} ---")
        for sn in hist[1:]:
            st = sn["step"]
            v1 = [np.array(sn["jobs"][i]["type_counts"], dtype=np.float64) for i in ids1]
            v2 = [np.array(sn["jobs"][i]["type_counts"], dtype=np.float64) for i in ids2]
            jb, jw, rat = group_jsd_stats(v1, v2)
            if rec_key == "m0": herit_plot["m0_bet"].append(jb); herit_plot["m0_wit"].append(jw)
            elif rec_key == "m1": herit_plot["m1_bet"].append(jb); herit_plot["m1_wit"].append(jw)
            m1_store = 100 * np.mean([v[4] / max(1, v.sum()) for v in v1])
            m1_memb = 100 * np.mean([v[0] / max(1, v.sum()) for v in v1])
            m2_store = 100 * np.mean([v[4] / max(1, v.sum()) for v in v2])
            m2_memb = 100 * np.mean([v[0] / max(1, v.sum()) for v in v2])
            print(
                f"  step={st:5d}: JSD_between={jb:.4f} vs JSD_within={jw:.4f} (ratio={rat:5.2f}x) | "
                f"Sp1(STOR={m1_store:4.1f}%, MEMB={m1_memb:4.1f}%) vs Sp2(STOR={m2_store:4.1f}%, MEMB={m2_memb:4.1f}%)"
            )

    # Standard transplant pass check
    hend = hist[-1]["jobs"]
    ws_ids = get_ids("EVO_WITH_SYNTH"); ctrl_ids = get_ids("EVO_NO_SYNTH_CTRL")
    ws_pass = sum(1 for i in ws_ids if hend[i]["monomers"] > 500 and hend[i]["synth"] > 50)
    ctrl_ok = sum(1 for i in ctrl_ids if hend[i]["monomers"] == 0)
    print(f"\nStandard Evolved Transplants: WITH_SYNTH PASS={ws_pass}/{len(ws_ids)} | NO_SYNTH_CONTROL clean={ctrl_ok}/{len(ctrl_ids)}")

    # 4. Bedau-Packard vs 10x Fair Neutral Shadow (v1.4 vs paired v1.3)
    print("\n" + "=" * 126)
    print("4. BEDAU-PACKARD vs 10x FAIR NEUTRAL SHADOW (200 slices, D4-canonical 3..16, v1.4 vs paired v1.3)")
    sl = np.load(base / "phase7_slices_0_5.npz")
    sm, sb = sl["matter"], sl["bonds"]
    bp_out = {}
    print(f"{'Sl':>2s} {'Label':<10s} | {'Div':>5s} | {'a_real':>6s} {'a_shad':>6s} {'dA':>6s} {'Z-scr':>8s} | {'Anew_R':>6s} {'Anew_S':>6s} | {'Class'}")
    print("-" * 126)
    for s in range(6):
        sets = [extract_canonical_motifs(sm[t, s], sb[t, s], 3, 16) for t in range(sm.shape[0])]
        res = run_bedau_packard(sets, n_shadows=10, a_star=5)
        bp_out[s] = res
        cls_tag = "ADAPTIVE_EXCESS" if (res["z_score"] > 3.0 and res["real_a_new_late"] > res["shadow_a_new_late"]) else ("CLASS1_STATIC" if res["z_score"] > 3.0 else "NEUTRAL/DEAD")
        print(
            f"{s:2d} {labels[s]:<10s} | {res['mean_div_late']:5.1f} | "
            f"{res['real_mean_a_late']:6.2f} {res['shadow_mean_a_late']:6.2f} {res['delta_a_late']:+6.2f} {res['z_score']:+8.1f} | "
            f"{res['real_a_new_late']:6.2f} {res['shadow_a_new_late']:6.2f} | {cls_tag}"
        )
    (base / "phase7_bp_results.json").write_text(json.dumps(bp_out), encoding="utf-8")

    # 5. Generate 3-panel plot runs/phase7_v14/phase7_v14_report.png
    fd = np.load(base / "phase7_deep_final.npz")
    fm, fb = fd["matter"], fd["bonds"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), dpi=150)
    fig.patch.set_facecolor("#0f1117")

    # Panel A: Spatial map of slot 0 (best v1.4 world)
    ax = axes[0]
    m = fm[0]; b = fb[0]
    rgb = np.zeros((128, 128, 3), dtype=np.float32)
    rgb[:, :] = [0.05, 0.06, 0.09]
    rgb[m == 1] = [0.14, 0.17, 0.22]
    rgb[(m == 2) & (b != 0)] = [0.18, 0.82, 0.95]   # MEMB
    rgb[(m == 4) & (b != 0)] = [0.98, 0.80, 0.15]   # HARV
    rgb[(m == 6) & (b != 0)] = [0.65, 0.45, 1.00]   # STORE
    rgb[(m == 8) & (b != 0)] = [0.28, 0.85, 0.38]   # BOND
    rgb[(m == 7) & (b != 0)] = [1.00, 0.20, 0.85]   # SYNTH
    rgb[(m == 9) & (b != 0)] = [1.00, 0.22, 0.22]   # CLEAVE
    ax.imshow(rgb, interpolation="nearest")
    ax.set_title(f"A. TCLG v1.4 {labels[0]} (1.3M steps)\nGld=HARV Mag=SYN Grn=BOND Cyn=MEMB Red=CLV", color="white", fontsize=8.5)
    ax.set_xlabel("x (2 vertical light bands)", color="#cccccc", fontsize=8)
    ax.set_ylabel("y (torus)", color="#cccccc", fontsize=8)
    ax.tick_params(colors="#aaaaaa", labelsize=7)

    # Panel B: Twin-Species Heritability JSD_between vs JSD_within (v1.3 vs v1.4)
    ax = axes[1]
    ax.set_facecolor("#161922")
    ts = herit_plot["steps"]
    ax.plot(ts, herit_plot["m1_bet"], marker="o", lw=2.0, color="#ff5e7e", label="v1.4 (tm=1) JSD_between")
    ax.plot(ts, herit_plot["m1_wit"], marker="o", lw=1.4, ls="--", color="#ff5e7e", alpha=0.6, label="v1.4 (tm=1) JSD_within")
    ax.plot(ts, herit_plot["m0_bet"], marker="s", lw=2.0, color="#4ecdc4", label="v1.3 (tm=0) JSD_between")
    ax.plot(ts, herit_plot["m0_wit"], marker="s", lw=1.4, ls="--", color="#4ecdc4", alpha=0.6, label="v1.3 (tm=0) JSD_within")
    ax.set_xlabel("Steps after transplant (×1000)", color="#cccccc", fontsize=8)
    ax.set_ylabel("Jensen-Shannon Divergence (bits)", color="#cccccc", fontsize=8)
    ax.set_title("B. Twin-Species Heritability A/B\n(STORE-4mer vs MEMB-4mer, p_abio=0)", color="white", fontsize=9)
    ax.legend(fontsize=7.2, facecolor="#1e222e", edgecolor="#444", labelcolor="white")
    ax.tick_params(colors="#aaaaaa", labelsize=7)
    ax.grid(alpha=0.2, color="#666")

    # Panel C: Bedau-Packard Real vs Shadow (v1.4 slot 0 vs paired v1.3 slot 4)
    ax = axes[2]
    ax.set_facecolor("#161922")
    r14 = bp_out[0]; r13 = bp_out[4]
    steps = np.arange(1, len(r14["real_mean_a_curve"]) + 1) * 5.0
    ax.plot(steps, r14["real_mean_a_curve"], color="#ff5e7e", lw=1.7, label=f"v1.4 {labels[0]} (Z={r14['z_score']:+.0f}, Anew={r14['real_a_new_late']:.2f})")
    ax.plot(steps, r13["real_mean_a_curve"], color="#f7b731", lw=1.5, label=f"v1.3 {labels[4]} (Z={r13['z_score']:+.0f}, Anew={r13['real_a_new_late']:.2f})")
    ax.plot(steps, r14["shadow_mean_a_curve"], color="#4ecdc4", lw=1.3, ls="--", label="10x Neutral Shadow")
    ax.set_title("C. Bedau-Packard Mean Activity a(t)\n(v1.4 vs paired v1.3, D4 3..16)", color="white", fontsize=9)
    ax.set_xlabel("Phase 7 steps (×1000)", color="#cccccc", fontsize=8)
    ax.set_ylabel("Mean motif age a(t) [slices]", color="#cccccc", fontsize=8)
    ax.legend(fontsize=7.2, facecolor="#1e222e", edgecolor="#444", labelcolor="white")
    ax.tick_params(colors="#aaaaaa", labelsize=7)
    ax.grid(alpha=0.2, color="#666")

    plt.tight_layout()
    out_png = base / "phase7_v14_report.png"
    plt.savefig(out_png, facecolor=fig.get_facecolor())
    print(f"\nSaved {out_png} ({out_png.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
