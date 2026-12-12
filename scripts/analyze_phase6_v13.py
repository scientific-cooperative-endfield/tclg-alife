"""Local Termux blind analysis & visualization for Phase 6 (TCLG v1.3, STRICT p_abiotic=0.0)."""

from __future__ import annotations

from collections import defaultdict
import json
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


def main() -> None:
    base = Path("runs/phase6_v13")

    # 1. Factorial Sweep Analysis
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
        fs_nt = float(np.mean([r["flux_synth_night"] for r in late]))
        lys = float(np.mean([r["flux_cleave_lysis"] for r in late]))
        eff = float(np.mean([r["effective_types"] for r in late]))
        tf = np.mean([r["type_fracs"] for r in late], axis=0)
        zcl = np.mean([r["cl4_zones"] for r in late], axis=0)
        alive = (bnd > 30) and (fs > 20)
        sw_sum.append({
            "wid": wid, "bg": r0["bg_inflow_ratio"], "day": r0["day_period"],
            "bands": r0["n_light_bands"], "T": r0["temperature"], "inf": r0["energy_inflow"],
            "alive": alive, "bnd": bnd, "fs": fs, "fs_nt": fs_nt, "lys": lys,
            "eff": eff, "tf": tf, "zcl": zcl,
        })

    print("=" * 126)
    print("1. PHASE 6 v1.3 FACTORIAL SWEEP (64 worlds, 300k steps, STRICT p_abiotic=0.0, ALL DECAY=1.0)")
    n_al = sum(1 for w in sw_sum if w["alive"])
    n_gt4 = sum(1 for w in sw_sum if w["alive"] and w["eff"] > 4.0)
    print(f"Total alive: {n_al}/64 | Worlds breaking 4-monomer ceiling (eff_types > 4.0): {n_gt4}/64")

    print("\n--- Marginal Factor Effects (over surviving worlds per level) ---")
    factors = [
        ("bg_inflow_ratio", "bg", (0.0, 0.01)),
        ("day_period", "day", (0, 500, 1000, 2000)),
        ("n_light_bands", "bands", (1, 2)),
        ("temperature", "T", (0.0025, 0.005)),
        ("energy_inflow", "inf", (0.65, 1.00)),
    ]
    for fname, key, vals in factors:
        for val in vals:
            sub = [w for w in sw_sum if w[key] == val]
            al = [w for w in sub if w["alive"]]
            if al:
                meff = np.mean([w["eff"] for w in al])
                mharv = 100 * np.mean([w["tf"][2] for w in al])
                mmemb = 100 * np.mean([w["tf"][0] for w in al])
                manch = 100 * np.mean([w["tf"][1] for w in al])
                mstor = 100 * np.mean([w["tf"][4] for w in al])
                mwire = 100 * np.mean([w["tf"][3] for w in al])
                mclv = 100 * np.mean([w["tf"][7] for w in al])
                mnt = np.mean([w["fs_nt"] for w in al])
                mlys = np.mean([w["lys"] for w in al])
            else:
                meff = mharv = mmemb = manch = mstor = mwire = mclv = mnt = mlys = 0.0
            print(
                f"  {fname:<16s}={str(val):>6s}: alive={len(al):2d}/{len(sub):2d} | eff={meff:4.2f} | "
                f"HARV={mharv:4.1f}% MEMB={mmemb:4.1f}% ANCH={manch:4.1f}% STOR={mstor:4.1f}% WIRE={mwire:4.1f}% CLVE={mclv:4.1f}% | "
                f"ntSyn={mnt:5.0f} lys={mlys:5.0f}"
            )

    print("\n--- Top-10 Sweep Worlds by Effective Monomer Types ---")
    ranked = sorted([w for w in sw_sum if w["alive"]], key=lambda w: w["eff"], reverse=True)
    print(f"{'W#':>3s} {'bg':>4s} {'Day':>4s} {'Bnd':>3s} {'T':>6s} {'Inf':>4s} | {'EffT':>4s} {'Bnds':>5s} {'fSyn':>6s} {'ntSyn':>5s} {'Lysis':>5s} {'L/Tw/Dk':>11s} | Top-6 Bonded Monomers")
    print("-" * 126)
    for w in ranked[:10]:
        pairs = sorted(zip(w["tf"], TYPE_NAMES), reverse=True)
        tstr = ", ".join(f"{nm}:{100*v:.0f}%" for v, nm in pairs[:6] if v >= 0.01)
        zstr = f"{w['zcl'][0]:.0f}/{w['zcl'][1]:.0f}/{w['zcl'][2]:.0f}"
        print(
            f"{w['wid']:3d} {w['bg']:4.2f} {w['day']:4d} {w['bands']:3d} {w['T']:6.4f} {w['inf']:4.2f} | "
            f"{w['eff']:4.2f} {w['bnd']:5.0f} {w['fs']:6.0f} {w['fs_nt']:5.0f} {w['lys']:5.0f} {zstr:>11s} | {tstr}"
        )

    # 2. Deep Run (1M steps)
    print("\n" + "=" * 126)
    print("2. PHASE 6 v1.3 DEEP RUN (1,000,000 steps, B=8, STRICT p_abiotic=0.0) — Last 200k avg")
    dp_rows: dict[int, list[dict]] = defaultdict(list)
    with (base / "phase6_deep_telemetry.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            dp_rows[int(r["slot"])].append(r)

    labels = {}
    best_slot = 0
    best_eff = -1.0
    print(
        f"{'Sl':>2s} {'Label':<11s} {'bg':>4s} {'Day':>4s} {'Bd':>2s} | {'Bnds':>5s} {'EffT':>4s} {'fSyn':>6s} {'ntSyn':>5s} {'Lysis':>5s} | "
        f"{'Cl4(L/T/D)':>11s} | Top-5 Bonded Monomers"
    )
    print("-" * 126)
    for s in range(8):
        rows = sorted(dp_rows[s], key=lambda x: x["step"])
        late = [r for r in rows if r["step"] > 800_000]
        r0 = rows[0]
        labels[s] = r0["label"]
        eff = float(np.mean([r["effective_types"] for r in late]))
        bnd = float(np.mean([r["bond_count"] for r in late]))
        if bnd > 30 and eff > best_eff:
            best_eff = eff; best_slot = s
        tf = np.mean([r["type_fracs"] for r in late], axis=0)
        pairs = sorted(zip(tf, TYPE_NAMES), reverse=True)
        tstr = ", ".join(f"{nm}:{100*v:.0f}%" for v, nm in pairs[:5] if v >= 0.01)
        zc = np.mean([r["cl4_zones"] for r in late], axis=0)
        zstr = f"{zc[0]:.0f}/{zc[1]:.0f}/{zc[2]:.0f}"
        print(
            f"{s:2d} {r0['label']:<11s} {r0['bg_inflow_ratio']:4.2f} {r0['day_period']:4d} {r0['n_light_bands']:2d} | "
            f"{bnd:5.0f} {eff:4.2f} {np.mean([r['flux_synth'] for r in late]):6.0f} "
            f"{np.mean([r['flux_synth_night'] for r in late]):5.0f} {np.mean([r['flux_cleave_lysis'] for r in late]):5.0f} | "
            f"{zstr:>11s} | {tstr}"
        )

    print("\n--- Zonal Differentiation in Deep Run (HARV% / CLVE% / STOR% in LIGHT vs TWILIGHT vs DARK) ---")
    for s in range(4):
        late = [r for r in dp_rows[s] if r["step"] > 800_000]
        hz = 100 * np.mean([r["harv_zones"] for r in late], axis=0)
        cz = 100 * np.mean([r["clv_zones"] for r in late], axis=0)
        sz = 100 * np.mean([r["store_zones"] for r in late], axis=0)
        print(
            f"  Sl {s} {labels[s]:<10s}: HARV(L/T/D)={hz[0]:4.1f}/{hz[1]:4.1f}/{hz[2]:4.1f}% | "
            f"CLVE(L/T/D)={cz[0]:4.1f}/{cz[1]:4.1f}/{cz[2]:4.1f}% | STOR(L/T/D)={sz[0]:4.1f}/{sz[1]:4.1f}/{sz[2]:4.1f}%"
        )

    # 3. Transplantation & Live Predator-Prey Trophic Arena
    print("\n" + "=" * 126)
    print("3. STERILE TRANSPLANTATION & LIVE PREDATOR-PREY TROPHIC ARENA (50,000 steps, p_abiotic=0.0)")
    tp = base / "phase6_transplants.json"
    live_traces = []
    if tp.exists():
        td = json.loads(tp.read_text(encoding="utf-8"))
        jm = td["jobs_meta"]; hist = td["history"]; hend = hist[-1]["jobs"]
        auto_p = auto_t = ctrl_ok = ctrl_t = live_surv = live_t = 0
        for m in jm:
            jid = m["job_id"]; e = hend[jid]; g = m["group"]
            tot_fs = sum(sn["jobs"][jid]["flux_synth"] for sn in hist[1:])
            tot_lys = sum(sn["jobs"][jid]["flux_cleave_lysis"] for sn in hist[1:])
            if g == "WITH_SYNTH_AUTO":
                auto_t += 1
                if e["n_cl_ge_2"] >= 3 and e["synth"] > m["init_synth"] and e["monomers"] > 2 * m["init_size"]:
                    auto_p += 1
            elif g == "NO_SYNTH_CONTROL":
                ctrl_t += 1
                if tot_fs == 0 and e["monomers"] <= m["init_size"]:
                    ctrl_ok += 1
            elif g == "LIVE_TROPHIC_ARENA":
                live_t += 1
                clv_curve = [sn["jobs"][jid]["cleave"] for sn in hist]
                harv_curve = [sn["jobs"][jid]["harv"] for sn in hist]
                lys_curve = [sn["jobs"][jid]["flux_cleave_lysis"] for sn in hist]
                live_traces.append((m["label"], harv_curve, clv_curve, lys_curve))
                if e["cleave"] > 0 and e["harv"] > 0:
                    live_surv += 1
                print(
                    f"  LIVE_ARENA J#{jid:2d} ({m['label']:<24s}): 50k HARV={e['harv']:4d} SYNT={e['synth']:4d} CLVE={e['cleave']:3d} "
                    f"(peak_CLVE={max(clv_curve):3d}) | tot_lysis={tot_lys:5d}"
                )
        print(f"Summary: WITH_SYNTH_AUTO PASS={auto_p}/{auto_t} | NO_SYNTH clean={ctrl_ok}/{ctrl_t} | LIVE_TROPHIC coexistence at 50k={live_surv}/{live_t}")

    # 4. Bedau-Packard vs 10x Neutral Shadow
    print("\n" + "=" * 126)
    print("4. BEDAU-PACKARD vs 10x FAIR NEUTRAL SHADOW (200 slices, motifs 3..16, D4-canonical, STRICT p_abiotic=0.0)")
    sl = np.load(base / "phase6_slices_0_7.npz")
    sm, sb = sl["matter"], sl["bonds"]
    bp_out = {}
    print(f"{'Sl':>2s} {'Label':<11s} | {'Div':>5s} | {'a_real':>6s} {'a_shad':>6s} {'dA':>6s} {'Z-scr':>8s} | {'Anew_R':>6s} {'Anew_S':>6s} | {'Class'}")
    print("-" * 126)
    for s in range(8):
        sets = [extract_canonical_motifs(sm[t, s], sb[t, s], 3, 16) for t in range(sm.shape[0])]
        res = run_bedau_packard(sets, n_shadows=10, a_star=5)
        bp_out[s] = res
        cls_tag = "ADAPTIVE_EXCESS" if (res["z_score"] > 3.0 and res["real_a_new_late"] > res["shadow_a_new_late"]) else ("CLASS1_STATIC" if res["z_score"] > 3.0 else "NEUTRAL/DEAD")
        print(
            f"{s:2d} {labels[s]:<11s} | {res['mean_div_late']:5.1f} | "
            f"{res['real_mean_a_late']:6.2f} {res['shadow_mean_a_late']:6.2f} {res['delta_a_late']:+6.2f} {res['z_score']:+8.1f} | "
            f"{res['real_a_new_late']:6.2f} {res['shadow_a_new_late']:6.2f} | {cls_tag}"
        )
    (base / "phase6_bp_results.json").write_text(json.dumps(bp_out), encoding="utf-8")

    # 5. Generate 3-panel plot runs/phase6_v13/phase6_v13_report.png
    fd = np.load(base / "phase6_deep_final.npz")
    fm, fb = fd["matter"], fd["bonds"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), dpi=150)
    fig.patch.set_facecolor("#0f1117")

    # Panel A: Spatial map of best_slot
    ax = axes[0]
    m = fm[best_slot]; b = fb[best_slot]
    rgb = np.zeros((128, 128, 3), dtype=np.float32)
    rgb[:, :] = [0.05, 0.06, 0.09]
    rgb[m == 1] = [0.14, 0.17, 0.22]
    rgb[(m == 2) & (b != 0)] = [0.18, 0.82, 0.95]   # MEMB (cyan)
    rgb[(m == 4) & (b != 0)] = [0.98, 0.80, 0.15]   # HARV (gold)
    rgb[(m == 6) & (b != 0)] = [0.65, 0.45, 1.00]   # STORE (purple)
    rgb[(m == 8) & (b != 0)] = [0.28, 0.85, 0.38]   # BOND (green)
    rgb[(m == 7) & (b != 0)] = [1.00, 0.20, 0.85]   # SYNTH (magenta)
    rgb[(m == 9) & (b != 0)] = [1.00, 0.22, 0.22]   # CLEAVE (red)
    ax.imshow(rgb, interpolation="nearest")
    ax.set_title(f"A. TCLG v1.3 {labels[best_slot]} (effT={best_eff:.2f})\nGld=HARV Mag=SYN Grn=BOND Cyn=MEMB Prp=STOR Red=CLV", color="white", fontsize=8)
    ax.set_xlabel("x (vertical light bands)", color="#cccccc", fontsize=8)
    ax.set_ylabel("y (torus)", color="#cccccc", fontsize=8)
    ax.tick_params(colors="#aaaaaa", labelsize=7)

    # Panel B: Day-period scan of monomer fractions (bg=0.0 & 0.01 surviving worlds)
    ax = axes[1]
    ax.set_facecolor("#161922")
    dpers = [0, 500, 1000, 2000]
    x = np.arange(len(dpers))
    for nm, idx, col in [("HARV", 2, "#f7b731"), ("MEMB", 0, "#4ecdc4"), ("STORE", 4, "#a55eea"), ("CLEAVE", 7, "#ff5e7e"), ("ANCH", 1, "#95a5a6")]:
        ys = []
        for dp in dpers:
            al = [w for w in sw_sum if w["day"] == dp and w["alive"]]
            ys.append(100.0 * np.mean([w["tf"][idx] for w in al]) if al else 0.0)
        ax.plot(x, ys, marker="o", lw=1.8, color=col, label=nm)
    ax.set_xticks(x)
    ax.set_xticklabels([str(d) for d in dpers], color="#cccccc", fontsize=8)
    ax.set_xlabel("day_period (steps; 0=constant light)", color="#cccccc", fontsize=8)
    ax.set_ylabel("Bonded monomer fraction (%)", color="#cccccc", fontsize=8)
    ax.set_title("B. Day/Night Niche Scan (v1.3, DECAY=1.0)\nAll 64 worlds (p_abiotic=0.0)", color="white", fontsize=9)
    ax.legend(fontsize=7.5, facecolor="#1e222e", edgecolor="#444", labelcolor="white")
    ax.tick_params(colors="#aaaaaa", labelsize=7)
    ax.grid(alpha=0.2, color="#666")

    # Panel C: Bedau-Packard Real vs 10x Shadow for best_slot
    ax = axes[2]
    ax.set_facecolor("#161922")
    res = bp_out[best_slot]
    steps = np.arange(1, len(res["real_mean_a_curve"]) + 1) * 5.0
    rc = np.array(res["real_mean_a_curve"])
    sc = np.array(res["shadow_mean_a_curve"])
    sd = np.array(res["shadow_sd_curve"])
    ax.plot(steps, rc, color="#ff5e7e", lw=1.7, label=f"Real {labels[best_slot]} (Z={res['z_score']:+.0f})")
    ax.plot(steps, sc, color="#4ecdc4", lw=1.4, ls="--", label="10x Neutral Shadow")
    ax.fill_between(steps, sc - 3 * sd, sc + 3 * sd, color="#4ecdc4", alpha=0.25)
    ax.set_title("C. Bedau-Packard Mean Activity a(t)\n(v1.3, p_abiotic=0.0, D4 3..16)", color="white", fontsize=9)
    ax.set_xlabel("Phase 6 steps (×1000)", color="#cccccc", fontsize=8)
    ax.set_ylabel("Mean motif age a(t) [slices]", color="#cccccc", fontsize=8)
    ax.legend(fontsize=7.5, facecolor="#1e222e", edgecolor="#444", labelcolor="white")
    ax.tick_params(colors="#aaaaaa", labelsize=7)
    ax.grid(alpha=0.2, color="#666")

    plt.tight_layout()
    out_png = base / "phase6_v13_report.png"
    plt.savefig(out_png, facecolor=fig.get_facecolor())
    print(f"\nSaved {out_png} ({out_png.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
