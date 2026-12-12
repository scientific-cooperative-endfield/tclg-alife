"""Local Termux blind analysis & visualization for Phase 5 (TCLG v1.2, STRICT p_abiotic=0.0)."""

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
    analyze_ecological_roles,
    extract_canonical_motifs,
    run_bedau_packard,
)
from scripts.audit_memb_v11 import audit_world

TYPE_NAMES_LIST = [MONOMER_NAMES[i] for i in range(2, 16)]


def main() -> None:
    base = Path("runs/phase5_v12")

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
        lys = float(np.mean([r["flux_cleave_lysis"] for r in late]))
        eff = float(np.mean([r["effective_types"] for r in late]))
        tf = np.mean([r["type_fracs"] for r in late], axis=0)
        alive = (bnd > 30) and (fs > 20)
        # Core 4 in v1.1 were MEMB(0), HARV(2), SYNT(5), BOND(6)
        core4 = float(tf[0] + tf[2] + tf[5] + tf[6])
        sw_sum.append({
            "wid": wid, "m_dec": r0["memb_decay_factor"], "day": r0["day_period"],
            "lw": r0["light_width_frac"], "dens": r0["matter_density"],
            "T": r0["temperature"], "inf": r0["energy_inflow"],
            "alive": alive, "bnd": bnd, "fs": fs, "lys": lys, "eff": eff,
            "tf": tf, "non4": max(0.0, 1.0 - core4),
            "l_cl4": float(np.mean([r["light_cl4"] for r in late])),
            "d_cl4": float(np.mean([r["dark_cl4"] for r in late])),
        })

    print("=" * 124)
    print("1. PHASE 5 v1.2 FACTORIAL SWEEP (64 worlds, 300k steps, STRICT p_abiotic=0.0)")
    n_alive = sum(1 for w in sw_sum if w["alive"])
    n_break4 = sum(1 for w in sw_sum if w["alive"] and w["eff"] > 4.0)
    print(f"Total alive: {n_alive}/64 | Worlds breaking 4-monomer ceiling (effective_types > 4.0): {n_break4}/64")

    print("\n--- Marginal Factor Effects (over surviving worlds per level) ---")
    factors = [
        ("memb_decay_factor", "m_dec", (0.5, 1.0)),
        ("day_period", "day", (0, 800)),
        ("light_width_frac", "lw", (0.50, 0.20)),
        ("matter_density", "dens", (0.50, 0.32)),
        ("temperature", "T", (0.003, 0.006)),
        ("energy_inflow", "inf", (0.55, 0.95)),
    ]
    for fname, key, vals in factors:
        for val in vals:
            sub = [w for w in sw_sum if w[key] == val]
            al = [w for w in sub if w["alive"]]
            if al:
                meff = np.mean([w["eff"] for w in al])
                mmemb = 100 * np.mean([w["tf"][0] for w in al])
                mclv = 100 * np.mean([w["tf"][7] for w in al])
                msw = 100 * np.mean([w["tf"][3] + w["tf"][4] for w in al])
                mnon4 = 100 * np.mean([w["non4"] for w in al])
                mlys = np.mean([w["lys"] for w in al])
                mdcl = np.mean([w["d_cl4"] for w in al])
            else:
                meff = mmemb = mclv = msw = mnon4 = mlys = mdcl = 0.0
            print(
                f"  {fname:<18s}={str(val):>5s}: alive={len(al):2d}/32 | eff_types={meff:4.2f} | "
                f"MEMB={mmemb:4.1f}% CLVE={mclv:4.1f}% WIRE+STOR={msw:4.1f}% non4={mnon4:4.1f}% | "
                f"lysis={mlys:6.0f} dark_cl4={mdcl:5.1f}"
            )

    print("\n--- Top-10 Sweep Worlds by Effective Monomer Types (2**H_bits) ---")
    ranked = sorted([w for w in sw_sum if w["alive"]], key=lambda w: (w["eff"], w["non4"]), reverse=True)
    print(f"{'W#':>3s} {'mDec':>4s} {'Day':>4s} {'LW':>4s} {'Dns':>4s} {'T':>5s} {'Inf':>4s} | {'EffT':>4s} {'Bnd':>5s} {'fSyn':>6s} {'Lysis':>6s} {'dCl4':>4s} | Top-6 Bonded Monomers")
    print("-" * 124)
    for w in ranked[:10]:
        pairs = sorted(zip(w["tf"], TYPE_NAMES_LIST), reverse=True)
        tstr = ", ".join(f"{nm}:{100*v:.0f}%" for v, nm in pairs[:6] if v >= 0.01)
        print(
            f"{w['wid']:3d} {w['m_dec']:4.1f} {w['day']:4d} {w['lw']:4.2f} {w['dens']:4.2f} {w['T']:5.3f} {w['inf']:4.2f} | "
            f"{w['eff']:4.2f} {w['bnd']:5.0f} {w['fs']:6.0f} {w['lys']:6.0f} {w['d_cl4']:4.0f} | {tstr}"
        )

    # 2. Deep Run (1M steps)
    print("\n" + "=" * 124)
    print("2. PHASE 5 v1.2 DEEP RUN (1,000,000 steps, B=8, STRICT p_abiotic=0.0) — Last 200k avg")
    dp_rows: dict[int, list[dict]] = defaultdict(list)
    with (base / "phase5_deep_telemetry.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            dp_rows[int(r["slot"])].append(r)

    labels = {}
    print(
        f"{'Sl':>2s} {'Label':<11s} {'mDec':>4s} {'Day':>4s} {'LW':>4s} | "
        f"{'Bnd':>5s} {'EffT':>4s} {'fSyn':>6s} {'Lysis':>6s} | "
        f"{'L_Cl4/D_Cl4':>11s} {'L_CLV/D_CLV':>11s} | Top-5 Bonded Monomers"
    )
    print("-" * 124)
    best_slot = 0
    best_eff = -1.0
    for s in range(8):
        rows = sorted(dp_rows[s], key=lambda x: x["step"])
        late = [r for r in rows if r["step"] > 800_000]
        r0 = rows[0]
        labels[s] = r0["label"]
        eff = float(np.mean([r["effective_types"] for r in late]))
        bnd = float(np.mean([r["bond_count"] for r in late]))
        if bnd > 50 and eff > best_eff:
            best_eff = eff
            best_slot = s
        tf = np.mean([r["type_fracs"] for r in late], axis=0)
        pairs = sorted(zip(tf, TYPE_NAMES_LIST), reverse=True)
        tstr = ", ".join(f"{nm}:{100*v:.0f}%" for v, nm in pairs[:5] if v >= 0.01)
        lcl = np.mean([r["light_cl4"] for r in late])
        dcl = np.mean([r["dark_cl4"] for r in late])
        lcv = 100 * np.mean([r["light_clv_frac"] for r in late])
        dcv = 100 * np.mean([r["dark_clv_frac"] for r in late])
        print(
            f"{s:2d} {r0['label']:<11s} {r0['memb_decay_factor']:4.1f} {r0['day_period']:4d} {r0['light_width_frac']:4.2f} | "
            f"{bnd:5.0f} {eff:4.2f} {np.mean([r['flux_synth'] for r in late]):6.0f} {np.mean([r['flux_cleave_lysis'] for r in late]):6.0f} | "
            f"{lcl:5.0f}/{dcl:<5.0f} {lcv:4.1f}%/{dcv:<4.1f}% | {tstr}"
        )

    # 3. Transplantation, Dark Predator & Heritability
    print("\n" + "=" * 124)
    print("3. TRANSPLANTATION, DARK PREDATOR-ON-PREY & HERITABILITY (v1.2, 50,000 steps, p_abiotic=0.0)")
    tp = base / "phase5_transplants.json"
    if tp.exists():
        td = json.loads(tp.read_text(encoding="utf-8"))
        jm = td["jobs_meta"]
        hist = td["history"]
        hend = hist[-1]["jobs"]
        tot_fs = defaultdict(int)
        tot_lys = defaultdict(int)
        for sn in hist[1:]:
            for j in sn["jobs"]:
                tot_fs[j["job_id"]] += j["flux_synth"]
                tot_lys[j["job_id"]] += j["flux_cleave_lysis"]

        syn_pass = syn_tot = ctrl_ok = ctrl_tot = dark_ok = dark_tot = 0
        for m in jm:
            jid = m["job_id"]
            e = hend[jid]
            g = m["group"]
            if g == "WITH_SYNTH":
                syn_tot += 1
                if e["n_cl_ge_2"] >= 3 and e["synth"] > m["init_synth"] and e["monomers"] > 2 * m["init_size"]:
                    syn_pass += 1
            elif g == "NO_SYNTH_CONTROL":
                ctrl_tot += 1
                if tot_fs[jid] == 0 and e["monomers"] <= m["init_size"]:
                    ctrl_ok += 1
            elif g == "DARK_PREDATOR":
                dark_tot += 1
                if tot_lys[jid] > 20 and tot_fs[jid] > 5:
                    dark_ok += 1
                print(
                    f"  DARK_PREDATOR J#{jid:2d} ({m['donor_label']:<11s}, Sz0={m['init_size']:2d}, Clv0={m['init_cleave']}): "
                    f"50k bnd={e['bonds']:3d} clv={e['cleave']:3d} syn={e['synth']:3d} | tot_lysis={tot_lys[jid]:5d} tot_fSyn={tot_fs[jid]:4d}"
                )
        print(f"Summary: WITH_SYNTH PASS={syn_pass}/{syn_tot} | NO_SYNTH clean={ctrl_ok}/{ctrl_tot} | DARK_PREDATOR active={dark_ok}/{dark_tot}")

        ha = [m["job_id"] for m in jm if m["group"] == "HERIT_A_PRED_OR_LOWM"]
        hb = [m["job_id"] for m in jm if m["group"] == "HERIT_B_AUTO_HIGHM"]
        if ha and hb:
            print("--- Paired Heritability (step 50k, identical sterile env) ---")
            for gname, ids in [("Donor A (Pred/LowM)", ha), ("Donor B (Auto/HighM)", hb)]:
                mons = [hend[i]["monomers"] for i in ids]
                mf = [100 * hend[i]["type_counts"][0] / max(1, hend[i]["monomers"]) for i in ids]
                hf = [100 * hend[i]["type_counts"][2] / max(1, hend[i]["monomers"]) for i in ids]
                sf = [100 * hend[i]["type_counts"][5] / max(1, hend[i]["monomers"]) for i in ids]
                bf = [100 * hend[i]["type_counts"][6] / max(1, hend[i]["monomers"]) for i in ids]
                cf = [100 * hend[i]["type_counts"][7] / max(1, hend[i]["monomers"]) for i in ids]
                print(
                    f"  {gname}: mon={np.mean(mons):6.1f} | MEMB={np.mean(mf):4.1f}±{np.std(mf):3.1f}% "
                    f"HARV={np.mean(hf):4.1f}% SYNT={np.mean(sf):4.1f}% BOND={np.mean(bf):4.1f}% CLVE={np.mean(cf):4.1f}±{np.std(cf):3.1f}%"
                )

    # 4. Bedau-Packard vs 10x Neutral Shadow
    print("\n" + "=" * 124)
    print("4. BEDAU-PACKARD vs 10x FAIR NEUTRAL SHADOW (200 slices, motifs 3..16, D4-canonical, STRICT p_abiotic=0.0)")
    sl = np.load(base / "phase5_slices_0_7.npz")
    sm, sb = sl["matter"], sl["bonds"]
    bp_out = {}
    print(f"{'Sl':>2s} {'Label':<11s} | {'Div':>5s} | {'a_real':>6s} {'a_shad':>6s} {'dA':>6s} {'Z-scr':>8s} | {'Anew_R':>6s} {'Anew_S':>6s} | {'Class'}")
    print("-" * 124)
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
    (base / "phase5_bp_results.json").write_text(json.dumps(bp_out), encoding="utf-8")

    # 5. MEMB Shielding Re-Audit & Ecology on v1.2 final
    print("\n" + "=" * 124)
    print("5. v1.2 MEMB ENCAPSULATION RE-AUDIT & ECOLOGICAL ROLES (final state)")
    fd = np.load(base / "phase5_deep_final.npz")
    fm, fb = fd["matter"], fd["bonds"]
    rng = np.random.default_rng(123)
    for s in range(8):
        eco = analyze_ecological_roles(fm[s], fb[s])
        aud = audit_world(fm[s], fb[s], rng)
        print(
            f"  Sl {s} {labels[s]:<11s}: Poly>=4={eco['n_poly_ge4']:3d} Aut={eco['autotrophs']:3d} Par={eco['parasites']:3d} "
            f"CosD={eco['mean_cos_dist']:.3f} | Cav={aud['n_cavities']:2d} InCav={aud['core_inside']:3d}/{aud['core_total']:4d} "
            f"HS->MEMB Z={aud['z_hs_shield']:+5.1f}"
        )

    # 6. Generate 3-panel visualization runs/phase5_v12/phase5_v12_report.png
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
    rgb[(m == 8) & (b != 0)] = [0.28, 0.85, 0.38]   # BOND (green)
    rgb[(m == 7) & (b != 0)] = [1.00, 0.20, 0.85]   # SYNTH (magenta)
    rgb[(m == 9) & (b != 0)] = [1.00, 0.22, 0.22]   # CLEAVE (bright red)
    rgb[((m == 5) | (m == 6)) & (b != 0)] = [0.55, 0.45, 1.0]  # WIRE/STORE (purple)
    ax.imshow(rgb, interpolation="nearest")
    ax.set_title(f"A. TCLG v1.2 {labels[best_slot]} (effT={best_eff:.2f})\nRed=CLVE Cyn=MEMB Gld=HARV Mag=SYN", color="white", fontsize=8.5)
    ax.set_xlabel("x (torus)", color="#cccccc", fontsize=8)
    ax.set_ylabel("y (photic band at top)", color="#cccccc", fontsize=8)
    ax.tick_params(colors="#aaaaaa", labelsize=7)

    # Panel B: Effective Types across memb_decay=0.5 vs 1.0 (from 64-world sweep)
    ax = axes[1]
    ax.set_facecolor("#161922")
    eff_05 = [w["eff"] for w in sw_sum if w["alive"] and w["m_dec"] == 0.5]
    eff_10 = [w["eff"] for w in sw_sum if w["alive"] and w["m_dec"] == 1.0]
    ax.axhline(4.0, color="#ff6b6b", ls="--", lw=1.2, label="4-monomer ceiling (v1.1)")
    ax.hist(eff_05, bins=12, alpha=0.65, color="#4ecdc4", label=f"memb_dec=0.5 (n={len(eff_05)})")
    ax.hist(eff_10, bins=12, alpha=0.65, color="#f7b731", label=f"memb_dec=1.0 (n={len(eff_10)})")
    ax.set_title("B. Effective Monomer Types (2**H_bits)\nPhase 5 Sweep (p_abiotic=0.0)", color="white", fontsize=9)
    ax.set_xlabel("Effective monomer types", color="#cccccc", fontsize=8)
    ax.set_ylabel("Number of surviving worlds", color="#cccccc", fontsize=8)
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
    ax.set_title("C. Bedau-Packard Mean Activity a(t)\n(v1.2, p_abiotic=0.0, D4 3..16)", color="white", fontsize=9)
    ax.set_xlabel("Phase 5 steps (×1000)", color="#cccccc", fontsize=8)
    ax.set_ylabel("Mean motif age a(t) [slices]", color="#cccccc", fontsize=8)
    ax.legend(fontsize=7.5, facecolor="#1e222e", edgecolor="#444", labelcolor="white")
    ax.tick_params(colors="#aaaaaa", labelsize=7)
    ax.grid(alpha=0.2, color="#666")

    plt.tight_layout()
    out_png = base / "phase5_v12_report.png"
    plt.savefig(out_png, facecolor=fig.get_facecolor())
    print(f"\nSaved {out_png} ({out_png.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
