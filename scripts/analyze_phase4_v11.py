"""Local Termux blind analysis for Phase 4 (TCLG v1.1, STRICT p_abiotic = 0.0).

Analyzes:
  1. 64-world pure p_abiotic=0.0 sweep phase maps & abiogenesis reproducibility (2 seeds/point).
  2. 1M-step deep run (4 CONT + 4 FRESH) & synth_born_exact vs synth_born_err.
  3. Sterile Transplantation Test (strict full criteria + negative control + heritability).
  4. Bedau-Packard vs 10x Fair Neutral Shadow (explicit Class 1 vs adaptive A_new check).
  5. Gray Goo vs Ecosystem diagnosis (HARV/SYNTH/BOND dominance, cluster >=8, MEMB loops, CosDist).
"""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import numpy as np

from scripts.analyze_phase3 import (
    MONOMER_NAMES,
    analyze_ecological_roles,
    extract_canonical_motifs,
    run_bedau_packard,
)

TEMPERATURES = [0.0015, 0.003, 0.006, 0.012]
INFLOWS = [0.15, 0.35, 0.65, 1.00]
AFFINITIES = [0.0, 0.6]


def main() -> None:
    base = Path("runs/phase4_v11")

    # 1. Sweep analysis
    sw_rows: dict[int, list[dict]] = defaultdict(list)
    with (base / "sweep_telemetry.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            sw_rows[int(r["world_id"])].append(r)

    sw_sum = {}
    for wid, rows in sw_rows.items():
        late = [r for r in rows if r["step"] >= 200_000]
        r0 = rows[0]
        bnd = float(np.mean([r["bond_count"] for r in late]))
        fs = float(np.mean([r["flux_synth"] for r in late]))
        fb = float(np.mean([r["flux_bond"] for r in late]))
        ent = float(np.mean([r["bonded_type_entropy"] for r in late]))
        syn_f = float(np.mean([r["synth_fraction"] for r in late]))
        bf = float(np.mean([r["bonded_monomer_fraction"] for r in late]))
        cl4 = float(np.mean([r["n_clusters_ge_4"] for r in late]))
        cl8 = float(np.mean([r["n_clusters_ge_8"] for r in late]))
        alive = (bnd > 30) and (fs > 20)
        sw_sum[wid] = {
            "T": r0["temperature"], "inf": r0["energy_inflow"], "aff": r0["affinity_bias"],
            "rep": r0["rep"], "bnd": bnd, "fs": fs, "fb": fb, "ent": ent,
            "syn_f": syn_f, "bf": bf, "cl4": cl4, "cl8": cl8, "alive": alive,
        }

    print("=" * 110)
    print("1. PHASE 4 v1.1 PURE p_abiotic=0.0 SWEEP (64 worlds = 4T x 4Inf x 2Aff x 2seeds, steps 200k..250k)")
    total_alive = sum(1 for v in sw_sum.values() if v["alive"])
    print(f"Total active EDGE worlds (bnd>30 & fSyn>20 at p_abiotic=0): {total_alive}/64")

    for aff in AFFINITIES:
        print(f"\n--- Phase Map (p_abiotic=0.0, affinity_bias={aff:.1f}) [alive/2, mean Bnd, mean fSyn, mean H_t] ---")
        hdr = f"{'T \\\\ inflow':>11s} | " + " | ".join(f"{inf:^22.2f}" for inf in INFLOWS)
        print(hdr)
        print("-" * len(hdr))
        for temp in TEMPERATURES:
            cells = []
            for inf in INFLOWS:
                pair = [v for v in sw_sum.values() if v["aff"] == aff and v["T"] == temp and v["inf"] == inf]
                n_al = sum(1 for v in pair if v["alive"])
                mb = np.mean([v["bnd"] for v in pair])
                mf = np.mean([v["fs"] for v in pair])
                mh = np.mean([v["ent"] for v in pair])
                cells.append(f"{n_al}/2 B={int(mb):4d} F={int(mf):4d} H={mh:.1f}")
            print(f"{temp:11.4f} | " + " | ".join(f"{c:^22s}" for c in cells))

    # 2. Deep Run (1M steps)
    print("\n" + "=" * 126)
    print("2. PHASE 4 v1.1 DEEP RUN (1,000,000 steps, B=8, STRICT p_abiotic=0.0) — Last 200k avg + Total SYNTH origin")
    dp_rows: dict[int, list[dict]] = defaultdict(list)
    with (base / "phase4_deep_telemetry.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            dp_rows[int(r["slot"])].append(r)

    print(
        f"{'Sl':>2s} {'Label':<11s} {'T':>6s} {'Inf':>4s} {'Aff':>3s} | "
        f"{'Mon':>5s} {'Bnd':>5s} {'BndF':>4s} {'Syn':>5s} {'Cl4':>4s} {'Cl8':>3s} {'H_t':>4s} | "
        f"{'fSyn/5k':>7s} {'fBnd/fS':>7s} {'Exact%':>6s} | {'Tot_Ex':>8s} {'Tot_Er':>6s}"
    )
    print("-" * 126)
    labels = {}
    for s in range(8):
        rows = sorted(dp_rows[s], key=lambda r: r["step"])
        late = [r for r in rows if r["step"] > 800_000]
        r0 = rows[0]
        labels[s] = r0["label"]
        fs_l = float(np.mean([r["flux_synth"] for r in late]))
        fb_l = float(np.mean([r["flux_bond"] for r in late]))
        tot_ex = sum(r["synth_born_exact"] for r in rows)
        tot_er = sum(r["synth_born_err"] for r in rows)
        ex_p = 100.0 * tot_ex / max(1, tot_ex + tot_er)
        print(
            f"{s:2d} {r0['label']:<11s} {r0['temperature']:6.4f} {r0['energy_inflow']:4.2f} {r0['affinity_bias']:3.1f} | "
            f"{np.mean([r['monomer_count'] for r in late]):5.0f} "
            f"{np.mean([r['bond_count'] for r in late]):5.0f} "
            f"{np.mean([r['bonded_monomer_fraction'] for r in late]):4.2f} "
            f"{np.mean([r['synth_count'] for r in late]):5.1f} "
            f"{np.mean([r['n_clusters_ge_4'] for r in late]):4.0f} "
            f"{np.mean([r['n_clusters_ge_8'] for r in late]):3.0f} "
            f"{np.mean([r['bonded_type_entropy'] for r in late]):4.2f} | "
            f"{fs_l:7.0f} {fb_l/max(1.0, fs_l):7.2f} {ex_p:5.1f}% | {tot_ex:8d} {tot_er:6d}"
        )

    # 3. Transplantation Test
    print("\n" + "=" * 126)
    print("3. AUTOMATIC STERILE TRANSPLANTATION TEST (v1.1, p_abiotic=0.0, 50,000 steps)")
    tp = base / "phase4_transplants.json"
    if tp.exists():
        tdata = json.loads(tp.read_text(encoding="utf-8"))
        jmeta = tdata["jobs_meta"]
        hist = tdata["history"]
        h_end = hist[-1]["jobs"]
        h_20k = [h for h in hist if h["step"] == 20_000][0]["jobs"]
        tot_fl = defaultdict(lambda: [0, 0, 0, 0, 0])
        for sn in hist[1:]:
            for j in sn["jobs"]:
                jid = j["job_id"]
                tot_fl[jid][0] += j["flux_synth"]
                tot_fl[jid][1] += j["flux_bond"]
                tot_fl[jid][2] += j["flux_cleave"]
                tot_fl[jid][3] += j["synth_born_exact"]
                tot_fl[jid][4] += j["synth_born_err"]

        n_pass_syn = 0
        n_tot_syn = 0
        n_ctrl_zero = 0
        n_tot_ctrl = 0
        print(
            f"{'J#':>2s} {'Group':<22s} {'Donor':<14s} {'Sz0':>3s} {'Sy0':>3s} | "
            f"{'Mon50k':>6s} {'Bnd50k':>6s} {'Sy50k':>5s} {'Cl2':>3s} {'Cl4':>3s} {'Cl8':>3s} | "
            f"{'fSyn':>6s} {'Ex':>5s} {'Er':>4s} | {'PASS?':>5s}"
        )
        print("-" * 126)
        for m in jmeta:
            jid = m["job_id"]
            e = h_end[jid]
            fl = tot_fl[jid]
            passed = (e["n_cl_ge_2"] >= 3) and (e["synth"] > m["init_synth"]) and (e["monomers"] > m["init_size"] * 2)
            if m["group"].startswith("WITH_SYNTH"):
                n_tot_syn += 1
                if passed: n_pass_syn += 1
            elif m["group"] == "NO_SYNTH_CONTROL":
                n_tot_ctrl += 1
                if fl[0] == 0 and e["monomers"] <= m["init_size"]: n_ctrl_zero += 1
            print(
                f"{jid:2d} {m['group']:<22s} {m['donor_label']:<14s} {m['init_size']:3d} {m['init_synth']:3d} | "
                f"{e['monomers']:6d} {e['bonds']:6d} {e['synth']:5d} {e['n_cl_ge_2']:3d} {e['n_cl_ge_4']:3d} {e['n_cl_ge_8']:3d} | "
                f"{fl[0]:6d} {fl[3]:5d} {fl[4]:4d} | {'YES' if passed else 'NO':>5s}"
            )
        print(f"Summary: WITH_SYNTH full PASS = {n_pass_syn}/{n_tot_syn} | NO_SYNTH negative control clean = {n_ctrl_zero}/{n_tot_ctrl}")

        ha = [m["job_id"] for m in jmeta if m["group"] == "HERITABILITY_A_STRUCT"]
        hb = [m["job_id"] for m in jmeta if m["group"] == "HERITABILITY_B_OTHER"]
        if ha and hb:
            print("\n--- Paired Heritability Check (identical sterile env, p_abiotic=0.0) ---")
            for slbl, sj in [("step=20k", h_20k), ("step=50k", h_end)]:
                for gname, ids in [("Donor A (Struct)", ha), ("Donor B (Other) ", hb)]:
                    mons = [sj[i]["monomers"] for i in ids]
                    syns = [sj[i]["synth"] for i in ids]
                    memb_f = [sj[i]["type_counts"][0] / max(1, sj[i]["monomers"]) for i in ids]
                    anch_f = [sj[i]["type_counts"][1] / max(1, sj[i]["monomers"]) for i in ids]
                    harv_f = [sj[i]["type_counts"][2] / max(1, sj[i]["monomers"]) for i in ids]
                    syn_f = [sj[i]["type_counts"][5] / max(1, sj[i]["monomers"]) for i in ids]
                    bnd_f = [sj[i]["type_counts"][6] / max(1, sj[i]["monomers"]) for i in ids]
                    print(
                        f"  {slbl} {gname}: mon={np.mean(mons):6.1f} syn={np.mean(syns):5.1f} | "
                        f"MEMB={100*np.mean(memb_f):4.1f}±{100*np.std(memb_f):3.1f}% "
                        f"ANCH={100*np.mean(anch_f):4.1f}±{100*np.std(anch_f):3.1f}% "
                        f"HARV={100*np.mean(harv_f):4.1f}% SYNT={100*np.mean(syn_f):4.1f}% BOND={100*np.mean(bnd_f):4.1f}%"
                    )

    # 4. Bedau-Packard vs 10x Neutral Shadow
    print("\n" + "=" * 126)
    print("4. BEDAU-PACKARD vs 10x FAIR NEUTRAL SHADOW (200 slices, motifs 3..16, D4-canonical, STRICT p_abiotic=0.0)")
    sl = np.load(base / "phase4_slices_0_7.npz")
    sm, sb = sl["matter"], sl["bonds"]
    bp_out = {}
    print(
        f"{'Sl':>2s} {'Label':<11s} | {'Div':>5s} | {'a_real':>7s} {'a_shad':>7s} {'dA':>7s} {'Z-scr':>7s} | "
        f"{'Anew_R':>6s} {'Anew_S':>6s} | {'Life50/95/Max (Real vs Shad)':<28s} | {'Class'}"
    )
    print("-" * 126)
    for s in range(8):
        sets = [extract_canonical_motifs(sm[t, s], sb[t, s], 3, 16) for t in range(sm.shape[0])]
        res = run_bedau_packard(sets, n_shadows=10, a_star=5)
        bp_out[s] = res
        if res["z_score"] > 3.0 and res["real_a_new_late"] > res["shadow_a_new_late"]:
            cls_tag = "ADAPTIVE_EXCESS"
        elif res["z_score"] > 3.0:
            cls_tag = "CLASS1_STATIC"
        else:
            cls_tag = "NEUTRAL/DEAD"
        lstr = f"{res['real_life_p50']:.0f}/{res['real_life_p95']:.0f}/{res['real_life_max']} vs {res['shadow_life_p50']:.0f}/{res['shadow_life_p95']:.0f}/{res['shadow_life_max']}"
        print(
            f"{s:2d} {labels[s]:<11s} | {res['mean_div_late']:5.1f} | "
            f"{res['real_mean_a_late']:7.2f} {res['shadow_mean_a_late']:7.2f} "
            f"{res['delta_a_late']:+7.2f} {res['z_score']:+7.2f} | "
            f"{res['real_a_new_late']:6.2f} {res['shadow_a_new_late']:6.2f} | {lstr:<28s} | {cls_tag}"
        )
    (base / "phase4_bp_results.json").write_text(json.dumps(bp_out), encoding="utf-8")

    # 5. Gray Goo vs Ecosystem Diagnosis
    print("\n" + "=" * 126)
    print("5. GRAY GOO vs ECOSYSTEM DIAGNOSIS (Final state at 1.25M / 1.0M, STRICT p_abiotic=0.0)")
    fd = np.load(base / "phase4_deep_final.npz")
    fm, fb = fd["matter"], fd["bonds"]
    print(f"{'Sl':>2s} {'Label':<11s} | {'Poly>=4':>7s} {'Autotr':>6s} {'Parasi':>6s} {'MEMB>=30%':>9s} {'MEMB_Lp':>7s} {'CosDst':>6s} | {'H+S+B%':>6s} | Top-5 Bonded Monomers")
    print("-" * 126)
    for s in range(8):
        eco = analyze_ecological_roles(fm[s], fb[s])
        bm = fm[s][fb[s] != 0]
        nbm = len(bm)
        if nbm > 0:
            hsb = 100.0 * int(np.sum((bm == 4) | (bm == 7) | (bm == 8))) / nbm
            vals, cnts = np.unique(bm, return_counts=True)
            top = ", ".join(f"{MONOMER_NAMES[int(v)]}:{100*c/nbm:.0f}%" for c, v in sorted(zip(cnts, vals), reverse=True)[:5])
        else:
            hsb = 0.0
            top = "(extinct)"
        print(
            f"{s:2d} {labels[s]:<11s} | {eco['n_poly_ge4']:7d} {eco['autotrophs']:6d} "
            f"{eco['parasites']:6d} {eco['memb_rich']:9d} {eco['memb_loops']:7d} {eco['mean_cos_dist']:6.3f} | "
            f"{hsb:5.1f}% | {top}"
        )


if __name__ == "__main__":
    main()
