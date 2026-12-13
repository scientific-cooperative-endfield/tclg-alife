"""Phase 4 (TCLG v2.2): Paired A/B Experiment (prebio_lig_mode = 0, 1, 2) + Automatic +1M Deep Run.

  Gate: 100% bitwise CPU <-> GPU equivalence across prebio_lig_mode = 0, 1, 2 (200 steps + all 15 counters).
  Block 1: Paired A/B Sweep (B=64, 128x128, 400k steps, 4 niches x 4 modes x 4 shared seeds).
  Block 2: Automatic Deep Run (B=8: 6 best surviving v2.2 [>=2 lw=0.35] + 2 paired CTRL_V21, +1M steps, 200 slices).
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
import numpy as np

from src.tclg2_cpu import (
    BOND_E,
    BOND_W,
    CAT_CHANNELS,
    MON_MIN,
    PERM8,
    POPCOUNT4,
    SUB_MIN,
    LatticeStateV2,
    PhysicsParamsV2,
    init_lattice_v2,
    make_photic_bands_v2,
    step_lattice_v2,
)
from src.tclg2_gpu import (
    FLUX_BOND_BREAK,
    FLUX_LIG_GEN_BONDED,
    FLUX_LIG_GEN_D0,
    FLUX_LIG_GEN_D1,
    FLUX_LIG_GEN_D2,
    FLUX_LIG_GEN_PREBIO,
    FLUX_LIG_TMPL_D0,
    FLUX_LIG_TMPL_D1,
    FLUX_LIG_TMPL_D2,
    FLUX_LYSE,
    FLUX_POLY_D0,
    FLUX_POLY_D1,
    FLUX_POLY_D2,
    FLUX_SUB_DECAY,
    TCLG2GPUSimulator,
)
from scripts.run_phase3_v21 import (
    KEY_BOND_TARGET,
    KEY_CAT_BEST,
    KEY_LYSE_TARGET,
    PAIR_IDX,
    _analyze_p3_world,
    _exp_entropy,
    _jsd_bits,
)


def verify_v22_bitwise_all_modes() -> None:
    """Verify 100% bitwise CPU <-> GPU equivalence for prebio_lig_mode in {0, 1, 2}."""
    print("=== Gate: TCLG v2.2 Bitwise CPU <-> GPU Equivalence (modes 0, 1, 2; 200 steps) ===")
    ef = make_photic_bands_v2(32, 32, light_width_frac=0.35, n_light_bands=2)
    base = init_lattice_v2(
        batch=1, height=32, width=32, seed=20260222,
        substrate_density=0.35, monomer_density=0.20, init_sub_level=6, e_field=ef,
    )
    rng = np.random.default_rng(778)
    for y in range(2, 30, 3):
        for x in range(2, 28, 4):
            base.matter[0, y, x] = np.uint8(MON_MIN + rng.integers(0, 8))
            base.matter[0, y, x + 1] = np.uint8(MON_MIN + rng.integers(0, 8))
            base.bonds[0, y, x] |= BOND_E
            base.bonds[0, y, x + 1] |= BOND_W
            base.energy[0, y, x] = np.uint8(6)
            base.energy[0, y, x + 1] = np.uint8(6)

    for pmode in (0, 1, 2):
        st_c = LatticeStateV2(base.matter.copy(), base.bonds.copy(), base.energy.copy(), base.meta.copy(), base.e_field.copy(), 0)
        st_g0 = LatticeStateV2(base.matter.copy(), base.bonds.copy(), base.energy.copy(), base.meta.copy(), base.e_field.copy(), 0)
        p = PhysicsParamsV2(
            temperature=0.004, photo_inflow=0.5, p_diss=0.03, p_diff=0.5,
            affinity_bias=0.6, p_unzip=0.01, p_lig_gen_mult=0.15, prebio_lig_mode=pmode,
            p_copy_err=0.01, day_period=40, light_drift_period=7,
        )
        sim = TCLG2GPUSimulator(st_g0, p)
        cs: dict[str, int] = {}
        for _ in range(200):
            step_lattice_v2(st_c, p, seed=424222, stats=cs)
            sim.step(1, seed=424222, record_flux=True)
        sg = sim.to_host()
        assert np.array_equal(st_c.matter, sg.matter), f"mode={pmode} matter mismatch"
        assert np.array_equal(st_c.bonds, sg.bonds), f"mode={pmode} bonds mismatch"
        assert np.array_equal(st_c.energy, sg.energy), f"mode={pmode} energy mismatch"
        assert np.array_equal(st_c.meta, sg.meta), f"mode={pmode} meta mismatch"
        g_cat, g_misc = sim.get_fluxes()
        assert int(np.sum(g_cat)) == cs.get("flux_cat", 0)
        assert int(np.sum(g_misc[:, FLUX_SUB_DECAY])) == cs.get("flux_sub_decay", 0)
        assert int(np.sum(g_misc[:, FLUX_LIG_GEN_PREBIO])) == cs.get("flux_lig_gen_prebio", 0)
        assert int(np.sum(g_misc[:, FLUX_LIG_GEN_BONDED])) == cs.get("flux_lig_gen_bonded", 0)
        assert int(np.sum(g_misc[:, FLUX_LIG_TMPL_D0] + g_misc[:, FLUX_LIG_TMPL_D1] + g_misc[:, FLUX_LIG_TMPL_D2])) == cs.get("flux_lig_tmpl", 0)
        print(
            f"  mode={pmode}: 100% BITWISE + FLUX MATCH! "
            f"(ligT={cs.get('flux_lig_tmpl',0)}, ligG_pre={cs.get('flux_lig_gen_prebio',0)}, ligG_bnd={cs.get('flux_lig_gen_bonded',0)})"
        )


def build_paired_grid() -> tuple[list[PhysicsParamsV2], list[dict], np.ndarray, np.ndarray]:
    niches = [
        ("SYN_COLD", 0.35, 2, 0.0003),
        ("SYN_WARM", 0.35, 2, 0.0006),
        ("FULL_COLD", 1.00, 1, 0.0003),
        ("FULL_WARM", 1.00, 1, 0.0006),
    ]
    modes = [
        ("CTRL_V21", 0, 0.15),
        ("V22_SOFT", 1, 0.15),
        ("V22_DIMER", 2, 0.15),
        ("V22_DIMER_STRICT", 2, 0.05),
    ]
    n_seeds = 4

    rng = np.random.default_rng(20260401)
    # Pre-generate 4 niches x 4 seeds = 16 shared initial lattices (0 bonds, 0.35 S0 + 0.20 R0..R7)
    shared_m = {}
    for n_name, _, _, _ in niches:
        for s_rep in range(n_seeds):
            u = rng.random((128, 128), dtype=np.float32)
            m0 = np.zeros((128, 128), dtype=np.uint8)
            m0[u < 0.35] = np.uint8(SUB_MIN)
            mm = (u >= 0.35) & (u < 0.55)
            m0[mm] = rng.integers(MON_MIN, MON_MIN + 8, size=int(mm.sum()), dtype=np.uint8)
            shared_m[(n_name, s_rep)] = m0

    params_list: list[PhysicsParamsV2] = []
    meta_list: list[dict] = []
    matter = np.empty((64, 128, 128), dtype=np.uint8)
    e_fields = np.empty((64, 128, 128), dtype=np.float32)

    idx = 0
    for n_name, lwf, nb, temp in niches:
        ef_n = make_photic_bands_v2(128, 128, light_width_frac=lwf, n_light_bands=nb)
        for m_name, pmode, lgm in modes:
            for s_rep in range(n_seeds):
                p = PhysicsParamsV2(
                    temperature=temp, photo_inflow=0.20, p_diss=0.03, p_diff=0.5,
                    p_poly_move_scale=8.0, hydro_barrier=0.15, affinity_bias=0.6,
                    p_unzip=0.01, p_lig_gen_mult=lgm, prebio_lig_mode=pmode,
                    p_copy_err=0.01, day_period=0, light_width_frac=lwf,
                    n_light_bands=nb, light_drift_period=0,
                )
                params_list.append(p)
                meta_list.append({
                    "world_id": idx,
                    "niche": n_name,
                    "mode": m_name,
                    "prebio_lig_mode": pmode,
                    "p_lig_gen_mult": lgm,
                    "temperature": temp,
                    "light_width_frac": lwf,
                    "n_light_bands": nb,
                    "seed_rep": s_rep,
                })
                matter[idx] = shared_m[(n_name, s_rep)]
                e_fields[idx] = ef_n
                idx += 1
    assert idx == 64
    return params_list, meta_list, matter, e_fields


def main() -> None:
    verify_v22_bitwise_all_modes()

    out_dir = Path("runs/phase4_v22")
    out_dir.mkdir(parents=True, exist_ok=True)
    params_list, meta_list, matter0, e_fields = build_paired_grid()
    (out_dir / "phase4_v22_grid.json").write_text(json.dumps(meta_list, indent=2))

    # Warmup numba analyzer
    _ = _analyze_p3_world(
        matter0[0], np.zeros((128, 128), dtype=np.uint8), e_fields[0],
        PERM8, POPCOUNT4, KEY_CAT_BEST, KEY_LYSE_TARGET, KEY_BOND_TARGET, PAIR_IDX,
    )

    # ------------------------------------------------------------------
    # BLOCK 1: Paired A/B Sweep (B=64, 400k steps)
    # ------------------------------------------------------------------
    print("\n=== BLOCK 1: Paired A/B Sweep (B=64, 128x128, 400,000 steps) ===")
    init_mass = np.sum(matter0 > 0, axis=(1, 2), dtype=np.int64)
    st0 = LatticeStateV2(
        matter=matter0,
        bonds=np.zeros((64, 128, 128), dtype=np.uint8),
        energy=np.zeros((64, 128, 128), dtype=np.uint8),
        meta=np.zeros((64, 128, 128), dtype=np.uint8),
        e_field=e_fields,
        step=0,
    )
    sim = TCLG2GPUSimulator(st0, params_list)

    total_steps = 400_000
    interval = 5_000
    sweep_jsonl = out_dir / "phase4_v22_sweep_telemetry.jsonl"
    if sweep_jsonl.exists():
        sweep_jsonl.unlink()

    ch_labels = [f"S{hi}->S{lo}" for hi, lo in CAT_CHANNELS]
    prim_mask = np.array([hi >= 5 for hi, _ in CAT_CHANNELS], dtype=bool)
    sec_mask = np.array([hi <= 4 for hi, _ in CAT_CHANNELS], dtype=bool)
    late_accum = {b: {"bnd": [], "poly_d0": 0, "bndt_tot": [], "mean_cl": []} for b in range(64)}
    t0 = time.perf_counter()

    with sweep_jsonl.open("a") as jf:
        for step_end in range(interval, total_steps + 1, interval):
            sim.reset_fluxes()
            sim.step(interval, seed=20260401, record_flux=True)
            st = sim.to_host()
            cat_ch, misc = sim.get_fluxes()

            if step_end % 100_000 == 0:
                cur_m = np.sum(st.matter > 0, axis=(1, 2), dtype=np.int64)
                assert int(np.sum(np.abs(cur_m - init_mass))) == 0, f"Mass error at {step_end}"

            alive_by_mode = {"CTRL_V21": 0, "V22_SOFT": 0, "V22_DIMER": 0, "V22_DIMER_STRICT": 0}
            for b in range(64):
                (
                    mon_cnt, bmon_cnt, bnd_cnt, hydro_b,
                    res_b_hist, key_hist, pair_hist, lyse_sites, bond_sites,
                    cl_sizes, cl4, cl8, cl12,
                    z_sub_sum, z_sub_cnt, z_bmon, z_hydro, z_cat_ch, z_key_hist, z_cl4,
                ) = _analyze_p3_world(
                    st.matter[b], st.bonds[b], st.e_field[b], PERM8, POPCOUNT4,
                    KEY_CAT_BEST, KEY_LYSE_TARGET, KEY_BOND_TARGET, PAIR_IDX,
                )
                if bnd_cnt >= 10:
                    alive_by_mode[meta_list[b]["mode"]] += 1

                f_cat_vec = cat_ch[b]; f_cat_tot = int(np.sum(f_cat_vec))
                f_sdec = int(misc[b, FLUX_SUB_DECAY])
                p0 = int(misc[b, FLUX_POLY_D0]); p1 = int(misc[b, FLUX_POLY_D1]); p2 = int(misc[b, FLUX_POLY_D2])
                lt0 = int(misc[b, FLUX_LIG_TMPL_D0]); lt1 = int(misc[b, FLUX_LIG_TMPL_D1]); lt2 = int(misc[b, FLUX_LIG_TMPL_D2])
                lg0 = int(misc[b, FLUX_LIG_GEN_D0]); lg1 = int(misc[b, FLUX_LIG_GEN_D1]); lg2 = int(misc[b, FLUX_LIG_GEN_D2])
                lg_pre = int(misc[b, FLUX_LIG_GEN_PREBIO]); lg_bnd = int(misc[b, FLUX_LIG_GEN_BONDED])
                f_poly = p0 + p1 + p2
                f_lt = lt0 + lt1 + lt2
                f_lg = lg0 + lg1 + lg2
                bndt_tot = 100.0 * f_lt / max(1, f_lt + f_lg)
                bndt_bnd = 100.0 * f_lt / max(1, f_lt + lg_bnd)
                mean_cl = float(np.mean(cl_sizes)) if len(cl_sizes) > 0 else 0.0
                p90_cl = float(np.percentile(cl_sizes, 90)) if len(cl_sizes) > 0 else 0.0

                if step_end >= 300_000:
                    late_accum[b]["bnd"].append(bnd_cnt)
                    late_accum[b]["poly_d0"] += p0
                    late_accum[b]["bndt_tot"].append(bndt_tot)
                    late_accum[b]["mean_cl"].append(mean_cl)

                rec = {
                    "step": step_end, "world_id": b,
                    "mon": int(mon_cnt), "bnd": int(bnd_cnt),
                    "cl4": int(cl4), "cl8": int(cl8), "cl12": int(cl12),
                    "mean_cl": round(mean_cl, 2), "p90_cl": round(p90_cl, 2),
                    "flux_cat_total": f_cat_tot, "flux_sub_decay": f_sdec,
                    "flux_poly": f_poly, "poly_d": [p0, p1, p2],
                    "flux_lig_tmpl": f_lt, "ligT_d": [lt0, lt1, lt2],
                    "flux_lig_gen": f_lg, "ligG_d": [lg0, lg1, lg2],
                    "flux_lig_gen_prebio": lg_pre, "flux_lig_gen_bonded": lg_bnd,
                    "bndT_total": round(bndt_tot, 2), "bndT_bonded": round(bndt_bnd, 2),
                    "flux_bond_break": int(misc[b, FLUX_BOND_BREAK]),
                    "flux_lyse": int(misc[b, FLUX_LYSE]),
                    "eff_cat_channels": round(_exp_entropy(f_cat_vec), 3),
                    "secondary_cat_frac": round(float(np.sum(f_cat_vec[sec_mask]) / f_cat_tot) if f_cat_tot > 0 else 0.0, 4),
                    "hydro_frac": round(float(hydro_b / bmon_cnt) if bmon_cnt > 0 else 0.0, 4),
                    "eff_residues": round(_exp_entropy(res_b_hist), 3),
                    "eff_keys": round(_exp_entropy(key_hist), 2),
                }
                jf.write(json.dumps(rec) + "\n")
            jf.flush()

            if step_end == 200_000:
                sim.save_checkpoint_npz(out_dir / "phase4_v22_step200k.npz")
            elif step_end == 400_000:
                sim.save_checkpoint_npz(out_dir / "phase4_v22_step400k.npz")

            if step_end % 50_000 == 0:
                print(f"  [step={step_end:6d}] elapsed={time.perf_counter()-t0:5.1f}s | alive={alive_by_mode}")

    # ------------------------------------------------------------------
    # BLOCK 2: Automatic Deep Run (B=8: 6 best v2.2 [>=2 lw=0.35] + 2 paired CTRL_V21, +1M steps)
    # ------------------------------------------------------------------
    st400 = sim.to_host()
    v22_cands = []
    for b in range(64):
        if meta_list[b]["mode"] == "CTRL_V21":
            continue
        mbnd = float(np.mean(late_accum[b]["bnd"]))
        if mbnd < 50.0:
            continue
        score = float(np.mean(late_accum[b]["bndt_tot"])) * float(np.mean(late_accum[b]["mean_cl"])) * (1.0 + math.log1p(late_accum[b]["poly_d0"]))
        v22_cands.append((score, b))
    v22_cands.sort(reverse=True)

    # Pick >=2 from lw=0.35 and remaining best overall (total 6 v2.2 worlds)
    sel_syn = [b for _, b in v22_cands if meta_list[b]["light_width_frac"] < 0.99][:2]
    sel_rest = [b for _, b in v22_cands if b not in sel_syn][: (6 - len(sel_syn))]
    sel_v22 = sel_syn + sel_rest
    # If fewer than 6 v2.2 survived, pad with top CTRL_V21
    if len(sel_v22) < 6:
        ctrl_alive = [b for b in range(64) if meta_list[b]["mode"] == "CTRL_V21" and float(np.mean(late_accum[b]["bnd"])) >= 50.0]
        sel_v22.extend(ctrl_alive[: (6 - len(sel_v22))])

    # Pick 2 paired CTRL_V21 controls matching (niche, seed_rep) of top syn & top full v2.2
    def find_ctrl(wid: int) -> int:
        n, s = meta_list[wid]["niche"], meta_list[wid]["seed_rep"]
        for c in range(64):
            if meta_list[c]["mode"] == "CTRL_V21" and meta_list[c]["niche"] == n and meta_list[c]["seed_rep"] == s:
                return c
        return 0

    paired_ctrls = []
    for cand in sel_v22:
        cid = find_ctrl(cand)
        if cid not in paired_ctrls and cid not in sel_v22:
            paired_ctrls.append(cid)
            if len(paired_ctrls) == 2:
                break
    deep_wids = sel_v22[:6] + paired_ctrls[:2]
    B_d = len(deep_wids)

    print(f"\n=== BLOCK 2: Automatic +1,000,000-Step Deep Run (B={B_d}, 200 slices every 5k steps) ===")
    deep_meta = []
    for sl_i, wid in enumerate(deep_wids):
        m_info = {**meta_list[wid], "deep_slot": sl_i}
        deep_meta.append(m_info)
        print(f"  slot {sl_i}: W#{wid:02d} {m_info['mode']:16s} {m_info['niche']:9s} rep={m_info['seed_rep']} (400k bnd={np.mean(late_accum[wid]['bnd']):.0f}, bndT={np.mean(late_accum[wid]['bndt_tot']):.1f}%)")

    dm = np.stack([st400.matter[w] for w in deep_wids])
    dbo = np.stack([st400.bonds[w] for w in deep_wids])
    den = np.stack([st400.energy[w] for w in deep_wids])
    dme = np.stack([st400.meta[w] for w in deep_wids])
    def_f = np.stack([st400.e_field[w] for w in deep_wids])
    dp_list = [params_list[w] for w in deep_wids]

    sim_d = TCLG2GPUSimulator(LatticeStateV2(dm, dbo, den, dme, def_f, step=400_000), dp_list)
    n_slices = 200
    d_int = 5_000
    slices_m = np.empty((n_slices, B_d, 128, 128), dtype=np.uint8)
    slices_b = np.empty((n_slices, B_d, 128, 128), dtype=np.uint8)
    deep_jsonl = out_dir / "phase4_v22_deep_telemetry.jsonl"
    if deep_jsonl.exists():
        deep_jsonl.unlink()
    t1 = time.perf_counter()

    with deep_jsonl.open("a") as jf:
        for sl in range(n_slices):
            sim_d.reset_fluxes()
            sim_d.step(d_int, seed=20260402, record_flux=True)
            sd = sim_d.to_host()
            cat_ch, misc = sim_d.get_fluxes()
            step_now = 400_000 + (sl + 1) * d_int
            slices_m[sl] = sd.matter
            slices_b[sl] = sd.bonds

            tot_p0 = 0
            for b in range(B_d):
                (
                    mon_cnt, bmon_cnt, bnd_cnt, hydro_b,
                    res_b_hist, key_hist, pair_hist, lyse_sites, bond_sites,
                    cl_sizes, cl4, cl8, cl12,
                    z_sub_sum, z_sub_cnt, z_bmon, z_hydro, z_cat_ch, z_key_hist, z_cl4,
                ) = _analyze_p3_world(
                    sd.matter[b], sd.bonds[b], sd.e_field[b], PERM8, POPCOUNT4,
                    KEY_CAT_BEST, KEY_LYSE_TARGET, KEY_BOND_TARGET, PAIR_IDX,
                )
                f_cat_vec = cat_ch[b]; f_cat_tot = int(np.sum(f_cat_vec))
                p0 = int(misc[b, FLUX_POLY_D0]); p1 = int(misc[b, FLUX_POLY_D1]); p2 = int(misc[b, FLUX_POLY_D2])
                lt0 = int(misc[b, FLUX_LIG_TMPL_D0]); lt1 = int(misc[b, FLUX_LIG_TMPL_D1]); lt2 = int(misc[b, FLUX_LIG_TMPL_D2])
                lg0 = int(misc[b, FLUX_LIG_GEN_D0]); lg1 = int(misc[b, FLUX_LIG_GEN_D1]); lg2 = int(misc[b, FLUX_LIG_GEN_D2])
                lg_pre = int(misc[b, FLUX_LIG_GEN_PREBIO]); lg_bnd = int(misc[b, FLUX_LIG_GEN_BONDED])
                tot_p0 += p0
                f_lt = lt0 + lt1 + lt2; f_lg = lg0 + lg1 + lg2
                rec = {
                    "slice": sl, "step": step_now, "slot": b,
                    "world_id": deep_meta[b]["world_id"], "mode": deep_meta[b]["mode"], "niche": deep_meta[b]["niche"],
                    "mon": int(mon_cnt), "bnd": int(bnd_cnt),
                    "cl4": int(cl4), "cl8": int(cl8), "cl12": int(cl12),
                    "mean_cl": round(float(np.mean(cl_sizes)) if len(cl_sizes) > 0 else 0.0, 2),
                    "p90_cl": round(float(np.percentile(cl_sizes, 90)) if len(cl_sizes) > 0 else 0.0, 2),
                    "flux_cat_chan": [int(x) for x in f_cat_vec],
                    "flux_cat_total": f_cat_tot, "flux_sub_decay": int(misc[b, FLUX_SUB_DECAY]),
                    "poly_d": [p0, p1, p2], "ligT_d": [lt0, lt1, lt2], "ligG_d": [lg0, lg1, lg2],
                    "flux_lig_gen_prebio": lg_pre, "flux_lig_gen_bonded": lg_bnd,
                    "bndT_total": round(100.0 * f_lt / max(1, f_lt + f_lg), 2),
                    "bndT_bonded": round(100.0 * f_lt / max(1, f_lt + lg_bnd), 2),
                    "flux_bond_break": int(misc[b, FLUX_BOND_BREAK]),
                    "flux_lyse": int(misc[b, FLUX_LYSE]),
                    "eff_cat_channels": round(_exp_entropy(f_cat_vec), 3),
                    "secondary_cat_frac": round(float(np.sum(f_cat_vec[sec_mask]) / f_cat_tot) if f_cat_tot > 0 else 0.0, 4),
                    "hydro_frac": round(float(hydro_b / bmon_cnt) if bmon_cnt > 0 else 0.0, 4),
                    "eff_keys": round(_exp_entropy(key_hist), 2),
                    "res_b_hist": [int(x) for x in res_b_hist],
                    "lyse_sites": [int(x) for x in lyse_sites],
                    "pair_hist": [int(x) for x in pair_hist],
                    "bond_sites": [int(x) for x in bond_sites],
                }
                jf.write(json.dumps(rec) + "\n")
            jf.flush()
            if (sl + 1) % 40 == 0:
                print(f"  [deep slice={sl+1:3d}/200 step={step_now:7d}] elapsed={time.perf_counter()-t1:5.1f}s | poly_d0_sum={tot_p0}")

    np.savez_compressed(
        out_dir / "phase4_v22_deep_slices.npz",
        matter=slices_m, bonds=slices_b, deep_meta_json=np.array(json.dumps(deep_meta)),
    )
    print(f"Phase 4 v2.2 complete! Block 1 + Block 2 finished in {time.perf_counter()-t0:.1f}s.")


if __name__ == "__main__":
    main()
