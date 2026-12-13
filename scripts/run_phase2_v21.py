"""Phase 2 (TCLG v2.1): GPU Bitwise Equivalence Gate + 64-World 400k-Step Abiogenesis Sweep.

Strictly at p_abiotic=0.0, bg_inflow_ratio=0.0, ALL DECAY=1.0, 0 initial covalent bonds,
starting from S0 substrates (0.35) + uniform R0..R7 (0.20).

Grid (4 x 2 x 2 x 2 x 2 = 64 worlds, B=64, H=128, W=128):
  - temperature:      [0.0003, 0.0006, 0.0012, 0.0024]
  - light_width_frac: [0.35 (n_light_bands=2), 1.00 (n_light_bands=1)]
  - photo_inflow:     [0.04, 0.20]
  - p_copy_err:       [0.005, 0.015]
  - seed_rep:         [0, 1]

Fixed: p_lig_gen_mult=0.15, p_unzip=0.01, affinity_bias=0.6, day_period=0, light_drift_period=0.
Checkpoints: 200k and 400k (.npz).
Telemetry: every 5,000 steps to runs/phase2_v21/phase2_v21_telemetry.jsonl (including d=0/1/2 breakdown).
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
import numpy as np
import numba

from src.tclg2_cpu import (
    BOND_E,
    BOND_W,
    CAT_CHANNELS,
    LOCK_BOND,
    LOCK_LIG,
    LOCK_LYSE,
    LOCK_POLY,
    MON_MIN,
    PERM8,
    POPCOUNT4,
    POPCOUNT8,
    SUB_MAX,
    SUB_MIN,
    LatticeStateV2,
    PhysicsParamsV2,
    init_lattice_v2,
    make_photic_bands_v2,
    step_lattice_v2,
)
from src.tclg2_gpu import (
    CAT_LOCK_ARR,
    FLUX_BOND_BREAK,
    FLUX_LIG_GEN_D0,
    FLUX_LIG_GEN_D1,
    FLUX_LIG_GEN_D2,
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

# Role lookup tables for v2.1 (POLY/LIG: d<=2, CAT: d<=1, BOND/LYSE: strict d==0)
KEY_IS_POLY = (POPCOUNT8[np.arange(256, dtype=np.uint8) ^ np.uint8(LOCK_POLY)] <= 2).astype(np.uint8)
KEY_IS_LIG = (POPCOUNT8[np.arange(256, dtype=np.uint8) ^ np.uint8(LOCK_LIG)] <= 2).astype(np.uint8)
KEY_CAT_BEST = np.full(256, -1, dtype=np.int8)
for _k in range(256):
    _best_d = 2
    _best_ch = -1
    for _ch in range(15):
        _d = int(POPCOUNT8[_k ^ int(CAT_LOCK_ARR[_ch])])
        if _d < _best_d:
            _best_d = _d
            _best_ch = _ch
    KEY_CAT_BEST[_k] = _best_ch

KEY_IS_CAT = (KEY_CAT_BEST >= 0).astype(np.uint8)
KEY_IS_LYSE = np.zeros(256, dtype=np.uint8)
for _k in range(256):
    for _r in range(8):
        if int(POPCOUNT8[_k ^ int(LOCK_LYSE[_r])]) == 0:
            KEY_IS_LYSE[_k] = 1
            break

KEY_IS_BOND = np.zeros(256, dtype=np.uint8)
for _k in range(256):
    _hit = False
    for _r1 in range(8):
        for _r2 in range(_r1, 8):
            if int(POPCOUNT8[_k ^ int(LOCK_BOND[_r1, _r2])]) == 0:
                _hit = True
                break
        if _hit:
            break
    KEY_IS_BOND[_k] = 1 if _hit else 0


@numba.njit
def _analyze_world_fast(
    matter, bonds, e_field, perm8, pop4,
    key_is_poly, key_is_lig, key_is_cat, key_is_bond, key_is_lyse, key_cat_best,
):
    H, W = matter.shape
    mon_cnt = 0
    bonded_mon_cnt = 0
    bond_deg_sum = 0
    hydro_bonded = 0
    sub_hist = np.zeros(7, dtype=np.int32)
    res_bonded_hist = np.zeros(8, dtype=np.int32)
    key_hist = np.zeros(256, dtype=np.int32)

    role_poly = 0; role_lig = 0; role_cat = 0; role_bond = 0; role_lyse = 0
    z_sub_sum = np.zeros(2, dtype=np.int64)
    z_sub_cnt = np.zeros(2, dtype=np.int32)
    z_bmon = np.zeros(2, dtype=np.int32)
    z_hydro = np.zeros(2, dtype=np.int32)
    z_cat_ch = np.zeros((2, 15), dtype=np.int32)

    dy_arr = np.array([-1, 0, 1, 0], dtype=np.int32)
    dx_arr = np.array([0, 1, 0, -1], dtype=np.int32)

    for y in range(H):
        for x in range(W):
            m = matter[y, x]
            z = 1 if e_field[y, x] > 0.5 else 0
            if m >= SUB_MIN and m <= SUB_MAX:
                k = m - SUB_MIN
                sub_hist[k] += 1
                z_sub_sum[z] += k
                z_sub_cnt[z] += 1
            elif m >= MON_MIN:
                mon_cnt += 1
                b = bonds[y, x]
                if b != 0:
                    bonded_mon_cnt += 1
                    bond_deg_sum += int(pop4[b])
                    r_c = m - MON_MIN
                    res_bonded_hist[r_c] += 1
                    is_h = r_c & 1
                    hydro_bonded += is_h
                    z_bmon[z] += 1
                    z_hydro[z] += is_h

                    for d_cp in range(4):
                        bit = 1 << d_cp
                        if (b & bit) != 0:
                            ny = (y + dy_arr[d_cp]) % H
                            nx = (x + dx_arr[d_cp]) % W
                            mp = matter[ny, nx]
                            r_p = (mp - MON_MIN) if mp >= MON_MIN else 0
                            other = b & (~bit) & 0x0F
                            pc = pop4[other]
                            if pc == 0:
                                geo = 0
                            elif pc >= 2:
                                geo = 3
                            else:
                                opp_bit = 1 << ((d_cp + 2) & 3)
                                geo = 1 if other == opp_bit else 2
                            k_val = perm8[(r_c << 5) | (r_p << 2) | geo]
                            key_hist[k_val] += 1
                            role_poly += key_is_poly[k_val]
                            role_lig += key_is_lig[k_val]
                            role_cat += key_is_cat[k_val]
                            role_bond += key_is_bond[k_val]
                            role_lyse += key_is_lyse[k_val]
                            ch = key_cat_best[k_val]
                            if ch >= 0:
                                z_cat_ch[z, ch] += 1

    visited = np.zeros((H, W), dtype=np.uint8)
    qy = np.empty(H * W, dtype=np.int32)
    qx = np.empty(H * W, dtype=np.int32)
    cl_sizes = np.empty(H * W, dtype=np.int32)
    n_cl = 0; cl4 = 0; cl8 = 0; cl12 = 0
    z_cl4 = np.zeros(2, dtype=np.int32)

    for y in range(H):
        for x in range(W):
            if bonds[y, x] != 0 and visited[y, x] == 0:
                visited[y, x] = 1
                head = 0; tail = 0
                qy[tail] = y; qx[tail] = x; tail += 1
                lit_cells = 0
                while head < tail:
                    cy = qy[head]; cx = qx[head]; head += 1
                    if e_field[cy, cx] > 0.5:
                        lit_cells += 1
                    cb = bonds[cy, cx]
                    for d in range(4):
                        if (cb & (1 << d)) != 0:
                            ny = (cy + dy_arr[d]) % H
                            nx = (cx + dx_arr[d]) % W
                            if visited[ny, nx] == 0:
                                visited[ny, nx] = 1
                                qy[tail] = ny; qx[tail] = nx; tail += 1
                sz = tail
                cl_sizes[n_cl] = sz
                n_cl += 1
                if sz >= 4:
                    cl4 += 1
                    if lit_cells * 2 >= sz:
                        z_cl4[1] += 1
                    else:
                        z_cl4[0] += 1
                if sz >= 8:
                    cl8 += 1
                if sz >= 12:
                    cl12 += 1

    return (
        mon_cnt, bonded_mon_cnt, bond_deg_sum // 2, hydro_bonded,
        sub_hist, res_bonded_hist, key_hist,
        role_poly, role_lig, role_cat, role_bond, role_lyse,
        cl_sizes[:n_cl], cl4, cl8, cl12,
        z_sub_sum, z_sub_cnt, z_bmon, z_hydro, z_cat_ch, z_cl4,
    )


def _exp_entropy(counts: np.ndarray) -> float:
    tot = int(np.sum(counts))
    if tot <= 0:
        return 0.0
    p = counts[counts > 0].astype(np.float64) / tot
    return float(math.exp(-float(np.sum(p * np.log(p)))))


def verify_v21_bitwise_cpu_gpu() -> None:
    """Hard gate: 100% bitwise CPU <-> GPU equivalence on v2.1 (B=4, 32x32, 200 steps)."""
    print("=== Gate: TCLG v2.1 Bitwise CPU <-> GPU Equivalence (B=4, 32x32, 200 steps) ===")
    ef = make_photic_bands_v2(32, 32, light_width_frac=0.35, n_light_bands=2)
    st_cpu = init_lattice_v2(
        batch=4, height=32, width=32, seed=20260211,
        substrate_density=0.35, monomer_density=0.20, init_sub_level=6, e_field=ef,
    )
    rng = np.random.default_rng(777)
    for b in range(4):
        for y in range(2, 30, 3):
            for x in range(2, 28, 4):
                st_cpu.matter[b, y, x] = np.uint8(MON_MIN + rng.integers(0, 8))
                st_cpu.matter[b, y, x + 1] = np.uint8(MON_MIN + rng.integers(0, 8))
                st_cpu.bonds[b, y, x] |= BOND_E
                st_cpu.bonds[b, y, x + 1] |= BOND_W
                st_cpu.energy[b, y, x] = np.uint8(6)
                st_cpu.energy[b, y, x + 1] = np.uint8(6)

    params = PhysicsParamsV2(
        temperature=0.004, photo_inflow=0.5, p_diss=0.03, p_diff=0.5,
        affinity_bias=0.6, p_unzip=0.01, p_lig_gen_mult=0.15, p_copy_err=0.015,
        day_period=40, light_drift_period=7,
    )
    st_gpu0 = LatticeStateV2(
        st_cpu.matter.copy(), st_cpu.bonds.copy(), st_cpu.energy.copy(),
        st_cpu.meta.copy(), st_cpu.e_field.copy(), 0,
    )
    sim = TCLG2GPUSimulator(st_gpu0, params)
    cpu_stats: dict[str, int] = {}
    for s in range(1, 201):
        step_lattice_v2(st_cpu, params, seed=424242, stats=cpu_stats)
        sim.step(1, seed=424242, record_flux=True)
        if s in (1, 50, 200):
            sg = sim.to_host()
            assert np.array_equal(st_cpu.matter, sg.matter), f"matter mismatch at {s}"
            assert np.array_equal(st_cpu.bonds, sg.bonds), f"bonds mismatch at {s}"
            assert np.array_equal(st_cpu.energy, sg.energy), f"energy mismatch at {s}"
            assert np.array_equal(st_cpu.meta, sg.meta), f"meta mismatch at {s}"

    g_cat, g_misc = sim.get_fluxes()
    assert int(np.sum(g_cat)) == cpu_stats.get("flux_cat", 0)
    assert int(np.sum(g_misc[:, FLUX_SUB_DECAY])) == cpu_stats.get("flux_sub_decay", 0)
    assert int(np.sum(g_misc[:, FLUX_POLY_D0])) == cpu_stats.get("flux_poly_d0", 0)
    assert int(np.sum(g_misc[:, FLUX_POLY_D1])) == cpu_stats.get("flux_poly_d1", 0)
    assert int(np.sum(g_misc[:, FLUX_POLY_D2])) == cpu_stats.get("flux_poly_d2", 0)
    assert int(np.sum(g_misc[:, FLUX_LIG_TMPL_D0])) == cpu_stats.get("flux_lig_tmpl_d0", 0)
    assert int(np.sum(g_misc[:, FLUX_LIG_TMPL_D1])) == cpu_stats.get("flux_lig_tmpl_d1", 0)
    assert int(np.sum(g_misc[:, FLUX_LIG_TMPL_D2])) == cpu_stats.get("flux_lig_tmpl_d2", 0)
    assert int(np.sum(g_misc[:, FLUX_LIG_GEN_D0])) == cpu_stats.get("flux_lig_gen_d0", 0)
    assert int(np.sum(g_misc[:, FLUX_LIG_GEN_D1])) == cpu_stats.get("flux_lig_gen_d1", 0)
    assert int(np.sum(g_misc[:, FLUX_LIG_GEN_D2])) == cpu_stats.get("flux_lig_gen_d2", 0)
    assert int(np.sum(g_misc[:, FLUX_BOND_BREAK])) == cpu_stats.get("flux_cleave_bond", 0)
    assert int(np.sum(g_misc[:, FLUX_LYSE])) == cpu_stats.get("flux_lyse", 0)
    print(
        f"  PASSED 100% BITWISE + ALL 13 FLUX COUNTERS! "
        f"(cat={cpu_stats.get('flux_cat',0)}, poly={cpu_stats.get('flux_poly',0)} "
        f"[d0={cpu_stats.get('flux_poly_d0',0)}/d1={cpu_stats.get('flux_poly_d1',0)}/d2={cpu_stats.get('flux_poly_d2',0)}], "
        f"ligT={cpu_stats.get('flux_lig_tmpl',0)}, ligG={cpu_stats.get('flux_lig_gen',0)}, lyse={cpu_stats.get('flux_lyse',0)})"
    )


def build_grid_v21() -> tuple[list[PhysicsParamsV2], list[dict], np.ndarray]:
    temps = [0.0003, 0.0006, 0.0012, 0.0024]
    light_specs = [(0.35, 2), (1.00, 1)]
    photos = [0.04, 0.20]
    copy_errs = [0.005, 0.015]
    seeds = [0, 1]

    params_list: list[PhysicsParamsV2] = []
    meta_list: list[dict] = []
    e_fields = np.empty((64, 128, 128), dtype=np.float32)

    idx = 0
    for temp in temps:
        for lwf, nbands in light_specs:
            for photo in photos:
                for pce in copy_errs:
                    for rep in seeds:
                        p = PhysicsParamsV2(
                            temperature=temp,
                            photo_inflow=photo,
                            p_diss=0.03,
                            p_diff=0.5,
                            p_poly_move_scale=8.0,
                            hydro_barrier=0.15,
                            affinity_bias=0.6,
                            p_unzip=0.01,
                            p_lig_gen_mult=0.15,
                            p_copy_err=pce,
                            day_period=0,
                            light_width_frac=lwf,
                            n_light_bands=nbands,
                            light_drift_period=0,
                        )
                        params_list.append(p)
                        meta_list.append(
                            {
                                "world_id": idx,
                                "temperature": temp,
                                "light_width_frac": lwf,
                                "n_light_bands": nbands,
                                "photo_inflow": photo,
                                "p_copy_err": pce,
                                "seed_rep": rep,
                            }
                        )
                        e_fields[idx] = make_photic_bands_v2(128, 128, light_width_frac=lwf, n_light_bands=nbands)
                        idx += 1
    assert idx == 64
    return params_list, meta_list, e_fields


def main() -> None:
    verify_v21_bitwise_cpu_gpu()

    out_dir = Path("runs/phase2_v21")
    out_dir.mkdir(parents=True, exist_ok=True)
    params_list, meta_list, e_fields = build_grid_v21()
    (out_dir / "phase2_v21_grid.json").write_text(json.dumps(meta_list, indent=2))

    # Initialize 64 worlds with 0 bonds: 0.35 S0 + 0.20 uniform R0..R7
    rng = np.random.default_rng(20260221)
    matter = np.zeros((64, 128, 128), dtype=np.uint8)
    u = rng.random((64, 128, 128), dtype=np.float32)
    matter[u < 0.35] = np.uint8(SUB_MIN)
    mon_mask = (u >= 0.35) & (u < 0.55)
    matter[mon_mask] = rng.integers(MON_MIN, MON_MIN + 8, size=int(mon_mask.sum()), dtype=np.uint8)

    init_mass = np.sum(matter > 0, axis=(1, 2), dtype=np.int64)
    state0 = LatticeStateV2(
        matter=matter,
        bonds=np.zeros((64, 128, 128), dtype=np.uint8),
        energy=np.zeros((64, 128, 128), dtype=np.uint8),
        meta=np.zeros((64, 128, 128), dtype=np.uint8),
        e_field=e_fields,
        step=0,
    )
    sim = TCLG2GPUSimulator(state0, params_list)

    # Warmup numba CPU analyzer
    _ = _analyze_world_fast(
        state0.matter[0], state0.bonds[0], state0.e_field[0],
        PERM8, POPCOUNT4, KEY_IS_POLY, KEY_IS_LIG, KEY_IS_CAT, KEY_IS_BOND, KEY_IS_LYSE, KEY_CAT_BEST,
    )

    total_steps = 400_000
    interval = 5_000
    ckpt_steps = {200_000: "phase2_v21_step200k.npz", 400_000: "phase2_v21_final.npz"}
    jsonl_path = out_dir / "phase2_v21_telemetry.jsonl"
    if jsonl_path.exists():
        jsonl_path.unlink()

    ch_labels = [f"S{hi}->S{lo}" for hi, lo in CAT_CHANNELS]
    prim_mask = np.array([hi >= 5 for hi, _ in CAT_CHANNELS], dtype=bool)
    sec_mask = np.array([hi <= 4 for hi, _ in CAT_CHANNELS], dtype=bool)

    t_start = time.perf_counter()
    print(f"\nStarting TCLG v2.1 Phase 2 sweep: B=64, 128x128, {total_steps} steps...")

    with jsonl_path.open("a") as jf:
        for step_end in range(interval, total_steps + 1, interval):
            sim.reset_fluxes()
            sim.step(interval, seed=20260221, record_flux=True)
            st = sim.to_host()
            cat_ch, misc = sim.get_fluxes()

            if step_end % 50_000 == 0:
                cur_mass = np.sum(st.matter > 0, axis=(1, 2), dtype=np.int64)
                assert int(np.sum(np.abs(cur_mass - init_mass))) == 0, f"Mass error at step {step_end}!"

            alive_worlds = 0
            poly_worlds = 0
            tot_p0 = 0; tot_p1 = 0; tot_p2 = 0
            for b in range(64):
                (
                    mon_cnt, bmon_cnt, bnd_cnt, hydro_b,
                    sub_hist, res_b_hist, key_hist,
                    r_poly, r_lig, r_cat, r_bond, r_lyse,
                    cl_sizes, cl4, cl8, cl12,
                    z_sub_sum, z_sub_cnt, z_bmon, z_hydro, z_cat_ch, z_cl4,
                ) = _analyze_world_fast(
                    st.matter[b], st.bonds[b], st.e_field[b],
                    PERM8, POPCOUNT4, KEY_IS_POLY, KEY_IS_LIG, KEY_IS_CAT, KEY_IS_BOND, KEY_IS_LYSE, KEY_CAT_BEST,
                )

                f_cat_vec = cat_ch[b]
                f_cat_tot = int(np.sum(f_cat_vec))
                f_sdec = int(misc[b, FLUX_SUB_DECAY])
                p0 = int(misc[b, FLUX_POLY_D0]); p1 = int(misc[b, FLUX_POLY_D1]); p2 = int(misc[b, FLUX_POLY_D2])
                lt0 = int(misc[b, FLUX_LIG_TMPL_D0]); lt1 = int(misc[b, FLUX_LIG_TMPL_D1]); lt2 = int(misc[b, FLUX_LIG_TMPL_D2])
                lg0 = int(misc[b, FLUX_LIG_GEN_D0]); lg1 = int(misc[b, FLUX_LIG_GEN_D1]); lg2 = int(misc[b, FLUX_LIG_GEN_D2])
                f_poly = p0 + p1 + p2
                f_lt = lt0 + lt1 + lt2
                f_lg = lg0 + lg1 + lg2
                f_brk = int(misc[b, FLUX_BOND_BREAK])
                f_lyse = int(misc[b, FLUX_LYSE])

                if bnd_cnt >= 10:
                    alive_worlds += 1
                if f_poly > 0:
                    poly_worlds += 1
                tot_p0 += p0; tot_p1 += p1; tot_p2 += p2

                bndt = 100.0 * f_lt / max(1, f_lt + f_lg)
                active_ch = int(np.sum(f_cat_vec > max(0, int(0.01 * f_cat_tot)))) if f_cat_tot > 0 else 0
                eff_ch = _exp_entropy(f_cat_vec)
                prim_frac = float(np.sum(f_cat_vec[prim_mask]) / f_cat_tot) if f_cat_tot > 0 else 0.0
                sec_frac = float(np.sum(f_cat_vec[sec_mask]) / f_cat_tot) if f_cat_tot > 0 else 0.0

                top3 = []
                if f_cat_tot > 0:
                    order = np.argsort(-f_cat_vec)[:3]
                    for ci in order:
                        if f_cat_vec[ci] > 0:
                            top3.append([ch_labels[int(ci)], round(float(f_cat_vec[ci]) / f_cat_tot, 4)])

                mean_cl = float(np.mean(cl_sizes)) if len(cl_sizes) > 0 else 0.0
                p90_cl = float(np.percentile(cl_sizes, 90)) if len(cl_sizes) > 0 else 0.0
                uniq_k = int(np.sum(key_hist > 0))
                eff_k = _exp_entropy(key_hist)
                eff_r = _exp_entropy(res_b_hist)
                hydro_f = float(hydro_b / bmon_cnt) if bmon_cnt > 0 else 0.0
                bmon_f = float(bmon_cnt / mon_cnt) if mon_cnt > 0 else 0.0

                sub_tot = int(np.sum(sub_hist))
                sub_dist = [round(int(sub_hist[k]) / max(1, sub_tot), 4) for k in range(7)]

                rec = {
                    "step": step_end,
                    "world_id": b,
                    "monomer_count": int(mon_cnt),
                    "bond_count": int(bnd_cnt),
                    "bonded_monomer_fraction": round(bmon_f, 4),
                    "cl4_count": int(cl4),
                    "cl8_count": int(cl8),
                    "cl12_count": int(cl12),
                    "mean_cl_size": round(mean_cl, 2),
                    "p90_cl_size": round(p90_cl, 2),
                    "flux_cat_total": f_cat_tot,
                    "flux_sub_decay": f_sdec,
                    "flux_poly": f_poly,
                    "poly_d": [p0, p1, p2],
                    "flux_lig_tmpl": f_lt,
                    "ligT_d": [lt0, lt1, lt2],
                    "flux_lig_gen": f_lg,
                    "ligG_d": [lg0, lg1, lg2],
                    "bndT_pct": round(bndt, 2),
                    "flux_bond_break": f_brk,
                    "flux_lyse": f_lyse,
                    "active_cat_channels": active_ch,
                    "eff_cat_channels": round(eff_ch, 3),
                    "primary_cat_frac": round(prim_frac, 4),
                    "secondary_cat_frac": round(sec_frac, 4),
                    "top3_channels": top3,
                    "sub_dist": sub_dist,
                    "eff_residues": round(eff_r, 3),
                    "hydro_frac": round(hydro_f, 4),
                    "unique_fold_keys": uniq_k,
                    "eff_fold_keys": round(eff_k, 2),
                    "role_coverage": {
                        "poly": int(r_poly), "lig": int(r_lig), "cat": int(r_cat),
                        "bond": int(r_bond), "lyse": int(r_lyse),
                    },
                }

                if meta_list[b]["light_width_frac"] < 0.99:
                    lead_l = ch_labels[int(np.argmax(z_cat_ch[1]))] if int(np.sum(z_cat_ch[1])) > 0 else "none"
                    lead_d = ch_labels[int(np.argmax(z_cat_ch[0]))] if int(np.sum(z_cat_ch[0])) > 0 else "none"
                    rec["zonal"] = {
                        "light_cl4": int(z_cl4[1]), "dark_cl4": int(z_cl4[0]),
                        "light_mean_S": round(float(z_sub_sum[1]) / max(1, int(z_sub_cnt[1])), 3),
                        "dark_mean_S": round(float(z_sub_sum[0]) / max(1, int(z_sub_cnt[0])), 3),
                        "light_hydro": round(float(z_hydro[1]) / max(1, int(z_bmon[1])), 4),
                        "dark_hydro": round(float(z_hydro[0]) / max(1, int(z_bmon[0])), 4),
                        "light_lead_cat": lead_l, "dark_lead_cat": lead_d,
                    }

                jf.write(json.dumps(rec) + "\n")

            jf.flush()

            if step_end in ckpt_steps:
                sim.save_checkpoint_npz(out_dir / ckpt_steps[step_end])
                elapsed = time.perf_counter() - t_start
                print(
                    f"  [step={step_end:6d}] elapsed={elapsed:6.1f}s | alive={alive_worlds:2d}/64 | "
                    f"poly_w={poly_worlds:2d}/64 | poly[d0/1/2]={tot_p0}/{tot_p1}/{tot_p2} | saved {ckpt_steps[step_end]}"
                )
            elif step_end % 25_000 == 0:
                elapsed = time.perf_counter() - t_start
                print(
                    f"  [step={step_end:6d}] elapsed={elapsed:6.1f}s | alive={alive_worlds:2d}/64 | "
                    f"poly_w={poly_worlds:2d}/64 | poly[d0/1/2]={tot_p0}/{tot_p1}/{tot_p2}"
                )

    print(f"Phase 2 v2.1 complete in {time.perf_counter() - t_start:.1f}s!")


if __name__ == "__main__":
    main()
