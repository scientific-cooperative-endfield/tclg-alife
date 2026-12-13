"""Phase 5 — The "Angry Reviewer" Battery on Frozen TCLG v2.1 (prebio_lig_mode=0, 42c4932).

  Gate: GPU bitwise equivalence for passive iso_tag (None vs 1/2) + custom chem_seed=101.
  Block 1: Multi-PERM8 Invariance (5 blind chem_seeds {101, 202, 303, 404, 505} x 12 worlds = 60 worlds, 400k steps).
  Block 2: Causal Knockout Ablations (CONT_W22 & CONT_W14 x {INTACT, KO_PRED, KO_DARK, KO_HBOND} x 2 seeds = 16 worlds, 400k steps, 80 slices).
  Block 3: Cross-Epoch Fossil Tournament (W22, W05, W13, W14 x {E0vE1, E1vE2, E0vE2} x 2 swaps x 2 seeds = 48 arenas, 100k steps, passive iso_tag).
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
import numpy as np

from src.tclg2_cpu import (
    BOND_E,
    BOND_N,
    BOND_S,
    BOND_W,
    CAT_CHANNELS,
    MON_MIN,
    PERM8,
    POPCOUNT4,
    POPCOUNT8,
    SUB_MIN,
    LatticeStateV2,
    PhysicsParamsV2,
    build_quantum_chemistry,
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


def _chem_role_tables(chem: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lock_cat = chem["LOCK_CAT"]
    cat_locks = np.array([int(lock_cat[hi, lo]) for hi, lo in CAT_CHANNELS], dtype=np.uint8)
    k_cat = np.full(256, -1, dtype=np.int8)
    for k in range(256):
        bd = 2; bc = -1
        for ch in range(15):
            d = int(POPCOUNT8[k ^ int(cat_locks[ch])])
            if d < bd:
                bd = d; bc = ch
        k_cat[k] = bc
    k_lyse = np.full(256, -1, dtype=np.int8)
    for r in range(8):
        k_lyse[int(chem["LOCK_LYSE"][r])] = r
    k_bond = np.full(256, -1, dtype=np.int8)
    pidx = 0
    for a in range(8):
        for b in range(a, 8):
            k_bond[int(chem["LOCK_BOND"][a, b])] = pidx
            pidx += 1
    return k_cat, k_lyse, k_bond


def verify_gpu_gate() -> None:
    print("=== Gate: Passive iso_tag (None vs 1/2) & Custom chem_seed=101 Bitwise Check (200 steps) ===")
    ef = make_photic_bands_v2(32, 32, light_width_frac=0.35, n_light_bands=2)
    st0 = init_lattice_v2(batch=2, height=32, width=32, seed=55101, substrate_density=0.35, monomer_density=0.20, init_sub_level=6, e_field=ef)
    rng = np.random.default_rng(55102)
    for b in range(2):
        for y in range(2, 30, 3):
            for x in range(2, 28, 4):
                st0.matter[b, y, x] = np.uint8(MON_MIN + rng.integers(0, 8))
                st0.matter[b, y, x + 1] = np.uint8(MON_MIN + rng.integers(0, 8))
                st0.bonds[b, y, x] |= BOND_E; st0.bonds[b, y, x + 1] |= BOND_W
                st0.energy[b, y, x] = np.uint8(6); st0.energy[b, y, x + 1] = np.uint8(6)

    iso0 = np.zeros_like(st0.matter)
    iso0[:, :16, :][st0.matter[:, :16, :] >= MON_MIN] = np.uint8(1)
    iso0[:, 16:, :][st0.matter[:, 16:, :] >= MON_MIN] = np.uint8(2)

    p = PhysicsParamsV2(temperature=0.003, photo_inflow=0.4, p_diss=0.03, p_copy_err=0.01, prebio_lig_mode=0)
    chem101 = build_quantum_chemistry(101)

    # 1. CPU vs GPU with iso_tag on custom chem_seed=101
    st_cpu = LatticeStateV2(st0.matter.copy(), st0.bonds.copy(), st0.energy.copy(), st0.meta.copy(), st0.e_field.copy(), 0, iso_tag=iso0.copy())
    st_gpu_iso = LatticeStateV2(st0.matter.copy(), st0.bonds.copy(), st0.energy.copy(), st0.meta.copy(), st0.e_field.copy(), 0, iso_tag=iso0.copy())
    st_gpu_none = LatticeStateV2(st0.matter.copy(), st0.bonds.copy(), st0.energy.copy(), st0.meta.copy(), st0.e_field.copy(), 0, iso_tag=None)

    sim_iso = TCLG2GPUSimulator(st_gpu_iso, p, chem=chem101)
    sim_none = TCLG2GPUSimulator(st_gpu_none, p, chem=chem101)

    for _ in range(200):
        step_lattice_v2(st_cpu, p, seed=77701, chem=chem101)
        sim_iso.step(1, seed=77701, record_flux=True)
        sim_none.step(1, seed=77701, record_flux=True)

    gi = sim_iso.to_host(); gn = sim_none.to_host()
    assert np.array_equal(st_cpu.matter, gi.matter) and np.array_equal(gi.matter, gn.matter)
    assert np.array_equal(st_cpu.bonds, gi.bonds) and np.array_equal(gi.bonds, gn.bonds)
    assert np.array_equal(st_cpu.energy, gi.energy) and np.array_equal(gi.energy, gn.energy)
    assert np.array_equal(st_cpu.meta, gi.meta) and np.array_equal(gi.meta, gn.meta)
    assert np.array_equal(st_cpu.iso_tag, gi.iso_tag)
    fc_i, fm_i = sim_iso.get_fluxes(); fc_n, fm_n = sim_none.get_fluxes()
    assert np.array_equal(fc_i, fc_n) and np.array_equal(fm_i, fm_n)
    print(f"  GATE PASSED! 100% bitwise CPU<->GPU + iso_tag strictly passive (iso1={int(np.sum(gi.iso_tag==1))}, iso2={int(np.sum(gi.iso_tag==2))})")


def run_block1_multiperm8(out_dir: Path) -> None:
    print("\n=== BLOCK 1: Multi-PERM8 Invariance (5 blind chem_seeds x 12 worlds = 60 worlds, 400k steps) ===")
    chem_seeds = [101, 202, 303, 404, 505]
    ch_labels = [f"S{hi}->S{lo}" for hi, lo in CAT_CHANNELS]
    sec_mask = np.array([hi <= 4 for hi, _ in CAT_CHANNELS], dtype=bool)
    ef_syn = make_photic_bands_v2(128, 128, light_width_frac=0.35, n_light_bands=2)
    ef_full = np.ones((128, 128), dtype=np.float32)

    all_chem_results = []
    t0 = time.perf_counter()

    for cseed in chem_seeds:
        chem = build_quantum_chemistry(cseed)
        perm8_c = chem["PERM8"]
        k_cat_c, k_lyse_c, k_bond_c = _chem_role_tables(chem)

        pos_p = int(np.where(perm8_c == chem["LOCK_POLY"])[0][0])
        pos_l = int(np.where(perm8_c == chem["LOCK_LIG"])[0][0])
        poly_loc = f"R{(pos_p>>5)&7}-R{(pos_p>>2)&7}(geo={pos_p&3})"
        lig_loc = f"R{(pos_l>>5)&7}-R{(pos_l>>2)&7}(geo={pos_l&3})"

        rng = np.random.default_rng(20260500 + cseed)
        B = 12
        matter = np.zeros((B, 128, 128), dtype=np.uint8)
        u = rng.random((B, 128, 128), dtype=np.float32)
        matter[u < 0.35] = np.uint8(SUB_MIN)
        mm = (u >= 0.35) & (u < 0.55)
        matter[mm] = rng.integers(MON_MIN, MON_MIN + 8, size=int(mm.sum()), dtype=np.uint8)

        e_fields = np.stack([ef_syn] * 6 + [ef_full] * 6)
        params_list = [
            PhysicsParamsV2(
                temperature=0.0003, photo_inflow=0.20, p_diss=0.03, p_diff=0.5,
                p_poly_move_scale=8.0, hydro_barrier=0.15, affinity_bias=0.6,
                p_unzip=0.01, p_lig_gen_mult=0.15, prebio_lig_mode=0, p_copy_err=0.01,
                light_width_frac=(0.35 if i < 6 else 1.00), n_light_bands=(2 if i < 6 else 1),
            )
            for i in range(B)
        ]

        st0 = LatticeStateV2(
            matter, np.zeros_like(matter), np.zeros_like(matter), np.zeros_like(matter), e_fields, 0
        )
        sim = TCLG2GPUSimulator(st0, params_list, chem=chem)
        # Warmup numba analyzer
        _ = _analyze_p3_world(matter[0], st0.bonds[0], e_fields[0], perm8_c, POPCOUNT4, k_cat_c, k_lyse_c, k_bond_c, PAIR_IDX)

        # Run 400k steps in 40 intervals of 10k
        k200 = None
        late_recs = [[] for _ in range(B)]
        early_poly_d = [np.zeros(3, dtype=np.int64) for _ in range(B)]
        late_poly_d = [np.zeros(3, dtype=np.int64) for _ in range(B)]

        for step_end in range(10_000, 400_001, 10_000):
            sim.reset_fluxes()
            sim.step(10_000, seed=5000 + cseed, record_flux=True)
            if step_end == 200_000 or step_end >= 300_000 or step_end <= 50_000:
                st = sim.to_host()
                cat_ch, misc = sim.get_fluxes()
                if step_end == 200_000:
                    k200 = [
                        _analyze_p3_world(st.matter[b], st.bonds[b], st.e_field[b], perm8_c, POPCOUNT4, k_cat_c, k_lyse_c, k_bond_c, PAIR_IDX)[5]
                        for b in range(B)
                    ]
                for b in range(B):
                    p_arr = np.array([misc[b, FLUX_POLY_D0], misc[b, FLUX_POLY_D1], misc[b, FLUX_POLY_D2]], dtype=np.int64)
                    if step_end <= 50_000:
                        early_poly_d[b] += p_arr
                    if step_end >= 300_000:
                        late_poly_d[b] += p_arr
                        an = _analyze_p3_world(st.matter[b], st.bonds[b], st.e_field[b], perm8_c, POPCOUNT4, k_cat_c, k_lyse_c, k_bond_c, PAIR_IDX)
                        f_cat_vec = cat_ch[b]; f_cat_tot = int(np.sum(f_cat_vec))
                        jsd_ld = _jsd_bits(an[18][1], an[18][0]) if b < 6 else float("nan")
                        late_recs[b].append({
                            "mon": int(an[0]), "bnd": int(an[2]), "cl4": int(an[10]),
                            "hydro": float(an[3] / max(1, an[1])),
                            "eff_cat": _exp_entropy(f_cat_vec),
                            "sec_cat": float(np.sum(f_cat_vec[sec_mask]) / max(1, f_cat_tot)),
                            "f_poly": int(np.sum(p_arr)),
                            "eff_k": _exp_entropy(an[5]),
                            "jsd_ld": None if math.isnan(jsd_ld) else jsd_ld,
                            "key_hist": an[5],
                        })

        world_summaries = []
        for b in range(B):
            lr = late_recs[b]
            mbnd = float(np.mean([r["bnd"] for r in lr]))
            mfpoly = float(np.mean([r["f_poly"] for r in lr]))
            mhyd = float(np.mean([r["hydro"] for r in lr]))
            meff_c = float(np.mean([r["eff_cat"] for r in lr]))
            msec = float(np.mean([r["sec_cat"] for r in lr]))
            meff_k = float(np.mean([r["eff_k"] for r in lr]))
            jsd_24 = _jsd_bits(k200[b], lr[-1]["key_hist"])
            jsd_ld_vals = [r["jsd_ld"] for r in lr if r["jsd_ld"] is not None]
            ep = early_poly_d[b]; lp = late_poly_d[b]
            world_summaries.append({
                "slot": b, "niche": "SYN_COLD" if b < 6 else "FULL_COLD",
                "alive": bool(mbnd >= 50 and mfpoly >= 20),
                "bnd": round(mbnd, 1), "fPoly": round(mfpoly, 1),
                "hydro": round(mhyd, 4), "eff_cat": round(meff_c, 2), "sec_cat": round(msec, 4),
                "eff_k": round(meff_k, 1),
                "jsd_200_400": None if math.isnan(jsd_24) else round(jsd_24, 4),
                "jsd_ld": round(float(np.mean(jsd_ld_vals)), 4) if jsd_ld_vals else None,
                "poly_d_early": [int(x) for x in ep], "poly_d_late": [int(x) for x in lp],
            })

        alive_w = [w for w in world_summaries if w["alive"]]
        syn_alive = [w for w in alive_w if w["niche"] == "SYN_COLD"]
        full_alive = [w for w in alive_w if w["niche"] == "FULL_COLD"]
        hyds_all = [w["hydro"] for w in alive_w]
        h_spread = (max(hyds_all) - min(hyds_all)) if len(hyds_all) >= 2 else 0.0
        max_eff_c = max((w["eff_cat"] for w in syn_alive), default=0.0)
        c_rec = {
            "chem_seed": cseed, "poly_d0_loc": poly_loc, "lig_d0_loc": lig_loc,
            "alive_count": len(alive_w), "syn_alive": len(syn_alive), "full_alive": len(full_alive),
            "hydro_spread": round(h_spread, 4), "max_syn_eff_cat": round(max_eff_c, 2),
            "worlds": world_summaries,
        }
        all_chem_results.append(c_rec)
        print(
            f"  chem_seed={cseed} ({poly_loc} | {lig_loc}): alive={len(alive_w):2d}/12 "
            f"(SYN={len(syn_alive)}/6, FULL={len(full_alive)}/6) | H_spread={h_spread*100:4.1f}% | "
            f"max_effCat(SYN)={max_eff_c:.2f} | elapsed={time.perf_counter()-t0:.1f}s"
        )

    (out_dir / "block1_multiperm8.json").write_text(json.dumps(all_chem_results, indent=2))


def run_block2_knockouts(p3_m: np.ndarray, p3_b: np.ndarray, out_dir: Path) -> None:
    print("\n=== BLOCK 2: Causal Knockout Ablations (W#22 & W#14 x 4 modes x 2 seeds = 16 worlds, 400k steps) ===")
    # W#22 is slot 0, W#14 is slot 4 in phase3_v21_slices.npz (sl=199 -> 1.9M steps)
    ef_syn = make_photic_bands_v2(128, 128, light_width_frac=0.35, n_light_bands=2)
    ef_full = np.ones((128, 128), dtype=np.float32)

    base_specs = [
        ("W22", 0, 0.0006, 0.35, 2, 0.015),
        ("W14", 4, 0.0003, 1.00, 1, 0.015),
    ]
    ko_modes = ["INTACT", "KO_PRED", "KO_DARK", "KO_HBOND"]

    B = 16
    m = np.empty((B, 128, 128), dtype=np.uint8)
    bo = np.empty((B, 128, 128), dtype=np.uint8)
    en = np.zeros((B, 128, 128), dtype=np.uint8)
    me = np.zeros((B, 128, 128), dtype=np.uint8)
    ef = np.empty((B, 128, 128), dtype=np.float32)
    params_list: list[PhysicsParamsV2] = []
    meta_ko: list[dict] = []

    idx = 0
    for wname, sl_src, temp, lwf, nb, pce in base_specs:
        m_src = p3_m[199, sl_src]
        b_src = p3_b[199, sl_src]
        for ko in ko_modes:
            for rep in range(2):
                m[idx] = m_src
                bo[idx] = b_src
                en[idx, b_src != 0] = np.uint8(6)
                use_lwf = 1.00 if ko == "KO_DARK" else lwf
                use_nb = 1 if ko == "KO_DARK" else nb
                ef[idx] = ef_full if use_lwf > 0.99 else ef_syn
                params_list.append(PhysicsParamsV2(
                    temperature=temp, photo_inflow=0.20, p_diss=0.03, p_diff=0.5,
                    p_poly_move_scale=8.0, hydro_barrier=0.15, affinity_bias=0.6,
                    p_unzip=(1.0 if ko == "KO_HBOND" else 0.01),
                    p_lig_gen_mult=0.15, prebio_lig_mode=0, p_copy_err=pce,
                    light_width_frac=use_lwf, n_light_bands=use_nb,
                    disable_predation=(ko == "KO_PRED"),
                ))
                meta_ko.append({"slot": idx, "world": wname, "ko": ko, "rep": rep})
                idx += 1

    sim = TCLG2GPUSimulator(LatticeStateV2(m, bo, en, me, ef, 0), params_list)
    n_slices = 80
    interval = 5_000
    slices_m = np.empty((n_slices, B, 128, 128), dtype=np.uint8)
    slices_b = np.empty((n_slices, B, 128, 128), dtype=np.uint8)
    sec_mask = np.array([hi <= 4 for hi, _ in CAT_CHANNELS], dtype=bool)
    jsonl_p = out_dir / "block2_ko_telemetry.jsonl"
    if jsonl_p.exists():
        jsonl_p.unlink()
    t0 = time.perf_counter()

    with jsonl_p.open("a") as jf:
        for sl in range(n_slices):
            sim.reset_fluxes()
            sim.step(interval, seed=52000 + sl, record_flux=True)
            st = sim.to_host()
            cat_ch, misc = sim.get_fluxes()
            slices_m[sl] = st.matter; slices_b[sl] = st.bonds
            for b in range(B):
                an = _analyze_p3_world(st.matter[b], st.bonds[b], st.e_field[b], PERM8, POPCOUNT4, KEY_CAT_BEST, KEY_LYSE_TARGET, KEY_BOND_TARGET, PAIR_IDX)
                f_cat_vec = cat_ch[b]; f_cat_tot = int(np.sum(f_cat_vec))
                f_lt = int(misc[b, FLUX_LIG_TMPL_D0] + misc[b, FLUX_LIG_TMPL_D1] + misc[b, FLUX_LIG_TMPL_D2])
                lg_bnd = int(misc[b, FLUX_LIG_GEN_BONDED])
                rec = {
                    "slice": sl, "step": (sl + 1) * interval, **meta_ko[b],
                    "mon": int(an[0]), "bnd": int(an[2]), "cl4": int(an[10]), "cl8": int(an[11]), "cl12": int(an[12]),
                    "mean_cl": round(float(np.mean(an[9])) if len(an[9]) > 0 else 0.0, 2),
                    "hydro": round(float(an[3] / max(1, an[1])), 4),
                    "eff_cat": round(_exp_entropy(f_cat_vec), 3),
                    "sec_cat": round(float(np.sum(f_cat_vec[sec_mask]) / max(1, f_cat_tot)), 4),
                    "bndT_bonded": round(100.0 * f_lt / max(1, f_lt + lg_bnd), 2),
                    "f_poly": int(misc[b, FLUX_POLY_D0] + misc[b, FLUX_POLY_D1] + misc[b, FLUX_POLY_D2]),
                    "f_lyse": int(misc[b, FLUX_LYSE]), "f_brk": int(misc[b, FLUX_BOND_BREAK]),
                    "eff_k": round(_exp_entropy(an[5]), 2),
                }
                jf.write(json.dumps(rec) + "\n")
            jf.flush()
            if (sl + 1) % 20 == 0:
                print(f"  [KO slice={sl+1:2d}/80 step={(sl+1)*interval:6d}] elapsed={time.perf_counter()-t0:.1f}s")

    np.savez_compressed(out_dir / "block2_ko_slices.npz", matter=slices_m, bonds=slices_b, meta_json=np.array(json.dumps(meta_ko)))
    print(f"Block 2 complete in {time.perf_counter()-t0:.1f}s!")


def _assemble_strip_arena(
    mA: np.ndarray, bA: np.ndarray, mB: np.ndarray, bB: np.ndarray,
    swap: bool, rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Assemble 4 alternating horizontal strips (height 32 each) so both epochs share identical vertical LIGHT/DARK bands.
    Clears cut bonds symmetrically at y={0,32,64,96} and balances initial monomer counts within 5%."""
    H, W = 128, 128
    m = np.empty((H, W), dtype=np.uint8)
    bo = np.empty((H, W), dtype=np.uint8)
    iso = np.zeros((H, W), dtype=np.uint8)
    en = np.zeros((H, W), dtype=np.uint8)

    for s_idx in range(4):
        y0, y1 = s_idx * 32, (s_idx + 1) * 32
        use_a = (s_idx % 2 == 0) ^ swap
        if use_a:
            m[y0:y1] = mA[y0:y1]; bo[y0:y1] = bA[y0:y1]
            iso[y0:y1][m[y0:y1] >= MON_MIN] = np.uint8(1)
        else:
            m[y0:y1] = mB[y0:y1]; bo[y0:y1] = bB[y0:y1]
            iso[y0:y1][m[y0:y1] >= MON_MIN] = np.uint8(2)

    # Clear cut vertical bonds strictly on strip boundaries (preserves 100% bond symmetry!)
    for y_top in (0, 32, 64, 96):
        y_bot = (y_top - 1) % H
        bo[y_top, :] &= np.uint8((~BOND_N) & 0x0F)
        bo[y_bot, :] &= np.uint8((~BOND_S) & 0x0F)

    # Balance starting monomer mass within 5% by converting excess unbonded monomers to S0
    c1 = int(np.sum(iso == 1)); c2 = int(np.sum(iso == 2))
    if max(c1, c2) > 0 and abs(c1 - c2) / max(c1, c2) > 0.05:
        heavy_tag = 1 if c1 > c2 else 2
        excess = abs(c1 - c2)
        ub_ys, ub_xs = np.nonzero((iso == heavy_tag) & (bo == 0))
        if len(ub_ys) > 0:
            n_drop = min(excess, len(ub_ys))
            pick = rng.choice(len(ub_ys), size=n_drop, replace=False)
            m[ub_ys[pick], ub_xs[pick]] = np.uint8(SUB_MIN)
            iso[ub_ys[pick], ub_xs[pick]] = np.uint8(0)

    en[bo != 0] = np.uint8(6)
    return m, bo, en, iso


def run_block3_fossil_tournament(p3_m: np.ndarray, p3_b: np.ndarray, out_dir: Path) -> None:
    print("\n=== BLOCK 3: Cross-Epoch Fossil Tournament (4 worlds x 3 pairs x 2 swaps x 2 seeds = 48 arenas, 100k steps) ===")
    # Worlds from phase3_v21_slices.npz: W22(0), W05(1), W13(2), W14(4)
    w_specs = [
        ("W22", 0, 0.0006, 0.35, 2, 0.015),
        ("W05", 1, 0.0003, 0.35, 2, 0.005),
        ("W13", 2, 0.0003, 1.00, 1, 0.005),
        ("W14", 4, 0.0003, 1.00, 1, 0.015),
    ]
    epoch_slices = {"E0": 0, "E1": 99, "E2": 199}
    pairs = [("E0", "E1"), ("E1", "E2"), ("E0", "E2")]
    ef_syn = make_photic_bands_v2(128, 128, light_width_frac=0.35, n_light_bands=2)
    ef_full = np.ones((128, 128), dtype=np.float32)

    B = 48
    m = np.empty((B, 128, 128), dtype=np.uint8)
    bo = np.empty((B, 128, 128), dtype=np.uint8)
    en = np.empty((B, 128, 128), dtype=np.uint8)
    me = np.zeros((B, 128, 128), dtype=np.uint8)
    iso = np.empty((B, 128, 128), dtype=np.uint8)
    ef = np.empty((B, 128, 128), dtype=np.float32)
    params_list: list[PhysicsParamsV2] = []
    meta_t: list[dict] = []
    rng = np.random.default_rng(20260503)

    idx = 0
    for wname, sl_src, temp, lwf, nb, pce in w_specs:
        for ea, eb in pairs:
            sa, sb = epoch_slices[ea], epoch_slices[eb]
            for swap in (False, True):
                for rep in range(2):
                    m_i, bo_i, en_i, iso_i = _assemble_strip_arena(
                        p3_m[sa, sl_src], p3_b[sa, sl_src], p3_m[sb, sl_src], p3_b[sb, sl_src], swap, rng
                    )
                    m[idx] = m_i; bo[idx] = bo_i; en[idx] = en_i; iso[idx] = iso_i
                    ef[idx] = ef_full if lwf > 0.99 else ef_syn
                    params_list.append(PhysicsParamsV2(
                        temperature=temp, photo_inflow=0.20, p_diss=0.03, p_diff=0.5,
                        p_poly_move_scale=8.0, hydro_barrier=0.15, affinity_bias=0.6,
                        p_unzip=0.01, p_lig_gen_mult=0.15, prebio_lig_mode=0, p_copy_err=pce,
                        light_width_frac=lwf, n_light_bands=nb,
                    ))
                    meta_t.append({"slot": idx, "world": wname, "epoch_1": ea, "epoch_2": eb, "swap": swap, "rep": rep})
                    idx += 1

    st0 = LatticeStateV2(m, bo, en, me, ef, step=0, iso_tag=iso)
    sim = TCLG2GPUSimulator(st0, params_list)

    def _snap_iso(st_cur: LatticeStateV2) -> list[dict]:
        out = []
        for b in range(B):
            i1 = int(np.sum(st_cur.iso_tag[b] == 1))
            i2 = int(np.sum(st_cur.iso_tag[b] == 2))
            tot = max(1, i1 + i2)
            out.append({"mon1": i1, "mon2": i2, "frac1": round(i1 / tot, 4), "frac2": round(i2 / tot, 4)})
        return out

    t0 = time.perf_counter()
    snaps = {"0": _snap_iso(st0)}
    prev = 0
    for tgt in (20_000, 50_000, 100_000):
        sim.step(tgt - prev, seed=53000, record_flux=False)
        prev = tgt
        st_cur = sim.to_host()
        snaps[str(tgt)] = _snap_iso(st_cur)
        print(f"  [Fossil step={tgt:6d}] elapsed={time.perf_counter()-t0:.1f}s")

    # Quick summary print
    final = snaps["100000"]
    for wname, *_ in w_specs:
        parts = []
        for ea, eb in pairs:
            idxs = [x["slot"] for x in meta_t if x["world"] == wname and x["epoch_1"] == ea and x["epoch_2"] == eb]
            w1 = sum(1 for i in idxs if final[i]["frac1"] > 0.60)
            w2 = sum(1 for i in idxs if final[i]["frac2"] > 0.60)
            dr = 4 - w1 - w2
            f2m = float(np.mean([final[i]["frac2"] for i in idxs]))
            parts.append(f"{ea}v{eb}: {ea}={w1}/{eb}={w2}/tie={dr} (mean {eb}={f2m*100:.1f}%)")
        print(f"  {wname}: " + " | ".join(parts))

    (out_dir / "block3_fossil_tournament.json").write_text(json.dumps({"meta": meta_t, "snaps": snaps}, indent=2))
    print(f"Block 3 complete in {time.perf_counter()-t0:.1f}s!")


def main() -> None:
    verify_gpu_gate()
    out_dir = Path("runs/phase5_reviewer")
    out_dir.mkdir(parents=True, exist_ok=True)

    run_block1_multiperm8(out_dir)

    p3 = np.load("runs/phase3_v21/phase3_v21_slices.npz", allow_pickle=False)
    p3_m, p3_b = p3["matter"], p3["bonds"]
    run_block2_knockouts(p3_m, p3_b, out_dir)
    run_block3_fossil_tournament(p3_m, p3_b, out_dir)


if __name__ == "__main__":
    main()
