"""High-performance batched Numba CUDA GPU kernel for TCLG v1.0.

Implements the exact bit-for-bit specification in spec/physics.md matching src/tclg_cpu.py.
Supports both single PhysicsParams (broadcast to B worlds) and per-world batched
PhysicsParams arrays (for 64-way simultaneous phase-diagram sweeps on Colab T4).
"""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from typing import Sequence
import numpy as np

from src.tclg_cpu import (
    ANCHOR,
    BOND,
    CLEAVE,
    E_MAX,
    E_MAX_STD,
    E_MAX_STORE,
    GATE,
    HARV,
    IF_EQ,
    MARGOLUS_OFFSETS,
    MEMB,
    NUM_MONOMER_TYPES,
    PUMP_E,
    PUMP_M,
    RAW_NUTRIENT,
    SPLIT_E,
    STORE,
    SYNTH,
    TURN,
    VACUUM,
    WIRE,
    LatticeState,
    PhysicsParams,
)

try:
    import numba
    from numba import cuda, float32, int32, uint8, uint32
    HAS_CUDA = cuda.is_available()
except Exception:  # pragma: no cover - Termux CPU has no CUDA
    numba = None
    cuda = None
    HAS_CUDA = False


if cuda is not None:

    @cuda.jit(device=True, inline=True)
    def _hash32_dev(x):
        x = uint32(x)
        x = uint32(x ^ (x >> uint32(16)))
        x = uint32(x * uint32(0x7FEB352D))
        x = uint32(x ^ (x >> uint32(15)))
        x = uint32(x * uint32(0x846CA68B))
        x = uint32(x ^ (x >> uint32(16)))
        return x

    @cuda.jit(device=True, inline=True)
    def _rng_next_u32(s):
        s = uint32(s + uint32(0x9E3779B9))
        return s, _hash32_dev(s)

    @cuda.jit(device=True, inline=True)
    def _rng_next_f32(s):
        s, u = _rng_next_u32(s)
        f = float32(u & uint32(0xFFFFFF)) * float32(1.0 / 16777216.0)
        return s, f

    @cuda.jit(device=True, inline=True)
    def _popcount4(b):
        c = uint8(0)
        if b & uint8(1):
            c = uint8(c + 1)
        if b & uint8(2):
            c = uint8(c + 1)
        if b & uint8(4):
            c = uint8(c + 1)
        if b & uint8(8):
            c = uint8(c + 1)
        return c

    @cuda.jit(device=True, inline=True)
    def _v_max(m_id):
        if m_id < uint8(2):
            return uint8(0)
        if m_id == uint8(ANCHOR) or m_id == uint8(SPLIT_E):
            return uint8(3)
        return uint8(2)

    @cuda.jit(device=True, inline=True)
    def _e_max(m_id):
        if m_id == uint8(STORE):
            return uint8(E_MAX_STORE)
        return uint8(E_MAX_STD)

    @cuda.jit(device=True, inline=True)
    def _decay_mult(m_id):
        if m_id < uint8(2):
            return float32(0.0)
        return float32(1.0)

    @cuda.jit
    def _tclg_step_kernel(
        matter,        # (B, H, W) uint8
        bonds,         # (B, H, W) uint8
        energy,        # (B, H, W) uint8
        meta,          # (B, H, W) uint8
        e_field,       # (B, H, W) float32
        # Per-world physics arrays of shape (B,)
        p_temp,        # float32
        p_inflow,      # float32
        p_bg_ratio,    # float32
        p_diss_arr,    # float32
        p_abio_arr,    # float32
        p_diff_arr,    # float32
        p_pm_scale,    # float32
        p_memb_bar,    # float32
        p_memb_dec,    # float32
        p_day_period,  # int32
        p_drift_per,   # int32
        p_tmpl_mode,   # int32
        p_unzip_arr,   # float32
        p_aff_bias,    # float32
        p_e_synth,     # int32
        p_e_bond,      # int32
        p_e_cleave,    # int32
        p_e_cl_ret,    # int32
        p_e_pump_m,    # int32
        p_e_pump_e,    # int32
        p_e_ctrl,      # int32
        step_idx,      # uint32
        seed,          # uint32
        oy,            # int32
        ox,            # int32
        flux_counts,   # (B * 9,) int64: [synth, bond, clvA, syn_ex, syn_er, clvB, syn_nt, syn_tmpl, bnd_tmpl]
    ):
        B = matter.shape[0]
        H = matter.shape[1]
        W = matter.shape[2]
        BH = H >> 1
        BW = W >> 1

        tid = cuda.grid(1)
        total = B * BH * BW
        if tid >= total:
            return

        bx = tid % BW
        tmp = tid // BW
        by = tmp % BH
        b = tmp // BH

        y0 = (2 * by + oy) % H
        y1 = (y0 + 1) % H
        x0 = (2 * bx + ox) % W
        x1 = (x0 + 1) % W

        # Local 4-slot arrays: 0=TL, 1=TR, 2=BR, 3=BL
        m = cuda.local.array(4, dtype=uint8)
        bo = cuda.local.array(4, dtype=uint8)
        en = cuda.local.array(4, dtype=uint8)
        me = cuda.local.array(4, dtype=uint8)
        ef = cuda.local.array(4, dtype=float32)

        m[0] = matter[b, y0, x0]
        m[1] = matter[b, y0, x1]
        m[2] = matter[b, y1, x1]
        m[3] = matter[b, y1, x0]

        bo[0] = bonds[b, y0, x0]
        bo[1] = bonds[b, y0, x1]
        bo[2] = bonds[b, y1, x1]
        bo[3] = bonds[b, y1, x0]

        en[0] = energy[b, y0, x0]
        en[1] = energy[b, y0, x1]
        en[2] = energy[b, y1, x1]
        en[3] = energy[b, y1, x0]

        me[0] = meta[b, y0, x0]
        me[1] = meta[b, y0, x1]
        me[2] = meta[b, y1, x1]
        me[3] = meta[b, y1, x0]

        drift_per = p_drift_per[b]
        tmpl_mode = p_tmpl_mode[b]
        p_unzip = p_unzip_arr[b]
        drift_x = int32((int32(step_idx) // drift_per) % W) if drift_per > 0 else int32(0)
        ex0 = (x0 - drift_x) % W
        if ex0 < 0:
            ex0 += W
        ex1 = (x1 - drift_x) % W
        if ex1 < 0:
            ex1 += W

        ef[0] = e_field[b, y0, ex0]
        ef[1] = e_field[b, y0, ex1]
        ef[2] = e_field[b, y1, ex1]
        ef[3] = e_field[b, y1, ex0]

        # Load per-world physics params
        temp = p_temp[b]
        day_per = p_day_period[b]
        is_day = (day_per == 0) or ((int32(step_idx) % day_per) < (day_per >> 1))
        inflow = p_inflow[b] if is_day else float32(0.0)
        bg_ratio = p_bg_ratio[b]
        p_diss = p_diss_arr[b]
        p_abiotic = p_abio_arr[b]
        p_diff = p_diff_arr[b]
        pm_scale = p_pm_scale[b]
        memb_barrier = p_memb_bar[b]
        memb_dec_fac = p_memb_dec[b]
        aff_bias = p_aff_bias[b]

        e_synth = uint8(p_e_synth[b])
        e_bond = uint8(p_e_bond[b])
        e_cleave = uint8(p_e_cleave[b])
        e_cl_ret = int32(p_e_cl_ret[b])
        e_pump_m = uint8(p_e_pump_m[b])
        e_pump_e = uint8(p_e_pump_e[b])
        e_ctrl = uint8(p_e_ctrl[b])

        p_break_base = temp if temp < float32(1.0) else float32(1.0)
        p_decay_base = float32(0.5) * temp
        if p_decay_base > float32(1.0):
            p_decay_base = float32(1.0)
        p_copy_err = float32(0.5) * temp
        if p_copy_err > float32(0.25):
            p_copy_err = float32(0.25)

        # Initialize deterministic per-block PRNG matching src/tclg_cpu.py
        rng_s = uint32(seed)
        rng_s = _hash32_dev(rng_s ^ uint32(uint32(b) * uint32(0x9E3779B1)))
        rng_s = _hash32_dev(rng_s ^ uint32(uint32(step_idx) * uint32(0x85EBCA77)))
        rng_s = _hash32_dev(rng_s ^ uint32(uint32(by) * uint32(0xC2B2AE3D)))
        rng_s = _hash32_dev(rng_s ^ uint32(uint32(bx) * uint32(0x27D4EB2F)))

        rng_s, u_rot = _rng_next_u32(rng_s)
        rot = int32(u_rot & uint32(3))

        # ------------------------------------------------------------------
        # Sub-phase 1: Energy Harvesting, Passive Dissipation & Abiotic Seeding
        # ------------------------------------------------------------------
        for k in range(4):
            s = (rot + k) & 3
            ms = m[s]
            es = en[s]
            mes = me[s]
            efs = ef[s]

            rng_s, u_harv = _rng_next_f32(rng_s)
            rng_s, u_diss = _rng_next_f32(rng_s)
            rng_s, u_abio = _rng_next_f32(rng_s)
            rng_s, r_abio_type = _rng_next_u32(rng_s)

            if inflow > float32(0.0):
                emax_s = _e_max(ms)
                if ms == uint8(HARV):
                    p_h = inflow * efs
                    if p_h > float32(1.0):
                        p_h = float32(1.0)
                    if u_harv < p_h:
                        ne = int32(es) + 2
                        es = emax_s if ne > int32(emax_s) else uint8(ne)
                elif ms >= uint8(RAW_NUTRIENT) and bg_ratio > float32(0.0):
                    p_bg = inflow * bg_ratio * efs
                    if p_bg > float32(1.0):
                        p_bg = float32(1.0)
                    if u_harv < p_bg:
                        ne = int32(es) + 1
                        es = emax_s if ne > int32(emax_s) else uint8(ne)

            # Passive dissipation (0.25x on STORE, 1.0x on all other types)
            if es > uint8(0):
                p_d = p_diss * float32(0.25) if ms == uint8(STORE) else p_diss
                if u_diss < p_d:
                    es = uint8(es - uint8(1))

            # Abiotic spontaneous monomer synthesis
            if p_abiotic > float32(0.0):
                if ms == uint8(RAW_NUTRIENT) and es >= e_synth and u_abio < p_abiotic:
                    ms = uint8((r_abio_type % uint32(NUM_MONOMER_TYPES)) + uint32(2))
                    es = uint8(es - e_synth)
                    mes = uint8(0)

            m[s] = ms
            en[s] = es
            me[s] = mes

        # ------------------------------------------------------------------
        # Sub-phase 2: Conduction, Control & Catalysis (rotated slot order)
        # ------------------------------------------------------------------
        for k in range(4):
            s = (rot + k) & 3
            cw = (s + 1) & 3
            ccw = (s + 3) & 3
            diag = (s + 2) & 3

            cw_dir = uint8((s + 1) & 3)
            ccw_dir = uint8((s + 2) & 3)
            cw_self_bit = uint8(1 << cw_dir)
            cw_nbr_bit = uint8(1 << ((s + 3) & 3))
            ccw_self_bit = uint8(1 << ccw_dir)
            ccw_nbr_bit = uint8(1 << (s & 3))

            ms = m[s]
            bs = bo[s]
            es = en[s]
            mes = me[s]

            mcw = m[cw]
            bcw = bo[cw]
            ecw = en[cw]
            mecw = me[cw]

            mccw = m[ccw]
            bccw = bo[ccw]
            eccw = en[ccw]
            meccw = me[ccw]

            mdiag = m[diag]
            bdiag = bo[diag]
            ediag = en[diag]
            mediag = me[diag]

            rng_s, u_err = _rng_next_f32(rng_s)
            rng_s, r_err_type = _rng_next_u32(rng_s)
            rng_s, r_tmpl_pick = _rng_next_u32(rng_s)
            rng_s, u_armor = _rng_next_f32(rng_s)

            s_dir = mes & uint8(3)
            s_flag = (mes >> uint8(2)) & uint8(3)
            bonded_cw = (bs & cw_self_bit) != uint8(0)
            bonded_ccw = (bs & ccw_self_bit) != uint8(0)
            emax_cw = _e_max(mcw)
            emax_ccw = _e_max(mccw)

            pref_cw = s_dir == cw_dir
            pref_ccw = s_dir == ccw_dir
            pick_cw = bonded_cw and (pref_cw or (not bonded_ccw))
            pick_ccw = (not pick_cw) and bonded_ccw

            if ms == uint8(HARV):
                if es >= uint8(3) and (bonded_cw or bonded_ccw):
                    if pick_cw and ecw < emax_cw:
                        es = uint8(es - uint8(1))
                        ecw = uint8(ecw + uint8(1))
                        mecw = (mecw & uint8(0x70)) | cw_dir | uint8(4)
                    elif pick_ccw and eccw < emax_ccw:
                        es = uint8(es - uint8(1))
                        eccw = uint8(eccw + uint8(1))
                        meccw = (meccw & uint8(0x70)) | ccw_dir | uint8(4)
                elif (not bonded_cw) and (not bonded_ccw) and es >= uint8(4):
                    block_has_memb = (
                        ((ms == uint8(MEMB)) and (bs != uint8(0)))
                        or ((mcw == uint8(MEMB)) and (bcw != uint8(0)))
                        or ((mccw == uint8(MEMB)) and (bccw != uint8(0)))
                        or ((mdiag == uint8(MEMB)) and (bdiag != uint8(0)))
                    )
                    if not block_has_memb:
                        if mcw >= uint8(RAW_NUTRIENT) and ecw < uint8(3):
                            need = uint8(3 - ecw)
                            avail = uint8(es - uint8(1))
                            tx = need if need < avail else avail
                            es = uint8(es - tx)
                            ecw = uint8(ecw + tx)
                        elif mccw >= uint8(RAW_NUTRIENT) and eccw < uint8(3):
                            need = uint8(3 - eccw)
                            avail = uint8(es - uint8(1))
                            tx = need if need < avail else avail
                            es = uint8(es - tx)
                            eccw = uint8(eccw + tx)

            elif ms == uint8(WIRE):
                if es >= uint8(2) and (bonded_cw or bonded_ccw):
                    wire_amt = uint8(2) if (es - uint8(1)) > uint8(2) else uint8(es - uint8(1))
                    if pick_cw and ecw < emax_cw:
                        rem_cap = uint8(emax_cw - ecw)
                        tx = wire_amt if wire_amt < rem_cap else rem_cap
                        es = uint8(es - tx)
                        ecw = uint8(ecw + tx)
                        mecw = (mecw & uint8(0x70)) | cw_dir | uint8(4)
                    elif pick_ccw and eccw < emax_ccw:
                        rem_cap = uint8(emax_ccw - eccw)
                        tx = wire_amt if wire_amt < rem_cap else rem_cap
                        es = uint8(es - tx)
                        eccw = uint8(eccw + tx)
                        meccw = (meccw & uint8(0x70)) | ccw_dir | uint8(4)

            elif ms == uint8(STORE):
                if es >= uint8(2):
                    st_amt = uint8(2) if (es - uint8(1)) > uint8(2) else uint8(es - uint8(1))
                    if bonded_cw and mcw >= uint8(SYNTH) and ecw < emax_cw:
                        rem_cap = uint8(emax_cw - ecw)
                        tx = st_amt if st_amt < rem_cap else rem_cap
                        es = uint8(es - tx)
                        ecw = uint8(ecw + tx)
                    elif bonded_ccw and mccw >= uint8(SYNTH) and eccw < emax_ccw:
                        rem_cap = uint8(emax_ccw - eccw)
                        tx = st_amt if st_amt < rem_cap else rem_cap
                        es = uint8(es - tx)
                        eccw = uint8(eccw + tx)

            elif ms == uint8(SYNTH):
                if es >= e_synth:
                    fired_t = False
                    if tmpl_mode == 1 and bs != uint8(0):
                        s_mat = (ms >= uint8(2)) and ((mes & uint8(0x10)) == uint8(0)) and (bs != uint8(0))
                        cw_mat = (mcw >= uint8(2)) and ((mecw & uint8(0x10)) == uint8(0)) and (bcw != uint8(0))
                        ccw_mat = (mccw >= uint8(2)) and ((meccw & uint8(0x10)) == uint8(0)) and (bccw != uint8(0))
                        diag_mat = (mdiag >= uint8(2)) and ((mediag & uint8(0x10)) == uint8(0)) and (bdiag != uint8(0))

                        t_slot = int32(-1)
                        tmpl_val = uint8(0)
                        pdir_val = uint8(0)
                        if mdiag == uint8(RAW_NUTRIENT) and (cw_mat or ccw_mat):
                            t_slot = int32(2)
                            if cw_mat and ((not ccw_mat) or ((r_tmpl_pick & uint32(1)) == uint32(0))):
                                tmpl_val = mcw
                                pdir_val = uint8(s & 3)
                            else:
                                tmpl_val = mccw
                                pdir_val = uint8((s + 3) & 3)
                        elif mcw == uint8(RAW_NUTRIENT) and diag_mat:
                            t_slot = int32(0)
                            tmpl_val = mdiag
                            pdir_val = ccw_dir
                        elif mccw == uint8(RAW_NUTRIENT) and diag_mat:
                            t_slot = int32(1)
                            tmpl_val = mdiag
                            pdir_val = cw_dir
                        elif mcw == uint8(RAW_NUTRIENT) and s_mat:
                            t_slot = int32(0)
                            tmpl_val = ms
                            pdir_val = uint8((s + 3) & 3)
                        elif mccw == uint8(RAW_NUTRIENT) and s_mat:
                            t_slot = int32(1)
                            tmpl_val = ms
                            pdir_val = uint8(s & 3)

                        if t_slot >= 0:
                            is_copy_err = u_err < p_copy_err
                            if is_copy_err:
                                prod = uint8((r_err_type % uint32(NUM_MONOMER_TYPES)) + uint32(2))
                            else:
                                prod = tmpl_val
                            nasc_me = uint8(0x10) | uint8(pdir_val << uint8(5))
                            es = uint8(es - e_synth)
                            if t_slot == 0:
                                mcw = prod; mecw = nasc_me
                            elif t_slot == 1:
                                mccw = prod; meccw = nasc_me
                            else:
                                mdiag = prod; mediag = nasc_me
                            fired_t = True
                            cuda.atomic.add(flux_counts, b * 9 + 0, 1)
                            cuda.atomic.add(flux_counts, b * 9 + 7, 1)
                            if not is_day:
                                cuda.atomic.add(flux_counts, b * 9 + 6, 1)
                            if prod == uint8(SYNTH):
                                if is_copy_err:
                                    cuda.atomic.add(flux_counts, b * 9 + 4, 1)
                                else:
                                    cuda.atomic.add(flux_counts, b * 9 + 3, 1)

                    if not fired_t:
                        nut_slot = int32(-1)
                        o1 = uint8(0); o2 = uint8(0)
                        if mcw == uint8(RAW_NUTRIENT):
                            nut_slot = int32(0); o1 = mccw; o2 = mdiag
                        elif mccw == uint8(RAW_NUTRIENT):
                            nut_slot = int32(1); o1 = mcw; o2 = mdiag
                        elif mdiag == uint8(RAW_NUTRIENT):
                            nut_slot = int32(2); o1 = mcw; o2 = mccw

                        if nut_slot >= 0:
                            c0 = uint8(0); c1 = uint8(0); c2 = uint8(0); n_cand = uint32(0)
                            if o1 >= uint8(2):
                                c0 = o1; n_cand = uint32(1)
                            if o2 >= uint8(2):
                                if n_cand == uint32(0): c0 = o2
                                else: c1 = o2
                                n_cand = uint32(n_cand + uint32(1))
                            if bs != uint8(0):
                                if n_cand == uint32(0): c0 = uint8(SYNTH)
                                elif n_cand == uint32(1): c1 = uint8(SYNTH)
                                else: c2 = uint8(SYNTH)
                                n_cand = uint32(n_cand + uint32(1))

                            if n_cand > uint32(0):
                                pidx = r_tmpl_pick % n_cand
                                if pidx == uint32(0): tmpl = c0
                                elif pidx == uint32(1): tmpl = c1
                                else: tmpl = c2

                                is_copy_err = u_err < p_copy_err
                                if is_copy_err:
                                    prod = uint8((r_err_type % uint32(NUM_MONOMER_TYPES)) + uint32(2))
                                else:
                                    prod = tmpl
                                es = uint8(es - e_synth)
                                if nut_slot == 0:
                                    mcw = prod; mecw = uint8(0)
                                elif nut_slot == 1:
                                    mccw = prod; meccw = uint8(0)
                                else:
                                    mdiag = prod; mediag = uint8(0)
                                cuda.atomic.add(flux_counts, b * 9 + 0, 1)
                                if not is_day:
                                    cuda.atomic.add(flux_counts, b * 9 + 6, 1)
                                if prod == uint8(SYNTH):
                                    if is_copy_err:
                                        cuda.atomic.add(flux_counts, b * 9 + 4, 1)
                                    else:
                                        cuda.atomic.add(flux_counts, b * 9 + 3, 1)

            elif ms == uint8(BOND):
                if es >= e_bond:
                    cw_diag_bit_cw = ccw_self_bit
                    cw_diag_bit_diag = ccw_nbr_bit
                    ccw_diag_bit_ccw = cw_self_bit
                    ccw_diag_bit_diag = cw_nbr_bit

                    n_int_bonds = int32(0)
                    if bonded_cw: n_int_bonds += 1
                    if bonded_ccw: n_int_bonds += 1
                    if (bcw & cw_diag_bit_cw) != uint8(0): n_int_bonds += 1
                    if (bccw & ccw_diag_bit_ccw) != uint8(0): n_int_bonds += 1

                    if n_int_bonds < 3:
                        val_s = _popcount4(bs) < _v_max(ms)
                        val_cw = _popcount4(bcw) < _v_max(mcw)
                        val_ccw = _popcount4(bccw) < _v_max(mccw)
                        val_diag = _popcount4(bdiag) < _v_max(mdiag)

                        ok_cd = mcw >= uint8(2) and mdiag >= uint8(2) and ((bcw & cw_diag_bit_cw) == uint8(0)) and val_cw and val_diag
                        ok_kd = mccw >= uint8(2) and mdiag >= uint8(2) and ((bccw & ccw_diag_bit_ccw) == uint8(0)) and val_ccw and val_diag
                        ok_sc = mcw >= uint8(2) and (not bonded_cw) and val_s and val_cw
                        ok_sk = mccw >= uint8(2) and (not bonded_ccw) and val_s and val_ccw

                        chosen = int32(-1)
                        is_tmpl_b = False

                        if tmpl_mode == 1:
                            n_s = (mes & uint8(0x10)) != uint8(0); p_s = (mes >> uint8(5)) & uint8(3)
                            n_cw = (mecw & uint8(0x10)) != uint8(0); p_cw = (mecw >> uint8(5)) & uint8(3)
                            n_ccw = (meccw & uint8(0x10)) != uint8(0); p_ccw = (meccw >> uint8(5)) & uint8(3)
                            n_dg = (mediag & uint8(0x10)) != uint8(0); p_dg = (mediag >> uint8(5)) & uint8(3)

                            d_cd = ccw_dir; d_dc = uint8(s & 3)
                            d_kd = cw_dir; d_dk = uint8((s + 3) & 3)
                            d_sc = cw_dir; d_cs = uint8((s + 3) & 3)
                            d_sk = ccw_dir; d_ks = uint8(s & 3)

                            if ok_cd and ((n_cw and p_cw == d_cd) or (n_dg and p_dg == d_dc)): ok_cd = False
                            if ok_kd and ((n_ccw and p_ccw == d_kd) or (n_dg and p_dg == d_dk)): ok_kd = False
                            if ok_sc and ((n_s and p_s == d_sc) or (n_cw and p_cw == d_cs)): ok_sc = False
                            if ok_sk and ((n_s and p_s == d_sk) or (n_ccw and p_ccw == d_ks)): ok_sk = False

                            t_cd = ok_cd and (
                                (n_cw and n_dg and p_cw == p_dg and ((p_cw & uint8(1)) != (d_cd & uint8(1))))
                                or (n_cw and ((p_cw & uint8(1)) != (d_cd & uint8(1))) and bdiag != uint8(0))
                                or (n_dg and ((p_dg & uint8(1)) != (d_cd & uint8(1))) and bcw != uint8(0))
                            )
                            t_kd = ok_kd and (
                                (n_ccw and n_dg and p_ccw == p_dg and ((p_ccw & uint8(1)) != (d_kd & uint8(1))))
                                or (n_ccw and ((p_ccw & uint8(1)) != (d_kd & uint8(1))) and bdiag != uint8(0))
                                or (n_dg and ((p_dg & uint8(1)) != (d_kd & uint8(1))) and bccw != uint8(0))
                            )
                            t_sc = ok_sc and (
                                (n_s and n_cw and p_s == p_cw and ((p_s & uint8(1)) != (d_sc & uint8(1))))
                                or (n_s and ((p_s & uint8(1)) != (d_sc & uint8(1))) and bcw != uint8(0))
                                or (n_cw and ((p_cw & uint8(1)) != (d_sc & uint8(1))) and bs != uint8(0))
                            )
                            t_sk = ok_sk and (
                                (n_s and n_ccw and p_s == p_ccw and ((p_s & uint8(1)) != (d_sk & uint8(1))))
                                or (n_s and ((p_s & uint8(1)) != (d_sk & uint8(1))) and bccw != uint8(0))
                                or (n_ccw and ((p_ccw & uint8(1)) != (d_sk & uint8(1))) and bs != uint8(0))
                            )

                            if t_cd: chosen = int32(0); is_tmpl_b = True
                            elif t_kd: chosen = int32(1); is_tmpl_b = True
                            elif t_sc: chosen = int32(2); is_tmpl_b = True
                            elif t_sk: chosen = int32(3); is_tmpl_b = True

                        if chosen < 0:
                            if ok_cd: chosen = int32(0)
                            elif ok_kd: chosen = int32(1)
                            elif ok_sc: chosen = int32(2)
                            elif ok_sk: chosen = int32(3)

                        if chosen == 0:
                            es = uint8(es - e_bond)
                            bcw = bcw | cw_diag_bit_cw
                            bdiag = bdiag | cw_diag_bit_diag
                        elif chosen == 1:
                            es = uint8(es - e_bond)
                            bccw = bccw | ccw_diag_bit_ccw
                            bdiag = bdiag | ccw_diag_bit_diag
                        elif chosen == 2:
                            es = uint8(es - e_bond)
                            bs = bs | cw_self_bit
                            bcw = bcw | cw_nbr_bit
                        elif chosen == 3:
                            es = uint8(es - e_bond)
                            bs = bs | ccw_self_bit
                            bccw = bccw | ccw_nbr_bit

                        if chosen >= 0:
                            cuda.atomic.add(flux_counts, b * 9 + 1, 1)
                            if is_tmpl_b:
                                cuda.atomic.add(flux_counts, b * 9 + 8, 1)

            elif ms == uint8(CLEAVE):
                fired = False
                if es >= e_cleave:
                    cw_diag_bit_cw = ccw_self_bit
                    cw_diag_bit_diag = ccw_nbr_bit
                    ccw_diag_bit_ccw = cw_self_bit
                    ccw_diag_bit_diag = cw_nbr_bit
                    allow_own = s_flag == uint8(2)

                    arm_cd = (not (mcw == uint8(MEMB) or mdiag == uint8(MEMB))) or (u_armor < memb_barrier)
                    arm_kd = (not (mccw == uint8(MEMB) or mdiag == uint8(MEMB))) or (u_armor < memb_barrier)
                    arm_sc = (not (ms == uint8(MEMB) or mcw == uint8(MEMB))) or (u_armor < memb_barrier)
                    arm_sk = (not (ms == uint8(MEMB) or mccw == uint8(MEMB))) or (u_armor < memb_barrier)

                    if (bcw & cw_diag_bit_cw) != uint8(0) and arm_cd:
                        bcw = bcw & uint8(~cw_diag_bit_cw)
                        bdiag = bdiag & uint8(~cw_diag_bit_diag)
                        fired = True
                    elif (bccw & ccw_diag_bit_ccw) != uint8(0) and arm_kd:
                        bccw = bccw & uint8(~ccw_diag_bit_ccw)
                        bdiag = bdiag & uint8(~ccw_diag_bit_diag)
                        fired = True
                    elif allow_own and bonded_cw and arm_sc:
                        bs = bs & uint8(~cw_self_bit)
                        bcw = bcw & uint8(~cw_nbr_bit)
                        fired = True
                    elif allow_own and bonded_ccw and arm_sk:
                        bs = bs & uint8(~ccw_self_bit)
                        bccw = bccw & uint8(~ccw_nbr_bit)
                        fired = True

                    if fired:
                        ne = int32(es) - int32(e_cleave) + e_cl_ret
                        es = uint8(E_MAX_STD) if ne > E_MAX_STD else uint8(ne)
                        cuda.atomic.add(flux_counts, b * 9 + 2, 1)

                # Mode B: Catabolic lysis of unbonded orthogonal monomer (requires bonds[self] != 0)
                fired_lys = False
                if (not fired) and bs != uint8(0):
                    if mcw >= uint8(2) and bcw == uint8(0) and ((mcw != uint8(MEMB)) or (u_armor < memb_barrier)):
                        mcw = uint8(RAW_NUTRIENT)
                        if ecw > uint8(E_MAX_STD):
                            ecw = uint8(E_MAX_STD)
                        mecw = uint8(0)
                        ne = int32(es) + 2
                        es = uint8(E_MAX_STD) if ne > E_MAX_STD else uint8(ne)
                        fired_lys = True
                        cuda.atomic.add(flux_counts, b * 9 + 5, 1)
                    elif mccw >= uint8(2) and bccw == uint8(0) and ((mccw != uint8(MEMB)) or (u_armor < memb_barrier)):
                        mccw = uint8(RAW_NUTRIENT)
                        if eccw > uint8(E_MAX_STD):
                            eccw = uint8(E_MAX_STD)
                        meccw = uint8(0)
                        ne = int32(es) + 2
                        es = uint8(E_MAX_STD) if ne > E_MAX_STD else uint8(ne)
                        fired_lys = True
                        cuda.atomic.add(flux_counts, b * 9 + 5, 1)

                # Heterotrophic energy push to bonded neighbor when idle and energy >= 3
                if (not fired) and (not fired_lys) and es >= uint8(3) and (bonded_cw or bonded_ccw):
                    if pick_cw and ecw < emax_cw:
                        es = uint8(es - uint8(1))
                        ecw = uint8(ecw + uint8(1))
                        mecw = (mecw & uint8(0x70)) | cw_dir | uint8(4)
                    elif pick_ccw and eccw < emax_ccw:
                        es = uint8(es - uint8(1))
                        eccw = uint8(eccw + uint8(1))
                        meccw = (meccw & uint8(0x70)) | ccw_dir | uint8(4)

            elif ms == uint8(PUMP_M):
                if es >= e_pump_m:
                    do_cd = False
                    do_kd = False
                    if bcw == uint8(0) and bdiag == uint8(0) and mcw != mdiag and (mcw == uint8(RAW_NUTRIENT) or mdiag == uint8(RAW_NUTRIENT)):
                        do_cd = True
                    elif bccw == uint8(0) and bdiag == uint8(0) and mccw != mdiag and (mccw == uint8(RAW_NUTRIENT) or mdiag == uint8(RAW_NUTRIENT)):
                        do_kd = True
                    elif bcw == uint8(0) and bdiag == uint8(0) and mcw != mdiag:
                        do_cd = True

                    if do_cd:
                        es = uint8(es - e_pump_m)
                        tm = mcw; mcw = mdiag; mdiag = tm
                        te = ecw; ecw = ediag; ediag = te
                        tme = mecw & uint8(0x0F); mecw = mediag & uint8(0x0F); mediag = tme
                    elif do_kd:
                        es = uint8(es - e_pump_m)
                        tm = mccw; mccw = mdiag; mdiag = tm
                        te = eccw; eccw = ediag; ediag = te
                        tme = meccw & uint8(0x0F); meccw = mediag & uint8(0x0F); mediag = tme

            elif ms == uint8(PUMP_E):
                if es >= uint8(e_pump_e + uint8(2)):
                    if (pref_cw or (not pref_ccw)) and uint8(ecw + uint8(2)) <= emax_cw:
                        es = uint8(es - uint8(e_pump_e + uint8(2)))
                        ecw = uint8(ecw + uint8(2))
                    elif uint8(eccw + uint8(2)) <= emax_ccw:
                        es = uint8(es - uint8(e_pump_e + uint8(2)))
                        eccw = uint8(eccw + uint8(2))

            elif ms == uint8(IF_EQ):
                if es >= uint8(e_ctrl + uint8(1)) and (bonded_cw or bonded_ccw):
                    eq_match = (
                        ((mcw > uint8(0)) and (mcw == mccw))
                        or ((mcw > uint8(0)) and (mcw == mdiag))
                        or ((mccw > uint8(0)) and (mccw == mdiag))
                    )
                    ifeq_flag = uint8(4) if eq_match else uint8(8)
                    if not eq_match:
                        mes = (mes & uint8(0x70)) | ((s_dir + uint8(1)) & uint8(3)) | (s_flag << uint8(2))
                    if pick_cw and ecw < emax_cw:
                        es = uint8(es - uint8(e_ctrl + uint8(1)))
                        ecw = uint8(ecw + uint8(1))
                        mecw = (mecw & uint8(0x70)) | cw_dir | ifeq_flag
                    elif pick_ccw and eccw < emax_ccw:
                        es = uint8(es - uint8(e_ctrl + uint8(1)))
                        eccw = uint8(eccw + uint8(1))
                        meccw = (meccw & uint8(0x70)) | ccw_dir | ifeq_flag

            elif ms == uint8(SPLIT_E):
                if es >= uint8(e_ctrl + uint8(2)) and bonded_cw and bonded_ccw and ecw < emax_cw and eccw < emax_ccw:
                    rem = uint8(es - e_ctrl)
                    half = rem >> uint8(1)
                    if half > uint8(2):
                        half = uint8(2)
                    c1 = uint8(emax_cw - ecw)
                    c2 = uint8(emax_ccw - eccw)
                    tx1 = half if half < c1 else c1
                    tx2 = half if half < c2 else c2
                    es = uint8(es - e_ctrl - tx1 - tx2)
                    ecw = uint8(ecw + tx1)
                    mecw = (mecw & uint8(0x70)) | cw_dir | uint8(4)
                    eccw = uint8(eccw + tx2)
                    meccw = (meccw & uint8(0x70)) | ccw_dir | uint8(4)

            elif ms == uint8(TURN):
                if es >= uint8(2) and (bonded_cw or bonded_ccw):
                    new_dir = (s_dir + uint8(1)) & uint8(3)
                    mes = (mes & uint8(0x70)) | new_dir | (s_flag << uint8(2))
                    if bonded_cw and ((new_dir == cw_dir) or (not bonded_ccw)) and ecw < emax_cw:
                        es = uint8(es - uint8(1))
                        ecw = uint8(ecw + uint8(1))
                        mecw = (mecw & uint8(0x70)) | cw_dir | uint8(4)
                    elif bonded_ccw and eccw < emax_ccw:
                        es = uint8(es - uint8(1))
                        eccw = uint8(eccw + uint8(1))
                        meccw = (meccw & uint8(0x70)) | ccw_dir | uint8(4)

            elif ms == uint8(GATE):
                has_nut_blk = (mcw == uint8(RAW_NUTRIENT)) or (mccw == uint8(RAW_NUTRIENT)) or (mdiag == uint8(RAW_NUTRIENT))
                if es >= uint8(2) and has_nut_blk and (bonded_cw or bonded_ccw):
                    gate_amt = uint8(2) if (es - uint8(1)) > uint8(2) else uint8(es - uint8(1))
                    if pick_cw and ecw < emax_cw:
                        rem_cap = uint8(emax_cw - ecw)
                        tx = gate_amt if gate_amt < rem_cap else rem_cap
                        es = uint8(es - tx)
                        ecw = uint8(ecw + tx)
                        mecw = (mecw & uint8(0x70)) | cw_dir | uint8(4)
                    elif pick_ccw and eccw < emax_ccw:
                        rem_cap = uint8(emax_ccw - eccw)
                        tx = gate_amt if gate_amt < rem_cap else rem_cap
                        es = uint8(es - tx)
                        eccw = uint8(eccw + tx)
                        meccw = (meccw & uint8(0x70)) | ccw_dir | uint8(4)

            m[s] = ms; bo[s] = bs; en[s] = es; me[s] = mes
            m[cw] = mcw; bo[cw] = bcw; en[cw] = ecw; me[cw] = mecw
            m[ccw] = mccw; bo[ccw] = bccw; en[ccw] = eccw; me[ccw] = meccw
            m[diag] = mdiag; bo[diag] = bdiag; en[diag] = ediag; me[diag] = mediag

        # ------------------------------------------------------------------
        # Sub-phase 3: Thermal Bond Breaking & Unbonded Monomer Decay
        # ------------------------------------------------------------------
        if temp > float32(0.0):
            for k in range(4):
                u_slot = (rot + k) & 3
                v_slot = (u_slot + 1) & 3
                u_bit = uint8(1 << ((u_slot + 1) & 3))
                v_bit = uint8(1 << ((u_slot + 3) & 3))
                rng_s, u_brk = _rng_next_f32(rng_s)

                if (bo[u_slot] & u_bit) != uint8(0):
                    mu = m[u_slot]
                    mv = m[v_slot]
                    stab = memb_dec_fac if (mu == uint8(MEMB) and mv == uint8(MEMB)) else float32(1.0)
                    if u_brk < p_break_base * stab:
                        bo[u_slot] = bo[u_slot] & uint8(~u_bit)
                        bo[v_slot] = bo[v_slot] & uint8(~v_bit)

            for k in range(4):
                s = (rot + k) & 3
                rng_s, u_dec = _rng_next_f32(rng_s)
                ms = m[s]
                if ms >= uint8(2) and bo[s] == uint8(0):
                    dm = memb_dec_fac if ms == uint8(MEMB) else _decay_mult(ms)
                    if u_dec < p_decay_base * dm:
                        m[s] = uint8(RAW_NUTRIENT)
                        if en[s] > uint8(E_MAX_STD):
                            en[s] = uint8(E_MAX_STD)
                        me[s] = uint8(0)

        # Sub-phase 3b (v1.4 template_mode=1): H-bond check & thermal unzipping
        if tmpl_mode == 1:
            for k in range(4):
                s = (rot + k) & 3
                cw = (s + 1) & 3
                ccw = (s + 3) & 3
                cw_dir = uint8((s + 1) & 3)
                ccw_dir = uint8((s + 2) & 3)
                rng_s, u_uz = _rng_next_f32(rng_s)
                mes = me[s]
                if (mes & uint8(0x10)) != uint8(0):
                    pdir = (mes >> uint8(5)) & uint8(3)
                    tmpl_gone = ((pdir == cw_dir) and (m[cw] < uint8(2))) or ((pdir == ccw_dir) and (m[ccw] < uint8(2)))
                    if tmpl_gone or (u_uz < p_unzip):
                        me[s] = mes & uint8(0x0F)

        # ------------------------------------------------------------------
        # Sub-phase 4a: Passive Orthogonal Diffusion & Affinity Bias
        # ------------------------------------------------------------------
        rng_s, u_ax = _rng_next_u32(rng_s)
        axis = int32(u_ax & uint32(1))

        has_bmemb = False
        for i in range(4):
            if m[i] == uint8(MEMB) and bo[i] != uint8(0):
                has_bmemb = True
        p_diff_eff = p_diff * memb_barrier if has_bmemb else p_diff
        aff_suppress = float32(1.0) - float32(0.8) * aff_bias

        poly_w = cuda.local.array(4, dtype=uint8)
        for i in range(4):
            if bo[i] != uint8(0):
                poly_w[i] = uint8(2) if m[i] == uint8(ANCHOR) else uint8(1)
            else:
                poly_w[i] = uint8(0)

        for p_idx in range(2):
            rng_s, u_sw = _rng_next_f32(rng_s)
            if p_idx == 0:
                u_s = int32(0)
                v_s = int32(1) if axis == 0 else int32(3)
            else:
                u_s = int32(3) if axis == 0 else int32(1)
                v_s = int32(2)

            mu = m[u_s]
            mv = m[v_s]
            if bo[u_s] == uint8(0) and bo[v_s] == uint8(0) and mu != mv:
                u_other = (v_s + 2) & 3
                v_other = (u_s + 2) & 3
                wu = poly_w[u_other]
                wv = poly_w[v_other]
                moving_away = (
                    (mu > uint8(0) and mv == uint8(0) and wu > wv)
                    or (mv > uint8(0) and mu == uint8(0) and wv > wu)
                )
                p_sw = p_diff_eff * aff_suppress if moving_away else p_diff_eff
                if tmpl_mode == 1:
                    if ((me[u_s] & uint8(0x10)) != uint8(0)) or ((me[v_s] & uint8(0x10)) != uint8(0)):
                        p_sw = p_sw * float32(0.05)
                if u_sw < p_sw:
                    m[u_s] = mv; m[v_s] = mu
                    te = en[u_s]; en[u_s] = en[v_s]; en[v_s] = te
                    tme = me[u_s] & uint8(0x0F); me[u_s] = me[v_s] & uint8(0x0F); me[v_s] = tme

        # ------------------------------------------------------------------
        # Sub-phase 4b: Polymer Thermal Mobility (Degree-1 Pivot & Degree-2 Kink Flip)
        # ------------------------------------------------------------------
        p_poly_base = pm_scale * temp
        if p_poly_base > float32(0.5):
            p_poly_base = float32(0.5)

        if p_poly_base > float32(0.0):
            moved = False
            for k in range(4):
                u_s = (rot + k) & 3
                cw_s = (u_s + 1) & 3
                v_s = (u_s + 2) & 3
                ccw_s = (u_s + 3) & 3

                cw_self_bit = uint8(1 << ((u_s + 1) & 3))
                cw_nbr_bit = uint8(1 << ((u_s + 3) & 3))
                ccw_self_bit = uint8(1 << ((u_s + 2) & 3))
                ccw_nbr_bit = uint8(1 << (u_s & 3))
                cw_diag_bit_cw = ccw_self_bit
                cw_diag_bit_diag = ccw_nbr_bit
                ccw_diag_bit_ccw = cw_self_bit
                ccw_diag_bit_diag = cw_nbr_bit

                rng_s, u_pm = _rng_next_f32(rng_s)

                if (not moved) and m[v_s] == uint8(VACUUM):
                    bu = bo[u_s]
                    is_piv_cw = bu == cw_self_bit
                    is_piv_ccw = bu == ccw_self_bit
                    is_kink = bu == (cw_self_bit | ccw_self_bit)
                    if is_piv_cw or is_piv_ccw or is_kink:
                        mu = m[u_s]
                        p_pm = p_poly_base * memb_barrier if (mu == uint8(MEMB)) else p_poly_base
                        if u_pm < p_pm:
                            # Swap (matter, energy, meta) between u_s and v_s
                            m[u_s] = uint8(VACUUM)
                            m[v_s] = mu
                            te = en[u_s]; en[u_s] = en[v_s]; en[v_s] = te
                            tme = me[u_s] & uint8(0x0F); me[u_s] = me[v_s] & uint8(0x0F); me[v_s] = tme

                            bo[u_s] = uint8(0)
                            if is_piv_cw:
                                bo[v_s] = cw_diag_bit_diag
                                bo[cw_s] = (bo[cw_s] & uint8(~cw_nbr_bit)) | cw_diag_bit_cw
                            elif is_piv_ccw:
                                bo[v_s] = ccw_diag_bit_diag
                                bo[ccw_s] = (bo[ccw_s] & uint8(~ccw_nbr_bit)) | ccw_diag_bit_ccw
                            else:
                                bo[v_s] = cw_diag_bit_diag | ccw_diag_bit_diag
                                bo[cw_s] = (bo[cw_s] & uint8(~cw_nbr_bit)) | cw_diag_bit_cw
                                bo[ccw_s] = (bo[ccw_s] & uint8(~ccw_nbr_bit)) | ccw_diag_bit_ccw
                            moved = True

        # Write back to global memory
        matter[b, y0, x0] = m[0]
        matter[b, y0, x1] = m[1]
        matter[b, y1, x1] = m[2]
        matter[b, y1, x0] = m[3]

        bonds[b, y0, x0] = bo[0]
        bonds[b, y0, x1] = bo[1]
        bonds[b, y1, x1] = bo[2]
        bonds[b, y1, x0] = bo[3]

        energy[b, y0, x0] = en[0]
        energy[b, y0, x1] = en[1]
        energy[b, y1, x1] = en[2]
        energy[b, y1, x0] = en[3]

        meta[b, y0, x0] = me[0]
        meta[b, y0, x1] = me[1]
        meta[b, y1, x1] = me[2]
        meta[b, y1, x0] = me[3]


class GPULatticeRunner:
    """Manages persistent GPU device buffers for high-throughput TCLG execution."""

    def __init__(
        self,
        state: LatticeState,
        params: PhysicsParams | Sequence[PhysicsParams],
        threads_per_block: int = 256,
    ) -> None:
        if not HAS_CUDA:
            raise RuntimeError("CUDA GPU not available in this environment")

        self.batch, self.height, self.width = state.matter.shape
        self.step = int(state.step)
        self.threads_per_block = threads_per_block
        total_blocks = self.batch * (self.height // 2) * (self.width // 2)
        self.blocks_per_grid = (total_blocks + threads_per_block - 1) // threads_per_block

        self.d_matter = cuda.to_device(np.ascontiguousarray(state.matter, dtype=np.uint8))
        self.d_bonds = cuda.to_device(np.ascontiguousarray(state.bonds, dtype=np.uint8))
        self.d_energy = cuda.to_device(np.ascontiguousarray(state.energy, dtype=np.uint8))
        self.d_meta = cuda.to_device(np.ascontiguousarray(state.meta, dtype=np.uint8))
        if state.e_field.ndim == 2:
            ef3 = np.broadcast_to(state.e_field[None, :, :], (self.batch, self.height, self.width))
        else:
            ef3 = state.e_field
        self.d_e_field = cuda.to_device(np.ascontiguousarray(ef3, dtype=np.float32))
        self.e_field_host = np.array(state.e_field, dtype=np.float32, copy=True)
        self.d_flux = cuda.to_device(np.zeros(self.batch * 9, dtype=np.int64))

        if isinstance(params, PhysicsParams):
            self.params_list = [params] * self.batch
        else:
            if len(params) != self.batch:
                raise ValueError(f"Expected {self.batch} PhysicsParams, got {len(params)}")
            self.params_list = list(params)

        self._upload_params(self.params_list)

    def _upload_params(self, plist: list[PhysicsParams]) -> None:
        self.d_temp = cuda.to_device(np.array([p.temperature for p in plist], dtype=np.float32))
        self.d_inflow = cuda.to_device(np.array([p.energy_inflow for p in plist], dtype=np.float32))
        self.d_bg_ratio = cuda.to_device(np.array([p.bg_inflow_ratio for p in plist], dtype=np.float32))
        self.d_diss = cuda.to_device(np.array([p.p_diss for p in plist], dtype=np.float32))
        self.d_abio = cuda.to_device(np.array([p.p_abiotic for p in plist], dtype=np.float32))
        self.d_diff = cuda.to_device(np.array([p.p_diff for p in plist], dtype=np.float32))
        self.d_pm_scale = cuda.to_device(np.array([p.p_poly_move_scale for p in plist], dtype=np.float32))
        self.d_memb_bar = cuda.to_device(np.array([p.memb_barrier for p in plist], dtype=np.float32))
        self.d_memb_dec = cuda.to_device(np.array([p.memb_decay_factor for p in plist], dtype=np.float32))
        self.d_day_period = cuda.to_device(np.array([p.day_period for p in plist], dtype=np.int32))
        self.d_drift_per = cuda.to_device(np.array([p.light_drift_period for p in plist], dtype=np.int32))
        self.d_tmpl_mode = cuda.to_device(np.array([p.template_mode for p in plist], dtype=np.int32))
        self.d_unzip = cuda.to_device(np.array([p.p_unzip for p in plist], dtype=np.float32))
        self.d_aff_bias = cuda.to_device(np.array([p.affinity_bias for p in plist], dtype=np.float32))

        self.d_e_synth = cuda.to_device(np.array([p.e_synth for p in plist], dtype=np.int32))
        self.d_e_bond = cuda.to_device(np.array([p.e_bond for p in plist], dtype=np.int32))
        self.d_e_cleave = cuda.to_device(np.array([p.e_cleave for p in plist], dtype=np.int32))
        self.d_e_cl_ret = cuda.to_device(np.array([p.e_cleave_ret for p in plist], dtype=np.int32))
        self.d_e_pump_m = cuda.to_device(np.array([p.e_pump_m for p in plist], dtype=np.int32))
        self.d_e_pump_e = cuda.to_device(np.array([p.e_pump_e for p in plist], dtype=np.int32))
        self.d_e_ctrl = cuda.to_device(np.array([p.e_ctrl for p in plist], dtype=np.int32))

    def run_steps(self, n_steps: int, seed: int = 0) -> None:
        """Launch n_steps consecutive Margolus steps on GPU without host-device sync."""
        u_seed = np.uint32(seed & 0xFFFFFFFF)
        for _ in range(n_steps):
            oy, ox = MARGOLUS_OFFSETS[self.step & 3]
            _tclg_step_kernel[self.blocks_per_grid, self.threads_per_block](
                self.d_matter,
                self.d_bonds,
                self.d_energy,
                self.d_meta,
                self.d_e_field,
                self.d_temp,
                self.d_inflow,
                self.d_bg_ratio,
                self.d_diss,
                self.d_abio,
                self.d_diff,
                self.d_pm_scale,
                self.d_memb_bar,
                self.d_memb_dec,
                self.d_day_period,
                self.d_drift_per,
                self.d_tmpl_mode,
                self.d_unzip,
                self.d_aff_bias,
                self.d_e_synth,
                self.d_e_bond,
                self.d_e_cleave,
                self.d_e_cl_ret,
                self.d_e_pump_m,
                self.d_e_pump_e,
                self.d_e_ctrl,
                np.uint32(self.step & 0xFFFFFFFF),
                u_seed,
                np.int32(oy),
                np.int32(ox),
                self.d_flux,
            )
            self.step += 1

    def read_and_reset_flux(self) -> np.ndarray:
        """Return accumulated [synth, bond, clvA, syn_ex, syn_er, clvB, syn_nt, syn_tmpl, bnd_tmpl] of shape (B, 9)."""
        cuda.synchronize()
        arr = self.d_flux.copy_to_host().reshape(self.batch, 9)
        self.d_flux.copy_to_device(np.zeros(self.batch * 9, dtype=np.int64))
        return arr

    def sync(self) -> None:
        cuda.synchronize()

    def to_host_state(self) -> LatticeState:
        """Copy current GPU buffers back to a host LatticeState."""
        cuda.synchronize()
        return LatticeState(
            matter=self.d_matter.copy_to_host(),
            bonds=self.d_bonds.copy_to_host(),
            energy=self.d_energy.copy_to_host(),
            meta=self.d_meta.copy_to_host(),
            e_field=self.e_field_host.copy(),
            step=self.step,
        )


def save_checkpoint(
    path: str | Path,
    state: LatticeState,
    params: PhysicsParams | Sequence[PhysicsParams],
    seed: int = 0,
) -> None:
    """Save compact compressed .npz checkpoint with full resume metadata."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(params, PhysicsParams):
        params_json = json.dumps([asdict(params)])
    else:
        params_json = json.dumps([asdict(p) for p in params])
    np.savez_compressed(
        path,
        matter=state.matter,
        bonds=state.bonds,
        energy=state.energy,
        meta=state.meta,
        e_field=state.e_field,
        step=np.int64(state.step),
        seed=np.int64(seed),
        params_json=np.array(params_json),
    )


def load_checkpoint(path: str | Path) -> tuple[LatticeState, list[PhysicsParams], int]:
    """Load compressed .npz checkpoint for exact resume."""
    data = np.load(path, allow_pickle=False)
    state = LatticeState(
        matter=data["matter"],
        bonds=data["bonds"],
        energy=data["energy"],
        meta=data["meta"],
        e_field=data["e_field"],
        step=int(data["step"]),
    )
    raw_params = json.loads(str(data["params_json"].item()))
    plist = [PhysicsParams(**d) for d in raw_params]
    if len(plist) == 1 and state.matter.shape[0] > 1:
        plist = plist * state.matter.shape[0]
    seed = int(data["seed"])
    return state, plist, seed
