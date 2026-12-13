"""High-performance batched Numba CUDA GPU kernel for TCLG v3.0.

Implements the exact bit-for-bit specification in spec/physics_v3.md matching src/tclg3_cpu.py:
  - Pillar 1 (enable_bio_tags): Combinatorial biogenic substrates S(L, tag) (58 uint8 matter states)
  - Pillar 2 (enable_k12): Hierarchical 12-bit D4-invariant folding K12 = (K_core << 4) | K_fine (4,096 keys)
  - Pillar 3 (enable_stokes_mem): Stokes viscosity, amphiphilic curvature, and semipermeable H-membranes

Supports per-world batched PhysicsParamsV3 arrays (for 2x2x2 factorial ablation and 64-world sweeps),
parameterized chemistry dicts (build_chemistry_v3(seed)), optional strictly passive iso_tag,
compact .npz checkpoint save/load, and passive per-world flux accumulators (zero effect on PRNG/state).
"""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from typing import Sequence
import numpy as np

from src.tclg3_cpu import (
    CAT_CHANNELS,
    DEFAULT_CHEM_V3,
    E_BOND,
    E_MAX,
    MARGOLUS_OFFSETS,
    META_LOW_MASK,
    META_NASCENT_BIT,
    MON_MIN,
    P_CROSS_BIO,
    P_CROSS_POLY,
    P_CROSS_SUB0,
    SUB_ASH,
    SUB_MAX,
    SUB_MIN,
    VACUUM,
    LatticeStateV3,
    PhysicsParamsV3,
)

try:
    import numba
    from numba import cuda, float32, int8, int32, int64, uint8, uint32
    HAS_CUDA = cuda.is_available()
except Exception:  # pragma: no cover - Termux CPU has no CUDA
    numba = None
    cuda = None
    HAS_CUDA = False


CAT_HI_ARR = np.array([hi for hi, _ in CAT_CHANNELS], dtype=np.uint8)
CAT_LO_ARR = np.array([lo for _, lo in CAT_CHANNELS], dtype=np.uint8)

# Passive flux accumulator indices (14 uint64 counters per world)
FLUX_SUB_DECAY = 0
FLUX_CAT_ABIO = 1
FLUX_CAT_BIO_GEN = 2
FLUX_CAT_BIO_CONS = 3
FLUX_POLY = 4
FLUX_POLY_D0 = 5
FLUX_POLY_D1 = 6
FLUX_POLY_D2 = 7
FLUX_POLY_FINE_HIT = 8
FLUX_LIG_TMPL = 9
FLUX_LIG_GEN = 10
FLUX_LIG_GEN_PREBIO = 11
FLUX_LIG_GEN_BONDED = 12
FLUX_BOND_BREAK = 13
FLUX_LYSE = 14
FLUX_PHOTOLYSE = 15
NUM_FLUX_V3 = 16

FLUX_NAMES_V3 = (
    "flux_sub_decay",
    "flux_cat_abio",
    "flux_cat_bio_gen",
    "flux_cat_bio_cons",
    "flux_poly",
    "flux_poly_d0",
    "flux_poly_d1",
    "flux_poly_d2",
    "flux_poly_fine_hit",
    "flux_lig_tmpl",
    "flux_lig_gen",
    "flux_lig_gen_prebio",
    "flux_lig_gen_bonded",
    "flux_bond_break",
    "flux_lyse",
    "flux_photolyse",
)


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
    def _popcount8(b):
        c = uint8(0)
        v = uint8(b)
        for _ in range(8):
            if v & uint8(1):
                c = uint8(c + 1)
            v = uint8(v >> uint8(1))
        return c

    @cuda.jit(device=True, inline=True)
    def _sub_level(m_id):
        if m_id >= uint8(2) and m_id <= uint8(SUB_MAX):
            return uint8(1 + ((m_id - uint8(2)) >> uint8(3)))
        return uint8(0)

    @cuda.jit(device=True, inline=True)
    def _sub_tag(m_id):
        if m_id >= uint8(2) and m_id <= uint8(SUB_MAX):
            return uint8((m_id - uint8(2)) & uint8(7))
        return uint8(0)

    @cuda.jit(device=True, inline=True)
    def _is_hydro(m_id):
        if m_id >= uint8(MON_MIN) and ((m_id - uint8(MON_MIN)) & uint8(1)) != uint8(0):
            return uint8(1)
        return uint8(0)

    @cuda.jit(device=True, inline=True)
    def _v_max(m_id):
        if m_id < uint8(MON_MIN):
            return uint8(0)
        if ((m_id - uint8(MON_MIN)) & uint8(3)) == uint8(3):
            return uint8(3)
        return uint8(2)

    @cuda.jit(device=True, inline=True)
    def _p_cross(m_id):
        if m_id == uint8(0):
            return float32(1.0)
        if m_id == uint8(1):
            return float32(0.25)
        if m_id <= uint8(SUB_MAX):
            if ((m_id - uint8(2)) & uint8(7)) == uint8(0):
                return float32(0.25)
            return float32(0.04)
        return float32(0.02)

    @cuda.jit(device=True, inline=True)
    def _pair_idx(ra, rb):
        a = ra if ra <= rb else rb
        b = rb if ra <= rb else ra
        return uint8((a * (uint8(15) - a)) // uint8(2) + b)

    @cuda.jit(device=True, inline=True)
    def _cat_prob(d, is_bonded, allow_d2):
        if is_bonded:
            if d == uint8(0):
                return float32(1.0)
            if d == uint8(1):
                return float32(0.25)
            if allow_d2 and d == uint8(2):
                return float32(0.04)
            return float32(0.0)
        if d <= uint8(1):
            return float32(0.05)
        return float32(0.0)

    @cuda.jit(device=True, inline=True)
    def _is_tpair(na, pa, ba, nb, pb, bb, dab):
        perp_a = (pa & uint8(1)) != (dab & uint8(1))
        perp_b = (pb & uint8(1)) != (dab & uint8(1))
        if na and nb and (pa == pb) and perp_a:
            return True
        if na and (not nb) and perp_a and (bb != uint8(0)):
            return True
        if nb and (not na) and perp_b and (ba != uint8(0)):
            return True
        return False

    @cuda.jit
    def _tclg3_step_kernel(
        matter, bonds, energy, meta, e_field, iso_tag, has_iso,
        step_idx, seed, oy, ox, ef_is_3d,
        # Per-world physics parameter arrays (length B)
        temp_arr, photo_arr, p_diss_arr, p_diff_arr, p_poly_scale_arr,
        hydro_bar_arr, aff_arr, p_unzip_arr, p_lig_gen_arr, p_copy_err_arr,
        day_period_arr, drift_period_arr, disable_pred_arr,
        en_bio_arr, en_k12_arr, en_stokes_arr, stokes_alpha_arr,
        p_photolyse_arr, p_bio_gen_arr,
        # Chemistry lookup tables
        perm8, cat_hi, cat_lo, cat_lock, lock_poly_v, lock_lig_v,
        lock_fine_poly_v, lock_fine_lig_v,
        lock_lyse8, lock_bond8,
        bio12_lhi, bio12_tin, bio12_llo, bio12_tout,
        bio8_lhi, bio8_tin, bio8_llo, bio8_tout,
        lyse12_tgt, bond12_tgt,
        # Passive telemetry output (B, NUM_FLUX_V3) uint64
        flux_out,
    ):
        b_size = matter.shape[0]
        h = matter.shape[1]
        w = matter.shape[2]
        bh = h >> 1
        bw = w >> 1

        tid = cuda.grid(1)
        total_blocks = b_size * bh * bw
        if tid >= total_blocks:
            return

        b = tid // (bh * bw)
        rem = tid - b * (bh * bw)
        by = rem // bw
        bx = rem - by * bw

        y0 = (2 * by + oy) % h
        y1 = (y0 + 1) % h
        x0 = (2 * bx + ox) % w
        x1 = (x0 + 1) % w

        # Load 2x2 Margolus block into local registers
        m = cuda.local.array(4, dtype=uint8)
        bo = cuda.local.array(4, dtype=uint8)
        en = cuda.local.array(4, dtype=uint8)
        me = cuda.local.array(4, dtype=uint8)
        ef = cuda.local.array(4, dtype=float32)
        iso = cuda.local.array(4, dtype=uint8)

        m[0] = matter[b, y0, x0]; m[1] = matter[b, y0, x1]; m[2] = matter[b, y1, x1]; m[3] = matter[b, y1, x0]
        bo[0] = bonds[b, y0, x0]; bo[1] = bonds[b, y0, x1]; bo[2] = bonds[b, y1, x1]; bo[3] = bonds[b, y1, x0]
        en[0] = energy[b, y0, x0]; en[1] = energy[b, y0, x1]; en[2] = energy[b, y1, x1]; en[3] = energy[b, y1, x0]
        me[0] = meta[b, y0, x0]; me[1] = meta[b, y0, x1]; me[2] = meta[b, y1, x1]; me[3] = meta[b, y1, x0]
        if has_iso != 0:
            iso[0] = iso_tag[b, y0, x0]; iso[1] = iso_tag[b, y0, x1]
            iso[2] = iso_tag[b, y1, x1]; iso[3] = iso_tag[b, y1, x0]
        else:
            iso[0] = uint8(0); iso[1] = uint8(0); iso[2] = uint8(0); iso[3] = uint8(0)

        drift_p = drift_period_arr[b]
        drift = int32(0)
        if drift_p > 0:
            drift = int32((step_idx // drift_p) % w)
        ex0 = (x0 - drift) % w
        ex1 = (x1 - drift) % w
        if ef_is_3d != 0:
            ef[0] = e_field[b, y0, ex0]; ef[1] = e_field[b, y0, ex1]
            ef[2] = e_field[b, y1, ex1]; ef[3] = e_field[b, y1, ex0]
        else:
            ef[0] = e_field[0, y0, ex0]; ef[1] = e_field[0, y0, ex1]
            ef[2] = e_field[0, y1, ex1]; ef[3] = e_field[0, y1, ex0]

        # Stateless counter-based PRNG matching _BlockPRNG in tclg3_cpu.py
        rng_s = uint32(seed)
        rng_s = _hash32_dev(rng_s ^ uint32(uint32(b) * uint32(0x9E3779B1)))
        rng_s = _hash32_dev(rng_s ^ uint32(uint32(step_idx) * uint32(0x85EBCA77)))
        rng_s = _hash32_dev(rng_s ^ uint32(uint32(by) * uint32(0xC2B2AE3D)))
        rng_s = _hash32_dev(rng_s ^ uint32(uint32(bx) * uint32(0x27D4EB2F)))
        rng_s, r_rot = _rng_next_u32(rng_s)
        rot = int32(r_rot & uint32(3))

        temp = temp_arr[b]
        p_sub_dec = float32(0.5) * temp
        if p_sub_dec > float32(1.0):
            p_sub_dec = float32(1.0)
        p_copy_err_base = p_copy_err_arr[b]
        day_p = day_period_arr[b]
        is_day = (day_p == 0) or ((step_idx % day_p) < (day_p // 2))
        photo_eff = photo_arr[b] if is_day else float32(0.0)
        p_diss = p_diss_arr[b]
        hydro_bar = hydro_bar_arr[b]
        p_lig_gen_mult = p_lig_gen_arr[b]
        disable_pred = disable_pred_arr[b] != 0
        use_bio = en_bio_arr[b] != 0
        use_k12 = en_k12_arr[b] != 0
        use_stokes = en_stokes_arr[b] != 0
        stokes_a = stokes_alpha_arr[b]
        p_photolyse = p_photolyse_arr[b]
        p_bio_gen = p_bio_gen_arr[b]

        # Local passive flux counters
        c_sub_dec = uint32(0)
        c_cat_abio = uint32(0)
        c_cat_bio_gen = uint32(0)
        c_cat_bio_cons = uint32(0)
        c_poly = uint32(0)
        c_poly_d0 = uint32(0)
        c_poly_d1 = uint32(0)
        c_poly_d2 = uint32(0)
        c_poly_fine = uint32(0)
        c_lig_tmpl = uint32(0)
        c_lig_gen = uint32(0)
        c_lig_prebio = uint32(0)
        c_lig_bonded = uint32(0)
        c_bbrk = uint32(0)
        c_lyse = uint32(0)
        c_photolyse = uint32(0)

        # ------------------------------------------------------------------
        # Sub-phase 1: Abiotic Photochemistry (tag=0 ONLY), Dissipation & Tag-Preserving Relaxation
        # ------------------------------------------------------------------
        for k in range(4):
            s = (rot + k) & 3
            ms = m[s]; es = en[s]; efs = ef[s]
            rng_s, u_photo = _rng_next_f32(rng_s)
            rng_s, u_diss = _rng_next_f32(rng_s)
            rng_s, u_sdec = _rng_next_f32(rng_s)

            if photo_eff > float32(0.0):
                p_pmp = photo_eff * efs
                if p_pmp > float32(1.0):
                    p_pmp = float32(1.0)
                if ms == uint8(SUB_ASH):
                    if u_photo < p_pmp:
                        ms = uint8(2)
                elif ms >= uint8(2) and ms <= uint8(SUB_MAX):
                    tg_s = _sub_tag(ms)
                    if tg_s == uint8(0) and _sub_level(ms) < uint8(6):
                        if u_photo < p_pmp:
                            ms = uint8(ms + 8)
                    elif tg_s != uint8(0) and p_photolyse > float32(0.0) and efs > float32(0.0):
                        if u_photo < p_photolyse:
                            ms = uint8(ms - tg_s)
                            c_photolyse += uint32(1)

            if es > uint8(0) and u_diss < p_diss:
                es = uint8(es - 1)

            if p_sub_dec > float32(0.0):
                if ms >= uint8(2) and ms <= uint8(SUB_MAX) and u_sdec < p_sub_dec:
                    if _sub_level(ms) <= uint8(1):
                        ms = uint8(SUB_ASH)
                    else:
                        ms = uint8(ms - 8)
                    c_sub_dec += uint32(1)

            m[s] = ms; en[s] = es

        # ------------------------------------------------------------------
        # Sub-phase 2: Hierarchical 12-bit D4 Folding & Lock-and-Key Catalysis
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
            cw_diag_bit_cw = ccw_self_bit; cw_diag_bit_diag = ccw_nbr_bit
            ccw_diag_bit_ccw = cw_self_bit; ccw_diag_bit_diag = cw_nbr_bit

            ms = m[s]; bs = bo[s]; es = en[s]; mes = me[s]
            mcw = m[cw]; bcw = bo[cw]; ecw = en[cw]; mecw = me[cw]
            mccw = m[ccw]; bccw = bo[ccw]; eccw = en[ccw]; meccw = me[ccw]
            mdiag = m[diag]; bdiag = bo[diag]; ediag = en[diag]; mediag = me[diag]
            isos = iso[s]; isocw = iso[cw]; isoccw = iso[ccw]; isodiag = iso[diag]

            rng_s, r_partner = _rng_next_u32(rng_s)
            rng_s, u_cat = _rng_next_f32(rng_s)
            rng_s, u_poly = _rng_next_f32(rng_s)
            rng_s, u_err = _rng_next_f32(rng_s)
            rng_s, r_err_type = _rng_next_u32(rng_s)
            rng_s, u_lig = _rng_next_f32(rng_s)
            rng_s, u_prot = _rng_next_f32(rng_s)
            rng_s, u_lyse = _rng_next_f32(rng_s)

            is_mon_s = ms >= uint8(MON_MIN)
            bonded_cw = (bs & cw_self_bit) != uint8(0)
            bonded_ccw = (bs & ccw_self_bit) != uint8(0)
            has_int_bond = bonded_cw or bonded_ccw
            is_unbonded_s = bs == uint8(0)

            can_act = is_mon_s and (has_int_bond or is_unbonded_s)
            is_bonded_cat = is_mon_s and has_int_bond

            if not can_act:
                continue

            use_cw_p = bonded_cw and ((not bonded_ccw) or ((r_partner & uint32(1)) == uint32(0)))
            d_cp = cw_dir if use_cw_p else ccw_dir
            r_c = uint8(ms - uint8(MON_MIN))
            r_cw_v = uint8(mcw - uint8(MON_MIN)) if mcw >= uint8(MON_MIN) else uint8(0)
            r_ccw_v = uint8(mccw - uint8(MON_MIN)) if mccw >= uint8(MON_MIN) else uint8(0)
            r_dg_v = uint8(mdiag - uint8(MON_MIN)) if mdiag >= uint8(MON_MIN) else uint8(0)
            if is_bonded_cat:
                r_p = r_cw_v if use_cw_p else r_ccw_v
                other_b = uint8(bs & (~uint8(1 << d_cp)) & uint8(0x0F))
                pc_other = _popcount4(other_b)
                if pc_other == uint8(0):
                    geo = uint8(0)
                elif pc_other >= uint8(2):
                    geo = uint8(3)
                else:
                    opp_bit = uint8(1 << ((d_cp + uint8(2)) & uint8(3)))
                    geo = uint8(1) if other_b == opp_bit else uint8(2)
            else:
                r_p = r_c
                geo = uint8(0)

            key_core = perm8[(int32(r_c) << 5) | (int32(r_p) << 2) | int32(geo)]

            # 4-bit D4-invariant K_fine -> 12-bit key_k12
            if is_bonded_cat:
                has_mc = bonded_ccw if use_cw_p else bonded_cw
                has_mn = ((bcw & cw_diag_bit_cw) != uint8(0)) if use_cw_p else ((bccw & ccw_diag_bit_ccw) != uint8(0))
                r_mc = r_ccw_v if use_cw_p else r_cw_v
                r_mn = r_dg_v
                if (not has_mc) and (not has_mn):
                    bn_val = bcw if use_cw_p else bccw
                    pc_c = _popcount4(bs)
                    pc_n = _popcount4(bn_val)
                    dc_cl = uint8(1) if pc_c >= uint8(2) else uint8(0)
                    dn_cl = uint8(1) if pc_n >= uint8(2) else uint8(0)
                    key_fine = uint8((dc_cl << uint8(1)) | dn_cl)
                elif has_mc and (not has_mn):
                    key_fine = uint8(4 + ((uint8(r_mc * uint8(3) + uint8(1))) & uint8(3)))
                elif (not has_mc) and has_mn:
                    key_fine = uint8(8 + ((uint8(r_mn * uint8(3) + uint8(2))) & uint8(3)))
                else:
                    key_fine = uint8(12 + (((uint8(r_mc * uint8(5))) ^ (uint8(r_mn * uint8(3)))) & uint8(3)))
            else:
                key_fine = uint8(0)

            key_k12 = (int32(key_core) << 4) | int32(key_fine)
            acted = False

            # ---- Reaction 1 prep: Biogenic & Abiotic Catabolism ----
            l_cw = _sub_level(mcw); t_cw = _sub_tag(mcw)
            l_ccw = _sub_level(mccw); t_ccw = _sub_tag(mccw)
            l_dg = _sub_level(mdiag); t_dg = _sub_tag(mdiag)

            bio_ready = False
            bio_slot = int32(-1)  # 0=cw, 1=ccw, 2=diag
            bio_hi = uint8(0); bio_lo = uint8(0); bio_tin = uint8(0); bio_tout = uint8(0)
            if use_bio and is_bonded_cat:
                if use_k12:
                    b_lhi = bio12_lhi[key_k12]; b_tin = bio12_tin[key_k12]
                    b_llo = bio12_llo[key_k12]; b_tout = bio12_tout[key_k12]
                else:
                    b_lhi = bio8_lhi[key_core]; b_tin = bio8_tin[key_core]
                    b_llo = bio8_llo[key_core]; b_tout = bio8_tout[key_core]
                if b_lhi >= uint8(2) and es < uint8(E_MAX):
                    if l_cw == b_lhi and t_cw == b_tin:
                        bio_slot = 0
                    elif l_ccw == b_lhi and t_ccw == b_tin:
                        bio_slot = 1
                    elif l_dg == b_lhi and t_dg == b_tin:
                        bio_slot = 2
                    if bio_slot >= 0:
                        if not (b_tin == uint8(0) and b_tout != uint8(0)) or (u_cat < p_bio_gen):
                            bio_ready = True
                            bio_hi = b_lhi; bio_lo = b_llo; bio_tin = b_tin; bio_tout = b_tout

            hi_cw = l_cw if (l_cw >= uint8(2) and t_cw == uint8(0)) else uint8(0)
            hi_ccw = l_ccw if (l_ccw >= uint8(2) and t_ccw == uint8(0)) else uint8(0)
            hi_dg = l_dg if (l_dg >= uint8(2) and t_dg == uint8(0)) else uint8(0)
            ab_slot = int32(-1)
            ab_hi = uint8(0)
            if hi_cw >= uint8(2) and hi_cw >= hi_ccw and hi_cw >= hi_dg:
                ab_slot = 0; ab_hi = hi_cw
            elif hi_ccw >= uint8(2) and hi_ccw >= hi_dg:
                ab_slot = 1; ab_hi = hi_ccw
            elif hi_dg >= uint8(2):
                ab_slot = 2; ab_hi = hi_dg

            ab_ready = False
            best_lo_cat = uint8(0)
            if ab_slot >= 0 and es < uint8(E_MAX):
                best_d_cat = uint8(8)
                for ci in range(15):
                    if cat_hi[ci] == ab_hi:
                        d_ch = _popcount8(key_core ^ cat_lock[ci])
                        if d_ch < best_d_cat:
                            best_d_cat = d_ch
                            best_lo_cat = cat_lo[ci]
                p_ab_cat = _cat_prob(best_d_cat, is_bonded_cat, False)
                if u_cat < p_ab_cat:
                    ab_ready = True

            # Early CAT when es < 4
            if es < uint8(4):
                if bio_ready:
                    de = uint8(bio_hi - bio_lo - uint8(1))
                    es_new = int32(es) + int32(de)
                    es = uint8(E_MAX) if es_new > E_MAX else uint8(es_new)
                    out_m = uint8(SUB_ASH) if bio_lo == uint8(0) else uint8(2 + (bio_lo - uint8(1)) * uint8(8) + bio_tout)
                    if bio_slot == 0:
                        mcw = out_m
                    elif bio_slot == 1:
                        mccw = out_m
                    else:
                        mdiag = out_m
                    acted = True
                    if bio_tin == uint8(0) and bio_tout != uint8(0):
                        c_cat_bio_gen += uint32(1)
                    elif bio_tin != uint8(0):
                        c_cat_bio_cons += uint32(1)
                elif ab_ready:
                    de = uint8(ab_hi - best_lo_cat - uint8(1))
                    es_new = int32(es) + int32(de)
                    es = uint8(E_MAX) if es_new > E_MAX else uint8(es_new)
                    out_m = uint8(SUB_ASH) if best_lo_cat == uint8(0) else uint8(2 + (best_lo_cat - uint8(1)) * uint8(8))
                    if ab_slot == 0:
                        mcw = out_m
                    elif ab_slot == 1:
                        mccw = out_m
                    else:
                        mdiag = out_m
                    acted = True
                    c_cat_abio += uint32(1)

            # ---- Reaction 2: Template Synthesis (POLY) ----
            if is_bonded_cat and (not acted):
                d_poly = _popcount8(key_core ^ lock_poly_v)
                fine_poly_hit = use_k12 and (key_fine == lock_fine_poly_v)
                if d_poly == uint8(0):
                    p_poly = float32(1.0)
                elif d_poly == uint8(1):
                    p_poly = float32(0.50) if fine_poly_hit else float32(0.25)
                elif d_poly == uint8(2):
                    p_poly = float32(0.04)
                else:
                    p_poly = float32(0.0)

                if u_poly < p_poly:
                    s_mat = (mes & uint8(META_NASCENT_BIT)) == uint8(0)
                    cw_mat = (mcw >= uint8(MON_MIN)) and ((mecw & uint8(META_NASCENT_BIT)) == uint8(0))
                    ccw_mat = (mccw >= uint8(MON_MIN)) and ((meccw & uint8(META_NASCENT_BIT)) == uint8(0))
                    dg_mat = (mdiag >= uint8(MON_MIN)) and ((mediag & uint8(META_NASCENT_BIT)) == uint8(0))
                    cw_bmat = cw_mat and (bcw != uint8(0))
                    ccw_bmat = ccw_mat and (bccw != uint8(0))
                    dg_bmat = dg_mat and (bdiag != uint8(0))

                    is_sub_cw = (mcw >= uint8(SUB_MIN)) and (mcw <= uint8(SUB_MAX))
                    is_sub_ccw = (mccw >= uint8(SUB_MIN)) and (mccw <= uint8(SUB_MAX))
                    is_sub_dg = (mdiag >= uint8(SUB_MIN)) and (mdiag <= uint8(SUB_MAX))

                    # Priority ladder matching tclg3_cpu.py lines 767-778
                    # pmode: 1=dg1, 2=cw1, 3=ccw1, 4=cw2, 5=ccw2, 6=dg3, 7=cw3, 8=ccw3
                    pmode = int32(0)
                    if is_sub_dg and (cw_bmat or ccw_bmat):
                        pmode = 1
                    elif is_sub_cw and dg_bmat:
                        pmode = 2
                    elif is_sub_ccw and dg_bmat:
                        pmode = 3
                    elif is_sub_cw and s_mat:
                        pmode = 4
                    elif is_sub_ccw and s_mat:
                        pmode = 5
                    elif is_sub_dg and (cw_mat or ccw_mat):
                        pmode = 6
                    elif is_sub_cw and dg_mat:
                        pmode = 7
                    elif is_sub_ccw and dg_mat:
                        pmode = 8

                    if pmode > 0:
                        if pmode == 1 or pmode == 6:
                            sub_l = _sub_level(mdiag)
                        elif pmode == 2 or pmode == 4 or pmode == 7:
                            sub_l = _sub_level(mcw)
                        else:
                            sub_l = _sub_level(mccw)
                        cost_poly = uint8(5 - sub_l) if sub_l < uint8(5) else uint8(1)

                        if es >= cost_poly:
                            if pmode == 1:
                                dg_use_cw = cw_bmat and ((not ccw_bmat) or ((r_partner & uint32(2)) == uint32(0)))
                                tmpl_m = mcw if dg_use_cw else mccw
                                tmpl_iso = isocw if dg_use_cw else isoccw
                                pdir_val = uint8(s & 3) if dg_use_cw else uint8((s + 3) & 3)
                            elif pmode == 6:
                                dg_use_cw = cw_mat and ((not ccw_mat) or ((r_partner & uint32(2)) == uint32(0)))
                                tmpl_m = mcw if dg_use_cw else mccw
                                tmpl_iso = isocw if dg_use_cw else isoccw
                                pdir_val = uint8(s & 3) if dg_use_cw else uint8((s + 3) & 3)
                            elif pmode == 2 or pmode == 7:
                                tmpl_m = mdiag; tmpl_iso = isodiag; pdir_val = ccw_dir
                            elif pmode == 3 or pmode == 8:
                                tmpl_m = mdiag; tmpl_iso = isodiag; pdir_val = cw_dir
                            elif pmode == 4:
                                tmpl_m = ms; tmpl_iso = isos; pdir_val = uint8((s + 3) & 3)
                            else:  # pmode == 5
                                tmpl_m = ms; tmpl_iso = isos; pdir_val = uint8(s & 3)

                            err_eff = p_copy_err_base * float32(0.5) if (fine_poly_hit and d_poly <= uint8(1)) else p_copy_err_base
                            if u_err < err_eff:
                                prod_m = uint8((r_err_type % uint32(8)) + uint32(MON_MIN))
                            else:
                                prod_m = tmpl_m
                            nasc_me = uint8(uint8(META_NASCENT_BIT) | uint8(pdir_val << uint8(5)))

                            es = uint8(es - cost_poly)
                            if pmode == 2 or pmode == 4 or pmode == 7:
                                mcw = prod_m; ecw = uint8(0); mecw = nasc_me; isocw = tmpl_iso
                            elif pmode == 3 or pmode == 5 or pmode == 8:
                                mccw = prod_m; eccw = uint8(0); meccw = nasc_me; isoccw = tmpl_iso
                            else:
                                mdiag = prod_m; ediag = uint8(0); mediag = nasc_me; isodiag = tmpl_iso

                            acted = True
                            c_poly += uint32(1)
                            if d_poly == uint8(0):
                                c_poly_d0 += uint32(1)
                            elif d_poly == uint8(1):
                                c_poly_d1 += uint32(1)
                            elif d_poly == uint8(2):
                                c_poly_d2 += uint32(1)
                            if fine_poly_hit and d_poly <= uint8(1):
                                c_poly_fine += uint32(1)

            # ---- Reaction 3: Strictly Segregated Ligation (LIG) ----
            if (not acted) and es >= uint8(E_BOND):
                n_int_bonds = uint8(0)
                if bonded_cw:
                    n_int_bonds = uint8(n_int_bonds + 1)
                if bonded_ccw:
                    n_int_bonds = uint8(n_int_bonds + 1)
                if (bcw & cw_diag_bit_cw) != uint8(0):
                    n_int_bonds = uint8(n_int_bonds + 1)
                if (bccw & ccw_diag_bit_ccw) != uint8(0):
                    n_int_bonds = uint8(n_int_bonds + 1)

                if n_int_bonds < uint8(3):
                    d_lig = _popcount8(key_core ^ lock_lig_v)
                    p_lig = _cat_prob(d_lig, is_bonded_cat, True)
                    fine_lig_hit = use_k12 and is_bonded_cat and (key_fine == lock_fine_lig_v) and (d_lig == uint8(1))
                    p_lig_p1 = float32(0.50) if fine_lig_hit else p_lig

                    if u_lig < p_lig_p1:
                        val_s = _popcount4(bs) < _v_max(ms)
                        val_cw = _popcount4(bcw) < _v_max(mcw)
                        val_ccw = _popcount4(bccw) < _v_max(mccw)
                        val_dg = _popcount4(bdiag) < _v_max(mdiag)

                        n_s = (mes & uint8(META_NASCENT_BIT)) != uint8(0); p_s = uint8((mes >> uint8(5)) & uint8(3))
                        n_cw = (mecw & uint8(META_NASCENT_BIT)) != uint8(0); p_cw = uint8((mecw >> uint8(5)) & uint8(3))
                        n_ccw = (meccw & uint8(META_NASCENT_BIT)) != uint8(0); p_ccw = uint8((meccw >> uint8(5)) & uint8(3))
                        n_dg = (mediag & uint8(META_NASCENT_BIT)) != uint8(0); p_dg = uint8((mediag >> uint8(5)) & uint8(3))

                        d_cd = ccw_dir; d_dc = uint8(s & 3)
                        d_kd = cw_dir; d_dk = uint8((s + 3) & 3)
                        d_sc = cw_dir; d_cs = uint8((s + 3) & 3)
                        d_sk = ccw_dir; d_ks = uint8(s & 3)

                        ok_cd = (mcw >= uint8(MON_MIN)) and (mdiag >= uint8(MON_MIN)) and ((bcw & cw_diag_bit_cw) == uint8(0)) and val_cw and val_dg and (not ((n_cw and p_cw == d_cd) or (n_dg and p_dg == d_dc)))
                        ok_kd = (mccw >= uint8(MON_MIN)) and (mdiag >= uint8(MON_MIN)) and ((bccw & ccw_diag_bit_ccw) == uint8(0)) and val_ccw and val_dg and (not ((n_ccw and p_ccw == d_kd) or (n_dg and p_dg == d_dk)))
                        ok_sc = (mcw >= uint8(MON_MIN)) and (not bonded_cw) and val_s and val_cw and (not ((n_s and p_s == d_sc) or (n_cw and p_cw == d_cs)))
                        ok_sk = (mccw >= uint8(MON_MIN)) and (not bonded_ccw) and val_s and val_ccw and (not ((n_s and p_s == d_sk) or (n_ccw and p_ccw == d_ks)))

                        # Priority 1: template-guided ligation
                        lig_choice = int32(0)  # 1=cd, 2=kd, 3=sc, 4=sk
                        is_p1 = False
                        if ok_cd and _is_tpair(n_cw, p_cw, bcw, n_dg, p_dg, bdiag, d_cd):
                            lig_choice = 1; is_p1 = True
                        elif ok_kd and _is_tpair(n_ccw, p_ccw, bccw, n_dg, p_dg, bdiag, d_kd):
                            lig_choice = 2; is_p1 = True
                        elif ok_sc and _is_tpair(n_s, p_s, bs, n_cw, p_cw, bcw, d_sc):
                            lig_choice = 3; is_p1 = True
                        elif ok_sk and _is_tpair(n_s, p_s, bs, n_ccw, p_ccw, bccw, d_sk):
                            lig_choice = 4; is_p1 = True
                        else:
                            gen_mult = p_lig_gen_mult if is_bonded_cat else float32(1.0)
                            if u_lig < (p_lig * gen_mult):
                                if ok_cd and (not n_cw) and (not n_dg):
                                    lig_choice = 1
                                elif ok_kd and (not n_ccw) and (not n_dg):
                                    lig_choice = 2
                                elif ok_sc and (not n_s) and (not n_cw):
                                    lig_choice = 3
                                elif ok_sk and (not n_s) and (not n_ccw):
                                    lig_choice = 4

                        if lig_choice > 0:
                            es = uint8(es - uint8(E_BOND))
                            if lig_choice == 1:
                                bcw = uint8(bcw | cw_diag_bit_cw); bdiag = uint8(bdiag | cw_diag_bit_diag)
                            elif lig_choice == 2:
                                bccw = uint8(bccw | ccw_diag_bit_ccw); bdiag = uint8(bdiag | ccw_diag_bit_diag)
                            elif lig_choice == 3:
                                bs = uint8(bs | cw_self_bit); bcw = uint8(bcw | cw_nbr_bit)
                            else:
                                bs = uint8(bs | ccw_self_bit); bccw = uint8(bccw | ccw_nbr_bit)
                            acted = True
                            if is_p1:
                                c_lig_tmpl += uint32(1)
                            else:
                                c_lig_gen += uint32(1)
                                if is_bonded_cat:
                                    c_lig_bonded += uint32(1)
                                else:
                                    c_lig_prebio += uint32(1)

            # Late CAT when es >= 4
            if (not acted) and es >= uint8(4):
                if bio_ready:
                    de = uint8(bio_hi - bio_lo - uint8(1))
                    es_new = int32(es) + int32(de)
                    es = uint8(E_MAX) if es_new > E_MAX else uint8(es_new)
                    out_m = uint8(SUB_ASH) if bio_lo == uint8(0) else uint8(2 + (bio_lo - uint8(1)) * uint8(8) + bio_tout)
                    if bio_slot == 0:
                        mcw = out_m
                    elif bio_slot == 1:
                        mccw = out_m
                    else:
                        mdiag = out_m
                    acted = True
                    if bio_tin == uint8(0) and bio_tout != uint8(0):
                        c_cat_bio_gen += uint32(1)
                    elif bio_tin != uint8(0):
                        c_cat_bio_cons += uint32(1)
                elif ab_ready:
                    de = uint8(ab_hi - best_lo_cat - uint8(1))
                    es_new = int32(es) + int32(de)
                    es = uint8(E_MAX) if es_new > E_MAX else uint8(es_new)
                    out_m = uint8(SUB_ASH) if best_lo_cat == uint8(0) else uint8(2 + (best_lo_cat - uint8(1)) * uint8(8))
                    if ab_slot == 0:
                        mcw = out_m
                    elif ab_slot == 1:
                        mccw = out_m
                    else:
                        mdiag = out_m
                    acted = True
                    c_cat_abio += uint32(1)

            # ---- Reaction 4a: Lock-and-Key Foreign Bond Proteolysis ----
            if (not disable_pred) and is_bonded_cat and (not acted) and es >= uint8(1):
                has_e_cd = (bcw & cw_diag_bit_cw) != uint8(0)
                has_e_kd = (bccw & ccw_diag_bit_ccw) != uint8(0)
                if has_e_cd or has_e_kd:
                    if use_k12:
                        b_tgt = bond12_tgt[key_k12]
                        m_cd = (b_tgt >= int8(0)) and (uint8(b_tgt) == _pair_idx(r_cw_v, r_dg_v))
                        m_kd = (b_tgt >= int8(0)) and (uint8(b_tgt) == _pair_idx(r_ccw_v, r_dg_v))
                    else:
                        m_cd = key_core == lock_bond8[r_cw_v, r_dg_v]
                        m_kd = key_core == lock_bond8[r_ccw_v, r_dg_v]

                    p_bcd = (float32(0.3) if (_is_hydro(mcw) != uint8(0) and _is_hydro(mdiag) != uint8(0)) else float32(1.0)) if m_cd else float32(0.0)
                    p_bkd = (float32(0.3) if (_is_hydro(mccw) != uint8(0) and _is_hydro(mdiag) != uint8(0)) else float32(1.0)) if m_kd else float32(0.0)

                    if has_e_cd and u_prot < p_bcd:
                        es = uint8(es - 1)
                        bcw = uint8(bcw & (~cw_diag_bit_cw))
                        bdiag = uint8(bdiag & (~cw_diag_bit_diag))
                        acted = True
                        c_bbrk += uint32(1)
                    elif has_e_kd and u_prot < p_bkd:
                        es = uint8(es - 1)
                        bccw = uint8(bccw & (~ccw_diag_bit_ccw))
                        bdiag = uint8(bdiag & (~ccw_diag_bit_diag))
                        acted = True
                        c_bbrk += uint32(1)

            # ---- Reaction 4b: Lock-and-Key Unbonded Monomer Lysis ----
            if (not disable_pred) and is_bonded_cat and (not acted):
                ub_cw = (mcw >= uint8(MON_MIN)) and (bcw == uint8(0))
                ub_ccw = (mccw >= uint8(MON_MIN)) and (bccw == uint8(0))
                if ub_cw or ub_ccw:
                    if use_k12:
                        l_tgt = lyse12_tgt[key_k12]
                        m_lcw = (l_tgt >= int8(0)) and (uint8(l_tgt) == r_cw_v)
                        m_lccw = (l_tgt >= int8(0)) and (uint8(l_tgt) == r_ccw_v)
                    else:
                        m_lcw = key_core == lock_lyse8[r_cw_v]
                        m_lccw = key_core == lock_lyse8[r_ccw_v]

                    p_lcw = (float32(0.3) if _is_hydro(mcw) != uint8(0) else float32(1.0)) if m_lcw else float32(0.0)
                    p_lccw = (float32(0.3) if _is_hydro(mccw) != uint8(0) else float32(1.0)) if m_lccw else float32(0.0)

                    if ub_cw and u_lyse < p_lcw:
                        es_new = int32(es) + 3
                        es = uint8(E_MAX) if es_new > E_MAX else uint8(es_new)
                        mcw = uint8(SUB_ASH); ecw = uint8(0); mecw = uint8(0); isocw = uint8(0)
                        acted = True
                        c_lyse += uint32(1)
                    elif ub_ccw and u_lyse < p_lccw:
                        es_new = int32(es) + 3
                        es = uint8(E_MAX) if es_new > E_MAX else uint8(es_new)
                        mccw = uint8(SUB_ASH); eccw = uint8(0); meccw = uint8(0); isoccw = uint8(0)
                        acted = True
                        c_lyse += uint32(1)

            m[s] = ms; bo[s] = bs; en[s] = es; me[s] = mes
            m[cw] = mcw; bo[cw] = bcw; en[cw] = ecw; me[cw] = mecw
            m[ccw] = mccw; bo[ccw] = bccw; en[ccw] = eccw; me[ccw] = meccw
            m[diag] = mdiag; bo[diag] = bdiag; en[diag] = ediag; me[diag] = mediag
            if has_iso != 0:
                iso[s] = isos; iso[cw] = isocw; iso[ccw] = isoccw; iso[diag] = isodiag

        # ------------------------------------------------------------------
        # Sub-phase 3: Thermal Bond Breaking, Unbonded Monomer Decay & H-Bond Unzipping
        # ------------------------------------------------------------------
        if temp > float32(0.0):
            for k in range(4):
                u_slot = (rot + k) & 3
                v_slot = (u_slot + 1) & 3
                u_bit = uint8(1 << ((u_slot + 1) & 3))
                v_bit = uint8(1 << ((u_slot + 3) & 3))
                rng_s, u_brk = _rng_next_f32(rng_s)
                if (bo[u_slot] & u_bit) != uint8(0) and u_brk < temp:
                    bo[u_slot] = uint8(bo[u_slot] & (~u_bit))
                    bo[v_slot] = uint8(bo[v_slot] & (~v_bit))

            for k in range(4):
                s = (rot + k) & 3
                rng_s, u_dec = _rng_next_f32(rng_s)
                if m[s] >= uint8(MON_MIN) and bo[s] == uint8(0) and u_dec < temp:
                    m[s] = uint8(SUB_ASH); en[s] = uint8(0); me[s] = uint8(0)
                    if has_iso != 0:
                        iso[s] = uint8(0)

        p_uz = p_unzip_arr[b]
        for k in range(4):
            s = (rot + k) & 3
            cw = (s + 1) & 3
            ccw = (s + 3) & 3
            cw_dir = uint8((s + 1) & 3)
            ccw_dir = uint8((s + 2) & 3)
            rng_s, u_uz = _rng_next_f32(rng_s)
            mes = me[s]
            if (mes & uint8(META_NASCENT_BIT)) != uint8(0):
                pdir = uint8((mes >> uint8(5)) & uint8(3))
                tmpl_gone = (pdir == cw_dir and m[cw] < uint8(MON_MIN)) or (pdir == ccw_dir and m[ccw] < uint8(MON_MIN))
                if tmpl_gone or u_uz < p_uz:
                    me[s] = uint8(mes & uint8(META_LOW_MASK))

        # ------------------------------------------------------------------
        # Sub-phase 4a: Fickian Covalent Energy Conduction & Prebiotic Collisional Cap
        # ------------------------------------------------------------------
        has_bonded_h = False
        for i in range(4):
            if _is_hydro(m[i]) != uint8(0) and bo[i] != uint8(0):
                has_bonded_h = True
                break

        for k in range(4):
            u_slot = (rot + k) & 3
            v_slot = (u_slot + 1) & 3
            u_bit = uint8(1 << ((u_slot + 1) & 3))
            rng_s, u_cond = _rng_next_f32(rng_s)
            bu = bo[u_slot]; bv = bo[v_slot]
            eu = en[u_slot]; ev = en[v_slot]
            if (bu & u_bit) != uint8(0):
                if eu >= uint8(ev + 1) and ev < uint8(E_MAX) and u_cond < float32(0.5):
                    eu = uint8(eu - 1); ev = uint8(ev + 1)
                elif ev >= uint8(eu + 1) and eu < uint8(E_MAX) and u_cond < float32(0.5):
                    ev = uint8(ev - 1); eu = uint8(eu + 1)
            elif (not has_bonded_h) and bu == uint8(0) and bv == uint8(0) and m[u_slot] >= uint8(MON_MIN) and m[v_slot] >= uint8(MON_MIN):
                if eu >= uint8(4) and ev < uint8(3):
                    need = uint8(3 - ev); avail = uint8(eu - 1)
                    tx = need if need < avail else avail
                    eu = uint8(eu - tx); ev = uint8(ev + tx)
                elif ev >= uint8(4) and eu < uint8(3):
                    need = uint8(3 - eu); avail = uint8(ev - 1)
                    tx = need if need < avail else avail
                    ev = uint8(ev - tx); eu = uint8(eu + tx)
            en[u_slot] = eu; en[v_slot] = ev

        # ------------------------------------------------------------------
        # Sub-phase 4b: Orthogonal Passive Diffusion (Semipermeable H + Curvature)
        # ------------------------------------------------------------------
        rng_s, r_ax = _rng_next_u32(rng_s)
        axis = int32(r_ax & uint32(1))
        p_diff_base = p_diff_arr[b]
        p_diff_eff = p_diff_base * hydro_bar if has_bonded_h else p_diff_base
        aff_suppress = float32(1.0) - float32(0.8) * aff_arr[b]

        pw = cuda.local.array(4, dtype=uint8)
        for i in range(4):
            if bo[i] != uint8(0):
                pw[i] = uint8(2) if _is_hydro(m[i]) != uint8(0) else uint8(1)
            else:
                pw[i] = uint8(0)

        for p_idx in range(2):
            if p_idx == 0:
                u_slot = int32(0)
                v_slot = int32(1) if axis == 0 else int32(3)
            else:
                u_slot = int32(3) if axis == 0 else int32(1)
                v_slot = int32(2)

            rng_s, u_sw = _rng_next_f32(rng_s)
            mu = m[u_slot]; mv = m[v_slot]
            if bo[u_slot] == uint8(0) and bo[v_slot] == uint8(0) and mu != mv:
                u_other = (v_slot + 2) & 3
                v_other = (u_slot + 2) & 3
                wu = pw[u_other]; wv = pw[v_other]
                moving_away = ((mu > uint8(0)) and (mv == uint8(0)) and (wu > wv)) or ((mv > uint8(0)) and (mu == uint8(0)) and (wv > wu))

                if use_stokes:
                    pc_u = _p_cross(mu); pc_v = _p_cross(mv)
                    p_semi = pc_u if pc_u < pc_v else pc_v
                    p_base = p_diff_base * p_semi if has_bonded_h else p_diff_base
                    p_sw = p_base * aff_suppress if moving_away else p_base
                    n_h_blk = uint8(_is_hydro(m[0]) + _is_hydro(m[1]) + _is_hydro(m[2]) + _is_hydro(m[3]))
                    if n_h_blk >= uint8(3):
                        h_u = _is_hydro(mu) != uint8(0); h_v = _is_hydro(mv) != uint8(0)
                        h_uo = _is_hydro(m[u_other]) != uint8(0); h_vo = _is_hydro(m[v_other]) != uint8(0)
                        if (h_u and (not h_v) and h_vo and (not h_uo)) or (h_v and (not h_u) and h_uo and (not h_vo)):
                            p_sw = p_sw * float32(0.15)
                else:
                    p_sw = p_diff_eff * aff_suppress if moving_away else p_diff_eff

                meu = me[u_slot]; mev = me[v_slot]
                if ((meu & uint8(META_NASCENT_BIT)) != uint8(0)) or ((mev & uint8(META_NASCENT_BIT)) != uint8(0)):
                    p_sw = p_sw * float32(0.05)

                if u_sw < p_sw:
                    m[u_slot] = mv; m[v_slot] = mu
                    eu_t = en[u_slot]; en[u_slot] = en[v_slot]; en[v_slot] = eu_t
                    me[u_slot] = uint8(mev & uint8(META_LOW_MASK))
                    me[v_slot] = uint8(meu & uint8(META_LOW_MASK))
                    if has_iso != 0:
                        iu_t = iso[u_slot]; iso[u_slot] = iso[v_slot]; iso[v_slot] = iu_t

        # ------------------------------------------------------------------
        # Sub-phase 4c: Polymer Mobility (Pivot/Kink + Stokes + Curvature + Semipermeable H)
        # ------------------------------------------------------------------
        p_poly_base = p_poly_scale_arr[b] * temp
        if p_poly_base > float32(0.5):
            p_poly_base = float32(0.5)

        if p_poly_base > float32(0.0):
            moved = False
            for k in range(4):
                u_slot = (rot + k) & 3
                cw_slot = (u_slot + 1) & 3
                v_slot = (u_slot + 2) & 3
                ccw_slot = (u_slot + 3) & 3

                cw_self_bit = uint8(1 << ((u_slot + 1) & 3))
                cw_nbr_bit = uint8(1 << ((u_slot + 3) & 3))
                ccw_self_bit = uint8(1 << ((u_slot + 2) & 3))
                ccw_nbr_bit = uint8(1 << (u_slot & 3))
                cw_diag_bit_cw = ccw_self_bit; cw_diag_bit_diag = ccw_nbr_bit
                ccw_diag_bit_ccw = cw_self_bit; ccw_diag_bit_diag = cw_nbr_bit

                rng_s, u_pm = _rng_next_f32(rng_s)
                if moved:
                    continue

                mu = m[u_slot]; bu = bo[u_slot]; mv = m[v_slot]; bv = bo[v_slot]
                is_piv_cw = bu == cw_self_bit
                is_piv_ccw = bu == ccw_self_bit
                is_kink = bu == uint8(cw_self_bit | ccw_self_bit)
                if not (is_piv_cw or is_piv_ccw or is_kink):
                    continue

                is_h_u = _is_hydro(mu) != uint8(0)
                if use_stokes:
                    target_ok = (bv == uint8(0)) if is_h_u else (mv == uint8(VACUUM))
                    if not target_ok:
                        continue
                    deg_u = float32(_popcount4(bu))
                    stokes_m = float32(1.0) / (float32(1.0) + stokes_a * deg_u)
                    cross_m = _p_cross(mv) if is_h_u else float32(1.0)
                    n_h_orth = uint8(_is_hydro(m[cw_slot]) + _is_hydro(m[ccw_slot]))
                    n_h_blk = uint8(_is_hydro(mu) + _is_hydro(mv) + n_h_orth)
                    curv_m = float32(0.15) if (is_h_u and (n_h_orth >= uint8(2) or n_h_blk >= uint8(3))) else float32(1.0)
                    p_pm = p_poly_base * stokes_m * cross_m * curv_m
                else:
                    if mv != uint8(VACUUM):
                        continue
                    p_pm = p_poly_base * hydro_bar if is_h_u else p_poly_base

                if u_pm < p_pm:
                    bo[u_slot] = uint8(0)
                    if is_piv_cw:
                        bo[v_slot] = cw_diag_bit_diag
                        bo[cw_slot] = uint8((bo[cw_slot] & (~cw_nbr_bit)) | cw_diag_bit_cw)
                    elif is_piv_ccw:
                        bo[v_slot] = ccw_diag_bit_diag
                        bo[ccw_slot] = uint8((bo[ccw_slot] & (~ccw_nbr_bit)) | ccw_diag_bit_ccw)
                    else:
                        bo[v_slot] = uint8(cw_diag_bit_diag | ccw_diag_bit_diag)
                        bo[cw_slot] = uint8((bo[cw_slot] & (~cw_nbr_bit)) | cw_diag_bit_cw)
                        bo[ccw_slot] = uint8((bo[ccw_slot] & (~ccw_nbr_bit)) | ccw_diag_bit_ccw)

                    m[u_slot] = mv; m[v_slot] = mu
                    eu_t = en[u_slot]; en[u_slot] = en[v_slot]; en[v_slot] = eu_t
                    meu = me[u_slot]; mev = me[v_slot]
                    me[u_slot] = uint8(mev & uint8(META_LOW_MASK))
                    me[v_slot] = uint8(meu & uint8(META_LOW_MASK))
                    if has_iso != 0:
                        iu_t = iso[u_slot]; iso[u_slot] = iso[v_slot]; iso[v_slot] = iu_t
                    moved = True

        # Store 2x2 block back to global memory
        matter[b, y0, x0] = m[0]; matter[b, y0, x1] = m[1]; matter[b, y1, x1] = m[2]; matter[b, y1, x0] = m[3]
        bonds[b, y0, x0] = bo[0]; bonds[b, y0, x1] = bo[1]; bonds[b, y1, x1] = bo[2]; bonds[b, y1, x0] = bo[3]
        energy[b, y0, x0] = en[0]; energy[b, y0, x1] = en[1]; energy[b, y1, x1] = en[2]; energy[b, y1, x0] = en[3]
        meta[b, y0, x0] = me[0]; meta[b, y0, x1] = me[1]; meta[b, y1, x1] = me[2]; meta[b, y1, x0] = me[3]
        if has_iso != 0:
            iso_tag[b, y0, x0] = iso[0]; iso_tag[b, y0, x1] = iso[1]
            iso_tag[b, y1, x1] = iso[2]; iso_tag[b, y1, x0] = iso[3]

        # Atomic add passive flux counters (only when non-zero to avoid contention)
        if c_sub_dec != uint32(0):
            cuda.atomic.add(flux_out, (b, FLUX_SUB_DECAY), c_sub_dec)
        if c_cat_abio != uint32(0):
            cuda.atomic.add(flux_out, (b, FLUX_CAT_ABIO), c_cat_abio)
        if c_cat_bio_gen != uint32(0):
            cuda.atomic.add(flux_out, (b, FLUX_CAT_BIO_GEN), c_cat_bio_gen)
        if c_cat_bio_cons != uint32(0):
            cuda.atomic.add(flux_out, (b, FLUX_CAT_BIO_CONS), c_cat_bio_cons)
        if c_poly != uint32(0):
            cuda.atomic.add(flux_out, (b, FLUX_POLY), c_poly)
        if c_poly_d0 != uint32(0):
            cuda.atomic.add(flux_out, (b, FLUX_POLY_D0), c_poly_d0)
        if c_poly_d1 != uint32(0):
            cuda.atomic.add(flux_out, (b, FLUX_POLY_D1), c_poly_d1)
        if c_poly_d2 != uint32(0):
            cuda.atomic.add(flux_out, (b, FLUX_POLY_D2), c_poly_d2)
        if c_poly_fine != uint32(0):
            cuda.atomic.add(flux_out, (b, FLUX_POLY_FINE_HIT), c_poly_fine)
        if c_lig_tmpl != uint32(0):
            cuda.atomic.add(flux_out, (b, FLUX_LIG_TMPL), c_lig_tmpl)
        if c_lig_gen != uint32(0):
            cuda.atomic.add(flux_out, (b, FLUX_LIG_GEN), c_lig_gen)
        if c_lig_prebio != uint32(0):
            cuda.atomic.add(flux_out, (b, FLUX_LIG_GEN_PREBIO), c_lig_prebio)
        if c_lig_bonded != uint32(0):
            cuda.atomic.add(flux_out, (b, FLUX_LIG_GEN_BONDED), c_lig_bonded)
        if c_bbrk != uint32(0):
            cuda.atomic.add(flux_out, (b, FLUX_BOND_BREAK), c_bbrk)
        if c_lyse != uint32(0):
            cuda.atomic.add(flux_out, (b, FLUX_LYSE), c_lyse)
        if c_photolyse != uint32(0):
            cuda.atomic.add(flux_out, (b, FLUX_PHOTOLYSE), c_photolyse)


class TCLG3GPUSimulator:
    """High-level batched CUDA driver for TCLG v3.0 with checkpoint save/load."""

    def __init__(
        self,
        state: LatticeStateV3,
        params: PhysicsParamsV3 | Sequence[PhysicsParamsV3],
        seed: int = 0,
        chem: dict | None = None,
        threads_per_block: int = 256,
    ) -> None:
        if not HAS_CUDA:
            raise RuntimeError("CUDA GPU not available")
        self.batch, self.h, self.w = state.matter.shape
        self.bh = self.h // 2
        self.bw = self.w // 2
        self.seed = int(seed)
        self.step = int(state.step)
        self.tpb = int(threads_per_block)
        self.grid = (self.batch * self.bh * self.bw + self.tpb - 1) // self.tpb

        if isinstance(params, PhysicsParamsV3):
            self.params_list = [params] * self.batch
        else:
            if len(params) != self.batch:
                raise ValueError(f"Expected {self.batch} PhysicsParamsV3, got {len(params)}")
            self.params_list = list(params)

        ch = DEFAULT_CHEM_V3 if chem is None else chem
        self.chem = ch

        # Upload lattice tensors
        self.d_matter = cuda.to_device(np.ascontiguousarray(state.matter, dtype=np.uint8))
        self.d_bonds = cuda.to_device(np.ascontiguousarray(state.bonds, dtype=np.uint8))
        self.d_energy = cuda.to_device(np.ascontiguousarray(state.energy, dtype=np.uint8))
        self.d_meta = cuda.to_device(np.ascontiguousarray(state.meta, dtype=np.uint8))

        ef = np.asarray(state.e_field, dtype=np.float32)
        if ef.ndim == 2:
            self.ef_is_3d = 0
            ef_dev = np.ascontiguousarray(ef[None, :, :], dtype=np.float32)
        else:
            self.ef_is_3d = 1
            ef_dev = np.ascontiguousarray(ef, dtype=np.float32)
        self.d_ef = cuda.to_device(ef_dev)

        self.has_iso = 1 if state.iso_tag is not None else 0
        if self.has_iso:
            self.d_iso = cuda.to_device(np.ascontiguousarray(state.iso_tag, dtype=np.uint8))
        else:
            self.d_iso = cuda.to_device(np.zeros((1, 1, 1), dtype=np.uint8))

        # Upload per-world parameter arrays
        def _f32(attr: str):
            return cuda.to_device(np.ascontiguousarray([getattr(p, attr) for p in self.params_list], dtype=np.float32))

        def _i32(attr: str):
            return cuda.to_device(np.ascontiguousarray([int(getattr(p, attr)) for p in self.params_list], dtype=np.int32))

        def _u8(attr: str):
            return cuda.to_device(np.ascontiguousarray([int(getattr(p, attr)) for p in self.params_list], dtype=np.uint8))

        self.d_temp = _f32("temperature")
        self.d_photo = _f32("photo_inflow")
        self.d_pdiss = _f32("p_diss")
        self.d_pdiff = _f32("p_diff")
        self.d_ppoly = _f32("p_poly_move_scale")
        self.d_hbar = _f32("hydro_barrier")
        self.d_aff = _f32("affinity_bias")
        self.d_punzip = _f32("p_unzip")
        self.d_pliggen = _f32("p_lig_gen_mult")
        self.d_pcerr = _f32("p_copy_err")
        self.d_dayp = _i32("day_period")
        self.d_driftp = _i32("light_drift_period")
        self.d_dpred = _u8("disable_predation")
        self.d_en_bio = _u8("enable_bio_tags")
        self.d_en_k12 = _u8("enable_k12")
        self.d_en_stokes = _u8("enable_stokes_mem")
        self.d_stokes_a = _f32("stokes_alpha")
        self.d_pphotolyse = _f32("p_photolyse_eff")
        self.d_pbiogen = _f32("p_bio_gen")

        # Upload chemistry tables
        cat_lock_arr = np.array([int(ch["LOCK_CAT"][hi, lo]) for hi, lo in CAT_CHANNELS], dtype=np.uint8)
        self.d_perm8 = cuda.to_device(np.ascontiguousarray(ch["PERM8"], dtype=np.uint8))
        self.d_cat_hi = cuda.to_device(np.ascontiguousarray(CAT_HI_ARR, dtype=np.uint8))
        self.d_cat_lo = cuda.to_device(np.ascontiguousarray(CAT_LO_ARR, dtype=np.uint8))
        self.d_cat_lock = cuda.to_device(np.ascontiguousarray(cat_lock_arr, dtype=np.uint8))
        self.lock_poly_v = np.uint8(ch["LOCK_POLY"])
        self.lock_lig_v = np.uint8(ch["LOCK_LIG"])
        self.lock_fine_poly_v = np.uint8(ch["LOCK_FINE_POLY"])
        self.lock_fine_lig_v = np.uint8(ch["LOCK_FINE_LIG"])
        self.d_lyse8 = cuda.to_device(np.ascontiguousarray(ch["LOCK_LYSE8"], dtype=np.uint8))
        self.d_bond8 = cuda.to_device(np.ascontiguousarray(ch["LOCK_BOND8"], dtype=np.uint8))
        self.d_bio12_lhi = cuda.to_device(np.ascontiguousarray(ch["BIO12_LHI"], dtype=np.uint8))
        self.d_bio12_tin = cuda.to_device(np.ascontiguousarray(ch["BIO12_TIN"], dtype=np.uint8))
        self.d_bio12_llo = cuda.to_device(np.ascontiguousarray(ch["BIO12_LLO"], dtype=np.uint8))
        self.d_bio12_tout = cuda.to_device(np.ascontiguousarray(ch["BIO12_TOUT"], dtype=np.uint8))
        self.d_bio8_lhi = cuda.to_device(np.ascontiguousarray(ch["BIO8_LHI"], dtype=np.uint8))
        self.d_bio8_tin = cuda.to_device(np.ascontiguousarray(ch["BIO8_TIN"], dtype=np.uint8))
        self.d_bio8_llo = cuda.to_device(np.ascontiguousarray(ch["BIO8_LLO"], dtype=np.uint8))
        self.d_bio8_tout = cuda.to_device(np.ascontiguousarray(ch["BIO8_TOUT"], dtype=np.uint8))
        self.d_lyse12 = cuda.to_device(np.ascontiguousarray(ch["LYSE12_TARGET"], dtype=np.int8))
        self.d_bond12 = cuda.to_device(np.ascontiguousarray(ch["BOND12_TARGET"], dtype=np.int8))

        # Passive flux accumulators
        self.d_flux = cuda.to_device(np.zeros((self.batch, NUM_FLUX_V3), dtype=np.uint64))

    def run(self, n_steps: int) -> None:
        for _ in range(n_steps):
            oy, ox = MARGOLUS_OFFSETS[self.step & 3]
            _tclg3_step_kernel[self.grid, self.tpb](
                self.d_matter, self.d_bonds, self.d_energy, self.d_meta, self.d_ef,
                self.d_iso, np.int32(self.has_iso),
                np.int64(self.step), np.uint32(self.seed), np.int32(oy), np.int32(ox), np.int32(self.ef_is_3d),
                self.d_temp, self.d_photo, self.d_pdiss, self.d_pdiff, self.d_ppoly,
                self.d_hbar, self.d_aff, self.d_punzip, self.d_pliggen, self.d_pcerr,
                self.d_dayp, self.d_driftp, self.d_dpred,
                self.d_en_bio, self.d_en_k12, self.d_en_stokes, self.d_stokes_a,
                self.d_pphotolyse, self.d_pbiogen,
                self.d_perm8, self.d_cat_hi, self.d_cat_lo, self.d_cat_lock,
                self.lock_poly_v, self.lock_lig_v, self.lock_fine_poly_v, self.lock_fine_lig_v,
                self.d_lyse8, self.d_bond8,
                self.d_bio12_lhi, self.d_bio12_tin, self.d_bio12_llo, self.d_bio12_tout,
                self.d_bio8_lhi, self.d_bio8_tin, self.d_bio8_llo, self.d_bio8_tout,
                self.d_lyse12, self.d_bond12,
                self.d_flux,
            )
            self.step += 1

    def synchronize(self) -> None:
        cuda.synchronize()

    def reset_flux(self) -> None:
        self.d_flux.copy_to_device(np.zeros((self.batch, NUM_FLUX_V3), dtype=np.uint64))

    def read_flux(self, reset: bool = False) -> np.ndarray:
        self.synchronize()
        arr = self.d_flux.copy_to_host()
        if reset:
            self.reset_flux()
        return arr

    def to_host_state(self) -> LatticeStateV3:
        self.synchronize()
        ef = self.d_ef.copy_to_host()
        if self.ef_is_3d == 0:
            ef = ef[0]
        iso = self.d_iso.copy_to_host() if self.has_iso else None
        return LatticeStateV3(
            matter=self.d_matter.copy_to_host(),
            bonds=self.d_bonds.copy_to_host(),
            energy=self.d_energy.copy_to_host(),
            meta=self.d_meta.copy_to_host(),
            e_field=ef,
            step=self.step,
            iso_tag=iso,
        )

    def save_checkpoint(self, path: str | Path) -> None:
        st = self.to_host_state()
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "matter": st.matter,
            "bonds": st.bonds,
            "energy": st.energy,
            "meta": st.meta,
            "e_field": st.e_field,
            "step": np.int64(st.step),
            "seed": np.int64(self.seed),
            "params_json": np.array(json.dumps([asdict(x) for x in self.params_list])),
        }
        if st.iso_tag is not None:
            payload["iso_tag"] = st.iso_tag
        np.savez_compressed(p, **payload)

    @classmethod
    def load_checkpoint(cls, path: str | Path, chem: dict | None = None) -> "TCLG3GPUSimulator":
        d = np.load(path, allow_pickle=False)
        params_raw = json.loads(str(d["params_json"]))
        params_list = [PhysicsParamsV3(**p) for p in params_raw]
        iso = d["iso_tag"] if "iso_tag" in d else None
        st = LatticeStateV3(
            matter=d["matter"],
            bonds=d["bonds"],
            energy=d["energy"],
            meta=d["meta"],
            e_field=d["e_field"],
            step=int(d["step"]),
            iso_tag=iso,
        )
        return cls(st, params_list, seed=int(d["seed"]), chem=chem)
