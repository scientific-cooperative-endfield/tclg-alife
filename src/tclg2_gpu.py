"""High-performance batched Numba CUDA GPU kernel for TCLG v2.0 ("Zero Verbs Chemistry").

Implements the exact bit-for-bit specification in spec/physics_v2.md matching src/tclg2_cpu.py.
Supports both single PhysicsParamsV2 (broadcast to B worlds) and per-world batched
PhysicsParamsV2 arrays for 64-way simultaneous phase-diagram sweeps on Google Colab T4.

Passive per-world telemetry accumulators (zero effect on PRNG or state):
  - flux_cat_chan[B, 15]: firing counts for each of the 15 syntrophic channels S_hi -> S_lo
  - flux_misc[B, 6]: [flux_sub_decay, flux_poly, flux_lig_tmpl, flux_lig_gen, flux_bond_break, flux_lyse]
"""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from typing import Sequence
import numpy as np

from src.tclg2_cpu import (
    CAT_CHANNELS,
    E_BOND,
    E_MAX,
    LOCK_BOND,
    LOCK_CAT,
    LOCK_LIG,
    LOCK_LYSE,
    LOCK_POLY,
    MARGOLUS_OFFSETS,
    META_LOW_MASK,
    META_NASCENT_BIT,
    MON_MIN,
    PERM8,
    SUB_MAX,
    SUB_MIN,
    VACUUM,
    LatticeStateV2,
    PhysicsParamsV2,
)

try:
    import numba
    from numba import cuda, float32, int32, int64, uint8, uint32
    HAS_CUDA = cuda.is_available()
except Exception:  # pragma: no cover - Termux CPU has no CUDA
    numba = None
    cuda = None
    HAS_CUDA = False


# Pre-flattened 15 syntrophic catabolism channel tables in exact CAT_CHANNELS order
CAT_HI_ARR = np.array([hi for hi, _ in CAT_CHANNELS], dtype=np.uint8)
CAT_LO_ARR = np.array([lo for _, lo in CAT_CHANNELS], dtype=np.uint8)
CAT_LOCK_ARR = np.array([int(LOCK_CAT[hi, lo]) for hi, lo in CAT_CHANNELS], dtype=np.uint8)

FLUX_SUB_DECAY = 0
FLUX_POLY_D0 = 1
FLUX_POLY_D1 = 2
FLUX_POLY_D2 = 3
FLUX_LIG_TMPL_D0 = 4
FLUX_LIG_TMPL_D1 = 5
FLUX_LIG_TMPL_D2 = 6
FLUX_LIG_GEN_D0 = 7
FLUX_LIG_GEN_D1 = 8
FLUX_LIG_GEN_D2 = 9
FLUX_BOND_BREAK = 10
FLUX_LYSE = 11
FLUX_LIG_GEN_PREBIO = 12
FLUX_LIG_GEN_BONDED = 13
NUM_MISC_FLUX = 14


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
    def _tclg2_step_kernel(
        matter,           # (B, H, W) uint8
        bonds,            # (B, H, W) uint8
        energy,           # (B, H, W) uint8
        meta,             # (B, H, W) uint8
        iso_tag,          # (B, H, W) uint8 (strictly passive, only touched if use_iso != 0)
        e_field,          # (B, H, W) float32
        # Chemistry lookup tables (read-only)
        perm8,            # (256,) uint8
        cat_hi,           # (15,) uint8
        cat_lo,           # (15,) uint8
        cat_lock,         # (15,) uint8
        lock_lyse,        # (8,) uint8
        lock_bond,        # (8, 8) uint8
        lock_poly_val,    # uint8
        lock_lig_val,     # uint8
        # Per-world physics arrays of shape (B,)
        p_temp,           # float32
        p_photo,          # float32
        p_diss_arr,       # float32
        p_diff_arr,       # float32
        p_pm_scale,       # float32
        p_hydro_bar,      # float32
        p_aff_bias,       # float32
        p_unzip_arr,      # float32
        p_lig_gen_arr,    # float32
        p_prebio_mode,    # int32 (0=v2.1, 1=soft, 2=dimer-only)
        p_copy_err_arr,   # float32
        p_day_period,     # int32
        p_drift_per,      # int32
        p_dis_pred,       # int32 (0=normal, 1=KO_PRED)
        # Step scalars
        step_idx,         # int32
        seed,             # uint32
        oy,               # int32
        ox,               # int32
        use_iso,          # int32 (0 or 1)
        # Passive telemetry accumulators
        flux_cat_chan,    # (B, 15) int64
        flux_misc,        # (B, 14) int64
        record_flux,      # int32 (0 or 1)
    ):
        b = cuda.blockIdx.z
        by = cuda.blockIdx.y * cuda.blockDim.y + cuda.threadIdx.y
        bx = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x

        B = matter.shape[0]
        H = matter.shape[1]
        W = matter.shape[2]
        bh = H >> 1
        bw = W >> 1
        if b >= B or by >= bh or bx >= bw:
            return

        # Toroidal coordinates of the 4 Margolus slots: 0=NW, 1=NE, 2=SE, 3=SW
        y0 = (by * 2 + oy) % H
        x0 = (bx * 2 + ox) % W
        y1 = (y0 + 1) % H
        x1 = (x0 + 1) % W

        ys = cuda.local.array(4, dtype=int32)
        xs = cuda.local.array(4, dtype=int32)
        ys[0] = y0; xs[0] = x0
        ys[1] = y0; xs[1] = x1
        ys[2] = y1; xs[2] = x1
        ys[3] = y1; xs[3] = x0

        # Load block state into fast local arrays
        m = cuda.local.array(4, dtype=uint8)
        bo = cuda.local.array(4, dtype=uint8)
        en = cuda.local.array(4, dtype=uint8)
        me = cuda.local.array(4, dtype=uint8)
        iso = cuda.local.array(4, dtype=uint8)
        ef = cuda.local.array(4, dtype=float32)

        drift_per = p_drift_per[b]
        drift = int32(0)
        if drift_per > int32(0):
            drift = (step_idx // drift_per) % W

        for i in range(4):
            yy = ys[i]
            xx = xs[i]
            m[i] = matter[b, yy, xx]
            bo[i] = bonds[b, yy, xx]
            en[i] = energy[b, yy, xx]
            me[i] = meta[b, yy, xx]
            iso[i] = iso_tag[b, yy, xx] if use_iso != int32(0) else uint8(0)
            ex = xx - drift
            if ex < 0:
                ex += W
            ef[i] = e_field[b, yy, ex]

        # Stateless counter-based PRNG matching _BlockPRNG bit-for-bit
        rs = uint32(seed)
        rs = _hash32_dev(rs ^ uint32(uint32(b) * uint32(0x9E3779B1)))
        rs = _hash32_dev(rs ^ uint32(uint32(step_idx) * uint32(0x85EBCA77)))
        rs = _hash32_dev(rs ^ uint32(uint32(by) * uint32(0xC2B2AE3D)))
        rs = _hash32_dev(rs ^ uint32(uint32(bx) * uint32(0x27D4EB2F)))

        rs, r_rot = _rng_next_u32(rs)
        rot = int32(r_rot & uint32(3))

        # World physics parameters
        temp = p_temp[b]
        p_sub_dec = float32(0.5) * temp
        if p_sub_dec > float32(1.0):
            p_sub_dec = float32(1.0)
        p_copy_err = p_copy_err_arr[b]

        day_per = p_day_period[b]
        is_day = (day_per == int32(0)) or ((step_idx % day_per) < (day_per // int32(2)))
        photo_eff = p_photo[b] if is_day else float32(0.0)
        p_diss = p_diss_arr[b]
        hydro_bar = p_hydro_bar[b]
        p_lig_gen = p_lig_gen_arr[b]
        prebio_mode = p_prebio_mode[b]
        dis_pred = p_dis_pred[b] != int32(0)

        # Local flux counters (flushed once per block at end)
        l_sub_dec = int32(0)
        l_poly_d0 = int32(0); l_poly_d1 = int32(0); l_poly_d2 = int32(0)
        l_lt_d0 = int32(0); l_lt_d1 = int32(0); l_lt_d2 = int32(0)
        l_lg_d0 = int32(0); l_lg_d1 = int32(0); l_lg_d2 = int32(0)
        l_lg_prebio = int32(0); l_lg_bonded = int32(0)
        l_prot = int32(0)
        l_lyse = int32(0)

        # ------------------------------------------------------------------
        # Sub-phase 1: Photochemical Pumping, Dissipation & Substrate Relaxation
        # ------------------------------------------------------------------
        for k in range(4):
            s = (rot + k) & 3
            rs, u_photo = _rng_next_f32(rs)
            rs, u_diss = _rng_next_f32(rs)
            rs, u_sdec = _rng_next_f32(rs)

            ms = m[s]
            es = en[s]

            if photo_eff > float32(0.0):
                p_p = photo_eff * ef[s]
                if p_p > float32(1.0):
                    p_p = float32(1.0)
                if ms >= uint8(SUB_MIN) and ms < uint8(SUB_MAX) and u_photo < p_p:
                    ms = uint8(ms + uint8(1))

            if es > uint8(0) and u_diss < p_diss:
                es = uint8(es - uint8(1))

            if p_sub_dec > float32(0.0):
                if ms >= uint8(SUB_MIN + 1) and ms <= uint8(SUB_MAX) and u_sdec < p_sub_dec:
                    ms = uint8(ms - uint8(1))
                    l_sub_dec += int32(1)

            m[s] = ms
            en[s] = es

        # ------------------------------------------------------------------
        # Sub-phase 2: Emergent 2D-Folding & Lock-and-Key Catalysis
        # ------------------------------------------------------------------
        for k in range(4):
            s = (rot + k) & 3
            cw = (s + 1) & 3
            ccw = (s + 3) & 3
            diag = (s + 2) & 3

            cw_dir = uint8((s + 1) & 3)
            ccw_dir = uint8((s + 2) & 3)
            cw_self_bit = uint8(uint8(1) << cw_dir)
            cw_nbr_bit = uint8(uint8(1) << uint8((s + 3) & 3))
            ccw_self_bit = uint8(uint8(1) << ccw_dir)
            ccw_nbr_bit = uint8(uint8(1) << uint8(s & 3))
            cw_diag_bit_cw = ccw_self_bit
            cw_diag_bit_diag = ccw_nbr_bit
            ccw_diag_bit_ccw = cw_self_bit
            ccw_diag_bit_diag = cw_nbr_bit

            # Fixed-schedule PRNG draws (exact match with CPU)
            rs, r_partner = _rng_next_u32(rs)
            rs, u_cat = _rng_next_f32(rs)
            rs, u_poly = _rng_next_f32(rs)
            rs, u_err = _rng_next_f32(rs)
            rs, r_err_type = _rng_next_u32(rs)
            rs, u_lig = _rng_next_f32(rs)
            rs, u_prot = _rng_next_f32(rs)
            rs, u_lyse = _rng_next_f32(rs)

            ms = m[s]; bs = bo[s]; es = en[s]; mes = me[s]
            mcw = m[cw]; bcw = bo[cw]; ecw = en[cw]; mecw = me[cw]
            mccw = m[ccw]; bccw = bo[ccw]; eccw = en[ccw]; meccw = me[ccw]
            mdiag = m[diag]; bdiag = bo[diag]; ediag = en[diag]; mediag = me[diag]

            is_mon_s = ms >= uint8(MON_MIN)
            bonded_cw = (bs & cw_self_bit) != uint8(0)
            bonded_ccw = (bs & ccw_self_bit) != uint8(0)
            has_int_bond = bonded_cw or bonded_ccw
            is_unbonded_s = bs == uint8(0)

            can_act = is_mon_s and (has_int_bond or is_unbonded_s)
            if not can_act:
                continue

            is_bonded_cat = is_mon_s and has_int_bond

            # Compute D4-invariant 8-bit fold key K
            use_cw_p = bonded_cw and ((not bonded_ccw) or ((r_partner & uint32(1)) == uint32(0)))
            d_cp = cw_dir if use_cw_p else ccw_dir
            r_c = uint8(ms - uint8(MON_MIN))
            if is_bonded_cat:
                if use_cw_p:
                    r_p = uint8(mcw - uint8(MON_MIN)) if mcw >= uint8(MON_MIN) else uint8(0)
                else:
                    r_p = uint8(mccw - uint8(MON_MIN)) if mccw >= uint8(MON_MIN) else uint8(0)
                other_b = uint8(bs & uint8(~(uint8(1) << d_cp)) & uint8(0x0F))
                pc_other = _popcount4(other_b)
                if pc_other == uint8(0):
                    geo = uint8(0)
                elif pc_other >= uint8(2):
                    geo = uint8(3)
                else:
                    opp_bit = uint8(uint8(1) << uint8((d_cp + uint8(2)) & uint8(3)))
                    geo = uint8(1) if other_b == opp_bit else uint8(2)
            else:
                r_p = r_c
                geo = uint8(0)

            raw_idx = (int32(r_c) << 5) | (int32(r_p) << 2) | int32(geo)
            key_k = perm8[raw_idx]

            acted = False

            # ---- Reaction 1a: Syntrophic Catabolism (early priority if es < 4) ----
            hi_cw = uint8(mcw - uint8(1)) if (mcw >= uint8(3) and mcw <= uint8(SUB_MAX)) else uint8(0)
            hi_ccw = uint8(mccw - uint8(1)) if (mccw >= uint8(3) and mccw <= uint8(SUB_MAX)) else uint8(0)
            hi_dg = uint8(mdiag - uint8(1)) if (mdiag >= uint8(3) and mdiag <= uint8(SUB_MAX)) else uint8(0)

            sub_pick = int32(-1)
            sub_hi = uint8(0)
            if hi_cw >= uint8(2) and hi_cw >= hi_ccw and hi_cw >= hi_dg:
                sub_pick = int32(0); sub_hi = hi_cw
            elif hi_ccw >= uint8(2) and hi_ccw >= hi_dg:
                sub_pick = int32(1); sub_hi = hi_ccw
            elif hi_dg >= uint8(2):
                sub_pick = int32(2); sub_hi = hi_dg

            cat_ready = False
            best_lo = uint8(0)
            best_ch = int32(-1)
            if sub_pick >= int32(0) and es < uint8(E_MAX):
                best_d = uint8(8)
                for ch in range(15):
                    if cat_hi[ch] == sub_hi:
                        d_ch = _popcount8(key_k ^ cat_lock[ch])
                        if d_ch < best_d:
                            best_d = d_ch
                            best_lo = cat_lo[ch]
                            best_ch = ch
                p_cat = _cat_prob(best_d, is_bonded_cat, False)
                if u_cat < p_cat:
                    cat_ready = True

            if cat_ready and es < uint8(4):
                de = uint8(sub_hi - best_lo - uint8(1))
                new_e = int32(es) + int32(de)
                if new_e > int32(E_MAX):
                    new_e = int32(E_MAX)
                es = uint8(new_e)
                new_sub_m = uint8(best_lo + uint8(SUB_MIN))
                if sub_pick == int32(0):
                    mcw = new_sub_m
                elif sub_pick == int32(1):
                    mccw = new_sub_m
                else:
                    mdiag = new_sub_m
                acted = True
                if record_flux != int32(0) and best_ch >= int32(0):
                    cuda.atomic.add(flux_cat_chan, (b, best_ch), int64(1))

            # ---- Reaction 2: Template Synthesis (LOCK_POLY, STRICT bonds[C] != 0, d<=2 gradient) ----
            if is_bonded_cat and (not acted):
                d_poly = _popcount8(key_k ^ lock_poly_val)
                p_poly = _cat_prob(d_poly, True, True)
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

                    # Priority: dg1, cw1, ccw1, cw2, ccw2, dg3, cw3, ccw3
                    sel_mode = int32(0)  # 0=none, 1=dg1, 2=cw1, 3=ccw1, 4=cw2, 5=ccw2, 6=dg3, 7=cw3, 8=ccw3
                    if is_sub_dg and (cw_bmat or ccw_bmat):
                        sel_mode = int32(1)
                    elif is_sub_cw and dg_bmat:
                        sel_mode = int32(2)
                    elif is_sub_ccw and dg_bmat:
                        sel_mode = int32(3)
                    elif is_sub_cw and s_mat:
                        sel_mode = int32(4)
                    elif is_sub_ccw and s_mat:
                        sel_mode = int32(5)
                    elif is_sub_dg and (cw_mat or ccw_mat):
                        sel_mode = int32(6)
                    elif is_sub_cw and dg_mat:
                        sel_mode = int32(7)
                    elif is_sub_ccw and dg_mat:
                        sel_mode = int32(8)

                    if sel_mode > int32(0):
                        if sel_mode == int32(1) or sel_mode == int32(6):
                            sub_k = uint8(mdiag - uint8(1))
                        elif sel_mode == int32(2) or sel_mode == int32(4) or sel_mode == int32(7):
                            sub_k = uint8(mcw - uint8(1))
                        else:
                            sub_k = uint8(mccw - uint8(1))

                        cost_poly = uint8(uint8(5) - sub_k) if sub_k < uint8(5) else uint8(1)
                        if es >= cost_poly:
                            if sel_mode == int32(1):
                                dg_use_cw = cw_bmat and ((not ccw_bmat) or ((r_partner & uint32(2)) == uint32(0)))
                                tmpl_m = mcw if dg_use_cw else mccw
                                tmpl_iso = iso[cw] if dg_use_cw else iso[ccw]
                                pdir_val = uint8(s & 3) if dg_use_cw else uint8((s + 3) & 3)
                            elif sel_mode == int32(6):
                                dg_use_cw = cw_mat and ((not ccw_mat) or ((r_partner & uint32(2)) == uint32(0)))
                                tmpl_m = mcw if dg_use_cw else mccw
                                tmpl_iso = iso[cw] if dg_use_cw else iso[ccw]
                                pdir_val = uint8(s & 3) if dg_use_cw else uint8((s + 3) & 3)
                            elif sel_mode == int32(2) or sel_mode == int32(7):
                                tmpl_m = mdiag
                                tmpl_iso = iso[diag]
                                pdir_val = ccw_dir
                            elif sel_mode == int32(3) or sel_mode == int32(8):
                                tmpl_m = mdiag
                                tmpl_iso = iso[diag]
                                pdir_val = cw_dir
                            elif sel_mode == int32(4):
                                tmpl_m = ms
                                tmpl_iso = iso[s]
                                pdir_val = uint8((s + 3) & 3)
                            else:
                                tmpl_m = ms
                                tmpl_iso = iso[s]
                                pdir_val = uint8(s & 3)

                            err_m = uint8((r_err_type % uint32(8)) + uint32(MON_MIN))
                            prod_m = err_m if u_err < p_copy_err else tmpl_m
                            nasc_me = uint8(uint8(META_NASCENT_BIT) | (pdir_val << uint8(5)))

                            es = uint8(es - cost_poly)
                            if sel_mode == int32(1) or sel_mode == int32(6):
                                mdiag = prod_m; ediag = uint8(0); mediag = nasc_me
                                if use_iso != int32(0):
                                    iso[diag] = tmpl_iso
                            elif sel_mode == int32(2) or sel_mode == int32(4) or sel_mode == int32(7):
                                mcw = prod_m; ecw = uint8(0); mecw = nasc_me
                                if use_iso != int32(0):
                                    iso[cw] = tmpl_iso
                            else:
                                mccw = prod_m; eccw = uint8(0); meccw = nasc_me
                                if use_iso != int32(0):
                                    iso[ccw] = tmpl_iso
                            acted = True
                            if d_poly == uint8(0):
                                l_poly_d0 += int32(1)
                            elif d_poly == uint8(1):
                                l_poly_d1 += int32(1)
                            else:
                                l_poly_d2 += int32(1)

            # ---- Reaction 3: Strictly Segregated Ligation (LOCK_LIG, E_bond=3, d<=2 gradient) ----
            if not acted and es >= uint8(E_BOND):
                n_int_bonds = (
                    (uint8(1) if bonded_cw else uint8(0))
                    + (uint8(1) if bonded_ccw else uint8(0))
                    + (uint8(1) if (bcw & cw_diag_bit_cw) != uint8(0) else uint8(0))
                    + (uint8(1) if (bccw & ccw_diag_bit_ccw) != uint8(0) else uint8(0))
                )
                if n_int_bonds < uint8(3):
                    d_lig = _popcount8(key_k ^ lock_lig_val)
                    p_lig = _cat_prob(d_lig, is_bonded_cat, True)
                    if u_lig < p_lig:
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

                        # Priority 1: Templated nascent daughter ligation
                        lig_pick = int32(0)  # 1=cd, 2=kd, 3=sc, 4=sk
                        is_tmpl = False
                        if ok_cd and _is_tpair(n_cw, p_cw, bcw, n_dg, p_dg, bdiag, d_cd):
                            lig_pick = int32(1); is_tmpl = True
                        elif ok_kd and _is_tpair(n_ccw, p_ccw, bccw, n_dg, p_dg, bdiag, d_kd):
                            lig_pick = int32(2); is_tmpl = True
                        elif ok_sc and _is_tpair(n_s, p_s, bs, n_cw, p_cw, bcw, d_sc):
                            lig_pick = int32(3); is_tmpl = True
                        elif ok_sk and _is_tpair(n_s, p_s, bs, n_ccw, p_ccw, bccw, d_sk):
                            lig_pick = int32(4); is_tmpl = True
                        else:
                            # Priority 2: Mature-only general ligation (v2.2 prebio_lig_mode)
                            if prebio_mode == int32(0):
                                gen_mult = p_lig_gen if is_bonded_cat else float32(1.0)
                                if u_lig < (p_lig * gen_mult):
                                    if ok_cd and (not n_cw) and (not n_dg):
                                        lig_pick = int32(1)
                                    elif ok_kd and (not n_ccw) and (not n_dg):
                                        lig_pick = int32(2)
                                    elif ok_sc and (not n_s) and (not n_cw):
                                        lig_pick = int32(3)
                                    elif ok_sk and (not n_s) and (not n_ccw):
                                        lig_pick = int32(4)
                            else:
                                ext_m = p_lig_gen if prebio_mode == int32(1) else float32(0.0)
                                m_cd = p_lig_gen if is_bonded_cat else (float32(1.0) if (bcw == uint8(0) and bdiag == uint8(0)) else ext_m)
                                m_kd = p_lig_gen if is_bonded_cat else (float32(1.0) if (bccw == uint8(0) and bdiag == uint8(0)) else ext_m)
                                m_sc = p_lig_gen if is_bonded_cat else (float32(1.0) if (bs == uint8(0) and bcw == uint8(0)) else ext_m)
                                m_sk = p_lig_gen if is_bonded_cat else (float32(1.0) if (bs == uint8(0) and bccw == uint8(0)) else ext_m)
                                if ok_cd and (not n_cw) and (not n_dg) and (u_lig < (p_lig * m_cd)):
                                    lig_pick = int32(1)
                                elif ok_kd and (not n_ccw) and (not n_dg) and (u_lig < (p_lig * m_kd)):
                                    lig_pick = int32(2)
                                elif ok_sc and (not n_s) and (not n_cw) and (u_lig < (p_lig * m_sc)):
                                    lig_pick = int32(3)
                                elif ok_sk and (not n_s) and (not n_ccw) and (u_lig < (p_lig * m_sk)):
                                    lig_pick = int32(4)

                        if lig_pick > int32(0):
                            es = uint8(es - uint8(E_BOND))
                            if lig_pick == int32(1):
                                bcw = uint8(bcw | cw_diag_bit_cw)
                                bdiag = uint8(bdiag | cw_diag_bit_diag)
                            elif lig_pick == int32(2):
                                bccw = uint8(bccw | ccw_diag_bit_ccw)
                                bdiag = uint8(bdiag | ccw_diag_bit_diag)
                            elif lig_pick == int32(3):
                                bs = uint8(bs | cw_self_bit)
                                bcw = uint8(bcw | cw_nbr_bit)
                            else:
                                bs = uint8(bs | ccw_self_bit)
                                bccw = uint8(bccw | ccw_nbr_bit)
                            acted = True
                            if is_tmpl:
                                if d_lig == uint8(0):
                                    l_lt_d0 += int32(1)
                                elif d_lig == uint8(1):
                                    l_lt_d1 += int32(1)
                                else:
                                    l_lt_d2 += int32(1)
                            else:
                                if is_bonded_cat:
                                    l_lg_bonded += int32(1)
                                else:
                                    l_lg_prebio += int32(1)
                                if d_lig == uint8(0):
                                    l_lg_d0 += int32(1)
                                elif d_lig == uint8(1):
                                    l_lg_d1 += int32(1)
                                else:
                                    l_lg_d2 += int32(1)

            # ---- Reaction 1b (Anti-shadowing): Syntrophic Catabolism for charged catalysts (es >= 4) ----
            if (not acted) and cat_ready and es >= uint8(4) and es < uint8(E_MAX):
                de = uint8(sub_hi - best_lo - uint8(1))
                new_e = int32(es) + int32(de)
                if new_e > int32(E_MAX):
                    new_e = int32(E_MAX)
                es = uint8(new_e)
                new_sub_m = uint8(best_lo + uint8(SUB_MIN))
                if sub_pick == int32(0):
                    mcw = new_sub_m
                elif sub_pick == int32(1):
                    mccw = new_sub_m
                else:
                    mdiag = new_sub_m
                acted = True
                if record_flux != int32(0) and best_ch >= int32(0):
                    cuda.atomic.add(flux_cat_chan, (b, best_ch), int64(1))

            # ---- Reaction 4a: Lock-and-Key Foreign Bond Proteolysis (STRICT d == 0, 0.3x H-H armor) ----
            if (not dis_pred) and is_bonded_cat and (not acted) and es >= uint8(1):
                has_e_cd = (bcw & cw_diag_bit_cw) != uint8(0)
                has_e_kd = (bccw & ccw_diag_bit_ccw) != uint8(0)
                if has_e_cd or has_e_kd:
                    r_cw = uint8(mcw - uint8(MON_MIN)) if mcw >= uint8(MON_MIN) else uint8(0)
                    r_ccw = uint8(mccw - uint8(MON_MIN)) if mccw >= uint8(MON_MIN) else uint8(0)
                    r_dg = uint8(mdiag - uint8(MON_MIN)) if mdiag >= uint8(MON_MIN) else uint8(0)

                    cl_cd = False
                    cl_kd = False
                    if has_e_cd:
                        d_bcd = _popcount8(key_k ^ lock_bond[r_cw, r_dg])
                        if d_bcd == uint8(0):
                            hh_cd = (_is_hydro(mcw) != uint8(0)) and (_is_hydro(mdiag) != uint8(0))
                            p_bcd = float32(0.3) if hh_cd else float32(1.0)
                        else:
                            p_bcd = float32(0.0)
                        if u_prot < p_bcd:
                            cl_cd = True

                    if (not cl_cd) and has_e_kd:
                        d_bkd = _popcount8(key_k ^ lock_bond[r_ccw, r_dg])
                        if d_bkd == uint8(0):
                            hh_kd = (_is_hydro(mccw) != uint8(0)) and (_is_hydro(mdiag) != uint8(0))
                            p_bkd = float32(0.3) if hh_kd else float32(1.0)
                        else:
                            p_bkd = float32(0.0)
                        if u_prot < p_bkd:
                            cl_kd = True

                    if cl_cd or cl_kd:
                        es = uint8(es - uint8(1))
                        if cl_cd:
                            bcw = uint8(bcw & uint8(~cw_diag_bit_cw))
                            bdiag = uint8(bdiag & uint8(~cw_diag_bit_diag))
                        else:
                            bccw = uint8(bccw & uint8(~ccw_diag_bit_ccw))
                            bdiag = uint8(bdiag & uint8(~ccw_diag_bit_diag))
                        acted = True
                        l_prot += int32(1)

            # ---- Reaction 4b: Lock-and-Key Unbonded Monomer Lysis (STRICT d == 0, 0.3x H armor) ----
            if (not dis_pred) and is_bonded_cat and (not acted):
                ub_cw = (mcw >= uint8(MON_MIN)) and (bcw == uint8(0))
                ub_ccw = (mccw >= uint8(MON_MIN)) and (bccw == uint8(0))
                if ub_cw or ub_ccw:
                    ly_cw = False
                    ly_ccw = False
                    if ub_cw:
                        r_cw = uint8(mcw - uint8(MON_MIN))
                        d_lcw = _popcount8(key_k ^ lock_lyse[r_cw])
                        if d_lcw == uint8(0):
                            p_lcw = float32(0.3) if (_is_hydro(mcw) != uint8(0)) else float32(1.0)
                        else:
                            p_lcw = float32(0.0)
                        if u_lyse < p_lcw:
                            ly_cw = True

                    if (not ly_cw) and ub_ccw:
                        r_ccw = uint8(mccw - uint8(MON_MIN))
                        d_lccw = _popcount8(key_k ^ lock_lyse[r_ccw])
                        if d_lccw == uint8(0):
                            p_lccw = float32(0.3) if (_is_hydro(mccw) != uint8(0)) else float32(1.0)
                        else:
                            p_lccw = float32(0.0)
                        if u_lyse < p_lccw:
                            ly_ccw = True

                    if ly_cw or ly_ccw:
                        ne = int32(es) + int32(3)
                        if ne > int32(E_MAX):
                            ne = int32(E_MAX)
                        es = uint8(ne)
                        if ly_cw:
                            mcw = uint8(SUB_MIN); ecw = uint8(0); mecw = uint8(0)
                            if use_iso != int32(0):
                                iso[cw] = uint8(0)
                        else:
                            mccw = uint8(SUB_MIN); eccw = uint8(0); meccw = uint8(0)
                            if use_iso != int32(0):
                                iso[ccw] = uint8(0)
                        acted = True
                        l_lyse += int32(1)

            m[s] = ms; bo[s] = bs; en[s] = es; me[s] = mes
            m[cw] = mcw; bo[cw] = bcw; en[cw] = ecw; me[cw] = mecw
            m[ccw] = mccw; bo[ccw] = bccw; en[ccw] = eccw; me[ccw] = meccw
            m[diag] = mdiag; bo[diag] = bdiag; en[diag] = ediag; me[diag] = mediag

        # ------------------------------------------------------------------
        # Sub-phase 3: Thermal Bond Breaking, Unbonded Monomer Decay & H-Bond Unzipping
        # ------------------------------------------------------------------
        if temp > float32(0.0):
            for k in range(4):
                u_slot = (rot + k) & 3
                v_slot = (u_slot + 1) & 3
                u_bit = uint8(uint8(1) << uint8((u_slot + 1) & 3))
                v_bit = uint8(uint8(1) << uint8((u_slot + 3) & 3))
                rs, u_brk = _rng_next_f32(rs)
                if ((bo[u_slot] & u_bit) != uint8(0)) and (u_brk < temp):
                    bo[u_slot] = uint8(bo[u_slot] & uint8(~u_bit))
                    bo[v_slot] = uint8(bo[v_slot] & uint8(~v_bit))

            for k in range(4):
                s = (rot + k) & 3
                rs, u_dec = _rng_next_f32(rs)
                if m[s] >= uint8(MON_MIN) and bo[s] == uint8(0) and u_dec < temp:
                    m[s] = uint8(SUB_MIN)
                    en[s] = uint8(0)
                    me[s] = uint8(0)
                    if use_iso != int32(0):
                        iso[s] = uint8(0)

        p_uz = p_unzip_arr[b]
        for k in range(4):
            s = (rot + k) & 3
            cw = (s + 1) & 3
            ccw = (s + 3) & 3
            cw_dir = uint8((s + 1) & 3)
            ccw_dir = uint8((s + 2) & 3)
            rs, u_uz = _rng_next_f32(rs)
            mes = me[s]
            if (mes & uint8(META_NASCENT_BIT)) != uint8(0):
                pdir = uint8((mes >> uint8(5)) & uint8(3))
                tmpl_gone = ((pdir == cw_dir) and (m[cw] < uint8(MON_MIN))) or ((pdir == ccw_dir) and (m[ccw] < uint8(MON_MIN)))
                if tmpl_gone or (u_uz < p_uz):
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
            u_bit = uint8(uint8(1) << uint8((u_slot + 1) & 3))
            rs, u_cond = _rng_next_f32(rs)
            eu = en[u_slot]; ev = en[v_slot]
            is_b = (bo[u_slot] & u_bit) != uint8(0)
            if is_b:
                if (eu >= uint8(ev + uint8(1))) and (ev < uint8(E_MAX)) and (u_cond < float32(0.5)):
                    eu = uint8(eu - uint8(1)); ev = uint8(ev + uint8(1))
                elif (ev >= uint8(eu + uint8(1))) and (eu < uint8(E_MAX)) and (u_cond < float32(0.5)):
                    eu = uint8(eu + uint8(1)); ev = uint8(ev - uint8(1))
            elif (not has_bonded_h) and bo[u_slot] == uint8(0) and bo[v_slot] == uint8(0) and m[u_slot] >= uint8(MON_MIN) and m[v_slot] >= uint8(MON_MIN):
                if eu >= uint8(4) and ev < uint8(3):
                    a1 = uint8(uint8(3) - ev)
                    a2 = uint8(eu - uint8(1))
                    tx = a1 if a1 < a2 else a2
                    eu = uint8(eu - tx); ev = uint8(ev + tx)
                elif ev >= uint8(4) and eu < uint8(3):
                    a1 = uint8(uint8(3) - eu)
                    a2 = uint8(ev - uint8(1))
                    tx = a1 if a1 < a2 else a2
                    eu = uint8(eu + tx); ev = uint8(ev - tx)
            en[u_slot] = eu
            en[v_slot] = ev

        # ------------------------------------------------------------------
        # Sub-phase 4b: Orthogonal Passive Diffusion
        # ------------------------------------------------------------------
        rs, r_axis = _rng_next_u32(rs)
        axis = int32(r_axis & uint32(1))
        p_diff_eff = p_diff_arr[b] * hydro_bar if has_bonded_h else p_diff_arr[b]
        aff_suppress = float32(1.0) - float32(0.8) * p_aff_bias[b]

        pw = cuda.local.array(4, dtype=uint8)
        for i in range(4):
            if bo[i] != uint8(0):
                pw[i] = uint8(2) if _is_hydro(m[i]) != uint8(0) else uint8(1)
            else:
                pw[i] = uint8(0)

        for pair_idx in range(2):
            if pair_idx == 0:
                u_slot = int32(0)
                v_slot = int32(1) if axis == int32(0) else int32(3)
            else:
                u_slot = int32(3) if axis == int32(0) else int32(1)
                v_slot = int32(2)

            rs, u_sw = _rng_next_f32(rs)
            mu = m[u_slot]; mv = m[v_slot]
            if bo[u_slot] == uint8(0) and bo[v_slot] == uint8(0) and mu != mv:
                u_other = (v_slot + 2) & 3
                v_other = (u_slot + 2) & 3
                wu = pw[u_other]; wv = pw[v_other]
                moving_away = ((mu > uint8(0)) and (mv == uint8(0)) and (wu > wv)) or ((mv > uint8(0)) and (mu == uint8(0)) and (wv > wu))
                p_sw = p_diff_eff * aff_suppress if moving_away else p_diff_eff
                if ((me[u_slot] & uint8(META_NASCENT_BIT)) != uint8(0)) or ((me[v_slot] & uint8(META_NASCENT_BIT)) != uint8(0)):
                    p_sw = p_sw * float32(0.05)
                if u_sw < p_sw:
                    m[u_slot] = mv; m[v_slot] = mu
                    te = en[u_slot]; en[u_slot] = en[v_slot]; en[v_slot] = te
                    tme = me[u_slot]
                    me[u_slot] = uint8(me[v_slot] & uint8(META_LOW_MASK))
                    me[v_slot] = uint8(tme & uint8(META_LOW_MASK))
                    if use_iso != int32(0):
                        ti = iso[u_slot]; iso[u_slot] = iso[v_slot]; iso[v_slot] = ti

        # ------------------------------------------------------------------
        # Sub-phase 4c: Polymer Thermal Mobility (Degree-1 Pivot & Degree-2 Kink Flip)
        # ------------------------------------------------------------------
        p_poly_base = p_pm_scale[b] * temp
        if p_poly_base > float32(0.5):
            p_poly_base = float32(0.5)
        if p_poly_base > float32(0.0):
            moved = False
            for k in range(4):
                u_slot = (rot + k) & 3
                cw_slot = (u_slot + 1) & 3
                v_slot = (u_slot + 2) & 3
                ccw_slot = (u_slot + 3) & 3

                cw_self_bit = uint8(uint8(1) << uint8((u_slot + 1) & 3))
                cw_nbr_bit = uint8(uint8(1) << uint8((u_slot + 3) & 3))
                ccw_self_bit = uint8(uint8(1) << uint8((u_slot + 2) & 3))
                ccw_nbr_bit = uint8(uint8(1) << uint8(u_slot & 3))
                cw_diag_bit_cw = ccw_self_bit
                cw_diag_bit_diag = ccw_nbr_bit
                ccw_diag_bit_ccw = cw_self_bit
                ccw_diag_bit_diag = cw_nbr_bit

                rs, u_pm = _rng_next_f32(rs)
                if (not moved) and m[v_slot] == uint8(VACUUM):
                    bu = bo[u_slot]
                    is_piv_cw = bu == cw_self_bit
                    is_piv_ccw = bu == ccw_self_bit
                    is_kink = bu == uint8(cw_self_bit | ccw_self_bit)
                    if is_piv_cw or is_piv_ccw or is_kink:
                        p_pm = p_poly_base * hydro_bar if (_is_hydro(m[u_slot]) != uint8(0)) else p_poly_base
                        if u_pm < p_pm:
                            bo[u_slot] = uint8(0)
                            if is_piv_cw:
                                bo[v_slot] = cw_diag_bit_diag
                                bo[cw_slot] = uint8((bo[cw_slot] & uint8(~cw_nbr_bit)) | cw_diag_bit_cw)
                            elif is_piv_ccw:
                                bo[v_slot] = ccw_diag_bit_diag
                                bo[ccw_slot] = uint8((bo[ccw_slot] & uint8(~ccw_nbr_bit)) | ccw_diag_bit_ccw)
                            else:
                                bo[v_slot] = uint8(cw_diag_bit_diag | ccw_diag_bit_diag)
                                bo[cw_slot] = uint8((bo[cw_slot] & uint8(~cw_nbr_bit)) | cw_diag_bit_cw)
                                bo[ccw_slot] = uint8((bo[ccw_slot] & uint8(~ccw_nbr_bit)) | ccw_diag_bit_ccw)

                            tm = m[u_slot]; m[u_slot] = m[v_slot]; m[v_slot] = tm
                            te = en[u_slot]; en[u_slot] = en[v_slot]; en[v_slot] = te
                            tme = me[u_slot]
                            me[u_slot] = uint8(me[v_slot] & uint8(META_LOW_MASK))
                            me[v_slot] = uint8(tme & uint8(META_LOW_MASK))
                            if use_iso != int32(0):
                                ti = iso[u_slot]; iso[u_slot] = iso[v_slot]; iso[v_slot] = ti
                            moved = True

        # Store updated 2x2 block back to global memory
        for i in range(4):
            yy = ys[i]
            xx = xs[i]
            matter[b, yy, xx] = m[i]
            bonds[b, yy, xx] = bo[i]
            energy[b, yy, xx] = en[i]
            meta[b, yy, xx] = me[i]
            if use_iso != int32(0):
                iso_tag[b, yy, xx] = iso[i]

        # Flush local misc flux counters once per block
        if record_flux != int32(0):
            if l_sub_dec > int32(0):
                cuda.atomic.add(flux_misc, (b, FLUX_SUB_DECAY), int64(l_sub_dec))
            if l_poly_d0 > int32(0):
                cuda.atomic.add(flux_misc, (b, FLUX_POLY_D0), int64(l_poly_d0))
            if l_poly_d1 > int32(0):
                cuda.atomic.add(flux_misc, (b, FLUX_POLY_D1), int64(l_poly_d1))
            if l_poly_d2 > int32(0):
                cuda.atomic.add(flux_misc, (b, FLUX_POLY_D2), int64(l_poly_d2))
            if l_lt_d0 > int32(0):
                cuda.atomic.add(flux_misc, (b, FLUX_LIG_TMPL_D0), int64(l_lt_d0))
            if l_lt_d1 > int32(0):
                cuda.atomic.add(flux_misc, (b, FLUX_LIG_TMPL_D1), int64(l_lt_d1))
            if l_lt_d2 > int32(0):
                cuda.atomic.add(flux_misc, (b, FLUX_LIG_TMPL_D2), int64(l_lt_d2))
            if l_lg_d0 > int32(0):
                cuda.atomic.add(flux_misc, (b, FLUX_LIG_GEN_D0), int64(l_lg_d0))
            if l_lg_d1 > int32(0):
                cuda.atomic.add(flux_misc, (b, FLUX_LIG_GEN_D1), int64(l_lg_d1))
            if l_lg_d2 > int32(0):
                cuda.atomic.add(flux_misc, (b, FLUX_LIG_GEN_D2), int64(l_lg_d2))
            if l_prot > int32(0):
                cuda.atomic.add(flux_misc, (b, FLUX_BOND_BREAK), int64(l_prot))
            if l_lyse > int32(0):
                cuda.atomic.add(flux_misc, (b, FLUX_LYSE), int64(l_lyse))
            if l_lg_prebio > int32(0):
                cuda.atomic.add(flux_misc, (b, FLUX_LIG_GEN_PREBIO), int64(l_lg_prebio))
            if l_lg_bonded > int32(0):
                cuda.atomic.add(flux_misc, (b, FLUX_LIG_GEN_BONDED), int64(l_lg_bonded))


class TCLG2GPUSimulator:
    """Persistent GPU-resident batched simulator for TCLG v2.0 with checkpointing."""

    def __init__(
        self,
        state: LatticeStateV2,
        params: PhysicsParamsV2 | Sequence[PhysicsParamsV2],
        chem: dict | None = None,
    ) -> None:
        if not HAS_CUDA:
            raise RuntimeError("CUDA is not available in this environment.")

        b_size, h, w = state.matter.shape
        self.batch = b_size
        self.height = h
        self.width = w
        self.step_idx = int(state.step)

        if isinstance(params, PhysicsParamsV2):
            self.params_list = [params] * b_size
        else:
            self.params_list = list(params)
            if len(self.params_list) != b_size:
                raise ValueError(f"Expected {b_size} PhysicsParamsV2, got {len(self.params_list)}")

        ef = state.e_field
        if ef.ndim == 2:
            ef_b = np.ascontiguousarray(np.broadcast_to(ef[None, :, :], (b_size, h, w)), dtype=np.float32)
        else:
            ef_b = np.ascontiguousarray(ef, dtype=np.float32)

        self.d_matter = cuda.to_device(np.ascontiguousarray(state.matter, dtype=np.uint8))
        self.d_bonds = cuda.to_device(np.ascontiguousarray(state.bonds, dtype=np.uint8))
        self.d_energy = cuda.to_device(np.ascontiguousarray(state.energy, dtype=np.uint8))
        self.d_meta = cuda.to_device(np.ascontiguousarray(state.meta, dtype=np.uint8))
        self.use_iso = state.iso_tag is not None
        iso_arr = np.ascontiguousarray(state.iso_tag, dtype=np.uint8) if self.use_iso else np.zeros((1, 1, 1), dtype=np.uint8)
        self.d_iso_tag = cuda.to_device(iso_arr)
        self.d_e_field = cuda.to_device(ef_b)

        # Chemistry lookup tables on GPU (default v2.1 or custom chem dict)
        perm8_t = PERM8 if chem is None else chem["PERM8"]
        lock_cat_t = LOCK_CAT if chem is None else chem["LOCK_CAT"]
        cat_lock_arr = CAT_LOCK_ARR if chem is None else np.array([int(lock_cat_t[hi, lo]) for hi, lo in CAT_CHANNELS], dtype=np.uint8)
        lock_lyse_t = LOCK_LYSE if chem is None else chem["LOCK_LYSE"]
        lock_bond_t = LOCK_BOND if chem is None else chem["LOCK_BOND"]
        self.lock_poly_val = np.uint8(LOCK_POLY if chem is None else chem["LOCK_POLY"])
        self.lock_lig_val = np.uint8(LOCK_LIG if chem is None else chem["LOCK_LIG"])

        self.d_perm8 = cuda.to_device(np.ascontiguousarray(perm8_t, dtype=np.uint8))
        self.d_cat_hi = cuda.to_device(CAT_HI_ARR)
        self.d_cat_lo = cuda.to_device(CAT_LO_ARR)
        self.d_cat_lock = cuda.to_device(cat_lock_arr)
        self.d_lock_lyse = cuda.to_device(np.ascontiguousarray(lock_lyse_t, dtype=np.uint8))
        self.d_lock_bond = cuda.to_device(np.ascontiguousarray(lock_bond_t, dtype=np.uint8))

        # Per-world parameter arrays
        self.d_temp = cuda.to_device(np.array([p.temperature for p in self.params_list], dtype=np.float32))
        self.d_photo = cuda.to_device(np.array([p.photo_inflow for p in self.params_list], dtype=np.float32))
        self.d_diss = cuda.to_device(np.array([p.p_diss for p in self.params_list], dtype=np.float32))
        self.d_diff = cuda.to_device(np.array([p.p_diff for p in self.params_list], dtype=np.float32))
        self.d_pm_scale = cuda.to_device(np.array([p.p_poly_move_scale for p in self.params_list], dtype=np.float32))
        self.d_hydro_bar = cuda.to_device(np.array([p.hydro_barrier for p in self.params_list], dtype=np.float32))
        self.d_aff_bias = cuda.to_device(np.array([p.affinity_bias for p in self.params_list], dtype=np.float32))
        self.d_unzip = cuda.to_device(np.array([p.p_unzip for p in self.params_list], dtype=np.float32))
        self.d_lig_gen = cuda.to_device(np.array([p.p_lig_gen_mult for p in self.params_list], dtype=np.float32))
        self.d_prebio_mode = cuda.to_device(np.array([p.prebio_lig_mode for p in self.params_list], dtype=np.int32))
        self.d_copy_err = cuda.to_device(np.array([p.p_copy_err for p in self.params_list], dtype=np.float32))
        self.d_day_per = cuda.to_device(np.array([p.day_period for p in self.params_list], dtype=np.int32))
        self.d_drift_per = cuda.to_device(np.array([p.light_drift_period for p in self.params_list], dtype=np.int32))
        self.d_dis_pred = cuda.to_device(np.array([1 if p.disable_predation else 0 for p in self.params_list], dtype=np.int32))

        # Passive telemetry accumulators
        self.d_flux_cat_chan = cuda.to_device(np.zeros((b_size, 15), dtype=np.int64))
        self.d_flux_misc = cuda.to_device(np.zeros((b_size, NUM_MISC_FLUX), dtype=np.int64))

        bh, bw = h // 2, w // 2
        self.tpb = (16, 16, 1)
        self.bpg = ((bw + 15) // 16, (bh + 15) // 16, b_size)

    def reset_fluxes(self) -> None:
        self.d_flux_cat_chan.copy_to_device(np.zeros((self.batch, 15), dtype=np.int64))
        self.d_flux_misc.copy_to_device(np.zeros((self.batch, NUM_MISC_FLUX), dtype=np.int64))

    def get_fluxes(self) -> tuple[np.ndarray, np.ndarray]:
        """Return (flux_cat_chan[B, 15], flux_misc[B, 6]) on host."""
        return self.d_flux_cat_chan.copy_to_host(), self.d_flux_misc.copy_to_host()

    def step(self, n_steps: int = 1, seed: int = 0, record_flux: bool = True) -> None:
        s_u32 = np.uint32(seed & 0xFFFFFFFF)
        rf = np.int32(1 if record_flux else 0)
        ui = np.int32(1 if self.use_iso else 0)
        for _ in range(n_steps):
            oy, ox = MARGOLUS_OFFSETS[self.step_idx & 3]
            _tclg2_step_kernel[self.bpg, self.tpb](
                self.d_matter,
                self.d_bonds,
                self.d_energy,
                self.d_meta,
                self.d_iso_tag,
                self.d_e_field,
                self.d_perm8,
                self.d_cat_hi,
                self.d_cat_lo,
                self.d_cat_lock,
                self.d_lock_lyse,
                self.d_lock_bond,
                self.lock_poly_val,
                self.lock_lig_val,
                self.d_temp,
                self.d_photo,
                self.d_diss,
                self.d_diff,
                self.d_pm_scale,
                self.d_hydro_bar,
                self.d_aff_bias,
                self.d_unzip,
                self.d_lig_gen,
                self.d_prebio_mode,
                self.d_copy_err,
                self.d_day_per,
                self.d_drift_per,
                self.d_dis_pred,
                np.int32(self.step_idx),
                s_u32,
                np.int32(oy),
                np.int32(ox),
                ui,
                self.d_flux_cat_chan,
                self.d_flux_misc,
                rf,
            )
            self.step_idx += 1

    def synchronize(self) -> None:
        cuda.synchronize()

    def to_host(self) -> LatticeStateV2:
        cuda.synchronize()
        return LatticeStateV2(
            matter=self.d_matter.copy_to_host(),
            bonds=self.d_bonds.copy_to_host(),
            energy=self.d_energy.copy_to_host(),
            meta=self.d_meta.copy_to_host(),
            e_field=self.d_e_field.copy_to_host(),
            step=self.step_idx,
            iso_tag=self.d_iso_tag.copy_to_host() if self.use_iso else None,
        )

    def save_checkpoint_npz(self, path: str | Path) -> None:
        st = self.to_host()
        p_json = json.dumps([asdict(p) for p in self.params_list])
        np.savez_compressed(
            path,
            matter=st.matter,
            bonds=st.bonds,
            energy=st.energy,
            meta=st.meta,
            e_field=st.e_field,
            step=np.int64(st.step),
            params_json=np.array(p_json),
        )

    @classmethod
    def load_checkpoint_npz(cls, path: str | Path) -> "TCLG2GPUSimulator":
        d = np.load(path, allow_pickle=False)
        params_list = [PhysicsParamsV2(**kw) for kw in json.loads(str(d["params_json"]))]
        st = LatticeStateV2(
            matter=d["matter"],
            bonds=d["bonds"],
            energy=d["energy"],
            meta=d["meta"],
            e_field=d["e_field"],
            step=int(d["step"]),
        )
        return cls(st, params_list)
