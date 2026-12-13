"""Phase 3 (TCLG v2.1 — frozen physics 42c4932):
  Block 1: 1,500,000-step deep evolution (B=12, 128x128, 200 slices every 7,500 steps)
  Block 2: Falsifiable Test Battery on T4 (strictly p_abiotic=0, bg=0, ALL DECAY=1.0):
    - Test A: Sterile Transplantation & Autonomy Control (B=12, 100k steps)
    - Test B: Evolved Interspecies Heritability (Line H W#14 vs Line P W#13, B=8, 100k steps)
    - Test C: Strict Dark Syntrophy Control (W#22 DARK donor on S0 vs S2 vs S3, B=6, 50k steps)
"""

from __future__ import annotations

from collections import deque
import json
import math
import time
from pathlib import Path
import numpy as np
import numba

from src.tclg2_cpu import (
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
    make_photic_bands_v2,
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

# Precompute exact lookup tables for v2.1 active site roles
KEY_CAT_BEST = np.full(256, -1, dtype=np.int8)
for _k in range(256):
    _bd = 2; _bc = -1
    for _ch in range(15):
        _d = int(POPCOUNT8[_k ^ int(CAT_LOCK_ARR[_ch])])
        if _d < _bd:
            _bd = _d; _bc = _ch
    KEY_CAT_BEST[_k] = _bc

KEY_LYSE_TARGET = np.full(256, -1, dtype=np.int8)
for _r in range(8):
    KEY_LYSE_TARGET[int(LOCK_LYSE[_r])] = _r

PAIR_IDX = np.zeros((8, 8), dtype=np.int32)
KEY_BOND_TARGET = np.full(256, -1, dtype=np.int8)
_pidx = 0
for _a in range(8):
    for _b in range(_a, 8):
        PAIR_IDX[_a, _b] = _pidx
        PAIR_IDX[_b, _a] = _pidx
        KEY_BOND_TARGET[int(LOCK_BOND[_a, _b])] = _pidx
        _pidx += 1


@numba.njit
def _analyze_p3_world(
    matter, bonds, e_field, perm8, pop4,
    key_cat_best, key_lyse_target, key_bond_target, pair_idx,
):
    H, W = matter.shape
    mon_cnt = 0; bmon_cnt = 0; bnd_deg = 0; hydro_b = 0
    res_b_hist = np.zeros(8, dtype=np.int32)
    key_hist = np.zeros(256, dtype=np.int32)
    pair_hist = np.zeros(36, dtype=np.int32)
    lyse_sites = np.zeros(8, dtype=np.int32)
    bond_sites = np.zeros(36, dtype=np.int32)

    z_sub_sum = np.zeros(2, dtype=np.int64)
    z_sub_cnt = np.zeros(2, dtype=np.int32)
    z_bmon = np.zeros(2, dtype=np.int32)
    z_hydro = np.zeros(2, dtype=np.int32)
    z_cat_ch = np.zeros((2, 15), dtype=np.int32)
    z_key_hist = np.zeros((2, 256), dtype=np.int32)

    dy_a = np.array([-1, 0, 1, 0], dtype=np.int32)
    dx_a = np.array([0, 1, 0, -1], dtype=np.int32)

    for y in range(H):
        for x in range(W):
            m = matter[y, x]
            z = 1 if e_field[y, x] > 0.5 else 0
            if m >= SUB_MIN and m <= SUB_MAX:
                z_sub_sum[z] += (m - SUB_MIN)
                z_sub_cnt[z] += 1
            elif m >= MON_MIN:
                mon_cnt += 1
                b = bonds[y, x]
                if b != 0:
                    bmon_cnt += 1
                    bnd_deg += int(pop4[b])
                    rc = m - MON_MIN
                    res_b_hist[rc] += 1
                    ih = rc & 1
                    hydro_b += ih
                    z_bmon[z] += 1
                    z_hydro[z] += ih
                    for d_cp in range(4):
                        bit = 1 << d_cp
                        if (b & bit) != 0:
                            ny = (y + dy_a[d_cp]) % H
                            nx = (x + dx_a[d_cp]) % W
                            mp = matter[ny, nx]
                            rp = (mp - MON_MIN) if mp >= MON_MIN else 0
                            if d_cp == 1 or d_cp == 2:
                                pair_hist[pair_idx[rc, rp]] += 1
                            other = b & (~bit) & 0x0F
                            pc = pop4[other]
                            if pc == 0:
                                geo = 0
                            elif pc >= 2:
                                geo = 3
                            else:
                                opp = 1 << ((d_cp + 2) & 3)
                                geo = 1 if other == opp else 2
                            kv = perm8[(rc << 5) | (rp << 2) | geo]
                            key_hist[kv] += 1
                            z_key_hist[z, kv] += 1
                            ch = key_cat_best[kv]
                            if ch >= 0:
                                z_cat_ch[z, ch] += 1
                            lt = key_lyse_target[kv]
                            if lt >= 0:
                                lyse_sites[lt] += 1
                            bt = key_bond_target[kv]
                            if bt >= 0:
                                bond_sites[bt] += 1

    vis = np.zeros((H, W), dtype=np.uint8)
    qy = np.empty(H * W, dtype=np.int32)
    qx = np.empty(H * W, dtype=np.int32)
    cl_sizes = np.empty(H * W, dtype=np.int32)
    n_cl = 0; cl4 = 0; cl8 = 0; cl12 = 0
    z_cl4 = np.zeros(2, dtype=np.int32)

    for y in range(H):
        for x in range(W):
            if bonds[y, x] != 0 and vis[y, x] == 0:
                vis[y, x] = 1
                head = 0; tail = 0
                qy[tail] = y; qx[tail] = x; tail += 1
                lit = 0
                while head < tail:
                    cy = qy[head]; cx = qx[head]; head += 1
                    if e_field[cy, cx] > 0.5:
                        lit += 1
                    cb = bonds[cy, cx]
                    for d in range(4):
                        if (cb & (1 << d)) != 0:
                            ny = (cy + dy_a[d]) % H
                            nx = (cx + dx_a[d]) % W
                            if vis[ny, nx] == 0:
                                vis[ny, nx] = 1
                                qy[tail] = ny; qx[tail] = nx; tail += 1
                sz = tail
                cl_sizes[n_cl] = sz
                n_cl += 1
                if sz >= 4:
                    cl4 += 1
                    if lit * 2 >= sz:
                        z_cl4[1] += 1
                    else:
                        z_cl4[0] += 1
                if sz >= 8:
                    cl8 += 1
                if sz >= 12:
                    cl12 += 1

    return (
        mon_cnt, bmon_cnt, bnd_deg // 2, hydro_b,
        res_b_hist, key_hist, pair_hist, lyse_sites, bond_sites,
        cl_sizes[:n_cl], cl4, cl8, cl12,
        z_sub_sum, z_sub_cnt, z_bmon, z_hydro, z_cat_ch, z_key_hist, z_cl4,
    )


def _exp_entropy(counts: np.ndarray) -> float:
    tot = int(np.sum(counts))
    if tot <= 0:
        return 0.0
    p = counts[counts > 0].astype(np.float64) / tot
    return float(math.exp(-float(np.sum(p * np.log(p)))))


def _jsd_bits(c1: np.ndarray, c2: np.ndarray) -> float:
    s1 = int(np.sum(c1)); s2 = int(np.sum(c2))
    if s1 == 0 or s2 == 0:
        return float("nan")
    p = c1.astype(np.float64) / s1
    q = c2.astype(np.float64) / s2
    m = 0.5 * (p + q)
    mp = p > 0; mq = q > 0
    return 0.5 * (float(np.sum(p[mp] * np.log2(p[mp] / m[mp]))) + float(np.sum(q[mq] * np.log2(q[mq] / m[mq]))))


def extract_clusters(
    matter: np.ndarray,
    bonds: np.ndarray,
    energy: np.ndarray,
    meta: np.ndarray,
    e_field: np.ndarray,
    min_size: int = 8,
    max_size: int = 32,
    zone: str = "any",  # "any", "light", "dark"
) -> list[list[tuple[int, int, int, int, int, int]]]:
    """Extract sorted (largest first) covalent clusters as lists of (dy, dx, m, bo, en, me)."""
    H, W = matter.shape
    vis = np.zeros((H, W), dtype=bool)
    dy_a, dx_a = (-1, 0, 1, 0), (0, 1, 0, -1)
    clusters = []
    for y in range(H):
        for x in range(W):
            if bonds[y, x] != 0 and not vis[y, x]:
                q = deque([(y, x, 0, 0)])
                vis[y, x] = True
                cells = []
                lit = 0
                while q:
                    cy, cx, ry, rx = q.popleft()
                    if e_field[cy, cx] > 0.5:
                        lit += 1
                    cells.append((ry, rx, int(matter[cy, cx]), int(bonds[cy, cx]), int(energy[cy, cx]), int(meta[cy, cx])))
                    cb = int(bonds[cy, cx])
                    for d in range(4):
                        if cb & (1 << d):
                            ny, nx = (cy + dy_a[d]) % H, (cx + dx_a[d]) % W
                            if not vis[ny, nx]:
                                vis[ny, nx] = True
                                q.append((ny, nx, ry + dy_a[d], rx + dx_a[d]))
                sz = len(cells)
                if min_size <= sz <= max_size:
                    is_light = lit * 2 >= sz
                    if zone == "any" or (zone == "light" and is_light) or (zone == "dark" and not is_light):
                        clusters.append(cells)
    clusters.sort(key=len, reverse=True)
    return clusters


def stamp_cluster(
    matter: np.ndarray, bonds: np.ndarray, energy: np.ndarray, meta: np.ndarray,
    b: int, cy0: int, cx0: int, cells: list[tuple[int, int, int, int, int, int]],
) -> None:
    H, W = matter.shape[1], matter.shape[2]
    for ry, rx, mv, bv, ev, mev in cells:
        y = (cy0 + ry) % H
        x = (cx0 + rx) % W
        matter[b, y, x] = np.uint8(mv)
        bonds[b, y, x] = np.uint8(bv)
        energy[b, y, x] = np.uint8(max(ev, 6))  # preserve donor energy (at least 6 to survive initial S0->S6 pump)
        meta[b, y, x] = np.uint8(mev)


def run_block1_deep_evolution(p2_data, p2_params: list[PhysicsParamsV2], out_dir: Path) -> None:
    print("=== BLOCK 1: 1,500,000-Step Deep Evolution (B=12, 128x128, 200 slices) ===")
    cont_wids = [22, 5, 13, 7, 14, 15, 29, 45]
    fresh_wids = [22, 22, 14, 14]
    slot_names = [f"CONT_W{w:02d}" for w in cont_wids] + ["FRESH_W22_s0", "FRESH_W22_s1", "FRESH_W14_s0", "FRESH_W14_s1"]

    B, H, W = 12, 128, 128
    matter = np.zeros((B, H, W), dtype=np.uint8)
    bonds = np.zeros((B, H, W), dtype=np.uint8)
    energy = np.zeros((B, H, W), dtype=np.uint8)
    meta = np.zeros((B, H, W), dtype=np.uint8)
    e_field = np.zeros((B, H, W), dtype=np.float32)
    params_list: list[PhysicsParamsV2] = []

    for s_idx, wid in enumerate(cont_wids):
        matter[s_idx] = p2_data["matter"][wid]
        bonds[s_idx] = p2_data["bonds"][wid]
        energy[s_idx] = p2_data["energy"][wid]
        meta[s_idx] = p2_data["meta"][wid]
        e_field[s_idx] = p2_data["e_field"][wid]
        params_list.append(p2_params[wid])

    rng = np.random.default_rng(20260301)
    for k, wid in enumerate(fresh_wids):
        s_idx = 8 + k
        u = rng.random((H, W), dtype=np.float32)
        matter[s_idx, u < 0.35] = np.uint8(SUB_MIN)
        mm = (u >= 0.35) & (u < 0.55)
        matter[s_idx, mm] = rng.integers(MON_MIN, MON_MIN + 8, size=int(mm.sum()), dtype=np.uint8)
        e_field[s_idx] = p2_data["e_field"][wid]
        params_list.append(p2_params[wid])

    init_mass = np.sum(matter > 0, axis=(1, 2), dtype=np.int64)
    st0 = LatticeStateV2(matter, bonds, energy, meta, e_field, step=0)
    sim = TCLG2GPUSimulator(st0, params_list)

    # Warmup numba analyzer
    _ = _analyze_p3_world(
        matter[0], bonds[0], e_field[0], PERM8, POPCOUNT4,
        KEY_CAT_BEST, KEY_LYSE_TARGET, KEY_BOND_TARGET, PAIR_IDX,
    )

    n_slices = 200
    interval = 7_500
    slices_m = np.empty((n_slices, B, H, W), dtype=np.uint8)
    slices_b = np.empty((n_slices, B, H, W), dtype=np.uint8)

    jsonl_path = out_dir / "phase3_v21_telemetry.jsonl"
    if jsonl_path.exists():
        jsonl_path.unlink()

    ch_labels = [f"S{hi}->S{lo}" for hi, lo in CAT_CHANNELS]
    prim_mask = np.array([hi >= 5 for hi, _ in CAT_CHANNELS], dtype=bool)
    sec_mask = np.array([hi <= 4 for hi, _ in CAT_CHANNELS], dtype=bool)
    t0 = time.perf_counter()

    with jsonl_path.open("a") as jf:
        for sl in range(n_slices):
            sim.reset_fluxes()
            sim.step(interval, seed=20260301, record_flux=True)
            st = sim.to_host()
            cat_ch, misc = sim.get_fluxes()
            step_now = (sl + 1) * interval

            slices_m[sl] = st.matter
            slices_b[sl] = st.bonds

            if (sl + 1) % 25 == 0:
                cur_mass = np.sum(st.matter > 0, axis=(1, 2), dtype=np.int64)
                assert int(np.sum(np.abs(cur_mass - init_mass))) == 0, f"Mass violation at step {step_now}"

            tot_p0 = 0
            alive = 0
            for b in range(B):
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
                    alive += 1

                f_cat_vec = cat_ch[b]
                f_cat_tot = int(np.sum(f_cat_vec))
                f_sdec = int(misc[b, FLUX_SUB_DECAY])
                p0 = int(misc[b, FLUX_POLY_D0]); p1 = int(misc[b, FLUX_POLY_D1]); p2 = int(misc[b, FLUX_POLY_D2])
                lt0 = int(misc[b, FLUX_LIG_TMPL_D0]); lt1 = int(misc[b, FLUX_LIG_TMPL_D1]); lt2 = int(misc[b, FLUX_LIG_TMPL_D2])
                lg0 = int(misc[b, FLUX_LIG_GEN_D0]); lg1 = int(misc[b, FLUX_LIG_GEN_D1]); lg2 = int(misc[b, FLUX_LIG_GEN_D2])
                tot_p0 += p0
                f_poly = p0 + p1 + p2
                f_lt = lt0 + lt1 + lt2
                f_lg = lg0 + lg1 + lg2
                f_brk = int(misc[b, FLUX_BOND_BREAK])
                f_lyse = int(misc[b, FLUX_LYSE])

                rec = {
                    "slice": sl,
                    "step": step_now,
                    "slot": b,
                    "name": slot_names[b],
                    "mon": int(mon_cnt),
                    "bnd": int(bnd_cnt),
                    "cl4": int(cl4),
                    "cl8": int(cl8),
                    "cl12": int(cl12),
                    "mean_cl": round(float(np.mean(cl_sizes)) if len(cl_sizes) > 0 else 0.0, 2),
                    "p90_cl": round(float(np.percentile(cl_sizes, 90)) if len(cl_sizes) > 0 else 0.0, 2),
                    "flux_cat_chan": [int(x) for x in f_cat_vec],
                    "flux_cat_total": f_cat_tot,
                    "flux_sub_decay": f_sdec,
                    "poly_d": [p0, p1, p2],
                    "ligT_d": [lt0, lt1, lt2],
                    "ligG_d": [lg0, lg1, lg2],
                    "bndT_pct": round(100.0 * f_lt / max(1, f_lt + f_lg), 2),
                    "flux_bond_break": f_brk,
                    "flux_lyse": f_lyse,
                    "eff_cat_channels": round(_exp_entropy(f_cat_vec), 3),
                    "primary_cat_frac": round(float(np.sum(f_cat_vec[prim_mask]) / f_cat_tot) if f_cat_tot > 0 else 0.0, 4),
                    "secondary_cat_frac": round(float(np.sum(f_cat_vec[sec_mask]) / f_cat_tot) if f_cat_tot > 0 else 0.0, 4),
                    "hydro_frac": round(float(hydro_b / bmon_cnt) if bmon_cnt > 0 else 0.0, 4),
                    "eff_residues": round(_exp_entropy(res_b_hist), 3),
                    "uniq_keys": int(np.sum(key_hist > 0)),
                    "eff_keys": round(_exp_entropy(key_hist), 2),
                    "res_b_hist": [int(x) for x in res_b_hist],
                    "lyse_sites": [int(x) for x in lyse_sites],
                    "pair_hist": [int(x) for x in pair_hist],
                    "bond_sites": [int(x) for x in bond_sites],
                }
                if params_list[b].light_width_frac < 0.99:
                    lead_l = ch_labels[int(np.argmax(z_cat_ch[1]))] if int(np.sum(z_cat_ch[1])) > 0 else "none"
                    lead_d = ch_labels[int(np.argmax(z_cat_ch[0]))] if int(np.sum(z_cat_ch[0])) > 0 else "none"
                    jsd_ld = _jsd_bits(z_key_hist[1], z_key_hist[0])
                    rec["zonal"] = {
                        "light_cl4": int(z_cl4[1]), "dark_cl4": int(z_cl4[0]),
                        "light_mean_S": round(float(z_sub_sum[1]) / max(1, int(z_sub_cnt[1])), 3),
                        "dark_mean_S": round(float(z_sub_sum[0]) / max(1, int(z_sub_cnt[0])), 3),
                        "light_hydro": round(float(z_hydro[1]) / max(1, int(z_bmon[1])), 4),
                        "dark_hydro": round(float(z_hydro[0]) / max(1, int(z_bmon[0])), 4),
                        "light_lead_cat": lead_l, "dark_lead_cat": lead_d,
                        "jsd_light_dark": None if math.isnan(jsd_ld) else round(jsd_ld, 4),
                    }
                jf.write(json.dumps(rec) + "\n")
            jf.flush()
            if (sl + 1) % 25 == 0:
                print(f"  [slice={sl+1:3d}/200 step={step_now:7d}] elapsed={time.perf_counter()-t0:5.1f}s | alive={alive:2d}/12 | poly_d0_sum={tot_p0}")

    np.savez_compressed(out_dir / "phase3_v21_slices.npz", matter=slices_m, bonds=slices_b, slot_names=np.array(slot_names))
    print(f"Block 1 complete in {time.perf_counter()-t0:.1f}s! Saved phase3_v21_slices.npz")


def run_block2_tests_abc(p2_data, p2_params: list[PhysicsParamsV2], out_dir: Path) -> None:
    print("\n=== BLOCK 2: Falsifiable Test Battery (Tests A, B, C, p_abiotic=0) ===")
    H, W = 128, 128
    rng = np.random.default_rng(20260302)
    results: dict[str, object] = {}

    # ------------------------------------------------------------------
    # Test A: Sterile Transplantation & Autonomy Control (B=12, 100k steps)
    # ------------------------------------------------------------------
    print("--- Test A: Sterile Transplantation (8 donors + 4 negative controls, 100k steps) ---")
    B_a = 12
    m_a = np.zeros((B_a, H, W), dtype=np.uint8)
    bo_a = np.zeros_like(m_a); en_a = np.zeros_like(m_a); me_a = np.zeros_like(m_a)
    ef_a = np.zeros((B_a, H, W), dtype=np.float32)
    p_a: list[PhysicsParamsV2] = []
    meta_a: list[dict] = []

    u_a = rng.random((B_a, H, W), dtype=np.float32)
    m_a[u_a < 0.55] = np.uint8(SUB_MIN)  # 45% VACUUM, 55% pure S0

    slot = 0
    for wid in [22, 14, 5, 45]:
        cls = extract_clusters(
            p2_data["matter"][wid], p2_data["bonds"][wid], p2_data["energy"][wid],
            p2_data["meta"][wid], p2_data["e_field"][wid], min_size=7, max_size=32, zone="any",
        )
        for rep in range(2):
            c = cls[rep]
            # Place squarely in lit band (64, 72) — lit for both lw=0.35 (64..85) and lw=1.00
            stamp_cluster(m_a, bo_a, en_a, me_a, slot, 64, 72, c)
            ef_a[slot] = p2_data["e_field"][wid]
            p_a.append(p2_params[wid])
            meta_a.append({"slot": slot, "type": f"DONOR_W{wid:02d}_c{rep}", "init_size": len(c)})
            slot += 1

    # 4 Negative controls: 2 pure S0 (0 monomers), 2 unbonded non-igniting monomers (16 cells of R4..R7, 0 bonds)
    for rep in range(2):
        ef_a[slot] = p2_data["e_field"][14]
        p_a.append(p2_params[14])
        meta_a.append({"slot": slot, "type": f"NEG_PURE_S0_{rep}", "init_size": 0})
        slot += 1
    for rep in range(2):
        for k in range(16):
            m_a[slot, 60 + (k // 4) * 2, 70 + (k % 4) * 2] = np.uint8(MON_MIN + 4 + (k % 4))
        ef_a[slot] = p2_data["e_field"][14]
        p_a.append(p2_params[14])
        meta_a.append({"slot": slot, "type": f"NEG_UNBONDED_{rep}", "init_size": 16})
        slot += 1

    sim_a = TCLG2GPUSimulator(LatticeStateV2(m_a, bo_a, en_a, me_a, ef_a, 0), p_a)
    sim_a.reset_fluxes()
    sim_a.step(100_000, seed=30301, record_flux=True)
    st_a = sim_a.to_host()
    _, misc_a = sim_a.get_fluxes()

    res_a = []
    for b in range(B_a):
        an = _analyze_p3_world(
            st_a.matter[b], st_a.bonds[b], st_a.e_field[b], PERM8, POPCOUNT4,
            KEY_CAT_BEST, KEY_LYSE_TARGET, KEY_BOND_TARGET, PAIR_IDX,
        )
        f_poly = int(misc_a[b, FLUX_POLY_D0] + misc_a[b, FLUX_POLY_D1] + misc_a[b, FLUX_POLY_D2])
        rec = {
            **meta_a[b], "mon": int(an[0]), "bnd": int(an[2]), "cl4": int(an[10]),
            "hydro": round(float(an[3] / max(1, an[1])), 4), "flux_poly": f_poly,
            "colonized": bool(an[0] > 500 and an[10] > 50 and f_poly > 0),
        }
        res_a.append(rec)
        print(f"  {rec['type']:18s}: init={rec['init_size']:2d} -> mon={rec['mon']:5d}, bnd={rec['bnd']:4d}, cl4={rec['cl4']:3d}, fPoly={rec['flux_poly']:6d}, col={rec['colonized']}")
    results["test_a"] = res_a

    # ------------------------------------------------------------------
    # Test B: Evolved Interspecies Heritability (Line H W#14 vs Line P W#13, B=8, 100k steps)
    # ------------------------------------------------------------------
    print("\n--- Test B: Evolved Interspecies Heritability (Line H W#14 vs Line P W#13, identical arena, 100k steps) ---")
    B_b = 8
    m_b = np.zeros((B_b, H, W), dtype=np.uint8)
    bo_b = np.zeros_like(m_b); en_b = np.zeros_like(m_b); me_b = np.zeros_like(m_b)
    u_b = rng.random((B_b, H, W), dtype=np.float32)
    m_b[u_b < 0.55] = np.uint8(SUB_MIN)

    # Identical sterile environment for all 8 worlds
    p_shared = PhysicsParamsV2(
        temperature=0.0006, photo_inflow=0.20, p_diss=0.03, p_diff=0.5,
        p_poly_move_scale=8.0, hydro_barrier=0.15, affinity_bias=0.6,
        p_unzip=0.01, p_lig_gen_mult=0.15, p_copy_err=0.005,
        day_period=0, light_width_frac=1.00, n_light_bands=1, light_drift_period=0,
    )
    ef_b = np.ones((B_b, H, W), dtype=np.float32)

    cls_h = extract_clusters(p2_data["matter"][14], p2_data["bonds"][14], p2_data["energy"][14], p2_data["meta"][14], p2_data["e_field"][14], min_size=8, max_size=32)
    cls_p = extract_clusters(p2_data["matter"][13], p2_data["bonds"][13], p2_data["energy"][13], p2_data["meta"][13], p2_data["e_field"][13], min_size=8, max_size=32)
    meta_b = []
    for rep in range(4):
        stamp_cluster(m_b, bo_b, en_b, me_b, rep, 64, 64, cls_h[rep])
        meta_b.append({"slot": rep, "line": "H_W14", "init_size": len(cls_h[rep])})
        stamp_cluster(m_b, bo_b, en_b, me_b, 4 + rep, 64, 64, cls_p[rep])
        meta_b.append({"slot": 4 + rep, "line": "P_W13", "init_size": len(cls_p[rep])})
    meta_b.sort(key=lambda x: x["slot"])

    sim_b = TCLG2GPUSimulator(LatticeStateV2(m_b, bo_b, en_b, me_b, ef_b, 0), [p_shared] * B_b)
    test_b_snaps = {}
    prev_step = 0
    for target_step in (10_000, 50_000, 100_000):
        sim_b.step(target_step - prev_step, seed=30302, record_flux=True)
        prev_step = target_step
        st_b = sim_b.to_host()
        snap = []
        for b in range(B_b):
            an = _analyze_p3_world(
                st_b.matter[b], st_b.bonds[b], st_b.e_field[b], PERM8, POPCOUNT4,
                KEY_CAT_BEST, KEY_LYSE_TARGET, KEY_BOND_TARGET, PAIR_IDX,
            )
            snap.append({
                **meta_b[b],
                "mon": int(an[0]), "bnd": int(an[2]), "cl4": int(an[10]),
                "hydro": round(float(an[3] / max(1, an[1])), 4),
                "res_hist": [int(x) for x in an[4]],
                "key_hist": [int(x) for x in an[5]],
                "pair_hist": [int(x) for x in an[6]],
            })
        h_hyd = [x["hydro"] for x in snap[:4] if x["bnd"] >= 10]
        p_hyd = [x["hydro"] for x in snap[4:] if x["bnd"] >= 10]
        print(f"  step={target_step:6d}: Line H alive={len(h_hyd)}/4 hydro={h_hyd} | Line P alive={len(p_hyd)}/4 hydro={p_hyd}")
        test_b_snaps[str(target_step)] = snap
    results["test_b"] = test_b_snaps

    # ------------------------------------------------------------------
    # Test C: Strict Dark Syntrophy Control (W#22 DARK donor on S0 vs S2 vs S3, B=6, 50k steps)
    # ------------------------------------------------------------------
    print("\n--- Test C: Strict Dark Syntrophy Control (W#22 DARK donors in total darkness: S0 vs S2 vs S3, 50k steps) ---")
    B_c = 6
    m_c = np.zeros((B_c, H, W), dtype=np.uint8)
    bo_c = np.zeros_like(m_c); en_c = np.zeros_like(m_c); me_c = np.zeros_like(m_c)
    u_c = rng.random((B_c, H, W), dtype=np.float32)
    # Slots 0-1: pure S0; Slots 2-3: pure S2; Slots 4-5: pure S3
    m_c[0:2][u_c[0:2] < 0.55] = np.uint8(SUB_MIN + 0)
    m_c[2:4][u_c[2:4] < 0.55] = np.uint8(SUB_MIN + 2)
    m_c[4:6][u_c[4:6] < 0.55] = np.uint8(SUB_MIN + 3)

    dark_cls = extract_clusters(p2_data["matter"][22], p2_data["bonds"][22], p2_data["energy"][22], p2_data["meta"][22], p2_data["e_field"][22], min_size=4, max_size=32, zone="dark")
    # Stamp top 3 dark clusters (compact dark inoculum) into each arena
    p_dark = PhysicsParamsV2(
        temperature=0.0006, photo_inflow=0.0, p_diss=0.03, p_diff=0.5,
        p_poly_move_scale=8.0, hydro_barrier=0.15, affinity_bias=0.6,
        p_unzip=0.01, p_lig_gen_mult=0.15, p_copy_err=0.015,
        day_period=0, light_width_frac=0.0, n_light_bands=1, light_drift_period=0,
    )
    meta_c = []
    sub_names = ["S0_STARVE", "S0_STARVE", "S2_WASTE", "S2_WASTE", "S3_WASTE", "S3_WASTE"]
    for b in range(B_c):
        init_m = 0
        for ci, off_x in enumerate((56, 64, 72)):
            if ci < len(dark_cls):
                stamp_cluster(m_c, bo_c, en_c, me_c, b, 64, off_x, dark_cls[ci])
                init_m += len(dark_cls[ci])
        meta_c.append({"slot": b, "substrate": sub_names[b], "init_mon": init_m})

    sim_c = TCLG2GPUSimulator(LatticeStateV2(m_c, bo_c, en_c, me_c, np.zeros((B_c, H, W), dtype=np.float32), 0), [p_dark] * B_c)
    sim_c.reset_fluxes()
    sim_c.step(50_000, seed=30303, record_flux=True)
    st_c = sim_c.to_host()
    cat_c, misc_c = sim_c.get_fluxes()

    res_c = []
    for b in range(B_c):
        an = _analyze_p3_world(
            st_c.matter[b], st_c.bonds[b], st_c.e_field[b], PERM8, POPCOUNT4,
            KEY_CAT_BEST, KEY_LYSE_TARGET, KEY_BOND_TARGET, PAIR_IDX,
        )
        f_poly = int(misc_c[b, FLUX_POLY_D0] + misc_c[b, FLUX_POLY_D1] + misc_c[b, FLUX_POLY_D2])
        rec = {
            **meta_c[b], "mon": int(an[0]), "bnd": int(an[2]), "cl4": int(an[10]),
            "flux_cat": int(np.sum(cat_c[b])), "flux_poly": f_poly,
            "flux_cat_S2_S0": int(cat_c[b, 0]),  # channel 0 is (2, 0)
            "flux_cat_S3_S0": int(cat_c[b, 1]),  # channel 1 is (3, 0)
            "flux_cat_S3_S1": int(cat_c[b, 2]),  # channel 2 is (3, 1)
        }
        res_c.append(rec)
        print(f"  {rec['substrate']:10s} (slot {b}): init={rec['init_mon']} -> mon={rec['mon']:4d}, bnd={rec['bnd']:4d}, fCat={rec['flux_cat']:6d} (S2->S0={rec['flux_cat_S2_S0']}, S3->S0={rec['flux_cat_S3_S0']}), fPoly={rec['flux_poly']:5d}")
    results["test_c"] = res_c

    (out_dir / "phase3_v21_tests_abc.json").write_text(json.dumps(results, indent=2))
    print(f"Saved Tests A/B/C results to {out_dir / 'phase3_v21_tests_abc.json'}")


def main() -> None:
    out_dir = Path("runs/phase3_v21")
    out_dir.mkdir(parents=True, exist_ok=True)
    p2_data = np.load("runs/phase2_v21/phase2_v21_final.npz", allow_pickle=False)
    p2_params = [PhysicsParamsV2(**kw) for kw in json.loads(str(p2_data["params_json"]))]

    run_block1_deep_evolution(p2_data, p2_params, out_dir)
    run_block2_tests_abc(p2_data, p2_params, out_dir)


if __name__ == "__main__":
    main()
