"""Phase 1b GPU Experiment for TCLG v3.1 (UV Photolysis + Biogenic Generator Balance):
  Step 0: Bitwise CPU <-> GPU equivalence on v3.1 (mode 111 + photolysis + iso_tag)
  Block 1: 2x2 Calibration of Pillar 1 vs Controls (6 modes x 2 niches x 3 paired seeds = 36 worlds, 400k steps)
  Block 2: Deep Trajectory 400k -> 1.0M (8 worlds: CTRL_000, CTRL_011, V31_111_best x2 in SYN_COLD & FULL_COLD, 120 slices)
"""

from __future__ import annotations

import json
from pathlib import Path
import time
import numpy as np
import numba

from src.tclg3_cpu import (
    BOND_E,
    BOND_N,
    BOND_S,
    BOND_W,
    DEFAULT_CHEM_V3,
    E_MAX,
    MON_MIN,
    POPCOUNT4,
    SUB_MAX,
    LatticeStateV3,
    PhysicsParamsV3,
    init_lattice_v3,
    make_photic_bands_v3,
    step_lattice_v3,
)
from src.tclg3_gpu import FLUX_NAMES_V3, HAS_CUDA, TCLG3GPUSimulator

OUT_DIR = Path("/content/runs/phase1b_v31")

MODES_6 = [
    ("CTRL_000",         0, 0, 0, 0.0,    1.00),
    ("CTRL_011",         0, 1, 1, 0.0,    1.00),
    ("V31_111_slow_low", 1, 1, 1, 0.0005, 0.15),
    ("V31_111_slow_mid", 1, 1, 1, 0.0005, 0.30),
    ("V31_111_fast_low", 1, 1, 1, 0.0015, 0.15),
    ("V31_111_fast_mid", 1, 1, 1, 0.0015, 0.30),
]
NICHES = [
    ("SYN_COLD", 0.35, 2),
    ("FULL_COLD", 1.00, 1),
]
SHARED_SEEDS = [1001, 2002, 3003]


@numba.njit
def _fast_world_metrics_v31(
    matter: np.ndarray, bonds: np.ndarray, e_field: np.ndarray, perm8: np.ndarray,
) -> tuple:
    h, w = matter.shape
    mon = 0; hydro = 0; bond_deg_sum = 0; s0_cnt = 0
    bio_tags = np.zeros(8, dtype=np.int64)
    sub_lit_tot = 0; sub_lit_bio = 0
    sub_drk_tot = 0; sub_drk_bio = 0
    k8_hist = np.zeros(256, dtype=np.int64)
    k12_hist = np.zeros(4096, dtype=np.int64)

    for y in range(h):
        for x in range(w):
            m = matter[y, x]
            b = bonds[y, x]
            lit = e_field[y, x] > 0.5
            if m == 1:
                s0_cnt += 1
            elif 2 <= m <= SUB_MAX:
                tg = (m - 2) & 7
                bio_tags[tg] += 1
                if lit:
                    sub_lit_tot += 1
                    if tg != 0:
                        sub_lit_bio += 1
                else:
                    sub_drk_tot += 1
                    if tg != 0:
                        sub_drk_bio += 1
            elif m >= MON_MIN:
                mon += 1
                rc = m - MON_MIN
                if rc & 1:
                    hydro += 1
                if b != 0:
                    pc = (b & 1) + ((b >> 1) & 1) + ((b >> 2) & 1) + ((b >> 3) & 1)
                    bond_deg_sum += pc
                    if b & 1:
                        d_cp = 0; ny = (y - 1) % h; nx = x
                    elif b & 2:
                        d_cp = 1; ny = y; nx = (x + 1) % w
                    elif b & 4:
                        d_cp = 2; ny = (y + 1) % h; nx = x
                    else:
                        d_cp = 3; ny = y; nx = (x - 1) % w
                    mn = matter[ny, nx]; bn = bonds[ny, nx]
                    rn = (mn - MON_MIN) if mn >= MON_MIN else 0
                    other = b & (~(1 << d_cp)) & 0x0F
                    pco = (other & 1) + ((other >> 1) & 1) + ((other >> 2) & 1) + ((other >> 3) & 1)
                    if pco == 0:
                        geo = 0
                    elif pco >= 2:
                        geo = 3
                    else:
                        opp = 1 << ((d_cp + 2) & 3)
                        geo = 1 if other == opp else 2
                    k_core = perm8[(rc << 5) | (rn << 2) | geo]
                    k8_hist[k_core] += 1

                    perp_d = (d_cp + 1) & 3
                    perp_bit = 1 << perp_d
                    if perp_d == 0: dy_p, dx_p = -1, 0
                    elif perp_d == 1: dy_p, dx_p = 0, 1
                    elif perp_d == 2: dy_p, dx_p = 1, 0
                    else: dy_p, dx_p = 0, -1
                    has_mc = (b & perp_bit) != 0
                    has_mn = (bn & perp_bit) != 0
                    m_mc = matter[(y + dy_p) % h, (x + dx_p) % w]
                    m_mn = matter[(ny + dy_p) % h, (nx + dx_p) % w]
                    r_mc = (m_mc - MON_MIN) if m_mc >= MON_MIN else 0
                    r_mn = (m_mn - MON_MIN) if m_mn >= MON_MIN else 0
                    if (not has_mc) and (not has_mn):
                        pc_n = (bn & 1) + ((bn >> 1) & 1) + ((bn >> 2) & 1) + ((bn >> 3) & 1)
                        k_fine = ((1 if pc >= 2 else 0) << 1) | (1 if pc_n >= 2 else 0)
                    elif has_mc and (not has_mn):
                        k_fine = 4 + ((r_mc * 3 + 1) & 3)
                    elif (not has_mc) and has_mn:
                        k_fine = 8 + ((r_mn * 3 + 2) & 3)
                    else:
                        k_fine = 12 + (((r_mc * 5) ^ (r_mn * 3)) & 3)
                    k12_hist[(k_core << 4) | k_fine] += 1

    vis = np.zeros((h, w), dtype=np.uint8)
    qy = np.empty(h * w, dtype=np.int32)
    qx = np.empty(h * w, dtype=np.int32)
    cl2 = 0; cl4 = 0; cl8 = 0; cl12 = 0; cl_sz_sum = 0; max_cl = 0
    for y in range(h):
        for x in range(w):
            if bonds[y, x] != 0 and vis[y, x] == 0:
                head = 0; tail = 0
                qy[tail] = y; qx[tail] = x; tail += 1
                vis[y, x] = 1
                while head < tail:
                    cy = qy[head]; cx = qx[head]; head += 1
                    bb = bonds[cy, cx]
                    if bb & 1:
                        ny = (cy - 1) % h; nx = cx
                        if vis[ny, nx] == 0: vis[ny, nx] = 1; qy[tail] = ny; qx[tail] = nx; tail += 1
                    if bb & 2:
                        ny = cy; nx = (cx + 1) % w
                        if vis[ny, nx] == 0: vis[ny, nx] = 1; qy[tail] = ny; qx[tail] = nx; tail += 1
                    if bb & 4:
                        ny = (cy + 1) % h; nx = cx
                        if vis[ny, nx] == 0: vis[ny, nx] = 1; qy[tail] = ny; qx[tail] = nx; tail += 1
                    if bb & 8:
                        ny = cy; nx = (cx - 1) % w
                        if vis[ny, nx] == 0: vis[ny, nx] = 1; qy[tail] = ny; qx[tail] = nx; tail += 1
                if tail >= 2:
                    cl2 += 1; cl_sz_sum += tail
                    if tail >= 4: cl4 += 1
                    if tail >= 8: cl8 += 1
                    if tail >= 12: cl12 += 1
                    if tail > max_cl: max_cl = tail

    tot_k = 0
    for i in range(256): tot_k += k8_hist[i]
    h8 = 0.0; h12 = 0.0
    if tot_k > 0:
        inv_t = 1.0 / tot_k
        for i in range(256):
            c = k8_hist[i]
            if c > 0: p = c * inv_t; h8 -= p * np.log(p)
        for i in range(4096):
            c = k12_hist[i]
            if c > 0: p = c * inv_t; h12 -= p * np.log(p)
    eff_k8 = np.exp(h8) if tot_k > 0 else 0.0
    eff_k12 = np.exp(h12) if tot_k > 0 else 0.0
    mean_cl = (cl_sz_sum / cl2) if cl2 > 0 else 0.0
    hydro_f = (hydro / mon) if mon > 0 else 0.0
    bio_lit_f = (sub_lit_bio / sub_lit_tot) if sub_lit_tot > 0 else 0.0
    bio_drk_f = (sub_drk_bio / sub_drk_tot) if sub_drk_tot > 0 else 0.0
    return (
        mon, bond_deg_sum // 2, cl2, cl4, cl8, cl12, max_cl,
        mean_cl, hydro_f, eff_k8, eff_k12, s0_cnt, bio_tags, bio_lit_f, bio_drk_f,
    )


def _check_mass_sym(matter: np.ndarray, bonds: np.ndarray, mass0: np.ndarray) -> tuple[int, int]:
    mass_err = int(np.sum(np.abs(np.sum(matter > 0, axis=(1, 2)) - mass0)))
    b_n = (bonds & BOND_N) != 0
    b_s_up = (np.roll(bonds, 1, axis=1) & BOND_S) != 0
    b_e = (bonds & BOND_E) != 0
    b_w_rt = (np.roll(bonds, -1, axis=2) & BOND_W) != 0
    sym_err = int(np.sum(b_n != b_s_up) + np.sum(b_e != b_w_rt))
    return mass_err, sym_err


def verify_v31_bitwise_cpu_gpu() -> None:
    print("=== Step 0: Bitwise CPU <-> GPU Verification for TCLG v3.1 (111 + photolysis + iso_tag) ===")
    st_cpu = init_lattice_v3(
        4, 32, 32, seed=2026031, substrate_density=0.35, monomer_density=0.25, init_sub_level=4,
        e_field=make_photic_bands_v3(32, 32, light_width_frac=0.5, n_light_bands=2),
    )
    rng = np.random.default_rng(777)
    sub_m = (st_cpu.matter >= 2) & (st_cpu.matter <= SUB_MAX)
    st_cpu.matter[sub_m] = (2 + rng.integers(0, 6, size=int(sub_m.sum())) * 8 + rng.integers(0, 8, size=int(sub_m.sum()))).astype(np.uint8)
    st_cpu.energy[st_cpu.matter >= MON_MIN] = rng.integers(0, E_MAX + 1, size=int(np.sum(st_cpu.matter >= MON_MIN)), dtype=np.uint8)
    iso = np.where(st_cpu.matter >= MON_MIN, np.uint8(1), np.uint8(0))
    iso[:, 16:, :] = np.where(st_cpu.matter[:, 16:, :] >= MON_MIN, np.uint8(2), np.uint8(0))
    st_cpu.iso_tag = iso

    st_gpu0 = LatticeStateV3(
        matter=st_cpu.matter.copy(), bonds=st_cpu.bonds.copy(), energy=st_cpu.energy.copy(),
        meta=st_cpu.meta.copy(), e_field=st_cpu.e_field.copy(), step=0, iso_tag=st_cpu.iso_tag.copy(),
    )
    params = PhysicsParamsV3(
        temperature=0.005, photo_inflow=0.25, p_diss=0.03,
        day_period=40, light_drift_period=25,
        enable_bio_tags=1, enable_k12=1, enable_stokes_mem=1,
        p_photolyse_eff=0.02, p_bio_gen=0.20,
    )
    stats_cpu: dict[str, int] = {}
    for _ in range(200):
        step_lattice_v3(st_cpu, params, seed=42, stats=stats_cpu)

    sim = TCLG3GPUSimulator(st_gpu0, params, seed=42)
    sim.run(200)
    st_gpu = sim.to_host_state()
    flux_gpu = sim.read_flux()

    diff = (
        int(np.sum(st_cpu.matter != st_gpu.matter))
        + int(np.sum(st_cpu.bonds != st_gpu.bonds))
        + int(np.sum(st_cpu.energy != st_gpu.energy))
        + int(np.sum(st_cpu.meta != st_gpu.meta))
        + int(np.sum(st_cpu.iso_tag != st_gpu.iso_tag))
    )
    flux_mismatches = {}
    for idx, name in enumerate(FLUX_NAMES_V3):
        cv = int(stats_cpu.get(name, 0)); gv = int(np.sum(flux_gpu[:, idx]))
        if cv != gv:
            flux_mismatches[name] = (cv, gv)
    print(f"  v3.1 CPU<->GPU bitwise check: tensor_diff={diff}, flux_mismatches={len(flux_mismatches)}, flux_photolyse={stats_cpu.get('flux_photolyse', 0)}")
    assert diff == 0 and len(flux_mismatches) == 0, f"Mismatch: diff={diff}, flux={flux_mismatches}"


def _record_telemetry(fh, step: int, meta_list: list[dict], st: LatticeStateV3, flux: np.ndarray, perm8: np.ndarray) -> list[dict]:
    rows = []
    for b, m_info in enumerate(meta_list):
        ef_b = st.e_field[b] if st.e_field.ndim == 3 else st.e_field
        (
            mon, nb, cl2, cl4, cl8, cl12, max_cl,
            mean_cl, hydro_f, eff_k8, eff_k12, s0_cnt, btags, bio_lit_f, bio_drk_f,
        ) = _fast_world_metrics_v31(st.matter[b], st.bonds[b], ef_b, perm8)
        f_dict = {name: int(flux[b, i]) for i, name in enumerate(FLUX_NAMES_V3)}
        lig_t = f_dict["flux_lig_tmpl"]; lig_gb = f_dict["flux_lig_gen_bonded"]
        bnd_tb = lig_t / (lig_t + lig_gb) if (lig_t + lig_gb) > 0 else 0.0
        tot_s = int(np.sum(btags)); bio_s = int(np.sum(btags[1:]))
        bio_frac = bio_s / max(1, tot_s)
        if bio_s > 0:
            ps = np.array([x / bio_s for x in btags[1:] if x > 0], dtype=np.float64)
            eff_tags = float(np.exp(-np.sum(ps * np.log(ps))))
        else:
            eff_tags = 0.0
        recyc = f_dict["flux_cat_bio_cons"] / (f_dict["flux_cat_bio_gen"] + 1.0)
        row = {
            "step": int(step), "slot": int(b), **m_info,
            "mon": int(mon), "bonds": int(nb), "cl2": int(cl2), "cl4": int(cl4),
            "cl8": int(cl8), "cl12": int(cl12), "max_cl": int(max_cl),
            "mean_cl_size": round(float(mean_cl), 4), "hydro_frac": round(float(hydro_f), 4),
            "eff_K8": round(float(eff_k8), 3), "eff_K12": round(float(eff_k12), 3),
            "s0_count": int(s0_cnt), "bio_tag_counts": [int(x) for x in btags],
            "bio_sub_frac": round(float(bio_frac), 4),
            "bio_sub_frac_light": round(float(bio_lit_f), 4),
            "bio_sub_frac_dark": round(float(bio_drk_f), 4),
            "eff_bio_tags": round(float(eff_tags), 3),
            "recycle_ratio": round(float(recyc), 4),
            "bndT_bonded": round(float(bnd_tb), 4),
            **f_dict,
        }
        fh.write(json.dumps(row) + "\n")
        rows.append(row)
    fh.flush()
    return rows


def run_block1() -> tuple[LatticeStateV3, list[dict], list[PhysicsParamsV3], list[dict]]:
    print("=== Block 1: TCLG v3.1 Calibration Sweep (B=36, 128x128, 400,000 steps) ===")
    t0 = time.perf_counter()
    h, w = 128, 128
    b_size = 36
    perm8 = DEFAULT_CHEM_V3["PERM8"]

    matter = np.zeros((b_size, h, w), dtype=np.uint8)
    bonds = np.zeros((b_size, h, w), dtype=np.uint8)
    energy = np.zeros((b_size, h, w), dtype=np.uint8)
    meta = np.zeros((b_size, h, w), dtype=np.uint8)
    e_field = np.zeros((b_size, h, w), dtype=np.float32)

    params_list: list[PhysicsParamsV3] = []
    meta_list: list[dict] = []

    for n_idx, (n_name, lw, n_bands) in enumerate(NICHES):
        ef_n = make_photic_bands_v3(h, w, light_width_frac=lw, n_light_bands=n_bands)
        base_soups = [
            init_lattice_v3(1, h, w, seed=s_val + n_idx * 10000, substrate_density=0.35, monomer_density=0.20, init_sub_level=0)
            for s_val in SHARED_SEEDS
        ]
        for m_idx, (m_name, eb, ek, es, p_pl, p_bg) in enumerate(MODES_6):
            for s_idx, s_val in enumerate(SHARED_SEEDS):
                slot = n_idx * 18 + m_idx * 3 + s_idx
                matter[slot] = base_soups[s_idx].matter[0]
                e_field[slot] = ef_n
                params_list.append(
                    PhysicsParamsV3(
                        temperature=0.0003, photo_inflow=0.20, p_diss=0.03, p_diff=0.5,
                        p_poly_move_scale=8.0, hydro_barrier=0.15, affinity_bias=0.6,
                        p_unzip=0.01, p_lig_gen_mult=0.15, p_copy_err=0.01,
                        light_width_frac=lw, n_light_bands=n_bands,
                        enable_bio_tags=eb, enable_k12=ek, enable_stokes_mem=es,
                        stokes_alpha=2.0, p_photolyse_eff=p_pl, p_bio_gen=p_bg,
                    )
                )
                meta_list.append({
                    "niche": n_name, "mode": m_name,
                    "eb": eb, "ek": ek, "es": es,
                    "p_photolyse_eff": p_pl, "p_bio_gen": p_bg,
                    "seed_idx": s_idx, "init_seed": s_val,
                })

    st0 = LatticeStateV3(matter=matter, bonds=bonds, energy=energy, meta=meta, e_field=e_field, step=0)
    mass0 = np.sum(st0.matter > 0, axis=(1, 2))
    sim = TCLG3GPUSimulator(st0, params_list, seed=20260310)

    last_rows: list[dict] = []
    tel_path = OUT_DIR / "block1_telemetry.jsonl"
    with tel_path.open("w", encoding="utf-8") as fh:
        for _ in range(40):
            sim.run(10_000)
            flux = sim.read_flux(reset=True)
            st_cur = sim.to_host_state()
            last_rows = _record_telemetry(fh, sim.step, meta_list, st_cur, flux, perm8)
            if sim.step in (200_000, 400_000):
                m_err, s_err = _check_mass_sym(st_cur.matter, st_cur.bonds, mass0)
                assert m_err == 0 and s_err == 0
                ckpt_name = f"block1_ckpt_{sim.step // 1000}k.npz"
                np.savez_compressed(
                    OUT_DIR / ckpt_name,
                    matter=st_cur.matter, bonds=st_cur.bonds, energy=st_cur.energy, meta=st_cur.meta,
                    step=np.int64(sim.step), meta_json=np.array(json.dumps(meta_list)),
                )
                alive = sum(1 for r in last_rows if r["mon"] >= 500 and r["bonds"] >= 200)
                print(f"  [Block 1 step {sim.step:,}] elapsed={time.perf_counter()-t0:.1f}s, alive={alive}/36, mass_err=0, sym_err=0")

    print(f"Block 1 done in {time.perf_counter()-t0:.1f}s.")
    return sim.to_host_state(), meta_list, params_list, last_rows


def run_block2(
    st_b1: LatticeStateV3, meta_b1: list[dict], params_b1: list[PhysicsParamsV3], rows400: list[dict],
) -> None:
    print("=== Block 2: Deep Trajectory 400k -> 1.0M (B=8, 128x128, +600k steps, 120 slices) ===")
    t0 = time.perf_counter()
    perm8 = DEFAULT_CHEM_V3["PERM8"]

    # Score the 4 V31_111_* candidates on 400k survival, bio_sub_frac in [0.10, 0.45], recycle_ratio & eff_bio_tags
    cand_names = ["V31_111_slow_low", "V31_111_slow_mid", "V31_111_fast_low", "V31_111_fast_mid"]
    best_mode = cand_names[0]
    best_score = -1e9
    for cn in cand_names:
        crows = [r for r in rows400 if r["mode"] == cn]
        alv = sum(1 for r in crows if r["mon"] >= 500 and r["bonds"] >= 200)
        bf = float(np.mean([r["bio_sub_frac"] for r in crows if r["mon"] >= 500])) if alv > 0 else 0.0
        rec = float(np.mean([r["recycle_ratio"] for r in crows if r["mon"] >= 500])) if alv > 0 else 0.0
        etg = float(np.mean([r["eff_bio_tags"] for r in crows if r["mon"] >= 500])) if alv > 0 else 0.0
        in_band = 1.0 if (0.10 <= bf <= 0.45) else 0.3
        score = alv * 100.0 + in_band * (10.0 + rec * 10.0 + etg)
        print(f"  Candidate {cn:<17}: alive={alv}/6, bio_frac={bf*100:.1f}%, recyc={rec:.3f}, eff_tags={etg:.2f}, score={score:.2f}")
        if score > best_score:
            best_score = score
            best_mode = cn
    print(f"  ==> Selected best v3.1 mode for Block 2: {best_mode}")

    def _find_slot(niche: str, mode: str, pref_seed: int) -> int:
        # Prefer pref_seed if alive, else any alive seed of (niche, mode), else pref_seed
        cands = [r["slot"] for r in rows400 if r["niche"] == niche and r["mode"] == mode]
        for s in cands:
            if meta_b1[s]["seed_idx"] == pref_seed and rows400[s]["mon"] >= 500:
                return s
        for s in cands:
            if rows400[s]["mon"] >= 500:
                return s
        return cands[0]

    chosen_slots = [
        _find_slot("SYN_COLD", "CTRL_000", 0),
        _find_slot("SYN_COLD", "CTRL_011", 0),
        _find_slot("SYN_COLD", best_mode, 0),
        _find_slot("SYN_COLD", best_mode, 1),
        _find_slot("FULL_COLD", "CTRL_000", 0),
        _find_slot("FULL_COLD", "CTRL_011", 0),
        _find_slot("FULL_COLD", best_mode, 0),
        _find_slot("FULL_COLD", best_mode, 1),
    ]
    chosen_meta = [{**meta_b1[s], "src_slot": s, "selected_best_v31": best_mode} for s in chosen_slots]
    for i, cm in enumerate(chosen_meta):
        print(f"    Slot {i}: {cm['niche']:<9} {cm['mode']:<17} (seed_idx={cm['seed_idx']}, mon400={rows400[cm['src_slot']]['mon']})")

    idx = np.array(chosen_slots, dtype=np.int64)
    st2 = LatticeStateV3(
        matter=st_b1.matter[idx].copy(), bonds=st_b1.bonds[idx].copy(),
        energy=st_b1.energy[idx].copy(), meta=st_b1.meta[idx].copy(),
        e_field=st_b1.e_field[idx].copy(), step=st_b1.step,
    )
    params2 = [params_b1[int(s)] for s in chosen_slots]
    mass0 = np.sum(st2.matter > 0, axis=(1, 2))
    sim2 = TCLG3GPUSimulator(st2, params2, seed=20260311)

    n_slices = 120
    slices_matter = np.empty((n_slices, 8, 128, 128), dtype=np.uint8)
    slices_bonds = np.empty((n_slices, 8, 128, 128), dtype=np.uint8)
    slice_steps = np.empty(n_slices, dtype=np.int64)

    tel_path = OUT_DIR / "block2_telemetry.jsonl"
    with tel_path.open("w", encoding="utf-8") as fh:
        for i in range(n_slices):
            sim2.run(5_000)
            flux = sim2.read_flux(reset=True)
            st_cur = sim2.to_host_state()
            slices_matter[i] = st_cur.matter
            slices_bonds[i] = st_cur.bonds
            slice_steps[i] = sim2.step
            _record_telemetry(fh, sim2.step, chosen_meta, st_cur, flux, perm8)
            if (i + 1) % 30 == 0:
                m_err, s_err = _check_mass_sym(st_cur.matter, st_cur.bonds, mass0)
                assert m_err == 0 and s_err == 0
                print(f"  [Block 2 step {sim2.step:,}] elapsed={time.perf_counter()-t0:.1f}s, mass_err=0, sym_err=0")

    np.savez_compressed(
        OUT_DIR / "block2_slices.npz",
        matter=slices_matter, bonds=slices_bonds, steps=slice_steps,
        meta_json=np.array(json.dumps(chosen_meta)),
    )
    st_end = sim2.to_host_state()
    np.savez_compressed(
        OUT_DIR / "block2_final_1M.npz",
        matter=st_end.matter, bonds=st_end.bonds, energy=st_end.energy, meta=st_end.meta,
        step=np.int64(st_end.step), meta_json=np.array(json.dumps(chosen_meta)),
    )
    print(f"Block 2 done in {time.perf_counter()-t0:.1f}s.")


def main() -> None:
    assert HAS_CUDA, "CUDA GPU required"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()
    verify_v31_bitwise_cpu_gpu()
    st_b1, meta_b1, params_b1, rows400 = run_block1()
    run_block2(st_b1, meta_b1, params_b1, rows400)
    print(f"=== Phase 1b (TCLG v3.1) COMPLETE in {time.perf_counter()-t_all:.1f}s ===")


if __name__ == "__main__":
    main()
