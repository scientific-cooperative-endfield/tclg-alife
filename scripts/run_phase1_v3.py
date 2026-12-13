"""Phase 1 GPU Experiment for TCLG v3.0 (Frozen Physics 4891d71):
  Block 1: 2x2x2 Factorial Ablation (8 modes x 2 niches x 4 paired seeds = 64 worlds, 400,000 steps)
  Block 2: Deep Trajectory 400k -> 1.0M (8 worlds, 120 slices every 5,000 steps)

Strictly p_abiotic=0, bg_inflow_ratio=0, ALL DECAY=1.0, Zero Verbs, 0 initial bonds.
"""

from __future__ import annotations

from dataclasses import asdict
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
    MON_MIN,
    POPCOUNT4,
    SUB_MAX,
    LatticeStateV3,
    PhysicsParamsV3,
    init_lattice_v3,
    make_photic_bands_v3,
)
from src.tclg3_gpu import FLUX_NAMES_V3, HAS_CUDA, TCLG3GPUSimulator

OUT_DIR = Path("/content/runs/phase1_v3")

MODES_8 = [
    (0, 0, 0),
    (1, 0, 0),
    (0, 1, 0),
    (0, 0, 1),
    (1, 1, 0),
    (1, 0, 1),
    (0, 1, 1),
    (1, 1, 1),
]
MODE_NAMES = [f"{a}{b}{c}" for a, b, c in MODES_8]
NICHES = [
    ("SYN_COLD", 0.35, 2),
    ("FULL_COLD", 1.00, 1),
]
SHARED_SEEDS = [1001, 2002, 3003, 4004]


@numba.njit
def _fast_world_metrics(
    matter: np.ndarray, bonds: np.ndarray, perm8: np.ndarray,
) -> tuple:
    """Compute structural, bio-tag, K8/K12 diversity metrics for a single (H, W) world."""
    h, w = matter.shape
    mon = 0
    hydro = 0
    bond_deg_sum = 0
    s0_cnt = 0
    bio_tags = np.zeros(8, dtype=np.int64)

    # Active keys on bonded cells (using canonical smallest-dir bonded partner for deterministic snapshot K8/K12)
    k8_hist = np.zeros(256, dtype=np.int64)
    k12_hist = np.zeros(4096, dtype=np.int64)

    for y in range(h):
        for x in range(w):
            m = matter[y, x]
            b = bonds[y, x]
            if m == 1:
                s0_cnt += 1
            elif 2 <= m <= SUB_MAX:
                tg = (m - 2) & 7
                bio_tags[tg] += 1
            elif m >= MON_MIN:
                mon += 1
                rc = m - MON_MIN
                if rc & 1:
                    hydro += 1
                if b != 0:
                    pc = 0
                    if b & 1: pc += 1
                    if b & 2: pc += 1
                    if b & 4: pc += 1
                    if b & 8: pc += 1
                    bond_deg_sum += pc

                    # Compute canonical K8 & K12 for this bonded cell (first bonded dir N=0,E=1,S=2,W=3)
                    d_cp = 0
                    ny, nx = y, x
                    if b & 1:
                        d_cp = 0; ny = (y - 1) % h; nx = x
                    elif b & 2:
                        d_cp = 1; ny = y; nx = (x + 1) % w
                    elif b & 4:
                        d_cp = 2; ny = (y + 1) % h; nx = x
                    else:
                        d_cp = 3; ny = y; nx = (x - 1) % w

                    mn = matter[ny, nx]
                    bn = bonds[ny, nx]
                    rn = (mn - MON_MIN) if mn >= MON_MIN else 0
                    other = b & (~(1 << d_cp)) & 0x0F
                    pco = 0
                    if other & 1: pco += 1
                    if other & 2: pco += 1
                    if other & 4: pco += 1
                    if other & 8: pco += 1
                    if pco == 0:
                        geo = 0
                    elif pco >= 2:
                        geo = 3
                    else:
                        opp = 1 << ((d_cp + 2) & 3)
                        geo = 1 if other == opp else 2
                    k_core = perm8[(rc << 5) | (rn << 2) | geo]
                    k8_hist[k_core] += 1

                    # Perpendicular direction cw from d_cp for snapshot K_fine
                    perp_d = (d_cp + 1) & 3
                    perp_bit = 1 << perp_d
                    if perp_d == 0:
                        dy_p, dx_p = -1, 0
                    elif perp_d == 1:
                        dy_p, dx_p = 0, 1
                    elif perp_d == 2:
                        dy_p, dx_p = 1, 0
                    else:
                        dy_p, dx_p = 0, -1
                    has_mc = (b & perp_bit) != 0
                    has_mn = (bn & perp_bit) != 0
                    m_mc = matter[(y + dy_p) % h, (x + dx_p) % w]
                    m_mn = matter[(ny + dy_p) % h, (nx + dx_p) % w]
                    r_mc = (m_mc - MON_MIN) if m_mc >= MON_MIN else 0
                    r_mn = (m_mn - MON_MIN) if m_mn >= MON_MIN else 0
                    if (not has_mc) and (not has_mn):
                        pc_n = 0
                        if bn & 1: pc_n += 1
                        if bn & 2: pc_n += 1
                        if bn & 4: pc_n += 1
                        if bn & 8: pc_n += 1
                        dc_cl = 1 if pc >= 2 else 0
                        dn_cl = 1 if pc_n >= 2 else 0
                        k_fine = (dc_cl << 1) | dn_cl
                    elif has_mc and (not has_mn):
                        k_fine = 4 + ((r_mc * 3 + 1) & 3)
                    elif (not has_mc) and has_mn:
                        k_fine = 8 + ((r_mn * 3 + 2) & 3)
                    else:
                        k_fine = 12 + (((r_mc * 5) ^ (r_mn * 3)) & 3)
                    k12_hist[(k_core << 4) | k_fine] += 1

    # Connected components of bonded cells (BFS)
    vis = np.zeros((h, w), dtype=np.uint8)
    qy = np.empty(h * w, dtype=np.int32)
    qx = np.empty(h * w, dtype=np.int32)
    cl2 = 0; cl4 = 0; cl8 = 0; cl12 = 0
    cl_sz_sum = 0
    max_cl = 0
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
                        if vis[ny, nx] == 0:
                            vis[ny, nx] = 1; qy[tail] = ny; qx[tail] = nx; tail += 1
                    if bb & 2:
                        ny = cy; nx = (cx + 1) % w
                        if vis[ny, nx] == 0:
                            vis[ny, nx] = 1; qy[tail] = ny; qx[tail] = nx; tail += 1
                    if bb & 4:
                        ny = (cy + 1) % h; nx = cx
                        if vis[ny, nx] == 0:
                            vis[ny, nx] = 1; qy[tail] = ny; qx[tail] = nx; tail += 1
                    if bb & 8:
                        ny = cy; nx = (cx - 1) % w
                        if vis[ny, nx] == 0:
                            vis[ny, nx] = 1; qy[tail] = ny; qx[tail] = nx; tail += 1
                if tail >= 2:
                    cl2 += 1
                    cl_sz_sum += tail
                    if tail >= 4: cl4 += 1
                    if tail >= 8: cl8 += 1
                    if tail >= 12: cl12 += 1
                    if tail > max_cl: max_cl = tail

    # Effective K8 and K12 (exp Shannon entropy)
    tot_k = 0
    for i in range(256):
        tot_k += k8_hist[i]
    h8 = 0.0
    h12 = 0.0
    if tot_k > 0:
        inv_t = 1.0 / tot_k
        for i in range(256):
            c = k8_hist[i]
            if c > 0:
                p = c * inv_t
                h8 -= p * np.log(p)
        for i in range(4096):
            c = k12_hist[i]
            if c > 0:
                p = c * inv_t
                h12 -= p * np.log(p)
    eff_k8 = np.exp(h8) if tot_k > 0 else 0.0
    eff_k12 = np.exp(h12) if tot_k > 0 else 0.0
    mean_cl = (cl_sz_sum / cl2) if cl2 > 0 else 0.0
    hydro_f = (hydro / mon) if mon > 0 else 0.0
    return (
        mon, bond_deg_sum // 2, cl2, cl4, cl8, cl12, max_cl,
        mean_cl, hydro_f, eff_k8, eff_k12, s0_cnt, bio_tags,
    )


def _check_mass_sym(matter: np.ndarray, bonds: np.ndarray, mass0: np.ndarray) -> tuple[int, int]:
    mass_err = int(np.sum(np.abs(np.sum(matter > 0, axis=(1, 2)) - mass0)))
    b_n = (bonds & BOND_N) != 0
    b_s_up = (np.roll(bonds, 1, axis=1) & BOND_S) != 0
    b_e = (bonds & BOND_E) != 0
    b_w_rt = (np.roll(bonds, -1, axis=2) & BOND_W) != 0
    sym_err = int(np.sum(b_n != b_s_up) + np.sum(b_e != b_w_rt))
    return mass_err, sym_err


def _record_telemetry(
    fh, step: int, meta_list: list[dict], st: LatticeStateV3, flux: np.ndarray, perm8: np.ndarray,
) -> list[dict]:
    rows = []
    for b, m_info in enumerate(meta_list):
        mon, nb, cl2, cl4, cl8, cl12, max_cl, mean_cl, hydro_f, eff_k8, eff_k12, s0_cnt, btags = _fast_world_metrics(
            st.matter[b], st.bonds[b], perm8,
        )
        f_dict = {name: int(flux[b, i]) for i, name in enumerate(FLUX_NAMES_V3)}
        lig_t = f_dict["flux_lig_tmpl"]
        lig_gb = f_dict["flux_lig_gen_bonded"]
        bnd_t_bonded = lig_t / (lig_t + lig_gb) if (lig_t + lig_gb) > 0 else 0.0
        poly_tot = f_dict["flux_poly"]
        poly_fine_pct = f_dict["flux_poly_fine_hit"] / poly_tot if poly_tot > 0 else 0.0

        row = {
            "step": int(step),
            "slot": int(b),
            **m_info,
            "mon": int(mon),
            "bonds": int(nb),
            "cl2": int(cl2),
            "cl4": int(cl4),
            "cl8": int(cl8),
            "cl12": int(cl12),
            "max_cl": int(max_cl),
            "mean_cl_size": round(float(mean_cl), 4),
            "hydro_frac": round(float(hydro_f), 4),
            "eff_K8": round(float(eff_k8), 3),
            "eff_K12": round(float(eff_k12), 3),
            "s0_count": int(s0_cnt),
            "bio_tag_counts": [int(x) for x in btags],
            "bndT_bonded": round(float(bnd_t_bonded), 4),
            "poly_fine_hit_pct": round(float(poly_fine_pct), 4),
            **f_dict,
        }
        fh.write(json.dumps(row) + "\n")
        rows.append(row)
    fh.flush()
    return rows


def run_block1() -> tuple[LatticeStateV3, list[dict], list[PhysicsParamsV3], np.ndarray]:
    print("=== Block 1: 2x2x2 Factorial Ablation (B=64, 128x128, 400,000 steps) ===")
    t0 = time.perf_counter()
    h, w = 128, 128
    b_size = 64
    perm8 = DEFAULT_CHEM_V3["PERM8"]

    # Build paired initial states (4 shared seeds per niche, copied identically across all 8 modes)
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
        for m_idx, (eb, ek, es) in enumerate(MODES_8):
            m_name = MODE_NAMES[m_idx]
            for s_idx, s_val in enumerate(SHARED_SEEDS):
                slot = n_idx * 32 + m_idx * 4 + s_idx
                matter[slot] = base_soups[s_idx].matter[0]
                e_field[slot] = ef_n
                params_list.append(
                    PhysicsParamsV3(
                        temperature=0.0003,
                        photo_inflow=0.20,
                        p_diss=0.03,
                        p_diff=0.5,
                        p_poly_move_scale=8.0,
                        hydro_barrier=0.15,
                        affinity_bias=0.6,
                        p_unzip=0.01,
                        p_lig_gen_mult=0.15,
                        p_copy_err=0.01,
                        light_width_frac=lw,
                        n_light_bands=n_bands,
                        enable_bio_tags=eb,
                        enable_k12=ek,
                        enable_stokes_mem=es,
                        stokes_alpha=2.0,
                    )
                )
                meta_list.append({
                    "niche": n_name,
                    "mode": m_name,
                    "eb": eb, "ek": ek, "es": es,
                    "seed_idx": s_idx,
                    "init_seed": s_val,
                })

    st0 = LatticeStateV3(matter=matter, bonds=bonds, energy=energy, meta=meta, e_field=e_field, step=0)
    mass0 = np.sum(st0.matter > 0, axis=(1, 2))
    sim = TCLG3GPUSimulator(st0, params_list, seed=20260301)

    tel_path = OUT_DIR / "block1_telemetry.jsonl"
    with tel_path.open("w", encoding="utf-8") as fh:
        n_intervals = 40
        step_inc = 10_000
        for it in range(1, n_intervals + 1):
            sim.run(step_inc)
            flux = sim.read_flux(reset=True)
            st_cur = sim.to_host_state()
            rows = _record_telemetry(fh, sim.step, meta_list, st_cur, flux, perm8)

            if sim.step in (200_000, 400_000):
                m_err, s_err = _check_mass_sym(st_cur.matter, st_cur.bonds, mass0)
                assert m_err == 0 and s_err == 0, f"Invariant error at {sim.step}: mass={m_err}, sym={s_err}"
                ckpt_name = f"block1_ckpt_{sim.step // 1000}k.npz"
                np.savez_compressed(
                    OUT_DIR / ckpt_name,
                    matter=st_cur.matter,
                    bonds=st_cur.bonds,
                    energy=st_cur.energy,
                    meta=st_cur.meta,
                    step=np.int64(sim.step),
                    meta_json=np.array(json.dumps(meta_list)),
                )
                alive = sum(1 for r in rows if r["mon"] >= 500 and r["bonds"] >= 200)
                print(
                    f"  [Block 1 step {sim.step:,}] elapsed={time.perf_counter()-t0:.1f}s, "
                    f"alive={alive}/64, mass_err={m_err}, sym_err={s_err}, saved {ckpt_name}"
                )

    st_final = sim.to_host_state()
    print(f"Block 1 done in {time.perf_counter()-t0:.1f}s.")
    return st_final, meta_list, params_list, mass0


def run_block2(
    st_b1: LatticeStateV3, meta_b1: list[dict], params_b1: list[PhysicsParamsV3],
) -> None:
    print("=== Block 2: Deep Trajectory 400k -> 1.0M (B=8, 128x128, +600,000 steps, 120 slices) ===")
    t0 = time.perf_counter()
    perm8 = DEFAULT_CHEM_V3["PERM8"]

    # Determine which Block 1 worlds are alive at 400k
    alive_map: dict[tuple[str, str, int], tuple[int, int]] = {}  # (niche, mode, seed_idx) -> (slot, mon)
    for slot, info in enumerate(meta_b1):
        mon = int(np.sum(st_b1.matter[slot] >= MON_MIN))
        nb = int(np.sum(POPCOUNT4[st_b1.bonds[slot]])) // 2
        if mon >= 500 and nb >= 200:
            alive_map[(info["niche"], info["mode"], info["seed_idx"])] = (slot, mon)

    target_syn = ["000", "111", "110", "101"]
    target_full = ["000", "111", "110", "001"]

    # Choose the shared seed_idx (0..3) with highest survival count across target modes
    best_sidx = 0
    best_cnt = -1
    for s_idx in range(4):
        cnt = sum(1 for m in target_syn if ("SYN_COLD", m, s_idx) in alive_map) + sum(
            1 for m in target_full if ("FULL_COLD", m, s_idx) in alive_map
        )
        if cnt > best_cnt:
            best_cnt = cnt
            best_sidx = s_idx
    print(f"  Selected shared seed_idx={best_sidx} ({best_cnt}/8 target modes alive)")

    chosen_slots: list[int] = []
    chosen_meta: list[dict] = []
    for niche_name, targets in (("SYN_COLD", target_syn), ("FULL_COLD", target_full)):
        used_in_niche = set()
        for tgt_m in targets:
            key = (niche_name, tgt_m, best_sidx)
            if key in alive_map:
                sl = alive_map[key][0]
                used_in_niche.add(sl)
                chosen_slots.append(sl)
                chosen_meta.append({**meta_b1[sl], "src_slot": sl, "requested_mode": tgt_m, "fallback": False})
            else:
                # Fallback: try same mode on another seed, else strongest alive in niche
                found = None
                for alt_s in range(4):
                    if (niche_name, tgt_m, alt_s) in alive_map:
                        sl = alive_map[(niche_name, tgt_m, alt_s)][0]
                        if sl not in used_in_niche:
                            found = sl
                            break
                if found is None:
                    cands = [
                        (mon, sl) for (nn, _, _), (sl, mon) in alive_map.items()
                        if nn == niche_name and sl not in used_in_niche
                    ]
                    cands.sort(reverse=True)
                    found = cands[0][1] if cands else (0 if niche_name == "SYN_COLD" else 32)
                used_in_niche.add(found)
                chosen_slots.append(found)
                chosen_meta.append({**meta_b1[found], "src_slot": found, "requested_mode": tgt_m, "fallback": True})

    for i, cm in enumerate(chosen_meta):
        print(f"    Slot {i}: {cm['niche']} mode={cm['mode']} (req={cm['requested_mode']}, seed_idx={cm['seed_idx']}, fallback={cm['fallback']})")

    idx = np.array(chosen_slots, dtype=np.int64)
    st2 = LatticeStateV3(
        matter=st_b1.matter[idx].copy(),
        bonds=st_b1.bonds[idx].copy(),
        energy=st_b1.energy[idx].copy(),
        meta=st_b1.meta[idx].copy(),
        e_field=st_b1.e_field[idx].copy(),
        step=st_b1.step,
    )
    params2 = [params_b1[int(s)] for s in chosen_slots]
    mass0 = np.sum(st2.matter > 0, axis=(1, 2))
    sim2 = TCLG3GPUSimulator(st2, params2, seed=20260302)

    n_slices = 120
    step_inc = 5_000
    slices_matter = np.empty((n_slices, 8, 128, 128), dtype=np.uint8)
    slices_bonds = np.empty((n_slices, 8, 128, 128), dtype=np.uint8)
    slice_steps = np.empty(n_slices, dtype=np.int64)

    tel_path = OUT_DIR / "block2_telemetry.jsonl"
    with tel_path.open("w", encoding="utf-8") as fh:
        for i in range(n_slices):
            sim2.run(step_inc)
            flux = sim2.read_flux(reset=True)
            st_cur = sim2.to_host_state()
            slices_matter[i] = st_cur.matter
            slices_bonds[i] = st_cur.bonds
            slice_steps[i] = sim2.step
            _record_telemetry(fh, sim2.step, chosen_meta, st_cur, flux, perm8)
            if (i + 1) % 30 == 0:
                m_err, s_err = _check_mass_sym(st_cur.matter, st_cur.bonds, mass0)
                assert m_err == 0 and s_err == 0
                print(f"  [Block 2 step {sim2.step:,}] elapsed={time.perf_counter()-t0:.1f}s, mass_err={m_err}, sym_err={s_err}")

    np.savez_compressed(
        OUT_DIR / "block2_slices.npz",
        matter=slices_matter,
        bonds=slices_bonds,
        steps=slice_steps,
        meta_json=np.array(json.dumps(chosen_meta)),
    )
    st_end = sim2.to_host_state()
    np.savez_compressed(
        OUT_DIR / "block2_final_1M.npz",
        matter=st_end.matter,
        bonds=st_end.bonds,
        energy=st_end.energy,
        meta=st_end.meta,
        step=np.int64(st_end.step),
        meta_json=np.array(json.dumps(chosen_meta)),
    )
    print(f"Block 2 done in {time.perf_counter()-t0:.1f}s.")


def main() -> None:
    assert HAS_CUDA, "CUDA GPU required for Phase 1"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()
    st_b1, meta_b1, params_b1, _ = run_block1()
    run_block2(st_b1, meta_b1, params_b1)
    print(f"=== Phase 1 COMPLETE in {time.perf_counter()-t_all:.1f}s ===")


if __name__ == "__main__":
    main()
