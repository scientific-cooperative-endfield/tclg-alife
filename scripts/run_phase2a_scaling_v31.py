"""Phase 2A GPU Experiment for Frozen TCLG v3.1 (03a4294):
Finite-Size Scaling (64x64 vs 128x128 vs 256x256, 1,000,000 steps) in SYN_COLD & FULL_COLD.

Geometry preserves ~42-cell diffusion corridor across scales in SYN_COLD:
  - L=64  (B=12): 8 SYN_COLD (n_bands=1) + 4 FULL_COLD
  - L=128 (B=12): 8 SYN_COLD (n_bands=2) + 4 FULL_COLD
  - L=256 (B=6) : 4 SYN_COLD (n_bands=4) + 2 FULL_COLD

Saves 50 slices (matter, bonds) every 20,000 steps + JSONL telemetry + full 1.0M checkpoints.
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
    MON_MIN,
    SUB_MAX,
    LatticeStateV3,
    PhysicsParamsV3,
    init_lattice_v3,
    make_photic_bands_v3,
)
from src.tclg3_gpu import FLUX_NAMES_V3, HAS_CUDA, TCLG3GPUSimulator

OUT_DIR = Path("/content/runs/phase2_v31/scaling")


@numba.njit
def _fast_metrics_scaling(matter: np.ndarray, bonds: np.ndarray, perm8: np.ndarray) -> tuple:
    h, w = matter.shape
    mon = 0; hydro = 0; bond_deg_sum = 0
    bio_tags = np.zeros(8, dtype=np.int64)
    k12_hist = np.zeros(4096, dtype=np.int64)

    for y in range(h):
        for x in range(w):
            m = matter[y, x]
            b = bonds[y, x]
            if 2 <= m <= SUB_MAX:
                bio_tags[(m - 2) & 7] += 1
            elif m >= MON_MIN:
                mon += 1
                rc = m - MON_MIN
                if rc & 1:
                    hydro += 1
                if b != 0:
                    pc = (b & 1) + ((b >> 1) & 1) + ((b >> 2) & 1) + ((b >> 3) & 1)
                    bond_deg_sum += pc
                    if b & 1: d_cp = 0; ny = (y - 1) % h; nx = x
                    elif b & 2: d_cp = 1; ny = y; nx = (x + 1) % w
                    elif b & 4: d_cp = 2; ny = (y + 1) % h; nx = x
                    else: d_cp = 3; ny = y; nx = (x - 1) % w
                    mn = matter[ny, nx]; bn = bonds[ny, nx]
                    rn = (mn - MON_MIN) if mn >= MON_MIN else 0
                    other = b & (~(1 << d_cp)) & 0x0F
                    pco = (other & 1) + ((other >> 1) & 1) + ((other >> 2) & 1) + ((other >> 3) & 1)
                    if pco == 0: geo = 0
                    elif pco >= 2: geo = 3
                    else:
                        opp = 1 << ((d_cp + 2) & 3)
                        geo = 1 if other == opp else 2
                    k_core = perm8[(rc << 5) | (rn << 2) | geo]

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
    cl2 = 0; cl4 = 0; cl8 = 0; cl12 = 0; cl16 = 0; cl_sz_sum = 0; max_cl = 0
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
                    if tail >= 16: cl16 += 1
                    if tail > max_cl: max_cl = tail

    tot_k = 0
    for i in range(4096): tot_k += k12_hist[i]
    h12 = 0.0
    if tot_k > 0:
        inv_t = 1.0 / tot_k
        for i in range(4096):
            c = k12_hist[i]
            if c > 0: p = c * inv_t; h12 -= p * np.log(p)
    eff_k12 = np.exp(h12) if tot_k > 0 else 0.0
    mean_cl = (cl_sz_sum / cl2) if cl2 > 0 else 0.0
    hydro_f = (hydro / mon) if mon > 0 else 0.0
    return mon, bond_deg_sum // 2, cl4, cl8, cl12, cl16, max_cl, mean_cl, hydro_f, eff_k12, bio_tags


def _check_mass_sym(matter: np.ndarray, bonds: np.ndarray, mass0: np.ndarray) -> tuple[int, int]:
    mass_err = int(np.sum(np.abs(np.sum(matter > 0, axis=(1, 2)) - mass0)))
    b_n = (bonds & BOND_N) != 0
    b_s_up = (np.roll(bonds, 1, axis=1) & BOND_S) != 0
    b_e = (bonds & BOND_E) != 0
    b_w_rt = (np.roll(bonds, -1, axis=2) & BOND_W) != 0
    sym_err = int(np.sum(b_n != b_s_up) + np.sum(b_e != b_w_rt))
    return mass_err, sym_err


def run_scale(L: int, n_syn: int, n_full: int, syn_bands: int, base_seed: int) -> None:
    b_size = n_syn + n_full
    print(f"=== Scaling L={L}x{L} (B={b_size}: {n_syn} SYN_COLD [bands={syn_bands}] + {n_full} FULL_COLD, 1.0M steps) ===")
    t0 = time.perf_counter()
    perm8 = DEFAULT_CHEM_V3["PERM8"]

    ef_syn = make_photic_bands_v3(L, L, light_width_frac=0.35, n_light_bands=syn_bands)
    ef_full = make_photic_bands_v3(L, L, light_width_frac=1.00, n_light_bands=1)

    matter = np.zeros((b_size, L, L), dtype=np.uint8)
    bonds = np.zeros((b_size, L, L), dtype=np.uint8)
    energy = np.zeros((b_size, L, L), dtype=np.uint8)
    meta = np.zeros((b_size, L, L), dtype=np.uint8)
    e_field = np.zeros((b_size, L, L), dtype=np.float32)

    params_list: list[PhysicsParamsV3] = []
    meta_list: list[dict] = []

    for i in range(b_size):
        is_syn = i < n_syn
        niche = "SYN_COLD" if is_syn else "FULL_COLD"
        lw = 0.35 if is_syn else 1.00
        nb = syn_bands if is_syn else 1
        s_idx = i if is_syn else (i - n_syn)
        st_i = init_lattice_v3(1, L, L, seed=base_seed + i * 97, substrate_density=0.35, monomer_density=0.20, init_sub_level=0)
        matter[i] = st_i.matter[0]
        e_field[i] = ef_syn if is_syn else ef_full
        params_list.append(
            PhysicsParamsV3(
                temperature=0.0003, photo_inflow=0.20, p_diss=0.03, p_diff=0.5,
                p_poly_move_scale=8.0, hydro_barrier=0.15, affinity_bias=0.6,
                p_unzip=0.01, p_lig_gen_mult=0.15, p_copy_err=0.01,
                light_width_frac=lw, n_light_bands=nb,
                enable_bio_tags=1, enable_k12=1, enable_stokes_mem=1, stokes_alpha=2.0,
                p_photolyse_eff=0.0015, p_bio_gen=0.15,
            )
        )
        meta_list.append({"L": L, "slot": i, "niche": niche, "seed_idx": s_idx, "n_bands": nb})

    st0 = LatticeStateV3(matter=matter, bonds=bonds, energy=energy, meta=meta, e_field=e_field, step=0)
    mass0 = np.sum(st0.matter > 0, axis=(1, 2))
    sim = TCLG3GPUSimulator(st0, params_list, seed=base_seed)

    n_slices = 50
    step_inc = 20_000
    slices_m = np.empty((n_slices, b_size, L, L), dtype=np.uint8)
    slices_b = np.empty((n_slices, b_size, L, L), dtype=np.uint8)
    slice_steps = np.empty(n_slices, dtype=np.int64)

    tel_path = OUT_DIR / f"scaling_L{L}_telemetry.jsonl"
    with tel_path.open("w", encoding="utf-8") as fh:
        for si in range(n_slices):
            sim.run(step_inc)
            flux = sim.read_flux(reset=True)
            st_cur = sim.to_host_state()
            slices_m[si] = st_cur.matter
            slices_b[si] = st_cur.bonds
            slice_steps[si] = sim.step

            for b in range(b_size):
                mon, nb, cl4, cl8, cl12, cl16, max_cl, mcl, hf, ek12, btags = _fast_metrics_scaling(
                    st_cur.matter[b], st_cur.bonds[b], perm8,
                )
                f_dict = {name: int(flux[b, k]) for k, name in enumerate(FLUX_NAMES_V3)}
                tot_s = int(np.sum(btags)); bio_s = int(np.sum(btags[1:]))
                bio_f = bio_s / max(1, tot_s)
                row = {
                    "step": int(sim.step), **meta_list[b],
                    "mon": int(mon), "bonds": int(nb), "cl4": int(cl4), "cl8": int(cl8),
                    "cl12": int(cl12), "cl16": int(cl16), "max_cl": int(max_cl),
                    "mean_cl_size": round(float(mcl), 4), "hydro_frac": round(float(hf), 4),
                    "eff_K12": round(float(ek12), 3), "bio_sub_frac": round(float(bio_f), 4),
                    "bio_tag_counts": [int(x) for x in btags],
                    **f_dict,
                }
                fh.write(json.dumps(row) + "\n")
            fh.flush()

            if sim.step in (500_000, 1_000_000):
                m_err, s_err = _check_mass_sym(st_cur.matter, st_cur.bonds, mass0)
                assert m_err == 0 and s_err == 0, f"Invariant error L={L} step={sim.step}: {m_err}, {s_err}"
                alv = sum(1 for b in range(b_size) if int(np.sum(st_cur.matter[b] >= MON_MIN)) >= 100)
                print(f"  [L={L} step {sim.step:,}] elapsed={time.perf_counter()-t0:.1f}s, alive={alv}/{b_size}, mass_err=0, sym_err=0")

    np.savez_compressed(
        OUT_DIR / f"scaling_L{L}_slices.npz",
        matter=slices_m, bonds=slices_b, steps=slice_steps, meta_json=np.array(json.dumps(meta_list)),
    )
    if L in (128, 256):
        st_end = sim.to_host_state()
        np.savez_compressed(
            OUT_DIR / f"scaling_L{L}_final_1M.npz",
            matter=st_end.matter, bonds=st_end.bonds, energy=st_end.energy, meta=st_end.meta,
            e_field=st_end.e_field, step=np.int64(st_end.step), meta_json=np.array(json.dumps(meta_list)),
        )
    print(f"Scale L={L} done in {time.perf_counter()-t0:.1f}s.")


def main() -> None:
    assert HAS_CUDA, "CUDA GPU required"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()
    run_scale(L=64,  n_syn=8, n_full=4, syn_bands=1, base_seed=2026064)
    run_scale(L=128, n_syn=8, n_full=4, syn_bands=2, base_seed=2026128)
    run_scale(L=256, n_syn=4, n_full=2, syn_bands=4, base_seed=2026256)
    print(f"=== Phase 2A Scaling COMPLETE in {time.perf_counter()-t_all:.1f}s ===")


if __name__ == "__main__":
    main()
