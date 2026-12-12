"""Phase 3: 1,000,000-step Deep Run (B=16, 128x128) + Automatic Transplantation Test on Colab T4.

Zero changes to TCLG v1.0 physics.
Batch layout (B=16):
  Slots 0..3:  Continue Phase 2 worlds [26, 35, 51, 62] (250k -> 1.25M) with native params
  Slots 4..7:  Life-support shutoff of Phase 2 worlds [35, 51, 62, 50] with p_abiotic=0.0
  Slots 8..11: 4 fresh random seeds (0 bonds) with W#26 params (T=0.005, inf=0.45, aff=0.6, p_abiotic=0.0)
  Slots 12..15: 4 fresh random seeds (0 bonds) with W#23 params (T=0.0025, inf=0.85, aff=0.6, p_abiotic=0.0)

Saves:
  - /content/phase3_out/phase3_telemetry.jsonl (every 5,000 steps for all 16 worlds)
  - /content/phase3_out/phase3_slices_0_7.npz  (200 snapshots of matter & bonds for slots 0..7)
  - /content/phase3_out/phase3_final.npz       (final 16-world state at +1,000,000 steps)
  - /content/phase3_out/phase3_transplants.json (32-world 50k-step sterile transplantation test)
"""

from __future__ import annotations

from collections import deque
from dataclasses import replace
import json
import math
from pathlib import Path
import time
import numba
import numpy as np

from src.tclg_cpu import (
    ANCHOR,
    BOND_E,
    BOND_N,
    BOND_S,
    BOND_W,
    MEMB,
    RAW_NUTRIENT,
    SYNTH,
    LatticeState,
    PhysicsParams,
    init_lattice,
    make_hydrothermal_field,
)
from src.tclg_gpu import (
    HAS_CUDA,
    GPULatticeRunner,
    load_checkpoint,
    save_checkpoint,
)

TOTAL_STEPS = 1_000_000
TELEM_INTERVAL = 5_000
CKPT_INTERVAL = 250_000
NUM_SLICES = TOTAL_STEPS // TELEM_INTERVAL  # 200
GRID_H = 128
GRID_W = 128
STEP_SEED = 31415926


@numba.njit
def _fast_metrics(matter, bonds):
    B, H, W = matter.shape
    mon_cnt = np.zeros(B, dtype=np.int64)
    bnd_cnt = np.zeros(B, dtype=np.int64)
    bmon_cnt = np.zeros(B, dtype=np.int64)
    syn_cnt = np.zeros(B, dtype=np.int64)
    bsyn_cnt = np.zeros(B, dtype=np.int64)
    n_cl2 = np.zeros(B, dtype=np.int64)
    n_cl4 = np.zeros(B, dtype=np.int64)
    max_cl = np.zeros(B, dtype=np.int64)
    b_ent = np.zeros(B, dtype=np.float64)

    visited = np.zeros((H, W), dtype=np.uint8)
    qy = np.empty(H * W, dtype=np.int32)
    qx = np.empty(H * W, dtype=np.int32)
    hist = np.zeros(16, dtype=np.int64)

    for b in range(B):
        visited[:, :] = 0
        hist[:] = 0
        mc = 0
        bb = 0
        bmc = 0
        sc = 0
        bsc = 0
        for y in range(H):
            for x in range(W):
                mv = matter[b, y, x]
                bv = bonds[b, y, x]
                if mv >= 2:
                    mc += 1
                    if mv == 7:
                        sc += 1
                    if bv != 0:
                        bmc += 1
                        hist[mv] += 1
                        if mv == 7:
                            bsc += 1
                if bv != 0:
                    if bv & 1: bb += 1
                    if bv & 2: bb += 1
                    if bv & 4: bb += 1
                    if bv & 8: bb += 1
        mon_cnt[b] = mc
        bnd_cnt[b] = bb // 2
        bmon_cnt[b] = bmc
        syn_cnt[b] = sc
        bsyn_cnt[b] = bsc

        if bmc > 0:
            ent = 0.0
            inv = 1.0 / bmc
            for t_id in range(2, 16):
                c = hist[t_id]
                if c > 0:
                    p = c * inv
                    ent -= p * math.log2(p)
            b_ent[b] = ent

        c2 = 0
        c4 = 0
        msz = 0
        for y in range(H):
            for x in range(W):
                if visited[y, x] == 0 and bonds[b, y, x] != 0:
                    head = 0
                    tail = 0
                    qy[tail] = y
                    qx[tail] = x
                    tail += 1
                    visited[y, x] = 1
                    while head < tail:
                        cy = qy[head]
                        cx = qx[head]
                        head += 1
                        bv = bonds[b, cy, cx]
                        if bv & 1:
                            ny = (cy - 1) % H
                            if visited[ny, cx] == 0:
                                visited[ny, cx] = 1
                                qy[tail] = ny; qx[tail] = cx; tail += 1
                        if bv & 2:
                            nx = (cx + 1) % W
                            if visited[cy, nx] == 0:
                                visited[cy, nx] = 1
                                qy[tail] = cy; qx[tail] = nx; tail += 1
                        if bv & 4:
                            ny = (cy + 1) % H
                            if visited[ny, cx] == 0:
                                visited[ny, cx] = 1
                                qy[tail] = ny; qx[tail] = cx; tail += 1
                        if bv & 8:
                            nx = (cx - 1) % W
                            if visited[cy, nx] == 0:
                                visited[cy, nx] = 1
                                qy[tail] = cy; qx[tail] = nx; tail += 1
                    if tail >= 2: c2 += 1
                    if tail >= 4: c4 += 1
                    if tail > msz: msz = tail
        n_cl2[b] = c2
        n_cl4[b] = c4
        max_cl[b] = msz

    return mon_cnt, bnd_cnt, bmon_cnt, syn_cnt, bsyn_cnt, n_cl2, n_cl4, max_cl, b_ent


def extract_clusters(matter_2d: np.ndarray, bonds_2d: np.ndarray, min_sz: int = 4, max_sz: int = 40) -> list[dict]:
    """Extract connected components of size [min_sz, max_sz] with unwrapped local coordinates."""
    h, w = matter_2d.shape
    visited = np.zeros((h, w), dtype=bool)
    dirs = ((-1, 0, BOND_N), (0, 1, BOND_E), (1, 0, BOND_S), (0, -1, BOND_W))
    clusters = []
    for y in range(h):
        for x in range(w):
            if visited[y, x] or bonds_2d[y, x] == 0:
                continue
            q = deque([(y, x, 0, 0)])
            visited[y, x] = True
            cells = []
            while q:
                cy, cx, ry, rx = q.popleft()
                cells.append((ry, rx, int(matter_2d[cy, cx]), int(bonds_2d[cy, cx])))
                bv = int(bonds_2d[cy, cx])
                for dy, dx, bit in dirs:
                    if bv & bit:
                        ny, nx = (cy + dy) % h, (cx + dx) % w
                        if not visited[ny, nx]:
                            visited[ny, nx] = True
                            q.append((ny, nx, ry + dy, rx + dx))
            sz = len(cells)
            if min_sz <= sz <= max_sz:
                # Check that bounding box fits cleanly (< 48x48)
                rys = [c[0] for c in cells]
                rxs = [c[1] for c in cells]
                if (max(rys) - min(rys) < 48) and (max(rxs) - min(rxs) < 48):
                    n_syn = sum(1 for c in cells if c[2] == SYNTH)
                    n_memb = sum(1 for c in cells if c[2] == MEMB)
                    n_anch = sum(1 for c in cells if c[2] == ANCHOR)
                    clusters.append({
                        "size": sz,
                        "n_synth": n_syn,
                        "memb_frac": n_memb / sz,
                        "anch_frac": n_anch / sz,
                        "cells": cells,
                    })
    clusters.sort(key=lambda c: (c["n_synth"], c["size"]), reverse=True)
    return clusters


def run_transplantation_suite(
    final_state: LatticeState,
    slot_params: list[PhysicsParams],
    slot_labels: list[str],
    out_dir: Path,
) -> None:
    """Automatic 32-world sterile Transplantation Test at p_abiotic=0.0 for 50,000 steps."""
    print("\n=== Starting Automatic Transplantation Test (p_abiotic=0.0, 50,000 steps) ===")
    donor_pool_synth = []
    donor_pool_ctrl = []

    for slot in range(8):
        cl = extract_clusters(final_state.matter[slot], final_state.bonds[slot], min_sz=4, max_sz=40)
        with_s = [c for c in cl if c["n_synth"] >= 1]
        no_s = [c for c in cl if c["n_synth"] == 0]
        no_s.sort(key=lambda c: c["size"], reverse=True)
        for c in with_s[:3]:
            donor_pool_synth.append((slot, slot_labels[slot], slot_params[slot], c))
        for c in no_s[:2]:
            donor_pool_ctrl.append((slot, slot_labels[slot], slot_params[slot], c))

    print(f"  Candidate donors found across slots 0..7: with_SYNTH={len(donor_pool_synth)}, no_SYNTH={len(donor_pool_ctrl)}")

    # Build up to 32 transplant jobs:
    # - Up to 14 WITH_SYNTH donors (prioritizing n_synth >= 2, then W#26/slot 0, then largest)
    # - Up to 10 NO_SYNTH_CONTROL donors
    # - 8 Heritability jobs (4 replicates of Donor A [high MEMB] + 4 replicates of Donor B [low MEMB/high ANCH]
    #   placed in the EXACT SAME sterile environment!)
    donor_pool_synth.sort(key=lambda x: (x[3]["n_synth"], x[0] == 0, x[3]["size"]), reverse=True)
    donor_pool_ctrl.sort(key=lambda x: (x[0] == 0, x[3]["size"]), reverse=True)

    jobs: list[dict] = []
    for slot, lbl, p, c in donor_pool_synth[:14]:
        jobs.append({
            "group": "WITH_SYNTH_2+" if c["n_synth"] >= 2 else "WITH_SYNTH_1",
            "donor_slot": slot,
            "donor_label": lbl,
            "params": replace(p, p_abiotic=0.0),
            "cluster": c,
        })
    for slot, lbl, p, c in donor_pool_ctrl[:10]:
        jobs.append({
            "group": "NO_SYNTH_CONTROL",
            "donor_slot": slot,
            "donor_label": lbl,
            "params": replace(p, p_abiotic=0.0),
            "cluster": c,
        })

    # Select 2 distinct-composition donors for Heritability test (placed in identical env: T=0.0025, inf=0.85, aff=0.6, p_abiotic=0.0)
    herit_pool = donor_pool_synth if len(donor_pool_synth) >= 2 else (donor_pool_synth + donor_pool_ctrl)
    if len(herit_pool) >= 2:
        by_memb = sorted(herit_pool, key=lambda x: x[3]["memb_frac"], reverse=True)
        donor_a = by_memb[0]
        donor_b = by_memb[-1]
        shared_env = PhysicsParams(
            temperature=0.0025, energy_inflow=0.85, affinity_bias=0.6, p_abiotic=0.0,
            e_synth=4, e_bond=3, e_cleave=1, e_cleave_ret=2,
        )
        for rep in range(4):
            jobs.append({
                "group": "HERITABILITY_A_HIGH_MEMB",
                "donor_slot": donor_a[0],
                "donor_label": f"{donor_a[1]}_rep{rep}",
                "params": shared_env,
                "cluster": donor_a[3],
            })
        for rep in range(4):
            jobs.append({
                "group": "HERITABILITY_B_LOW_MEMB",
                "donor_slot": donor_b[0],
                "donor_label": f"{donor_b[1]}_rep{rep}",
                "params": shared_env,
                "cluster": donor_b[3],
            })

    if not jobs:
        print("  WARNING: No clusters of size 4..40 found for transplantation!")
        return

    n_jobs = len(jobs)
    rng = np.random.default_rng(777001)
    matter = np.zeros((n_jobs, GRID_H, GRID_W), dtype=np.uint8)
    bonds = np.zeros((n_jobs, GRID_H, GRID_W), dtype=np.uint8)
    energy = np.zeros((n_jobs, GRID_H, GRID_W), dtype=np.uint8)
    meta = np.zeros((n_jobs, GRID_H, GRID_W), dtype=np.uint8)
    e_field = make_hydrothermal_field(GRID_H, GRID_W)

    # Fill each world with 43% RAW_NUTRIENT, 57% VACUUM, 0 foreign monomers
    matter[rng.random((n_jobs, GRID_H, GRID_W)) < 0.43] = RAW_NUTRIENT

    # Implant each donor cluster centered at hydrothermal peak (y=0, x=0) wrapped toroidally
    for j_idx, job in enumerate(jobs):
        cells = job["cluster"]["cells"]
        cy0 = int(round(np.mean([c[0] for c in cells])))
        cx0 = int(round(np.mean([c[1] for c in cells])))
        for ry, rx, mv, bv in cells:
            ty = (ry - cy0) % GRID_H
            tx = (rx - cx0) % GRID_W
            matter[j_idx, ty, tx] = mv
            bonds[j_idx, ty, tx] = bv
            energy[j_idx, ty, tx] = 6  # modest initial metabolic charge (still decays if non-viable)

    t_state = LatticeState(matter=matter, bonds=bonds, energy=energy, meta=meta, e_field=e_field, step=0)
    t_params = [j["params"] for j in jobs]
    runner = GPULatticeRunner(t_state, t_params)

    sample_steps = [0, 5_000, 10_000, 20_000, 30_000, 40_000, 50_000]
    history = []

    def snapshot_transplants(st: LatticeState, flux_arr: np.ndarray) -> dict:
        mc, bc, bmc, sc, bsc, cl2, cl4, mcl, ent = _fast_metrics(st.matter, st.bonds)
        per_job = []
        for j_idx in range(n_jobs):
            m_hist = [int(np.sum(st.matter[j_idx] == t_id)) for t_id in range(2, 16)]
            per_job.append({
                "job_id": j_idx,
                "monomers": int(mc[j_idx]),
                "bonds": int(bc[j_idx]),
                "synth": int(sc[j_idx]),
                "bonded_synth": int(bsc[j_idx]),
                "n_cl_ge_2": int(cl2[j_idx]),
                "n_cl_ge_4": int(cl4[j_idx]),
                "max_cl": int(mcl[j_idx]),
                "entropy": round(float(ent[j_idx]), 4),
                "flux_synth": int(flux_arr[j_idx, 0]),
                "flux_bond": int(flux_arr[j_idx, 1]),
                "flux_cleave": int(flux_arr[j_idx, 2]),
                "synth_born_exact": int(flux_arr[j_idx, 3]),
                "synth_born_err": int(flux_arr[j_idx, 4]),
                "type_counts": m_hist,
            })
        return {"step": int(st.step), "jobs": per_job}

    history.append(snapshot_transplants(t_state, np.zeros((n_jobs, 5), dtype=np.int64)))
    prev_t = 0
    for target_t in sample_steps[1:]:
        runner.run_steps(target_t - prev_t, seed=888001)
        fl = runner.read_and_reset_flux()
        st = runner.to_host_state()
        history.append(snapshot_transplants(st, fl))
        prev_t = target_t

    meta_jobs = []
    for j_idx, job in enumerate(jobs):
        c = job["cluster"]
        p = job["params"]
        meta_jobs.append({
            "job_id": j_idx,
            "group": job["group"],
            "donor_slot": job["donor_slot"],
            "donor_label": job["donor_label"],
            "init_size": c["size"],
            "init_synth": c["n_synth"],
            "init_memb_frac": round(c["memb_frac"], 4),
            "init_anch_frac": round(c["anch_frac"], 4),
            "temperature": p.temperature,
            "energy_inflow": p.energy_inflow,
            "affinity_bias": p.affinity_bias,
            "p_abiotic": p.p_abiotic,
        })

    out_json = out_dir / "phase3_transplants.json"
    out_json.write_text(json.dumps({"jobs_meta": meta_jobs, "history": history}), encoding="utf-8")
    save_checkpoint(out_dir / "phase3_transplants_final.npz", runner.to_host_state(), t_params, seed=888001)
    print(f"  Transplantation complete ({n_jobs} jobs x 50,000 steps) -> {out_json}")


def main() -> None:
    if not HAS_CUDA:
        raise RuntimeError("CUDA GPU required for Phase 3")

    out_dir = Path("/content/phase3_out")
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "phase3_telemetry.jsonl"
    if jsonl_path.exists():
        jsonl_path.unlink()

    # Load Phase 2 final snapshot
    p2_state, p2_params, _ = load_checkpoint("/content/phase2_final.npz")
    print(f"Loaded Phase 2 final snapshot: shape={p2_state.matter.shape}, step={p2_state.step}")

    # Assemble 16-world Phase 3 batch
    matter = np.zeros((16, GRID_H, GRID_W), dtype=np.uint8)
    bonds = np.zeros((16, GRID_H, GRID_W), dtype=np.uint8)
    energy = np.zeros((16, GRID_H, GRID_W), dtype=np.uint8)
    meta = np.zeros((16, GRID_H, GRID_W), dtype=np.uint8)
    plist: list[PhysicsParams] = []
    labels: list[str] = []

    # Slots 0..3: continue W#26, W#35, W#51, W#62 with native params
    for i, wid in enumerate([26, 35, 51, 62]):
        matter[i] = p2_state.matter[wid]
        bonds[i] = p2_state.bonds[wid]
        energy[i] = p2_state.energy[wid]
        meta[i] = p2_state.meta[wid]
        plist.append(p2_params[wid])
        labels.append(f"CONT_W{wid}")

    # Slots 4..7: life-support shutoff (p_abiotic=0.0) for W#35, W#51, W#62, W#50
    for i, wid in enumerate([35, 51, 62, 50], start=4):
        matter[i] = p2_state.matter[wid]
        bonds[i] = p2_state.bonds[wid]
        energy[i] = p2_state.energy[wid]
        meta[i] = p2_state.meta[wid]
        plist.append(replace(p2_params[wid], p_abiotic=0.0))
        labels.append(f"SHUTOFF_W{wid}")

    # Slots 8..11: 4 fresh random seeds in W#26 params (T=0.005, inf=0.45, aff=0.6, p_abiotic=0.0)
    p_w26 = PhysicsParams(temperature=0.005, energy_inflow=0.45, affinity_bias=0.6, p_abiotic=0.0)
    for k in range(4):
        i = 8 + k
        s = init_lattice(1, GRID_H, GRID_W, seed=3001 + k, nutrient_density=0.43, monomer_density=0.12)
        matter[i] = s.matter[0]
        plist.append(p_w26)
        labels.append(f"FRESH_W26_s{k}")

    # Slots 12..15: 4 fresh random seeds in W#23 params (T=0.0025, inf=0.85, aff=0.6, p_abiotic=0.0)
    p_w23 = PhysicsParams(temperature=0.0025, energy_inflow=0.85, affinity_bias=0.6, p_abiotic=0.0)
    for k in range(4):
        i = 12 + k
        s = init_lattice(1, GRID_H, GRID_W, seed=3005 + k, nutrient_density=0.43, monomer_density=0.12)
        matter[i] = s.matter[0]
        plist.append(p_w23)
        labels.append(f"FRESH_W23_s{k}")

    state = LatticeState(
        matter=matter,
        bonds=bonds,
        energy=energy,
        meta=meta,
        e_field=p2_state.e_field.copy(),
        step=0,
    )
    initial_mass = np.sum(state.matter > 0, axis=(1, 2), dtype=np.int64)
    runner = GPULatticeRunner(state, plist)

    # Pre-allocate 200 slices for slots 0..7
    slices_matter = np.empty((NUM_SLICES, 8, GRID_H, GRID_W), dtype=np.uint8)
    slices_bonds = np.empty((NUM_SLICES, 8, GRID_H, GRID_W), dtype=np.uint8)

    # Warmup Numba CPU analyzer
    _fast_metrics(state.matter[:1], state.bonds[:1])

    t0_all = time.perf_counter()
    t_gpu = 0.0
    print(f"Starting Phase 3 Deep Run: B=16, {GRID_H}x{GRID_W}, {TOTAL_STEPS:,} steps...")

    for s_idx in range(NUM_SLICES):
        t0 = time.perf_counter()
        runner.run_steps(TELEM_INTERVAL, seed=STEP_SEED)
        flux = runner.read_and_reset_flux()
        t_gpu += time.perf_counter() - t0

        hst = runner.to_host_state()
        slices_matter[s_idx] = hst.matter[:8]
        slices_bonds[s_idx] = hst.bonds[:8]

        mc, bc, bmc, sc, bsc, cl2, cl4, mcl, ent = _fast_metrics(hst.matter, hst.bonds)
        mean_e = np.mean(hst.energy, axis=(1, 2), dtype=np.float64)

        lines = []
        for b in range(16):
            p = plist[b]
            rec = {
                "step": int(hst.step),
                "slot": b,
                "label": labels[b],
                "temperature": p.temperature,
                "energy_inflow": p.energy_inflow,
                "affinity_bias": p.affinity_bias,
                "p_abiotic": p.p_abiotic,
                "monomer_count": int(mc[b]),
                "bond_count": int(bc[b]),
                "bonded_monomer_fraction": round(int(bmc[b]) / max(1, int(mc[b])), 5),
                "synth_count": int(sc[b]),
                "bonded_synth_count": int(bsc[b]),
                "n_clusters_ge_2": int(cl2[b]),
                "n_clusters_ge_4": int(cl4[b]),
                "max_cluster_size": int(mcl[b]),
                "bonded_type_entropy": round(float(ent[b]), 4),
                "flux_synth": int(flux[b, 0]),
                "flux_bond": int(flux[b, 1]),
                "flux_cleave": int(flux[b, 2]),
                "synth_born_exact": int(flux[b, 3]),
                "synth_born_err": int(flux[b, 4]),
                "mean_energy": round(float(mean_e[b]), 4),
            }
            lines.append(json.dumps(rec))

        with jsonl_path.open("a", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

        if hst.step % CKPT_INTERVAL == 0:
            cur_mass = np.sum(hst.matter > 0, axis=(1, 2), dtype=np.int64)
            np.testing.assert_array_equal(cur_mass, initial_mass)
            save_checkpoint(out_dir / f"ckpt_{hst.step:07d}.npz", hst, plist, seed=STEP_SEED)
            el = time.perf_counter() - t0_all
            print(
                f"  step={hst.step:7d}/{TOTAL_STEPS} | elapsed={el:5.1f}s (gpu={t_gpu:5.1f}s) | "
                f"CONT_W26 bnd={bc[0]:4d} syn={sc[0]:2d} | SHUTOFF bnd={bc[4:8].tolist()} | "
                f"FRESH bnd={bc[8:16].tolist()}"
            )

    final_state = runner.to_host_state()
    save_checkpoint(out_dir / "phase3_final.npz", final_state, plist, seed=STEP_SEED)
    slices_path = out_dir / "phase3_slices_0_7.npz"
    np.savez_compressed(slices_path, matter=slices_matter, bonds=slices_bonds)
    print(
        f"\nDEEP RUN COMPLETE: {TOTAL_STEPS:,} steps in {time.perf_counter() - t0_all:.1f}s "
        f"(GPU {t_gpu:.1f}s, {TOTAL_STEPS / t_gpu:.1f} steps/sec)"
    )
    print(f"Slices saved: {slices_path} ({slices_path.stat().st_size / 1e6:.2f} MB)")

    # Run Automatic Transplantation Test right here on T4
    run_transplantation_suite(final_state, plist, labels, out_dir)


if __name__ == "__main__":
    main()
