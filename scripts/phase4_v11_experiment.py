"""Phase 4 (TCLG v1.1): Full GPU Experiment Suite on Colab T4 — STRICTLY at p_abiotic = 0.0.

Executes in one continuous T4 session:
  0. Bit-for-bit CPU <-> GPU equivalence verification on v1.1 (B=4, 32x32, 200 steps).
  1. Pure p_abiotic=0.0 Sweep: B=64, 128x128, 250,000 steps
     4 temps x 4 inflows x 2 affinities x 2 seeds = 64 worlds.
  2. Top-4 Deep Run: B=8 (4 continuations + 4 fresh seeds), 1,000,000 steps at p_abiotic=0.0,
     recording 200 slices for Bedau-Packard vs Neutral Shadow.
  3. Automatic Sterile Transplantation Test (up to 32 parallel worlds, 50,000 steps, p_abiotic=0.0)
     including NO_SYNTH negative controls and paired Heritability test.
"""

from __future__ import annotations

from collections import deque
import json
import math
from pathlib import Path
import time
import zlib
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
    step_lattice,
)
from src.tclg_gpu import (
    HAS_CUDA,
    GPULatticeRunner,
    save_checkpoint,
)

try:
    import zstandard as zstd
    _ZSTD_CC = zstd.ZstdCompressor(level=3)
    COMP_CODEC = "zstd"
except Exception:
    _ZSTD_CC = None
    COMP_CODEC = "zlib"

TEMPERATURES = [0.0015, 0.003, 0.006, 0.012]
INFLOWS = [0.15, 0.35, 0.65, 1.00]
AFFINITIES = [0.0, 0.6]
GRID_H = 128
GRID_W = 128


@numba.njit
def _fast_metrics_v11(matter, bonds):
    B, H, W = matter.shape
    mon_cnt = np.zeros(B, dtype=np.int64)
    bnd_cnt = np.zeros(B, dtype=np.int64)
    bmon_cnt = np.zeros(B, dtype=np.int64)
    syn_cnt = np.zeros(B, dtype=np.int64)
    bsyn_cnt = np.zeros(B, dtype=np.int64)
    n_cl2 = np.zeros(B, dtype=np.int64)
    n_cl4 = np.zeros(B, dtype=np.int64)
    n_cl8 = np.zeros(B, dtype=np.int64)
    max_cl = np.zeros(B, dtype=np.int64)
    mean_cl2 = np.zeros(B, dtype=np.float64)
    b_ent = np.zeros(B, dtype=np.float64)

    visited = np.zeros((H, W), dtype=np.uint8)
    qy = np.empty(H * W, dtype=np.int32)
    qx = np.empty(H * W, dtype=np.int32)
    hist = np.zeros(16, dtype=np.int64)

    for b in range(B):
        visited[:, :] = 0
        hist[:] = 0
        mc = 0; bb = 0; bmc = 0; sc = 0; bsc = 0
        for y in range(H):
            for x in range(W):
                mv = matter[b, y, x]
                bv = bonds[b, y, x]
                if mv >= 2:
                    mc += 1
                    if mv == 7: sc += 1
                    if bv != 0:
                        bmc += 1
                        hist[mv] += 1
                        if mv == 7: bsc += 1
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

        c2 = 0; c4 = 0; c8 = 0; sum2 = 0; msz = 0
        for y in range(H):
            for x in range(W):
                if visited[y, x] == 0 and bonds[b, y, x] != 0:
                    head = 0; tail = 0
                    qy[tail] = y; qx[tail] = x; tail += 1
                    visited[y, x] = 1
                    while head < tail:
                        cy = qy[head]; cx = qx[head]; head += 1
                        bv = bonds[b, cy, cx]
                        if bv & 1:
                            ny = (cy - 1) % H
                            if visited[ny, cx] == 0:
                                visited[ny, cx] = 1; qy[tail] = ny; qx[tail] = cx; tail += 1
                        if bv & 2:
                            nx = (cx + 1) % W
                            if visited[cy, nx] == 0:
                                visited[cy, nx] = 1; qy[tail] = cy; qx[tail] = nx; tail += 1
                        if bv & 4:
                            ny = (cy + 1) % H
                            if visited[ny, cx] == 0:
                                visited[ny, cx] = 1; qy[tail] = ny; qx[tail] = cx; tail += 1
                        if bv & 8:
                            nx = (cx - 1) % W
                            if visited[cy, nx] == 0:
                                visited[cy, nx] = 1; qy[tail] = cy; qx[tail] = nx; tail += 1
                    if tail >= 2: c2 += 1; sum2 += tail
                    if tail >= 4: c4 += 1
                    if tail >= 8: c8 += 1
                    if tail > msz: msz = tail
        n_cl2[b] = c2
        n_cl4[b] = c4
        n_cl8[b] = c8
        max_cl[b] = msz
        if c2 > 0:
            mean_cl2[b] = sum2 / c2

    return mon_cnt, bnd_cnt, bmon_cnt, syn_cnt, bsyn_cnt, n_cl2, n_cl4, n_cl8, max_cl, mean_cl2, b_ent


def compress_ratio(m_b: np.ndarray, b_b: np.ndarray) -> float:
    raw = m_b.tobytes() + b_b.tobytes()
    comp = _ZSTD_CC.compress(raw) if _ZSTD_CC is not None else zlib.compress(raw, level=6)
    return len(comp) / len(raw)


def verify_cpu_gpu_v11() -> None:
    print("=== 0. Bit-for-Bit CPU <-> GPU Equivalence Check (TCLG v1.1, B=4, 32x32, 200 steps) ===")
    params = PhysicsParams(temperature=0.015, energy_inflow=0.45, p_abiotic=0.0, affinity_bias=0.6)
    s_cpu = init_lattice(4, 32, 32, seed=4242, nutrient_density=0.43, monomer_density=0.15)
    s_gpu = init_lattice(4, 32, 32, seed=4242, nutrient_density=0.43, monomer_density=0.15)
    runner = GPULatticeRunner(s_gpu, params)

    for _ in range(200):
        step_lattice(s_cpu, params, seed=13579)
    runner.run_steps(200, seed=13579)
    out = runner.to_host_state()

    assert np.array_equal(s_cpu.matter, out.matter), "matter mismatch!"
    assert np.array_equal(s_cpu.bonds, out.bonds), "bonds mismatch!"
    assert np.array_equal(s_cpu.energy, out.energy), "energy mismatch!"
    assert np.array_equal(s_cpu.meta, out.meta), "meta mismatch!"
    print("  PASSED: 100% bit-for-bit identical on TCLG v1.1!")


def extract_clusters(matter_2d: np.ndarray, bonds_2d: np.ndarray, min_sz: int = 4, max_sz: int = 40) -> list[dict]:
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
                bv = int(bonds_2d[cy, cx])
                cells.append((ry, rx, int(matter_2d[cy, cx]), bv))
                for dy, dx, bit in dirs:
                    if bv & bit:
                        ny, nx = (cy + dy) % h, (cx + dx) % w
                        if not visited[ny, nx]:
                            visited[ny, nx] = True
                            q.append((ny, nx, ry + dy, rx + dx))
            sz = len(cells)
            if min_sz <= sz <= max_sz:
                rys = [c[0] for c in cells]; rxs = [c[1] for c in cells]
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


def main() -> None:
    if not HAS_CUDA:
        raise RuntimeError("CUDA GPU required")

    out_dir = Path("/content/phase4_out")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 0. Verify exact CPU-GPU equivalence on v1.1
    verify_cpu_gpu_v11()

    # 1. Pure p_abiotic=0.0 Sweep: 4 T x 4 inf x 2 aff x 2 seeds = 64 worlds, 250k steps
    print("\n=== 1. Phase 4 Pure p_abiotic=0.0 Sweep (B=64, 128x128, 250,000 steps) ===")
    plist: list[PhysicsParams] = []
    meta_sweep: list[dict] = []
    matter = np.zeros((64, GRID_H, GRID_W), dtype=np.uint8)
    e_field = make_hydrothermal_field(GRID_H, GRID_W)

    wid = 0
    for aff in AFFINITIES:
        for temp in TEMPERATURES:
            for inf in INFLOWS:
                for rep in range(2):
                    p = PhysicsParams(
                        temperature=temp,
                        energy_inflow=inf,
                        affinity_bias=aff,
                        p_abiotic=0.0,
                        e_synth=4,
                        e_bond=3,
                        e_cleave=2,
                        e_cleave_ret=1,
                    )
                    plist.append(p)
                    meta_sweep.append({"world_id": wid, "temperature": temp, "energy_inflow": inf, "affinity_bias": aff, "rep": rep})
                    s_init = init_lattice(1, GRID_H, GRID_W, seed=40000 + wid, nutrient_density=0.43, monomer_density=0.12, e_field=e_field)
                    matter[wid] = s_init.matter[0]
                    wid += 1

    state = LatticeState(
        matter=matter,
        bonds=np.zeros((64, GRID_H, GRID_W), dtype=np.uint8),
        energy=np.zeros((64, GRID_H, GRID_W), dtype=np.uint8),
        meta=np.zeros((64, GRID_H, GRID_W), dtype=np.uint8),
        e_field=e_field,
        step=0,
    )
    init_mass = np.sum(state.matter > 0, axis=(1, 2), dtype=np.int64)
    runner = GPULatticeRunner(state, plist)
    _fast_metrics_v11(state.matter[:1], state.bonds[:1])

    sweep_jsonl = out_dir / "sweep_telemetry.jsonl"
    if sweep_jsonl.exists():
        sweep_jsonl.unlink()

    late_stats = {b: [] for b in range(64)}
    t0_sw = time.perf_counter()
    for step_t in range(5_000, 250_001, 5_000):
        runner.run_steps(5_000, seed=414141)
        flux = runner.read_and_reset_flux()
        hst = runner.to_host_state()
        mc, bc, bmc, sc, bsc, cl2, cl4, cl8, mcl, mcl2, ent = _fast_metrics_v11(hst.matter, hst.bonds)
        mean_e = np.mean(hst.energy, axis=(1, 2), dtype=np.float64)

        lines = []
        for b in range(64):
            p = plist[b]
            m_i = int(mc[b])
            rec = {
                "step": int(hst.step),
                "world_id": b,
                "temperature": p.temperature,
                "energy_inflow": p.energy_inflow,
                "affinity_bias": p.affinity_bias,
                "rep": meta_sweep[b]["rep"],
                "monomer_count": m_i,
                "bond_count": int(bc[b]),
                "bonded_monomer_fraction": round(int(bmc[b]) / max(1, m_i), 5),
                "synth_count": int(sc[b]),
                "synth_fraction": round(int(sc[b]) / max(1, m_i), 5),
                "n_clusters_ge_4": int(cl4[b]),
                "n_clusters_ge_8": int(cl8[b]),
                "max_cluster_size": int(mcl[b]),
                "mean_cluster_size_ge_2": round(float(mcl2[b]), 3),
                "bonded_type_entropy": round(float(ent[b]), 4),
                "flux_synth": int(flux[b, 0]),
                "flux_bond": int(flux[b, 1]),
                "flux_cleave": int(flux[b, 2]),
                "synth_born_exact": int(flux[b, 3]),
                "synth_born_err": int(flux[b, 4]),
                "comp_ratio": round(compress_ratio(hst.matter[b], hst.bonds[b]), 5),
                "mean_energy": round(float(mean_e[b]), 4),
            }
            lines.append(json.dumps(rec))
            if step_t >= 200_000:
                late_stats[b].append(rec)

        with sweep_jsonl.open("a", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

        if step_t % 50_000 == 0:
            np.testing.assert_array_equal(np.sum(hst.matter > 0, axis=(1, 2), dtype=np.int64), init_mass)
            alive = int(np.sum((bc > 50) & (flux[:, 0] > 20)))
            print(
                f"  sweep step={step_t:6d}/250000 | elapsed={time.perf_counter()-t0_sw:5.1f}s | "
                f"alive(bnd>50&fS>20)={alive:2d}/64 | max_bnd={int(np.max(bc)):5d} | "
                f"max_fSyn={int(np.max(flux[:,0])):6d} | max_H={float(np.max(ent)):.2f}"
            )

    sw_final = runner.to_host_state()
    save_checkpoint(out_dir / "sweep_final.npz", sw_final, plist, seed=414141)

    # Select Top-4 distinct (T, inflow, aff) worlds balancing flux_synth, H_t, cl>=4, cl>=8
    scored = []
    for b in range(64):
        rows = late_stats[b]
        bnd = float(np.mean([r["bond_count"] for r in rows]))
        fs = float(np.mean([r["flux_synth"] for r in rows]))
        ent = float(np.mean([r["bonded_type_entropy"] for r in rows]))
        cl4 = float(np.mean([r["n_clusters_ge_4"] for r in rows]))
        cl8 = float(np.mean([r["n_clusters_ge_8"] for r in rows]))
        bf = float(np.mean([r["bonded_monomer_fraction"] for r in rows]))
        syn = float(np.mean([r["synth_count"] for r in rows]))
        if bnd > 30 and fs > 20 and syn >= 2:
            sc = math.log1p(fs) * (ent ** 1.5) * math.log1p(cl4 + 2.0 * cl8) * (1.0 - abs(bf - 0.65))
        else:
            sc = 0.001 * math.log1p(bnd)
        scored.append((sc, b, bnd, fs, ent, cl4, cl8, syn))
    scored.sort(reverse=True)

    top4_ids = []
    seen_cfg = set()
    for sc, b, bnd, fs, ent, cl4, cl8, syn in scored:
        cfg = (plist[b].temperature, plist[b].energy_inflow, plist[b].affinity_bias)
        if cfg not in seen_cfg:
            seen_cfg.add(cfg)
            top4_ids.append(b)
        if len(top4_ids) == 4:
            break

    print(f"\nSelected Top-4 worlds for 1M Deep Run: {top4_ids}")
    for b in top4_ids:
        p = plist[b]
        row = [x for x in scored if x[1] == b][0]
        print(f"  W#{b:2d}: T={p.temperature}, inf={p.energy_inflow}, aff={p.affinity_bias} | bnd={row[2]:.0f}, fSyn={row[3]:.0f}, H={row[4]:.2f}, cl4={row[5]:.0f}, cl8={row[6]:.0f}, syn={row[7]:.1f}")

    # 2. Deep Run: B=8 (slots 0..3 continue Top-4, slots 4..7 fresh seeds at Top-4 params), 1,000,000 steps
    print("\n=== 2. Phase 4 Deep Run (B=8, 128x128, 1,000,000 steps, STRICT p_abiotic=0.0) ===")
    dm = np.zeros((8, GRID_H, GRID_W), dtype=np.uint8)
    db = np.zeros((8, GRID_H, GRID_W), dtype=np.uint8)
    de = np.zeros((8, GRID_H, GRID_W), dtype=np.uint8)
    dme = np.zeros((8, GRID_H, GRID_W), dtype=np.uint8)
    d_params: list[PhysicsParams] = []
    d_labels: list[str] = []

    for i, wid in enumerate(top4_ids):
        dm[i] = sw_final.matter[wid]
        db[i] = sw_final.bonds[wid]
        de[i] = sw_final.energy[wid]
        dme[i] = sw_final.meta[wid]
        d_params.append(plist[wid])
        d_labels.append(f"CONT_W{wid}")

    for i, wid in enumerate(top4_ids):
        s_fr = init_lattice(1, GRID_H, GRID_W, seed=55000 + i, nutrient_density=0.43, monomer_density=0.12, e_field=e_field)
        dm[4 + i] = s_fr.matter[0]
        d_params.append(plist[wid])
        d_labels.append(f"FRESH_W{wid}")

    d_state = LatticeState(dm, db, de, dme, e_field.copy(), 0)
    d_init_mass = np.sum(d_state.matter > 0, axis=(1, 2), dtype=np.int64)
    d_runner = GPULatticeRunner(d_state, d_params)

    num_slices = 200
    slices_m = np.empty((num_slices, 8, GRID_H, GRID_W), dtype=np.uint8)
    slices_b = np.empty((num_slices, 8, GRID_H, GRID_W), dtype=np.uint8)
    deep_jsonl = out_dir / "phase4_deep_telemetry.jsonl"
    if deep_jsonl.exists():
        deep_jsonl.unlink()

    t0_dp = time.perf_counter()
    for s_idx in range(num_slices):
        d_runner.run_steps(5_000, seed=515151)
        fl = d_runner.read_and_reset_flux()
        hst = d_runner.to_host_state()
        slices_m[s_idx] = hst.matter
        slices_b[s_idx] = hst.bonds

        mc, bc, bmc, sc, bsc, cl2, cl4, cl8, mcl, mcl2, ent = _fast_metrics_v11(hst.matter, hst.bonds)
        mean_e = np.mean(hst.energy, axis=(1, 2), dtype=np.float64)
        lines = []
        for b in range(8):
            p = d_params[b]
            m_i = int(mc[b])
            lines.append(json.dumps({
                "step": int(hst.step),
                "slot": b,
                "label": d_labels[b],
                "temperature": p.temperature,
                "energy_inflow": p.energy_inflow,
                "affinity_bias": p.affinity_bias,
                "monomer_count": m_i,
                "bond_count": int(bc[b]),
                "bonded_monomer_fraction": round(int(bmc[b]) / max(1, m_i), 5),
                "synth_count": int(sc[b]),
                "bonded_synth_count": int(bsc[b]),
                "n_clusters_ge_2": int(cl2[b]),
                "n_clusters_ge_4": int(cl4[b]),
                "n_clusters_ge_8": int(cl8[b]),
                "max_cluster_size": int(mcl[b]),
                "mean_cluster_size_ge_2": round(float(mcl2[b]), 3),
                "bonded_type_entropy": round(float(ent[b]), 4),
                "flux_synth": int(fl[b, 0]),
                "flux_bond": int(fl[b, 1]),
                "flux_cleave": int(fl[b, 2]),
                "synth_born_exact": int(fl[b, 3]),
                "synth_born_err": int(fl[b, 4]),
                "mean_energy": round(float(mean_e[b]), 4),
            }))
        with deep_jsonl.open("a", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

        if hst.step % 250_000 == 0:
            np.testing.assert_array_equal(np.sum(hst.matter > 0, axis=(1, 2), dtype=np.int64), d_init_mass)
            print(
                f"  deep step={hst.step:7d}/1000000 | elapsed={time.perf_counter()-t0_dp:5.1f}s | "
                f"CONT bnd={bc[:4].tolist()} syn={sc[:4].tolist()} | FRESH bnd={bc[4:].tolist()}"
            )

    d_final = d_runner.to_host_state()
    save_checkpoint(out_dir / "phase4_deep_final.npz", d_final, d_params, seed=515151)
    np.savez_compressed(out_dir / "phase4_slices_0_7.npz", matter=slices_m, bonds=slices_b)

    # 3. Automatic Sterile Transplantation Test (p_abiotic=0.0, 50,000 steps)
    print("\n=== 3. Phase 4 Automatic Sterile Transplantation Test (p_abiotic=0.0, 50,000 steps) ===")
    pool_syn = []
    pool_ctrl = []
    for slot in range(8):
        cls = extract_clusters(d_final.matter[slot], d_final.bonds[slot], 4, 40)
        ws = [c for c in cls if c["n_synth"] >= 1]
        ns = [c for c in cls if c["n_synth"] == 0]
        ns.sort(key=lambda c: c["size"], reverse=True)
        for c in ws[:4]:
            pool_syn.append((slot, d_labels[slot], d_params[slot], c))
        for c in ns[:2]:
            pool_ctrl.append((slot, d_labels[slot], d_params[slot], c))

    pool_syn.sort(key=lambda x: (x[3]["n_synth"], x[3]["size"]), reverse=True)
    pool_ctrl.sort(key=lambda x: x[3]["size"], reverse=True)
    print(f"  Donors extracted: with_SYNTH={len(pool_syn)}, no_SYNTH={len(pool_ctrl)}")

    jobs = []
    for slot, lbl, p, c in pool_syn[:14]:
        jobs.append({"group": "WITH_SYNTH_2+" if c["n_synth"] >= 2 else "WITH_SYNTH_1", "donor_slot": slot, "donor_label": lbl, "params": p, "cluster": c})
    for slot, lbl, p, c in pool_ctrl[:8]:
        jobs.append({"group": "NO_SYNTH_CONTROL", "donor_slot": slot, "donor_label": lbl, "params": p, "cluster": c})

    # Paired Heritability test: 2 maximally different WITH_SYNTH donors (by MEMB+ANCH fraction)
    if len(pool_syn) >= 2:
        by_struct = sorted(pool_syn, key=lambda x: (x[3]["memb_frac"] + x[3]["anch_frac"]), reverse=True)
        da, db_d = by_struct[0], by_struct[-1]
        shared_p = d_params[0]
        for rep in range(4):
            jobs.append({"group": "HERITABILITY_A_STRUCT", "donor_slot": da[0], "donor_label": f"{da[1]}_r{rep}", "params": shared_p, "cluster": da[3]})
        for rep in range(4):
            jobs.append({"group": "HERITABILITY_B_OTHER", "donor_slot": db_d[0], "donor_label": f"{db_d[1]}_r{rep}", "params": shared_p, "cluster": db_d[3]})

    n_jobs = len(jobs)
    if n_jobs > 0:
        rng = np.random.default_rng(999111)
        tm = np.zeros((n_jobs, GRID_H, GRID_W), dtype=np.uint8)
        tb = np.zeros((n_jobs, GRID_H, GRID_W), dtype=np.uint8)
        te = np.zeros((n_jobs, GRID_H, GRID_W), dtype=np.uint8)
        tme = np.zeros((n_jobs, GRID_H, GRID_W), dtype=np.uint8)
        tm[rng.random((n_jobs, GRID_H, GRID_W)) < 0.43] = RAW_NUTRIENT

        for j_idx, job in enumerate(jobs):
            cells = job["cluster"]["cells"]
            cy0 = int(round(np.mean([c[0] for c in cells])))
            cx0 = int(round(np.mean([c[1] for c in cells])))
            for ry, rx, mv, bv in cells:
                ty = (ry - cy0) % GRID_H
                tx = (rx - cx0) % GRID_W
                tm[j_idx, ty, tx] = mv
                tb[j_idx, ty, tx] = bv
                te[j_idx, ty, tx] = 6

        t_state = LatticeState(tm, tb, te, tme, e_field.copy(), 0)
        t_params = [j["params"] for j in jobs]
        t_runner = GPULatticeRunner(t_state, t_params)

        sample_steps = [0, 5_000, 10_000, 20_000, 30_000, 40_000, 50_000]
        history = []

        def snap(st, fl):
            mc, bc, bmc, sc, bsc, cl2, cl4, cl8, mcl, mcl2, ent = _fast_metrics_v11(st.matter, st.bonds)
            arr = []
            for j in range(n_jobs):
                arr.append({
                    "job_id": j,
                    "monomers": int(mc[j]),
                    "bonds": int(bc[j]),
                    "synth": int(sc[j]),
                    "bonded_synth": int(bsc[j]),
                    "n_cl_ge_2": int(cl2[j]),
                    "n_cl_ge_4": int(cl4[j]),
                    "n_cl_ge_8": int(cl8[j]),
                    "max_cl": int(mcl[j]),
                    "entropy": round(float(ent[j]), 4),
                    "flux_synth": int(fl[j, 0]),
                    "flux_bond": int(fl[j, 1]),
                    "flux_cleave": int(fl[j, 2]),
                    "synth_born_exact": int(fl[j, 3]),
                    "synth_born_err": int(fl[j, 4]),
                    "type_counts": [int(np.sum(st.matter[j] == t_id)) for t_id in range(2, 16)],
                })
            return {"step": int(st.step), "jobs": arr}

        history.append(snap(t_state, np.zeros((n_jobs, 5), dtype=np.int64)))
        prev = 0
        for tgt in sample_steps[1:]:
            t_runner.run_steps(tgt - prev, seed=707070)
            fl = t_runner.read_and_reset_flux()
            history.append(snap(t_runner.to_host_state(), fl))
            prev = tgt

        jmeta = [{
            "job_id": j,
            "group": job["group"],
            "donor_slot": job["donor_slot"],
            "donor_label": job["donor_label"],
            "init_size": job["cluster"]["size"],
            "init_synth": job["cluster"]["n_synth"],
            "init_memb_frac": round(job["cluster"]["memb_frac"], 4),
            "init_anch_frac": round(job["cluster"]["anch_frac"], 4),
            "temperature": job["params"].temperature,
            "energy_inflow": job["params"].energy_inflow,
            "affinity_bias": job["params"].affinity_bias,
        } for j, job in enumerate(jobs)]

        (out_dir / "phase4_transplants.json").write_text(json.dumps({"jobs_meta": jmeta, "history": history}), encoding="utf-8")
        print(f"  Transplantation complete ({n_jobs} jobs x 50,000 steps)!")
    else:
        print("  WARNING: No donors found for transplantation!")

    print("\nALL PHASE 4 v1.1 GPU EXPERIMENTS COMPLETE!")


if __name__ == "__main__":
    main()
