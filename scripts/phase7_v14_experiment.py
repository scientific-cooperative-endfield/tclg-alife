"""Phase 7 (TCLG v1.4): Strict A/B Experiment (v1.3 vs v1.4 H-Bond Registry) & Heritability Exam on Colab T4.

Executes in one continuous T4 session (STRICT p_abiotic=0.0, bg_inflow_ratio=0.0, ALL DECAY=1.0):
  0. Bit-for-bit CPU <-> GPU equivalence on TCLG v1.4 (template_mode=1, light_drift_period=10, 200 steps).
  1. 64-world A/B Factorial Sweep (B=64, 128x128, 300,000 steps, 0 initial bonds):
     - Slots 0..15  (template_mode=0, v1.3 control): day [0, 1600] x drift [0, 200] x T [0.003, 0.005] x 2 seeds.
     - Slots 16..63 (template_mode=1, v1.4 H-Bond): p_unzip [0.008, 0.02, 0.05] x day x drift x T x 2 seeds.
  2. Deep Run (B=6: Top-4 v1.4 worlds + 2 paired v1.3 control worlds, 1,000,000 steps, 200 slices for Bedau-Packard).
  3. Dual Heritability A/B Exam (50,000 steps, p_abiotic=0, bg=0):
     - Test A (Synthetic Twin Species): HARV-STORE-SYNTH-BOND vs HARV-MEMB-SYNTH-BOND (4 reps each)
       at BOTH template_mode=0 (8 worlds) and template_mode=1 (8 worlds) in identical sterile env -> JSD_between vs JSD_within.
     - Test B (Evolved v1.4 Donors): 2 maximally distinct evolved v1.4 donors (4 reps each = 8 worlds)
       + 4 WITH_SYNTH + 4 NO_SYNTH_CONTROL (total 32 parallel worlds!).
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
    BOND,
    BOND_E,
    BOND_N,
    BOND_S,
    BOND_W,
    HARV,
    MEMB,
    RAW_NUTRIENT,
    STORE,
    SYNTH,
    LatticeState,
    PhysicsParams,
    init_lattice,
    make_photic_bands_field,
    step_lattice,
)
from src.tclg_gpu import (
    HAS_CUDA,
    GPULatticeRunner,
    save_checkpoint,
)

GRID_H = 128
GRID_W = 128


@numba.njit
def _metrics_v14(matter, bonds):
    B, H, W = matter.shape
    mon_cnt = np.zeros(B, dtype=np.int64)
    bnd_cnt = np.zeros(B, dtype=np.int64)
    bmon_cnt = np.zeros(B, dtype=np.int64)
    n_cl4 = np.zeros(B, dtype=np.int64)
    n_cl8 = np.zeros(B, dtype=np.int64)
    n_cl12 = np.zeros(B, dtype=np.int64)
    mean_cl = np.zeros(B, dtype=np.float64)
    p90_cl = np.zeros(B, dtype=np.float64)
    max_cl = np.zeros(B, dtype=np.int64)
    h_bits = np.zeros(B, dtype=np.float64)
    type_hist = np.zeros((B, 14), dtype=np.int64)

    visited = np.zeros((H, W), dtype=np.uint8)
    qy = np.empty(H * W, dtype=np.int32)
    qx = np.empty(H * W, dtype=np.int32)
    cl_sizes = np.empty(H * W // 2, dtype=np.int32)

    for b in range(B):
        visited[:, :] = 0
        mc = 0; bb = 0; bmc = 0
        for y in range(H):
            for x in range(W):
                mv = matter[b, y, x]
                bv = bonds[b, y, x]
                if mv >= 2:
                    mc += 1
                    if bv != 0:
                        bmc += 1
                        type_hist[b, mv - 2] += 1
                if bv != 0:
                    if bv & 1: bb += 1
                    if bv & 2: bb += 1
                    if bv & 4: bb += 1
                    if bv & 8: bb += 1
        mon_cnt[b] = mc; bnd_cnt[b] = bb // 2; bmon_cnt[b] = bmc

        if bmc > 0:
            ent = 0.0; inv = 1.0 / bmc
            for k in range(14):
                c = type_hist[b, k]
                if c > 0:
                    p = c * inv
                    ent -= p * math.log2(p)
            h_bits[b] = ent

        n_c = 0; c4 = 0; c8 = 0; c12 = 0; msz = 0; ssum = 0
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
                    if tail >= 2:
                        cl_sizes[n_c] = tail
                        n_c += 1
                        ssum += tail
                    if tail >= 4: c4 += 1
                    if tail >= 8: c8 += 1
                    if tail >= 12: c12 += 1
                    if tail > msz: msz = tail
        n_cl4[b] = c4; n_cl8[b] = c8; n_cl12[b] = c12; max_cl[b] = msz
        if n_c > 0:
            mean_cl[b] = ssum / n_c
            s_arr = np.sort(cl_sizes[:n_c])
            p90_idx = int(0.9 * (n_c - 1))
            p90_cl[b] = float(s_arr[p90_idx])

    return mon_cnt, bnd_cnt, bmon_cnt, n_cl4, n_cl8, n_cl12, mean_cl, p90_cl, max_cl, h_bits, type_hist


def verify_cpu_gpu_v14() -> None:
    print("=== 0. Bit-for-Bit CPU <-> GPU Equivalence Check (TCLG v1.4, template_mode=1, drift=10, 200 steps) ===")
    ef = make_photic_bands_field(32, 32, light_width_frac=0.30, n_light_bands=2)
    params = PhysicsParams(
        temperature=0.006,
        energy_inflow=0.90,
        bg_inflow_ratio=0.0,
        p_abiotic=0.0,
        affinity_bias=0.6,
        memb_decay_factor=1.0,
        day_period=80,
        light_width_frac=0.30,
        n_light_bands=2,
        light_drift_period=10,
        template_mode=1,
        p_unzip=0.02,
    )
    s_cpu = init_lattice(4, 32, 32, seed=141414, nutrient_density=0.32, monomer_density=0.20, e_field=ef)
    s_gpu = init_lattice(4, 32, 32, seed=141414, nutrient_density=0.32, monomer_density=0.20, e_field=ef)
    runner = GPULatticeRunner(s_gpu, params)

    for _ in range(200):
        step_lattice(s_cpu, params, seed=41414)
    runner.run_steps(200, seed=41414)
    fl = runner.read_and_reset_flux()
    out = runner.to_host_state()

    assert np.array_equal(s_cpu.matter, out.matter), "matter mismatch!"
    assert np.array_equal(s_cpu.bonds, out.bonds), "bonds mismatch!"
    assert np.array_equal(s_cpu.energy, out.energy), "energy mismatch!"
    assert np.array_equal(s_cpu.meta, out.meta), "meta mismatch!"
    print(
        f"  PASSED: 100% bit-for-bit identical on TCLG v1.4! "
        f"(synth={int(fl[:,0].sum())}, syn_tmpl={int(fl[:,7].sum())}, bnd={int(fl[:,1].sum())}, bnd_tmpl={int(fl[:,8].sum())})"
    )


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
                    clusters.append({
                        "size": sz,
                        "n_synth": sum(1 for c in cells if c[2] == SYNTH),
                        "n_harv": sum(1 for c in cells if c[2] == HARV),
                        "memb_frac": sum(1 for c in cells if c[2] == MEMB) / sz,
                        "cells": cells,
                    })
    clusters.sort(key=lambda c: (c["n_synth"], c["size"]), reverse=True)
    return clusters


def main() -> None:
    if not HAS_CUDA:
        raise RuntimeError("CUDA GPU required")

    out_dir = Path("/content/phase7_out")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 0. Exact bit-for-bit verification
    verify_cpu_gpu_v14()

    # 1. Clean 64-world A/B Sweep (Slots 0..15 = v1.3 control, Slots 16..63 = v1.4 H-Bond Registry)
    print("\n=== 1. Phase 7 A/B Sweep (B=64, 128x128, 300,000 steps, STRICT p_abiotic=0, bg=0, DECAY=1.0) ===")
    ef_2bands = make_photic_bands_field(GRID_H, GRID_W, light_width_frac=0.30, n_light_bands=2)
    plist: list[PhysicsParams] = []
    meta_sw: list[dict] = []
    matter = np.zeros((64, GRID_H, GRID_W), dtype=np.uint8)

    wid = 0
    # Slots 0..15: template_mode = 0 (v1.3 control)
    for d_per in (0, 1600):
        for drift in (0, 200):
            for temp in (0.003, 0.005):
                for rep in range(2):
                    p = PhysicsParams(
                        temperature=temp, energy_inflow=0.90, bg_inflow_ratio=0.0, p_abiotic=0.0,
                        affinity_bias=0.6, memb_decay_factor=1.0, day_period=d_per,
                        light_width_frac=0.30, n_light_bands=2, light_drift_period=drift,
                        template_mode=0, p_unzip=0.02,
                        e_synth=4, e_bond=3, e_cleave=2, e_cleave_ret=1,
                    )
                    plist.append(p)
                    s0 = init_lattice(1, GRID_H, GRID_W, seed=70000 + rep * 100 + (wid % 8), nutrient_density=0.32, monomer_density=0.10, e_field=ef_2bands)
                    matter[wid] = s0.matter[0]
                    meta_sw.append({"world_id": wid, "template_mode": 0, "p_unzip": 0.0, "day_period": d_per, "light_drift_period": drift, "temperature": temp, "rep": rep})
                    wid += 1

    # Slots 16..63: template_mode = 1 (v1.4 H-Bond Registry)
    for p_uz in (0.008, 0.02, 0.05):
        for d_per in (0, 1600):
            for drift in (0, 200):
                for temp in (0.003, 0.005):
                    for rep in range(2):
                        p = PhysicsParams(
                            temperature=temp, energy_inflow=0.90, bg_inflow_ratio=0.0, p_abiotic=0.0,
                            affinity_bias=0.6, memb_decay_factor=1.0, day_period=d_per,
                            light_width_frac=0.30, n_light_bands=2, light_drift_period=drift,
                            template_mode=1, p_unzip=p_uz,
                            e_synth=4, e_bond=3, e_cleave=2, e_cleave_ret=1,
                        )
                        plist.append(p)
                        # Use SAME initial soup seeds as paired v1.3 controls!
                        pair_idx = ((wid - 16) % 16)
                        matter[wid] = matter[pair_idx].copy()
                        meta_sw.append({"world_id": wid, "template_mode": 1, "p_unzip": p_uz, "day_period": d_per, "light_drift_period": drift, "temperature": temp, "rep": rep})
                        wid += 1
    assert wid == 64

    state = LatticeState(
        matter=matter,
        bonds=np.zeros((64, GRID_H, GRID_W), dtype=np.uint8),
        energy=np.zeros((64, GRID_H, GRID_W), dtype=np.uint8),
        meta=np.zeros((64, GRID_H, GRID_W), dtype=np.uint8),
        e_field=ef_2bands.copy(),
        step=0,
    )
    init_mass = np.sum(state.matter > 0, axis=(1, 2), dtype=np.int64)
    runner = GPULatticeRunner(state, plist)
    _metrics_v14(state.matter[:1], state.bonds[:1])

    sw_jsonl = out_dir / "sweep_telemetry.jsonl"
    if sw_jsonl.exists():
        sw_jsonl.unlink()

    late_sw = {b: [] for b in range(64)}
    t0_sw = time.perf_counter()
    for step_t in range(5_000, 300_001, 5_000):
        runner.run_steps(5_000, seed=747474)
        fl = runner.read_and_reset_flux()
        hst = runner.to_host_state()
        mc, bc, bmc, cl4, cl8, cl12, mcl, p90, maxc, hb, th = _metrics_v14(hst.matter, hst.bonds)

        lines = []
        for b in range(64):
            bm_i = max(1, int(bmc[b]))
            eff_t = float(2.0 ** hb[b]) if bmc[b] > 0 else 0.0
            fs = int(fl[b, 0]); fs_t = int(fl[b, 7])
            fb = int(fl[b, 1]); fb_t = int(fl[b, 8])
            rec = {
                "step": int(hst.step), **meta_sw[b],
                "monomer_count": int(mc[b]), "bond_count": int(bc[b]),
                "n_clusters_ge_4": int(cl4[b]), "n_clusters_ge_8": int(cl8[b]), "n_clusters_ge_12": int(cl12[b]),
                "mean_cl_size": round(float(mcl[b]), 3), "p90_cl_size": round(float(p90[b]), 2), "max_cluster_size": int(maxc[b]),
                "effective_types": round(eff_t, 3),
                "type_fracs": [round(int(th[b, k]) / bm_i, 4) for k in range(14)],
                "flux_synth": fs, "flux_synth_templated": fs_t, "flux_synth_fallback": fs - fs_t,
                "flux_bond": fb, "flux_bond_templated": fb_t, "flux_bond_general": fb - fb_t,
                "flux_cleave_lysis": int(fl[b, 5]),
                "flux_synth_night": int(fl[b, 6]),
            }
            lines.append(json.dumps(rec))
            if step_t >= 250_000:
                late_sw[b].append(rec)

        with sw_jsonl.open("a", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

        if step_t % 60_000 == 0:
            np.testing.assert_array_equal(np.sum(hst.matter > 0, axis=(1, 2), dtype=np.int64), init_mass)
            al0 = int(np.sum((bc[:16] > 30) & (fl[:16, 0] > 20)))
            al1 = int(np.sum((bc[16:] > 30) & (fl[16:, 0] > 20)))
            t_rat = float(np.sum(fl[16:, 7]) / max(1, np.sum(fl[16:, 0])))
            b_rat = float(np.sum(fl[16:, 8]) / max(1, np.sum(fl[16:, 1])))
            print(
                f"  sweep step={step_t:6d}/300000 | elapsed={time.perf_counter()-t0_sw:5.1f}s | "
                f"alive v1.3={al0:2d}/16 v1.4={al1:2d}/48 | syn_tmpl={100*t_rat:4.1f}% bnd_tmpl={100*b_rat:4.1f}% | "
                f"max_cl12(v1.3/v1.4)={int(np.max(cl12[:16]))}/{int(np.max(cl12[16:]))}"
            )

    sw_final = runner.to_host_state()
    save_checkpoint(out_dir / "sweep_final.npz", sw_final, plist, seed=747474)

    # Select Top-4 v1.4 worlds + 2 paired v1.3 controls with matching env
    v14_scored = []
    for b in range(16, 64):
        rows = late_sw[b]
        bnd = float(np.mean([r["bond_count"] for r in rows]))
        fs = float(np.mean([r["flux_synth"] for r in rows]))
        eff = float(np.mean([r["effective_types"] for r in rows]))
        cl12 = float(np.mean([r["n_clusters_ge_12"] for r in rows]))
        mcl = float(np.mean([r["mean_cl_size"] for r in rows]))
        sc = (eff * math.log1p(fs) * (1.0 + 0.1 * cl12) * mcl) if (bnd > 30 and fs > 20) else 0.0
        v14_scored.append((sc, b, eff, bnd, fs, cl12, mcl))
    v14_scored.sort(reverse=True)

    top4_v14 = []
    seen_env = set()
    for x in v14_scored:
        env = (meta_sw[x[1]]["day_period"], meta_sw[x[1]]["light_drift_period"], meta_sw[x[1]]["temperature"])
        if env not in seen_env and x[0] > 0:
            seen_env.add(env)
            top4_v14.append(x[1])
        if len(top4_v14) == 4:
            break
    while len(top4_v14) < 4:
        for x in v14_scored:
            if x[1] not in top4_v14:
                top4_v14.append(x[1]); break

    # Find 2 paired v1.3 controls matching the first 2 v1.4 environments
    pair_v13 = []
    for wid14 in top4_v14[:2]:
        m14 = meta_sw[wid14]
        cands = [
            b for b in range(16)
            if meta_sw[b]["day_period"] == m14["day_period"]
            and meta_sw[b]["light_drift_period"] == m14["light_drift_period"]
            and meta_sw[b]["temperature"] == m14["temperature"]
        ]
        # Pick the surviving one with higher bond count
        cands.sort(key=lambda b: float(np.mean([r["bond_count"] for r in late_sw[b]])), reverse=True)
        pair_v13.append(cands[0])

    deep_ids = top4_v14 + pair_v13  # B=6
    print(f"\nSelected Deep Run worlds (4 v1.4 + 2 paired v1.3): {deep_ids}")

    # 2. Deep Run (B=6, 1,000,000 steps, 200 slices for Bedau-Packard)
    print("\n=== 2. Phase 7 Deep Run (B=6, 128x128, 1,000,000 steps, STRICT p_abiotic=0, bg=0) ===")
    dm = np.stack([sw_final.matter[w] for w in deep_ids])
    db = np.stack([sw_final.bonds[w] for w in deep_ids])
    de = np.stack([sw_final.energy[w] for w in deep_ids])
    dme = np.stack([sw_final.meta[w] for w in deep_ids])
    d_params = [plist[w] for w in deep_ids]
    d_labels = [f"{'V14' if plist[w].template_mode == 1 else 'V13'}_W{w}" for w in deep_ids]

    d_state = LatticeState(dm, db, de, dme, ef_2bands.copy(), 0)
    d_init_mass = np.sum(d_state.matter > 0, axis=(1, 2), dtype=np.int64)
    d_runner = GPULatticeRunner(d_state, d_params)

    slices_m = np.empty((200, 6, GRID_H, GRID_W), dtype=np.uint8)
    slices_b = np.empty((200, 6, GRID_H, GRID_W), dtype=np.uint8)
    deep_jsonl = out_dir / "phase7_deep_telemetry.jsonl"
    if deep_jsonl.exists():
        deep_jsonl.unlink()

    t0_dp = time.perf_counter()
    for s_idx in range(200):
        d_runner.run_steps(5_000, seed=848484)
        fl = d_runner.read_and_reset_flux()
        hst = d_runner.to_host_state()
        slices_m[s_idx] = hst.matter; slices_b[s_idx] = hst.bonds
        mc, bc, bmc, cl4, cl8, cl12, mcl, p90, maxc, hb, th = _metrics_v14(hst.matter, hst.bonds)

        lines = []
        for b in range(6):
            p = d_params[b]; bm_i = max(1, int(bmc[b]))
            eff_t = float(2.0 ** hb[b]) if bmc[b] > 0 else 0.0
            fs = int(fl[b, 0]); fs_t = int(fl[b, 7])
            fb = int(fl[b, 1]); fb_t = int(fl[b, 8])
            lines.append(json.dumps({
                "step": int(hst.step), "slot": b, "label": d_labels[b],
                "template_mode": p.template_mode, "p_unzip": p.p_unzip,
                "day_period": p.day_period, "light_drift_period": p.light_drift_period, "temperature": p.temperature,
                "monomer_count": int(mc[b]), "bond_count": int(bc[b]),
                "n_clusters_ge_4": int(cl4[b]), "n_clusters_ge_8": int(cl8[b]), "n_clusters_ge_12": int(cl12[b]),
                "mean_cl_size": round(float(mcl[b]), 3), "p90_cl_size": round(float(p90[b]), 2),
                "effective_types": round(eff_t, 3),
                "type_fracs": [round(int(th[b, k]) / bm_i, 4) for k in range(14)],
                "flux_synth": fs, "flux_synth_templated": fs_t,
                "flux_bond": fb, "flux_bond_templated": fb_t,
                "flux_cleave_lysis": int(fl[b, 5]),
            }))
        with deep_jsonl.open("a", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

        if hst.step % 250_000 == 0:
            np.testing.assert_array_equal(np.sum(hst.matter > 0, axis=(1, 2), dtype=np.int64), d_init_mass)
            print(
                f"  deep step={hst.step:7d}/1000000 | elapsed={time.perf_counter()-t0_dp:5.1f}s | "
                f"bnd={bc.tolist()} cl12={cl12.tolist()} eff={[round(float(2**hb[i]) if bmc[i]>0 else 0, 2) for i in range(6)]}"
            )

    d_final = d_runner.to_host_state()
    save_checkpoint(out_dir / "phase7_deep_final.npz", d_final, d_params, seed=848484)
    np.savez_compressed(out_dir / "phase7_slices_0_5.npz", matter=slices_m, bonds=slices_b)

    # 3. Dual Heritability A/B Exam (32 parallel worlds, 50,000 steps, p_abiotic=0, bg=0)
    print("\n=== 3. Dual Heritability A/B Exam (32 worlds x 50,000 steps, p_abiotic=0, bg=0) ===")
    # Test A: Synthetic Twin Species (HARV-STORE-SYNTH-BOND vs HARV-MEMB-SYNTH-BOND)
    #   - 8 worlds at template_mode=0 (4 reps Sp1 + 4 reps Sp2)
    #   - 8 worlds at template_mode=1 (4 reps Sp1 + 4 reps Sp2)
    # Test B: 2 maximally distinct evolved v1.4 donors (4 reps each = 8 worlds)
    #   + 4 WITH_SYNTH + 4 NO_SYNTH_CONTROL
    sp1_cells = [
        (0, 0, HARV, BOND_E), (0, 1, STORE, BOND_W | BOND_E),
        (0, 2, SYNTH, BOND_W | BOND_E), (0, 3, BOND, BOND_W),
    ]
    sp2_cells = [
        (0, 0, HARV, BOND_E), (0, 1, MEMB, BOND_W | BOND_E),
        (0, 2, SYNTH, BOND_W | BOND_E), (0, 3, BOND, BOND_W),
    ]

    base_herit_p = PhysicsParams(
        temperature=0.003, energy_inflow=0.90, bg_inflow_ratio=0.0, p_abiotic=0.0,
        affinity_bias=0.6, memb_decay_factor=1.0, day_period=0,
        light_width_frac=0.30, n_light_bands=2, light_drift_period=0, p_unzip=0.02,
    )

    jobs = []
    for tmode in (0, 1):
        p_m = replace(base_herit_p, template_mode=tmode)
        for rep in range(4):
            jobs.append({"group": f"TWIN_M{tmode}_SP1_STORE", "params": p_m, "cells": sp1_cells, "init_syn": 1})
        for rep in range(4):
            jobs.append({"group": f"TWIN_M{tmode}_SP2_MEMB", "params": p_m, "cells": sp2_cells, "init_syn": 1})

    # Extract evolved v1.4 donors from slots 0..3
    evo_syn = []
    evo_ctrl = []
    for s in range(4):
        cls = extract_clusters(d_final.matter[s], d_final.bonds[s], 4, 40)
        for c in cls:
            if c["n_synth"] >= 1 and c["n_harv"] >= 1:
                evo_syn.append((s, d_params[s], c))
            elif c["n_synth"] == 0:
                evo_ctrl.append((s, d_params[s], c))

    if len(evo_syn) >= 2:
        evo_syn.sort(key=lambda x: x[2]["memb_frac"], reverse=True)
        da, db_d = evo_syn[0], evo_syn[-1]
        p_e = replace(base_herit_p, template_mode=1)
        for rep in range(4):
            jobs.append({"group": "EVO_HERIT_A_HIGHM", "params": p_e, "cells": da[2]["cells"], "init_syn": da[2]["n_synth"]})
        for rep in range(4):
            jobs.append({"group": "EVO_HERIT_B_LOWM", "params": p_e, "cells": db_d[2]["cells"], "init_syn": db_d[2]["n_synth"]})
        for k in range(min(4, len(evo_syn))):
            c = evo_syn[k][2]
            jobs.append({"group": "EVO_WITH_SYNTH", "params": evo_syn[k][1], "cells": c["cells"], "init_syn": c["n_synth"]})
    for k in range(min(4, len(evo_ctrl))):
        c = evo_ctrl[k][2]
        jobs.append({"group": "EVO_NO_SYNTH_CTRL", "params": evo_ctrl[k][1], "cells": c["cells"], "init_syn": 0})

    n_jobs = len(jobs)
    rng = np.random.default_rng(141499)
    tm = np.zeros((n_jobs, GRID_H, GRID_W), dtype=np.uint8)
    tb = np.zeros((n_jobs, GRID_H, GRID_W), dtype=np.uint8)
    te = np.zeros((n_jobs, GRID_H, GRID_W), dtype=np.uint8)
    tme = np.zeros((n_jobs, GRID_H, GRID_W), dtype=np.uint8)
    tm[rng.random((n_jobs, GRID_H, GRID_W)) < 0.42] = RAW_NUTRIENT

    for j, job in enumerate(jobs):
        cells = job["cells"]
        cy0 = int(round(np.mean([c[0] for c in cells])))
        cx0 = int(round(np.mean([c[1] for c in cells])))
        for ry, rx, mv, bv in cells:
            ty = (64 + ry - cy0) % GRID_H
            tx = (10 + rx - cx0) % GRID_W  # inside first vertical light band (x in 0..18)
            tm[j, ty, tx] = mv; tb[j, ty, tx] = bv; te[j, ty, tx] = 5

    t_state = LatticeState(tm, tb, te, tme, ef_2bands.copy(), 0)
    t_runner = GPULatticeRunner(t_state, [j["params"] for j in jobs])
    sample_steps = [0, 5_000, 20_000, 50_000]
    hist = []

    def snap_h(st, fl):
        mc, bc, bmc, cl4, cl8, cl12, mcl, p90, maxc, hb, th = _metrics_v14(st.matter, st.bonds)
        arr = []
        for j in range(n_jobs):
            arr.append({
                "job_id": j, "monomers": int(mc[j]), "bonds": int(bc[j]),
                "synth": int(np.sum(st.matter[j] == SYNTH)),
                "n_cl_ge_4": int(cl4[j]), "n_cl_ge_8": int(cl8[j]),
                "flux_synth": int(fl[j, 0]), "flux_synth_templated": int(fl[j, 7]),
                "type_counts": [int(np.sum(st.matter[j] == t_id)) for t_id in range(2, 16)],
            })
        return {"step": int(st.step), "jobs": arr}

    hist.append(snap_h(t_state, np.zeros((n_jobs, 9), dtype=np.int64)))
    prev = 0
    for tgt in sample_steps[1:]:
        t_runner.run_steps(tgt - prev, seed=949494)
        fl = t_runner.read_and_reset_flux()
        hist.append(snap_h(t_runner.to_host_state(), fl))
        prev = tgt

    jmeta = [{"job_id": j, "group": job["group"], "init_size": len(job["cells"]), "init_synth": job["init_syn"]} for j, job in enumerate(jobs)]
    (out_dir / "phase7_heritability.json").write_text(json.dumps({"jobs_meta": jmeta, "history": hist}), encoding="utf-8")
    print(f"  Dual Heritability A/B Exam complete ({n_jobs} jobs x 50k steps)!")
    print("\nALL PHASE 7 v1.4 GPU EXPERIMENTS COMPLETE!")


if __name__ == "__main__":
    main()
