"""Phase 5 (TCLG v1.2): Factorial Ecological-Niche Experiment on Colab T4 — STRICT p_abiotic = 0.0.

Executes in one continuous T4 session:
  0. Bit-for-bit CPU <-> GPU equivalence on TCLG v1.2 (day/night + CLEAVE Mode A/B + memb_decay_factor=1.0).
  1. Factorial 2^6 = 64-world Sweep (B=64, 128x128, 300,000 steps, p_abiotic=0.0, 0 initial bonds):
     memb_decay_factor [0.5, 1.0] x day_period [0, 800] x light_width_frac [0.50, 0.20]
     x matter_density [0.50, 0.32] x temperature [0.003, 0.006] x energy_inflow [0.55, 0.95].
     Logs full 14-monomer fractions, effective_types = 2**H_bits, flux_cleave_lysis, and light vs dark zone stats.
  2. Top-4 Deep Run (B=8: 4 continuations + 4 fresh seeds, 1,000,000 steps, p_abiotic=0.0, 200 slices).
  3. Transplantation + Dark Predator-on-Prey + Paired Heritability Suite (50,000 steps, p_abiotic=0.0).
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
    BOND_E,
    BOND_N,
    BOND_S,
    BOND_W,
    CLEAVE,
    HARV,
    MEMB,
    RAW_NUTRIENT,
    STORE,
    SYNTH,
    WIRE,
    LatticeState,
    PhysicsParams,
    init_lattice,
    make_photic_band_field,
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
def _eco_metrics_v12(matter, bonds, lit_h_arr):
    """Fast Numba CPU telemetry for all B worlds, including 14-type histograms and light/dark splits."""
    B, H, W = matter.shape
    mon_cnt = np.zeros(B, dtype=np.int64)
    bnd_cnt = np.zeros(B, dtype=np.int64)
    bmon_cnt = np.zeros(B, dtype=np.int64)
    n_cl2 = np.zeros(B, dtype=np.int64)
    n_cl4 = np.zeros(B, dtype=np.int64)
    n_cl8 = np.zeros(B, dtype=np.int64)
    max_cl = np.zeros(B, dtype=np.int64)
    h_bits = np.zeros(B, dtype=np.float64)
    type_hist_all = np.zeros((B, 14), dtype=np.int64)  # bonded monomer counts for IDs 2..15

    # Light vs Dark stats: [light_bmon, dark_bmon, light_harv, dark_harv, light_clv, dark_clv, light_sw, dark_sw]
    zone_stats = np.zeros((B, 8), dtype=np.int64)
    light_cl4 = np.zeros(B, dtype=np.int64)
    dark_cl4 = np.zeros(B, dtype=np.int64)

    visited = np.zeros((H, W), dtype=np.uint8)
    qy = np.empty(H * W, dtype=np.int32)
    qx = np.empty(H * W, dtype=np.int32)

    for b in range(B):
        visited[:, :] = 0
        lh = lit_h_arr[b]
        mc = 0; bb = 0; bmc = 0
        for y in range(H):
            is_lit = y < lh
            for x in range(W):
                mv = matter[b, y, x]
                bv = bonds[b, y, x]
                if mv >= 2:
                    mc += 1
                    if bv != 0:
                        bmc += 1
                        type_hist_all[b, mv - 2] += 1
                        if is_lit:
                            zone_stats[b, 0] += 1
                            if mv == 4: zone_stats[b, 2] += 1
                            elif mv == 9: zone_stats[b, 4] += 1
                            elif mv == 5 or mv == 6: zone_stats[b, 6] += 1
                        else:
                            zone_stats[b, 1] += 1
                            if mv == 4: zone_stats[b, 3] += 1
                            elif mv == 9: zone_stats[b, 5] += 1
                            elif mv == 5 or mv == 6: zone_stats[b, 7] += 1
                if bv != 0:
                    if bv & 1: bb += 1
                    if bv & 2: bb += 1
                    if bv & 4: bb += 1
                    if bv & 8: bb += 1
        mon_cnt[b] = mc
        bnd_cnt[b] = bb // 2
        bmon_cnt[b] = bmc

        if bmc > 0:
            ent = 0.0
            inv = 1.0 / bmc
            for k in range(14):
                c = type_hist_all[b, k]
                if c > 0:
                    p = c * inv
                    ent -= p * math.log2(p)
            h_bits[b] = ent

        c2 = 0; c4 = 0; c8 = 0; msz = 0
        lc4 = 0; dc4 = 0
        for y in range(H):
            for x in range(W):
                if visited[y, x] == 0 and bonds[b, y, x] != 0:
                    head = 0; tail = 0
                    qy[tail] = y; qx[tail] = x; tail += 1
                    visited[y, x] = 1
                    lit_cells = 0
                    while head < tail:
                        cy = qy[head]; cx = qx[head]; head += 1
                        if cy < lh:
                            lit_cells += 1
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
                    if tail >= 2: c2 += 1
                    if tail >= 4:
                        c4 += 1
                        if lit_cells * 2 >= tail:
                            lc4 += 1
                        else:
                            dc4 += 1
                    if tail >= 8: c8 += 1
                    if tail > msz: msz = tail
        n_cl2[b] = c2; n_cl4[b] = c4; n_cl8[b] = c8; max_cl[b] = msz
        light_cl4[b] = lc4; dark_cl4[b] = dc4

    return mon_cnt, bnd_cnt, bmon_cnt, n_cl2, n_cl4, n_cl8, max_cl, h_bits, type_hist_all, zone_stats, light_cl4, dark_cl4


def verify_cpu_gpu_v12() -> None:
    print("=== 0. Bit-for-Bit CPU <-> GPU Equivalence Check (TCLG v1.2, day/night + CLEAVE A/B + memb_dec=1.0) ===")
    ef = make_photic_band_field(32, 32, light_width_frac=0.25)
    params = PhysicsParams(
        temperature=0.012,
        energy_inflow=0.65,
        p_abiotic=0.0,
        affinity_bias=0.6,
        memb_decay_factor=1.0,
        day_period=40,
        light_width_frac=0.25,
    )
    s_cpu = init_lattice(4, 32, 32, seed=1212, nutrient_density=0.35, monomer_density=0.20, e_field=ef)
    s_gpu = init_lattice(4, 32, 32, seed=1212, nutrient_density=0.35, monomer_density=0.20, e_field=ef)
    runner = GPULatticeRunner(s_gpu, params)

    for _ in range(200):
        step_lattice(s_cpu, params, seed=24680)
    runner.run_steps(200, seed=24680)
    fl = runner.read_and_reset_flux()
    out = runner.to_host_state()

    assert np.array_equal(s_cpu.matter, out.matter), "matter mismatch!"
    assert np.array_equal(s_cpu.bonds, out.bonds), "bonds mismatch!"
    assert np.array_equal(s_cpu.energy, out.energy), "energy mismatch!"
    assert np.array_equal(s_cpu.meta, out.meta), "meta mismatch!"
    print(f"  PASSED: 100% bit-for-bit identical on TCLG v1.2! (test flux: synth={int(fl[:,0].sum())}, bond={int(fl[:,1].sum())}, clvA={int(fl[:,2].sum())}, clvB_lysis={int(fl[:,5].sum())})")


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
                    n_clv = sum(1 for c in cells if c[2] == CLEAVE)
                    n_harv = sum(1 for c in cells if c[2] == HARV)
                    n_memb = sum(1 for c in cells if c[2] == MEMB)
                    n_sw = sum(1 for c in cells if c[2] in (STORE, WIRE))
                    clusters.append({
                        "size": sz,
                        "n_synth": n_syn,
                        "n_cleave": n_clv,
                        "n_harv": n_harv,
                        "memb_frac": n_memb / sz,
                        "clv_frac": n_clv / sz,
                        "sw_frac": n_sw / sz,
                        "cells": cells,
                    })
    clusters.sort(key=lambda c: (c["n_synth"], c["size"]), reverse=True)
    return clusters


def main() -> None:
    if not HAS_CUDA:
        raise RuntimeError("CUDA GPU required")

    out_dir = Path("/content/phase5_out")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 0. Exact bit-for-bit verification
    verify_cpu_gpu_v12()

    # 1. Factorial 2^6 = 64-world Sweep (300,000 steps, STRICT p_abiotic=0.0)
    print("\n=== 1. Phase 5 v1.2 Factorial Sweep (B=64, 128x128, 300,000 steps, p_abiotic=0.0) ===")
    plist: list[PhysicsParams] = []
    meta_sw: list[dict] = []
    matter = np.zeros((64, GRID_H, GRID_W), dtype=np.uint8)
    e_fields = np.zeros((64, GRID_H, GRID_W), dtype=np.float32)
    lit_h_arr = np.zeros(64, dtype=np.int64)

    wid = 0
    for m_dec in (0.5, 1.0):
        for d_per in (0, 800):
            for l_frac in (0.50, 0.20):
                for m_dens in (0.50, 0.32):
                    for temp in (0.003, 0.006):
                        for inf in (0.55, 0.95):
                            p = PhysicsParams(
                                temperature=temp,
                                energy_inflow=inf,
                                affinity_bias=0.6,
                                p_abiotic=0.0,
                                memb_decay_factor=m_dec,
                                day_period=d_per,
                                light_width_frac=l_frac,
                                e_synth=4,
                                e_bond=3,
                                e_cleave=2,
                                e_cleave_ret=1,
                            )
                            plist.append(p)
                            ef = make_photic_band_field(GRID_H, GRID_W, l_frac)
                            e_fields[wid] = ef
                            lit_h_arr[wid] = max(2, min(GRID_H, int(round(GRID_H * l_frac))))
                            mon_d = round(0.22 * m_dens, 4)
                            nut_d = round(m_dens - mon_d, 4)
                            s0 = init_lattice(1, GRID_H, GRID_W, seed=50000 + wid, nutrient_density=nut_d, monomer_density=mon_d, e_field=ef)
                            matter[wid] = s0.matter[0]
                            meta_sw.append({
                                "world_id": wid, "memb_decay_factor": m_dec, "day_period": d_per,
                                "light_width_frac": l_frac, "matter_density": m_dens,
                                "temperature": temp, "energy_inflow": inf,
                            })
                            wid += 1
    assert wid == 64

    state = LatticeState(
        matter=matter,
        bonds=np.zeros((64, GRID_H, GRID_W), dtype=np.uint8),
        energy=np.zeros((64, GRID_H, GRID_W), dtype=np.uint8),
        meta=np.zeros((64, GRID_H, GRID_W), dtype=np.uint8),
        e_field=e_fields,
        step=0,
    )
    init_mass = np.sum(state.matter > 0, axis=(1, 2), dtype=np.int64)
    runner = GPULatticeRunner(state, plist)
    _eco_metrics_v12(state.matter[:1], state.bonds[:1], lit_h_arr[:1])

    sw_jsonl = out_dir / "sweep_telemetry.jsonl"
    if sw_jsonl.exists():
        sw_jsonl.unlink()

    late_sw = {b: [] for b in range(64)}
    t0_sw = time.perf_counter()
    for step_t in range(5_000, 300_001, 5_000):
        runner.run_steps(5_000, seed=525252)
        fl = runner.read_and_reset_flux()
        hst = runner.to_host_state()
        mc, bc, bmc, cl2, cl4, cl8, mcl, hb, th, zs, lc4, dc4 = _eco_metrics_v12(hst.matter, hst.bonds, lit_h_arr)

        lines = []
        for b in range(64):
            bm_i = max(1, int(bmc[b]))
            eff_t = float(2.0 ** hb[b]) if bmc[b] > 0 else 0.0
            fracs = [round(int(th[b, k]) / bm_i, 4) for k in range(14)]
            rec = {
                "step": int(hst.step),
                **meta_sw[b],
                "monomer_count": int(mc[b]),
                "bond_count": int(bc[b]),
                "bonded_monomer_fraction": round(int(bmc[b]) / max(1, int(mc[b])), 4),
                "n_clusters_ge_4": int(cl4[b]),
                "n_clusters_ge_8": int(cl8[b]),
                "max_cluster_size": int(mcl[b]),
                "h_bits": round(float(hb[b]), 4),
                "effective_types": round(eff_t, 3),
                "type_fracs": fracs,  # IDs 2..15
                "flux_synth": int(fl[b, 0]),
                "flux_bond": int(fl[b, 1]),
                "flux_cleave_bond": int(fl[b, 2]),
                "synth_born_exact": int(fl[b, 3]),
                "synth_born_err": int(fl[b, 4]),
                "flux_cleave_lysis": int(fl[b, 5]),
                "light_cl4": int(lc4[b]),
                "dark_cl4": int(dc4[b]),
                "light_bmon": int(zs[b, 0]),
                "dark_bmon": int(zs[b, 1]),
                "light_harv_frac": round(int(zs[b, 2]) / max(1, int(zs[b, 0])), 4),
                "dark_harv_frac": round(int(zs[b, 3]) / max(1, int(zs[b, 1])), 4),
                "light_clv_frac": round(int(zs[b, 4]) / max(1, int(zs[b, 0])), 4),
                "dark_clv_frac": round(int(zs[b, 5]) / max(1, int(zs[b, 1])), 4),
                "light_sw_frac": round(int(zs[b, 6]) / max(1, int(zs[b, 0])), 4),
                "dark_sw_frac": round(int(zs[b, 7]) / max(1, int(zs[b, 1])), 4),
            }
            lines.append(json.dumps(rec))
            if step_t >= 250_000:
                late_sw[b].append(rec)

        with sw_jsonl.open("a", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

        if step_t % 60_000 == 0:
            np.testing.assert_array_equal(np.sum(hst.matter > 0, axis=(1, 2), dtype=np.int64), init_mass)
            alive = int(np.sum((bc > 30) & (fl[:, 0] > 20)))
            max_eff = float(np.max(np.where(bmc > 30, 2.0 ** hb, 0.0)))
            max_lys = int(np.max(fl[:, 5]))
            print(
                f"  sweep step={step_t:6d}/300000 | elapsed={time.perf_counter()-t0_sw:5.1f}s | "
                f"alive={alive:2d}/64 | max_eff_types={max_eff:.2f} | max_lysis={max_lys:6d} | max_fSyn={int(np.max(fl[:,0])):6d}"
            )

    sw_final = runner.to_host_state()
    save_checkpoint(out_dir / "sweep_final.npz", sw_final, plist, seed=525252)

    # Select Top-4 worlds: maximize effective_types + presence of CLEAVE/STORE/WIRE (>3%),
    # guaranteeing at least one surviving memb_decay_factor=1.0 world if any exist.
    scored = []
    for b in range(64):
        rows = late_sw[b]
        bnd = float(np.mean([r["bond_count"] for r in rows]))
        fs = float(np.mean([r["flux_synth"] for r in rows]))
        eff = float(np.mean([r["effective_types"] for r in rows]))
        clv_f = float(np.mean([r["type_fracs"][7] for r in rows]))   # CLEAVE = ID 9 -> idx 7
        sw_f = float(np.mean([r["type_fracs"][3] + r["type_fracs"][4] for r in rows]))  # WIRE+STORE
        non4_f = float(np.mean([1.0 - (r["type_fracs"][0] + r["type_fracs"][2] + r["type_fracs"][5] + r["type_fracs"][6]) for r in rows]))
        lys = float(np.mean([r["flux_cleave_lysis"] for r in rows]))
        if bnd > 50 and fs > 50:
            sc = eff * (1.0 + 3.0 * non4_f + 2.0 * clv_f + 2.0 * sw_f) * math.log1p(fs)
        else:
            sc = 0.0
        scored.append((sc, b, eff, bnd, fs, clv_f, sw_f, non4_f, lys))
    scored.sort(reverse=True)

    top4_ids: list[int] = []
    # Guarantee at least one memb_decay_factor=1.0 survivor if available
    m1_cands = [x for x in scored if x[0] > 0 and plist[x[1]].memb_decay_factor == 1.0]
    if m1_cands:
        top4_ids.append(m1_cands[0][1])
    for x in scored:
        if x[1] not in top4_ids and x[0] > 0:
            top4_ids.append(x[1])
        if len(top4_ids) == 4:
            break
    while len(top4_ids) < 4:
        for x in scored:
            if x[1] not in top4_ids:
                top4_ids.append(x[1])
                break

    print(f"\nSelected Top-4 worlds for 1M Deep Run: {top4_ids}")
    for wid in top4_ids:
        row = [x for x in scored if x[1] == wid][0]
        m = meta_sw[wid]
        print(
            f"  W#{wid:2d}: m_dec={m['memb_decay_factor']} day={m['day_period']} lw={m['light_width_frac']} "
            f"dens={m['matter_density']} T={m['temperature']} inf={m['energy_inflow']} | "
            f"eff_types={row[2]:.2f} bnd={row[3]:.0f} fSyn={row[4]:.0f} clv={100*row[5]:.1f}% sw={100*row[6]:.1f}% non4={100*row[7]:.1f}% lys={row[8]:.0f}"
        )

    # 2. Deep Run (B=8: 4 CONT + 4 FRESH, 1,000,000 steps, STRICT p_abiotic=0.0)
    print("\n=== 2. Phase 5 Deep Run (B=8, 128x128, 1,000,000 steps, STRICT p_abiotic=0.0) ===")
    dm = np.zeros((8, GRID_H, GRID_W), dtype=np.uint8)
    db = np.zeros((8, GRID_H, GRID_W), dtype=np.uint8)
    de = np.zeros((8, GRID_H, GRID_W), dtype=np.uint8)
    dme = np.zeros((8, GRID_H, GRID_W), dtype=np.uint8)
    def_arr = np.zeros((8, GRID_H, GRID_W), dtype=np.float32)
    dlit = np.zeros(8, dtype=np.int64)
    d_params: list[PhysicsParams] = []
    d_labels: list[str] = []

    for i, wid in enumerate(top4_ids):
        dm[i] = sw_final.matter[wid]
        db[i] = sw_final.bonds[wid]
        de[i] = sw_final.energy[wid]
        dme[i] = sw_final.meta[wid]
        def_arr[i] = e_fields[wid]
        dlit[i] = lit_h_arr[wid]
        d_params.append(plist[wid])
        d_labels.append(f"CONT_W{wid}")

    for i, wid in enumerate(top4_ids):
        m_dens = meta_sw[wid]["matter_density"]
        mon_d = round(0.22 * m_dens, 4)
        nut_d = round(m_dens - mon_d, 4)
        s_fr = init_lattice(1, GRID_H, GRID_W, seed=66000 + i, nutrient_density=nut_d, monomer_density=mon_d, e_field=e_fields[wid])
        dm[4 + i] = s_fr.matter[0]
        def_arr[4 + i] = e_fields[wid]
        dlit[4 + i] = lit_h_arr[wid]
        d_params.append(plist[wid])
        d_labels.append(f"FRESH_W{wid}")

    d_state = LatticeState(dm, db, de, dme, def_arr, 0)
    d_init_mass = np.sum(d_state.matter > 0, axis=(1, 2), dtype=np.int64)
    d_runner = GPULatticeRunner(d_state, d_params)

    slices_m = np.empty((200, 8, GRID_H, GRID_W), dtype=np.uint8)
    slices_b = np.empty((200, 8, GRID_H, GRID_W), dtype=np.uint8)
    deep_jsonl = out_dir / "phase5_deep_telemetry.jsonl"
    if deep_jsonl.exists():
        deep_jsonl.unlink()

    t0_dp = time.perf_counter()
    for s_idx in range(200):
        d_runner.run_steps(5_000, seed=616161)
        fl = d_runner.read_and_reset_flux()
        hst = d_runner.to_host_state()
        slices_m[s_idx] = hst.matter
        slices_b[s_idx] = hst.bonds

        mc, bc, bmc, cl2, cl4, cl8, mcl, hb, th, zs, lc4, dc4 = _eco_metrics_v12(hst.matter, hst.bonds, dlit)
        lines = []
        for b in range(8):
            p = d_params[b]
            bm_i = max(1, int(bmc[b]))
            eff_t = float(2.0 ** hb[b]) if bmc[b] > 0 else 0.0
            lines.append(json.dumps({
                "step": int(hst.step),
                "slot": b,
                "label": d_labels[b],
                "memb_decay_factor": p.memb_decay_factor,
                "day_period": p.day_period,
                "light_width_frac": p.light_width_frac,
                "temperature": p.temperature,
                "energy_inflow": p.energy_inflow,
                "monomer_count": int(mc[b]),
                "bond_count": int(bc[b]),
                "bonded_monomer_fraction": round(int(bmc[b]) / max(1, int(mc[b])), 4),
                "n_clusters_ge_4": int(cl4[b]),
                "n_clusters_ge_8": int(cl8[b]),
                "max_cluster_size": int(mcl[b]),
                "h_bits": round(float(hb[b]), 4),
                "effective_types": round(eff_t, 3),
                "type_fracs": [round(int(th[b, k]) / bm_i, 4) for k in range(14)],
                "flux_synth": int(fl[b, 0]),
                "flux_bond": int(fl[b, 1]),
                "flux_cleave_bond": int(fl[b, 2]),
                "synth_born_exact": int(fl[b, 3]),
                "synth_born_err": int(fl[b, 4]),
                "flux_cleave_lysis": int(fl[b, 5]),
                "light_cl4": int(lc4[b]),
                "dark_cl4": int(dc4[b]),
                "light_clv_frac": round(int(zs[b, 4]) / max(1, int(zs[b, 0])), 4),
                "dark_clv_frac": round(int(zs[b, 5]) / max(1, int(zs[b, 1])), 4),
                "light_harv_frac": round(int(zs[b, 2]) / max(1, int(zs[b, 0])), 4),
                "dark_harv_frac": round(int(zs[b, 3]) / max(1, int(zs[b, 1])), 4),
            }))
        with deep_jsonl.open("a", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

        if hst.step % 250_000 == 0:
            np.testing.assert_array_equal(np.sum(hst.matter > 0, axis=(1, 2), dtype=np.int64), d_init_mass)
            effs = [round(float(2.0 ** hb[b]) if bmc[b] > 0 else 0.0, 2) for b in range(4)]
            print(
                f"  deep step={hst.step:7d}/1000000 | elapsed={time.perf_counter()-t0_dp:5.1f}s | "
                f"CONT bnd={bc[:4].tolist()} effT={effs} lys={fl[:4,5].tolist()} | FRESH bnd={bc[4:].tolist()}"
            )

    d_final = d_runner.to_host_state()
    save_checkpoint(out_dir / "phase5_deep_final.npz", d_final, d_params, seed=616161)
    np.savez_compressed(out_dir / "phase5_slices_0_7.npz", matter=slices_m, bonds=slices_b)

    # 3. Transplantation + Dark Predator-on-Prey + Paired Heritability Suite (50,000 steps)
    print("\n=== 3. Phase 5 Transplantation, Dark Predator & Heritability Suite (50,000 steps, p_abiotic=0.0) ===")
    pool_syn = []
    pool_clv = []
    pool_ctrl = []
    for s in range(8):
        cls = extract_clusters(d_final.matter[s], d_final.bonds[s], 4, 40)
        for c in cls:
            if c["n_synth"] >= 1:
                pool_syn.append((s, d_labels[s], d_params[s], c))
                if c["n_cleave"] >= 1:
                    pool_clv.append((s, d_labels[s], d_params[s], c))
            else:
                pool_ctrl.append((s, d_labels[s], d_params[s], c))

    pool_syn.sort(key=lambda x: (x[3]["n_synth"], x[3]["size"]), reverse=True)
    pool_clv.sort(key=lambda x: (x[3]["n_cleave"], x[3]["n_synth"], x[3]["size"]), reverse=True)
    pool_ctrl.sort(key=lambda x: x[3]["size"], reverse=True)
    print(f"  Donors: with_SYNTH={len(pool_syn)}, with_CLEAVE+SYNTH={len(pool_clv)}, no_SYNTH={len(pool_ctrl)}")

    jobs = []
    for s, lbl, p, c in pool_syn[:10]:
        jobs.append({"group": "WITH_SYNTH", "donor_label": lbl, "params": p, "cluster": c, "dark_prey": False})
    for s, lbl, p, c in pool_ctrl[:6]:
        jobs.append({"group": "NO_SYNTH_CONTROL", "donor_label": lbl, "params": p, "cluster": c, "dark_prey": False})
    for s, lbl, p, c in pool_clv[:6]:
        # Dark predator test: pitch-black lattice seeded with 35% inert prey monomers (WIRE) + 10% RAW_NUTRIENT
        jobs.append({"group": "DARK_PREDATOR", "donor_label": lbl, "params": replace(p, energy_inflow=0.0, day_period=0), "cluster": c, "dark_prey": True})

    # Paired Heritability: Donor A (highest HARV+MEMB) vs Donor B (highest CLEAVE+SW or lowest MEMB)
    if len(pool_syn) >= 2:
        by_niche = sorted(pool_syn, key=lambda x: (x[3]["clv_frac"] + x[3]["sw_frac"] - x[3]["memb_frac"]), reverse=True)
        da = by_niche[0]   # Predator/control-enriched
        db_d = by_niche[-1] # Autotroph/MEMB-enriched
        shared_p = d_params[0]
        for rep in range(4):
            jobs.append({"group": "HERIT_A_PRED_OR_LOWM", "donor_label": f"{da[1]}_r{rep}", "params": shared_p, "cluster": da[3], "dark_prey": False})
        for rep in range(4):
            jobs.append({"group": "HERIT_B_AUTO_HIGHM", "donor_label": f"{db_d[1]}_r{rep}", "params": shared_p, "cluster": db_d[3], "dark_prey": False})

    n_jobs = len(jobs)
    if n_jobs > 0:
        rng = np.random.default_rng(888222)
        tm = np.zeros((n_jobs, GRID_H, GRID_W), dtype=np.uint8)
        tb = np.zeros((n_jobs, GRID_H, GRID_W), dtype=np.uint8)
        te = np.zeros((n_jobs, GRID_H, GRID_W), dtype=np.uint8)
        tme = np.zeros((n_jobs, GRID_H, GRID_W), dtype=np.uint8)
        tef = np.zeros((n_jobs, GRID_H, GRID_W), dtype=np.float32)
        tlit = np.zeros(n_jobs, dtype=np.int64)

        for j, job in enumerate(jobs):
            p = job["params"]
            if job["dark_prey"]:
                u = rng.random((GRID_H, GRID_W))
                tm[j, u < 0.35] = WIRE
                tm[j, (u >= 0.35) & (u < 0.45)] = RAW_NUTRIENT
                tef[j] = 0.0
                tlit[j] = 0
            else:
                tm[j, rng.random((GRID_H, GRID_W)) < 0.43] = RAW_NUTRIENT
                tef[j] = make_photic_band_field(GRID_H, GRID_W, p.light_width_frac)
                tlit[j] = max(2, min(GRID_H, int(round(GRID_H * p.light_width_frac))))

            cells = job["cluster"]["cells"]
            cy0 = int(round(np.mean([c[0] for c in cells])))
            cx0 = int(round(np.mean([c[1] for c in cells])))
            # Place inside lit band (y=lit_h//2, x=64)
            target_y = (int(tlit[j]) // 2) if tlit[j] > 0 else 64
            for ry, rx, mv, bv in cells:
                ty = (target_y + ry - cy0) % GRID_H
                tx = (64 + rx - cx0) % GRID_W
                tm[j, ty, tx] = mv
                tb[j, ty, tx] = bv
                te[j, ty, tx] = 6

        t_state = LatticeState(tm, tb, te, tme, tef, 0)
        t_runner = GPULatticeRunner(t_state, [j["params"] for j in jobs])
        sample_steps = [0, 10_000, 20_000, 50_000]
        hist = []

        def snap_t(st, fl):
            mc, bc, bmc, cl2, cl4, cl8, mcl, hb, th, zs, lc4, dc4 = _eco_metrics_v12(st.matter, st.bonds, tlit)
            arr = []
            for j in range(n_jobs):
                arr.append({
                    "job_id": j,
                    "monomers": int(mc[j]),
                    "bonds": int(bc[j]),
                    "synth": int(np.sum(st.matter[j] == SYNTH)),
                    "cleave": int(np.sum(st.matter[j] == CLEAVE)),
                    "n_cl_ge_2": int(cl2[j]),
                    "n_cl_ge_4": int(cl4[j]),
                    "flux_synth": int(fl[j, 0]),
                    "flux_cleave_lysis": int(fl[j, 5]),
                    "synth_born_exact": int(fl[j, 3]),
                    "type_counts": [int(np.sum(st.matter[j] == t_id)) for t_id in range(2, 16)],
                })
            return {"step": int(st.step), "jobs": arr}

        hist.append(snap_t(t_state, np.zeros((n_jobs, 6), dtype=np.int64)))
        prev = 0
        for tgt in sample_steps[1:]:
            t_runner.run_steps(tgt - prev, seed=909090)
            fl = t_runner.read_and_reset_flux()
            hist.append(snap_t(t_runner.to_host_state(), fl))
            prev = tgt

        jmeta = [{
            "job_id": j,
            "group": job["group"],
            "donor_label": job["donor_label"],
            "init_size": job["cluster"]["size"],
            "init_synth": job["cluster"]["n_synth"],
            "init_cleave": job["cluster"]["n_cleave"],
            "init_memb_frac": round(job["cluster"]["memb_frac"], 4),
            "init_clv_frac": round(job["cluster"]["clv_frac"], 4),
        } for j, job in enumerate(jobs)]
        (out_dir / "phase5_transplants.json").write_text(json.dumps({"jobs_meta": jmeta, "history": hist}), encoding="utf-8")
        print(f"  Transplantation & Dark Predator suite complete ({n_jobs} jobs x 50k steps)!")

    print("\nALL PHASE 5 v1.2 GPU EXPERIMENTS COMPLETE!")


if __name__ == "__main__":
    main()
