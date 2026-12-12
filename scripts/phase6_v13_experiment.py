"""Phase 6 (TCLG v1.3): Zero-Leak Energy & Trophic Niche Experiment on Colab T4 (STRICT p_abiotic=0.0).

Executes in one continuous T4 session:
  0. Bit-for-bit CPU <-> GPU equivalence on TCLG v1.3 (E_max_std=6 / STORE=15, bg=0, day/night, 2 bands).
  1. Factorial 64-world Sweep (B=64, 128x128, 300,000 steps, p_abiotic=0.0, 0 initial bonds):
     bg_inflow_ratio [0.0, 0.01] x day_period [0, 500, 1000, 2000] x n_light_bands [1, 2]
     x temperature [0.0025, 0.005] x energy_inflow [0.65, 1.00].
     Logs 14-monomer fractions, day vs night flux_synth, lysis, and LIGHT / TWILIGHT / DARK stats.
  2. Top-4 Deep Run (B=8: 4 CONT + 4 FRESH, 1,000,000 steps, STRICT p_abiotic=0.0, 200 slices).
  3. Sterile Transplantation + Live Predator-Prey Trophic Arena (50,000 steps, p_abiotic=0.0).
"""

from __future__ import annotations

from collections import deque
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
    make_photic_bands_field,
    make_zone_map,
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
def _zonal_metrics_v13(matter, bonds, zone_maps):
    """Fast Numba CPU telemetry with 14-type histograms and 3-zone (LIGHT/TWILIGHT/DARK) splits."""
    B, H, W = matter.shape
    mon_cnt = np.zeros(B, dtype=np.int64)
    bnd_cnt = np.zeros(B, dtype=np.int64)
    bmon_cnt = np.zeros(B, dtype=np.int64)
    n_cl2 = np.zeros(B, dtype=np.int64)
    n_cl4 = np.zeros(B, dtype=np.int64)
    n_cl8 = np.zeros(B, dtype=np.int64)
    max_cl = np.zeros(B, dtype=np.int64)
    h_bits = np.zeros(B, dtype=np.float64)
    type_hist = np.zeros((B, 14), dtype=np.int64)

    # Per-zone (0=LIGHT, 1=TWILIGHT, 2=DARK): [bmon, harv, cleave, store, cl4]
    z_bmon = np.zeros((B, 3), dtype=np.int64)
    z_harv = np.zeros((B, 3), dtype=np.int64)
    z_clv = np.zeros((B, 3), dtype=np.int64)
    z_stor = np.zeros((B, 3), dtype=np.int64)
    z_cl4 = np.zeros((B, 3), dtype=np.int64)

    visited = np.zeros((H, W), dtype=np.uint8)
    qy = np.empty(H * W, dtype=np.int32)
    qx = np.empty(H * W, dtype=np.int32)

    for b in range(B):
        visited[:, :] = 0
        mc = 0; bb = 0; bmc = 0
        for y in range(H):
            for x in range(W):
                mv = matter[b, y, x]
                bv = bonds[b, y, x]
                z = zone_maps[b, y, x]
                if mv >= 2:
                    mc += 1
                    if bv != 0:
                        bmc += 1
                        type_hist[b, mv - 2] += 1
                        z_bmon[b, z] += 1
                        if mv == 4: z_harv[b, z] += 1
                        elif mv == 9: z_clv[b, z] += 1
                        elif mv == 6: z_stor[b, z] += 1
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
                c = type_hist[b, k]
                if c > 0:
                    p = c * inv
                    ent -= p * math.log2(p)
            h_bits[b] = ent

        c2 = 0; c4 = 0; c8 = 0; msz = 0
        for y in range(H):
            for x in range(W):
                if visited[y, x] == 0 and bonds[b, y, x] != 0:
                    head = 0; tail = 0
                    qy[tail] = y; qx[tail] = x; tail += 1
                    visited[y, x] = 1
                    zc0 = 0; zc1 = 0; zc2 = 0
                    while head < tail:
                        cy = qy[head]; cx = qx[head]; head += 1
                        cz = zone_maps[b, cy, cx]
                        if cz == 0: zc0 += 1
                        elif cz == 1: zc1 += 1
                        else: zc2 += 1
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
                        if zc0 >= zc1 and zc0 >= zc2: z_cl4[b, 0] += 1
                        elif zc1 >= zc2: z_cl4[b, 1] += 1
                        else: z_cl4[b, 2] += 1
                    if tail >= 8: c8 += 1
                    if tail > msz: msz = tail
        n_cl2[b] = c2; n_cl4[b] = c4; n_cl8[b] = c8; max_cl[b] = msz

    return mon_cnt, bnd_cnt, bmon_cnt, n_cl2, n_cl4, n_cl8, max_cl, h_bits, type_hist, z_bmon, z_harv, z_clv, z_stor, z_cl4


def verify_cpu_gpu_v13() -> None:
    print("=== 0. Bit-for-Bit CPU <-> GPU Equivalence Check (TCLG v1.3, E_max=6/15, bg=0, day/night, 2 bands) ===")
    ef = make_photic_bands_field(32, 32, light_width_frac=0.30, n_light_bands=2)
    params = PhysicsParams(
        temperature=0.008,
        energy_inflow=0.85,
        bg_inflow_ratio=0.0,
        p_abiotic=0.0,
        affinity_bias=0.6,
        memb_decay_factor=1.0,
        day_period=60,
        light_width_frac=0.30,
        n_light_bands=2,
    )
    s_cpu = init_lattice(4, 32, 32, seed=1313, nutrient_density=0.32, monomer_density=0.20, e_field=ef)
    s_gpu = init_lattice(4, 32, 32, seed=1313, nutrient_density=0.32, monomer_density=0.20, e_field=ef)
    runner = GPULatticeRunner(s_gpu, params)

    for _ in range(200):
        step_lattice(s_cpu, params, seed=31313)
    runner.run_steps(200, seed=31313)
    fl = runner.read_and_reset_flux()
    out = runner.to_host_state()

    assert np.array_equal(s_cpu.matter, out.matter), "matter mismatch!"
    assert np.array_equal(s_cpu.bonds, out.bonds), "bonds mismatch!"
    assert np.array_equal(s_cpu.energy, out.energy), "energy mismatch!"
    assert np.array_equal(s_cpu.meta, out.meta), "meta mismatch!"
    print(f"  PASSED: 100% bit-for-bit identical on TCLG v1.3! (flux: synth={int(fl[:,0].sum())}, night_synth={int(fl[:,6].sum())}, lysis={int(fl[:,5].sum())})")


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
                        "n_cleave": sum(1 for c in cells if c[2] == CLEAVE),
                        "n_store": sum(1 for c in cells if c[2] == STORE),
                        "n_memb": sum(1 for c in cells if c[2] == MEMB),
                        "cells": cells,
                    })
    clusters.sort(key=lambda c: (c["n_synth"], c["size"]), reverse=True)
    return clusters


def main() -> None:
    if not HAS_CUDA:
        raise RuntimeError("CUDA GPU required")

    out_dir = Path("/content/phase6_out")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 0. Exact bit-for-bit verification
    verify_cpu_gpu_v13()

    # 1. Factorial 64-world Sweep (300,000 steps, STRICT p_abiotic=0.0, 0 initial bonds)
    print("\n=== 1. Phase 6 v1.3 Factorial Sweep (B=64, 128x128, 300,000 steps, STRICT p_abiotic=0.0) ===")
    plist: list[PhysicsParams] = []
    meta_sw: list[dict] = []
    matter = np.zeros((64, GRID_H, GRID_W), dtype=np.uint8)
    e_fields = np.zeros((64, GRID_H, GRID_W), dtype=np.float32)
    z_maps = np.zeros((64, GRID_H, GRID_W), dtype=np.uint8)

    wid = 0
    for bg in (0.0, 0.01):
        for d_per in (0, 500, 1000, 2000):
            for n_b in (1, 2):
                for temp in (0.0025, 0.005):
                    for inf in (0.65, 1.00):
                        p = PhysicsParams(
                            temperature=temp,
                            energy_inflow=inf,
                            bg_inflow_ratio=bg,
                            affinity_bias=0.6,
                            p_abiotic=0.0,
                            memb_decay_factor=1.0,
                            day_period=d_per,
                            light_width_frac=0.30,
                            n_light_bands=n_b,
                            e_synth=4, e_bond=3, e_cleave=2, e_cleave_ret=1,
                        )
                        plist.append(p)
                        ef = make_photic_bands_field(GRID_H, GRID_W, 0.30, n_b)
                        e_fields[wid] = ef
                        z_maps[wid] = make_zone_map(ef, twilight_width=8)
                        s0 = init_lattice(1, GRID_H, GRID_W, seed=60000 + wid, nutrient_density=0.32, monomer_density=0.10, e_field=ef)
                        matter[wid] = s0.matter[0]
                        meta_sw.append({
                            "world_id": wid, "bg_inflow_ratio": bg, "day_period": d_per,
                            "n_light_bands": n_b, "temperature": temp, "energy_inflow": inf,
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
    _zonal_metrics_v13(state.matter[:1], state.bonds[:1], z_maps[:1])

    sw_jsonl = out_dir / "sweep_telemetry.jsonl"
    if sw_jsonl.exists():
        sw_jsonl.unlink()

    late_sw = {b: [] for b in range(64)}
    t0_sw = time.perf_counter()
    for step_t in range(5_000, 300_001, 5_000):
        runner.run_steps(5_000, seed=626262)
        fl = runner.read_and_reset_flux()
        hst = runner.to_host_state()
        mc, bc, bmc, cl2, cl4, cl8, mcl, hb, th, zb, zh, zc, zs, zc4 = _zonal_metrics_v13(hst.matter, hst.bonds, z_maps)

        lines = []
        for b in range(64):
            bm_i = max(1, int(bmc[b]))
            eff_t = float(2.0 ** hb[b]) if bmc[b] > 0 else 0.0
            fracs = [round(int(th[b, k]) / bm_i, 4) for k in range(14)]
            fs_tot = int(fl[b, 0]); fs_nt = int(fl[b, 6])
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
                "type_fracs": fracs,
                "flux_synth": fs_tot,
                "flux_synth_day": fs_tot - fs_nt,
                "flux_synth_night": fs_nt,
                "flux_bond": int(fl[b, 1]),
                "flux_cleave_bond": int(fl[b, 2]),
                "synth_born_exact": int(fl[b, 3]),
                "synth_born_err": int(fl[b, 4]),
                "flux_cleave_lysis": int(fl[b, 5]),
                "cl4_zones": [int(zc4[b, 0]), int(zc4[b, 1]), int(zc4[b, 2])],
                "harv_zones": [round(int(zh[b, z]) / max(1, int(zb[b, z])), 4) for z in range(3)],
                "clv_zones": [round(int(zc[b, z]) / max(1, int(zb[b, z])), 4) for z in range(3)],
                "store_zones": [round(int(zs[b, z]) / max(1, int(zb[b, z])), 4) for z in range(3)],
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
            max_harv = float(np.max(th[:, 2] / np.maximum(1, bmc)))
            max_stor = float(np.max(th[:, 4] / np.maximum(1, bmc)))
            print(
                f"  sweep step={step_t:6d}/300000 | elapsed={time.perf_counter()-t0_sw:5.1f}s | "
                f"alive={alive:2d}/64 | max_eff={max_eff:.2f} | max_HARV={100*max_harv:4.1f}% | "
                f"max_STORE={100*max_stor:4.1f}% | max_nightSyn={int(np.max(fl[:,6])):5d}"
            )

    sw_final = runner.to_host_state()
    save_checkpoint(out_dir / "sweep_final.npz", sw_final, plist, seed=626262)

    # Select Top-4 worlds (priority: bg_inflow_ratio==0.0, max effective_types, HARV>0 + >=2 of {MEMB,CLVE,STOR,WIRE})
    scored = []
    for b in range(64):
        rows = late_sw[b]
        bnd = float(np.mean([r["bond_count"] for r in rows]))
        fs = float(np.mean([r["flux_synth"] for r in rows]))
        eff = float(np.mean([r["effective_types"] for r in rows]))
        tf = np.mean([r["type_fracs"] for r in rows], axis=0)
        harv_f = float(tf[2])
        aux_cnt = sum(1 for idx in (0, 3, 4, 7) if tf[idx] >= 0.02)  # MEMB, WIRE, STORE, CLEAVE
        bg0_bonus = 2.0 if plist[b].bg_inflow_ratio == 0.0 else 1.0
        if bnd > 30 and fs > 20 and harv_f > 0.02:
            sc = bg0_bonus * eff * (1.0 + 0.5 * aux_cnt + 2.0 * float(tf[4] + tf[7])) * math.log1p(fs)
        else:
            sc = 0.001 * eff if bnd > 10 else 0.0
        scored.append((sc, b, eff, bnd, fs, harv_f, float(tf[0]), float(tf[4]), float(tf[7])))
    scored.sort(reverse=True)
    top4_ids = [x[1] for x in scored[:4]]

    print(f"\nSelected Top-4 worlds for 1M Deep Run: {top4_ids}")
    for wid in top4_ids:
        row = [x for x in scored if x[1] == wid][0]
        m = meta_sw[wid]
        print(
            f"  W#{wid:2d}: bg={m['bg_inflow_ratio']} day={m['day_period']} bands={m['n_light_bands']} "
            f"T={m['temperature']} inf={m['energy_inflow']} | eff={row[2]:.2f} bnd={row[3]:.0f} fSyn={row[4]:.0f} "
            f"HARV={100*row[5]:.1f}% MEMB={100*row[6]:.1f}% STOR={100*row[7]:.1f}% CLVE={100*row[8]:.1f}%"
        )

    # 2. Deep Run (B=8: 4 CONT + 4 FRESH, 1,000,000 steps, STRICT p_abiotic=0.0)
    print("\n=== 2. Phase 6 Deep Run (B=8, 128x128, 1,000,000 steps, STRICT p_abiotic=0.0) ===")
    dm = np.zeros((8, GRID_H, GRID_W), dtype=np.uint8)
    db = np.zeros((8, GRID_H, GRID_W), dtype=np.uint8)
    de = np.zeros((8, GRID_H, GRID_W), dtype=np.uint8)
    dme = np.zeros((8, GRID_H, GRID_W), dtype=np.uint8)
    def_arr = np.zeros((8, GRID_H, GRID_W), dtype=np.float32)
    dzm = np.zeros((8, GRID_H, GRID_W), dtype=np.uint8)
    d_params: list[PhysicsParams] = []
    d_labels: list[str] = []

    for i, wid in enumerate(top4_ids):
        dm[i] = sw_final.matter[wid]; db[i] = sw_final.bonds[wid]
        de[i] = sw_final.energy[wid]; dme[i] = sw_final.meta[wid]
        def_arr[i] = e_fields[wid]; dzm[i] = z_maps[wid]
        d_params.append(plist[wid]); d_labels.append(f"CONT_W{wid}")

    for i, wid in enumerate(top4_ids):
        s_fr = init_lattice(1, GRID_H, GRID_W, seed=77000 + i, nutrient_density=0.32, monomer_density=0.10, e_field=e_fields[wid])
        dm[4 + i] = s_fr.matter[0]; def_arr[4 + i] = e_fields[wid]; dzm[4 + i] = z_maps[wid]
        d_params.append(plist[wid]); d_labels.append(f"FRESH_W{wid}")

    d_state = LatticeState(dm, db, de, dme, def_arr, 0)
    d_init_mass = np.sum(d_state.matter > 0, axis=(1, 2), dtype=np.int64)
    d_runner = GPULatticeRunner(d_state, d_params)

    slices_m = np.empty((200, 8, GRID_H, GRID_W), dtype=np.uint8)
    slices_b = np.empty((200, 8, GRID_H, GRID_W), dtype=np.uint8)
    deep_jsonl = out_dir / "phase6_deep_telemetry.jsonl"
    if deep_jsonl.exists():
        deep_jsonl.unlink()

    t0_dp = time.perf_counter()
    for s_idx in range(200):
        d_runner.run_steps(5_000, seed=717171)
        fl = d_runner.read_and_reset_flux()
        hst = d_runner.to_host_state()
        slices_m[s_idx] = hst.matter; slices_b[s_idx] = hst.bonds
        mc, bc, bmc, cl2, cl4, cl8, mcl, hb, th, zb, zh, zc, zs, zc4 = _zonal_metrics_v13(hst.matter, hst.bonds, dzm)

        lines = []
        for b in range(8):
            p = d_params[b]
            bm_i = max(1, int(bmc[b]))
            eff_t = float(2.0 ** hb[b]) if bmc[b] > 0 else 0.0
            fs_tot = int(fl[b, 0]); fs_nt = int(fl[b, 6])
            lines.append(json.dumps({
                "step": int(hst.step), "slot": b, "label": d_labels[b],
                "bg_inflow_ratio": p.bg_inflow_ratio, "day_period": p.day_period,
                "n_light_bands": p.n_light_bands, "temperature": p.temperature, "energy_inflow": p.energy_inflow,
                "monomer_count": int(mc[b]), "bond_count": int(bc[b]),
                "n_clusters_ge_4": int(cl4[b]), "n_clusters_ge_8": int(cl8[b]),
                "effective_types": round(eff_t, 3),
                "type_fracs": [round(int(th[b, k]) / bm_i, 4) for k in range(14)],
                "flux_synth": fs_tot, "flux_synth_day": fs_tot - fs_nt, "flux_synth_night": fs_nt,
                "flux_bond": int(fl[b, 1]), "flux_cleave_bond": int(fl[b, 2]),
                "flux_cleave_lysis": int(fl[b, 5]),
                "cl4_zones": [int(zc4[b, 0]), int(zc4[b, 1]), int(zc4[b, 2])],
                "harv_zones": [round(int(zh[b, z]) / max(1, int(zb[b, z])), 4) for z in range(3)],
                "clv_zones": [round(int(zc[b, z]) / max(1, int(zb[b, z])), 4) for z in range(3)],
                "store_zones": [round(int(zs[b, z]) / max(1, int(zb[b, z])), 4) for z in range(3)],
            }))
        with deep_jsonl.open("a", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

        if hst.step % 250_000 == 0:
            np.testing.assert_array_equal(np.sum(hst.matter > 0, axis=(1, 2), dtype=np.int64), d_init_mass)
            effs = [round(float(2.0 ** hb[b]) if bmc[b] > 0 else 0.0, 2) for b in range(4)]
            print(
                f"  deep step={hst.step:7d}/1000000 | elapsed={time.perf_counter()-t0_dp:5.1f}s | "
                f"CONT bnd={bc[:4].tolist()} effT={effs} ntSyn={fl[:4,6].tolist()} | FRESH bnd={bc[4:].tolist()}"
            )

    d_final = d_runner.to_host_state()
    save_checkpoint(out_dir / "phase6_deep_final.npz", d_final, d_params, seed=717171)
    np.savez_compressed(out_dir / "phase6_slices_0_7.npz", matter=slices_m, bonds=slices_b)

    # 3. Sterile Transplantation + Live Predator-Prey Trophic Arena (50,000 steps, p_abiotic=0.0)
    print("\n=== 3. Phase 6 Sterile Transplantation + Live Predator-Prey Trophic Arena (50,000 steps) ===")
    pool_auto = []
    pool_clv = []
    pool_ctrl = []
    for s in range(8):
        cls = extract_clusters(d_final.matter[s], d_final.bonds[s], 4, 40)
        for c in cls:
            if c["n_synth"] >= 1 and c["n_harv"] >= 1:
                pool_auto.append((s, d_labels[s], d_params[s], c))
            if c["n_synth"] >= 1 and c["n_cleave"] >= 1:
                pool_clv.append((s, d_labels[s], d_params[s], c))
            if c["n_synth"] == 0:
                pool_ctrl.append((s, d_labels[s], d_params[s], c))

    pool_auto.sort(key=lambda x: (x[3]["n_synth"] + x[3]["n_harv"], x[3]["size"]), reverse=True)
    pool_clv.sort(key=lambda x: (x[3]["n_cleave"], x[3]["n_synth"], x[3]["size"]), reverse=True)
    pool_ctrl.sort(key=lambda x: x[3]["size"], reverse=True)
    print(f"  Donors: autotrophs={len(pool_auto)}, cleave+synth={len(pool_clv)}, no_synth={len(pool_ctrl)}")

    jobs = []
    for s, lbl, p, c in pool_auto[:10]:
        jobs.append({"group": "WITH_SYNTH_AUTO", "label": lbl, "params": p, "cluster": c, "pred": None})
    for s, lbl, p, c in pool_ctrl[:6]:
        jobs.append({"group": "NO_SYNTH_CONTROL", "label": lbl, "params": p, "cluster": c, "pred": None})

    # Live Predator-Prey Trophic Arenas (8 replicates):
    # Place evolved autotrophs inside 2 light bands (x=10 and x=74) + evolved CLEAVE cluster on twilight border (x=21 and x=85)!
    if pool_auto and pool_clv:
        live_p = PhysicsParams(
            temperature=0.0025, energy_inflow=0.90, bg_inflow_ratio=0.0, p_abiotic=0.0,
            affinity_bias=0.6, memb_decay_factor=1.0, day_period=0, light_width_frac=0.30, n_light_bands=2,
        )
        for rep in range(8):
            a_don = pool_auto[rep % len(pool_auto)]
            c_don = pool_clv[rep % len(pool_clv)]
            jobs.append({"group": "LIVE_TROPHIC_ARENA", "label": f"{a_don[1]}+{c_don[1]}_r{rep}", "params": live_p, "cluster": a_don[3], "pred": c_don[3]})

    n_jobs = len(jobs)
    if n_jobs > 0:
        rng = np.random.default_rng(131313)
        tm = np.zeros((n_jobs, GRID_H, GRID_W), dtype=np.uint8)
        tb = np.zeros((n_jobs, GRID_H, GRID_W), dtype=np.uint8)
        te = np.zeros((n_jobs, GRID_H, GRID_W), dtype=np.uint8)
        tme = np.zeros((n_jobs, GRID_H, GRID_W), dtype=np.uint8)
        tef = np.zeros((n_jobs, GRID_H, GRID_W), dtype=np.float32)
        tzm = np.zeros((n_jobs, GRID_H, GRID_W), dtype=np.uint8)

        def implant(j_idx, cells, cy_t, cx_t):
            cy0 = int(round(np.mean([c[0] for c in cells])))
            cx0 = int(round(np.mean([c[1] for c in cells])))
            for ry, rx, mv, bv in cells:
                ty = (cy_t + ry - cy0) % GRID_H
                tx = (cx_t + rx - cx0) % GRID_W
                tm[j_idx, ty, tx] = mv
                tb[j_idx, ty, tx] = bv
                te[j_idx, ty, tx] = 5

        for j, job in enumerate(jobs):
            p = job["params"]
            tm[j, rng.random((GRID_H, GRID_W)) < 0.42] = RAW_NUTRIENT
            tef[j] = make_photic_bands_field(GRID_H, GRID_W, p.light_width_frac, p.n_light_bands)
            tzm[j] = make_zone_map(tef[j], 8)
            if job["pred"] is None:
                implant(j, job["cluster"]["cells"], 64, 10)
            else:
                # Seed autotrophs in both light bands and predator at twilight edges
                implant(j, job["cluster"]["cells"], 40, 10)
                implant(j, job["cluster"]["cells"], 88, 74)
                implant(j, job["pred"]["cells"], 40, 22)
                implant(j, job["pred"]["cells"], 88, 86)

        t_state = LatticeState(tm, tb, te, tme, tef, 0)
        t_runner = GPULatticeRunner(t_state, [j["params"] for j in jobs])
        hist = []

        def snap_t(st, fl):
            mc, bc, bmc, cl2, cl4, cl8, mcl, hb, th, zb, zh, zc, zs, zc4 = _zonal_metrics_v13(st.matter, st.bonds, tzm)
            arr = []
            for j in range(n_jobs):
                arr.append({
                    "job_id": j, "monomers": int(mc[j]), "bonds": int(bc[j]),
                    "harv": int(np.sum(st.matter[j] == HARV)),
                    "synth": int(np.sum(st.matter[j] == SYNTH)),
                    "cleave": int(np.sum(st.matter[j] == CLEAVE)),
                    "store": int(np.sum(st.matter[j] == STORE)),
                    "n_cl_ge_2": int(cl2[j]), "n_cl_ge_4": int(cl4[j]),
                    "flux_synth": int(fl[j, 0]), "flux_cleave_lysis": int(fl[j, 5]),
                })
            return {"step": int(st.step), "jobs": arr}

        hist.append(snap_t(t_state, np.zeros((n_jobs, 7), dtype=np.int64)))
        for _ in range(25):  # 25 x 2,000 = 50,000 steps (fine resolution for predator-prey oscillations!)
            t_runner.run_steps(2_000, seed=818181)
            fl = t_runner.read_and_reset_flux()
            hist.append(snap_t(t_runner.to_host_state(), fl))

        jmeta = [{
            "job_id": j, "group": job["group"], "label": job["label"],
            "init_size": job["cluster"]["size"], "init_synth": job["cluster"]["n_synth"],
        } for j, job in enumerate(jobs)]
        (out_dir / "phase6_transplants.json").write_text(json.dumps({"jobs_meta": jmeta, "history": hist}), encoding="utf-8")
        print(f"  Transplantation & Live Trophic Arena complete ({n_jobs} jobs x 50k steps)!")

    print("\nALL PHASE 6 v1.3 GPU EXPERIMENTS COMPLETE!")


if __name__ == "__main__":
    main()
