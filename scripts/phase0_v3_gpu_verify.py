"""Phase 0 GPU Verification & Benchmark for TCLG v3.0 on Google Colab T4.

Tests:
  1. 100% bitwise CPU <-> GPU equivalence (B=4, 32x32, 200 steps) for:
       - mode (0,0,0)
       - mode (1,1,1) with day/night + light drift
       - mode (1,1,1) with passive iso_tag (and verify GPU iso_tag strict passivity)
     Checking all 4 tensors (matter, bonds, energy, meta), iso_tag, and all 15 flux counters.
  2. Checkpoint .npz resume equivalence (300 + save + load + 300 == 600 steps, 0 diffs).
  3. T4 throughput benchmark (B=64, 128x128, 2,000 steps) in full (1,1,1) mode + mass/sym check.
  4. 2,000-step random-soup ignition diagnostic (T=0.0003, 0 bonds, S0 ash, full 1,1,1).
"""

from __future__ import annotations

import json
from pathlib import Path
import time
import numpy as np

from src.tclg3_cpu import (
    BOND_E,
    BOND_N,
    BOND_S,
    BOND_W,
    E_MAX,
    MON_MIN,
    POPCOUNT4,
    SUB_MAX,
    SUB_TAG,
    LatticeStateV3,
    PhysicsParamsV3,
    init_lattice_v3,
    make_photic_bands_v3,
    step_lattice_v3,
)
from src.tclg3_gpu import FLUX_NAMES_V3, HAS_CUDA, TCLG3GPUSimulator


def _check_mass_sym(state: LatticeStateV3, mass0: np.ndarray) -> tuple[int, int]:
    mass_err = int(np.sum(np.abs(np.sum(state.matter > 0, axis=(1, 2)) - mass0)))
    b_n = (state.bonds & BOND_N) != 0
    b_s_up = (np.roll(state.bonds, 1, axis=1) & BOND_S) != 0
    b_e = (state.bonds & BOND_E) != 0
    b_w_rt = (np.roll(state.bonds, -1, axis=2) & BOND_W) != 0
    sym_err = int(np.sum(b_n != b_s_up) + np.sum(b_e != b_w_rt))
    return mass_err, sym_err


def verify_cpu_gpu_equivalence(
    label: str, flags: tuple[int, int, int], with_iso: bool = False, n_steps: int = 200,
) -> dict:
    eb, ek, es = flags
    st_cpu = init_lattice_v3(
        batch=4, height=32, width=32, seed=100 + eb * 4 + ek * 2 + es,
        substrate_density=0.35, monomer_density=0.25, init_sub_level=4,
        e_field=make_photic_bands_v3(32, 32, light_width_frac=0.5, n_light_bands=2),
    )
    rng = np.random.default_rng(777 + eb)
    if eb:
        sub_m = (st_cpu.matter >= 2) & (st_cpu.matter <= SUB_MAX)
        st_cpu.matter[sub_m] = (2 + rng.integers(0, 6, size=int(sub_m.sum())) * 8 + rng.integers(0, 8, size=int(sub_m.sum()))).astype(np.uint8)
    mon_m = st_cpu.matter >= MON_MIN
    st_cpu.energy[mon_m] = rng.integers(0, E_MAX + 1, size=int(mon_m.sum()), dtype=np.uint8)
    if with_iso:
        iso = np.where(st_cpu.matter >= MON_MIN, np.uint8(1), np.uint8(0))
        iso[:, 16:, :] = np.where(st_cpu.matter[:, 16:, :] >= MON_MIN, np.uint8(2), np.uint8(0))
        st_cpu.iso_tag = iso

    st_gpu_init = LatticeStateV3(
        matter=st_cpu.matter.copy(),
        bonds=st_cpu.bonds.copy(),
        energy=st_cpu.energy.copy(),
        meta=st_cpu.meta.copy(),
        e_field=st_cpu.e_field.copy(),
        step=0,
        iso_tag=None if st_cpu.iso_tag is None else st_cpu.iso_tag.copy(),
    )

    params = PhysicsParamsV3(
        temperature=0.005, photo_inflow=0.25, p_diss=0.03,
        day_period=40, light_drift_period=25,
        enable_bio_tags=eb, enable_k12=ek, enable_stokes_mem=es,
    )

    stats_cpu: dict[str, int] = {}
    for _ in range(n_steps):
        step_lattice_v3(st_cpu, params, seed=42, stats=stats_cpu)

    sim = TCLG3GPUSimulator(st_gpu_init, params, seed=42)
    sim.run(n_steps)
    st_gpu = sim.to_host_state()
    flux_gpu = sim.read_flux()

    diffs = {
        "matter": int(np.sum(st_cpu.matter != st_gpu.matter)),
        "bonds": int(np.sum(st_cpu.bonds != st_gpu.bonds)),
        "energy": int(np.sum(st_cpu.energy != st_gpu.energy)),
        "meta": int(np.sum(st_cpu.meta != st_gpu.meta)),
    }
    if with_iso:
        diffs["iso_tag"] = int(np.sum(st_cpu.iso_tag != st_gpu.iso_tag))

    flux_diffs = {}
    for idx, name in enumerate(FLUX_NAMES_V3):
        c_val = int(stats_cpu.get(name, 0))
        g_val = int(np.sum(flux_gpu[:, idx]))
        if c_val != g_val:
            flux_diffs[name] = {"cpu": c_val, "gpu": g_val}

    total_diff = sum(diffs.values()) + len(flux_diffs)
    print(f"  [{label}] tensor_diffs={diffs}, flux_mismatches={len(flux_diffs)} (total_flux={int(np.sum(flux_gpu))})")
    assert total_diff == 0, f"CPU-GPU mismatch in {label}: diffs={diffs}, flux_diffs={flux_diffs}"
    return {"label": label, "diffs": diffs, "flux_mismatches": flux_diffs, "total_flux": int(np.sum(flux_gpu)), "status": "PASS"}


def verify_checkpoint_resume() -> dict:
    st0 = init_lattice_v3(batch=4, height=32, width=32, seed=314, init_sub_level=4)
    params = PhysicsParamsV3(temperature=0.002, photo_inflow=0.20, enable_bio_tags=1, enable_k12=1, enable_stokes_mem=1)
    sim_full = TCLG3GPUSimulator(st0, params, seed=88)
    sim_full.run(600)
    st_full = sim_full.to_host_state()

    sim_a = TCLG3GPUSimulator(st0, params, seed=88)
    sim_a.run(300)
    ckpt = Path("/content/runs/phase0_v3/_tmp_ckpt.npz")
    sim_a.save_checkpoint(ckpt)
    sim_b = TCLG3GPUSimulator.load_checkpoint(ckpt)
    sim_b.run(300)
    st_res = sim_b.to_host_state()
    ckpt.unlink(missing_ok=True)

    diff = (
        int(np.sum(st_full.matter != st_res.matter))
        + int(np.sum(st_full.bonds != st_res.bonds))
        + int(np.sum(st_full.energy != st_res.energy))
        + int(np.sum(st_full.meta != st_res.meta))
    )
    print(f"  [checkpoint_resume 300+300==600] diff={diff}")
    assert diff == 0
    return {"diff": diff, "status": "PASS"}


def benchmark_throughput() -> dict:
    b_size, h, w, n_steps = 64, 128, 128, 2000
    st = init_lattice_v3(b_size, h, w, seed=2026, substrate_density=0.35, monomer_density=0.20, init_sub_level=0)
    mass0 = np.sum(st.matter > 0, axis=(1, 2))
    params = PhysicsParamsV3(temperature=0.0003, photo_inflow=0.20, enable_bio_tags=1, enable_k12=1, enable_stokes_mem=1)
    sim = TCLG3GPUSimulator(st, params, seed=2026)
    # Warmup JIT
    sim.run(20)
    sim.synchronize()
    sim.reset_flux()

    t0 = time.perf_counter()
    sim.run(n_steps)
    sim.synchronize()
    dt = time.perf_counter() - t0

    cell_steps = b_size * h * w * n_steps
    rate_b = (cell_steps / dt) / 1e9
    st_end = sim.to_host_state()
    flux = sim.read_flux()
    mass_err, sym_err = _check_mass_sym(st_end, mass0)
    assert mass_err == 0 and sym_err == 0

    flux_totals = {name: int(np.sum(flux[:, i])) for i, name in enumerate(FLUX_NAMES_V3)}
    n_bonds = int(np.sum(POPCOUNT4[st_end.bonds])) // 2
    n_bio_cells = int(np.sum(SUB_TAG[st_end.matter] > 0))
    print(
        f"  [T4 Benchmark B=64 128x128 2000 steps (1,1,1)]: {rate_b:.3f}B cell-steps/sec "
        f"({dt:.3f}s), mass_err={mass_err}, sym_err={sym_err}"
    )
    print(
        f"  [2000-step Random Soup Ignition (T=0.0003, 0 bonds)]: bonds={n_bonds}, bio_cells={n_bio_cells}, "
        f"cat_abio={flux_totals['flux_cat_abio']}, cat_bio_gen={flux_totals['flux_cat_bio_gen']}, "
        f"cat_bio_cons={flux_totals['flux_cat_bio_cons']}, lig_prebio={flux_totals['flux_lig_gen_prebio']}, "
        f"lig_tmpl={flux_totals['flux_lig_tmpl']}, poly={flux_totals['flux_poly']}"
    )
    return {
        "batch": b_size, "height": h, "width": w, "steps": n_steps,
        "elapsed_sec": round(dt, 4),
        "billion_cell_steps_per_sec": round(rate_b, 4),
        "mass_err": mass_err, "sym_err": sym_err,
        "end_bonds": n_bonds, "end_bio_tag_cells": n_bio_cells,
        "flux_totals": flux_totals,
    }


def main() -> None:
    assert HAS_CUDA, "CUDA GPU required for Phase 0 GPU verification"
    print("=== TCLG v3.0 Phase 0 GPU Verification ===")
    eq_000 = verify_cpu_gpu_equivalence("mode_000", (0, 0, 0), with_iso=False)
    eq_111 = verify_cpu_gpu_equivalence("mode_111", (1, 1, 1), with_iso=False)
    eq_iso = verify_cpu_gpu_equivalence("mode_111_iso", (1, 1, 1), with_iso=True)
    ckpt = verify_checkpoint_resume()
    bench = benchmark_throughput()

    out = {
        "version": "TCLG v3.0 Phase 0",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "equivalence": [eq_000, eq_111, eq_iso],
        "checkpoint_resume": ckpt,
        "benchmark_and_ignition": bench,
        "verdict": "PASS",
    }
    out_path = Path("/content/runs/phase0_v3/phase0_v3_summary.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Summary written to {out_path}")


if __name__ == "__main__":
    main()
