"""Phase 1 GPU verification & T4 benchmark suite.

Runs on Colab T4:
1. Bit-for-bit CPU <-> GPU equivalence on B=4, 32x32 over 200 steps.
2. Checkpoint save/load exact resume test (.npz + JSONL telemetry).
3. Throughput benchmark on B=64, H=128, W=128 (steps/sec, Mcell-steps/sec)
   + mass conservation and bond symmetry audit on the GPU output.
"""

from __future__ import annotations

import json
from pathlib import Path
import time
import numpy as np

from src.tclg_cpu import (
    BOND_E,
    BOND_N,
    BOND_S,
    BOND_W,
    PhysicsParams,
    init_lattice,
    step_lattice,
)
from src.tclg_gpu import (
    HAS_CUDA,
    GPULatticeRunner,
    load_checkpoint,
    save_checkpoint,
)


def check_invariants(state, expected_mass: np.ndarray) -> None:
    cur_mass = np.sum(state.matter > 0, axis=(1, 2), dtype=np.int64)
    np.testing.assert_array_equal(cur_mass, expected_mass)
    assert np.all(state.bonds[state.matter < 2] == 0)
    has_e = (state.bonds & BOND_E) != 0
    has_w = (np.roll(state.bonds, -1, axis=2) & BOND_W) != 0
    np.testing.assert_array_equal(has_e, has_w)
    has_s = (state.bonds & BOND_S) != 0
    has_n = (np.roll(state.bonds, -1, axis=1) & BOND_N) != 0
    np.testing.assert_array_equal(has_s, has_n)


def test_cpu_gpu_bit_exact() -> None:
    print("=== 1. CPU <-> GPU Bit-for-Bit Equivalence (B=4, 32x32, 200 steps) ===")
    params = PhysicsParams(
        temperature=0.02,
        energy_inflow=0.35,
        p_diss=0.03,
        p_abiotic=0.005,
        affinity_bias=0.4,
    )
    cpu_state = init_lattice(batch=4, height=32, width=32, seed=12345, monomer_density=0.15)
    gpu_init = init_lattice(batch=4, height=32, width=32, seed=12345, monomer_density=0.15)
    runner = GPULatticeRunner(gpu_init, params)

    checkpoints = [1, 10, 50, 100, 200]
    prev = 0
    for target in checkpoints:
        delta = target - prev
        for _ in range(delta):
            step_lattice(cpu_state, params, seed=98765)
        runner.run_steps(delta, seed=98765)
        gpu_state = runner.to_host_state()

        m_eq = np.array_equal(cpu_state.matter, gpu_state.matter)
        b_eq = np.array_equal(cpu_state.bonds, gpu_state.bonds)
        e_eq = np.array_equal(cpu_state.energy, gpu_state.energy)
        me_eq = np.array_equal(cpu_state.meta, gpu_state.meta)
        print(f"  step={target:3d}: matter={m_eq} bonds={b_eq} energy={e_eq} meta={me_eq}")
        if not (m_eq and b_eq and e_eq and me_eq):
            diff_m = int(np.sum(cpu_state.matter != gpu_state.matter))
            diff_b = int(np.sum(cpu_state.bonds != gpu_state.bonds))
            diff_e = int(np.sum(cpu_state.energy != gpu_state.energy))
            diff_me = int(np.sum(cpu_state.meta != gpu_state.meta))
            raise AssertionError(
                f"CPU/GPU mismatch at step {target}: diffs=(m={diff_m}, b={diff_b}, e={diff_e}, me={diff_me})"
            )
        prev = target
    print("  PASSED: 100% bit-for-bit identical over 200 steps!")


def test_checkpoint_resume() -> None:
    print("\n=== 2. Checkpoint Save/Resume + JSONL Telemetry Test ===")
    params = PhysicsParams(temperature=0.015, energy_inflow=0.35, affinity_bias=0.5)
    seed = 7777
    ckpt_path = Path("/tmp/tclg_test_ckpt.npz")
    jsonl_path = Path("/tmp/tclg_test_telemetry.jsonl")
    if jsonl_path.exists():
        jsonl_path.unlink()

    # Uninterrupted 600-step reference
    s_ref = init_lattice(batch=8, height=64, width=64, seed=42, monomer_density=0.10)
    r_ref = GPULatticeRunner(s_ref, params)
    r_ref.run_steps(600, seed=seed)
    ref_out = r_ref.to_host_state()

    # Split 300 + save + reload + 300
    s_a = init_lattice(batch=8, height=64, width=64, seed=42, monomer_density=0.10)
    r_a = GPULatticeRunner(s_a, params)
    r_a.run_steps(300, seed=seed)
    mid_state = r_a.to_host_state()
    save_checkpoint(ckpt_path, mid_state, params, seed=seed)
    ckpt_kb = ckpt_path.stat().st_size / 1024.0

    rec = {
        "step": mid_state.step,
        "mean_monomers": float(np.mean(np.sum(mid_state.matter >= 2, axis=(1, 2)))),
        "mean_bonds": float(np.mean(np.sum(np.unpackbits(mid_state.bonds, axis=-1).reshape(8, -1), axis=1)) / 2.0),
        "mean_energy": float(np.mean(np.sum(mid_state.energy, axis=(1, 2)))),
    }
    with jsonl_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")

    loaded_state, loaded_params, loaded_seed = load_checkpoint(ckpt_path)
    assert loaded_state.step == 300
    assert loaded_seed == seed
    r_b = GPULatticeRunner(loaded_state, loaded_params)
    r_b.run_steps(300, seed=loaded_seed)
    res_out = r_b.to_host_state()

    np.testing.assert_array_equal(ref_out.matter, res_out.matter)
    np.testing.assert_array_equal(ref_out.bonds, res_out.bonds)
    np.testing.assert_array_equal(ref_out.energy, res_out.energy)
    np.testing.assert_array_equal(ref_out.meta, res_out.meta)
    print(f"  PASSED: Exact bit-for-bit resume verified (checkpoint size={ckpt_kb:.1f} KB, JSONL={rec})")


def benchmark_t4() -> None:
    print("\n=== 3. T4 Throughput Benchmark (B=64, H=128, W=128) ===")
    from numba import cuda

    dev = cuda.get_current_device()
    print(f"  GPU Device: {dev.name.decode() if isinstance(dev.name, bytes) else dev.name}")

    params = PhysicsParams(temperature=0.015, energy_inflow=0.35, affinity_bias=0.4)
    state = init_lattice(batch=64, height=128, width=128, seed=2026, monomer_density=0.10)
    expected_mass = np.sum(state.matter > 0, axis=(1, 2), dtype=np.int64)

    runner = GPULatticeRunner(state, params)

    # JIT Warmup
    t0 = time.perf_counter()
    runner.run_steps(10, seed=2026)
    runner.sync()
    t_jit = time.perf_counter() - t0
    print(f"  JIT warmup (10 steps): {t_jit:.2f} s")

    # Timed benchmark: 2000 steps
    n_steps = 2000
    t0 = time.perf_counter()
    runner.run_steps(n_steps, seed=2026)
    runner.sync()
    dt = time.perf_counter() - t0

    steps_per_sec = n_steps / dt
    cells_per_step = 64 * 128 * 128
    mcell_steps_per_sec = (steps_per_sec * cells_per_step) / 1e6

    out = runner.to_host_state()
    check_invariants(out, expected_mass)
    total_bonds = int(np.sum(np.unpackbits(out.bonds, axis=None))) // 2
    mean_mon = float(np.mean(np.sum(out.matter >= 2, axis=(1, 2))))
    mean_e = float(np.mean(np.sum(out.energy, axis=(1, 2))))

    print(f"  Ran {n_steps} steps in {dt:.3f} s")
    print(f"  Throughput: {steps_per_sec:.1f} steps/sec ({mcell_steps_per_sec:.1f} Mcell-steps/sec)")
    print(f"  Est. time for 100k sweep steps (B=64, 128x128): {100000.0 / steps_per_sec:.1f} s ({100000.0 / steps_per_sec / 60.0:.2f} min)")
    print(f"  Invariants PASSED (0 mass errors, 0 bond asymmetries)")
    print(f"  Post-benchmark state: total_bonds={total_bonds}, mean_monomers/world={mean_mon:.1f}, mean_energy/world={mean_e:.1f}")


def main() -> None:
    if not HAS_CUDA:
        raise RuntimeError("CUDA GPU is required for Phase 1 verification")
    test_cpu_gpu_bit_exact()
    test_checkpoint_resume()
    benchmark_t4()


if __name__ == "__main__":
    main()
