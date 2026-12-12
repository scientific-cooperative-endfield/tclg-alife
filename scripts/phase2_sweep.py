"""Phase 2: 64-world Phase Diagram Sweep on Colab T4 (B=64, H=128, W=128, 250,000 steps).

Sweeps 4x4x2x2 = 64 combinations of:
  - temperature:   [0.001, 0.0025, 0.005, 0.010]
  - energy_inflow: [0.08, 0.20, 0.45, 0.85]
  - affinity_bias: [0.0, 0.6]
  - p_abiotic:     [0.0, 2e-5]

Fixed Lyapunov-safe economy: E_bond=3, E_synth=4, E_cleave=1, E_cleave_ret=2.
Initial state: 0 bonds, nutrient_density=0.43, monomer_density=0.12 (vacuum=0.45).
Saves .npz checkpoints every 50,000 steps and anti-mirage JSONL telemetry every 5,000 steps.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import time
import zlib
import numba
import numpy as np

from src.tclg_cpu import (
    BOND_E,
    BOND_N,
    BOND_S,
    BOND_W,
    PhysicsParams,
    init_lattice,
)
from src.tclg_gpu import (
    HAS_CUDA,
    GPULatticeRunner,
    load_checkpoint,
    save_checkpoint,
)

try:
    import zstandard as zstd
    _ZSTD_CC = zstd.ZstdCompressor(level=3)
    COMP_CODEC = "zstd"
except Exception:
    _ZSTD_CC = None
    COMP_CODEC = "zlib"


TEMPERATURES = [0.001, 0.0025, 0.005, 0.010]
INFLOWS = [0.08, 0.20, 0.45, 0.85]
AFFINITIES = [0.0, 0.6]
ABIOTICS = [0.0, 2e-5]

TOTAL_STEPS = 250_000
TELEM_INTERVAL = 5_000
CKPT_INTERVAL = 50_000
GRID_H = 128
GRID_W = 128
INIT_SEED = 202602
STEP_SEED = 900101


def build_sweep_params() -> list[PhysicsParams]:
    plist: list[PhysicsParams] = []
    for p_abio in ABIOTICS:
        for aff in AFFINITIES:
            for temp in TEMPERATURES:
                for inflow in INFLOWS:
                    plist.append(
                        PhysicsParams(
                            temperature=temp,
                            energy_inflow=inflow,
                            affinity_bias=aff,
                            p_abiotic=p_abio,
                            # Fixed Lyapunov-safe economy
                            e_synth=4,
                            e_bond=3,
                            e_cleave=1,
                            e_cleave_ret=2,
                        )
                    )
    assert len(plist) == 64
    return plist


@numba.njit
def _analyze_batch_clusters_and_entropy(matter, bonds):
    """Fast Numba CPU analysis of all B worlds:
    Returns arrays of shape (B,):
      monomer_count, bond_count, bonded_monomer_count,
      n_clusters_ge_4, max_cluster_size, mean_cluster_size_ge_2,
      bonded_type_entropy
    """
    B, H, W = matter.shape
    monomer_count = np.zeros(B, dtype=np.int64)
    bond_count = np.zeros(B, dtype=np.int64)
    bonded_monomer_count = np.zeros(B, dtype=np.int64)
    n_clusters_ge_4 = np.zeros(B, dtype=np.int64)
    max_cluster_size = np.zeros(B, dtype=np.int64)
    mean_cluster_size_ge_2 = np.zeros(B, dtype=np.float64)
    bonded_type_entropy = np.zeros(B, dtype=np.float64)

    visited = np.zeros((H, W), dtype=np.uint8)
    qy = np.empty(H * W, dtype=np.int32)
    qx = np.empty(H * W, dtype=np.int32)
    type_hist = np.zeros(16, dtype=np.int64)

    for b in range(B):
        visited[:, :] = 0
        type_hist[:] = 0
        m_cnt = 0
        b_bits = 0
        bm_cnt = 0

        for y in range(H):
            for x in range(W):
                mv = matter[b, y, x]
                bv = bonds[b, y, x]
                if mv >= 2:
                    m_cnt += 1
                    if bv != 0:
                        bm_cnt += 1
                        type_hist[mv] += 1
                if bv != 0:
                    if bv & 1:
                        b_bits += 1
                    if bv & 2:
                        b_bits += 1
                    if bv & 4:
                        b_bits += 1
                    if bv & 8:
                        b_bits += 1

        monomer_count[b] = m_cnt
        bond_count[b] = b_bits // 2
        bonded_monomer_count[b] = bm_cnt

        # Shannon entropy (bits) of monomer types 2..15 among bonded cells
        if bm_cnt > 0:
            ent = 0.0
            inv_bm = 1.0 / bm_cnt
            for t_id in range(2, 16):
                c = type_hist[t_id]
                if c > 0:
                    p = c * inv_bm
                    ent -= p * math.log2(p)
            bonded_type_entropy[b] = ent

        # Connected components via BFS on covalent bonds
        c_ge_4 = 0
        c_ge_2 = 0
        sum_sz_ge_2 = 0
        max_sz = 0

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
                                qy[tail] = ny
                                qx[tail] = cx
                                tail += 1
                        if bv & 2:
                            nx = (cx + 1) % W
                            if visited[cy, nx] == 0:
                                visited[cy, nx] = 1
                                qy[tail] = cy
                                qx[tail] = nx
                                tail += 1
                        if bv & 4:
                            ny = (cy + 1) % H
                            if visited[ny, cx] == 0:
                                visited[ny, cx] = 1
                                qy[tail] = ny
                                qx[tail] = cx
                                tail += 1
                        if bv & 8:
                            nx = (cx - 1) % W
                            if visited[cy, nx] == 0:
                                visited[cy, nx] = 1
                                qy[tail] = cy
                                qx[tail] = nx
                                tail += 1
                    sz = tail
                    if sz >= 2:
                        c_ge_2 += 1
                        sum_sz_ge_2 += sz
                    if sz >= 4:
                        c_ge_4 += 1
                    if sz > max_sz:
                        max_sz = sz

        n_clusters_ge_4[b] = c_ge_4
        max_cluster_size[b] = max_sz
        if c_ge_2 > 0:
            mean_cluster_size_ge_2[b] = sum_sz_ge_2 / c_ge_2

    return (
        monomer_count,
        bond_count,
        bonded_monomer_count,
        n_clusters_ge_4,
        max_cluster_size,
        mean_cluster_size_ge_2,
        bonded_type_entropy,
    )


def compress_ratio(matter_b: np.ndarray, bonds_b: np.ndarray) -> float:
    raw = matter_b.tobytes() + bonds_b.tobytes()
    if _ZSTD_CC is not None:
        comp = _ZSTD_CC.compress(raw)
    else:
        comp = zlib.compress(raw, level=6)
    return len(comp) / len(raw)


def verify_invariants(state, expected_mass: np.ndarray) -> None:
    cur_mass = np.sum(state.matter > 0, axis=(1, 2), dtype=np.int64)
    np.testing.assert_array_equal(cur_mass, expected_mass)
    assert np.all(state.bonds[state.matter < 2] == 0)
    has_e = (state.bonds & BOND_E) != 0
    has_w = (np.roll(state.bonds, -1, axis=2) & BOND_W) != 0
    np.testing.assert_array_equal(has_e, has_w)
    has_s = (state.bonds & BOND_S) != 0
    has_n = (np.roll(state.bonds, -1, axis=1) & BOND_N) != 0
    np.testing.assert_array_equal(has_s, has_n)


def main() -> None:
    if not HAS_CUDA:
        raise RuntimeError("CUDA GPU required for Phase 2 sweep")

    out_dir = Path("/content/phase2_out")
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "phase2_telemetry.jsonl"
    final_ckpt = out_dir / "phase2_final.npz"

    plist = build_sweep_params()

    # Check if resumable checkpoint exists
    existing_ckpts = sorted(out_dir.glob("ckpt_*.npz"))
    if existing_ckpts:
        latest = existing_ckpts[-1]
        print(f"Resuming from checkpoint: {latest}")
        state, plist, step_seed = load_checkpoint(latest)
        initial_mass = np.sum(state.matter > 0, axis=(1, 2), dtype=np.int64)
    else:
        if jsonl_path.exists():
            jsonl_path.unlink()
        state = init_lattice(
            batch=64,
            height=GRID_H,
            width=GRID_W,
            seed=INIT_SEED,
            nutrient_density=0.43,
            monomer_density=0.12,
        )
        step_seed = STEP_SEED
        initial_mass = np.sum(state.matter > 0, axis=(1, 2), dtype=np.int64)

    runner = GPULatticeRunner(state, plist)
    print(
        f"Starting Phase 2 Sweep: B=64, {GRID_H}x{GRID_W}, start_step={runner.step}, "
        f"target={TOTAL_STEPS}, codec={COMP_CODEC}"
    )

    t_start = time.perf_counter()
    t_gpu_total = 0.0

    # Warmup Numba CPU analyzer
    _analyze_batch_clusters_and_entropy(state.matter[:1], state.bonds[:1])

    while runner.step < TOTAL_STEPS:
        chunk = min(TELEM_INTERVAL, TOTAL_STEPS - runner.step)
        t0 = time.perf_counter()
        runner.run_steps(chunk, seed=step_seed)
        flux = runner.read_and_reset_flux()
        t_gpu_total += time.perf_counter() - t0

        host_state = runner.to_host_state()
        (
            mon_cnt,
            bnd_cnt,
            bmon_cnt,
            n_cl4,
            max_cl,
            mean_cl2,
            b_ent,
        ) = _analyze_batch_clusters_and_entropy(host_state.matter, host_state.bonds)
        mean_e = np.mean(host_state.energy, axis=(1, 2), dtype=np.float64)

        lines = []
        for b in range(64):
            p = plist[b]
            mc = int(mon_cnt[b])
            bmc = int(bmon_cnt[b])
            rec = {
                "step": int(host_state.step),
                "world_id": b,
                "temperature": p.temperature,
                "energy_inflow": p.energy_inflow,
                "affinity_bias": p.affinity_bias,
                "p_abiotic": p.p_abiotic,
                "monomer_count": mc,
                "bond_count": int(bnd_cnt[b]),
                "bonded_monomer_fraction": round(bmc / mc, 5) if mc > 0 else 0.0,
                "n_clusters_ge_4": int(n_cl4[b]),
                "max_cluster_size": int(max_cl[b]),
                "mean_cluster_size_ge_2": round(float(mean_cl2[b]), 3),
                "bonded_type_entropy": round(float(b_ent[b]), 4),
                "flux_synth": int(flux[b, 0]),
                "flux_bond": int(flux[b, 1]),
                "flux_cleave": int(flux[b, 2]),
                "comp_ratio": round(compress_ratio(host_state.matter[b], host_state.bonds[b]), 5),
                "comp_codec": COMP_CODEC,
                "mean_energy": round(float(mean_e[b]), 4),
            }
            lines.append(json.dumps(rec))

        with jsonl_path.open("a", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

        if host_state.step % CKPT_INTERVAL == 0:
            ckpt_file = out_dir / f"ckpt_{host_state.step:06d}.npz"
            save_checkpoint(ckpt_file, host_state, plist, seed=step_seed)
            verify_invariants(host_state, initial_mass)
            elapsed = time.perf_counter() - t_start
            active_w = int(np.sum(bnd_cnt > 50))
            max_fs = int(np.max(flux[:, 0]))
            print(
                f"  step={host_state.step:6d}/{TOTAL_STEPS} | elapsed={elapsed:5.1f}s "
                f"(gpu={t_gpu_total:5.1f}s) | worlds(bonds>50)={active_w:2d}/64 | "
                f"max_bonds={int(np.max(bnd_cnt)):5d} | max_flux_synth={max_fs:6d} | "
                f"ckpt={ckpt_file.stat().st_size / 1e6:.2f}MB"
            )

    # Save final snapshot
    final_state = runner.to_host_state()
    verify_invariants(final_state, initial_mass)
    save_checkpoint(final_ckpt, final_state, plist, seed=step_seed)

    total_elapsed = time.perf_counter() - t_start
    print(
        f"\nPHASE 2 SWEEP COMPLETE: {TOTAL_STEPS} steps in {total_elapsed:.1f}s "
        f"(GPU compute {t_gpu_total:.1f}s, {TOTAL_STEPS / t_gpu_total:.1f} steps/sec)"
    )
    print(f"Telemetry: {jsonl_path} ({jsonl_path.stat().st_size / 1e6:.2f} MB)")
    print(f"Final snapshot: {final_ckpt} ({final_ckpt.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
