"""Phase 1 GPU Verification & T4 Benchmark for TCLG v2.0 ("Zero Verbs Chemistry").

Tests:
  1. Bit-for-bit CPU <-> GPU equivalence on B=4, H=32, W=32 for 200 steps
     (with day_period=40, light_drift_period=7, p_lig_gen_mult=0.15, p_unzip=0.01)
     at checkpoints 1, 10, 50, 100, 200, plus exact flux counter agreement.
  2. Checkpoint .npz save/load resume: 300 + save + load + 300 == continuous 600 (bit-for-bit).
  3. T4 Throughput Benchmark: B=64, H=128, W=128, 2000 steps, mass/symmetry audit,
     and first-look random-soup flux breakdown.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
import numpy as np

from src.tclg2_cpu import (
    BOND_E,
    BOND_N,
    BOND_S,
    BOND_W,
    CAT_CHANNELS,
    MON_MIN,
    LatticeStateV2,
    PhysicsParamsV2,
    init_lattice_v2,
    make_photic_bands_v2,
    step_lattice_v2,
)
from src.tclg2_gpu import (
    FLUX_BOND_BREAK,
    FLUX_LIG_GEN,
    FLUX_LIG_TMPL,
    FLUX_LYSE,
    FLUX_POLY,
    FLUX_SUB_DECAY,
    TCLG2GPUSimulator,
)


def check_invariants(st: LatticeStateV2, init_mass: np.ndarray) -> tuple[int, int]:
    mass = np.sum(st.matter > 0, axis=(1, 2), dtype=np.int64)
    mass_err = int(np.sum(np.abs(mass - init_mass)))
    bo = st.bonds
    sym_err = (
        int(np.sum(((bo & BOND_E) != 0) != ((np.roll(bo, -1, axis=2) & BOND_W) != 0)))
        + int(np.sum(((bo & BOND_S) != 0) != ((np.roll(bo, -1, axis=1) & BOND_N) != 0)))
    )
    return mass_err, sym_err


def clone_state(st: LatticeStateV2) -> LatticeStateV2:
    return LatticeStateV2(
        matter=st.matter.copy(),
        bonds=st.bonds.copy(),
        energy=st.energy.copy(),
        meta=st.meta.copy(),
        e_field=st.e_field.copy(),
        step=st.step,
    )


def main() -> None:
    out_dir = Path("runs/phase1_v2")
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, object] = {}

    # ------------------------------------------------------------------
    # 1. Bit-for-bit CPU <-> GPU equivalence (B=4, H=32, W=32, 200 steps)
    # ------------------------------------------------------------------
    print("=== Test 1: Bitwise CPU <-> GPU Equivalence (B=4, 32x32, 200 steps) ===")
    ef = make_photic_bands_v2(32, 32, light_width_frac=0.35, n_light_bands=2)
    st_cpu = init_lattice_v2(
        batch=4, height=32, width=32, seed=20260201,
        substrate_density=0.35, monomer_density=0.20, init_sub_level=6, e_field=ef,
    )
    # Seed a few random initial bonds & energies so all 4 reactions exercise heavily from step 1
    rng = np.random.default_rng(777)
    for b in range(4):
        for y in range(2, 30, 3):
            for x in range(2, 28, 4):
                st_cpu.matter[b, y, x] = np.uint8(MON_MIN + rng.integers(0, 8))
                st_cpu.matter[b, y, x + 1] = np.uint8(MON_MIN + rng.integers(0, 8))
                st_cpu.bonds[b, y, x] |= BOND_E
                st_cpu.bonds[b, y, x + 1] |= BOND_W
                st_cpu.energy[b, y, x] = np.uint8(6)
                st_cpu.energy[b, y, x + 1] = np.uint8(6)

    params = PhysicsParamsV2(
        temperature=0.006,
        photo_inflow=0.5,
        p_diss=0.03,
        p_diff=0.5,
        affinity_bias=0.5,
        p_unzip=0.01,
        p_lig_gen_mult=0.15,
        day_period=40,
        light_drift_period=7,
    )

    sim_gpu = TCLG2GPUSimulator(clone_state(st_cpu), params)
    cpu_stats: dict[str, int] = {}
    checkpoints = {1, 10, 50, 100, 200}
    seed_step = 424242

    for s in range(1, 201):
        step_lattice_v2(st_cpu, params, seed=seed_step, stats=cpu_stats)
        sim_gpu.step(1, seed=seed_step, record_flux=True)
        if s in checkpoints:
            st_g = sim_gpu.to_host()
            dm = int(np.sum(st_cpu.matter != st_g.matter))
            db = int(np.sum(st_cpu.bonds != st_g.bonds))
            de = int(np.sum(st_cpu.energy != st_g.energy))
            dme = int(np.sum(st_cpu.meta != st_g.meta))
            print(f"  step={s:3d}: diff(matter={dm}, bonds={db}, energy={de}, meta={dme})")
            assert dm == 0 and db == 0 and de == 0 and dme == 0, f"Bitwise mismatch at step {s}!"

    g_cat_ch, g_misc = sim_gpu.get_fluxes()
    g_cat_tot = int(np.sum(g_cat_ch))
    g_sdec = int(np.sum(g_misc[:, FLUX_SUB_DECAY]))
    g_poly = int(np.sum(g_misc[:, FLUX_POLY]))
    g_lt = int(np.sum(g_misc[:, FLUX_LIG_TMPL]))
    g_lg = int(np.sum(g_misc[:, FLUX_LIG_GEN]))
    g_brk = int(np.sum(g_misc[:, FLUX_BOND_BREAK]))
    g_lyse = int(np.sum(g_misc[:, FLUX_LYSE]))

    print(
        f"  Flux match check (CPU vs GPU): "
        f"cat={cpu_stats.get('flux_cat',0)}/{g_cat_tot}, "
        f"sub_dec={cpu_stats.get('flux_sub_decay',0)}/{g_sdec}, "
        f"poly={cpu_stats.get('flux_poly',0)}/{g_poly}, "
        f"ligT={cpu_stats.get('flux_lig_tmpl',0)}/{g_lt}, "
        f"ligG={cpu_stats.get('flux_lig_gen',0)}/{g_lg}, "
        f"brk={cpu_stats.get('flux_cleave_bond',0)}/{g_brk}, "
        f"lyse={cpu_stats.get('flux_lyse',0)}/{g_lyse}"
    )
    assert cpu_stats.get("flux_cat", 0) == g_cat_tot
    assert cpu_stats.get("flux_sub_decay", 0) == g_sdec
    assert cpu_stats.get("flux_poly", 0) == g_poly
    assert cpu_stats.get("flux_lig_tmpl", 0) == g_lt
    assert cpu_stats.get("flux_lig_gen", 0) == g_lg
    assert cpu_stats.get("flux_cleave_bond", 0) == g_brk
    assert cpu_stats.get("flux_lyse", 0) == g_lyse
    print("  TEST 1 PASSED (100% BITWISE + FLUX EXACT MATCH)!")
    summary["bitwise_equivalence"] = "PASS"

    # ------------------------------------------------------------------
    # 2. Checkpoint .npz resume test: 300 + save + load + 300 == 600
    # ------------------------------------------------------------------
    print("\n=== Test 2: Checkpoint .npz Resume (300 + save + load + 300 == 600) ===")
    st_ckpt0 = init_lattice_v2(batch=4, height=32, width=32, seed=9999, substrate_density=0.35, monomer_density=0.15, init_sub_level=4, e_field=ef)
    sim_cont = TCLG2GPUSimulator(clone_state(st_ckpt0), params)
    sim_cont.step(600, seed=55555, record_flux=False)
    st_cont = sim_cont.to_host()

    sim_split = TCLG2GPUSimulator(clone_state(st_ckpt0), params)
    sim_split.step(300, seed=55555, record_flux=False)
    ckpt_path = out_dir / "test_ckpt.npz"
    sim_split.save_checkpoint_npz(ckpt_path)
    sim_resumed = TCLG2GPUSimulator.load_checkpoint_npz(ckpt_path)
    sim_resumed.step(300, seed=55555, record_flux=False)
    st_res = sim_resumed.to_host()

    assert np.array_equal(st_cont.matter, st_res.matter)
    assert np.array_equal(st_cont.bonds, st_res.bonds)
    assert np.array_equal(st_cont.energy, st_res.energy)
    assert np.array_equal(st_cont.meta, st_res.meta)
    assert st_cont.step == st_res.step == 600
    print(f"  Checkpoint size: {ckpt_path.stat().st_size / 1024:.1f} KB -> 100% BITWISE MATCH!")
    ckpt_path.unlink(missing_ok=True)
    summary["checkpoint_resume"] = "PASS"

    # ------------------------------------------------------------------
    # 3. T4 Throughput Benchmark: B=64, H=128, W=128, 2000 steps
    # ------------------------------------------------------------------
    print("\n=== Test 3: T4 Throughput Benchmark (B=64, H=128, W=128, 2000 steps) ===")
    ef128 = make_photic_bands_v2(128, 128, light_width_frac=0.35, n_light_bands=2)
    st_bench = init_lattice_v2(
        batch=64, height=128, width=128, seed=20260213,
        substrate_density=0.38, monomer_density=0.14, init_sub_level=4, e_field=ef128,
    )
    init_mass = np.sum(st_bench.matter > 0, axis=(1, 2), dtype=np.int64)
    p_bench = PhysicsParamsV2(
        temperature=0.004,
        photo_inflow=0.45,
        p_diss=0.03,
        affinity_bias=0.5,
        p_unzip=0.01,
        p_lig_gen_mult=0.15,
        day_period=0,
        light_drift_period=0,
    )
    sim_bench = TCLG2GPUSimulator(st_bench, p_bench)

    # Warmup JIT + GPU clocks
    sim_bench.step(50, seed=101, record_flux=True)
    sim_bench.synchronize()
    sim_bench.reset_fluxes()

    n_bench = 2000
    t0 = time.perf_counter()
    sim_bench.step(n_bench, seed=101, record_flux=True)
    sim_bench.synchronize()
    dt = time.perf_counter() - t0

    steps_per_sec = n_bench / dt
    cell_steps_per_sec = (64 * 128 * 128 * n_bench) / dt
    st_end = sim_bench.to_host()
    mass_err, sym_err = check_invariants(st_end, init_mass)
    assert mass_err == 0 and sym_err == 0, f"Invariant violation: mass_err={mass_err}, sym_err={sym_err}"

    cat_ch, misc = sim_bench.get_fluxes()
    tot_cat = int(np.sum(cat_ch))
    tot_sdec = int(np.sum(misc[:, FLUX_SUB_DECAY]))
    tot_poly = int(np.sum(misc[:, FLUX_POLY]))
    tot_lt = int(np.sum(misc[:, FLUX_LIG_TMPL]))
    tot_lg = int(np.sum(misc[:, FLUX_LIG_GEN]))
    tot_brk = int(np.sum(misc[:, FLUX_BOND_BREAK]))
    tot_lyse = int(np.sum(misc[:, FLUX_LYSE]))
    bndt = 100.0 * tot_lt / max(1, tot_lt + tot_lg)
    mean_mon = float(np.mean(np.sum(st_end.matter >= MON_MIN, axis=(1, 2))))
    mean_bnd = float(np.mean([int(np.sum(np.unpackbits(st_end.bonds[b]))) // 2 for b in range(64)]))

    print(f"  2000 steps in {dt:.3f}s -> {steps_per_sec:.1f} batch-steps/sec ({cell_steps_per_sec/1e9:.2f}B cell-steps/sec)")
    print(f"  Invariants: mass_err={mass_err}, sym_err={sym_err} | mean_mon={mean_mon:.1f}, mean_bnd={mean_bnd:.1f}")
    print(
        f"  Random-soup fluxes (64 worlds x 2000 steps): cat={tot_cat}, sub_decay={tot_sdec}, "
        f"poly={tot_poly}, lig_tmpl={tot_lt} (bndT={bndt:.1f}%), lig_gen={tot_lg}, "
        f"bond_break={tot_brk}, lyse={tot_lyse}"
    )

    ch_dict = {f"S{hi}->S{lo}": int(np.sum(cat_ch[:, i])) for i, (hi, lo) in enumerate(CAT_CHANNELS)}
    print("  Top catabolism channels:", sorted(ch_dict.items(), key=lambda kv: -kv[1])[:6])

    summary["benchmark"] = {
        "batch": 64,
        "height": 128,
        "width": 128,
        "steps": n_bench,
        "elapsed_sec": round(dt, 4),
        "batch_steps_per_sec": round(steps_per_sec, 2),
        "billion_cell_steps_per_sec": round(cell_steps_per_sec / 1e9, 3),
        "mass_err": mass_err,
        "sym_err": sym_err,
        "mean_mon": round(mean_mon, 2),
        "mean_bnd": round(mean_bnd, 2),
        "flux_cat": tot_cat,
        "flux_sub_decay": tot_sdec,
        "flux_poly": tot_poly,
        "flux_lig_tmpl": tot_lt,
        "flux_lig_gen": tot_lg,
        "bndT_pct": round(bndt, 2),
        "flux_bond_break": tot_brk,
        "flux_lyse": tot_lyse,
        "cat_channels": ch_dict,
    }
    (out_dir / "phase1_v2_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nSaved summary to {out_dir / 'phase1_v2_summary.json'}")


if __name__ == "__main__":
    main()
