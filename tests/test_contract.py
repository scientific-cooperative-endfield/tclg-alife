"""IMMUTABLE physics contract test suite for TCLG v1.0.

Tests:
1. Strict mass conservation on every step over 1000 steps (0 error tolerance).
2. Strict covalent bond symmetry and state tensor invariants on every step.
3. Exact bit-for-bit determinism under fixed seed.
4. Heat Death Test: at energy_inflow = 0, bonds, energy, and functional monomers
   decay exponentially to zero while mass remains strictly conserved.
5. No-cheating static audit: no Organism/Agent/Cell/Genome/reproduce/mutate/fitness/select.
"""

from __future__ import annotations

from pathlib import Path
import re
import numpy as np
import pytest

from src.tclg_cpu import (
    BOND_E,
    BOND_N,
    BOND_S,
    BOND_W,
    E_MAX,
    RAW_NUTRIENT,
    PhysicsParams,
    init_lattice,
    step_lattice,
)


def assert_invariants(state, expected_mass: np.ndarray) -> None:
    """Verify all physical invariants on a LatticeState."""
    matter = state.matter
    bonds = state.bonds
    energy = state.energy
    meta = state.meta

    # 1. Mass conservation per world (exact 0 error)
    current_mass = np.sum(matter > 0, axis=(1, 2), dtype=np.int64)
    np.testing.assert_array_equal(
        current_mass,
        expected_mass,
        err_msg=f"Mass conservation violated at step {state.step}",
    )

    # 2. Value range invariants
    assert np.all(matter <= 15), f"matter > 15 at step {state.step}"
    assert np.all(bonds <= 15), f"bonds > 15 at step {state.step}"
    assert np.all(energy <= E_MAX), f"energy > {E_MAX} at step {state.step}"
    assert np.all(meta <= 15), f"meta > 15 at step {state.step}"

    # 3. Vacuum and RAW_NUTRIENT cannot hold covalent bonds
    assert np.all(bonds[matter < 2] == 0), (
        f"Non-monomer cell holds covalent bond at step {state.step}"
    )

    # 4. Strict covalent bond symmetry on toroidal lattice
    has_e = (bonds & BOND_E) != 0
    has_w_east = (np.roll(bonds, shift=-1, axis=2) & BOND_W) != 0
    np.testing.assert_array_equal(
        has_e,
        has_w_east,
        err_msg=f"E-W bond asymmetry detected at step {state.step}",
    )

    has_s = (bonds & BOND_S) != 0
    has_n_south = (np.roll(bonds, shift=-1, axis=1) & BOND_N) != 0
    np.testing.assert_array_equal(
        has_s,
        has_n_south,
        err_msg=f"S-N bond asymmetry detected at step {state.step}",
    )


def test_mass_conservation_and_bond_symmetry_1000_steps() -> None:
    """Run 1000 steps on B=4, 32x32 lattices and verify mass & bond symmetry on EVERY step."""
    params = PhysicsParams(
        temperature=0.02,
        energy_inflow=0.35,
        p_diss=0.03,
        p_abiotic=0.005,
        affinity_bias=0.4,
    )
    state = init_lattice(
        batch=4,
        height=32,
        width=32,
        seed=12345,
        nutrient_density=0.45,
        monomer_density=0.15,
    )
    initial_mass = np.sum(state.matter > 0, axis=(1, 2), dtype=np.int64)
    assert_invariants(state, initial_mass)

    peak_bonds = 0
    for _ in range(1000):
        step_lattice(state, params, seed=98765)
        assert_invariants(state, initial_mass)
        n_bonds = int(np.sum(np.unpackbits(state.bonds, axis=None))) // 2
        if n_bonds > peak_bonds:
            peak_bonds = n_bonds

    # Sanity check: the simulation actually formed covalent bonds during the 1000 steps
    assert peak_bonds > 0, "Expected non-zero covalent bonds during active 1000-step run"


def test_determinism_fixed_seed() -> None:
    """Two runs with the same seed must be bit-for-bit identical; different seeds diverge."""
    params = PhysicsParams(temperature=0.02, energy_inflow=0.3)

    s1 = init_lattice(batch=2, height=32, width=32, seed=777, monomer_density=0.15)
    s2 = init_lattice(batch=2, height=32, width=32, seed=777, monomer_density=0.15)
    s3 = init_lattice(batch=2, height=32, width=32, seed=777, monomer_density=0.15)

    for _ in range(200):
        step_lattice(s1, params, seed=4242)
        step_lattice(s2, params, seed=4242)
        step_lattice(s3, params, seed=9999)

    np.testing.assert_array_equal(s1.matter, s2.matter)
    np.testing.assert_array_equal(s1.bonds, s2.bonds)
    np.testing.assert_array_equal(s1.energy, s2.energy)
    np.testing.assert_array_equal(s1.meta, s2.meta)

    assert not np.array_equal(s1.matter, s3.matter), (
        "Different step seeds should produce divergent trajectories"
    )


def test_heat_death_zero_energy_inflow() -> None:
    """Heat Death Test: with energy_inflow=0, bonds, energy, and functional monomers collapse."""
    # Phase A: Warm up with high energy inflow to create abundant monomers, energy, and bonds
    active_params = PhysicsParams(
        temperature=0.015,
        energy_inflow=0.5,
        p_diss=0.02,
        p_abiotic=0.01,
        affinity_bias=0.5,
    )
    state = init_lattice(
        batch=4,
        height=32,
        width=32,
        seed=2026,
        nutrient_density=0.40,
        monomer_density=0.25,
    )
    initial_mass = np.sum(state.matter > 0, axis=(1, 2), dtype=np.int64)

    for _ in range(250):
        step_lattice(state, active_params, seed=111)

    bonds_before = int(np.sum(np.unpackbits(state.bonds, axis=None))) // 2
    monomers_before = int(np.sum(state.matter >= 2))
    energy_before = int(np.sum(state.energy, dtype=np.int64))
    assert bonds_before > 20, f"Warmup produced too few bonds: {bonds_before}"
    assert monomers_before > 100, f"Warmup produced too few monomers: {monomers_before}"
    assert energy_before > 100, f"Warmup produced too little energy: {energy_before}"

    # Phase B: Shut off energy_inflow = 0 and verify Heat Death
    dead_params = PhysicsParams(
        temperature=0.04,
        energy_inflow=0.0,
        p_diss=0.05,
        p_abiotic=0.002,
        affinity_bias=0.5,
    )
    for _ in range(1200):
        step_lattice(state, dead_params, seed=222)
        assert_invariants(state, initial_mass)

    bonds_after = int(np.sum(np.unpackbits(state.bonds, axis=None))) // 2
    monomers_after = int(np.sum(state.matter >= 2))
    energy_after = int(np.sum(state.energy, dtype=np.int64))

    assert energy_after == 0, f"Energy failed to dissipate to 0: {energy_after}"
    assert bonds_after == 0, f"Bonds failed to decay to 0 (frozen crystal?): {bonds_after}"
    assert monomers_after < max(5, int(0.02 * monomers_before)), (
        f"Functional monomers failed to decay: before={monomers_before}, after={monomers_after}"
    )
    # All decayed monomers must have turned into RAW_NUTRIENT (mass conserved!)
    assert int(np.sum(state.matter == RAW_NUTRIENT)) > int(0.95 * np.sum(initial_mass))


def test_no_cheating_static_audit() -> None:
    """Verify simulation code contains no forbidden high-level ALife constructs."""
    cpu_src = Path(__file__).resolve().parents[1] / "src" / "tclg_cpu.py"
    text = cpu_src.read_text(encoding="utf-8")
    forbidden = [
        r"\bclass\s+Organism\b",
        r"\bclass\s+Agent\b",
        r"\bclass\s+Cell\b",
        r"\bclass\s+Genome\b",
        r"\bdef\s+reproduce\b",
        r"\bdef\s+mutate\b",
        r"\bdef\s+fitness\b",
        r"\bdef\s+select\b",
    ]
    for pattern in forbidden:
        assert re.search(pattern, text) is None, f"Forbidden construct matched: {pattern}"
