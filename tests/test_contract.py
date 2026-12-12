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
    ANCHOR,
    BOND,
    BOND_E,
    BOND_N,
    BOND_S,
    BOND_W,
    DECAY_MULT,
    E_MAX,
    E_MAX_TABLE,
    MEMB,
    RAW_NUTRIENT,
    SYNTH,
    WIRE,
    LatticeState,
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
    assert np.all(meta <= 127), f"meta > 127 at step {state.step}"
    assert np.all((meta[matter < 2] & 0x10) == 0), (
        f"VACUUM or RAW_NUTRIENT has nascent bit set at step {state.step}"
    )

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
        template_mode=1,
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
        bg_inflow_ratio=0.15,  # Fast warmup to populate >20 initial bonds before Heat Death Phase B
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


def _lyapunov_phi(state: LatticeState) -> np.ndarray:
    """Compute per-world thermodynamic potential Phi = sum(energy) + 2*N_bonds + 3*N_monomers."""
    total_e = np.sum(state.energy, axis=(1, 2), dtype=np.int64)
    # Each undirected bond sets 2 bits across the lattice, so popcount sum == 2 * N_bonds
    pop = np.unpackbits(state.bonds, axis=-1).reshape(state.bonds.shape[0], -1).sum(axis=1, dtype=np.int64)
    n_mon = np.sum(state.matter >= 2, axis=(1, 2), dtype=np.int64)
    return total_e + pop + 3 * n_mon


def test_lyapunov_non_increasing_all_14_monomers() -> None:
    """At energy_inflow=0, no monomer operation may ever increase Phi = sum(E) + 2*N_bonds."""
    params = PhysicsParams(
        temperature=0.02,
        energy_inflow=0.0,
        p_diss=0.0,  # Zero passive dissipation to test pure catalytic/control energy balance!
        p_abiotic=0.0,
        affinity_bias=0.4,
        template_mode=1,
    )
    # Build 14 worlds (one focused on each monomer type 2..15 mixed with neighbors & bonds)
    # plus 2 fully random mixed worlds
    b_size, h, w = 16, 16, 16
    rng = np.random.default_rng(31415)
    matter = np.zeros((b_size, h, w), dtype=np.uint8)
    bonds = np.zeros((b_size, h, w), dtype=np.uint8)
    energy = rng.integers(0, E_MAX + 1, size=(b_size, h, w), dtype=np.uint8)
    meta = rng.integers(0, 16, size=(b_size, h, w), dtype=np.uint8)

    for idx in range(14):
        m_type = idx + 2
        # Populate 40% with target monomer, 30% with random other monomers, 20% RAW_NUTRIENT, 10% VACUUM
        u = rng.random((h, w))
        grid = np.zeros((h, w), dtype=np.uint8)
        grid[u < 0.40] = m_type
        grid[(u >= 0.40) & (u < 0.70)] = rng.integers(2, 16, size=int(((u >= 0.40) & (u < 0.70)).sum()), dtype=np.uint8)
        grid[(u >= 0.70) & (u < 0.90)] = RAW_NUTRIENT
        matter[idx] = grid

    for idx in (14, 15):
        matter[idx] = rng.integers(0, 16, size=(h, w), dtype=np.uint8)
    energy = np.minimum(energy, E_MAX_TABLE[matter])

    # Seed valid symmetric bonds between adjacent functional monomers
    for b in range(b_size):
        for y in range(h):
            for x in range(w):
                if matter[b, y, x] >= 2 and matter[b, y, (x + 1) % w] >= 2 and rng.random() < 0.35:
                    bonds[b, y, x] |= BOND_E
                    bonds[b, y, (x + 1) % w] |= BOND_W
                if matter[b, y, x] >= 2 and matter[b, (y + 1) % h, x] >= 2 and rng.random() < 0.35:
                    bonds[b, y, x] |= BOND_S
                    bonds[b, (y + 1) % h, x] |= BOND_N

    state = LatticeState(
        matter=matter,
        bonds=bonds,
        energy=energy,
        meta=meta,
        e_field=np.ones((h, w), dtype=np.float32),
        step=0,
    )
    initial_mass = np.sum(state.matter > 0, axis=(1, 2), dtype=np.int64)
    assert_invariants(state, initial_mass)

    prev_phi = _lyapunov_phi(state)
    for _ in range(80):
        step_lattice(state, params, seed=555)
        assert_invariants(state, initial_mass)
        curr_phi = _lyapunov_phi(state)
        assert np.all(curr_phi <= prev_phi), (
            f"Lyapunov potential Phi increased at step {state.step}: "
            f"prev={prev_phi}, curr={curr_phi}"
        )
        prev_phi = curr_phi


def test_polymer_pivot_and_kink_invariants() -> None:
    """Verify Degree-1 Pivot and Degree-2 Kink Flip move bonded polymers while conserving bonds/mass/energy."""
    # Set temperature > 0 for p_poly_move, but test exact conservation on steps where no bond breaks
    # We use two small worlds: World 0 has a dimer (pivot), World 1 has a 3-cell L-kink (kink flip).
    h, w = 8, 8
    matter = np.zeros((2, h, w), dtype=np.uint8)
    bonds = np.zeros((2, h, w), dtype=np.uint8)
    energy = np.zeros((2, h, w), dtype=np.uint8)
    meta = np.zeros((2, h, w), dtype=np.uint8)

    # World 0: dimer at (2,2)-(2,3)
    matter[0, 2, 2] = WIRE
    matter[0, 2, 3] = WIRE
    bonds[0, 2, 2] = BOND_E
    bonds[0, 2, 3] = BOND_W
    energy[0, 2, 2] = 5

    # World 1: 3-cell L-kink at (2,2)-(2,3)-(3,2)
    matter[1, 2, 2] = WIRE
    matter[1, 2, 3] = WIRE
    matter[1, 3, 2] = WIRE
    bonds[1, 2, 2] = BOND_E | BOND_S
    bonds[1, 2, 3] = BOND_W
    bonds[1, 3, 2] = BOND_N
    energy[1, 2, 2] = 7

    state = LatticeState(
        matter=matter,
        bonds=bonds,
        energy=energy,
        meta=meta,
        e_field=np.zeros((h, w), dtype=np.float32),
        step=0,
    )
    initial_mass = np.sum(state.matter > 0, axis=(1, 2), dtype=np.int64)
    orig_m0 = matter[0].copy()
    orig_m1 = matter[1].copy()

    # Use tiny T=0.001 with high p_poly_move_scale=500 so pivot/kink happens rapidly while bond-break ~0
    params = PhysicsParams(
        temperature=0.001,
        energy_inflow=0.0,
        p_diss=0.0,
        p_abiotic=0.0,
        p_poly_move_scale=500.0,
    )
    moved_0 = False
    moved_1 = False
    for _ in range(30):
        step_lattice(state, params, seed=101)
        assert_invariants(state, initial_mass)
        if not np.array_equal(state.matter[0], orig_m0):
            moved_0 = True
        if not np.array_equal(state.matter[1], orig_m1):
            moved_1 = True

    assert moved_0, "Dimer failed to perform Degree-1 Pivot"
    assert moved_1, "L-trimer failed to perform Degree-2 Kink Flip"


def test_memb_no_diagonal_tunneling() -> None:
    """A closed 1-cell bonded MEMB ring must completely trap internal RAW_NUTRIENT against diffusion."""
    h, w = 8, 8
    matter = np.zeros((1, h, w), dtype=np.uint8)
    bonds = np.zeros((1, h, w), dtype=np.uint8)
    energy = np.zeros((1, h, w), dtype=np.uint8)
    meta = np.zeros((1, h, w), dtype=np.uint8)

    # Closed 4x4 MEMB ring around interior (3,3), (3,4), (4,3), (4,4):
    # Perimeter cells: y in 2..5, x in 2..5 on boundary
    ring = [
        (2, 2), (2, 3), (2, 4), (2, 5),
        (3, 5), (4, 5), (5, 5),
        (5, 4), (5, 3), (5, 2),
        (4, 2), (3, 2),
    ]
    for y, x in ring:
        matter[0, y, x] = MEMB
    # Bond consecutive ring cells
    for i in range(len(ring)):
        y1, x1 = ring[i]
        y2, x2 = ring[(i + 1) % len(ring)]
        dy, dx = y2 - y1, x2 - x1
        if dy == 0 and dx == 1:
            bonds[0, y1, x1] |= BOND_E
            bonds[0, y2, x2] |= BOND_W
        elif dy == 0 and dx == -1:
            bonds[0, y1, x1] |= BOND_W
            bonds[0, y2, x2] |= BOND_E
        elif dy == 1 and dx == 0:
            bonds[0, y1, x1] |= BOND_S
            bonds[0, y2, x2] |= BOND_N
        elif dy == -1 and dx == 0:
            bonds[0, y1, x1] |= BOND_N
            bonds[0, y2, x2] |= BOND_S

    # Place RAW_NUTRIENT strictly inside the ring
    matter[0, 3, 3] = RAW_NUTRIENT
    matter[0, 4, 4] = RAW_NUTRIENT

    state = LatticeState(
        matter=matter,
        bonds=bonds,
        energy=energy,
        meta=meta,
        e_field=np.zeros((h, w), dtype=np.float32),
        step=0,
    )
    initial_mass = np.sum(state.matter > 0, axis=(1, 2), dtype=np.int64)
    assert_invariants(state, initial_mass)

    # T=0 so ring stays intact, p_diff=1.0 and memb_barrier=1.0 to maximally stress-test tunneling
    params = PhysicsParams(
        temperature=0.0,
        energy_inflow=0.0,
        p_diss=0.0,
        p_abiotic=0.0,
        p_diff=1.0,
        memb_barrier=1.0,
    )
    for _ in range(200):
        step_lattice(state, params, seed=777)
        assert_invariants(state, initial_mass)
        interior = state.matter[0, 3:5, 3:5]
        assert int(np.sum(interior == RAW_NUTRIENT)) == 2, (
            f"RAW_NUTRIENT tunneled out of closed 1-cell MEMB ring at step {state.step}"
        )


def test_no_hidden_decay_discounts() -> None:
    """Zero-Cheat Decay Audit (v1.3): ALL 14 monomer decay multipliers and bond factors must be 1.0."""
    np.testing.assert_array_equal(
        DECAY_MULT[2:16],
        np.ones(14, dtype=np.float32),
        err_msg="Hidden monomer decay discount detected in DECAY_MULT!",
    )
    default_p = PhysicsParams()
    assert default_p.memb_decay_factor == 1.0, (
        f"Expected memb_decay_factor=1.0, got {default_p.memb_decay_factor}"
    )
    assert default_p.bg_inflow_ratio == 0.0, (
        f"Expected bg_inflow_ratio=0.0, got {default_p.bg_inflow_ratio}"
    )


def test_no_harv_no_life_in_light() -> None:
    """At bg_inflow_ratio=0, p_abiotic=0, max light (inflow=1.0), a SYNTH+BOND+ANCH+MEMB
    polymer without HARV (and without prey) MUST completely die out."""
    b_size, h, w = 2, 16, 16
    rng = np.random.default_rng(202613)
    matter = np.zeros((b_size, h, w), dtype=np.uint8)
    matter[rng.random((b_size, h, w)) < 0.45] = RAW_NUTRIENT
    bonds = np.zeros((b_size, h, w), dtype=np.uint8)
    energy = np.zeros((b_size, h, w), dtype=np.uint8)
    meta = np.zeros((b_size, h, w), dtype=np.uint8)

    # Seed a 4-cell bonded chain SYNTH-BOND-ANCH-MEMB with initial charge=6 in full light
    for b in range(b_size):
        chain = [SYNTH, BOND, ANCHOR, MEMB]
        for i, m_id in enumerate(chain):
            matter[b, 8, 6 + i] = m_id
            energy[b, 8, 6 + i] = 6
            if i > 0:
                bonds[b, 8, 6 + i] |= BOND_W
            if i < len(chain) - 1:
                bonds[b, 8, 6 + i] |= BOND_E

    state = LatticeState(
        matter=matter,
        bonds=bonds,
        energy=energy,
        meta=meta,
        e_field=np.ones((h, w), dtype=np.float32),
        step=0,
    )
    initial_mass = np.sum(state.matter > 0, axis=(1, 2), dtype=np.int64)
    params = PhysicsParams(
        temperature=0.04,
        energy_inflow=1.0,
        bg_inflow_ratio=0.0,
        p_diss=0.05,
        p_abiotic=0.0,
        memb_decay_factor=1.0,
    )
    for _ in range(1200):
        step_lattice(state, params, seed=9191)
        assert_invariants(state, initial_mass)

    assert int(np.sum(state.energy)) == 0, f"Non-HARV polymer retained energy in light: {int(np.sum(state.energy))}"
    assert int(np.sum(state.bonds)) == 0, f"Non-HARV polymer retained bonds in light: {int(np.sum(state.bonds))}"
    assert int(np.sum(state.matter >= 2)) == 0, (
        f"Non-HARV polymer failed to die out in light: {int(np.sum(state.matter >= 2))} monomers left"
    )


def test_v13_exact_compatibility() -> None:
    """When template_mode=0 and light_drift_period=0, v1.4 never sets H-bond bits (meta <= 15)."""
    params = PhysicsParams(
        temperature=0.01,
        energy_inflow=0.5,
        bg_inflow_ratio=0.0,
        p_abiotic=0.0,
        template_mode=0,
        light_drift_period=0,
    )
    state = init_lattice(batch=2, height=16, width=16, seed=1414, monomer_density=0.20)
    init_mass = np.sum(state.matter > 0, axis=(1, 2), dtype=np.int64)
    for _ in range(100):
        step_lattice(state, params, seed=1414)
        assert_invariants(state, init_mass)
        assert np.all(state.meta <= 15), f"H-bond bits leaked in template_mode=0 at step {state.step}"


def test_no_crosslink_parent_daughter() -> None:
    """Anti-Crosslink unit test: on [SYNTH-BOND; SYNTH' BOND'] with nascent=1, pair_dir=N(0),
    BOND MUST ligate strictly SYNTH'-BOND' and NEVER crosslink SYNTH-SYNTH' or BOND-BOND'."""
    h, w = 4, 4
    matter = np.zeros((1, h, w), dtype=np.uint8)
    bonds = np.zeros((1, h, w), dtype=np.uint8)
    energy = np.zeros((1, h, w), dtype=np.uint8)
    meta = np.zeros((1, h, w), dtype=np.uint8)

    # Top row (parent): (0,0) SYNTH -- (0,1) BOND
    matter[0, 0, 0] = SYNTH
    matter[0, 0, 1] = BOND
    bonds[0, 0, 0] = BOND_E
    bonds[0, 0, 1] = BOND_W
    energy[0, 0, 1] = 6  # charged parent BOND

    # Bottom row (nascent daughter, pair_dir=N=0 -> meta = 0x10 | (0 << 5) = 0x10)
    matter[0, 1, 0] = SYNTH
    matter[0, 1, 1] = BOND
    meta[0, 1, 0] = 0x10
    meta[0, 1, 1] = 0x10

    state = LatticeState(matter, bonds, energy, meta, np.zeros((h, w), dtype=np.float32), step=0)
    params = PhysicsParams(
        temperature=0.0,
        energy_inflow=0.0,
        p_diss=0.0,
        p_abiotic=0.0,
        p_diff=0.0,
        template_mode=1,
        p_unzip=0.0,
    )
    # Step 0 has Margolus offset (0, 0), so (0,0)-(0,1)-(1,1)-(1,0) is one exact 2x2 block!
    step_lattice(state, params, seed=42)

    # Parent-daughter vertical crosslinks MUST remain 0
    assert (state.bonds[0, 0, 0] & BOND_S) == 0, "Crosslink formed on SYNTH-SYNTH'!"
    assert (state.bonds[0, 0, 1] & BOND_S) == 0, "Crosslink formed on BOND-BOND'!"
    assert (state.bonds[0, 1, 0] & BOND_N) == 0, "Crosslink formed on SYNTH'-SYNTH!"
    assert (state.bonds[0, 1, 1] & BOND_N) == 0, "Crosslink formed on BOND'-BOND!"
    # Daughter horizontal bond SYNTH'-BOND' MUST have formed!
    assert (state.bonds[0, 1, 0] & BOND_E) != 0, "Templated daughter bond SYNTH'-BOND' failed to form!"
    assert (state.bonds[0, 1, 1] & BOND_W) != 0, "Templated daughter bond BOND'-SYNTH' failed to form!"
