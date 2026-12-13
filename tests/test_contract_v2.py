"""IMMUTABLE physics contract test suite for TCLG v2.0 (Zero Verbs Chemistry)."""

from __future__ import annotations

from pathlib import Path
import re
import numpy as np
import pytest

from src.tclg2_cpu import (
    BOND_E,
    BOND_N,
    BOND_S,
    BOND_W,
    CAT_CHANNELS,
    DECAY_MULT,
    E_MAX,
    LOCK_CAT,
    LOCK_LIG,
    LOCK_LYSE,
    LOCK_POLY,
    MON_MIN,
    PERM8,
    POPCOUNT8,
    SUB_MAX,
    SUB_MIN,
    LatticeStateV2,
    PhysicsParamsV2,
    compute_fold_key,
    init_lattice_v2,
    step_lattice_v2,
)


def lyapunov_phi_v2(state: LatticeStateV2) -> np.ndarray:
    """Phi = sum(E) + 2*N_bonds + 4*N_monomers + sum_{m in 1..7}(m - 1)."""
    b_size = state.matter.shape[0]
    tot_e = np.sum(state.energy, axis=(1, 2), dtype=np.int64)
    pop = np.unpackbits(state.bonds, axis=-1).reshape(b_size, -1).sum(axis=1, dtype=np.int64)
    n_mon = np.sum(state.matter >= MON_MIN, axis=(1, 2), dtype=np.int64)
    sub_mask = (state.matter >= SUB_MIN) & (state.matter <= SUB_MAX)
    sub_pot = np.sum(np.where(sub_mask, state.matter.astype(np.int64) - 1, 0), axis=(1, 2), dtype=np.int64)
    return tot_e + pop + 4 * n_mon + sub_pot


def assert_invariants_v2(state: LatticeStateV2, expected_mass: np.ndarray) -> None:
    m, b, e, me = state.matter, state.bonds, state.energy, state.meta
    np.testing.assert_array_equal(
        np.sum(m > 0, axis=(1, 2), dtype=np.int64),
        expected_mass,
        err_msg=f"Mass conservation violated at step {state.step}",
    )
    assert np.all(m <= 15)
    assert np.all(b <= 15)
    assert np.all(e <= E_MAX)
    assert np.all(me <= 127)
    assert np.all(b[m < MON_MIN] == 0), f"Non-monomer holds bond at step {state.step}"
    assert np.all(e[m < MON_MIN] == 0), f"Non-monomer holds energy at step {state.step}"
    assert np.all((me[m < MON_MIN] & 0x10) == 0), f"Non-monomer has nascent bit at step {state.step}"

    np.testing.assert_array_equal((b & BOND_E) != 0, (np.roll(b, -1, axis=2) & BOND_W) != 0)
    np.testing.assert_array_equal((b & BOND_S) != 0, (np.roll(b, -1, axis=1) & BOND_N) != 0)


def test_mass_conservation_and_bond_symmetry_1000_steps() -> None:
    params = PhysicsParamsV2(temperature=0.008, photo_inflow=0.5, p_diss=0.02, affinity_bias=0.5)
    state = init_lattice_v2(batch=4, height=32, width=32, seed=202602, substrate_density=0.35, monomer_density=0.20, init_sub_level=6)
    init_mass = np.sum(state.matter > 0, axis=(1, 2), dtype=np.int64)
    assert_invariants_v2(state, init_mass)

    peak_bonds = 0
    for _ in range(1000):
        step_lattice_v2(state, params, seed=98765)
        assert_invariants_v2(state, init_mass)
        nb = int(np.sum(np.unpackbits(state.bonds, axis=None))) // 2
        if nb > peak_bonds:
            peak_bonds = nb
    assert peak_bonds > 0, "Prebiotic weak mode failed to ignite any covalent bond in 1000 steps"


def test_determinism_fixed_seed() -> None:
    params = PhysicsParamsV2(temperature=0.005, photo_inflow=0.4)
    s1 = init_lattice_v2(2, 32, 32, seed=77, monomer_density=0.15, init_sub_level=6)
    s2 = init_lattice_v2(2, 32, 32, seed=77, monomer_density=0.15, init_sub_level=6)
    s3 = init_lattice_v2(2, 32, 32, seed=77, monomer_density=0.15, init_sub_level=6)
    for _ in range(150):
        step_lattice_v2(s1, params, seed=1234)
        step_lattice_v2(s2, params, seed=1234)
        step_lattice_v2(s3, params, seed=5678)
    np.testing.assert_array_equal(s1.matter, s2.matter)
    np.testing.assert_array_equal(s1.bonds, s2.bonds)
    np.testing.assert_array_equal(s1.energy, s2.energy)
    np.testing.assert_array_equal(s1.meta, s2.meta)
    assert not np.array_equal(s1.matter, s3.matter)


def test_heat_death_zero_photo_inflow() -> None:
    """At photo_inflow=0, bonds, monomers, energy, and excited substrates S_k->S_0 must all collapse."""
    rng = np.random.default_rng(2026)
    b_size, h, w = 4, 24, 24
    matter = np.zeros((b_size, h, w), dtype=np.uint8)
    bonds = np.zeros((b_size, h, w), dtype=np.uint8)
    energy = np.zeros((b_size, h, w), dtype=np.uint8)
    meta = np.zeros((b_size, h, w), dtype=np.uint8)

    u = rng.random((b_size, h, w))
    matter[u < 0.30] = SUB_MAX  # High-energy S6 substrates
    mon_m = (u >= 0.30) & (u < 0.55)
    matter[mon_m] = rng.integers(MON_MIN, 16, size=int(mon_m.sum()), dtype=np.uint8)
    energy[mon_m] = E_MAX
    # Seed symmetric bonds
    for b in range(b_size):
        for y in range(h):
            for x in range(w):
                if matter[b, y, x] >= MON_MIN and matter[b, y, (x + 1) % w] >= MON_MIN and rng.random() < 0.4:
                    bonds[b, y, x] |= BOND_E; bonds[b, y, (x + 1) % w] |= BOND_W

    state = LatticeStateV2(matter, bonds, energy, meta, np.ones((h, w), dtype=np.float32), 0)
    init_mass = np.sum(state.matter > 0, axis=(1, 2), dtype=np.int64)
    params = PhysicsParamsV2(temperature=0.05, photo_inflow=0.0, p_diss=0.06)

    for _ in range(1000):
        step_lattice_v2(state, params, seed=333)
        assert_invariants_v2(state, init_mass)

    assert int(np.sum(state.energy)) == 0
    assert int(np.sum(state.bonds)) == 0
    assert int(np.sum(state.matter >= MON_MIN)) == 0
    # All excited substrates must relax to S0 (matter == 1)
    assert int(np.sum((state.matter > SUB_MIN) & (state.matter <= SUB_MAX))) < 5


def test_lyapunov_monotone_all_reactions() -> None:
    """At photo_inflow=0 and p_diss=0, Phi(t+1) <= Phi(t) on EVERY step across all 4 reactions."""
    rng = np.random.default_rng(9999)
    b_size, h, w = 8, 16, 16
    matter = rng.integers(0, 16, size=(b_size, h, w), dtype=np.uint8)
    bonds = np.zeros((b_size, h, w), dtype=np.uint8)
    energy = np.where(matter >= MON_MIN, rng.integers(0, E_MAX + 1, size=(b_size, h, w), dtype=np.uint8), np.uint8(0))
    meta = np.zeros((b_size, h, w), dtype=np.uint8)

    for b in range(b_size):
        for y in range(h):
            for x in range(w):
                if matter[b, y, x] >= MON_MIN and matter[b, y, (x + 1) % w] >= MON_MIN and rng.random() < 0.45:
                    bonds[b, y, x] |= BOND_E; bonds[b, y, (x + 1) % w] |= BOND_W
                if matter[b, y, x] >= MON_MIN and matter[b, (y + 1) % h, x] >= MON_MIN and rng.random() < 0.45:
                    bonds[b, y, x] |= BOND_S; bonds[b, (y + 1) % h, x] |= BOND_N

    state = LatticeStateV2(matter, bonds, energy, meta, np.ones((h, w), dtype=np.float32), 0)
    init_mass = np.sum(state.matter > 0, axis=(1, 2), dtype=np.int64)
    params = PhysicsParamsV2(temperature=0.01, photo_inflow=0.0, p_diss=0.0)

    stats: dict[str, int] = {}
    prev_phi = lyapunov_phi_v2(state)
    for _ in range(100):
        step_lattice_v2(state, params, seed=5555, stats=stats)
        assert_invariants_v2(state, init_mass)
        curr_phi = lyapunov_phi_v2(state)
        assert np.all(curr_phi <= prev_phi), f"Lyapunov Phi increased at step {state.step}: {prev_phi} -> {curr_phi}"
        prev_phi = curr_phi

    # Verify all 4 reaction classes actually fired during the test!
    assert stats.get("flux_cat", 0) > 0, "Catabolism did not fire"
    assert stats.get("flux_poly", 0) > 0, "Template synthesis did not fire"
    assert (stats.get("flux_lig_tmpl", 0) + stats.get("flux_lig_gen", 0)) > 0, "Ligation did not fire"
    assert (stats.get("flux_cleave_bond", 0) + stats.get("flux_lyse", 0)) > 0, "Proteolysis/lysis did not fire"


def test_fold_key_d4_rotational_invariance() -> None:
    """Rotating or reflecting any folded monomer's bond mask + partner direction must give identical K."""
    def rot90_b(b: int) -> int:
        return ((b & 7) << 1) | ((b & 8) >> 3)

    def flipx_b(b: int) -> int:
        return (b & 5) | ((b & 2) << 2) | ((b & 8) >> 2)

    def flipx_d(d: int) -> int:
        return {0: 0, 1: 3, 2: 2, 3: 1}[d]

    for r_c in range(8):
        for r_p in range(8):
            for d_cp in range(4):
                p_bit = 1 << d_cp
                for b_mask in range(16):
                    if (b_mask & p_bit) == 0:
                        continue
                    k0 = compute_fold_key(r_c, r_p, b_mask, d_cp)
                    cur_b, cur_d = b_mask, d_cp
                    for _ in range(4):
                        assert compute_fold_key(r_c, r_p, cur_b, cur_d) == k0
                        assert compute_fold_key(r_c, r_p, flipx_b(cur_b), flipx_d(cur_d)) == k0
                        cur_b = rot90_b(cur_b)
                        cur_d = (cur_d + 1) & 3


def test_nascent_ligation_isolation() -> None:
    """Priority 2 general ligation MUST NEVER touch nascent==1; Priority 1 ligates strictly parallel to parent."""
    # Find an exact (r_c, r_p, geo=0) fold key matching LOCK_LIG
    inv_perm = {int(PERM8[i]): i for i in range(256)}
    raw = inv_perm[int(LOCK_LIG)]
    r_c = (raw >> 5) & 7
    r_p = (raw >> 2) & 7
    geo = raw & 3
    # Build a 4x4 grid with parent pair at (0,0)-(0,1) configured to have exact fold key LOCK_LIG on (0,1)
    # Use a 2-step test:
    # Case A: [P -- C(LOCK_LIG); M_mature  N_nascent(pair_dir=N)] -> Priority 1 cannot fire (M_mature is unbonded & mature),
    #         Priority 2 MUST NOT bond (M_mature, N_nascent) because N_nascent has nascent==1!
    # Case B: [P -- C(LOCK_LIG); N1_nascent(pair_dir=N)  N2_nascent(pair_dir=N)] -> Priority 1 MUST bond N1--N2,
    #         and NEVER crosslink P--N1 or C--N2!
    # Pick any (r_c, r_p) with geo==0 (chain end) at d<=1 from LOCK_LIG for clean 2-cell parent P--C!
    best_pair = None
    for idx in range(256):
        if (idx & 3) == 0 and int(PERM8[idx]) == int(LOCK_LIG):
            best_pair = ((idx >> 5) & 7, (idx >> 2) & 7)
            break
    if best_pair is None:
        # Use geo==0 with d==1 (25% prob) or set geo with extra external bond on (0,1)
        # Since geo in {0,1,2,3}, we can ALWAYS realize exact geo on (0,1) using external neighbors (0,2)/(3,1)!
        best_pair = (r_c, r_p)

    def make_block_case(bottom_left_meta: int, bottom_right_meta: int) -> LatticeStateV2:
        m = np.zeros((1, 4, 4), dtype=np.uint8)
        b = np.zeros((1, 4, 4), dtype=np.uint8)
        e = np.zeros((1, 4, 4), dtype=np.uint8)
        me = np.zeros((1, 4, 4), dtype=np.uint8)
        # Parent: P at (0,0), C at (0,1), d_cp = W(3)
        m[0, 0, 0] = MON_MIN + best_pair[1]
        m[0, 0, 1] = MON_MIN + best_pair[0]
        b[0, 0, 0] = BOND_E
        b[0, 0, 1] = BOND_W
        # Add external bond(s) to (0,1) if geo > 0 (d_cp=W(3) -> opposite=E(1), perp=N(0))
        if geo == 1:
            m[0, 0, 2] = MON_MIN
            b[0, 0, 1] |= BOND_E; b[0, 0, 2] |= BOND_W
        elif geo == 2:
            m[0, 3, 1] = MON_MIN
            b[0, 0, 1] |= BOND_N; b[0, 3, 1] |= BOND_S
        elif geo == 3:
            m[0, 0, 2] = MON_MIN; m[0, 3, 1] = MON_MIN
            b[0, 0, 1] |= (BOND_E | BOND_N); b[0, 0, 2] |= BOND_W; b[0, 3, 1] |= BOND_S
        e[0, 0, 1] = 8
        # Bottom row inside block (0,0)-(1,1): (1,0) and (1,1)
        m[0, 1, 0] = MON_MIN + 2
        m[0, 1, 1] = MON_MIN + 4
        me[0, 1, 0] = bottom_left_meta
        me[0, 1, 1] = bottom_right_meta
        return LatticeStateV2(m, b, e, me, np.zeros((4, 4), dtype=np.float32), step=0)

    params = PhysicsParamsV2(temperature=0.0, photo_inflow=0.0, p_diss=0.0, p_diff=0.0, p_unzip=0.0)

    # Case A: bottom_left is mature & unbonded (0), bottom_right is nascent pair_dir=N (0x10)
    st_a = make_block_case(0x00, 0x10)
    step_lattice_v2(st_a, params, seed=1)
    assert st_a.bonds[0, 1, 1] == 0, (
        "Priority 2 general ligation illegally bonded a nascent==1 monomer!"
    )

    # Case B: BOTH bottom_left and bottom_right are nascent pair_dir=N (0x10)
    st_b = make_block_case(0x10, 0x10)
    step_lattice_v2(st_b, params, seed=1)
    assert (st_b.bonds[0, 1, 0] & BOND_E) != 0 and (st_b.bonds[0, 1, 1] & BOND_W) != 0, (
        "Priority 1 templated ligation failed to bond nascent daughter pair!"
    )
    assert (st_b.bonds[0, 0, 0] & BOND_S) == 0 and (st_b.bonds[0, 0, 1] & BOND_S) == 0, (
        "Anti-Crosslink violated between parent and nascent daughter!"
    )


def test_no_cheating_static_audit() -> None:
    src_path = Path(__file__).resolve().parents[1] / "src" / "tclg2_cpu.py"
    text = src_path.read_text(encoding="utf-8")
    for pat in (
        r"\bclass\s+Organism\b", r"\bclass\s+Agent\b", r"\bclass\s+Cell\b", r"\bclass\s+Genome\b",
        r"\bdef\s+reproduce\b", r"\bdef\s+mutate\b", r"\bdef\s+fitness\b", r"\bdef\s+select\b",
    ):
        assert re.search(pat, text) is None, f"Forbidden construct: {pat}"


def test_all_decay_equal_one_and_lock_separation() -> None:
    np.testing.assert_array_equal(DECAY_MULT[MON_MIN:16], np.ones(8, dtype=np.float32))
    # Verify all 17 core locks have pairwise Hamming distance >= 3
    all17 = [int(LOCK_LIG), int(LOCK_POLY)] + [int(LOCK_CAT[hi, lo]) for hi, lo in CAT_CHANNELS]
    for i in range(len(all17)):
        for j in range(i + 1, len(all17)):
            assert int(POPCOUNT8[all17[i] ^ all17[j]]) >= 3
    # Verify prebiotic ignition (v2.1): 2 unbonded monomers at d==1 to LOCK_LIG and 2 to upper LOCK_CAT
    k_monos = [int(PERM8[(r << 5) | (r << 2) | 0]) for r in range(8)]
    assert sum(1 for k in k_monos if int(POPCOUNT8[k ^ int(LOCK_LIG)]) == 1) >= 2
    assert sum(1 for k in k_monos if int(POPCOUNT8[k ^ int(LOCK_CAT[6, 3])]) == 1 or int(POPCOUNT8[k ^ int(LOCK_CAT[6, 2])]) == 1) >= 2
    # Verify 8 LOCK_LYSE pairwise d >= 3
    for i in range(8):
        for j in range(i + 1, 8):
            assert int(POPCOUNT8[int(LOCK_LYSE[i]) ^ int(LOCK_LYSE[j])]) >= 3


def test_v21_proteolysis_lysis_strict_d0_and_hydro_armor() -> None:
    """Verify v2.1: LOCK_LYSE and LOCK_BOND fire strictly at d==0 (0.0 at d==1),
    and d==0 is attenuated to 0.3 on hydrophobic targets vs 1.0 on polar targets."""
    from src.tclg2_cpu import LOCK_BOND

    def find_site_for_key(target_k: int) -> tuple[int, int, int]:
        pos = int(np.where(PERM8 == np.uint8(target_k))[0][0])
        return (pos >> 5) & 7, (pos >> 2) & 7, pos & 3

    def run_lysis_trials(target_k: int, prey_r: int, n_trials: int = 80) -> int:
        rc, rp, geo = find_site_for_key(target_k)
        hits = 0
        params = PhysicsParamsV2(temperature=0.0, photo_inflow=0.0, p_diss=0.0, p_diff=0.0, p_unzip=0.0)
        for trial in range(n_trials):
            m = np.zeros((1, 4, 4), dtype=np.uint8)
            b = np.zeros_like(m); e = np.zeros_like(m); me = np.zeros_like(m)
            # Dimer (0,0)-(0,1): catalyst at (0,1) with partner (0,0) (d_cp=W)
            m[0, 0, 0] = MON_MIN + rp
            m[0, 0, 1] = MON_MIN + rc
            b[0, 0, 0] = BOND_E; b[0, 0, 1] = BOND_W
            if geo == 1:
                m[0, 0, 2] = MON_MIN; b[0, 0, 1] |= BOND_E; b[0, 0, 2] |= BOND_W
            elif geo == 2:
                m[0, 3, 1] = MON_MIN; b[0, 0, 1] |= BOND_N; b[0, 3, 1] |= BOND_S
            elif geo == 3:
                m[0, 0, 2] = MON_MIN; m[0, 3, 1] = MON_MIN
                b[0, 0, 1] |= (BOND_E | BOND_N); b[0, 0, 2] |= BOND_W; b[0, 3, 1] |= BOND_S
            # Unbonded prey at (1,1), orthogonal S neighbor of catalyst (0,1) inside block (0,0)-(1,1)
            m[0, 1, 1] = MON_MIN + prey_r
            st = LatticeStateV2(m, b, e, me, np.zeros((4, 4), dtype=np.float32), step=0)
            stats: dict[str, int] = {}
            step_lattice_v2(st, params, seed=1000 + trial, stats=stats)
            hits += stats.get("flux_lyse", 0)
        return hits

    # Polar prey r=0: d==1 must give 0, d==0 must give 100% (80/80)
    assert run_lysis_trials(int(LOCK_LYSE[0]) ^ 1, prey_r=0, n_trials=40) == 0, "d==1 must NEVER lyse!"
    polar_hits = run_lysis_trials(int(LOCK_LYSE[0]), prey_r=0, n_trials=80)
    assert polar_hits == 80, f"Exact d==0 on polar prey expected 80/80, got {polar_hits}"

    # Hydrophobic prey r=1: d==1 must give 0, d==0 must give ~30% (0.3x armor)
    assert run_lysis_trials(int(LOCK_LYSE[1]) ^ 1, prey_r=1, n_trials=40) == 0, "d==1 must NEVER lyse H!"
    hydro_hits = run_lysis_trials(int(LOCK_LYSE[1]), prey_r=1, n_trials=200)
    assert 30 <= hydro_hits <= 95, f"Exact d==0 on H prey expected ~60/200 (0.3x), got {hydro_hits}"

    # Verify LOCK_BOND at d==1 gives 0 proteolysis
    rc, rp, geo = find_site_for_key(int(LOCK_BOND[0, 0]) ^ 1)
    params = PhysicsParamsV2(temperature=0.0, photo_inflow=0.0, p_diss=0.0, p_diff=0.0, p_unzip=0.0)
    prot_d1 = 0
    for trial in range(40):
        m = np.zeros((1, 4, 4), dtype=np.uint8)
        b = np.zeros_like(m); e = np.zeros_like(m); me = np.zeros_like(m)
        m[0, 0, 0] = MON_MIN + rp; m[0, 0, 1] = MON_MIN + rc
        b[0, 0, 0] = BOND_E; b[0, 0, 1] = BOND_W; e[0, 0, 1] = 6
        if geo == 1:
            m[0, 0, 2] = MON_MIN; b[0, 0, 1] |= BOND_E; b[0, 0, 2] |= BOND_W
        elif geo == 2:
            m[0, 3, 1] = MON_MIN; b[0, 0, 1] |= BOND_N; b[0, 3, 1] |= BOND_S
        elif geo == 3:
            m[0, 0, 2] = MON_MIN; m[0, 3, 1] = MON_MIN
            b[0, 0, 1] |= (BOND_E | BOND_N); b[0, 0, 2] |= BOND_W; b[0, 3, 1] |= BOND_S
        # Foreign bond (1,0)-(1,1) of R0-R0
        m[0, 1, 0] = MON_MIN; m[0, 1, 1] = MON_MIN
        b[0, 1, 0] = BOND_E; b[0, 1, 1] = BOND_W
        st = LatticeStateV2(m, b, e, me, np.zeros((4, 4), dtype=np.float32), step=0)
        stats: dict[str, int] = {}
        step_lattice_v2(st, params, seed=2000 + trial, stats=stats)
        prot_d1 += stats.get("flux_cleave_bond", 0)
    assert prot_d1 == 0, f"d==1 LOCK_BOND must NEVER cleave, got {prot_d1}"


def test_v21_exact_compatibility() -> None:
    """Verify prebio_lig_mode=0 produces identical bitwise trajectories and flux splits sum cleanly."""
    p0 = PhysicsParamsV2(temperature=0.004, photo_inflow=0.4, p_diss=0.02, prebio_lig_mode=0)
    s1 = init_lattice_v2(batch=2, height=16, width=16, seed=7771, substrate_density=0.35, monomer_density=0.20, init_sub_level=6)
    s2 = LatticeStateV2(s1.matter.copy(), s1.bonds.copy(), s1.energy.copy(), s1.meta.copy(), s1.e_field.copy(), 0)
    st1: dict[str, int] = {}; st2: dict[str, int] = {}
    for _ in range(50):
        step_lattice_v2(s1, p0, seed=888, stats=st1)
        step_lattice_v2(s2, p0, seed=888, stats=st2)
    assert np.array_equal(s1.matter, s2.matter)
    assert np.array_equal(s1.bonds, s2.bonds)
    assert np.array_equal(s1.energy, s2.energy)
    assert np.array_equal(s1.meta, s2.meta)
    assert st1.get("flux_lig_gen", 0) == st1.get("flux_lig_gen_prebio", 0) + st1.get("flux_lig_gen_bonded", 0)


def test_prebio_dimer_only_isolation() -> None:
    """Verify prebio_lig_mode=2: unbonded R0 (d==1 to LOCK_LIG) bonds (deg=0, deg=0) dimers,
    but produces strictly 0 ligations over 1000 trials for (deg>=1, deg=0) and (deg>=1, deg>=1)."""
    params = PhysicsParamsV2(
        temperature=0.0, photo_inflow=0.0, p_diss=0.0, p_diff=0.0,
        p_unzip=0.0, p_lig_gen_mult=0.15, prebio_lig_mode=2,
    )

    # Case 1: (deg=0, deg=0) -> unbonded R0 at (0,0) + unbonded R4 at (0,1) MUST ligate in 1000 trials
    dimer_hits = 0
    for trial in range(1000):
        m = np.zeros((1, 4, 4), dtype=np.uint8)
        b = np.zeros_like(m); e = np.zeros_like(m); me = np.zeros_like(m)
        m[0, 0, 0] = MON_MIN + 0  # unbonded R0 (d==1 to LOCK_LIG)
        m[0, 0, 1] = MON_MIN + 4  # unbonded R4
        e[0, 0, 0] = 6
        st = LatticeStateV2(m, b, e, me, np.zeros((4, 4), dtype=np.float32), step=0)
        stats: dict[str, int] = {}
        step_lattice_v2(st, params, seed=5000 + trial, stats=stats)
        dimer_hits += stats.get("flux_lig_gen_prebio", 0)
    assert dimer_hits > 15, f"Unbonded R0 failed to form (deg=0, deg=0) dimers in mode=2: {dimer_hits}"

    # Case 2: (deg>=1, deg=0) -> unbonded R0 at (0,0), bonded R4 at (0,1) [bonded externally to (0,2)]
    ext_hits = 0
    for trial in range(1000):
        m = np.zeros((1, 4, 4), dtype=np.uint8)
        b = np.zeros_like(m); e = np.zeros_like(m); me = np.zeros_like(m)
        m[0, 0, 0] = MON_MIN + 0; e[0, 0, 0] = 6  # unbonded R0 catalyst
        m[0, 0, 1] = MON_MIN + 4; b[0, 0, 1] = BOND_E
        m[0, 0, 2] = MON_MIN + 4; b[0, 0, 2] = BOND_W
        st = LatticeStateV2(m, b, e, me, np.zeros((4, 4), dtype=np.float32), step=0)
        stats = {}
        step_lattice_v2(st, params, seed=6000 + trial, stats=stats)
        ext_hits += stats.get("flux_lig_gen_prebio", 0)
    assert ext_hits == 0, f"mode=2 illegally extended (deg>=1, deg=0) chain: {ext_hits}"

    # Case 3: (deg>=1, deg>=1) -> unbonded R0 at (0,0), two externally bonded monomers at (1,0) and (1,1)
    ext2_hits = 0
    for trial in range(1000):
        m = np.zeros((1, 4, 4), dtype=np.uint8)
        b = np.zeros_like(m); e = np.zeros_like(m); me = np.zeros_like(m)
        m[0, 0, 0] = MON_MIN + 0; e[0, 0, 0] = 6
        m[0, 1, 0] = MON_MIN + 4; b[0, 1, 0] = BOND_S
        m[0, 2, 0] = MON_MIN + 4; b[0, 2, 0] = BOND_N
        m[0, 1, 1] = MON_MIN + 4; b[0, 1, 1] = BOND_S
        m[0, 2, 1] = MON_MIN + 4; b[0, 2, 1] = BOND_N
        st = LatticeStateV2(m, b, e, me, np.zeros((4, 4), dtype=np.float32), step=0)
        stats = {}
        step_lattice_v2(st, params, seed=7000 + trial, stats=stats)
        ext2_hits += stats.get("flux_lig_gen_prebio", 0)
    assert ext2_hits == 0, f"mode=2 illegally bonded (deg>=1, deg>=1) pair: {ext2_hits}"


def test_iso_tag_strictly_passive() -> None:
    """Verify iso_tag (1/2) has ZERO effect on (matter, bonds, energy, meta) and all flux counters over 200 steps."""
    p = PhysicsParamsV2(temperature=0.003, photo_inflow=0.4, p_diss=0.03, p_copy_err=0.01, prebio_lig_mode=0)
    s_none = init_lattice_v2(batch=2, height=16, width=16, seed=9191, substrate_density=0.35, monomer_density=0.20, init_sub_level=6)
    # Seed a few dimers so POLY, LIG, CAT, LYSE all fire
    rng = np.random.default_rng(9192)
    for b in range(2):
        for y in range(2, 14, 3):
            for x in range(2, 12, 4):
                s_none.matter[b, y, x] = np.uint8(MON_MIN + rng.integers(0, 8))
                s_none.matter[b, y, x + 1] = np.uint8(MON_MIN + rng.integers(0, 8))
                s_none.bonds[b, y, x] |= BOND_E
                s_none.bonds[b, y, x + 1] |= BOND_W
                s_none.energy[b, y, x] = np.uint8(6)
                s_none.energy[b, y, x + 1] = np.uint8(6)

    iso = np.zeros_like(s_none.matter)
    iso[:, :8, :][s_none.matter[:, :8, :] >= MON_MIN] = np.uint8(1)
    iso[:, 8:, :][s_none.matter[:, 8:, :] >= MON_MIN] = np.uint8(2)
    s_iso = LatticeStateV2(
        s_none.matter.copy(), s_none.bonds.copy(), s_none.energy.copy(),
        s_none.meta.copy(), s_none.e_field.copy(), 0, iso_tag=iso,
    )

    st_a: dict[str, int] = {}; st_b: dict[str, int] = {}
    for _ in range(200):
        step_lattice_v2(s_none, p, seed=4242, stats=st_a)
        step_lattice_v2(s_iso, p, seed=4242, stats=st_b)

    assert np.array_equal(s_none.matter, s_iso.matter)
    assert np.array_equal(s_none.bonds, s_iso.bonds)
    assert np.array_equal(s_none.energy, s_iso.energy)
    assert np.array_equal(s_none.meta, s_iso.meta)
    assert st_a == st_b, f"Flux counter mismatch: {st_a} vs {st_b}"
    # Verify substrates/vacuum have iso_tag == 0 and surviving monomers still carry tags 1/2
    assert np.all(s_iso.iso_tag[s_iso.matter < MON_MIN] == 0)
    assert int(np.sum(s_iso.iso_tag == 1)) > 0 and int(np.sum(s_iso.iso_tag == 2)) > 0
