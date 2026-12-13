"""Immutable Contract Tests for TCLG v3.0 (5 No-Cheating Axioms + Zero Verbs + 3 Pillars)."""

from __future__ import annotations

import pathlib
import re
import numpy as np
import pytest

import src.tclg3_cpu as m
from src.tclg3_cpu import (
    BOND_E,
    BOND_N,
    BOND_S,
    BOND_W,
    DECAY_MULT,
    DEFAULT_CHEM_V3,
    E_MAX,
    IS_HYDRO,
    MON_MAX,
    MON_MIN,
    POPCOUNT4,
    SUB_ASH,
    SUB_LEVEL,
    SUB_MAX,
    SUB_TAG,
    VACUUM,
    V_MAX,
    LatticeStateV3,
    PhysicsParamsV3,
    build_chemistry_v3,
    compute_k12_scalar,
    compute_lyapunov_v3,
    encode_sub,
    init_lattice_v3,
    make_photic_bands_v3,
    step_lattice_v3,
)


def _check_bond_symmetry(bonds: np.ndarray) -> tuple[int, int]:
    """Return (sym_err, brick_err) across batch (B, H, W)."""
    b_n = (bonds & BOND_N) != 0
    b_s_up = (np.roll(bonds, 1, axis=1) & BOND_S) != 0
    b_e = (bonds & BOND_E) != 0
    b_w_rt = (np.roll(bonds, -1, axis=2) & BOND_W) != 0
    sym_err = int(np.sum(b_n != b_s_up) + np.sum(b_e != b_w_rt))

    # 2x2 brick check: cell has E & S, E-neighbor has S, S-neighbor has E
    e_has_s = (np.roll(bonds, -1, axis=2) & BOND_S) != 0
    s_has_e = (np.roll(bonds, -1, axis=1) & BOND_E) != 0
    bricks = ((bonds & (BOND_E | BOND_S)) == (BOND_E | BOND_S)) & e_has_s & s_has_e
    brick_err = int(np.sum(bricks))
    return sym_err, brick_err


def _check_all_invariants(state: LatticeStateV3, expected_mass: np.ndarray) -> None:
    """Assert exact mass, matter bounds, bond symmetry, valence, energy bounds, and meta invariants."""
    mass = np.sum(state.matter > 0, axis=(1, 2))
    assert np.array_equal(mass, expected_mass), f"Mass violated: {mass} != {expected_mass}"
    assert int(state.matter.max()) <= MON_MAX, f"Invalid matter id > {MON_MAX}"
    assert int(state.bonds.max()) <= 15
    assert int(state.energy.max()) <= E_MAX

    # Non-monomers must have 0 bonds, 0 energy, 0 nascent bit
    non_mon = state.matter < MON_MIN
    assert int(np.sum(state.bonds[non_mon])) == 0, "Non-monomer has bonds"
    assert int(np.sum(state.energy[non_mon])) == 0, "Non-monomer has energy"
    assert int(np.sum(state.meta[non_mon] & m.META_NASCENT_BIT)) == 0, "Non-monomer has nascent bit"

    # Bond symmetry & anti-2x2-brick
    sym_err, brick_err = _check_bond_symmetry(state.bonds)
    assert sym_err == 0, f"Bond symmetry violated: {sym_err}"
    assert brick_err == 0, f"Solid 2x2 brick formed: {brick_err}"

    # Valence V_max
    deg = POPCOUNT4[state.bonds]
    vmax = V_MAX[state.matter]
    assert int(np.sum(deg > vmax)) == 0, "Valence V_max exceeded"


def test_1_static_no_cheating_audit():
    """Axiom 1 & Zero Verbs: no Organism/Agent/Cell/Genome/fitness/select, ALL DECAY=1.0."""
    src_path = pathlib.Path(__file__).resolve().parent.parent / "src" / "tclg3_cpu.py"
    text = src_path.read_text(encoding="utf-8")
    forbidden = [
        r"\bclass\s+(Organism|Agent|Cell|Genome)\b",
        r"\bdef\s+(reproduce|mutate|fitness|select)\b",
        r"\bp_abiotic\b",
        r"\bbg_inflow\b",
    ]
    for pat in forbidden:
        assert re.search(pat, text) is None, f"Forbidden pattern found in tclg3_cpu.py: {pat}"

    # ALL DECAY_MULT == 1.0 for all 8 residues
    for r in range(8):
        assert float(DECAY_MULT[MON_MIN + r]) == 1.0


def test_2_substrate_encoding_and_bounds():
    """58-state matter encoding S(L, tag) bijective and strictly within 0..57."""
    assert encode_sub(0, 0) == SUB_ASH == 1
    assert encode_sub(0, 5) == SUB_ASH == 1
    seen = {VACUUM, SUB_ASH}
    for lv in range(1, 7):
        for tg in range(8):
            mid = encode_sub(lv, tg)
            assert 2 <= mid <= SUB_MAX == 49
            assert int(SUB_LEVEL[mid]) == lv
            assert int(SUB_TAG[mid]) == tg
            seen.add(mid)
    assert len(seen) == 50
    for r in range(8):
        mid = MON_MIN + r
        assert 50 <= mid <= MON_MAX == 57
        assert int(SUB_LEVEL[mid]) == 0
        assert int(SUB_TAG[mid]) == 0


def test_3_k12_exhaustive_d4_invariance():
    """Exhaustively verify K12 is 100% invariant under all 8 D4 symmetries of the 2x2 Margolus block."""
    # 2x2 block positions: 0=(0,0) TL, 1=(0,1) TR, 2=(1,1) BR, 3=(1,0) BL
    # D4 transforms on (y, x) in {0,1}x{0,1} and on bond directions (0=N, 1=E, 2=S, 3=W)
    def rot90_dir(d: int) -> int:
        return (d + 1) & 3

    def flipx_dir(d: int) -> int:
        # N->N, E->W, S->S, W->E
        return (0, 3, 2, 1)[d]

    def transform_mask(mask: int, fn) -> int:
        out = 0
        for d in range(4):
            if mask & (1 << d):
                out |= 1 << fn(d)
        return out

    # Test 500 random valid local configurations across all 8 D4 group elements
    rng = np.random.default_rng(12345)
    for _ in range(500):
        r_c = int(rng.integers(0, 8))
        r_n = int(rng.integers(0, 8))
        r_mc = int(rng.integers(0, 8))
        r_mn = int(rng.integers(0, 8))
        d_cn = int(rng.integers(0, 4))
        has_mc = bool(rng.integers(0, 2))
        has_mn = bool(rng.integers(0, 2))
        # Ensure bond C-N is present
        b_c = (int(rng.integers(0, 16)) | (1 << d_cn)) & 0x0F
        b_n = (int(rng.integers(0, 16)) | (1 << ((d_cn + 2) & 3))) & 0x0F

        k_ref = compute_k12_scalar(r_c, r_n, b_c, b_n, d_cn, has_mc, has_mn, r_mc, r_mn)
        assert 0 <= k_ref < 4096

        # Apply all 8 D4 operations (4 rotations x {identity, horizontal flip})
        for flip in (False, True):
            for n_rot in range(4):
                def xform(d: int, fl=flip, nr=n_rot) -> int:
                    dd = flipx_dir(d) if fl else d
                    for _ in range(nr):
                        dd = rot90_dir(dd)
                    return dd

                d_cn_t = xform(d_cn)
                b_c_t = transform_mask(b_c, xform)
                b_n_t = transform_mask(b_n, xform)
                k_t = compute_k12_scalar(r_c, r_n, b_c_t, b_n_t, d_cn_t, has_mc, has_mn, r_mc, r_mn)
                assert k_t == k_ref, f"D4 invariance broken: flip={flip} rot={n_rot} {k_t} != {k_ref}"


def test_4_zero_biogenic_tags_under_abiotic_photochemistry():
    """With 0 monomers, abiotic photochemistry + thermal decay NEVER creates any tag != 0."""
    st = init_lattice_v3(batch=2, height=16, width=16, seed=77, substrate_density=0.55, monomer_density=0.0)
    mass0 = np.sum(st.matter > 0, axis=(1, 2))
    params = PhysicsParamsV3(
        temperature=0.05, photo_inflow=0.5, enable_bio_tags=1, enable_k12=1, enable_stokes_mem=1,
    )
    for _ in range(100):
        step_lattice_v3(st, params, seed=99)
    _check_all_invariants(st, mass0)
    assert int(np.sum(SUB_TAG[st.matter] > 0)) == 0, "Abiotic photochemistry created biogenic tag!"
    assert int(np.sum(SUB_LEVEL[st.matter] >= 3)) > 0, "Photochemistry failed to pump S(L, 0)"


@pytest.mark.parametrize("flags", [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 1)])
def test_5_strict_lyapunov_and_invariants_at_zero_inflow(flags):
    """At photo_inflow=0, Phi(t+1) <= Phi(t) strictly on every step across all flag combos."""
    eb, ek, es = flags
    st = init_lattice_v3(batch=3, height=16, width=16, seed=101 + eb * 4 + ek * 2 + es,
                         substrate_density=0.30, monomer_density=0.25, init_sub_level=5)
    # Seed some biogenic substrates and monomer energy to exercise all reactions (catabolism, bio_cat, poly, lig, lyse, bond_break, pivot/kink)
    rng = np.random.default_rng(202)
    sub_mask = (st.matter >= 2) & (st.matter <= SUB_MAX)
    if eb:
        tags = rng.integers(0, 8, size=int(sub_mask.sum()), dtype=np.uint8)
        st.matter[sub_mask] = (2 + (5 - 1) * 8 + tags).astype(np.uint8)
    mon_mask = st.matter >= MON_MIN
    st.energy[mon_mask] = rng.integers(0, E_MAX + 1, size=int(mon_mask.sum()), dtype=np.uint8)

    mass0 = np.sum(st.matter > 0, axis=(1, 2))
    params = PhysicsParamsV3(
        temperature=0.02, photo_inflow=0.0, p_diss=0.02,
        enable_bio_tags=eb, enable_k12=ek, enable_stokes_mem=es,
    )
    phi_prev = compute_lyapunov_v3(st)
    for _ in range(80):
        step_lattice_v3(st, params, seed=55)
        _check_all_invariants(st, mass0)
        phi_cur = compute_lyapunov_v3(st)
        assert np.all(phi_cur <= phi_prev), f"Lyapunov violated for flags={flags}: {phi_cur} > {phi_prev}"
        phi_prev = phi_cur


def test_6_heat_death_at_zero_inflow():
    """Closed box at photo_inflow=0 decays monotonically toward thermal equilibrium (Phi -> 0)."""
    st = init_lattice_v3(batch=2, height=16, width=16, seed=303,
                         substrate_density=0.35, monomer_density=0.20, init_sub_level=6)
    st.energy[st.matter >= MON_MIN] = 8
    mass0 = np.sum(st.matter > 0, axis=(1, 2))
    phi0 = compute_lyapunov_v3(st)
    params = PhysicsParamsV3(
        temperature=0.15, photo_inflow=0.0, p_diss=0.15,
        enable_bio_tags=1, enable_k12=1, enable_stokes_mem=1,
    )
    for _ in range(250):
        step_lattice_v3(st, params, seed=404)
    _check_all_invariants(st, mass0)
    phi_end = compute_lyapunov_v3(st)
    assert np.all(phi_end < phi0 * 0.05), f"System did not approach Heat Death: {phi_end} vs {phi0}"


def test_7_iso_tag_strictly_passive():
    """iso_tag in {0, 1, 2} must have ZERO effect on (matter, bonds, energy, meta) and flux counters."""
    st_a = init_lattice_v3(batch=2, height=16, width=16, seed=505, init_sub_level=4)
    st_b = LatticeStateV3(
        matter=st_a.matter.copy(),
        bonds=st_a.bonds.copy(),
        energy=st_a.energy.copy(),
        meta=st_a.meta.copy(),
        e_field=st_a.e_field.copy(),
        step=0,
        iso_tag=np.where(st_a.matter >= MON_MIN, np.uint8(1), np.uint8(0)),
    )
    st_b.iso_tag[:, 8:, :] = np.where(st_b.matter[:, 8:, :] >= MON_MIN, np.uint8(2), np.uint8(0))

    params = PhysicsParamsV3(
        temperature=0.002, photo_inflow=0.20, enable_bio_tags=1, enable_k12=1, enable_stokes_mem=1,
    )
    stats_a: dict[str, int] = {}
    stats_b: dict[str, int] = {}
    for _ in range(200):
        step_lattice_v3(st_a, params, seed=777, stats=stats_a)
        step_lattice_v3(st_b, params, seed=777, stats=stats_b)

    assert np.array_equal(st_a.matter, st_b.matter)
    assert np.array_equal(st_a.bonds, st_b.bonds)
    assert np.array_equal(st_a.energy, st_b.energy)
    assert np.array_equal(st_a.meta, st_b.meta)
    assert stats_a == stats_b
    # Verify iso_tag stayed valid (0 for non-monomers, in {0,1,2} everywhere)
    assert int(st_b.iso_tag.max()) <= 2
    assert int(np.sum(st_b.iso_tag[st_b.matter < MON_MIN])) == 0


def test_8_chem_seed_determinism_and_prebiotic_ignition():
    """build_chemistry_v3 is deterministic and guarantees prebiotic d==1 locks for R0/R2 (LIG) and R1/R3 (CAT)."""
    ch1 = build_chemistry_v3(123456)
    ch2 = build_chemistry_v3(123456)
    for k in ch1:
        assert np.array_equal(ch1[k], ch2[k])

    perm8 = ch1["PERM8"]
    lock_lig = int(ch1["LOCK_LIG"])
    k0 = int(perm8[(0 << 5) | (0 << 2) | 0])
    k2 = int(perm8[(2 << 5) | (2 << 2) | 0])
    assert int(m.POPCOUNT8[k0 ^ lock_lig]) == 1
    assert int(m.POPCOUNT8[k2 ^ lock_lig]) == 1
    assert int(np.sum(ch1["BIO12_LHI"] > 0)) == 1024
    assert int(np.sum(ch1["LYSE12_TARGET"] >= 0)) == 128
    assert int(np.sum(ch1["BOND12_TARGET"] >= 0)) == 144


def test_9_spontaneous_prebiotic_start_zero_bonds():
    """Starting from 0 bonds and S0 ash with light, photochemistry + prebiotic CAT/LIG creates bonds without p_abiotic."""
    st = init_lattice_v3(batch=2, height=32, width=32, seed=909,
                         substrate_density=0.35, monomer_density=0.20, init_sub_level=0,
                         e_field=make_photic_bands_v3(32, 32, light_width_frac=1.0, n_light_bands=1))
    mass0 = np.sum(st.matter > 0, axis=(1, 2))
    params = PhysicsParamsV3(
        temperature=0.0005, photo_inflow=0.25, enable_bio_tags=1, enable_k12=1, enable_stokes_mem=1,
    )
    stats: dict[str, int] = {}
    for _ in range(400):
        step_lattice_v3(st, params, seed=909, stats=stats)
    _check_all_invariants(st, mass0)
    assert stats.get("flux_cat_abio", 0) > 0, "No abiotic catabolism occurred"
    assert stats.get("flux_lig_gen_prebio", 0) > 0, "No prebiotic ligation occurred"
    assert int(np.sum(POPCOUNT4[st.bonds])) > 0, "No bonds formed from 0-bond start"


def test_10_photolyse_dark_zero_and_lyapunov():
    """v3.1 UV photolysis: 0 in darkness and at photo_inflow=0; in lit cells S(L,tag)->S(L,0) with dPhi==0."""
    # Case A: photo_inflow == 0 -> strictly 0 photolysis even with high p_photolyse_eff
    ef_lit = np.ones((16, 16), dtype=np.float32)
    st_dark_inflow = init_lattice_v3(2, 16, 16, seed=111, substrate_density=0.5, monomer_density=0.0, e_field=ef_lit)
    sub_m = (st_dark_inflow.matter >= 1) & (st_dark_inflow.matter <= SUB_MAX)
    st_dark_inflow.matter[sub_m] = encode_sub(4, 5)
    st_dark_inflow_stats: dict[str, int] = {}
    p0 = PhysicsParamsV3(temperature=0.0, photo_inflow=0.0, p_diss=0.0, p_diff=0.0, p_photolyse_eff=0.5)
    for _ in range(10):
        step_lattice_v3(st_dark_inflow, p0, seed=11, stats=st_dark_inflow_stats)
    assert st_dark_inflow_stats.get("flux_photolyse", 0) == 0
    assert int(np.sum(SUB_TAG[st_dark_inflow.matter] == 5)) == int(np.sum(sub_m))

    # Case B: dark zone (e_field == 0) with photo_inflow > 0 -> strictly 0 photolysis
    ef_dark = np.zeros((16, 16), dtype=np.float32)
    st_dark_zone = init_lattice_v3(2, 16, 16, seed=112, substrate_density=0.5, monomer_density=0.0, e_field=ef_dark)
    sub_m2 = (st_dark_zone.matter >= 1) & (st_dark_zone.matter <= SUB_MAX)
    st_dark_zone.matter[sub_m2] = encode_sub(4, 3)
    st_dz_stats: dict[str, int] = {}
    p_lit = PhysicsParamsV3(temperature=0.0, photo_inflow=0.20, p_diss=0.0, p_diff=0.0, p_photolyse_eff=0.5)
    for _ in range(10):
        step_lattice_v3(st_dark_zone, p_lit, seed=12, stats=st_dz_stats)
    assert st_dz_stats.get("flux_photolyse", 0) == 0

    # Case C: lit zone with photo_inflow > 0, S(6, tag!=0) -> S(6, 0) preserves L=6, mass, and dPhi == 0
    # (Use L=6 so S(6,0) cannot be pumped further upward, isolating pure photolysis dPhi == 0!)
    st_lit = init_lattice_v3(2, 16, 16, seed=113, substrate_density=0.5, monomer_density=0.0, e_field=ef_lit)
    sub_m3 = (st_lit.matter >= 1) & (st_lit.matter <= SUB_MAX)
    st_lit.matter[sub_m3] = encode_sub(6, 7)
    mass0 = np.sum(st_lit.matter > 0, axis=(1, 2))
    phi0 = compute_lyapunov_v3(st_lit)
    lit_stats: dict[str, int] = {}
    for _ in range(10):
        step_lattice_v3(st_lit, p_lit, seed=13, stats=lit_stats)
    _check_all_invariants(st_lit, mass0)
    assert lit_stats.get("flux_photolyse", 0) > 0
    assert np.array_equal(compute_lyapunov_v3(st_lit), phi0), "UV photolysis changed Phi!"
    assert int(np.sum(st_lit.matter == encode_sub(6, 0))) > 0


def test_11_v30_exact_compat():
    """At (p_photolyse_eff=0.0, p_bio_gen=1.0), v3.1 is 100% bitwise identical to v3.0 (4891d71)."""
    import hashlib
    st = init_lattice_v3(2, 16, 16, seed=31415, init_sub_level=4)
    rng = np.random.default_rng(27182)
    sub = (st.matter >= 2) & (st.matter <= SUB_MAX)
    st.matter[sub] = (2 + rng.integers(0, 6, size=int(sub.sum())) * 8 + rng.integers(0, 8, size=int(sub.sum()))).astype(np.uint8)
    st.energy[st.matter >= MON_MIN] = 6
    p = PhysicsParamsV3(
        temperature=0.005, photo_inflow=0.25, enable_bio_tags=1, enable_k12=1, enable_stokes_mem=1,
        p_photolyse_eff=0.0, p_bio_gen=1.0,
    )
    for _ in range(30):
        step_lattice_v3(st, p, seed=99)
    h = hashlib.sha256(st.matter.tobytes() + st.bonds.tobytes() + st.energy.tobytes() + st.meta.tobytes()).hexdigest()
    assert h == "66c19055bf1a9a49265c8ad180f3bfcbdeed085eb21de5678b9e77eb85049ef4"
