"""Constructive Viability Controls for TCLG v3.0 (6 Diagnostic Controls, NOT in physics engine).

Controls:
  1. Autotroph (S6 + light -> POLY + LIG growth, >= 3 clusters)
  2. Dark Syntroph (S3 in darkness -> CAT(3->0) + POLY)
  3. 12-bit Lock-and-Key Predator (LYSE12 kills polar target r_A, 0 lysis on mutant r_B)
  4. Negative Gas Control (unbonded non-R0/R2 monomers -> 0 bonds, 0 POLY, 0 bio_tags)
  5. 3-Step Biogenic Cascade (0 -> tag A -> tag B -> S0 via BIO12; vs 0 without Tier 1)
  6. Semipermeable Hollow H-Protocell (8x8 closed H-ring retains S(4,3) >= 3x longer than S(4,0)
     while S(6,0) enters from outside without breaking the ring)
"""

from __future__ import annotations

import numpy as np

from src.tclg3_cpu import (
    BOND_E,
    BOND_N,
    BOND_S,
    BOND_W,
    DEFAULT_CHEM_V3,
    MON_MIN,
    POPCOUNT4,
    SUB_LEVEL,
    SUB_TAG,
    VACUUM,
    LatticeStateV3,
    PhysicsParamsV3,
    compute_k12_scalar,
    encode_sub,
    make_photic_bands_v3,
    step_lattice_v3,
)


def _find_core_pair(target_k_core: int, ch: dict) -> tuple[int, int, int]:
    """Invert PERM8 (diagnostic only) to find a realizable (r_c, r_n, geo) at d==0 (or d==1 if geo==3 impossible)."""
    perm8 = ch["PERM8"]
    for max_d in (0, 1):
        for idx in range(256):
            r_c = (idx >> 5) & 7
            r_n = (idx >> 2) & 7
            geo = idx & 3
            if geo == 3 and (r_c & 3) != 3:
                continue
            k = int(perm8[idx])
            if bin(k ^ target_k_core).count("1") <= max_d:
                return r_c, r_n, geo
    raise RuntimeError("No realizable pair found")


def _place_motif(
    matter: np.ndarray, bonds: np.ndarray, energy: np.ndarray,
    b: int, y: int, x: int, r_c: int, r_n: int, geo: int, init_e: int = 6,
    mc_res: int | None = None, mn_res: int | None = None,
) -> None:
    """Place a bonded motif realizing (r_c, r_n, geo) with C at (y,x), N at (y,x+1), and optional M_C/M_N below."""
    matter[b, y, x] = MON_MIN + r_c
    matter[b, y, x + 1] = MON_MIN + r_n
    bonds[b, y, x] |= BOND_E
    bonds[b, y, x + 1] |= BOND_W
    energy[b, y, x] = init_e
    energy[b, y, x + 1] = init_e

    # geo=0: no other bond on C; geo=1: straight W; geo=2: bent S (or N); geo=3: both W and N
    if geo == 1:
        matter[b, y, x - 1] = MON_MIN + 0
        bonds[b, y, x] |= BOND_W
        bonds[b, y, x - 1] |= BOND_E
    elif geo == 2:
        r_m = 0 if mc_res is None else mc_res
        matter[b, y + 1, x] = MON_MIN + r_m
        bonds[b, y, x] |= BOND_S
        bonds[b, y + 1, x] |= BOND_N
    elif geo == 3:
        matter[b, y, x - 1] = MON_MIN + 0
        bonds[b, y, x] |= BOND_W
        bonds[b, y, x - 1] |= BOND_E
        r_m = 0 if mc_res is None else mc_res
        matter[b, y + 1, x] = MON_MIN + r_m
        bonds[b, y, x] |= BOND_S
        bonds[b, y + 1, x] |= BOND_N

    if mc_res is not None and geo in (0, 1):
        # Need perpendicular bond on C at (y+1, x)
        matter[b, y + 1, x] = MON_MIN + mc_res
        bonds[b, y, x] |= BOND_S
        bonds[b, y + 1, x] |= BOND_N
    if mn_res is not None:
        matter[b, y + 1, x + 1] = MON_MIN + mn_res
        bonds[b, y, x + 1] |= BOND_S
        bonds[b, y + 1, x + 1] |= BOND_N


def _find_motif_for_k12(target_k12: int, ch: dict) -> tuple[int, int, int, int | None, int | None] | None:
    """Find a concrete 2x2 motif (r_c, r_n, geo, mc_res, mn_res) realizing exact K12."""
    k_core = target_k12 >> 4
    k_fine = target_k12 & 0x0F
    r_c, r_n, geo = _find_core_pair(k_core, ch)

    # Check K_fine band:
    # 0..3: no M_C, no M_N (only possible if geo in {0, 1})
    # 4..7: has M_C, no M_N (geo must allow S bond on C -> geo in {2, 3} with deg(C) <= V_max(r_c))
    # 8..11: no M_C, has M_N (geo in {0, 1})
    # 12..15: has M_C and M_N (geo in {2, 3}, note anti-brick ok because M_C-M_N unbonded)
    if k_fine < 4:
        if geo in (2, 3):
            return None
        # b_c has E (and W if geo==1); b_n has W
        b_c = BOND_E | (BOND_W if geo == 1 else 0)
        b_n = BOND_W
        if compute_k12_scalar(r_c, r_n, b_c, b_n, 1, False, False, 0, 0, ch["PERM8"]) == target_k12:
            return (r_c, r_n, geo, None, None)
        return None
    if 4 <= k_fine < 8:
        if geo not in (2, 3):
            return None
        if geo == 3 and (r_c & 3) != 3:
            return None
        b_c = BOND_E | BOND_S | (BOND_W if geo == 3 else 0)
        b_n = BOND_W
        for r_mc in range(8):
            if compute_k12_scalar(r_c, r_n, b_c, b_n, 1, True, False, r_mc, 0, ch["PERM8"]) == target_k12:
                return (r_c, r_n, geo, r_mc, None)
        return None
    if 8 <= k_fine < 12:
        if geo not in (0, 1):
            return None
        b_c = BOND_E | (BOND_W if geo == 1 else 0)
        b_n = BOND_W | BOND_S
        for r_mn in range(8):
            if compute_k12_scalar(r_c, r_n, b_c, b_n, 1, False, True, 0, r_mn, ch["PERM8"]) == target_k12:
                return (r_c, r_n, geo, None, r_mn)
        return None
    # 12..15
    if geo not in (2, 3):
        return None
    if geo == 3 and (r_c & 3) != 3:
        return None
    b_c = BOND_E | BOND_S | (BOND_W if geo == 3 else 0)
    b_n = BOND_W | BOND_S
    for r_mc in range(8):
        for r_mn in range(8):
            if compute_k12_scalar(r_c, r_n, b_c, b_n, 1, True, True, r_mc, r_mn, ch["PERM8"]) == target_k12:
                return (r_c, r_n, geo, r_mc, r_mn)
    return None


def _count_clusters_ge2(bonds: np.ndarray) -> int:
    h, w = bonds.shape
    vis = np.zeros((h, w), dtype=bool)
    n_cl = 0
    for y in range(h):
        for x in range(w):
            if bonds[y, x] != 0 and not vis[y, x]:
                stack = [(y, x)]
                vis[y, x] = True
                sz = 0
                while stack:
                    cy, cx = stack.pop()
                    sz += 1
                    b = int(bonds[cy, cx])
                    for bit, dy, dx in ((BOND_N, -1, 0), (BOND_E, 0, 1), (BOND_S, 1, 0), (BOND_W, 0, -1)):
                        if b & bit:
                            ny, nx = (cy + dy) % h, (cx + dx) % w
                            if not vis[ny, nx]:
                                vis[ny, nx] = True
                                stack.append((ny, nx))
                if sz >= 2:
                    n_cl += 1
    return n_cl


def control_1_autotroph() -> None:
    ch = DEFAULT_CHEM_V3
    h, w = 24, 24
    matter = np.full((1, h, w), encode_sub(6, 0), dtype=np.uint8)
    rng = np.random.default_rng(11)
    matter[rng.random((1, h, w)) < 0.40] = VACUUM
    bonds = np.zeros((1, h, w), dtype=np.uint8)
    energy = np.zeros((1, h, w), dtype=np.uint8)
    meta = np.zeros((1, h, w), dtype=np.uint8)

    # Place 3 motifs: CAT(6->3), POLY, LIG
    for pos, lock in (((6, 6), int(ch["LOCK_CAT"][6, 3])), ((12, 12), int(ch["LOCK_POLY"])), ((18, 12), int(ch["LOCK_LIG"]))):
        r_c, r_n, geo = _find_core_pair(lock, ch)
        if geo == 3 and (r_c & 3) != 3:
            geo = 2
        _place_motif(matter, bonds, energy, 0, pos[0], pos[1], r_c, r_n, geo, init_e=8)

    mon0 = int(np.sum(matter >= MON_MIN))
    st = LatticeStateV3(matter, bonds, energy, meta, make_photic_bands_v3(h, w, 1.0, 1))
    params = PhysicsParamsV3(temperature=0.0002, photo_inflow=0.25, enable_bio_tags=1, enable_k12=1, enable_stokes_mem=1)
    stats: dict[str, int] = {}
    for _ in range(500):
        step_lattice_v3(st, params, seed=101, stats=stats)
    mon1 = int(np.sum(st.matter >= MON_MIN))
    n_cl = _count_clusters_ge2(st.bonds[0])
    assert mon1 > mon0 and stats.get("flux_poly", 0) > 0 and n_cl >= 3, (
        f"Control 1 failed: mon {mon0}->{mon1}, poly={stats.get('flux_poly', 0)}, cl={n_cl}"
    )
    print(f"[PASS] Control 1 (Autotroph): mon {mon0}->{mon1}, cl={n_cl}, poly={stats['flux_poly']}, lig_tmpl={stats.get('flux_lig_tmpl', 0)}")


def control_2_dark_syntroph() -> None:
    ch = DEFAULT_CHEM_V3
    h, w = 20, 20
    matter = np.full((1, h, w), encode_sub(3, 0), dtype=np.uint8)
    rng = np.random.default_rng(22)
    matter[rng.random((1, h, w)) < 0.35] = VACUUM
    bonds = np.zeros((1, h, w), dtype=np.uint8)
    energy = np.zeros((1, h, w), dtype=np.uint8)
    meta = np.zeros((1, h, w), dtype=np.uint8)

    r_c, r_n, geo = _find_core_pair(int(ch["LOCK_CAT"][3, 0]), ch)
    if geo == 3 and (r_c & 3) != 3:
        geo = 2
    _place_motif(matter, bonds, energy, 0, 8, 8, r_c, r_n, geo, init_e=0)
    r_p, r_pn, geo_p = _find_core_pair(int(ch["LOCK_POLY"]), ch)
    if geo_p == 3 and (r_p & 3) != 3:
        geo_p = 2
    _place_motif(matter, bonds, energy, 0, 14, 10, r_p, r_pn, geo_p, init_e=6)

    st = LatticeStateV3(matter, bonds, energy, meta, np.zeros((h, w), dtype=np.float32))
    params = PhysicsParamsV3(temperature=0.0002, photo_inflow=0.0, enable_bio_tags=1, enable_k12=1, enable_stokes_mem=1)
    stats: dict[str, int] = {}
    for _ in range(300):
        step_lattice_v3(st, params, seed=202, stats=stats)
    assert stats.get("flux_cat_abio", 0) > 0 and stats.get("flux_poly", 0) > 0, (
        f"Control 2 failed: cat_abio={stats.get('flux_cat_abio', 0)}, poly={stats.get('flux_poly', 0)}"
    )
    print(f"[PASS] Control 2 (Dark Syntroph): cat_abio={stats['flux_cat_abio']}, poly={stats['flux_poly']}")


def control_3_predator_lock_and_key_12bit() -> None:
    ch = DEFAULT_CHEM_V3
    # Find a realizable 12-bit LYSE12 key targeting a polar residue r_target (even)
    # with at least one free orthogonal slot on C inside the 2x2 block (has_mc == False => k_fine in 0..3 or 8..11)
    chosen = None
    for k12 in range(4096):
        k_fine = k12 & 0x0F
        if not (k_fine < 4 or (8 <= k_fine < 12)):
            continue
        tgt = int(ch["LYSE12_TARGET"][k12])
        if tgt >= 0 and (tgt & 1) == 0:
            motif = _find_motif_for_k12(k12, ch)
            if motif is not None:
                chosen = (k12, tgt, motif)
                break
    assert chosen is not None, "Could not find realizable 12-bit LYSE motif"
    k12, r_tgt, (r_c, r_n, geo, mc_res, mn_res) = chosen
    r_mut = (r_tgt + 2) % 8  # another polar residue (mutant)

    def run_arena(prey_res: int) -> int:
        h, w = 16, 16
        matter = np.zeros((1, h, w), dtype=np.uint8)
        bonds = np.zeros((1, h, w), dtype=np.uint8)
        energy = np.zeros((1, h, w), dtype=np.uint8)
        meta = np.zeros((1, h, w), dtype=np.uint8)
        # Place 4 copies of the predator motif surrounded by unbonded prey_res
        for py, px in ((2, 2), (2, 10), (10, 2), (10, 10)):
            _place_motif(matter, bonds, energy, 0, py, px, r_c, r_n, geo, init_e=4, mc_res=mc_res, mn_res=mn_res)
        # Fill empty cells with unbonded prey_res
        matter[matter == VACUUM] = MON_MIN + prey_res
        st = LatticeStateV3(matter, bonds, energy, meta, np.zeros((h, w), dtype=np.float32))
        params = PhysicsParamsV3(temperature=0.0, photo_inflow=0.0, p_diss=0.0, p_diff=0.5,
                                 enable_bio_tags=1, enable_k12=1, enable_stokes_mem=1)
        stats: dict[str, int] = {}
        for _ in range(100):
            step_lattice_v3(st, params, seed=303, stats=stats)
        return stats.get("flux_lyse", 0)

    lyse_tgt = run_arena(r_tgt)
    lyse_mut = run_arena(r_mut)
    assert lyse_tgt > 0 and lyse_mut == 0, f"Control 3 failed: lyse_tgt={lyse_tgt}, lyse_mut={lyse_mut}"
    print(f"[PASS] Control 3 (12-bit Predator K12={k12}): lyse(R{r_tgt})={lyse_tgt}, lyse(mutant R{r_mut})={lyse_mut}")


def control_4_negative_gas() -> None:
    h, w = 24, 24
    rng = np.random.default_rng(44)
    matter = np.full((1, h, w), encode_sub(6, 0), dtype=np.uint8)
    u = rng.random((1, h, w))
    matter[u < 0.40] = VACUUM
    # Unbonded monomers from {R4, R5, R6, R7} (no prebiotic R0/R2 ligase) -> must remain gas
    mm = (u >= 0.40) & (u < 0.65)
    matter[mm] = rng.integers(MON_MIN + 4, MON_MIN + 8, size=int(mm.sum()), dtype=np.uint8)
    st = LatticeStateV3(
        matter,
        np.zeros((1, h, w), dtype=np.uint8),
        np.full((1, h, w), 0, dtype=np.uint8),
        np.zeros((1, h, w), dtype=np.uint8),
        make_photic_bands_v3(h, w, 1.0, 1),
    )
    st.energy[st.matter >= MON_MIN] = 6
    params = PhysicsParamsV3(temperature=0.0005, photo_inflow=0.25, enable_bio_tags=1, enable_k12=1, enable_stokes_mem=1)
    stats: dict[str, int] = {}
    for _ in range(300):
        step_lattice_v3(st, params, seed=404, stats=stats)
    n_bonds = int(np.sum(POPCOUNT4[st.bonds])) // 2
    n_bio = int(np.sum(SUB_TAG[st.matter] > 0))
    assert n_bonds == 0 and stats.get("flux_poly", 0) == 0 and n_bio == 0, (
        f"Control 4 failed: bonds={n_bonds}, poly={stats.get('flux_poly', 0)}, bio={n_bio}"
    )
    print(f"[PASS] Control 4 (Negative Gas Control): bonds={n_bonds}, poly={stats.get('flux_poly', 0)}, bio_tags={n_bio}")


def control_5_biogenic_cascade_3step() -> None:
    ch = DEFAULT_CHEM_V3
    # Find 3 realizable BIO12 keys (k_fine < 12 so at least 1 slot in the 2x2 block holds substrate)
    gens = []  # (k12, lhi, llo, tout, motif)
    for k12 in range(4096):
        if (k12 & 0x0F) >= 12:
            continue
        if int(ch["BIO12_LHI"][k12]) == 6 and int(ch["BIO12_TIN"][k12]) == 0 and int(ch["BIO12_TOUT"][k12]) > 0:
            m = _find_motif_for_k12(k12, ch)
            if m is not None:
                gens.append((k12, int(ch["BIO12_LHI"][k12]), int(ch["BIO12_LLO"][k12]), int(ch["BIO12_TOUT"][k12]), m))

    chain = None
    for g1 in gens:
        k1, l1_hi, l1_lo, tag_a, m1 = g1
        # Tier 2: (l1_lo, tag_a) -> (l2_lo, tag_b) with tag_b > 0 and l2_lo >= 2
        for k2 in range(4096):
            if (k2 & 0x0F) >= 12:
                continue
            if int(ch["BIO12_LHI"][k2]) == l1_lo and int(ch["BIO12_TIN"][k2]) == tag_a:
                l2_lo = int(ch["BIO12_LLO"][k2])
                tag_b = int(ch["BIO12_TOUT"][k2])
                if l2_lo >= 2 and tag_b > 0 and tag_b != tag_a:
                    m2 = _find_motif_for_k12(k2, ch)
                    if m2 is None:
                        continue
                    # Tier 3: (l2_lo, tag_b) -> S0 (L_lo == 0)
                    for k3 in range(4096):
                        if (k3 & 0x0F) >= 12:
                            continue
                        if int(ch["BIO12_LHI"][k3]) == l2_lo and int(ch["BIO12_TIN"][k3]) == tag_b and int(ch["BIO12_LLO"][k3]) == 0:
                            m3 = _find_motif_for_k12(k3, ch)
                            if m3 is not None:
                                chain = (g1, (k2, l1_lo, l2_lo, tag_b, m2), (k3, l2_lo, 0, 0, m3))
                                break
                    if chain is not None:
                        break
        if chain is not None:
            break
    assert chain is not None, "Could not find realizable 3-step biogenic cascade in BIO12"
    (k1, l1h, l1l, tag_a, m1), (k2, l2h, l2l, tag_b, m2), (k3, l3h, l3l, _, m3) = chain

    def run_cascade(include_tier1: bool) -> tuple[dict[str, int], int, int]:
        h, w = 24, 24
        matter = np.full((1, h, w), encode_sub(6, 0), dtype=np.uint8)
        bonds = np.zeros((1, h, w), dtype=np.uint8)
        energy = np.zeros((1, h, w), dtype=np.uint8)
        meta = np.zeros((1, h, w), dtype=np.uint8)
        # Place 2 copies of each enzyme (skipping Tier 1 in negative control)
        positions_1 = ((4, 4), (4, 14))
        positions_2 = ((10, 4), (10, 14))
        positions_3 = ((16, 4), (16, 14))
        if include_tier1:
            for py, px in positions_1:
                _place_motif(matter, bonds, energy, 0, py, px, *m1[:3], init_e=0, mc_res=m1[3], mn_res=m1[4])
        for py, px in positions_2:
            _place_motif(matter, bonds, energy, 0, py, px, *m2[:3], init_e=0, mc_res=m2[3], mn_res=m2[4])
        for py, px in positions_3:
            _place_motif(matter, bonds, energy, 0, py, px, *m3[:3], init_e=0, mc_res=m3[3], mn_res=m3[4])

        st = LatticeStateV3(matter, bonds, energy, meta, make_photic_bands_v3(h, w, 1.0, 1))
        params = PhysicsParamsV3(temperature=0.0, photo_inflow=0.20, p_diss=0.02, p_diff=0.5,
                                 enable_bio_tags=1, enable_k12=1, enable_stokes_mem=1)
        stats: dict[str, int] = {}
        for _ in range(400):
            step_lattice_v3(st, params, seed=505, stats=stats)
        cnt_a = int(np.sum(SUB_TAG[st.matter] == tag_a))
        cnt_b = int(np.sum(SUB_TAG[st.matter] == tag_b))
        return stats, cnt_a, cnt_b

    st_full, cnt_a, cnt_b = run_cascade(include_tier1=True)
    st_no1, cnt_a0, cnt_b0 = run_cascade(include_tier1=False)
    assert st_full.get("flux_cat_bio_gen", 0) > 0 and st_full.get("flux_cat_bio_cons", 0) > 0
    assert cnt_a > 0 and cnt_b > 0
    assert st_no1.get("flux_cat_bio_gen", 0) == 0 and cnt_a0 == 0 and cnt_b0 == 0
    print(
        f"[PASS] Control 5 (3-Step Biogenic Cascade S({l1h},0)->S({l1l},{tag_a})->S({l2l},{tag_b})->S0): "
        f"bio_gen={st_full['flux_cat_bio_gen']}, bio_cons={st_full['flux_cat_bio_cons']}, "
        f"count(tag={tag_a})={cnt_a}, count(tag={tag_b})={cnt_b} | no-Tier1: bio_gen=0, tags=0"
    )


def control_6_semipermeable_h_protocell() -> None:
    """Closed 1-cell hollow H-ring retains biogenic S(4,3) >= 3x longer than abiotic S(4,0),
    while abiotic S(6,0) enters from outside without breaking the ring."""
    h, w = 18, 18
    # Build 6x6 hollow square ring of H monomer (R1, V_max=2, deg=2 everywhere) at y in 6..11, x in 6..11
    y0, y1, x0, x1 = 6, 11, 6, 11
    interior = np.zeros((h, w), dtype=bool)
    interior[y0 + 1 : y1, x0 + 1 : x1] = True

    def make_ring_state(b_size: int, inside_m: int, outside_m: int) -> LatticeStateV3:
        matter = np.full((b_size, h, w), outside_m, dtype=np.uint8)
        bonds = np.zeros((b_size, h, w), dtype=np.uint8)
        energy = np.zeros((b_size, h, w), dtype=np.uint8)
        meta = np.zeros((b_size, h, w), dtype=np.uint8)
        matter[:, interior] = inside_m
        for x in range(x0, x1 + 1):
            matter[:, y0, x] = MON_MIN + 1
            matter[:, y1, x] = MON_MIN + 1
        for y in range(y0, y1 + 1):
            matter[:, y, x0] = MON_MIN + 1
            matter[:, y, x1] = MON_MIN + 1
        for x in range(x0, x1):
            bonds[:, y0, x] |= BOND_E; bonds[:, y0, x + 1] |= BOND_W
            bonds[:, y1, x] |= BOND_E; bonds[:, y1, x + 1] |= BOND_W
        for y in range(y0, y1):
            bonds[:, y, x0] |= BOND_S; bonds[:, y + 1, x0] |= BOND_N
            bonds[:, y, x1] |= BOND_S; bonds[:, y + 1, x1] |= BOND_N
        return LatticeStateV3(matter, bonds, energy, meta, np.zeros((h, w), dtype=np.float32))

    # High p_poly_move_scale at tiny T=1e-6 so H-Kink flips occur cleanly with 0 thermal bond breaks
    params = PhysicsParamsV3(
        temperature=1e-6, photo_inflow=0.0, p_diss=0.0, p_diff=0.5,
        p_poly_move_scale=500000.0,  # p_poly_base = 0.5
        enable_bio_tags=1, enable_k12=1, enable_stokes_mem=1, stokes_alpha=0.5,
    )

    st_abio = make_ring_state(4, encode_sub(4, 0), VACUUM)
    st_bio = make_ring_state(4, encode_sub(4, 3), VACUUM)
    n0 = int(np.sum(interior))  # 16 cells inside each ring
    t_half_abio = None
    t_half_bio = None
    max_steps = 2500

    for step in range(1, max_steps + 1):
        step_lattice_v3(st_abio, params, seed=601)
        step_lattice_v3(st_bio, params, seed=601)
        if step % 25 == 0:
            rem_abio = float(np.mean(np.sum(st_abio.matter[:, interior] == encode_sub(4, 0), axis=1)))
            rem_bio = float(np.mean(np.sum(st_bio.matter[:, interior] == encode_sub(4, 3), axis=1)))
            if t_half_abio is None and rem_abio <= 0.5 * n0:
                t_half_abio = step
            if t_half_bio is None and rem_bio <= 0.5 * n0:
                t_half_bio = step
            if t_half_abio is not None and (t_half_bio is not None or step >= 4 * t_half_abio):
                break

    if t_half_bio is None:
        t_half_bio = step
    assert t_half_abio is not None, "Abiotic S(4,0) failed to cross H-membrane!"
    ratio = t_half_bio / max(1, t_half_abio)

    # Also test influx: empty inside, S(6,0) outside -> S(6,0) enters inside while ring stays intact
    st_in = make_ring_state(4, VACUUM, encode_sub(6, 0))
    bonds_init = int(np.sum(POPCOUNT4[st_in.bonds])) // 2
    for _ in range(700):
        step_lattice_v3(st_in, params, seed=602)
    entered = float(np.mean(np.sum(st_in.matter[:, interior] == encode_sub(6, 0), axis=1)))
    bonds_end = int(np.sum(POPCOUNT4[st_in.bonds])) // 2

    assert ratio >= 3.0 and entered >= 3.0 and bonds_end == bonds_init, (
        f"Control 6 failed: t_half_abio={t_half_abio}, t_half_bio={t_half_bio}, ratio={ratio:.2f}x, "
        f"entered={entered:.1f}, bonds {bonds_init}->{bonds_end}"
    )
    print(
        f"[PASS] Control 6 (Semipermeable H-Protocell): t_half(S_abio)={t_half_abio}, "
        f"t_half(S_bio)>={t_half_bio} (ratio>={ratio:.2f}x >= 3.0x), "
        f"S(6,0) influx={entered:.1f}/{n0}, ring bonds intact ({bonds_end}/{bonds_init})"
    )


def main() -> None:
    control_1_autotroph()
    control_2_dark_syntroph()
    control_3_predator_lock_and_key_12bit()
    control_4_negative_gas()
    control_5_biogenic_cascade_3step()
    control_6_semipermeable_h_protocell()
    print("\nALL 6/6 TCLG v3.0 CONSTRUCTIVE VIABILITY CONTROLS PASSED!")


if __name__ == "__main__":
    main()
