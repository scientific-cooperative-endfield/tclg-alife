"""Constructive Reachability (Viability) Test Suite for TCLG v2.0 (Zero Verbs Chemistry).

Inverts PERM8 ONLY inside this external diagnostic script to assemble compact 4-mer folded test
polymers and verify all 4 physical capabilities strictly at p_abiotic=0, bg=0, ALL DECAY=1.0:
  1. Autotrophic Replicator (LOCK_CAT[6,3] + LOCK_POLY + LOCK_LIG): grows on S6 light with
     templated synthesis & templated ligation.
  2. Syntrophic Waste-Eater (LOCK_CAT[3,0] + LOCK_POLY + LOCK_LIG): grows in darkness on S3 waste,
     but starves on pure S6 or S0!
  3. Lock-and-Key Predator (LOCK_LYSE[rA] + LOCK_POLY + LOCK_BOND[rA,rA]): digests & grows in
     darkness on Species A prey (rA), but has ZERO lysis on mutant Species B prey (rB != rA)!
  4. Negative Gas Control: pure S0..S6 stays at 0 monomers; unbonded gas cannot run LOCK_POLY.
"""

from __future__ import annotations

import numpy as np

from src.tclg2_cpu import (
    BOND_E,
    BOND_N,
    BOND_S,
    BOND_W,
    CAT_CHANNELS,
    LOCK_BOND,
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
    step_lattice_v2,
)


def find_4mer_fold(
    lock_a: int,
    lock_b: int,
    lock_c: int,
    forbid_cat_hi_ge: int | None = None,
    forbid_self_lyse: bool = False,
    forbid_residues: tuple[int, ...] = (),
    max_da: int = 1,
    max_db: int = 1,
    max_dc: int = 1,
) -> tuple[tuple[int, int, int], tuple[int, int, int, int], tuple[int, int]]:
    """Find a compact 4-mer (r0,r1,r2,r3) + interior bend geometries (g1,g2) in {1,2}
    whose 6 active sites cover lock_a, lock_b, lock_c with Hamming distance <= 1.
    """
    best = None
    for r0 in range(8):
        for r1 in range(8):
            k01 = int(PERM8[(r0 << 5) | (r1 << 2) | 0])
            for g1 in (1, 2):
                k10 = int(PERM8[(r1 << 5) | (r0 << 2) | g1])
                for r2 in range(8):
                    k12 = int(PERM8[(r1 << 5) | (r2 << 2) | g1])
                    for g2 in (1, 2):
                        k21 = int(PERM8[(r2 << 5) | (r1 << 2) | g2])
                        for r3 in range(8):
                            k23 = int(PERM8[(r2 << 5) | (r3 << 2) | g2])
                            k32 = int(PERM8[(r3 << 5) | (r2 << 2) | 0])
                            keys = (k01, k10, k12, k21, k23, k32)
                            da = min(int(POPCOUNT8[k ^ lock_a]) for k in keys)
                            db = min(int(POPCOUNT8[k ^ lock_b]) for k in keys)
                            dc = min(int(POPCOUNT8[k ^ lock_c]) for k in keys)
                            if da <= max_da and db <= max_db and dc <= max_dc:
                                if forbid_residues and any(r in forbid_residues for r in (r0, r1, r2, r3)):
                                    continue
                                if forbid_cat_hi_ge is not None:
                                    if any(
                                        POPCOUNT8[k ^ int(LOCK_CAT[hi, lo])] <= 1
                                        for k in keys
                                        for hi, lo in CAT_CHANNELS
                                        if hi >= forbid_cat_hi_ge
                                    ):
                                        continue
                                if forbid_self_lyse:
                                    if any(
                                        POPCOUNT8[k ^ int(LOCK_LYSE[r])] == 0
                                        for k in keys
                                        for r in (r0, r1, r2, r3)
                                    ):
                                        continue
                                score = (da + db + dc, max(da, db, dc))
                                if best is None or score < best[0]:
                                    best = (score, (da, db, dc), (r0, r1, r2, r3), (g1, g2))
                                    if score == (0, 0):
                                        return best[1], best[2], best[3]
    assert best is not None, "No valid compact 4-mer fold found!"
    return best[1], best[2], best[3]


def place_4mer(
    matter: np.ndarray,
    bonds: np.ndarray,
    energy: np.ndarray,
    b: int,
    y0: int,
    x0: int,
    res: tuple[int, int, int, int],
    geos: tuple[int, int],
    init_e: int = 8,
) -> None:
    """Place a 4-cell folded chain with interior geometries (g1, g2) in {1=straight, 2=90-bend}."""
    g1, g2 = geos
    c = [(0, 0), (0, 1)]
    if g1 == 1:
        c.append((0, 2))
        c.append((0, 3) if g2 == 1 else (1, 2))
    else:
        c.append((1, 1))
        c.append((2, 1) if g2 == 1 else (1, 2))
    h, w = matter.shape[1], matter.shape[2]
    for i, (dy, dx) in enumerate(c):
        cy, cx = (y0 + dy) % h, (x0 + dx) % w
        matter[b, cy, cx] = MON_MIN + res[i]
        energy[b, cy, cx] = init_e
    for i in range(3):
        y1, x1 = (y0 + c[i][0]) % h, (x0 + c[i][1]) % w
        y2, x2 = (y0 + c[i + 1][0]) % h, (x0 + c[i + 1][1]) % w
        dy, dx = (y2 - y1) % h, (x2 - x1) % w
        if dy == 0 and dx == 1:
            bonds[b, y1, x1] |= BOND_E
            bonds[b, y2, x2] |= BOND_W
        elif dy == 1 and dx == 0:
            bonds[b, y1, x1] |= BOND_S
            bonds[b, y2, x2] |= BOND_N


def main() -> None:
    rng = np.random.default_rng(20261)
    h, w = 20, 20

    # ---- Control 1: Autotrophic Replicator across prebio_lig_mode = 0, 1, 2 ----
    print("=== Control 1: Autotrophic Replicator (LOCK_CAT[6,3] + LOCK_POLY + LOCK_LIG) across mode=0,1,2 ===")
    d1, res1, geo1 = find_4mer_fold(int(LOCK_CAT[6, 3]), int(LOCK_POLY), int(LOCK_LIG))
    b_sz = 4
    m1_base = np.zeros((b_sz, h, w), dtype=np.uint8)
    m1_base[rng.random((b_sz, h, w)) < 0.55] = SUB_MAX
    bo1_base = np.zeros_like(m1_base); en1_base = np.zeros_like(m1_base); me1_base = np.zeros_like(m1_base)
    for b in range(b_sz):
        place_4mer(m1_base, bo1_base, en1_base, b, 6, 8, res1, geo1, init_e=8)
        place_4mer(m1_base, bo1_base, en1_base, b, 10, 8, res1, geo1, init_e=8)
        place_4mer(m1_base, bo1_base, en1_base, b, 10, 12, res1, geo1, init_e=8)
    print(f"  4-mer {res1} geo={geo1} d={d1} (start=12 mon, 9 bnd)")
    for pmode in (0, 1, 2):
        st1 = LatticeStateV2(m1_base.copy(), bo1_base.copy(), en1_base.copy(), me1_base.copy(), np.ones((h, w), dtype=np.float32), 0)
        p1 = PhysicsParamsV2(temperature=0.001, photo_inflow=0.6, p_diss=0.02, p_unzip=0.01, prebio_lig_mode=pmode)
        s1: dict[str, int] = {}
        for _ in range(1000):
            step_lattice_v2(st1, p1, seed=1111, stats=s1)
        mons1 = [int(np.sum(st1.matter[b] >= MON_MIN)) for b in range(b_sz)]
        bnds1 = [int(np.sum(np.unpackbits(st1.bonds[b]))) // 2 for b in range(b_sz)]
        lt = s1.get("flux_lig_tmpl", 0)
        lgp = s1.get("flux_lig_gen_prebio", 0)
        lgb = s1.get("flux_lig_gen_bonded", 0)
        bndt_tot = 100.0 * lt / max(1, lt + lgp + lgb)
        bndt_bnd = 100.0 * lt / max(1, lt + lgb)
        print(
            f"  mode={pmode}: mean_mon={np.mean(mons1):4.1f}, mean_bnd={np.mean(bnds1):4.1f} | "
            f"poly={s1.get('flux_poly',0)}, ligT={lt}, ligG_pre={lgp}, ligG_bnd={lgb} | "
            f"bndT_total={bndt_tot:4.1f}%, bndT_bonded={bndt_bnd:4.1f}%"
        )
        assert np.mean(mons1) >= 30.0 and np.mean(bnds1) >= 6.0, f"Autotroph failed at mode={pmode}!"
        assert s1.get("flux_poly", 0) >= 100 and lt >= 1, f"Templated synthesis/ligation failed at mode={pmode}!"
    print("  CONTROL 1 (modes 0, 1, 2) PASSED!")

    # ---- Control 2: Syntrophic Waste-Eater (LOCK_CAT[3,0] in darkness: S3 waste vs S6 & S0) ----
    print("\n=== Control 2: Syntrophic Waste-Eater (LOCK_CAT[3,0] in darkness: S3 waste vs S6 vs S0) ===")
    d2, res2, geo2 = find_4mer_fold(
        int(LOCK_CAT[3, 0]), int(LOCK_POLY), int(LOCK_LIG),
        forbid_cat_hi_ge=4, forbid_self_lyse=True, forbid_residues=(1, 3),
    )
    m2 = np.zeros((6, h, w), dtype=np.uint8)
    u2 = rng.random((6, h, w))
    m2[0:2][u2[0:2] < 0.55] = np.uint8(SUB_MIN + 3)  # S3 waste
    m2[2:4][u2[2:4] < 0.55] = SUB_MAX                # S6 high-potential (wrong lock!)
    m2[4:6][u2[4:6] < 0.55] = SUB_MIN                # S0 depleted
    bo2 = np.zeros_like(m2); en2 = np.zeros_like(m2); me2 = np.zeros_like(m2)
    for b in range(6):
        place_4mer(m2, bo2, en2, b, 8, 8, res2, geo2, init_e=4)
        place_4mer(m2, bo2, en2, b, 12, 8, res2, geo2, init_e=4)
    st2 = LatticeStateV2(m2, bo2, en2, me2, np.zeros((h, w), dtype=np.float32), 0)
    # Low T=0.0002 so S6 does not thermally relax to S3 during darkness test
    p2 = PhysicsParamsV2(temperature=0.0002, photo_inflow=0.0, p_diss=0.025, p_unzip=0.015)
    for _ in range(700):
        step_lattice_v2(st2, p2, seed=2222)
    mon_s3 = float(np.mean([np.sum(st2.matter[b] >= MON_MIN) for b in (0, 1)]))
    mon_s6 = float(np.mean([np.sum(st2.matter[b] >= MON_MIN) for b in (2, 3)]))
    mon_s0 = float(np.mean([np.sum(st2.matter[b] >= MON_MIN) for b in (4, 5)]))
    e_s3 = float(np.mean([np.sum(st2.energy[b]) for b in (0, 1)]))
    e_s6 = float(np.mean([np.sum(st2.energy[b]) for b in (2, 3)]))
    e_s0 = float(np.mean([np.sum(st2.energy[b]) for b in (4, 5)]))
    print(f"  4-mer {res2} geo={geo2} d={d2} (start=8 mon)")
    print(f"  Darkness 700 steps: S3 waste -> mon={mon_s3:.1f}, E={e_s3:.1f} | S6 -> mon={mon_s6:.1f}, E={e_s6:.1f} | S0 -> mon={mon_s0:.1f}, E={e_s0:.1f}")
    assert mon_s3 > mon_s6 + 4.0 and mon_s3 > mon_s0 + 4.0 and e_s3 > e_s6 and e_s3 > e_s0, (
        "Syntroph failed selective growth on S3 waste!"
    )
    print("  CONTROL 2 PASSED!")

    # ---- Control 3: Lock-and-Key Predator (digests Species A [rA=4], 0 lysis on Species B [rB=2]) ----
    print("\n=== Control 3: Lock-and-Key Predator (darkness: Species A [R4] vs Mutant Species B [R2]) ===")
    r_a, r_b = 4, 2
    d3, res3, geo3 = find_4mer_fold(int(LOCK_LYSE[r_a]), int(LOCK_POLY), int(LOCK_LIG), max_da=0, max_db=2, max_dc=2)

    def _run_predator(prey_r: int, seed: int) -> tuple[float, float, dict[str, int]]:
        mp = np.zeros((2, h, w), dtype=np.uint8)
        up = rng.random((2, h, w))
        mp[up < 0.40] = np.uint8(MON_MIN + prey_r)
        mp[(up >= 0.40) & (up < 0.55)] = SUB_MIN
        bop = np.zeros_like(mp); enp = np.zeros_like(mp); mep = np.zeros_like(mp)
        for b in range(2):
            place_4mer(mp, bop, enp, b, 8, 8, res3, geo3, init_e=6)
            place_4mer(mp, bop, enp, b, 12, 8, res3, geo3, init_e=6)
        stp = LatticeStateV2(mp, bop, enp, mep, np.zeros((h, w), dtype=np.float32), 0)
        init_prey = [int(np.sum(stp.matter[b] == MON_MIN + prey_r)) for b in range(2)]
        pp = PhysicsParamsV2(temperature=0.0005, photo_inflow=0.0, p_diss=0.03)
        sp: dict[str, int] = {}
        for _ in range(400):
            step_lattice_v2(stp, pp, seed=seed, stats=sp)
        eaten = float(np.mean([init_prey[b] - int(np.sum(stp.matter[b] == MON_MIN + prey_r)) for b in range(2)]))
        e_rem = float(np.mean([np.sum(stp.energy[b]) for b in range(2)]))
        return eaten, e_rem, sp

    eaten_a, e_a, sa = _run_predator(r_a, 3333)
    eaten_b, e_b, sb = _run_predator(r_b, 3333)
    print(f"  4-mer {res3} geo={geo3} d={d3}")
    print(
        f"  Darkness 400 steps: Species A (R0) -> lyse={sa.get('flux_lyse',0)}, eaten={eaten_a:.1f}, E={e_a:.1f} | "
        f"Mutant B (R2) -> lyse={sb.get('flux_lyse',0)}, eaten={eaten_b:.1f}, E={e_b:.1f}"
    )
    assert sa.get("flux_lyse", 0) >= 20 and sb.get("flux_lyse", 0) == 0, "Predator lock-and-key lysis selectivity failed!"
    assert eaten_a > eaten_b + 10.0 and e_a > e_b, "Predator failed selective energy/growth on Species A!"
    print("  CONTROL 3 PASSED!")

    # ---- Control 4: Negative Gas Control (0 monomers stays 0; unbonded gas cannot run LOCK_POLY) ----
    print("\n=== Control 4: Negative Gas Control ===")
    m4 = np.zeros((2, 16, 16), dtype=np.uint8)
    m4[0, rng.random((16, 16)) < 0.5] = SUB_MAX
    u4 = rng.random((16, 16))
    m4[1, u4 < 0.4] = SUB_MAX
    m4[1, (u4 >= 0.4) & (u4 < 0.5)] = np.uint8(MON_MIN + 2)
    st4 = LatticeStateV2(m4, np.zeros_like(m4), np.zeros_like(m4), np.zeros_like(m4), np.ones((16, 16), dtype=np.float32), 0)
    p4 = PhysicsParamsV2(temperature=0.005, photo_inflow=0.6, p_diss=0.02)
    s4: dict[str, int] = {}
    for _ in range(300):
        step_lattice_v2(st4, p4, seed=4444, stats=s4)
    assert int(np.sum(st4.matter[0] >= MON_MIN)) == 0, "Spontaneous monomers appeared from pure substrate!"
    assert s4.get("flux_poly", 0) == 0, f"Unbonded gas fired LOCK_POLY: {s4['flux_poly']}"
    print("  Pure substrate monomers=0, unbonded gas flux_poly=0 -> CONTROL 4 PASSED!")

    print("\nALL 4 CONSTRUCTIVE VIABILITY CONTROLS FOR TCLG v2.0 PASSED!")


if __name__ == "__main__":
    main()
