#!/usr/bin/env python3
"""Independent Z3 SMT Verification of TCLG v3.1 2x2 Margolus World Transition Rules.

Verifies two complementary properties over the symbolic 2x2 Margolus state space:
  1. Non-vacuity / consistency (mode=sat):
     Checks that Valid(S0) & Rule_k(S0, S1) is SAT for all 15 elementary rules,
     for the full disjunctive closed-system transition relation T_world(S0, S1),
     and for a 3-step catalytic chain (catabolism_bio -> poly -> lig).
  2. Strict Lyapunov monotonicity (mode=unsat):
     Checks that Valid(S0) & Rule_k(S0, S1) & (Phi(S1) > Phi(S0)) is UNSAT for
     all 15 elementary rules and for the full closed-system relation T_world.

Requires: z3-solver (`pip install z3-solver`).
Run from repository root:
    python3 -m verification.verify_tclg3_z3_smt
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import sys
import time

try:
    import z3
    from z3 import (
        And,
        BitVec,
        BitVecVal,
        Extract,
        If,
        Int,
        Not,
        Or,
        Solver,
        Sum,
        sat,
        unsat,
    )
except ImportError as exc:
    raise SystemExit(
        "Missing dependency 'z3-solver'. Install it with: pip install z3-solver"
    ) from exc

# Constants matching src/tclg3_cpu.py
VACUUM = 0
SUB_ASH = 1
SUB_MAX = 49
MON_MIN = 50
MON_MAX = 57
E_MAX = 10
E_BOND = 3

# 4-bit bond bit indices: N=0 (1), E=1 (2), S=2 (4), W=3 (8)
B_N, B_E, B_S, B_W = 0, 1, 2, 3
BV_N = BitVecVal(1, 4)
BV_E = BitVecVal(2, 4)
BV_S = BitVecVal(4, 4)
BV_W = BitVecVal(8, 4)
BV_0 = BitVecVal(0, 4)

# Internal edges: (u, v, bit_idx_u, bit_idx_v, mask_u, mask_v)
EDGES = (
    (0, 1, B_E, B_W, BV_E, BV_W),
    (1, 2, B_S, B_N, BV_S, BV_N),
    (2, 3, B_W, B_E, BV_W, BV_E),
    (3, 0, B_N, B_S, BV_N, BV_S),
)


@dataclass
class BlockState:
    m: list
    b: list
    e: list
    nasc: list


def make_state(prefix: str) -> BlockState:
    return BlockState(
        m=[Int(f"{prefix}_m{i}") for i in range(4)],
        b=[BitVec(f"{prefix}_b{i}", 4) for i in range(4)],
        e=[Int(f"{prefix}_e{i}") for i in range(4)],
        nasc=[Int(f"{prefix}_n{i}") for i in range(4)],
    )


def popcount4(bv):
    return Sum([If(Extract(k, k, bv) == BitVecVal(1, 1), 1, 0) for k in range(4)])


def has_bit(bv, bit_idx: int):
    return Extract(bit_idx, bit_idx, bv) == BitVecVal(1, 1)


def sub_level(m_i):
    return If(And(m_i >= 2, m_i <= SUB_MAX), 1 + (m_i - 2) / 8, 0)


def sub_tag(m_i):
    return If(And(m_i >= 2, m_i <= SUB_MAX), (m_i - 2) % 8, 0)


def encode_sub(lv, tg):
    return If(lv <= 0, SUB_ASH, 2 + (lv - 1) * 8 + tg)


def is_hydro(m_i):
    return And(m_i >= MON_MIN, ((m_i - MON_MIN) % 2) == 1)


def v_max(m_i):
    return If(m_i < MON_MIN, 0, If(Or(m_i == 53, m_i == 57), 3, 2))


def cell_phi(m_i, e_i):
    return If(m_i <= 1, 0, If(m_i <= SUB_MAX, sub_level(m_i), 4 + e_i))


def block_phi(s: BlockState):
    # Each internal bond is counted twice in sum(popcount4) => 2 * N_int_bonds.
    # Each external half-edge is counted once => 1 * N_ext_bonds (invariant).
    return Sum([cell_phi(s.m[i], s.e[i]) for i in range(4)]) + Sum([popcount4(s.b[i]) for i in range(4)])


def n_int_bonds(s: BlockState):
    return Sum([If(has_bit(s.b[u], bu), 1, 0) for (u, _, bu, _, _, _) in EDGES])


def has_int_bond(s: BlockState, slot: int):
    cw_bit = (slot + 1) & 3
    ccw_bit = (slot + 2) & 3
    return Or(has_bit(s.b[slot], cw_bit), has_bit(s.b[slot], ccw_bit))


def valid_state(s: BlockState):
    c = []
    for i in range(4):
        c.append(And(s.m[i] >= 0, s.m[i] <= MON_MAX))
        c.append(And(s.e[i] >= 0, s.e[i] <= E_MAX))
        c.append(Or(s.nasc[i] == 0, s.nasc[i] == 1))
        c.append(If(s.m[i] < MON_MIN, And(s.b[i] == BV_0, s.e[i] == 0, s.nasc[i] == 0), True))
        c.append(popcount4(s.b[i]) <= v_max(s.m[i]))
    for u, v, bu, bv, _, _ in EDGES:
        c.append(has_bit(s.b[u], bu) == has_bit(s.b[v], bv))
    return And(c)


def frame_eq(s: BlockState, sp: BlockState, exclude: set[int]):
    eqs = []
    for i in range(4):
        if i not in exclude:
            eqs.append(sp.m[i] == s.m[i])
            eqs.append(sp.b[i] == s.b[i])
            eqs.append(sp.e[i] == s.e[i])
            eqs.append(sp.nasc[i] == s.nasc[i])
    return And(eqs)


def z3_min(a, b):
    return If(a <= b, a, b)


# ---------------------------------------------------------------------------
# Elementary TCLG v3.1 World Transition Rules (photo_inflow = 0)
# ---------------------------------------------------------------------------

def rule_thermal_dissipation(s: BlockState, sp: BlockState):
    clauses = []
    for i in range(4):
        clauses.append(And(
            s.m[i] >= MON_MIN,
            s.e[i] > 0,
            sp.m[i] == s.m[i],
            sp.b[i] == s.b[i],
            sp.e[i] == s.e[i] - 1,
            sp.nasc[i] == s.nasc[i],
            frame_eq(s, sp, {i}),
        ))
    return Or(clauses)


def rule_sub_relax(s: BlockState, sp: BlockState):
    clauses = []
    for i in range(4):
        lv = sub_level(s.m[i])
        m_new = If(lv <= 1, SUB_ASH, s.m[i] - 8)
        clauses.append(And(
            s.m[i] >= 2,
            s.m[i] <= SUB_MAX,
            sp.m[i] == m_new,
            sp.b[i] == BV_0,
            sp.e[i] == 0,
            sp.nasc[i] == 0,
            frame_eq(s, sp, {i}),
        ))
    return Or(clauses)


def rule_catabolism_abio(s: BlockState, sp: BlockState):
    clauses = []
    for c_slot in range(4):
        can_act = And(s.m[c_slot] >= MON_MIN, Or(has_int_bond(s, c_slot), s.b[c_slot] == BV_0))
        for t_slot in range(4):
            if t_slot == c_slot:
                continue
            hi = sub_level(s.m[t_slot])
            tg = sub_tag(s.m[t_slot])
            ch_clauses = []
            for hi_v in range(2, 7):
                for lo_v in range(0, hi_v - 1):
                    gain = hi_v - lo_v - 1
                    m_out = SUB_ASH if lo_v == 0 else (2 + (lo_v - 1) * 8)
                    ch_clauses.append(And(
                        hi == hi_v,
                        sp.e[c_slot] == z3_min(E_MAX, s.e[c_slot] + gain),
                        sp.m[t_slot] == m_out,
                    ))
            clauses.append(And(
                can_act,
                s.e[c_slot] < E_MAX,
                s.m[t_slot] >= 2,
                s.m[t_slot] <= SUB_MAX,
                tg == 0,
                Or(ch_clauses),
                sp.m[c_slot] == s.m[c_slot],
                sp.b[c_slot] == s.b[c_slot],
                sp.nasc[c_slot] == s.nasc[c_slot],
                sp.b[t_slot] == BV_0,
                sp.e[t_slot] == 0,
                sp.nasc[t_slot] == 0,
                frame_eq(s, sp, {c_slot, t_slot}),
            ))
    return Or(clauses)


def rule_catabolism_bio(s: BlockState, sp: BlockState):
    clauses = []
    for c_slot in range(4):
        is_bonded_cat = And(s.m[c_slot] >= MON_MIN, has_int_bond(s, c_slot))
        for t_slot in range(4):
            if t_slot == c_slot:
                continue
            hi = sub_level(s.m[t_slot])
            tin = sub_tag(s.m[t_slot])
            lo_v = Int(f"bio_lo_{c_slot}_{t_slot}")
            tout_v = Int(f"bio_tout_{c_slot}_{t_slot}")
            clauses.append(And(
                is_bonded_cat,
                s.e[c_slot] < E_MAX,
                s.m[t_slot] >= 2,
                s.m[t_slot] <= SUB_MAX,
                hi >= 2,
                lo_v >= 0,
                hi - lo_v >= 2,
                tout_v >= 0,
                tout_v <= 7,
                If(lo_v == 0, tout_v == 0, True),
                Or(tin != 0, tout_v != 0),
                sp.e[c_slot] == z3_min(E_MAX, s.e[c_slot] + (hi - lo_v - 1)),
                sp.m[t_slot] == encode_sub(lo_v, tout_v),
                sp.m[c_slot] == s.m[c_slot],
                sp.b[c_slot] == s.b[c_slot],
                sp.nasc[c_slot] == s.nasc[c_slot],
                sp.b[t_slot] == BV_0,
                sp.e[t_slot] == 0,
                sp.nasc[t_slot] == 0,
                frame_eq(s, sp, {c_slot, t_slot}),
            ))
    return Or(clauses)


def rule_polymerization_poly(s: BlockState, sp: BlockState):
    clauses = []
    for c_slot in range(4):
        is_bonded_cat = And(s.m[c_slot] >= MON_MIN, has_int_bond(s, c_slot))
        for t_slot in range(4):
            if t_slot == c_slot:
                continue
            lv = sub_level(s.m[t_slot])
            cost = If(lv < 5, 5 - lv, 1)
            clauses.append(And(
                is_bonded_cat,
                s.m[t_slot] >= SUB_ASH,
                s.m[t_slot] <= SUB_MAX,
                s.e[c_slot] >= cost,
                sp.m[c_slot] == s.m[c_slot],
                sp.b[c_slot] == s.b[c_slot],
                sp.e[c_slot] == s.e[c_slot] - cost,
                sp.nasc[c_slot] == s.nasc[c_slot],
                sp.m[t_slot] >= MON_MIN,
                sp.m[t_slot] <= MON_MAX,
                sp.b[t_slot] == BV_0,
                sp.e[t_slot] == 0,
                sp.nasc[t_slot] == 1,
                frame_eq(s, sp, {c_slot, t_slot}),
            ))
    return Or(clauses)


def rule_ligation_lig(s: BlockState, sp: BlockState):
    clauses = []
    n_ib = n_int_bonds(s)
    for c_slot in range(4):
        can_act = And(s.m[c_slot] >= MON_MIN, Or(has_int_bond(s, c_slot), s.b[c_slot] == BV_0))
        for u, v, bu, bv, mu, mv in EDGES:
            excl = {c_slot, u, v}
            eqs = [
                can_act,
                s.e[c_slot] >= E_BOND,
                n_ib < 3,
                s.m[u] >= MON_MIN,
                s.m[v] >= MON_MIN,
                Not(has_bit(s.b[u], bu)),
                popcount4(s.b[u]) < v_max(s.m[u]),
                popcount4(s.b[v]) < v_max(s.m[v]),
                sp.b[u] == (s.b[u] | mu),
                sp.b[v] == (s.b[v] | mv),
                sp.e[c_slot] == s.e[c_slot] - E_BOND,
                frame_eq(s, sp, excl),
            ]
            for x in excl:
                eqs.append(sp.m[x] == s.m[x])
                eqs.append(sp.nasc[x] == s.nasc[x])
                if x != c_slot:
                    eqs.append(sp.e[x] == s.e[x])
                if x not in (u, v):
                    eqs.append(sp.b[x] == s.b[x])
            clauses.append(And(eqs))
    return Or(clauses)


def rule_predation_bond_break(s: BlockState, sp: BlockState):
    clauses = []
    for c_slot in range(4):
        is_bonded_cat = And(s.m[c_slot] >= MON_MIN, has_int_bond(s, c_slot))
        for u, v, bu, bv, mu, mv in EDGES:
            if c_slot in (u, v):
                continue
            excl = {c_slot, u, v}
            clauses.append(And(
                is_bonded_cat,
                s.e[c_slot] >= 1,
                has_bit(s.b[u], bu),
                sp.m[c_slot] == s.m[c_slot],
                sp.b[c_slot] == s.b[c_slot],
                sp.e[c_slot] == s.e[c_slot] - 1,
                sp.nasc[c_slot] == s.nasc[c_slot],
                sp.m[u] == s.m[u], sp.e[u] == s.e[u], sp.nasc[u] == s.nasc[u],
                sp.m[v] == s.m[v], sp.e[v] == s.e[v], sp.nasc[v] == s.nasc[v],
                sp.b[u] == (s.b[u] & (~mu)),
                sp.b[v] == (s.b[v] & (~mv)),
                frame_eq(s, sp, excl),
            ))
    return Or(clauses)


def rule_predation_lysis(s: BlockState, sp: BlockState):
    clauses = []
    for c_slot in range(4):
        is_bonded_cat = And(s.m[c_slot] >= MON_MIN, has_int_bond(s, c_slot))
        for t_slot in ((c_slot + 1) & 3, (c_slot + 3) & 3):
            clauses.append(And(
                is_bonded_cat,
                s.m[t_slot] >= MON_MIN,
                s.b[t_slot] == BV_0,
                sp.m[c_slot] == s.m[c_slot],
                sp.b[c_slot] == s.b[c_slot],
                sp.e[c_slot] == z3_min(E_MAX, s.e[c_slot] + 3),
                sp.nasc[c_slot] == s.nasc[c_slot],
                sp.m[t_slot] == SUB_ASH,
                sp.b[t_slot] == BV_0,
                sp.e[t_slot] == 0,
                sp.nasc[t_slot] == 0,
                frame_eq(s, sp, {c_slot, t_slot}),
            ))
    return Or(clauses)


def rule_thermal_bond_break(s: BlockState, sp: BlockState):
    clauses = []
    for u, v, bu, bv, mu, mv in EDGES:
        clauses.append(And(
            has_bit(s.b[u], bu),
            sp.m[u] == s.m[u], sp.e[u] == s.e[u], sp.nasc[u] == s.nasc[u],
            sp.m[v] == s.m[v], sp.e[v] == s.e[v], sp.nasc[v] == s.nasc[v],
            sp.b[u] == (s.b[u] & (~mu)),
            sp.b[v] == (s.b[v] & (~mv)),
            frame_eq(s, sp, {u, v}),
        ))
    return Or(clauses)


def rule_unbonded_monomer_decay(s: BlockState, sp: BlockState):
    clauses = []
    for i in range(4):
        clauses.append(And(
            s.m[i] >= MON_MIN,
            s.b[i] == BV_0,
            sp.m[i] == SUB_ASH,
            sp.b[i] == BV_0,
            sp.e[i] == 0,
            sp.nasc[i] == 0,
            frame_eq(s, sp, {i}),
        ))
    return Or(clauses)


def rule_covalent_conduction(s: BlockState, sp: BlockState):
    clauses = []
    for u, v, bu, _, _, _ in EDGES:
        for a, b in ((u, v), (v, u)):
            clauses.append(And(
                has_bit(s.b[u], bu),
                s.e[a] >= s.e[b] + 1,
                s.e[b] < E_MAX,
                sp.m[a] == s.m[a], sp.b[a] == s.b[a], sp.nasc[a] == s.nasc[a],
                sp.m[b] == s.m[b], sp.b[b] == s.b[b], sp.nasc[b] == s.nasc[b],
                sp.e[a] == s.e[a] - 1,
                sp.e[b] == s.e[b] + 1,
                frame_eq(s, sp, {a, b}),
            ))
    return Or(clauses)


def rule_collisional_cap(s: BlockState, sp: BlockState):
    clauses = []
    no_bonded_h = And([Not(And(is_hydro(s.m[i]), s.b[i] != BV_0)) for i in range(4)])
    for u, v, _, _, _, _ in EDGES:
        for a, b in ((u, v), (v, u)):
            tx = z3_min(3 - s.e[b], s.e[a] - 1)
            clauses.append(And(
                no_bonded_h,
                s.b[a] == BV_0, s.b[b] == BV_0,
                s.m[a] >= MON_MIN, s.m[b] >= MON_MIN,
                s.e[a] >= 4, s.e[b] < 3,
                sp.m[a] == s.m[a], sp.b[a] == BV_0, sp.nasc[a] == s.nasc[a],
                sp.m[b] == s.m[b], sp.b[b] == BV_0, sp.nasc[b] == s.nasc[b],
                sp.e[a] == s.e[a] - tx,
                sp.e[b] == s.e[b] + tx,
                frame_eq(s, sp, {a, b}),
            ))
    return Or(clauses)


def rule_passive_diffusion(s: BlockState, sp: BlockState):
    clauses = []
    for u, v, _, _, _, _ in EDGES:
        clauses.append(And(
            s.b[u] == BV_0,
            s.b[v] == BV_0,
            s.m[u] != s.m[v],
            sp.m[u] == s.m[v], sp.m[v] == s.m[u],
            sp.b[u] == BV_0, sp.b[v] == BV_0,
            sp.e[u] == s.e[v], sp.e[v] == s.e[u],
            sp.nasc[u] == 0, sp.nasc[v] == 0,
            frame_eq(s, sp, {u, v}),
        ))
    return Or(clauses)


def rule_polymer_pivot_kink(s: BlockState, sp: BlockState):
    clauses = []
    for u in range(4):
        cw = (u + 1) & 3
        v = (u + 2) & 3
        ccw = (u + 3) & 3

        cw_self = BitVecVal(1 << ((u + 1) & 3), 4)
        cw_nbr = BitVecVal(1 << ((u + 3) & 3), 4)
        ccw_self = BitVecVal(1 << ((u + 2) & 3), 4)
        ccw_nbr = BitVecVal(1 << (u & 3), 4)
        cw_diag_cw = ccw_self
        cw_diag_dg = ccw_nbr
        ccw_diag_ccw = cw_self
        ccw_diag_dg = cw_nbr

        target_ok = If(is_hydro(s.m[u]), s.b[v] == BV_0, s.m[v] == VACUUM)

        clauses.append(And(
            s.b[u] == cw_self,
            target_ok,
            sp.m[u] == s.m[v], sp.m[v] == s.m[u],
            sp.e[u] == s.e[v], sp.e[v] == s.e[u],
            sp.nasc[u] == 0, sp.nasc[v] == 0,
            sp.b[u] == BV_0,
            sp.b[v] == cw_diag_dg,
            sp.b[cw] == ((s.b[cw] & (~cw_nbr)) | cw_diag_cw),
            sp.m[cw] == s.m[cw], sp.e[cw] == s.e[cw], sp.nasc[cw] == s.nasc[cw],
            frame_eq(s, sp, {u, v, cw}),
        ))
        clauses.append(And(
            s.b[u] == ccw_self,
            target_ok,
            sp.m[u] == s.m[v], sp.m[v] == s.m[u],
            sp.e[u] == s.e[v], sp.e[v] == s.e[u],
            sp.nasc[u] == 0, sp.nasc[v] == 0,
            sp.b[u] == BV_0,
            sp.b[v] == ccw_diag_dg,
            sp.b[ccw] == ((s.b[ccw] & (~ccw_nbr)) | ccw_diag_ccw),
            sp.m[ccw] == s.m[ccw], sp.e[ccw] == s.e[ccw], sp.nasc[ccw] == s.nasc[ccw],
            frame_eq(s, sp, {u, v, ccw}),
        ))
        clauses.append(And(
            s.b[u] == (cw_self | ccw_self),
            target_ok,
            sp.m[u] == s.m[v], sp.m[v] == s.m[u],
            sp.e[u] == s.e[v], sp.e[v] == s.e[u],
            sp.nasc[u] == 0, sp.nasc[v] == 0,
            sp.b[u] == BV_0,
            sp.b[v] == (cw_diag_dg | ccw_diag_dg),
            sp.b[cw] == ((s.b[cw] & (~cw_nbr)) | cw_diag_cw),
            sp.b[ccw] == ((s.b[ccw] & (~ccw_nbr)) | ccw_diag_ccw),
            sp.m[cw] == s.m[cw], sp.e[cw] == s.e[cw], sp.nasc[cw] == s.nasc[cw],
            sp.m[ccw] == s.m[ccw], sp.e[ccw] == s.e[ccw], sp.nasc[ccw] == s.nasc[ccw],
        ))
    return Or(clauses)


def rule_uv_photolysis_v31(s: BlockState, sp: BlockState):
    clauses = []
    for i in range(4):
        tg = sub_tag(s.m[i])
        clauses.append(And(
            s.m[i] >= 2,
            s.m[i] <= SUB_MAX,
            tg != 0,
            sp.m[i] == s.m[i] - tg,
            sp.b[i] == BV_0,
            sp.e[i] == 0,
            sp.nasc[i] == 0,
            frame_eq(s, sp, {i}),
        ))
    return Or(clauses)


RULES = [
    ("1_thermal_dissipation", rule_thermal_dissipation),
    ("2_sub_relax", rule_sub_relax),
    ("3_catabolism_abio", rule_catabolism_abio),
    ("4_catabolism_bio", rule_catabolism_bio),
    ("5_polymerization_poly", rule_polymerization_poly),
    ("6_ligation_lig", rule_ligation_lig),
    ("7_predation_bond_break", rule_predation_bond_break),
    ("8_predation_lysis", rule_predation_lysis),
    ("9_thermal_bond_break", rule_thermal_bond_break),
    ("10_unbonded_monomer_decay", rule_unbonded_monomer_decay),
    ("11_covalent_conduction", rule_covalent_conduction),
    ("12_collisional_cap", rule_collisional_cap),
    ("13_passive_diffusion", rule_passive_diffusion),
    ("14_polymer_pivot_kink", rule_polymer_pivot_kink),
    ("15_uv_photolysis_v31", rule_uv_photolysis_v31),
]


def _fmt_matter(mv: int) -> str:
    if mv == 0:
        return "."
    if mv == 1:
        return "S0"
    if mv <= SUB_MAX:
        lv = 1 + (mv - 2) // 8
        tg = (mv - 2) % 8
        return f"S({lv},{tg})"
    return f"R{mv - MON_MIN}"


def _fmt_state(model, s: BlockState) -> str:
    parts = []
    for i in range(4):
        mv = model.eval(s.m[i], model_completion=True).as_long()
        bv = model.eval(s.b[i], model_completion=True).as_long()
        ev = model.eval(s.e[i], model_completion=True).as_long()
        nv = model.eval(s.nasc[i], model_completion=True).as_long()
        parts.append(f"{_fmt_matter(mv)}(b={bv:x},e={ev},n={nv})")
    return "[" + ", ".join(parts) + "]"


def run_sat_check(s0: BlockState, s1: BlockState) -> None:
    print("--- PART A: WORLD RULES ONLY (Non-Vacuity / SAT Check) ---")
    v0 = valid_state(s0)
    v1 = valid_state(s1)
    phi0 = block_phi(s0)
    phi1 = block_phi(s1)

    sat_count = 0
    for name, rule_fn in RULES:
        slv = Solver()
        slv.add(v0, rule_fn(s0, s1))
        res = slv.check()
        assert res == sat, f"Vacuity failure: {name} returned {res}"
        sat_count += 1
        mdl = slv.model()
        p0 = mdl.eval(phi0, model_completion=True).as_long()
        p1 = mdl.eval(phi1, model_completion=True).as_long()
        v1_ok = bool(mdl.eval(v1, model_completion=True))
        assert v1_ok, f"Invariant failure on witness for {name}"
        print(f"  [SAT] {name:26s} | Phi: {p0:2d} -> {p1:2d} (dPhi={p1 - p0:+d}) | Valid(S')={v1_ok}")

    closed_rules = [fn for name, fn in RULES if name != "15_uv_photolysis_v31"]
    slv_all = Solver()
    slv_all.add(v0, Or([fn(s0, s1) for fn in closed_rules]))
    res_all = slv_all.check()
    assert res_all == sat, f"Full T_world returned {res_all}"
    print(f"  [SAT] Full T_world(S0, S1) (14 closed rules)")

    s2 = make_state("s2")
    s3 = make_state("s3")
    slv_tr = Solver()
    slv_tr.add(
        v0,
        rule_catabolism_bio(s0, s1),
        rule_polymerization_poly(s1, s2),
        rule_ligation_lig(s2, s3),
    )
    res_tr = slv_tr.check()
    assert res_tr == sat, f"3-step chain returned {res_tr}"
    mdl = slv_tr.model()
    phis = [mdl.eval(block_phi(st), model_completion=True).as_long() for st in (s0, s1, s2, s3)]
    print(f"  [SAT] 3-step chain (catabolism_bio -> poly -> lig) | Phi: {phis[0]} -> {phis[1]} -> {phis[2]} -> {phis[3]}")
    print(f"SAT summary: {sat_count}/{len(RULES)} elementary rules SAT, full T_world SAT, 3-step chain SAT.\n")


def run_unsat_check(s0: BlockState, s1: BlockState) -> None:
    print("--- PART B: NEGATED LYAPUNOV (Phi(S') > Phi(S) => UNSAT Proof) ---")
    v0 = valid_state(s0)
    phi0 = block_phi(s0)
    phi1 = block_phi(s1)

    unsat_count = 0
    for name, rule_fn in RULES:
        slv = Solver()
        slv.add(v0, rule_fn(s0, s1), phi1 > phi0)
        res = slv.check()
        assert res == unsat, f"Lyapunov counterexample found for {name}: {slv.model()}"
        unsat_count += 1
        print(f"  [UNSAT] {name:26s} | no transition with Phi(S') > Phi(S)")

    closed_rules = [fn for name, fn in RULES if name != "15_uv_photolysis_v31"]
    slv_all = Solver()
    slv_all.add(v0, Or([fn(s0, s1) for fn in closed_rules]), phi1 > phi0)
    res_all = slv_all.check()
    assert res_all == unsat, f"Lyapunov counterexample in full T_world: {slv_all.model()}"
    print(f"  [UNSAT] Full T_world(S0, S1) (14 closed rules)")
    print(f"UNSAT summary: {unsat_count}/{len(RULES)} elementary rules UNSAT, full T_world UNSAT.\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Independent Z3 SMT verification of TCLG v3.1 world rules")
    parser.add_argument(
        "--mode",
        choices=("both", "sat", "unsat"),
        default="both",
        help="Verification mode: 'sat' (rules-only), 'unsat' (negated Lyapunov), or 'both' (default).",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    print(f"=== TCLG v3.1 Independent Z3 SMT Verification (z3 {z3.get_version_string()}) ===\n")
    s0 = make_state("s0")
    s1 = make_state("s1")

    if args.mode in ("both", "sat"):
        run_sat_check(s0, s1)
    if args.mode in ("both", "unsat"):
        run_unsat_check(s0, s1)

    print(f"VERIFIED in {time.perf_counter() - t0:.2f}s.")


if __name__ == "__main__":
    main()
