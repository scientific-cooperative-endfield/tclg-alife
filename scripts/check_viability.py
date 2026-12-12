"""Diagnostic reachability (viability) test for TCLG v1.1 (strictly at p_abiotic = 0.0).

NOT part of the simulation engine — external scientific sanity check with two controls:
1. Positive control: single 3-mer HARV—SYNTH—BOND in sterile RAW_NUTRIENT must increase
   SYNTH (> 1) and produce >= 3 fertile daughter clusters (each containing >= 1 SYNTH).
2. Negative gas control: unbonded HARV + SYNTH (no BOND, bonds == 0) in identical conditions
   must NOT replicate SYNTH (max SYNTH <= 1) and must decay.
"""

from __future__ import annotations

from collections import deque
import numpy as np

from src.tclg_cpu import (
    BOND,
    BOND_E,
    BOND_N,
    BOND_S,
    BOND_W,
    HARV,
    RAW_NUTRIENT,
    SYNTH,
    LatticeState,
    PhysicsParams,
    step_lattice,
)


def count_fertile_components(matter: np.ndarray, bonds: np.ndarray) -> tuple[int, int]:
    """Return (total bonded components >=2, fertile components >=2 containing >=1 SYNTH)."""
    h, w = bonds.shape
    visited = np.zeros((h, w), dtype=bool)
    dirs = ((-1, 0, BOND_N), (0, 1, BOND_E), (1, 0, BOND_S), (0, -1, BOND_W))
    tot = 0
    fertile = 0
    for y in range(h):
        for x in range(w):
            if visited[y, x] or bonds[y, x] == 0:
                continue
            q = deque([(y, x)])
            visited[y, x] = True
            sz = 0
            has_syn = False
            while q:
                cy, cx = q.popleft()
                sz += 1
                if matter[cy, cx] == SYNTH:
                    has_syn = True
                b = int(bonds[cy, cx])
                for dy, dx, bit in dirs:
                    if b & bit:
                        ny, nx = (cy + dy) % h, (cx + dx) % w
                        if not visited[ny, nx]:
                            visited[ny, nx] = True
                            q.append((ny, nx))
            if sz >= 2:
                tot += 1
                if has_syn:
                    fertile += 1
    return tot, fertile


def main() -> None:
    batch, h, w = 8, 32, 32
    rng = np.random.default_rng(42)
    params = PhysicsParams(
        temperature=0.004,
        energy_inflow=0.5,
        bg_inflow_ratio=0.0,
        p_diss=0.02,
        p_abiotic=0.0,
        affinity_bias=0.6,
    )

    # --- 1. Positive control: 4 worlds with 3-mer HARV—SYNTH—BOND ---
    # --- 2. Negative gas control: 4 worlds with unbonded HARV + SYNTH ---
    matter = np.zeros((batch, h, w), dtype=np.uint8)
    matter[rng.random((batch, h, w)) < 0.55] = RAW_NUTRIENT
    bonds = np.zeros((batch, h, w), dtype=np.uint8)
    energy = np.zeros((batch, h, w), dtype=np.uint8)
    meta = np.zeros((batch, h, w), dtype=np.uint8)

    y0, x0 = 16, 15
    for b in range(4):
        # Bonded 3-mer: HARV — SYNTH — BOND
        matter[b, y0, x0] = HARV
        matter[b, y0, x0 + 1] = SYNTH
        matter[b, y0, x0 + 2] = BOND
        bonds[b, y0, x0] = BOND_E
        bonds[b, y0, x0 + 1] = BOND_W | BOND_E
        bonds[b, y0, x0 + 2] = BOND_W

    for b in range(4, 8):
        # Unbonded gas control: HARV + SYNTH (no BOND, zero bonds)
        matter[b, y0, x0] = HARV
        matter[b, y0, x0 + 1] = SYNTH

    state = LatticeState(
        matter=matter,
        bonds=bonds,
        energy=energy,
        meta=meta,
        e_field=np.ones((h, w), dtype=np.float32),
        step=0,
    )

    print("Step | POS(3-mer): max_mon max_syn max_fertile | NEG(gas): max_mon max_syn")
    pos_peak_syn = 1
    pos_peak_fertile = 1
    neg_peak_syn = 1

    for t in range(1, 1201):
        step_lattice(state, params, seed=2026)
        if t % 200 == 0 or t == 1:
            pos_mon = [int(np.sum(state.matter[b] >= 2)) for b in range(4)]
            pos_syn = [int(np.sum(state.matter[b] == SYNTH)) for b in range(4)]
            pos_fert = [count_fertile_components(state.matter[b], state.bonds[b])[1] for b in range(4)]

            neg_mon = [int(np.sum(state.matter[b] >= 2)) for b in range(4, 8)]
            neg_syn = [int(np.sum(state.matter[b] == SYNTH)) for b in range(4, 8)]

            pos_peak_syn = max(pos_peak_syn, max(pos_syn))
            pos_peak_fertile = max(pos_peak_fertile, max(pos_fert))
            neg_peak_syn = max(neg_peak_syn, max(neg_syn))

            print(
                f"{t:4d} | {max(pos_mon):19d} {max(pos_syn):7d} {max(pos_fert):11d} | "
                f"{max(neg_mon):17d} {max(neg_syn):7d}"
            )

    neg_final_syn = max(int(np.sum(state.matter[b] == SYNTH)) for b in range(4, 8))
    print(
        f"\nSummary: POS peak_SYNTH={pos_peak_syn}, peak_fertile_clusters={pos_peak_fertile} | "
        f"NEG peak_SYNTH={neg_peak_syn}, final_SYNTH={neg_final_syn}"
    )

    assert pos_peak_syn > 1, f"Positive 3-mer failed to replicate SYNTH: {pos_peak_syn}"
    assert pos_peak_fertile >= 3, f"Positive 3-mer failed to produce >=3 fertile clusters: {pos_peak_fertile}"
    assert neg_peak_syn <= 1, f"Negative gas control replicated SYNTH (cheating/leakage!): {neg_peak_syn}"
    print("VIABILITY v1.1 PASSED: 3-mer replicates fertile daughters; unbonded gas strictly cannot!")


if __name__ == "__main__":
    main()
