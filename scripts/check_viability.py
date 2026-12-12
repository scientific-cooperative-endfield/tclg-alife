"""Diagnostic reachability (viability) test for minimal autocatalytic motif in TCLG v1.0.

NOT part of the simulation engine — strictly an external scientific sanity check:
Places a single 4-monomer bonded ring (HARV-SYNTH-SYNTH-BOND) into a sterile lattice
containing ONLY RAW_NUTRIENT + VACUUM with p_abiotic = 0.0, and checks whether it
grows, synthesizes new monomers, forms new bonds, and produces multiple bonded clusters.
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


def count_bonded_components(bonds: np.ndarray) -> tuple[int, list[int]]:
    """Count connected components of size >= 2 formed by covalent bonds on a 2D torus."""
    h, w = bonds.shape
    visited = np.zeros((h, w), dtype=bool)
    sizes: list[int] = []
    dirs = ((-1, 0, BOND_N), (0, 1, BOND_E), (1, 0, BOND_S), (0, -1, BOND_W))
    for y in range(h):
        for x in range(w):
            if visited[y, x] or bonds[y, x] == 0:
                continue
            q = deque([(y, x)])
            visited[y, x] = True
            sz = 0
            while q:
                cy, cx = q.popleft()
                sz += 1
                b = int(bonds[cy, cx])
                for dy, dx, bit in dirs:
                    if b & bit:
                        ny, nx = (cy + dy) % h, (cx + dx) % w
                        if not visited[ny, nx]:
                            visited[ny, nx] = True
                            q.append((ny, nx))
            if sz >= 2:
                sizes.append(sz)
    sizes.sort(reverse=True)
    return len(sizes), sizes


def main() -> None:
    batch, h, w = 4, 32, 32
    rng = np.random.default_rng(42)

    matter = np.zeros((batch, h, w), dtype=np.uint8)
    matter[rng.random((batch, h, w)) < 0.65] = RAW_NUTRIENT
    bonds = np.zeros((batch, h, w), dtype=np.uint8)
    energy = np.zeros((batch, h, w), dtype=np.uint8)
    meta = np.zeros((batch, h, w), dtype=np.uint8)

    # Seed a single 4-monomer autocatalytic 2x2 ring in each sterile world:
    #   (16, 16) HARV  -- (16, 17) SYNTH
    #       |                 |
    #   (17, 16) BOND  -- (17, 17) SYNTH
    y0, x0 = 16, 16
    for b in range(batch):
        matter[b, y0, x0] = HARV
        matter[b, y0, x0 + 1] = SYNTH
        matter[b, y0 + 1, x0] = BOND
        matter[b, y0 + 1, x0 + 1] = SYNTH

        bonds[b, y0, x0] = BOND_E | BOND_S
        bonds[b, y0, x0 + 1] = BOND_W | BOND_S
        bonds[b, y0 + 1, x0] = BOND_N | BOND_E
        bonds[b, y0 + 1, x0 + 1] = BOND_N | BOND_W

    e_field = np.ones((h, w), dtype=np.float32)

    state = LatticeState(
        matter=matter,
        bonds=bonds,
        energy=energy,
        meta=meta,
        e_field=e_field,
        step=0,
    )

    params = PhysicsParams(
        temperature=0.004,
        energy_inflow=0.5,
        bg_inflow_ratio=0.0,  # Zero background inflow: ONLY HARV can harvest!
        p_diss=0.02,
        p_abiotic=0.0,        # Zero abiotic seeding: ALL new monomers must come from seed!
        affinity_bias=0.6,
    )

    print("Step | Mean Monomers | Max Bonds | Max Components (>=2) | Best World H/S/B")
    peak_monomers = 4
    peak_bonds = 4
    peak_components = 1
    for t in range(1, 1001):
        step_lattice(state, params, seed=2026)
        if t % 200 == 0 or t == 1:
            mons = [int(np.sum(state.matter[b] >= 2)) for b in range(batch)]
            bnds = [int(np.sum(np.unpackbits(state.bonds[b]))) // 2 for b in range(batch)]
            comps = [count_bonded_components(state.bonds[b])[0] for b in range(batch)]
            best_b = int(np.argmax(bnds))
            nh = int(np.sum(state.matter[best_b] == HARV))
            ns = int(np.sum(state.matter[best_b] == SYNTH))
            nb = int(np.sum(state.matter[best_b] == BOND))
            peak_monomers = max(peak_monomers, max(mons))
            peak_bonds = max(peak_bonds, max(bnds))
            peak_components = max(peak_components, max(comps))
            print(
                f"{t:4d} | {np.mean(mons):13.1f} | {max(bnds):9d} | {max(comps):20d} | "
                f"w={best_b}: {nh}/{ns}/{nb}"
            )

    print(
        f"\nSummary: peak_monomers={peak_monomers} (start=4), "
        f"peak_bonds={peak_bonds} (start=4), peak_components={peak_components} (start=1)"
    )
    assert peak_monomers >= 40, f"Seed failed to grow monomers: {peak_monomers}"
    assert peak_bonds >= 10, f"Seed failed to grow covalent bonds: {peak_bonds}"
    assert peak_components >= 2, f"Seed failed to produce daughter bonded clusters: {peak_components}"
    print("VIABILITY CHECK PASSED: Minimal 4-monomer autocatalytic motif grows and buds!")


if __name__ == "__main__":
    main()
