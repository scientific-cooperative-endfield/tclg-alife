"""Part 0: Local audit of MEMB role in TCLG v1.1 (runs/phase4_v11/phase4_deep_final.npz).

Tests whether MEMB (35-46% of bonded cells in v1.1) actually forms hollow protective
cavities encapsulating HARV/SYNTH/BOND, or primarily won via its 0.5x bond-break discount.
1. Cavity flood-fill test: counts non-MEMB functional monomers strictly inside closed MEMB walls.
2. Shielding metric: mean orthogonal MEMB neighbors around SYNTH/HARV vs 100 within-cluster permutations.
"""

from __future__ import annotations

from collections import deque
from pathlib import Path
import numpy as np

MEMB = 2
HARV = 4
SYNTH = 7
BOND = 8


def audit_world(matter: np.ndarray, bonds: np.ndarray, rng: np.random.Generator) -> dict:
    h, w = matter.shape
    is_memb_wall = (matter == MEMB) & (bonds != 0)
    non_wall = ~is_memb_wall

    # Partition non-wall cells into 4-connected regions on the torus.
    # The largest region is the exterior "ocean"; all smaller regions are strictly enclosed cavities!
    comp_id = np.full((h, w), -1, dtype=np.int32)
    comp_sizes: list[int] = []
    cid = 0
    for y in range(h):
        for x in range(w):
            if non_wall[y, x] and comp_id[y, x] == -1:
                q = deque([(y, x)])
                comp_id[y, x] = cid
                sz = 0
                while q:
                    cy, cx = q.popleft()
                    sz += 1
                    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        ny, nx = (cy + dy) % h, (cx + dx) % w
                        if non_wall[ny, nx] and comp_id[ny, nx] == -1:
                            comp_id[ny, nx] = cid
                            q.append((ny, nx))
                comp_sizes.append(sz)
                cid += 1

    exterior_id = int(np.argmax(comp_sizes)) if comp_sizes else -1
    inside_cavity = non_wall & (comp_id != exterior_id)
    n_cavities = max(0, len(comp_sizes) - 1)
    cavity_cells = int(np.sum(inside_cavity))

    core_mask = (matter == HARV) | (matter == SYNTH) | (matter == BOND)
    core_total = int(np.sum(core_mask))
    core_inside = int(np.sum(core_mask & inside_cavity))
    core_adj_memb = int(
        np.sum(
            core_mask
            & (
                np.roll(is_memb_wall, 1, 0)
                | np.roll(is_memb_wall, -1, 0)
                | np.roll(is_memb_wall, 1, 1)
                | np.roll(is_memb_wall, -1, 1)
            )
        )
    )

    # Shielding metric: mean orthogonal MEMB neighbors around bonded (HARV | SYNTH)
    # vs 100 random permutations of monomer types strictly within bonded cells
    bonded_mask = bonds != 0
    hs_mask = bonded_mask & ((matter == HARV) | (matter == SYNTH))
    memb_mask = bonded_mask & (matter == MEMB)

    def mean_memb_nbrs(m_arr: np.ndarray) -> tuple[float, float]:
        mm = (m_arr == MEMB) & bonded_mask
        nbr_cnt = (
            np.roll(mm, 1, 0).astype(np.int32)
            + np.roll(mm, -1, 0).astype(np.int32)
            + np.roll(mm, 1, 1).astype(np.int32)
            + np.roll(mm, -1, 1).astype(np.int32)
        )
        hs = ((m_arr == HARV) | (m_arr == SYNTH)) & bonded_mask
        hs_mean = float(np.mean(nbr_cnt[hs])) if np.any(hs) else 0.0
        mm_mean = float(np.mean(nbr_cnt[mm])) if np.any(mm) else 0.0
        return hs_mean, mm_mean

    real_hs, real_mm = mean_memb_nbrs(matter)

    # Null model: permute monomer types across bonded positions (preserving cluster geometry)
    b_coords = np.argwhere(bonded_mask)
    b_types = matter[bonded_mask].copy()
    null_hs = []
    null_mm = []
    if len(b_types) > 10:
        tmp = matter.copy()
        for _ in range(100):
            perm = rng.permutation(b_types)
            tmp[b_coords[:, 0], b_coords[:, 1]] = perm
            nh, nm = mean_memb_nbrs(tmp)
            null_hs.append(nh)
            null_mm.append(nm)
    nh_mu = float(np.mean(null_hs)) if null_hs else 0.0
    nh_sd = float(np.std(null_hs, ddof=1)) if len(null_hs) > 1 else 1e-9
    nm_mu = float(np.mean(null_mm)) if null_mm else 0.0
    nm_sd = float(np.std(null_mm, ddof=1)) if len(null_mm) > 1 else 1e-9

    return {
        "n_cavities": n_cavities,
        "cavity_cells": cavity_cells,
        "core_total": core_total,
        "core_inside": core_inside,
        "core_adj_memb": core_adj_memb,
        "real_hs_memb_nbrs": real_hs,
        "null_hs_memb_nbrs": nh_mu,
        "z_hs_shield": (real_hs - nh_mu) / max(1e-9, nh_sd),
        "real_mm_nbrs": real_mm,
        "null_mm_nbrs": nm_mu,
        "z_mm_cluster": (real_mm - nm_mu) / max(1e-9, nm_sd),
    }


def main() -> None:
    fd = np.load(Path("runs/phase4_v11/phase4_deep_final.npz"))
    matter = fd["matter"]
    bonds = fd["bonds"]
    rng = np.random.default_rng(42)

    labels = ["CONT_W59", "CONT_W26", "CONT_W61", "CONT_W50", "FRESH_W59", "FRESH_W26", "FRESH_W61", "FRESH_W50"]
    print("=" * 116)
    print("PART 0: MEMB ENCAPSULATION & SHIELDING AUDIT ON TCLG v1.1 (runs/phase4_v11/phase4_deep_final.npz)")
    print(
        f"{'Sl':>2s} {'Label':<10s} | {'Cav':>3s} {'CavCel':>6s} | "
        f"{'CoreTot':>7s} {'InCav':>5s} {'AdjMEMB':>7s} | "
        f"{'HS->MEMB (Real vs Null, Z)':<28s} | {'MEMB->MEMB (Real vs Null, Z)'}"
    )
    print("-" * 116)
    for s in range(8):
        r = audit_world(matter[s], bonds[s], rng)
        hs_s = f"{r['real_hs_memb_nbrs']:.2f} vs {r['null_hs_memb_nbrs']:.2f} (Z={r['z_hs_shield']:+5.1f})"
        mm_s = f"{r['real_mm_nbrs']:.2f} vs {r['null_mm_nbrs']:.2f} (Z={r['z_mm_cluster']:+5.1f})"
        print(
            f"{s:2d} {labels[s]:<10s} | {r['n_cavities']:3d} {r['cavity_cells']:6d} | "
            f"{r['core_total']:7d} {r['core_inside']:5d} {r['core_adj_memb']:7d} | "
            f"{hs_s:<28s} | {mm_s}"
        )


if __name__ == "__main__":
    main()
