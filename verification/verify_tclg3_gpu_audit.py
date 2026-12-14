#!/usr/bin/env python3
"""GPU Spec-to-Code Lyapunov Audit & Fossil Tournament Positive Control for TCLG v3.1.

Runs two independent GPU verification suites directly on the production Numba CUDA
kernel (src/tclg3_gpu.py::TCLG3GPUSimulator):
  1. Spec-to-Code Closed-Mode Lyapunov Check (photo_inflow = 0.0):
     Asserts Phi_after <= Phi_before, exact mass conservation, bond symmetry,
     valence bounds, and non-monomer/energy invariants on every single step across
     25,600 random dense world-steps (mode_000 & mode_111) + 2,000 mature evolved
     world-steps (mode_111).
  2. Fossil Tournament Positive Control & iso_tag Integrity Audit:
     Pits mature evolved populations (iso_tag=2) against:
       - PC_EMPTY:   dead ash (0 monomers)
       - PC_BROKEN:  unbonded monomer soup (bonds=0, energy=0, meta=0)
       - PC_EARLY:   early 15k soup
     and audits untagged monomers, tagged non-monomers, and invalid tags.

Requires: CUDA-capable GPU (e.g. Google Colab T4) + numba-cuda.
Run from repository root:
    python3 -m verification.verify_tclg3_gpu_audit
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
import numpy as np

# Allow running both as `python3 -m verification.verify_tclg3_gpu_audit`
# and as `python3 verification/verify_tclg3_gpu_audit.py` from repo root.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.tclg3_cpu import (
    BOND_E,
    BOND_N,
    BOND_S,
    BOND_W,
    E_MAX,
    META_NASCENT_BIT,
    MON_MIN,
    POPCOUNT4,
    SUB_ASH,
    SUB_MAX,
    V_MAX,
    LatticeStateV3,
    PhysicsParamsV3,
    compute_lyapunov_v3,
    init_lattice_v3,
    make_photic_bands_v3,
)
from src.tclg3_gpu import HAS_CUDA, TCLG3GPUSimulator


def _make_v31_params(lw: float, n_bands: int) -> PhysicsParamsV3:
    """Frozen TCLG v3.1 parameters matching Phase 1b / Phase 2B."""
    return PhysicsParamsV3(
        temperature=0.0003,
        photo_inflow=0.20,
        p_diss=0.03,
        p_diff=0.5,
        p_poly_move_scale=8.0,
        hydro_barrier=0.15,
        affinity_bias=0.6,
        p_unzip=0.01,
        p_lig_gen_mult=0.15,
        p_copy_err=0.01,
        light_width_frac=lw,
        n_light_bands=n_bands,
        enable_bio_tags=1,
        enable_k12=1,
        enable_stokes_mem=1,
        stokes_alpha=2.0,
        p_photolyse_eff=0.0015,
        p_bio_gen=0.15,
    )


def _assemble_striped_arena(
    m1: np.ndarray, b1: np.ndarray, e1: np.ndarray, me1: np.ndarray,
    m2: np.ndarray, b2: np.ndarray, e2: np.ndarray, me2: np.ndarray,
    swap_bands: bool, rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Assemble 4 alternating horizontal bands with clean bond seams, ±4% biomass balance, and passive iso_tag."""
    h, w = m1.shape
    am = np.empty((h, w), dtype=np.uint8)
    ab = np.empty((h, w), dtype=np.uint8)
    ae = np.empty((h, w), dtype=np.uint8)
    ame = np.empty((h, w), dtype=np.uint8)
    aiso = np.zeros((h, w), dtype=np.uint8)

    band_h = h // 4
    for bi in range(4):
        y0, y1 = bi * band_h, (bi + 1) * band_h
        use_first = ((bi % 2) == 0) ^ swap_bands
        if use_first:
            am[y0:y1], ab[y0:y1], ae[y0:y1], ame[y0:y1] = m1[y0:y1], b1[y0:y1], e1[y0:y1], me1[y0:y1]
            aiso[y0:y1] = np.where(m1[y0:y1] >= MON_MIN, np.uint8(1), np.uint8(0))
        else:
            am[y0:y1], ab[y0:y1], ae[y0:y1], ame[y0:y1] = m2[y0:y1], b2[y0:y1], e2[y0:y1], me2[y0:y1]
            aiso[y0:y1] = np.where(m2[y0:y1] >= MON_MIN, np.uint8(2), np.uint8(0))
        ab[y0, :] &= np.uint8((~BOND_N) & 0x0F)
        ab[y1 - 1, :] &= np.uint8((~BOND_S) & 0x0F)

    for _ in range(2):
        c1, c2 = int(np.sum(aiso == 1)), int(np.sum(aiso == 2))
        if c1 == 0 or c2 == 0 or abs(c1 - c2) <= 0.04 * max(c1, c2):
            break
        heavy_tag = 1 if c1 > c2 else 2
        excess = abs(c1 - c2)
        ys, xs = np.where((aiso == heavy_tag) & (ab == 0))
        n_trim = min(excess, len(ys))
        if n_trim > 0:
            pick = rng.choice(len(ys), size=n_trim, replace=False)
            am[ys[pick], xs[pick]] = SUB_ASH
            ae[ys[pick], xs[pick]] = 0
            ame[ys[pick], xs[pick]] = 0
            aiso[ys[pick], xs[pick]] = 0

    return am, ab, ae, ame, aiso


def _check_invariants(st: LatticeStateV3, mass0: np.ndarray, phi_prev: np.ndarray) -> dict[str, int | np.ndarray]:
    phi_cur = compute_lyapunov_v3(st)
    dphi = phi_cur - phi_prev
    mass_cur = np.sum(st.matter > 0, axis=(1, 2))
    b_n = (st.bonds & BOND_N) != 0
    b_s_up = (np.roll(st.bonds, 1, axis=1) & BOND_S) != 0
    b_e = (st.bonds & BOND_E) != 0
    b_w_rt = (np.roll(st.bonds, -1, axis=2) & BOND_W) != 0
    sym_err = int(np.sum(b_n != b_s_up) + np.sum(b_e != b_w_rt))
    val_err = int(np.sum(POPCOUNT4[st.bonds] > V_MAX[st.matter]))
    non_mon = st.matter < MON_MIN
    nm_err = (
        int(np.sum(st.energy[non_mon] != 0))
        + int(np.sum(st.bonds[non_mon] != 0))
        + int(np.sum((st.meta[non_mon] & META_NASCENT_BIT) != 0))
    )
    e_hi_err = int(np.sum(st.energy > E_MAX))
    return {
        "phi_viol": int(np.sum(dphi > 0)),
        "max_dphi": int(np.max(dphi)),
        "mass_viol": int(np.sum(mass_cur != mass0)),
        "sym_err": sym_err,
        "val_err": val_err,
        "nm_err": nm_err,
        "e_hi_err": e_hi_err,
        "phi_cur": phi_cur,
    }


def _iso_audit(st: LatticeStateV3) -> dict[str, int]:
    mon = st.matter >= MON_MIN
    return {
        "untagged_mon": int(np.sum(mon & (st.iso_tag == 0))),
        "tagged_non_mon": int(np.sum((~mon) & (st.iso_tag != 0))),
        "invalid_tag": int(np.sum(st.iso_tag > 2)),
    }


def evolve_mature_populations(evolve_steps: int = 100_000) -> tuple[LatticeStateV3, np.ndarray, list[PhysicsParamsV3]]:
    t0 = time.perf_counter()
    h, w = 128, 128
    ef_syn = make_photic_bands_v3(h, w, light_width_frac=0.35, n_light_bands=2)
    ef_full = make_photic_bands_v3(h, w, light_width_frac=1.00, n_light_bands=1)
    ef4 = np.stack([ef_syn, ef_syn, ef_full, ef_full], axis=0)
    params4 = [
        _make_v31_params(0.35, 2),
        _make_v31_params(0.35, 2),
        _make_v31_params(1.00, 1),
        _make_v31_params(1.00, 1),
    ]

    st_init = init_lattice_v3(4, h, w, seed=12345, substrate_density=0.35, monomer_density=0.20, init_sub_level=0)
    st_init.e_field = ef4
    sim_live = TCLG3GPUSimulator(st_init, params4, seed=12346)
    chunk = 25_000
    rem = evolve_steps
    while rem > 0:
        n = min(chunk, rem)
        sim_live.run(n)
        sim_live.synchronize()
        rem -= n
        print(f"  [evolve mature] step={sim_live.step:,}/{evolve_steps:,} ({time.perf_counter()-t0:.1f}s)", flush=True)
    return sim_live.to_host_state(), ef4, params4


def run_tournament_positive_control(
    st_live: LatticeStateV3,
    ef4: np.ndarray,
    params4: list[PhysicsParamsV3],
    tournament_steps: int = 50_000,
) -> None:
    print("\n=== CHECK 1: FOSSIL TOURNAMENT POSITIVE CONTROL & ISO_TAG INTEGRITY ===", flush=True)
    h, w = st_live.matter.shape[1], st_live.matter.shape[2]

    st_e0 = init_lattice_v3(4, h, w, seed=77700, substrate_density=0.35, monomer_density=0.20, init_sub_level=0)
    st_e0.e_field = ef4
    sim_early = TCLG3GPUSimulator(st_e0, params4, seed=77701)
    sim_early.run(15_000)
    st_early = sim_early.to_host_state()

    rng = np.random.default_rng(999111)
    n_arenas = 12
    a_m = np.empty((n_arenas, h, w), dtype=np.uint8)
    a_b = np.empty((n_arenas, h, w), dtype=np.uint8)
    a_e = np.empty((n_arenas, h, w), dtype=np.uint8)
    a_me = np.empty((n_arenas, h, w), dtype=np.uint8)
    a_iso = np.empty((n_arenas, h, w), dtype=np.uint8)
    a_ef = np.empty((n_arenas, h, w), dtype=np.float32)
    a_params: list[PhysicsParamsV3] = []

    idx = 0
    for kind in ("PC_EMPTY", "PC_BROKEN", "PC_EARLY"):
        for wi in (0, 2):  # 1 SYN_COLD, 1 FULL_COLD
            for swap in (False, True):
                m2, b2, e2, me2 = st_live.matter[wi], st_live.bonds[wi], st_live.energy[wi], st_live.meta[wi]
                if kind == "PC_EMPTY":
                    m1 = np.where(m2 >= MON_MIN, np.uint8(SUB_ASH), m2)
                    b1 = np.zeros_like(b2)
                    e1 = np.zeros_like(e2)
                    me1 = np.zeros_like(me2)
                elif kind == "PC_BROKEN":
                    m1 = m2.copy()
                    b1 = np.zeros_like(b2)
                    e1 = np.zeros_like(e2)
                    me1 = np.zeros_like(me2)
                else:
                    m1, b1, e1, me1 = st_early.matter[wi], st_early.bonds[wi], st_early.energy[wi], st_early.meta[wi]

                am, ab, ae, ame, aiso = _assemble_striped_arena(m1, b1, e1, me1, m2, b2, e2, me2, swap, rng)
                a_m[idx], a_b[idx], a_e[idx], a_me[idx], a_iso[idx] = am, ab, ae, ame, aiso
                a_ef[idx] = ef4[wi]
                a_params.append(params4[wi])
                idx += 1

    st_t = LatticeStateV3(matter=a_m, bonds=a_b, energy=a_e, meta=a_me, e_field=a_ef, step=0, iso_tag=a_iso)
    sim_t = TCLG3GPUSimulator(st_t, a_params, seed=20260400)

    def _report(step_lbl: str, st_x: LatticeStateV3) -> None:
        aud = _iso_audit(st_x)
        assert aud["untagged_mon"] == 0 and aud["tagged_non_mon"] == 0 and aud["invalid_tag"] == 0, f"iso_tag error: {aud}"
        print(
            f"  [step {step_lbl:>7s}] iso_audit OK: untagged_mon={aud['untagged_mon']}, "
            f"tagged_non_mon={aud['tagged_non_mon']}, invalid_tag={aud['invalid_tag']}",
            flush=True,
        )
        for kind_i, kind in enumerate(("PC_EMPTY", "PC_BROKEN", "PC_EARLY")):
            f2s, c1s, c2s = [], [], []
            for k in range(kind_i * 4, (kind_i + 1) * 4):
                c1 = int(np.sum(st_x.iso_tag[k] == 1))
                c2 = int(np.sum(st_x.iso_tag[k] == 2))
                f2s.append(c2 / max(1, c1 + c2))
                c1s.append(c1)
                c2s.append(c2)
            print(
                f"    {kind:10s}: mean_frac2={np.mean(f2s)*100:6.2f}% "
                f"(min={np.min(f2s)*100:6.2f}%, max={np.max(f2s)*100:6.2f}%) "
                f"c1={c1s} c2={c2s}",
                flush=True,
            )

    _report("0", st_t)
    checkpoints = [c for c in (10_000, 25_000, tournament_steps) if c <= tournament_steps]
    for chk in sorted(set(checkpoints)):
        sim_t.run(chk - sim_t.step)
        _report(str(chk), sim_t.to_host_state())


def run_gpu_lyapunov_check(st_live: LatticeStateV3 | None, closed_steps: int = 50) -> None:
    print("\n=== CHECK 2: SPEC-TO-CODE GPU CLOSED-MODE LYAPUNOV CHECK ===", flush=True)
    t0 = time.perf_counter()

    for label, flags in (("mode_000", (0, 0, 0)), ("mode_111", (1, 1, 1))):
        b_size, h, w = 256, 32, 32
        rng = np.random.default_rng(42000 + flags[0] * 100)
        st = init_lattice_v3(b_size, h, w, seed=700 + flags[0], substrate_density=0.35, monomer_density=0.35, init_sub_level=5)
        sub_m = (st.matter >= 2) & (st.matter <= SUB_MAX)
        st.matter[sub_m] = (
            2 + rng.integers(0, 6, size=int(sub_m.sum())) * 8 + rng.integers(0, 8, size=int(sub_m.sum()))
        ).astype(np.uint8)
        mon_m = st.matter >= MON_MIN
        st.energy[mon_m] = rng.integers(0, E_MAX + 1, size=int(mon_m.sum()), dtype=np.uint8)
        st.e_field = np.ones((b_size, h, w), dtype=np.float32)

        p_warm = PhysicsParamsV3(
            temperature=0.002, photo_inflow=0.30, p_diss=0.02, p_diff=0.5,
            enable_bio_tags=flags[0], enable_k12=flags[1], enable_stokes_mem=flags[2],
            p_photolyse_eff=0.05, p_bio_gen=0.5,
        )
        sim_w = TCLG3GPUSimulator(st, [p_warm] * b_size, seed=8888)
        sim_w.run(10)
        st_w = sim_w.to_host_state()

        p_closed = PhysicsParamsV3(
            temperature=0.05, photo_inflow=0.0, p_diss=0.05, p_diff=0.5,
            p_poly_move_scale=8.0,
            enable_bio_tags=flags[0], enable_k12=flags[1], enable_stokes_mem=flags[2],
            p_photolyse_eff=0.50, p_bio_gen=0.50,
        )
        sim_c = TCLG3GPUSimulator(st_w, [p_closed] * b_size, seed=9999)
        mass0 = np.sum(st_w.matter > 0, axis=(1, 2))
        phi_prev = compute_lyapunov_v3(st_w)
        phi_start_mean = float(np.mean(phi_prev))

        global_max_dphi = -10**9
        for step_i in range(closed_steps):
            sim_c.run(1)
            r = _check_invariants(sim_c.to_host_state(), mass0, phi_prev)
            assert r["phi_viol"] == 0, f"{label} step {step_i}: Lyapunov violated (max_dPhi={r['max_dphi']})"
            assert r["mass_viol"] == 0 and r["sym_err"] == 0 and r["val_err"] == 0 and r["nm_err"] == 0 and r["e_hi_err"] == 0, (
                f"{label} step {step_i}: invariant violation {r}"
            )
            global_max_dphi = max(global_max_dphi, int(r["max_dphi"]))
            phi_prev = r["phi_cur"]

        world_steps = b_size * closed_steps
        block_steps = world_steps * (h // 2) * (w // 2)
        print(
            f"  [PASS Random {label}] world_steps={world_steps:,} (blocks={block_steps:,}) | "
            f"phi_viol=0, max_dPhi={global_max_dphi} | mean_Phi: {phi_start_mean:.1f} -> {float(np.mean(phi_prev)):.1f}",
            flush=True,
        )

    if st_live is not None:
        p_closed_real = PhysicsParamsV3(
            temperature=0.005, photo_inflow=0.0, p_diss=0.03, p_diff=0.5,
            p_poly_move_scale=8.0,
            enable_bio_tags=1, enable_k12=1, enable_stokes_mem=1,
            p_photolyse_eff=0.0015, p_bio_gen=0.15,
        )
        sim_r = TCLG3GPUSimulator(st_live, [p_closed_real] * st_live.matter.shape[0], seed=55555)
        mass0 = np.sum(st_live.matter > 0, axis=(1, 2))
        phi_prev = compute_lyapunov_v3(st_live)
        phi_start_mean = float(np.mean(phi_prev))
        n_steps_r = 500
        global_max_dphi = -10**9
        for step_i in range(n_steps_r):
            sim_r.run(1)
            r = _check_invariants(sim_r.to_host_state(), mass0, phi_prev)
            assert r["phi_viol"] == 0, f"Real evolved step {step_i}: Lyapunov violated (max_dPhi={r['max_dphi']})"
            assert r["mass_viol"] == 0 and r["sym_err"] == 0 and r["val_err"] == 0 and r["nm_err"] == 0 and r["e_hi_err"] == 0, (
                f"Real evolved step {step_i}: invariant violation {r}"
            )
            global_max_dphi = max(global_max_dphi, int(r["max_dphi"]))
            phi_prev = r["phi_cur"]

        ws_r = st_live.matter.shape[0] * n_steps_r
        bs_r = ws_r * (st_live.matter.shape[1] // 2) * (st_live.matter.shape[2] // 2)
        print(
            f"  [PASS Real 111]      world_steps={ws_r:,} (blocks={bs_r:,}) | "
            f"phi_viol=0, max_dPhi={global_max_dphi} | mean_Phi: {phi_start_mean:.1f} -> {float(np.mean(phi_prev)):.1f}",
            flush=True,
        )

    print(f"GPU Lyapunov check PASSED in {time.perf_counter()-t0:.1f}s.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="GPU Spec-to-Code Lyapunov & Fossil Tournament Positive Control Audit")
    parser.add_argument("--check", choices=("all", "lyapunov", "tournament"), default="all")
    parser.add_argument("--evolve-steps", type=int, default=100_000, help="Steps to evolve mature populations")
    parser.add_argument("--tournament-steps", type=int, default=50_000, help="Fossil tournament steps")
    parser.add_argument("--closed-steps", type=int, default=50, help="Closed-mode GPU steps per 256-world batch")
    args = parser.parse_args()

    if not HAS_CUDA:
        raise SystemExit("CUDA GPU is required to run verification.verify_tclg3_gpu_audit (HAS_CUDA=False).")

    st_live = None
    ef4 = None
    params4 = None
    if args.check in ("all", "tournament"):
        st_live, ef4, params4 = evolve_mature_populations(args.evolve_steps)
        run_tournament_positive_control(st_live, ef4, params4, args.tournament_steps)
    if args.check in ("all", "lyapunov"):
        run_gpu_lyapunov_check(st_live, args.closed_steps)


if __name__ == "__main__":
    main()
