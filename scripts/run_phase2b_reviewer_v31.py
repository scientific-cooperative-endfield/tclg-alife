"""Phase 2B GPU Experiment for Frozen TCLG v3.1 (03a4294):
  Block 2: Multi-PERM12 Invariance (5 blind chem_seeds {101, 202, 303, 404, 505} x 8 worlds = 40 worlds, 400k steps)
  Block 3: 1.0M -> 2.0M Extension (4 mature V31_111 worlds, 100 slices + E1=1.2M & E2=2.0M checkpoints)
           + 56-Arena Fossil Tournament (48 cross-epoch E0/E1/E2 + 8 positive control 30k vs 2.0M, passive iso_tag)
"""

from __future__ import annotations

import json
from pathlib import Path
import time
import numpy as np

from src.tclg3_cpu import (
    BOND_E,
    BOND_N,
    BOND_S,
    BOND_W,
    DEFAULT_CHEM_V3,
    MON_MIN,
    POPCOUNT4,
    SUB_ASH,
    SUB_MAX,
    LatticeStateV3,
    PhysicsParamsV3,
    build_chemistry_v3,
    init_lattice_v3,
    make_photic_bands_v3,
)
from src.tclg3_gpu import FLUX_NAMES_V3, HAS_CUDA, TCLG3GPUSimulator
from scripts.run_phase2a_scaling_v31 import _check_mass_sym, _fast_metrics_scaling

OUT_DIR = Path("/content/runs/phase2_v31/reviewer")
IN_P1B = Path("/content/runs/phase1b_v31")

CHEM_SEEDS = [101, 202, 303, 404, 505]


def _make_v31_params(lw: float, n_bands: int) -> PhysicsParamsV3:
    return PhysicsParamsV3(
        temperature=0.0003, photo_inflow=0.20, p_diss=0.03, p_diff=0.5,
        p_poly_move_scale=8.0, hydro_barrier=0.15, affinity_bias=0.6,
        p_unzip=0.01, p_lig_gen_mult=0.15, p_copy_err=0.01,
        light_width_frac=lw, n_light_bands=n_bands,
        enable_bio_tags=1, enable_k12=1, enable_stokes_mem=1, stokes_alpha=2.0,
        p_photolyse_eff=0.0015, p_bio_gen=0.15,
    )


def run_block2_multiperm12() -> None:
    print("=== Block 2: Multi-PERM12 Invariance (5 blind chemistries x 8 worlds = 40 worlds, 400k steps) ===")
    t0 = time.perf_counter()
    h, w = 128, 128
    ef_syn = make_photic_bands_v3(h, w, light_width_frac=0.35, n_light_bands=2)
    ef_full = make_photic_bands_v3(h, w, light_width_frac=1.00, n_light_bands=1)
    p_syn = _make_v31_params(0.35, 2)
    p_full = _make_v31_params(1.00, 1)

    all_m400 = np.empty((40, h, w), dtype=np.uint8)
    all_b400 = np.empty((40, h, w), dtype=np.uint8)
    all_meta: list[dict] = []

    tel_path = OUT_DIR / "block2_multiperm12_telemetry.jsonl"
    with tel_path.open("w", encoding="utf-8") as fh:
        for ci, cseed in enumerate(CHEM_SEEDS):
            tc = time.perf_counter()
            chem = build_chemistry_v3(cseed)
            perm8 = chem["PERM8"]
            matter = np.zeros((8, h, w), dtype=np.uint8)
            bonds = np.zeros((8, h, w), dtype=np.uint8)
            energy = np.zeros((8, h, w), dtype=np.uint8)
            meta = np.zeros((8, h, w), dtype=np.uint8)
            ef = np.zeros((8, h, w), dtype=np.float32)
            plist: list[PhysicsParamsV3] = []
            mlist: list[dict] = []

            for i in range(8):
                is_syn = i < 4
                s_idx = i if is_syn else (i - 4)
                st_i = init_lattice_v3(1, h, w, seed=5000 + cseed * 10 + i, substrate_density=0.35, monomer_density=0.20, init_sub_level=0)
                matter[i] = st_i.matter[0]
                ef[i] = ef_syn if is_syn else ef_full
                plist.append(p_syn if is_syn else p_full)
                mlist.append({"chem_seed": cseed, "slot_local": i, "slot_global": ci * 8 + i, "niche": "SYN_COLD" if is_syn else "FULL_COLD", "seed_idx": s_idx})

            st0 = LatticeStateV3(matter=matter, bonds=bonds, energy=energy, meta=meta, e_field=ef, step=0)
            mass0 = np.sum(st0.matter > 0, axis=(1, 2))
            sim = TCLG3GPUSimulator(st0, plist, seed=9000 + cseed, chem=chem)

            for _ in range(40):
                sim.run(10_000)
                flux = sim.read_flux(reset=True)
                st_cur = sim.to_host_state()
                for b in range(8):
                    mon, nb, cl4, cl8, cl12, cl16, max_cl, mcl, hf, ek12, btags = _fast_metrics_scaling(
                        st_cur.matter[b], st_cur.bonds[b], perm8,
                    )
                    f_dict = {name: int(flux[b, k]) for k, name in enumerate(FLUX_NAMES_V3)}
                    tot_s = int(np.sum(btags)); bio_s = int(np.sum(btags[1:]))
                    row = {
                        "step": int(sim.step), **mlist[b],
                        "mon": int(mon), "bonds": int(nb), "cl4": int(cl4), "cl8": int(cl8),
                        "cl12": int(cl12), "mean_cl_size": round(float(mcl), 4),
                        "hydro_frac": round(float(hf), 4), "eff_K12": round(float(ek12), 3),
                        "bio_sub_frac": round(float(bio_s / max(1, tot_s)), 4),
                        "bio_tag_counts": [int(x) for x in btags],
                        **f_dict,
                    }
                    fh.write(json.dumps(row) + "\n")
                fh.flush()

            st_end = sim.to_host_state()
            m_err, s_err = _check_mass_sym(st_end.matter, st_end.bonds, mass0)
            assert m_err == 0 and s_err == 0
            all_m400[ci * 8 : (ci + 1) * 8] = st_end.matter
            all_b400[ci * 8 : (ci + 1) * 8] = st_end.bonds
            all_meta.extend(mlist)
            alv = sum(1 for b in range(8) if int(np.sum(st_end.matter[b] >= MON_MIN)) >= 500)
            print(f"  chem_seed={cseed}: alive={alv}/8, elapsed={time.perf_counter()-tc:.1f}s, mass_err=0, sym_err=0")

    np.savez_compressed(
        OUT_DIR / "block2_multiperm12_400k.npz",
        matter=all_m400, bonds=all_b400, meta_json=np.array(json.dumps(all_meta)),
    )
    print(f"Block 2 Multi-PERM12 done in {time.perf_counter()-t0:.1f}s.")


def _assemble_striped_arena(
    m1: np.ndarray, b1: np.ndarray, e1: np.ndarray, me1: np.ndarray,
    m2: np.ndarray, b2: np.ndarray, e2: np.ndarray, me2: np.ndarray,
    swap_bands: bool, rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Assemble 4 alternating 32-row horizontal bands with clean bond seams, ±5% biomass balance, and passive iso_tag."""
    h, w = m1.shape
    am = np.empty((h, w), dtype=np.uint8)
    ab = np.empty((h, w), dtype=np.uint8)
    ae = np.empty((h, w), dtype=np.uint8)
    ame = np.empty((h, w), dtype=np.uint8)
    aiso = np.zeros((h, w), dtype=np.uint8)

    band_h = h // 4  # 32
    for bi in range(4):
        y0 = bi * band_h; y1 = (bi + 1) * band_h
        use_first = ((bi % 2) == 0) ^ swap_bands
        if use_first:
            am[y0:y1] = m1[y0:y1]; ab[y0:y1] = b1[y0:y1]; ae[y0:y1] = e1[y0:y1]; ame[y0:y1] = me1[y0:y1]
            aiso[y0:y1] = np.where(m1[y0:y1] >= MON_MIN, np.uint8(1), np.uint8(0))
        else:
            am[y0:y1] = m2[y0:y1]; ab[y0:y1] = b2[y0:y1]; ae[y0:y1] = e2[y0:y1]; ame[y0:y1] = me2[y0:y1]
            aiso[y0:y1] = np.where(m2[y0:y1] >= MON_MIN, np.uint8(2), np.uint8(0))
        # Clear vertical bonds crossing band seams so symmetry is 100% preserved
        ab[y0, :] &= np.uint8((~BOND_N) & 0x0F)
        ab[y1 - 1, :] &= np.uint8((~BOND_S) & 0x0F)

    # Equalize starting monomer biomass within ±5% by removing excess unbonded monomers (or whole small clusters) to S0
    for _ in range(2):
        c1 = int(np.sum(aiso == 1)); c2 = int(np.sum(aiso == 2))
        if c1 == 0 or c2 == 0:
            break
        if abs(c1 - c2) <= 0.04 * max(c1, c2):
            break
        heavy_tag = 1 if c1 > c2 else 2
        excess = abs(c1 - c2)
        # First trim unbonded monomers of heavy_tag
        ys, xs = np.where((aiso == heavy_tag) & (ab == 0))
        n_trim = min(excess, len(ys))
        if n_trim > 0:
            pick = rng.choice(len(ys), size=n_trim, replace=False)
            am[ys[pick], xs[pick]] = SUB_ASH
            ae[ys[pick], xs[pick]] = 0
            ame[ys[pick], xs[pick]] = 0
            aiso[ys[pick], xs[pick]] = 0

    return am, ab, ae, ame, aiso


def run_block3_extension_and_tournament() -> None:
    print("=== Block 3: 1.0M -> 2.0M Extension (B=4) + 56-Arena Fossil Tournament ===")
    t0 = time.perf_counter()
    h, w = 128, 128
    perm8 = DEFAULT_CHEM_V3["PERM8"]

    d400 = np.load(IN_P1B / "block1_ckpt_400k.npz", allow_pickle=False)
    d1m = np.load(IN_P1B / "block2_final_1M.npz", allow_pickle=False)
    meta_1m = json.loads(str(d1m["meta_json"]))

    # Select slots [2, 3, 6, 7]: 2 SYN_COLD + 2 FULL_COLD (all V31_111_fast_low)
    sel = [2, 3, 6, 7]
    w_info = [meta_1m[i] for i in sel]
    e0_idx = [info["src_slot"] for info in w_info]

    # E0 (400k) snapshots
    e0_m = d400["matter"][e0_idx].copy()
    e0_b = d400["bonds"][e0_idx].copy()
    e0_e = d400["energy"][e0_idx].copy()
    e0_me = d400["meta"][e0_idx].copy()

    # Start extension from 1.0M
    ef_syn = make_photic_bands_v3(h, w, light_width_frac=0.35, n_light_bands=2)
    ef_full = make_photic_bands_v3(h, w, light_width_frac=1.00, n_light_bands=1)
    ef4 = np.stack([ef_syn, ef_syn, ef_full, ef_full], axis=0)
    params4 = [_make_v31_params(0.35, 2), _make_v31_params(0.35, 2), _make_v31_params(1.00, 1), _make_v31_params(1.00, 1)]

    st1m = LatticeStateV3(
        matter=d1m["matter"][sel].copy(), bonds=d1m["bonds"][sel].copy(),
        energy=d1m["energy"][sel].copy(), meta=d1m["meta"][sel].copy(),
        e_field=ef4, step=int(d1m["step"]),
    )
    mass0 = np.sum(st1m.matter > 0, axis=(1, 2))
    sim = TCLG3GPUSimulator(st1m, params4, seed=20260320)

    n_slices = 100
    slices_m = np.empty((n_slices, 4, h, w), dtype=np.uint8)
    slices_b = np.empty((n_slices, 4, h, w), dtype=np.uint8)
    slice_steps = np.empty(n_slices, dtype=np.int64)

    e1_m = e1_b = e1_e = e1_me = None
    tel_path = OUT_DIR / "block3_2M_telemetry.jsonl"
    with tel_path.open("w", encoding="utf-8") as fh:
        for i in range(n_slices):
            sim.run(10_000)
            flux = sim.read_flux(reset=True)
            st_cur = sim.to_host_state()
            slices_m[i] = st_cur.matter; slices_b[i] = st_cur.bonds; slice_steps[i] = sim.step
            for b in range(4):
                mon, nb, cl4, cl8, cl12, cl16, max_cl, mcl, hf, ek12, btags = _fast_metrics_scaling(
                    st_cur.matter[b], st_cur.bonds[b], perm8,
                )
                f_dict = {name: int(flux[b, k]) for k, name in enumerate(FLUX_NAMES_V3)}
                tot_s = int(np.sum(btags)); bio_s = int(np.sum(btags[1:]))
                fh.write(json.dumps({
                    "step": int(sim.step), "slot": b, "niche": w_info[b]["niche"], "seed_idx": w_info[b]["seed_idx"],
                    "mon": int(mon), "bonds": int(nb), "cl8": int(cl8), "cl12": int(cl12),
                    "mean_cl_size": round(float(mcl), 4), "hydro_frac": round(float(hf), 4),
                    "eff_K12": round(float(ek12), 3), "bio_sub_frac": round(float(bio_s / max(1, tot_s)), 4),
                    **f_dict,
                }) + "\n")
            fh.flush()
            if sim.step == 1_200_000:
                e1_m = st_cur.matter.copy(); e1_b = st_cur.bonds.copy(); e1_e = st_cur.energy.copy(); e1_me = st_cur.meta.copy()
                print(f"  Captured E1 (1.2M) at elapsed={time.perf_counter()-t0:.1f}s")
            if sim.step in (1_500_000, 2_000_000):
                m_err, s_err = _check_mass_sym(st_cur.matter, st_cur.bonds, mass0)
                assert m_err == 0 and s_err == 0
                print(f"  [2.0M ext step {sim.step:,}] elapsed={time.perf_counter()-t0:.1f}s, mass_err=0, sym_err=0")

    st2m = sim.to_host_state()
    e2_m, e2_b, e2_e, e2_me = st2m.matter.copy(), st2m.bonds.copy(), st2m.energy.copy(), st2m.meta.copy()

    np.savez_compressed(
        OUT_DIR / "block3_2M_slices.npz",
        matter=slices_m, bonds=slices_b, steps=slice_steps, meta_json=np.array(json.dumps(w_info)),
    )
    np.savez_compressed(
        OUT_DIR / "block3_final_2M.npz",
        matter=e2_m, bonds=e2_b, energy=e2_e, meta=e2_me, e_field=ef4,
        step=np.int64(st2m.step), meta_json=np.array(json.dumps(w_info)),
    )

    # Generate E_early (30k steps from 0 bonds) for the 8-arena positive control
    print("  Generating E_early (30k steps) for 8-arena positive control...")
    st_early0 = init_lattice_v3(4, h, w, seed=77700, substrate_density=0.35, monomer_density=0.20, init_sub_level=0)
    st_early0.e_field = ef4
    sim_e = TCLG3GPUSimulator(st_early0, params4, seed=77701)
    sim_e.run(30_000)
    st_early = sim_e.to_host_state()

    # Build all 56 tournament arenas (48 cross-epoch + 8 positive control)
    print("  Running 56-Arena Fossil Tournament (100,000 steps, passive iso_tag)...")
    t_tour = time.perf_counter()
    rng = np.random.default_rng(20260399)
    a_m = np.empty((56, h, w), dtype=np.uint8)
    a_b = np.empty((56, h, w), dtype=np.uint8)
    a_e = np.empty((56, h, w), dtype=np.uint8)
    a_me = np.empty((56, h, w), dtype=np.uint8)
    a_iso = np.empty((56, h, w), dtype=np.uint8)
    a_ef = np.empty((56, h, w), dtype=np.float32)
    a_params: list[PhysicsParamsV3] = []
    a_meta: list[dict] = []

    epochs_by_w = [
        {
            "E0": (e0_m[wi], e0_b[wi], e0_e[wi], e0_me[wi]),
            "E1": (e1_m[wi], e1_b[wi], e1_e[wi], e1_me[wi]),
            "E2": (e2_m[wi], e2_b[wi], e2_e[wi], e2_me[wi]),
            "E_early": (st_early.matter[wi], st_early.bonds[wi], st_early.energy[wi], st_early.meta[wi]),
        }
        for wi in range(4)
    ]

    idx = 0
    for wi in range(4):
        for ep1, ep2 in (("E0", "E1"), ("E1", "E2"), ("E0", "E2")):
            for swap in (False, True):
                for rep in range(2):
                    m1, b1, e1, me1 = epochs_by_w[wi][ep1]
                    m2, b2, e2, me2 = epochs_by_w[wi][ep2]
                    am, ab, ae, ame, aiso = _assemble_striped_arena(m1, b1, e1, me1, m2, b2, e2, me2, swap, rng)
                    a_m[idx] = am; a_b[idx] = ab; a_e[idx] = ae; a_me[idx] = ame; a_iso[idx] = aiso
                    a_ef[idx] = ef4[wi]; a_params.append(params4[wi])
                    a_meta.append({
                        "arena": idx, "kind": "cross_epoch", "world_idx": wi,
                        "niche": w_info[wi]["niche"], "seed_idx": w_info[wi]["seed_idx"],
                        "epoch_1": ep1, "epoch_2": ep2, "swap": swap, "rep": rep,
                    })
                    idx += 1

    # 8 positive control arenas: E_early (30k) vs E2 (2.0M)
    for wi in range(4):
        for swap in (False, True):
            m1, b1, e1, me1 = epochs_by_w[wi]["E_early"]
            m2, b2, e2, me2 = epochs_by_w[wi]["E2"]
            am, ab, ae, ame, aiso = _assemble_striped_arena(m1, b1, e1, me1, m2, b2, e2, me2, swap, rng)
            a_m[idx] = am; a_b[idx] = ab; a_e[idx] = ae; a_me[idx] = ame; a_iso[idx] = aiso
            a_ef[idx] = ef4[wi]; a_params.append(params4[wi])
            a_meta.append({
                "arena": idx, "kind": "pos_ctrl", "world_idx": wi,
                "niche": w_info[wi]["niche"], "seed_idx": w_info[wi]["seed_idx"],
                "epoch_1": "E_early", "epoch_2": "E2", "swap": swap, "rep": 0,
            })
            idx += 1
    assert idx == 56

    st_t0 = LatticeStateV3(matter=a_m, bonds=a_b, energy=a_e, meta=a_me, e_field=a_ef, step=0, iso_tag=a_iso)
    mass_t0 = np.sum(st_t0.matter > 0, axis=(1, 2))
    m_err0, s_err0 = _check_mass_sym(st_t0.matter, st_t0.bonds, mass_t0)
    assert m_err0 == 0 and s_err0 == 0, f"Arena init error: mass={m_err0}, sym={s_err0}"

    sim_t = TCLG3GPUSimulator(st_t0, a_params, seed=20260400)

    def _snap(st_x: LatticeStateV3) -> list[dict]:
        out = []
        for k in range(56):
            c1 = int(np.sum(st_x.iso_tag[k] == 1))
            c2 = int(np.sum(st_x.iso_tag[k] == 2))
            tot = max(1, c1 + c2)
            out.append({"mon1": c1, "mon2": c2, "frac1": round(c1 / tot, 4), "frac2": round(c2 / tot, 4)})
        return out

    snaps = {"0": _snap(st_t0)}
    for chk in (25_000, 50_000, 100_000):
        sim_t.run(chk - sim_t.step)
        st_x = sim_t.to_host_state()
        m_err, s_err = _check_mass_sym(st_x.matter, st_x.bonds, mass_t0)
        assert m_err == 0 and s_err == 0
        snaps[str(chk)] = _snap(st_x)

    (OUT_DIR / "block3_fossil_tournament.json").write_text(
        json.dumps({"meta": a_meta, "snaps": snaps}, indent=2) + "\n", encoding="utf-8",
    )
    print(f"  56-Arena Fossil Tournament done in {time.perf_counter()-t_tour:.1f}s (total Block 3: {time.perf_counter()-t0:.1f}s).")


def main() -> None:
    assert HAS_CUDA, "CUDA GPU required"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()
    run_block2_multiperm12()
    run_block3_extension_and_tournament()
    print(f"=== Phase 2B Reviewer & 2.0M COMPLETE in {time.perf_counter()-t_all:.1f}s ===")


if __name__ == "__main__":
    main()
