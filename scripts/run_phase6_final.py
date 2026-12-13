"""Phase 6 (Frozen TCLG v2.1, prebio_lig_mode=0, p_abiotic=0, bg=0, ALL DECAY=1.0):
  Block 1: Finite-Size Scaling (64x64 B=8 nb=1, 128x128 B=8 nb=2, 256x256 B=4 nb=4; 1,000,000 steps each, 100 slices).
           Also measures 4-band spatial speciation (Band 0..3 hydro_frac & pairwise JSD_key) on 256x256 at 500k & 1M.
  Block 2: Positive Control Fossil Tournament (30k E_early vs 400k E_mature; 4 worlds x 2 swaps x 4 seeds = 32 arenas, 100k steps, passive iso_tag).
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
import numpy as np

from src.tclg2_cpu import (
    BOND_E,
    BOND_N,
    BOND_S,
    BOND_W,
    CAT_CHANNELS,
    MON_MIN,
    PERM8,
    POPCOUNT4,
    SUB_MIN,
    LatticeStateV2,
    PhysicsParamsV2,
    make_photic_bands_v2,
)
from src.tclg2_gpu import (
    FLUX_BOND_BREAK,
    FLUX_LIG_GEN_BONDED,
    FLUX_LIG_GEN_PREBIO,
    FLUX_LIG_TMPL_D0,
    FLUX_LIG_TMPL_D1,
    FLUX_LIG_TMPL_D2,
    FLUX_LYSE,
    FLUX_POLY_D0,
    FLUX_POLY_D1,
    FLUX_POLY_D2,
    FLUX_SUB_DECAY,
    TCLG2GPUSimulator,
)
from scripts.run_phase3_v21 import (
    KEY_BOND_TARGET,
    KEY_CAT_BEST,
    KEY_LYSE_TARGET,
    PAIR_IDX,
    _analyze_p3_world,
    _exp_entropy,
    _jsd_bits,
)
from scripts.run_phase5_reviewer_battery import _assemble_strip_arena


def _check_mass_and_sym(st: LatticeStateV2, init_mass: np.ndarray) -> None:
    cur_m = np.sum(st.matter > 0, axis=(1, 2), dtype=np.int64)
    assert int(np.sum(np.abs(cur_m - init_mass))) == 0, "Mass conservation violated!"
    bo = st.bonds
    sym_err = (
        int(np.sum(((bo & BOND_E) != 0) != ((np.roll(bo, -1, axis=2) & BOND_W) != 0)))
        + int(np.sum(((bo & BOND_S) != 0) != ((np.roll(bo, -1, axis=1) & BOND_N) != 0)))
    )
    assert sym_err == 0, f"Bond symmetry violated: {sym_err}"


def _band_stats_256(matter: np.ndarray, bonds: np.ndarray) -> dict:
    """Measure hydro_frac and 256-key histogram separately for the 4 vertical bands (x in [0..63], [64..127], [128..191], [192..255])."""
    band_hyd = []
    band_kh = []
    shifts = [(-1, 0), (0, 1), (1, 0), (0, -1)]
    for bi in range(4):
        x0, x1 = bi * 64, (bi + 1) * 64
        mb = matter[:, x0:x1]
        bb = bonds[:, x0:x1]
        bmon = (mb >= MON_MIN) & (bb != 0)
        nb = int(np.sum(bmon))
        nh = int(np.sum(bmon & (((mb - np.uint8(MON_MIN)) & np.uint8(1)) != 0)))
        band_hyd.append(round(nh / max(1, nb), 4))

        # Extract fold keys strictly within band x0..x1 (using full lattice neighbors for exactness)
        kh = np.zeros(256, dtype=np.int64)
        is_mon = matter >= MON_MIN
        rc_all = np.where(is_mon, matter - np.uint8(MON_MIN), np.uint8(0))
        mask_band = np.zeros_like(is_mon)
        mask_band[:, x0:x1] = True
        for d_cp, (dy, dx) in enumerate(shifts):
            bit = np.uint8(1 << d_cp)
            has_b = mask_band & is_mon & ((bonds & bit) != 0)
            if not np.any(has_b):
                continue
            m_nbr = np.roll(np.roll(matter, -dy, axis=0), -dx, axis=1)
            rp_nbr = np.where(m_nbr >= MON_MIN, m_nbr - np.uint8(MON_MIN), np.uint8(0))
            rc = rc_all[has_b]; rp = rp_nbr[has_b]; bc = bonds[has_b]
            other = bc & np.uint8(~bit) & np.uint8(0x0F)
            pc = POPCOUNT4[other]
            opp = np.uint8(1 << ((d_cp + 2) & 3))
            geo = np.where(pc == 0, np.uint8(0), np.where(pc >= 2, np.uint8(3), np.where(other == opp, np.uint8(1), np.uint8(2))))
            ks = PERM8[(rc.astype(np.int32) << 5) | (rp.astype(np.int32) << 2) | geo.astype(np.int32)]
            kh += np.bincount(ks, minlength=256)
        band_kh.append(kh)

    max_jsd = 0.0
    for i in range(4):
        for j in range(i + 1, 4):
            v = _jsd_bits(band_kh[i], band_kh[j])
            if not math.isnan(v) and v > max_jsd:
                max_jsd = v
    return {
        "band_hydro": band_hyd,
        "hydro_spread": round(max(band_hyd) - min(band_hyd), 4),
        "max_band_jsd_key": round(max_jsd, 4),
    }


def run_block1_scaling(out_dir: Path) -> None:
    print("=== BLOCK 1: Finite-Size Scaling (L=64 B=8 nb=1 | L=128 B=8 nb=2 | L=256 B=4 nb=4; 1M steps) ===")
    configs = [
        (64, 8, 1),
        (128, 8, 2),
        (256, 4, 4),
    ]
    sec_mask = np.array([hi <= 4 for hi, _ in CAT_CHANNELS], dtype=bool)
    band_256_report = {}

    for L, B, nb in configs:
        t0 = time.perf_counter()
        rng = np.random.default_rng(20260600 + L)
        matter = np.zeros((B, L, L), dtype=np.uint8)
        u = rng.random((B, L, L), dtype=np.float32)
        matter[u < 0.35] = np.uint8(SUB_MIN)
        mm = (u >= 0.35) & (u < 0.55)
        matter[mm] = rng.integers(MON_MIN, MON_MIN + 8, size=int(mm.sum()), dtype=np.uint8)

        ef = make_photic_bands_v2(L, L, light_width_frac=0.35, n_light_bands=nb)
        p = PhysicsParamsV2(
            temperature=0.0003, photo_inflow=0.20, p_diss=0.03, p_diff=0.5,
            p_poly_move_scale=8.0, hydro_barrier=0.15, affinity_bias=0.6,
            p_unzip=0.01, p_lig_gen_mult=0.15, prebio_lig_mode=0, p_copy_err=0.01,
            light_width_frac=0.35, n_light_bands=nb,
        )
        init_mass = np.sum(matter > 0, axis=(1, 2), dtype=np.int64)
        st0 = LatticeStateV2(matter, np.zeros_like(matter), np.zeros_like(matter), np.zeros_like(matter), ef, 0)
        sim = TCLG2GPUSimulator(st0, p)

        # Warmup numba analyzer for this L
        _ = _analyze_p3_world(matter[0], st0.bonds[0], ef, PERM8, POPCOUNT4, KEY_CAT_BEST, KEY_LYSE_TARGET, KEY_BOND_TARGET, PAIR_IDX)

        n_slices = 100
        interval = 10_000
        slices_m = np.empty((n_slices, B, L, L), dtype=np.uint8)
        slices_b = np.empty((n_slices, B, L, L), dtype=np.uint8)
        jsonl_p = out_dir / f"scaling_L{L}_telemetry.jsonl"
        if jsonl_p.exists():
            jsonl_p.unlink()

        with jsonl_p.open("a") as jf:
            for sl in range(n_slices):
                sim.reset_fluxes()
                sim.step(interval, seed=60000 + L, record_flux=True)
                st = sim.to_host()
                cat_ch, misc = sim.get_fluxes()
                step_now = (sl + 1) * interval
                slices_m[sl] = st.matter
                slices_b[sl] = st.bonds

                if step_now in (10_000, 500_000, 1_000_000):
                    _check_mass_and_sym(st, init_mass)

                if L == 256 and step_now in (500_000, 1_000_000):
                    band_256_report[str(step_now)] = [
                        _band_stats_256(st.matter[b], st.bonds[b]) for b in range(B)
                    ]

                alive = 0
                for b in range(B):
                    an = _analyze_p3_world(st.matter[b], st.bonds[b], st.e_field[b], PERM8, POPCOUNT4, KEY_CAT_BEST, KEY_LYSE_TARGET, KEY_BOND_TARGET, PAIR_IDX)
                    if an[2] >= 10:
                        alive += 1
                    cl_s = an[9]
                    cl16 = int(np.sum(cl_s >= 16)) if len(cl_s) > 0 else 0
                    f_cat_vec = cat_ch[b]; f_cat_tot = int(np.sum(f_cat_vec))
                    p0 = int(misc[b, FLUX_POLY_D0]); p1 = int(misc[b, FLUX_POLY_D1]); p2 = int(misc[b, FLUX_POLY_D2])
                    rec = {
                        "L": L, "slice": sl, "step": step_now, "world": b,
                        "mon": int(an[0]), "bnd": int(an[2]),
                        "cl4": int(an[10]), "cl8": int(an[11]), "cl12": int(an[12]), "cl16": cl16,
                        "mean_cl": round(float(np.mean(cl_s)) if len(cl_s) > 0 else 0.0, 2),
                        "hydro": round(float(an[3] / max(1, an[1])), 4),
                        "eff_cat": round(_exp_entropy(f_cat_vec), 3),
                        "sec_cat": round(float(np.sum(f_cat_vec[sec_mask]) / max(1, f_cat_tot)), 4),
                        "eff_k": round(_exp_entropy(an[5]), 2),
                        "poly_d": [p0, p1, p2],
                        "f_lyse": int(misc[b, FLUX_LYSE]),
                    }
                    jf.write(json.dumps(rec) + "\n")
                jf.flush()
                if (sl + 1) % 25 == 0:
                    print(f"  [L={L:3d} B={B} slice={sl+1:3d}/100 step={step_now:7d}] elapsed={time.perf_counter()-t0:5.1f}s | alive={alive}/{B}")

        np.savez_compressed(out_dir / f"scaling_L{L}_slices.npz", matter=slices_m, bonds=slices_b)
        print(f"  Finished L={L} in {time.perf_counter()-t0:.1f}s! (mass_err=0, sym_err=0)")

    (out_dir / "scaling_256_bands.json").write_text(json.dumps(band_256_report, indent=2))
    print("  256x256 4-band spatial speciation:", band_256_report)


def run_block2_fossil_positive_control(out_dir: Path) -> None:
    print("\n=== BLOCK 2: Positive Control Fossil Tournament (30k E_early vs 400k E_mature, 32 arenas, 100k steps) ===")
    ef_syn = make_photic_bands_v2(128, 128, light_width_frac=0.35, n_light_bands=2)
    ef_full = np.ones((128, 128), dtype=np.float32)

    # 4 fresh worlds: 2 in W#22 niche (lw=0.35, T=0.0003) + 2 in W#13 niche (lw=1.00, T=0.0003)
    w_specs = [
        ("SYN_0", 0.35, 2, 0.0003, 0.01),
        ("SYN_1", 0.35, 2, 0.0003, 0.01),
        ("FULL_0", 1.00, 1, 0.0003, 0.01),
        ("FULL_1", 1.00, 1, 0.0003, 0.01),
    ]
    rng = np.random.default_rng(20260620)
    m0 = np.zeros((4, 128, 128), dtype=np.uint8)
    u = rng.random((4, 128, 128), dtype=np.float32)
    m0[u < 0.35] = np.uint8(SUB_MIN)
    mm = (u >= 0.35) & (u < 0.55)
    m0[mm] = rng.integers(MON_MIN, MON_MIN + 8, size=int(mm.sum()), dtype=np.uint8)
    ef0 = np.stack([ef_syn, ef_syn, ef_full, ef_full])
    p_grow = [
        PhysicsParamsV2(
            temperature=t, photo_inflow=0.20, p_diss=0.03, p_diff=0.5,
            p_poly_move_scale=8.0, hydro_barrier=0.15, affinity_bias=0.6,
            p_unzip=0.01, p_lig_gen_mult=0.15, prebio_lig_mode=0, p_copy_err=pce,
            light_width_frac=lw, n_light_bands=nb,
        )
        for _, lw, nb, t, pce in w_specs
    ]

    t0 = time.perf_counter()
    sim_g = TCLG2GPUSimulator(LatticeStateV2(m0, np.zeros_like(m0), np.zeros_like(m0), np.zeros_like(m0), ef0, 0), p_grow)
    sim_g.step(30_000, seed=62001, record_flux=True)
    st_early = sim_g.to_host()
    _, misc_e = sim_g.get_fluxes()
    sim_g.reset_fluxes()
    sim_g.step(370_000, seed=62001, record_flux=True)
    st_mature = sim_g.to_host()
    _, misc_m = sim_g.get_fluxes()

    for b in range(4):
        pe = misc_e[b, FLUX_POLY_D0] + misc_e[b, FLUX_POLY_D1] + misc_e[b, FLUX_POLY_D2]
        pm = misc_m[b, FLUX_POLY_D0] + misc_m[b, FLUX_POLY_D1] + misc_m[b, FLUX_POLY_D2]
        print(
            f"  {w_specs[b][0]:6s}: 30k mon={int(np.sum(st_early.matter[b]>=MON_MIN)):4d} (d1={100*misc_e[b,FLUX_POLY_D1]/max(1,pe):4.1f}%) -> "
            f"400k mon={int(np.sum(st_mature.matter[b]>=MON_MIN)):4d} (d1={100*misc_m[b,FLUX_POLY_D1]/max(1,pm):4.1f}%)"
        )

    # Assemble 32 tournament arenas: 4 worlds x 2 swaps x 4 seeds (iso_tag=1 -> E_early, iso_tag=2 -> E_mature)
    B = 32
    m_t = np.empty((B, 128, 128), dtype=np.uint8)
    bo_t = np.empty((B, 128, 128), dtype=np.uint8)
    en_t = np.empty((B, 128, 128), dtype=np.uint8)
    me_t = np.zeros((B, 128, 128), dtype=np.uint8)
    iso_t = np.empty((B, 128, 128), dtype=np.uint8)
    ef_t = np.empty((B, 128, 128), dtype=np.float32)
    p_t = []
    meta_t = []

    idx = 0
    for b_w in range(4):
        for swap in (False, True):
            for rep in range(4):
                mi, boi, eni, isoi = _assemble_strip_arena(
                    st_early.matter[b_w], st_early.bonds[b_w],
                    st_mature.matter[b_w], st_mature.bonds[b_w],
                    swap, rng,
                )
                m_t[idx] = mi; bo_t[idx] = boi; en_t[idx] = eni; iso_t[idx] = isoi
                ef_t[idx] = ef0[b_w]
                p_t.append(p_grow[b_w])
                meta_t.append({"slot": idx, "world": w_specs[b_w][0], "swap": swap, "rep": rep})
                idx += 1

    st_t0 = LatticeStateV2(m_t, bo_t, en_t, me_t, ef_t, step=0, iso_tag=iso_t)
    sim_t = TCLG2GPUSimulator(st_t0, p_t)

    def _snap(sc: LatticeStateV2) -> list[dict]:
        out = []
        for i in range(B):
            i1 = int(np.sum(sc.iso_tag[i] == 1))
            i2 = int(np.sum(sc.iso_tag[i] == 2))
            tot = max(1, i1 + i2)
            out.append({"mon_early": i1, "mon_mature": i2, "frac_early": round(i1 / tot, 4), "frac_mature": round(i2 / tot, 4)})
        return out

    snaps = {"0": _snap(st_t0)}
    prev = 0
    for tgt in (20_000, 50_000, 100_000):
        sim_t.step(tgt - prev, seed=62999, record_flux=False)
        prev = tgt
        snaps[str(tgt)] = _snap(sim_t.to_host())

    fin = snaps["100000"]
    w_mat = sum(1 for x in fin if x["frac_mature"] > 0.60)
    w_ear = sum(1 for x in fin if x["frac_early"] > 0.60)
    ties = B - w_mat - w_ear
    mean_mat = 100.0 * float(np.mean([x["frac_mature"] for x in fin]))
    print(f"  POSITIVE CONTROL (30k vs 400k, 32 arenas): E_mature wins={w_mat}/32, E_early wins={w_ear}/32, Ties={ties}/32 (mean E_mature={mean_mat:.1f}%) in {time.perf_counter()-t0:.1f}s")
    (out_dir / "block2_fossil_posctrl.json").write_text(json.dumps({"meta": meta_t, "snaps": snaps}, indent=2))


def main() -> None:
    out_dir = Path("runs/phase6_final")
    out_dir.mkdir(parents=True, exist_ok=True)
    run_block1_scaling(out_dir)
    run_block2_fossil_positive_control(out_dir)


if __name__ == "__main__":
    main()
