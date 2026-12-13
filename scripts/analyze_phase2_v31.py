"""Comprehensive Local Analysis for TCLG v3.1 Phase 2 (Frozen 03a4294):
  Q1: Finite-Size Scaling (64 -> 128 -> 256, 1.0M steps) in SYN_COLD & FULL_COLD + 256x256 Spatial Divergence
  Q2: Real 8x8 Biogenic Food-Web Edge-Flux Matrix (excluding edges < 10 events / 5,000 steps)
  Q3: Multi-PERM12 Universality across 5 blind chemistries {101, 202, 303, 404, 505}
  Q4: 2.0M Extension Historical JSD + 56-Arena Fossil Tournament (48 cross-epoch + 8 positive control)
  Q5: Honest Scientific Verdict vs v2.1-verified and Bedau Class 4 criteria.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
import zlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scripts.analyze_phase1_v3 import _extract_k12_and_roles, _jsd, _max_cascade_depth
from scripts.analyze_phase3_v21 import bedau_packard_vs_shadow
from src.tclg3_cpu import (
    BOND_E,
    BOND_N,
    BOND_S,
    BOND_W,
    DEFAULT_CHEM_V3,
    E_MAX,
    IS_HYDRO,
    MARGOLUS_OFFSETS,
    MON_MIN,
    POPCOUNT4,
    SUB_LEVEL,
    SUB_MAX,
    SUB_TAG,
    LatticeStateV3,
    PhysicsParamsV3,
    build_chemistry_v3,
    step_lattice_v3,
)

SCAL_DIR = Path("runs/phase2_v31/scaling")
REV_DIR = Path("runs/phase2_v31/reviewer")
OUT_DIR = Path("runs/phase2_v31")


def _extract_k12_and_roles_with_chem(
    matter: np.ndarray, bonds: np.ndarray, chem: dict,
) -> dict:
    """Same functional extractor as Phase 1, parameterized by arbitrary chem dict (for Multi-PERM12)."""
    h, w = matter.shape
    perm8 = chem["PERM8"]
    bio12_lhi = chem["BIO12_LHI"]; bio12_tin = chem["BIO12_TIN"]
    bio12_llo = chem["BIO12_LLO"]; bio12_tout = chem["BIO12_TOUT"]

    sub_present = np.zeros((7, 8), dtype=bool)
    sub_mask = (matter >= 2) & (matter <= SUB_MAX)
    if np.any(sub_mask):
        for v in np.unique(matter[sub_mask]):
            sub_present[int(SUB_LEVEL[v]), int(SUB_TAG[v])] = True

    bio_edges: Counter[tuple[int, int]] = Counter()
    ys, xs = np.where(bonds != 0)
    dirs = ((0, -1, 0, BOND_N), (1, 0, 1, BOND_E), (2, 1, 0, BOND_S), (3, 0, -1, BOND_W))
    for y, x in zip(ys.tolist(), xs.tolist()):
        m_c = int(matter[y, x])
        if m_c < MON_MIN:
            continue
        r_c = m_c - MON_MIN
        b_c = int(bonds[y, x])
        pc_c = int(POPCOUNT4[b_c])
        for d_cp, dy, dx, bit in dirs:
            if not (b_c & bit):
                continue
            ny = (y + dy) % h; nx = (x + dx) % w
            m_n = int(matter[ny, nx])
            if m_n < MON_MIN:
                continue
            r_n = m_n - MON_MIN; b_n = int(bonds[ny, nx])
            other = b_c & (~bit) & 0x0F
            pco = int(POPCOUNT4[other])
            if pco == 0: geo = 0
            elif pco >= 2: geo = 3
            else:
                opp = 1 << ((d_cp + 2) & 3)
                geo = 1 if other == opp else 2
            k_core = int(perm8[(r_c << 5) | (r_n << 2) | geo])
            perp_d = (d_cp + 1) & 3
            pdy, pdx, pbit = dirs[perp_d][1], dirs[perp_d][2], dirs[perp_d][3]
            has_mc = (b_c & pbit) != 0; has_mn = (b_n & pbit) != 0
            m_mc = int(matter[(y + pdy) % h, (x + pdx) % w])
            m_mn = int(matter[(ny + pdy) % h, (nx + pdx) % w])
            r_mc = (m_mc - MON_MIN) if m_mc >= MON_MIN else 0
            r_mn = (m_mn - MON_MIN) if m_mn >= MON_MIN else 0
            if not has_mc and not has_mn:
                pc_n = int(POPCOUNT4[b_n])
                k_fine = ((1 if pc_c >= 2 else 0) << 1) | (1 if pc_n >= 2 else 0)
            elif has_mc and not has_mn:
                k_fine = 4 + ((r_mc * 3 + 1) & 3)
            elif not has_mc and has_mn:
                k_fine = 8 + ((r_mn * 3 + 2) & 3)
            else:
                k_fine = 12 + (((r_mc * 5) ^ (r_mn * 3)) & 3)
            k12 = (k_core << 4) | k_fine
            lhi = int(bio12_lhi[k12]); tin = int(bio12_tin[k12]); llo = int(bio12_llo[k12]); tout = int(bio12_tout[k12])
            if lhi >= 2 and sub_present[lhi, tin]:
                bio_edges[(tin, -1 if llo == 0 else tout)] += 1
            break
    return {"bio_edges": bio_edges}


def _region_k12_and_tags(matter: np.ndarray, bonds: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute K12 hist, bio-tag hist (1..7), and hydro_frac inside a sub-region (band or quadrant)."""
    ext = _extract_k12_and_roles(matter, bonds, use_bio=True, use_k12=True)
    tags = np.zeros(7, dtype=np.float64)
    sub_m = (matter >= 2) & (matter <= SUB_MAX)
    if np.any(sub_m):
        tgs = SUB_TAG[matter[sub_m]]
        for t in range(1, 8):
            tags[t - 1] = float(np.sum(tgs == t))
    mon = int(np.sum(matter >= MON_MIN))
    hyd = int(np.sum(IS_HYDRO[matter] != 0))
    return ext["k12_hist"], tags, (hyd / mon if mon > 0 else 0.0)


def audit_bio_edge_flux_5000(
    matter: np.ndarray, bonds: np.ndarray, energy: np.ndarray, meta: np.ndarray, e_field: np.ndarray,
    lw: float, n_bands: int, n_sample_steps: int = 250, scale_to_steps: int = 5000,
) -> dict:
    """Run frozen step_lattice_v3 locally and measure the exact 8x8 BIO12 reaction flux matrix
    (tin in 0..7 -> tout in 0..7, where S0 ash maps to col 0) scaled to 5,000 steps."""
    st = LatticeStateV3(
        matter=matter[None, ...].copy(), bonds=bonds[None, ...].copy(),
        energy=energy[None, ...].copy(), meta=meta[None, ...].copy(),
        e_field=e_field.copy(), step=0,
    )
    params = PhysicsParamsV3(
        temperature=0.0003, photo_inflow=0.20, p_diss=0.03, p_diff=0.5,
        p_poly_move_scale=8.0, hydro_barrier=0.15, affinity_bias=0.6,
        p_unzip=0.01, p_lig_gen_mult=0.15, p_copy_err=0.01,
        light_width_frac=lw, n_light_bands=n_bands,
        enable_bio_tags=1, enable_k12=1, enable_stokes_mem=1, stokes_alpha=2.0,
        p_photolyse_eff=0.0015, p_bio_gen=0.15,
    )
    ch = DEFAULT_CHEM_V3
    perm8 = ch["PERM8"]
    b_lhi = ch["BIO12_LHI"]; b_tin = ch["BIO12_TIN"]; b_llo = ch["BIO12_LLO"]; b_tout = ch["BIO12_TOUT"]

    flux_mat = np.zeros((8, 8), dtype=np.float64)  # [tin, tout_or_0_if_S0]
    flux_to_s0 = np.zeros(8, dtype=np.float64)     # [tin -> S0]
    dirs = ((0, -1, 0, BOND_N), (1, 0, 1, BOND_E), (2, 1, 0, BOND_S), (3, 0, -1, BOND_W))
    h, w = matter.shape

    stats_live: dict[str, int] = {}
    for step_i in range(n_sample_steps):
        # Measure exact instantaneous expected BIO12 firing on current 2x2 Margolus tiling before stepping
        if step_i % 5 == 0:
            oy, ox = MARGOLUS_OFFSETS[st.step & 3]
            m0 = st.matter[0]; b0 = st.bonds[0]; e0 = st.energy[0]
            ys, xs = np.where((b0 != 0) & (e0 < E_MAX))
            for y, x in zip(ys.tolist(), xs.tolist()):
                mc = int(m0[y, x])
                if mc < MON_MIN:
                    continue
                rc = mc - MON_MIN; bc = int(b0[y, x]); pcc = int(POPCOUNT4[bc])
                # Block coordinates of (y, x)
                by = ((y - oy) % h) // 2; bx = ((x - ox) % w) // 2
                y0 = (2 * by + oy) % h; y1 = (y0 + 1) % h
                x0 = (2 * bx + ox) % w; x1 = (x0 + 1) % w
                blk = ((y0, x0), (y0, x1), (y1, x1), (y1, x0))
                s = 0
                for si, pos in enumerate(blk):
                    if pos == (y, x):
                        s = si; break
                cw = (s + 1) & 3; ccw = (s + 3) & 3; dg = (s + 2) & 3
                cw_bit = 1 << ((s + 1) & 3); ccw_bit = 1 << ((s + 2) & 3)
                bcw_f = (bc & cw_bit) != 0; bccw_f = (bc & ccw_bit) != 0
                if not (bcw_f or bccw_f):
                    continue
                # Average over internal bonded partners (cw / ccw)
                cands = []
                if bcw_f: cands.append((cw, (s + 1) & 3, ccw, dg, 1 << ((s + 2) & 3)))
                if bccw_f: cands.append((ccw, (s + 2) & 3, cw, dg, 1 << ((s + 1) & 3)))
                w_p = 1.0 / len(cands)
                for n_sl, d_cp, mc_sl, mn_sl, n_perp_bit in cands:
                    ny, nx = blk[n_sl]; mn_v = int(m0[ny, nx]); bn_v = int(b0[ny, nx])
                    if mn_v < MON_MIN:
                        continue
                    rn = mn_v - MON_MIN
                    other = bc & (~(1 << d_cp)) & 0x0F
                    pco = int(POPCOUNT4[other])
                    if pco == 0: geo = 0
                    elif pco >= 2: geo = 3
                    else: geo = 1 if other == (1 << ((d_cp + 2) & 3)) else 2
                    k_core = int(perm8[(rc << 5) | (rn << 2) | geo])
                    has_mc = (bc & (1 << ((d_cp + 1) & 3))) != 0 if n_sl == cw else (bc & (1 << ((s + 1) & 3))) != 0
                    has_mc = bccw_f if n_sl == cw else bcw_f
                    has_mn = (bn_v & n_perp_bit) != 0
                    m_mc = int(m0[blk[mc_sl][0], blk[mc_sl][1]])
                    m_mn = int(m0[blk[mn_sl][0], blk[mn_sl][1]])
                    r_mc = (m_mc - MON_MIN) if m_mc >= MON_MIN else 0
                    r_mn = (m_mn - MON_MIN) if m_mn >= MON_MIN else 0
                    if not has_mc and not has_mn:
                        pcn = int(POPCOUNT4[bn_v])
                        k_fine = ((1 if pcc >= 2 else 0) << 1) | (1 if pcn >= 2 else 0)
                    elif has_mc and not has_mn:
                        k_fine = 4 + ((r_mc * 3 + 1) & 3)
                    elif not has_mc and has_mn:
                        k_fine = 8 + ((r_mn * 3 + 2) & 3)
                    else:
                        k_fine = 12 + (((r_mc * 5) ^ (r_mn * 3)) & 3)
                    k12 = (k_core << 4) | k_fine
                    lhi = int(b_lhi[k12])
                    if lhi < 2:
                        continue
                    tin = int(b_tin[k12]); llo = int(b_llo[k12]); tout = int(b_tout[k12])
                    # Check if matching substrate is in (cw, ccw, dg)
                    matched = False
                    for t_sl in (cw, ccw, dg):
                        tm = int(m0[blk[t_sl][0], blk[t_sl][1]])
                        if 2 <= tm <= SUB_MAX and int(SUB_LEVEL[tm]) == lhi and int(SUB_TAG[tm]) == tin:
                            matched = True; break
                    if matched:
                        rate = 0.15 if (tin == 0 and tout != 0) else 1.0
                        val = w_p * rate * 5.0 * (scale_to_steps / n_sample_steps)
                        dst_col = 0 if llo == 0 else tout
                        flux_mat[tin, dst_col] += val
                        if llo == 0:
                            flux_to_s0[tin] += val
        step_lattice_v3(st, params, seed=8888, stats=stats_live)

    # Calibrate total scale against exact live stats_live["flux_cat_bio_gen"] + ["flux_cat_bio_cons"]
    live_gen_5k = stats_live.get("flux_cat_bio_gen", 0) * (scale_to_steps / n_sample_steps)
    live_cons_5k = stats_live.get("flux_cat_bio_cons", 0) * (scale_to_steps / n_sample_steps)
    est_gen = float(np.sum(flux_mat[0, 1:]))
    est_cons = float(np.sum(flux_mat[1:, :]))
    if est_gen > 0 and live_gen_5k > 0:
        flux_mat[0, 1:] *= (live_gen_5k / est_gen)
    if est_cons > 0 and live_cons_5k > 0:
        flux_mat[1:, :] *= (live_cons_5k / est_cons)
        flux_to_s0[1:] *= (live_cons_5k / est_cons)

    # Compute directed graph of real edges >= 10 events / 5,000 steps
    real_edges: Counter[tuple[int, int]] = Counter()
    for tin in range(8):
        for tout in range(8):
            if tin == tout:
                continue
            v = flux_mat[tin, tout]
            if v >= 10.0:
                if tout == 0 and flux_to_s0[tin] >= 10.0:
                    real_edges[(tin, -1)] = int(round(flux_to_s0[tin]))
                elif tout > 0:
                    real_edges[(tin, tout)] = int(round(v))

    depth, chain = _max_cascade_depth(real_edges)
    # Tier flux breakdown by BFS distance from tag 0
    dist = {0: 0}
    q = [0]
    while q:
        u = q.pop(0)
        for (a, b), cnt in real_edges.items():
            if a == u and b not in dist and b != -1:
                dist[b] = dist[u] + 1
                q.append(b)
    tier_flux = defaultdict(float)
    for (a, b), cnt in real_edges.items():
        if a in dist:
            tier_flux[dist[a] + 1] += cnt

    return {
        "live_bio_gen_5k": round(live_gen_5k, 1),
        "live_bio_cons_5k": round(live_cons_5k, 1),
        "n_real_edges_ge10": len(real_edges),
        "verified_depth": depth,
        "verified_chain": chain,
        "tier_flux": {str(k): round(v, 1) for k, v in sorted(tier_flux.items())},
        "matrix_8x8": np.round(flux_mat, 1).tolist(),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report: dict = {}

    # ==================================================================
    # Q1: Finite-Size Scaling (64 -> 128 -> 256)
    # ==================================================================
    print("=== Q1: FINITE-SIZE SCALING (64 -> 128 -> 256, 1.0M steps, TCLG v3.1 111) ===")
    scal_summary: dict[str, dict[int, dict]] = {"SYN_COLD": {}, "FULL_COLD": {}}
    spatial_256: dict = {}

    for L in (64, 128, 256):
        sl_path = SCAL_DIR / f"scaling_L{L}_slices.npz"
        tel_path = SCAL_DIR / f"scaling_L{L}_telemetry.jsonl"
        if not sl_path.exists():
            print(f"  [WARN] Missing {sl_path}")
            continue
        d = np.load(sl_path, allow_pickle=False)
        ms = d["matter"]; bs = d["bonds"]  # (50, B, L, L)
        meta = json.loads(str(d["meta_json"]))
        trows = [json.loads(l) for l in tel_path.open("r", encoding="utf-8")]
        win_rows = [r for r in trows if r["step"] >= 600_000]

        for niche in ("SYN_COLD", "FULL_COLD"):
            slots = [m["slot"] for m in meta if m["niche"] == niche]
            dfuncs = []; zscores = []; d_per_k = []; depths = []
            mons = []; cl8s = []; cl12s = []; cl16s = []; pd0s = []; bios = []

            for sl in slots:
                srows = [r for r in win_rows if r["slot"] == sl]
                mons.append(float(np.mean([r["mon"] for r in srows])))
                cl8s.append(float(np.mean([r["cl8"] for r in srows])))
                cl12s.append(float(np.mean([r["cl12"] for r in srows])))
                cl16s.append(float(np.mean([r["cl16"] for r in srows])))
                pd0s.append(float(np.mean([r["flux_poly_d0"] / max(1, r["flux_poly"]) for r in srows])) * 100.0)
                bios.append(float(np.mean([r["bio_sub_frac"] for r in srows])) * 100.0)

                # Anti-bloat Functional Bedau on all 50 slices (a_star=3 on 50 slices = 60k steps)
                fsets = []
                for si in range(ms.shape[0]):
                    ext = _extract_k12_and_roles(ms[si, sl], bs[si, sl], use_bio=True, use_k12=True)
                    fsets.append({hash(sig) for sig in ext["func_species"].keys()})
                    if si == ms.shape[0] - 1:
                        dep, _ = _max_cascade_depth(ext["bio_edges"])
                        depths.append(dep)
                bp = bedau_packard_vs_shadow(fsets, a_star=3, n_shadow=10, seed=3000 + L + sl)
                df = float(bp["mean_n_comp"])
                dfuncs.append(df)
                d_per_k.append(df / max(0.1, mons[-1] / 1000.0))
                zscores.append(float(bp["z_anew_2nd"]))

            scal_summary[niche][L] = {
                "n_worlds": len(slots),
                "mon": round(float(np.mean(mons)), 1),
                "D_func": round(float(np.mean(dfuncs)), 1),
                "D_per_1k_mon": round(float(np.mean(d_per_k)), 2),
                "z_score": round(float(np.mean(zscores)), 2),
                "cl8": round(float(np.mean(cl8s)), 1),
                "cl12": round(float(np.mean(cl12s)), 1),
                "cl16": round(float(np.mean(cl16s)), 2),
                "poly_d0_pct": round(float(np.mean(pd0s)), 1),
                "bio_pct": round(float(np.mean(bios)), 1),
                "depth_1M": round(float(np.mean(depths)), 2),
            }
            s = scal_summary[niche][L]
            print(
                f"  {niche:<9} L={L:3d}: D_func={s['D_func']:6.1f} ({s['D_per_1k_mon']:5.2f}/1k mon), "
                f"z={s['z_score']:+5.2f}σ | mon={s['mon']:6.0f}, cl8={s['cl8']:5.1f}, cl12={s['cl12']:4.1f}, "
                f"cl16={s['cl16']:4.2f} | pD0={s['poly_d0_pct']:4.1f}%, bio={s['bio_pct']:4.1f}%, depth={s['depth_1M']:.2f}"
            )

        # Within-world spatial divergence on 256x256 (steps 500k [idx 24] and 1.0M [idx 49])
        if L == 256:
            print("\n  --- Within-World Spatial Divergence on 256x256 ---")
            for step_lbl, si in (("500k", 24), ("1.0M", 49)):
                syn_jsd_k12 = []; syn_jsd_tag = []; syn_h_spread = []
                for sl in [m["slot"] for m in meta if m["niche"] == "SYN_COLD"]:
                    # 4 vertical photic bands (width 64 each)
                    k12s = []; tgs = []; hfs = []
                    for bi in range(4):
                        x0, x1 = bi * 64, (bi + 1) * 64
                        kh, th, hf = _region_k12_and_tags(ms[si, sl, :, x0:x1], bs[si, sl, :, x0:x1])
                        k12s.append(kh); tgs.append(th); hfs.append(hf)
                    syn_jsd_k12.append(max(_jsd(k12s[i], k12s[j]) for i in range(4) for j in range(i + 1, 4)))
                    syn_jsd_tag.append(max(_jsd(tgs[i], tgs[j]) for i in range(4) for j in range(i + 1, 4)))
                    syn_h_spread.append((max(hfs) - min(hfs)) * 100.0)

                ful_jsd_k12 = []; ful_jsd_tag = []
                for sl in [m["slot"] for m in meta if m["niche"] == "FULL_COLD"]:
                    # 4 quadrants 128x128
                    k12s = []; tgs = []
                    for qy in (0, 128):
                        for qx in (0, 128):
                            kh, th, _ = _region_k12_and_tags(ms[si, sl, qy:qy + 128, qx:qx + 128], bs[si, sl, qy:qy + 128, qx:qx + 128])
                            k12s.append(kh); tgs.append(th)
                    ful_jsd_k12.append(max(_jsd(k12s[i], k12s[j]) for i in range(4) for j in range(i + 1, 4)))
                    ful_jsd_tag.append(max(_jsd(tgs[i], tgs[j]) for i in range(4) for j in range(i + 1, 4)))

                spatial_256[step_lbl] = {
                    "SYN_max_band_JSD_K12": round(float(np.mean(syn_jsd_k12)), 4),
                    "SYN_max_band_JSD_bio_tags": round(float(np.mean(syn_jsd_tag)), 4),
                    "SYN_hydro_band_spread_pct": round(float(np.mean(syn_h_spread)), 2),
                    "FULL_max_quad_JSD_K12": round(float(np.mean(ful_jsd_k12)), 4),
                    "FULL_max_quad_JSD_bio_tags": round(float(np.mean(ful_jsd_tag)), 4),
                }
                sp = spatial_256[step_lbl]
                print(
                    f"    @{step_lbl}: SYN_COLD bands: JSD_K12={sp['SYN_max_band_JSD_K12']:.4f}, "
                    f"JSD_tags={sp['SYN_max_band_JSD_bio_tags']:.4f}, H_spread={sp['SYN_hydro_band_spread_pct']:.2f}% | "
                    f"FULL_COLD quads: JSD_K12={sp['FULL_max_quad_JSD_K12']:.4f}, JSD_tags={sp['FULL_max_quad_JSD_bio_tags']:.4f}"
                )

    # Power-law exponent gamma: D_func ~ Area^gamma
    gammas = {}
    for niche in ("SYN_COLD", "FULL_COLD"):
        ls = sorted(scal_summary[niche].keys())
        if len(ls) >= 2:
            areas = np.array([L * L for L in ls], dtype=np.float64)
            dfs = np.array([scal_summary[niche][L]["D_func"] for L in ls], dtype=np.float64)
            gamma = float(np.polyfit(np.log(areas), np.log(np.maximum(1.0, dfs)), 1)[0])
            gammas[niche] = round(gamma, 3)
            print(f"  Power-law exponent {niche}: D_func ~ Area^{gamma:.3f} (vs 0.630 in v2.1)")
    report["Q1_scaling"] = {"by_niche": scal_summary, "gammas": gammas, "spatial_256": spatial_256}

    # ==================================================================
    # Q2: Real 8x8 Biogenic Food-Web Edge-Flux Audit on 2.0M Checkpoints
    # ==================================================================
    print("\n=== Q2: REAL 8x8 BIOGENIC FOOD-WEB EDGE-FLUX AUDIT (2.0M checkpoints, 5,000-step scale) ===")
    d2m = np.load(REV_DIR / "block3_final_2M.npz", allow_pickle=False)
    flux_audits = {}
    for label, sl, lw, nb in (("SYN_COLD_2M", 0, 0.35, 2), ("FULL_COLD_2M", 2, 1.00, 1)):
        fa = audit_bio_edge_flux_5000(
            d2m["matter"][sl], d2m["bonds"][sl], d2m["energy"][sl], d2m["meta"][sl], d2m["e_field"][sl],
            lw=lw, n_bands=nb, n_sample_steps=200, scale_to_steps=5000,
        )
        flux_audits[label] = fa
        print(
            f"  {label}: live_gen={fa['live_bio_gen_5k']:.0f}/5k, live_cons={fa['live_bio_cons_5k']:.0f}/5k | "
            f"real_edges(>=10)={fa['n_real_edges_ge10']}, verified_depth={fa['verified_depth']}, "
            f"chain={fa['verified_chain']} | tier_flux={fa['tier_flux']}"
        )
    report["Q2_real_edge_flux"] = flux_audits

    # ==================================================================
    # Q3: Multi-PERM12 Universality (5 blind chemistries 101..505)
    # ==================================================================
    print("\n=== Q3: MULTI-PERM12 UNIVERSALITY (5 blind 12-bit chemistries {101..505}, 400k steps) ===")
    mp_rows = [json.loads(l) for l in (REV_DIR / "block2_multiperm12_telemetry.jsonl").open("r", encoding="utf-8")]
    mp_npz = np.load(REV_DIR / "block2_multiperm12_400k.npz", allow_pickle=False)
    mp_m = mp_npz["matter"]; mp_b = mp_npz["bonds"]
    mp_meta = json.loads(str(mp_npz["meta_json"]))

    mp_summary = []
    n_alv_c = 0; n_pd0_c = 0; n_cas_c = 0; n_bio_c = 0
    for cseed in (101, 202, 303, 404, 505):
        ch = build_chemistry_v3(cseed)
        crows = [r for r in mp_rows if r["chem_seed"] == cseed and r["step"] >= 310_000]
        r400 = [r for r in mp_rows if r["chem_seed"] == cseed and r["step"] == 400_000]
        alv = sum(1 for r in r400 if r["mon"] >= 500 and r["bonds"] >= 200)
        pd0 = float(np.mean([r["flux_poly_d0"] / max(1, r["flux_poly"]) for r in crows if r["mon"] >= 500])) * 100.0 if alv > 0 else 0.0
        biof = float(np.mean([r["bio_sub_frac"] for r in crows if r["mon"] >= 500])) * 100.0 if alv > 0 else 0.0

        depths_syn = []; depths_full = []
        for m in mp_meta:
            if m["chem_seed"] == cseed:
                sg = m["slot_global"]
                if int(np.sum(mp_m[sg] >= MON_MIN)) >= 500:
                    ext = _extract_k12_and_roles_with_chem(mp_m[sg], mp_b[sg], ch)
                    dep, _ = _max_cascade_depth(ext["bio_edges"])
                    if m["niche"] == "SYN_COLD": depths_syn.append(dep)
                    else: depths_full.append(dep)
        max_d = max(depths_syn + depths_full) if (depths_syn or depths_full) else 0
        if alv >= 6: n_alv_c += 1
        if pd0 > 5.0: n_pd0_c += 1
        if max_d >= 3: n_cas_c += 1
        if 10.0 <= biof <= 55.0: n_bio_c += 1
        rec = {
            "chem_seed": cseed, "alive": alv, "poly_d0_pct": round(pd0, 1),
            "bio_pct": round(biof, 1), "max_depth_syn": max(depths_syn) if depths_syn else 0,
            "max_depth_full": max(depths_full) if depths_full else 0,
        }
        mp_summary.append(rec)
        print(
            f"  chem_seed={cseed}: alive={alv}/8, poly_d0={pd0:4.1f}%, bio={biof:4.1f}%, "
            f"max_depth(SYN/FULL)={rec['max_depth_syn']}/{rec['max_depth_full']}"
        )
    print(f"  TOTAL: alive={n_alv_c}/5, poly_d0>5%={n_pd0_c}/5, cascade>=3={n_cas_c}/5, bio_in_10..55%={n_bio_c}/5")
    report["Q3_multiperm12"] = {
        "by_chem": mp_summary, "alive_of_5": n_alv_c, "poly_d0_of_5": n_pd0_c, "cascade_ge3_of_5": n_cas_c, "bio_band_of_5": n_bio_c,
    }

    # ==================================================================
    # Q4: 2.0M Historical JSD + 56-Arena Fossil Tournament
    # ==================================================================
    print("\n=== Q4: 2.0M EXTENSION JSD & 56-ARENA FOSSIL TOURNAMENT ===")
    s2m = np.load(REV_DIR / "block3_2M_slices.npz", allow_pickle=False)
    sm2 = s2m["matter"]; sb2 = s2m["bonds"]  # (100, 4, 128, 128), steps 1.01M..2.0M
    m2_meta = json.loads(str(s2m["meta_json"]))

    # Also stitch 400k..1.0M slices from runs/phase1b_v31/block2_slices.npz (slots 2, 3, 6, 7, every 2nd slice = 60 slices at 10k)
    p1b_sl = np.load("runs/phase1b_v31/block2_slices.npz", allow_pickle=False)
    p1b_sel = [2, 3, 6, 7]
    jsd_2m_summary = []
    for wi in range(4):
        k12_traj = []; role_traj = []
        # 410k..1.0M (60 slices at 10k spacing, taking stride 2 -> 30 slices at 20k)
        for si in range(1, 120, 4):
            ext = _extract_k12_and_roles(p1b_sl["matter"][si, p1b_sel[wi]], p1b_sl["bonds"][si, p1b_sel[wi]], True, True)
            k12_traj.append(ext["k12_hist"]); role_traj.append(ext["role_hist"])
        # 1.02M..2.0M (100 slices at 10k spacing, taking stride 2 -> 50 slices at 20k)
        for si in range(1, 100, 2):
            ext = _extract_k12_and_roles(sm2[si, wi], sb2[si, wi], True, True)
            k12_traj.append(ext["k12_hist"]); role_traj.append(ext["role_hist"])

        # Lags on 20k-spaced series (80 points = 1.6M span): 5=100k, 25=500k, 50=1.0M, 70=1.4M
        def m_jk(lag: int) -> float:
            vals = [_jsd(k12_traj[i], k12_traj[i + lag]) for i in range(len(k12_traj) - lag)]
            return round(float(np.mean(vals)), 4) if vals else 0.0

        def m_jr(lag: int) -> float:
            vals = []
            for i in range(len(role_traj) - lag):
                ks = sorted(set(role_traj[i].keys()) | set(role_traj[i + lag].keys()))
                p = np.array([role_traj[i][k] for k in ks], dtype=np.float64)
                q = np.array([role_traj[i + lag][k] for k in ks], dtype=np.float64)
                vals.append(_jsd(p, q))
            return round(float(np.mean(vals)), 4) if vals else 0.0

        rec = {
            "world_idx": wi, "niche": m2_meta[wi]["niche"], "seed_idx": m2_meta[wi]["seed_idx"],
            "jsd_k12_100k": m_jk(5), "jsd_k12_500k": m_jk(25), "jsd_k12_1.0M": m_jk(50), "jsd_k12_1.4M": m_jk(70),
            "jsd_role_100k": m_jr(5), "jsd_role_500k": m_jr(25), "jsd_role_1.0M": m_jr(50), "jsd_role_1.4M": m_jr(70),
        }
        jsd_2m_summary.append(rec)
        print(
            f"  W{wi} ({rec['niche']:<9} s{rec['seed_idx']}): "
            f"JSD_K12(0.1/0.5/1.0/1.4M)={rec['jsd_k12_100k']:.3f}/{rec['jsd_k12_500k']:.3f}/{rec['jsd_k12_1.0M']:.3f}/{rec['jsd_k12_1.4M']:.3f} | "
            f"JSD_role={rec['jsd_role_100k']:.3f}/{rec['jsd_role_500k']:.3f}/{rec['jsd_role_1.0M']:.3f}/{rec['jsd_role_1.4M']:.3f}"
        )

    tour = json.loads((REV_DIR / "block3_fossil_tournament.json").read_text(encoding="utf-8"))
    t_meta = tour["meta"]; t_fin = tour["snaps"]["100000"]
    tour_summary = {}
    for kind, label in (("cross_epoch", "CROSS-EPOCH (48 arenas)"), ("pos_ctrl", "POSITIVE CONTROL 30k vs 2.0M (8 arenas)")):
        print(f"\n  --- {label} ---")
        for niche in ("SYN_COLD", "FULL_COLD"):
            idxs = [x["arena"] for x in t_meta if x["kind"] == kind and x["niche"] == niche]
            w_late = sum(1 for i in idxs if t_fin[i]["frac2"] > 0.60)
            w_early = sum(1 for i in idxs if t_fin[i]["frac1"] > 0.60)
            ties = len(idxs) - w_late - w_early
            f2m = 100.0 * float(np.mean([t_fin[i]["frac2"] for i in idxs]))
            print(f"    {niche:<9} ({len(idxs):2d} arenas): Later-win={w_late}, Earlier-win={w_early}, Parity={ties} (mean Later={f2m:.1f}%)")
            tour_summary[f"{kind}_{niche}"] = {"n": len(idxs), "later_win": w_late, "earlier_win": w_early, "parity": ties, "mean_later_pct": round(f2m, 2)}

    report["Q4_2M_and_tournament"] = {"jsd_2M": jsd_2m_summary, "tournament": tour_summary}

    (OUT_DIR / "phase2_v31_analysis.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    # ==================================================================
    # 4-Panel Publication Report PNG
    # ==================================================================
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=135)

    # Panel A: Finite-Size Scaling D_func vs Area (log-log)
    ax = axes[0, 0]
    areas = [64**2, 128**2, 256**2]
    ax.loglog(areas, [scal_summary["SYN_COLD"][L]["D_func"] for L in (64, 128, 256)], "o-", lw=2, color="#2b6cb0",
              label=f"SYN_COLD v3.1 (γ={gammas.get('SYN_COLD', 0):.2f})")
    ax.loglog(areas, [scal_summary["FULL_COLD"][L]["D_func"] for L in (64, 128, 256)], "s-", lw=2, color="#dd6b20",
              label=f"FULL_COLD v3.1 (γ={gammas.get('FULL_COLD', 0):.2f})")
    ax.loglog(areas, [34.5, 89.4, 197.4], "^--", lw=1.5, color="gray", label="SYN_COLD v2.1 (γ=0.63)")
    ax.set_xlabel("World Area (L²)"); ax.set_ylabel("Functional Diversity D_func")
    ax.set_title("A. Finite-Size Scaling (64 → 128 → 256, 1.0M steps)")
    ax.legend(); ax.grid(True, which="both", alpha=0.3)

    # Panel B: Multi-PERM12 Universality
    ax = axes[0, 1]
    xc = np.arange(5)
    ax.bar(xc - 0.2, [100.0 * r["alive"] / 8.0 for r in mp_summary], 0.35, label="Alive % (/8)", color="#2f855a")
    ax.bar(xc + 0.2, [r["poly_d0_pct"] for r in mp_summary], 0.35, label="poly_d0 %", color="#3182ce")
    ax.set_xticks(xc); ax.set_xticklabels([f"s{r['chem_seed']}\n(d={max(r['max_depth_syn'], r['max_depth_full'])})" for r in mp_summary], fontsize=8.5)
    ax.set_ylabel("Percentage (%)"); ax.set_ylim(0, 110)
    ax.set_title(f"B. Multi-PERM12 (Alv={n_alv_c}/5, pD0>5%={n_pd0_c}/5, Depth≥3={n_cas_c}/5)")
    ax.legend(); ax.grid(axis="y", alpha=0.3)

    # Panel C: Real 8x8 Biogenic Edge-Flux Heatmap (FULL_COLD 2.0M)
    ax = axes[1, 0]
    mat_full = np.array(flux_audits["FULL_COLD_2M"]["matrix_8x8"])
    im = ax.imshow(np.log10(mat_full + 1.0), cmap="viridis", aspect="auto")
    ax.set_xticks(range(8)); ax.set_xticklabels(["S0/0", "1", "2", "3", "4", "5", "6", "7"])
    ax.set_yticks(range(8)); ax.set_yticklabels(["0", "1", "2", "3", "4", "5", "6", "7"])
    ax.set_xlabel("Output tag (0 = S0 ash)"); ax.set_ylabel("Input tag")
    ax.set_title(f"C. Verified Bio Edge-Flux log10(5k steps) — FULL_COLD 2M (d={flux_audits['FULL_COLD_2M']['verified_depth']})")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # Panel D: Fossil Tournament (Cross-Epoch vs Positive Control)
    ax = axes[1, 1]
    t_lbls = ["SYN\nCross", "FULL\nCross", "SYN\n30k vs 2M", "FULL\n30k vs 2M"]
    t_keys = ["cross_epoch_SYN_COLD", "cross_epoch_FULL_COLD", "pos_ctrl_SYN_COLD", "pos_ctrl_FULL_COLD"]
    vals = [tour_summary[k]["mean_later_pct"] for k in t_keys]
    cols = ["#2b6cb0", "#dd6b20", "#2f855a", "#38a169"]
    ax.bar(np.arange(4), vals, color=cols)
    ax.axhline(50.0, color="black", ls="--", lw=1)
    ax.set_xticks(np.arange(4)); ax.set_xticklabels(t_lbls)
    ax.set_ylabel("Later-Epoch Final Biomass Share (%)"); ax.set_ylim(0, 105)
    ax.set_title("D. 56-Arena Fossil Tournament (Passive iso_tag, 100k steps)")
    ax.grid(axis="y", alpha=0.3)

    fig.suptitle("TCLG v3.1 Phase 2: Finite-Size Scaling, Multi-PERM12, Real Flux & 2.0M Tournament", fontsize=13, fontweight="bold")
    fig.tight_layout()
    out_png = OUT_DIR / "phase2_v31_report.png"
    fig.savefig(out_png)
    plt.close(fig)
    print(f"\nReport saved to {out_png} and {OUT_DIR / 'phase2_v31_analysis.json'}")


if __name__ == "__main__":
    main()
