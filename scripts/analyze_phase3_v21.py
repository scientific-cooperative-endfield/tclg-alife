"""Blind Local Analysis for Phase 3 (TCLG v2.1 — 1.5M steps + Tests A/B/C).

Computes:
  1. 1.5M-step deep evolution summary (poly_d0 breakthrough, biotic waste vs thermal decay, JSD_light_dark).
  2. Bedau-Packard Evolutionary Activity vs 10x Neutral Shadow (200 slices):
     - D4-canonical covalent motifs (size 3..16)
     - 256 fold keys K
     - First-half (0..750k) vs second-half (750k..1.5M) novelty trend (Class 2 vs Class 3/4).
  3. Red Queen vs Random Drift:
     - Historical distance curve JSD(t, t + dt) for dt = 1..150 slices
     - Predator-prey lag cross-correlation (x_r vs LOCK_LYSE[r], pair vs LOCK_BOND[pair], lag in -10..+10).
  4. Tests A (Transplantation), B (Evolved Heritability JSD_between vs JSD_within), C (Dark Syntrophy).
  5. Generates runs/phase3_v21/phase3_v21_report.png.
"""

from __future__ import annotations

from collections import Counter, deque
import json
import math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.tclg2_cpu import CAT_CHANNELS, MON_MIN, PERM8, POPCOUNT4


# D4 symmetry transforms on (dy, dx) and 4-bit bond mask (N=1, E=2, S=4, W=8)
# Bit order: 0=N(-1,0), 1=E(0,1), 2=S(1,0), 3=W(0,-1)
_D4_MATS = [
    (1, 0, 0, 1),    # id
    (0, 1, -1, 0),   # rot90 CW: (y,x)->(x,-y)? Let's use exact mapping via dir vectors!
]

_DIR_VECS = [(-1, 0), (0, 1), (1, 0), (0, -1)]


def _build_d4_transforms() -> list[tuple[tuple[int, int, int, int], np.ndarray]]:
    """Build 8 D4 (a,b,c,d) coordinate matrices and exact 16-entry bond-mask remapping tables."""
    mats = [
        (1, 0, 0, 1), (0, -1, 1, 0), (-1, 0, 0, -1), (0, 1, -1, 0),
        (1, 0, 0, -1), (-1, 0, 0, 1), (0, 1, 1, 0), (0, -1, -1, 0),
    ]
    out = []
    for a, b, c, d in mats:
        dir_map = []
        for dy, dx in _DIR_VECS:
            ny, nx = a * dy + b * dx, c * dy + d * dx
            dir_map.append(_DIR_VECS.index((ny, nx)))
        mask_lut = np.zeros(16, dtype=np.uint8)
        for m in range(16):
            nm = 0
            for bit_i in range(4):
                if m & (1 << bit_i):
                    nm |= 1 << dir_map[bit_i]
            mask_lut[m] = nm
        out.append(((a, b, c, d), mask_lut))
    return out


_D4 = _build_d4_transforms()


def canonical_motif_hash(cells: list[tuple[int, int, int, int]]) -> int:
    """D4-invariant canonical hash for a covalent cluster of (ry, rx, matter, bonds)."""
    best = None
    for (a, b, c, d), lut in _D4:
        pts = [(a * ry + b * rx, c * ry + d * rx, mv, int(lut[bv])) for ry, rx, mv, bv in cells]
        min_y = min(p[0] for p in pts)
        min_x = min(p[1] for p in pts)
        norm = tuple(sorted((p[0] - min_y, p[1] - min_x, p[2], p[3]) for p in pts))
        if best is None or norm < best:
            best = norm
    return hash(best)


def extract_canonical_motifs(matter: np.ndarray, bonds: np.ndarray, min_sz: int = 3, max_sz: int = 16) -> Counter:
    H, W = matter.shape
    vis = np.zeros((H, W), dtype=bool)
    dy_a, dx_a = (-1, 0, 1, 0), (0, 1, 0, -1)
    counts: Counter = Counter()
    # Fast scan over bonded coordinates only
    ys, xs = np.nonzero(bonds)
    for idx in range(len(ys)):
        y = int(ys[idx]); x = int(xs[idx])
        if vis[y, x]:
            continue
        q = deque([(y, x, 0, 0)])
        vis[y, x] = True
        cells = []
        while q:
            cy, cx, ry, rx = q.popleft()
            cb = int(bonds[cy, cx])
            cells.append((ry, rx, int(matter[cy, cx]), cb))
            for d in range(4):
                if cb & (1 << d):
                    ny, nx = (cy + dy_a[d]) % H, (cx + dx_a[d]) % W
                    if not vis[ny, nx]:
                        vis[ny, nx] = True
                        q.append((ny, nx, ry + dy_a[d], rx + dx_a[d]))
        sz = len(cells)
        if min_sz <= sz <= max_sz:
            counts[canonical_motif_hash(cells)] += 1
    return counts


def extract_fold_key_hist(matter: np.ndarray, bonds: np.ndarray) -> np.ndarray:
    key_hist = np.zeros(256, dtype=np.int64)
    shifts = [(-1, 0), (0, 1), (1, 0), (0, -1)]
    is_mon = matter >= MON_MIN
    rc_all = np.where(is_mon, matter - np.uint8(MON_MIN), np.uint8(0))
    for d_cp, (dy, dx) in enumerate(shifts):
        bit = np.uint8(1 << d_cp)
        has_b = is_mon & ((bonds & bit) != 0)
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
        key_hist += np.bincount(ks, minlength=256)
    return key_hist


def bedau_packard_vs_shadow(
    slice_sets: list[set],
    a_star: int = 5,
    n_shadow: int = 10,
    seed: int = 2026,
) -> dict:
    """Compute Bedau-Packard A_cum, A_mean, A_new (real vs 10x fair Neutral Shadow)."""
    T = len(slice_sets)
    # Real activity
    act: dict = {}
    a_cum = np.zeros(T, dtype=np.float64)
    a_mean = np.zeros(T, dtype=np.float64)
    a_new = np.zeros(T, dtype=np.float64)
    n_comp = np.zeros(T, dtype=np.int32)
    n_births = np.zeros(T, dtype=np.int32)
    n_deaths = np.zeros(T, dtype=np.int32)

    prev_s: set = set()
    for t in range(T):
        cur = slice_sets[t]
        n_comp[t] = len(cur)
        deaths = prev_s - cur
        births = cur - prev_s
        n_deaths[t] = len(deaths)
        n_births[t] = len(births)
        for k in deaths:
            act.pop(k, None)
        crossed = 0
        for k in cur:
            v = act.get(k, 0) + 1
            act[k] = v
            if v == a_star:
                crossed += 1
        a_new[t] = crossed
        if cur:
            vals = list(act.values())
            a_cum[t] = float(sum(vals))
            a_mean[t] = a_cum[t] / len(vals)
        prev_s = cur

    # Fair Neutral Shadow (exact same N(t), n_births(t), n_deaths(t), uniform random extinction)
    rng = np.random.default_rng(seed)
    sh_cum = np.zeros((n_shadow, T), dtype=np.float64)
    sh_mean = np.zeros((n_shadow, T), dtype=np.float64)
    sh_new = np.zeros((n_shadow, T), dtype=np.float64)

    for r in range(n_shadow):
        sh_act: list[int] = []
        for t in range(T):
            d = int(n_deaths[t])
            if d > 0 and len(sh_act) > 0:
                if d >= len(sh_act):
                    sh_act = []
                else:
                    kill_idx = set(rng.choice(len(sh_act), size=d, replace=False).tolist())
                    sh_act = [v for i, v in enumerate(sh_act) if i not in kill_idx]
            # Match exact N(t)
            need = max(0, int(n_comp[t]) - len(sh_act))
            sh_act.extend([0] * need)
            crossed = 0
            for i in range(len(sh_act)):
                sh_act[i] += 1
                if sh_act[i] == a_star:
                    crossed += 1
            sh_new[r, t] = crossed
            if sh_act:
                s = float(sum(sh_act))
                sh_cum[r, t] = s
                sh_mean[r, t] = s / len(sh_act)

    half = T // 2
    d_anew_1 = float(np.sum(a_new[:half]) - np.mean(np.sum(sh_new[:, :half], axis=1)))
    d_anew_2 = float(np.sum(a_new[half:]) - np.mean(np.sum(sh_new[:, half:], axis=1)))
    sd_anew_2 = float(np.std(np.sum(sh_new[:, half:], axis=1)))
    z_anew_2 = d_anew_2 / max(1e-6, sd_anew_2)

    return {
        "a_cum_real": a_cum,
        "a_cum_shad_mean": np.mean(sh_cum, axis=0),
        "a_mean_real": a_mean,
        "a_mean_shad_mean": np.mean(sh_mean, axis=0),
        "a_new_real": a_new,
        "a_new_shad_mean": np.mean(sh_new, axis=0),
        "a_new_shad_std": np.std(sh_new, axis=0),
        "a_new_1st_real": float(np.sum(a_new[:half])),
        "a_new_1st_shad": float(np.mean(np.sum(sh_new[:, :half], axis=1))),
        "a_new_2nd_real": float(np.sum(a_new[half:])),
        "a_new_2nd_shad": float(np.mean(np.sum(sh_new[:, half:], axis=1))),
        "delta_anew_1st": d_anew_1,
        "delta_anew_2nd": d_anew_2,
        "z_anew_2nd": z_anew_2,
        "mean_n_comp": float(np.mean(n_comp)),
    }


def jsd_bits(c1: np.ndarray, c2: np.ndarray) -> float:
    s1 = float(np.sum(c1)); s2 = float(np.sum(c2))
    if s1 <= 0 or s2 <= 0:
        return float("nan")
    p = c1.astype(np.float64) / s1
    q = c2.astype(np.float64) / s2
    m = 0.5 * (p + q)
    mp = p > 0; mq = q > 0
    return 0.5 * (float(np.sum(p[mp] * np.log2(p[mp] / m[mp]))) + float(np.sum(q[mq] * np.log2(q[mq] / m[mq]))))


def lag_crosscorr(x: np.ndarray, y: np.ndarray, max_lag: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """Return (lags, corr) where positive lag k means corr(x[t], y[t+k]) (x leads y by k)."""
    lags = np.arange(-max_lag, max_lag + 1)
    corrs = np.zeros(len(lags), dtype=np.float64)
    for i, k in enumerate(lags):
        if k > 0:
            a, b = x[:-k], y[k:]
        elif k < 0:
            a, b = x[-k:], y[:k]
        else:
            a, b = x, y
        sa, sb = np.std(a), np.std(b)
        if sa > 1e-12 and sb > 1e-12:
            corrs[i] = float(np.corrcoef(a, b)[0, 1])
    return lags, corrs


def approx_p_value(r: float, n: int) -> float:
    """Two-sided p-value for Pearson r with n observations using normal/t approximation."""
    if abs(r) >= 1.0 or n <= 3:
        return 0.0 if abs(r) >= 1.0 else 1.0
    t_stat = abs(r) * math.sqrt((n - 2) / max(1e-12, 1.0 - r * r))
    # Complementary error function approximation (conservative for n~190)
    return math.erfc(t_stat / math.sqrt(2.0))


def main() -> None:
    run_dir = Path("runs/phase3_v21")
    sl_npz = np.load(run_dir / "phase3_v21_slices.npz")
    slices_m = sl_npz["matter"]  # (200, 12, 128, 128)
    slices_b = sl_npz["bonds"]
    slot_names = [str(x) for x in sl_npz["slot_names"]]
    n_slices, B = slices_m.shape[0], slices_m.shape[1]

    by_slot: dict[int, list[dict]] = {b: [] for b in range(B)}
    with (run_dir / "phase3_v21_telemetry.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            by_slot[r["slot"]].append(r)

    tests_abc = json.loads((run_dir / "phase3_v21_tests_abc.json").read_text())

    # ------------------------------------------------------------------
    # 1. Deep 1.5M-step Evolution Summary
    # ------------------------------------------------------------------
    print("=== 1. DEEP EVOLUTION SUMMARY (1,500,000 steps, 200 slices) ===")
    print(f"{'Slot':>4s} {'Name':>13s} | {'mon_end':>7s} {'bnd_end':>7s} {'cl4':>4s} | {'poly_d0':>7s} {'d1%':>5s} {'d2%':>5s} | {'bndT%':>5s} {'effCh':>5s} {'sec%':>5s} {'hyd%':>5s} | {'fLyse':>5s} {'fBrk':>4s}")
    print("-" * 110)
    for b in range(B):
        rows = by_slot[b]
        late = rows[150:]
        tot_p0 = sum(r["poly_d"][0] for r in rows)
        lp0 = sum(r["poly_d"][0] for r in late)
        lp1 = sum(r["poly_d"][1] for r in late)
        lp2 = sum(r["poly_d"][2] for r in late)
        lpt = max(1, lp0 + lp1 + lp2)
        print(
            f"{b:4d} {slot_names[b]:>13s} | {np.mean([r['mon'] for r in late]):7.0f} {np.mean([r['bnd'] for r in late]):7.0f} "
            f"{np.mean([r['cl4'] for r in late]):4.0f} | {tot_p0:7d} {100*lp1/lpt:5.1f} {100*lp2/lpt:5.1f} | "
            f"{np.mean([r['bndT_pct'] for r in late]):5.1f} {np.mean([r['eff_cat_channels'] for r in late]):5.2f} "
            f"{100*np.mean([r['secondary_cat_frac'] for r in late]):5.1f} {100*np.mean([r['hydro_frac'] for r in late]):5.1f} | "
            f"{np.mean([r['flux_lyse'] for r in late]):5.0f} {np.mean([r['flux_bond_break'] for r in late]):4.0f}"
        )

    # Biotic intermediate waste vs thermal decay in W#22 (slot 0)
    w22_rows = by_slot[0]
    lo_234_idx = [i for i, (hi, lo) in enumerate(CAT_CHANNELS) if lo in (2, 3, 4)]
    w22_biotic_waste = float(np.mean([sum(r["flux_cat_chan"][i] for i in lo_234_idx) for r in w22_rows[100:]]))
    w22_sdec = float(np.mean([r["flux_sub_decay"] for r in w22_rows[100:]]))
    w22_jsd_ld = [r["zonal"]["jsd_light_dark"] for r in w22_rows[100:] if r.get("zonal") and r["zonal"]["jsd_light_dark"] is not None]
    w22_dark_leads = Counter(r["zonal"]["dark_lead_cat"] for r in w22_rows[100:] if r.get("zonal"))
    w22_light_leads = Counter(r["zonal"]["light_lead_cat"] for r in w22_rows[100:] if r.get("zonal"))
    print(f"\n  W#22 (1.5M) Biotic waste (lo in 2,3,4) = {w22_biotic_waste:.0f}/7.5k vs thermal sub_decay = {w22_sdec:.0f}/7.5k (ratio={w22_biotic_waste/max(1,w22_sdec):.2f}x)")
    print(f"  W#22 JSD(LIGHT vs DARK) mean={np.mean(w22_jsd_ld):.4f} bits | LIGHT lead={w22_light_leads.most_common(3)} | DARK lead={w22_dark_leads.most_common(3)}")

    # ------------------------------------------------------------------
    # 2. Bedau-Packard vs 10x Neutral Shadow (slots 0..7)
    # ------------------------------------------------------------------
    print("\n=== 2. BEDAU-PACKARD vs 10x NEUTRAL SHADOW (200 slices, 1.5M steps) ===")
    bp_motifs_all = {}
    bp_keys_all = {}
    key_hists_all = {}

    for b in range(8):
        motif_sets = []
        key_sets = []
        kh_list = []
        for sl in range(n_slices):
            ms = extract_canonical_motifs(slices_m[sl, b], slices_b[sl, b], 3, 16)
            motif_sets.append(set(ms.keys()))
            kh = extract_fold_key_hist(slices_m[sl, b], slices_b[sl, b])
            kh_list.append(kh)
            key_sets.append(set(np.nonzero(kh)[0].tolist()))
        key_hists_all[b] = np.array(kh_list)  # (200, 256)
        bpm = bedau_packard_vs_shadow(motif_sets, a_star=5, n_shadow=10, seed=2026 + b)
        bpk = bedau_packard_vs_shadow(key_sets, a_star=5, n_shadow=10, seed=3026 + b)
        bp_motifs_all[b] = bpm
        bp_keys_all[b] = bpk
        print(
            f"  {slot_names[b]:9s} | MOTIFS(3..16): N={bpm['mean_n_comp']:5.0f}, "
            f"A_new(1st)={bpm['a_new_1st_real']:5.0f}/{bpm['a_new_1st_shad']:5.0f}, "
            f"A_new(2nd)={bpm['a_new_2nd_real']:5.0f}/{bpm['a_new_2nd_shad']:5.0f} (dA={bpm['delta_anew_2nd']:+6.0f}, z={bpm['z_anew_2nd']:+5.1f}) | "
            f"KEYS(256): A_new(2nd)={bpk['a_new_2nd_real']:4.0f}/{bpk['a_new_2nd_shad']:4.0f} (z={bpk['z_anew_2nd']:+5.1f})"
        )

    # ------------------------------------------------------------------
    # 3. Red Queen Historical Distance JSD(t, t+dt) & Lag Cross-Correlation
    # ------------------------------------------------------------------
    print("\n=== 3. RED QUEEN: HISTORICAL DISTANCE JSD(t, t+dt) (256 fold keys) ===")
    dts = [1, 5, 10, 20, 40, 80, 120, 150]
    rq_curves = {}
    for b in [0, 1, 2, 3, 4, 5, 7]:  # W22, W05, W13, W07, W14, W15, W45
        kh = key_hists_all[b]
        vals = []
        for dt in dts:
            jsds = [jsd_bits(kh[t], kh[t + dt]) for t in range(0, n_slices - dt, 3)]
            jsds = [x for x in jsds if not math.isnan(x)]
            vals.append(float(np.mean(jsds)) if jsds else float("nan"))
        rq_curves[b] = vals
        s_vals = " ".join(f"dt{dt}={v:.3f}" for dt, v in zip(dts, vals))
        print(f"  {slot_names[b]:9s}: {s_vals}")

    print("\n=== 4. PREDATOR-PREY LAG CROSS-CORRELATION (lag in -10..+10; lag>0 => prey leads predator) ===")
    best_xcorr_plot = None
    for b in [0, 1, 2, 4, 5]:  # W22, W05, W13, W14, W15
        rows = by_slot[b]
        res_mat = np.array([r["res_b_hist"] for r in rows], dtype=np.float64)
        res_tot = np.maximum(1.0, np.sum(res_mat, axis=1, keepdims=True))
        res_frac = res_mat / res_tot
        lyse_mat = np.array([r["lyse_sites"] for r in rows], dtype=np.float64)

        best_r = (0.0, 0, -1, 1.0, None, None)
        for r_id in range(8):
            if np.max(lyse_mat[:, r_id]) < 2:
                continue
            lags, cc = lag_crosscorr(res_frac[:, r_id], lyse_mat[:, r_id], max_lag=10)
            # Check strongest positive-lag peak (lag in 1..10)
            pos_mask = lags > 0
            idx_p = int(np.argmax(cc[pos_mask]))
            lag_p = int(lags[pos_mask][idx_p])
            val_p = float(cc[pos_mask][idx_p])
            pval = approx_p_value(val_p, n_slices - lag_p)
            if val_p > best_r[0]:
                best_r = (val_p, lag_p, r_id, pval, lags, cc)

        # Also check top-10 pairs vs bond_sites
        pair_mat = np.array([r["pair_hist"] for r in rows], dtype=np.float64)
        pair_tot = np.maximum(1.0, np.sum(pair_mat, axis=1, keepdims=True))
        pair_frac = pair_mat / pair_tot
        bond_mat = np.array([r["bond_sites"] for r in rows], dtype=np.float64)
        top_pairs = np.argsort(-np.sum(pair_mat, axis=0))[:10]
        best_p = (0.0, 0, -1, 1.0)
        for pid in top_pairs:
            if np.max(bond_mat[:, pid]) < 2:
                continue
            lags, cc = lag_crosscorr(pair_frac[:, pid], bond_mat[:, pid], max_lag=10)
            pos_mask = lags > 0
            idx_p = int(np.argmax(cc[pos_mask]))
            lag_p = int(lags[pos_mask][idx_p])
            val_p = float(cc[pos_mask][idx_p])
            pval = approx_p_value(val_p, n_slices - lag_p)
            if val_p > best_p[0]:
                best_p = (val_p, lag_p, int(pid), pval)

        print(
            f"  {slot_names[b]:9s}: LYSE best pos-lag: R{best_r[2]} r={best_r[0]:+.3f} at lag=+{best_r[1]} (p={best_r[3]:.2e}) | "
            f"BOND best pos-lag: pair#{best_p[2]} r={best_p[0]:+.3f} at lag=+{best_p[1]} (p={best_p[3]:.2e})"
        )
        if best_r[4] is not None and (best_xcorr_plot is None or best_r[0] > best_xcorr_plot[0]):
            best_xcorr_plot = (best_r[0], slot_names[b], best_r[2], best_r[1], best_r[3], best_r[4], best_r[5])

    # ------------------------------------------------------------------
    # 4. Tests A, B (Heritability JSD_between vs JSD_within), C
    # ------------------------------------------------------------------
    print("\n=== 5. TEST A: STERILE TRANSPLANTATION & AUTONOMY ===")
    donors_ok = sum(1 for x in tests_abc["test_a"][:8] if x["colonized"])
    negs_ok = sum(1 for x in tests_abc["test_a"][8:] if not x["colonized"] and x["bnd"] == 0)
    print(f"  Donors colonized: {donors_ok}/8 | Negative controls stayed at 0 bonds: {negs_ok}/4")

    print("\n=== 6. TEST B2: EVOLVED INTERSPECIES HERITABILITY (5-cluster inocula, Line H W#14 vs Line P W#13, identical arena) ===")
    b_key = "test_b2_5cluster" if "test_b2_5cluster" in tests_abc else "test_b"
    herit_stats = {}
    for st_k in ("10000", "50000", "100000"):
        snap = tests_abc[b_key][st_k]
        h_alive = [x for x in snap[:4] if x["bnd"] >= 10]
        p_alive = [x for x in snap[4:] if x["bnd"] >= 10]
        h_hyd = [x["hydro"] for x in h_alive]
        p_hyd = [x["hydro"] for x in p_alive]

        def _within_between(field: str) -> tuple[float, float]:
            w_vals = []
            for grp in (h_alive, p_alive):
                for i in range(len(grp)):
                    for j in range(i + 1, len(grp)):
                        w_vals.append(jsd_bits(np.array(grp[i][field]), np.array(grp[j][field])))
            b_vals = []
            for a in h_alive:
                for c in p_alive:
                    b_vals.append(jsd_bits(np.array(a[field]), np.array(c[field])))
            return (float(np.mean(w_vals)) if w_vals else float("nan")), (float(np.mean(b_vals)) if b_vals else float("nan"))

        rw, rb = _within_between("res_hist")
        pw, pb = _within_between("pair_hist")
        kw, kb = _within_between("key_hist")
        herit_stats[st_k] = {
            "h_alive": len(h_alive), "p_alive": len(p_alive),
            "h_hyd_mean": float(np.mean(h_hyd)) if h_hyd else float("nan"),
            "p_hyd_mean": float(np.mean(p_hyd)) if p_hyd else float("nan"),
            "jsd_res_w": rw, "jsd_res_b": rb,
            "jsd_pair_w": pw, "jsd_pair_b": pb,
            "jsd_key_w": kw, "jsd_key_b": kb,
        }
        print(
            f"  step={int(st_k):6d}: H({len(h_alive)}/4) hyd={np.mean(h_hyd)*100 if h_hyd else 0:5.1f}% vs "
            f"P({len(p_alive)}/4) hyd={np.mean(p_hyd)*100 if p_hyd else 0:5.1f}% | "
            f"JSD_key(between/within)={kb:.3f}/{kw:.3f} | JSD_pair(b/w)={pb:.3f}/{pw:.3f} | JSD_res(b/w)={rb:.3f}/{rw:.3f}"
        )

    print("\n=== 7. TEST C: STRICT DARK SYNTROPHY CONTROL (W#22 DARK donors, photo=0, 50k steps) ===")
    for x in tests_abc["test_c"]:
        print(f"  {x['substrate']:10s} (slot {x['slot']}): init={x['init_mon']} -> mon={x['mon']}, bnd={x['bnd']}, fCat={x['flux_cat']} (S2->S0={x['flux_cat_S2_S0']}, S3->S0={x['flux_cat_S3_S0']}), fPoly={x['flux_poly']}")

    # ------------------------------------------------------------------
    # 5. Generate 2x2 Summary Figure: runs/phase3_v21/phase3_v21_report.png
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5), dpi=140)
    fig.suptitle("TCLG v2.1 Phase 3 — Zero Verbs Chemistry (p_abiotic=0, bg=0, ALL DECAY=1.0)", fontsize=13, fontweight="bold")

    # Panel 1: Evolved Heritability (Test B)
    ax = axes[0, 0]
    steps_b = [10, 50, 100]
    h_means = [herit_stats[str(s * 1000)]["h_hyd_mean"] * 100 for s in steps_b]
    p_means = [herit_stats[str(s * 1000)]["p_hyd_mean"] * 100 for s in steps_b]
    kb_vals = [herit_stats[str(s * 1000)]["jsd_key_b"] for s in steps_b]
    kw_vals = [herit_stats[str(s * 1000)]["jsd_key_w"] for s in steps_b]
    ax.plot(steps_b, h_means, "o-", color="#d95f02", lw=2.2, label="Line H (W#14) hydro %")
    ax.plot(steps_b, p_means, "s-", color="#1b9e77", lw=2.2, label="Line P (W#13) hydro %")
    ax.set_xlabel("Steps in Identical Sterile Arena (×1000)")
    ax.set_ylabel("Hydrophobic Fraction (%)")
    ax.set_ylim(0, 100)
    ax.grid(True, alpha=0.3)
    ax2 = ax.twinx()
    ax2.plot(steps_b, kb_vals, "^--", color="#7570b3", lw=1.8, label="JSD_key between")
    ax2.plot(steps_b, kw_vals, "v:", color="#666666", lw=1.6, label="JSD_key within")
    ax2.set_ylabel("JSD (bits)")
    ax.set_title("Test B: Evolved Interspecies Heritability")
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, fontsize=8, loc="center right")

    # Panel 2: Red Queen Historical Distance JSD(t, t + dt)
    ax = axes[0, 1]
    dt_steps = [d * 7.5 for d in dts]  # in thousands of steps
    for b, col in [(1, "#e41a1c"), (2, "#377eb8"), (4, "#4daf4a"), (0, "#984ea3"), (7, "#555555")]:
        ax.plot(dt_steps, rq_curves[b], "o-", lw=2, color=col, label=slot_names[b])
    ax.set_xlabel("Time Lag Δt (×1000 steps)")
    ax.set_ylabel("Mean JSD(t, t+Δt) [bits]")
    ax.set_title("Red Queen vs Stasis: Historical Fold-Key Distance")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 3: Bedau-Packard A_new (Real vs 10x Shadow) for W#22 (slot 0) and W#05 (slot 1)
    ax = axes[1, 0]
    t_axis = np.arange(1, n_slices + 1) * 7.5
    bpm0 = bp_motifs_all[0]
    bpm1 = bp_motifs_all[1]
    ax.plot(t_axis, bpm0["a_new_real"], "-", color="#984ea3", lw=1.6, alpha=0.9, label=f"{slot_names[0]} real A_new")
    ax.plot(t_axis, bpm0["a_new_shad_mean"], "--", color="#984ea3", lw=1.2, alpha=0.7, label=f"{slot_names[0]} shadow")
    ax.plot(t_axis, bpm1["a_new_real"], "-", color="#e41a1c", lw=1.6, alpha=0.9, label=f"{slot_names[1]} real A_new")
    ax.plot(t_axis, bpm1["a_new_shad_mean"], "--", color="#e41a1c", lw=1.2, alpha=0.7, label=f"{slot_names[1]} shadow")
    ax.axvline(750, color="k", ls=":", lw=1, alpha=0.5)
    ax.set_xlabel("Steps (×1000)")
    ax.set_ylabel("A_new (D4 motifs crossing a*=5)")
    ax.set_title("Bedau-Packard Novelty Flow vs 10× Neutral Shadow")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 4: Predator-Prey Lag Cross-Correlation
    ax = axes[1, 1]
    if best_xcorr_plot is not None:
        _, sname, rid, best_lag, pval, lags, cc = best_xcorr_plot
        ax.bar(lags, cc, color=["#d95f02" if l > 0 else "#377eb8" for l in lags], alpha=0.8)
        ax.axhline(0, color="k", lw=0.8)
        ax.axvline(0, color="k", ls="--", lw=0.8)
        ax.set_title(f"Predator-Prey Lag XCorr ({sname}, R{rid} vs LOCK_LYSE[{rid}])\nPeak r={cc[lags==best_lag][0]:+.3f} at lag=+{best_lag} (p={pval:.1e})")
    else:
        ax.text(0.5, 0.5, "No active lysis sites", ha="center", va="center")
        ax.set_title("Predator-Prey Lag Cross-Correlation")
    ax.set_xlabel("Lag (slices × 7.5k steps; >0 = prey leads predator)")
    ax.set_ylabel("Pearson r")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fig_path = run_dir / "phase3_v21_report.png"
    plt.savefig(fig_path)
    print(f"\nSaved report figure to {fig_path}")


if __name__ == "__main__":
    main()
