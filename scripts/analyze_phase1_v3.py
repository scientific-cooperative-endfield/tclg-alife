"""Comprehensive Local Analysis for TCLG v3.0 Phase 1 (2x2x2 Ablation + 400k->1.0M Deep Run).

Produces:
  - runs/phase1_v3/phase1_v3_analysis.json
  - runs/phase1_v3/phase1_v3_report.png
  - Structured stdout report answering all 5 Phase 1 scientific questions.
"""

from __future__ import annotations

from collections import Counter, defaultdict, deque
import json
from pathlib import Path
import zlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.tclg3_cpu import (
    BOND_E,
    BOND_N,
    BOND_S,
    BOND_W,
    CAT_CHANNELS,
    DEFAULT_CHEM_V3,
    IS_HYDRO,
    MON_MIN,
    POPCOUNT4,
    POPCOUNT8,
    SUB_LEVEL,
    SUB_MAX,
    SUB_TAG,
)

RUN_DIR = Path("runs/phase1_v3")
MODE_ORDER = ["000", "100", "010", "001", "110", "101", "011", "111"]


def _jsd(p: np.ndarray, q: np.ndarray) -> float:
    ps = float(np.sum(p)); qs = float(np.sum(q))
    if ps <= 0 or qs <= 0:
        return 0.0
    p = p / ps; q = q / qs
    m = 0.5 * (p + q)
    nz_p = p > 0; nz_q = q > 0
    kl_p = float(np.sum(p[nz_p] * np.log2(p[nz_p] / m[nz_p])))
    kl_q = float(np.sum(q[nz_q] * np.log2(q[nz_q] / m[nz_q])))
    return 0.5 * (kl_p + kl_q)


def _extract_k12_and_roles(matter: np.ndarray, bonds: np.ndarray, use_bio: bool, use_k12: bool) -> dict:
    """Extract K12 histogram, active BIO directed edges, and cluster functional role hashes."""
    h, w = matter.shape
    ch = DEFAULT_CHEM_V3
    perm8 = ch["PERM8"]
    lock_poly = int(ch["LOCK_POLY"])
    lock_lig = int(ch["LOCK_LIG"])
    lock_fp = int(ch["LOCK_FINE_POLY"])
    lock_fl = int(ch["LOCK_FINE_LIG"])
    lock_cat = ch["LOCK_CAT"]
    bio12_lhi = ch["BIO12_LHI"]; bio12_tin = ch["BIO12_TIN"]; bio12_llo = ch["BIO12_LLO"]; bio12_tout = ch["BIO12_TOUT"]
    bio8_lhi = ch["BIO8_LHI"]; bio8_tin = ch["BIO8_TIN"]; bio8_llo = ch["BIO8_LLO"]; bio8_tout = ch["BIO8_TOUT"]
    lyse12 = ch["LYSE12_TARGET"]; bond12 = ch["BOND12_TARGET"]
    lyse8_set = set(int(x) for x in ch["LOCK_LYSE8"])
    bond8_set = set(int(x) for x in ch["LOCK_BOND8"].ravel())

    # Precompute substrate presence by (L, tag)
    sub_present = np.zeros((7, 8), dtype=bool)
    sub_mask = (matter >= 2) & (matter <= SUB_MAX)
    if np.any(sub_mask):
        vals = np.unique(matter[sub_mask])
        for v in vals:
            sub_present[int(SUB_LEVEL[v]), int(SUB_TAG[v])] = True

    k12_hist = np.zeros(4096, dtype=np.float64)
    bio_edges: Counter[tuple[int, int]] = Counter()  # (tag_in, tag_out_or_-1_for_S0)

    # Precompute cell-level active roles for bonded cells
    cell_roles: dict[tuple[int, int], list[str]] = {}
    ys, xs = np.where(bonds != 0)
    dirs = ((0, -1, 0, BOND_N), (1, 0, 1, BOND_E), (2, 1, 0, BOND_S), (3, 0, -1, BOND_W))

    for y, x in zip(ys.tolist(), xs.tolist()):
        m_c = int(matter[y, x])
        if m_c < MON_MIN:
            continue
        r_c = m_c - MON_MIN
        b_c = int(bonds[y, x])
        pc_c = int(POPCOUNT4[b_c])
        roles_here: list[str] = []

        # Canonical first bonded partner for K12 & role check
        for d_cp, dy, dx, bit in dirs:
            if not (b_c & bit):
                continue
            ny = (y + dy) % h; nx = (x + dx) % w
            m_n = int(matter[ny, nx])
            if m_n < MON_MIN:
                continue
            r_n = m_n - MON_MIN
            b_n = int(bonds[ny, nx])
            other = b_c & (~bit) & 0x0F
            pco = int(POPCOUNT4[other])
            if pco == 0:
                geo = 0
            elif pco >= 2:
                geo = 3
            else:
                opp = 1 << ((d_cp + 2) & 3)
                geo = 1 if other == opp else 2
            k_core = int(perm8[(r_c << 5) | (r_n << 2) | geo])

            perp_d = (d_cp + 1) & 3
            pdy, pdx = dirs[perp_d][1], dirs[perp_d][2]
            pbit = dirs[perp_d][3]
            has_mc = (b_c & pbit) != 0
            has_mn = (b_n & pbit) != 0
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
            k12_hist[k12] += 1.0

            # Active roles (Anti-Bloat functional multiset)
            if use_bio:
                if use_k12:
                    lhi = int(bio12_lhi[k12]); tin = int(bio12_tin[k12]); llo = int(bio12_llo[k12]); tout = int(bio12_tout[k12])
                else:
                    lhi = int(bio8_lhi[k_core]); tin = int(bio8_tin[k_core]); llo = int(bio8_llo[k_core]); tout = int(bio8_tout[k_core])
                if lhi >= 2 and sub_present[lhi, tin]:
                    dst_t = -1 if llo == 0 else tout
                    bio_edges[(tin, dst_t)] += 1
                    roles_here.append(f"B:{tin}>{dst_t}")

            d_p = int(POPCOUNT8[k_core ^ lock_poly])
            if d_p <= 1:
                fh = 1 if (use_k12 and k_fine == lock_fp) else 0
                roles_here.append(f"P:{d_p}:{fh}")
            d_l = int(POPCOUNT8[k_core ^ lock_lig])
            if d_l <= 1:
                fh = 1 if (use_k12 and k_fine == lock_fl) else 0
                roles_here.append(f"L:{d_l}:{fh}")

            for hi, lo in CAT_CHANNELS:
                if int(POPCOUNT8[k_core ^ int(lock_cat[hi, lo])]) <= 1:
                    roles_here.append(f"C:{hi}>{lo}")
                    break

            if use_k12:
                lt = int(lyse12[k12])
                if lt >= 0:
                    roles_here.append(f"Y:{lt}")
                bt = int(bond12[k12])
                if bt >= 0:
                    roles_here.append(f"K:{bt}")
            else:
                if k_core in lyse8_set:
                    roles_here.append(f"Y8:{k_core}")
                if k_core in bond8_set:
                    roles_here.append(f"K8:{k_core}")
            break  # canonical partner per cell

        if roles_here:
            cell_roles[(y, x)] = roles_here

    # Cluster functional hashes (size >= 3)
    vis = np.zeros((h, w), dtype=bool)
    func_species: Counter[str] = Counter()
    role_hist: Counter[str] = Counter()
    for y, x in zip(ys.tolist(), xs.tolist()):
        if vis[y, x]:
            continue
        q = [(y, x)]
        vis[y, x] = True
        comp = []
        while q:
            cy, cx = q.pop()
            comp.append((cy, cx))
            bb = int(bonds[cy, cx])
            for _, dy, dx, bit in dirs:
                if bb & bit:
                    ny = (cy + dy) % h; nx = (cx + dx) % w
                    if not vis[ny, nx]:
                        vis[ny, nx] = True
                        q.append((ny, nx))
        if len(comp) >= 3:
            rmult = []
            for pos in comp:
                if pos in cell_roles:
                    rmult.extend(cell_roles[pos])
            if rmult:
                rmult.sort()
                sig = "|".join(rmult)
                func_species[sig] += 1
                for r in rmult:
                    role_hist[r] += 1

    return {
        "k12_hist": k12_hist,
        "bio_edges": bio_edges,
        "func_species": func_species,
        "role_hist": role_hist,
    }


def _max_cascade_depth(bio_edges: Counter[tuple[int, int]]) -> tuple[int, list[int]]:
    """Find longest simple trophic path starting from tag 0 in active BIO graph (-1 = S0 sink)."""
    adj: dict[int, set[int]] = defaultdict(set)
    for (u, v), cnt in bio_edges.items():
        if cnt > 0 and u != v:
            adj[u].add(v)
    best_path: list[int] = [0]

    def dfs(u: int, path: list[int], visited: set[int]) -> None:
        nonlocal best_path
        if len(path) > len(best_path):
            best_path = list(path)
        if u == -1:
            return
        for v in adj.get(u, ()):
            if v not in visited:
                visited.add(v)
                path.append(v)
                dfs(v, path, visited)
                path.pop()
                visited.remove(v)

    dfs(0, [0], {0})
    # Depth = number of edges (0 -> A -> S0 has 2 edges = 2 tiers; 0 -> A -> B -> S0 has 3 edges = 3 tiers)
    return len(best_path) - 1, best_path


def _detect_lumens_4conn(barrier: np.ndarray, min_area: int = 4, max_area: int = 400) -> tuple[int, int, np.ndarray]:
    """Toroidal 4-connected flood-fill of non-barrier cells; returns (lumen_count, lumen_area, lumen_mask)."""
    h, w = barrier.shape
    vis = barrier.copy()
    comps: list[list[tuple[int, int]]] = []
    for y in range(h):
        for x in range(w):
            if not vis[y, x]:
                q = deque([(y, x)])
                vis[y, x] = True
                cells = [(y, x)]
                while q:
                    cy, cx = q.popleft()
                    for ny, nx in (((cy - 1) % h, cx), ((cy + 1) % h, cx), (cy, (cx - 1) % w), (cy, (cx + 1) % w)):
                        if not vis[ny, nx]:
                            vis[ny, nx] = True
                            q.append((ny, nx))
                            cells.append((ny, nx))
                comps.append(cells)

    if len(comps) <= 1:
        return 0, 0, np.zeros((h, w), dtype=bool)
    # Exclude largest external component
    comps.sort(key=len, reverse=True)
    lumens = [c for c in comps[1:] if min_area <= len(c) <= max_area]
    mask = np.zeros((h, w), dtype=bool)
    for c in lumens:
        for cy, cx in c:
            mask[cy, cx] = True
    return len(lumens), int(mask.sum()), mask


def analyze_lumens_world(matter: np.ndarray, bonds: np.ndarray, n_null: int = 5, seed: int = 0) -> dict:
    """Compute hollow lumen stats + 5x anti-mirage spatial permutation null control."""
    rng = np.random.default_rng(seed)
    h, w = matter.shape
    is_h_all = IS_HYDRO[matter] != 0
    is_h_bnd = is_h_all & (bonds != 0)
    is_bio = (matter >= 2) & (matter <= SUB_MAX) & (SUB_TAG[matter] > 0)
    is_polar = (matter >= MON_MIN) & (IS_HYDRO[matter] == 0)

    out = {}
    for label, bar in (("H_all", is_h_all), ("H_bonded", is_h_bnd)):
        cnt, area, lmask = _detect_lumens_4conn(bar)
        n_bar = int(bar.sum())
        null_areas = []
        for _ in range(n_null):
            flat = np.zeros(h * w, dtype=bool)
            if n_bar > 0:
                idx = rng.choice(h * w, size=n_bar, replace=False)
                flat[idx] = True
            _, na, _ = _detect_lumens_4conn(flat.reshape(h, w))
            null_areas.append(na)
        mean_null = float(np.mean(null_areas))
        enrich = (area / mean_null) if mean_null > 0 else (float(area) if area > 0 else 1.0)

        out_mask = (~bar) & (~lmask)
        out_area = int(out_mask.sum())
        if area > 0 and out_area > 0:
            bio_in = float(is_bio[lmask].sum()) / area
            bio_out = float(is_bio[out_mask].sum()) / out_area
            p_in = float(is_polar[lmask].sum()) / area
            p_out = float(is_polar[out_mask].sum()) / out_area
            bio_ratio = bio_in / bio_out if bio_out > 0 else 0.0
            p_ratio = p_in / p_out if p_out > 0 else 0.0
        else:
            bio_ratio = 0.0; p_ratio = 0.0

        out[label] = {
            "lumen_count": cnt,
            "lumen_area": area,
            "null_area_mean": round(mean_null, 2),
            "lumen_enrichment": round(float(enrich), 3),
            "bio_in_out_ratio": round(float(bio_ratio), 3),
            "polar_in_out_ratio": round(float(p_ratio), 3),
        }
    return out


def compute_bedau_packard(series: list[Counter[str]], n_shadow: int = 10, seed: int = 42) -> dict:
    """Anti-bloat Functional Bedau-Packard (D_func, A_new_func in 2nd half vs 10x neutral shadow)."""
    n_t = len(series)
    half = n_t // 2
    d_vals = [len(c) for c in series]
    seen: set[str] = set()
    a_new_2nd = 0
    for t, c in enumerate(series):
        for sp in c:
            if sp not in seen:
                seen.add(sp)
                if t >= half:
                    a_new_2nd += 1

    # Neutral shadow (exact Wright-Fisher matching total population N(t) & observed turnover rate)
    # Compute mean single-slice species replacement rate from real data
    rng = np.random.default_rng(seed)
    shadow_anew = []
    # Initial pool at t=0
    n0 = max(1, sum(series[0].values()))
    # Estimate per-individual mutation/innovation rate mu from 1st-half new species per individual
    tot_ind_1st = max(1, sum(sum(c.values()) for c in series[1:half]))
    seen_1st = set(series[0].keys())
    new_1st = 0
    for c in series[1:half]:
        for sp in c:
            if sp not in seen_1st:
                seen_1st.add(sp); new_1st += 1
    mu = min(0.5, max(1e-4, new_1st / tot_ind_1st))

    for sh in range(n_shadow):
        pop = list(range(len(series[0]))) if len(series[0]) > 0 else [0]
        # Expand to n0 individuals
        counts0 = list(series[0].values())
        if counts0:
            inds = []
            for idx_s, cnt in enumerate(counts0):
                inds.extend([idx_s] * cnt)
        else:
            inds = [0]
        next_id = len(counts0) + 1
        sh_seen = set(inds)
        sh_anew = 0
        for t in range(1, n_t):
            nt = max(1, sum(series[t].values()))
            # Wright-Fisher resample + neutral innovation at rate mu
            arr = np.array(inds, dtype=np.int64)
            drawn = rng.choice(arr, size=nt, replace=True)
            mut_mask = rng.random(nt) < mu
            n_mut = int(mut_mask.sum())
            if n_mut > 0:
                drawn[mut_mask] = np.arange(next_id, next_id + n_mut, dtype=np.int64)
                next_id += n_mut
            inds = drawn.tolist()
            for sp in set(inds):
                if sp not in sh_seen:
                    sh_seen.add(sp)
                    if t >= half:
                        sh_anew += 1
        shadow_anew.append(sh_anew)

    sh_mean = float(np.mean(shadow_anew))
    sh_std = float(np.std(shadow_anew))
    z_score = (a_new_2nd - sh_mean) / max(1.0, sh_std)
    return {
        "D_func_mean": round(float(np.mean(d_vals[half:])), 2),
        "A_new_func_2nd_half": int(a_new_2nd),
        "shadow_mean": round(sh_mean, 2),
        "shadow_std": round(sh_std, 2),
        "z_score": round(float(z_score), 2),
    }


def main() -> None:
    print("Loading Block 1 telemetry & 400k checkpoint...")
    b1_rows = [json.loads(line) for line in (RUN_DIR / "block1_telemetry.jsonl").open("r", encoding="utf-8")]
    ckpt400 = np.load(RUN_DIR / "block1_ckpt_400k.npz", allow_pickle=False)
    m400 = ckpt400["matter"]; b400 = ckpt400["bonds"]
    meta400 = json.loads(str(ckpt400["meta_json"]))

    # 1. Factorial ablation summary (window 300k..400k)
    win = [r for r in b1_rows if r["step"] >= 310_000]
    by_niche_mode: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in win:
        by_niche_mode[(r["niche"], r["mode"])].append(r)

    # Survival at 400k
    rows400 = {r["slot"]: r for r in b1_rows if r["step"] == 400_000}

    table_summary: dict[str, dict] = {}
    for niche in ("SYN_COLD", "FULL_COLD"):
        table_summary[niche] = {}
        print(f"\n=== Q1: 2x2x2 Factorial Matrix — {niche} (window 300k–400k) ===")
        hdr = f"{'Mode':<5} {'Alv':<4} {'Mon':>6} {'mCl':>5} {'cl8':>5} {'cl12':>5} {'H%':>5} {'bndTb':>6} {'pD0%':>5} {'pD1%':>5} {'pFin%':>6} {'eK8':>5} {'eK12':>6} {'bio%':>6} {'eTag':>5} {'recyc':>6}"
        print(hdr)
        print("-" * len(hdr))
        for mode in MODE_ORDER:
            mrows = by_niche_mode[(niche, mode)]
            slots = sorted({r["slot"] for r in mrows})
            alive_slots = [s for s in slots if rows400[s]["mon"] >= 500 and rows400[s]["bonds"] >= 200 and rows400[s]["flux_poly"] > 0]
            # Average over alive slots (or all if 0 alive)
            use_slots = set(alive_slots) if alive_slots else set(slots)
            sub = [r for r in mrows if r["slot"] in use_slots]

            def avg(fn):
                return float(np.mean([fn(r) for r in sub])) if sub else 0.0

            mon = avg(lambda r: r["mon"])
            mcl = avg(lambda r: r["mean_cl_size"])
            cl8 = avg(lambda r: r["cl8"])
            cl12 = avg(lambda r: r["cl12"])
            hf = avg(lambda r: r["hydro_frac"]) * 100.0
            bndtb = avg(lambda r: r["bndT_bonded"]) * 100.0
            pd0 = avg(lambda r: r["flux_poly_d0"] / max(1, r["flux_poly"])) * 100.0
            pd1 = avg(lambda r: r["flux_poly_d1"] / max(1, r["flux_poly"])) * 100.0
            pfin = avg(lambda r: r["poly_fine_hit_pct"]) * 100.0
            ek8 = avg(lambda r: r["eff_K8"])
            ek12 = avg(lambda r: r["eff_K12"])

            bio_fracs = []
            eff_tags = []
            recycs = []
            for r in sub:
                bt = r["bio_tag_counts"]
                tot_s = sum(bt)
                bio_s = sum(bt[1:])
                bio_fracs.append(bio_s / max(1, tot_s))
                if bio_s > 0:
                    ps = np.array([x / bio_s for x in bt[1:] if x > 0], dtype=np.float64)
                    eff_tags.append(float(np.exp(-np.sum(ps * np.log(ps)))))
                else:
                    eff_tags.append(0.0)
                recycs.append(r["flux_cat_bio_cons"] / (r["flux_cat_bio_gen"] + 1.0))

            bio_p = float(np.mean(bio_fracs)) * 100.0
            etag = float(np.mean(eff_tags))
            rec = float(np.mean(recycs))

            print(
                f"{mode:<5} {len(alive_slots)}/4  {mon:6.0f} {mcl:5.2f} {cl8:5.1f} {cl12:5.1f} {hf:5.1f} "
                f"{bndtb:5.1f}% {pd0:5.1f} {pd1:5.1f} {pfin:5.1f}% {ek8:5.1f} {ek12:6.1f} {bio_p:5.1f}% {etag:5.2f} {rec:6.3f}"
            )
            table_summary[niche][mode] = {
                "alive": len(alive_slots), "mon": round(mon, 1), "mean_cl": round(mcl, 3),
                "cl8": round(cl8, 2), "cl12": round(cl12, 2), "hydro_pct": round(hf, 2),
                "bndT_bonded_pct": round(bndtb, 2), "poly_d0_pct": round(pd0, 2), "poly_d1_pct": round(pd1, 2),
                "poly_fine_hit_pct": round(pfin, 2), "eff_K8": round(ek8, 2), "eff_K12": round(ek12, 2),
                "bio_sub_pct": round(bio_p, 2), "eff_bio_tags": round(etag, 3), "recycle_ratio": round(rec, 4),
            }

    # 2 & 3. Biogenic cascade depth + Flood-Fill Lumen Detector on 400k snapshots
    print("\n=== Q2 & Q3: Biogenic Cascade Depth & Flood-Fill Hollow Protocells (400k snapshots) ===")
    cascade_by_nm: dict[tuple[str, str], list[int]] = defaultdict(list)
    cascade_paths: dict[tuple[str, str], list[list[int]]] = defaultdict(list)
    lumen_by_nm: dict[tuple[str, str], list[dict]] = defaultdict(list)

    for slot in range(64):
        info = meta400[slot]
        niche, mode = info["niche"], info["mode"]
        if rows400[slot]["mon"] < 500:
            continue
        if info["eb"]:
            ext = _extract_k12_and_roles(m400[slot], b400[slot], use_bio=True, use_k12=bool(info["ek"]))
            depth, path = _max_cascade_depth(ext["bio_edges"])
            cascade_by_nm[(niche, mode)].append(depth)
            cascade_paths[(niche, mode)].append(path)
        lum = analyze_lumens_world(m400[slot], b400[slot], n_null=5, seed=1000 + slot)
        lumen_by_nm[(niche, mode)].append(lum)

    print("Biogenic Trophic Cascade Depth (400k, bio_tags=1):")
    cascade_summary = {}
    for niche in ("SYN_COLD", "FULL_COLD"):
        for mode in ("100", "110", "101", "111"):
            ds = cascade_by_nm[(niche, mode)]
            if ds:
                best_p = max(cascade_paths[(niche, mode)], key=len)
                print(f"  {niche:<9} {mode}: mean_depth={np.mean(ds):.2f}, max_depth={max(ds)}, example_chain={best_p}")
                cascade_summary[f"{niche}_{mode}"] = {"mean_depth": round(float(np.mean(ds)), 2), "max_depth": int(max(ds)), "example_chain": best_p}

    print("\nFlood-Fill Hollow Lumens (400k, H_bonded barrier vs 5x spatial permutation null):")
    lumen_summary = {}
    for niche in ("SYN_COLD", "FULL_COLD"):
        for mode in MODE_ORDER:
            ls = lumen_by_nm[(niche, mode)]
            if not ls:
                continue
            cnt = float(np.mean([x["H_bonded"]["lumen_count"] for x in ls]))
            area = float(np.mean([x["H_bonded"]["lumen_area"] for x in ls]))
            narea = float(np.mean([x["H_bonded"]["null_area_mean"] for x in ls]))
            enr = float(np.mean([x["H_bonded"]["lumen_enrichment"] for x in ls]))
            bio_r = float(np.mean([x["H_bonded"]["bio_in_out_ratio"] for x in ls]))
            p_r = float(np.mean([x["H_bonded"]["polar_in_out_ratio"] for x in ls]))
            cnt_a = float(np.mean([x["H_all"]["lumen_count"] for x in ls]))
            enr_a = float(np.mean([x["H_all"]["lumen_enrichment"] for x in ls]))
            print(
                f"  {niche:<9} {mode}: H_bnd lumens={cnt:5.1f} (area={area:6.1f} vs null={narea:5.1f}, enr={enr:5.2f}x, "
                f"bio_in/out={bio_r:.2f}, P_in/out={p_r:.2f}) | H_all lumens={cnt_a:5.1f} (enr={enr_a:5.2f}x)"
            )
            lumen_summary[f"{niche}_{mode}"] = {
                "H_bnd_count": round(cnt, 2), "H_bnd_area": round(area, 2), "H_bnd_null_area": round(narea, 2),
                "H_bnd_enrichment": round(enr, 3), "bio_in_out": round(bio_r, 3), "P_in_out": round(p_r, 3),
                "H_all_count": round(cnt_a, 2), "H_all_enrichment": round(enr_a, 3),
            }

    # 4. Block 2 (400k -> 1.0M): Anti-Bloat Functional Bedau-Packard + Historical JSD + zlib bytes/mon
    print("\n=== Q4: Block 2 Deep Run (400k -> 1.0M, 120 slices) — Bedau-Packard & Historical JSD ===")
    b2_npz = np.load(RUN_DIR / "block2_slices.npz", allow_pickle=False)
    b2_m = b2_npz["matter"]  # (120, 8, 128, 128)
    b2_b = b2_npz["bonds"]
    b2_meta = json.loads(str(b2_npz["meta_json"]))

    block2_summary = []
    # Analyze every 2nd slice (60 slices, 10k spacing) for fast exact Bedau-Packard & JSD
    slice_indices = list(range(0, b2_m.shape[0], 2))
    for slot in range(8):
        info = b2_meta[slot]
        use_bio = bool(info["eb"]); use_k12 = bool(info["ek"])
        func_series: list[Counter[str]] = []
        k12_series: list[np.ndarray] = []
        role_series: list[Counter[str]] = []
        max_depth_1m = 0

        for si in slice_indices:
            ext = _extract_k12_and_roles(b2_m[si, slot], b2_b[si, slot], use_bio=use_bio, use_k12=use_k12)
            func_series.append(ext["func_species"])
            k12_series.append(ext["k12_hist"])
            role_series.append(ext["role_hist"])
            if use_bio and si == slice_indices[-1]:
                max_depth_1m, _ = _max_cascade_depth(ext["bio_edges"])

        bp = compute_bedau_packard(func_series, n_shadow=10, seed=500 + slot)

        # Historical JSD(t0, t0 + dt) for dt = 100k (10 idx), 300k (30 idx), 500k (50 idx)
        def mean_jsd_k12(lag: int) -> float:
            vals = [_jsd(k12_series[i], k12_series[i + lag]) for i in range(len(k12_series) - lag)]
            return round(float(np.mean(vals)), 4) if vals else 0.0

        def mean_jsd_role(lag: int) -> float:
            vals = []
            for i in range(len(role_series) - lag):
                keys = sorted(set(role_series[i].keys()) | set(role_series[i + lag].keys()))
                if not keys:
                    continue
                p = np.array([role_series[i][k] for k in keys], dtype=np.float64)
                q = np.array([role_series[i + lag][k] for k in keys], dtype=np.float64)
                vals.append(_jsd(p, q))
            return round(float(np.mean(vals)), 4) if vals else 0.0

        # zlib bytes/mon at 405k (si=0) vs 1.0M (si=-1)
        def z_bpm(si: int) -> float:
            raw = b2_m[si, slot].tobytes() + b2_b[si, slot].tobytes()
            mon = max(1, int(np.sum(b2_m[si, slot] >= MON_MIN)))
            return round(len(zlib.compress(raw, level=6)) / mon, 3)

        zb_start = z_bpm(0); zb_end = z_bpm(-1)
        lum_1m = analyze_lumens_world(b2_m[-1, slot], b2_b[-1, slot], n_null=5, seed=2000 + slot)
        rec = {
            "slot": slot, "niche": info["niche"], "mode": info["mode"],
            **bp,
            "jsd_k12_100k": mean_jsd_k12(10), "jsd_k12_300k": mean_jsd_k12(30), "jsd_k12_500k": mean_jsd_k12(50),
            "jsd_role_100k": mean_jsd_role(10), "jsd_role_300k": mean_jsd_role(30), "jsd_role_500k": mean_jsd_role(50),
            "zlib_bpm_405k": zb_start, "zlib_bpm_1M": zb_end,
            "cascade_depth_1M": max_depth_1m,
            "lumen_1M_Hbnd": lum_1m["H_bonded"],
        }
        block2_summary.append(rec)
        print(
            f"  Slot {slot} ({info['niche']:<9} {info['mode']}): D_func={rec['D_func_mean']:6.1f}, "
            f"A_new={rec['A_new_func_2nd_half']:4d} (sh={rec['shadow_mean']:5.1f}±{rec['shadow_std']:4.1f}, z={rec['z_score']:+6.2f}σ) | "
            f"JSD_K12(100/300/500k)={rec['jsd_k12_100k']:.3f}/{rec['jsd_k12_300k']:.3f}/{rec['jsd_k12_500k']:.3f} | "
            f"zlib={zb_start:.2f}->{zb_end:.2f} | depth1M={max_depth_1m}"
        )

    # Save full analysis JSON
    analysis = {
        "block1_factorial_table": table_summary,
        "block1_cascade_400k": cascade_summary,
        "block1_lumens_400k": lumen_summary,
        "block2_deep_1M": block2_summary,
    }
    (RUN_DIR / "phase1_v3_analysis.json").write_text(json.dumps(analysis, indent=2) + "\n", encoding="utf-8")

    # Generate 4-panel publication report PNG
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=130)
    x = np.arange(len(MODE_ORDER))
    w_bar = 0.36

    # Panel 1: eff_K12 across all 8 modes (SYN_COLD vs FULL_COLD)
    ax = axes[0, 0]
    y_syn = [table_summary["SYN_COLD"][m]["eff_K12"] for m in MODE_ORDER]
    y_ful = [table_summary["FULL_COLD"][m]["eff_K12"] for m in MODE_ORDER]
    ax.bar(x - w_bar / 2, y_syn, w_bar, label="SYN_COLD", color="#2b6cb0")
    ax.bar(x + w_bar / 2, y_ful, w_bar, label="FULL_COLD", color="#dd6b20")
    ax.set_xticks(x); ax.set_xticklabels(MODE_ORDER)
    ax.set_ylabel("Effective K12 Diversity (exp H)")
    ax.set_title("A. 2x2x2 Ablation: K12 Folding Diversity (300k-400k)")
    ax.legend(); ax.grid(axis="y", alpha=0.3)

    # Panel 2: Biogenic substrate fraction & recycle ratio (bio_tags=1 modes)
    ax = axes[0, 1]
    bmodes = ["100", "110", "101", "111"]
    xb = np.arange(len(bmodes))
    bf_syn = [table_summary["SYN_COLD"][m]["bio_sub_pct"] for m in bmodes]
    bf_ful = [table_summary["FULL_COLD"][m]["bio_sub_pct"] for m in bmodes]
    ax.bar(xb - w_bar / 2, bf_syn, w_bar, label="SYN_COLD bio%", color="#2f855a")
    ax.bar(xb + w_bar / 2, bf_ful, w_bar, label="FULL_COLD bio%", color="#68d391")
    ax.set_xticks(xb); ax.set_xticklabels(bmodes)
    ax.set_ylabel("Biogenic Substrate Share (%)")
    ax.set_title("B. Biogenic Niche Construction (tag 1..7 / all S1..S6)")
    ax.legend(); ax.grid(axis="y", alpha=0.3)

    # Panel 3: Block 2 Functional Bedau-Packard z-score & D_func (400k -> 1.0M)
    ax = axes[1, 0]
    labels_b2 = [f"{r['niche'][:3]}\n{r['mode']}" for r in block2_summary]
    z_vals = [r["z_score"] for r in block2_summary]
    cols = ["#2b6cb0" if r["niche"] == "SYN_COLD" else "#dd6b20" for r in block2_summary]
    ax.bar(np.arange(8), z_vals, color=cols)
    ax.axhline(2.0, color="red", linestyle="--", linewidth=1, label="+2σ threshold")
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_xticks(np.arange(8)); ax.set_xticklabels(labels_b2, fontsize=9)
    ax.set_ylabel("Functional Bedau-Packard z-score (σ)")
    ax.set_title("C. Anti-Bloat Functional Novelty (700k-1.0M vs 10x Shadow)")
    ax.legend(); ax.grid(axis="y", alpha=0.3)

    # Panel 4: Historical JSD_K12(dt) trajectories (100k, 300k, 500k)
    ax = axes[1, 1]
    dts = [100, 300, 500]
    for r in block2_summary:
        ls = "-" if r["niche"] == "SYN_COLD" else "--"
        ax.plot(dts, [r["jsd_k12_100k"], r["jsd_k12_300k"], r["jsd_k12_500k"]], marker="o", linestyle=ls, label=f"{r['niche'][:3]}-{r['mode']}")
    ax.set_xlabel("Lag dt (k steps)")
    ax.set_ylabel("Historical JSD_K12(t, t + dt)")
    ax.set_title("D. Open-Ended Drift / Historical Distance (400k -> 1.0M)")
    ax.legend(ncol=2, fontsize=8); ax.grid(alpha=0.3)

    fig.suptitle("TCLG v3.0 Phase 1: 2x2x2 Factorial Ablation & 1.0M Trajectory", fontsize=13, fontweight="bold")
    fig.tight_layout()
    out_png = RUN_DIR / "phase1_v3_report.png"
    fig.savefig(out_png)
    plt.close(fig)
    print(f"\nReport saved to {out_png} and {RUN_DIR / 'phase1_v3_analysis.json'}")


if __name__ == "__main__":
    main()
