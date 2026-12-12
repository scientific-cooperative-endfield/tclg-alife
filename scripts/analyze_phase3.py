"""Local Termux blind analysis for Phase 3:
1. 1M-step deep run summary & synth_born_exact vs synth_born_err audit.
2. Automatic Transplantation Test & Heritability analysis.
3. Bedau-Packard Evolutionary Activity vs 10x Fair Neutral Shadow (D4-canonical hashes, size 3..16).
4. Ecological Role Cascade (Autotrophs vs Parasites vs MEMB enclosures vs Structural Gel).
"""

from __future__ import annotations

from collections import Counter, defaultdict, deque
import json
import math
from pathlib import Path
import numpy as np

BOND_N = 1
BOND_E = 2
BOND_S = 4
BOND_W = 8

MONOMER_NAMES = {
    2: "MEMB", 3: "ANCH", 4: "HARV", 5: "WIRE", 6: "STOR", 7: "SYNT",
    8: "BOND", 9: "CLVE", 10: "PMPM", 11: "PMPE", 12: "IFEQ", 13: "SPLT",
    14: "TURN", 15: "GATE",
}


def _rot90_bond(b: int) -> int:
    # (y, x) -> (x, -y): N(1)->E(2), E(2)->S(4), S(4)->W(8), W(8)->N(1)
    return ((b & 7) << 1) | ((b & 8) >> 3)


def _flipx_bond(b: int) -> int:
    # (y, x) -> (y, -x): swap E(2) and W(8), keep N(1) and S(4)
    return (b & 5) | ((b & 2) << 2) | ((b & 8) >> 2)


def canonical_d4_hash(cells: list[tuple[int, int, int, int]]) -> int:
    """D4-invariant canonical hash for a connected polymer component.
    cells: list of (ry, rx, matter, bonds).
    """
    best = None
    cur = cells
    for flip in range(2):
        for _ in range(4):
            min_y = min(c[0] for c in cur)
            min_x = min(c[1] for c in cur)
            norm = tuple(sorted((c[0] - min_y, c[1] - min_x, c[2], c[3]) for c in cur))
            if best is None or norm < best:
                best = norm
            # Rotate 90 deg CW: (y, x) -> (x, -y)
            cur = [(c[1], -c[0], c[2], _rot90_bond(c[3])) for c in cur]
        if flip == 0:
            # Reflect horizontally: (y, x) -> (y, -x)
            cur = [(c[0], -c[1], c[2], _flipx_bond(c[3])) for c in cells]
    return hash(best)


def extract_canonical_motifs(matter_2d: np.ndarray, bonds_2d: np.ndarray, min_sz: int = 3, max_sz: int = 16) -> set[int]:
    """Extract set of unique D4-canonical hashes of connected components of size [min_sz, max_sz]."""
    h, w = matter_2d.shape
    visited = np.zeros((h, w), dtype=bool)
    dirs = ((-1, 0, BOND_N), (0, 1, BOND_E), (1, 0, BOND_S), (0, -1, BOND_W))
    motifs: set[int] = set()
    for y in range(h):
        for x in range(w):
            if visited[y, x] or bonds_2d[y, x] == 0:
                continue
            q = deque([(y, x, 0, 0)])
            visited[y, x] = True
            cells = []
            while q:
                cy, cx, ry, rx = q.popleft()
                bv = int(bonds_2d[cy, cx])
                cells.append((ry, rx, int(matter_2d[cy, cx]), bv))
                for dy, dx, bit in dirs:
                    if bv & bit:
                        ny, nx = (cy + dy) % h, (cx + dx) % w
                        if not visited[ny, nx]:
                            visited[ny, nx] = True
                            q.append((ny, nx, ry + dy, rx + dx))
            if min_sz <= len(cells) <= max_sz:
                motifs.add(canonical_d4_hash(cells))
    return motifs


def run_bedau_packard(slice_sets: list[set[int]], n_shadows: int = 10, a_star: int = 5) -> dict:
    """Compute Bedau-Packard evolutionary activity vs fair Neutral Shadow."""
    T = len(slice_sets)
    active_ages: dict[int, int] = {}
    real_mean_a = np.zeros(T, dtype=np.float64)
    real_cum_a = np.zeros(T, dtype=np.float64)
    real_a_new = np.zeros(T, dtype=np.float64)
    real_div = np.zeros(T, dtype=np.int64)
    real_lifetimes: list[int] = []

    emp_surv = np.zeros(T, dtype=np.int64)
    emp_born = np.zeros(T, dtype=np.int64)

    for t in range(T):
        curr = slice_sets[t]
        prev_keys = set(active_ages.keys())
        survived = curr & prev_keys
        extinct = prev_keys - curr
        born = curr - prev_keys

        emp_surv[t] = len(survived)
        emp_born[t] = len(born)

        for k in extinct:
            real_lifetimes.append(active_ages.pop(k))
        new_cross = 0
        for k in survived:
            active_ages[k] += 1
            if active_ages[k] == a_star:
                new_cross += 1
        for k in born:
            active_ages[k] = 1
            if a_star == 1:
                new_cross += 1

        real_div[t] = len(active_ages)
        if active_ages:
            tot = sum(active_ages.values())
            real_cum_a[t] = tot
            real_mean_a[t] = tot / len(active_ages)
        real_a_new[t] = new_cross

    # Include still-alive lifetimes at end
    real_lifetimes_all = real_lifetimes + list(active_ages.values())

    # Fair Neutral Shadow (10 replicates, exact empirical survival & birth counts, uniform random death)
    rng = np.random.default_rng(424242)
    sh_mean_a = np.zeros((n_shadows, T), dtype=np.float64)
    sh_a_new = np.zeros((n_shadows, T), dtype=np.float64)
    sh_lifetimes_all: list[int] = []

    for s in range(n_shadows):
        sh_ages: list[int] = []
        for t in range(T):
            n_prev = len(sh_ages)
            n_surv = min(int(emp_surv[t]), n_prev)
            n_born = int(emp_born[t])
            if n_prev > 0:
                if n_surv == n_prev:
                    surv_idx = np.arange(n_prev)
                    dead_idx = np.empty(0, dtype=np.int64)
                elif n_surv == 0:
                    surv_idx = np.empty(0, dtype=np.int64)
                    dead_idx = np.arange(n_prev)
                else:
                    perm = rng.permutation(n_prev)
                    surv_idx = perm[:n_surv]
                    dead_idx = perm[n_surv:]
                for idx in dead_idx:
                    sh_lifetimes_all.append(sh_ages[int(idx)])
                new_ages = []
                cross = 0
                for idx in surv_idx:
                    a = sh_ages[int(idx)] + 1
                    new_ages.append(a)
                    if a == a_star:
                        cross += 1
                sh_ages = new_ages
            else:
                cross = 0
            if n_born > 0:
                sh_ages.extend([1] * n_born)
                if a_star == 1:
                    cross += n_born
            if sh_ages:
                sh_mean_a[s, t] = sum(sh_ages) / len(sh_ages)
            sh_a_new[s, t] = cross
        sh_lifetimes_all.extend(sh_ages)

    # Steady-state comparison over second half (slices 100..199)
    half = T // 2
    r_late = float(np.mean(real_mean_a[half:]))
    s_late_per_rep = np.mean(sh_mean_a[:, half:], axis=1)
    s_late_mu = float(np.mean(s_late_per_rep))
    s_late_sd = float(np.std(s_late_per_rep, ddof=1)) if n_shadows > 1 else 0.0
    z_score = (r_late - s_late_mu) / max(1e-9, s_late_sd)

    r_anew_late = float(np.mean(real_a_new[half:]))
    s_anew_late = float(np.mean(sh_a_new[:, half:]))

    return {
        "mean_div_late": float(np.mean(real_div[half:])),
        "real_mean_a_late": r_late,
        "shadow_mean_a_late": s_late_mu,
        "shadow_sd_late": s_late_sd,
        "delta_a_late": r_late - s_late_mu,
        "z_score": z_score,
        "real_a_new_late": r_anew_late,
        "shadow_a_new_late": s_anew_late,
        "real_life_p50": float(np.percentile(real_lifetimes_all, 50)) if real_lifetimes_all else 0.0,
        "real_life_p95": float(np.percentile(real_lifetimes_all, 95)) if real_lifetimes_all else 0.0,
        "real_life_max": int(max(real_lifetimes_all)) if real_lifetimes_all else 0,
        "shadow_life_p50": float(np.percentile(sh_lifetimes_all, 50)) if sh_lifetimes_all else 0.0,
        "shadow_life_p95": float(np.percentile(sh_lifetimes_all, 95)) if sh_lifetimes_all else 0.0,
        "shadow_life_max": int(max(sh_lifetimes_all)) if sh_lifetimes_all else 0,
        "real_mean_a_curve": real_mean_a.tolist(),
        "shadow_mean_a_curve": np.mean(sh_mean_a, axis=0).tolist(),
        "shadow_sd_curve": np.std(sh_mean_a, axis=0).tolist(),
    }


def analyze_ecological_roles(matter_2d: np.ndarray, bonds_2d: np.ndarray) -> dict:
    """Classify polymers of size >= 4 into functional niches."""
    h, w = matter_2d.shape
    visited = np.zeros((h, w), dtype=bool)
    dirs = ((-1, 0, BOND_N), (0, 1, BOND_E), (1, 0, BOND_S), (0, -1, BOND_W))
    autotrophs = 0
    parasites = 0
    memb_rich = 0
    memb_loops = 0
    pure_gel = 0
    total = 0
    vecs = []

    for y in range(h):
        for x in range(w):
            if visited[y, x] or bonds_2d[y, x] == 0:
                continue
            q = deque([(y, x)])
            visited[y, x] = True
            types = []
            deg_sum = 0
            memb_deg2 = 0
            while q:
                cy, cx = q.popleft()
                mv = int(matter_2d[cy, cx])
                bv = int(bonds_2d[cy, cx])
                types.append(mv)
                deg = bin(bv).count("1")
                deg_sum += deg
                if mv == 2 and deg == 2:
                    memb_deg2 += 1
                for dy, dx, bit in dirs:
                    if bv & bit:
                        ny, nx = (cy + dy) % h, (cx + dx) % w
                        if not visited[ny, nx]:
                            visited[ny, nx] = True
                            q.append((ny, nx))
            sz = len(types)
            if sz < 4:
                continue
            total += 1
            c = Counter(types)
            has_harv = c[4] > 0
            has_syn_or_clv = (c[7] > 0) or (c[9] > 0)
            m_frac = c[2] / sz
            if m_frac >= 0.30:
                memb_rich += 1
            # Closed MEMB loop: all cells MEMB with deg==2 (or >=4 MEMB forming a cycle)
            if memb_deg2 >= 4 and (deg_sum // 2) >= sz:
                memb_loops += 1
            if has_harv:
                autotrophs += 1
            elif has_syn_or_clv:
                parasites += 1
            else:
                pure_gel += 1
            v = np.array([c[t_id] / sz for t_id in range(2, 16)], dtype=np.float64)
            vecs.append(v)

    mean_cos_dist = 0.0
    if len(vecs) >= 2:
        mat = np.stack(vecs)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        u = mat / norms
        sim = u @ u.T
        n = len(vecs)
        mean_cos_dist = float(1.0 - (np.sum(sim) - n) / (n * (n - 1)))

    return {
        "n_poly_ge4": total,
        "autotrophs": autotrophs,
        "parasites": parasites,
        "pure_gel": pure_gel,
        "memb_rich": memb_rich,
        "memb_loops": memb_loops,
        "mean_cos_dist": round(mean_cos_dist, 4),
    }


def main() -> None:
    base = Path("runs/phase3")
    telem_path = base / "phase3_telemetry.jsonl"
    slices_path = base / "phase3_slices_0_7.npz"
    final_path = base / "phase3_final.npz"
    trans_path = base / "phase3_transplants.json"

    # 1. Deep Run Telemetry
    by_slot: dict[int, list[dict]] = defaultdict(list)
    with telem_path.open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            by_slot[int(r["slot"])].append(r)

    print("=" * 124)
    print("1. PHASE 3 DEEP RUN (1,000,000 steps, B=16, 128x128) — Late steady-state (last 200k steps) + Total SYNTH origin")
    print(
        f"{'Sl':>2s} {'Label':<14s} {'T':>6s} {'Inf':>4s} {'Abio':>5s} | "
        f"{'Mon':>5s} {'Bnd':>5s} {'Syn':>4s} {'Cl4':>4s} {'MaxC':>4s} {'H_t':>4s} | "
        f"{'Tot_fSyn':>9s} {'Exact':>7s} {'Err':>7s} {'Exact%':>6s} | {'fBnd/5k':>7s} {'fClv/5k':>7s}"
    )
    print("-" * 124)
    slot_labels = {}
    for s in range(16):
        rows = sorted(by_slot[s], key=lambda r: r["step"])
        late = [r for r in rows if r["step"] > 800_000]
        r0 = rows[0]
        slot_labels[s] = r0["label"]
        tot_fs = sum(r["flux_synth"] for r in rows)
        tot_ex = sum(r["synth_born_exact"] for r in rows)
        tot_er = sum(r["synth_born_err"] for r in rows)
        ex_pct = 100.0 * tot_ex / max(1, tot_ex + tot_er)
        print(
            f"{s:2d} {r0['label']:<14s} {r0['temperature']:6.4f} {r0['energy_inflow']:4.2f} {r0['p_abiotic']:5.0e} | "
            f"{np.mean([r['monomer_count'] for r in late]):5.0f} "
            f"{np.mean([r['bond_count'] for r in late]):5.0f} "
            f"{np.mean([r['synth_count'] for r in late]):4.1f} "
            f"{np.mean([r['n_clusters_ge_4'] for r in late]):4.0f} "
            f"{np.mean([r['max_cluster_size'] for r in late]):4.0f} "
            f"{np.mean([r['bonded_type_entropy'] for r in late]):4.2f} | "
            f"{tot_fs:9d} {tot_ex:7d} {tot_er:7d} {ex_pct:5.1f}% | "
            f"{np.mean([r['flux_bond'] for r in late]):7.0f} "
            f"{np.mean([r['flux_cleave'] for r in late]):7.0f}"
        )

    # 2. Transplantation Test
    print("\n" + "=" * 124)
    print("2. AUTOMATIC TRANSPLANTATION TEST (p_abiotic=0.0, 50,000 steps in sterile 43% RAW_NUTRIENT)")
    tdata = json.loads(trans_path.read_text(encoding="utf-8"))
    jmeta = tdata["jobs_meta"]
    hist = tdata["history"]
    h_end = hist[-1]["jobs"]
    h_20k = [h for h in hist if h["step"] == 20_000][0]["jobs"]

    # Accumulate total flux across all intervals
    tot_flux = defaultdict(lambda: [0, 0, 0, 0, 0])
    for snap in hist[1:]:
        for j in snap["jobs"]:
            jid = j["job_id"]
            tot_flux[jid][0] += j["flux_synth"]
            tot_flux[jid][1] += j["flux_bond"]
            tot_flux[jid][2] += j["flux_cleave"]
            tot_flux[jid][3] += j["synth_born_exact"]
            tot_flux[jid][4] += j["synth_born_err"]

    print(
        f"{'J#':>2s} {'Group':<24s} {'Donor':<14s} {'Sz0':>3s} {'Sy0':>3s} | "
        f"{'Mon50k':>6s} {'Bnd50k':>6s} {'Sy50k':>5s} {'Cl2':>3s} {'Cl4':>3s} {'MaxC':>4s} | "
        f"{'fSyn':>6s} {'Ex':>4s} {'Er':>4s} | {'PASS?':>5s}"
    )
    print("-" * 124)
    for m in jmeta:
        jid = m["job_id"]
        e = h_end[jid]
        fl = tot_flux[jid]
        passed = (e["n_cl_ge_2"] >= 3) and (e["synth"] > m["init_synth"]) and (e["monomers"] > m["init_size"] * 2)
        print(
            f"{jid:2d} {m['group']:<24s} {m['donor_label']:<14s} {m['init_size']:3d} {m['init_synth']:3d} | "
            f"{e['monomers']:6d} {e['bonds']:6d} {e['synth']:5d} {e['n_cl_ge_2']:3d} {e['n_cl_ge_4']:3d} {e['max_cl']:4d} | "
            f"{fl[0]:6d} {fl[3]:4d} {fl[4]:4d} | {'YES' if passed else 'NO':>5s}"
        )

    # Heritability comparison
    ha = [m["job_id"] for m in jmeta if m["group"] == "HERITABILITY_A_HIGH_MEMB"]
    hb = [m["job_id"] for m in jmeta if m["group"] == "HERITABILITY_B_LOW_MEMB"]
    if ha and hb:
        print("\n--- Heritability Check (identical sterile env: T=0.0025, inf=0.85, aff=0.6, p_abiotic=0.0) ---")
        for step_lbl, snap_jobs in [("step=20k", h_20k), ("step=50k", h_end)]:
            for grp_name, ids in [("Donor A (High MEMB)", ha), ("Donor B (Low MEMB) ", hb)]:
                mons = [snap_jobs[i]["monomers"] for i in ids]
                memb_f = [snap_jobs[i]["type_counts"][0] / max(1, snap_jobs[i]["monomers"]) for i in ids]
                anch_f = [snap_jobs[i]["type_counts"][1] / max(1, snap_jobs[i]["monomers"]) for i in ids]
                harv_f = [snap_jobs[i]["type_counts"][2] / max(1, snap_jobs[i]["monomers"]) for i in ids]
                bond_f = [snap_jobs[i]["type_counts"][6] / max(1, snap_jobs[i]["monomers"]) for i in ids]
                print(
                    f"  {step_lbl} {grp_name}: mean_mon={np.mean(mons):6.1f} | "
                    f"MEMB={100*np.mean(memb_f):5.1f}±{100*np.std(memb_f):4.1f}% | "
                    f"ANCH={100*np.mean(anch_f):5.1f}±{100*np.std(anch_f):4.1f}% | "
                    f"HARV={100*np.mean(harv_f):5.1f}% | BOND={100*np.mean(bond_f):5.1f}%"
                )

    # 3. Bedau-Packard vs Fair Neutral Shadow (slots 0..7)
    print("\n" + "=" * 124)
    print("3. BEDAU-PACKARD EVOLUTIONARY ACTIVITY vs 10x FAIR NEUTRAL SHADOW (200 slices, motifs size 3..16, D4-canonical)")
    sl_data = np.load(slices_path)
    sm = sl_data["matter"]  # (200, 8, 128, 128)
    sb = sl_data["bonds"]

    bp_results = {}
    print(
        f"{'Sl':>2s} {'Label':<14s} | {'Div':>5s} | {'a_real':>7s} {'a_shad':>7s} {'dA':>7s} {'Z-scr':>7s} | "
        f"{'Anew_R':>6s} {'Anew_S':>6s} | {'Life50/95/Max (Real vs Shad)':<30s}"
    )
    print("-" * 124)
    for slot in range(8):
        sets = [extract_canonical_motifs(sm[t, slot], sb[t, slot], 3, 16) for t in range(sm.shape[0])]
        res = run_bedau_packard(sets, n_shadows=10, a_star=5)
        bp_results[slot] = res
        life_str = (
            f"{res['real_life_p50']:.0f}/{res['real_life_p95']:.0f}/{res['real_life_max']:d} vs "
            f"{res['shadow_life_p50']:.0f}/{res['shadow_life_p95']:.0f}/{res['shadow_life_max']:d}"
        )
        print(
            f"{slot:2d} {slot_labels[slot]:<14s} | {res['mean_div_late']:5.1f} | "
            f"{res['real_mean_a_late']:7.2f} {res['shadow_mean_a_late']:7.2f} "
            f"{res['delta_a_late']:+7.2f} {res['z_score']:+7.2f} | "
            f"{res['real_a_new_late']:6.2f} {res['shadow_a_new_late']:6.2f} | {life_str:<30s}"
        )

    # Save BP JSON for optional plotting
    (base / "phase3_bp_results.json").write_text(json.dumps(bp_results), encoding="utf-8")

    # 4. Ecological Role Cascade (at final step 1.25M)
    print("\n" + "=" * 124)
    print("4. ECOLOGICAL ROLE CASCADE (Polymers size >= 4 at final step)")
    fdata = np.load(final_path)
    fm, fb = fdata["matter"], fdata["bonds"]
    print(f"{'Sl':>2s} {'Label':<14s} | {'Poly>=4':>7s} {'Autotr':>6s} {'Parasi':>6s} {'PurGel':>6s} {'MEMB>=30%':>9s} {'MEMB_Loop':>9s} {'CosDist':>7s}")
    print("-" * 124)
    for slot in range(8):
        eco = analyze_ecological_roles(fm[slot], fb[slot])
        print(
            f"{slot:2d} {slot_labels[slot]:<14s} | {eco['n_poly_ge4']:7d} {eco['autotrophs']:6d} "
            f"{eco['parasites']:6d} {eco['pure_gel']:6d} {eco['memb_rich']:9d} "
            f"{eco['memb_loops']:9d} {eco['mean_cos_dist']:7.4f}"
        )


if __name__ == "__main__":
    main()
