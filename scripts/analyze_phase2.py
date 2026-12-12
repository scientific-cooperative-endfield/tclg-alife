"""Local Termux analysis & ASCII phase-map generator for Phase 2 sweep.

Reads runs/phase2/phase2_telemetry.jsonl and runs/phase2/phase2_final.npz,
classifies all 64 worlds into:
  - DEAD    (Вымирание / Gas-Dead)
  - GAS     (Несвязанный газ)
  - CRYSTAL (Мёртвый кристалл)
  - EDGE    (Кандидат на кромку хаоса)
Prints ASCII phase diagrams in (temperature, energy_inflow) for each
(p_abiotic, affinity_bias) slice, and outputs the Top-6 candidate table.
"""

from __future__ import annotations

from collections import defaultdict
import json
import math
from pathlib import Path
import numpy as np

TEMPERATURES = [0.001, 0.0025, 0.005, 0.010]
INFLOWS = [0.08, 0.20, 0.45, 0.85]
AFFINITIES = [0.0, 0.6]
ABIOTICS = [0.0, 2e-5]

MONOMER_NAMES = {
    2: "MEMB",
    3: "ANCH",
    4: "HARV",
    5: "WIRE",
    6: "STOR",
    7: "SYNT",
    8: "BOND",
    9: "CLVE",
    10: "PMPM",
    11: "PMPE",
    12: "IFEQ",
    13: "SPLT",
    14: "TURN",
    15: "GATE",
}


def classify_world(w: dict) -> str:
    mon = w["monomer_count"]
    bnd = w["bond_count"]
    bf = w["bonded_monomer_fraction"]
    ent = w["bonded_type_entropy"]
    fs = w["flux_synth"]
    cl4 = w["n_clusters_ge_4"]

    if mon < 30 or (bnd < 15 and fs < 20):
        return "DEAD"
    if bf < 0.15:
        return "GAS"
    if fs < 20 or ent < 1.2:
        return "CRYSTAL"
    if cl4 >= 3:
        return "EDGE"
    return "CRYSTAL"


def score_candidate(w: dict) -> float:
    """Composite anti-mirage Edge-of-Chaos score (higher = better candidate for Phase 3)."""
    if w["regime"] != "EDGE":
        # Still rank non-EDGE worlds by activity for visibility
        return 0.001 * math.log1p(w["flux_synth"]) * w["bonded_type_entropy"]
    # Reward balanced polymer fraction (neither gas nor solid crystal),
    # strong catalytic turnover (synth + bond + cleave), high monomer diversity,
    # and multiple distinct clusters >= 4.
    bf = w["bonded_monomer_fraction"]
    bf_term = 1.0 - abs(bf - 0.55)  # peaks around 0.55
    flux_term = math.log1p(w["flux_synth"]) + 0.5 * math.log1p(w["flux_bond"]) + 0.5 * math.log1p(w["flux_cleave"])
    ent_term = w["bonded_type_entropy"] / math.log2(14)
    cl_term = math.log1p(w["n_clusters_ge_4"])
    # Penalize severe decay between 150k and 250k
    stab_term = min(1.0, max(0.2, w["bond_trend"]))
    return bf_term * flux_term * ent_term * cl_term * stab_term


def main() -> None:
    base = Path("runs/phase2")
    jsonl_path = base / "phase2_telemetry.jsonl"
    final_npz = base / "phase2_final.npz"

    if not jsonl_path.exists():
        raise FileNotFoundError(f"Missing {jsonl_path}")

    by_world: dict[int, list[dict]] = defaultdict(list)
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            by_world[int(rec["world_id"])].append(rec)

    summaries: list[dict] = []
    for wid in sorted(by_world.keys()):
        rows = sorted(by_world[wid], key=lambda r: r["step"])
        late = [r for r in rows if r["step"] >= 200_000]
        mid = [r for r in rows if 125_000 <= r["step"] <= 175_000]
        if not late:
            late = rows[-5:]
        if not mid:
            mid = rows[len(rows) // 2 : len(rows) // 2 + 5]

        def avg(lst: list[dict], key: str) -> float:
            return float(np.mean([r[key] for r in lst]))

        mid_bnd = avg(mid, "bond_count")
        late_bnd = avg(late, "bond_count")
        trend = (late_bnd + 1.0) / (mid_bnd + 1.0)

        w = {
            "world_id": wid,
            "temperature": rows[0]["temperature"],
            "energy_inflow": rows[0]["energy_inflow"],
            "affinity_bias": rows[0]["affinity_bias"],
            "p_abiotic": rows[0]["p_abiotic"],
            "monomer_count": avg(late, "monomer_count"),
            "bond_count": late_bnd,
            "bonded_monomer_fraction": avg(late, "bonded_monomer_fraction"),
            "n_clusters_ge_4": avg(late, "n_clusters_ge_4"),
            "max_cluster_size": avg(late, "max_cluster_size"),
            "mean_cluster_size_ge_2": avg(late, "mean_cluster_size_ge_2"),
            "bonded_type_entropy": avg(late, "bonded_type_entropy"),
            "flux_synth": avg(late, "flux_synth"),
            "flux_bond": avg(late, "flux_bond"),
            "flux_cleave": avg(late, "flux_cleave"),
            "comp_ratio": avg(late, "comp_ratio"),
            "mean_energy": avg(late, "mean_energy"),
            "bond_trend": trend,
            "final_bonds": rows[-1]["bond_count"],
            "final_monomers": rows[-1]["monomer_count"],
        }
        w["regime"] = classify_world(w)
        w["score"] = score_candidate(w)
        summaries.append(w)

    # Regime counts
    counts = defaultdict(int)
    for w in summaries:
        counts[w["regime"]] += 1
    print("=" * 96)
    print("PHASE 2 SUMMARY (steady-state mean over steps 200,000..250,000, B=64 worlds)")
    print(f"Regime distribution: {dict(counts)}")
    print("=" * 96)

    # Index by (p_abiotic, affinity_bias, temperature, energy_inflow)
    grid = {
        (w["p_abiotic"], w["affinity_bias"], w["temperature"], w["energy_inflow"]): w
        for w in summaries
    }

    for p_abio in ABIOTICS:
        for aff in AFFINITIES:
            print(f"\n--- Phase Map: p_abiotic={p_abio:.0e}, affinity_bias={aff:.1f} ---")
            header = f"{'T \\\\ inflow':>11s} | " + " | ".join(f"{inf:^19.2f}" for inf in INFLOWS)
            print(header)
            print("-" * len(header))
            for temp in TEMPERATURES:
                cells = []
                for inf in INFLOWS:
                    w = grid[(p_abio, aff, temp, inf)]
                    tag = w["regime"][:4]
                    cell = f"{tag:4s} B={int(w['bond_count']):4d} F={int(w['flux_synth']):4d}"
                    cells.append(f"{cell:^19s}")
                print(f"{temp:11.4f} | " + " | ".join(cells))

    # Effect of affinity_bias & p_abiotic summary
    print("\n--- Control Comparisons (Mean across 16 (T, inflow) points) ---")
    for p_abio in ABIOTICS:
        for aff in AFFINITIES:
            sub = [w for w in summaries if w["p_abiotic"] == p_abio and w["affinity_bias"] == aff]
            n_edge = sum(1 for w in sub if w["regime"] == "EDGE")
            print(
                f"  p_abiotic={p_abio:.0e}, aff={aff:.1f}: EDGE={n_edge:2d}/16 | "
                f"mean_bonds={np.mean([w['bond_count'] for w in sub]):6.1f} | "
                f"mean_flux_S={np.mean([w['flux_synth'] for w in sub]):7.1f} | "
                f"mean_H={np.mean([w['bonded_type_entropy'] for w in sub]):.2f}"
            )

    # Top-6 candidates table
    ranked = sorted(summaries, key=lambda w: w["score"], reverse=True)
    print("\n" + "=" * 124)
    print("TOP-10 WORLDS (Ranked by Anti-Mirage Edge-of-Chaos Score)")
    print(
        f"{'W#':>3s} {'Reg':>4s} {'T':>6s} {'Infl':>4s} {'Aff':>3s} {'Abio':>5s} | "
        f"{'Mon':>5s} {'Bnd':>5s} {'BndF':>5s} {'Cl4':>4s} {'MaxC':>4s} {'H_t':>4s} | "
        f"{'fSyn':>6s} {'fBnd':>6s} {'fClv':>5s} | {'Comp':>6s} {'Trnd':>4s} {'Score':>6s}"
    )
    print("-" * 124)
    for w in ranked[:10]:
        print(
            f"{w['world_id']:3d} {w['regime'][:4]:>4s} {w['temperature']:6.4f} {w['energy_inflow']:4.2f} "
            f"{w['affinity_bias']:3.1f} {w['p_abiotic']:5.0e} | "
            f"{w['monomer_count']:5.0f} {w['bond_count']:5.0f} {w['bonded_monomer_fraction']:5.2f} "
            f"{w['n_clusters_ge_4']:4.0f} {w['max_cluster_size']:4.0f} {w['bonded_type_entropy']:4.2f} | "
            f"{w['flux_synth']:6.0f} {w['flux_bond']:6.0f} {w['flux_cleave']:5.0f} | "
            f"{w['comp_ratio']:6.4f} {w['bond_trend']:4.2f} {w['score']:6.2f}"
        )

    # Monomer composition of Top-6 from final snapshot
    if final_npz.exists():
        data = np.load(final_npz, allow_pickle=False)
        matter = data["matter"]
        bonds = data["bonds"]
        print("\n--- Bonded Monomer Composition of Top-6 Candidates (at step 250,000) ---")
        for w in ranked[:6]:
            wid = w["world_id"]
            bm = matter[wid][bonds[wid] != 0]
            total_bm = len(bm)
            if total_bm == 0:
                print(f"  World {wid:2d}: 0 bonded monomers")
                continue
            vals, cnts = np.unique(bm, return_counts=True)
            pairs = sorted(zip(cnts, vals), reverse=True)
            top_str = ", ".join(f"{MONOMER_NAMES.get(int(v), str(v))}:{100.0*c/total_bm:.1f}%" for c, v in pairs[:7])
            print(f"  World {wid:2d} (T={w['temperature']}, inf={w['energy_inflow']}, aff={w['affinity_bias']}, abio={w['p_abiotic']:.0e}, N_bm={total_bm}): {top_str}")


if __name__ == "__main__":
    main()
