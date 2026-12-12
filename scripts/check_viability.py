"""Diagnostic reachability (viability) test for TCLG v1.1 (strictly at p_abiotic = 0.0).

NOT part of the simulation engine — external scientific sanity check with two controls:
1. Positive control: single 3-mer HARV—SYNTH—BOND in sterile RAW_NUTRIENT must increase
   SYNTH (> 1) and produce >= 3 fertile daughter clusters (each containing >= 1 SYNTH).
2. Negative gas control: unbonded HARV + SYNTH (no BOND, bonds == 0) in identical conditions
   must NOT replicate SYNTH (max SYNTH <= 1) and must decay.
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
    CLEAVE,
    HARV,
    RAW_NUTRIENT,
    STORE,
    SYNTH,
    WIRE,
    LatticeState,
    PhysicsParams,
    step_lattice,
)


def count_fertile_components(matter: np.ndarray, bonds: np.ndarray) -> tuple[int, int]:
    """Return (total bonded components >=2, fertile components >=2 containing >=1 SYNTH)."""
    h, w = bonds.shape
    visited = np.zeros((h, w), dtype=bool)
    dirs = ((-1, 0, BOND_N), (0, 1, BOND_E), (1, 0, BOND_S), (0, -1, BOND_W))
    tot = 0
    fertile = 0
    for y in range(h):
        for x in range(w):
            if visited[y, x] or bonds[y, x] == 0:
                continue
            q = deque([(y, x)])
            visited[y, x] = True
            sz = 0
            has_syn = False
            while q:
                cy, cx = q.popleft()
                sz += 1
                if matter[cy, cx] == SYNTH:
                    has_syn = True
                b = int(bonds[cy, cx])
                for dy, dx, bit in dirs:
                    if b & bit:
                        ny, nx = (cy + dy) % h, (cx + dx) % w
                        if not visited[ny, nx]:
                            visited[ny, nx] = True
                            q.append((ny, nx))
            if sz >= 2:
                tot += 1
                if has_syn:
                    fertile += 1
    return tot, fertile


def main() -> None:
    batch, h, w = 8, 32, 32
    rng = np.random.default_rng(42)
    params = PhysicsParams(
        temperature=0.004,
        energy_inflow=0.5,
        bg_inflow_ratio=0.0,
        p_diss=0.02,
        p_abiotic=0.0,
        affinity_bias=0.6,
    )

    # --- 1. Positive control: 4 worlds with 3-mer HARV—SYNTH—BOND ---
    # --- 2. Negative gas control: 4 worlds with unbonded HARV + SYNTH ---
    matter = np.zeros((batch, h, w), dtype=np.uint8)
    matter[rng.random((batch, h, w)) < 0.55] = RAW_NUTRIENT
    bonds = np.zeros((batch, h, w), dtype=np.uint8)
    energy = np.zeros((batch, h, w), dtype=np.uint8)
    meta = np.zeros((batch, h, w), dtype=np.uint8)

    y0, x0 = 16, 15
    for b in range(4):
        # Bonded 3-mer: HARV — SYNTH — BOND
        matter[b, y0, x0] = HARV
        matter[b, y0, x0 + 1] = SYNTH
        matter[b, y0, x0 + 2] = BOND
        bonds[b, y0, x0] = BOND_E
        bonds[b, y0, x0 + 1] = BOND_W | BOND_E
        bonds[b, y0, x0 + 2] = BOND_W

    for b in range(4, 8):
        # Unbonded gas control: HARV + SYNTH (no BOND, zero bonds)
        matter[b, y0, x0] = HARV
        matter[b, y0, x0 + 1] = SYNTH

    state = LatticeState(
        matter=matter,
        bonds=bonds,
        energy=energy,
        meta=meta,
        e_field=np.ones((h, w), dtype=np.float32),
        step=0,
    )

    print("Step | POS(3-mer): max_mon max_syn max_fertile | NEG(gas): max_mon max_syn")
    pos_peak_syn = 1
    pos_peak_fertile = 1
    neg_peak_syn = 1

    for t in range(1, 1201):
        step_lattice(state, params, seed=2026)
        if t % 200 == 0 or t == 1:
            pos_mon = [int(np.sum(state.matter[b] >= 2)) for b in range(4)]
            pos_syn = [int(np.sum(state.matter[b] == SYNTH)) for b in range(4)]
            pos_fert = [count_fertile_components(state.matter[b], state.bonds[b])[1] for b in range(4)]

            neg_mon = [int(np.sum(state.matter[b] >= 2)) for b in range(4, 8)]
            neg_syn = [int(np.sum(state.matter[b] == SYNTH)) for b in range(4, 8)]

            pos_peak_syn = max(pos_peak_syn, max(pos_syn))
            pos_peak_fertile = max(pos_peak_fertile, max(pos_fert))
            neg_peak_syn = max(neg_peak_syn, max(neg_syn))

            print(
                f"{t:4d} | {max(pos_mon):19d} {max(pos_syn):7d} {max(pos_fert):11d} | "
                f"{max(neg_mon):17d} {max(neg_syn):7d}"
            )

    neg_final_syn = max(int(np.sum(state.matter[b] == SYNTH)) for b in range(4, 8))
    print(
        f"\nSummary: POS peak_SYNTH={pos_peak_syn}, peak_fertile_clusters={pos_peak_fertile} | "
        f"NEG peak_SYNTH={neg_peak_syn}, final_SYNTH={neg_final_syn}"
    )

    assert pos_peak_syn > 1, f"Positive 3-mer failed to replicate SYNTH: {pos_peak_syn}"
    assert pos_peak_fertile >= 3, f"Positive 3-mer failed to produce >=3 fertile clusters: {pos_peak_fertile}"
    assert neg_peak_syn <= 1, f"Negative gas control replicated SYNTH (cheating/leakage!): {neg_peak_syn}"
    print("VIABILITY v1.1/v1.2 AUTOTROPH PASSED!")

    # --- 3. Dark Heterotroph (Predator) Control: CLEAVE—SYNTH—BOND in 100% DARKNESS ---
    print("\n=== Dark Predator Viability Test (energy_inflow=0.0, zero HARV, zero sunlight) ===")
    d_batch, dh, dw = 4, 24, 24
    d_rng = np.random.default_rng(10101)
    dm = np.zeros((d_batch, dh, dw), dtype=np.uint8)
    db = np.zeros((d_batch, dh, dw), dtype=np.uint8)
    de = np.zeros((d_batch, dh, dw), dtype=np.uint8)
    dme = np.zeros((d_batch, dh, dw), dtype=np.uint8)

    # Populate pitch-black lattice with 45% inert prey (WIRE) and 15% RAW_NUTRIENT (zero HARV!)
    u = d_rng.random((d_batch, dh, dw))
    dm[u < 0.45] = WIRE
    dm[(u >= 0.45) & (u < 0.60)] = RAW_NUTRIENT

    # Place 3-mer predator CLEAVE—SYNTH—BOND with initial energy=4
    py, px = 12, 11
    for b in range(d_batch):
        dm[b, py, px] = CLEAVE
        dm[b, py, px + 1] = SYNTH
        dm[b, py, px + 2] = BOND
        db[b, py, px] = BOND_E
        db[b, py, px + 1] = BOND_W | BOND_E
        db[b, py, px + 2] = BOND_W
        de[b, py, px : px + 3] = 4

    d_state = LatticeState(dm, db, de, dme, np.zeros((dh, dw), dtype=np.float32), 0)
    d_params = PhysicsParams(
        temperature=0.002,
        energy_inflow=0.0,   # 100% DARKNESS!
        bg_inflow_ratio=0.0,
        p_diss=0.02,
        p_abiotic=0.0,
        affinity_bias=0.6,
    )
    init_prey = [int(np.sum(d_state.matter[b] == WIRE)) for b in range(d_batch)]
    peak_pred = 3
    peak_pred_syn = 1
    peak_pred_clv = 1
    for t in range(1, 601):
        step_lattice(d_state, d_params, seed=9090)
        if t % 150 == 0:
            preds = [int(np.sum((d_state.matter[b] == CLEAVE) | (d_state.matter[b] == SYNTH) | (d_state.matter[b] == BOND))) for b in range(d_batch)]
            syns = [int(np.sum(d_state.matter[b] == SYNTH)) for b in range(d_batch)]
            clvs = [int(np.sum(d_state.matter[b] == CLEAVE)) for b in range(d_batch)]
            preys = [int(np.sum(d_state.matter[b] == WIRE)) for b in range(d_batch)]
            esum = [int(np.sum(d_state.energy[b])) for b in range(d_batch)]
            peak_pred = max(peak_pred, max(preds))
            peak_pred_syn = max(peak_pred_syn, max(syns))
            peak_pred_clv = max(peak_pred_clv, max(clvs))
            print(
                f"  dark step={t:3d}: max_pred(C+S+B)={max(preds):2d} (C={max(clvs)}, S={max(syns)}) | "
                f"prey_eaten={max(ip - pr for ip, pr in zip(init_prey, preys)):3d} | max_E={max(esum):3d}"
            )

    eaten = max(ip - int(np.sum(d_state.matter[b] == WIRE)) for b, ip in enumerate(init_prey))
    assert eaten >= 20, f"Dark predator failed to digest prey: eaten={eaten}"
    assert peak_pred >= 6, f"Dark predator failed to grow predator monomers in darkness: {peak_pred}"
    print(f"DARK PREDATOR VIABILITY PASSED: digested {eaten} prey monomers and grew predator cells 3 -> {peak_pred} in 100% darkness!")

    # --- 4. STORE Night-Survival Advantage Test (day_period = 1200, bg_inflow_ratio = 0.0) ---
    print("\n=== STORE Night-Survival Test (day_period=1200, E_max_std=6 vs STORE E_max=15) ===")
    s_batch, sh, sw = 8, 24, 24  # 0..3: HARV-STORE-SYNTH-BOND, 4..7: HARV-SYNTH-BOND (no STORE)
    s_rng = np.random.default_rng(70707)
    sm = np.zeros((s_batch, sh, sw), dtype=np.uint8)
    sm[s_rng.random((s_batch, sh, sw)) < 0.55] = RAW_NUTRIENT
    sb = np.zeros((s_batch, sh, sw), dtype=np.uint8)
    se = np.zeros((s_batch, sh, sw), dtype=np.uint8)
    sme = np.zeros((s_batch, sh, sw), dtype=np.uint8)

    for b in range(4):
        # HARV - STORE - SYNTH - BOND
        sm[b, 12, 10] = HARV; sm[b, 12, 11] = STORE; sm[b, 12, 12] = SYNTH; sm[b, 12, 13] = BOND
        sb[b, 12, 10] = BOND_E
        sb[b, 12, 11] = BOND_W | BOND_E
        sb[b, 12, 12] = BOND_W | BOND_E
        sb[b, 12, 13] = BOND_W
    for b in range(4, 8):
        # HARV - SYNTH - BOND (no STORE)
        sm[b, 12, 10] = HARV; sm[b, 12, 11] = SYNTH; sm[b, 12, 12] = BOND
        sb[b, 12, 10] = BOND_E
        sb[b, 12, 11] = BOND_W | BOND_E
        sb[b, 12, 12] = BOND_W

    s_state = LatticeState(sm, sb, se, sme, np.ones((sh, sw), dtype=np.float32), 0)
    s_params = PhysicsParams(
        temperature=0.002,
        energy_inflow=0.9,
        bg_inflow_ratio=0.0,
        p_diss=0.04,
        p_abiotic=0.0,
        day_period=1200,  # 600 day, 600 night
        affinity_bias=0.6,
    )
    night_e_with_store = []
    night_e_no_store = []
    night_mon_gain_store = 0
    night_mon_gain_no = 0
    for t in range(1, 1201):
        prev_mon = np.sum(s_state.matter >= 2, axis=(1, 2))
        step_lattice(s_state, s_params, seed=3333)
        curr_mon = np.sum(s_state.matter >= 2, axis=(1, 2))
        # Night phase: steps 601..1200 (after 150 steps into night, standard E_max=6 is depleted!)
        if t >= 750:
            night_e_with_store.append(float(np.mean(np.sum(s_state.energy[:4], axis=(1, 2)))))
            night_e_no_store.append(float(np.mean(np.sum(s_state.energy[4:], axis=(1, 2)))))
            night_mon_gain_store += int(np.sum(np.maximum(0, curr_mon[:4] - prev_mon[:4])))
            night_mon_gain_no += int(np.sum(np.maximum(0, curr_mon[4:] - prev_mon[4:])))

    mean_e_st = float(np.mean(night_e_with_store))
    mean_e_no = float(np.mean(night_e_no_store))
    print(
        f"  Deep night (steps 750..1200): WITH STORE mean_E={mean_e_st:.2f}, night_synth_gains={night_mon_gain_store} | "
        f"NO STORE mean_E={mean_e_no:.2f}, night_synth_gains={night_mon_gain_no}"
    )
    assert mean_e_st > mean_e_no, f"STORE failed to retain more nocturnal energy: {mean_e_st} <= {mean_e_no}"
    print("STORE NIGHT-SURVIVAL ADVANTAGE PASSED!")

    # --- 5. Sequence Fidelity A/B Test (v1.3 template_mode=0 vs v1.4 template_mode=1) ---
    print("\n=== Sequence Fidelity A/B Test (10 seeds x 1500 steps, HARV-STORE-SYNTH-BOND, p_abiotic=0, bg=0) ===")
    for passenger_name, passenger_id in [("STORE", STORE), ("WIRE", WIRE)]:
        res_mode = {}
        for tmode in (0, 1):
            fb_batch, fh, fw = 10, 24, 24
            f_rng = np.random.default_rng(14141)
            fm = np.zeros((fb_batch, fh, fw), dtype=np.uint8)
            fm[f_rng.random((fb_batch, fh, fw)) < 0.50] = RAW_NUTRIENT
            fb = np.zeros((fb_batch, fh, fw), dtype=np.uint8)
            fe = np.zeros((fb_batch, fh, fw), dtype=np.uint8)
            fme = np.zeros((fb_batch, fh, fw), dtype=np.uint8)

            for b in range(fb_batch):
                # 4-mer: HARV - PASSENGER - SYNTH - BOND
                fm[b, 12, 10] = HARV; fm[b, 12, 11] = passenger_id; fm[b, 12, 12] = SYNTH; fm[b, 12, 13] = BOND
                fb[b, 12, 10] = BOND_E
                fb[b, 12, 11] = BOND_W | BOND_E
                fb[b, 12, 12] = BOND_W | BOND_E
                fb[b, 12, 13] = BOND_W
                fe[b, 12, 10:14] = 5

            f_state = LatticeState(fm, fb, fe, fme, np.ones((fh, fw), dtype=np.float32), 0)
            f_params = PhysicsParams(
                temperature=0.003,
                energy_inflow=0.90,
                bg_inflow_ratio=0.0,
                p_diss=0.04,
                p_abiotic=0.0,
                affinity_bias=0.6,
                template_mode=tmode,
                p_unzip=0.02,
            )
            for _ in range(1500):
                step_lattice(f_state, f_params, seed=7714)

            # Measure passenger fraction and bonded pairs (PASSENGER-SYNTH or HARV-PASSENGER)
            p_fracs = []
            pair_cnts = []
            for b in range(fb_batch):
                mb = f_state.matter[b]; bb = f_state.bonds[b]
                n_mon = int(np.sum(mb >= 2))
                n_pas = int(np.sum(mb == passenger_id))
                p_fracs.append(n_pas / max(1, n_mon))
                # Count covalent bonds linking passenger to HARV or SYNTH
                is_p = mb == passenger_id
                e_nbr = np.roll(mb, -1, axis=1)
                s_nbr = np.roll(mb, -1, axis=0)
                he = is_p & ((bb & BOND_E) != 0) & ((e_nbr == HARV) | (e_nbr == SYNTH))
                hs = is_p & ((bb & BOND_S) != 0) & ((s_nbr == HARV) | (s_nbr == SYNTH))
                re = ((mb == HARV) | (mb == SYNTH)) & ((bb & BOND_E) != 0) & (e_nbr == passenger_id)
                rs = ((mb == HARV) | (mb == SYNTH)) & ((bb & BOND_S) != 0) & (s_nbr == passenger_id)
                pair_cnts.append(int(np.sum(he) + np.sum(hs) + np.sum(re) + np.sum(rs)))
            res_mode[tmode] = (float(np.mean(p_fracs)), float(np.mean(pair_cnts)))
        print(
            f"  {passenger_name}: mode=0 (v1.3) frac={100*res_mode[0][0]:5.2f}%, pairs={res_mode[0][1]:5.2f} | "
            f"mode=1 (v1.4) frac={100*res_mode[1][0]:5.2f}%, pairs={res_mode[1][1]:5.2f}"
        )


if __name__ == "__main__":
    main()
