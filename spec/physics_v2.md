# Thermo-Catalytic Lattice Gas v2.0 (TCLG v2.0) — "Zero Verbs Chemistry" Specification

This document defines the exact, self-contained mathematical transition rules for **TCLG v2.0**: a "Zero Verbs" Artificial Life substrate combining **2D-folding**, **D4-invariant Lock-and-Key catalysis**, **syntrophic energy-ladder substrates**, and **H-Bond Registry template replication**, strictly obeying all 5 No-Cheating Axioms.

---

## 1. Non-Negotiable Axioms & Zero-Verbs Contract

1. **No High-Level Entities & Zero Named Verbs:** The simulation state consists solely of four uniform `(B, H, W)` `uint8` tensors (`matter`, `bonds`, `energy`, `meta`) and a static/drifting external photic field `E_field`. There are NO `Organism`, `Agent`, `Cell`, `Genome` constructs, and NO hard-coded enzyme types (`HARV`, `SYNTH`, `BOND`, `CLEAVE`, `WIRE`, `STORE`). All catalytic functions emerge exclusively from 2D folded monomer geometry via a universal lock-and-key lookup table (`PERM8` + `LOCK_*`).
2. **Strict Mass Conservation:** $\sum_{y,x} \mathbb{I}[\text{matter}[b,y,x] > 0] = \text{const}$ on every step (0 errors).
3. **Strict Bond Symmetry & Validity:** `bonds <= 15` (`N=1, E=2, S=4, W=8`), symmetric on the torus, and `matter < 8 => bonds == 0` (only residues `R0..R7` can bond).
4. **Zero-Cheat Decay (`ALL DECAY = 1.0`):** Every residue `R0..R7` decays at `1.0x` rate; every covalent bond pair breaks at `1.0x` rate; `bg_inflow_ratio = 0.0` permanently (light NEVER charges monomers directly).
5. **Strict Thermodynamics & Lyapunov Potential:**
   $$\Phi(t) = \sum_{b,y,x} \text{energy} + 2 \cdot N_{\text{bonds}} + 4 \cdot N_{\text{monomers}} + \sum_{\text{matter} \in 1..7} (\text{matter} - 1)$$
   When `photo_inflow = 0`, EVERY elementary reaction and transport step satisfies $\Phi(t+1) \le \Phi(t)$.

---

## 2. Lattice State Tensors (`(B, H, W)` `uint8`)

- **`matter` (`0..15`):**
  - `0`: `VACUUM` ($U = 0$, $V_{\max} = 0$, $E_{\max} = 0$).
  - `1..7`: **7 Energy-Ladder Substrates `S0..S6`**, where $k = \text{matter} - 1 \in \{0..6\}$, chemical potential $U(S_k) = k$, $V_{\max} = 0$, $E_{\max} = 0$.
  - `8..15`: **8 "Dumb" Chemical Residues `R0..R7`**, where $r = \text{matter} - 8 \in \{0..7\}$, chemical potential $U_{\text{mon}} = 4$, uniform energy capacity $E_{\max} = 10$:
    - `is_hydro(r) = (r & 1)`: hydrophobic residues (`R1, R3, R5, R7`). Bonded `H` suppresses passive diffusion and Pivot/Kink mobility by `hydro_barrier = 0.15`, adds hydrophobic `H—H` non-covalent attraction (`affinity_bias`), and sterically attenuates imprecise (`d == 1`) lysis/cleavage by `0.3x`.
    - `V_max(r) = 3` if `(r & 3) == 3` (`R3, R7`), else `V_max = 2` (25% branch nodes; solid 2×2-brick prohibition `< 3` internal bonds preserved).
    - `bit 2` (`r & 4`): orthogonal chemical group bit expanding 2D fold combinatorics.
- **`bonds` (`0..15`):** 4-bit symmetric covalent bond mask (`N=1, E=2, S=4, W=8`), $U_{\text{bond}} = 2$.
- **`energy` (`0..10`):** `0..10` for `matter in 8..15`; strictly `0` for `matter in 0..7`.
- **`meta` (`0..127`):** bits `0..1` (`dir`), `2..3` (`flag`), bit `4` (`nascent`), bits `5..6` (`pair_dir`, direction from daughter `R` to template `T`). Invariant: `matter < 8 => (meta & 0x70) == 0`; any movement clears `0x70`.

---

## 3. External Photochemistry, Thermal Decay & Passive Transport

1. **Photochemical Pumping (`E_field(y, x, t)`):**
   - In lit cells (`E_field > 0` during day phase of `day_period`), substrate `S_k` (`k < 6`) is pumped `S_k -> S_{k+1}` with probability `min(1, photo_inflow * E_field)`. Monomers `R0..R7` receive **zero** direct light energy.
2. **Thermal Dissipation & Decay (Temperature $T \ge 0$):**
   - Monomer energy dissipates `E -> E - 1` with probability `p_diss` (default `0.03`, $\Delta\Phi = -1$).
   - Substrate `S_k` (`k >= 1`) relaxes `S_k -> S_{k-1}` with probability `p_sub_decay = 0.5 * T` ($\Delta\Phi = -1$).
   - Internal covalent bonds break symmetrically with probability `T` (`1.0x` for all pairs, $\Delta\Phi = -2$).
   - Unbonded monomers (`bonds == 0`) decay `R_r -> S_0` (with `energy = 0, meta = 0`) with probability `T` (`1.0x` for all `R0..R7`, $\Delta\Phi \le -4$).
   - H-bonds (`nascent == 1`) unzip (`meta &= 0x0F`) if the template in `pair_dir` (when inside block) has `matter < 8`, or thermally with probability `p_unzip` (default `0.01`, per-world configurable, $\Delta\Phi = 0$).
3. **Passive Transport & Covalent Conduction ($\Delta\Phi = 0$):**
   - **Fickian Covalent Energy Conduction:** For each bonded internal edge `(A, B)` in the 2×2 block, if `energy[A] >= energy[B] + 1` and `energy[B] < 10`, transfer `1` quantum `A -> B` with probability `0.5` (enabling uniform energy supply along 6–16-mer polymers). Between unbonded monomers (if no bonded `H` is in the block), weak prebiotic collisional equilibration transfers `min(3 - e_B, e_A - 1)` when `e_A >= 4` and `e_B < 3` (strictly capped at `3` to ignite primary `LOCK_LIG` without enabling unbonded `LOCK_POLY`, $\Delta\Phi = 0$).
   - **Orthogonal Unbonded Diffusion:** Unbonded pairs swap with base rate `p_diff = 0.5`, attenuated by `hydro_barrier = 0.15` when block has bonded `H`, `0.05x` when either cell has `nascent == 1`, and `affinity_bias` (`H—H` attraction and polymer surface retention). Swapping clears `0x70` H-bond bits.
   - **Polymer Mobility:** Degree-1 Pivot and Degree-2 Kink Flip inside the 2×2 block with rate `min(0.5, p_poly_move_scale * T)` (attenuated by `hydro_barrier` strictly if moving `H`).

---

## 4. D4-Invariant 2D Folding & Universal Quantum Chemistry (`PERM8`, `LOCK_*`)

### 4.1 Local Fold Key `K`
For a bonded residue `C` (`bonds[C] != 0`) paired with a bonded orthogonal partner `P` inside the current 2×2 block along direction `d_cp in {0..3}`:
- `other = bonds[C] & ~(1 << d_cp)`
- `geo in {0..3}` (strictly D4-invariant):
  - `0` if `other == 0` (chain terminus)
  - `1` if `popcount(other) == 1` and `other == (1 << ((d_cp + 2) & 3))` (straight segment)
  - `2` if `popcount(other) == 1` and perpendicular to `d_cp` (90° bend)
  - `3` if `popcount(other) >= 2` (branch node)
- `raw_idx = (r_C << 5) | (r_P << 2) | geo` (`0..255`), `K = PERM8[raw_idx]`.
- **Prebiotic unbonded mode (`bonds[C] == 0`):** `K_mono = PERM8[(r_C << 5) | (r_C << 2) | 0]`, active ONLY for Catabolism and Ligation at `0.05` for `d <= 1` (`0.0` at `d >= 2`). **Template Synthesis strictly requires `bonds[C] != 0`.**

### 4.2 Hamming-Distance Catalytic Probability (`v2.1`)
For bonded catalysts, $d = \text{popcount}(K \oplus \text{Lock})$:
- **Catabolism (`LOCK_CAT`):** `d=0 -> 1.0`, `d=1 -> 0.25`, `d >= 2 -> 0.0`.
- **Template Synthesis (`LOCK_POLY`) & Ligation (`LOCK_LIG`):** smooth proto-enzyme gradient `d=0 -> 1.0`, `d=1 -> 0.25`, `d=2 -> 0.04`, `d >= 3 -> 0.0` (14.5% active coverage; anti-shadowing gives `POLY`/`LIG` priority over `CAT` when `energy[C] >= 4`, and `CAT` priority when `energy[C] < 4`).
- **Proteolysis (`LOCK_BOND`) & Lysis (`LOCK_LYSE`):** strict lock-and-key **`d == 0` ONLY** (`d >= 1 -> 0.0`); on `d == 0`, fires with `1.0` on polar targets and **`0.3` on hydrophobic targets** (`is_hydro(U)` for lysis; `is_hydro(A) and is_hydro(B)` for bond cleavage).

### 4.3 Deterministic Collision-Free Lock Generation (`CHEM_SEED = 20260200`)
- `PERM8`: deterministic bijection of `0..255` from `np.random.default_rng(20260200)`.
- **17 Core Locks (`LOCK_LIG`, `LOCK_POLY`, and 15 `LOCK_CAT[hi, lo]` for `hi - lo >= 2`):**
  - Constructed deterministically with **strict pairwise Hamming distance $d \ge 3$** across all 17 locks.
  - **Prebiotic ignition guarantee (`v2.1`):** `R0` and `R2` (`25%` of unbonded soup) sit at `d == 1` from `LOCK_LIG`; `R1` and `R3` (`25%` of unbonded soup) sit at `d == 1` from `LOCK_CAT[6, 3]` and `LOCK_CAT[6, 2]`, enabling spontaneous prebiotic polymerization from 0 bonds at `p_abiotic = 0`.
- **Predation Locks (`LOCK_LYSE[8]` and `LOCK_BOND[36]`):**
  - `LOCK_LYSE[0..7]`: 8 locks with pairwise $d \ge 3$ and $d \ge 2$ from `LOCK_POLY`/`LOCK_LIG`, ensuring residue-specific lock-and-key predation.
  - `LOCK_BOND[0..35]` (for unordered pairs `0 <= r1 <= r2 <= 7`): 36 distinct locks with $d \ge 2$ from `LOCK_POLY`/`LOCK_LIG`.

---

## 5. Four Universal Chemical Reactions (Strict $\Delta\Phi \le -1$)

1. **Syntrophic Catabolism (`LOCK_CAT[hi, lo]`, `hi - lo >= 2`):**
   - Catalyst `C` contacts substrate `S_hi` (`hi >= 2`) in the 2×2 block; selects `lo in [0..hi-2]` minimizing `d(K, LOCK_CAT[hi, lo])`.
   - On firing: `S_hi -> S_lo`, `energy[C] = min(10, energy[C] + hi - lo - 1)` ($\Delta\Phi \le -1$).
2. **Template Synthesis (`LOCK_POLY`, STRICT `bonds[C] != 0`):**
   - Catalyst `C` contacts substrate `S_k` (`k in 0..6`) with a mature (`nascent == 0`) orthogonal residue neighbor `T` inside the 2×2 block (priority: bonded `T != C`, then `T == C`, then any mature orthogonal residue).
   - Cost `cost = max(1, 5 - k)`. If `energy[C] >= cost` and `d(K, LOCK_POLY) <= 2`: deducts `cost`, sets `S_k -> copy(matter[T])` (with explicit per-world error rate `p_copy_err`, default `0.01`, independent of `T`), `energy = 0`, `nascent = 1`, `pair_dir = dir(S_k -> T)` ($\Delta\Phi \le -1$).
3. **Strictly Segregated Ligation (`LOCK_LIG`, `E_bond = 3`):**
   - Requires `energy[C] >= 3`, `n_int_bonds < 3` (anti-2×2-brick), `V_max`, and **Anti-Crosslink** (never bonds along `pair_dir`).
   - **Priority 1 (Templated Nascent Ligation):** pairs `(A, B)` where at least one is `nascent == 1` and the bond is perpendicular to `pair_dir` (both `nascent == 1` with equal `pair_dir`, OR one `nascent == 1` and the other already bonded `bonds != 0`). Runs at full catalytic rate `1.0 * p_lig(d)`.
   - **Priority 2 (General Ligation):** pairs `(A, B)` where **BOTH are mature (`nascent[A] == 0` AND `nascent[B] == 0`)**. General ligation NEVER touches `nascent == 1` monomers. For bonded catalysts (`bonds[C] != 0`), it is attenuated by `p_lig_gen_mult` (default `0.15`). For unbonded prebiotic catalysts (`bonds[C] == 0`), behavior is controlled by `prebio_lig_mode in {0, 1, 2}` (`v2.2`):
     - `0` (exact `v2.1`): `1.0 * p_lig` for all mature pairs.
     - `1` (soft): `1.0 * p_lig` for dimers (`deg(A)==0 and deg(B)==0`), `p_lig_gen_mult * p_lig` for chain extension (`deg(A)>0 or deg(B)>0`).
     - `2` (strict dimer-only): `1.0 * p_lig` strictly for dimers (`deg(A)==0 and deg(B)==0`), `0.0` for any chain extension. ($\Delta\Phi = -1$).
4. **Lock-and-Key Proteolysis & Lysis (`LOCK_BOND[r1, r2]`, `LOCK_LYSE[r]` — STRICT `d == 0`):**
   - **Bond Cleavage:** `C` (not incident to edge `(A, B)`, `energy[C] >= 1`) breaks `(A, B)` strictly if `d(K, LOCK_BOND[rA, rB]) == 0` (rate `0.3` if both `A, B` are `H`, else `1.0`), spending `1 E` ($\Delta\Phi = -3$).
   - **Monomer Lysis:** bonded `C` (`bonds[C] != 0`) digests unbonded residue `U` (`matter[U] >= 8, bonds[U] == 0`) into `S_0` (`energy[U] = 0, meta[U] = 0`) strictly if `d(K, LOCK_LYSE[rU]) == 0` (rate `0.3` if `U` is `H`, else `1.0`), gaining `+3 E` capped at `10` ($\Delta\Phi \le -1$).
