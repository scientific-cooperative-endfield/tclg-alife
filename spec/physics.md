# Thermo-Catalytic Lattice Gas (TCLG) — Physics Specification v1.4

This document defines the exact, self-contained mathematical transition rules for the **Thermo-Catalytic Lattice Gas (TCLG) v1.4** substrate, adding local stereochemical template replication (**H-Bond Registry**, toggleable via `template_mode in {0, 1}`) and drifting photic bands (`light_drift_period`). When `template_mode = 0, light_drift_period = 0`, `v1.4` is bit-for-bit identical to `v1.3`.

---

## 1. Non-Negotiable Axioms ("No-Cheating" Contract)

1. **No High-Level Entities:** The simulation state consists solely of four uniform `(B, H, W)` `uint8` tensors (`matter`, `bonds`, `energy`, `meta`) and a static background energy field `E_field` of shape `(H, W)`. No `Organism`, `Agent`, `Cell`, `Genome`, `reproduce()`, `mutate()`, `fitness()`, or `select()` constructs exist anywhere in the simulation code.
2. **Strict Mass Conservation:** For every world $b \in \{0, \dots, B-1\}$ and every step $t$:
   $$M_b(t) = \sum_{y=0}^{H-1} \sum_{x=0}^{W-1} \mathbb{I}[\text{matter}[b, y, x] > 0] = M_b(0)$$
   with **zero** error. Particles only move via 2-cell swaps and transmute between `RAW_NUTRIENT` (`1`) and functional monomers (`2..15`).
3. **Strict Bond Symmetry & Validity:** On every step $t$:
   - `bonds[b, y, x] <= 15` (4-bit mask: `N=1, E=2, S=4, W=8`).
   - `matter[b, y, x] < 2 => bonds[b, y, x] == 0` (`VACUUM` and `RAW_NUTRIENT` cannot hold covalent bonds).
   - `(bonds[b, y, x] & E) != 0  <=>  (bonds[b, y, (x+1)%W] & W) != 0`.
   - `(bonds[b, y, x] & S) != 0  <=>  (bonds[b, (y+1)%H, x] & N) != 0`.
4. **Strict Thermodynamics & Dissipation:**
   - Free energy enters exclusively through the spatially inhomogeneous field `energy_inflow * E_field(y, x)`.
   - Energy dissipates passively to zero across the entire lattice.
   - All catalytic cycles are strictly net-dissipative ($E_{\text{bond}} + E_{\text{cleave}} - E_{\text{cleave\_ret}} > 0$).
   - At `energy_inflow = 0`, total energy, total bonds, and total functional monomers decay exponentially to zero (Heat Death).
5. **Strict Locality & Isotropy:**
   - Every step updates independent $2\times 2$ Margolus blocks on a torus ($H, W \ge 4$, even).
   - The block offset $(o_y, o_x)$ cycles through `[(0,0), (1,1), (1,0), (0,1)]` by $t \bmod 4$, ensuring every edge is internal to a block on 50% of all steps and eliminating directional bias.
   - Inside each $2\times 2$ block, cell processing order is randomly rotated by $\text{rot} \in \{0, 1, 2, 3\}$ from a deterministic counter-based PRNG.

---

## 2. Lattice State Tensors

For a batch of $B$ independent worlds on an $H \times W$ toroidal lattice:

| Tensor | Dtype | Range | Bit Layout / Semantics |
|---|---|---|---|
| `matter` | `uint8` | `0..15` | `0`: `VACUUM`, `1`: `RAW_NUTRIENT`, `2..15`: 14 functional monomers |
| `bonds` | `uint8` | `0..15` | Bitmask: `N=1 (0b0001)`, `E=2 (0b0010)`, `S=4 (0b0100)`, `W=8 (0b1000)` |
| `energy` | `uint8` | `0..E_max(m)` | Local free energy quanta: **`E_max = 6`** for all standard monomers (`matter != STORE`); **`E_max = 15`** exclusively for `STORE` (`6`). |
| `meta` | `uint8` | `0..127` | Bits `0..1`: `dir` (`0=N, 1=E, 2=S, 3=W`); Bits `2..3`: `flag` (`0..3`); **Bit `4`**: `nascent` (`0`=mature, `1`=H-bonded to template); **Bits `5..6`**: `pair_dir` (`0..3`, direction from this cell `R` to its template `T`). Invariants: `matter < 2 => nascent == 0`; any cell movement clears `nascent` and `pair_dir`. |

---

## 3. Complete Table of 14 Functional Monomers (`matter` 2..15)

| ID | Name | Role | Max Valence $V_{\max}$ | Activation Cost $E_{\text{op}}$ | Decay Mult $\alpha_m$ | Local Rule (strictly inside $2\times 2$ Margolus block) |
|---:|---|---|---:|---:|---:|---|
| `0` | `VACUUM` | Empty | 0 | — | — | Empty lattice site |
| `1` | `RAW_NUTRIENT` | Raw Mass | 0 | — | — | Inert raw material; cannot form covalent bonds |
| `2` | `MEMB` | Structural | 2 | 0 | 1.0 | Hydrophobic barrier & armor. Zero stability discount (`1.0x` bond-breaking and `1.0x` unbonded decay). When bonded (`bonds != 0`), reduces passive diffusion and Pivot/Kink mobility by `memb_barrier` (`0.05`) and suppresses `CLEAVE` Mode A bond-breaking and Mode B lysis by `memb_barrier`. |
| `3` | `ANCHOR` | Structural | 3 | 0 | 1.0 | Structural scaffold & branch hub (`V_max=3`). Zero stability discount (`1.0x` bond-breaking, `1.0x` unbonded decay, `1.0x` Pivot/Kink mobility); doubles `affinity_bias` attraction weight for adjacent free particles. |
| `4` | `HARV` | Energy | 2 | 0 | 1.0 | Absorbs `+2` energy (up to `E_max(HARV)=6`) with prob `min(1, energy_inflow * E_field)`. In sub-phase 2, if `energy >= 3`, transfers `1` energy unit to a bonded neighbor in the block respecting `E_max(dst)` (can charge bonded `STORE` up to `15`), setting receiver `flag=1`. If no bonded neighbor is in the block, `energy >= 4`, and no bonded `MEMB` is in the block, transfers `min(3 - e_nbr, e_self - 1)` energy via collisional contact to an adjacent matter cell ONLY if `matter >= 1` and `e_nbr < 3` (caps recipient strictly at `3 < E_synth`, igniting `BOND=3` without enabling unbonded `SYNTH=4` gas). |
| `5` | `WIRE` | Energy | 2 | 0 | 1.0 | Directional conductor. If `energy >= 2`, transfers `min(2, energy - 1, E_max(dst) - e_dst)` energy to a bonded neighbor in the block (can charge bonded `STORE` up to `15`), preferring `meta.dir`, updating receiver `meta.dir` and `flag=1`. |
| `6` | `STORE` | Energy | 2 | 0 | 1.0 | High-capacity energy capacitor: **`E_max = 15`** (vs `6` for all other types) and **`0.25x`** passive energy dissipation (`0.01/step` at `p_diss=0.04`). In sub-phase 2, if `energy >= 2`, transfers `min(2, energy - 1, E_max(dst) - e_dst)` energy to a bonded catalytic/control neighbor (`matter >= 7`) whose energy is `< E_max(dst)`. |
| `7` | `SYNTH` | Catalytic | 2 | `E_synth` (4) | 1.0 | Allosteric template-directed transmutator. If `energy >= E_synth` and block contains a `RAW_NUTRIENT` cell $u$: builds a candidate template pool from the other two non-self functional monomers (`matter >= 2`) in the block; **only if `bonds[self] != 0`** (covalently bound into a polymer), `self` (`SYNTH`) is also added to the candidate pool with strictly equal (uniform) probability `1/n_cand`. Deducts `E_synth`, sets `matter[u]` to the uniformly chosen template (with thermal copy error prob `p_copy_err(T)` producing uniform random `2..15`), `meta[u] = 0`. Unbonded gas `SYNTH` (`bonds == 0`) strictly cannot self-replicate. |
| `8` | `BOND` | Catalytic | 2 | `E_bond` (3) | 1.0 | Covalent ligase. If `energy >= E_bond`, the current $2\times 2$ block has `< 3` existing internal covalent bonds (prevents solid 2×2-brick crystallization while permitting 1D chains, branching, and hollow `MEMB` rings), and block has an unbonded internal edge $(u, v)$ where `matter[u] >= 2`, `matter[v] >= 2`, `popcount(bonds[u]) < V_max[u]`, and `popcount(bonds[v]) < V_max[v]`: deducts `E_bond` and forms the symmetric covalent bond $(u, v)$. |
| `9` | `CLEAVE` | Catalytic | 2 | `E_cleave` (2) / `0` | 1.0 | Dual-mode lyase / catabolic predator: **Mode A (Bond Cleavage):** if `energy >= E_cleave` (`2`) and block has a bonded internal edge $(u, v)$ (prefers foreign edge; cleaves own edge only if `flag == 2`; blocked with prob `1 - memb_barrier` if either endpoint is `MEMB`), deducts `E_cleave` (`2`), breaks bond $(u, v)$ symmetrically, and adds `E_cleave_ret` (`1`), $\Delta\Phi = -3 < 0$. **Mode B (Catabolic Lysis):** if Mode A did not fire, `bonds[self] != 0` (covalently bound polymer only), and an orthogonal neighbor `U in {cw, ccw}` is an unbonded monomer (`matter[U] >= 2`, `bonds[U] == 0`), digests `U` back to `RAW_NUTRIENT` (attenuated by `memb_barrier` if `U == MEMB`) and releases `+2` energy into `self` (capped at `15`), $\Delta\Phi \le +2 - 3 = -1 < 0$. If neither Mode A nor Mode B fired and `energy >= 3`, transfers `1` energy unit to a bonded neighbor in the block (preferring `meta.dir`, $\Delta\Phi = 0$), powering heterotrophic metabolism. |
| `10` | `PUMP_M` | Catalytic | 2 | `E_pump_m` (2) | 1.0 | Active matter transporter. If `energy >= E_pump_m`, finds an internal edge $(u, v)$ of two unbonded cells (`bonds[u] == bonds[v] == 0`, `matter[u] != matter[v]`, preferring to move `RAW_NUTRIENT` along `meta.dir`), deducts `E_pump_m`, and swaps `(matter, energy, meta)` of $u, v$, bypassing `MEMB` diffusion barriers. |
| `11` | `PUMP_E` | Catalytic | 2 | `E_pump_e` (1) | 1.0 | Active energy pump. If `energy >= E_pump_e + 2`, transfers `2` energy units to the adjacent cell in the block along `meta.dir` (or first neighbor in rotated order), even across an unbonded gap or into/through `MEMB`, dissipating `E_pump_e`. |
| `12` | `IF_EQ` | Control | 2 | `E_ctrl` (1) | 1.0 | Chemical comparator. If `energy >= E_ctrl + 1`: checks whether any two of the other 3 cells in the block share the same `matter > 0`. If equal, deducts `E_ctrl` and forwards `1` energy to bonded neighbor along `meta.dir` with `flag=1`; else rotates `meta.dir = (dir + 1) % 4`, deducts `E_ctrl`, and forwards `1` energy with `flag=2`. |
| `13` | `SPLIT_E` | Control | 3 | `E_ctrl` (1) | 1.0 | Energy fork. If `energy >= E_ctrl + 2` and `self` has two bonded neighbors $u, v$ inside the block: deducts `E_ctrl`, splits remaining energy (up to `2` each) to $u$ and $v$, setting their `flag=1`. |
| `14` | `TURN` | Control | 2 | 0 | 1.0 | Directional deflector. If `energy >= 2`: rotates `meta.dir = (dir + 1) % 4` and transfers `1` energy unit to the bonded neighbor in the new direction (if inside the block), updating receiver `meta.dir` and `flag=1`. |
| `15` | `GATE` | Control | 2 | 0 | 1.0 | Allosteric substrate valve. If `energy >= 2` AND at least one `RAW_NUTRIENT` (`matter == 1`) is present in the $2\times 2$ block: transfers `min(2, energy - 1)` energy to a bonded neighbor in the block (preferring `meta.dir`) with `flag=1`. Otherwise holds energy (blocks flow). |

---

## 4. Thermodynamic Rates & Default Parameters

Temperature $T \ge 0$ controls thermal noise. All probabilities are clamped to $[0.0, 1.0]$.

| Parameter | Symbol | Default | Formula / Meaning |
|---|---|---:|---|
| Temperature | $T$ | `0.02` | Dimensionless thermal noise scale |
| Energy inflow | `energy_inflow` | `0.25` | Peak harvesting rate at `E_field == 1.0` |
| Background inflow ratio | `bg_inflow_ratio` | `0.0` | Strictly `0.0` by default (zero free background charging; sweep tests `[0.0, 0.01] < p_diss`). |
| Passive dissipation | `p_diss` | `0.04` | Per-step probability of losing 1 energy unit (`0.25x` on `STORE`, `1.0x` on all other types). |
| Thermal bond breaking | `p_break` | `T` | Per-exposure probability of severing an internal bond (`1.0x` for ALL monomer pairs; zero stability discounts). Effective per-step rate $\approx 0.5 \cdot p_{\text{break}}$. |
| Thermal monomer decay | `p_decay` | `0.5 * T` | Per-step probability that an **unbonded** monomer (`bonds == 0`) decays to `RAW_NUTRIENT` (`1.0x` for ALL 14 monomer types). |
| Thermal copy error | `p_copy_err` | `min(0.25, 0.5 * T)` | Probability that `SYNTH` produces a random monomer `2..15` instead of exact template copy. |
| Abiotic synthesis | `p_abiotic` | `0.002` | Per-step probability that a `RAW_NUTRIENT` with `energy >= E_synth` spontaneously transmutes into a random monomer `2..15` (pays `E_synth`). |
| Base diffusion rate | `p_diff` | `0.5` | Base orthogonal swap probability for eligible unbonded pairs (no diagonal swaps). |
| Polymer thermal mobility | `p_poly_move` | `min(0.5, 8.0 * T)` | Per-block thermal probability of a Degree-1 Pivot or Degree-2 Kink Flip (multiplied by `memb_barrier` strictly if moving `MEMB`). |
| Membrane barrier | `memb_barrier` | `0.05` | Multiplier on `p_diff` when the $2\times 2$ block contains any bonded `MEMB` (and on `p_poly_move` when moving `MEMB`). |
| Affinity bias | `affinity_bias` | `0.4` | $\in [0.0, 1.0]$. Suppresses diffusion of free particles *away* from bonded polymers in the block by factor $(1 - 0.8 \cdot \text{affinity\_bias})$. |
| Membrane decay factor | `memb_decay_factor` | `1.0` | Strictly `1.0` in v1.3 (Zero-Cheat Decay Audit: all 14 monomers and bond pairs decay at `1.0x`). |
| Day/night period | `day_period` | `0` | External light cycle period (`0` = constant light; `>0` = 50% day `E_field`, 50% night `0.0`). |
| Periodic light bands | `n_light_bands` | `1` | Number of periodic vertical light bands (`1` or `2`) with total lit area `light_width_frac`. |
| Light drift period | `light_drift_period` | `0` | External shift period (`0` = static; `>0` = bands shift by `+1` along `x` every `light_drift_period` steps). |
| Template mode | `template_mode` | `0` | `0` = exact `v1.3` bag-of-monomers baseline; `1` = `v1.4` H-Bond Registry stereochemical template replication. |
| H-bond unzip rate | `p_unzip` | `0.02` | Per-step thermal melting probability resetting `nascent = 0` so daughter strands separate from parent templates. |
| Catalytic costs | `E_synth, E_bond, E_cleave, E_cleave_ret, E_pump_m, E_pump_e, E_ctrl` | `4, 3, 2, 1, 2, 1, 1` | Integer energy costs (`CLEAVE` Mode A $\Delta\Phi = -3$, Mode B $\Delta\Phi = -1$, `SYNTH+CLEAVE` net `-2 E`). |

---

## 5. Exact 2×2 Margolus Block Indexing & Sub-Phases

### 5.1 Block Geometry
At step $t$, let $(o_y, o_x) = \text{OFFSETS}[t \bmod 4]$ where $\text{OFFSETS} = [(0,0), (1,1), (1,0), (0,1)]$.
For block $(b_y, b_x)$ with $b_y \in [0, H/2), b_x \in [0, W/2)$, the 4 cells are indexed clockwise:
- Slot `0` (TL): `(y0, x0) = ((2*by + oy) % H, (2*bx + ox) % W)`
- Slot `1` (TR): `(y0, x1) = ((2*by + oy) % H, (2*bx + ox + 1) % W)`
- Slot `2` (BR): `(y1, x1) = ((2*by + oy + 1) % H, (2*bx + ox + 1) % W)`
- Slot `3` (BL): `(y1, x0) = ((2*by + oy + 1) % H, (2*bx + ox) % W)`

The 4 internal edges are:
- Edge `0` (Top): `(0, 1)` with bond bits `(E=2, W=8)`, direction `0->1` is `E(1)`, `1->0` is `W(3)`
- Edge `1` (Right): `(1, 2)` with bond bits `(S=4, N=1)`, direction `1->2` is `S(2)`, `2->1` is `N(0)`
- Edge `2` (Bottom): `(2, 3)` with bond bits `(W=8, E=2)`, direction `2->3` is `W(3)`, `3->2` is `E(1)`
- Edge `3` (Left): `(3, 0)` with bond bits `(N=1, S=4)`, direction `3->0` is `N(0)`, `0->3` is `S(2)`

### 5.2 Deterministic Counter-Based PRNG
Each block `(b, by, bx)` at step `t` initializes a 32-bit state `s` from `(seed, b, t, by, bx)` using the MurmurHash3 32-bit finalizer (`hash32`):
```text
hash32(x):
    x ^= x >> 16
    x = (x * 0x7FEB352D) & 0xFFFFFFFF
    x ^= x >> 15
    x = (x * 0x846CA68B) & 0xFFFFFFFF
    x ^= x >> 16
    return x
```
Successive random numbers advance `s = (s + 0x9E3779B9) & 0xFFFFFFFF` and output `hash32(s)`. Uniform floats in $[0, 1)$ are computed as `(u32 & 0xFFFFFF) / 16777216.0`.

### 5.3 Sub-Phase Execution Order
Within each independent $2\times 2$ block, draw `rot = rng_u32() & 3`:
1. **Sub-phase 1 (Energy Inflow, Dissipation & Abiotic Seeding):** Process slots `i = (k + rot) & 3` for `k = 0..3`.
2. **Sub-phase 2 (Conduction, Control & Catalysis):** Process slots `i = (k + rot) & 3` for `k = 0..3`.
3. **Sub-phase 3 (Thermal Bond Breaking & Unbonded Monomer Decay):**
   - Process internal edges `e = (k + rot) & 3` for `k = 0..3`: break bond symmetrically with effective probability $p_{\text{break}}$.
   - Process slots `i = (k + rot) & 3` for `k = 0..3`: if `matter[i] >= 2` and `bonds[i] == 0`, decay to `RAW_NUTRIENT` (`1`) with probability $p_{\text{decay}} \cdot \alpha_m$.
4. **Sub-phase 4 (Passive Orthogonal Diffusion, Affinity Bias & Polymer Thermal Mobility):**
   - **4a. Unbonded Orthogonal Swaps:** Draw `axis = rng_u32() & 1`: if `0`, evaluate horizontal edges `(0, 1)` and `(3, 2)`; if `1`, evaluate vertical edges `(0, 3)` and `(1, 2)`. Strictly orthogonal N/E/S/W swaps only (zero diagonal tunneling across 1-cell `MEMB` walls). Only swap unbonded pairs (`bonds[u] == 0` and `bonds[v] == 0`), applying `memb_barrier` and `affinity_bias`.
   - **4b. Polymer Thermal Mobility (strictly inside $2\times 2$ block, preserving all external bonds, mass, energy, and bond count):** Evaluate corners `U = (rot + k) & 3` for `k = 0..3` (at most one move per block per step), with `V = (U + 2) & 3` (opposite corner) required to be `VACUUM` (`matter[V] == 0`, `bonds[V] == 0`), probability `p_poly_move(T)` (multiplied by `memb_barrier` strictly if `matter[U] == MEMB`):
     - **Degree-1 Pivot:** If `bonds[U]` has popcount 1 pointing to an orthogonal neighbor `P` inside the block (`cw` or `ccw`), swap `(matter, energy, meta)` between `U` and `V` and redirect bond `P—U` to `P—V`.
     - **Degree-2 Kink Flip:** If `bonds[U]` has popcount 2 pointing to both orthogonal neighbors `P1 = cw` and `P2 = ccw` inside the block, swap `(matter, energy, meta)` between `U` and `V` and redirect bonds `P1—U—P2` to `P1—V—P2`.

---

## 6. Proof Sketch of Heat Death (`energy_inflow = 0`)

Define the nonnegative thermodynamic potential (including chemical potential of functional monomers):
$$\Phi(t) = \sum_{b, y, x} \text{energy}[b, y, x] + 2 \cdot N_{\text{bonds}}(t) + 3 \cdot N_{\text{monomers}}(t)$$
When `energy_inflow = 0`:
- No energy enters from `E_field`.
- `SYNTH` reduces `energy` by $E_{\text{synth}} = 4$ and increases $3 N_{\text{monomers}}$ by $+3$, so $\Delta \Phi = -1 < 0$.
- `BOND` reduces `energy` by $E_{\text{bond}} = 3$ and increases $2 N_{\text{bonds}}$ by $+2$, so $\Delta \Phi = -1 < 0$.
- `CLEAVE` Mode A changes `energy` by $E_{\text{cleave\_ret}} - E_{\text{cleave}} = -1$ and reduces $2 N_{\text{bonds}}$ by $-2$, so $\Delta \Phi = -3 < 0$.
- `CLEAVE` Mode B increases `energy` by at most $+2$ and reduces $3 N_{\text{monomers}}$ by $-3$, so $\Delta \Phi \le -1 < 0$ (and `SYNTH + CLEAVE` cycle nets $-2$ energy).
- `PUMP_E` dissipates $E_{\text{pump\_e}} = 1$ and transfers $2$ units from its own balance ($\Delta E = -1 \implies \Delta \Phi = -1 < 0$).
- All other catalytic, control, diffusion, and polymer-move operations satisfy $\Delta \Phi \le 0$.
- Passive dissipation ($p_{\text{diss}} > 0$), thermal bond breaking ($p_{\text{break}} > 0$), and thermal monomer decay ($\Delta \Phi = -3$) strictly decrease $\Phi(t)$ in expectation at an exponential rate.

Therefore, at `energy_inflow = 0` and $T > 0, p_{\text{diss}} > 0$, the lattice inevitably undergoes **Heat Death** to an inert gas of `RAW_NUTRIENT` and `VACUUM`.

---

## 7. H-Bond Registry Stereochemical Template Replication (`template_mode = 1`, v1.4)

Strictly local inside each $2\times 2$ Margolus block with zero new tensors (encoded in `meta` bits `4..6`) and strictly preserving $\Delta\Phi \le 0$:
1. **H-Bond Check & Thermal Unzipping (Sub-phase 3):** If `nascent == 1` and the orthogonal neighbor in `pair_dir` (when inside the current $2\times 2$ block) has `matter < 2`, reset `nascent = 0`. Additionally reset `nascent = 0` with probability `p_unzip` (default `0.02`).
2. **Nascent Diffusion Retention (Sub-phase 4a):** Unbonded `nascent == 1` cells have passive diffusion probability multiplied by `0.05` (retaining nascent monomers opposite their template until `BOND` ligates them). Bonded daughter chains (`bonds != 0`) are NOT slowed in Pivot/Kink. Any actual cell move clears `nascent = 0`.
3. **Orthogonal Template Copying (`SYNTH`, `bonds[self] != 0`, `energy >= 4`):** Selects a `RAW_NUTRIENT` slot `R` in the block preferring one with a mature (`nascent == 0`) orthogonal bonded neighbor `T != self` (Priority 1, trans-template) or `T = self` (Priority 2, auto-template). Copies `matter[T]` (with `p_copy_err`) and sets `nascent[R] = 1, pair_dir[R] = dir(R -> T)`. Falls back to `v1.3` uniform selection (`nascent = 0`) if no mature orthogonal bonded template exists.
4. **Anti-Crosslink & Templated Ligation (`BOND`, `energy >= 3`, `< 3` internal bonds):**
   - **Anti-Crosslink:** `BOND` NEVER links `(A, B)` if `nascent[A] == 1` with `pair_dir[A] == dir(A -> B)` or `nascent[B] == 1` with `pair_dir[B] == dir(B -> A)`.
   - **Priority 1 (Templated Ligation):** Prefers allowed pairs `(A, B)` where both are `nascent == 1` with identical `pair_dir` perpendicular to `A—B`, or one is `nascent == 1` (with `pair_dir` perpendicular to `A—B`) and the other already has `bonds != 0`.
   - **Priority 2:** Standard `v1.3` ligation among allowed non-crosslink pairs.

## 8. Minimal Theoretical Autocatalytic Structure (Reachability Baseline, v1.1–v1.4)

With allosteric `SYNTH` (self-copying permitted with uniform template weight ONLY when `bonds[self] != 0`) and collisional `HARV` transfer capped at `e_nbr < 3`, unbonded gas `HARV + SYNTH` strictly cannot replicate `SYNTH`. The minimal theoretical autocatalytic motif is a **3-monomer bonded chain**:

```text
HARV — SYNTH — BOND
```
1. `HARV` harvests energy from `E_field` and feeds bonded `SYNTH` (`energy >= 4`) and `BOND` (`energy >= 3`).
2. Because `bonds[SYNTH] != 0`, `SYNTH` copies `HARV`, `BOND`, and `SYNTH` with equal uniform probability from diffusing `RAW_NUTRIENT`.
3. `BOND` ligates newly synthesized monomers into fertile daughter chains (prevented from forming solid 2×2 bricks by the `< 3` internal-bond rule).
4. Verified independently (both positive 3-mer control and negative unbonded gas control at `p_abiotic = 0.0`) by `scripts/check_viability.py`.
