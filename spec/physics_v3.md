# TCLG v3.0 — Physical Specification ("Combinatorial Biogenic Chemistry + 12-bit D4 Folding + Semipermeable Protocells")

**Lineage:** Separate experimental branch built on the proven `TCLG v2.1` (`v2.1-verified`) foundation. Zero `v2.1` files are modified.
**Hard Contract:** All 5 No-Cheating Axioms, Zero Verbs, `p_abiotic = 0.0`, `bg_inflow_ratio = 0.0`, `ALL DECAY = 1.0`, strict `uint8 × 4` lattice memory (`matter, bonds, energy, meta`), and strict Lyapunov monotonicity $\Phi(t+1) \le \Phi(t)$ at `photo_inflow = 0`.

---

## 1. Modular Ablation Flags (Per-World Configurable)
Each of the 3 new physical pillars can be toggled independently for clean `2×2×2` factorial ablation against baseline `(0, 0, 0) ≈ v2.1`:
- `enable_bio_tags ∈ {0, 1}` — Pillar 1: combinatorial biogenic substrates `S(L, tag)`.
- `enable_k12 ∈ {0, 1}` — Pillar 2: hierarchical 12-bit D4 folding `K12` (4,096 keys) & `CHEM12[4096]`.
- `enable_stokes_mem ∈ {0, 1}` — Pillar 3: Stokes viscosity, amphiphilic curvature, and semipermeable `H`-membranes.

---

## 2. Lattice State `(B, H, W)` (`uint8 × 4` + optional strictly passive `iso_tag`)

### 2.1 `matter: uint8` (58 States, Strict Mass Conservation)
- `0`: `VACUUM` (`U = 0`, `E = 0`, `V_max = 0`).
- `1`: `S0` (unified abiotic ash, `L = 0, tag = 0`, `U = 0`, `E = 0`, `V_max = 0`).
- `2..49`: **48 Combinatorial Substrates `S(L, tag)`** for `L ∈ {1..6}`, `tag ∈ {0..7}`:
  - Encoding: `id = 2 + (L - 1) * 8 + tag`
  - Decoding: `L = 1 + (id - 2) // 8`, `tag = (id - 2) % 8`
  - Chemical potential: `U(S(L, tag)) = L` (independent of `tag`), `E = 0`, `V_max = 0`.
  - `tag == 0`: abiotic photochemical ladder `S(1,0)..S(6,0)`.
  - `tag ∈ {1..7}`: **strictly biogenic substrates** (absent at `t = 0`, never created by light or thermal decay).
- `50..57`: **8 "Dumb" Residues `R0..R7`** (`r = matter - 50 ∈ {0..7}`, `U_mon = 4`, `E_max = 10`, `ALL DECAY = 1.0`):
  - `is_hydro(r) = (r & 1)`: even (`R0, R2, R4, R6`) = polar `P`; odd (`R1, R3, R5, R7`) = hydrophobic `H`.
  - `V_max(r) = 3` if `(r & 3) == 3` (`R3, R7`), else `2`.

### 2.2 `bonds`, `energy`, `meta`, and Passive `iso_tag`
- `bonds: uint8`: 4-bit symmetric mask (`N=1, E=2, S=4, W=8`), `U_bond = 2`, strictly `0` for `matter < 50`.
- `energy: uint8`: `0..10` for `matter >= 50`, strictly `0` for `matter < 50`.
- `meta: uint8`: bits `0..1` (`dir`), `2..3` (`flag`), bit `4` (`nascent`), bits `5..6` (`pair_dir`); `nascent == 0` for `matter < 50`.
- `iso_tag: uint8 | None`: optional strictly passive isotopic lineage label (`0, 1, 2`) with zero effect on PRNG or physics.

---

## 3. Strict Lyapunov Potential & Thermodynamics
$$\Phi = \sum E + 2 N_{\text{bonds}} + 4 N_{\text{monomers}} + \sum_{\text{sub } S(L,\text{tag})} L$$

1. **Abiotic Photochemistry & UV Photolysis (`E_field(y, x, t)`):**
   - Light pumps **strictly `tag = 0`**: `S0 -> S(1,0) -> ... -> S(6,0)` with probability `min(1, photo_inflow * E_field)`.
   - **UV Photolysis (`v3.1`, `p_photolyse_eff`, default `0.001`):** In lit cells (`E_field > 0`, daytime, `photo_inflow > 0`), any biogenic substrate `S(L, tag)` with `L >= 1, tag != 0` loses its side-group with direct effective probability `p_photolyse_eff` (`S(L, tag) -> S(L, 0)`, exact mass conservation, same energy level `L`, **strictly `Delta Phi == 0`**). Strictly `0.0` in darkness and at `photo_inflow == 0`.
   - **Biogenic Generator Balance (`v3.1`, `p_bio_gen`, default `0.20`):** Primary biogenic generators (`tag_in == 0 -> tag_out != 0`) fire with probability `p_bio_gen`, while secondary/tertiary biogenic consumers (`tag_in != 0`) retain full `1.0×` rate. At `(p_photolyse_eff = 0.0, p_bio_gen = 1.0)`, `v3.1` is 100% bitwise identical to `v3.0` (`4891d71`).
   - Never creates `tag != 0` and never directly charges monomers (`bg_inflow_ratio = 0.0`).
2. **Thermal Dissipation & Tag-Preserving Decay (`ALL DECAY = 1.0`):**
   - Monomer energy: `E -> E - 1` with `p_diss` (`dPhi = -1`).
   - Substrate relaxation: `S(L, tag) -> S(L - 1, tag)` for `L >= 2`, and `S(1, tag) -> S0` (`id = 1`), with `p_sub_decay = 0.5 * T` (`dPhi = -1`). Never creates `tag != 0`.
   - Bond breaking: symmetric break with `T` (`1.0×`, `dPhi = -2`).
   - Unbonded monomer decay (`bonds == 0`): `R_r -> S0` (`E = 0, meta = 0, iso_tag = 0`) with `T` (`1.0×`, `dPhi <= -4`).
   - H-bond unzipping: `nascent -> 0` if template absent or with `p_unzip` (`dPhi = 0`).

---

## 4. Pillar 2: Hierarchical 12-bit D4-Invariant Folding `K12` (`enable_k12`)

For a bonded catalyst `C` and bonded internal partner `N` inside the 2×2 Margolus block, let `M_C` be the orthogonal neighbor of `C` perpendicular to `C—N` and `M_N` be the orthogonal neighbor of `N` perpendicular to `C—N`:
- **`K_core` (8 bits):** exact D4-invariant `PERM8[(r_C << 5) | (r_N << 2) | geo]` from `v2.1` (parameterized by `chem_seed`).
- **`K_fine` (4 bits, strictly D4-invariant):** using only internal covalent bonds `has_mc = is_bonded(C, M_C)` and `has_mn = is_bonded(N, M_N)`:
  - `not has_mc and not has_mn`: `(min(deg_C, 2) - 1) * 2 + (min(deg_N, 2) - 1) ∈ {0..3}`
  - `has_mc and not has_mn`: `4 + ((r(M_C) * 3 + 1) & 3) ∈ {4..7}`
  - `not has_mc and has_mn`: `8 + ((r(M_N) * 3 + 2) & 3) ∈ {8..11}`
  - `has_mc and has_mn`: `12 + (((r(M_C) * 5) ^ (r(M_N) * 3)) & 3) ∈ {12..15}`
- **`K12 = (K_core << 4) | K_fine ∈ {0..4095}`**.

### 4.1 Deterministic Reaction Tables `CHEM12[4096]`
1. **Abiogenesis Core (`POLY`, `LIG`, abiotic `CAT` on `tag = 0`):**
   - Base `d=2 (0.04) -> d=1 (0.25) -> d=0 (1.0)` gradient acts on `K_core` (preserving `v2.1` prebiotic ignition with `R0/R2 -> LOCK_LIG` and `R1/R3 -> LOCK_CAT[6,3]/[6,2]` at `p_abiotic = 0`).
   - When `enable_k12 == 1`:
     - If `K_fine == LOCK_FINE_POLY` on `POLY` (`d <= 1`): copying error is halved (`0.5 * p_copy_err`) and `d == 1` speed boosted `0.25 -> 0.50`.
     - If `K_fine == LOCK_FINE_LIG` on `LIG` (`d <= 1`): Priority 1 templated ligation boosted `0.25 -> 0.50` on `d == 1`.
2. **Biogenic Chemistry (`enable_bio_tags == 1`):**
   - ~25% of `K12` keys (~1,024 / 4,096, disjoint from `d=0` `POLY`/`LIG`) encode a specific biogenic channel `(L_hi, tag_in) -> (L_lo, tag_out)` with `L_hi > L_lo` (`L_hi >= 2`, `L_hi - L_lo >= 2` so `delta_E = L_hi - L_lo - 1 >= 1`, strictly `dPhi <= -1`; if `L_lo == 0`, product is `S0` with `tag_out = 0`).
   - ~1/8 of biogenic channels take `tag_in = 0` and emit `tag_out ∈ {1..7}` (primary niche generators); ~7/8 consume `tag_in ∈ {1..7}` and emit `tag_out ∈ {0..7}` (cascading syntrophic food webs).
   - If `enable_k12 == 0` with `enable_bio_tags == 1`, biogenic channels map via `K_core` (256 keys).
3. **High-Dimensional Predation (`enable_k12 == 1`):**
   - `LOCK_LYSE12[4096]` (~3% exact 12-bit hits, `target_r ∈ {0..7}`) and `LOCK_BOND12[4096]` (~3% exact 12-bit hits, `pair ∈ {0..35}`) fire strictly on exact 12-bit match (`1.0` polar, `0.3` hydrophobic). When `enable_k12 == 0`, falls back to `v2.1` 8-bit `LOCK_LYSE`/`LOCK_BOND`.

---

## 5. Pillar 3: Stokes Viscosity, Amphiphilic Curvature & Semipermeable `H`-Membranes (`enable_stokes_mem`, $\Delta\Phi = 0$)

1. **Stokes Viscosity:** Move probability of a cell with bond degree `deg` is multiplied by `1 / (1 + stokes_alpha * deg)` (`stokes_alpha = 2.0`).
2. **Amphiphilic Curvature:** For an `H` cell moving to a target slot inside the 2×2 block, let `nH_orth_new` be its orthogonal `H`-neighbors in the block after the move and `nH_block` the total `H` count in the block. Moves creating a clump (`nH_orth_new >= 2` or `nH_block >= 3` when previously `nH_orth_old <= 1`) are attenuated by `0.15×`; straightening out of a clump has no penalty.
3. **Semipermeable `H`-Membrane:**
   - When `enable_stokes_mem == 1`, Degree-1 Pivot and Degree-2 Kink Flip of a bonded `H` cell `U` may swap with ANY unbonded opposite corner `V` (`bonds[V] == 0`), transferring `U`'s monomer + bonds to `V` and placing unbonded `V` into `U` with `bonds = 0` (`dPhi = 0`, exact mass & symmetry).
   - Permeability multiplier `p_cross(X)` for `X` crossing an `H` wall:
     - `VACUUM`: `1.0`
     - Abiotic `S0` or `S(L, 0)`: `p_cross_sub0 = 0.25`
     - Biogenic `S(L, tag != 0)`: `p_cross_bio = 0.04` (6.25× retention!)
     - Unbonded monomer `R`: `p_cross_poly = 0.02` (12.5× retention!)
   - Passive diffusion in a block containing bonded `H` also applies `min(p_cross(mu), p_cross(mv))`.
