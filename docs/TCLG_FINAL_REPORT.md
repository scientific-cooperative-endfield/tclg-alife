# Thermo-Catalytic Lattice Gas (TCLG): Spontaneous Abiogenesis, Evolved Heritability, and Functional Bedau Class 3 Without Predefined Biological Primitives

**Frozen Reference Implementation:** `TCLG v2.1` (`prebio_lig_mode = 0`, `p_abiotic = 0.0`, `bg_inflow_ratio = 0.0`, `ALL DECAY = 1.0`, tag `v2.1-verified`)  
**Hardware:** Local Termux (NumPy reference kernel, immutable `pytest` suite, formal verification, blind analysis) + Google Colab T4 GPU (Numba CUDA kernel at `3.83B cell-steps/sec`, 100% bit-for-bit equivalent to CPU).

---

## 1. Strict "No-Cheating" Engineering Contract

Every simulation in this study satisfies 5 non-negotiable axioms (verified statically, by 12 immutable `pytest` tests, and by exhaustive formal verification):
1. **Zero High-Level Entities:** No `Organism`, `Agent`, `Cell`, `Genome`, `reproduce()`, `mutate()`, `fitness()`, or `select()`. Only homogeneous `(B, H, W)` uint8 tensors (`matter`, `bonds`, `energy`, `meta`) and local transition rules.
2. **Exact Mass Conservation:** Total `count(matter > 0)` is invariant on every step (`0` errors across all runs).
3. **Strict Thermodynamics & Lyapunov Dissipation:** Free energy enters solely through an external spatially inhomogeneous light field `E_field(y, x, t)` (`bg_inflow_ratio = 0.0`, `p_abiotic = 0.0`, `ALL DECAY = 1.0`). At `photo_inflow = 0`, every transition satisfies $\Phi(t+1) \le \Phi(t)$, where:
   $$\Phi = \sum E + 2 N_{\text{bonds}} + 4 N_{\text{monomers}} + \sum_{m \in 1..7} (m - 1)$$
4. **Strict Locality:** All updates act strictly inside independent 2×2 Margolus blocks with rotating offsets and randomized internal slot order.
5. **Zero External Oracles:** No fitness functions, target sequences, or external interventions inside the evolutionary loop.

---

## 2. Research Arc: From Explicit "Verbs" (`v1.x`) to "Zero Verbs Chemistry" (`v2.1`)

| Version / Phase | Core Physics | Key Scientific Result | Honest Limitation / Diagnosis |
|---|---|---|---|
| **`v1.0`–`v1.1`** (Phases 0–4) | 14 named monomer "verbs" (`HARV, SYNTH, BOND, MEMB, ...`), allosteric `SYNTH` | Spontaneous abiogenesis at `p_abiotic=0`, sterile transplantation PASS (`3.87B cell-steps/sec`) | 4-monomer ceiling `{MEMB, SYNTH, HARV, BOND}`; `MEMB` survived via `0.5×` decay discount; no heritability |
| **`v1.2`–`v1.3`** (Phases 5–6) | Catabolic `CLEAVE`, `ALL DECAY = 1.0`, `bg = 0.0`, `E_max = 6` vs `STORE = 15`, 2 light bands | Clean 5-monomer trophic ecosystem (`HARV/SYNTH/BOND/MEMB/CLEAVE`), living predator–prey in darkness | "Bag of monomers" — no sequence copying (`Heritability` FAIL) |
| **`v1.4`** (Phase 7) | Local 2×2 H-Bond Registry (`nascent`, `pair_dir`), Anti-Crosslink | `89.2%` templated synthesis, `2–3×` chain length | Spiegelman monster + `bndT = 1.5%` general ligation leak; fixed 14-verb alphabet ceiling |
| **`v2.0`** (`401dbfa`) | **Zero Verbs Chemistry:** 7 substrates `S0..S6`, 8 dumb residues `R0..R7`, D4-invariant 2D fold key `K = PERM8[(r_C<<5)\|(r_P<<2)\|geo]`, 15 syntrophic channels, `LOCK_POLY`, `LOCK_LIG`, 8 `LOCK_LYSE`, 36 `LOCK_BOND` | 8/8 contract tests, 4/4 constructive viability controls (autotroph, syntroph, lock-and-key predator `53 vs 0`) | `0/64` spontaneous abiogenesis at 400k: `lyse : poly = 3 : 1` (28.1% random lytic dimers destroyed soup before 3–4-mers formed) |
| **`v2.1`** (`42c4932`, **FROZEN**) | Strict `d == 0` `LOCK_LYSE`/`LOCK_BOND` (+`0.3×` H-armor), prebiotic `R0/R2` & `R1/R3`, smooth `d <= 2` gradient for `POLY`/`LIG` + anti-shadowing, explicit `p_copy_err` | **`30/64` ALIVE (`8/64 ECO*`, 0 crystals)**; **Evolved Interspecies Heritability (`JSD = 0.994 vs 0.028`, 35.5× at 100k)**; **Bedau Class 3 (`+26.1σ` structural, `+6.2σ` functional)**; predator–prey lag `p < 10⁻¹⁶` | `bndT_total = 1.4–6.5%` due to unbonded prebiotic `R0/R2`; mature plateau after 400k |
| **`v2.2` Ablation** (`8872ba4`) | `prebio_lig_mode ∈ {0, 1, 2}` blocking unbonded chain extension | `bndT_bonded` rose `15.1% -> 57.5%`, **BUT** `V22_DIMER` collapsed to dimer gas (`mCl = 2.00`, `SYN_WARM: 0/4`, `poly_d1 = 0%`) | **Clear NO-GO:** proved physical necessity of non-enzymatic bridge to 3–4-mers; froze `v2.1` |

---

## 3. Summary of Falsifiable Validation (Phases 3, 5, and 6 on Frozen `TCLG v2.1`)

| Validation Test | Quantitative Result | Status |
|---|---|---|
| **Formal Verification** (`verification/verify_tclg2_formal.py`) | **44,064** exhaustive transition cases proved **UNSAT** (0 counterexamples across Mass, Symmetry/Valence/Anti-Brick, Energy/Meta, Strict Lyapunov $\Delta\Phi \le -1$ on all 5 catalytic reactions); **200,000** valid 2×2 blocks fuzzed through `tclg2_cpu.py` → **0 violations** (`verification/formal_certificate_v21.json`) | **PROVED** |
| **Bitwise CPU ↔ GPU & Passive `iso_tag`** | `0` diffs across `(matter, bonds, energy, meta)` and all 15 flux counters; `12/12` `pytest` tests PASS | **PASS** |
| **Heat Death Test** (`photo_inflow = 0`) | Exponential decay to `0` bonds and `0` energy | **PASS** |
| **Sterile Transplantation** (Test A, `p_abiotic=0`) | `3/8` single 9–11-mer clusters colonized `2.2k–7.5k` monomers (`84–370` `cl4`); `4/4` negative controls = `0` | **PASS** |
| **Evolved Interspecies Heritability** (Test B2, 100k, identical sterile arena) | Line H (`W#14`, `3/4`): **`94.2% H`** vs Line P (`W#13`, `4/4`): **`25.5% H`**; **`JSD_key = 0.994 vs 0.028` (35.5×)**, **`JSD_pair = 0.993 vs 0.025` (39.7×)**, **`JSD_res = 0.933 vs 0.013` (71.8×)** | **STRONG PASS** |
| **Multi-`PERM8` Chemistry Invariance** (5 blind seeds `{101..505}`, 60 worlds, 400k) | **Abiogenesis: `5/5` (`60/60` alive, 0 crystals)**; **Syntrophy (`effCat >= 3`): `5/5`** (`3.44–6.44`); `poly_d0` reached `12.9%` (`chem=101`) & `5.7%` (`chem=303`). Bimodal `H/P` spread `>30%`: `0/5` (max `18.1%`) | **PASS** (with honest `H/P` caveat) |
| **Causal Knockout Ablations** (`W#22` & `W#14`, 400k) | **`KO_DARK` (`W#22`):** `effCat: 7.32 -> 4.23 (-42%)`, `sec_cat: 8.5% -> 2.3% (-73%)`, `hyd%: 54.0% -> 24.0%`, `cl12: 1.0 -> 0.1 (-90%)`. **`KO_HBOND`:** `bndT_bonded: 19.4% -> 1.3%` (`W#22`), `10.1% -> 0.9%` (`W#14`). **`KO_PRED` (`W#14`):** `hyd%: 89.4% -> 86.7%` (self-sustaining H-attractor) | **STRONG PASS** |
| **Anti-Bloat Functional Bedau** (`W#22`, 1.5M, 10× shadow) | Strictly active catalytic role multisets (inert tails & 2D geometry stripped): 2nd half `750k–1.5M`: **`A_new = 236 vs 155` (`ΔA = +81, z = +6.2σ`)**; `zlib` `1.490 -> 1.453 bytes/mon` (0 bloat) | **PASS (Class 3)** |
| **Fossil Tournament Positive Control** (`30k` vs `400k`, 32 arenas, `iso_tag`) | **`E_mature (400k)` won `29/32`, `E_early (30k)` won `0/32`, Ties `3/32`** (`mean E_mature = 65.7%`) | **STRONG PASS** |
| **Fossil Tournament Late Epochs** (`400k` vs `1.9M`, 48 arenas, `iso_tag`) | **`45/48` parity (`40–60%`)**, `1/48` later wins, `2/48` earlier wins (`mean E2 = 50.9%`) | **HONEST PLATEAU** |
| **Finite-Size Scaling** (`64 / 128 / 256`, `SYN_COLD`, 1M steps) | `8/8`, `8/8`, `4/4` alive (`mass_err=0, sym_err=0`); `D_func`: `34.5 -> 89.4 -> 197.4` (`~Area^0.63`), `D/1kM: 26.1 -> 17.0 -> 9.3`; `256×256` 4-band `max JSD = 0.010–0.015` | **SCALES SUBLINEARLY** |

---

## 4. Honest Boundaries of `TCLG v2.1` (Bedau Class 3 vs Class 4)

To remain strictly falsifiable and avoid overclaiming, we explicitly document four boundaries established by our own tests:
1. **Adaptive Plateau After ~400k Steps (Class 3, Not Runaway Class 4):** While the `30k vs 400k` Fossil Tournament proves intense directional adaptation (`29–0–3`), the `400k vs 1.9M` tournament yields `45/48` parity. Sustained functional novelty (`+6.2σ` in `W#22`) reflects ongoing combinatorial exploration within a mature syntrophic niche rather than unbounded fitness escalation.
2. **Sublinear Diversity Scaling:** Absolute functional phenotype count `D_func` grows smoothly from `34.5` (`64×64`) to `197.4` (`256×256`), but diversity per 1,000 monomers decreases (`26.1 -> 9.3`), bounded by the finite 8-bit (`256`-key) chemistry table and relatively short polymer lengths (`mean_cl ~ 2.7`, `cl12 ~ 0.3–2.1`).
3. **Facultative vs. Obligate Dark Syntrophy:** `W#22` exhibits `7.53×` biotic intermediate waste over thermal decay and `KO_DARK` proves dark corridors causally drive secondary catabolism (`-73%` on knockout), but isolated dark donors did not sustain obligate autonomy in total darkness on `S2` alone.
4. **Landscape Dependence of Bimodal Speciation:** Abiogenesis (`5/5`) and syntrophy (`5/5`) are universal across blind `PERM8` seeds, whereas sharp bimodal `H/P` speciation (`94% vs 25%`) requires a `PERM8` table containing two separated hydrophobic/polar catalytic basins.

---

## 5. Reproduction Commands

```bash
# 1. Immutable contract test suite (12/12 tests)
pytest -v tests/test_contract_v2.py

# 2. Constructive viability controls (4/4 controls across modes 0, 1, 2)
PYTHONPATH=. python3 scripts/check_viability_v2.py

# 3. Formal 2x2 Margolus block verification (44,064 exhaustive UNSAT cases + 200k fuzz bridge)
PYTHONPATH=. python3 verification/verify_tclg2_formal.py

# 4. GPU experiments (on Colab T4) & local blind analyses
#   Phase 2 (v2.1): scripts/run_phase2_v21.py           -> scripts/analyze_phase2_v21.py
#   Phase 3 (v2.1): scripts/run_phase3_v21.py           -> scripts/analyze_phase3_v21.py
#   Phase 4 (v2.2): scripts/run_phase4_v22.py           -> scripts/analyze_phase4_v22.py
#   Phase 5 (Rev.): scripts/run_phase5_reviewer_battery.py -> scripts/analyze_phase5_reviewer.py
#   Phase 6 (Scal): scripts/run_phase6_final.py         -> scripts/analyze_phase6_final.py
```
