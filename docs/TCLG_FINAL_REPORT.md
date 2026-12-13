# Thermo-Catalytic Lattice Gas (TCLG): Final Scientific Report (`v2.1-verified` → `v3.1-verified`)

**Release Tag:** `v3.1-verified` (preserving `v2.1-verified` at `8a0e10b` and all prior `src/` & `runs/` artifacts untouched)  
**Frozen Physics Commits:** `v2.1` (`42c4932` / `8a0e10b`), `v3.0` (`4891d71`), `v3.1` (`03a4294`)  
**Phase 2 Analysis Commit:** `ec2219e`  
**Specifications:** [`spec/physics_v2.md`](../spec/physics_v2.md), [`spec/physics_v3.md`](../spec/physics_v3.md)

---

## 1. Axiomatic Engineering Contract ("Zero Cheating" + Zero Verbs)

Every experiment in the `v2.x` and `v3.x` lineages obeys five non-negotiable physical invariants enforced by immutable unit tests and formal mathematical verification:

1. **Zero High-Level Entities & Zero Verbs:** No `Organism`, `Agent`, `Cell`, `Genome`, `reproduce()`, `mutate()`, `fitness()`, or `select()`. In `v2.x` and `v3.x`, even named enzyme monomers (`HARV`, `SYNTH`, `BOND`, `CLEAVE`) are eliminated; catalysis emerges strictly from local D4-invariant 2D polymer folding of 8 "dumb" residues (`R0..R7`).
2. **Exact Mass Conservation:** $\sum_{y,x} \mathbf{1}[\text{matter}(y,x) > 0]$ is invariant to **0 bit-errors** on every step across all lattice sizes (`32²` to `256²`) and horizons (up to `2.0M` steps).
3. **Strict Thermodynamics & Dissipation (`ALL DECAY = 1.0`, `p_abiotic = 0.0`, `bg_inflow_ratio = 0.0`):** Free energy enters exclusively via spatially structured abiotic photochemistry pumping `tag = 0` substrates (`S0 → S(1,0) → … → S(6,0)`). Zero abiotic monomer creation; zero background monomer charging; zero species-specific decay discounts.
4. **Strict Locality:** Updates execute exclusively on independent 2×2 Margolus blocks with rotating `(0,0),(1,1),(0,1),(1,0)` parity and randomized intra-block slot order. Memory footprint is strictly `uint8 × 4` (`matter, bonds, energy, meta`) plus an optional, proven-passive isotopic lineage tag (`iso_tag ∈ {0, 1, 2}`).
5. **No External Oracles:** Zero external fitness functions, LLMs, or global selection operators.

### 1.1 Formal Verification & Bitwise Equivalence Summary

Both frozen releases are backed by exhaustive combinatorial UNSAT proofs (0 counterexamples across all valid 2×2 Margolus topologies with arbitrary external half-edges), 200,000+-block differential fuzz bridges directly through the NumPy reference kernels, and 100% bitwise CPU ↔ CUDA GPU equivalence on Google Colab T4:

| Verification Gate | `TCLG v2.1-verified` (`8a0e10b`) | `TCLG v3.1-verified` (`03a4294`) |
| :--- | :--- | :--- |
| **Strict Lyapunov Potential $\Phi$** | $\sum E + 2N_{\text{bonds}} + 4N_{\text{mon}} + \sum(m_{\text{sub}}-1)$ | $\sum E + 2N_{\text{bonds}} + 4N_{\text{mon}} + \sum L(S)$ |
| **Immutable Contract Tests (`pytest`)** | 12/12 PASS ([`test_contract_v2.py`](../tests/test_contract_v2.py)) | **15/15 PASS** ([`test_contract_v3.py`](../tests/test_contract_v3.py)) |
| **Exhaustive UNSAT Proof** | **44,064** cases, 0 counterexamples ([`formal_certificate_v21.json`](../verification/formal_certificate_v21.json)) | **26,970** cases (incl. `BIO12`, semipermeable `H`-Kink, 42 UV photolysis `dPhi=0`), **0 counterexamples** ([`formal_certificate_v31.json`](../verification/formal_certificate_v31.json)) |
| **Differential Fuzz Bridge (`photo=0`)** | 200,000 blocks, 0 violations | **224,000 blocks** (`000` & `111`), **0 violations** |
| **Constructive Viability Controls** | 4/4 PASS ([`check_viability_v2.py`](../scripts/check_viability_v2.py)) | **6/6 PASS** ([`check_viability_v3.py`](../scripts/check_viability_v3.py)) incl. 3-step biogenic cascade & semipermeable `H`-protocell (`≥3.85×` retention) |
| **CPU ↔ GPU Bitwise Equivalence (T4)** | 0 diffs across 4 tensors + all counters | **0 diffs** across 5 tensors (`+iso_tag`) + all 16 counters (`flux_photolyse` incl.); checkpoint resume `300+300==600` = 0 diffs |
| **Passive `iso_tag` Audit** | 0 diffs (`None` vs `{1,2}`) | **0 diffs** (`None` vs `{1,2}`) on CPU & GPU |
| **T4 Throughput (`B=64, 128×128`)** | 3.83B cell-steps/s | **1.285B cell-steps/s** (full 12-bit `111` mode, `mass_err=0, sym_err=0`) |

---

## 2. Architecture Progression: `v2.1` → `v3.0` → `v3.1`

`TCLG v3.0` introduced three independently toggleable physical pillars (`enable_bio_tags`, `enable_k12`, `enable_stokes_mem`) designed to attack the two walls discovered in `v2.1` Phase 6 (finite 8-bit chemistry and global mixing on `256×256`):
- **Pillar 1 (`enable_bio_tags`):** 58-state `matter: uint8` encoding with 48 combinatorial substrates `S(L, tag)` (`L ∈ 1..6, tag ∈ 0..7`). Light pumps only `tag = 0`; thermal decay preserves `tag` down to unified ash `S0`; `tag ∈ 1..7` are 100% biogenic.
- **Pillar 2 (`enable_k12`):** Strictly D4-invariant 12-bit hierarchical folding key `K12 = (K_core << 4) | K_fine` (`4,096` keys) with deterministic `CHEM12[4096]` biogenic catabolism (`1,024` keys) and 12-bit lock-and-key predation (`LYSE12`, `BOND12`).
- **Pillar 3 (`enable_stokes_mem`):** Degree-dependent Stokes drag, amphiphilic curvature suppression, and semipermeable `H`-membrane Kink/Pivot swaps (`P_CROSS`: `0.25` for abiotic `S(L,0)` vs `0.04` for biogenic `S(L,tag≠0)` = `6.25×` selective retention).

### 2.1 The "Great Oxidation" Discovery (`v3.0` Phase 1) and Kinetic Fix (`v3.1` Phase 1b)

In the `2×2×2` factorial ablation (`64` worlds × `400k` steps, [`runs/phase1_v3/phase1_v3_analysis.json`](../runs/phase1_v3/phase1_v3_analysis.json)):
- **Pillar 2 (`K12`) broke the `poly_d0` barrier immediately:** `poly_d0` jumped from `0.0%` (`000`) to `23.0%–35.9%` (`010/011`), `eff_K12` surged `3.5×` (`31.7 → 109.6`), and `D_func` tripled (`101–109 → 229–316`).
- **Pillar 1 (`bio_tags=1`) suffered 100% extinction (`0/32`) in `v3.0`:** Forensic telemetry revealed an emergent **"Great Oxidation" / biogenic carbon lock**: by `t = 20k`, primary biogenic generators converted `75%–78%` of all planetary substrate into `S(3..4, tag≠0)`, which cannot be photochemically recharged and takes `~26,700` steps to thermally decay to `S0`, starving primary phototrophs by `t = 90k`.
- **`TCLG v3.1` (`03a4294`) resolved the carbon lock cleanly** with two strictly local, Lyapunov-neutral kinetic parameters:
  1. **UV Photolysis in lit cells (`p_photolyse_eff = 0.0015`):** `S(L, tag≠0) → S(L, 0)` only when lit and `photo_inflow > 0` (`ΔΦ = 0` exact, `0.0` in darkness).
  2. **Primary generator balance (`p_bio_gen = 0.15`):** throttles `tag 0 → 1..7` generators while keeping secondary/tertiary consumers (`tag ≠ 0`) at `1.0×`. Setting `(p_photolyse_eff = 0.0, p_bio_gen = 1.0)` reproduces `v3.0` (`4891d71`) bit-for-bit (`test_11_v30_exact_compat`).

---

## 3. Master Comparison Table: `v2.1-verified` vs `v3.0` vs `v3.1-verified`

| Metric / Test | `v2.1-verified` (`8a0e10b`) | `v3.0` (`4891d71`, Phase 1) | `v3.1-verified` (`03a4294`, Phases 1b & 2) |
| :--- | :---: | :---: | :---: |
| **Survival (`bio_tags=1`)** | N/A (scalar `S0..S6`) | **0/32** (Great Oxidation) | **36/36** (Phase 1b), **30/30** (Scaling), **40/40** (`Multi-PERM12`) |
| **Endogenous Class 3 in `FULL_COLD` (`dt=5k`, `700k–1M`)** | Not sustained (`~0σ`) | `CTRL_000`: `-2.05σ`<br>`CTRL_011`: `-0.26σ` | **`+6.30σ` / `+6.52σ`** (both seeds, zero bloat `zlib: 1.62→1.65`) |
| **Class 3 in `SYN_COLD` (`dt=5k`, `700k–1M`)** | `+6.2σ` (`W#22`, `1.5M`) | `CTRL_011`: `+8.53σ` | **`+6.43σ` / `+7.13σ`** (`JSD_role` doubled `0.021` vs `0.011`) |
| **Finite-Size Scaling `D_func` (`SYN_COLD`, `64→128→256`)** | `34.5 → 89.4 → 197.4` | — | **`68.3 → 206.7 → 565.8`** (**2.9×** higher at `256²`) |
| **Finite-Size Scaling `D_func` (`FULL_COLD`, `64→128→256`)** | — | — | **`117.5 → 323.2 → 847.7`** |
| **Functional Density at `256²` (`D_func / 1k mon`)** | `9.3` | — | **`39.8`** (`SYN_COLD`, **4.3×**), **`30.7`** (`FULL_COLD`) |
| **Area Scaling Exponent $\gamma$ ($D_{\text{func}} \sim \text{Area}^\gamma$)** | `0.630` | — | **`0.763`** (`SYN_COLD`), **`0.713`** (`FULL_COLD`) |
| **Within-World Band Divergence (`256²`, `max_band_JSD`)** | `0.015` (mixed) | — | **`0.0705`** (`SYN_COLD`, **4.7×**), **`0.0432`** (`FULL_COLD` quads; `JSD_tags: 0.013→0.023`) |
| **Biogenic Food-Web Depth (Structural vs Real Flux `>=10/5k`)** | N/A | Extinct | Structural: **4–5 tiers** (`[0→5→1→3→4→S0]`)<br>**Verified high-flux (`2.0M`):** **2 tiers** (`SYN_COLD`, `10.2%` sec. flux) & **3 tiers** (`FULL_COLD`, `[0→1→7→2]`, `8.1%` sec./tert. flux) |
| **Blind Chemistry Universality (`Multi-PERM8` / `Multi-PERM12`)** | **5/5** abio, **5/5** speciation, **4/5** syntrophy | — | **5/5** (`40/40`) survival, **2/5** depth `≥3`, **2/5** `bio ∈ [10,55]%`, **1/5** `poly_d0 > 5%` (`101`: `37.5%`) |
| **Historical Distance `JSD_K12` (`400k → 2.0M`)** | `0.018 → 0.039` (plateau) | Flat on `128²` | Flat on `128²`: `0.064→0.065` (`SYN`), `0.039→0.046` (`FULL`) |
| **Cross-Epoch Fossil Tournament (`iso_tag`, 48 arenas)** | 45/48 parity (`400k→1.9M`) | — | **48/48 parity** (`400k→1.2M→2.0M`: `50.5%` / `50.0%`) |
| **Positive Control Tournament (`30k vs mature`)** | **29/32** mature wins (`0` early) | — | **8/8 parity** (`48.4%` / `51.2%`; dimer `poly_d0` equilibrates `< 30k`) |
| **Polymer Length & Hollow Covalent Protocells** | `mCl ≈ 2.6`, `lumens = 0` | `mCl ≈ 2.86`, `H_bnd lumens = 0` | `mCl ≈ 2.77`, `cl12 < 2.1`, **`H_bnd lumens = 0`** |

**Artifact Links:**
- Phase 1 (`v3.0` 2×2×2 ablation): [`runs/phase1_v3/phase1_v3_report.png`](../runs/phase1_v3/phase1_v3_report.png), [`runs/phase1_v3/phase1_v3_analysis.json`](../runs/phase1_v3/phase1_v3_analysis.json)
- Phase 1b (`v3.1` calibration + `FULL_COLD` breakthrough): [`runs/phase1b_v31/phase1b_v31_report.png`](../runs/phase1b_v31/phase1b_v31_report.png), [`runs/phase1b_v31/phase1b_v31_analysis.json`](../runs/phase1b_v31/phase1b_v31_analysis.json)
- Phase 2 (`v3.1` Scaling + `Multi-PERM12` + `8×8` Flux Audit + `2.0M` Tournament): [`runs/phase2_v31/phase2_v31_report.png`](../runs/phase2_v31/phase2_v31_report.png), [`runs/phase2_v31/phase2_v31_analysis.json`](../runs/phase2_v31/phase2_v31_analysis.json)

---

## 4. Honest Scientific Diagnosis: Boundaries & Limitations of `TCLG v3.1`

On the strict Bedau–Packard classification scale, **`TCLG v3.1-verified` achieves a substantial, formally verified advance inside Bedau Class 3 (including the first purely endogenous Class 3 in uniform light via flux-verified 2–3-tier biogenic food webs), while clearly delineating the remaining barrier to Bedau Class 4:**

1. **The Polymer-Length Wall (`mCl ≈ 2.7`, `cl12 < 2.1`, `H_bnd lumens = 0`):**  
   At `T = 0.0003` with `E_bond = 3` and prebiotic dimer ligation (`0.05`), steady-state polymer length stays near 2–4 monomers. Consequently, even though Pillar 3's semipermeable `H`-membrane physics works cleanly on engineered `6×6` rings (`Control 6: ≥3.85×` biogenic retention), chains never spontaneously grow long enough (`L ≥ 12–20`) to close covalent hollow `H`-vesicles or form multi-gene modular polymers.
2. **Rapid Equilibration (`< 30k` steps) & Stationary `JSD` up to `2.0M`:**  
   Because `K12` keys are local 2–4-mer motifs and `DEFAULT_CHEM_V3` places `LOCK_POLY (d=0)` on a reachable dimer (`R7—R2, geo=0`), populations reach their stationary adaptive attractor before step `30,000`. This explains both the flat historical distance `JSD_K12(0.1M → 1.4M)` and the `48/48` (+ `8/8` `30k vs 2.0M`) parity in the passive `iso_tag` fossil tournament.
3. **Blind Chemistry Sensitivity of `LOCK_POLY` (`Multi-PERM12`):**  
   While UV photolysis guarantees `5/5` (`40/40`) survival across blind 12-bit chemistries, `poly_d0 > 5%` occurred in only `1/5` blind chemistries (`chem_seed=101: 37.5%`, `303: 4.5%`), because random `PERM8` placement frequently assigns `LOCK_POLY` to branched `geo=3` sites (requiring rare `V_max=3` residues).
4. **Bedau–Packard Sampling Window Sensitivity (`dt = 5k` vs `dt = 20k`):**  
   With `dt = 5k` slices (Phase 1b), the finite empirical neutral shadow cleanly resolves functional novelty (`+6.30σ..+7.13σ`). With coarse `dt = 20k` slices (Phase 2 scaling), `a_star = 3` spans `60k` steps—longer than individual short-polymer lifetimes—biasing `z` negative. Future Class 4 benchmarks must keep `dt ≤ 5k` (or track lineage persistence continuously).

---

## 5. Roadmap for Paper #2 / Next-Generation `TCLG v4.0`

To cross from **Endogenous Bedau Class 3** (`v3.1-verified`) into **True Open-Ended Bedau Class 4**, the single decisive open problem identified by this study is **breaking the polymer-length ceiling (`mCl ≈ 2.7 → L ≥ 12–30`) without violating the 5 Zero-Cheating Axioms**:
- **Processive Template Polymerization & Backbone Stabilization:** Local thermodynamic coupling where a growing nascent strand stabilizes its backbone bond against hydrolysis while still H-bonded to a template (strictly obeying $\Delta\Phi \le 0$ via bond-energy accounting), allowing spontaneous emergence of `12–30`-mer polymers.
- **Spontaneous Covalent Compartmentalization:** Once `L ≥ 16` amphiphilic chains form, Pillar 3's already-verified semipermeable `H`-membrane physics (`6.25×` biogenic retention) can spontaneously close hollow protocells, coupling multi-enzyme biogenic cascades inside physical compartments and enabling true major-transition multilevel selection.
