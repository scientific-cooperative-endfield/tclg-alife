# TCLG — Thermo-Catalytic Lattice Gas (`v3.1-verified`)

**TCLG** (*Thermo-Catalytic Lattice Gas*) is a formally verified, GPU-accelerated Artificial Life substrate designed to investigate spontaneous prebiotic self-organization, endogenous niche construction, and the physical boundaries of open-ended evolution under strict conservation laws.

Built on a **"Zero Organism-Level Verbs"** architecture—with no `Organism`, `Agent`, `Genome`, `fitness()`, or `select()` primitives, and no hardcoded polymeric enzyme types—all polymer assembly, autocatalytic cycling, cross-feeding (syntrophy), and multi-tier biogenic food webs emerge from local 2×2 Margolus block interactions of **8 physico-chemically typed monomers** (`R0..R7`: 4 polar, 4 hydrophobic with enhanced cleavage/lysis resistance; 6 linear $V_{\max}=2$, 2 branching $V_{\max}=3$) and **48 combinatorial substrates** `S(L, tag)` inside a `uint8 × 4` lattice.

All 14 closed-system autonomous transition rules obey a formally proved monotone **Lyapunov inequality** $\Phi(t+1) \le \Phi(t)$ (strictly dissipative on all 10 reaction classes, iso-energetic on diffusion/rearrangement), driven out of equilibrium solely by external photic energy inflow (`photo_inflow`).

---

## Visual Overview (`128×128`, `FULL_COLD v3.1`, `t = 0 → 1,000,000`)

Starting from an abiotic monomeric soup (`t = 0`: 3,352 free monomers, 0 bonds, 0% biogenic substrates), the system undergoes spontaneous catalytic ignition and sustains a dense polymer ecology for 1,000,000 steps (~6,941 monomers with ~75% covalently bonded, 3,208 bonds, 55 branching hubs, and 33.3% biogenic substrate share) without any explicit fitness function or organism primitives.

![TCLG v3.1 2D Lattice Evolution](docs/figures/full_cold_v31_evolution.png)

---

## Key Results (`v2.1-verified` vs `v3.1-verified`)

| Benchmark / Metric | `v2.1-verified` (`8a0e10b`) | `v3.1-verified` (`03a4294`) |
| :--- | :---: | :---: |
| **Z3 SMT Formal Proof (Non-Vacuity + Lyapunov)** | — | **15/15 SAT (non-vacuous) · 15/15 UNSAT ($\Phi' > \Phi$)** |
| **CUDA Runtime Spec-to-Code Audit (`photo_inflow = 0`)** | — | **27,600 world-steps · 14,745,600 blocks (`0` violations)** |
| **Exhaustive Combinatorial Proof + CPU Fuzz Bridge** | 44,064 cases + 200k blocks (`0` violations) | **26,970 cases + 224k blocks (`0` violations)** |
| **Immutable Contract Tests / Viability Controls** | 12/12 `pytest` · 4/4 viability | **15/15 `pytest` · 6/6 viability** |
| **CPU ↔ GPU Bitwise Equivalence (T4)** | 100% exact (`0` diffs) | **100% exact (`0` diffs, incl. passive `iso_tag`)** |
| **Endogenous Bedau Class 3 (`FULL_COLD`, uniform light)** | Not sustained (`~0σ`) | **`+6.30σ / +6.52σ`** (vs `-0.26σ` without bio-tags, 0 bloat) |
| **Functional Diversity `D_func` at `256×256` (1.0M steps)** | `197.4` (`9.3 / 1k mon`) | **`565.8`** (`SYN_COLD`, **2.9×**) · **`847.7`** (`FULL_COLD`) |
| **Species-Area Scaling Exponent $\gamma$ ($D_{\text{func}} \sim \text{Area}^\gamma$)** | `0.630` | **`0.763`** (`SYN_COLD`) · **`0.713`** (`FULL_COLD`) |
| **Within-World Spatial Divergence (`256²`, `max_band_JSD`)** | `0.015` | **`0.0705`** (**4.7×**) |
| **Flux-Verified Biogenic Food Webs (`>=10` events / 5k steps)** | N/A | **2–3 active tiers + ash mineralization** (`8.1%–10.2%` sec./tert. flux) |
| **Multi-Seed Chemistry Survival (`Multi-PERM8` / `Multi-PERM12`)** | 5/5 chemistries | **5/5 chemistries (`40/40` worlds alive)** |

### Summary Figures & Formal Certificates
- **Phase 1b (`v3.1` Calibration & `FULL_COLD` Class 3 Novelty):** [`docs/figures/phase1b_v31_report.png`](docs/figures/phase1b_v31_report.png)
- **Phase 2 (Finite-Size Scaling `64→256`, `Multi-PERM12`, `8×8` Flux Audit, `2.0M` Tournament):** [`docs/figures/phase2_v31_report.png`](docs/figures/phase2_v31_report.png)
- **Full Comparative Scientific Report:** [`docs/TCLG_FINAL_REPORT.md`](docs/TCLG_FINAL_REPORT.md)
- **Formal Certificates:** [`verification/formal_certificate_v31.json`](verification/formal_certificate_v31.json) · [`verification/formal_certificate_v30.json`](verification/formal_certificate_v30.json) · [`verification/formal_certificate_v21.json`](verification/formal_certificate_v21.json)
- **Specifications:** [`spec/physics_v3.md`](spec/physics_v3.md) · [`spec/physics_v2.md`](spec/physics_v2.md)

![TCLG v3.1 Phase 1b Report](docs/figures/phase1b_v31_report.png)

![TCLG v3.1 Phase 2 Report](docs/figures/phase2_v31_report.png)

---

## Model Assumptions, Honest Scope & Limitations

To keep the scientific claims strictly aligned with the codebase, we explicitly document three architectural boundaries discovered during independent auditing:

1. **Prebiotic Bootstrapping (`build_chemistry_v3`):**
   Analogous to weak non-enzymatic / mineral catalysis on early Earth, free monomers `R1, R3` (abiotic catabolism) and `R0, R2` (ligation) are guaranteed a low-efficiency prebiotic background ($d=1, p=0.05$) across all `chem_seed` instances to overcome finite-time kinetic barriers. In contrast, **all** high-efficiency polymeric catalysts ($d=0$), all 1,024 bio-catabolism keys, template polymerization locks (`LOCK_POLY`), and all catalytic cleavage/lysis target tables (`BOND12_TARGET`, `LYSE12_TARGET`) are assigned purely randomly via `rng.permutation` with no residue specialization.
2. **Micro-Chemical Primitives vs. Emergent Ecology:**
   Template-directed monomer copying (`5_polymerization_poly`, analogous to complementary base-pairing) and catalytic bond cleavage/lysis (internally named `7_predation_bond_break` and `8_predation_lysis`) are local chemical reaction primitives; hydrophobic odd residues (`IS_HYDRO`) carry reduced cleavage/lysis probabilities ($p=0.3$ vs $1.0$). Macroscopic replication networks, syntrophic cross-feeding, and predation emerge without any organism-level rules.
3. **Compartment-Free Barrier & Fossil Tournament Audit (`PC_BROKEN`):**
   Independent positive-control auditing of the Phase 2D passive `iso_tag` Fossil Tournament (`verification/verify_tclg3_gpu_audit.py`) confirmed zero tag leakage (`PC_EMPTY = 100.00%`), but revealed a methodological confounder: against a completely shattered soup (`PC_BROKEN`: `bonds=0, e=0, meta=0`), a mature `100k` population achieved only `52.46%` (`49.27%–54.41%` at 50k steps; `PC_EARLY` `100k vs 15k` = `55.89%`). This occurs because prebiotic re-ignition rapidly restores fragments, while in the absence of membranes, catalysts act as **public goods**—freely cross-ligating (`LIG`) and templating (`POLY`) neighboring tags into **chimeric polymers**. Consequently, the ~50% parity in Phase 2D should **not** be read as a clean test of Darwinian fitness neutrality. Together with flat `JSD_K12` lag curves (Phase 1b Panel D), TCLG `v3.1` is best characterized as a **sustained, non-equilibrium prebiotic catalytic ecology** (pre-cellular soup), demonstrating concretely why physical compartmentalization (membranes) is required for lineage-level Darwinian evolution.

---

## Quick Reproduction & Verification

### 1. Independent Formal & CPU Verification (Python 3.11+, NumPy, pytest, z3-solver)
```bash
# Independent Z3 SMT verification: 15/15 SAT (rule non-vacuity) + 15/15 UNSAT (Lyapunov Phi' <= Phi)
# Requires: pip install z3-solver
python3 -m verification.verify_tclg3_z3_smt

# Exhaustive combinatorial proof + differential CPU fuzz bridge (v3.1 and v2.1)
python3 -m verification.verify_tclg3_formal
python3 -m verification.verify_tclg2_formal

# Immutable contract tests & 6 constructive viability controls
pytest -v tests/test_contract_v3.py tests/test_contract_v2.py
python3 -m scripts.check_viability_v3
```

### 2. GPU Verification & Interactive Reproduction (Google Colab T4 / CUDA)
- Open and run [`notebooks/reproduce_tclg_v31.ipynb`](notebooks/reproduce_tclg_v31.ipynb) (~3–5 min on a free Colab T4 GPU; automatically falls back to a short CPU run if no GPU is present).
- Or run the GPU Spec-to-Code Lyapunov audit, Fossil Tournament positive control, and T4 bitwise equivalence benchmark directly:
```bash
python3 -m verification.verify_tclg3_gpu_audit
python3 -m scripts.phase0_v3_gpu_verify
```

---

## License & Citation

This repository is dual-licensed:
- **Code** (`src/`, `scripts/`, `tests/`, `notebooks/`): **MIT License** — see [`LICENSE`](LICENSE).
- **Documentation, figures, verification certificates, and scientific reports** (`docs/`, `docs/figures/`, `spec/`, `verification/`): **Creative Commons Attribution 4.0 International (CC BY 4.0)** — see [`LICENSE-CC-BY-4.0.txt`](LICENSE-CC-BY-4.0.txt) (attribution required).

If you use this software, data, or figures in your research, please cite the original work (see [`CITATION.cff`](CITATION.cff)):

```bibtex
@software{tclg_v31_verified,
  author       = {Jeanne},
  title        = {TCLG: Thermo-Catalytic Lattice Gas},
  year         = {2026},
  version      = {3.1-verified},
  url          = {https://github.com/scientific-cooperative-endfield/tclg-alife},
  note         = {Formally Verified Thermo-Catalytic Artificial Life Substrate (Z3 SMT + CUDA Spec-to-Code Lyapunov Audit)},
  doi          = {10.5281/zenodo.PENDING}
}
```
