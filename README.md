# TCLG — Thermo-Catalytic Lattice Gas (`v3.1-verified`)

**TCLG** (*Thermo-Catalytic Lattice Gas*) is a formally verified, GPU-accelerated Artificial Life substrate designed to investigate spontaneous abiogenesis, endogenous niche construction, and open-ended evolution under strict physical conservation laws. Built on a **"Zero Verbs"** architecture—no `Organism`, `Agent`, `Genome`, `fitness()`, or `select()` primitives, and no named enzyme types—all metabolism, replication, predation, and multi-tier biogenic food webs emerge purely from local 2×2 Margolus block interactions of 8 unspecialized residues (`R0..R7`) and 48 combinatorial substrates `S(L, tag)` inside a `uint8 × 4` lattice, governed by a formally proved strict Lyapunov potential $\Phi(t+1) \le \Phi(t)$.

---

## Key Results (`v2.1-verified` vs `v3.1-verified`)

| Benchmark / Metric | `v2.1-verified` (`8a0e10b`) | `v3.1-verified` (`03a4294`) |
| :--- | :---: | :---: |
| **Formal UNSAT Proof + Fuzz Bridge** | 44,064 cases + 200k blocks (0 violations) | **26,970 cases + 224k blocks (0 violations)** |
| **Immutable Contract Tests / Controls** | 12/12 `pytest` · 4/4 viability | **15/15 `pytest` · 6/6 viability** |
| **CPU ↔ GPU Bitwise Equivalence (T4)** | 100% exact (`0` diffs) | **100% exact (`0` diffs, incl. passive `iso_tag`)** |
| **Endogenous Bedau Class 3 (`FULL_COLD`, uniform light)** | Not sustained (`~0σ`) | **`+6.30σ / +6.52σ`** (vs `-0.26σ` without bio-tags, 0 bloat) |
| **Functional Diversity `D_func` at `256×256` (1.0M steps)** | `197.4` (`9.3 / 1k mon`) | **`565.8`** (`SYN_COLD`, **2.9×**) · **`847.7`** (`FULL_COLD`) |
| **Area Scaling Exponent $\gamma$ ($D_{\text{func}} \sim \text{Area}^\gamma$)** | `0.630` | **`0.763`** (`SYN_COLD`) · **`0.713`** (`FULL_COLD`) |
| **Within-World Spatial Divergence (`256²`, `max_band_JSD`)** | `0.015` | **`0.0705`** (**4.7×**) |
| **Flux-Verified Biogenic Food Webs (`>=10` events / 5k steps)** | N/A | **2–3 active tiers** (`8.1%–10.2%` sec./tert. flux; structural 4–5 tiers) |
| **Blind Chemistry Survival (`Multi-PERM8` / `Multi-PERM12`)** | 5/5 chemistries | **5/5 chemistries (`40/40` worlds alive)** |

### Summary Figures & Formal Certificates
- **Phase 1b (`v3.1` Calibration & `FULL_COLD` Class 3 Breakthrough):** [`docs/figures/phase1b_v31_report.png`](docs/figures/phase1b_v31_report.png)
- **Phase 2 (Finite-Size Scaling `64→256`, `Multi-PERM12`, `8×8` Flux Audit, `2.0M` Tournament):** [`docs/figures/phase2_v31_report.png`](docs/figures/phase2_v31_report.png)
- **Full Comparative Scientific Report:** [`docs/TCLG_FINAL_REPORT.md`](docs/TCLG_FINAL_REPORT.md)
- **Formal UNSAT Certificates:** [`verification/formal_certificate_v31.json`](verification/formal_certificate_v31.json) · [`verification/formal_certificate_v21.json`](verification/formal_certificate_v21.json)
- **Specifications:** [`spec/physics_v3.md`](spec/physics_v3.md) · [`spec/physics_v2.md`](spec/physics_v2.md)

![TCLG v3.1 Phase 1b Report](docs/figures/phase1b_v31_report.png)

![TCLG v3.1 Phase 2 Report](docs/figures/phase2_v31_report.png)

---

## Quick Reproduction

### 1. Local Verification (CPU — Python 3.11+, NumPy, pytest)
```bash
# Immutable contract tests (5 No-Cheating Axioms, Zero Verbs, D4 invariance, strict Lyapunov, v3.0 compat)
pytest -v tests/test_contract_v3.py
pytest -v tests/test_contract_v2.py

# Exhaustive combinatorial UNSAT proof + 224,000-block differential fuzz bridge
python3 -m verification.verify_tclg3_formal

# 6 constructive viability controls (Autotroph, Dark Syntroph, 12-bit Predator, Negative Gas, 3-step Biogenic Cascade, Semipermeable H-Protocell)
python3 -m scripts.check_viability_v3
```

### 2. GPU Verification & Interactive Reproduction (Google Colab T4 / CUDA)
- Open and run [`notebooks/reproduce_tclg_v31.ipynb`](notebooks/reproduce_tclg_v31.ipynb) (~3–5 min on a free Colab T4 GPU; automatically falls back to a short CPU run if no GPU is present).
- Or run the full T4 bitwise equivalence & throughput benchmark directly:
```bash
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
  title        = {TCLG: Thermodynamic Cellular Life Generator (v3.1-verified)},
  year         = {2026},
  version      = {3.1-verified},
  url          = {https://github.com/scientific-cooperative-endfield/tclg-alife},
  note         = {Zero-Verbs Thermodynamic Artificial Life Substrate with Formal UNSAT Lyapunov Verification},
  doi          = {10.5281/zenodo.PENDING}
}
```
