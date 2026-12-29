# cat-reinsurance-ruin-opt

[![CI](https://github.com/nguyenviettruongtoan/cat-reinsurance-ruin-opt/actions/workflows/ci.yml/badge.svg)](https://github.com/nguyenviettruongtoan/cat-reinsurance-ruin-opt/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![C++17](https://img.shields.io/badge/C%2B%2B-17%20native%20core-00599C.svg)](src/cpp/core.cpp)
[![PyTorch](https://img.shields.io/badge/PyTorch-Neural%20GPD-EE4C2C.svg)](src/catre/estimation.py)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**Heavy-tailed catastrophe ruin theory, optimal multi-layer reinsurance contracting (Solvency II / CVaR / Distortion Pricing / Stackelberg Equilibrium), and right-censored PyTorch Neural GPD + Tail-DRO**—powered by a **native C++17 computational core** (`Panjer`, `Tilted Radix-2 FFT`, `Volterra Ruin & Gerber–Shiu`, `Asmussen–Kroese Rare-Event CMC`, `Esscher IS`, and `CRN Multi-Year Solvency Simulator`).

> **Why this engine matters:** In catastrophe reinsurance, textbook light-tail approximations silently fail. This repository verifies every kernel against closed-form analytical ground truth, exposes **three honest negative results** (Esscher IS collapse on heavy tails, finite-sample GPD MLE variance explosion, and the XoL layer-fragmentation paradox), and quantifies the **Solvency II VaR blind spot** (`29.2×` higher 99.9% TVaR under VaR-capped Stop-Loss) and the **Stackelberg monopoly cliff** (`$5.43M` deadweight loss from inelastic heavy-tail demand).

---

## Key Empirical Highlights (All Real Multi-Seed Runs ± 95% CI)

Baseline regional catastrophe portfolio: Poisson $\lambda = 12$, Lomax (Pareto II) $\alpha = 2.2, \beta = 3.0$ ($\mathbb{E}[S] = \$30\text{M}$, $P_I = \$36\text{M}$, $u_0 = \$60\text{M}$, $\text{CoC} = 6\%$, $\rho_R = 0.25$), evaluated across **15 seeds $\times$ 25,000 CRN paths** (375,000 trajectories/policy):

| Policy | EVA TVaR 99.5% ±95% CI | EVA VaR 99.5% | SCR 99.5% | TVaR 99.9% | 10yr Ruin |
|---|---:|---:|---:|---:|---:|
| **SL CVaR-Opt (uncapped)** | **+$4.51M ± 0.04M** | **+$4.51M** | $10.32M | **$10.32M** | **0.093%** |
| SL CVaR (DualPower γ=0.75) | +$4.25M ± 0.04M | +$4.25M | $12.40M | $12.40M | 0.281% |
| XoL (single) / QS+XoL / 3L-Tower | +$2.73M ± 0.05M | +$3.08M | $30.92M | $45.19M | 0.727% |
| SL CVaR (Wang λ=0.35) | +$2.00M ± 0.06M | +$2.00M | $27.67M | $27.67M | 4.817% |
| **SL VaR-Opt (capped)** *(blind spot)* | **-$0.09M ± 0.78M** | +$4.46M | $11.75M | **$301.07M** | **1.788%** |
| Quota-Share (`QS(0.95)`) | -$1.53M ± 0.02M | -$1.27M | $6.15M | $20.69M | 0.032% |
| Uninsured | -$5.16M ± 0.43M | +$0.05M | $98.92M | $389.80M | 10.371% |

* **Exact analytical parity:** C++17 Volterra solver matches closed-form ruin (`2.51e-5` Exp, `6.54e-5` Mix-2-Exp) and Gerber–Shiu Laplace transform (`1.02e-5`).
* **Rare-event IS reversal:** On light-tail Poisson–Exp ($P = 5.98 \times 10^{-5}$), Esscher IS achieves **3,138× VRF**. On heavy-tail Lomax ($\alpha = 2.2$), **Truncated Esscher IS breaks down** (9,364× *worse* variance than crude MC at `$250M`; false `5.5e-17` degeneracy at `$600M`), while **Asmussen–Kroese CMC** achieves **`0.28%` rel SE and 96,850× VRF**.
* **Stackelberg Monopoly Cliff:** Inelastic Stop-Loss demand ($|\varepsilon| = 0.545 < 1$) pushes diversified Stackelberg loading to $\rho_R^* = 11.10 \pm 0.17$ (cliff $\rho_R^{\text{crit}} = 11.26$), creating **`$5.43M ± $0.11M` deadweight loss** vs. Borch–Pareto cooperation (`+$4.51M`). Standalone undiversified reinsurer ($\text{CoC}_R = 6\%$) cannot profitably trade anywhere.
* **Right-Censored Estimation ($L = \$16\text{M}$):** Naive Gamma MLE (`-58.3%` SCR bias) and Uncensored GPD (`-55.2%`) breach Solvency II 0.5% capital **`2.7%–3.3%`** of the time. **PyTorch Neural GPD** cuts $\hat{\xi}$ RMSE by **51%** at $N = 250$ (`0.088` vs. `0.181`); **Bootstrap Tail-DRO** stays below 0.5% breach across all $N$ (`0.15%–0.30%`).
* **Layer-Fragmentation Paradox:** Realistic structuring (`$0.25M`/layer) + ambiguity loading (`0.05k`) drops XoL tower EVA **-34.9%** (`$2.30M → $1.50M` from 1 to 4 layers).
* **Native C++17 Speedup:** **`427.9×`** (Panjer Poisson), **`91.9×`** (Asmussen–Kroese IS), **`79.1×`** (Annual CRN Simulator), **`8.1×`** (Volterra $N_u=500$); honestly **`0.96×`** on large FFT vs. NumPy PocketFFT.

---

## Visual Summary

| Ruin Validation & Rare-Event IS Breakdown | Optimal Treaty Frontier & VaR Blind Spot |
|---|---|
| ![Ruin and IS](reports/figures/fig1_ruin_rare_event.png) | ![Treaty frontier](reports/figures/fig2_treaty_frontier.png) |

| Stackelberg Game & Monopoly Cliff | Right-Censored GPD, Neural GPD & Tail-DRO |
|---|---|
| ![Stackelberg](reports/figures/fig3_stackelberg_equilibrium.png) | ![Estimation](reports/figures/fig4_estimation_censoring.png) |

| Climate Shift, Contagion & Counterparty Default | Tower Fragmentation & C++17 Speedup |
|---|---|
| ![Stress tests](reports/figures/fig5_stress_tests.png) | ![Scaling](reports/figures/fig6_cpp_scaling_ablation.png) |

- Interactive Plotly CDN dashboard (`22.5 KB`): open [dashboard/index.html](dashboard/index.html)
- Full quantitative research paper with derivations and tables: [PAPER.md](PAPER.md)

---

## Repository Structure

```text
cat-reinsurance-ruin-opt/
├── src/
│   ├── cpp/
│   │   ├── core.h / core.cpp       # Native C++17 core (Panjer, tilted FFT, Volterra, AK-CMC, Esscher, CRN)
│   └── catre/
│       ├── build_cpp.py            # Cross-platform MSVC / GCC -O3 build script
│       ├── backend.py              # Runtime ctypes GIL-free C++17 loader + Python fallback
│       ├── _ref.py                 # Pure-Python/NumPy mirror for exact parity testing
│       ├── severity.py             # Compound risk models, exact ruin & Gerber-Shiu analytical ground truth
│       ├── treaties.py             # QS, multi-layer XoL, Stop-Loss treaty decompositions
│       ├── pricing.py              # EV, SD, Wang Transform, Dual-Power, Solvency II SCR/EVA
│       ├── optimizer.py            # Analytical CVaR/VaR SL oracles, Stackelberg game, Bootstrap Tail-DRO
│       ├── estimation.py           # Right-censored POT-GPD MLE, PyTorch Neural GPD, bootstrap
│       └── stats.py                # Student-t 95% confidence intervals
├── experiments/
│   ├── run_all.py                  # Full & --quick reproducible benchmark suite
│   ├── render_artifacts.py         # Generates 6 PNG figures + Plotly dashboard (< 300 KB)
│   └── make_report_docx.py         # Generates Vietnamese Word summary report with embedded figures
├── tests/                          # Mathematical ground truth, C++/Python parity, optimization, estimation, artifacts
├── reports/                        # Committed real CSV/JSON outputs and 6 PNG figures
├── dashboard/index.html            # Interactive Plotly CDN dashboard (22.5 KB)
├── .github/workflows/ci.yml        # Ubuntu CI: builds C++17 core, asserts CPP_AVAILABLE, pytest, smoke run
├── Dockerfile
├── PAPER.md
└── pyproject.toml
```

---

## Quick Start

```bash
# Build native C++17 core (MSVC on Windows, g++ -O3 on Linux/macOS)
PYTHONPATH=src python -m catre.build_cpp

# Run full pytest suite (verifies C++17 parity, exact ruin, theorems, estimation, artifacts)
PYTHONPATH=src pytest -v

# Reproduce full experiments & artifacts (~3.8 min on C++17)
PYTHONPATH=src python -m experiments.run_all
PYTHONPATH=src python -m experiments.render_artifacts
```

### Docker

```bash
docker build -t cat-reinsurance-ruin-opt .
docker run --rm cat-reinsurance-ruin-opt
```

---

## Author

**Nguyen Viet Truong Toan** — Data Science Engineer @ HUIT  
GitHub: [@nguyenviettruongtoan](https://github.com/nguyenviettruongtoan)
