# Heavy-Tailed Catastrophe Ruin Theory, Optimal Multi-Layer Reinsurance, and Right-Censored Tail-DRO

**Author:** Nguyen Viet Truong Toan (Data Science Engineer @ HUIT)  
**Repository:** `nguyenviettruongtoan/cat-reinsurance-ruin-opt`  
**Date:** December 2026

---

## Abstract

Catastrophe risk transfer sits at the intersection of heavy-tailed probability theory, high-performance numerical computing, regulatory capital optimization (Solvency II), strategic game theory, and censored extreme-value statistics. Practitioners routinely evaluate reinsurance treaties with crude Monte Carlo or light-tailed parametric surrogates, optimize strictly against regulatory 99.5% Value-at-Risk (VaR), and fit tail models while ignoring policy-limit right-censoring.

We build `cat-reinsurance-ruin-opt`—a reproducible **native C++17** actuarial engine (compiled via MSVC on Windows and GCC `-O3` on Linux CI/Docker, paired with a line-for-line Python/NumPy parity mirror) implementing **Panjer $(a,b,0)$ recursion**, **exponentially tilted Cooley–Tukey Radix-2 FFT**, **trapezoidal Volterra integral equation solvers** for Cramér–Lundberg ruin and **Gerber–Shiu** expected discounted penalty functions, **Asmussen–Kroese (2006)** conditional Monte Carlo, **Esscher exponential-tilting importance sampling**, and a multi-year Solvency II Common-Random-Numbers (CRN) simulator with correlated wrong-way counterparty default. Coupling this engine with exact analytical optimal-treaty theorems, distortion pricing (Wang Transform & Dual-Power), a **Stackelberg reinsurer–insurer game**, a **PyTorch covariate-dependent right-censored Neural GPD**, and **Bootstrap Tail-DRO**, we establish six empirical findings across multi-seed experiments with 95% Student-$t$ confidence intervals:

1. **Exact Ground-Truth Verification & Heavy-Tail IS Breakdown:** Our C++17 Volterra solver matches closed-form ruin and Gerber–Shiu Laplace transforms to $1.02\text{–}6.54 \times 10^{-5}$. On light-tailed compound Poisson–Exponential tails ($x = 65$, $P = 5.98 \times 10^{-5}$), Esscher IS achieves a **3,138$\times$ variance reduction factor (VRF)**. On heavy-tailed Lomax ($\alpha = 2.2$, $x = 250\text{–}600$), however, truncated-MGF Esscher IS **catastrophically breaks down** (9,364$\times$ *higher* variance than crude MC at $x=250$; false collapse to $5.50 \times 10^{-17}$ at $x=600$), whereas **Asmussen–Kroese CMC** maintains bounded relative error (`0.28%`) and delivers **96,850$\times$ VRF**.
2. **The Solvency II VaR Blind Spot:** Across 15 seeds $\times$ 25,000 CRN paths (375,000 trajectories/policy), the Cai–Tan (2007) VaR-optimal capped Stop-Loss (`SL-VaR(D=41.5, L=93.1)`) appears near-optimal on regulatory `EVA_VaR` (`+$4.46M`), yet leaves 1-in-1,000-year losses exposed: `TVaR_99.9` reaches **`$301.07M`** vs. **`$10.32M`** for uncapped CVaR-optimal Stop-Loss (**29.2$\times$ worse**), inflating 10-year ruin probability **19.2$\times$** (`1.79%` vs. `0.093%`).
3. **Inelastic Demand Monopoly Cliff & Nondiversification Trap:** Because regular variation implies strictly inelastic Stop-Loss demand ($|\varepsilon| \approx (\alpha - 1)/\alpha = 0.545 < 1$), even a globally diversified monopolistic Stackelberg reinsurer ($\text{CoC}_R = 0.8\%$) drives loading $\rho_R^*$ straight to the analytical regulatory shut-off cliff ($\rho_R^{\text{crit}} = 11.26$; empirical **$11.10 \pm 0.17$**), imposing **`$5.43M ± $0.11M` deadweight loss** relative to Borch–Pareto cooperation (`+$4.51M` vs. `-$0.92M`). A standalone undiversified reinsurer ($\text{CoC}_R = 6\%$) cannot profitably trade at any loading.
4. **Right-Censoring Bias vs. Finite-Sample Variance Explosion:** Ignoring policy-limit censoring at `$16M` biases 99.5% SCR downward by **`-58.3%`** (Gamma MLE) and **`-55.2%`** (uncensored POT-GPD), causing **`2.7%–3.3%`** breach rates ($>5\times$ above Solvency II's 0.5% target). Exact right-censored GPD eliminates bias (`-0.005` at $N=5{,}000$), yet suffers severe small-sample variance (`±67.7%` to `±106.8%` SCR CI at $N=250\text{–}500$). **PyTorch Neural GPD** achieves the lowest $\hat{\xi}$ RMSE at *every* sample size (`0.088` vs. `0.181` at $N=250$, **-51%**), while **Bootstrap Tail-DRO** enforces conservative adequacy (`0.15%–0.30%` breach rate across all $N$).
5. **Adversarial Stress Regimes:** Under climate tail-thickening and +30% storm surge ($\alpha=1.70, \lambda=15.6$), uninsured 10-year ruin hits `35.5%` and VaR-capped SL drops to `-$21.45M` EVA while uncapped SL stays positive (`+$0.96M`, `1.49%` ruin). Under wrong-way reinsurer default at `$60M` ceded (40% recovery), `TVaR_99.9` jumps **24.8$\times$** (`$10.57M → $262.06M`) and 10-year ruin leaps **43$\times$** (`0.11% → 4.91%`).
6. **Layer-Fragmentation Paradox & Systems Scaling:** Under realistic structuring costs (`$0.25M`/layer) and ambiguity loading (`0.05k`), splitting an XoL tower from 1 to 4 layers *destroys* **34.9%** of net EVA (`$2.30M → $1.50M`). Native C++17 delivers **427.9$\times$** speedup on Panjer recursion, **91.9$\times$** on Asmussen–Kroese IS, and **79.1$\times$** on CRN simulation—while honestly matching NumPy's PocketFFT (`0.96×`) on pure FFT.

---

## 1. Mathematical Formulation

### 1.1 Compound Risk Model and Heavy-Tail Ruin
Let annual aggregate catastrophe loss be $S = \sum_{i=1}^{N} X_i$, where $N \sim \text{Poisson}(\lambda)$ or $\text{NegBin}(r, p)$ (variance-to-mean ratio $1/p \ge 1$ capturing storm clustering) and $X_i \stackrel{\text{i.i.d.}}{\sim} F_X$ on $(0, \infty)$. Our baseline regional property-catastrophe book (in USD millions) sets $\lambda = 12$ and **Lomax (Pareto Type II)** severity $\bar{F}(x) = (1 + x/\beta)^{-\alpha}$ with $\alpha = 2.2$, $\beta = 3.0$ ($\mu = 2.5\text{M}$, $\text{SD} = 8.29\text{M}$, $\mathbb{E}[S] = 30.0\text{M}$, primary loading $\theta_I = 0.20 \implies P_I = 36.0\text{M}$, initial surplus $u_0 = 60.0\text{M}$).

Because $M_X(t) = \infty$ for all $t > 0$, the classical Lundberg adjustment coefficient fails to exist. We compute exact aggregate distributions and infinite-horizon ruin probabilities using:
- **Panjer $(a,b,0)$ Recursion:** $g_k = (1 - a p_0)^{-1} \sum_{j=1}^{\min(k,M)} (a + bj/k) p_j g_{k-j}$ in $O(K^2)$.
- **Exponentially Tilted Radix-2 FFT (Grübel–Hermesmeier 1999):** $p_k \mapsto e^{-\tau k} p_k$ before applying the frequency PGF in Fourier space, eliminating wrap-around aliasing in $O(K \log K)$.
- **Implicit Trapezoidal Volterra Solver:** Discretizing $\psi(u) = \frac{\lambda}{c}\int_u^\infty \bar{F}(y)\,dy + \frac{\lambda}{c}\int_0^u \bar{F}(u-y)\psi(y)\,dy$ (and Dickson–Hipp $\mathcal{T}_\rho$ renewal equation for Gerber–Shiu discounted penalty $\phi_\delta(u)$).
- **Asmussen–Kroese (2006) Conditional Monte Carlo:** Exploiting exchangeability to avoid indicator variance collapse on subexponential sums:
  $$P\!\left(\sum_{i=1}^n X_i > x\right) = n\,\mathbb{E}\!\left[\bar{F}\!\left(\max\bigl(M_{n-1},\, x - S_{n-1}\bigr)\right)\right].$$

### 1.2 Exact Solvency-II-CoC Optimal Stop-Loss Theorem
Consider minimizing expected net outflow plus Cost-of-Capital ($\eta = 0.06$) on $\text{CVaR}_\alpha$ ($\alpha = 0.995$) under expected-value reinsurance pricing $\Pi(R) = (1 + \rho_R)\mathbb{E}[R]$ for uncapped Stop-Loss $R = (S - D)_+$:

$$J(D) = \mathbb{E}[S] + \bigl(\rho_R + \eta(1+\rho_R)\bigr)\mathbb{E}[(S-D)_+] + \eta\,\text{CVaR}_\alpha(S \wedge D).$$

For $D < \text{VaR}_\alpha(S)$, $\text{CVaR}_\alpha(S \wedge D) = D$, yielding the exact interior first-order condition:
$$\bar{F}_S(D^*) = \frac{\eta}{\rho_R + \eta(1+\rho_R)} = \frac{1}{1 + \rho_R(1 + 1/\eta)},$$
with regulatory shut-off phase transition at $\rho_R^{\text{crit}} = \frac{\eta \alpha}{(1-\alpha)(1+\eta)} = 11.26$ (for $\alpha = 0.995, \eta = 0.06$), beyond which $D^* = \infty$ (no reinsurance). Under regulatory **VaR** instead of CVaR (Cai & Tan 2007), the optimal contract truncates strictly at $D^* + L^* = \text{VaR}_\alpha(S)$, eliminating coverage for losses exceeding the 1-in-200-year quantile.

### 1.3 Inelastic Demand in the Stackelberg Reinsurance Game
For regularly varying $S$ with tail index $\alpha$, $D^*(\rho_R) \propto \rho_R^{1/\alpha}$, so expected ceded excess scales as $\mathbb{E}[(S - D^*)_+] \propto \rho_R^{-(\alpha - 1)/\alpha}$. Hence $|\varepsilon| = (\alpha - 1)/\alpha = 1.2 / 2.2 = 0.545 < 1$, making reinsurer margin $\rho_R \mathbb{E}[(S - D^*)_+] \propto \rho_R^{+0.455}$ **strictly increasing** up to $\rho_R^{\text{crit}} = 11.26$.

### 1.4 Right-Censored POT-GPD & PyTorch Neural Tail Hazard
Historical claims are observed right-censored at policy limit $L_{\text{obs}} = 16\text{M}$ with exposure/climate covariate $z \sim \mathcal{N}(0, 1)$. Exceedances $y_i = \min(X_i, L_{\text{obs}}) - u > 0$ maximize exact censored GPD log-likelihood:
$$\ell(\xi, \beta) = \sum_{i \in \mathcal{U}} \left[-\log\beta - \left(1 + \frac{1}{\xi}\right)\log\!\left(1 + \frac{\xi y_i}{\beta}\right)\right] + \sum_{i \in \mathcal{C}} \left[-\frac{1}{\xi}\log\!\left(1 + \frac{\xi y_i}{\beta}\right)\right].$$
Our PyTorch `NeuralGPD` maps $z \mapsto (\xi(z), \beta(z))$ with bounded $\xi \in (0.04, 0.80)$, L2 tail regularization toward `0.35`, AdamW optimization, and validation-split early stopping. **Bootstrap Tail-DRO** solves for the optimal Stop-Loss retention under the 90th-percentile worst-case bootstrap $(\xi, \beta)$.

---

## 2. Empirical Results (All Real Runs, Multi-Seed ± 95% CI)

### 2.1 Ground-Truth Validation & Rare-Event Simulation (Exp 1)
C++17 Volterra solver accuracy vs. exact analytical formulas:
- Exponential ruin max absolute error: **`2.51e-05`**
- Mixture-of-2-Exponentials ruin max absolute error: **`6.54e-05`**
- Gerber–Shiu Laplace transform ($\delta = 0.5$) max absolute error: **`1.02e-05`**
- Lomax ($\alpha = 2.4$) ratio $\psi(u)/\psi_{\text{EV}}(u)$ at $u = 1{,}000$: **`1.0883`** (illustrating slow $O(1/u)$ Embrechts–Veraverbeke convergence)

**Heavy-Tail Compound Poisson–Lomax ($\alpha=2.2, \beta=3.0, \lambda=6$, 15 seeds $\times$ 25,000 sims):**

| Threshold $x$ | Ground Truth (AK) | Crude MC Rel SE | Trunc. Esscher IS Mean (Rel SE) | Trunc. Esscher VRF | AK CMC Mean ± 95% CI | AK Rel SE | AK VRF |
|---:|---:|---:|---:|---:|---:|---:|---:|
| $80M | 6.76e-3 | 7.72% | 6.79e-3 (6.34%) | 1.49× | 6.75e-3 ± 2.9e-5 | **0.61%** | **163×** |
| $150M | 1.36e-3 | 17.26% | 1.43e-3 (60.84%) | 0.08× | 1.36e-3 ± 3.4e-6 | **0.41%** | **1,738×** |
| $250M | 4.03e-4 | 31.62% | **3.34e-3 (3,060%)** | **0.0001×** | 4.02e-4 ± 8.7e-7 | **0.33%** | **9,184×** |
| $400M | 1.36e-4 | 53.00% | **5.10e-9 (degen.)** | collapse | 1.36e-4 ± 2.3e-7 | **0.29%** | **32,620×** |
| $600M | 5.45e-5 | 86.85% | **5.50e-17 (degen.)** | collapse | 5.45e-5 ± 9.1e-8 | **0.28%** | **96,850×** |

By contrast, on light-tailed Compound Poisson–Exponential ($x = 65$, $P = 5.98 \times 10^{-5}$), exact Esscher IS dominates with **`1.66%` rel SE and `3,138×` VRF** (vs. AK's `29.83%`, `9.7×`).

### 2.2 Reinsurance Treaty Frontier & Solvency II VaR Blind Spot (Exp 2)
Evaluated over **15 seeds $\times$ 25,000 CRN paths** (10-year ruin: 15 seeds $\times$ 10,000 paths):

| Policy | Treaty | EVA TVaR 99.5% ±95% CI | EVA VaR 99.5% | SCR 99.5% ($M) | TVaR 99.9% ($M) | 10yr Ruin (%) |
|---|---|---:|---:|---:|---:|---:|
| **SL CVaR-Opt (uncapped)** | `SL-CVaR(D=41.5)` | **+$4.51M ± 0.04M** | **+$4.51M** | $10.32M | **$10.32M** | **0.093%** |
| SL CVaR (DualPower γ=0.75) | `SL(D=43.8)` | +$4.25M ± 0.04M | +$4.25M | $12.40M | $12.40M | 0.281% |
| XoL 3-Layer Tower | `Tower-3L` | +$2.73M ± 0.05M | +$3.08M | $30.92M | $45.19M | 0.727% |
| QS + XoL | `QS(0.00)+XoL(d=10.63)` | +$2.73M ± 0.05M | +$3.08M | $30.92M | $45.19M | 0.727% |
| XoL (single) | `XoL(d=10.63)` | +$2.73M ± 0.05M | +$3.08M | $30.92M | $45.19M | 0.727% |
| SL CVaR (Wang λ=0.35) | `SL(D=59.4)` | +$2.00M ± 0.06M | +$2.00M | $27.67M | $27.67M | 4.817% |
| **SL VaR-Opt (capped)** | `SL-VaR(D=41.5,L=93.1)` | **-$0.09M ± 0.78M** | +$4.46M | $11.75M | **$301.07M** | **1.788%** |
| Quota-Share | `QS(0.95)` | -$1.53M ± 0.02M | -$1.27M | $6.15M | $20.69M | 0.032% |
| Uninsured | `Uninsured` | -$5.16M ± 0.43M | +$0.05M | $98.92M | $389.80M | 10.371% |

### 2.3 Stackelberg Game vs. Cooperative Borch–Pareto (Exp 3)
Across 10 independent seeds (`25,000` paths each):
- Analytical shut-off cliff: **$\rho_R^{\text{crit}} = 11.26$**
- Diversified global reinsurer ($\text{CoC}_R = 0.8\%$): Stackelberg **$\rho_R^* = 11.10 \pm 0.17$**, retention **$D^* = \$134.01\text{M} \pm 2.08\text{M}$**, insurer EVA `-$4.80M`, reinsurer EVA `+$4.00M`, joint EVA **`-$0.92M ± $0.19M`**.
- Cooperative Borch–Pareto joint EVA: **`+$4.51M ± $0.10M`** → **Deadweight Loss = `$5.43M ± $0.11M`**.
- Uninsured joint EVA: `-$5.23M`. Standalone undiversified reinsurer ($\text{CoC}_R = 6\%$): best profit = `$0.00M` (no profitable contract exists — *Ibragimov–Jaffee–Walden nondiversification trap*).

### 2.4 Right-Censored Estimation & Tail-DRO (Exp 4)
True $\xi = 1/2.2 = 0.4545$, true 99.5% SCR = `$106.87M`, oracle EVA = `$4.39M`, policy limit = `$16M` (10 seeds/sample size):

| $N$ | Method | $\hat{\xi}$ Bias | $\hat{\xi}$ RMSE | 99.5% SCR Error ±95% CI | Breach Rate (Target 0.5%) | EVA Regret ($M) |
|---:|---|---:|---:|---:|---:|---:|
| 250 | Naive Gamma MLE | — | — | -58.6% ± 3.0% | **3.26%** | $0.035 |
| 250 | Uncensored POT-GPD | -0.360 | 0.370 | -55.3% ± 4.2% | **2.84%** | $0.035 |
| 250 | Censored POT-GPD (unreg) | -0.022 | 0.181 | +31.8% ± **67.7%** | 0.98% | $0.054 |
| 250 | Censored POT-GPD (L2 reg) | -0.044 | 0.155 | +3.4% ± 38.1% | 1.00% | $0.043 |
| 250 | **PyTorch Neural GPD (cov)** | -0.074 | **0.088** | -16.4% ± 19.0% | 0.96% | $0.037 |
| 250 | **Bootstrap Tail-DRO** | +0.242 | 0.292 | +283.9% ± 191.4% | **0.22%** | $0.130 |
| 5,000 | Naive Gamma MLE | — | — | -58.3% ± 0.8% | **3.15%** | $0.014 |
| 5,000 | Uncensored POT-GPD | -0.351 | 0.354 | -55.2% ± 1.9% | **2.71%** | $0.016 |
| 5,000 | Censored POT-GPD (unreg) | **-0.005** | 0.046 | +5.0% ± 15.6% | **0.50%** | **$0.005** |
| 5,000 | Censored POT-GPD (L2 reg) | -0.006 | 0.045 | +5.5% ± 12.9% | 0.47% | $0.006 |
| 5,000 | **PyTorch Neural GPD (cov)** | -0.039 | **0.045** | -9.6% ± 6.9% | 0.62% | $0.012 |
| 5,000 | **Bootstrap Tail-DRO** | +0.054 | 0.069 | +34.3% ± 21.1% | **0.30%** | $0.014 |

### 2.5 Stress Tests, Tower Fragmentation & C++17 Scaling (Exp 5 & 6)
- **Climate shift ($\alpha = 1.70, \lambda = 15.6$):** Uninsured EVA plunges to `-$29.39M` (`35.5%` 10yr ruin); VaR-capped SL collapses to `-$21.45M` (`9.45%` ruin); uncapped SL CVaR-Opt remains positive (`+$0.96M`, `1.49%` ruin).
- **NegBin contagion (Var/Mean $1.0 \to 4.0$):** Single XoL degrades from `$2.68M` (`1.0%` ruin) to `$0.83M` (`7.8%` ruin), while Aggregate Stop-Loss holds 10yr ruin flat (`0.13% → 0.18%`).
- **Wrong-way counterparty default (40% recovery above `$60M`):** `TVaR_99.5` increases `11.5×` (`$10.57M → $121.90M`), `TVaR_99.9` increases `24.8×` (`→ $262.06M`), EVA flips `+$4.48M → -$3.05M`, and 10yr ruin jumps `43×` (`0.11% → 4.91%`).
- **Layer-Fragmentation Paradox:** Frictionless XoL tower EVA is flat (`$2.561M`, `K = 1..4`); under `$0.25M`/layer cost and `0.05k` ambiguity loading, EVA drops monotonically `-34.9%` (`$2.30M → $2.03M → $1.76M → $1.50M`).
- **C++17 Throughput vs. Python/NumPy Mirror:** Panjer Poisson `427.9×` ($K=2048$: `424.7 ms → 0.99 ms`; $K=4096$: `914.2 ms → 2.14 ms`), Asmussen–Kroese IS `91.9×` (`1,448.3 ms → 15.75 ms`), Annual CRN Simulator `79.1×` (`2,247.6 ms → 28.40 ms`), Volterra Ruin `8.1×` ($N_u=500$) / `2.1×` ($N_u=4000$), Tilted Radix-2 FFT `2.3×` ($N=16{,}384$) / `0.96×` ($N=262{,}144$ vs. NumPy PocketFFT).

---

## 3. Honest Limitations & Future Work
1. **Calibrated Ground-Truth Simulation:** Parameters match realistic regional property-catastrophe scales (USD millions, Solvency II 6% CoC, 99.5% 1-year VaR) to expose exact analytical ground truths (ruin curves, optimal retention, true $\xi$); validating on multi-peril proprietary bordereaux (with IBNR reporting lags) is natural follow-on work.
2. **Stationary Multi-Year Surplus & Deterministic Default:** Multi-year rollouts sample i.i.d. annual catastrophe years without dynamic capital replenishment, and counterparty default uses a single threshold rather than a stochastic copula.
3. **Bootstrap Tail-DRO Conservatism:** Fixed 90% quantile DRO heavily buffers SCR at $N = 250$ (`+284%`); adaptive conformal or Wasserstein radius calibration shrinking at $O(N^{-1/2})$ would tighten capital efficiency while preserving target coverage.
4. **Hand-Rolled FFT vs. SIMD Libraries:** Our zero-dependency C++17 Radix-2 FFT guarantees determinism and portability but matches rather than beats NumPy's PocketFFT at $N = 262{,}144$.

---

## 4. References
- Asmussen, S., & Kroese, D. P. (2006). Improved algorithms for rare event simulation with heavy tails. *Advances in Applied Probability*, 38(2), 545–558.
- Cai, J., & Tan, K. S. (2007). Optimal retention for a stop-loss reinsurance under the VaR and CTE risk measures. *ASTIN Bulletin*, 37(1), 93–112.
- Embrechts, P., & Veraverbeke, N. (1982). Estimates for the probability of ruin with special emphasis on the possibility of large claims. *Insurance: Mathematics and Economics*, 1(1), 55–72.
- Grübel, R., & Hermesmeier, R. (1999). Computation of compound distributions I: Aliasing errors and exponential tilting. *ASTIN Bulletin*, 29(2), 197–214.
- Ibragimov, R., Jaffee, D., & Walden, J. (2009). Nondiversification traps in catastrophe insurance markets. *Review of Financial Studies*, 22(3), 959–993.
