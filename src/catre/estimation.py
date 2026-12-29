"""Right-censored extreme-value estimation: Gamma/LN MLE, POT-GPD, PyTorch Neural GPD & Bootstrap."""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np
from scipy.optimize import minimize

from .severity import SeverityModel, var_cvar


def simulate_censored_claims(
    sev: SeverityModel,
    n_obs: int,
    policy_limit: float,
    seed: int,
    covariate_effect: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Simulate claims with policy-limit right-censoring and optional covariate z ~ N(0,1).
    Returns (obs_x, is_censored, true_x, z).
    """
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n_obs)
    u = np.clip(rng.random(n_obs), 1e-15, 1.0 - 1e-15)
    if sev.sev_type == 1:
        # Covariate scales beta(z) = beta * exp(covariate_effect * z)
        beta_z = sev.sev2 * np.exp(covariate_effect * z)
        true_x = beta_z * (u ** (-1.0 / sev.sev1) - 1.0)
    elif sev.sev_type == 2:
        true_x = np.exp(sev.sev1 + covariate_effect * z + sev.sev2 * rng.standard_normal(n_obs))
    else:
        true_x = -sev.sev1 * np.exp(covariate_effect * z) * np.log(u)

    is_censored = true_x >= policy_limit
    obs_x = np.minimum(true_x, policy_limit)
    return obs_x, is_censored, true_x, z


def fit_gamma_mle(obs_x: np.ndarray) -> Tuple[float, float]:
    """Naive light-tail Gamma(shape, scale) MLE ignoring right-censoring."""
    x = np.maximum(obs_x, 1e-6)
    m = float(np.mean(x))
    v = float(np.var(x)) + 1e-6
    shape = max(0.1, (m * m) / v)
    scale = max(1e-4, v / m)
    return shape, scale


def fit_lognormal_mle(obs_x: np.ndarray) -> Tuple[float, float]:
    """Naive Lognormal(mu, sigma) MLE ignoring right-censoring."""
    lx = np.log(np.maximum(obs_x, 1e-6))
    return float(np.mean(lx)), max(0.05, float(np.std(lx)))


def fit_gpd_mle(
    exceedances: np.ndarray,
    is_censored: np.ndarray | None = None,
    xi_bounds: Tuple[float, float] = (0.01, 0.95),
    reg_xi: float = 0.0,
) -> Tuple[float, float]:
    """Exact GPD(xi, beta) MLE with optional right-censoring and optional L2 penalty on xi.
    Note: for Lomax(alpha, beta_L) above threshold u, exact GPD parameters are
    xi = 1 / alpha, beta = (beta_L + u) / alpha.
    """
    y = np.maximum(np.asarray(exceedances, dtype=np.float64), 1e-9)
    if is_censored is None:
        cen = np.zeros(y.size, dtype=bool)
    else:
        cen = np.asarray(is_censored, dtype=bool)
    unc = ~cen
    if np.sum(unc) < 5:
        return 0.30, max(1e-2, float(np.mean(y)))

    y_unc = y[unc]
    y_cen = y[cen]

    def nll(params: np.ndarray) -> float:
        xi, log_beta = float(params[0]), float(params[1])
        beta = math.exp(log_beta)
        if xi <= 1e-6:
            ll_u = -y_unc.size * log_beta - float(np.sum(y_unc)) / beta
            ll_c = -float(np.sum(y_cen)) / beta if y_cen.size > 0 else 0.0
            return -(ll_u + ll_c) + reg_xi * xi * xi
        t_u = 1.0 + xi * y_unc / beta
        if np.any(t_u <= 1e-12):
            return 1e12
        ll_u = -y_unc.size * log_beta - (1.0 + 1.0 / xi) * float(np.sum(np.log(t_u)))
        ll_c = 0.0
        if y_cen.size > 0:
            t_c = 1.0 + xi * y_cen / beta
            if np.any(t_c <= 1e-12):
                return 1e12
            ll_c = -(1.0 / xi) * float(np.sum(np.log(t_c)))
        return -(ll_u + ll_c) + reg_xi * (xi - 0.35) ** 2

    beta0 = max(0.1, float(np.mean(y_unc)) * 0.65)
    best_res = None
    for xi0 in (0.20, 0.45):
        res = minimize(
            nll,
            x0=np.array([xi0, math.log(beta0)], dtype=np.float64),
            method="L-BFGS-B",
            bounds=[xi_bounds, (math.log(1e-3), math.log(1e4))],
        )
        if best_res is None or res.fun < best_res.fun:
            best_res = res
    return float(best_res.x[0]), math.exp(float(best_res.x[1]))


def bootstrap_censored_gpd(
    exceedances: np.ndarray,
    is_censored: np.ndarray,
    n_boot: int = 40,
    seed: int = 0,
    reg_xi: float = 0.0,
) -> list[Tuple[float, float]]:
    """Nonparametric bootstrap distribution of censored POT-GPD (xi, beta) estimates."""
    rng = np.random.default_rng(seed)
    n = exceedances.size
    out = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        out.append(fit_gpd_mle(exceedances[idx], is_censored[idx], xi_bounds=(0.02, 0.85), reg_xi=reg_xi))
    return out


def fit_torch_neural_gpd(
    exceedances: np.ndarray,
    is_censored: np.ndarray,
    z_cov: np.ndarray,
    epochs: int = 120,
    lr: float = 2e-2,
    reg_xi: float = 1e-2,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray, dict]:
    """PyTorch covariate-dependent Censored Neural Pareto-Tail Hazard model.
    Outputs per-observation (xi(z), beta(z)) trained with exact right-censored GPD NLL.
    """
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    n = exceedances.size
    y_t = torch.tensor(np.maximum(exceedances, 1e-6), dtype=torch.float64)
    c_t = torch.tensor(is_censored.astype(np.float64), dtype=torch.float64)
    z_t = torch.tensor(z_cov.reshape(-1, 1), dtype=torch.float64)

    class NeuralGPD(nn.Module):
        def __init__(self, init_log_beta: float):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(1, 16),
                nn.Tanh(),
                nn.Linear(16, 2),
            )
            nn.init.zeros_(self.net[-1].weight)
            with torch.no_grad():
                self.net[-1].bias.copy_(torch.tensor([-0.6, init_log_beta], dtype=torch.float64))
            self.double()

        def forward(self, z: torch.Tensor):
            raw = self.net(z)
            # Bounded xi in (0.04, 0.80) prevents finite-sample tail explosion
            xi = 0.04 + 0.76 * torch.sigmoid(raw[:, 0])
            beta = torch.exp(torch.clamp(raw[:, 1], -4.0, 6.0))
            return xi, beta

    init_b = math.log(max(0.1, float(np.mean(exceedances[~is_censored])) * 0.65)) if np.any(~is_censored) else 0.0
    model = NeuralGPD(init_b)

    # Train/val split for honest early stopping
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_val = max(10, int(0.2 * n))
    val_idx = torch.tensor(perm[:n_val], dtype=torch.long)
    tr_idx = torch.tensor(perm[n_val:], dtype=torch.long)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    best_val = float("inf")
    best_state = None
    losses = []

    def loss_fn(idx: torch.Tensor) -> torch.Tensor:
        xi, beta = model(z_t[idx])
        y = y_t[idx]
        cen = c_t[idx]
        log_t = torch.log1p(torch.clamp(xi * y / beta, min=1e-12))
        nll_unc = torch.log(beta) + (1.0 + 1.0 / xi) * log_t
        nll_cen = (1.0 / xi) * log_t
        nll = (1.0 - cen) * nll_unc + cen * nll_cen
        return nll.mean() + reg_xi * ((xi - 0.35) ** 2).mean()

    for ep in range(epochs):
        model.train()
        opt.zero_grad()
        loss = loss_fn(tr_idx)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()

        model.eval()
        with torch.no_grad():
            vloss = float(loss_fn(val_idx).item())
            losses.append(vloss)
            if vloss < best_val:
                best_val = vloss
                best_state = {k: v.clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        xi_hat, beta_hat = model(z_t)
    return (
        xi_hat.numpy(),
        beta_hat.numpy(),
        {"best_val_nll": best_val, "final_epoch": epochs, "val_curve_tail": losses[-5:]},
    )


def estimate_annual_scr_from_spliced(
    body_obs: np.ndarray,
    u_thresh: float,
    tail_prob: float,
    xi: float,
    beta: float,
    lambda_rate: float,
    n_paths: int = 12000,
    seed: int = 999,
    sim_cap: float = 5000.0,
) -> Tuple[float, float, np.ndarray]:
    """Simulate annual aggregate losses under spliced empirical-body + GPD-tail model."""
    rng = np.random.default_rng(seed)
    ns = rng.poisson(lambda_rate, size=n_paths)
    gross = np.zeros(n_paths, dtype=np.float64)
    xi_c = float(np.clip(xi, 0.01, 0.85))
    b_c = float(max(beta, 1e-4))
    for i, n in enumerate(ns):
        if n <= 0:
            continue
        is_t = rng.random(n) < tail_prob
        nt = int(np.sum(is_t))
        nb = n - nt
        s = 0.0
        if nb > 0:
            s += float(np.sum(rng.choice(body_obs, size=nb, replace=True)))
        if nt > 0:
            u = np.clip(rng.random(nt), 1e-12, 1.0 - 1e-12)
            ex = (b_c / xi_c) * (u ** (-xi_c) - 1.0)
            s += float(np.sum(u_thresh + np.minimum(ex, sim_cap)))
        gross[i] = s
    e_g = float(np.mean(gross))
    v995, c995 = var_cvar(gross - e_g, 0.995)
    return max(0.0, v995), max(0.0, c995), gross


def estimate_annual_scr_from_parametric(
    dist_name: str,
    p1: float,
    p2: float,
    lambda_rate: float,
    n_paths: int = 12000,
    seed: int = 999,
) -> Tuple[float, float]:
    """Simulate annual aggregate loss SCR from naive Gamma or Lognormal MLE."""
    rng = np.random.default_rng(seed)
    ns = rng.poisson(lambda_rate, size=n_paths)
    gross = np.zeros(n_paths, dtype=np.float64)
    for i, n in enumerate(ns):
        if n <= 0:
            continue
        if dist_name == "gamma":
            gross[i] = float(np.sum(rng.gamma(shape=p1, scale=p2, size=n)))
        else:
            gross[i] = float(np.sum(np.exp(p1 + p2 * rng.standard_normal(n))))
    e_g = float(np.mean(gross))
    v995, c995 = var_cvar(gross - e_g, 0.995)
    return max(0.0, v995), max(0.0, c995)
