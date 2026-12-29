"""Reinsurance premium principles, Solvency II SCR, and risk-adjusted profit (EVA)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.stats import norm

from .severity import var_cvar


@dataclass(frozen=True)
class PricingConfig:
    primary_loading: float = 0.20      # theta_I
    reins_loading: float = 0.25        # rho_R (expected value loading)
    stddev_loading: float = 0.0        # optional SD loading beta_SD
    wang_lambda: float = 0.0           # optional Wang distortion parameter
    dual_power_gamma: float = 1.0      # 1.0 = risk-neutral; <1 = tail distortion
    coc_rate: float = 0.06             # Solvency II Cost of Capital (6%)
    reins_coc_rate: float = 0.06       # Reinsurer CoC
    var_alpha: float = 0.995           # Solvency II 99.5% 1-year VaR
    fixed_cost_per_layer: float = 0.0  # transaction/structuring cost per XoL/SL layer
    layer_ambiguity_slope: float = 0.0 # extra loading slope per upper layer index
    principle: str = "ev"              # "ev", "sd", "wang", "dual_power"


def distortion_wang(s: np.ndarray, lam: float) -> np.ndarray:
    s_clip = np.clip(s, 1e-12, 1.0 - 1e-12)
    out = norm.cdf(norm.ppf(s_clip) + lam)
    return np.where(s <= 0.0, 0.0, np.where(s >= 1.0, 1.0, out))


def distortion_dual_power(s: np.ndarray, gamma: float) -> np.ndarray:
    s_clip = np.clip(s, 0.0, 1.0)
    return 1.0 - (1.0 - s_clip) ** (1.0 / gamma)


def premium_distortion(samples: np.ndarray, principle: str, param: float) -> float:
    """Compute distortion premium int_0^inf g(S_R(t)) dt using exact sorted order statistics."""
    arr = np.sort(np.maximum(np.asarray(samples, dtype=np.float64), 0.0))
    n = arr.size
    if n == 0 or arr[-1] <= 0.0:
        return 0.0
    # Survival prob above arr[i] is (n - 1 - i) / n; interval width is arr[i] - arr[i-1]
    sf = (n - np.arange(n, dtype=np.float64)) / float(n)
    if principle == "wang":
        g = distortion_wang(sf, param)
    elif principle == "dual_power":
        g = distortion_dual_power(sf, param)
    else:
        g = sf
    diffs = np.empty(n, dtype=np.float64)
    diffs[0] = arr[0]
    diffs[1:] = np.diff(arr)
    return float(np.dot(g, diffs))


def price_ceded(
    ceded: np.ndarray,
    cfg: PricingConfig,
    n_active_layers: int = 0,
    layer_expected: list[float] | None = None,
) -> float:
    """Price ceded loss vector according to chosen premium principle + structuring costs."""
    e_r = float(np.mean(ceded))
    if e_r <= 0.0 and n_active_layers == 0:
        return 0.0
    if cfg.principle == "ev":
        base = (1.0 + cfg.reins_loading) * e_r
    elif cfg.principle == "sd":
        sd_r = float(np.std(ceded))
        base = (1.0 + cfg.reins_loading) * e_r + cfg.stddev_loading * sd_r
    elif cfg.principle == "wang":
        base = premium_distortion(ceded, "wang", cfg.wang_lambda)
    elif cfg.principle == "dual_power":
        base = premium_distortion(ceded, "dual_power", cfg.dual_power_gamma)
    else:
        raise ValueError(f"Unknown principle: {cfg.principle}")

    # Optional layer-wise ambiguity loading for tower fragmentation studies
    ambiguity = 0.0
    if layer_expected is not None and cfg.layer_ambiguity_slope > 0.0:
        for k, e_k in enumerate(layer_expected):
            ambiguity += cfg.layer_ambiguity_slope * k * e_k

    tx_cost = cfg.fixed_cost_per_layer * max(0, n_active_layers)
    return float(base + ambiguity + tx_cost)


def evaluate_treaty_metrics(
    gross: np.ndarray,
    ceded: np.ndarray,
    retained: np.ndarray,
    cfg: PricingConfig,
    primary_premium: float | None = None,
    n_active_layers: int = 0,
    layer_expected: list[float] | None = None,
    premium_override: float | None = None,
) -> dict:
    """Evaluate Solvency II SCR, 99.5%/99.9% TVaR, Economic Value Added (EVA), and reinsurer metrics."""
    e_gross = float(np.mean(gross))
    e_ceded = float(np.mean(ceded))
    e_ret = float(np.mean(retained))
    p_i = (1.0 + cfg.primary_loading) * e_gross if primary_premium is None else float(primary_premium)
    pi_r = (
        price_ceded(ceded, cfg, n_active_layers=n_active_layers, layer_expected=layer_expected)
        if premium_override is None
        else float(premium_override)
    )

    net_loss = retained + pi_r - p_i
    var995, tvar995 = var_cvar(net_loss, cfg.var_alpha)
    var999, tvar999 = var_cvar(net_loss, 0.999)
    # Solvency II regulatory SCR (nonnegative 99.5% unexpected loss)
    scr_var = max(0.0, var995)
    scr_cvar = max(0.0, tvar995)
    # Economic capital relative to expected loss (for theoretical comparisons)
    ec_var995 = max(0.0, float(np.quantile(retained, cfg.var_alpha)) - e_ret)
    ec_cvar995 = max(0.0, var_cvar(retained, cfg.var_alpha)[1] - e_ret)

    exp_profit_i = p_i - pi_r - e_ret
    eva_var = exp_profit_i - cfg.coc_rate * scr_var
    eva_cvar = exp_profit_i - cfg.coc_rate * scr_cvar

    # Reinsurer net loss around expected ceded
    re_net_loss = ceded - pi_r
    _, re_cvar995 = var_cvar(re_net_loss, cfg.var_alpha)
    re_scr = max(0.0, re_cvar995)
    re_profit = pi_r - e_ceded
    re_eva = re_profit - cfg.reins_coc_rate * re_scr

    # 1-year breach probability if insurer holds exactly regulatory SCR + primary net margin
    breach_995 = float(np.mean(net_loss > scr_var + 1e-9)) if scr_var > 0 else float(np.mean(net_loss > 0.0))

    return {
        "e_gross": e_gross,
        "e_ceded": e_ceded,
        "e_retained": e_ret,
        "primary_premium": p_i,
        "reins_premium": pi_r,
        "exp_profit_insurer": exp_profit_i,
        "scr_var995": scr_var,
        "tvar995_net": scr_cvar,
        "var999_net": var999,
        "tvar999_net": tvar999,
        "ec_var995_ret": ec_var995,
        "ec_cvar995_ret": ec_cvar995,
        "eva_var": eva_var,
        "eva_cvar": eva_cvar,
        "reins_profit": re_profit,
        "reins_scr_cvar": re_scr,
        "reins_eva": re_eva,
        "joint_eva": eva_cvar + re_eva,
        "breach_prob_995": breach_995,
        "n_active_layers": n_active_layers,
        "ceded_ratio": e_ceded / e_gross if e_gross > 0 else 0.0,
    }
