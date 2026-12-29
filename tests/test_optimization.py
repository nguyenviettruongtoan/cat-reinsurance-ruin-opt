"""Optimization, analytical theorem, Stackelberg game & distortion pricing tests."""

import numpy as np
import pytest

from catre.optimizer import (
    analytical_cvar_stop_loss_retention,
    analytical_var_capped_stop_loss,
    optimize_stop_loss,
    solve_stackelberg_stop_loss,
)
from catre.pricing import PricingConfig, evaluate_treaty_metrics, premium_distortion
from catre.severity import var_cvar
from catre.treaties import apply_stop_loss_to_array


def _synth_gross(seed: int = 10, n: int = 40000) -> np.ndarray:
    rng = np.random.default_rng(seed)
    ns = rng.poisson(10.0, size=n)
    out = np.zeros(n, dtype=np.float64)
    for i, k in enumerate(ns):
        if k > 0:
            u = np.clip(rng.random(k), 1e-12, 1.0 - 1e-12)
            out[i] = float(np.sum(3.0 * (u ** (-1.0 / 2.2) - 1.0)))
    return out


def test_analytical_cvar_stop_loss_is_global_optimum():
    gross = _synth_gross(seed=10, n=30000)
    rho_r, coc, alpha = 0.25, 0.06, 0.995
    d_star = analytical_cvar_stop_loss_retention(gross, rho_r, coc, alpha)

    def obj(d: float) -> float:
        ceded, ret = apply_stop_loss_to_array(gross, d, float("inf"))
        pi_r = (1.0 + rho_r) * float(np.mean(ceded))
        _, cvar = var_cvar(ret + pi_r, alpha)
        return float(np.mean(ret)) + pi_r + coc * cvar

    j_star = obj(d_star)
    grid = np.quantile(gross, np.linspace(0.05, 0.998, 120))
    j_min_grid = min(obj(float(d)) for d in grid)
    assert j_star <= j_min_grid + 0.05 * abs(j_star) * 1e-2 + 0.05


def test_var_capped_stop_loss_reveals_tail_blind_spot():
    gross = _synth_gross(seed=11, n=30000)
    cfg = PricingConfig(primary_loading=0.20, reins_loading=0.25, coc_rate=0.06, var_alpha=0.995)
    t_var, m_var = optimize_stop_loss(gross, cfg, objective="eva_var", capped=True)
    t_cvar, m_cvar = optimize_stop_loss(gross, cfg, objective="eva_cvar", capped=False)
    # Capped VaR-optimal leaves extreme 99.9% tail unhedged!
    assert t_var.sl_l < float("inf")
    assert m_var["eva_var"] >= m_cvar["eva_var"] - 0.1
    assert m_cvar["tvar999_net"] < m_var["tvar999_net"]


def test_wang_distortion_premium_exceeds_expectation():
    gross = _synth_gross(seed=12, n=10000)
    pi_wang = premium_distortion(gross, "wang", 0.5)
    pi_dp = premium_distortion(gross, "dual_power", 0.7)
    assert pi_wang > float(np.mean(gross))
    assert pi_dp > float(np.mean(gross))


def test_stackelberg_deadweight_loss_nonnegative():
    gross = _synth_gross(seed=13, n=25000)
    res = solve_stackelberg_stop_loss(gross, primary_loading=0.20, coc_i=0.06, coc_r=0.06, n_grid=50)
    assert res["cooperative"]["joint_eva"] >= res["stackelberg_joint_ec"] - 1e-6
    assert res["deadweight_loss"] >= -1e-6
