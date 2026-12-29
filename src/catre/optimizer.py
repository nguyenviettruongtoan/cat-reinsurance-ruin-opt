"""Analytical oracles, multi-layer reinsurance optimizers, Stackelberg game & Tail-DRO."""

from __future__ import annotations

import math
from typing import Callable, Tuple

import numpy as np
from scipy.optimize import minimize, minimize_scalar

from . import backend
from .pricing import PricingConfig, evaluate_treaty_metrics, price_ceded
from .severity import FrequencyModel, SeverityModel, var_cvar
from .treaties import Treaty, apply_stop_loss_to_array


def analytical_cvar_stop_loss_retention(
    gross_samples: np.ndarray, rho_r: float, coc_rate: float, alpha: float = 0.995
) -> float:
    """Exact closed-form optimal uncapped Stop-Loss retention minimizing
    E[S_ret + (1+rho_r) E[R]] + coc_rate * CVaR_alpha(S_ret + (1+rho_r) E[R]).

    Derived from FOC for D < VaR_alpha(S):
      S_S(D*) = coc_rate / (rho_r + coc_rate * (1 + rho_r))
              = 1 / (1 + rho_r * (1 + 1 / coc_rate)).
    If S_S(D*) < 1 - alpha (excessively expensive loading), optimal is D* = inf (no treaty).
    """
    if rho_r <= 0.0:
        return 0.0
    sf_star = coc_rate / (rho_r + coc_rate * (1.0 + rho_r))
    if sf_star <= (1.0 - alpha):
        return float("inf")
    return float(np.quantile(gross_samples, 1.0 - sf_star))


def analytical_var_capped_stop_loss(
    gross_samples: np.ndarray, rho_r: float, coc_rate: float, alpha: float = 0.995
) -> Tuple[float, float]:
    """Exact Cai-Tan (2007) truncated Stop-Loss minimizing
    E[S_ret + (1+rho_r)E[R]] + coc_rate * VaR_alpha(S_ret + (1+rho_r)E[R]).

    Upper limit always terminates at D* + L* = VaR_alpha(S) (blind to losses > VaR_alpha!).
    """
    v_alpha = float(np.quantile(gross_samples, alpha))
    if rho_r <= 0.0:
        return 0.0, v_alpha
    sf_star = coc_rate / (rho_r + coc_rate * (1.0 + rho_r))
    if sf_star <= (1.0 - alpha):
        return float("inf"), 0.0
    d_star = float(np.quantile(gross_samples, 1.0 - sf_star))
    if d_star >= v_alpha:
        return float("inf"), 0.0
    return d_star, v_alpha - d_star


def optimize_quota_share(
    gross: np.ndarray, cfg: PricingConfig, objective: str = "eva_cvar", primary_premium: float | None = None
) -> Tuple[Treaty, dict]:
    grid = np.linspace(0.0, 0.95, 96)
    best_q = 0.0
    best_val = -1e18
    best_m = None
    for q in grid:
        ceded = q * gross
        ret = gross - ceded
        m = evaluate_treaty_metrics(gross, ceded, ret, cfg, primary_premium=primary_premium, n_active_layers=0)
        val = m[objective]
        if val > best_val:
            best_val = val
            best_q = float(q)
            best_m = m
    return Treaty(name=f"QS({best_q:.2f})", q_share=best_q), best_m


def optimize_stop_loss(
    gross: np.ndarray,
    cfg: PricingConfig,
    objective: str = "eva_cvar",
    capped: bool = False,
    primary_premium: float | None = None,
) -> Tuple[Treaty, dict]:
    if not capped and cfg.principle == "ev" and objective == "eva_cvar":
        d_star = analytical_cvar_stop_loss_retention(gross, cfg.reins_loading, cfg.coc_rate, cfg.var_alpha)
        if not math.isfinite(d_star):
            ceded = np.zeros_like(gross)
            m = evaluate_treaty_metrics(gross, ceded, gross, cfg, primary_premium=primary_premium, n_active_layers=0)
            return Treaty(name="SL-CVaR(None)"), m
        ceded, ret = apply_stop_loss_to_array(gross, d_star, float("inf"))
        m = evaluate_treaty_metrics(gross, ceded, ret, cfg, primary_premium=primary_premium, n_active_layers=1)
        return Treaty(name=f"SL-CVaR(D={d_star:.1f})", sl_d=d_star, sl_l=float("inf"), n_active_layers=1), m

    if capped and cfg.principle == "ev" and objective == "eva_var":
        d_star, l_star = analytical_var_capped_stop_loss(gross, cfg.reins_loading, cfg.coc_rate, cfg.var_alpha)
        if not math.isfinite(d_star):
            ceded = np.zeros_like(gross)
            m = evaluate_treaty_metrics(gross, ceded, gross, cfg, primary_premium=primary_premium, n_active_layers=0)
            return Treaty(name="SL-VaR(None)"), m
        ceded, ret = apply_stop_loss_to_array(gross, d_star, l_star)
        m = evaluate_treaty_metrics(gross, ceded, ret, cfg, primary_premium=primary_premium, n_active_layers=1)
        return Treaty(
            name=f"SL-VaR(D={d_star:.1f},L={l_star:.1f})", sl_d=d_star, sl_l=l_star, n_active_layers=1
        ), m

    # Numerical grid + refine for arbitrary distortion principles / capped SL
    qs = np.quantile(gross, np.linspace(0.05, 0.996, 80))
    v995 = float(np.quantile(gross, cfg.var_alpha))
    best_t = Treaty(name="SL(None)")
    best_m = evaluate_treaty_metrics(gross, np.zeros_like(gross), gross, cfg, primary_premium=primary_premium)
    best_val = best_m[objective]

    for d in qs:
        lim = max(0.0, v995 - float(d)) if capped else float("inf")
        ceded, ret = apply_stop_loss_to_array(gross, float(d), lim)
        m = evaluate_treaty_metrics(gross, ceded, ret, cfg, primary_premium=primary_premium, n_active_layers=1)
        if m[objective] > best_val:
            best_val = m[objective]
            best_t = Treaty(
                name=f"SL{'-Cap' if capped else ''}(D={d:.1f})", sl_d=float(d), sl_l=lim, n_active_layers=1
            )
            best_m = m
    return best_t, best_m


def _sample_claim_matrix(
    freq: FrequencyModel, sev: SeverityModel, n_paths: int, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simulate (gross, flat_claims, path_indices) for ultra-fast vectorized XoL optimization."""
    rng = np.random.default_rng(seed)
    if freq.freq_type == 0:
        ns = rng.poisson(freq.freq1, size=n_paths)
    else:
        lams = rng.gamma(freq.freq1, (1.0 - freq.freq2) / freq.freq2, size=n_paths)
        ns = rng.poisson(lams)
    total_claims = int(np.sum(ns))
    path_idx = np.repeat(np.arange(n_paths, dtype=np.int32), ns)
    u = np.clip(rng.random(total_claims), 1e-15, 1.0 - 1e-15)
    if sev.sev_type == 0:
        claims = -sev.sev1 * np.log(u)
    elif sev.sev_type == 1:
        claims = sev.sev2 * (u ** (-1.0 / sev.sev1) - 1.0)
    elif sev.sev_type == 2:
        claims = np.exp(sev.sev1 + sev.sev2 * rng.standard_normal(total_claims))
    else:
        uc = rng.random(total_claims)
        claims = np.where(uc < sev.sev1, -sev.sev2 * np.log(u), -sev.sev3 * np.log(u))
    gross = np.zeros(n_paths, dtype=np.float64)
    np.add.at(gross, path_idx, claims)
    return gross, claims, path_idx


def eval_per_claim_on_matrix(
    gross: np.ndarray,
    claims: np.ndarray,
    path_idx: np.ndarray,
    q_share: float,
    layer_d: Tuple[float, ...],
    layer_l: Tuple[float, ...],
    cfg: PricingConfig,
    primary_premium: float | None = None,
    re_default_thresh: float = float("inf"),
    re_recovery: float = 1.0,
) -> dict:
    n_paths = gross.size
    rem = (1.0 - q_share) * claims
    ceded_claim = q_share * claims
    layer_expected: list[float] = []
    n_active = 0
    for d, lim in zip(layer_d, layer_l):
        if lim <= 1e-9:
            continue
        n_active += 1
        ex = np.maximum(rem - d, 0.0)
        pay = np.minimum(ex, lim) if math.isfinite(lim) else ex
        ceded_claim = ceded_claim + pay
        layer_expected.append(float(np.sum(pay)) / float(n_paths))

    ceded = np.zeros(n_paths, dtype=np.float64)
    np.add.at(ceded, path_idx, ceded_claim)
    if math.isfinite(re_default_thresh) and re_default_thresh > 0.0:
        ceded = np.where(ceded > re_default_thresh, ceded * re_recovery, ceded)
    ret = gross - ceded
    return evaluate_treaty_metrics(
        gross,
        ceded,
        ret,
        cfg,
        primary_premium=primary_premium,
        n_active_layers=n_active,
        layer_expected=layer_expected,
    )


def optimize_xol(
    gross: np.ndarray,
    claims: np.ndarray,
    path_idx: np.ndarray,
    cfg: PricingConfig,
    objective: str = "eva_cvar",
    with_qs: bool = False,
    primary_premium: float | None = None,
) -> Tuple[Treaty, dict]:
    """Optimize single-layer XoL (unlimited) or combined QS + XoL via coarse grid + Nelder-Mead."""
    d_grid = np.quantile(claims, np.linspace(0.45, 0.992, 28))
    q_grid = [0.0, 0.15, 0.30, 0.45, 0.60] if with_qs else [0.0]

    best_val = -1e18
    best_params = (0.0, float(d_grid[0]))
    best_m = None
    for q in q_grid:
        for d in d_grid:
            d_eff = float(d) * (1.0 - q)
            m = eval_per_claim_on_matrix(
                gross, claims, path_idx, q, (d_eff,), (float("inf"),), cfg, primary_premium=primary_premium
            )
            if m[objective] > best_val:
                best_val = m[objective]
                best_params = (q, d_eff)
                best_m = m

    # Local refinement
    if with_qs:
        def obj_fn(x: np.ndarray) -> float:
            q, d = float(np.clip(x[0], 0.0, 0.85)), max(0.0, float(x[1]))
            return -eval_per_claim_on_matrix(
                gross, claims, path_idx, q, (d,), (float("inf"),), cfg, primary_premium=primary_premium
            )[objective]
        res = minimize(obj_fn, x0=np.array(best_params), method="Nelder-Mead", options={"maxiter": 60, "xatol": 1e-2})
        q_opt, d_opt = float(np.clip(res.x[0], 0.0, 0.85)), max(0.0, float(res.x[1]))
    else:
        def obj_1d(d: float) -> float:
            return -eval_per_claim_on_matrix(
                gross, claims, path_idx, 0.0, (max(0.0, d),), (float("inf"),), cfg, primary_premium=primary_premium
            )[objective]
        lo = max(0.0, best_params[1] * 0.5)
        hi = max(lo + 1.0, best_params[1] * 1.8)
        res = minimize_scalar(obj_1d, bounds=(lo, hi), method="bounded", options={"xatol": 1e-2})
        q_opt, d_opt = 0.0, float(res.x)

    m_opt = eval_per_claim_on_matrix(
        gross, claims, path_idx, q_opt, (d_opt,), (float("inf"),), cfg, primary_premium=primary_premium
    )
    if best_m is not None and best_m[objective] > m_opt[objective]:
        q_opt, d_opt, m_opt = best_params[0], best_params[1], best_m
    name = f"QS({q_opt:.2f})+XoL(d={d_opt:.2f})" if with_qs else f"XoL(d={d_opt:.2f})"
    return Treaty(name=name, q_share=q_opt, layer_d=(d_opt,), layer_l=(float("inf"),), n_active_layers=1), m_opt


def optimize_multilayer_tower(
    gross: np.ndarray,
    claims: np.ndarray,
    path_idx: np.ndarray,
    cfg: PricingConfig,
    k_layers: int = 3,
    objective: str = "eva_cvar",
    primary_premium: float | None = None,
) -> Tuple[Treaty, dict]:
    """Optimize a K-layer XoL tower with increasing layer-wise ambiguity loading & structuring costs."""
    # Anchor upper layer attachments along the empirical severity tail quantiles.
    if k_layers == 1:
        qs = np.array([0.85])
    else:
        qs = np.linspace(0.65, 0.99, k_layers)
    base_d = np.quantile(claims, qs)

    # Optimize bottom attachment d1 and intermediate widths (top layer unlimited for tail protection).
    def build_layers(d1: float, widths: np.ndarray) -> Tuple[Tuple[float, ...], Tuple[float, ...]]:
        ds = [max(0.0, d1)]
        ls = []
        cur = ds[0]
        for w in widths:
            w_pos = max(0.01, float(w))
            ls.append(w_pos)
            cur += w_pos
            ds.append(cur)
        ls.append(float("inf"))
        return tuple(ds), tuple(ls)

    if k_layers == 1:
        t, m = optimize_xol(gross, claims, path_idx, cfg, objective=objective, with_qs=False, primary_premium=primary_premium)
        return Treaty(name="Tower-1L", layer_d=t.layer_d, layer_l=t.layer_l, n_active_layers=1), m

    d1_0 = float(base_d[0])
    w0 = np.maximum(0.5, np.diff(base_d))

    def obj_fn(x: np.ndarray) -> float:
        d1 = max(0.0, float(x[0]))
        widths = np.maximum(0.1, x[1:])
        ds, ls = build_layers(d1, widths)
        m = eval_per_claim_on_matrix(
            gross, claims, path_idx, 0.0, ds, ls, cfg, primary_premium=primary_premium
        )
        return -m[objective]

    x0 = np.concatenate(([d1_0], w0))
    res = minimize(obj_fn, x0=x0, method="Nelder-Mead", options={"maxiter": 80})
    ds, ls = build_layers(float(res.x[0]), res.x[1:])
    m_opt = eval_per_claim_on_matrix(gross, claims, path_idx, 0.0, ds, ls, cfg, primary_premium=primary_premium)
    return Treaty(name=f"Tower-{k_layers}L", layer_d=ds, layer_l=ls, n_active_layers=k_layers), m_opt


def solve_stackelberg_stop_loss(
    gross: np.ndarray,
    primary_loading: float = 0.20,
    coc_i: float = 0.06,
    coc_r: float = 0.06,
    rho_min: float = 0.05,
    rho_max: float = 1.50,
    n_grid: int = 80,
    var_alpha: float = 0.995,
) -> dict:
    """Solve Stackelberg game where reinsurer leads with loading rho_R and insurer best-responds
    with CVaR-optimal uncapped Stop-Loss retention D*(rho_R), vs Cooperative Borch-Pareto optimum.
    """
    e_s = float(np.mean(gross))
    p_i = (1.0 + primary_loading) * e_s
    rhos = np.linspace(rho_min, rho_max, n_grid)
    curve = []
    best_r_eva = -1e18
    stack_row = None

    for rho in rhos:
        d_star = analytical_cvar_stop_loss_retention(gross, float(rho), coc_i, var_alpha)
        if not math.isfinite(d_star):
            ceded = np.zeros_like(gross)
            ret = gross
        else:
            ceded, ret = apply_stop_loss_to_array(gross, d_star, float("inf"))
        cfg = PricingConfig(
            primary_loading=primary_loading,
            reins_loading=float(rho),
            coc_rate=coc_i,
            reins_coc_rate=coc_r,
            var_alpha=var_alpha,
            principle="ev",
        )
        m = evaluate_treaty_metrics(gross, ceded, ret, cfg, primary_premium=p_i, n_active_layers=1 if math.isfinite(d_star) else 0)
        row = {
            "rho_r": float(rho),
            "retention_d": float(d_star) if math.isfinite(d_star) else None,
            "ceded_mean": m["e_ceded"],
            "reins_premium": m["reins_premium"],
            "insurer_eva": m["eva_cvar"],
            "reinsurer_eva": m["reins_eva"],
            "joint_eva": m["joint_eva"],
            "insurer_scr_cvar": m["tvar995_net"],
            "reinsurer_scr_cvar": m["reins_scr_cvar"],
        }
        curve.append(row)
        if m["reins_eva"] > best_r_eva:
            best_r_eva = m["reins_eva"]
            stack_row = row

    # Cooperative Borch-Pareto optimum: choose D directly to maximize joint EVA
    # (note: transfer premium pi_r cancels in joint_eva = E[P_I - S] - coc_i*SCR_I - coc_r*SCR_R!)
    qs = np.quantile(gross, np.linspace(0.0, 0.996, 120))
    best_joint = -1e18
    coop_row = None
    for d in qs:
        ceded, ret = apply_stop_loss_to_array(gross, float(d), float("inf"))
        # Fair transfer (zero loading) for reporting split; joint_eva invariant up to SCR shift
        e_ced = float(np.mean(ceded))
        _, cvar_ret = var_cvar(ret - float(np.mean(ret)), var_alpha)
        _, cvar_ced = var_cvar(ceded - e_ced, var_alpha)
        joint_eva = (p_i - e_s) - coc_i * max(0.0, cvar_ret) - coc_r * max(0.0, cvar_ced)
        if joint_eva > best_joint:
            best_joint = joint_eva
            coop_row = {
                "retention_d": float(d),
                "ceded_mean": e_ced,
                "joint_eva": float(joint_eva),
                "insurer_scr_cvar": max(0.0, float(cvar_ret)),
                "reinsurer_scr_cvar": max(0.0, float(cvar_ced)),
            }

    # Joint EVA of Stackelberg computed using identical centered economic capital convention
    d_st = stack_row["retention_d"]
    if d_st is None:
        ced_st, ret_st = np.zeros_like(gross), gross
    else:
        ced_st, ret_st = apply_stop_loss_to_array(gross, d_st, float("inf"))
    _, cvar_ret_st = var_cvar(ret_st - float(np.mean(ret_st)), var_alpha)
    _, cvar_ced_st = var_cvar(ced_st - float(np.mean(ced_st)), var_alpha)
    stack_joint_ec = (p_i - e_s) - coc_i * max(0.0, cvar_ret_st) - coc_r * max(0.0, cvar_ced_st)
    # Also compute exact uninsured joint EVA for reference
    _, cvar_un = var_cvar(gross - e_s, var_alpha)
    uninsured_joint_ec = (p_i - e_s) - coc_i * max(0.0, cvar_un)

    return {
        "curve": curve,
        "stackelberg": stack_row,
        "stackelberg_joint_ec": float(stack_joint_ec),
        "cooperative": coop_row,
        "uninsured_joint_ec": float(uninsured_joint_ec),
        "deadweight_loss": float(coop_row["joint_eva"] - stack_joint_ec),
    }


def optimize_stop_loss_dro(
    bootstrap_params: list[Tuple[float, float]],
    u_thresh: float,
    body_samples: np.ndarray,
    tail_excess_prob: float,
    lambda_rate: float,
    cfg: PricingConfig,
    n_eval_paths: int = 8000,
    seed: int = 123,
    dro_quantile: float = 0.90,
) -> float:
    """Bootstrap Tail-DRO Stop-Loss retention optimization.
    Selects the worst-case (highest tail index xi, matched scale beta) at the given
    bootstrap confidence quantile and optimizes Stop-Loss retention against it.
    """
    xis = np.array([p[0] for p in bootstrap_params], dtype=np.float64)
    idx_wc = int(np.argmin(np.abs(xis - np.quantile(xis, dro_quantile))))
    xi_wc, beta_wc = bootstrap_params[idx_wc]
    # Guard extreme finite-sample xi explosions for simulation stability
    xi_wc = float(np.clip(xi_wc, 0.05, 0.72))
    beta_wc = float(max(beta_wc, 1e-3))

    rng = np.random.default_rng(seed)
    ns = rng.poisson(lambda_rate, size=n_eval_paths)
    gross = np.zeros(n_eval_paths, dtype=np.float64)
    for i, n in enumerate(ns):
        if n <= 0:
            continue
        is_tail = rng.random(n) < tail_excess_prob
        n_tail = int(np.sum(is_tail))
        n_body = n - n_tail
        total = 0.0
        if n_body > 0:
            total += float(np.sum(rng.choice(body_samples, size=n_body, replace=True)))
        if n_tail > 0:
            u = np.clip(rng.random(n_tail), 1e-12, 1.0 - 1e-12)
            excess = (beta_wc / xi_wc) * (u ** (-xi_wc) - 1.0)
            total += float(np.sum(u_thresh + np.minimum(excess, 5e3)))
        gross[i] = total
    return analytical_cvar_stop_loss_retention(gross, cfg.reins_loading, cfg.coc_rate, cfg.var_alpha)
