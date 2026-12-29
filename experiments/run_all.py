"""Full & --quick reproducible benchmark suite for cat-reinsurance-ruin-opt.

Generates real experimental CSVs and JSON summaries with multi-seed 95% Student-t CIs.
Zero fabricated numbers: every artifact reads strictly from these outputs.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

from catre import CPP_AVAILABLE, active_backend, backend
from catre.estimation import (
    bootstrap_censored_gpd,
    estimate_annual_scr_from_parametric,
    estimate_annual_scr_from_spliced,
    fit_gamma_mle,
    fit_gpd_mle,
    fit_lognormal_mle,
    fit_torch_neural_gpd,
    simulate_censored_claims,
)
from catre.optimizer import (
    _sample_claim_matrix,
    analytical_cvar_stop_loss_retention,
    eval_per_claim_on_matrix,
    optimize_multilayer_tower,
    optimize_quota_share,
    optimize_stop_loss,
    optimize_stop_loss_dro,
    optimize_xol,
    solve_stackelberg_stop_loss,
)
from catre.pricing import PricingConfig, evaluate_treaty_metrics
from catre.severity import (
    FREQ_NEGBIN,
    FREQ_POISSON,
    SEV_EXP,
    SEV_LOMAX,
    SEV_MIX_EXP,
    FrequencyModel,
    SeverityModel,
    asymptotic_ruin_lomax,
    exact_gerber_shiu_exp_laplace,
    exact_ruin_exp,
    exact_ruin_mix_exp,
    gerber_shiu_exp_volterra_inputs,
    make_negbin_from_mean_overdisp,
    var_cvar,
)
from catre.stats import mean_ci95
from catre.treaties import Treaty, apply_stop_loss_to_array

# Baseline regional property-catastrophe book (USD millions)
BASE_LAMBDA = 12.0
BASE_ALPHA = 2.2
BASE_BETA = 3.0       # E[X] = 2.5M, E[S] = 30.0M, SD[X] = 8.29M
BASE_U0 = 60.0        # Initial surplus = 2x E[S]
BASE_THETA_I = 0.20   # Primary premium = 36.0M
BASE_RHO_R = 0.25     # Reinsurer baseline loading
BASE_COC = 0.06       # Solvency II Cost of Capital = 6%


def run_exp1_ruin_and_rare_event(out_dir: Path, n_seeds: int, n_is_sims: int) -> dict:
    print("[Exp 1] Ruin ground-truth validation & rare-event IS benchmark...")
    # 1a. Ruin curves vs exact analytical formulas
    rows_ruin = []
    # Exponential
    lam_e, mu_e, theta_e = 10.0, 2.5, 0.25
    c_e = (1.0 + theta_e) * lam_e * mu_e
    du_e = 0.05
    u_e = np.arange(1601, dtype=np.float64) * du_e  # 0..80
    sev_e = SeverityModel(SEV_EXP, sev1=mu_e)
    psi_e_num = backend.volterra_ruin(lam_e, c_e, du_e, sev_e.sf(u_e), sev_e.tail_integral(u_e))
    psi_e_ex = exact_ruin_exp(u_e, mu_e, theta_e)
    gs_scale, gs_k, gs_rhs = gerber_shiu_exp_volterra_inputs(u_e, lam_e, mu_e, theta_e, delta=0.5)
    gs_num = backend.volterra_general(gs_scale, du_e, gs_k, gs_rhs)
    gs_ex = exact_gerber_shiu_exp_laplace(u_e, lam_e, mu_e, theta_e, delta=0.5)

    # Mix of 2 Exponentials (mean = 2.5)
    sev_m = SeverityModel(SEV_MIX_EXP, sev1=0.7, sev2=1.0, sev3=6.0)
    c_m = (1.0 + theta_e) * lam_e * sev_m.mean
    psi_m_num = backend.volterra_ruin(lam_e, c_m, du_e, sev_m.sf(u_e), sev_m.tail_integral(u_e))
    psi_m_ex = exact_ruin_mix_exp(u_e, 0.7, 1.0, 6.0, theta_e)

    # Lomax heavy-tail (alpha = 2.4, beta = 3.5 -> mean = 2.5)
    sev_l = SeverityModel(SEV_LOMAX, sev1=2.4, sev2=3.5)
    c_l = (1.0 + 0.30) * lam_e * sev_l.mean
    du_l = 0.25
    u_l = np.arange(4001, dtype=np.float64) * du_l  # 0..1000
    psi_l_num = backend.volterra_ruin(lam_e, c_l, du_l, sev_l.sf(u_l), sev_l.tail_integral(u_l))
    psi_l_asym = asymptotic_ruin_lomax(u_l, 2.4, 3.5, 0.30)

    for idx in range(0, len(u_e), 20):
        rows_ruin.append({
            "model": "exp",
            "u": float(u_e[idx]),
            "psi_volterra": float(psi_e_num[idx]),
            "psi_exact_or_asym": float(psi_e_ex[idx]),
            "abs_err": float(abs(psi_e_num[idx] - psi_e_ex[idx])),
        })
        rows_ruin.append({
            "model": "gerber_shiu_exp_d0.5",
            "u": float(u_e[idx]),
            "psi_volterra": float(gs_num[idx]),
            "psi_exact_or_asym": float(gs_ex[idx]),
            "abs_err": float(abs(gs_num[idx] - gs_ex[idx])),
        })
        rows_ruin.append({
            "model": "mix_exp",
            "u": float(u_e[idx]),
            "psi_volterra": float(psi_m_num[idx]),
            "psi_exact_or_asym": float(psi_m_ex[idx]),
            "abs_err": float(abs(psi_m_num[idx] - psi_m_ex[idx])),
        })
    for idx in range(0, len(u_l), 50):
        rows_ruin.append({
            "model": "lomax_alpha2.4",
            "u": float(u_l[idx]),
            "psi_volterra": float(psi_l_num[idx]),
            "psi_exact_or_asym": float(psi_l_asym[idx]),
            "abs_err": float(abs(psi_l_num[idx] - psi_l_asym[idx])),
        })

    pd.DataFrame(rows_ruin).to_csv(out_dir / "ruin_ground_truth.csv", index=False)

    # 1b. Rare-event IS benchmark: Light-tail Exp vs Heavy-tail Lomax
    rows_is = []
    # Light tail: Poisson(6) * Exp(2.5), mean = 15
    lam_lt, mu_lt = 6.0, 2.5
    p_lt = SeverityModel(SEV_EXP, sev1=mu_lt).discretize(0.05, 1024)
    g_lt = backend.fft_compound(FREQ_POISSON, lam_lt, 0.0, p_lt, 4096, tilt=0.004)
    for thr in [35.0, 45.0, 55.0, 65.0]:
        gt = float(np.sum(g_lt[int(round(thr / 0.05)) + 1 :]))
        for method in ["crude_mc", "esscher_is", "asmussen_kroese"]:
            ests, vars_, times = [], [], []
            for s in range(n_seeds):
                t0 = time.perf_counter()
                if method == "crude_mc":
                    m, v, _ = backend.crude_mc_tail(FREQ_POISSON, lam_lt, 0.0, SEV_EXP, mu_lt, 0.0, thr, n_is_sims, 1000 + s)
                elif method == "esscher_is":
                    m, v, _, _ = backend.esscher_is_exp(lam_lt, mu_lt, thr, n_is_sims, 1000 + s)
                else:
                    m, v, _ = backend.ak_mc_tail(FREQ_POISSON, lam_lt, 0.0, SEV_EXP, mu_lt, 0.0, thr, n_is_sims, 1000 + s)
                times.append((time.perf_counter() - t0) * 1000.0)
                ests.append(m)
                vars_.append(v)
            em, ehw, _ = mean_ci95(ests)
            vm, _, _ = mean_ci95(vars_)
            rel_se = math.sqrt(max(vm, 0.0) / n_is_sims) / gt if gt > 0 else float("nan")
            rows_is.append({
                "regime": "light_tail_exp",
                "threshold": thr,
                "ground_truth": gt,
                "method": method,
                "est_mean": em,
                "est_ci95": ehw,
                "sample_var": vm,
                "rel_se": rel_se,
                "runtime_ms": float(np.mean(times)),
            })

    # Heavy tail: Poisson(6) * Lomax(2.2, 3.0), mean = 15
    lam_ht, a_ht, b_ht = 6.0, 2.2, 3.0
    for thr in [80.0, 150.0, 250.0, 400.0, 600.0]:
        # High-budget AK reference ground truth (exact unbiased, tight SE)
        gt_ak, _, gt_se = backend.ak_mc_tail(FREQ_POISSON, lam_ht, 0.0, SEV_LOMAX, a_ht, b_ht, thr, max(100000, n_is_sims * 4), 99999)
        for method in ["crude_mc", "trunc_esscher_is", "asmussen_kroese"]:
            ests, vars_, times = [], [], []
            for s in range(n_seeds):
                t0 = time.perf_counter()
                if method == "crude_mc":
                    m, v, _ = backend.crude_mc_tail(FREQ_POISSON, lam_ht, 0.0, SEV_LOMAX, a_ht, b_ht, thr, n_is_sims, 2000 + s)
                elif method == "trunc_esscher_is":
                    m, v, _, _ = backend.esscher_is_trunc_lomax(lam_ht, a_ht, b_ht, 25.0, thr, n_is_sims, 2000 + s)
                else:
                    m, v, _ = backend.ak_mc_tail(FREQ_POISSON, lam_ht, 0.0, SEV_LOMAX, a_ht, b_ht, thr, n_is_sims, 2000 + s)
                times.append((time.perf_counter() - t0) * 1000.0)
                ests.append(m)
                vars_.append(v)
            em, ehw, _ = mean_ci95(ests)
            vm, _, _ = mean_ci95(vars_)
            rel_se = math.sqrt(max(vm, 0.0) / n_is_sims) / gt_ak if gt_ak > 0 else float("nan")
            rows_is.append({
                "regime": "heavy_tail_lomax",
                "threshold": thr,
                "ground_truth": gt_ak,
                "method": method,
                "est_mean": em,
                "est_ci95": ehw,
                "sample_var": vm,
                "rel_se": rel_se,
                "runtime_ms": float(np.mean(times)),
            })

    df_is = pd.DataFrame(rows_is)
    # Compute variance reduction factor vs crude_mc within each (regime, threshold)
    vrf_map = {}
    for (reg, thr), grp in df_is.groupby(["regime", "threshold"]):
        crude_var = grp.loc[grp["method"] == "crude_mc", "sample_var"].values[0]
        vrf_map[(reg, thr)] = crude_var
    df_is["vrf_vs_crude"] = [
        (vrf_map[(r.regime, r.threshold)] / r.sample_var) if (r.sample_var > 0 and vrf_map[(r.regime, r.threshold)] > 0) else float("nan")
        for r in df_is.itertuples()
    ]
    df_is.to_csv(out_dir / "rare_event_is.csv", index=False)

    return {
        "exp_max_err": float(np.max(np.abs(psi_e_num - psi_e_ex))),
        "mix_exp_max_err": float(np.max(np.abs(psi_m_num - psi_m_ex))),
        "gerber_shiu_max_err": float(np.max(np.abs(gs_num - gs_ex))),
        "lomax_tail_ratio": float(psi_l_num[-1] / psi_l_asym[-1]),
    }


def run_exp2_treaty_benchmark(out_dir: Path, n_seeds: int, n_paths: int, n_my_paths: int) -> dict:
    print("[Exp 2] Multi-seed optimal reinsurance treaty frontier & Solvency II VaR blind spot...")
    freq = FrequencyModel(FREQ_POISSON, BASE_LAMBDA)
    sev = SeverityModel(SEV_LOMAX, BASE_ALPHA, BASE_BETA)
    cfg_ev = PricingConfig(primary_loading=BASE_THETA_I, reins_loading=BASE_RHO_R, coc_rate=BASE_COC, principle="ev")
    cfg_wang = PricingConfig(primary_loading=BASE_THETA_I, wang_lambda=0.35, coc_rate=BASE_COC, principle="wang")
    cfg_dp = PricingConfig(primary_loading=BASE_THETA_I, dual_power_gamma=0.75, coc_rate=BASE_COC, principle="dual_power")

    # Calibrate optimal treaty parameters on an independent calibration sample (no leakage!)
    cal_gross, cal_claims, cal_idx = _sample_claim_matrix(freq, sev, n_paths=max(30000, n_paths), seed=4242)
    p_i = (1.0 + BASE_THETA_I) * (BASE_LAMBDA * sev.mean)

    t_un = Treaty(name="Uninsured")
    t_qs, _ = optimize_quota_share(cal_gross, cfg_ev, objective="eva_cvar", primary_premium=p_i)
    t_xol, _ = optimize_xol(cal_gross, cal_claims, cal_idx, cfg_ev, objective="eva_cvar", with_qs=False, primary_premium=p_i)
    t_sl_var, _ = optimize_stop_loss(cal_gross, cfg_ev, objective="eva_var", capped=True, primary_premium=p_i)
    t_sl_cvar, _ = optimize_stop_loss(cal_gross, cfg_ev, objective="eva_cvar", capped=False, primary_premium=p_i)
    t_qs_xol, _ = optimize_xol(cal_gross, cal_claims, cal_idx, cfg_ev, objective="eva_cvar", with_qs=True, primary_premium=p_i)
    t_tower, _ = optimize_multilayer_tower(cal_gross, cal_claims, cal_idx, cfg_ev, k_layers=3, objective="eva_cvar", primary_premium=p_i)
    t_sl_wang, _ = optimize_stop_loss(cal_gross, cfg_wang, objective="eva_cvar", capped=False, primary_premium=p_i)
    t_sl_dp, _ = optimize_stop_loss(cal_gross, cfg_dp, objective="eva_cvar", capped=False, primary_premium=p_i)

    specs = [
        ("Uninsured", t_un, cfg_ev),
        ("Quota-Share", t_qs, cfg_ev),
        ("XoL (single)", t_xol, cfg_ev),
        ("SL VaR-Opt (capped)", t_sl_var, cfg_ev),
        ("SL CVaR-Opt (uncapped)", t_sl_cvar, cfg_ev),
        ("QS + XoL", t_qs_xol, cfg_ev),
        ("XoL 3-Layer Tower", t_tower, cfg_ev),
        ("SL CVaR (Wang λ=0.35)", t_sl_wang, cfg_wang),
        ("SL CVaR (DualPower γ=0.75)", t_sl_dp, cfg_dp),
    ]

    # Pre-evaluate exact reinsurer premium on calibration book for fair OOS evaluation
    cal_pi = {}
    for label, tr, cfg in specs:
        ld, ll = tr.layer_arrays()
        if tr.q_share == 0.0 and len(ld) == 0 and not math.isfinite(tr.sl_d):
            cal_pi[label] = 0.0
        elif len(ld) > 0:
            m = eval_per_claim_on_matrix(cal_gross, cal_claims, cal_idx, tr.q_share, tr.layer_d, tr.layer_l, cfg, primary_premium=p_i)
            cal_pi[label] = m["reins_premium"]
        else:
            ceded = tr.q_share * cal_gross
            rem = cal_gross - ceded
            if math.isfinite(tr.sl_d):
                ced_sl, _ = apply_stop_loss_to_array(rem, tr.sl_d, tr.sl_l)
                ceded = ceded + ced_sl
            m = evaluate_treaty_metrics(cal_gross, ceded, cal_gross - ceded, cfg, primary_premium=p_i, n_active_layers=tr.active_layer_count())
            cal_pi[label] = m["reins_premium"]

    # Out-of-sample CRN multi-seed evaluation via native C++17 engine!
    per_policy_seeds: dict[str, list[dict]] = {lbl: [] for lbl, _, _ in specs}
    for s in range(n_seeds):
        seed = 5000 + s
        for label, tr, cfg in specs:
            ld, ll = tr.layer_arrays()
            gross, ceded, ret = backend.sim_annual_crn(
                seed, n_paths, FREQ_POISSON, BASE_LAMBDA, 0.0, SEV_LOMAX, BASE_ALPHA, BASE_BETA, 0.0,
                tr.q_share, ld, ll, tr.sl_d, tr.sl_l,
            )
            m = evaluate_treaty_metrics(
                gross, ceded, ret, cfg, primary_premium=p_i,
                n_active_layers=tr.active_layer_count(), premium_override=cal_pi[label],
            )
            # 10-year Solvency II ruin simulation on C++17 engine
            my = backend.sim_multiyear_solvency(
                seed + 90000, n_my_paths, 10, BASE_U0, p_i - cal_pi[label],
                FREQ_POISSON, BASE_LAMBDA, 0.0, SEV_LOMAX, BASE_ALPHA, BASE_BETA, 0.0,
                tr.q_share, ld, ll, tr.sl_d, tr.sl_l,
            )
            m["ruin_10yr"] = my["ruin_prob"]
            m["term_surplus_mean"] = my["term_mean"]
            m["term_surplus_p05"] = my["term_p05"]
            per_policy_seeds[label].append(m)

    metrics_cols = [
        "eva_cvar", "eva_var", "exp_profit_insurer", "reins_premium",
        "scr_var995", "tvar995_net", "tvar999_net", "ceded_ratio",
        "breach_prob_995", "ruin_10yr", "term_surplus_mean", "term_surplus_p05",
    ]
    rows = []
    for label, tr, _ in specs:
        rec = {"policy": label, "treaty_spec": tr.name, "n_seeds": n_seeds, "n_paths_per_seed": n_paths}
        for col in metrics_cols:
            vals = [d[col] for d in per_policy_seeds[label]]
            mu, hw, _ = mean_ci95(vals)
            rec[f"{col}_mean"] = mu
            rec[f"{col}_ci95"] = hw
        rows.append(rec)

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "treaty_benchmark.csv", index=False)
    return {
        "calibrated_treaties": {lbl: tr.name for lbl, tr, _ in specs},
        "best_eva_cvar_policy": str(df.loc[df["eva_cvar_mean"].idxmax(), "policy"]),
        "primary_premium": p_i,
    }


def run_exp3_stackelberg(out_dir: Path, n_seeds: int, n_paths: int) -> dict:
    print("[Exp 3] Stackelberg reinsurer-insurer equilibrium vs Cooperative Borch-Pareto...")
    freq = FrequencyModel(FREQ_POISSON, BASE_LAMBDA)
    sev = SeverityModel(SEV_LOMAX, BASE_ALPHA, BASE_BETA)
    # Compare diversified global reinsurer (coc_r=0.008) vs standalone undiversified (coc_r=0.06)
    rhos_eq, ds_eq, dwls, j_coop, j_stack, j_un, ins_evas, re_evas = [], [], [], [], [], [], [], []
    solo_best_re = []
    last_curve = None
    last_solo_curve = None
    for s in range(n_seeds):
        gross, _, _ = _sample_claim_matrix(freq, sev, n_paths=max(20000, n_paths), seed=6000 + s)
        res = solve_stackelberg_stop_loss(
            gross, primary_loading=BASE_THETA_I, coc_i=BASE_COC, coc_r=0.008,
            rho_min=0.05, rho_max=11.6, n_grid=120,
        )
        res_solo = solve_stackelberg_stop_loss(
            gross, primary_loading=BASE_THETA_I, coc_i=BASE_COC, coc_r=BASE_COC,
            rho_min=0.05, rho_max=11.6, n_grid=120,
        )
        rhos_eq.append(res["stackelberg"]["rho_r"])
        ds_eq.append(res["stackelberg"]["retention_d"] if res["stackelberg"]["retention_d"] is not None else float("nan"))
        dwls.append(res["deadweight_loss"])
        j_coop.append(res["cooperative"]["joint_eva"])
        j_stack.append(res["stackelberg_joint_ec"])
        j_un.append(res["uninsured_joint_ec"])
        ins_evas.append(res["stackelberg"]["insurer_eva"])
        re_evas.append(res["stackelberg"]["reinsurer_eva"])
        solo_best_re.append(res_solo["stackelberg"]["reinsurer_eva"])
        if s == 0:
            last_curve = res["curve"]
            last_solo_curve = res_solo["curve"]

    df_curve = pd.DataFrame(last_curve)
    df_curve["reinsurer_eva_solo"] = [r["reinsurer_eva"] for r in last_solo_curve]
    df_curve.to_csv(out_dir / "stackelberg_curve.csv", index=False)
    rho_crit = (BASE_COC * 0.995) / (0.005 * (1.0 + BASE_COC))
    summary = {
        "coc_r_diversified": 0.008,
        "coc_r_solo": BASE_COC,
        "analytical_rho_crit": float(rho_crit),
        "rho_star_mean": mean_ci95(rhos_eq)[0],
        "rho_star_ci95": mean_ci95(rhos_eq)[1],
        "retention_star_mean": mean_ci95(ds_eq)[0],
        "retention_star_ci95": mean_ci95(ds_eq)[1],
        "coop_joint_eva_mean": mean_ci95(j_coop)[0],
        "coop_joint_eva_ci95": mean_ci95(j_coop)[1],
        "stack_joint_eva_mean": mean_ci95(j_stack)[0],
        "stack_joint_eva_ci95": mean_ci95(j_stack)[1],
        "uninsured_joint_eva_mean": mean_ci95(j_un)[0],
        "deadweight_loss_mean": mean_ci95(dwls)[0],
        "deadweight_loss_ci95": mean_ci95(dwls)[1],
        "insurer_eva_mean": mean_ci95(ins_evas)[0],
        "reinsurer_eva_mean": mean_ci95(re_evas)[0],
        "solo_best_reinsurer_eva_mean": mean_ci95(solo_best_re)[0],
    }
    (out_dir / "stackelberg_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def run_exp4_estimation_censoring(out_dir: Path, n_seeds: int, sample_sizes: list[int], n_oos: int, n_boot: int) -> dict:
    print("[Exp 4] Estimate-then-Optimize under right-censored catastrophe claims & PyTorch Neural GPD...")
    sev_true = SeverityModel(SEV_LOMAX, BASE_ALPHA, BASE_BETA)
    xi_true = 1.0 / BASE_ALPHA  # ~0.4545
    policy_limit = 16.0         # Right-censors extreme tail (~3-5% of claims, high leverage on 99.5% SCR!)
    cfg = PricingConfig(primary_loading=BASE_THETA_I, reins_loading=BASE_RHO_R, coc_rate=BASE_COC, principle="ev")

    # Ground-truth OOS test book (large CRN reference)
    oos_gross, _, _ = backend.sim_annual_crn(
        77777, n_oos, FREQ_POISSON, BASE_LAMBDA, 0.0, SEV_LOMAX, BASE_ALPHA, BASE_BETA, 0.0
    )
    e_oos = float(np.mean(oos_gross))
    p_i = (1.0 + BASE_THETA_I) * e_oos
    true_scr, true_tvar995 = var_cvar(oos_gross - e_oos, 0.995)
    d_oracle = analytical_cvar_stop_loss_retention(oos_gross, BASE_RHO_R, BASE_COC, 0.995)
    ced_or, ret_or = apply_stop_loss_to_array(oos_gross, d_oracle, float("inf"))
    oracle_eva = evaluate_treaty_metrics(oos_gross, ced_or, ret_or, cfg, primary_premium=p_i, n_active_layers=1)["eva_cvar"]

    rows = []
    for n_obs in sample_sizes:
        print(f"  -> sample size N = {n_obs} ({n_seeds} seeds)...")
        buckets: dict[str, list[dict]] = {
            k: [] for k in [
                "Naive Gamma MLE",
                "Naive Lognormal MLE",
                "Uncensored POT-GPD",
                "Censored POT-GPD (unreg)",
                "Censored POT-GPD (L2 reg)",
                "PyTorch Neural GPD (cov)",
                "Bootstrap Tail-DRO",
            ]
        }
        for s in range(n_seeds):
            seed = 7000 + n_obs + s * 31
            obs_x, is_cen, _, z_cov = simulate_censored_claims(sev_true, n_obs, policy_limit, seed, covariate_effect=0.25)
            u_thresh = float(np.quantile(obs_x, 0.75))
            mask = obs_x > u_thresh
            body = obs_x[~mask]
            exc = obs_x[mask] - u_thresh
            cen_m = is_cen[mask]
            z_m = z_cov[mask]
            tail_prob = float(np.mean(mask))
            if body.size == 0:
                body = obs_x

            # 1. Naive Gamma
            g_sh, g_sc = fit_gamma_mle(obs_x)
            scr_g, _ = estimate_annual_scr_from_parametric("gamma", g_sh, g_sc, BASE_LAMBDA, n_paths=6000, seed=seed + 1)
            # 2. Naive Lognormal
            ln_m, ln_s = fit_lognormal_mle(obs_x)
            scr_ln, _ = estimate_annual_scr_from_parametric("lognormal", ln_m, ln_s, BASE_LAMBDA, n_paths=6000, seed=seed + 2)
            # 3. Uncensored POT-GPD
            xi_u, b_u = fit_gpd_mle(exc, np.zeros_like(cen_m))
            scr_u, _, gross_u = estimate_annual_scr_from_spliced(body, u_thresh, tail_prob, xi_u, b_u, BASE_LAMBDA, n_paths=6000, seed=seed + 3)
            # 4. Censored POT-GPD (unreg)
            xi_c, b_c = fit_gpd_mle(exc, cen_m, reg_xi=0.0)
            scr_c, _, gross_c = estimate_annual_scr_from_spliced(body, u_thresh, tail_prob, xi_c, b_c, BASE_LAMBDA, n_paths=6000, seed=seed + 4)
            # 5. Censored POT-GPD (L2 reg)
            xi_r, b_r = fit_gpd_mle(exc, cen_m, reg_xi=2.0)
            scr_r, _, gross_r = estimate_annual_scr_from_spliced(body, u_thresh, tail_prob, xi_r, b_r, BASE_LAMBDA, n_paths=6000, seed=seed + 5)
            # 6. PyTorch Neural GPD (covariate-dependent)
            xi_nn_v, b_nn_v, _ = fit_torch_neural_gpd(exc, cen_m, z_m, epochs=80, lr=2.5e-2, reg_xi=0.05, seed=seed + 6)
            xi_nn, b_nn = float(np.mean(xi_nn_v)), float(np.mean(b_nn_v))
            scr_nn, _, gross_nn = estimate_annual_scr_from_spliced(body, u_thresh, tail_prob, xi_nn, b_nn, BASE_LAMBDA, n_paths=6000, seed=seed + 6)
            # 7. Bootstrap Tail-DRO (worst-case 90% quantile)
            boots = bootstrap_censored_gpd(exc, cen_m, n_boot=n_boot, seed=seed + 7, reg_xi=0.5)
            d_dro = optimize_stop_loss_dro(boots, u_thresh, body, tail_prob, BASE_LAMBDA, cfg, n_eval_paths=5000, seed=seed + 8, dro_quantile=0.90)
            xis_b = [p[0] for p in boots]
            idx_wc = int(np.argmin(np.abs(np.array(xis_b) - np.quantile(xis_b, 0.90))))
            xi_dro, b_dro = boots[idx_wc]
            scr_dro, _, _ = estimate_annual_scr_from_spliced(body, u_thresh, tail_prob, xi_dro, b_dro, BASE_LAMBDA, n_paths=6000, seed=seed + 8)

            def _eval_oos(est_scr: float, est_d: float, xi_hat: float | None) -> dict:
                # Breach rate when holding estimated SCR vs true OOS net loss
                ced_x, ret_x = apply_stop_loss_to_array(oos_gross, est_d, float("inf")) if math.isfinite(est_d) else (np.zeros_like(oos_gross), oos_gross)
                m_x = evaluate_treaty_metrics(oos_gross, ced_x, ret_x, cfg, primary_premium=p_i, n_active_layers=1 if math.isfinite(est_d) else 0)
                breach = float(np.mean((oos_gross - e_oos) > est_scr))
                return {
                    "xi_err": (xi_hat - xi_true) if xi_hat is not None else float("nan"),
                    "xi_sq": ((xi_hat - xi_true) ** 2) if xi_hat is not None else float("nan"),
                    "scr_rel_err": (est_scr - true_scr) / true_scr,
                    "scr_breach_995": breach,
                    "oos_eva_cvar": m_x["eva_cvar"],
                    "eva_regret": oracle_eva - m_x["eva_cvar"],
                }

            # For naive Gamma/LN compute retention from matching simulated gross
            rng_p = np.random.default_rng(seed + 11)
            ns_g = rng_p.poisson(BASE_LAMBDA, size=4000)
            g_gam = np.array([np.sum(rng_p.gamma(g_sh, g_sc, size=k)) if k > 0 else 0.0 for k in ns_g])
            g_ln = np.array([np.sum(np.exp(ln_m + ln_s * rng_p.standard_normal(k))) if k > 0 else 0.0 for k in ns_g])

            buckets["Naive Gamma MLE"].append(_eval_oos(scr_g, analytical_cvar_stop_loss_retention(g_gam, BASE_RHO_R, BASE_COC), None))
            buckets["Naive Lognormal MLE"].append(_eval_oos(scr_ln, analytical_cvar_stop_loss_retention(g_ln, BASE_RHO_R, BASE_COC), None))
            buckets["Uncensored POT-GPD"].append(_eval_oos(scr_u, analytical_cvar_stop_loss_retention(gross_u, BASE_RHO_R, BASE_COC), xi_u))
            buckets["Censored POT-GPD (unreg)"].append(_eval_oos(scr_c, analytical_cvar_stop_loss_retention(gross_c, BASE_RHO_R, BASE_COC), xi_c))
            buckets["Censored POT-GPD (L2 reg)"].append(_eval_oos(scr_r, analytical_cvar_stop_loss_retention(gross_r, BASE_RHO_R, BASE_COC), xi_r))
            buckets["PyTorch Neural GPD (cov)"].append(_eval_oos(scr_nn, analytical_cvar_stop_loss_retention(gross_nn, BASE_RHO_R, BASE_COC), xi_nn))
            buckets["Bootstrap Tail-DRO"].append(_eval_oos(scr_dro, d_dro, xi_dro))

        for method, recs in buckets.items():
            xi_errs = [r["xi_err"] for r in recs if math.isfinite(r["xi_err"])]
            xi_sqs = [r["xi_sq"] for r in recs if math.isfinite(r["xi_sq"])]
            row = {"n_obs": n_obs, "method": method, "true_xi": xi_true, "true_scr": true_scr, "oracle_eva": oracle_eva}
            row["xi_bias_mean"] = mean_ci95(xi_errs)[0] if xi_errs else float("nan")
            row["xi_rmse"] = math.sqrt(float(np.mean(xi_sqs))) if xi_sqs else float("nan")
            for k in ["scr_rel_err", "scr_breach_995", "oos_eva_cvar", "eva_regret"]:
                mu, hw, _ = mean_ci95([r[k] for r in recs])
                row[f"{k}_mean"] = mu
                row[f"{k}_ci95"] = hw
            rows.append(row)

    pd.DataFrame(rows).to_csv(out_dir / "estimation_censoring.csv", index=False)
    return {"true_xi": xi_true, "true_scr": float(true_scr), "oracle_eva": float(oracle_eva)}


def run_exp5_stress_tests(out_dir: Path, n_seeds: int, n_paths: int) -> dict:
    print("[Exp 5] Climate tail-thickening, NegBin contagion & wrong-way counterparty default...")
    cfg = PricingConfig(primary_loading=BASE_THETA_I, reins_loading=BASE_RHO_R, coc_rate=BASE_COC, principle="ev")
    # Calibrate baseline policies at alpha=2.2, beta=3.0 (mean=2.5)
    cal_g, cal_c, cal_idx = _sample_claim_matrix(FrequencyModel(FREQ_POISSON, BASE_LAMBDA), SeverityModel(SEV_LOMAX, BASE_ALPHA, BASE_BETA), max(25000, n_paths), 8000)
    p_i = (1.0 + BASE_THETA_I) * (BASE_LAMBDA * 2.5)
    t_sl_cvar, _ = optimize_stop_loss(cal_g, cfg, objective="eva_cvar", capped=False, primary_premium=p_i)
    t_sl_var, _ = optimize_stop_loss(cal_g, cfg, objective="eva_var", capped=True, primary_premium=p_i)
    t_xol, _ = optimize_xol(cal_g, cal_c, cal_idx, cfg, objective="eva_cvar", with_qs=False, primary_premium=p_i)
    ced_cv0, _ = apply_stop_loss_to_array(cal_g, t_sl_cvar.sl_d, t_sl_cvar.sl_l)
    pi_cvar = (1.0 + BASE_RHO_R) * float(np.mean(ced_cv0))
    ced_va0, _ = apply_stop_loss_to_array(cal_g, t_sl_var.sl_d, t_sl_var.sl_l)
    pi_var = (1.0 + BASE_RHO_R) * float(np.mean(ced_va0))
    m_xol0 = eval_per_claim_on_matrix(cal_g, cal_c, cal_idx, 0.0, t_xol.layer_d, t_xol.layer_l, cfg, primary_premium=p_i)
    pi_xol = m_xol0["reins_premium"]

    # 5a. Climate tail-thickening (hold mean severity = 2.5 by adjusting beta = 2.5*(alpha-1))
    rows_clim = []
    for alpha in [2.8, 2.4, 2.2, 2.0, 1.85, 1.70]:
        beta = 2.5 * (alpha - 1.0)
        lam = BASE_LAMBDA * (1.30 if alpha <= 1.85 else 1.0)
        for label, tr, pi_r in [
            ("Uninsured", Treaty("Uninsured"), 0.0),
            ("SL VaR-Opt (capped)", t_sl_var, pi_var),
            ("SL CVaR-Opt (uncapped)", t_sl_cvar, pi_cvar),
            ("XoL (single)", t_xol, pi_xol),
        ]:
            evas, tvars, ruins = [], [], []
            ld, ll = tr.layer_arrays()
            for s in range(n_seeds):
                g, c, r = backend.sim_annual_crn(
                    8100 + s, n_paths, FREQ_POISSON, lam, 0.0, SEV_LOMAX, alpha, beta, 0.0,
                    tr.q_share, ld, ll, tr.sl_d, tr.sl_l,
                )
                m = evaluate_treaty_metrics(g, c, r, cfg, primary_premium=p_i, premium_override=pi_r, n_active_layers=tr.active_layer_count())
                my = backend.sim_multiyear_solvency(
                    8200 + s, max(2000, n_paths // 4), 10, BASE_U0, p_i - pi_r,
                    FREQ_POISSON, lam, 0.0, SEV_LOMAX, alpha, beta, 0.0,
                    tr.q_share, ld, ll, tr.sl_d, tr.sl_l,
                )
                evas.append(m["eva_cvar"])
                tvars.append(m["tvar995_net"])
                ruins.append(my["ruin_prob"])
            rows_clim.append({
                "alpha": alpha, "lambda": lam, "policy": label,
                "eva_cvar_mean": mean_ci95(evas)[0], "eva_cvar_ci95": mean_ci95(evas)[1],
                "tvar995_mean": mean_ci95(tvars)[0], "ruin_10yr_mean": mean_ci95(ruins)[0],
            })
    pd.DataFrame(rows_clim).to_csv(out_dir / "stress_climate.csv", index=False)

    # 5b. Catastrophe clustering (NegBin overdispersion)
    rows_od = []
    for od in [1.0, 1.5, 2.5, 4.0]:
        fm = make_negbin_from_mean_overdisp(BASE_LAMBDA, od)
        for label, tr, pi_r in [
            ("Uninsured", Treaty("Uninsured"), 0.0),
            ("SL CVaR-Opt (uncapped)", t_sl_cvar, pi_cvar),
            ("XoL (single)", t_xol, pi_xol),
        ]:
            evas, tvars, ruins = [], [], []
            ld, ll = tr.layer_arrays()
            for s in range(n_seeds):
                g, c, r = backend.sim_annual_crn(
                    8300 + s, n_paths, fm.freq_type, fm.freq1, fm.freq2, SEV_LOMAX, BASE_ALPHA, BASE_BETA, 0.0,
                    tr.q_share, ld, ll, tr.sl_d, tr.sl_l,
                )
                m = evaluate_treaty_metrics(g, c, r, cfg, primary_premium=p_i, premium_override=pi_r, n_active_layers=tr.active_layer_count())
                my = backend.sim_multiyear_solvency(
                    8400 + s, max(2000, n_paths // 4), 10, BASE_U0, p_i - pi_r,
                    fm.freq_type, fm.freq1, fm.freq2, SEV_LOMAX, BASE_ALPHA, BASE_BETA, 0.0,
                    tr.q_share, ld, ll, tr.sl_d, tr.sl_l,
                )
                evas.append(m["eva_cvar"])
                tvars.append(m["tvar995_net"])
                ruins.append(my["ruin_prob"])
            rows_od.append({
                "overdispersion": od, "policy": label,
                "eva_cvar_mean": mean_ci95(evas)[0], "eva_cvar_ci95": mean_ci95(evas)[1],
                "tvar995_mean": mean_ci95(tvars)[0], "ruin_10yr_mean": mean_ci95(ruins)[0],
            })
    pd.DataFrame(rows_od).to_csv(out_dir / "stress_overdisp.csv", index=False)

    # 5c. Wrong-way Reinsurer Counterparty Default (recovery = 0.40 when ceded > thresh)
    rows_def = []
    for thresh in [float("inf"), 150.0, 100.0, 60.0, 40.0]:
        evas, tvars, tvar999s, dprobs, ruins = [], [], [], [], []
        for s in range(n_seeds):
            g, c, r = backend.sim_annual_crn(
                8500 + s, n_paths, FREQ_POISSON, BASE_LAMBDA, 0.0, SEV_LOMAX, BASE_ALPHA, BASE_BETA, 0.0,
                0.0, None, None, t_sl_cvar.sl_d, t_sl_cvar.sl_l,
                re_default_thresh=thresh, re_recovery=0.40,
            )
            m = evaluate_treaty_metrics(g, c, r, cfg, primary_premium=p_i, premium_override=pi_cvar, n_active_layers=1)
            my = backend.sim_multiyear_solvency(
                8600 + s, max(2000, n_paths // 4), 10, BASE_U0, p_i - pi_cvar,
                FREQ_POISSON, BASE_LAMBDA, 0.0, SEV_LOMAX, BASE_ALPHA, BASE_BETA, 0.0,
                0.0, None, None, t_sl_cvar.sl_d, t_sl_cvar.sl_l,
                re_default_thresh=thresh, re_recovery=0.40,
            )
            evas.append(m["eva_cvar"])
            tvars.append(m["tvar995_net"])
            tvar999s.append(m["tvar999_net"])
            dprobs.append(my["default_event_prob"])
            ruins.append(my["ruin_prob"])
        rows_def.append({
            "default_thresh_m": thresh if math.isfinite(thresh) else 9999.0,
            "default_label": "No Default" if not math.isfinite(thresh) else f"${thresh:.0f}M",
            "eva_cvar_mean": mean_ci95(evas)[0], "eva_cvar_ci95": mean_ci95(evas)[1],
            "tvar995_mean": mean_ci95(tvars)[0], "tvar999_mean": mean_ci95(tvar999s)[0],
            "default_prob_10yr": mean_ci95(dprobs)[0], "ruin_10yr_mean": mean_ci95(ruins)[0],
        })
    pd.DataFrame(rows_def).to_csv(out_dir / "stress_counterparty.csv", index=False)
    return {"climate_regimes": 6, "overdisp_regimes": 4, "default_thresholds": 5}


def run_exp6_fragmentation_and_cpp_benchmark(out_dir: Path, n_seeds: int, n_paths: int) -> dict:
    print("[Exp 6] Layer-fragmentation paradox & C++17 vs Python throughput benchmark...")
    freq = FrequencyModel(FREQ_POISSON, BASE_LAMBDA)
    sev = SeverityModel(SEV_LOMAX, BASE_ALPHA, BASE_BETA)
    p_i = (1.0 + BASE_THETA_I) * (BASE_LAMBDA * sev.mean)
    cal_g, cal_c, cal_idx = _sample_claim_matrix(freq, sev, max(25000, n_paths), 9100)

    # 6a. Honest Negative Result #3: Layer Fragmentation Paradox
    rows_frag = []
    for scenario, fix_c, amb_slope in [("Frictionless (c=0, slope=0)", 0.0, 0.0), ("Realistic Market (c=$0.25M, slope=0.05)", 0.25, 0.05)]:
        cfg_s = PricingConfig(
            primary_loading=BASE_THETA_I, reins_loading=BASE_RHO_R, coc_rate=BASE_COC,
            fixed_cost_per_layer=fix_c, layer_ambiguity_slope=amb_slope,
        )
        for k in [1, 2, 3, 4]:
            tr, _ = optimize_multilayer_tower(cal_g, cal_c, cal_idx, cfg_s, k_layers=k, objective="eva_cvar", primary_premium=p_i)
            evas, prems, tvars = [], [], []
            for s in range(n_seeds):
                gs, cs, idxs = _sample_claim_matrix(freq, sev, n_paths=n_paths, seed=9200 + s)
                m = eval_per_claim_on_matrix(gs, cs, idxs, 0.0, tr.layer_d, tr.layer_l, cfg_s, primary_premium=p_i)
                evas.append(m["eva_cvar"])
                prems.append(m["reins_premium"])
                tvars.append(m["tvar995_net"])
            rows_frag.append({
                "scenario": scenario, "k_layers": k,
                "eva_cvar_mean": mean_ci95(evas)[0], "eva_cvar_ci95": mean_ci95(evas)[1],
                "reins_premium_mean": mean_ci95(prems)[0], "tvar995_mean": mean_ci95(tvars)[0],
            })
    pd.DataFrame(rows_frag).to_csv(out_dir / "layer_fragmentation.csv", index=False)

    # 6b. Native C++17 vs pure-Python/NumPy throughput benchmark
    rows_bm = []
    # Panjer Poisson
    for k in [512, 1024, 2048, 4096]:
        p = sev.discretize(0.05, min(k, 512))
        t0 = time.perf_counter()
        backend.panjer_poisson(BASE_LAMBDA, p, k, force_ref=True)
        t_py = (time.perf_counter() - t0) * 1000.0
        t0 = time.perf_counter()
        backend.panjer_poisson(BASE_LAMBDA, p, k, force_ref=False)
        t_cpp = (time.perf_counter() - t0) * 1000.0
        rows_bm.append({"kernel": "Panjer Poisson", "size": k, "python_ms": t_py, "cpp_ms": t_cpp, "speedup": t_py / max(t_cpp, 1e-6)})

    # Tilted Radix-2 FFT
    for n_fft in [4096, 16384, 65536, 262144]:
        p = sev.discretize(0.05, min(n_fft // 2, 4096))
        t0 = time.perf_counter()
        backend.fft_compound(FREQ_POISSON, BASE_LAMBDA, 0.0, p, n_fft, tilt=0.002, force_ref=True)
        t_py = (time.perf_counter() - t0) * 1000.0
        t0 = time.perf_counter()
        backend.fft_compound(FREQ_POISSON, BASE_LAMBDA, 0.0, p, n_fft, tilt=0.002, force_ref=False)
        t_cpp = (time.perf_counter() - t0) * 1000.0
        rows_bm.append({"kernel": "Tilted Radix-2 FFT", "size": n_fft, "python_ms": t_py, "cpp_ms": t_cpp, "speedup": t_py / max(t_cpp, 1e-6)})

    # Volterra Ruin
    for n_u in [500, 1500, 4000]:
        du = 0.05
        u = np.arange(n_u, dtype=np.float64) * du
        fb, ti = sev.sf(u), sev.tail_integral(u)
        c = 1.25 * BASE_LAMBDA * sev.mean
        t0 = time.perf_counter()
        backend.volterra_ruin(BASE_LAMBDA, c, du, fb, ti, force_ref=True)
        t_py = (time.perf_counter() - t0) * 1000.0
        t0 = time.perf_counter()
        backend.volterra_ruin(BASE_LAMBDA, c, du, fb, ti, force_ref=False)
        t_cpp = (time.perf_counter() - t0) * 1000.0
        rows_bm.append({"kernel": "Volterra Ruin", "size": n_u, "python_ms": t_py, "cpp_ms": t_cpp, "speedup": t_py / max(t_cpp, 1e-6)})

    # Asmussen-Kroese MC
    for n_sim in [10000, 50000]:
        t0 = time.perf_counter()
        backend.ak_mc_tail(FREQ_POISSON, 6.0, 0.0, SEV_LOMAX, 2.2, 3.0, 250.0, n_sim, 1, force_ref=True)
        t_py = (time.perf_counter() - t0) * 1000.0
        t0 = time.perf_counter()
        backend.ak_mc_tail(FREQ_POISSON, 6.0, 0.0, SEV_LOMAX, 2.2, 3.0, 250.0, n_sim, 1, force_ref=False)
        t_cpp = (time.perf_counter() - t0) * 1000.0
        rows_bm.append({"kernel": "Asmussen-Kroese IS", "size": n_sim, "python_ms": t_py, "cpp_ms": t_cpp, "speedup": t_py / max(t_cpp, 1e-6)})

    # Annual CRN Simulator
    for n_p in [20000, 50000]:
        t0 = time.perf_counter()
        backend.sim_annual_crn(1, n_p, FREQ_POISSON, BASE_LAMBDA, 0.0, SEV_LOMAX, BASE_ALPHA, BASE_BETA, 0.0, 0.1, np.array([5.0]), np.array([float("inf")]), force_ref=True)
        t_py = (time.perf_counter() - t0) * 1000.0
        t0 = time.perf_counter()
        backend.sim_annual_crn(1, n_p, FREQ_POISSON, BASE_LAMBDA, 0.0, SEV_LOMAX, BASE_ALPHA, BASE_BETA, 0.0, 0.1, np.array([5.0]), np.array([float("inf")]), force_ref=False)
        t_cpp = (time.perf_counter() - t0) * 1000.0
        rows_bm.append({"kernel": "Annual CRN Simulator", "size": n_p, "python_ms": t_py, "cpp_ms": t_cpp, "speedup": t_py / max(t_cpp, 1e-6)})

    pd.DataFrame(rows_bm).to_csv(out_dir / "cpp_benchmark.csv", index=False)
    return {"max_speedup": float(max(r["speedup"] for r in rows_bm)), "backend": active_backend()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="Fast CI smoke benchmark")
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    out_dir = Path(args.out) if args.out else (Path("reports/quick") if args.quick else Path("reports"))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()
    if args.quick:
        n_seeds, n_paths, n_my_paths, n_is = 3, 4000, 1500, 4000
        sample_sizes = [300, 1000]
        n_oos, n_boot = 6000, 12
    else:
        n_seeds, n_paths, n_my_paths, n_is = 15, 25000, 10000, 25000
        sample_sizes = [250, 500, 1000, 2000, 5000]
        n_oos, n_boot = 40000, 35

    print(f"=== cat-reinsurance-ruin-opt | mode={'quick' if args.quick else 'full'} | backend={active_backend()} (CPP={CPP_AVAILABLE}) ===")
    s1 = run_exp1_ruin_and_rare_event(out_dir, n_seeds=n_seeds, n_is_sims=n_is)
    s2 = run_exp2_treaty_benchmark(out_dir, n_seeds=n_seeds, n_paths=n_paths, n_my_paths=n_my_paths)
    s3 = run_exp3_stackelberg(out_dir, n_seeds=min(n_seeds, 10), n_paths=n_paths)
    s4 = run_exp4_estimation_censoring(out_dir, n_seeds=min(n_seeds, 10), sample_sizes=sample_sizes, n_oos=n_oos, n_boot=n_boot)
    s5 = run_exp5_stress_tests(out_dir, n_seeds=min(n_seeds, 10), n_paths=n_paths)
    s6 = run_exp6_fragmentation_and_cpp_benchmark(out_dir, n_seeds=min(n_seeds, 10), n_paths=n_paths)

    elapsed = time.perf_counter() - t_start
    meta = {
        "mode": "quick" if args.quick else "full",
        "backend": active_backend(),
        "cpp_available": CPP_AVAILABLE,
        "elapsed_seconds": round(elapsed, 2),
        "n_seeds": n_seeds,
        "n_paths_per_seed": n_paths,
        "exp1": s1,
        "exp2": s2,
        "exp3": s3,
        "exp4": s4,
        "exp5": s5,
        "exp6": s6,
    }
    (out_dir / "summary.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"=== Done in {elapsed:.1f}s -> {out_dir} ===")


if __name__ == "__main__":
    main()
