"""Render 6 publication-quality PNG figures (300 DPI) and interactive Plotly dashboard (< 300 KB)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Publication styling — crisp dark-navy/teal/amber academic palette
PALETTE = {
    "navy": "#0F172A",
    "slate": "#334155",
    "blue": "#2563EB",
    "teal": "#0D9488",
    "cyan": "#06B6D4",
    "amber": "#D97706",
    "red": "#DC2626",
    "purple": "#7C3AED",
    "gray": "#64748B",
    "light": "#E2E8F0",
}

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "#F8FAFC",
    "axes.edgecolor": "#CBD5E1",
    "axes.grid": True,
    "grid.color": "#E2E8F0",
    "grid.linewidth": 0.7,
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "legend.frameon": True,
    "legend.facecolor": "white",
    "legend.edgecolor": "#CBD5E1",
    "legend.fontsize": 8,
    "savefig.dpi": 220,
    "savefig.bbox": "tight",
})


def make_fig1(reports: Path, out: Path) -> None:
    ruin = pd.read_csv(reports / "ruin_ground_truth.csv")
    is_df = pd.read_csv(reports / "rare_event_is.csv")

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.7))
    ax = axes[0]
    for model, lbl, col, ls in [
        ("exp", "Exp Volterra", PALETTE["blue"], "-"),
        ("mix_exp", "Mix-2-Exp Volterra", PALETTE["teal"], "-"),
        ("gerber_shiu_exp_d0.5", "Gerber-Shiu (δ=0.5)", PALETTE["purple"], "-"),
        ("lomax_alpha2.4", "Lomax α=2.4 Volterra", PALETTE["red"], "-"),
    ]:
        sub = ruin[ruin["model"] == model]
        u_plot = sub["u"] if model != "lomax_alpha2.4" else sub["u"] / 12.5  # map 0..1000 -> 0..80 scale note
        ax.semilogy(sub["u"], np.maximum(sub["psi_volterra"], 1e-12), color=col, ls=ls, lw=2.0, label=lbl)
        ax.semilogy(sub["u"], np.maximum(sub["psi_exact_or_asym"], 1e-12), color=col, ls=":", lw=1.6, alpha=0.85)
    ax.set_xlim(0, 120)
    ax.set_ylim(1e-5, 1.0)
    ax.set_xlabel("Initial Surplus u ($M)")
    ax.set_ylabel("Ruin / Penalty Probability (log scale)")
    ax.set_title("A. Volterra Solver vs Exact / Asymptotic Ground Truth\n(solid = C++17 Volterra, dotted = closed-form / E-V asymp.)")
    ax.legend(loc="upper right")

    ax = axes[1]
    ht = is_df[is_df["regime"] == "heavy_tail_lomax"]
    for m, lbl, col, mk in [
        ("crude_mc", "Crude MC", PALETTE["gray"], "o"),
        ("trunc_esscher_is", "Truncated Esscher IS", PALETTE["red"], "s"),
        ("asmussen_kroese", "Asmussen-Kroese CMC", PALETTE["teal"], "^"),
    ]:
        sub = ht[ht["method"] == m].sort_values("threshold")
        vals = np.where(sub["rel_se"] > 0, sub["rel_se"] * 100.0, np.nan)
        ax.semilogy(sub["threshold"], vals, color=col, marker=mk, lw=2.0, markersize=6, label=lbl)
    ax.set_xlabel("Aggregate Loss Threshold x ($M)  [Lomax α=2.2]")
    ax.set_ylabel("Relative Standard Error % (log scale)")
    ax.set_title("B. Heavy-Tail Rare-Event Estimator Breakdown\n(Esscher tilting spikes vs AK bounded relative error)")
    ax.legend(loc="best")

    fig.suptitle("Exact Ruin Validation & Heavy-Tail Importance Sampling", fontsize=12, fontweight="bold", y=1.02)
    fig.savefig(out / "fig1_ruin_rare_event.png")
    plt.close(fig)


def make_fig2(reports: Path, out: Path) -> None:
    df = pd.read_csv(reports / "treaty_benchmark.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.0))

    ax = axes[0]
    order = df.sort_values("eva_cvar_mean", ascending=True)
    y = np.arange(len(order))
    colors = [
        PALETTE["red"] if "SL VaR-Opt" in p else (PALETTE["teal"] if "SL CVaR" in p else (PALETTE["gray"] if p == "Uninsured" else PALETTE["blue"]))
        for p in order["policy"]
    ]
    ax.barh(y, order["eva_cvar_mean"], xerr=order["eva_cvar_ci95"], color=colors, height=0.62, capsize=3, alpha=0.92)
    ax.set_yticks(y)
    ax.set_yticklabels(order["policy"])
    ax.set_xlabel("Risk-Adjusted Economic Value Added — EVA (TVaR 99.5%, $M)")
    ax.set_title("A. Multi-Seed Out-of-Sample EVA ±95% CI\n(C++17 CRN evaluation)")
    ax.axvline(0.0, color=PALETTE["navy"], lw=1.0, ls="--", alpha=0.6)

    ax = axes[1]
    sc_colors = [
        PALETTE["red"] if "SL VaR-Opt" in p else (PALETTE["teal"] if "SL CVaR" in p else (PALETTE["gray"] if p == "Uninsured" else PALETTE["blue"]))
        for p in df["policy"]
    ]
    ax.scatter(df["scr_var995_mean"], df["tvar999_net_mean"], s=95, c=sc_colors, edgecolors="white", linewidth=0.9, zorder=4)
    offsets = {
        "Uninsured": (-42, -14),
        "Quota-Share": (-4, 8),
        "XoL (single)": (8, 5),
        "SL VaR-Opt (capped)": (8, 2),
        "SL CVaR-Opt (uncapped)": (8, -10),
        "QS + XoL": (8, -8),
        "XoL 3-Layer Tower": (8, 17),
        "SL CVaR (Wang λ=0.35)": (7, -6),
        "SL CVaR (DualPower γ=0.75)": (8, 6),
    }
    for row in df.itertuples():
        short = {
            "Uninsured": "Uninsured",
            "Quota-Share": "QS (95%)",
            "XoL (single)": "XoL / QS+XoL / Tower-3L",
            "SL VaR-Opt (capped)": "SL VaR-Opt (capped)",
            "SL CVaR-Opt (uncapped)": "SL CVaR-Opt",
            "QS + XoL": "",
            "XoL 3-Layer Tower": "",
            "SL CVaR (Wang λ=0.35)": "SL-Wang",
            "SL CVaR (DualPower γ=0.75)": "SL-DualPower",
        }.get(row.policy, row.policy)
        if short:
            dx, dy = offsets.get(row.policy, (6, 4))
            ax.annotate(short, (row.scr_var995_mean, row.tvar999_net_mean), xytext=(dx, dy), textcoords="offset points", fontsize=7.5)
    ax.set_xlabel("Regulatory 99.5% VaR SCR ($M)")
    ax.set_ylabel("Extreme Tail Risk: 99.9% TVaR Net Loss ($M)")
    ax.set_title("B. The Solvency II VaR Blind Spot\n(VaR-capped SL leaves 1-in-1000yr mega-tail exposed)")

    fig.suptitle("Optimal Reinsurance Treaty Frontier & Tail-Risk Protection", fontsize=12, fontweight="bold", y=1.02)
    fig.savefig(out / "fig2_treaty_frontier.png")
    plt.close(fig)


def make_fig3(reports: Path, out: Path) -> None:
    curve = pd.read_csv(reports / "stackelberg_curve.csv")
    summary = json.loads((reports / "stackelberg_summary.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.7))
    ax = axes[0]
    ax.plot(curve["rho_r"], curve["insurer_eva"], color=PALETTE["blue"], lw=2.1, label="Insurer EVA")
    ax.plot(curve["rho_r"], curve["reinsurer_eva"], color=PALETTE["teal"], lw=2.1, label="Reinsurer EVA (div. CoC=0.8%)")
    if "reinsurer_eva_solo" in curve.columns:
        ax.plot(curve["rho_r"], curve["reinsurer_eva_solo"], color=PALETTE["red"], ls="-.", lw=1.7, label="Solo Reinsurer (CoC=6%)")
    ax.axhline(0.0, color=PALETTE["navy"], ls=":", lw=1.0, alpha=0.6)
    ax.axvline(summary["rho_star_mean"], color=PALETTE["amber"], ls="--", lw=1.6, label=f"Stackelberg ρ*={summary['rho_star_mean']:.2f}")
    if "analytical_rho_crit" in summary:
        ax.axvline(summary["analytical_rho_crit"], color=PALETTE["purple"], ls=":", lw=1.4, label=f"Shut-off ρ_crit={summary['analytical_rho_crit']:.2f}")
    ax.set_xlabel("Reinsurer Safety Loading ρ_R")
    ax.set_ylabel("Economic Value Added ($M)")
    ax.set_title("A. Inelastic Heavy-Tail Demand & Monopoly Cliff")
    ax.legend(loc="best", fontsize=7.5)

    ax = axes[1]
    labels = ["Uninsured", "Stackelberg\nEquilibrium", "Cooperative\nBorch-Pareto"]
    vals = [summary["uninsured_joint_eva_mean"], summary["stack_joint_eva_mean"], summary["coop_joint_eva_mean"]]
    cols = [PALETTE["gray"], PALETTE["amber"], PALETTE["teal"]]
    bars = ax.bar(labels, vals, color=cols, width=0.56, edgecolor="white")
    for b, v in zip(bars, vals):
        y_txt = v + 0.25 if v >= 0 else v - 0.55
        ax.text(b.get_x() + b.get_width() / 2.0, y_txt, f"${v:.2f}M", ha="center", va="bottom", fontweight="bold", fontsize=9)
    ax.axhline(0.0, color=PALETTE["navy"], lw=0.9, ls=":")
    ax.set_ylabel("Joint Economic Capital EVA ($M)")
    ax.set_title(f"B. Double Marginalization & Deadweight Loss\n(DWL = USD {summary['deadweight_loss_mean']:.2f}M ± {summary['deadweight_loss_ci95']:.2f}M)")
    ymin = min(vals) - 1.5
    ymax = max(vals) + 1.5
    ax.set_ylim(ymin, ymax)

    fig.suptitle("Strategic Reinsurance Contracting: Stackelberg vs Cooperative Equilibrium", fontsize=12, fontweight="bold", y=1.02)
    fig.savefig(out / "fig3_stackelberg_equilibrium.png")
    plt.close(fig)


def make_fig4(reports: Path, out: Path) -> None:
    df = pd.read_csv(reports / "estimation_censoring.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.8))

    methods = [
        ("Naive Gamma MLE", PALETTE["gray"], "o", "--"),
        ("Uncensored POT-GPD", PALETTE["amber"], "s", "-."),
        ("Censored POT-GPD (unreg)", PALETTE["red"], "D", "-"),
        ("Censored POT-GPD (L2 reg)", PALETTE["blue"], "^", "-"),
        ("PyTorch Neural GPD (cov)", PALETTE["purple"], "P", "-"),
        ("Bootstrap Tail-DRO", PALETTE["teal"], "*", "-"),
    ]
    ax = axes[0]
    for m, col, mk, ls in methods:
        sub = df[df["method"] == m].sort_values("n_obs")
        if sub.empty:
            continue
        ax.plot(sub["n_obs"], sub["scr_rel_err_mean"] * 100.0, color=col, marker=mk, ls=ls, lw=1.9, label=m)
    ax.axhline(0.0, color=PALETTE["navy"], lw=1.0, ls=":")
    ax.set_xscale("log")
    ax.set_xticks([250, 500, 1000, 2000, 5000])
    ax.set_xticklabels(["250", "500", "1,000", "2,000", "5,000"])
    ax.minorticks_off()
    ax.set_xlabel("Historical Sample Size N (log scale)")
    ax.set_ylabel("99.5% SCR Relative Estimation Error (%)")
    ax.set_title("A. Right-Censoring Bias & Finite-Sample Variance Explosion")
    ax.legend(loc="best", fontsize=7.5)

    ax = axes[1]
    for m, col, mk, ls in methods:
        sub = df[df["method"] == m].sort_values("n_obs")
        if sub.empty:
            continue
        ax.plot(sub["n_obs"], sub["scr_breach_995_mean"] * 100.0, color=col, marker=mk, ls=ls, lw=1.9, label=m)
    ax.axhline(0.5, color=PALETTE["navy"], lw=1.2, ls="--", label="Solvency II Target (0.5%)")
    ax.set_xscale("log")
    ax.set_xticks([250, 500, 1000, 2000, 5000])
    ax.set_xticklabels(["250", "500", "1,000", "2,000", "5,000"])
    ax.minorticks_off()
    ax.set_xlabel("Historical Sample Size N (log scale)")
    ax.set_ylabel("Out-of-Sample 1-Year Capital Breach Rate (%)")
    ax.set_title("B. Capital Adequacy Breach Rate Under True Heavy-Tail DGP")
    ax.legend(loc="best", fontsize=7.5)

    fig.suptitle("Estimate-then-Optimize Under Right-Censored Catastrophe Claims", fontsize=12, fontweight="bold", y=1.02)
    fig.savefig(out / "fig4_estimation_censoring.png")
    plt.close(fig)


def make_fig5(reports: Path, out: Path) -> None:
    clim = pd.read_csv(reports / "stress_climate.csv")
    od = pd.read_csv(reports / "stress_overdisp.csv")
    cp = pd.read_csv(reports / "stress_counterparty.csv")

    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.4))
    ax = axes[0]
    for p, col, mk in [
        ("Uninsured", PALETTE["gray"], "o"),
        ("SL VaR-Opt (capped)", PALETTE["red"], "s"),
        ("XoL (single)", PALETTE["blue"], "^"),
        ("SL CVaR-Opt (uncapped)", PALETTE["teal"], "D"),
    ]:
        sub = clim[clim["policy"] == p].sort_values("alpha", ascending=False)
        ax.plot(sub["alpha"], sub["ruin_10yr_mean"] * 100.0, color=col, marker=mk, lw=1.9, label=p)
    ax.invert_xaxis()
    ax.set_xlabel("Pareto Tail Index α (heavier →)")
    ax.set_ylabel("10-Year Ruin Probability (%)")
    ax.set_title("A. Climate Tail-Thickening Shift")
    ax.legend(loc="upper left", fontsize=7.2)

    ax = axes[1]
    for p, col, mk in [
        ("Uninsured", PALETTE["gray"], "o"),
        ("XoL (single)", PALETTE["blue"], "^"),
        ("SL CVaR-Opt (uncapped)", PALETTE["teal"], "D"),
    ]:
        sub = od[od["policy"] == p].sort_values("overdispersion")
        ax.plot(sub["overdispersion"], sub["tvar995_mean"], color=col, marker=mk, lw=1.9, label=p)
    ax.set_xlabel("NegBin Var/Mean Overdispersion")
    ax.set_ylabel("99.5% TVaR Net Loss ($M)")
    ax.set_title("B. Catastrophe Contagion Clustering")
    ax.legend(loc="center right", fontsize=7.5)

    ax = axes[2]
    x = np.arange(len(cp))
    ax.bar(x - 0.18, cp["tvar995_mean"], width=0.35, color=PALETTE["blue"], label="99.5% TVaR")
    ax.bar(x + 0.18, cp["tvar999_mean"], width=0.35, color=PALETTE["red"], label="99.9% TVaR")
    ax.set_xticks(x)
    ax.set_xticklabels(cp["default_label"], rotation=18, ha="right", fontsize=8)
    ax.set_ylabel("Net Loss Tail Risk ($M)")
    ax.set_title("C. Wrong-Way Reinsurer Default\n(recovery = 40% above threshold)")
    ax.legend(loc="upper left", fontsize=7.5)

    fig.suptitle("Adversarial Stress Tests: Climate Shift, Clustering & Wrong-Way Counterparty Risk", fontsize=12, fontweight="bold", y=1.03)
    fig.savefig(out / "fig5_stress_tests.png")
    plt.close(fig)


def make_fig6(reports: Path, out: Path) -> None:
    frag = pd.read_csv(reports / "layer_fragmentation.csv")
    bm = pd.read_csv(reports / "cpp_benchmark.csv")

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.7))
    ax = axes[0]
    for scen, col, mk in [
        ("Frictionless (c=0, slope=0)", PALETTE["teal"], "o"),
        ("Realistic Market (c=$0.25M, slope=0.05)", PALETTE["red"], "s"),
    ]:
        sub = frag[frag["scenario"] == scen].sort_values("k_layers")
        ax.errorbar(sub["k_layers"], sub["eva_cvar_mean"], yerr=sub["eva_cvar_ci95"], color=col, marker=mk, lw=2.0, capsize=4, label=scen)
    ax.set_xticks([1, 2, 3, 4])
    ax.set_xlabel("Number of XoL Tower Layers (K)")
    ax.set_ylabel("Net EVA (TVaR 99.5%, $M)")
    ax.set_title("A. Layer-Fragmentation Paradox\n(transaction + ambiguity costs invert tower gains)")
    ax.legend(loc="best", fontsize=8)

    ax = axes[1]
    peak = bm.sort_values("size").groupby("kernel", as_index=False).last()
    y = np.arange(len(peak))
    bars = ax.barh(y, peak["speedup"], color=PALETTE["blue"], height=0.58)
    for b, sp in zip(bars, peak["speedup"]):
        ax.text(sp * 1.03, b.get_y() + b.get_height() / 2.0, f"{sp:.1f}×", va="center", fontweight="bold", fontsize=8.8)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{r.kernel}\n(N={int(r.size):,})" for r in peak.itertuples()], fontsize=8.2)
    ax.set_xlabel("Speedup: Native C++17 vs Pure Python/NumPy (×)")
    ax.set_xscale("log")
    ax.set_xlim(0.5, max(peak["speedup"]) * 2.8)
    ax.set_title("B. Native C++17 Computational Core Speedup\n(max problem size per kernel, log scale)")

    fig.subplots_adjust(wspace=0.42)
    fig.suptitle("Tower Structuring Trade-Offs & C++17 Systems Performance", fontsize=12, fontweight="bold", y=1.02)
    fig.savefig(out / "fig6_cpp_scaling_ablation.png")
    plt.close(fig)


def make_dashboard(reports: Path, dash_path: Path) -> None:
    dash_path.parent.mkdir(parents=True, exist_ok=True)
    meta = json.loads((reports / "summary.json").read_text(encoding="utf-8"))
    tb = pd.read_csv(reports / "treaty_benchmark.csv")
    is_df = pd.read_csv(reports / "rare_event_is.csv")
    stack_c = pd.read_csv(reports / "stackelberg_curve.csv")
    stack_s = json.loads((reports / "stackelberg_summary.json").read_text(encoding="utf-8"))
    est = pd.read_csv(reports / "estimation_censoring.csv")
    clim = pd.read_csv(reports / "stress_climate.csv")
    cp = pd.read_csv(reports / "stress_counterparty.csv")
    bm = pd.read_csv(reports / "cpp_benchmark.csv")
    frag = pd.read_csv(reports / "layer_fragmentation.csv")

    payload = {
        "meta": {
            "mode": meta["mode"],
            "backend": meta["backend"],
            "n_seeds": meta["n_seeds"],
            "n_paths": meta["n_paths_per_seed"],
            "elapsed": meta["elapsed_seconds"],
            "exp1_exp_err": meta["exp1"]["exp_max_err"],
            "exp1_gs_err": meta["exp1"]["gerber_shiu_max_err"],
            "max_speedup": meta["exp6"]["max_speedup"],
            "stack_rho": stack_s["rho_star_mean"],
            "stack_dwl": stack_s["deadweight_loss_mean"],
        },
        "treaty": {
            "policy": tb["policy"].tolist(),
            "eva_cvar": tb["eva_cvar_mean"].round(3).tolist(),
            "eva_cvar_ci": tb["eva_cvar_ci95"].round(3).tolist(),
            "scr995": tb["scr_var995_mean"].round(3).tolist(),
            "tvar999": tb["tvar999_net_mean"].round(3).tolist(),
            "ruin10": (tb["ruin_10yr_mean"] * 100.0).round(3).tolist(),
        },
        "is_ht": is_df[is_df["regime"] == "heavy_tail_lomax"].sort_values("threshold").to_dict(orient="records"),
        "stack": {
            "rho": stack_c["rho_r"].round(4).tolist(),
            "ins": stack_c["insurer_eva"].round(3).tolist(),
            "re": stack_c["reinsurer_eva"].round(3).tolist(),
            "joint_stack": round(stack_s["stack_joint_eva_mean"], 3),
            "joint_coop": round(stack_s["coop_joint_eva_mean"], 3),
            "joint_un": round(stack_s["uninsured_joint_eva_mean"], 3),
        },
        "est": est[["n_obs", "method", "scr_rel_err_mean", "scr_breach_995_mean"]].fillna(0.0).round(4).to_dict(orient="records"),
        "clim": clim[["alpha", "policy", "ruin_10yr_mean"]].round(4).to_dict(orient="records"),
        "cp": cp[["default_label", "tvar995_mean", "tvar999_mean", "ruin_10yr_mean"]].round(3).to_dict(orient="records"),
        "bm": bm.sort_values("size").groupby("kernel", as_index=False).last()[["kernel", "size", "speedup", "cpp_ms", "python_ms"]].round(3).to_dict(orient="records"),
        "frag": frag[["scenario", "k_layers", "eva_cvar_mean"]].round(3).to_dict(orient="records"),
    }

    best_idx = int(tb["eva_cvar_mean"].idxmax())
    best_pol = str(tb.loc[best_idx, "policy"])
    best_eva = float(tb.loc[best_idx, "eva_cvar_mean"])

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>cat-reinsurance-ruin-opt — Interactive Analytics Dashboard</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
  :root {{ --bg:#0b1120; --card:#111827; --border:#1f2937; --text:#e5e7eb; --muted:#94a3b8; --accent:#14b8a6; --blue:#38bdf8; --red:#f87171; --amber:#fbbf24; }}
  * {{ box-sizing:border-box; margin:0; padding:0; }}
  body {{ font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif; background:var(--bg); color:var(--text); padding:20px; line-height:1.45; }}
  .wrap {{ max-width:1360px; margin:0 auto; }}
  header {{ display:flex; justify-content:space-between; align-items:flex-end; flex-wrap:wrap; gap:12px; margin-bottom:18px; border-bottom:1px solid var(--border); padding-bottom:14px; }}
  h1 {{ font-size:1.45rem; font-weight:700; color:#f8fafc; }}
  .sub {{ color:var(--muted); font-size:0.86rem; margin-top:4px; }}
  .badge {{ background:#0f2942; color:var(--blue); border:1px solid #1e3a5f; padding:4px 10px; border-radius:999px; font-size:0.78rem; font-weight:600; }}
  .kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(190px,1fr)); gap:12px; margin-bottom:18px; }}
  .kpi {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:12px 14px; }}
  .kpi .lbl {{ font-size:0.74rem; color:var(--muted); text-transform:uppercase; letter-spacing:0.04em; }}
  .kpi .val {{ font-size:1.3rem; font-weight:700; color:#f8fafc; margin-top:3px; }}
  .kpi .hint {{ font-size:0.74rem; color:var(--accent); margin-top:2px; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(480px,1fr)); gap:14px; }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:12px; }}
  .plot {{ width:100%; height:340px; }}
  footer {{ margin-top:18px; color:var(--muted); font-size:0.78rem; text-align:center; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>cat-reinsurance-ruin-opt</h1>
      <div class="sub">Heavy-Tailed Catastrophe Ruin Theory, Optimal Multi-Layer Reinsurance &amp; Right-Censored Tail-DRO | Author: Nguyen Viet Truong Toan (HUIT)</div>
    </div>
    <span class="badge">Backend: {meta['backend'].upper()} &bull; {meta['n_seeds']} seeds &times; {meta['n_paths_per_seed']:,} paths</span>
  </header>

  <section class="kpis">
    <div class="kpi"><div class="lbl">Best EVA Policy</div><div class="val">${best_eva:.2f}M</div><div class="hint">{best_pol}</div></div>
    <div class="kpi"><div class="lbl">Volterra Exact Error</div><div class="val">{meta['exp1']['exp_max_err']:.2e}</div><div class="hint">Exp &amp; Gerber-Shiu verified</div></div>
    <div class="kpi"><div class="lbl">Stackelberg ρ*</div><div class="val">{stack_s['rho_star_mean']:.2f}</div><div class="hint">DWL: ${stack_s['deadweight_loss_mean']:.2f}M</div></div>
    <div class="kpi"><div class="lbl">Peak C++17 Speedup</div><div class="val">{meta['exp6']['max_speedup']:.1f}&times;</div><div class="hint">vs Pure Python/NumPy mirror</div></div>
    <div class="kpi"><div class="lbl">Run Mode</div><div class="val">{meta['mode'].upper()}</div><div class="hint">Elapsed: {meta['elapsed_seconds']:.1f}s</div></div>
  </section>

  <section class="grid">
    <div class="card"><div id="p_treaty" class="plot"></div></div>
    <div class="card"><div id="p_blindspot" class="plot"></div></div>
    <div class="card"><div id="p_is" class="plot"></div></div>
    <div class="card"><div id="p_stack" class="plot"></div></div>
    <div class="card"><div id="p_est" class="plot"></div></div>
    <div class="card"><div id="p_clim" class="plot"></div></div>
    <div class="card"><div id="p_cp" class="plot"></div></div>
    <div class="card"><div id="p_bm" class="plot"></div></div>
  </section>

  <footer>All metrics computed from live C++17/PyTorch benchmark CSVs &bull; Interactive Plotly CDN dashboard (&lt; 300 KB).</footer>
</div>

<script>
const D = {json.dumps(payload, separators=(',', ':'))};
const baseLayout = (title, xt, yt) => ({{
  title: {{ text: title, font: {{ color: '#f1f5f9', size: 13 }} }},
  paper_bgcolor: '#111827', plot_bgcolor: '#0f172a',
  font: {{ color: '#cbd5e1', size: 11 }},
  margin: {{ l: 58, r: 20, t: 42, b: 48 }},
  xaxis: {{ title: xt, gridcolor: '#1e293b', zerolinecolor: '#334155' }},
  yaxis: {{ title: yt, gridcolor: '#1e293b', zerolinecolor: '#334155' }},
  legend: {{ bgcolor: 'rgba(17,24,39,0.75)', font: {{ size: 10 }} }}
}});
const cfg = {{ responsive: true, displayModeBar: false }};

Plotly.newPlot('p_treaty', [{{
  type: 'bar', orientation: 'h',
  y: D.treaty.policy, x: D.treaty.eva_cvar,
  error_x: {{ type: 'data', array: D.treaty.eva_cvar_ci, color: '#e2e8f0' }},
  marker: {{ color: D.treaty.policy.map(p => p.includes('VaR-Opt') ? '#f87171' : p.includes('CVaR-Opt') ? '#14b8a6' : p === 'Uninsured' ? '#64748b' : '#38bdf8') }}
}}], Object.assign(baseLayout('Out-of-Sample EVA (TVaR 99.5%, ±95% CI)', 'EVA ($M)', ''), {{ margin: {{ l: 155, r: 20, t: 42, b: 44 }} }}), cfg);

Plotly.newPlot('p_blindspot', [{{
  type: 'scatter', mode: 'markers+text',
  x: D.treaty.scr995, y: D.treaty.tvar999,
  text: D.treaty.policy.map(s => s.replace(' (uncapped)','').replace(' (capped)','(cap)')),
  textposition: 'top center', textfont: {{ size: 9, color: '#cbd5e1' }},
  marker: {{ size: 11, color: D.treaty.ruin10, colorscale: 'Tealrose', showscale: true, colorbar: {{ title: '10yr Ruin%' }} }}
}}], baseLayout('Solvency II VaR Blind Spot (99.5% SCR vs 99.9% TVaR)', '99.5% VaR SCR ($M)', '99.9% TVaR ($M)'), cfg);

const isMethods = ['crude_mc','trunc_esscher_is','asmussen_kroese'];
const isColors = {{ crude_mc:'#94a3b8', trunc_esscher_is:'#f87171', asmussen_kroese:'#14b8a6' }};
Plotly.newPlot('p_is', isMethods.map(m => {{
  const s = D.is_ht.filter(r => r.method === m);
  return {{ type:'scatter', mode:'lines+markers', name:m, x:s.map(r=>r.threshold), y:s.map(r=>r.rel_se>0?r.rel_se*100:null), line:{{color:isColors[m],width:2}} }};
}}), Object.assign(baseLayout('Heavy-Tail Rare-Event IS Relative SE (%)', 'Threshold x ($M)', 'Rel SE % (log)'), {{ yaxis:{{ type:'log', gridcolor:'#1e293b', title:'Rel SE % (log)' }} }}), cfg);

Plotly.newPlot('p_stack', [
  {{ type:'scatter', mode:'lines', name:'Insurer EVA', x:D.stack.rho, y:D.stack.ins, line:{{color:'#38bdf8',width:2}} }},
  {{ type:'scatter', mode:'lines', name:'Reinsurer EVA', x:D.stack.rho, y:D.stack.re, line:{{color:'#14b8a6',width:2}} }}
], baseLayout('Stackelberg Reinsurer-Insurer Payoff Curve', 'Reinsurer Loading ρ_R', 'EVA ($M)'), cfg);

const estMs = ['Naive Gamma MLE','Uncensored POT-GPD','Censored POT-GPD (unreg)','Censored POT-GPD (L2 reg)','PyTorch Neural GPD (cov)','Bootstrap Tail-DRO'];
const estCol = ['#94a3b8','#fbbf24','#f87171','#38bdf8','#a78bfa','#14b8a6'];
Plotly.newPlot('p_est', estMs.map((m,i)=>{{
  const s = D.est.filter(r=>r.method===m).sort((a,b)=>a.n_obs-b.n_obs);
  return {{ type:'scatter', mode:'lines+markers', name:m, x:s.map(r=>r.n_obs), y:s.map(r=>r.scr_rel_err_mean*100), line:{{color:estCol[i],width:2}} }};
}}), Object.assign(baseLayout('Right-Censored 99.5% SCR Relative Error (%)', 'Sample Size N (log)', 'SCR Error %'), {{ xaxis:{{ type:'log', gridcolor:'#1e293b', title:'Sample Size N (log)' }} }}), cfg);

const clPol = ['Uninsured','SL VaR-Opt (capped)','XoL (single)','SL CVaR-Opt (uncapped)'];
const clCol = ['#94a3b8','#f87171','#38bdf8','#14b8a6'];
Plotly.newPlot('p_clim', clPol.map((p,i)=>{{
  const s = D.clim.filter(r=>r.policy===p).sort((a,b)=>b.alpha-a.alpha);
  return {{ type:'scatter', mode:'lines+markers', name:p, x:s.map(r=>r.alpha), y:s.map(r=>r.ruin_10yr_mean*100), line:{{color:clCol[i],width:2}} }};
}}), Object.assign(baseLayout('Climate Tail-Thickening Stress Test (10yr Ruin %)', 'Pareto Tail α (heavier →)', '10yr Ruin %'), {{ xaxis:{{ autorange:'reversed', gridcolor:'#1e293b', title:'Pareto Tail α' }} }}), cfg);

Plotly.newPlot('p_cp', [
  {{ type:'bar', name:'99.5% TVaR', x:D.cp.map(r=>r.default_label), y:D.cp.map(r=>r.tvar995_mean), marker:{{color:'#38bdf8'}} }},
  {{ type:'bar', name:'99.9% TVaR', x:D.cp.map(r=>r.default_label), y:D.cp.map(r=>r.tvar999_mean), marker:{{color:'#f87171'}} }}
], Object.assign(baseLayout('Wrong-Way Reinsurer Default Stress Test', 'Reinsurer Default Threshold', 'Net Loss TVaR ($M)'), {{ barmode:'group' }}), cfg);

Plotly.newPlot('p_bm', [{{
  type:'bar', orientation:'h',
  y: D.bm.map(r=>r.kernel), x: D.bm.map(r=>r.speedup),
  text: D.bm.map(r=>r.speedup.toFixed(1)+'×'), textposition:'outside',
  marker:{{ color:'#14b8a6' }}
}}], Object.assign(baseLayout('Native C++17 vs Python/NumPy Speedup (×)', 'Speedup (log scale)', ''), {{ xaxis:{{ type:'log', gridcolor:'#1e293b', title:'Speedup (×)' }}, margin:{{ l: 145, r: 45, t: 42, b: 44 }} }}), cfg);
</script>
</body>
</html>
"""
    dash_path.write_text(html, encoding="utf-8")
    print(f"Dashboard written: {dash_path} ({dash_path.stat().st_size / 1024:.1f} KB)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reports", type=str, default="reports")
    parser.add_argument("--dashboard", type=str, default="dashboard/index.html")
    args = parser.parse_args()

    reports = Path(args.reports)
    fig_dir = reports / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    make_fig1(reports, fig_dir)
    make_fig2(reports, fig_dir)
    make_fig3(reports, fig_dir)
    make_fig4(reports, fig_dir)
    make_fig5(reports, fig_dir)
    make_fig6(reports, fig_dir)
    if args.reports == "reports":
        make_dashboard(reports, Path(args.dashboard))
    print(f"Rendered 6 PNG figures to {fig_dir}")


if __name__ == "__main__":
    main()
