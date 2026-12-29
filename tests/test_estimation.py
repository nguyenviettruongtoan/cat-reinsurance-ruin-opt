"""Right-censored GPD MLE, PyTorch Neural GPD, and bootstrap tests."""

import numpy as np
import pytest

from catre.estimation import fit_gpd_mle, fit_torch_neural_gpd, simulate_censored_claims
from catre.severity import SEV_LOMAX, SeverityModel


def test_censored_gpd_recovers_lomax_tail_index():
    alpha_true, beta_true = 2.5, 3.0
    xi_true = 1.0 / alpha_true  # 0.40
    sev = SeverityModel(SEV_LOMAX, sev1=alpha_true, sev2=beta_true)
    obs, is_cen, _, _ = simulate_censored_claims(sev, n_obs=6000, policy_limit=20.0, seed=55)
    u = float(np.quantile(obs, 0.75))
    mask = obs > u
    exc = obs[mask] - u
    cen_m = is_cen[mask]
    assert np.sum(cen_m) > 10  # ensure censoring is actually active

    xi_cen, _ = fit_gpd_mle(exc, cen_m)
    xi_unc, _ = fit_gpd_mle(exc, np.zeros_like(cen_m))
    # Censored MLE should be significantly closer to true xi than ignoring censoring
    assert abs(xi_cen - xi_true) < 0.12
    assert xi_unc < xi_cen


def test_torch_neural_gpd_trains_and_stays_bounded():
    pytest.importorskip("torch")
    sev = SeverityModel(SEV_LOMAX, sev1=2.4, sev2=3.0)
    obs, is_cen, _, z = simulate_censored_claims(sev, n_obs=1500, policy_limit=22.0, seed=77, covariate_effect=0.25)
    u = float(np.quantile(obs, 0.75))
    mask = obs > u
    xi_hat, beta_hat, info = fit_torch_neural_gpd(
        obs[mask] - u, is_cen[mask], z[mask], epochs=60, lr=3e-2, seed=1
    )
    assert np.all((xi_hat > 0.03) & (xi_hat < 0.81))
    assert np.all(np.isfinite(beta_hat) & (beta_hat > 0.0))
    assert np.isfinite(info["best_val_nll"])
