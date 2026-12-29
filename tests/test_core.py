"""Core mathematical ground-truth verification tests."""

import math
import numpy as np
import pytest

from catre import backend
from catre.severity import (
    FREQ_NEGBIN,
    FREQ_POISSON,
    SEV_EXP,
    SEV_LOMAX,
    SeverityModel,
    asymptotic_ruin_lomax,
    exact_gerber_shiu_exp_laplace,
    exact_ruin_exp,
    exact_ruin_mix_exp,
    gerber_shiu_exp_volterra_inputs,
)


def test_panjer_vs_tilted_fft_poisson():
    sev = SeverityModel(SEV_EXP, sev1=2.0)
    h = 0.05
    m_len = 512
    p = sev.discretize(h, m_len, method="midpoint")
    lam = 3.0
    g_panjer = backend.panjer_poisson(lam, p, 1024)
    g_fft = backend.fft_compound(FREQ_POISSON, lam, 0.0, p, 1024, tilt=0.01)
    assert np.sum(g_panjer) == pytest.approx(1.0, abs=1e-4)
    assert np.max(np.abs(g_panjer - g_fft)) < 1e-8


def test_panjer_vs_fft_negbin():
    sev = SeverityModel(SEV_LOMAX, sev1=3.5, sev2=5.0)
    h = 0.1
    m_len = 512
    p = sev.discretize(h, m_len, method="midpoint")
    r_shape, p_nb = 4.0, 0.4
    g_panjer = backend.panjer_negbin(r_shape, p_nb, p, 1024)
    g_fft = backend.fft_compound(FREQ_NEGBIN, r_shape, p_nb, p, 1024, tilt=0.008)
    assert np.max(np.abs(g_panjer - g_fft)) < 1e-8


def test_volterra_ruin_matches_exact_exponential():
    lam, mu, theta = 10.0, 1.0, 0.25
    c = (1.0 + theta) * lam * mu
    du = 0.02
    u_grid = np.arange(1501, dtype=np.float64) * du
    sev = SeverityModel(SEV_EXP, sev1=mu)
    psi_num = backend.volterra_ruin(lam, c, du, sev.sf(u_grid), sev.tail_integral(u_grid))
    psi_exact = exact_ruin_exp(u_grid, mu, theta)
    assert np.max(np.abs(psi_num - psi_exact)) < 5e-4


def test_volterra_ruin_matches_exact_mix_exponential():
    lam, theta = 8.0, 0.30
    p, m1, m2 = 0.7, 0.6, 2.4
    sev = SeverityModel(3, sev1=p, sev2=m1, sev3=m2)
    c = (1.0 + theta) * lam * sev.mean
    du = 0.02
    u_grid = np.arange(1501, dtype=np.float64) * du
    psi_num = backend.volterra_ruin(lam, c, du, sev.sf(u_grid), sev.tail_integral(u_grid))
    psi_exact = exact_ruin_mix_exp(u_grid, p, m1, m2, theta)
    assert np.max(np.abs(psi_num - psi_exact)) < 5e-4


def test_volterra_gerber_shiu_matches_exact_exp_laplace():
    lam, mu, theta, delta = 10.0, 1.0, 0.25, 0.5
    du = 0.02
    u_grid = np.arange(1001, dtype=np.float64) * du
    scale, kernel, rhs = gerber_shiu_exp_volterra_inputs(u_grid, lam, mu, theta, delta)
    phi_num = backend.volterra_general(scale, du, kernel, rhs)
    phi_exact = exact_gerber_shiu_exp_laplace(u_grid, lam, mu, theta, delta)
    assert np.max(np.abs(phi_num - phi_exact)) < 5e-4


def test_volterra_lomax_approaches_embrechts_veraverbeke_asymptotic():
    alpha, beta, theta, lam = 2.4, 2.0, 0.30, 5.0
    sev = SeverityModel(SEV_LOMAX, sev1=alpha, sev2=beta)
    c = (1.0 + theta) * lam * sev.mean
    du = 0.25
    u_grid = np.arange(4001, dtype=np.float64) * du  # up to u = 1000
    psi_num = backend.volterra_ruin(lam, c, du, sev.sf(u_grid), sev.tail_integral(u_grid))
    psi_asym = asymptotic_ruin_lomax(u_grid, alpha, beta, theta)
    # Slow O(1/u) convergence: ratio strictly shrinks toward 1.0 as u grows from 200 to 1000
    r_200 = psi_num[800] / psi_asym[800]
    r_1000 = psi_num[-1] / psi_asym[-1]
    assert abs(r_1000 - 1.0) < abs(r_200 - 1.0)
    assert 0.95 < r_1000 < 1.12


def test_esscher_and_ak_unbiased_against_ground_truth():
    # Compound Poisson-Exp tail via FFT ground truth vs Esscher IS vs AK MC
    lam, mu = 3.0, 2.0
    sev = SeverityModel(SEV_EXP, sev1=mu)
    h = 0.05
    p = sev.discretize(h, 1024, method="midpoint")
    g = backend.fft_compound(FREQ_POISSON, lam, 0.0, p, 2048, tilt=0.005)
    threshold = 30.0
    idx = int(round(threshold / h))
    p_fft = float(np.sum(g[idx + 1 :]))

    m_es, _, se_es, tilt = backend.esscher_is_exp(lam, mu, threshold, 20000, 42)
    m_ak, _, se_ak = backend.ak_mc_tail(FREQ_POISSON, lam, 0.0, SEV_EXP, mu, 0.0, threshold, 20000, 42)
    assert tilt > 0.0
    assert abs(m_es - p_fft) < max(4.0 * se_es, 2e-5)
    assert abs(m_ak - p_fft) < max(4.0 * se_ak, 2e-5)


def test_ak_dramatically_beats_crude_mc_on_heavy_tail():
    lam, alpha, beta = 5.0, 2.2, 2.4  # mean sev = 2.0, mean S = 10
    threshold = 250.0  # rare heavy-tail event
    m_ak, v_ak, se_ak = backend.ak_mc_tail(FREQ_POISSON, lam, 0.0, SEV_LOMAX, alpha, beta, threshold, 30000, 7)
    m_cr, v_cr, se_cr = backend.crude_mc_tail(FREQ_POISSON, lam, 0.0, SEV_LOMAX, alpha, beta, threshold, 30000, 7)
    assert m_ak > 0.0
    # Variance reduction > 50x
    assert v_cr > 0.0 or m_cr == 0.0
    if v_cr > 0.0:
        assert v_cr / v_ak > 50.0
    assert abs(m_ak - m_cr) < 4.0 * (se_ak + se_cr) + 1e-4
