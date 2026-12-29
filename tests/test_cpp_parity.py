"""Cross-backend exact parity tests: native C++17 core vs pure-Python/NumPy mirror."""

import numpy as np
import pytest

from catre import backend
from catre.severity import FREQ_NEGBIN, FREQ_POISSON, SEV_EXP, SEV_LOMAX, SeverityModel


@pytest.mark.skipif(not backend.CPP_AVAILABLE, reason="C++17 core not built")
def test_panjer_poisson_parity():
    sev = SeverityModel(SEV_EXP, sev1=1.5)
    p = sev.discretize(0.1, 128)
    g_cpp = backend.panjer_poisson(2.5, p, 256, force_ref=False)
    g_ref = backend.panjer_poisson(2.5, p, 256, force_ref=True)
    assert np.max(np.abs(g_cpp - g_ref)) < 1e-13


@pytest.mark.skipif(not backend.CPP_AVAILABLE, reason="C++17 core not built")
def test_panjer_negbin_parity():
    sev = SeverityModel(SEV_LOMAX, sev1=3.0, sev2=2.0)
    p = sev.discretize(0.1, 128)
    g_cpp = backend.panjer_negbin(3.5, 0.45, p, 256, force_ref=False)
    g_ref = backend.panjer_negbin(3.5, 0.45, p, 256, force_ref=True)
    assert np.max(np.abs(g_cpp - g_ref)) < 1e-13


@pytest.mark.skipif(not backend.CPP_AVAILABLE, reason="C++17 core not built")
def test_fft_compound_parity():
    sev = SeverityModel(SEV_LOMAX, sev1=2.5, sev2=3.0)
    p = sev.discretize(0.1, 256)
    for ft, f1, f2 in [(FREQ_POISSON, 4.0, 0.0), (FREQ_NEGBIN, 3.0, 0.4)]:
        g_cpp = backend.fft_compound(ft, f1, f2, p, 512, tilt=0.01, force_ref=False)
        g_ref = backend.fft_compound(ft, f1, f2, p, 512, tilt=0.01, force_ref=True)
        assert np.max(np.abs(g_cpp - g_ref)) < 1e-11


@pytest.mark.skipif(not backend.CPP_AVAILABLE, reason="C++17 core not built")
def test_volterra_parity():
    sev = SeverityModel(SEV_EXP, sev1=1.2)
    du = 0.05
    u = np.arange(300, dtype=np.float64) * du
    psi_cpp = backend.volterra_ruin(5.0, 7.5, du, sev.sf(u), sev.tail_integral(u), force_ref=False)
    psi_ref = backend.volterra_ruin(5.0, 7.5, du, sev.sf(u), sev.tail_integral(u), force_ref=True)
    assert np.max(np.abs(psi_cpp - psi_ref)) < 1e-13


@pytest.mark.skipif(not backend.CPP_AVAILABLE, reason="C++17 core not built")
def test_ak_and_crn_statistical_parity():
    m_cpp, _, se_cpp = backend.ak_mc_tail(FREQ_POISSON, 4.0, 0.0, SEV_LOMAX, 2.3, 2.6, 120.0, 10000, 123, force_ref=False)
    m_ref, _, se_ref = backend.ak_mc_tail(FREQ_POISSON, 4.0, 0.0, SEV_LOMAX, 2.3, 2.6, 120.0, 10000, 123, force_ref=True)
    assert abs(m_cpp - m_ref) < 4.0 * (se_cpp + se_ref) + 1e-5

    g_cpp, c_cpp, r_cpp = backend.sim_annual_crn(
        77, 15000, FREQ_POISSON, 8.0, 0.0, SEV_LOMAX, 2.5, 3.0, 0.0,
        0.1, np.array([5.0, 20.0]), np.array([15.0, float("inf")]), float("inf"), float("inf"),
        force_ref=False,
    )
    g_ref, c_ref, r_ref = backend.sim_annual_crn(
        77, 15000, FREQ_POISSON, 8.0, 0.0, SEV_LOMAX, 2.5, 3.0, 0.0,
        0.1, np.array([5.0, 20.0]), np.array([15.0, float("inf")]), float("inf"), float("inf"),
        force_ref=True,
    )
    assert np.allclose(g_cpp - c_cpp, r_cpp, atol=1e-12)
    assert abs(np.mean(g_cpp) - np.mean(g_ref)) / np.mean(g_ref) < 0.05
    assert abs(np.mean(c_cpp) - np.mean(c_ref)) / max(np.mean(c_ref), 1e-6) < 0.08
