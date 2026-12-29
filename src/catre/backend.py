"""Runtime dispatcher loading the native C++17 core with automatic Python fallback."""

from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Tuple

import numpy as np

from . import _ref
from .build_cpp import library_path

_LIB = None
CPP_AVAILABLE = False


def _load_library():
    global _LIB, CPP_AVAILABLE
    lib_file: Path = library_path()
    if not lib_file.exists():
        return None
    try:
        lib = ctypes.CDLL(str(lib_file))
    except OSError:
        return None

    c_double_p = ctypes.POINTER(ctypes.c_double)

    lib.catre_panjer_poisson.argtypes = [
        ctypes.c_double,
        c_double_p,
        ctypes.c_int32,
        c_double_p,
        ctypes.c_int32,
    ]
    lib.catre_panjer_poisson.restype = ctypes.c_int

    lib.catre_panjer_negbin.argtypes = [
        ctypes.c_double,
        ctypes.c_double,
        c_double_p,
        ctypes.c_int32,
        c_double_p,
        ctypes.c_int32,
    ]
    lib.catre_panjer_negbin.restype = ctypes.c_int

    lib.catre_fft_compound.argtypes = [
        ctypes.c_int32,
        ctypes.c_double,
        ctypes.c_double,
        c_double_p,
        ctypes.c_int32,
        c_double_p,
        ctypes.c_int32,
        ctypes.c_double,
    ]
    lib.catre_fft_compound.restype = ctypes.c_int

    lib.catre_volterra_ruin.argtypes = [
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        c_double_p,
        c_double_p,
        c_double_p,
        ctypes.c_int32,
    ]
    lib.catre_volterra_ruin.restype = ctypes.c_int

    lib.catre_volterra_general.argtypes = [
        ctypes.c_double,
        ctypes.c_double,
        c_double_p,
        c_double_p,
        c_double_p,
        ctypes.c_int32,
    ]
    lib.catre_volterra_general.restype = ctypes.c_int

    lib.catre_ak_mc_tail.argtypes = [
        ctypes.c_int32,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int32,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int64,
        ctypes.c_uint64,
        c_double_p,
        c_double_p,
        c_double_p,
    ]
    lib.catre_ak_mc_tail.restype = ctypes.c_int

    lib.catre_crude_mc_tail.argtypes = [
        ctypes.c_int32,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int32,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int64,
        ctypes.c_uint64,
        c_double_p,
        c_double_p,
        c_double_p,
    ]
    lib.catre_crude_mc_tail.restype = ctypes.c_int

    lib.catre_esscher_is_exp.argtypes = [
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int64,
        ctypes.c_uint64,
        c_double_p,
        c_double_p,
        c_double_p,
        c_double_p,
    ]
    lib.catre_esscher_is_exp.restype = ctypes.c_int

    lib.catre_esscher_is_trunc_lomax.argtypes = [
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int64,
        ctypes.c_uint64,
        c_double_p,
        c_double_p,
        c_double_p,
        c_double_p,
    ]
    lib.catre_esscher_is_trunc_lomax.restype = ctypes.c_int

    lib.catre_sim_annual_crn.argtypes = [
        ctypes.c_uint64,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int32,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int32,
        c_double_p,
        c_double_p,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        c_double_p,
        c_double_p,
        c_double_p,
    ]
    lib.catre_sim_annual_crn.restype = ctypes.c_int

    lib.catre_sim_multiyear_solvency.argtypes = [
        ctypes.c_uint64,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int32,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int32,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int32,
        c_double_p,
        c_double_p,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        c_double_p,
        c_double_p,
        c_double_p,
        c_double_p,
        c_double_p,
        c_double_p,
    ]
    lib.catre_sim_multiyear_solvency.restype = ctypes.c_int

    _LIB = lib
    CPP_AVAILABLE = True
    return lib


_load_library()


def active_backend() -> str:
    return "cpp17" if CPP_AVAILABLE else "python"


def _dptr(arr: np.ndarray):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def panjer_poisson(lambda_rate: float, p: np.ndarray, k_len: int, force_ref: bool = False) -> np.ndarray:
    p_arr = np.ascontiguousarray(p, dtype=np.float64)
    if force_ref or not CPP_AVAILABLE:
        return _ref.panjer_poisson(lambda_rate, p_arr, k_len)
    out = np.zeros(k_len, dtype=np.float64)
    rc = _LIB.catre_panjer_poisson(float(lambda_rate), _dptr(p_arr), int(p_arr.size), _dptr(out), int(k_len))
    if rc != 0:
        raise RuntimeError(f"catre_panjer_poisson failed with code {rc}")
    return out


def panjer_negbin(r_shape: float, p_nb: float, p: np.ndarray, k_len: int, force_ref: bool = False) -> np.ndarray:
    p_arr = np.ascontiguousarray(p, dtype=np.float64)
    if force_ref or not CPP_AVAILABLE:
        return _ref.panjer_negbin(r_shape, p_nb, p_arr, k_len)
    out = np.zeros(k_len, dtype=np.float64)
    rc = _LIB.catre_panjer_negbin(
        float(r_shape), float(p_nb), _dptr(p_arr), int(p_arr.size), _dptr(out), int(k_len)
    )
    if rc != 0:
        raise RuntimeError(f"catre_panjer_negbin failed with code {rc}")
    return out


def fft_compound(
    freq_type: int,
    freq1: float,
    freq2: float,
    p: np.ndarray,
    n_fft: int,
    tilt: float = 0.0,
    force_ref: bool = False,
) -> np.ndarray:
    p_arr = np.ascontiguousarray(p, dtype=np.float64)
    if force_ref or not CPP_AVAILABLE:
        return _ref.fft_compound(freq_type, freq1, freq2, p_arr, n_fft, tilt)
    out = np.zeros(n_fft, dtype=np.float64)
    rc = _LIB.catre_fft_compound(
        int(freq_type), float(freq1), float(freq2), _dptr(p_arr), int(p_arr.size), _dptr(out), int(n_fft), float(tilt)
    )
    if rc != 0:
        raise RuntimeError(f"catre_fft_compound failed with code {rc}")
    return out


def volterra_ruin(
    lambda_rate: float,
    c_rate: float,
    du: float,
    f_bar: np.ndarray,
    tail_int: np.ndarray,
    force_ref: bool = False,
) -> np.ndarray:
    fb = np.ascontiguousarray(f_bar, dtype=np.float64)
    ti = np.ascontiguousarray(tail_int, dtype=np.float64)
    if force_ref or not CPP_AVAILABLE:
        return _ref.volterra_ruin(lambda_rate, c_rate, du, fb, ti)
    out = np.zeros(fb.size, dtype=np.float64)
    rc = _LIB.catre_volterra_ruin(float(lambda_rate), float(c_rate), float(du), _dptr(fb), _dptr(ti), _dptr(out), int(fb.size))
    if rc != 0:
        raise RuntimeError(f"catre_volterra_ruin failed with code {rc}")
    return out


def volterra_general(
    kernel_scale: float,
    du: float,
    kernel: np.ndarray,
    rhs: np.ndarray,
    force_ref: bool = False,
) -> np.ndarray:
    k_arr = np.ascontiguousarray(kernel, dtype=np.float64)
    r_arr = np.ascontiguousarray(rhs, dtype=np.float64)
    if force_ref or not CPP_AVAILABLE:
        return _ref.volterra_general(kernel_scale, du, k_arr, r_arr)
    out = np.zeros(k_arr.size, dtype=np.float64)
    rc = _LIB.catre_volterra_general(float(kernel_scale), float(du), _dptr(k_arr), _dptr(r_arr), _dptr(out), int(k_arr.size))
    if rc != 0:
        raise RuntimeError(f"catre_volterra_general failed with code {rc}")
    return out


def ak_mc_tail(
    freq_type: int,
    freq1: float,
    freq2: float,
    sev_type: int,
    sev1: float,
    sev2: float,
    threshold: float,
    n_sims: int,
    seed: int,
    force_ref: bool = False,
) -> Tuple[float, float, float]:
    if force_ref or not CPP_AVAILABLE:
        return _ref.ak_mc_tail(freq_type, freq1, freq2, sev_type, sev1, sev2, threshold, n_sims, seed)
    m, v, se = ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
    rc = _LIB.catre_ak_mc_tail(
        int(freq_type),
        float(freq1),
        float(freq2),
        int(sev_type),
        float(sev1),
        float(sev2),
        float(threshold),
        int(n_sims),
        int(seed),
        ctypes.byref(m),
        ctypes.byref(v),
        ctypes.byref(se),
    )
    if rc != 0:
        raise RuntimeError(f"catre_ak_mc_tail failed with code {rc}")
    return float(m.value), float(v.value), float(se.value)


def crude_mc_tail(
    freq_type: int,
    freq1: float,
    freq2: float,
    sev_type: int,
    sev1: float,
    sev2: float,
    threshold: float,
    n_sims: int,
    seed: int,
    force_ref: bool = False,
) -> Tuple[float, float, float]:
    if force_ref or not CPP_AVAILABLE:
        return _ref.crude_mc_tail(freq_type, freq1, freq2, sev_type, sev1, sev2, threshold, n_sims, seed)
    m, v, se = ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
    rc = _LIB.catre_crude_mc_tail(
        int(freq_type),
        float(freq1),
        float(freq2),
        int(sev_type),
        float(sev1),
        float(sev2),
        float(threshold),
        int(n_sims),
        int(seed),
        ctypes.byref(m),
        ctypes.byref(v),
        ctypes.byref(se),
    )
    if rc != 0:
        raise RuntimeError(f"catre_crude_mc_tail failed with code {rc}")
    return float(m.value), float(v.value), float(se.value)


def esscher_is_exp(
    lambda_rate: float,
    mu_exp: float,
    threshold: float,
    n_sims: int,
    seed: int,
) -> Tuple[float, float, float, float]:
    if not CPP_AVAILABLE:
        return _ref.esscher_is_exp(lambda_rate, mu_exp, threshold, n_sims, seed)
    m, v, se, th = ctypes.c_double(), ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
    rc = _LIB.catre_esscher_is_exp(
        float(lambda_rate),
        float(mu_exp),
        float(threshold),
        int(n_sims),
        int(seed),
        ctypes.byref(m),
        ctypes.byref(v),
        ctypes.byref(se),
        ctypes.byref(th),
    )
    if rc != 0:
        raise RuntimeError(f"catre_esscher_is_exp failed with code {rc}")
    return float(m.value), float(v.value), float(se.value), float(th.value)


def esscher_is_trunc_lomax(
    lambda_rate: float,
    alpha: float,
    beta: float,
    cap: float,
    threshold: float,
    n_sims: int,
    seed: int,
) -> Tuple[float, float, float, float]:
    if not CPP_AVAILABLE:
        return _ref.esscher_is_trunc_lomax(lambda_rate, alpha, beta, cap, threshold, n_sims, seed)
    m, v, se, th = ctypes.c_double(), ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
    rc = _LIB.catre_esscher_is_trunc_lomax(
        float(lambda_rate),
        float(alpha),
        float(beta),
        float(cap),
        float(threshold),
        int(n_sims),
        int(seed),
        ctypes.byref(m),
        ctypes.byref(v),
        ctypes.byref(se),
        ctypes.byref(th),
    )
    if rc != 0:
        raise RuntimeError(f"catre_esscher_is_trunc_lomax failed with code {rc}")
    return float(m.value), float(v.value), float(se.value), float(th.value)


def sim_annual_crn(
    seed: int,
    n_paths: int,
    freq_type: int,
    freq1: float,
    freq2: float,
    sev_type: int,
    sev1: float,
    sev2: float,
    sev3: float = 0.0,
    q_share: float = 0.0,
    layer_d: np.ndarray | None = None,
    layer_l: np.ndarray | None = None,
    sl_d: float = float("inf"),
    sl_l: float = float("inf"),
    re_default_thresh: float = float("inf"),
    re_recovery: float = 1.0,
    force_ref: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    ld = np.ascontiguousarray(layer_d if layer_d is not None else [], dtype=np.float64)
    ll = np.ascontiguousarray(layer_l if layer_l is not None else [], dtype=np.float64)
    if force_ref or not CPP_AVAILABLE:
        return _ref.sim_annual_crn(
            seed, n_paths, freq_type, freq1, freq2, sev_type, sev1, sev2, sev3,
            q_share, ld, ll, sl_d, sl_l, re_default_thresh, re_recovery,
        )
    gross = np.empty(n_paths, dtype=np.float64)
    ceded = np.empty(n_paths, dtype=np.float64)
    retained = np.empty(n_paths, dtype=np.float64)
    ld_ptr = _dptr(ld) if ld.size > 0 else ctypes.POINTER(ctypes.c_double)()
    ll_ptr = _dptr(ll) if ll.size > 0 else ctypes.POINTER(ctypes.c_double)()
    rc = _LIB.catre_sim_annual_crn(
        int(seed),
        int(n_paths),
        int(freq_type),
        float(freq1),
        float(freq2),
        int(sev_type),
        float(sev1),
        float(sev2),
        float(sev3),
        float(q_share),
        int(ld.size),
        ld_ptr,
        ll_ptr,
        float(sl_d),
        float(sl_l),
        float(re_default_thresh),
        float(re_recovery),
        _dptr(gross),
        _dptr(ceded),
        _dptr(retained),
    )
    if rc != 0:
        raise RuntimeError(f"catre_sim_annual_crn failed with code {rc}")
    return gross, ceded, retained


def sim_multiyear_solvency(
    seed: int,
    n_paths: int,
    n_years: int,
    u0: float,
    premium_net: float,
    freq_type: int,
    freq1: float,
    freq2: float,
    sev_type: int,
    sev1: float,
    sev2: float,
    sev3: float = 0.0,
    q_share: float = 0.0,
    layer_d: np.ndarray | None = None,
    layer_l: np.ndarray | None = None,
    sl_d: float = float("inf"),
    sl_l: float = float("inf"),
    re_default_thresh: float = float("inf"),
    re_recovery: float = 1.0,
) -> dict:
    ld = np.ascontiguousarray(layer_d if layer_d is not None else [], dtype=np.float64)
    ll = np.ascontiguousarray(layer_l if layer_l is not None else [], dtype=np.float64)
    if not CPP_AVAILABLE:
        return _ref.sim_multiyear_solvency(
            seed, n_paths, n_years, u0, premium_net, freq_type, freq1, freq2,
            sev_type, sev1, sev2, sev3, q_share, ld, ll, sl_d, sl_l, re_default_thresh, re_recovery,
        )
    rp, rse, tm, tp05, aby, dep = (ctypes.c_double() for _ in range(6))
    ld_ptr = _dptr(ld) if ld.size > 0 else ctypes.POINTER(ctypes.c_double)()
    ll_ptr = _dptr(ll) if ll.size > 0 else ctypes.POINTER(ctypes.c_double)()
    rc = _LIB.catre_sim_multiyear_solvency(
        int(seed),
        int(n_paths),
        int(n_years),
        float(u0),
        float(premium_net),
        int(freq_type),
        float(freq1),
        float(freq2),
        int(sev_type),
        float(sev1),
        float(sev2),
        float(sev3),
        float(q_share),
        int(ld.size),
        ld_ptr,
        ll_ptr,
        float(sl_d),
        float(sl_l),
        float(re_default_thresh),
        float(re_recovery),
        ctypes.byref(rp),
        ctypes.byref(rse),
        ctypes.byref(tm),
        ctypes.byref(tp05),
        ctypes.byref(aby),
        ctypes.byref(dep),
    )
    if rc != 0:
        raise RuntimeError(f"catre_sim_multiyear_solvency failed with code {rc}")
    return {
        "ruin_prob": float(rp.value),
        "ruin_se": float(rse.value),
        "term_mean": float(tm.value),
        "term_p05": float(tp05.value),
        "avg_breach_years": float(aby.value),
        "default_event_prob": float(dep.value),
    }
