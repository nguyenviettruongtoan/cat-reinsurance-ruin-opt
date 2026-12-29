"""Pure-Python/NumPy reference mirror for exact parity testing & speedup benchmarks."""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np
from scipy.special import erfc


def panjer_poisson(lambda_rate: float, p: np.ndarray, k_len: int) -> np.ndarray:
    m_len = p.size
    g = np.zeros(k_len, dtype=np.float64)
    g[0] = math.exp(-lambda_rate * (1.0 - p[0]))
    for k in range(1, k_len):
        jmax = min(k, m_len - 1)
        acc = 0.0
        for j in range(1, jmax + 1):
            acc += j * p[j] * g[k - j]
        g[k] = (lambda_rate / k) * acc
    return g


def panjer_negbin(r_shape: float, p_nb: float, p: np.ndarray, k_len: int) -> np.ndarray:
    m_len = p.size
    q = 1.0 - p_nb
    a = q
    b = (r_shape - 1.0) * q
    denom = 1.0 - a * p[0]
    g = np.zeros(k_len, dtype=np.float64)
    g[0] = (p_nb / denom) ** r_shape
    for k in range(1, k_len):
        jmax = min(k, m_len - 1)
        acc = 0.0
        for j in range(1, jmax + 1):
            acc += (a + b * j / k) * p[j] * g[k - j]
        g[k] = acc / denom
    return g


def fft_compound(
    freq_type: int, freq1: float, freq2: float, p: np.ndarray, n_fft: int, tilt: float = 0.0
) -> np.ndarray:
    buf = np.zeros(n_fft, dtype=np.complex128)
    idx = np.arange(p.size, dtype=np.float64)
    buf[: p.size] = p * np.exp(-tilt * idx)
    spec = np.fft.fft(buf)
    if freq_type == 0:
        spec = np.exp(freq1 * (spec - 1.0))
    else:
        q = 1.0 - freq2
        spec = (freq2 / (1.0 - q * spec)) ** freq1
    res = np.fft.ifft(spec).real * np.exp(tilt * np.arange(n_fft, dtype=np.float64))
    return np.where(np.isfinite(res) & (res > 0.0), res, 0.0)


def volterra_ruin(
    lambda_rate: float, c_rate: float, du: float, f_bar: np.ndarray, tail_int: np.ndarray
) -> np.ndarray:
    n_u = f_bar.size
    scale = lambda_rate / c_rate
    diag = 1.0 - 0.5 * scale * du * f_bar[0]
    psi = np.zeros(n_u, dtype=np.float64)
    psi[0] = min(1.0, max(0.0, scale * tail_int[0]))
    for i in range(1, n_u):
        conv = 0.5 * f_bar[i] * psi[0] + float(np.dot(f_bar[i - 1 : 0 : -1], psi[1:i]))
        psi[i] = scale * (tail_int[i] + du * conv) / diag
    return psi


def volterra_general(kernel_scale: float, du: float, kernel: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    n_u = kernel.size
    diag = 1.0 - 0.5 * kernel_scale * du * kernel[0]
    phi = np.zeros(n_u, dtype=np.float64)
    phi[0] = rhs[0]
    for i in range(1, n_u):
        conv = 0.5 * kernel[i] * phi[0] + float(np.dot(kernel[i - 1 : 0 : -1], phi[1:i]))
        phi[i] = (rhs[i] + kernel_scale * du * conv) / diag
    return phi


def _sample_freq(rng: np.random.Generator, freq_type: int, freq1: float, freq2: float, size: int) -> np.ndarray:
    if freq_type == 0:
        return rng.poisson(freq1, size=size)
    lam = rng.gamma(shape=freq1, scale=(1.0 - freq2) / freq2, size=size)
    return rng.poisson(lam)


def _sample_sev(rng: np.random.Generator, sev_type: int, sev1: float, sev2: float, sev3: float, size: int) -> np.ndarray:
    u = rng.random(size=size)
    u = np.clip(u, 1e-15, 1.0 - 1e-15)
    if sev_type == 0:
        return -sev1 * np.log(u)
    if sev_type == 1:
        return sev2 * (u ** (-1.0 / sev1) - 1.0)
    if sev_type == 2:
        return np.exp(sev1 + sev2 * rng.standard_normal(size=size))
    u_choice = rng.random(size=size)
    return np.where(u_choice < sev1, -sev2 * np.log(u), -sev3 * np.log(u))


def _sf_sev(sev_type: int, sev1: float, sev2: float, x: float) -> float:
    if x <= 0.0:
        return 1.0
    if sev_type == 0:
        return math.exp(-x / sev1)
    if sev_type == 1:
        return (1.0 + x / sev2) ** (-sev1)
    z = (math.log(x) - sev1) / sev2
    return 0.5 * float(erfc(z / math.sqrt(2.0)))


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
) -> Tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    ns = _sample_freq(rng, freq_type, freq1, freq2, n_sims)
    est = np.zeros(n_sims, dtype=np.float64)
    for i, n in enumerate(ns):
        if n == 1:
            est[i] = _sf_sev(sev_type, sev1, sev2, threshold)
        elif n > 1:
            xs = _sample_sev(rng, sev_type, sev1, sev2, 0.0, int(n - 1))
            arg = max(float(np.max(xs)), threshold - float(np.sum(xs)))
            est[i] = float(n) * _sf_sev(sev_type, sev1, sev2, arg)
    mean = float(np.mean(est))
    var = float(np.var(est, ddof=1))
    return mean, var, math.sqrt(var / n_sims)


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
) -> Tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    ns = _sample_freq(rng, freq_type, freq1, freq2, n_sims)
    hits = 0
    for n in ns:
        if n > 0:
            xs = _sample_sev(rng, sev_type, sev1, sev2, 0.0, int(n))
            if float(np.sum(xs)) > threshold:
                hits += 1
    mean = hits / n_sims
    var = mean * (1.0 - mean) * (n_sims / (n_sims - 1))
    return mean, var, math.sqrt(var / n_sims)


def esscher_is_exp(
    lambda_rate: float, mu_exp: float, threshold: float, n_sims: int, seed: int
) -> Tuple[float, float, float, float]:
    mean_s = lambda_rate * mu_exp
    theta = (1.0 - math.sqrt(mean_s / threshold)) / mu_exp if threshold > mean_s else 0.0
    lam_t = lambda_rate / (1.0 - mu_exp * theta)
    mu_t = mu_exp / (1.0 - mu_exp * theta)
    kappa = lam_t - lambda_rate
    rng = np.random.default_rng(seed)
    ns = rng.poisson(lam_t, size=n_sims)
    est = np.zeros(n_sims, dtype=np.float64)
    for i, n in enumerate(ns):
        if n > 0:
            tot = float(np.sum(rng.exponential(mu_t, size=int(n))))
            if tot > threshold:
                est[i] = math.exp(-theta * tot + kappa)
    mean = float(np.mean(est))
    var = float(np.var(est, ddof=1))
    return mean, var, math.sqrt(var / n_sims), theta


def esscher_is_trunc_lomax(
    lambda_rate: float, alpha: float, beta: float, cap: float, threshold: float, n_sims: int, seed: int
) -> Tuple[float, float, float, float]:
    # Fallback simplified reference matching C++ semantics
    k_quad = 256
    p_tail = (1.0 + cap / beta) ** (-alpha)
    d_cdf = (1.0 - p_tail) / k_quad
    u = (np.arange(k_quad) + 0.5) * d_cdf
    xq = np.append(beta * ((1.0 - u) ** (-1.0 / alpha) - 1.0), cap)
    wq = np.append(np.full(k_quad, d_cdf), p_tail)

    def kp(t: float) -> float:
        return float(lambda_rate * np.sum(wq * xq * np.exp(np.minimum(500.0, t * xq))))

    theta = 0.0
    if threshold > kp(0.0):
        lo, hi = 0.0, 1.0 / cap
        while hi < 50.0 / cap and kp(hi) < threshold:
            hi *= 1.5
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if kp(mid) < threshold:
                lo = mid
            else:
                hi = mid
        theta = 0.5 * (lo + hi)
    tw = wq * np.exp(np.minimum(500.0, theta * xq))
    mgf = float(np.sum(tw))
    probs = tw / mgf
    lam_t = lambda_rate * mgf
    kappa = lam_t - lambda_rate
    rng = np.random.default_rng(seed)
    ns = rng.poisson(lam_t, size=n_sims)
    est = np.zeros(n_sims, dtype=np.float64)
    for i, n in enumerate(ns):
        if n <= 0:
            continue
        idxs = rng.choice(k_quad + 1, size=int(n), p=probs)
        tot = 0.0
        tot_cap = 0.0
        for idx in idxs:
            if idx == k_quad:
                x = (cap + beta) * (max(1e-15, rng.random()) ** (-1.0 / alpha)) - beta
                tot_cap += cap
            else:
                ub = (idx + rng.random()) * d_cdf
                x = beta * ((1.0 - ub) ** (-1.0 / alpha) - 1.0)
                tot_cap += float(xq[idx])
            tot += x
        if tot > threshold:
            est[i] = math.exp(-theta * tot_cap + kappa)
    mean = float(np.mean(est))
    var = float(np.var(est, ddof=1))
    return mean, var, math.sqrt(var / n_sims), theta


def sim_annual_crn(
    seed: int,
    n_paths: int,
    freq_type: int,
    freq1: float,
    freq2: float,
    sev_type: int,
    sev1: float,
    sev2: float,
    sev3: float,
    q_share: float,
    layer_d: np.ndarray,
    layer_l: np.ndarray,
    sl_d: float,
    sl_l: float,
    re_default_thresh: float,
    re_recovery: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    ns = _sample_freq(rng, freq_type, freq1, freq2, n_paths)
    gross = np.zeros(n_paths, dtype=np.float64)
    ceded = np.zeros(n_paths, dtype=np.float64)
    for i, n in enumerate(ns):
        if n <= 0:
            continue
        xs = _sample_sev(rng, sev_type, sev1, sev2, sev3, int(n))
        g = float(np.sum(xs))
        c_qs = q_share * xs
        rem = xs - c_qs
        c_xol = np.zeros_like(rem)
        for d, lim in zip(layer_d, layer_l):
            ex = np.maximum(rem - d, 0.0)
            c_xol += np.minimum(ex, lim) if (lim > 0.0 and math.isfinite(lim)) else ex
        c = float(np.sum(c_qs + c_xol))
        after = g - c
        if sl_d >= 0.0 and math.isfinite(sl_d) and after > sl_d:
            ex = after - sl_d
            c += min(ex, sl_l) if (sl_l > 0.0 and math.isfinite(sl_l)) else ex
        if re_default_thresh > 0.0 and math.isfinite(re_default_thresh) and c > re_default_thresh:
            c *= re_recovery
        gross[i] = g
        ceded[i] = c
    return gross, ceded, gross - ceded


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
    sev3: float,
    q_share: float,
    layer_d: np.ndarray,
    layer_l: np.ndarray,
    sl_d: float,
    sl_l: float,
    re_default_thresh: float,
    re_recovery: float,
) -> dict:
    rng = np.random.default_rng(seed)
    term = np.empty(n_paths, dtype=np.float64)
    ruins = 0
    defaults = 0
    breach_years = 0
    for i in range(n_paths):
        s = u0
        ruined = False
        saw_def = False
        for _ in range(n_years):
            n = int(_sample_freq(rng, freq_type, freq1, freq2, 1)[0])
            if n > 0:
                xs = _sample_sev(rng, sev_type, sev1, sev2, sev3, n)
                g = float(np.sum(xs))
                c_qs = q_share * xs
                rem = xs - c_qs
                c_xol = np.zeros_like(rem)
                for d, lim in zip(layer_d, layer_l):
                    ex = np.maximum(rem - d, 0.0)
                    c_xol += np.minimum(ex, lim) if (lim > 0.0 and math.isfinite(lim)) else ex
                c = float(np.sum(c_qs + c_xol))
                after = g - c
                if sl_d >= 0.0 and math.isfinite(sl_d) and after > sl_d:
                    ex = after - sl_d
                    c += min(ex, sl_l) if (sl_l > 0.0 and math.isfinite(sl_l)) else ex
                if re_default_thresh > 0.0 and math.isfinite(re_default_thresh) and c > re_default_thresh:
                    c *= re_recovery
                    saw_def = True
                ret = g - c
            else:
                ret = 0.0
            s += premium_net - ret
            if s < 0.0:
                ruined = True
                breach_years += 1
        if ruined:
            ruins += 1
        if saw_def:
            defaults += 1
        term[i] = s
    rp = ruins / n_paths
    return {
        "ruin_prob": rp,
        "ruin_se": math.sqrt(rp * (1.0 - rp) / n_paths),
        "term_mean": float(np.mean(term)),
        "term_p05": float(np.quantile(term, 0.05)),
        "avg_breach_years": breach_years / n_paths,
        "default_event_prob": defaults / n_paths,
    }
