"""Severity distributions, discretization, exact ruin & Gerber-Shiu analytical ground truth."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple

import numpy as np
from scipy.special import erf

# Integer codes matching C++17 core.h
FREQ_POISSON = 0
FREQ_NEGBIN = 1

SEV_EXP = 0
SEV_LOMAX = 1
SEV_LOGNORMAL = 2
SEV_MIX_EXP = 3


@dataclass(frozen=True)
class SeverityModel:
    sev_type: int
    sev1: float
    sev2: float = 0.0
    sev3: float = 0.0
    name: str = ""

    @property
    def mean(self) -> float:
        if self.sev_type == SEV_EXP:
            return self.sev1
        if self.sev_type == SEV_LOMAX:
            if self.sev1 <= 1.0:
                return float("inf")
            return self.sev2 / (self.sev1 - 1.0)
        if self.sev_type == SEV_LOGNORMAL:
            return math.exp(self.sev1 + 0.5 * self.sev2 * self.sev2)
        if self.sev_type == SEV_MIX_EXP:
            return self.sev1 * self.sev2 + (1.0 - self.sev1) * self.sev3
        raise ValueError(self.sev_type)

    @property
    def variance(self) -> float:
        if self.sev_type == SEV_EXP:
            return self.sev1**2
        if self.sev_type == SEV_LOMAX:
            if self.sev1 <= 2.0:
                return float("inf")
            a, b = self.sev1, self.sev2
            return (b**2 * a) / ((a - 1.0) ** 2 * (a - 2.0))
        if self.sev_type == SEV_LOGNORMAL:
            s2 = self.sev2**2
            return (math.exp(s2) - 1.0) * math.exp(2.0 * self.sev1 + s2)
        if self.sev_type == SEV_MIX_EXP:
            p, m1, m2 = self.sev1, self.sev2, self.sev3
            e2 = 2.0 * (p * m1**2 + (1.0 - p) * m2**2)
            return e2 - self.mean**2
        raise ValueError(self.sev_type)

    def cdf(self, x: np.ndarray | float) -> np.ndarray | float:
        xa = np.asarray(x, dtype=np.float64)
        pos = np.maximum(xa, 0.0)
        if self.sev_type == SEV_EXP:
            out = 1.0 - np.exp(-pos / self.sev1)
        elif self.sev_type == SEV_LOMAX:
            out = 1.0 - (1.0 + pos / self.sev2) ** (-self.sev1)
        elif self.sev_type == SEV_LOGNORMAL:
            with np.errstate(divide="ignore"):
                z = (np.log(np.where(pos > 0.0, pos, 1.0)) - self.sev1) / self.sev2
            out = np.where(pos > 0.0, 0.5 * (1.0 + erf(z / math.sqrt(2.0))), 0.0)
        elif self.sev_type == SEV_MIX_EXP:
            p, m1, m2 = self.sev1, self.sev2, self.sev3
            out = 1.0 - (p * np.exp(-pos / m1) + (1.0 - p) * np.exp(-pos / m2))
        else:
            raise ValueError(self.sev_type)
        out = np.where(xa <= 0.0, 0.0, out)
        return float(out) if np.ndim(x) == 0 else out

    def sf(self, x: np.ndarray | float) -> np.ndarray | float:
        c = self.cdf(x)
        return 1.0 - c

    def pdf(self, x: np.ndarray | float) -> np.ndarray | float:
        xa = np.asarray(x, dtype=np.float64)
        pos = np.maximum(xa, 0.0)
        if self.sev_type == SEV_EXP:
            out = np.exp(-pos / self.sev1) / self.sev1
        elif self.sev_type == SEV_LOMAX:
            out = (self.sev1 / self.sev2) * (1.0 + pos / self.sev2) ** (-(self.sev1 + 1.0))
        elif self.sev_type == SEV_LOGNORMAL:
            safe = np.where(pos > 0.0, pos, 1.0)
            z = (np.log(safe) - self.sev1) / self.sev2
            out = np.where(pos > 0.0, np.exp(-0.5 * z * z) / (safe * self.sev2 * math.sqrt(2.0 * math.pi)), 0.0)
        elif self.sev_type == SEV_MIX_EXP:
            p, m1, m2 = self.sev1, self.sev2, self.sev3
            out = (p / m1) * np.exp(-pos / m1) + ((1.0 - p) / m2) * np.exp(-pos / m2)
        else:
            raise ValueError(self.sev_type)
        out = np.where(xa < 0.0, 0.0, out)
        return float(out) if np.ndim(x) == 0 else out

    def tail_integral(self, x: np.ndarray | float) -> np.ndarray | float:
        """Exact int_x^inf S(y) dy for Volterra ruin equation."""
        xa = np.asarray(x, dtype=np.float64)
        pos = np.maximum(xa, 0.0)
        if self.sev_type == SEV_EXP:
            out = self.sev1 * np.exp(-pos / self.sev1)
        elif self.sev_type == SEV_LOMAX:
            if self.sev1 <= 1.0:
                raise ValueError("Lomax alpha must be > 1 for finite mean.")
            out = (self.sev2 / (self.sev1 - 1.0)) * (1.0 + pos / self.sev2) ** (-(self.sev1 - 1.0))
        elif self.sev_type == SEV_MIX_EXP:
            p, m1, m2 = self.sev1, self.sev2, self.sev3
            out = p * m1 * np.exp(-pos / m1) + (1.0 - p) * m2 * np.exp(-pos / m2)
        elif self.sev_type == SEV_LOGNORMAL:
            mu_l, sig = self.sev1, self.sev2
            safe = np.where(pos > 0.0, pos, 1e-30)
            z = (np.log(safe) - mu_l) / sig
            mean_val = math.exp(mu_l + 0.5 * sig * sig)
            e_x_gt = mean_val * 0.5 * (1.0 - erf((z - sig) / math.sqrt(2.0)))
            s_val = 0.5 * (1.0 - erf(z / math.sqrt(2.0)))
            out = np.where(pos > 0.0, e_x_gt - pos * s_val, mean_val)
        else:
            raise ValueError(self.sev_type)
        return float(out) if np.ndim(x) == 0 else out

    def discretize(self, h: float, m_len: int, method: str = "midpoint") -> np.ndarray:
        """Discretize severity onto {0, h, 2h, ..., (m_len-1)h}."""
        p = np.zeros(m_len, dtype=np.float64)
        k = np.arange(m_len, dtype=np.float64)
        if method == "upper":
            # Stochastic upper bound: mass on [kh, (k+1)h) assigned to (k+1)h
            p[1:] = self.cdf(k[1:] * h) - self.cdf((k[1:] - 1.0) * h)
        elif method == "lower":
            p[:-1] = self.cdf((k[:-1] + 1.0) * h) - self.cdf(k[:-1] * h)
        else:
            # Rounding / midpoint method
            edges_hi = (k + 0.5) * h
            edges_lo = np.maximum(0.0, (k - 0.5) * h)
            p = self.cdf(edges_hi) - self.cdf(edges_lo)
        # Keep remaining tail mass outside grid untruncated or optionally fold?
        # Leaving exact probability preserves mass <= 1 (or normalize for small truncation).
        return np.maximum(p, 0.0)


@dataclass(frozen=True)
class FrequencyModel:
    freq_type: int
    freq1: float
    freq2: float = 0.0
    name: str = ""

    @property
    def mean(self) -> float:
        if self.freq_type == FREQ_POISSON:
            return self.freq1
        return self.freq1 * (1.0 - self.freq2) / self.freq2

    @property
    def variance(self) -> float:
        if self.freq_type == FREQ_POISSON:
            return self.freq1
        return self.mean / self.freq2


def make_negbin_from_mean_overdisp(mean: float, overdisp_ratio: float, name: str = "NegBin") -> FrequencyModel:
    """Construct NegBin(r, p) with Var(N)/E[N] = overdisp_ratio > 1."""
    if overdisp_ratio <= 1.0:
        return FrequencyModel(FREQ_POISSON, mean, 0.0, name="Poisson")
    p_nb = 1.0 / overdisp_ratio
    r_shape = mean * p_nb / (1.0 - p_nb)
    return FrequencyModel(FREQ_NEGBIN, r_shape, p_nb, name=name)


def exact_ruin_exp(u: np.ndarray | float, mu: float, theta: float) -> np.ndarray | float:
    """Closed-form Cramér-Lundberg ruin probability for Poisson-Exponential claims."""
    ua = np.asarray(u, dtype=np.float64)
    r_adj = theta / ((1.0 + theta) * mu)
    out = (1.0 / (1.0 + theta)) * np.exp(-r_adj * ua)
    return float(out) if np.ndim(u) == 0 else out


def exact_ruin_mix_exp(
    u: np.ndarray | float, p: float, mean1: float, mean2: float, theta: float
) -> np.ndarray | float:
    """Closed-form Cramér-Lundberg ruin for mixture of 2 exponentials."""
    b1, b2 = 1.0 / mean1, 1.0 / mean2
    mean = p * mean1 + (1.0 - p) * mean2
    lam_over_c = 1.0 / ((1.0 + theta) * mean)
    # Lundberg equation: lambda/c * (p/(b1-R) + (1-p)/(b2-R)) = 1
    # => (b1 - R)(b2 - R) = lam_over_c * (p*(b2-R) + (1-p)*(b1-R))
    # => R^2 - (b1 + b2 - lam_over_c) R + (b1*b2 - lam_over_c*(p*b2 + (1-p)*b1)) = 0
    coef_b = -(b1 + b2 - lam_over_c)
    coef_c = b1 * b2 - lam_over_c * (p * b2 + (1.0 - p) * b1)
    disc = math.sqrt(max(0.0, coef_b**2 - 4.0 * coef_c))
    r1 = (-coef_b - disc) / 2.0
    r2 = (-coef_b + disc) / 2.0
    psi0 = 1.0 / (1.0 + theta)
    dpsi0 = -lam_over_c * (theta / (1.0 + theta))
    # C1 + C2 = psi0, -R1*C1 - R2*C2 = dpsi0
    c1 = (dpsi0 + r2 * psi0) / (r2 - r1)
    c2 = psi0 - c1
    ua = np.asarray(u, dtype=np.float64)
    out = c1 * np.exp(-r1 * ua) + c2 * np.exp(-r2 * ua)
    return float(out) if np.ndim(u) == 0 else out


def asymptotic_ruin_lomax(u: np.ndarray | float, alpha: float, beta: float, theta: float) -> np.ndarray | float:
    """Embrechts-Veraverbeke (1982) exact asymptotic for compound Poisson-Lomax."""
    ua = np.asarray(u, dtype=np.float64)
    out = (1.0 / theta) * (1.0 + ua / beta) ** (-(alpha - 1.0))
    return float(out) if np.ndim(u) == 0 else out


def exact_gerber_shiu_exp_laplace(u: np.ndarray | float, lam: float, mu: float, theta: float, delta: float) -> np.ndarray | float:
    """Exact Laplace transform of ruin time E[exp(-delta * tau) * 1(tau < inf)] for Exp(mu)."""
    c = (1.0 + theta) * lam * mu
    b = 1.0 / mu
    # Generalized Lundberg equation: c*s^2 - (c*b - lam - delta)*s - delta*b = 0
    # Positive root rho > 0, negative root -R_delta < 0
    lin = c * b - lam - delta
    disc = math.sqrt(lin * lin + 4.0 * c * delta * b)
    rho = (lin + disc) / (2.0 * c)
    r_neg = (-lin + disc) / (2.0 * c)  # > 0
    # Exact formula: phi_delta(u) = (1 - r_neg / b) * exp(-r_neg * u)
    # Check delta=0: rho = b - lam/c = b*theta/(1+theta); wait: r_neg=0 gives 1?
    # Re-derive: for f(x)=b e^{-bx}, phi(u) = A e^{-R u}, inserting into:
    # c*phi'(u) - (lam+delta)*phi(u) + lam*int_0^u b e^{-b(u-y)} phi(y) dy + lam*e^{-bu} = 0
    # => e^{-bu} coeff: -lam*b*A/(b-R) + lam = 0 => A = (b - R)/b = 1 - R/b!
    # Wait: plug in s = -R into (lam+delta) - c*s = lam * b / (b - s):
    # At s = -R: (lam+delta) + c*R = lam * b / (b + R)
    # => c*R^2 + (c*b - lam - delta)*R - b*delta = 0! (Notice sign of c*b - lam - delta is POSITIVE!)
    # Check delta=0: R = 0? No! For delta=0: c*R + (cb - lam) = 0 => R = (lam - cb)/c < 0?
    # Wait: Laplace transform of Exp(b) is b/(b+s). Lundberg eq is lam + delta - c*s = lam * b / (b + s)!
    # At s = -R (R>0): lam + delta + c*R = lam*b/(b - R) => (lam+delta+cR)(b-R) = lam*b
    # => -c*R^2 + (cb - lam - delta)*R + delta*b = 0 => c*R^2 - (cb - lam - delta)*R - delta*b = 0
    # Roots: R1 > 0 (since product < 0), R2 < 0!
    # Wait at delta=0: R(cR - (cb-lam)) = 0 => positive root is R = b - lam/c = b*theta/(1+theta)!
    # YES! That's rho above! So r_delta = rho!
    ua = np.asarray(u, dtype=np.float64)
    out = (1.0 - rho / b) * np.exp(-rho * ua)
    return float(out) if np.ndim(u) == 0 else out


def gerber_shiu_exp_volterra_inputs(
    u_grid: np.ndarray, lam: float, mu: float, theta: float, delta: float
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Construct exact Dickson-Hipp renewal kernel & RHS for Exp(mu) Gerber-Shiu Laplace transform."""
    c = (1.0 + theta) * lam * mu
    b = 1.0 / mu
    # Wait: positive root rho of c*s^2 + (lam+delta - c*b)*s - delta*b = 0 for Dickson-Hipp T_rho!
    # Let's use s = rho_dh >= 0 solving lam + delta - c*s = lam * b/(b+s):
    # (lam+delta - c*s)(b+s) = lam*b => -c*s^2 + (lam+delta-cb)*s + delta*b = 0
    # => c*s^2 - (lam+delta-cb)*s - delta*b = 0
    a_lin = lam + delta - c * b
    disc = math.sqrt(a_lin * a_lin + 4.0 * c * delta * b)
    rho_dh = (a_lin + disc) / (2.0 * c)  # >= 0, and = 0 when delta = 0!
    # Dickson-Hipp T_{rho} f(x) = int_x^inf e^{-rho*(y-x)} b e^{-by} dy = (b/(b+rho)) e^{-bx}
    kernel_scale = lam / c
    kernel = (b / (b + rho_dh)) * np.exp(-b * u_grid)
    # T_rho (S_bar)(x) = int_x^inf e^{-rho(y-x)} e^{-by} dy = (1/(b+rho)) e^{-bx}
    rhs = (lam / c) * (1.0 / (b + rho_dh)) * np.exp(-b * u_grid)
    return kernel_scale, kernel, rhs


def var_cvar(samples: np.ndarray, alpha: float = 0.995) -> Tuple[float, float]:
    """Empirical VaR and CVaR/TVaR at level alpha."""
    arr = np.asarray(samples, dtype=np.float64)
    v = float(np.quantile(arr, alpha))
    tail = arr[arr >= v]
    cvar = float(np.mean(tail)) if tail.size > 0 else v
    return v, cvar
