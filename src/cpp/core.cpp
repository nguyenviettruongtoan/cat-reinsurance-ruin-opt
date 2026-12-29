#include "core.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

namespace {

constexpr double kPi = 3.1415926535897932384626433832795;

// Iterative in-place Cooley-Tukey Radix-2 FFT.
// n must be a power of 2.
void fft_radix2(std::vector<std::complex<double>>& a, bool invert) {
    const std::size_t n = a.size();
    for (std::size_t i = 1, j = 0; i < n; ++i) {
        std::size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) {
            j ^= bit;
        }
        j ^= bit;
        if (i < j) {
            std::swap(a[i], a[j]);
        }
    }

    for (std::size_t len = 2; len <= n; len <<= 1) {
        const double ang = (invert ? 2.0 : -2.0) * kPi / static_cast<double>(len);
        const std::complex<double> wlen(std::cos(ang), std::sin(ang));
        const std::size_t half = len >> 1;
        for (std::size_t i = 0; i < n; i += len) {
            std::complex<double> w(1.0, 0.0);
            for (std::size_t j = 0; j < half; ++j) {
                const std::complex<double> u = a[i + j];
                const std::complex<double> v = a[i + j + half] * w;
                a[i + j] = u + v;
                a[i + j + half] = u - v;
                w *= wlen;
            }
        }
    }

    if (invert) {
        const double inv_n = 1.0 / static_cast<double>(n);
        for (auto& x : a) {
            x *= inv_n;
        }
    }
}

inline bool is_power_of_two(int32_t n) {
    return n > 0 && (n & (n - 1)) == 0;
}

inline double sample_uniform(std::mt19937_64& rng) {
    // Open-ish (0, 1) uniform avoiding exact 0 or 1 for log / quantile calls.
    constexpr double kInv53 = 1.0 / 9007199254740992.0; // 2^-53
    const uint64_t r = rng() >> 11;
    return (static_cast<double>(r) + 0.5) * kInv53;
}

inline double sample_normal(std::mt19937_64& rng, bool& has_spare, double& spare) {
    if (has_spare) {
        has_spare = false;
        return spare;
    }
    const double u1 = sample_uniform(rng);
    const double u2 = sample_uniform(rng);
    const double mag = std::sqrt(-2.0 * std::log(u1));
    const double z0 = mag * std::cos(2.0 * kPi * u2);
    spare = mag * std::sin(2.0 * kPi * u2);
    has_spare = true;
    return z0;
}

inline int64_t sample_freq(
    int32_t freq_type,
    double freq1,
    double freq2,
    std::mt19937_64& rng
) {
    if (freq_type == 0) {
        if (freq1 <= 0.0) return 0;
        std::poisson_distribution<int64_t> dist(freq1);
        return dist(rng);
    }
    // NegBin(r, p_nb): Gamma(r, (1-p_nb)/p_nb) mixture of Poisson.
    if (freq1 <= 0.0 || freq2 <= 0.0 || freq2 >= 1.0) return 0;
    const double scale = (1.0 - freq2) / freq2;
    std::gamma_distribution<double> gdist(freq1, scale);
    const double lam = gdist(rng);
    if (lam <= 0.0) return 0;
    std::poisson_distribution<int64_t> pdist(lam);
    return pdist(rng);
}

inline double sample_severity(
    int32_t sev_type,
    double sev1,
    double sev2,
    double sev3,
    std::mt19937_64& rng,
    bool& has_spare,
    double& spare
) {
    const double u = sample_uniform(rng);
    if (sev_type == 0) {
        // Exponential(mean = sev1)
        return -sev1 * std::log(u);
    } else if (sev_type == 1) {
        // Lomax / Pareto Type II: alpha = sev1, beta = sev2
        return sev2 * (std::pow(u, -1.0 / sev1) - 1.0);
    } else if (sev_type == 2) {
        // Lognormal: mu = sev1, sigma = sev2
        const double z = sample_normal(rng, has_spare, spare);
        return std::exp(sev1 + sev2 * z);
    } else if (sev_type == 3) {
        // Mixture of 2 Exponentials: p = sev1, mean1 = sev2, mean2 = sev3
        const double u_choice = sample_uniform(rng);
        if (u_choice < sev1) {
            return -sev2 * std::log(u);
        }
        return -sev3 * std::log(u);
    }
    return 0.0;
}

inline double sf_severity(
    int32_t sev_type,
    double sev1,
    double sev2,
    double x
) {
    if (x <= 0.0) return 1.0;
    if (sev_type == 0) {
        return std::exp(-x / sev1);
    } else if (sev_type == 1) {
        return std::pow(1.0 + x / sev2, -sev1);
    } else if (sev_type == 2) {
        const double z = (std::log(x) - sev1) / sev2;
        return 0.5 * std::erfc(z * 0.7071067811865475244);
    }
    return 0.0;
}

inline double apply_per_claim_treaty(
    double x,
    double q_share,
    int32_t n_layers,
    const double* layer_d,
    const double* layer_l
) {
    // Quota share applies first on gross claim, then XoL layers cover retained share
    // (or equivalently x_after_qs = (1 - q) * x).
    const double ceded_qs = q_share * x;
    const double rem = x - ceded_qs;
    double ceded_xol = 0.0;
    for (int32_t l = 0; l < n_layers; ++l) {
        const double d = layer_d[l];
        const double lim = layer_l[l];
        if (rem > d) {
            const double excess = rem - d;
            ceded_xol += (lim > 0.0 && std::isfinite(lim)) ? std::min(excess, lim) : excess;
        }
    }
    return ceded_qs + ceded_xol;
}

} // namespace

CATRE_API int catre_panjer_poisson(
    double lambda_rate,
    const double* p,
    int32_t m_len,
    double* out_g,
    int32_t k_len
) {
    if (!p || !out_g || m_len <= 0 || k_len <= 0 || lambda_rate < 0.0) return -1;
    const double p0 = p[0];
    out_g[0] = std::exp(-lambda_rate * (1.0 - p0));
    for (int32_t k = 1; k < k_len; ++k) {
        const int32_t jmax = std::min(k, m_len - 1);
        double acc = 0.0;
        for (int32_t j = 1; j <= jmax; ++j) {
            acc += static_cast<double>(j) * p[j] * out_g[k - j];
        }
        out_g[k] = (lambda_rate / static_cast<double>(k)) * acc;
    }
    return 0;
}

CATRE_API int catre_panjer_negbin(
    double r_shape,
    double p_nb,
    const double* p,
    int32_t m_len,
    double* out_g,
    int32_t k_len
) {
    if (!p || !out_g || m_len <= 0 || k_len <= 0 || r_shape <= 0.0 || p_nb <= 0.0 || p_nb >= 1.0) {
        return -1;
    }
    const double q = 1.0 - p_nb;
    const double a = q;
    const double b = (r_shape - 1.0) * q;
    const double p0 = p[0];
    const double denom = 1.0 - a * p0;
    if (denom <= 0.0) return -2;

    out_g[0] = std::pow(p_nb / denom, r_shape);
    const double inv_denom = 1.0 / denom;
    for (int32_t k = 1; k < k_len; ++k) {
        const int32_t jmax = std::min(k, m_len - 1);
        const double inv_k = 1.0 / static_cast<double>(k);
        double acc = 0.0;
        for (int32_t j = 1; j <= jmax; ++j) {
            acc += (a + b * static_cast<double>(j) * inv_k) * p[j] * out_g[k - j];
        }
        out_g[k] = inv_denom * acc;
    }
    return 0;
}

CATRE_API int catre_fft_compound(
    int32_t freq_type,
    double freq1,
    double freq2,
    const double* p,
    int32_t m_len,
    double* out_g,
    int32_t n_fft,
    double tilt
) {
    if (!p || !out_g || m_len <= 0 || !is_power_of_two(n_fft) || n_fft < m_len) return -1;
    if (tilt < 0.0) return -2;

    std::vector<std::complex<double>> buf(static_cast<std::size_t>(n_fft), {0.0, 0.0});
    for (int32_t k = 0; k < m_len; ++k) {
        buf[static_cast<std::size_t>(k)] = {p[k] * std::exp(-tilt * static_cast<double>(k)), 0.0};
    }

    fft_radix2(buf, false);

    if (freq_type == 0) {
        const double lam = freq1;
        for (auto& z : buf) {
            z = std::exp(lam * (z - 1.0));
        }
    } else if (freq_type == 1) {
        const double r = freq1;
        const double p_nb = freq2;
        if (r <= 0.0 || p_nb <= 0.0 || p_nb >= 1.0) return -3;
        const double q = 1.0 - p_nb;
        for (auto& z : buf) {
            const std::complex<double> denom = 1.0 - q * z;
            z = std::pow(p_nb / denom, r);
        }
    } else {
        return -4;
    }

    fft_radix2(buf, true);

    for (int32_t k = 0; k < n_fft; ++k) {
        const double val = buf[static_cast<std::size_t>(k)].real() * std::exp(tilt * static_cast<double>(k));
        out_g[k] = (val > 0.0 && std::isfinite(val)) ? val : 0.0;
    }
    return 0;
}

CATRE_API int catre_volterra_ruin(
    double lambda_rate,
    double c_rate,
    double du,
    const double* f_bar,
    const double* tail_int,
    double* out_psi,
    int32_t n_u
) {
    if (!f_bar || !tail_int || !out_psi || n_u <= 0 || du <= 0.0 || c_rate <= 0.0 || lambda_rate < 0.0) {
        return -1;
    }
    const double scale = lambda_rate / c_rate;
    const double diag = 1.0 - 0.5 * scale * du * f_bar[0];
    if (diag <= 1e-12) return -2;
    const double inv_diag = 1.0 / diag;

    out_psi[0] = std::min(1.0, std::max(0.0, scale * tail_int[0]));
    for (int32_t i = 1; i < n_u; ++i) {
        double conv = 0.5 * f_bar[i] * out_psi[0];
        for (int32_t j = 1; j < i; ++j) {
            conv += f_bar[i - j] * out_psi[j];
        }
        const double rhs = scale * (tail_int[i] + du * conv);
        out_psi[i] = rhs * inv_diag;
    }
    return 0;
}

CATRE_API int catre_volterra_general(
    double kernel_scale,
    double du,
    const double* kernel,
    const double* rhs,
    double* out_phi,
    int32_t n_u
) {
    if (!kernel || !rhs || !out_phi || n_u <= 0 || du <= 0.0) return -1;
    const double diag = 1.0 - 0.5 * kernel_scale * du * kernel[0];
    if (std::fabs(diag) <= 1e-12) return -2;
    const double inv_diag = 1.0 / diag;

    out_phi[0] = rhs[0];
    for (int32_t i = 1; i < n_u; ++i) {
        double conv = 0.5 * kernel[i] * out_phi[0];
        for (int32_t j = 1; j < i; ++j) {
            conv += kernel[i - j] * out_phi[j];
        }
        out_phi[i] = (rhs[i] + kernel_scale * du * conv) * inv_diag;
    }
    return 0;
}

CATRE_API int catre_ak_mc_tail(
    int32_t freq_type,
    double freq1,
    double freq2,
    int32_t sev_type,
    double sev1,
    double sev2,
    double threshold,
    int64_t n_sims,
    uint64_t seed,
    double* out_mean,
    double* out_var,
    double* out_se
) {
    if (n_sims <= 1 || !out_mean || !out_var || !out_se) return -1;
    std::mt19937_64 rng(seed);
    bool has_spare = false;
    double spare = 0.0;

    // Welford online mean/variance for numerical stability across rare events.
    double mean = 0.0;
    double m2 = 0.0;
    for (int64_t s = 0; s < n_sims; ++s) {
        const int64_t n = sample_freq(freq_type, freq1, freq2, rng);
        double est = 0.0;
        if (n == 1) {
            est = sf_severity(sev_type, sev1, sev2, threshold);
        } else if (n > 1) {
            double sum_prev = 0.0;
            double max_prev = 0.0;
            for (int64_t j = 0; j < n - 1; ++j) {
                const double x = sample_severity(sev_type, sev1, sev2, 0.0, rng, has_spare, spare);
                sum_prev += x;
                if (x > max_prev) max_prev = x;
            }
            const double arg = std::max(max_prev, threshold - sum_prev);
            est = static_cast<double>(n) * sf_severity(sev_type, sev1, sev2, arg);
        }
        const double delta = est - mean;
        mean += delta / static_cast<double>(s + 1);
        const double delta2 = est - mean;
        m2 += delta * delta2;
    }
    const double var = m2 / static_cast<double>(n_sims - 1);
    *out_mean = mean;
    *out_var = var;
    *out_se = std::sqrt(var / static_cast<double>(n_sims));
    return 0;
}

CATRE_API int catre_crude_mc_tail(
    int32_t freq_type,
    double freq1,
    double freq2,
    int32_t sev_type,
    double sev1,
    double sev2,
    double threshold,
    int64_t n_sims,
    uint64_t seed,
    double* out_mean,
    double* out_var,
    double* out_se
) {
    if (n_sims <= 1 || !out_mean || !out_var || !out_se) return -1;
    std::mt19937_64 rng(seed);
    bool has_spare = false;
    double spare = 0.0;

    int64_t hits = 0;
    for (int64_t s = 0; s < n_sims; ++s) {
        const int64_t n = sample_freq(freq_type, freq1, freq2, rng);
        double total = 0.0;
        for (int64_t j = 0; j < n; ++j) {
            total += sample_severity(sev_type, sev1, sev2, 0.0, rng, has_spare, spare);
        }
        if (total > threshold) ++hits;
    }
    const double mean = static_cast<double>(hits) / static_cast<double>(n_sims);
    const double var = mean * (1.0 - mean) * (static_cast<double>(n_sims) / static_cast<double>(n_sims - 1));
    *out_mean = mean;
    *out_var = var;
    *out_se = std::sqrt(var / static_cast<double>(n_sims));
    return 0;
}

CATRE_API int catre_esscher_is_exp(
    double lambda_rate,
    double mu_exp,
    double threshold,
    int64_t n_sims,
    uint64_t seed,
    double* out_mean,
    double* out_var,
    double* out_se,
    double* out_tilt
) {
    if (n_sims <= 1 || lambda_rate <= 0.0 || mu_exp <= 0.0 || threshold <= 0.0) return -1;
    // Cumulant generating function: kappa(t) = lambda * (1 / (1 - mu * t) - 1)
    // Saddlepoint equation: kappa'(t) = lambda * mu / (1 - mu * t)^2 = threshold
    const double mean_s = lambda_rate * mu_exp;
    double theta = 0.0;
    if (threshold > mean_s) {
        const double ratio = std::sqrt(mean_s / threshold);
        theta = (1.0 - ratio) / mu_exp;
    }
    const double lam_tilt = lambda_rate / (1.0 - mu_exp * theta);
    const double mu_tilt = mu_exp / (1.0 - mu_exp * theta);
    const double kappa = lam_tilt - lambda_rate;

    std::mt19937_64 rng(seed);
    std::poisson_distribution<int64_t> pdist(lam_tilt);

    double mean = 0.0;
    double m2 = 0.0;
    for (int64_t s = 0; s < n_sims; ++s) {
        const int64_t n = pdist(rng);
        double total = 0.0;
        for (int64_t j = 0; j < n; ++j) {
            total += -mu_tilt * std::log(sample_uniform(rng));
        }
        double est = 0.0;
        if (total > threshold) {
            est = std::exp(-theta * total + kappa);
        }
        const double delta = est - mean;
        mean += delta / static_cast<double>(s + 1);
        m2 += delta * (est - mean);
    }
    const double var = m2 / static_cast<double>(n_sims - 1);
    *out_mean = mean;
    *out_var = var;
    *out_se = std::sqrt(var / static_cast<double>(n_sims));
    *out_tilt = theta;
    return 0;
}

CATRE_API int catre_esscher_is_trunc_lomax(
    double lambda_rate,
    double alpha,
    double beta,
    double cap,
    double threshold,
    int64_t n_sims,
    uint64_t seed,
    double* out_mean,
    double* out_var,
    double* out_se,
    double* out_tilt
) {
    // Demonstrates the classic heavy-tail failure: tilting a capped-MGF surrogate
    // creates catastrophic likelihood-ratio spikes when true claims exceed the cap.
    if (n_sims <= 1 || lambda_rate <= 0.0 || alpha <= 1.0 || beta <= 0.0 || cap <= 0.0) return -1;

    // 256-point midpoint quadrature for truncated Lomax MGF kappa(t) and kappa'(t).
    constexpr int kQuad = 256;
    const double p_tail = std::pow(1.0 + cap / beta, -alpha);
    const double d_cdf = (1.0 - p_tail) / static_cast<double>(kQuad);
    std::vector<double> xq(kQuad + 1);
    std::vector<double> wq(kQuad + 1);
    for (int i = 0; i < kQuad; ++i) {
        const double u = (static_cast<double>(i) + 0.5) * d_cdf;
        xq[i] = beta * (std::pow(1.0 - u, -1.0 / alpha) - 1.0);
        wq[i] = d_cdf;
    }
    xq[kQuad] = cap;
    wq[kQuad] = p_tail;

    auto kappa_prime = [&](double t) {
        double acc = 0.0;
        for (int i = 0; i <= kQuad; ++i) {
            acc += wq[i] * xq[i] * std::exp(std::min(500.0, t * xq[i]));
        }
        return lambda_rate * acc;
    };

    double theta = 0.0;
    const double mean_trunc = kappa_prime(0.0);
    if (threshold > mean_trunc) {
        double lo = 0.0;
        double hi = 1.0 / cap;
        while (hi < 50.0 / cap && kappa_prime(hi) < threshold) {
            hi *= 1.5;
        }
        for (int it = 0; it < 60; ++it) {
            const double mid = 0.5 * (lo + hi);
            if (kappa_prime(mid) < threshold) lo = mid; else hi = mid;
        }
        theta = 0.5 * (lo + hi);
    }

    // Build tilted proposal using discrete-capped MGF; sample true untruncated Lomax
    // with tilted exponential factor exp(theta * min(X, cap)) -> exact RN weight is
    // exp(-theta * sum min(X_i, cap) + kappa_trunc(theta))!
    std::vector<double> tilted_cdf(kQuad + 1, 0.0);
    double mgf = 0.0;
    for (int i = 0; i <= kQuad; ++i) {
        const double tw = wq[i] * std::exp(std::min(500.0, theta * xq[i]));
        mgf += tw;
        tilted_cdf[i] = mgf;
    }
    for (int i = 0; i <= kQuad; ++i) tilted_cdf[i] /= mgf;
    const double lam_tilt = lambda_rate * mgf;
    const double kappa = lam_tilt - lambda_rate;

    std::mt19937_64 rng(seed);
    std::poisson_distribution<int64_t> pdist(lam_tilt);

    double mean = 0.0;
    double m2 = 0.0;
    for (int64_t s = 0; s < n_sims; ++s) {
        const int64_t n = pdist(rng);
        double total = 0.0;
        double total_cap = 0.0;
        for (int64_t j = 0; j < n; ++j) {
            const double u = sample_uniform(rng);
            const auto it = std::lower_bound(tilted_cdf.begin(), tilted_cdf.end(), u);
            const int idx = static_cast<int>(std::min<std::ptrdiff_t>(kQuad, it - tilted_cdf.begin()));
            double x = 0.0;
            if (idx == kQuad) {
                // Sample true untruncated conditional excess above cap!
                const double u_ex = sample_uniform(rng);
                x = (cap + beta) * std::pow(u_ex, -1.0 / alpha) - beta;
                total_cap += cap;
            } else {
                // Sample true Lomax within the quadrature bin for exact unbiasedness.
                const double u_bin = (static_cast<double>(idx) + sample_uniform(rng)) * d_cdf;
                x = beta * (std::pow(1.0 - u_bin, -1.0 / alpha) - 1.0);
                total_cap += xq[idx];
            }
            total += x;
        }
        double est = 0.0;
        if (total > threshold) {
            est = std::exp(-theta * total_cap + kappa);
        }
        const double delta = est - mean;
        mean += delta / static_cast<double>(s + 1);
        m2 += delta * (est - mean);
    }
    const double var = m2 / static_cast<double>(n_sims - 1);
    *out_mean = mean;
    *out_var = var;
    *out_se = std::sqrt(var / static_cast<double>(n_sims));
    *out_tilt = theta;
    return 0;
}

CATRE_API int catre_sim_annual_crn(
    uint64_t seed,
    int64_t n_paths,
    int32_t freq_type,
    double freq1,
    double freq2,
    int32_t sev_type,
    double sev1,
    double sev2,
    double sev3,
    double q_share,
    int32_t n_layers,
    const double* layer_d,
    const double* layer_l,
    double sl_d,
    double sl_l,
    double re_default_thresh,
    double re_recovery,
    double* out_gross,
    double* out_ceded,
    double* out_retained
) {
    if (n_paths <= 0 || !out_gross || !out_ceded || !out_retained) return -1;
    if (n_layers > 0 && (!layer_d || !layer_l)) return -2;

    std::mt19937_64 rng(seed);
    bool has_spare = false;
    double spare = 0.0;

    for (int64_t i = 0; i < n_paths; ++i) {
        const int64_t n = sample_freq(freq_type, freq1, freq2, rng);
        double gross = 0.0;
        double ceded = 0.0;
        for (int64_t j = 0; j < n; ++j) {
            const double x = sample_severity(sev_type, sev1, sev2, sev3, rng, has_spare, spare);
            gross += x;
            ceded += apply_per_claim_treaty(x, q_share, n_layers, layer_d, layer_l);
        }
        const double after_per_claim = gross - ceded;
        if (sl_d >= 0.0 && std::isfinite(sl_d) && after_per_claim > sl_d) {
            const double excess = after_per_claim - sl_d;
            const double sl_pay = (sl_l > 0.0 && std::isfinite(sl_l)) ? std::min(excess, sl_l) : excess;
            ceded += sl_pay;
        }
        // Correlated wrong-way reinsurer counterparty default:
        // If total ceded claim breaches reinsurer buffer, insurer recovers only re_recovery fraction of ceded.
        if (re_default_thresh > 0.0 && std::isfinite(re_default_thresh) && ceded > re_default_thresh) {
            ceded *= re_recovery;
        }
        out_gross[i] = gross;
        out_ceded[i] = ceded;
        out_retained[i] = gross - ceded;
    }
    return 0;
}

CATRE_API int catre_sim_multiyear_solvency(
    uint64_t seed,
    int64_t n_paths,
    int32_t n_years,
    double u0,
    double premium_net,
    int32_t freq_type,
    double freq1,
    double freq2,
    int32_t sev_type,
    double sev1,
    double sev2,
    double sev3,
    double q_share,
    int32_t n_layers,
    const double* layer_d,
    const double* layer_l,
    double sl_d,
    double sl_l,
    double re_default_thresh,
    double re_recovery,
    double* out_ruin_prob,
    double* out_ruin_se,
    double* out_term_mean,
    double* out_term_p05,
    double* out_avg_breach_years,
    double* out_default_event_prob
) {
    if (n_paths <= 0 || n_years <= 0 || !out_ruin_prob) return -1;
    if (n_layers > 0 && (!layer_d || !layer_l)) return -2;

    std::mt19937_64 rng(seed);
    bool has_spare = false;
    double spare = 0.0;

    int64_t ruin_count = 0;
    int64_t default_paths = 0;
    int64_t total_breach_years = 0;
    double sum_term = 0.0;
    std::vector<double> term_vals(static_cast<std::size_t>(n_paths));

    for (int64_t i = 0; i < n_paths; ++i) {
        double surplus = u0;
        bool ruined = false;
        bool saw_default = false;
        for (int32_t y = 0; y < n_years; ++y) {
            const int64_t n = sample_freq(freq_type, freq1, freq2, rng);
            double gross = 0.0;
            double ceded = 0.0;
            for (int64_t j = 0; j < n; ++j) {
                const double x = sample_severity(sev_type, sev1, sev2, sev3, rng, has_spare, spare);
                gross += x;
                ceded += apply_per_claim_treaty(x, q_share, n_layers, layer_d, layer_l);
            }
            const double after_per_claim = gross - ceded;
            if (sl_d >= 0.0 && std::isfinite(sl_d) && after_per_claim > sl_d) {
                const double excess = after_per_claim - sl_d;
                const double sl_pay = (sl_l > 0.0 && std::isfinite(sl_l)) ? std::min(excess, sl_l) : excess;
                ceded += sl_pay;
            }
            if (re_default_thresh > 0.0 && std::isfinite(re_default_thresh) && ceded > re_default_thresh) {
                ceded *= re_recovery;
                saw_default = true;
            }
            const double retained = gross - ceded;
            surplus += premium_net - retained;
            if (surplus < 0.0) {
                ruined = true;
                ++total_breach_years;
            }
        }
        if (ruined) ++ruin_count;
        if (saw_default) ++default_paths;
        term_vals[static_cast<std::size_t>(i)] = surplus;
        sum_term += surplus;
    }

    const double rp = static_cast<double>(ruin_count) / static_cast<double>(n_paths);
    *out_ruin_prob = rp;
    *out_ruin_se = std::sqrt(rp * (1.0 - rp) / static_cast<double>(n_paths));
    *out_term_mean = sum_term / static_cast<double>(n_paths);
    *out_avg_breach_years = static_cast<double>(total_breach_years) / static_cast<double>(n_paths);
    *out_default_event_prob = static_cast<double>(default_paths) / static_cast<double>(n_paths);

    const std::size_t p05_idx = static_cast<std::size_t>(std::floor(0.05 * static_cast<double>(n_paths - 1)));
    std::nth_element(term_vals.begin(), term_vals.begin() + p05_idx, term_vals.end());
    *out_term_p05 = term_vals[p05_idx];
    return 0;
}
