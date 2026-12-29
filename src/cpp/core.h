#pragma once

#include <cstdint>

#if defined(_WIN32)
  #define CATRE_API extern "C" __declspec(dllexport)
#else
  #define CATRE_API extern "C" __attribute__((visibility("default")))
#endif

// Panjer (a, b, 0) recursion for compound Poisson aggregate loss PMF.
// p[0..M-1]: discretized severity PMF (sums to <= 1).
// out_g[0..K-1]: output aggregate loss PMF.
CATRE_API int catre_panjer_poisson(
    double lambda_rate,
    const double* p,
    int32_t m_len,
    double* out_g,
    int32_t k_len
);

// Panjer (a, b, 0) recursion for compound Negative Binomial aggregate loss PMF.
// Parameterization: N ~ NegBin(r, p_nb), mean = r * (1 - p_nb) / p_nb.
CATRE_API int catre_panjer_negbin(
    double r_shape,
    double p_nb,
    const double* p,
    int32_t m_len,
    double* out_g,
    int32_t k_len
);

// Exponentially tilted Cooley-Tukey Radix-2 FFT for compound distributions.
// freq_type: 0 = Poisson(freq1), 1 = NegBin(r=freq1, p_nb=freq2).
// n_fft MUST be a power of 2 >= m_len.
CATRE_API int catre_fft_compound(
    int32_t freq_type,
    double freq1,
    double freq2,
    const double* p,
    int32_t m_len,
    double* out_g,
    int32_t n_fft,
    double tilt
);

// Trapezoidal Volterra integral equation solver for infinite-horizon Cramér-Lundberg ruin.
// Solves psi(u) = (lambda/c) * int_u^inf f_bar(y) dy + (lambda/c) * int_0^u f_bar(u-y) psi(y) dy.
// Assumes uniform spacing du on u_k = k * du for k = 0..n_u-1.
// f_bar[k] = P(X > k * du), tail_int[k] = int_{k*du}^inf f_bar(y) dy.
CATRE_API int catre_volterra_ruin(
    double lambda_rate,
    double c_rate,
    double du,
    const double* f_bar,
    const double* tail_int,
    double* out_psi,
    int32_t n_u
);

// Generalized defective renewal equation solver (for Gerber-Shiu discounted penalty).
// Solves phi(u) = kernel_scale * int_0^u kernel[u-y] phi(y) dy + rhs(u) via trapezoidal rule.
CATRE_API int catre_volterra_general(
    double kernel_scale,
    double du,
    const double* kernel,
    const double* rhs,
    double* out_phi,
    int32_t n_u
);

// Asmussen-Kroese (2006) conditional Monte Carlo estimator for P(S > threshold).
// Exact, unbiased, and bounded relative error for heavy-tailed subexponential claims.
// freq_type: 0 = Poisson(freq1), 1 = NegBin(r=freq1, p_nb=freq2).
// sev_type:  0 = Exp(mean=sev1), 1 = Lomax(alpha=sev1, beta=sev2), 2 = Lognormal(mu=sev1, sigma=sev2).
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
);

// Crude Monte Carlo baseline estimator for P(S > threshold).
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
);

// Esscher exponential-tilting importance sampling for P(S > threshold)
// on compound Poisson-Exponential (exact optimal tilt theta*!).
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
);

// Truncated-MGF Esscher importance sampling applied to heavy-tailed Lomax
// (demonstrates severe bias/variance failure under heavy tails).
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
);

// Fast Common-Random-Numbers (CRN) annual aggregate loss simulator with
// Quota-Share + K-layer XoL + Aggregate Stop-Loss + Correlated Reinsurer Default.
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
);

// Multi-year discrete-time Solvency II ruin & surplus path simulator.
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
);
