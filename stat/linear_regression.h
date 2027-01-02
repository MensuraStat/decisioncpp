#pragma once

/// linear_regression.h -- OLS / WLS / Ridge regression 
///  Layout follows normal.h / poisson.h: one class, internal parameters, static fit,
///   log_likelihood / score / aic / bic / sample, matrices use matrix.h.
///   Numerics: no XTX normal equations; modified Gram-Schmidt + one reorthogonalisation.
///   Residuals are formed explicitly (y - XB): cancellation-free even when R^2 -> 1.
///
///   Conventions (declared, not implied):
///     - Column 0 is the intercept when has_intercept = true. Ridge never penalises it.
///     - sigma2 is the MLE: RSS_w / sw, where sw = sum(w) (or n when w is empty).
///       No kelly n_eff: sigma2 and the fit-time sw use one and only one sample size;
///       log_likelihood(y, w) recomputes sw from the w passed in (no check against param_.sw).
///     - WLS concentrated log-likelihood (y ~ N(XB, sigma2 / w_i)):
///         ell = 0.5*sum(log w_i) - 0.5*sw*(log(2*pi) + log(sigma2) + 1)
///       The 0.5*sum(log w_i) term is the Jacobian of sqrt(w_i); sigma2 = RSS_w/sw,
///       sw = sum(w) (or n when w is empty). OLS/w={1..1} reduce to the textbook form.
///       log_det_xtwx is DIAGNOSTIC ONLY (2*sum(log|diag(R)|) of the weighted design);
///       it is not a likelihood term. For ridge it is computed on the augmented
///       (penalty-inclusive) design, so it is not comparable across lambdas.
///     - score() returns d(ell_concentrated)/dBETA = X' diag(w)(y-XB)/sigma2
///       (each weight applied ONCE), ridge subtracts 2lambdascale[j]^2*beta[j]
///       (free intercept), where scale[j] is fit_ridge's column std-dev so the
///       diagnostic matches the penalty actually fitted in the scaled space.
///     - AIC/BIC count parameters as p + 1 (BETA plus sigma2).
///      0 = fresh lib::seed() stream (library-wide convention).

#include <vector>
#include <cmath>
#include <stdexcept>
#include <limits>
#include <cstdint>
#include <span>
#include <utility>
#include <algorithm>
#include <cstddef>
#include "tools.h"
#include "matrix.h"
#include "xoshiro256pp.h"
#include "bootstrap.h"

namespace lib
{
    namespace math
    {

        // =====================================================================
        //   fit(X, y)         -> beta hat
        //   log_likelihood    -> concentrated ell(beta, sigma2)
        //   score / aic / bic -> same surface as normal.h / poisson.h
        //   sample(rng, X)    -> y* = X beta + N(0, sigma2), Box-Muller from uniform01()
        //   w empty -> OLS ; w non-empty -> WLS ; lambda > 0 -> ridge (intercept free) /
        // =====================================================================
        template <lib::is_float_point T = double>
        class ols_regression
        {
        public:
            struct parameter
            {
                using value_type = T;
                std::vector<T> beta;
                T sigma2 = T(0);            // RSS_w / sw
                T log_det_xtwx = T(0);      // 2*sum(log|diag(R)|) of the weighted design
                T sw = T(0);                // sample size actually used (n or sum(w))
                bool has_intercept = true;
                std::vector<T> penalty_scale{};
            };

            ols_regression() = default;
            explicit ols_regression(parameter p) : param_(std::move(p)) {}

            struct qr_result
            {
                std::vector<T> beta;
                std::vector<T> rdiag;
            };

            static qr_result qr_ls(const matrix<T>& A, const std::vector<T>& y)
            {
                const size_t n = A.rows(), p = A.cols();
                if (p == 0) throw std::invalid_argument("qr_ls: no columns");
                if (y.size() != n) throw std::invalid_argument("qr_ls: y size mismatch");
                if (n < p) throw std::invalid_argument("qr_ls: underdetermined (n < p)");

                std::vector<std::vector<T>> Q(p, std::vector<T>(n, T{}));
                std::vector<std::vector<T>> R(p, std::vector<T>(p, T{})); // R stored explicitly as an upper - triangular matrix
                std::vector<T> rd(p, T{}), qt_y(p, T{});
                const T tiny = std::numeric_limits<T>::epsilon() * T(n) * T(4);

                for (size_t k = 0; k < p; ++k)
                {
                    for (size_t row = 0; row < n; ++row) Q[k][row] = A(row, k);
                    for (size_t pass = 0; pass < 2; ++pass)          // MGS + reorthogonalisation
                    {
                        for (size_t i = 0; i < k; ++i)
                        {
                            T r = T(0);
                            for (size_t row = 0; row < n; ++row) r += Q[i][row] * Q[k][row];
                            R[i][k] += r;    // both reorthogonalisation passes accumulate
                            for (size_t row = 0; row < n; ++row) Q[k][row] -= r * Q[i][row];
                        }
                    }
                    T nrm = T(0);
                    for (size_t row = 0; row < n; ++row) nrm += Q[k][row] * Q[k][row];
                    nrm = std::sqrt(nrm);
                    if (!(nrm > tiny))
                        throw std::runtime_error("qr_ls: rank deficient (columns nearly collinear)");
                    rd[k] = nrm;
                    R[k][k] = nrm;
                    const T inv = T(1) / nrm;
                    for (size_t row = 0; row < n; ++row) Q[k][row] *= inv;
                }
                for (size_t k = 0; k < p; ++k)
                {
                    T s = T(0);
                    for (size_t row = 0; row < n; ++row) s += Q[k][row] * y[row];
                    qt_y[k] = s;
                }
                std::vector<T> beta(p, T{});
                for (size_t ii = p; ii-- > 0; )
                {
                    T s = qt_y[ii];
                    for (size_t j = ii + 1; j < p; ++j) s -= R[ii][j] * beta[j];
                    beta[ii] = s / rd[ii];
                }
                return qr_result{ std::move(beta), std::move(rd) };
            }

            static parameter fit(const matrix<T>& X, const std::vector<T>& y,
                const std::vector<T>& w = {}, T lambda = T(0),
                bool has_intercept = true)
            {
                const size_t n = X.rows(), p = X.cols();
                if (n == 0) throw std::invalid_argument("ols fit: empty sample");
                if (p == 0) throw std::invalid_argument("ols fit: no columns");
                if (y.size() != n) throw std::invalid_argument("ols fit: y size mismatch");
                if (!w.empty() && w.size() != n) throw std::invalid_argument("ols fit: w size mismatch");
                if (lambda < T(0)) throw std::invalid_argument("lambda must be >= 0");
                if (lambda > T(0)) return fit_ridge(X, y, w, lambda, has_intercept);

                matrix<T> Xw = X;
                std::vector<T> yw(y);
                T sw = T(0);
                for (size_t i = 0; i < n; ++i)
                {
                    const T wi = w.empty() ? T(1) : w[i];
                    if (!(wi > T(0)) || !std::isfinite(wi))
                        throw std::invalid_argument("ols fit: weight must be finite and positive");
                    sw += wi;
                    if (w.empty()) continue;
                    const T swi = std::sqrt(wi);
                    for (size_t j = 0; j < p; ++j) Xw(i, j) *= swi;
                    yw[i] *= swi;
                }
                const qr_result q = qr_ls(Xw, yw);
                T log_det = T(0);
                for (size_t j = 0; j < p; ++j) log_det += T(2) * std::log(q.rdiag[j]);

                const std::vector<T> fitted = raw_predict(X, q.beta);   // O(np), cancellation-free
                T rss_w = T(0);
                for (size_t i = 0; i < n; ++i)
                {
                    const T e = y[i] - fitted[i];
                    rss_w += (w.empty() ? T(1) : w[i]) * e * e;
                }
                return parameter{ q.beta, sane_variance(y, rss_w / sw), log_det, sw, has_intercept };
            }

            void fit_inplace(const matrix<T>& X, const std::vector<T>& y,
                const std::vector<T>& w = {}, T lambda = T(0), bool has_intercept = true)
            {
                param_ = fit(X, y, w, lambda, has_intercept);
            }

            bool fitted() const noexcept { return !param_.beta.empty() && param_.sigma2 >= T(0); }
            const parameter& param() const { ensure_fitted(); return param_; }
            size_t fitted_p() const { ensure_fitted(); return param_.beta.size(); }
            T n_eff() const { ensure_fitted(); return param_.sw; }

            std::vector<T> predict(const matrix<T>& X) const
            {
                ensure_fitted();
                return raw_predict(X, param_.beta);
            }

            T log_likelihood(const std::vector<T>& y, const std::vector<T>& w = {}) const
            {
                ensure_fitted();
                require_variance();
                static constexpr T PI = static_cast<T>(3.14159265358979323846);
                T sw = T(0);
                T corr = T(0);
                if (w.empty()) { sw = static_cast<T>(y.size()); }
                else
                {
                    if (w.size() != y.size())
                    throw std::invalid_argument("log_likelihood: w size mismatch");
                    for (T v : w)
                    {
                        if (!(v > T(0)) || !std::isfinite(v))
                        {
                            throw std::invalid_argument("log_likelihood: weight must be finite and positive");
                        }
                        sw += v;
                        corr += std::log(v);
                    }
                }
                if (!(sw > T(0))) return T(0);
                return T(-0.5) * (sw * (std::log(T(2) * PI) + std::log(param_.sigma2) + T(1)) - corr);
            }

            std::vector<T> score(const matrix<T>& X, const std::vector<T>& y,
                const std::vector<T>& w = {}, T lambda = T(0)) const
            {
                ensure_fitted();
                require_variance();
                const size_t n = X.rows(), p = X.cols();
                if (y.size() != n || (!w.empty() && w.size() != n))
                    throw std::invalid_argument("score: size mismatch");
                std::vector<T> g(p, T(0));
                for (size_t i = 0; i < n; ++i)
                {
                    T yi = T(0);
                    for (size_t j = 0; j < p; ++j) yi += X(i, j) * param_.beta[j];
                    const T wi = w.empty() ? T(1) : w[i];
                    const T e = (y[i] - yi) * wi;          // weight applied ONCE
                    for (size_t j = 0; j < p; ++j) g[j] += X(i, j) * e;
                }
                for (size_t j = 0; j < p; ++j)
                {
                    g[j] /= param_.sigma2;
                    if (lambda > T(0) && !(param_.has_intercept && j == 0))
                    {
                        const T sc = (param_.penalty_scale.size() == p)
                            ? param_.penalty_scale[j] : T(1);
                        g[j] -= T(2) * lambda * sc * sc * param_.beta[j];
                    }
                }
                return g;
            }

            T aic(const std::vector<T>& y, const std::vector<T>& w = {}) const
            {
                return T(2) * static_cast<T>(fitted_p() + 1) - T(2) * log_likelihood(y, w);
            }
            T bic(const std::vector<T>& y, const std::vector<T>& w = {}) const
            {
                const size_t n = y.size();
                if (n == 0) throw std::invalid_argument("bic: empty sample");
                return std::log(static_cast<T>(n)) * static_cast<T>(fitted_p() + 1)
                    - T(2) * log_likelihood(y, w);
            }

            template <lib::is_unsigned SeedT = uint64_t>
            std::vector<T> sample(const matrix<T>& X, lib::gen_xoshiro256pp<SeedT>& rng) const
            {
                ensure_fitted();
                if (X.cols() != param_.beta.size())
                    throw std::invalid_argument("sample: column count mismatch");
                std::vector<T> mu = predict(X);
                std::vector<T> out(mu.size());
                const T sd = std::sqrt(param_.sigma2);
                static constexpr T PI = static_cast<T>(3.14159265358979323846);
                for (size_t i = 0; i < mu.size(); ++i)
                {
                    T u1 = T(1) - static_cast<T>(rng.uniform01());
                    const T u2 = static_cast<T>(rng.uniform01());
                    while (!(u1 > T(0)) || !(u1 < T(1))) { u1 = static_cast<T>(rng.uniform01()); }
                    const T z = std::sqrt(T(-2) * std::log(u1)) * std::cos(T(2) * PI * u2);
                    out[i] = mu[i] + sd * z;
                }
                return out;
            }

        private:
            // Ridge: augment [X/s; sqrt(lambda)*I (free intercept)], solve by QR.
            static parameter fit_ridge(const matrix<T>& X, const std::vector<T>& y,
                const std::vector<T>& w, T lambda, bool has_intercept)
            {
                const size_t n = X.rows(), p = X.cols();
                std::vector<T> scale(p, T(1));
                for (size_t j = (has_intercept ? 1 : 0); j < p; ++j)
                {
                    T ss = T(0);
                    for (size_t i = 0; i < n; ++i)
                    {
                        const T wi = w.empty() ? T(1) : w[i];
                        ss += wi * X(i, j) * X(i, j);
                    }
                    scale[j] = std::sqrt(ss / n);
                    if (!(scale[j] > T(0))) scale[j] = T(1);
                }
                matrix<T> A(n + p, p);
                std::vector<T> yy(n + p, T{});
                T sw = T(0);
                for (size_t i = 0; i < n; ++i)
                {
                    const T wi = w.empty() ? T(1) : w[i];
                    if (!(wi > T(0)) || !std::isfinite(wi))
                        throw std::invalid_argument("ols fit: weight must be finite and positive");
                    sw += wi;
                    const T swi = std::sqrt(wi);
                    for (size_t j = 0; j < p; ++j) A(i, j) = X(i, j) * swi / scale[j];
                    yy[i] = y[i] * swi;
                }
                const T sl = std::sqrt(lambda);
                for (size_t j = (has_intercept ? 1 : 0); j < p; ++j) A(n + j, j) = sl;

                qr_result q = qr_ls(A, yy);
                for (size_t j = 0; j < p; ++j) q.beta[j] /= scale[j];

                const std::vector<T> fitted = raw_predict(X, q.beta);
                T rss_w = T(0);
                for (size_t i = 0; i < n; ++i)
                {
                    const T e = y[i] - fitted[i];
                    rss_w += (w.empty() ? T(1) : w[i]) * e * e;
                }
                T log_det = T(0);
                for (size_t j = 0; j < p; ++j)
                {
                    log_det += T(2) * std::log(q.rdiag[j] * scale[j]);
                }
                return parameter{ std::move(q.beta), sane_variance(y, rss_w / sw),
                          log_det, sw, has_intercept, std::move(scale) };
            }
            static std::vector<T> raw_predict(const matrix<T>& X, const std::vector<T>& beta)
            {
                std::vector<T> out(X.rows(), T{});
                for (size_t i = 0; i < X.rows(); ++i)
                    for (size_t j = 0; j < X.cols(); ++j) out[i] += X(i, j) * beta[j];
                return out;
            }

            // @note Contract (degenerate fits): an exact fit has sigma2 = 0 by
            // definition, but rounding leaves a tiny nonzero RSS_w / sw whose size
            // depends on precision; log(sigma2) and 1/sigma2 then produce +/-inf or
            // absurd likelihood/AIC/score values. sane_variance() restores such a
            // numerically-zero variance to the mathematical 0 (relative to the y
            // scale), and require_variance() rejects the degenerate case instead of
            // returning a fabricated finite likelihood.
            static T sane_variance(const std::vector<T>& y, T s2)
            {
                T scale = T(0);
                for (T v : y) scale = std::max(scale, std::fabs(v));
                if (!(scale > T(0))) scale = T(1);
                if (!(s2 > T(0)) || !std::isfinite(s2)) return T(0);
                return s2 <= std::numeric_limits<T>::epsilon() * scale * scale ? T(0) : s2;
            }

            void require_variance() const
            {
                if (!(param_.sigma2 > T(0)) || !std::isfinite(param_.sigma2))
                    throw std::logic_error("ols_regression: degenerate fit (sigma2 effectively zero); likelihood/score undefined");
            }

            void ensure_fitted() const
            {
                if (!fitted())
                    throw std::logic_error("ols_regression is not fitted; call fit() first");
            }
            parameter param_{};
        };
    }
}
