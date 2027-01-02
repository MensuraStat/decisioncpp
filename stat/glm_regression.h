#pragma once

#include <cmath>
#include <stdexcept>
#include <vector>
#include <cstddef>
#include <limits>
#include <algorithm>
#include <utility>
#include "linear_regression.h"
#include "regression_bootstrap.h"
#include "tools.h"
#include "normal.h"
#include "xoshiro256pp.h"
#include "matrix.h"

namespace lib
{
    namespace math
    {
        enum class glm_kind { gaussian, binomial, poisson };

        template <lib::is_float_point T = double>
        class glm_regression
        {
        public:
            struct parameter
            {
                std::vector<T> beta;
                lib::math::matrix<T> cov;
                T deviance{};
                T null_deviance{};
                size_t df_residual{};
                size_t iterations{};
                bool converged{ false };
                bool separated{ false };
                T dispersion{ T(1) };
                bool has_intercept{ true };
                bool est_dispersion{ false };
                glm_kind kind{ glm_kind::gaussian };
            };
            explicit glm_regression(parameter p) : param_(p) {}
            glm_regression() = default;

            const parameter& param() const { return param_; }

            static constexpr T tiny_positive() noexcept
            {
                if constexpr (sizeof(T) <= sizeof(float)) return std::numeric_limits<T>::min();
                else return static_cast<T>(1e-300);
            }

            static T link_inverse(T e, glm_kind k)
            {
                if (k == glm_kind::poisson)  return std::exp(std::min(e, T(30)));
                if (k == glm_kind::binomial) return T(1) / (T(1) + std::exp(-std::clamp(e, T(-30), T(30))));
                return e;                              
            }
            static T variance(T mu, glm_kind k)
            {
                if (k == glm_kind::binomial)
                {
                    mu = std::clamp(mu, T(1e-12), T(1) - T(1e-12));
                    return mu * (T(1) - mu);
                }
                if (k == glm_kind::poisson) return mu > T(0) ? mu : tiny_positive();
                return T(1);
            }
            static T dlink(T mu, glm_kind k)
            {
                if (k == glm_kind::binomial)
                {
                    mu = std::clamp(mu, T(1e-12), T(1) - T(1e-12));
                    return T(1) / (mu * (T(1) - mu));
                }
                if (k == glm_kind::poisson) return mu > T(0) ? T(1) / mu : T(1) / tiny_positive();
                return T(1);
            }
            static T dev1(T yi, T mu, glm_kind k)
            {
                if (k == glm_kind::gaussian) { T d = yi - mu; return d * d; }
                if (k == glm_kind::poisson)
                {
                    T m = mu > T(0) ? mu : tiny_positive();
                    T a = yi > T(0) ? yi * std::log(yi / m) : T(0);
                    return T(2) * (a - (yi - m));
                }
                T m = std::clamp(mu, T(1e-12), T(1) - T(1e-12));
                T a = yi > T(0) ? yi * std::log(yi / m) : T(0);
                T b = (T(1) - yi) > T(0) ? (T(1) - yi) * std::log((T(1) - yi) / (T(1) - m)) : T(0);
                return T(2) * (a + b);
            }

            static parameter fit(const lib::math::matrix<T>& X, const std::vector<T>& y,
                glm_kind kind, bool has_intercept = true,
                T tol = T(1e-8), size_t max_iter = 100)
            {
                const size_t n = X.rows(), p = X.cols();
                if (n == 0 || p == 0 || y.size() != n || n < p)
                    throw std::invalid_argument("error : glm fit: bad input");

                const bool est_disp = (kind == glm_kind::gaussian);

                auto link_inv = [&](T e) { return link_inverse(e, kind); };
                auto dlink_k = [&](T mu) { return dlink(mu, kind); };
                auto varfn_k = [&](T mu) { return variance(mu, kind); };
                auto dev1_k = [&](T yi, T mu) { return dev1(yi, mu, kind); };

                T ymean = T(0); for (T v : y) ymean += v; ymean /= T(n);
                if (kind == glm_kind::binomial)
                {
                    if (!(ymean > T(0))) ymean = T(1e-12);
                    if (ymean > T(1) - T(1e-12)) ymean = T(1) - T(1e-12);
                }
                else if (!(ymean > T(0)))
                {
                    ymean = T(1);
                }

                std::vector<T> beta(p, T(0));
                beta[0] = kind == glm_kind::poisson ? std::log(ymean)
                    : kind == glm_kind::binomial ? std::log(ymean / (T(1) - ymean))
                    : ymean;

                std::vector<T> eta(n), mu(n);
                T dev = std::numeric_limits<T>::infinity();
                bool conv = false, sep = false; size_t used = max_iter;
                lib::math::matrix<T> Xw(n, p); std::vector<T> zw(n);

                for (size_t it = 0; it < max_iter; ++it)
                {
                    used = it + 1;
                    for (size_t i = 0; i < n; ++i)
                    {
                        T s = 0;
                        for (size_t j = 0; j < p; ++j)
                        {
                            s += X(i, j) * beta[j];
                        }
                        eta[i] = s;
                    }
                    T devnew = 0;
                    for (size_t i = 0; i < n; ++i)
                    {
                        mu[i] = link_inv(eta[i]); devnew += dev1_k(y[i], mu[i]);
                    }
                    for (size_t i = 0; i < n; ++i)
                    {
                        T g = dlink_k(mu[i]);
                        T z = eta[i] + (y[i] - mu[i]) * g;
                        T w = T(1) / (varfn_k(mu[i]) * g * g + tiny_positive());
                        if (!(w > T(0)) || !std::isfinite(w)) w = T(0);
                        T sw = std::sqrt(w);
                        zw[i] = z * sw;
                        for (size_t j = 0; j < p; ++j) { Xw(i, j) = X(i, j) * sw; }
                    }

                    std::vector<T> bn;
                    try { bn = lib::math::ols_regression<T>::qr_ls(Xw, zw).beta; }
                    catch (const std::exception&) { conv = false; break; }

                    if (!(devnew < dev) && it > 0) 
                    {            // step-halving
                        const std::vector<T> proposal = bn;
                        T st = 1;
                        for (int h = 0; h < 20 && !(devnew < dev); ++h)
                        {
                            st *= T(0.5);
                            for (size_t j = 0; j < p; ++j)
                            {
                                bn[j] = beta[j] + st * (proposal[j] - beta[j]);
                            }
                            for (size_t i = 0; i < n; ++i)
                            {
                                T s = 0;
                                for (size_t j = 0; j < p; ++j)
                                {
                                    s += X(i, j) * bn[j];
                                }
                                mu[i] = link_inv(s);
                            }
                            devnew = 0;
                            for (size_t i = 0; i < n; ++i) devnew += dev1_k(y[i], mu[i]);
                        }
                        // Exhausted line search: keep the last (tiny-step) candidate.
                        // Reverting to beta and declaring convergence freezes the
                        // fit on a plateau (measured: deviance 4e6 vs 1.6e3);
                        // continuing from the perturbed point is what lets IRLS
                        // escape it. Declared, not implied: deviance is NOT
                        // monotone on this path.
                    }
                    if (kind == glm_kind::binomial)
                    {
                        T mx = 0;
                        for (T b : bn) mx = std::max(mx, std::fabs(b));
                        if (mx > T(30)) sep = true;
                    }
                    bool done = devnew <= dev && std::fabs(devnew - dev) < tol;
                    beta = bn; dev = devnew;
                    if (done) { conv = true; break; }
                }

                T mu0 = link_inv(kind == glm_kind::poisson ? std::log(ymean)
                    : kind == glm_kind::binomial ? std::log(ymean / (T(1) - ymean)) : ymean);
                T null_dev = 0;
                for (size_t i = 0; i < n; ++i) { null_dev += dev1_k(y[i], mu0); }
                T dof = T(n > p ? n - p : 1);
                T phi = est_disp ? dev / dof : T(1);
                if (!(phi > T(0)) || !std::isfinite(phi)) { phi = T(1); }

                lib::math::matrix<T> xtwx(p, p);
                for (size_t a = 0; a < p; ++a)
                {
                    for (size_t b = 0; b < p; ++b)
                    {
                        T s = 0;
                        for (size_t i = 0; i < n; ++i)
                        {
                            s += Xw(i, a) * Xw(i, b);
                        }
                        xtwx(a, b) = s;
                    }
                }
                lib::math::matrix<T> cov(p, p);
                std::vector<std::vector<T>> m(p, std::vector<T>(p)), inv(p, std::vector<T>(p, T(0)));
                for (size_t i = 0; i < p; ++i)
                {
                    for (size_t j = 0; j < p; ++j) { m[i][j] = xtwx(i, j); }
                    inv[i][i] = T(1);
                }
                bool ok = true;
                for (size_t c = 0; c < p; ++c)
                {
                    size_t pv = c;
                    for (size_t r = c; r < p; ++r)
                    {
                        if (std::fabs(m[r][c]) > std::fabs(m[pv][c])) { pv = r; }
                    }
                    if (std::fabs(m[pv][c]) < T(1e-12))
                    {
                        ok = false; break;
                    }
                    std::swap(m[c], m[pv]);
                    std::swap(inv[c], inv[pv]);
                    T dv = m[c][c];
                    for (size_t j = 0; j < p; ++j)
                    {
                        m[c][j] /= dv; inv[c][j] /= dv;
                    }
                    for (size_t r = 0; r < p; ++r) if (r != c)
                    {
                        T f = m[r][c];
                        for (size_t j = 0; j < p; ++j)
                        {
                            m[r][j] -= f * m[c][j];
                            inv[r][j] -= f * inv[c][j];
                        }
                    }
                }
                if (ok)
                {
                    for (size_t a = 0; a < p; ++a)
                    {
                        for (size_t b = 0; b < p; ++b)
                        {
                            cov(a, b) = inv[a][b] * phi;
                        }
                    }
                }
                else { conv = false; }

                if (sep)
                {
                    conv = false;
                    for (size_t a = 0; a < p; ++a)
                    {
                        for (size_t b = 0; b < p; ++b)
                        {
                            cov(a, b) = T(0);
                        }
                    }
                }

                parameter pr;
                pr.beta = beta;
                pr.cov = cov;
                pr.deviance = dev;
                pr.null_deviance = null_dev;
                pr.dispersion = phi;
                pr.df_residual = n - p;
                pr.iterations = used;
                pr.converged = conv;
                pr.separated = sep;
                pr.has_intercept = has_intercept;
                pr.est_dispersion = est_disp;
                pr.kind = kind;
                return pr;
            }

            T log_likelihood() const
            {
                static constexpr T PI = static_cast<T>(3.14159265358979323846);
                const T phi = param_.dispersion > T(0) ? param_.dispersion : T(1);
                if (param_.kind == glm_kind::gaussian)
                {
                    const T n = static_cast<T>(param_.df_residual + param_.beta.size());
                    const T mle_var = (n > T(0) && param_.deviance > T(0))
                        ? param_.deviance / n : phi;
                    return T(-0.5) * n * (std::log(T(2) * PI) + std::log(mle_var) + T(1));
                }
                return -param_.deviance / (T(2) * phi);
            }

            T aic() const
            {
                size_t extra = param_.est_dispersion ? 1 : 0;
                size_t k = param_.beta.size() + extra;
                return T(2) * T(k) - T(2) * log_likelihood();
            }
            T bic() const
            {
                size_t n = param_.df_residual + param_.beta.size();
                size_t k = param_.beta.size() + (param_.est_dispersion ? 1 : 0);
                return T(k) * std::log(T(n)) - T(2) * log_likelihood();
            }
            std::vector<T> predict(const lib::math::matrix<T>& Xn) const
            {
                std::vector<T> e(Xn.rows());
                for (size_t i = 0; i < Xn.rows(); ++i)
                {
                    T s = 0;
                    for (size_t j = 0; j < Xn.cols(); ++j)
                    {
                        s += Xn(i, j) * param_.beta[j];
                    }
                    e[i] = s;
                }
                return e;
            }
            T pseudo_r2() const
            {
                return param_.null_deviance > T(0) ? T(1) - param_.deviance / param_.null_deviance : T(0);
            }

            std::vector<T> std_errors() const
            {
                const size_t p = param_.beta.size();
                const T nan = std::numeric_limits<T>::quiet_NaN();
                std::vector<T> se(p, nan);
                if (param_.separated) return se;
                for (size_t i = 0; i < p; ++i)
                {
                    T v = param_.cov(i, i);
                    if (v > T(0) && std::isfinite(v)) se[i] = std::sqrt(v);
                }
                return se;
            }
            std::vector<T> wald_z() const
            {
                auto se = std_errors();
                std::vector<T> z(se.size(), std::numeric_limits<T>::quiet_NaN());
                for (size_t i = 0; i < z.size(); ++i)
                {
                    if (std::isfinite(se[i]) && se[i] > T(0)) z[i] = param_.beta[i] / se[i];
                }
                return z;
            }
            std::vector<T> p_values() const
            {
                auto z = wald_z();
                std::vector<T> pv(z.size(), std::numeric_limits<T>::quiet_NaN());
                for (size_t i = 0; i < z.size(); ++i)
                {
                    if (std::isfinite(z[i])) pv[i] = std::erfc(std::fabs(z[i]) / std::sqrt(T(2)));
                }
                return pv;
            }
            std::vector<std::pair<T, T>> confint(T z_crit = T(1.959963984540054)) const
            {
                auto se = std_errors();
                const T nan = std::numeric_limits<T>::quiet_NaN();
                std::vector<std::pair<T, T>> ci(se.size(), std::pair<T, T>(nan, nan));
                for (size_t i = 0; i < se.size(); ++i)
                {
                    if (std::isfinite(se[i]))
                    {
                        T d = z_crit * se[i];
                        ci[i] = std::pair<T, T>(param_.beta[i] - d, param_.beta[i] + d);
                    }
                }
                return ci;
            }

            std::vector<T> predict_response(const lib::math::matrix<T>& Xn) const
            {
                auto e = predict(Xn);
                for (T& v : e) v = link_inverse(v, param_.kind);
                return e;
            }
            std::vector<T> residuals(const lib::math::matrix<T>& X, const std::vector<T>& y) const
            {
                if (X.rows() != y.size() || X.cols() != param_.beta.size())
                    throw std::invalid_argument("error : glm residuals: bad input");
                auto mu = predict_response(X);
                std::vector<T> r(y.size());
                for (size_t i = 0; i < y.size(); ++i) r[i] = y[i] - mu[i];
                return r;
            }
            T pearson_chi2(const lib::math::matrix<T>& X, const std::vector<T>& y) const
            {
                if (X.rows() != y.size() || X.cols() != param_.beta.size())
                    throw std::invalid_argument("error : glm pearson_chi2: bad input");
                auto mu = predict_response(X);
                T s = T(0);
                for (size_t i = 0; i < y.size(); ++i)
                {
                    T d = y[i] - mu[i];
                    s += d * d / variance(mu[i], param_.kind);
                }
                return s;
            }
            T deviance_drop() const
            {
                const T phi = param_.dispersion > T(0) ? param_.dispersion : T(1);
                return (param_.null_deviance - param_.deviance) / phi;
            }

        private:
            parameter param_;
        };
    }
}
