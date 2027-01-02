#pragma once

#include <limits>
#include <vector>
#include <algorithm>
#include "xoshiro256pp.h"
#include "linear_regression.h"
#include "bootstrap.h"
#include "tools.h"
#include "matrix.h"

namespace lib
{
    namespace math
    {
        // =====================================================================
        // regression_bootstrap<T> -- row bootstrap, one QR per replicate.
        //    raw seed (0 = fresh lib::seed() stream, library-wide convention);
        //   mulhi64 indexing, NO rejection: bucket counts differ by <= 1 when m
        //   does not divide 2^64 (~2^-64 tail bias, declared in bootstrap.h @note),
        //   so this is NOT the unbiased Lemire path used by channel (a).
        //   all non-finite / rank-deficient replicates counted in coeff_result::failed.
        // =====================================================================
        template <lib::is_float_point T = double>
        class regression_bootstrap
        {
        public:
            using model_type = lib::math::ols_regression<T>;
            using parameter = typename model_type::parameter;

            struct coeff_result
            {
                std::vector<T> beta_hat;                          // theta hat
                std::vector<T> sd;                                // sd(beta*)
                std::vector<T> mcse;                              // sd(beta*)/sqrt(B_valid)
                std::vector<T> bias;                              // mean(beta*) - beta_hat
                std::vector<std::pair<T, T>> ci;                  // percentile
                std::vector<std::pair<T, T>> basic_ci;            // 2*beta_hat - quantiles
                std::vector<std::vector<T>> replicates;           // [p][B]，Contains NaN, homographic with parallel
                size_t failed = 0;                                // Total number of failed coefficients (failed_rows * p)

                const std::vector<T>& se()      const noexcept { return sd; }
                const std::vector<T>& se_mean() const noexcept { return mcse; }
            };

            static coeff_result run(const matrix<T>& X, const std::vector<T>& y,
                size_t B, uint64_t seed = 0, T alpha = T(0.05),
                const std::vector<T>& w = {}, T lambda = T(0), bool has_intercept = true)
            {
                const size_t n = X.rows(), p = X.cols();
                if (n == 0 || p == 0 || B == 0)
                    throw std::invalid_argument("regression_bootstrap: empty input");
                if (y.size() != n)
                    throw std::invalid_argument("regression_bootstrap: y size mismatch");

                coeff_result r;
                const parameter full = model_type::fit(X, y, w, lambda, has_intercept);
                r.beta_hat = full.beta;
                r.sd.assign(p, std::numeric_limits<T>::quiet_NaN());
                r.mcse.assign(p, std::numeric_limits<T>::quiet_NaN());
                r.bias.assign(p, std::numeric_limits<T>::quiet_NaN());
                r.ci.resize(p);
                r.basic_ci.resize(p);
                r.replicates.resize(p);

                std::vector<std::vector<T>> pool(p);
                for (size_t j = 0; j < p; ++j) pool[j].reserve(B);

                lib::gen_xoshiro256pp<uint64_t> rng;
                rng.reseed(seed != 0 ? seed : lib::seed());

                std::vector<size_t> idx(n);
                matrix<T> Xb(n, p);
                std::vector<T> yb(n), wb;
                if (!w.empty()) wb.resize(n);
                for (size_t b = 0; b < B; ++b)
                {
                    for (size_t k = 0; k < n; ++k) idx[k] = bounded(rng, n);

                    for (size_t k = 0; k < n; ++k)
                    {
                        yb[k] = y[idx[k]];
                        if (!w.empty()) wb[k] = w[idx[k]];
                        for (size_t j = 0; j < p; ++j) Xb(k, j) = X(idx[k], j);
                    }
                    try
                    {
                        const auto bb = model_type::fit(Xb, yb, wb, lambda, has_intercept).beta;
                        bool ok = bb.size() == p;
                        for (size_t j = 0; ok && j < p; ++j)
                        {
                            ok = std::isfinite(bb[j]);
                        }
                        for (size_t j = 0; j < p; ++j)
                        {
                            if (ok) pool[j].emplace_back(bb[j]);
                            else { pool[j].emplace_back(std::numeric_limits<T>::quiet_NaN()); ++r.failed; }
                        }
                    }
                    catch (const std::exception&)
                    {
                        for (size_t j = 0; j < p; ++j)
                        {
                            pool[j].emplace_back(std::numeric_limits<T>::quiet_NaN());
                            ++r.failed;
                        }
                    }
                }

                for (size_t j = 0; j < p; ++j)
                {
                    r.replicates[j] = std::move(pool[j]);
                    const auto& rep = r.replicates[j];
                    std::vector<T> v;
                    v.reserve(rep.size());
                    for (T x : rep)
                    {
                        if (std::isfinite(x)) { v.push_back(x); }
                    }
                    if (v.size() < 2) continue;

                    T m = T(0), m2 = T(0);
                    for (size_t i = 0; i < v.size(); ++i)
                    {
                        const T d = v[i] - m;
                        m += d / T(i + 1);
                        m2 += d * (v[i] - m);
                    }
                    const T sd = std::sqrt(m2 / T(v.size() - 1));
                    r.sd[j] = sd;
                    r.mcse[j] = sd / std::sqrt(T(v.size()));
                    r.bias[j] = m - r.beta_hat[j];

                    std::sort(v.begin(), v.end());
                    const T lo = quantile(v, alpha / T(2));
                    const T hi = quantile(v, T(1) - alpha / T(2));
                    r.ci[j] = { lo, hi };
                    r.basic_ci[j] = { T(2) * r.beta_hat[j] - hi, T(2) * r.beta_hat[j] - lo };
                }
                return r;
            }

            static size_t bounded(lib::gen_xoshiro256pp<uint64_t>& rng, size_t m)
            {
                return static_cast<size_t>(lib::mulhi64(rng.get_number(), static_cast<uint64_t>(m)));
            }

        private:
            static T quantile(const std::vector<T>& s, T q)
            {
                if (s.empty()) return std::numeric_limits<T>::quiet_NaN();
                if (std::isnan(q)) return std::numeric_limits<T>::quiet_NaN();
                q = std::clamp(q, T(0), T(1));
                const T idx = q * T(s.size() - 1);
                const size_t i = static_cast<size_t>(idx);
                if (i >= s.size() - 1) return s.back();
                const T f = idx - T(i);
                return s[i] * (T(1) - f) + s[i + 1] * f;
            }
        };
    }
}