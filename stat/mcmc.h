#pragma once

#include <span>
#include <cstdint>
#include <vector>
#include <cmath>
#include <limits>
#include <algorithm>
#include <stdexcept>
#include <utility>
#include "tools.h"
#include "xoshiro256pp.h"
#include "normal.h"
#include "welford.h"

namespace lib
{
    namespace math
    {
        template <lib::is_float_point T = double>
        struct mcmcconfig
        {
            size_t n_iter = 20000;
            size_t burn_in = 200;
            size_t thin = 20;
            T sigma = 1.0;
            uint64_t seed = 0;
        };

        template <lib::is_float_point T = double>
        struct mcmc_result
        {
            std::vector<T> flat;
            size_t n_rows = 0;
            size_t dim_ = 0;
            T      accept_rate = T(0);
            uint64_t n_accepted = 0;
            uint64_t n_accepted_post = 0;

            std::span<const T> get_all_ref() const noexcept { return { flat.data(), flat.size() }; }
            size_t size()  const noexcept { return n_rows; }
            size_t dim()   const noexcept { return dim_; }
            bool   empty() const noexcept { return flat.empty(); }
            T at(size_t r, size_t d) const
            {
                if (d >= dim_ || r >= n_rows)
                {
                    throw std::out_of_range("mcmc_result::at: index out of range");
                }
                return flat[r * dim_ + d];
            }
            std::vector<T> axis(size_t d) const
            {
                std::vector<T> v; v.reserve(n_rows);
                for (size_t r = 0; r < n_rows; ++r) { v.push_back(flat[r * dim_ + d]); }
                return v;
            }
        };

        template <lib::is_float_point T = double>
        class mcmc
        {
            mcmcconfig<T> cfg_;
            uint64_t seed_;
            lib::gen_xoshiro256pp<uint64_t> rng_;

        public:
            explicit mcmc(const mcmcconfig<T>& fig)
                : cfg_(fig)
                , seed_(fig.seed == 0 ? lib::seed() : fig.seed)
                , rng_(seed_)
            {
                if (!(cfg_.sigma > 0) || !std::isfinite(cfg_.sigma))
                {
                    throw std::invalid_argument("error: sigma must be finite and > 0");
                }
                if (cfg_.thin < 1)
                {
                    throw std::invalid_argument("error: thin must be >= 1");
                }
                if (cfg_.burn_in >= cfg_.n_iter)
                {
                    throw std::invalid_argument("error: burn_in must be < n_iter");
                }
            }

            uint64_t seed_observe() const noexcept { return seed_; }

            static auto default_random_walk(T sg)
            {
                lib::math::normal_distribution<T> n(T(0), T(1));
                return [sg, n](const std::vector<T>& x,
                    lib::gen_xoshiro256pp<uint64_t>& rngs,
                    std::vector<T>& out)  mutable
                    {
                        for (size_t i = 0; i < x.size(); ++i)
                        {
                            out[i] = x[i] + sg * n.sample(rngs);
                        }
                    };
            }

            static auto symmetric_logq()
            {
                return [](const std::vector<T>&, const std::vector<T>&) { return T(0); };
            }

            template <class LogPi, class Propose, class LogQ>
            mcmc_result<T> run(LogPi&& log_pi, const std::vector<T>& x0,
                Propose&& propose, LogQ&& log_q)
            {
                if (x0.empty()) { throw std::invalid_argument("mcmc run: x0 must be non-empty"); }
                mcmc_result<T> result;
                result.dim_ = x0.size();
                result.flat.reserve(((cfg_.n_iter - cfg_.burn_in) / cfg_.thin + 1) * x0.size());

                std::vector<T> x = x0;
                std::vector<T> y(x0.size());
                T lp_x = log_pi(x);
                lib::check_isinf_or_isnan(lp_x);

                for (size_t i = 0; i < cfg_.n_iter; ++i)
                {
                    propose(x, rng_, y);
                    const T lp_y = log_pi(y);
                    if (std::isnan(lp_y) || (std::isinf(lp_y) && lp_y > T(0)))
                    {
                        throw std::runtime_error("mcmc: log_pi returned NaN or +Inf");
                    }
                    const T q_xy = log_q(x, y);
                    const T q_yx = log_q(y, x);
                    if (std::isnan(q_xy) || std::isnan(q_yx) ||
                        (std::isinf(q_xy) && q_xy > T(0)) ||
                        (std::isinf(q_yx) && q_yx > T(0)))
                    {
                        throw std::runtime_error("mcmc: log_q returned NaN or +Inf");
                    }
                    const T log_alpha = (lp_y + q_yx) - (lp_x + q_xy);
                    const T u = static_cast<T>(rng_.uniform01());
                    const bool accepted = (u > T(0)) &&
                        (std::log(u) < std::min(T(0), log_alpha));
                    if (accepted)
                    {
                        x.swap(y);
                        lp_x = lp_y;
                        ++result.n_accepted;
                        if (i >= cfg_.burn_in) { ++result.n_accepted_post; }
                    }
                    if (i >= cfg_.burn_in && (i - cfg_.burn_in) % cfg_.thin == 0)
                    {
                        result.flat.insert(result.flat.end(), x.begin(), x.end());
                        ++result.n_rows;
                    }
                }
                const size_t post = cfg_.n_iter - cfg_.burn_in;
                result.accept_rate = post ? T(result.n_accepted_post) / T(post) : T(0);
                return result;
            }

            template <class LogPi>
            mcmc_result<T> run(LogPi&& log_pi, const std::vector<T>& x0)
            {
                return run(std::forward<LogPi>(log_pi), x0,
                    default_random_walk(static_cast<T>(cfg_.sigma)), symmetric_logq());
            }
        };

        template <lib::is_float_point T = double>
        T mean(std::span<const T> s)
        {
            if (s.empty()) { return std::numeric_limits<T>::quiet_NaN(); }
            T acc = T(0);
            for (T v : s) acc += v;
            return acc / static_cast<T>(s.size());
        }

        template <lib::is_float_point T = double>
        T variance(std::span<const T> s)
        {
            const size_t n = s.size();
            if (n < 2) { return std::numeric_limits<T>::quiet_NaN(); }
            T m = mean(s), acc = T(0);
            for (T v : s) { acc += (v - m) * (v - m); }
            return acc / static_cast<T>(n - 1);
        }

        template <lib::is_float_point T = double>
        T autocov(std::span<const T> s, size_t lag)
        {
            const size_t n = s.size();
            if (lag >= n || n < 2) { return T(0); }
            T m = mean(s), acc = T(0);
            for (size_t i = 0; i + lag < n; ++i)
            {
                acc += (s[i] - m) * (s[i + lag] - m);
            }
            return acc / static_cast<T>(n);
        }

        template <lib::is_float_point T = double>
        T lag1_autocorr(std::span<const T> s)
        {
            const size_t n = s.size();
            if (n < 2) { return T(0); }
            T m = mean(s), v = T(0);
            for (T x : s) { v += (x - m) * (x - m); }
            v /= static_cast<T>(n);
            if (v <= T(0)) { return T(0); }
            return autocov(s, 1) / v;
        }

        // Geyer initial POSITIVE sequence only (pairs of consecutive lags);
        // no initial monotone sequence, so noisy autocorrelation can inflate ESS.
        // Declared, not implied; changing this changes every reported ESS/mcse.
        template <lib::is_float_point T = double>
        T ess(std::span<const T> s)
        {
            const size_t n = s.size();
            if (n < 2) return T(0);
            T m = mean(s), v = T(0);
            for (T x : s) v += (x - m) * (x - m);
            v /= static_cast<T>(n);
            if (v <= T(0)) return T(0);

            T rho_sum = T(1);
            for (size_t lag = 1; lag + 1 < n; lag += 2)
            {
                const T rho_odd = autocov(s, lag) / v;
                const T rho_even = autocov(s, lag + 1) / v;
                const T pair = rho_odd + rho_even;
                if (pair <= T(0)) break;
                rho_sum += T(2) * pair;                  // tau = 1 + 2*sum(pairs)
            }
            const T e = static_cast<T>(n) / rho_sum;
            return e < T(0) ? T(0) : e;
        }

        template <lib::is_float_point T = double>
        T rhat(std::span<const std::vector<T>> chains)
        {
            const size_t m = chains.size();
            if (m < 2) throw std::invalid_argument("mcmc: rhat needs at least 2 chains");
            size_t n = 0;
            for (auto& c : chains)
            {
                if (c.size() < 2) { throw std::invalid_argument("mcmc: rhat needs chain length >= 2"); }
                else if (c.size() < n || n == 0) { n = c.size(); }
            }

            std::vector<T> chain_mean(m), chain_var(m);
            T grand = T(0);
            for (size_t j = 0; j < m; ++j)
            {
                chain_mean[j] = mean(std::span<const T>(chains[j].data(), n));
                chain_var[j] = variance(std::span<const T>(chains[j].data(), n));
                grand += chain_mean[j];
            }
            grand /= static_cast<T>(m);

            T B = T(0), W = T(0);
            for (size_t j = 0; j < m; ++j)
            {
                B += (chain_mean[j] - grand) * (chain_mean[j] - grand);
                W += chain_var[j];
            }
            B *= static_cast<T>(n) / static_cast<T>(m - 1);
            W /= static_cast<T>(m);
            if (W <= T(0))
            {
                throw std::logic_error("mcmc: rhat degenerate (within-chain variance is zero)");
            }

            const T var_hat = (T(1) - T(1) / static_cast<T>(n)) * W + B / static_cast<T>(n);
            return std::sqrt(var_hat / W);
        }

        template <lib::is_float_point T = double>
        std::vector<T> ess_all(const mcmc_result<T>& r)
        {
            std::vector<T> out;
            out.reserve(r.dim());
            for (size_t d = 0; d < r.dim(); ++d)
                out.push_back(ess<T>(r.axis(d)));
            return out;
        }
    }
}