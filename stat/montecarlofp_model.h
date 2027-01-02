#pragma once

/* model */

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>
#include "tools.h"
#include "xoshiro256pp.h"

namespace lib
{
    namespace math
    {
        template <lib::is_float_point T = double>
        struct mc_config
        {
            size_t steps{ 1 };
            T maturity{ T(1) };
            T discount{ T(1) };
            T z{ T(1.96) };
            bool antithetic{ false };
            size_t warmup{ 0 };
        };

        template <lib::is_float_point T = double>
        struct mc_model
        {
            virtual ~mc_model() = default;
            virtual T x0() const = 0;
            virtual T step(T x, T dt, T u1, T u2) const = 0;
        };

        // (terminal, path_mean)
        template <lib::is_float_point T = double>
        struct mc_payoff
        {
            virtual ~mc_payoff() = default;
            virtual T operator()(T terminal, T path_mean) const = 0;
        };

        // Single-path kernel
        template <lib::is_float_point T = double, class Model>
        inline T eval_path_one(const Model& mdl, T dt, std::size_t steps, std::size_t warmup,
            lib::gen_xoshiro256pp<uint64_t>& rng, std::vector<T>& scratch)
        {
            const std::size_t n = steps + 1;
            if (scratch.size() < n) { scratch.resize(n); }

            T x = mdl.x0();
            T sum = T(0);
            T cnt = T(0);
            scratch[0] = x;

            for (std::size_t k = 1; k <= steps; ++k)
            {
                const T u1 = static_cast<T>(rng.uniform01());
                const T u2 = static_cast<T>(rng.uniform01());
                x = mdl.step(x, dt, u1, u2);
                scratch[k] = x;
                if (k > warmup) { sum += x; cnt += T(1); }
            }
            return (cnt > T(0)) ? sum / cnt : scratch[steps];
        }

        template <lib::is_float_point T = double, class Model, class Payoff>
        inline T eval_path(const Model& mdl, const Payoff& pay,
            const mc_config<T>& cfg, lib::gen_xoshiro256pp<uint64_t>& rng, std::vector<T>& scratch)
        {
            const std::size_t steps = cfg.steps ? cfg.steps : 1;

            const std::size_t warmup = (cfg.warmup < steps) ? cfg.warmup : steps - 1;
            const T dt = cfg.maturity / static_cast<T>(steps);

            if (!cfg.antithetic)
            {
                const T mean_path = eval_path_one(mdl, dt, steps, warmup, rng, scratch);
                return cfg.discount * pay(scratch[steps], mean_path);
            }
            const std::size_t n = steps + 1;
            if (scratch.size() < n) { scratch.resize(n); }

            T s1 = mdl.x0();
            T s2 = mdl.x0();
            T sum1 = T(0), sum2 = T(0);
            T cnt = T(0);
            scratch[0] = s1;

            for (std::size_t k = 1; k <= steps; ++k)
            {
                const T u1 = static_cast<T>(rng.uniform01());
                const T u2 = static_cast<T>(rng.uniform01());
                s1 = mdl.step(s1, dt, u1, u2);
                s2 = mdl.step(s2, dt, T(1) - u1, T(1) - u2);

                scratch[k] = s1;
                if (k > warmup)
                {
                    sum1 += s1; sum2 += s2;
                    cnt += T(1);
                }
            }
            const T m1 = (cnt > T(0)) ? sum1 / cnt : s1;
            const T m2 = (cnt > T(0)) ? sum2 / cnt : s2;
            const T v1 = cfg.discount * pay(scratch[steps], m1);
            const T v2 = cfg.discount * pay(s2, m2);
            return (v1 + v2) / T(2);
        }

        // ---- GBM: dS = (r-q)S dt + sigma S dW ----
        template <lib::is_float_point T = double>
        class gbm_model final : public mc_model<T>
        {
        public:
            T s0{}, r{}, q{}, vol{};

            gbm_model(T s0_, T r_, T q_, T vol_) : s0(s0_), r(r_), q(q_), vol(vol_)
            {
                if (!(s0 > T(0)) || !(vol > T(0)))
                {
                    throw std::invalid_argument("gbm_model: s0 and vol must be > 0");
                }
            }

            T x0() const override { return s0; }

            T step(T x, T dt, T u1, T u2) const override
            {
                if (!(u1 > T(0))) { u1 = std::numeric_limits<T>::min(); }

                static constexpr T PI = static_cast<T>(3.14159265358979323846);
                const T z = std::sqrt(T(-2) * std::log(u1)) * std::cos(T(2) * PI * u2);

                return x * std::exp((r - q - vol * vol / T(2)) * dt
                    + vol * std::sqrt(dt) * z);
            }
        };

        template <lib::is_float_point T = double>
        class terminal_payoff final : public mc_payoff<T>
        {
        public:
            enum class kind { call, put };
            T strike{};
            kind side{ kind::call };

            explicit terminal_payoff(T k, kind kd = kind::call) : strike(k), side(kd)
            {
                if (!(k > T(0)))
                {
                    throw std::invalid_argument("terminal_payoff: strike must be > 0");
                }
            }

            T operator()(T terminal, T) const override
            {
                return side == kind::call
                    ? std::max(terminal - strike, T(0))
                    : std::max(strike - terminal, T(0));
            }
        };

        template <lib::is_float_point T = double>
        class asian_payoff final : public mc_payoff<T>
        {
        public:
            T strike{};
            explicit asian_payoff(T k) : strike(k)
            {
                if (!(k > T(0)))
                {
                    throw std::invalid_argument("asian_payoff: strike must be > 0");
                }
            }

            T operator()(T, T path_mean) const override
            {
                return std::max(path_mean - strike, T(0));
            }
        };

        template <lib::is_float_point T = double>
        struct mc_estimate
        {
            T price{ T(0) };
            T se{ T(0) };
            size_t n{ 0 };

            T half_width(T z = T(1.96)) const { return z * se; }
            T rel_half_width(T z = T(1.96)) const
            {
                return price == T(0) ? std::numeric_limits<T>::infinity()
                    : half_width(z) / std::fabs(price);
            }
            bool converged(T rel_eps, T abs_eps = T(1e-8), T z = T(1.96)) const
            {
                return n > 1 && half_width(z) <= rel_eps * std::fabs(price) + abs_eps;
            }
        };
    }
}