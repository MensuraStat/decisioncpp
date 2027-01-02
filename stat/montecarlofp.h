#pragma once

// montecarlofp.h -- Monte Carlo engine (serial)
//   Holds the RNG, manages batches, handles Welford / M2 merging; knows nothing about any specific model.
//   The old Fn trio is untouched. Model overloads call montecarlofp_model.h's free eval_path (5-arg),
//    and the model run_until is a real adaptive loop.

#include <cstdint>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <algorithm>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>
#include "xoshiro256pp.h"
#include "welford.h"
#include "tools.h"
#include "montecarlofp_model.h"

namespace lib
{
    namespace math
    {
        template <lib::is_float_point T = double>
        struct mcfp_result
        {
            T price;
            T se;
            T ci_low;
            T ci_high;
            size_t paths;
            T elapsed_ms;
            bool converged = false;
            T m2 = T(0);   // exact centered sum of squares; se is derived FROM this
        };

        template <lib::is_float_point T = double>
        class montecarlofp
        {
        public:
            explicit montecarlofp(uint64_t s = lib::seed()) : rng_(s == 0 ? lib::seed() : s) {}

            void rng_reseed(uint64_t s) { rng_.reseed(s == 0 ? lib::seed() : s); }
            uint64_t rng_state() const { return rng_.state(); }

            // ===================== old Fn trio: unchanged =====================
            template <class Fn>
                requires std::invocable<Fn&, lib::gen_xoshiro256pp<uint64_t>&>
            mcfp_result<T> run(size_t paths, Fn&& path, T z = T(1.96))
            {
                if (paths == 0) { throw std::invalid_argument("mc run: paths must be > 0"); }
                const auto t0 = std::chrono::high_resolution_clock::now();

                welford<T> welf;
                std::decay_t<Fn> fn(std::forward<Fn>(path));
                for (size_t i = 0; i < paths; ++i)
                {
                    T v = fn(rng_);
                    lib::check_isinf_or_isnan(v);
                    welf.incoming(v);
                }

                const T m2 = (paths < 2) ? T(0)
                    : welf.variance_result() * static_cast<T>(paths - 1);
                return finish(welf.mean_result(), m2, paths, elapsed_ms_since(t0), z, false);
            }

            template <class Fn>
                requires std::invocable<Fn&, lib::gen_xoshiro256pp<uint64_t>&>
            mcfp_result<T> run_many(size_t batches, size_t per_batch, Fn&& path, T z = T(1.96))
            {
                if (batches == 0 || per_batch == 0)
                {
                    throw std::invalid_argument("mc run_many: batches/per_batch must be > 0");
                }
                const auto t0 = std::chrono::high_resolution_clock::now();

                size_t n = 0;
                T mean = T(0);
                T m2 = T(0);
                std::decay_t<Fn> fn(std::forward<Fn>(path));

                for (size_t b = 0; b < batches; ++b)
                {
                    welford<T> w;
                    for (size_t i = 0; i < per_batch; ++i)
                    {
                        T v = fn(rng_);
                        lib::check_isinf_or_isnan(v);
                        w.incoming(v);
                    }

                    const size_t nb = per_batch;
                    const T mb = w.mean_result();
                    const T m2b = (nb < 2) ? T(0) : w.variance_result() * static_cast<T>(nb - 1);

                    if (n == 0)
                    {
                        n = nb; mean = mb; m2 = m2b;
                    }
                    else
                    {
                        const T wA = static_cast<T>(n);
                        const T wB = static_cast<T>(nb);
                        const T wN = static_cast<T>(n + nb);
                        const T delta = mb - mean;
                        m2 = m2 + m2b + delta * delta * wA * wB / wN;
                        mean = mean + delta * wB / wN;
                        n += nb;
                    }
                }

                return finish(mean, m2, n, elapsed_ms_since(t0), z, false);
            }

            template <class Fn>
                requires std::invocable<Fn&, lib::gen_xoshiro256pp<uint64_t>&>
            mcfp_result<T> run_until(T rel_eps, size_t min_paths, size_t chunk,
                Fn&& path, T z = T(1.96), size_t max_paths = 10'000'000, T abs_eps = T(1e-8))
            {
                if (!(rel_eps > T(0)) || chunk == 0)
                {
                    throw std::invalid_argument("mc run_until: rel_eps>0 && chunk>0 required");
                }
                if (max_paths == 0 || min_paths > max_paths)
                {
                    throw std::invalid_argument("mc run_until: need max_paths > 0 and min_paths <= max_paths");
                }
                const auto t0 = std::chrono::high_resolution_clock::now();
                std::decay_t<Fn> fn(std::forward<Fn>(path));

                size_t n = 0;
                T mean = T(0);
                T m2 = T(0);
                T price = T(0);
                T se = T(0);
                size_t take{ 0 };
                do
                {
                    take = std::min(chunk, max_paths - n);
                    if (take == 0) { break; }
                    welford<T> w;
                    for (size_t i = 0; i < take; ++i)
                    {
                        T v = fn(rng_);
                        lib::check_isinf_or_isnan(v);
                        w.incoming(v);
                    }

                    const size_t nb = take;
                    const T mb = w.mean_result();
                    const T m2b = (nb < 2) ? T(0) : w.variance_result() * static_cast<T>(nb - 1);

                    if (n == 0)
                    {
                        n = nb; mean = mb; m2 = m2b;
                    }
                    else
                    {
                        const T wA = static_cast<T>(n);
                        const T wB = static_cast<T>(nb);
                        const T wN = static_cast<T>(n + nb);
                        const T delta = mb - mean;
                        m2 = m2 + m2b + delta * delta * wA * wB / wN;
                        mean = mean + delta * wB / wN;
                        n += nb;
                    }

                    price = mean;
                    se = (n > 1)
                        ? std::sqrt(m2 / (static_cast<T>(n) - T(1)) / static_cast<T>(n)) : std::numeric_limits<T>::infinity();
                } while (n < min_paths || !(z * se <= rel_eps * std::fabs(price) + abs_eps || take == 0));

                const bool conv = n >= min_paths && take != 0 &&
                    z * se <= rel_eps * std::fabs(price) + abs_eps;
                return finish(mean, m2, n, elapsed_ms_since(t0), z, conv);
            }

            // ===================== model overloads =====================
            template <class Model, class Payoff>
                requires std::is_base_of_v<mc_model<T>, Model>&&
            std::is_base_of_v<mc_payoff<T>, Payoff>
                mcfp_result<T> run(size_t paths, const Model& mdl, const Payoff& pay,
                    const mc_config<T>& cfg = {})
            {
                if (paths == 0) { throw std::invalid_argument("mc run: paths must be > 0"); }
                const auto t0 = std::chrono::high_resolution_clock::now();

                welford<T> welf;
                std::vector<T> path(cfg.steps ? cfg.steps + 1 : 2);
                for (size_t i = 0; i < paths; ++i)
                {
                    T v = lib::math::eval_path(mdl, pay, cfg, rng_, path);
                    lib::check_isinf_or_isnan(v);
                    welf.incoming(v);
                }

                const T m2 = (paths < 2) ? T(0)
                    : welf.variance_result() * static_cast<T>(paths - 1);
                return finish(welf.mean_result(), m2, paths, elapsed_ms_since(t0), cfg.z, false);
            }

            template <class Model, class Payoff>
                requires std::is_base_of_v<mc_model<T>, Model>&&
            std::is_base_of_v<mc_payoff<T>, Payoff>
                mcfp_result<T> run_many(size_t batches, size_t per_batch,
                    const Model& mdl, const Payoff& pay, const mc_config<T>& cfg = {})
            {
                if (batches == 0 || per_batch == 0)
                {
                    throw std::invalid_argument("mc run_many: batches/per_batch must be > 0");
                }
                return run(batches * per_batch, mdl, pay, cfg);
            }
            /// Real adaptive loop, same Chan accumulation as the Fn version
            template <class Model, class Payoff>
                requires std::is_base_of_v<mc_model<T>, Model>&&
            std::is_base_of_v<mc_payoff<T>, Payoff>
                mcfp_result<T> run_until(T rel_eps, size_t min_paths, size_t chunk,
                    const Model& mdl, const Payoff& pay, const mc_config<T>& cfg = {},
                    size_t max_paths = 10'000'000, T abs_eps = T(1e-8))
            {
                if (!(rel_eps > T(0)) || chunk == 0)
                {
                    throw std::invalid_argument("mc run_until: rel_eps>0 && chunk>0 required");
                }
                if (max_paths == 0 || min_paths > max_paths)
                {
                    throw std::invalid_argument("mc run_until: need max_paths > 0 and min_paths <= max_paths");
                }

                const auto t0 = std::chrono::high_resolution_clock::now();
                std::vector<T> path(cfg.steps ? cfg.steps + 1 : 2);

                size_t n = 0;
                T mean = T(0);
                T m2 = T(0);
                T price = T(0);
                T se = T(0);
                size_t take = 0;
                do
                {
                    take = std::min(chunk, max_paths - n);
                    if (take == 0) { break; }
                    welford<T> w;
                    for (size_t i = 0; i < take; ++i)
                    {
                        T v = lib::math::eval_path(mdl, pay, cfg, rng_, path);
                        lib::check_isinf_or_isnan(v);
                        w.incoming(v);
                    }

                    const size_t nb = take;
                    const T mb = w.mean_result();
                    const T m2b = (nb < 2) ? T(0) : w.variance_result() * static_cast<T>(nb - 1);
                    if (n == 0)
                    {
                        n = nb; mean = mb; m2 = m2b;
                    }
                    else
                    {
                        const T wA = static_cast<T>(n);
                        const T wB = static_cast<T>(nb);
                        const T wN = static_cast<T>(n + nb);
                        const T delta = mb - mean;
                        m2 = m2 + m2b + delta * delta * wA * wB / wN;
                        mean = mean + delta * wB / wN;
                        n += nb;
                    }
                    price = mean;
                    se = (n > 1)
                         ? std::sqrt(m2 / (static_cast<T>(n) - T(1)) / static_cast<T>(n))
                         : std::numeric_limits<T>::infinity();
                } while (n < min_paths || !(cfg.z * se <= rel_eps * std::fabs(price) + abs_eps || take == 0));

                const bool conv = n >= min_paths && take != 0 &&
                    cfg.z * se <= rel_eps * std::fabs(price) + abs_eps;
                return finish(mean, m2, n, elapsed_ms_since(t0), cfg.z, conv);
            }

        private:
            // NOTE: the old private 4-arg eval_path is gone on purpose — it shadowed
            // lib::math::eval_path and dropped cfg.antithetic / cfg.warmup.

            mcfp_result<T> finish(T mean, T m2, size_t n, T ms, T z, bool conv) const
            {
                const T var = (n > 1) ? m2 / static_cast<T>(n - 1) : T(0);
                const T se = (n > 1) ? std::sqrt(var / static_cast<T>(n))
                    : std::numeric_limits<T>::infinity(); 
                return { mean, se, mean - z * se, mean + z * se, n, ms, conv, m2 };
            }

            template <class Clock>
            static T elapsed_ms_since(const std::chrono::time_point<Clock>& t0)
            {
                const auto t1 = Clock::now();
                return static_cast<T>(
                    std::chrono::duration_cast<std::chrono::duration<T, std::milli>>(t1 - t0).count());
            }

            lib::gen_xoshiro256pp<uint64_t> rng_;
        };
    }
}