#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include "thread_runner.h"
#include "montecarlofp.h"
#include "montecarlofp_model.h"
#include "tools.h"
#include "xoshiro256pp.h"
#include "tile.h"

// montecarlofp_par.h -- parallel Monte Carlo engine
//   Chunk water-level: paths split into fixed-size chunks, workers atomically claim
//   (blk, len); seed_for(base, i) anchors each GLOBAL index i (tile.h), so W
//   changes only the claim width, never a seed or the reduction order.
//   thread_runner contract (see thread_runner.h):
//     - submit() auto-registers the batch on the CALLING thread (thread_local seq range)
//     - one submit batch pairs with one wait_all() on the SAME thread
//     - wait_all() rethrows the first task exception (no manual error flags needed)
//    - reduce(cache) is the main reduction: summary<T> (n, mean, m2) in strict
//      global-index order. No per-block welford slots on the run path.
//      struct acc / static acc merge() are RETAINED below as the
//      independent-experiment moment path only (see tile.h); run()/run_impl()
//      never call them.
//   - submit + wait_all are the only batch primitives (no begin_batch / wait_all(bid)).
//   - run_until rotates the round seed and reports real elapsed time.
//    - run_until_impl accumulates ROUND moments inline with the same identity as
//     summary::merge; those are rounds of ONE experiment, so tile.h @warning
//     does not endorse it as a reduction path -- it is the adaptive loop's own
//     accumulation, with m2 carried exactly from each run_impl result.
//   - the seed anchor is seed_for(base, i) per GLOBAL index, never per block
//     or worker.
//   - run_until's inner chunking depends on LOGICAL ROUNDS only, NEVER on
//     pool_size(). rseed = base ^ mix64(round+1) is a round BASE, not a block
//     seed: run_impl derives each global index via spawn(base, lo+j), so W
//     never re-numbers anything. NOTE the two meanings of "chunk" differ:
//     run()'s chunk is pure scheduling (not in the reproduction key), while
//     run_until's chunk is the ADAPTIVE ROUND LENGTH and changes rseed rotation
//     and the stopping point. REPRODUCTION KEY = (seed, paths) for run();
//     (seed, paths, chunk, min_paths, rel_eps, abs_eps, z) for run_until(),
//     for a fixed payoff / model / cfg.
//   Reproducibility: bit-level identity covers price / se / ci / paths /
//     converged / m2.
//      elapsed_ms (mcfp_result::elapsed_ms) is wall-clock and informational only.
//   Seed: explicit 0 draws a fresh lib::seed() stream (library-wide convention);
//     seed_ is therefore always non-zero. override_seed = 0 on run()/run_impl()
//     is a SENTINEL ("use seed_"), not a seed value -- declared, not implied.
//     run_until_impl passes rseed = base ^ mix64(round+1) on that slot; rseed == 0
//     would break the round rotation (2^-64 edge, not enforced).

namespace lib
{
    namespace threadpool
    {
        using lib::math::mcfp_result;

        template <lib::is_float_point T = double>
        class montecarlofp
        {
        public:
            static constexpr std::size_t default_chunk = 4096;

            explicit montecarlofp(std::size_t n = std::thread::hardware_concurrency(), uint64_t seed_arg = lib::seed())
                : work_(n == 0 ? 1 : n), seed_(seed_arg == 0 ? lib::seed() : seed_arg) 
            {
                work_.start();
            }

            ~montecarlofp() = default;   // thread_runner::~thread_runner() already calls kill()
            montecarlofp(const montecarlofp&) = delete;
            montecarlofp& operator=(const montecarlofp&) = delete;

            void rng_reseed(std::uint64_t s) { seed_.store(s == 0 ? lib::seed() : s); }
            std::size_t pool_size() const { return work_.pool_size(); }

            // ---------------- Fn version ----------------
            template <class Fn>
                requires std::invocable<Fn&, lib::gen_xoshiro256pp<uint64_t>&>&&
            std::copy_constructible<std::decay_t<Fn>>
                mcfp_result<T> run(std::size_t paths, Fn&& f, T z = T(1.96),
                    std::uint64_t override_seed = 0,
                    std::size_t chunk = default_chunk)
            {
                if (paths == 0) { throw std::invalid_argument("mc run: paths must be > 0"); }
                if (chunk == 0) { throw std::invalid_argument("mc run: chunk must be > 0"); }

                const std::uint64_t base = override_seed ? override_seed : seed_.load();
                const std::size_t nblk = (paths + chunk - 1) / chunk;
                const std::size_t W = std::max<std::size_t>(1, std::min(work_.pool_size(), nblk));

                std::vector<T> cache(paths);
                std::atomic<std::size_t> next{ 0 };
                const auto t0 = std::chrono::high_resolution_clock::now();

                // @note Contract: each worker owns one copy of the callable; the
                // caller's object is never touched. State shared inside Fn itself
                // (e.g. a std::shared_ptr member) still needs user-side sync.
                std::decay_t<Fn> fn(std::forward<Fn>(f));
                for (std::size_t i = 0; i < W; ++i)
                {
                    work_.submit([&, fn]() mutable
                        {
                            for (;;)
                            {
                                const std::size_t blk = next.fetch_add(1);
                                if (blk >= nblk) { break; }
                                const std::size_t lo = blk * chunk;
                                const std::size_t len = std::min(chunk, paths - lo);
                               
                                for (std::size_t j = 0; j < len; ++j)
                                {
                                    auto rng = lib::spawn(base, lo + j);
                                    T v = fn(rng);
                                    lib::check_isinf_or_isnan(v);
                                    cache[lo + j] = v;
                                }
                            }
                        }
                    );
                }
                work_.wait_all();   // rethrows worker exceptions; no half-baked result

                const lib::summary<T> a = lib::reduce(cache);
                return finish(a.mean, a.m2, a.n, elapsed_ms_since(t0), z, false);
            }

            // ---- Fn version: remaining two of the trio (same kernel as model) ----
            template <class Fn>
                requires std::invocable<Fn&, lib::gen_xoshiro256pp<uint64_t>&>&&
            std::copy_constructible<std::decay_t<Fn>>
                mcfp_result<T> run_many(std::size_t batches, std::size_t per_batch,
                    Fn&& f, T z = T(1.96))
            {
                if (batches == 0 || per_batch == 0)
                {
                    throw std::invalid_argument("mc run_many: batches/per_batch must be > 0");
                }
                std::decay_t<Fn> fn(std::forward<Fn>(f));
                return run_impl(batches * per_batch, per_batch, 0, z,
                    [fn](auto& rng, auto&) mutable { return fn(rng); });
            }

            template <class Fn>
                requires std::invocable<Fn&, lib::gen_xoshiro256pp<uint64_t>&>&&
            std::copy_constructible<std::decay_t<Fn>>
                mcfp_result<T> run_until(T rel_eps, std::size_t min_paths, std::size_t chunk,
                    Fn&& f, T z = T(1.96), std::size_t max_paths = 10'000'000,
                    T abs_eps = T(1e-8))
            {
                if (!(rel_eps > T(0)) || chunk == 0 || max_paths == 0 || min_paths > max_paths)
                {
                    throw std::invalid_argument("mc run_until: bad arguments");
                }
                std::decay_t<Fn> fn(std::forward<Fn>(f));
                return run_until_impl(rel_eps, min_paths, chunk, max_paths, abs_eps, z,
                    [fn](auto& rng, auto&) mutable { return fn(rng); });
            }

            // ---------------- model version ----------------
            template <class Model, class Payoff>
                requires std::is_base_of_v<lib::math::mc_model<T>, Model>&&
            std::is_base_of_v<lib::math::mc_payoff<T>, Payoff>
                mcfp_result<T> run(std::size_t paths, const Model& mdl, const Payoff& pay,
                    const lib::math::mc_config<T>& cfg = {},
                    std::uint64_t override_seed = 0,
                    std::size_t chunk = default_chunk)
            {
                const lib::math::mc_config<T> c = cfg;
                return run_impl(paths, chunk, override_seed, c.z,
                    [&](auto& rng, auto& scratch) { return lib::math::eval_path(mdl, pay, c, rng, scratch); });
            }

            template <class Model, class Payoff>
                requires std::is_base_of_v<lib::math::mc_model<T>, Model>&&
            std::is_base_of_v<lib::math::mc_payoff<T>, Payoff>
                mcfp_result<T> run_many(std::size_t batches, std::size_t per_batch,
                    const Model& mdl, const Payoff& pay,
                    const lib::math::mc_config<T>& cfg = {})
            {
                if (batches == 0 || per_batch == 0)
                {
                    throw std::invalid_argument("mc run_many: batches/per_batch must be > 0");
                }
                const lib::math::mc_config<T> c = cfg;
                return run_impl(batches * per_batch, per_batch, 0, c.z,
                    [&](auto& rng, auto& scratch) { return lib::math::eval_path(mdl, pay, c, rng, scratch); });
            }

            template <class Model, class Payoff>
                requires std::is_base_of_v<lib::math::mc_model<T>, Model>&&
            std::is_base_of_v<lib::math::mc_payoff<T>, Payoff>
                mcfp_result<T> run_until(T rel_eps, std::size_t min_paths, std::size_t chunk,
                    const Model& mdl, const Payoff& pay,
                    const lib::math::mc_config<T>& cfg = {},
                    std::size_t max_paths = 10'000'000, T abs_eps = T(1e-8))
            {
                if (!(rel_eps > T(0)) || chunk == 0 || max_paths == 0 || min_paths > max_paths)
                {
                    throw std::invalid_argument("mc run_until: bad arguments");
                }
                const lib::math::mc_config<T> c = cfg;
                return run_until_impl(rel_eps, min_paths, chunk, max_paths, abs_eps, c.z,
                    [&](auto& rng, auto& scratch) { return lib::math::eval_path(mdl, pay, c, rng, scratch); });
            }

        private:
            struct acc
            {
                std::size_t n = 0;
                T mean = T(0);
                T m2 = T(0);
            };

            template <class Path>
                requires std::copy_constructible<std::decay_t<Path>>
            mcfp_result<T> run_impl(std::size_t paths, std::size_t chunk, std::uint64_t override_seed,
                T z, Path&& path)
            {
                if (paths == 0) { throw std::invalid_argument("mc: paths must be > 0"); }
                if (chunk == 0) { throw std::invalid_argument("mc: chunk must be > 0"); }
                if (work_.pool_size() == 0) { throw std::runtime_error("mc: thread pool is stopped"); }
                const std::uint64_t base = override_seed ? override_seed : seed_.load();
                const std::size_t nblk = (paths + chunk - 1) / chunk;
                const std::size_t W = std::max<std::size_t>(1, std::min(work_.pool_size(), nblk));
                std::vector<T> cache(paths);
                std::atomic<std::size_t> next{ 0 };
                const auto t0 = std::chrono::high_resolution_clock::now();

                // One callable copy per worker (same contract as the Fn run() above).
                // Model lambdas only hold references to read-only mdl/pay/cfg, so this
                // changes ownership, not a single numeric result.
                std::decay_t<Path> p(std::forward<Path>(path));
                for (std::size_t i = 0; i < W; ++i)
                {
                    work_.submit([&, p]() mutable
                        {
                            std::vector<T> scratch(2);
                            for (;;)
                            {
                                const std::size_t blk = next.fetch_add(1);
                                if (blk >= nblk) { break; }
                                const std::size_t lo = blk * chunk;
                                const std::size_t len = std::min(chunk, paths - lo);
                             
                                for (std::size_t j = 0; j < len; ++j)
                                {
                                    auto rng = lib::spawn(base, lo + j);
                                    T v = p(rng, scratch);
                                    lib::check_isinf_or_isnan(v);
                                    cache[lo + j] = v;
                                }
                            }
                        }
                    );
                }
                work_.wait_all();

                const lib::summary<T> a = lib::reduce(cache);
                return finish(a.mean, a.m2, a.n, elapsed_ms_since(t0), z, false);
            }

            template <class Path>
            mcfp_result<T> run_until_impl(T rel_eps, std::size_t min_paths, std::size_t chunk,
                std::size_t max_paths, T abs_eps, T z, Path&& path)
            {
                const auto t0 = std::chrono::high_resolution_clock::now();
                if (work_.pool_size() == 0) { throw std::runtime_error("mc: thread pool is stopped"); }
                const std::uint64_t base = seed_.load();

                std::size_t done = 0;
                std::size_t round = 0;
                T mean = T(0);
                T m2 = T(0);
                bool converged = false;

                while (done < max_paths)
                {
                    const std::size_t take = std::min(chunk, max_paths - done);
                    const std::uint64_t rseed = base ^ lib::mix64(static_cast<std::uint64_t>(round) + 1);
                    ++round;

                    // take is already ONE logical round; do NOT re-split by W.
                    // W then only decides (in run_impl) how many workers compete for
                    // the single block -- nblk=1 means exactly one worker, so
                    // run_until is serial across rounds but bit-identical for all W.
                    const std::size_t inner_chunk = take;
                    const auto one = run_impl(take, inner_chunk, rseed, z, path);

                    const std::size_t nb = one.paths;
                    const T mb = one.price;
                    const T m2b = one.m2;   // exact, never back-derived from se

                    if (done == 0)
                    {
                        mean = mb; m2 = m2b;
                    }
                    else
                    {
                        const T wA = static_cast<T>(done);
                        const T wB = static_cast<T>(nb);
                        const T wN = static_cast<T>(done + nb);
                        const T d = mb - mean;
                        m2 = m2 + m2b + d * d * wA * wB / wN;
                        mean = mean + d * wB / wN;
                    }
                    done += nb;

                    if (done >= min_paths)
                    {
                        const T se = (done > 1)
                            ? std::sqrt(m2 / static_cast<T>(done - 1) / static_cast<T>(done))
                            : std::numeric_limits<T>::infinity();
                        if (z * se <= rel_eps * std::fabs(mean) + abs_eps)
                        {
                            converged = true;
                            break;
                        }
                    }
                }
                return finish(mean, m2, done, elapsed_ms_since(t0), z, converged);
            }

            static acc merge(const std::vector<lib::math::welford<T>>& partials)
            {
                acc a;
                for (const auto& w : partials)
                {
                    const std::size_t nb = static_cast<std::size_t>(w.count_result());
                    if (nb == 0) { continue; }
                    const T mb = w.mean_result();
                    const T m2b = (nb < 2) ? T(0) : w.variance_result() * static_cast<T>(nb - 1);
                    if (a.n == 0)
                    {
                        a.n = nb; a.mean = mb; a.m2 = m2b;
                    }
                    else
                    {
                        const T wA = static_cast<T>(a.n);
                        const T wB = static_cast<T>(nb);
                        const T wN = wA + wB;
                        const T d = mb - a.mean;
                        a.m2 = a.m2 + m2b + d * d * wA * wB / wN;
                        a.mean = a.mean + d * wB / wN;
                        a.n += nb;
                    }
                }
                return a;
            }

            static mcfp_result<T> finish(T mean, T m2, std::size_t n, T ms, T z, bool conv)
            {
                const T var = (n > 1) ? m2 / static_cast<T>(n - 1) : T(0);
                const T se = (n > 1) ? std::sqrt(var / static_cast<T>(n))
                    : std::numeric_limits<T>::infinity();
                return { mean, se, mean - z * se, mean + z * se, n, ms, conv , m2 };
            }

            template <class Clock>
            static T elapsed_ms_since(const std::chrono::time_point<Clock>& t0)
            {
                return static_cast<T>(std::chrono::duration_cast<std::chrono::duration<T, std::milli>>(
                    Clock::now() - t0).count());
            }

            thread_runner work_;
            std::atomic<std::uint64_t> seed_;
        };
    }
}