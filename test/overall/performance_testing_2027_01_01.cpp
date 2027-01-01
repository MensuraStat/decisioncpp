// ============================================================
// decisioncpp Overall Performance Benchmark
//
// One process covers the whole library: tools/RNG/welford/tile -> distributions
// -> bootstrap -> regression -> Monte Carlo -> parallel generate -> Bayesian/MCMC -> thread_runner.
//
// Same contract as test/per_comparison_test_2026_12_27/perf in the repo:
//   * wall-clock (steady_clock) is INFORMATIONAL ONLY, never asserted;
//   * the ONLY hard assertion is bit-for-bit identity across W for the parallel engines.
//     "faster but one bit changed" is a FAIL.
//   * fixed non-zero seed, min-of-N timed runs + 1 untimed warmup;
//     thread-pool construction is OUTSIDE the timed region.
//
// Build & run:
//   g++ -std=c++20 -O2 -Wall -Wextra -Wpedantic -pthread -I/data/inputs
//       -DPERF_REPS=3 overall_perf.cpp -o overall_perf && ./overall_perf
//   Override PERF_REPS with -DPERF_REPS=N (default 3).
// ============================================================
#include "stat/all.h"          // umbrella header: pulls in all 28 stat/ headers

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <numeric>
#include <span>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#ifndef PERF_REPS
#define PERF_REPS 3
#endif

using T = double;
static constexpr std::uint64_t SEED = 123;      // non-zero => deterministic stream
static constexpr int REPS = PERF_REPS;

// ---------------- Minimal perf harness (inlined, no dependency on repo perf_util.h) ----------------
namespace pf {
    inline int checks = 0;
    inline int fails = 0;
    // Observable side effect: stops -O2 from dead-code-eliminating pure-arithmetic benchmarks
    inline volatile std::uint64_t sink = 0;

    inline void ok(bool c, const char* what) {
        ++checks;
        if (!c) { ++fails; std::printf("  FAIL: %s\n", what); }
    }
    inline bool bitsame_scalar(double a, double b) {
        return std::bit_cast<std::uint64_t>(a) == std::bit_cast<std::uint64_t>(b);
    }
    template <class T_>
    bool bitsame(const std::vector<T_>& a, const std::vector<T_>& b) {
        if (a.size() != b.size()) return false;
        for (std::size_t i = 0; i < a.size(); ++i) {
            if constexpr (sizeof(T_) == 8) {
                if (std::bit_cast<std::uint64_t>(a[i]) != std::bit_cast<std::uint64_t>(b[i])) return false;
            }
            else if constexpr (sizeof(T_) == 4) {
                if (std::bit_cast<std::uint32_t>(a[i]) != std::bit_cast<std::uint32_t>(b[i])) return false;
            }
            else if (a[i] != b[i]) return false;
        }
        return true;
    }
    inline double ms_since(std::chrono::steady_clock::time_point t0) {
        return std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
    }
    // min of `reps` timed runs + ONE untimed warmup; returns (best_ms, last result)
    template <class F>
    auto bench(int reps, F&& f) -> std::pair<double, decltype(f())> {
        using R = decltype(f());
        (void)f();                                   // warmup, not timed
        double best = std::numeric_limits<double>::infinity();
        R last{};
        for (int i = 0; i < reps; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            last = f();
            if constexpr (std::is_arithmetic_v<R> && sizeof(R) == 8) {
                sink = std::bit_cast<std::uint64_t>(last);   // one volatile write
            }
            const double d = ms_since(t0);
            if (d < best) best = d;
        }
        return { best, std::move(last) };
    }

    struct rec {
        std::string section;
        std::string impl;
        int         W;
        double      ms;
        double      items;
        double      speedup;
        bool        asserted;
        bool        verified;
    };
    inline std::vector<rec> recs;
    inline std::string cur_section;

    inline void section(const char* name, const char* workload) {
        cur_section = name;
        std::printf("\n=== %s ===\n  workload: %s\n", name, workload);
        std::printf("  %-20s %-4s %11s %10s %12s   %s\n",
            "impl", "W", "min_ms", "vs W=1", "M items/s", "bit-for-bit");
    }
    inline void push(const char* impl, int W, double ms, double items,
        double base, bool asserted, bool verified) {
        const double sp = base > 0 ? base / ms : 0.0;
        recs.push_back(rec{ cur_section, impl, W, ms, items, sp, asserted, verified });
        std::printf("  %-20s %-4d %11.3f %9.2fx %12.2f   %s\n",
            impl, W, ms, sp, items / (ms * 1000.0),
            asserted ? (verified ? "OK" : "FAIL") : "-");
    }
    // Serial / baseline rows: no bit-identity assertion
    inline void srow(const char* impl, double ms, double items) {
        push(impl, 0, ms, items, 0.0, false, true);
    }
    // Parallel-scaling rows: assert bit-for-bit identity (the only hard assertion)
    inline void prow(const char* impl, int W, double ms, double items,
        double base, bool verified) {
        ok(verified, "bit-for-bit identity across W");
        push(impl, W, ms, items, base, true, verified);
    }
    inline void note(const char* s) { std::printf("  # %s\n", s); }

    inline void summary() {
        std::printf("\n=== OVERALL SUMMARY ===\n");
        std::printf("  %-52s %5s %12s %10s %8s\n",
            "section", "rows", "sum_min_ms", "best_speed", "bits");
        std::string cur;
        int rows = 0; double sum = 0, best = 0; int okc = 0, bad = 0;
        auto flush = [&]() {
            if (rows == 0) return;
            std::printf("  %-52s %5d %12.3f %9.2fx %4d/%-3d\n",
                cur.c_str(), rows, sum, best, okc, okc + bad);
            };
        double total = 0;
        for (const auto& r : recs) {
            if (r.section != cur) { flush(); cur = r.section; rows = 0; sum = 0; best = 0; okc = 0; bad = 0; }
            ++rows; sum += r.ms; total += r.ms;
            if (r.speedup > best) best = r.speedup;
            if (r.asserted) { if (r.verified) ++okc; else ++bad; }
        }
        flush();
        std::printf("\n  total min_ms of all timed rows : %.3f\n", total);
        std::size_t nsections = 0;
        std::string sec_last;
        for (const auto& r : recs) {
            if (r.section != sec_last) { ++nsections; sec_last = r.section; }
        }
        std::printf("  sections=%zu  rows=%zu  hard checks=%d\n",
            nsections, recs.size(), checks);
        std::printf("  NOTE: wall-clock is INFORMATIONAL only; bit-for-bit identity is the only assertion.\n");
    }
    inline int done(const char* name) {
        std::printf("[%s] %-24s checks=%d fails=%d\n", fails ? "FAIL" : "PASS", name, checks, fails);
        return fails ? 1 : 0;
    }
}

// Convention: s(X*) is the sample mean, compatible with both channels' stat_callback contract
static auto mean_stat = [](std::span<const T> s) -> T {
    return std::accumulate(s.begin(), s.end(), T(0)) / T(s.size());
    };

int main()
{
    std::printf("decisioncpp overall performance benchmark\n");
    std::printf("  hardware: %u logical CPUs (hardware_concurrency)\n",
        std::thread::hardware_concurrency());
    std::printf("  seed=%llu  reps=%d  (min-of-N, warmup=1)\n",
        (unsigned long long)SEED, REPS);

    // ============================================================
    // 1) Foundations: tools / RNG / welford / tile
    // ============================================================
    pf::section("1 foundations", "mulhi64 4e6, xoshiro 4e6, Lemire 2e6, seed_for/spawn 2e5, welford 2e6, reduce 2e5");
    {
        // Inputs live in runtime memory so -O2 cannot constant-fold the whole loop
        constexpr int N = 4000000;
        std::vector<std::uint64_t> in(N);
        lib::gen_xoshiro256pp<std::uint64_t> q(SEED);
        for (auto& x : in) x = q.get_number();
        auto [ms, v] = pf::bench(REPS, [&] {
            std::uint64_t s = 0;
            for (int i = 0; i < N; ++i) s += lib::mulhi64(in[i], in[N - 1 - i]);
            return s;
            });
        (void)v; pf::srow("mulhi64", ms, 4e6);
    }
    {
        lib::gen_xoshiro256pp<std::uint64_t> r(SEED);
        auto [ms, v] = pf::bench(REPS, [&] {
            r.reseed(SEED); std::uint64_t s = 0;
            for (int i = 0; i < 4000000; ++i) s += r.get_number();
            return s;
            });
        (void)v; pf::srow("xoshiro256++", ms, 4e6);
    }
    {
        lib::ran_xoshiro256pp<std::uint64_t> rd(SEED);
        auto [ms, v] = pf::bench(REPS, [&] {
            rd.reseed(SEED); std::uint64_t s = 0;
            for (int i = 0; i < 2000000; ++i) s += rd(0, 1023);
            return s;
            });
        (void)v; pf::srow("ran(Lemire)", ms, 2e6);
    }
    {
        auto [ms, v] = pf::bench(REPS, [] {
            std::uint64_t s = 0;
            for (int i = 0; i < 200000; ++i) {
                s += lib::seed_for(SEED, std::size_t(i)) ^ lib::mix64(std::uint64_t(i));
                s += lib::spawn(SEED, std::size_t(i)).get_number();
            }
            return s;
            });
        (void)v; pf::srow("seed_for/spawn", ms, 2e5);
    }
    {
        auto [ms, v] = pf::bench(REPS, [] {
            lib::math::welford<T> w;
            for (int i = 0; i < 2000000; ++i) w.incoming(T(i % 97) * T(0.01));
            return w.mean_result();
            });
        pf::srow("welford", ms, 2e6);
        pf::ok(std::isfinite(v), "welford mean finite");
    }
    {
        std::vector<T> v(200000);
        lib::gen_xoshiro256pp<std::uint64_t> r(SEED);
        for (auto& x : v) x = r.uniform01();
        auto [ms, s] = pf::bench(REPS, [&] { return lib::reduce(v); });
        pf::srow("tile::reduce", ms, 2e5);
        pf::ok(s.n == v.size() && std::isfinite(s.mean), "reduce summary sane");
        auto [ms2, s2] = pf::bench(REPS, [&] {
            lib::summary<T> a = lib::reduce(std::vector<T>(v.begin(), v.begin() + 100000));
            lib::summary<T> b = lib::reduce(std::vector<T>(v.begin() + 100000, v.end()));
            a.merge(b); return a;
            });
        (void)s2; pf::srow("summary::merge", ms2, 2e5);   // independent-experiment merging only
    }

    // ============================================================
    // 2) Distributions: normal / poisson / exponential / geometric
    // ============================================================
    pf::section("2 distributions", "normal/poisson/exponential/geometric sample+fit+pdf/cdf/quantile/aic/bic");
    lib::math::normal_distribution<T> nor(T(1.5), T(0.8));
    lib::math::poisson_distribution<T> pk(T(7)), pa(T(20));
    lib::math::exponential_distribution<T> ex(T(2));
    lib::math::geometric_distribution<T> ge(T(0.3));
    lib::gen_xoshiro256pp<std::uint64_t> rng(SEED);
    {
        auto [ms, v] = pf::bench(REPS, [&] {
            rng.reseed(SEED); T s = 0;
            for (int i = 0; i < 200000; ++i) s += nor.sample(rng);
            return s;
            });
        (void)v; pf::srow("normal.sample", ms, 2e5);
    }
    {
        auto [ms, v] = pf::bench(REPS, [&] {
            T s = 0;
            for (int i = 0; i < 20000; ++i) {
                const T x = T(i % 100) * T(0.05);
                s += nor.pdf(x) + nor.cdf(x) + nor.cdf_complement(x) + nor.log_pdf(x);
            }
            return s;
            });
        (void)v; pf::srow("normal.pdf/cdf", ms, 8e4);
    }
    {
        auto [ms, v] = pf::bench(REPS, [&] {
            T s = 0;
            for (int i = 0; i < 2000; ++i) s += nor.quantile(T(0.01) + T(0.98) * T(i % 1000) / T(1000));
            return s;
            });
        (void)v; pf::srow("normal.quantile", ms, 2000);  // 200 bisections / call
    }
    {
        auto [ms, v] = pf::bench(REPS, [&] {
            rng.reseed(SEED); T s = 0;
            for (int i = 0; i < 200000; ++i) s += T(pk.sample(rng));
            return s;
            });
        (void)v; pf::srow("poisson.Knuth", ms, 2e5);
    }
    {
        auto [ms, v] = pf::bench(REPS, [&] {
            rng.reseed(SEED); T s = 0;
            for (int i = 0; i < 100000; ++i) s += T(pa.sample(rng));
            return s;
            });
        (void)v; pf::srow("poisson.AhrensDieter", ms, 1e5);
    }
    {
        auto [ms, v] = pf::bench(REPS, [&] {
            T s = 0;
            for (int i = 0; i < 20000; ++i) {
                const std::size_t k = std::size_t(i % 31);
                s += pk.log_pdf(k) + pk.pmf(k) + pk.log_cdf(k) + pk.log_sf(k) + pk.cdf(k);
            }
            return s;
            });
        (void)v; pf::srow("poisson.log-cdf/sf", ms, 1e5);
    }
    {
        auto [ms, v] = pf::bench(REPS, [&] {
            rng.reseed(SEED); T s = 0;
            for (int i = 0; i < 200000; ++i) s += ex.sample(rng);
            return s;
            });
        (void)v; pf::srow("exponential.sample", ms, 2e5);
    }
    {
        auto [ms, v] = pf::bench(REPS, [&] {
            rng.reseed(SEED); T s = 0;
            for (int i = 0; i < 200000; ++i) s += T(ge.sample(rng));
            return s;
            });
        (void)v; pf::srow("geometric.sample", ms, 2e5);
    }
    {
        std::vector<T> xs(100000);
        std::vector<std::size_t> ks(100000);
        for (std::size_t i = 0; i < xs.size(); ++i) { xs[i] = T(i % 97) * T(0.03) + T(0.5); ks[i] = i % 13; }
        auto [ms, v] = pf::bench(REPS, [&] {
            T s = 0;
            for (int k = 0; k < 20; ++k) {
                s += lib::math::exponential_distribution<T>::fit(xs).lambda();
                s += lib::math::geometric_distribution<T>::fit(ks).p();
                s += nor.aic(xs) + nor.bic(xs) + pk.bic(ks, ks.size());
                s += ex.log_likelihood(xs) + ex.score(xs) + ge.log_likelihood(ks);
                T dm = 0, ds = 0; nor.score(xs, dm, ds); s += dm + ds;
            }
            return s;
            });
        (void)v; pf::srow("fit/aic/bic/score", ms, 2e6);
    }

    // ============================================================
    // 3) Serial bootstrap: two channels + interval family
    // ============================================================
    pf::section("3 bootstrap / serial", "B=4096 n=10, channel(a) nonparametric + channel(b) empirical, intervals");
    std::vector<T> bx{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 };
    const T theta_hat = std::accumulate(bx.begin(), bx.end(), T(0)) / T(bx.size());
    {
        lib::math::bootstrap<T> b(8192, SEED);
        auto [ms, v] = pf::bench(REPS, [&] {
            b.reset(); b.rng_reseed(SEED);
            b.incoming(bx, 4096, mean_stat);
            return b.average();
            });
        (void)v; pf::srow("incoming(a)", ms, 4096);
    }
    {
        lib::math::bootstrap_model<T> bm;
        auto [ms, b] = pf::bench(REPS, [&] {
            return bm.fit(std::span<const T>(bx), 4096, mean_stat, SEED);
            });
        pf::srow("model.fit(b)", ms, 4096);
        pf::ok(b.size() == 4096, "bootstrap_model size");
        auto p = b.process();
        auto [ms2, v] = pf::bench(REPS, [&] {
            T s = 0;
            for (int i = 0; i < 1000; ++i) {
                s += p.percentile(T(0.5));
                auto c1 = p.basic_interval(theta_hat);              s += c1.first + c1.second;
                auto c2 = p.bias_shift_interval(theta_hat);         s += c2.first + c2.second;
                auto c3 = p.bca_interval(theta_hat, T(0.01), T(0.05)); // real Efron BCa (3 args); 2-arg version deleted
                s += c3.first + c3.second;
            }
            return s;
            });
        (void)v; pf::srow("intervals x4", ms2, 4000);
    }

    // ============================================================
    // 4) Parallel bootstrap: W scaling + bit-level identity
    // ============================================================
    pf::section("4 bootstrap / parallel", "B=4096 n=10 CHUNK=512 (8 blocks), W in {1,2,4,8}");
    pf::note("REPRODUCTION KEY = (seed, range); W / CHUNK / claim order are scheduling-only.");
    {
        std::vector<T> golden;
        double base_ms = 0;
        for (std::size_t W : {1u, 2u, 4u, 8u}) {
            lib::threadpool::bootstrap<T> p(W, 512);     // pool built outside the timed region
            auto [ms, v] = pf::bench(REPS, [&] {
                return std::vector<T>(p.fit(bx, 4096, mean_stat, SEED).get_all());
                });
            if (W == 1) { golden = v; base_ms = ms; }
            pf::prow("par(bootstrap)", int(W), ms, 4096, base_ms, pf::bitsame(golden, v));
        }
        pf::ok(golden.size() == 4096, "bootstrap golden size");
    }

    // ============================================================
    // 5) Regression: OLS / WLS / Ridge / row bootstrap (incl. parallel)
    // ============================================================
    pf::section("5 regression", "X=300x3 OLS/WLS/Ridge, regression_bootstrap B=512, par B=512 W in {1,2,4}");
    lib::math::matrix<T> X(300, 3);
    std::vector<T> y(300), w(300);
    lib::gen_xoshiro256pp<std::uint64_t> rr(SEED);
    for (std::size_t i = 0; i < 300; ++i) {
        X(i, 0) = T(1); X(i, 1) = T(i % 31) * T(0.1); X(i, 2) = rr.uniform01();
        w[i] = T(1) + T(i % 5) * T(0.1);
        y[i] = T(2) + T(0.5) * X(i, 1) - T(1.5) * X(i, 2) + T(0.1) * rr.uniform01();
    }
    {
        auto [ms, v] = pf::bench(REPS, [&] {
            T s = 0;
            for (int k = 0; k < 200; ++k) {
                s += lib::math::ols_regression<T>::fit(X, y).beta[0];          // OLS
                s += lib::math::ols_regression<T>::fit(X, y, w).beta[1];       // WLS
                s += lib::math::ols_regression<T>::fit(X, y, {}, T(0.5)).beta[2]; // Ridge
            }
            return s;
            });
        (void)v; pf::srow("fit OLS/WLS/Ridge", ms, 600);
    }
    {
        auto [ms, r] = pf::bench(REPS, [&] {
            return lib::math::regression_bootstrap<T>::run(X, y, 512, SEED);
            });
        pf::srow("regression_boot", ms, 512);
        pf::ok(r.replicates.size() == X.cols() && !r.se().empty(), "coeff_result sane");
    }
    {
        std::vector<T> golden;
        double base_ms = 0;
        for (std::size_t W : {1u, 2u, 4u}) {
            lib::threadpool::ols_regression<T> p(W);
            auto [ms, v] = pf::bench(REPS, [&] {
                return p.run(X, y, 512, SEED);
                });
            if (W == 1) { golden = v; base_ms = ms; }
            pf::prow("par(reg_boot)", int(W), ms, 512, base_ms, pf::bitsame(golden, v));
        }
        pf::ok(golden.size() == 512 * X.cols(), "par regression flat size");
    }

    // ============================================================
    // 6) Serial Monte Carlo: Fn trio + model overloads
    // ============================================================
    pf::section("6 montecarlo / serial", "Fn run=100000 / run_many / run_until, GBM steps=4 terminal+asian/antithetic");
    static auto fn = [](lib::gen_xoshiro256pp<std::uint64_t>& r) { return r.uniform01(); };
    lib::math::montecarlofp<T> mc(SEED);
    {
        auto [ms, r] = pf::bench(REPS, [&] { mc.rng_reseed(SEED); return mc.run(100000, fn); });
        pf::srow("run(Fn)", ms, 100000); pf::ok(r.paths == 100000, "run paths");
    }
    {
        auto [ms, r] = pf::bench(REPS, [&] { mc.rng_reseed(SEED); return mc.run_many(20, 5000, fn); });
        pf::srow("run_many(Fn)", ms, 100000); pf::ok(r.paths == 100000, "run_many paths");
    }
    {
        auto [ms, r] = pf::bench(REPS, [&] {
            mc.rng_reseed(SEED);
            return mc.run_until(T(1e-3), 4096, 4096, fn, T(1.96), 200000);
            });
        pf::srow("run_until(Fn)", ms, r.paths);
    }
    lib::math::gbm_model<T> gbm(T(100), T(0.05), T(0.01), T(0.2));
    lib::math::terminal_payoff<T> call(T(100));
    lib::math::asian_payoff<T> asian(T(100));
    lib::math::mc_config<T> cfg; cfg.steps = 4;
    {
        auto [ms, r] = pf::bench(REPS, [&] { mc.rng_reseed(SEED); return mc.run(20000, gbm, call, cfg); });
        pf::srow("run(GBM+call)", ms, 20000);
    }
    {
        lib::math::mc_config<T> c2 = cfg; c2.antithetic = true; c2.warmup = 1;
        auto [ms, r] = pf::bench(REPS, [&] { mc.rng_reseed(SEED); return mc.run(10000, gbm, asian, c2); });
        pf::srow("run(asian+anti)", ms, 10000);
    }

    // ============================================================
    // 7) Parallel Monte Carlo: W scaling + bit-level identity
    // ============================================================
    auto mc_sig = [](const lib::math::mcfp_result<T>& r) {
        return std::vector<T>{r.price, r.se, r.ci_low, r.ci_high, r.m2,
            T(r.converged), T(r.paths)};
        };
    pf::section("7 montecarlo / parallel", "Fn paths=100000 chunk=4096; model GBM steps=4 paths=10000; W in {1,2,4,8}");
    pf::note("elapsed_ms is wall-clock only, NOT part of the bit-identity contract.");
    {
        std::vector<T> golden; double base_ms = 0;
        for (std::size_t W : {1u, 2u, 4u, 8u}) {
            lib::threadpool::montecarlofp<T> p(W);
            auto [ms, r] = pf::bench(REPS, [&] {
                p.rng_reseed(SEED);
                return p.run(100000, fn, T(1.96), 0, 4096);
                });
            const auto sig = mc_sig(r);
            if (W == 1) { golden = sig; base_ms = ms; }
            pf::prow("par(Fn)", int(W), ms, 100000, base_ms, pf::bitsame(golden, sig));
        }
    }
    {
        std::vector<T> golden; double base_ms = 0;
        for (std::size_t W : {1u, 2u, 4u, 8u}) {
            lib::threadpool::montecarlofp<T> p(W);
            auto [ms, r] = pf::bench(REPS, [&] {
                p.rng_reseed(SEED);
                return p.run(10000, gbm, call, cfg, 0, 4096);
                });
            const auto sig = mc_sig(r);
            if (W == 1) { golden = sig; base_ms = ms; }
            pf::prow("par(model)", int(W), ms, 10000, base_ms, pf::bitsame(golden, sig));
        }
    }
    // Golden under the CURRENT contract: sample i (GLOBAL index) uses its own spawn(seed, i) stream.
    // (The old "single-block == serial reseed" golden no longer applies: it is not one stream per block.)
    {
        pf::note("golden: sample i (GLOBAL index) uses spawn(seed, i); parallel != serial single stream");
        const std::size_t n1 = 2048;
        std::vector<T> ref; ref.reserve(n1);
        for (std::size_t i = 0; i < n1; ++i) {
            auto r0 = lib::spawn(SEED, i);
            ref.push_back(r0.uniform01());
        }
        const auto a = lib::reduce(ref);
        lib::threadpool::montecarlofp<T> p(4);
        auto pr = p.run(n1, fn, T(1.96), SEED, 4096);
        pf::ok(pf::bitsame_scalar(a.mean, pr.price), "spawn(base,i) price");
        pf::ok(pf::bitsame_scalar(a.standard_error(), pr.se), "spawn(base,i) se");
        pf::ok(pr.paths == n1, "spawn(base,i) paths");
    }

    // ============================================================
    // 8) Parallel distribution generate: W scaling + bit-identity of the flat array
    // ============================================================
    pf::section("8 parallel generate", "normal(1.5,0.8) n=50000; poisson Knuth lambda=7 n=50000; W in {1,2,4,8}");
    {
        std::vector<T> golden; double base_ms = 0;
        for (std::size_t W : {1u, 2u, 4u, 8u}) {
            lib::threadpool::normal_distribution<T> p(W);
            auto [ms, v] = pf::bench(REPS, [&] { return p.generate(T(1.5), T(0.8), 50000, SEED, 4096); });
            if (W == 1) { golden = v; base_ms = ms; }
            pf::prow("par(normal)", int(W), ms, 50000, base_ms, pf::bitsame(golden, v));
        }
    }
    {
        std::vector<T> golden; double base_ms = 0;
        for (std::size_t W : {1u, 2u, 4u, 8u}) {
            lib::threadpool::poisson_distribution<T> p(W);
            auto [ms, v] = pf::bench(REPS, [&] { return p.generate(T(7), 50000, SEED, 4096); });
            if (W == 1) { golden = v; base_ms = ms; }
            pf::prow("par(poisson)", int(W), ms, 50000, base_ms, pf::bitsame(golden, v));
        }
    }
    {
        lib::threadpool::poisson_distribution<T> p(4);
        auto [ms, v] = pf::bench(REPS, [&] { return p.generate(T(20), 20000, SEED, 4096); });
        pf::srow("par(poisson AD)", ms, 20000);
        pf::ok(v.size() == 20000, "AD generate size");
    }

    // ============================================================
    // 9) Bayesian / MCMC: six density functions, three gamma branches, single & multi chain
    // ============================================================
    pf::section("9 bayesian / mcmc", "gamma 3 branches, density family, single chain, m=4 chains W in {1,2,4}");
    lib::math::bayesian<T> Bsmall(T(2), T(1));
    lib::math::bayesian<T> Bcent(T(2), T(1));
    Bcent.update(2000, T(1000));       // shape=2002, rate=1001 -> central Temme branch
    {
        auto [ms, v] = pf::bench(REPS, [&] {
            T s = 0;
            for (int i = 0; i < 5000; ++i) {
                s += Bsmall.log_cdf(T(1));        // x=1 < a+1 -> positive-term series
                s += Bsmall.log_sf(T(10));       // x=10 >= a+1 -> Lentz continued fraction
                s += Bcent.log_cdf(T(2));        // a>=1000, |x-a| small -> 48-point G-L
            }
            return s;
            });
        (void)v; pf::srow("gamma 3 branches", ms, 15000);
    }
    {
        auto [ms, v] = pf::bench(REPS, [&] {
            T s = 0;
            for (int i = 0; i < 5000; ++i) {
                const T l = T(0.5) + T(i % 100) * T(0.02);
                s += Bsmall.log_pdf(l) + Bsmall.pdf(l) + Bsmall.log_cdf(l)
                    + Bsmall.cdf(l) + Bsmall.log_sf(l) + Bsmall.log_pi(l);
            }
            return s;
            });
        (void)v; pf::srow("density family", ms, 30000);
    }
    {
        auto [ms, v] = pf::bench(REPS, [&] {
            T s = 0;
            for (int i = 0; i < 200; ++i) s += Bsmall.quantile(T(0.1) + T(0.8) * T(i % 50) / T(50));
            return s;
            });
        (void)v; pf::srow("bayes.quantile", ms, 200);   // 200 bisections / call
    }
    lib::math::mcmcconfig<T> mcfg; mcfg.n_iter = 2000; mcfg.burn_in = 200; mcfg.thin = 10;
    mcfg.sigma = T(0.3); mcfg.seed = SEED;
    {
        lib::math::mcmc<T> kernel(mcfg);
        auto [ms, r] = pf::bench(REPS, [&] {
            kernel = lib::math::mcmc<T>(mcfg);
            return kernel.run(Bsmall.log_pi_theta_callable(), std::vector<T>{T(0)});
            });
        pf::srow("mcmc(1 chain)", ms, mcfg.n_iter);
        pf::ok(r.n_rows > 0 && std::isfinite(r.accept_rate), "mcmc result sane");
    }
    {
        auto [ms, s] = pf::bench(REPS, [&] {
            return Bsmall.summarize_posterior(mcfg, std::vector<T>{T(0)});
            });
        pf::srow("summarize_posterior", ms, mcfg.n_iter);
        pf::ok(s.n_rows > 0, "posterior_summary rows");
    }
    {
        std::vector<T> golden; double base_ms = 0;
        for (std::size_t W : {1u, 2u, 4u}) {
            lib::threadpool::mcmc<T> p(mcfg, 4, W, SEED);
            auto [ms, sig] = pf::bench(REPS, [&] {
                p.run_chains(Bsmall.log_pi_theta_callable(), std::vector<T>{T(0)});
                std::vector<T> s{ p.rhat(), p.mean_mc(), p.mcse(), p.ess(0), p.ess(3),
                                 p.accept_rate(0), p.accept_rate(3) };
                auto ax = p.axis(0);
                s.insert(s.end(), ax.begin(), ax.end());
                return s;
                });
            if (W == 1) { golden = sig; base_ms = ms; }
            pf::prow("par(mcmc)", int(W), ms, 4 * mcfg.n_iter, base_ms, pf::bitsame(golden, sig));
        }
    }
    {
        std::vector<T> golden; double base_ms = 0;
        for (std::size_t W : {1u, 2u, 4u}) {
            lib::threadpool::bayesian<T> p(Bsmall, mcfg, 4, W, SEED);
            auto [ms, s] = pf::bench(REPS, [&] {
                p.run_chains(std::vector<T>{T(0)});
                return p.summarize();
                });
            std::vector<T> sig{ s.mean_closed, s.sd_closed, s.mean_mc, s.ess_total,
                               s.mcse_lambda, s.rhat, s.accept_rate, T(s.n_rows) };
            sig.insert(sig.end(), s.theta.begin(), s.theta.end());
            if (W == 1) { golden = sig; base_ms = ms; }
            pf::prow("par(bayesian)", int(W), ms, 4 * mcfg.n_iter, base_ms, pf::bitsame(golden, sig));
        }
    }

    // ============================================================
    // 10) thread_runner: pure scheduling overhead
    // ============================================================
    pf::section("10 thread_runner", "10 batches x 500 empty tasks, submit -> wait_all per batch, W=4");
    pf::note("thread_runner default max_queue=1024, so batches follow submit N -> wait_all().");
    {
        lib::thread_runner tr(4);
        tr.start();
        auto [ms, v] = pf::bench(REPS, [&] {
            for (int b = 0; b < 10; ++b) {
                for (int i = 0; i < 500; ++i) tr.submit([] {});
                tr.wait_all();
            }
            return 0.0;
            });
        (void)v; pf::srow("submit+wait_all", ms, 5000);
        pf::ok(tr.pool_size() == 4, "pool size");
    }

    pf::summary();
    return pf::done("overall_perf_en");
}
