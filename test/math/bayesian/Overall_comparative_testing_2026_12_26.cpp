// test/bayes_perf.cpp -- Bayesian-theme performance comparison (REPORT ONLY)
//
// Build (GCC):  g++ -std=c++20 -O2 -Wall -Wextra -pthread -I. test/bayes_perf.cpp -o bayes_perf
// Build (MSVC): cl /std:c++20 /O2 /W4 /I. test\bayes_perf.cpp
//
// IMPORTANT -- this file is NOT part of the bit-for-bit golden chain.
//   Every number printed here is wall-clock (std::chrono::steady_clock) and
//   INFORMATIONAL ONLY, exactly the tier that montecarlofp_par.h excludes from
//   "bit-level identity". Timings vary with machine, load and compiler.
//   => NO golden output is pinned at the end of this file.
//   => FAILS counts ONLY invariant violations (numeric drift / tolerance),
//      NEVER a timing threshold. A slow run is not a failing run.
//
// What is compared:
//   [1] closed-form conjugate reports  vs  MCMC chain + diagnostics
//   [2] per-call cost of the SIX density functions
//   [3] diagnostic cost vs chain length (ess is O(n^2), sampling is O(n))
//   [4] W scaling of bayesian_par / mcmc_par (W only decides WHO claims a chain)
//   [5] 4 serial chains vs one parallel 4-chain run
//
// Method: N repetitions, median wall-clock; one warm-up; results accumulated
//   into a volatile sink so -O2 cannot optimise the loops away.

#include "stat/all.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <span>
#include <vector>

using T = double;
using B = lib::math::bayesian<T>;

static constexpr std::uint64_t SEED = 0x9e3779b97f4a7c15ULL;
static int fails = 0;
static volatile double g_sink = 0.0;      // observable side effect

static void check(const char* tag, bool ok)
{
    if (!ok) { ++fails; }
    std::printf("  %-54s %s\n", tag, ok ? "OK" : "FAIL");
}
static bool bit_same(T a, T b) { return std::memcmp(&a, &b, sizeof(T)) == 0; }

template <class F>
static double median_ms(F&& fn, int reps)
{
    fn();                                   // warm-up
    std::vector<double> v;
    v.reserve(reps);
    for (int i = 0; i < reps; ++i)
    {
        const auto t0 = std::chrono::steady_clock::now();
        fn();
        const auto t1 = std::chrono::steady_clock::now();
        v.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

static B make_posterior()
{
    B p(T(2), T(1));
    p.update(3, T(1.0));
    p.update(7, T(2.0));      // a=12, b=4, mean=3, sd=0.8660...
    return p;
}
static lib::math::mcmcconfig<T> make_cfg(std::size_t n_iter = 4000)
{
    lib::math::mcmcconfig<T> c;
    c.n_iter = n_iter; c.burn_in = 200; c.thin = 5;
    c.sigma = T(0.6);         // RW step in THETA space
    c.seed = 12345;
    return c;
}

int main()
{
    const B p = make_posterior();
    const auto cfg = make_cfg();
    const std::vector<T> x0{ T(0) };

    std::printf("=== bayesian perf comparison (wall-clock, informational) ===\n");
    std::printf("cfg: n_iter=%zu burn_in=%zu thin=%zu sigma=%.2f  SEED=0x%llx\n\n",
        cfg.n_iter, cfg.burn_in, cfg.thin, cfg.sigma,
        (unsigned long long)SEED);

    // ==================================================================
    std::printf("--- [1] closed-form conjugate vs MCMC ---\n");
    {
        const double closed_ms = median_ms([&] {
            g_sink = g_sink + p.mean() + p.var() + p.sd() + p.mode()
                + p.log_pdf(T(3)) + p.cdf(T(3)) + p.quantile(T(0.975));
            }, 7);
        // one chain + one summary = the full "run the machine" path
        const double mc_ms = median_ms([&] {
            const auto s = p.summarize_posterior(cfg, x0);
            g_sink = g_sink + s.mean_closed + s.mean_mc + s.ess_;
            }, 3);

        std::printf("  closed-form report bundle : %10.4f ms  (%.0f ns / bundle)\n",
            closed_ms, closed_ms * 1e6);
        std::printf("  summarize_posterior (MCMC): %10.4f ms\n", mc_ms);
        std::printf("  conjugate saves            : %10.1f x\n", mc_ms / closed_ms);

        // invariant: the two paths must agree, otherwise the speedup is meaningless
        const auto s = p.summarize_posterior(cfg, x0);
        const T mcse = (s.ess_ > T(0))
            ? std::sqrt(lib::math::variance<T>(
                std::span<const T>(s.chain.axis(0).data(), s.chain.n_rows)) / s.ess_)
            : std::numeric_limits<T>::infinity();
        std::printf("  closed=%.9f  mc=%.9f  |bias|=%.3f mcse\n",
            s.mean_closed, s.mean_mc,
            std::fabs(s.mean_mc - s.mean_closed) / mcse);
        check("MC mean agrees with closed form (6 mcse)",
            std::fabs(s.mean_mc - s.mean_closed) < T(6) * mcse);
    }

    // ==================================================================
    std::printf("--- [2] per-call cost of the six density functions ---\n");
    {
        constexpr int N = 4000;
        constexpr int QN = 400;             // quantile is 200 bisections, keep reps low
        struct row { const char* name; double ns; };
        std::vector<row> rows;

        auto bench = [](const char* name, auto&& fn, int n) -> row {
            const double ms = median_ms([&] {
                T acc = T(0);
                for (int i = 0; i < n; ++i)
                    acc += fn(T(0.5) + T(i % 97) * T(0.05));
                g_sink = g_sink + acc;
                }, 5);
            return { name, ms * 1e6 / n };
            };
        rows.push_back(bench("log_pdf", [&](T x) { return p.log_pdf(x); }, N));
        rows.push_back(bench("pdf", [&](T x) { return p.pdf(x); }, N));
        rows.push_back(bench("log_cdf", [&](T x) { return p.log_cdf(x); }, N));
        rows.push_back(bench("cdf", [&](T x) { return p.cdf(x); }, N));
        rows.push_back(bench("log_sf", [&](T x) { return p.log_sf(x); }, N));
        rows.push_back(bench("quantile(p)", [&](T q) {
            return p.quantile(T(0.01) + (q - std::floor(q)) * T(0.9));
            }, QN));

        for (const auto& r : rows)
            std::printf("  %-14s %10.1f ns / call\n", r.name, r.ns);
        const double base = rows[0].ns;
        std::printf("  quantile / log_pdf = %.1f x   (200 bisections x gamma_p)\n",
            rows.back().ns / base);
    }

    // ==================================================================
    std::printf("--- [3] diagnostic cost vs chain length ---\n");
    {
        // ess() has an early stop (Geyer initial positive sequence):
        //   if (rho_t + rho_t1 <= 0) break;
        // so it is O(n * k), k = number of positive lag pairs, NOT always O(n^2).
        // Two chains are measured below: a quickly-mixing one (k small -> linear)
        // and a very-slow-trend one (k ~ n -> quadratic worst case).
        std::printf("  %8s %12s %12s %12s\n", "n", "variance(ms)", "ess(ms)", "rhat(ms)");
        double prev_ess = 0, prev_n = 0;
        for (std::size_t n : { std::size_t(500), std::size_t(1000),
            std::size_t(2000), std::size_t(4000) })
        {
            std::vector<T> chain(n);
            for (std::size_t i = 0; i < n; ++i)
                chain[i] = T(1) + T(0.3) * std::sin(T(i) * T(0.07))
                + T(0.05) * std::cos(T(i) * T(0.31));
            const std::span<const T> sc(chain.data(), chain.size());
            std::vector<std::vector<T>> chains{ chain, chain, chain, chain };
            const std::span<const std::vector<T>> sp(chains.data(), chains.size());

            const double v_ms = median_ms([&] { g_sink = g_sink + lib::math::variance<T>(sc); }, 5);
            const double e_ms = median_ms([&] { g_sink = g_sink + lib::math::ess<T>(sc); }, 3);
            const double r_ms = median_ms([&] { g_sink = g_sink + lib::math::rhat<T>(sp); }, 5);
            std::printf("  %8zu %12.4f %12.4f %12.4f", n, v_ms, e_ms, r_ms);
            if (prev_ess > 0)
                std::printf("   ess growth %.2fx for %.1fx n",
                    e_ms / prev_ess, T(n) / T(prev_n));
            std::printf("\n");
            prev_ess = e_ms; prev_n = T(n);
        }
        std::printf("  quickly-mixing chain: ess grows ~linearly (early stop at small lag)\n");

        // random-walk-like chain: autocorrelation decays slowly, so the lag
        // loop runs close to n iterations => the quadratic worst case shows up.
        std::printf("  slow-mixing (very slow trend) chain:\n");
        std::printf("  %8s %12s %14s\n", "n", "ess(ms)", "growth");
        double prev = 0;
        for (std::size_t n : { std::size_t(1000), std::size_t(2000),
            std::size_t(4000) })
        {
            // very slow trend: sample autocorrelation stays positive over many
            // lags, so the early stop does NOT fire and k grows with n.
            std::vector<T> chain(n);
            for (std::size_t i = 0; i < n; ++i)
                chain[i] = std::sin(T(i) * T(0.0003))
                + T(0.001) * std::sin(T(i) * T(0.37));
            const std::span<const T> sc(chain.data(), chain.size());
            const double e_ms = median_ms([&] { g_sink = g_sink + lib::math::ess<T>(sc); }, 1);
            std::printf("  %8zu %12.4f", n, e_ms);
            if (prev > 0) { std::printf(" %13.2fx for 2.0x n", e_ms / prev); }
            std::printf("\n");
            prev = e_ms;
        }
        std::printf("  => sampling is O(n); ess is O(n*k) with an early stop.\n");
        std::printf("     k small on mixing chains (linear measured above),\n");
        std::printf("     k ~ n on sticky ones (quadratic measured above).\n");
    }

    // ==================================================================
    std::printf("--- [4] W scaling (m=4 chains, W only decides WHO claims) ---\n");
    {
        constexpr std::size_t M = 4;
        double base = 0;                 // set at W=1, from the SAME loop
        std::printf("  %6s %12s %10s %14s\n", "W", "run(ms)", "speedup", "rhat");
        std::vector<T> golden;
        for (std::size_t W : { std::size_t(1), std::size_t(2), std::size_t(4),
            std::size_t(8), std::size_t(16), std::size_t(64) })
        {
            lib::threadpool::bayesian<T> bp(p, cfg, M, W, SEED);
            const double ms = median_ms([&] { bp.run_chains(x0); }, 3);
            const std::vector<T> now{ bp.rhat(), bp.ess(0), bp.ess(3),
                                      bp.accept_rate(0), bp.mean_mc() };
            if (W == 1) { golden = now; base = ms; }
            bool ok = true;
            for (std::size_t i = 0; i < now.size(); ++i) ok &= bit_same(now[i], golden[i]);
            if (!ok) { ++fails; }
            std::printf("  %6zu %12.4f %9.2fx %14.9f %s\n",
                W, ms, base / ms, now[0], ok ? "" : "DRIFT");
        }
        std::printf("  => W > m yields no extra chains (m=%zu is the ceiling);\n", M);
        std::printf("     extra workers only pay thread-creation cost.\n");

        // same comparison on the mechanism-only executor, to show it is not
        // the model layer that decides the scaling shape
        auto run_mech = [&](std::size_t W) {
            lib::threadpool::mcmc<T> mp(cfg, M, W, SEED);
            return median_ms([&] { mp.run_chains(p.log_pi_theta_callable(), x0); }, 3);
            };
        const double mb = run_mech(1);
        std::printf("  mcmc_par: W=1 %.4f ms | W=4 %.4f ms | W=64 %.4f ms\n",
            mb, run_mech(4), run_mech(64));
    }

    // ==================================================================
    std::printf("--- [5] 4 serial chains vs one parallel 4-chain run ---\n");
    {
        constexpr std::size_t M = 4;
        const double serial_ms = median_ms([&] {
            for (std::size_t j = 0; j < M; ++j)
            {
                auto c = cfg;
                c.seed = lib::derive_seed(SEED, static_cast<std::uint64_t>(j));
                const auto r = p.run_posterior(c, x0);
                g_sink = g_sink + r.accept_rate + lib::math::ess<T>(
                    std::span<const T>(r.axis(0).data(), r.n_rows));
            }
            }, 3);

        lib::threadpool::mcmc<T> mp(cfg, M, 4, SEED);
        const double par_ms = median_ms([&] {
            mp.run_chains(p.log_pi_theta_callable(), x0);
            }, 3);
        std::printf("  serial 4 x run_posterior + ess : %10.4f ms\n", serial_ms);
        std::printf("  parallel mcmc_par (W=4)        : %10.4f ms\n", par_ms);
        std::printf("  speedup                        : %10.2f x\n", serial_ms / par_ms);
        // conservative: the par side ALSO does rhat + flatten + mean/variance
        // in consolidate(), work the serial side does not pay here.

        // cross-check: pooled diagnostics computed by the executor must match
        // the same quantities rebuilt from the four serial chains
        std::vector<std::vector<T>> serial_chains;
        for (std::size_t j = 0; j < M; ++j)
        {
            auto c = cfg;
            c.seed = lib::derive_seed(SEED, static_cast<std::uint64_t>(j));
            serial_chains.push_back(p.run_posterior(c, x0).axis(0));
        }
        const T rh = lib::math::rhat<T>(
            std::span<const std::vector<T>>(serial_chains.data(), serial_chains.size()));
        std::printf("  rhat serial=%.9f  par=%.9f\n", rh, mp.rhat());
        check("parallel rhat matches serial reconstruction", bit_same(rh, mp.rhat()));
    }

    std::printf("\nsink = %.6f (observable; prevents dead-code elimination)\n", g_sink);
    std::printf("=== FAILS = %d ===   (timings never contribute to FAILS)\n", fails);
    return fails != 0;
}
//test:
/*
=== bayesian perf comparison (wall-clock, informational) ===
cfg: n_iter=4000 burn_in=200 thin=5 sigma=0.60  SEED=0x9e3779b97f4a7c15

--- [1] closed-form conjugate vs MCMC ---
  closed-form report bundle :     0.0303 ms  (30300 ns / bundle)
  summarize_posterior (MCMC):     0.2929 ms
  conjugate saves            :        9.7 x
  closed=3.000000000  mc=2.982806769  |bias|=1.216 mcse
  MC mean agrees with closed form (6 mcse)               OK
--- [2] per-call cost of the six density functions ---
  log_pdf              66.8 ns / call
  pdf                  75.8 ns / call
  log_cdf             129.7 ns / call
  cdf                 140.5 ns / call
  log_sf              126.0 ns / call
  quantile(p)       23418.0 ns / call
  quantile / log_pdf = 350.6 x   (200 bisections x gamma_p)
--- [3] diagnostic cost vs chain length ---
         n variance(ms)      ess(ms)     rhat(ms)
       500       0.0007       0.0321       0.0042
      1000       0.0014       0.0647       0.0082   ess growth 2.02x for 2.0x n
      2000       0.0028       0.1526       0.0166   ess growth 2.36x for 2.0x n
      4000       0.0056       0.2984       0.0332   ess growth 1.96x for 2.0x n
  quickly-mixing chain: ess grows ~linearly (early stop at small lag)
  slow-mixing (very slow trend) chain:
         n      ess(ms)         growth
      1000       0.9445
      2000       3.8664          4.09x for 2.0x n
      4000      15.6603          4.05x for 2.0x n
  => sampling is O(n); ess is O(n*k) with an early stop.
     k small on mixing chains (linear measured above),
     k ~ n on sticky ones (quadratic measured above).
--- [4] W scaling (m=4 chains, W only decides WHO claims) ---
       W      run(ms)    speedup           rhat
       1       1.2765      1.00x    0.999988928
       2       0.8074      1.58x    0.999988928
       4       0.4344      2.94x    0.999988928
       8       0.4352      2.93x    0.999988928
      16       0.5941      2.15x    0.999988928
      64       9.1760      0.14x    0.999988928
  => W > m yields no extra chains (m=4 is the ceiling);
     extra workers only pay thread-creation cost.
  mcmc_par: W=1 1.3969 ms | W=4 0.4627 ms | W=64 0.8374 ms
--- [5] 4 serial chains vs one parallel 4-chain run ---
  serial 4 x run_posterior + ess :     1.1155 ms
  parallel mcmc_par (W=4)        :     0.4336 ms
  speedup                        :       2.57 x
  rhat serial=0.999988928  par=0.999988928
  parallel rhat matches serial reconstruction            OK

sink = -108453.382874 (observable; prevents dead-code elimination)
=== FAILS = 0 ===   (timings never contribute to FAILS)

*/// test/bayes_perf.cpp -- Bayesian-theme performance comparison (REPORT ONLY)
//
// Build (GCC):  g++ -std=c++20 -O2 -Wall -Wextra -pthread -I. test/bayes_perf.cpp -o bayes_perf
// Build (MSVC): cl /std:c++20 /O2 /W4 /I. test\bayes_perf.cpp
//
// IMPORTANT -- this file is NOT part of the bit-for-bit golden chain.
//   Every number printed here is wall-clock (std::chrono::steady_clock) and
//   INFORMATIONAL ONLY, exactly the tier that montecarlofp_par.h excludes from
//   "bit-level identity". Timings vary with machine, load and compiler.
//   => NO golden output is pinned at the end of this file.
//   => FAILS counts ONLY invariant violations (numeric drift / tolerance),
//      NEVER a timing threshold. A slow run is not a failing run.
//
// What is compared:
//   [1] closed-form conjugate reports  vs  MCMC chain + diagnostics
//   [2] per-call cost of the SIX density functions
//   [3] diagnostic cost vs chain length (ess is O(n^2), sampling is O(n))
//   [4] W scaling of bayesian_par / mcmc_par (W only decides WHO claims a chain)
//   [5] 4 serial chains vs one parallel 4-chain run
//
// Method: N repetitions, median wall-clock; one warm-up; results accumulated
//   into a volatile sink so -O2 cannot optimise the loops away.

#include "stat/all.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <span>
#include <vector>

using T = double;
using B = lib::math::bayesian<T>;

static constexpr std::uint64_t SEED = 0x9e3779b97f4a7c15ULL;
static int fails = 0;
static volatile double g_sink = 0.0;      // observable side effect

static void check(const char* tag, bool ok)
{
    if (!ok) { ++fails; }
    std::printf("  %-54s %s\n", tag, ok ? "OK" : "FAIL");
}
static bool bit_same(T a, T b) { return std::memcmp(&a, &b, sizeof(T)) == 0; }

template <class F>
static double median_ms(F&& fn, int reps)
{
    fn();                                   // warm-up
    std::vector<double> v;
    v.reserve(reps);
    for (int i = 0; i < reps; ++i)
    {
        const auto t0 = std::chrono::steady_clock::now();
        fn();
        const auto t1 = std::chrono::steady_clock::now();
        v.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

static B make_posterior()
{
    B p(T(2), T(1));
    p.update(3, T(1.0));
    p.update(7, T(2.0));      // a=12, b=4, mean=3, sd=0.8660...
    return p;
}
static lib::math::mcmcconfig<T> make_cfg(std::size_t n_iter = 4000)
{
    lib::math::mcmcconfig<T> c;
    c.n_iter = n_iter; c.burn_in = 200; c.thin = 5;
    c.sigma = T(0.6);         // RW step in THETA space
    c.seed = 12345;
    return c;
}

int main()
{
    const B p = make_posterior();
    const auto cfg = make_cfg();
    const std::vector<T> x0{ T(0) };

    std::printf("=== bayesian perf comparison (wall-clock, informational) ===\n");
    std::printf("cfg: n_iter=%zu burn_in=%zu thin=%zu sigma=%.2f  SEED=0x%llx\n\n",
        cfg.n_iter, cfg.burn_in, cfg.thin, cfg.sigma,
        (unsigned long long)SEED);

    // ==================================================================
    std::printf("--- [1] closed-form conjugate vs MCMC ---\n");
    {
        const double closed_ms = median_ms([&] {
            g_sink = g_sink + p.mean() + p.var() + p.sd() + p.mode()
                + p.log_pdf(T(3)) + p.cdf(T(3)) + p.quantile(T(0.975));
            }, 7);
        // one chain + one summary = the full "run the machine" path
        const double mc_ms = median_ms([&] {
            const auto s = p.summarize_posterior(cfg, x0);
            g_sink = g_sink + s.mean_closed + s.mean_mc + s.ess_;
            }, 3);

        std::printf("  closed-form report bundle : %10.4f ms  (%.0f ns / bundle)\n",
            closed_ms, closed_ms * 1e6);
        std::printf("  summarize_posterior (MCMC): %10.4f ms\n", mc_ms);
        std::printf("  conjugate saves            : %10.1f x\n", mc_ms / closed_ms);

        // invariant: the two paths must agree, otherwise the speedup is meaningless
        const auto s = p.summarize_posterior(cfg, x0);
        const T mcse = (s.ess_ > T(0))
            ? std::sqrt(lib::math::variance<T>(
                std::span<const T>(s.chain.axis(0).data(), s.chain.n_rows)) / s.ess_)
            : std::numeric_limits<T>::infinity();
        std::printf("  closed=%.9f  mc=%.9f  |bias|=%.3f mcse\n",
            s.mean_closed, s.mean_mc,
            std::fabs(s.mean_mc - s.mean_closed) / mcse);
        check("MC mean agrees with closed form (6 mcse)",
            std::fabs(s.mean_mc - s.mean_closed) < T(6) * mcse);
    }

    // ==================================================================
    std::printf("--- [2] per-call cost of the six density functions ---\n");
    {
        constexpr int N = 4000;
        constexpr int QN = 400;             // quantile is 200 bisections, keep reps low
        struct row { const char* name; double ns; };
        std::vector<row> rows;

        auto bench = [](const char* name, auto&& fn, int n) -> row {
            const double ms = median_ms([&] {
                T acc = T(0);
                for (int i = 0; i < n; ++i)
                    acc += fn(T(0.5) + T(i % 97) * T(0.05));
                g_sink = g_sink + acc;
                }, 5);
            return { name, ms * 1e6 / n };
            };
        rows.push_back(bench("log_pdf", [&](T x) { return p.log_pdf(x); }, N));
        rows.push_back(bench("pdf", [&](T x) { return p.pdf(x); }, N));
        rows.push_back(bench("log_cdf", [&](T x) { return p.log_cdf(x); }, N));
        rows.push_back(bench("cdf", [&](T x) { return p.cdf(x); }, N));
        rows.push_back(bench("log_sf", [&](T x) { return p.log_sf(x); }, N));
        rows.push_back(bench("quantile(p)", [&](T q) {
            return p.quantile(T(0.01) + (q - std::floor(q)) * T(0.9));
            }, QN));

        for (const auto& r : rows)
            std::printf("  %-14s %10.1f ns / call\n", r.name, r.ns);
        const double base = rows[0].ns;
        std::printf("  quantile / log_pdf = %.1f x   (200 bisections x gamma_p)\n",
            rows.back().ns / base);
    }

    // ==================================================================
    std::printf("--- [3] diagnostic cost vs chain length ---\n");
    {
        // ess() has an early stop (Geyer initial positive sequence):
        //   if (rho_t + rho_t1 <= 0) break;
        // so it is O(n * k), k = number of positive lag pairs, NOT always O(n^2).
        // Two chains are measured below: a quickly-mixing one (k small -> linear)
        // and a very-slow-trend one (k ~ n -> quadratic worst case).
        std::printf("  %8s %12s %12s %12s\n", "n", "variance(ms)", "ess(ms)", "rhat(ms)");
        double prev_ess = 0, prev_n = 0;
        for (std::size_t n : { std::size_t(500), std::size_t(1000),
            std::size_t(2000), std::size_t(4000) })
        {
            std::vector<T> chain(n);
            for (std::size_t i = 0; i < n; ++i)
                chain[i] = T(1) + T(0.3) * std::sin(T(i) * T(0.07))
                + T(0.05) * std::cos(T(i) * T(0.31));
            const std::span<const T> sc(chain.data(), chain.size());
            std::vector<std::vector<T>> chains{ chain, chain, chain, chain };
            const std::span<const std::vector<T>> sp(chains.data(), chains.size());

            const double v_ms = median_ms([&] { g_sink = g_sink + lib::math::variance<T>(sc); }, 5);
            const double e_ms = median_ms([&] { g_sink = g_sink + lib::math::ess<T>(sc); }, 3);
            const double r_ms = median_ms([&] { g_sink = g_sink + lib::math::rhat<T>(sp); }, 5);
            std::printf("  %8zu %12.4f %12.4f %12.4f", n, v_ms, e_ms, r_ms);
            if (prev_ess > 0)
                std::printf("   ess growth %.2fx for %.1fx n",
                    e_ms / prev_ess, T(n) / T(prev_n));
            std::printf("\n");
            prev_ess = e_ms; prev_n = T(n);
        }
        std::printf("  quickly-mixing chain: ess grows ~linearly (early stop at small lag)\n");

        // random-walk-like chain: autocorrelation decays slowly, so the lag
        // loop runs close to n iterations => the quadratic worst case shows up.
        std::printf("  slow-mixing (very slow trend) chain:\n");
        std::printf("  %8s %12s %14s\n", "n", "ess(ms)", "growth");
        double prev = 0;
        for (std::size_t n : { std::size_t(1000), std::size_t(2000),
            std::size_t(4000) })
        {
            // very slow trend: sample autocorrelation stays positive over many
            // lags, so the early stop does NOT fire and k grows with n.
            std::vector<T> chain(n);
            for (std::size_t i = 0; i < n; ++i)
                chain[i] = std::sin(T(i) * T(0.0003))
                + T(0.001) * std::sin(T(i) * T(0.37));
            const std::span<const T> sc(chain.data(), chain.size());
            const double e_ms = median_ms([&] { g_sink = g_sink + lib::math::ess<T>(sc); }, 1);
            std::printf("  %8zu %12.4f", n, e_ms);
            if (prev > 0) { std::printf(" %13.2fx for 2.0x n", e_ms / prev); }
            std::printf("\n");
            prev = e_ms;
        }
        std::printf("  => sampling is O(n); ess is O(n*k) with an early stop.\n");
        std::printf("     k small on mixing chains (linear measured above),\n");
        std::printf("     k ~ n on sticky ones (quadratic measured above).\n");
    }

    // ==================================================================
    std::printf("--- [4] W scaling (m=4 chains, W only decides WHO claims) ---\n");
    {
        constexpr std::size_t M = 4;
        double base = 0;                 // set at W=1, from the SAME loop
        std::printf("  %6s %12s %10s %14s\n", "W", "run(ms)", "speedup", "rhat");
        std::vector<T> golden;
        for (std::size_t W : { std::size_t(1), std::size_t(2), std::size_t(4),
            std::size_t(8), std::size_t(16), std::size_t(64) })
        {
            lib::threadpool::bayesian<T> bp(p, cfg, M, W, SEED);
            const double ms = median_ms([&] { bp.run_chains(x0); }, 3);
            const std::vector<T> now{ bp.rhat(), bp.ess(0), bp.ess(3),
                                      bp.accept_rate(0), bp.mean_mc() };
            if (W == 1) { golden = now; base = ms; }
            bool ok = true;
            for (std::size_t i = 0; i < now.size(); ++i) ok &= bit_same(now[i], golden[i]);
            if (!ok) { ++fails; }
            std::printf("  %6zu %12.4f %9.2fx %14.9f %s\n",
                W, ms, base / ms, now[0], ok ? "" : "DRIFT");
        }
        std::printf("  => W > m yields no extra chains (m=%zu is the ceiling);\n", M);
        std::printf("     extra workers only pay thread-creation cost.\n");

        // same comparison on the mechanism-only executor, to show it is not
        // the model layer that decides the scaling shape
        auto run_mech = [&](std::size_t W) {
            lib::threadpool::mcmc<T> mp(cfg, M, W, SEED);
            return median_ms([&] { mp.run_chains(p.log_pi_theta_callable(), x0); }, 3);
            };
        const double mb = run_mech(1);
        std::printf("  mcmc_par: W=1 %.4f ms | W=4 %.4f ms | W=64 %.4f ms\n",
            mb, run_mech(4), run_mech(64));
    }

    // ==================================================================
    std::printf("--- [5] 4 serial chains vs one parallel 4-chain run ---\n");
    {
        constexpr std::size_t M = 4;
        const double serial_ms = median_ms([&] {
            for (std::size_t j = 0; j < M; ++j)
            {
                auto c = cfg;
                c.seed = lib::derive_seed(SEED, static_cast<std::uint64_t>(j));
                const auto r = p.run_posterior(c, x0);
                g_sink = g_sink + r.accept_rate + lib::math::ess<T>(
                    std::span<const T>(r.axis(0).data(), r.n_rows));
            }
            }, 3);

        lib::threadpool::mcmc<T> mp(cfg, M, 4, SEED);
        const double par_ms = median_ms([&] {
            mp.run_chains(p.log_pi_theta_callable(), x0);
            }, 3);
        std::printf("  serial 4 x run_posterior + ess : %10.4f ms\n", serial_ms);
        std::printf("  parallel mcmc_par (W=4)        : %10.4f ms\n", par_ms);
        std::printf("  speedup                        : %10.2f x\n", serial_ms / par_ms);
        // conservative: the par side ALSO does rhat + flatten + mean/variance
        // in consolidate(), work the serial side does not pay here.

        // cross-check: pooled diagnostics computed by the executor must match
        // the same quantities rebuilt from the four serial chains
        std::vector<std::vector<T>> serial_chains;
        for (std::size_t j = 0; j < M; ++j)
        {
            auto c = cfg;
            c.seed = lib::derive_seed(SEED, static_cast<std::uint64_t>(j));
            serial_chains.push_back(p.run_posterior(c, x0).axis(0));
        }
        const T rh = lib::math::rhat<T>(
            std::span<const std::vector<T>>(serial_chains.data(), serial_chains.size()));
        std::printf("  rhat serial=%.9f  par=%.9f\n", rh, mp.rhat());
        check("parallel rhat matches serial reconstruction", bit_same(rh, mp.rhat()));
    }

    std::printf("\nsink = %.6f (observable; prevents dead-code elimination)\n", g_sink);
    std::printf("=== FAILS = %d ===   (timings never contribute to FAILS)\n", fails);
    return fails != 0;
}
//test:
/*
=== bayesian perf comparison (wall-clock, informational) ===
cfg: n_iter=4000 burn_in=200 thin=5 sigma=0.60  SEED=0x9e3779b97f4a7c15

--- [1] closed-form conjugate vs MCMC ---
  closed-form report bundle :     0.0303 ms  (30300 ns / bundle)
  summarize_posterior (MCMC):     0.2929 ms
  conjugate saves            :        9.7 x
  closed=3.000000000  mc=2.982806769  |bias|=1.216 mcse
  MC mean agrees with closed form (6 mcse)               OK
--- [2] per-call cost of the six density functions ---
  log_pdf              66.8 ns / call
  pdf                  75.8 ns / call
  log_cdf             129.7 ns / call
  cdf                 140.5 ns / call
  log_sf              126.0 ns / call
  quantile(p)       23418.0 ns / call
  quantile / log_pdf = 350.6 x   (200 bisections x gamma_p)
--- [3] diagnostic cost vs chain length ---
         n variance(ms)      ess(ms)     rhat(ms)
       500       0.0007       0.0321       0.0042
      1000       0.0014       0.0647       0.0082   ess growth 2.02x for 2.0x n
      2000       0.0028       0.1526       0.0166   ess growth 2.36x for 2.0x n
      4000       0.0056       0.2984       0.0332   ess growth 1.96x for 2.0x n
  quickly-mixing chain: ess grows ~linearly (early stop at small lag)
  slow-mixing (very slow trend) chain:
         n      ess(ms)         growth
      1000       0.9445
      2000       3.8664          4.09x for 2.0x n
      4000      15.6603          4.05x for 2.0x n
  => sampling is O(n); ess is O(n*k) with an early stop.
     k small on mixing chains (linear measured above),
     k ~ n on sticky ones (quadratic measured above).
--- [4] W scaling (m=4 chains, W only decides WHO claims) ---
       W      run(ms)    speedup           rhat
       1       1.2765      1.00x    0.999988928
       2       0.8074      1.58x    0.999988928
       4       0.4344      2.94x    0.999988928
       8       0.4352      2.93x    0.999988928
      16       0.5941      2.15x    0.999988928
      64       9.1760      0.14x    0.999988928
  => W > m yields no extra chains (m=4 is the ceiling);
     extra workers only pay thread-creation cost.
  mcmc_par: W=1 1.3969 ms | W=4 0.4627 ms | W=64 0.8374 ms
--- [5] 4 serial chains vs one parallel 4-chain run ---
  serial 4 x run_posterior + ess :     1.1155 ms
  parallel mcmc_par (W=4)        :     0.4336 ms
  speedup                        :       2.57 x
  rhat serial=0.999988928  par=0.999988928
  parallel rhat matches serial reconstruction            OK

sink = -108453.382874 (observable; prevents dead-code elimination)
=== FAILS = 0 ===   (timings never contribute to FAILS)

*/
