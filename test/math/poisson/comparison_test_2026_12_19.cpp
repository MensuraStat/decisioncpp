#include "stat/poisson_par.h"
#include "stat/poisson_model.h"
#include "stat/poisson.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <span>
#include <string>
#include <thread>
#include <vector>

using D = double;
using Par = lib::threadpool::poisson_distribution<D>;
using Clock = std::chrono::steady_clock;

// Performance numbers are REPORTED, never asserted -- they are machine dependent.
// The few CHECK()s below are machine-independent correctness guards only.
static int g_total = 0, g_pass = 0, g_fail = 0;
static std::vector<std::string> g_fails;

#define CHECK(name, ...)                                                         \
    do {                                                                         \
        ++g_total;                                                               \
        if (__VA_ARGS__) { ++g_pass; std::cout << "  \033[32m[PASS]\033[0m " << name << "\n"; } \
        else { ++g_fail; g_fails.push_back(name);                                  \
               std::cout << "  \033[31m[FAIL]\033[0m " << name << "\n"; }         \
    } while (0)

static void section(const std::string& s)
{
    std::cout << "\n\033[1;36m--- " << s << " ---\033[0m\n";
}

// -----------------------------------------------------------------------------
// Independent serial block orchestration (same contract, no workers, no atomics).
// Used as the fairness baseline for "what the parallel layer actually costs".
// -----------------------------------------------------------------------------
namespace ref
{
    template <class T>
    std::vector<T> generate(T lambda, size_t total, uint64_t base_seed, size_t chunk)
    {
        std::vector<T> out(total, T{});
        if (total == 0) return out;
        const size_t nblk = (total + chunk - 1) / chunk;
        lib::math::poisson_distribution<T> pois(lambda);
        for (size_t blk = 0; blk < nblk; ++blk)
        {
            const size_t begin = blk * chunk;
            const size_t cnt = std::min(chunk, total - begin);
            auto rng = lib::gen_xoshiro256pp<uint64_t>(
                lib::derive_seed(base_seed, static_cast<uint64_t>(blk)));
            for (size_t k = 0; k < cnt; ++k)
                out[begin + k] = static_cast<T>(pois.sample(rng));
        }
        return out;
    }

    // Theoretical lower bound: one single stream, no block derivation at all.
    template <class T>
    std::vector<T> single_stream(T lambda, size_t total, uint64_t seed)
    {
        std::vector<T> out(total, T{});
        lib::math::poisson_distribution<T> pois(lambda);
        auto rng = lib::gen_xoshiro256pp<uint64_t>(seed);
        for (size_t k = 0; k < total; ++k) out[k] = static_cast<T>(pois.sample(rng));
        return out;
    }
}

static bool bit_equal_d(const std::vector<D>& a, const std::vector<D>& b)
{
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i)
        if (std::bit_cast<uint64_t>(a[i]) != std::bit_cast<uint64_t>(b[i])) return false;
    return true;
}
static D mean_of(const std::vector<D>& v)
{
    D s = 0; for (D x : v) s += x; return s / D(v.size());
}

// -----------------------------------------------------------------------------
// Benchmark harness: R repetitions, report min / median / max in milliseconds.
// Minimum is the standard robust estimator (least contaminated by scheduler noise).
// -----------------------------------------------------------------------------
struct Timing
{
    double min_ms, med_ms, max_ms;
    size_t n;
};

template <class F>
static Timing bench(int repeats, F&& f)
{
    std::vector<double> ms;
    ms.reserve(repeats);
    size_t n = 0;
    for (int r = 0; r < repeats; ++r)
    {
        const auto t0 = Clock::now();
        n = f();
        const auto t1 = Clock::now();
        ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(ms.begin(), ms.end());
    return Timing{ ms.front(), ms[ms.size() / 2], ms.back(), n };
}

static double mps(const Timing& t)   // million samples per second (median)
{
    return static_cast<double>(t.n) / (t.med_ms * 1000.0);
}
static double mps_min(const Timing& t) // best-case throughput
{
    return static_cast<double>(t.n) / (t.min_ms * 1000.0);
}

static void header(const std::string& title)
{
    std::cout << "  " << title << "\n"
        << "  " << std::left << std::setw(22) << "case"
        << std::right << std::setw(11) << "min(ms)"
        << std::setw(11) << "med(ms)"
        << std::setw(11) << "max(ms)"
        << std::setw(12) << "Msamp/s"
        << std::setw(11) << "speedup"
        << std::setw(11) << "eff(%)\n"
        << "  " << std::string(89, '-') << "\n";
}

static void row(const std::string& label, const Timing& t, double base_ms,
    double workers = 1.0, bool show_eff = true)
{
    const double sp = base_ms / t.med_ms;
    std::cout << "  " << std::left << std::setw(22) << label
        << std::right << std::fixed << std::setprecision(2)
        << std::setw(11) << t.min_ms << std::setw(11) << t.med_ms << std::setw(11) << t.max_ms
        << std::setw(12) << std::setprecision(3) << mps(t)
        << std::setw(11) << std::setprecision(2) << sp;
    if (show_eff) std::cout << std::setw(11) << std::setprecision(1) << (100.0 * sp / workers);
    else std::cout << std::setw(11) << "-";
    std::cout << "\n";
}

// Fixed parameters for the whole run.
static const D kLambda = 7.5;
static const uint64_t kSeed = 4242ULL;
static const size_t kChunk = 4096;
static const size_t kN = 200000;
static const int kRepeats = 5;

// Collected samples for the final machine-independent correctness guard.
static std::vector<std::vector<D>> g_collected;
static std::vector<D> g_baseline;

static size_t run_generate(size_t W, D lambda, size_t total, uint64_t seed, size_t chunk,
    bool collect = false)
{
    Par p(W);
    auto v = p.generate(lambda, total, seed, chunk);
    if (collect) g_collected.push_back(v);
    // Touch the result so the copy cannot be elided away by the optimizer.
    return v.size();
}

static size_t run_submit(size_t W, D lambda, size_t total, uint64_t seed, size_t chunk)
{
    Par p(W);
    std::vector<D> out(total);
    p.submit(lambda, std::span<D>(out), seed, chunk);
    return out.size();
}

// =============================================================================
int main()
{
    const unsigned hw = std::thread::hardware_concurrency();
    section("0. configuration");
    std::cout << "  hardware_concurrency = " << hw << "\n"
        << "  N = " << kN << " samples, repeats = " << kRepeats
        << ", lambda = " << kLambda << ", chunk = " << kChunk
        << ", seed = " << kSeed << "\n"
        << "  estimator: median (speedup/efficiency), min (best-case Msamp/s)\n"
        << "  NOTE: timings are reported, never asserted.\n";

    // ------------------------------------------------------------- 1 serial baseline
    section("1. serial baselines (no thread pool, no atomic claiming)");
    const Timing t_ref = bench(kRepeats, [&] {
        auto v = ref::generate(kLambda, kN, kSeed, kChunk); g_baseline = v; return v.size(); });
    const Timing t_single = bench(kRepeats, [&] {
        auto v = ref::single_stream(kLambda, kN, kSeed); return v.size(); });
    header("serial / N=" + std::to_string(kN));
    row("independent blocks", t_ref, t_ref.med_ms, 1.0, false);
    row("single stream (lb)", t_single, t_ref.med_ms, 1.0, false);
    std::cout << "    (block derivation overhead = "
        << std::fixed << std::setprecision(2) << (t_ref.med_ms - t_single.med_ms) << " ms, "
        << std::setprecision(1) << (100.0 * (t_ref.med_ms - t_single.med_ms) / t_single.med_ms)
        << "% over the single-stream lower bound)\n";

    // ------------------------------------------------------------- 2 W scaling
    section("2. worker-count scaling (W = 1 / 2 / 3 / 4 / 8 / 16)");
    const std::vector<size_t> Ws{ 1, 2, 3, 4, 8, 16 };
    std::vector<Timing> tw;
    tw.reserve(Ws.size());
    for (size_t W : Ws)
        tw.push_back(bench(kRepeats, [&] { return run_generate(W, kLambda, kN, kSeed, kChunk, W == 1); }));

    header("W scaling / speedup vs W=1 / eff = speedup/W");
    for (size_t i = 0; i < Ws.size(); ++i)
        row("W=" + std::to_string(Ws[i]), tw[i], tw[0].med_ms, static_cast<double>(Ws[i]));
    const double par_vs_serial = t_ref.med_ms / tw[0].med_ms;
    std::cout << "    (W=1 parallel layer vs independent serial blocks: "
        << std::fixed << std::setprecision(2) << par_vs_serial << "x)\n";
    const size_t best_idx = static_cast<size_t>(std::min_element(tw.begin(), tw.end(),
        [](const Timing& a, const Timing& b) { return a.med_ms < b.med_ms; }) - tw.begin());
    std::cout << "    (fastest W = " << Ws[best_idx] << ", "
        << std::setprecision(2) << (tw[0].med_ms / tw[best_idx].med_ms)
        << "x over W=1, best-case " << std::setprecision(3) << mps_min(tw[best_idx])
        << " Msamp/s on " << hw << " logical cores)\n";

    // ------------------------------------------------------------- 3 chunk sensitivity
    section("3. chunk-size sensitivity (W = 4, fixed N and seed)");
    const std::vector<size_t> chunks{ 256, 1024, 4096, 16384, 65536 };
    std::vector<Timing> tc;
    std::vector<size_t> nblks;
    header("chunk / nblk / effective W = min(4, nblk)");
    for (size_t ck : chunks)
    {
        tc.push_back(bench(kRepeats, [&] { return run_generate(4, kLambda, kN, kSeed, ck); }));
        nblks.push_back((kN + ck - 1) / ck);
    }
    for (size_t i = 0; i < chunks.size(); ++i)
    {
        const size_t effW = std::max<size_t>(1, std::min<size_t>(4, nblks[i]));
        std::cout << "  " << std::left << std::setw(22)
            << ("ck=" + std::to_string(chunks[i]) + " / " + std::to_string(nblks[i]) + "blk")
            << std::right << std::fixed << std::setprecision(2)
            << std::setw(11) << tc[i].min_ms << std::setw(11) << tc[i].med_ms
            << std::setw(11) << tc[i].max_ms
            << std::setw(12) << std::setprecision(3) << mps(tc[i])
            << std::setw(11) << std::setprecision(2) << (tc[2].med_ms / tc[i].med_ms)
            << std::setw(11) << "W=" + std::to_string(effW) << "\n";
    }
    std::cout << "    (ck=65536 gives only 4 blocks, exactly the W=4 cap; any larger chunk "
        "collapses nblk below W and serialises work. Small chunk raises atomic-claiming frequency.)\n";

    // ------------------------------------------------------------- 4 algorithm branches
    section("4. sampling-algorithm branch comparison (W = 4)");
    struct Branch { const char* label; D lambda; const char* algo; };
    const std::vector<Branch> branches{
        { "lambda=0.5",  D(0.5),  "Knuth" },
        { "lambda=4.5",  D(4.5),  "Knuth" },
        { "lambda=7.5",  D(7.5),  "Knuth" },
        { "lambda=9.99", D(9.99), "Knuth" },
        { "lambda=10",   D(10),   "AD" },
        { "lambda=25",   D(25),   "AD" },
        { "lambda=200",  D(200),  "AD" }
    };
    std::vector<Timing> tb;
    header("branch / algorithm threshold at lambda = 10");
    for (const auto& b : branches)
        tb.push_back(bench(kRepeats, [&] { return run_generate(4, b.lambda, kN, kSeed, kChunk); }));
    for (size_t i = 0; i < branches.size(); ++i)
    {
        std::cout << "  " << std::left << std::setw(22)
            << (std::string(branches[i].label) + " " + branches[i].algo)
            << std::right << std::fixed << std::setprecision(2)
            << std::setw(11) << tb[i].min_ms << std::setw(11) << tb[i].med_ms
            << std::setw(11) << tb[i].max_ms
            << std::setw(12) << std::setprecision(3) << mps(tb[i])
            << std::setw(11) << std::setprecision(2) << (tb[2].med_ms / tb[i].med_ms)
            << std::setw(11) << "-" << "\n";
    }
    std::cout << "    (Knuth cost ~ E[k] = lambda; AD cost ~ lambda exponential jumps; "
        "large lambda is inherently more expensive)\n";

    // ------------------------------------------------------------- 5 generate vs submit
    section("5. generate() vs submit() (return-by-value copy cost)");
    const Timing t_gen = bench(kRepeats, [&] { return run_generate(4, kLambda, kN, kSeed, kChunk); });
    const Timing t_sub = bench(kRepeats, [&] { return run_submit(4, kLambda, kN, kSeed, kChunk); });
    header("ownership / copy overhead");
    row("generate (owns+copy)", t_gen, t_gen.med_ms, 1.0, false);
    row("submit (borrowed)", t_sub, t_gen.med_ms, 1.0, false);
    std::cout << "    (generate() returns flat_ BY VALUE: extra "
        << std::fixed << std::setprecision(2) << (t_gen.med_ms - t_sub.med_ms)
        << " ms, " << std::setprecision(1)
        << (100.0 * (t_gen.med_ms - t_sub.med_ms) / t_sub.med_ms) << "% over submit)\n";

    // ------------------------------------------------------------- 6 correctness guards
    section("6. machine-independent correctness guards (the only CHECKs)");
    CHECK("baseline size == N", g_baseline.size() == kN);
    CHECK("baseline mean approx lambda", std::fabs(mean_of(g_baseline) - kLambda) < 0.05);
    CHECK("baseline matches independent serial reference",
        bit_equal_d(g_baseline, ref::generate(kLambda, kN, kSeed, kChunk)));
    CHECK("W=1 collected sample matches baseline",
        !g_collected.empty() && bit_equal_d(g_collected[0], g_baseline));
    bool all_w_ok = true;
    for (size_t W : Ws)
    {
        Par p(W);
        if (!bit_equal_d(p.generate(kLambda, kN, kSeed, kChunk), g_baseline)) all_w_ok = false;
    }
    CHECK("all W reproduce the same bits after the timing loop", all_w_ok);
    bool all_chunk_ok = true;
    for (size_t ck : chunks)
    {
        Par p(4);
        if (!bit_equal_d(p.generate(kLambda, kN, kSeed, ck),
            ref::generate(kLambda, kN, kSeed, ck))) all_chunk_ok = false;
    }
    CHECK("all chunk sizes match their own block reference", all_chunk_ok);
    bool all_branch_ok = true;
    for (const auto& b : branches)
    {
        Par p(4);
        auto v = p.generate(b.lambda, kN, kSeed, kChunk);
        if (v.size() != kN || std::fabs(mean_of(v) - b.lambda) > 0.1 * (1 + b.lambda / 25.0))
            all_branch_ok = false;
    }
    CHECK("all lambda branches produce statistically valid samples", all_branch_ok);
    CHECK("submit() output matches the same block reference", [&] {
        Par p(4); std::vector<D> out(kN);
        p.submit(kLambda, std::span<D>(out), kSeed, kChunk);
        return bit_equal_d(out, g_baseline); }());

    // ---------------------------------------------------------------- summary
    std::cout << "\n\033[1m==========================================================\033[0m\n";
    std::cout << "\033[1m Summary: " << g_pass << " / " << g_total << " passed\033[0m";
    if (g_fail) {
        std::cout << "  \033[31m" << g_fail << " FAILED\033[0m\n";
        for (auto& f : g_fails) std::cout << "   - " << f << "\n";
    }
    else std::cout << "  \033[32mALL GREEN\033[0m\n";
    std::cout << "\033[1m==========================================================\033[0m\n";
    std::cout << "  Best W = " << Ws[best_idx] << " | "
        << std::fixed << std::setprecision(2) << tw[best_idx].med_ms << " ms (median) | "
        << std::setprecision(2) << (tw[0].med_ms / tw[best_idx].med_ms) << "x vs W=1 | "
        << std::setprecision(3) << mps_min(tw[best_idx]) << " Msamp/s (best) | "
        << hw << " logical cores\n";
    std::cout << "  Timings are informational; only the correctness guards are contractual.\n";
    return g_fail ? 1 : 0;
}
//
// Test results:
/*
--- 0. configuration ---
  hardware_concurrency = 12
  N = 200000 samples, repeats = 5, lambda = 7.5, chunk = 4096, seed = 4242
  estimator: median (speedup/efficiency), min (best-case Msamp/s)
  NOTE: timings are reported, never asserted.

--- 1. serial baselines (no thread pool, no atomic claiming) ---
  serial / N=200000
  case                      min(ms)    med(ms)    max(ms)     Msamp/s    speedup    eff(%)
  -----------------------------------------------------------------------------------------
  independent blocks           6.36       6.42       7.58      31.152       1.00          -
  single stream (lb)           6.23       6.25       6.28      32.017       1.03          -
    (block derivation overhead = 0.17 ms, 2.8% over the single-stream lower bound)

--- 2. worker-count scaling (W = 1 / 2 / 3 / 4 / 8 / 16) ---
  W scaling / speedup vs W=1 / eff = speedup/W
  case                      min(ms)    med(ms)    max(ms)     Msamp/s    speedup    eff(%)
  -----------------------------------------------------------------------------------------
  W=1                          7.12       7.48       8.75      26.749       1.00      100.0
  W=2                          3.20       3.33       3.83      60.019       2.24      112.2
  W=3                          2.45       2.53       2.60      78.920       2.95       98.3
  W=4                          2.00       2.09       2.16      95.836       3.58       89.6
  W=8                          1.59       1.65       1.75     121.073       4.53       56.6
  W=16                         1.74       1.77       2.29     112.975       4.22       26.4
    (W=1 parallel layer vs independent serial blocks: 0.86x)
    (fastest W = 8, 4.53x over W=1, best-case 126.127 Msamp/s on 12 logical cores)

--- 3. chunk-size sensitivity (W = 4, fixed N and seed) ---
  chunk / nblk / effective W = min(4, nblk)
  case                      min(ms)    med(ms)    max(ms)     Msamp/s    speedup    eff(%)
  -----------------------------------------------------------------------------------------
  ck=256 / 782blk              1.97       2.12       2.49      94.135       0.99        W=4
  ck=1024 / 196blk             1.98       2.04       2.30      98.150       1.03        W=4
  ck=4096 / 49blk              2.00       2.09       2.17      95.534       1.00        W=4
  ck=16384 / 13blk             2.18       2.36       2.47      84.595       0.89        W=4
  ck=65536 / 4blk              2.60       2.73       2.81      73.236       0.77        W=4
    (ck=65536 gives only 4 blocks, exactly the W=4 cap; any larger chunk collapses nblk below W and serialises work. Small chunk raises atomic-claiming frequency.)

--- 4. sampling-algorithm branch comparison (W = 4) ---
  branch / algorithm threshold at lambda = 10
  case                      min(ms)    med(ms)    max(ms)     Msamp/s    speedup    eff(%)
  -----------------------------------------------------------------------------------------
  lambda=0.5 Knuth             0.92       0.97       1.02     206.334       2.17          -
  lambda=4.5 Knuth             1.72       1.86       2.31     107.556       1.13          -
  lambda=7.5 Knuth             1.96       2.10       2.22      95.057       1.00          -
  lambda=9.99 Knuth            2.37       2.48       2.49      80.805       0.85          -
  lambda=10 AD                 5.86       5.88       6.97      33.990       0.36          -
  lambda=25 AD                11.05      11.77      13.00      16.995       0.18          -
  lambda=200 AD               75.12      77.44      84.49       2.583       0.03          -
    (Knuth cost ~ E[k] = lambda; AD cost ~ lambda exponential jumps; large lambda is inherently more expensive)

--- 5. generate() vs submit() (return-by-value copy cost) ---
  ownership / copy overhead
  case                      min(ms)    med(ms)    max(ms)     Msamp/s    speedup    eff(%)
  -----------------------------------------------------------------------------------------
  generate (owns+copy)         1.81       1.96       2.08     102.041       1.00          -
  submit (borrowed)            1.80       1.90       2.01     105.419       1.03          -
    (generate() returns flat_ BY VALUE: extra 0.06 ms, 3.3% over submit)

--- 6. machine-independent correctness guards (the only CHECKs) ---
  [PASS] baseline size == N
  [PASS] baseline mean approx lambda
  [PASS] baseline matches independent serial reference
  [PASS] W=1 collected sample matches baseline
  [PASS] all W reproduce the same bits after the timing loop
  [PASS] all chunk sizes match their own block reference
  [PASS] all lambda branches produce statistically valid samples
  [PASS] submit() output matches the same block reference

==========================================================
 Summary: 8 / 8 passed  ALL GREEN
==========================================================
  Best W = 8 | 1.65 ms (median) | 4.53x vs W=1 | 126.127 Msamp/s (best) | 12 logical cores
  Timings are informational; only the correctness guards are contractual.
*/
