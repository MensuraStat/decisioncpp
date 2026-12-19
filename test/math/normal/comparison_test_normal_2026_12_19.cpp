#include "stat/normal_par.h"
#include "stat/normal_model.h"
#include "stat/normal.h"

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
#include <utility>
#include <vector>

using D = double;
using Par = lib::threadpool::normal_distribution<D>;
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
// Uses the SERIAL math layer lib::math::normal_distribution, so this isolates
// exactly what the thread pool + atomic block claiming costs.
//
//   nblk = ceil(total / chunk)
//   blk  -> gen_xoshiro256pp(derive_seed(seed, blk))
//   begin = blk * chunk, cnt = min(chunk, total - begin)
// -----------------------------------------------------------------------------
namespace ref
{
    static std::vector<D> generate(D mu, D sd, size_t total, uint64_t base_seed, size_t chunk)
    {
        std::vector<D> out(total, D{});
        if (total == 0) return out;
        const size_t nblk = (total + chunk - 1) / chunk;
        lib::math::normal_distribution<D> nor(mu, sd);
        for (size_t blk = 0; blk < nblk; ++blk)
        {
            const size_t begin = blk * chunk;
            const size_t cnt = std::min(chunk, total - begin);
            auto rng = lib::gen_xoshiro256pp<uint64_t>(
                lib::derive_seed(base_seed, static_cast<uint64_t>(blk)));
            for (size_t k = 0; k < cnt; ++k)
                out[begin + k] = nor.sample(rng);
        }
        return out;
    }

    // Theoretical lower bound: one continuous stream, no block derivation.
    static std::vector<D> single_stream(D mu, D sd, size_t total, uint64_t seed)
    {
        std::vector<D> out(total, D{});
        lib::math::normal_distribution<D> nor(mu, sd);
        auto rng = lib::gen_xoshiro256pp<uint64_t>(seed);
        for (size_t k = 0; k < total; ++k) out[k] = nor.sample(rng);
        return out;
    }

    // RNG-only lower bound: two uniform01() draws per Box-Muller sample,
    // no cos / log / sqrt and no vector writes. Quantifies the transform cost.
    static volatile D sink = 0;
    static size_t uniform_only(size_t total, uint64_t seed)
    {
        auto rng = lib::gen_xoshiro256pp<uint64_t>(seed);
        D s = 0;
        for (size_t i = 0; i < total; ++i)
        {
            s += static_cast<D>(rng.uniform01());
            s += static_cast<D>(rng.uniform01());
        }
        sink = s;
        return total;
    }
}
static bool bit_equal(const std::vector<D>& a, const std::vector<D>& b)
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
static D var_of(const std::vector<D>& v)
{
    D m = mean_of(v), s = 0; for (D x : v) s += (x - m) * (x - m);
    return s / D(v.size() - 1);
}

// -----------------------------------------------------------------------------
// Benchmark harness: R repetitions, report min / median / max in milliseconds.
// Median is the robust estimator for speedup/efficiency; min gives best-case
// throughput (least contaminated by scheduler noise).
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

static double mps(const Timing& t)       // million samples per second (median)
{
    return static_cast<double>(t.n) / (t.med_ms * 1000.0);
}
static double mps_min(const Timing& t)   // best-case throughput
{
    return static_cast<double>(t.n) / (t.min_ms * 1000.0);
}

static void header(const std::string& title)
{
    std::cout << "  " << title << "\n"
        << "  " << std::left << std::setw(26) << "case"
        << std::right << std::setw(11) << "min(ms)"
        << std::setw(11) << "med(ms)"
        << std::setw(11) << "max(ms)"
        << std::setw(12) << "Msamp/s"
        << std::setw(11) << "speedup"
        << std::setw(11) << "eff(%)\n"
        << "  " << std::string(93, '-') << "\n";
}

static void row(const std::string& label, const Timing& t, double base_ms,
    double workers = 1.0, bool show_eff = true)
{
    const double sp = base_ms / t.med_ms;
    std::cout << "  " << std::left << std::setw(26) << label
        << std::right << std::fixed << std::setprecision(2)
        << std::setw(11) << t.min_ms << std::setw(11) << t.med_ms << std::setw(11) << t.max_ms
        << std::setw(12) << std::setprecision(3) << mps(t)
        << std::setw(11) << std::setprecision(2) << sp;
    if (show_eff) std::cout << std::setw(11) << std::setprecision(1) << (100.0 * sp / workers);
    else std::cout << std::setw(11) << "-";
    std::cout << "\n";
}

// Fixed parameters for the whole run (mirrors poisson_par_bench.cpp).
static const D kMu = 1.5, kSd = 2.5;
static const uint64_t kSeed = 4242ULL;
static const size_t kChunk = 4096;
static const size_t kN = 200000;
static const int kRepeats = 5;

// Collected in a separate verification pass after all timing loops, so the
// measured numbers are not polluted by the guard work.
static std::vector<D> g_baseline;                                  // ref::generate
static std::vector<std::vector<D>> g_collected;                    // W scaling
static std::vector<std::vector<D>> g_chunk_out;                    // chunk sensitivity
static std::vector<std::pair<std::pair<D, D>, std::vector<D>>> g_branch_out;  // (mu,sd) -> samples
static std::vector<D> g_borrowed;                                 // generate_into

static size_t run_generate(size_t W, D mu, D sd, size_t total, uint64_t seed, size_t chunk)
{
    Par p(W);
    auto v = p.generate(mu, sd, total, seed, chunk);
    return v.size();
}
static size_t run_into(size_t W, D mu, D sd, size_t total, uint64_t seed, size_t chunk)
{
    Par p(W);
    std::vector<D> out(total);
    p.generate_into(mu, sd, std::span<D>(out), seed, chunk);
    return out.size();
}

// =============================================================================
int main()
{
    const unsigned hw = std::thread::hardware_concurrency();
    section("0. configuration");
    std::cout << "  hardware_concurrency = " << hw << "\n"
        << "  N = " << kN << " samples, repeats = " << kRepeats
        << ", mu = " << kMu << ", sd = " << kSd
        << ", chunk = " << kChunk << ", seed = " << kSeed << "\n"
        << "  estimator: median (speedup/efficiency), min (best-case Msamp/s)\n"
        << "  NOTE: timings are reported, never asserted.\n";

    // ------------------------------------------------------------- 1 serial baseline
    section("1. serial baselines (no thread pool, no atomic claiming)");
    const Timing t_ref = bench(kRepeats, [&] {
        auto v = ref::generate(kMu, kSd, kN, kSeed, kChunk); return v.size(); });
    const Timing t_single = bench(kRepeats, [&] {
        auto v = ref::single_stream(kMu, kSd, kN, kSeed); return v.size(); });
    const Timing t_rng = bench(kRepeats, [&] {
        return ref::uniform_only(kN, kSeed); });
    header("serial / N=" + std::to_string(kN));
    row("independent blocks", t_ref, t_ref.med_ms, 1.0, false);
    row("single stream (lb)", t_single, t_ref.med_ms, 1.0, false);
    row("uniform01 only (rng lb)", t_rng, t_ref.med_ms, 1.0, false);
    // Isolate the TRUE cost of block seed derivation (49 derive_seed + rng init,
    // no sampling). This separates it from the loop-structure effect below.
    const size_t nblk_base = (kN + kChunk - 1) / kChunk;
    const int seed_reps = 200;   // amplify above the clock resolution
    const Timing t_seeds = bench(kRepeats, [&] {
        volatile uint64_t s = 0;
        for (int rep = 0; rep < seed_reps; ++rep)
            for (size_t blk = 0; blk < nblk_base; ++blk)
            {
                auto r = lib::gen_xoshiro256pp<uint64_t>(lib::derive_seed(kSeed, blk));
                s = s + r.state();
            }
        return nblk_base;
        });
    const double seed_us = t_seeds.med_ms * 1000.0 / seed_reps;
    std::cout << "    (actual seed derivation for " << nblk_base << " blocks = "
        << std::fixed << std::setprecision(3) << seed_us << " us, "
        << std::setprecision(4) << (100.0 * (seed_us / 1000.0) / t_ref.med_ms)
        << "% of the serial baseline -- effectively free)\n"
        << "    (blocked-loop overhead = " << std::setprecision(2)
        << (t_ref.med_ms - t_single.med_ms) << " ms, "
        << std::setprecision(1) << (100.0 * (t_ref.med_ms - t_single.med_ms) / t_single.med_ms)
        << "% over the single-stream lower bound: per-block rng construction +\n"
        << "     loop structure limits compiler optimisation, NOT derive_seed cost)\n"
        << "    (Box-Muller transform cost = "
        << std::setprecision(1) << (t_ref.med_ms / t_rng.med_ms)
        << "x the RNG-only lower bound: cos + log + sqrt + two uniforms)\n" << std::defaultfloat;

    // ------------------------------------------------------------- 2 W scaling
    section("2. worker-count scaling (W = 1 / 2 / 3 / 4 / 8 / 16)");
    const size_t Ws[] = { 1, 2, 3, 4, 8, 16 };
    std::vector<Timing> t_w;
    for (size_t W : Ws)
        t_w.push_back(bench(kRepeats, [&] { return run_generate(W, kMu, kSd, kN, kSeed, kChunk); }));
    header("W scaling / speedup vs W=1 / eff = speedup/W");
    for (size_t i = 0; i < std::size(Ws); ++i)
        row("W=" + std::to_string(Ws[i]), t_w[i], t_w[0].med_ms, static_cast<double>(Ws[i]));
    size_t best_i = 0;
    for (size_t i = 1; i < t_w.size(); ++i) if (t_w[i].med_ms < t_w[best_i].med_ms) best_i = i;
    std::cout << "    (W=1 parallel layer vs independent serial blocks: "
        << std::fixed << std::setprecision(2) << (t_ref.med_ms / t_w[0].med_ms) << "x)\n"
        << "    (fastest W = " << Ws[best_i] << ", "
        << std::setprecision(2) << (t_w[0].med_ms / t_w[best_i].med_ms) << "x over W=1, best-case "
        << std::setprecision(3) << mps_min(t_w[best_i]) << " Msamp/s on " << hw
        << " logical cores)\n" << std::defaultfloat;

    // ------------------------------------------------------------- 3 chunk sensitivity
    section("3. chunk-size sensitivity (W = 4, fixed N and seed)");
    const size_t cks[] = { 256, 1024, 4096, 16384, 65536 };
    std::vector<Timing> t_ck;
    for (size_t ck : cks)
        t_ck.push_back(bench(kRepeats, [&] { return run_generate(4, kMu, kSd, kN, kSeed, ck); }));
    header("chunk / nblk / effective W = min(4, nblk)");
    for (size_t i = 0; i < std::size(cks); ++i)
    {
        const size_t nblk = (kN + cks[i] - 1) / cks[i];
        row("ck=" + std::to_string(cks[i]) + " / " + std::to_string(nblk) + "blk",
            t_ck[i], t_ck[2].med_ms, 1.0, false);
    }
    std::cout << "    (ck=65536 gives only " << (kN + 65536 - 1) / 65536
        << " blocks, exactly the W=4 cap; any larger chunk collapses nblk below W and serialises work.\n"
        << "     Small chunk raises atomic-claiming frequency.)\n";

    // ------------------------------------------------------------- 4 Box-Muller / parameter invariance
    section("4. Box-Muller cost / parameter invariance (W = 4)");
    // Unlike poisson (Knuth vs Ahrens-Dieter at lambda=10), the normal sampler has
    // NO algorithm threshold: cos/log/sqrt are paid once per sample regardless of
    // (mu, sd). This table quantifies that flat cost across extreme parameters.
    struct Branch { const char* name; D mu, sd; };
    const Branch branches[] = {
        { "mu=0 sd=1 (standard)", 0.0, 1.0 },
        { "mu=1.5 sd=2.5 (base)", kMu, kSd },
        { "mu=-3.25 sd=0.75", -3.25, 0.75 },
        { "mu=1e6 sd=1e-3", D(1e6), D(1e-3) },
        { "mu=0 sd=100", 0.0, 100.0 }
    };
    std::vector<Timing> t_br;
    for (const Branch& b : branches)
        t_br.push_back(bench(kRepeats, [&] { return run_generate(4, b.mu, b.sd, kN, kSeed, kChunk); }));
    header("branch / no threshold at lambda-like switch (normal has one algorithm)");
    for (size_t i = 0; i < std::size(branches); ++i)
        row(branches[i].name, t_br[i], t_br[1].med_ms, 1.0, false);
    double lo = t_br[0].med_ms, hi = t_br[0].med_ms;
    for (const auto& t : t_br) { lo = std::min(lo, t.med_ms); hi = std::max(hi, t.med_ms); }
    std::cout << "    (spread across all (mu, sd) = " << std::fixed << std::setprecision(1)
        << (100.0 * (hi - lo) / lo) << "% -- affine transform mu + sd*Z is free;\n"
        << "     contrast poisson: crossing lambda=10 costs ~2.4x from the algorithm switch)\n" << std::defaultfloat;

    // ------------------------------------------------------------- 5 generate vs generate_into
    section("5. generate() vs generate_into() (return-by-value copy cost)");
    const Timing t_gen = bench(kRepeats, [&] { return run_generate(4, kMu, kSd, kN, kSeed, kChunk); });
    const Timing t_into = bench(kRepeats, [&] { return run_into(4, kMu, kSd, kN, kSeed, kChunk); });
    header("ownership / copy overhead");
    row("generate (owns+copy)", t_gen, t_gen.med_ms, 1.0, false);
    row("generate_into (borrowed)", t_into, t_gen.med_ms, 1.0, false);
    std::cout << "    (generate() returns flat_ BY VALUE: extra " << std::fixed << std::setprecision(2)
        << (t_gen.med_ms - t_into.med_ms) << " ms, " << std::setprecision(1)
        << (100.0 * (t_gen.med_ms - t_into.med_ms) / t_into.med_ms)
        << "% over generate_into)\n" << std::defaultfloat;

    // ------------------------------------------------------------- 6 correctness guards
    section("6. machine-independent correctness guards (the only CHECKs)");
    // Separate verification pass: every timed configuration is re-run once and
    // compared against the independent serial reference.
    g_baseline = ref::generate(kMu, kSd, kN, kSeed, kChunk);
    for (size_t W : Ws) { Par p(W); g_collected.push_back(p.generate(kMu, kSd, kN, kSeed, kChunk)); }
    for (size_t ck : cks) { Par p(4); g_chunk_out.push_back(p.generate(kMu, kSd, kN, kSeed, ck)); }
    for (const Branch& b : branches)
    {
        Par p(4);
        g_branch_out.push_back({ { b.mu, b.sd }, p.generate(b.mu, b.sd, kN, kSeed, kChunk) });
    }
    {
        Par p(4);
        g_borrowed.resize(kN);
        p.generate_into(kMu, kSd, std::span<D>(g_borrowed), kSeed, kChunk);
    }

    CHECK("baseline size == N", g_baseline.size() == kN);
    CHECK("baseline mean approx mu, variance approx sd^2",
        std::fabs(mean_of(g_baseline) - kMu) < 0.03 &&
        std::fabs(var_of(g_baseline) - kSd * kSd) < 0.15);
    CHECK("W=1 collected sample matches independent serial baseline (bit-identical)",
        bit_equal(g_collected[0], g_baseline));
    CHECK("all W reproduce the same bits after the timing loop", [&] {
        for (const auto& v : g_collected) if (!bit_equal(v, g_baseline)) return false;
        return true; }());
    CHECK("all chunk sizes match their own block reference", [&] {
        for (size_t i = 0; i < std::size(cks); ++i)
            if (!bit_equal(g_chunk_out[i], ref::generate(kMu, kSd, kN, kSeed, cks[i]))) return false;
        return true; }());
    CHECK("all (mu, sd) branches produce statistically valid samples", [&] {
        for (const auto& [par, v] : g_branch_out)
        {
            const D mu = par.first, sd = par.second;
            if (v.size() != kN) return false;
            if (std::fabs(mean_of(v) - mu) > std::fabs(mu) * 1e-9 + sd * 0.02) return false;
            if (std::fabs(var_of(v) - sd * sd) > sd * sd * 0.04 + 1e-6) return false;
            for (D x : v) if (!std::isfinite(x)) return false;
        }
        return true; }());
    CHECK("generate_into() borrowed output matches the same block reference",
        bit_equal(g_borrowed, g_baseline));
    CHECK("get_all_ref() zero-copy view equals generate() return (bit-identical)", [&] {
        Par p(4);
        auto v = p.generate(kMu, kSd, 10000, kSeed, kChunk);
        auto s = p.get_all_ref();
        if (s.data() != p.begin() || s.size() != v.size()) return false;
        for (size_t i = 0; i < v.size(); ++i)
            if (std::bit_cast<uint64_t>(v[i]) != std::bit_cast<uint64_t>(s[i])) return false;
        return true; }());

    // ---------------------------------------------------------------- summary
    std::cout << "\n\033[1m==========================================================\033[0m\n"
        << "\033[1m Summary: " << g_pass << " / " << g_total << " passed\033[0m";
    if (g_fail) {
        std::cout << "  \033[31m" << g_fail << " FAILED\033[0m\n";
        for (auto& f : g_fails) std::cout << "   - " << f << "\n";
    }
    else {
        std::cout << "  \033[32mALL GREEN\033[0m\n";
    }
    std::cout << "\033[1m==========================================================\033[0m\n";
    std::cout << "  Best W = " << Ws[best_i] << " | " << std::fixed << std::setprecision(2)
        << t_w[best_i].med_ms << " ms (median) | " << std::setprecision(2)
        << (t_w[0].med_ms / t_w[best_i].med_ms) << "x vs W=1 | "
        << std::setprecision(3) << mps_min(t_w[best_i]) << " Msamp/s (best) | "
        << hw << " logical cores\n"
        << "  Timings are informational; only the correctness guards are contractual.\n";
    return g_fail ? 1 : 0;
}
// Test results :
/*

--- 0. configuration ---
  hardware_concurrency = 12
  N = 200000 samples, repeats = 5, mu = 1.5, sd = 2.5, chunk = 4096, seed = 4242
  estimator: median (speedup/efficiency), min (best-case Msamp/s)
  NOTE: timings are reported, never asserted.

--- 1. serial baselines (no thread pool, no atomic claiming) ---
  serial / N=200000
  case                          min(ms)    med(ms)    max(ms)     Msamp/s    speedup    eff(%)
  ---------------------------------------------------------------------------------------------
  independent blocks               3.65       3.73       4.52      53.609       1.00          -
  single stream (lb)               3.76       3.82       4.00      52.423       0.98          -
  uniform01 only (rng lb)          3.66       3.67       3.69      54.569       1.02          -
    (actual seed derivation for 49 blocks = 0.220 us, 0.0059% of the serial baseline -- effectively free)
    (blocked-loop overhead = -0.08 ms, -2.2% over the single-stream lower bound: per-block rng construction +
     loop structure limits compiler optimisation, NOT derive_seed cost)
    (Box-Muller transform cost = 1.0x the RNG-only lower bound: cos + log + sqrt + two uniforms)

--- 2. worker-count scaling (W = 1 / 2 / 3 / 4 / 8 / 16) ---
  W scaling / speedup vs W=1 / eff = speedup/W
  case                          min(ms)    med(ms)    max(ms)     Msamp/s    speedup    eff(%)
  ---------------------------------------------------------------------------------------------
  W=1                              4.80       5.03       5.43      39.792       1.00      100.0
  W=2                              2.71       3.04       3.29      65.846       1.65       82.7
  W=3                              2.15       2.45       2.68      81.706       2.05       68.4
  W=4                              1.91       2.01       2.05      99.315       2.50       62.4
  W=8                              1.64       1.79       1.89     111.713       2.81       35.1
  W=16                             1.91       1.99       2.25     100.366       2.52       15.8
    (W=1 parallel layer vs independent serial blocks: 0.74x)
    (fastest W = 8, 2.81x over W=1, best-case 122.220 Msamp/s on 12 logical cores)

--- 3. chunk-size sensitivity (W = 4, fixed N and seed) ---
  chunk / nblk / effective W = min(4, nblk)
  case                          min(ms)    med(ms)    max(ms)     Msamp/s    speedup    eff(%)
  ---------------------------------------------------------------------------------------------
  ck=256 / 782blk                  1.98       2.11       2.52      94.719       0.94          -
  ck=1024 / 196blk                 1.93       1.96       2.09     102.150       1.01          -
  ck=4096 / 49blk                  1.90       1.98       2.36     100.771       1.00          -
  ck=16384 / 13blk                 2.02       2.13       2.35      94.073       0.93          -
  ck=65536 / 4blk                  2.23       2.35       2.59      84.947       0.84          -
    (ck=65536 gives only 4 blocks, exactly the W=4 cap; any larger chunk collapses nblk below W and serialises work.
     Small chunk raises atomic-claiming frequency.)

--- 4. Box-Muller cost / parameter invariance (W = 4) ---
  branch / no threshold at lambda-like switch (normal has one algorithm)
  case                          min(ms)    med(ms)    max(ms)     Msamp/s    speedup    eff(%)
  ---------------------------------------------------------------------------------------------
  mu=0 sd=1 (standard)             2.01       2.15       2.90      92.989       0.96          -
  mu=1.5 sd=2.5 (base)             1.98       2.06       2.40      97.125       1.00          -
  mu=-3.25 sd=0.75                 1.99       2.03       2.33      98.590       1.02          -
  mu=1e6 sd=1e-3                   1.98       2.08       2.12      96.270       0.99          -
  mu=0 sd=100                      1.83       1.96       2.08     102.249       1.05          -
    (spread across all (mu, sd) = 10.0% -- affine transform mu + sd*Z is free;
     contrast poisson: crossing lambda=10 costs ~2.4x from the algorithm switch)

--- 5. generate() vs generate_into() (return-by-value copy cost) ---
  ownership / copy overhead
  case                          min(ms)    med(ms)    max(ms)     Msamp/s    speedup    eff(%)
  ---------------------------------------------------------------------------------------------
  generate (owns+copy)             1.94       2.06       2.36      97.205       1.00          -
  generate_into (borrowed)         1.48       1.53       1.97     130.993       1.35          -
    (generate() returns flat_ BY VALUE: extra 0.53 ms, 34.8% over generate_into)

--- 6. machine-independent correctness guards (the only CHECKs) ---
  [PASS] baseline size == N
  [PASS] baseline mean approx mu, variance approx sd^2
  [PASS] W=1 collected sample matches independent serial baseline (bit-identical)
  [PASS] all W reproduce the same bits after the timing loop
  [PASS] all chunk sizes match their own block reference
  [PASS] all (mu, sd) branches produce statistically valid samples
  [PASS] generate_into() borrowed output matches the same block reference
  [PASS] get_all_ref() zero-copy view equals generate() return (bit-identical)

==========================================================
 Summary: 8 / 8 passed  ALL GREEN
==========================================================
  Best W = 8 | 1.79 ms (median) | 2.81x vs W=1 | 122.220 Msamp/s (best) | 12 logical cores
  Timings are informational; only the correctness guards are contractual.
*/
