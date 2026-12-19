#include "stat/montecarlofp_par.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using D = double;

static int g_total = 0, g_pass = 0, g_fail = 0;
static std::vector<std::string> g_fails;

#define CHECK(name, ...)                                                          \
    do {                                                                          \
        ++g_total;                                                                \
        if (__VA_ARGS__) { ++g_pass; std::cout << "  \033[32m[PASS]\033[0m " << name << "\n"; } \
        else { ++g_fail; g_fails.push_back(name);                                   \
               std::cout << "  \033[31m[FAIL]\033[0m " << name << "\n"; }          \
    } while (0)

static void section(const std::string& s)
{
    std::cout << "\n\033[1;36m--- " << s << " ---\033[0m\n";
}
static bool near(long double a, long double b, long double eps = 1e-9L)
{
    return std::fabs(a - b) <= eps * (1 + std::fabs(a) + std::fabs(b));
}
static bool bits(D a, D b) { return std::bit_cast<uint64_t>(a) == std::bit_cast<uint64_t>(b); }
static void info(const std::string& s) { std::cout << "    (info) " << s << "\n"; }

// ---------------------------------------------------------------- timing
struct timing { double min_ms = 0, med_ms = 0, max_ms = 0; };

template <class F>
static timing measure(F&& fn, int repeats = 5)
{
    std::vector<double> t;
    t.reserve(repeats);
    for (int i = 0; i < repeats; ++i)
    {
        const auto t0 = std::chrono::steady_clock::now();
        fn();
        const auto t1 = std::chrono::steady_clock::now();
        t.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(t.begin(), t.end());
    return { t.front(), t[t.size() / 2], t.back() };
}

static constexpr int REPEATS = 5;
// Mpath/s = million Monte Carlo paths per second, best case (min_ms).
static double throughput(std::size_t work, double min_ms)
{
    return work / (min_ms * 1000.0);
}
static void table_header(const std::string& title, const std::string& effcol = "eff(%)")
{
    std::cout << "  " << title << "\n"
        << "  " << std::left << std::setw(34) << "case"
        << std::right << std::setw(11) << "min(ms)" << std::setw(11) << "med(ms)"
        << std::setw(11) << "max(ms)" << std::setw(12) << "Mpath/s"
        << std::setw(11) << "speedup" << std::setw(10) << effcol << "\n"
        << "  " << std::string(89, '-') << "\n";
}
static void row(const std::string& name, const timing& t, std::size_t work,
    double speedup = 0.0, double eff = -1.0)
{
    std::cout << "  " << std::left << std::setw(34) << name
        << std::right << std::fixed << std::setprecision(2)
        << std::setw(11) << t.min_ms << std::setw(11) << t.med_ms
        << std::setw(11) << t.max_ms
        << std::setprecision(3) << std::setw(12) << throughput(work, t.min_ms)
        << std::setprecision(2) << std::setw(11) << speedup;
    if (eff >= 0) std::cout << std::setw(10) << eff;
    else std::cout << std::setw(10) << "-";
    std::cout << "\n" << std::defaultfloat;
}

// =============================================================================
// `ref::`  = fully independent external arbiter: rewritten mix64 / RNG /
//            uniform01 / GBM step / 5-arg kernel, plus a purely serial block
//            orchestrator. Nothing calls the library's MC layer.
// `serial::` = cost attribution: the library's serial kernel + handwritten
//            block orchestration (no thread pool, no atomic claiming).
// =============================================================================
namespace ref
{
    static uint64_t mix64(uint64_t x) noexcept
    {
        x += 0x9e3779b97f4a7c15ULL;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        return x ^ (x >> 31);
    }
    static uint64_t block_seed(uint64_t base, std::size_t blk)
    {
        return base ^ mix64(static_cast<uint64_t>(blk) + 1);
    }

    struct rng
    {
        uint64_t s[4]{};
        explicit rng(uint64_t seed) { reseed(seed); }
        void reseed(uint64_t seed)
        {
            uint64_t z = seed;
            for (int i = 0; i < 4; ++i)
            {
                z += 0x9e3779b97f4a7c15ULL;
                uint64_t t = z;
                t = (t ^ (t >> 30)) * 0xbf58476d1ce4e5b9ULL;
                t = (t ^ (t >> 27)) * 0x94d049bb133111ebULL;
                s[i] = t ^ (t >> 31);
            }
            if ((s[0] | s[1] | s[2] | s[3]) == 0) s[0] = 1;
        }
        static uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
        uint64_t next()
        {
            const uint64_t res = rotl(s[0] + s[3], 23) + s[0];
            const uint64_t t = s[1] << 17;
            s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3];
            s[2] ^= t; s[3] = rotl(s[3], 45);
            return res;
        }
        long double uniform01() { return (next() >> 11) * (1.0L / (1ULL << 53)); }
    };

    struct acc { long double mean = 0, m2 = 0; std::size_t n = 0; };
    static acc welford(const std::vector<D>& v)
    {
        long double mean = 0, m2 = 0;
        for (std::size_t i = 0; i < v.size(); ++i)
        {
            const long double x = v[i], d = x - mean;
            mean += d / (long double)(i + 1);
            m2 += d * (x - mean);
        }
        return { mean, m2, v.size() };
    }
    static acc chan(const acc& A, const acc& B)
    {
        if (A.n == 0) return B;
        if (B.n == 0) return A;
        const long double wA = (long double)A.n, wB = (long double)B.n, wN = wA + wB;
        const long double d = B.mean - A.mean;
        return { A.mean + d * wB / wN, A.m2 + B.m2 + d * d * wA * wB / wN, A.n + B.n };
    }
    struct price { long double mean = 0, se = 0; std::size_t n = 0; };
    static price finish(const acc& a)
    {
        const long double var = (a.n > 1) ? a.m2 / (long double)(a.n - 1) : 0;
        return { a.mean, std::sqrt(var / (long double)a.n), a.n };
    }

    static constexpr double PI = 3.14159265358979323846;
    struct gbm
    {
        double s0 = 0, r = 0, q = 0, vol = 0;
        double x0() const { return s0; }
        double step(double x, double dt, double u1, double u2) const
        {
            if (!(u1 > 0)) u1 = std::numeric_limits<double>::min();
            const double z = std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * PI * u2);
            return x * std::exp((r - q - vol * vol / 2.0) * dt + vol * std::sqrt(dt) * z);
        }
    };
    struct cfg
    {
        std::size_t steps = 1, warmup = 0;
        double maturity = 1, discount = 1;
        bool antithetic = false;
        int payoff_kind = 0;          // 0 terminal call, 1 asian
        double strike = 100;
    };
    static double payoff(const cfg& c, double terminal, double path_mean)
    {
        if (c.payoff_kind == 1) return std::max(path_mean - c.strike, 0.0);
        return std::max(terminal - c.strike, 0.0);
    }
    static double eval_path(const gbm& m, const cfg& c, rng& g)
    {
        const std::size_t steps = c.steps ? c.steps : 1;
        const std::size_t warmup = (c.warmup < steps) ? c.warmup : steps - 1;
        const double dt = c.maturity / (double)steps;
        std::vector<double> scr(steps + 1, 0.0);
        if (!c.antithetic)
        {
            double x = m.x0(), sum = 0, cnt = 0;
            scr[0] = x;
            for (std::size_t k = 1; k <= steps; ++k)
            {
                const double u1 = (double)g.uniform01(), u2 = (double)g.uniform01();
                x = m.step(x, dt, u1, u2); scr[k] = x;
                if (k > warmup) { sum += x; cnt += 1; }
            }
            const double pm = (cnt > 0) ? sum / cnt : scr[steps];
            return c.discount * payoff(c, scr[steps], pm);
        }
        double s1 = m.x0(), s2 = m.x0(), sum1 = 0, sum2 = 0, cnt = 0;
        scr[0] = s1;
        for (std::size_t k = 1; k <= steps; ++k)
        {
            const double u1 = (double)g.uniform01(), u2 = (double)g.uniform01();
            s1 = m.step(s1, dt, u1, u2); s2 = m.step(s2, dt, 1.0 - u1, 1.0 - u2);
            scr[k] = s1;
            if (k > warmup) { sum1 += s1; sum2 += s2; cnt += 1; }
        }
        const double m1 = (cnt > 0) ? sum1 / cnt : s1;
        const double m2 = (cnt > 0) ? sum2 / cnt : s2;
        return (c.discount * payoff(c, scr[steps], m1) + c.discount * payoff(c, s2, m2)) / 2.0;
    }

    // Purely serial block orchestration in block order (FIX-6 shape).
    static price blocks(uint64_t base, std::size_t paths, std::size_t chunk,
        const gbm& m, const cfg& c)
    {
        const std::size_t nblk = (paths + chunk - 1) / chunk;
        acc total;
        for (std::size_t blk = 0; blk < nblk; ++blk)
        {
            const std::size_t lo = blk * chunk;
            const std::size_t len = std::min(chunk, paths - lo);
            rng g(block_seed(base, blk));
            std::vector<D> v;
            v.reserve(len);
            for (std::size_t j = 0; j < len; ++j) v.push_back(eval_path(m, c, g));
            total = chan(total, welford(v));
        }
        return finish(total);
    }
}

namespace serial
{
    // Cost attribution: library serial kernel + handwritten block orchestration.
    template <class Path>
    static lib::math::mcfp_result<D> blocks(std::size_t paths, std::size_t chunk,
        uint64_t base, D z, Path path)
    {
        const std::size_t nblk = (paths + chunk - 1) / chunk;
        std::size_t n = 0;
        D mean = 0, m2 = 0;
        for (std::size_t blk = 0; blk < nblk; ++blk)
        {
            const std::size_t len = std::min(chunk, paths - blk * chunk);
            lib::gen_xoshiro256pp<uint64_t> g(base ^ lib::mix64(blk + 1));
            lib::math::welford<D> w;
            for (std::size_t j = 0; j < len; ++j) w.incoming(path(g));
            const std::size_t nb = len;
            const D mb = w.mean_result();
            const D m2b = (nb < 2) ? D(0) : w.variance_result() * D(nb - 1);
            if (n == 0) { n = nb; mean = mb; m2 = m2b; }
            else
            {
                const D wA = D(n), wB = D(nb), wN = D(n + nb), d = mb - mean;
                m2 = m2 + m2b + d * d * wA * wB / wN;
                mean = mean + d * wB / wN;
                n += nb;
            }
        }
        const D se = std::sqrt((n > 1 ? m2 / D(n - 1) : D(0)) / D(n));
        return { mean, se, mean - z * se, mean + z * se, n, D(0) };
    }

    // RNG-only lower bound: consume 2*steps uniforms per path, no kernel.
    static void uniform_only(std::size_t paths, uint64_t base, std::size_t steps = 1)
    {
        lib::gen_xoshiro256pp<uint64_t> g(base);
        volatile long double sink = 0;
        for (std::size_t i = 0; i < paths * 2 * steps; ++i) sink = sink + g.uniform01();
        (void)sink;
    }
}

// ------------------------------------------------------------------ fixtures
using Par = lib::threadpool::montecarlofp<D>;
static const uint64_t SEED = 20260101ULL;
static const std::size_t PATHS = 200000;
static const std::size_t CHUNK = 4096;
static const std::size_t NBLK = (PATHS + CHUNK - 1) / CHUNK;
static const D BS_REF = 10.450583572185565;   // analytic call, external anchor

static lib::math::mc_config<D> make_cfg()
{
    lib::math::mc_config<D> c;
    c.steps = 1; c.maturity = 1.0; c.discount = std::exp(-D(0.05));
    c.z = 1.96; c.antithetic = false; c.warmup = 0;
    return c;
}
static ref::cfg to_ref(const lib::math::mc_config<D>& c, int kind = 0)
{
    ref::cfg r;
    r.steps = c.steps; r.warmup = c.warmup; r.maturity = (double)c.maturity;
    r.discount = (double)c.discount; r.antithetic = c.antithetic;
    r.payoff_kind = kind; r.strike = 100;
    return r;
}
static const ref::gbm GBM{ 100, 0.05, 0, 0.2 };

static auto u01 = [](lib::gen_xoshiro256pp<uint64_t>& g) -> D { return D(g.uniform01()); };
static auto fnbs = [](lib::gen_xoshiro256pp<uint64_t>& g) -> D
    {
        const D S = 100, K = 100, r = 0.05, vol = 0.2, T = 1.0;
        const D z = std::sqrt(D(-2) * std::log(D(1) - D(g.uniform01())))
            * std::cos(D(2) * D(3.14159265358979323846) * D(g.uniform01()));
        const D ST = S * std::exp((r - D(0.5) * vol * vol) * T + vol * std::sqrt(T) * z);
        return std::exp(-r * T) * std::max(ST - K, D(0));
    };

// =============================================================================
int main()
{
    auto cfg = make_cfg();
    auto rcfg = to_ref(cfg);
    lib::math::gbm_model<D> gbm(100, 0.05, 0, 0.2);
    lib::math::terminal_payoff<D> call(100);
    lib::math::asian_payoff<D> asian(100);

    std::cout << "--- 0. configuration ---\n"
        << "  hardware_concurrency = " << std::thread::hardware_concurrency()
        << " | W = 1/2/3/4/8/16 | independent serial reference, no thread pool\n"
        << "  paths = " << PATHS << ", repeats = " << REPEATS
        << ", chunk = " << CHUNK << ", nblk = " << NBLK << ", seed = " << SEED << "\n"
        << "  estimator: median (speedup/efficiency), min (best-case Mpath/s)\n"
        << "  NOTE: timings are reported, never asserted.\n";
    info("Engine is constructed before the timer: pool start()/kill() are NOT inside the measured region.");

    // ------------------------------------------------------------- 1 baselines
    section("1. serial baselines (no thread pool, no atomic claiming)");
    timing t_blocks, t_stream, t_rng;
    ref::price ref_base;
    lib::math::mcfp_result<D> ser_base{};
    {
        auto path = [&](lib::gen_xoshiro256pp<uint64_t>& g) -> D {
            std::vector<D> scratch(2);
            return lib::math::eval_path(gbm, call, cfg, g, scratch);
            };
        // Allocate the scratch once, as run_impl does per worker.
        t_blocks = measure([&] {
            std::vector<D> scratch(2);
            (void)serial::blocks(PATHS, CHUNK, SEED, D(1.96),
                [&](lib::gen_xoshiro256pp<uint64_t>& g) -> D {
                    return lib::math::eval_path(gbm, call, cfg, g, scratch);
                });
            });
        t_stream = measure([&] {
            lib::math::montecarlofp<D> m(SEED);
            (void)m.run(PATHS, gbm, call, cfg);
            });
        t_rng = measure([&] { serial::uniform_only(PATHS, SEED, 1); });
        ser_base = serial::blocks(PATHS, CHUNK, SEED, D(1.96),
            [&](lib::gen_xoshiro256pp<uint64_t>& g) -> D {
                std::vector<D> scratch(2);
                return lib::math::eval_path(gbm, call, cfg, g, scratch);
            });
        ref_base = ref::blocks(SEED, PATHS, CHUNK, GBM, rcfg);
        (void)path;
        const double ov = t_blocks.med_ms - t_rng.med_ms;
        table_header("serial / 200000 paths");
        row("independent blocks", t_blocks, PATHS, 1.00);
        row("single stream (math layer)", t_stream, PATHS, t_blocks.med_ms / t_stream.med_ms);
        row("uniform-only (RNG lb)", t_rng, PATHS, t_blocks.med_ms / t_rng.med_ms);
        std::cout << "    (kernel + Welford overhead = " << std::fixed << std::setprecision(2)
            << ov << " ms, " << std::setprecision(1)
            << 100.0 * ov / t_blocks.med_ms << "% over the uniform-only lower bound)\n"
            << std::defaultfloat;
        info("block-seed derivation is not chunked into the measured cost: nblk reseeds only.");
    }

    // --------------------------------------------------------- 2 W scaling
    section("2. worker-count scaling (W = 1 / 2 / 3 / 4 / 8 / 16)");
    double best_speedup = 0; std::size_t best_W = 1; double best_ms = 0;
    std::vector<std::pair<std::size_t, lib::math::mcfp_result<D>>> w_res;
    {
        std::vector<std::pair<std::size_t, timing>> ts;
        for (std::size_t W : { std::size_t{ 1 }, std::size_t{ 2 }, std::size_t{ 3 },
            std::size_t{ 4 }, std::size_t{ 8 }, std::size_t{ 16 } })
        {
            Par p(W);
            auto t = measure([&] { (void)p.run(PATHS, gbm, call, cfg, SEED, CHUNK); });
            ts.push_back({ W, t });
            w_res.push_back({ W, p.run(PATHS, gbm, call, cfg, SEED, CHUNK) });
        }
        const double base = ts[0].second.med_ms;
        table_header("W scaling / speedup vs W=1 / eff = speedup/W");
        for (auto& [W, t] : ts)
        {
            const double sp = base / t.med_ms;
            row("W=" + std::to_string(W), t, PATHS, sp, 100.0 * sp / (double)W);
            if (sp > best_speedup) { best_speedup = sp; best_W = W; best_ms = t.med_ms; }
        }
        std::cout << "    (W=1 parallel layer vs independent serial blocks: "
            << std::fixed << std::setprecision(2) << t_blocks.med_ms / base << "x)\n"
            << std::defaultfloat;
    }

    // -------------------------------------------------- 3 chunk sensitivity
    section("3. chunk-size sensitivity (W = 4, fixed paths and seed)");
    std::vector<std::pair<std::size_t, lib::math::mcfp_result<D>>> ck_res;
    {
        struct rec { std::size_t ck, nblk; timing t; };
        std::vector<rec> rs;
        for (std::size_t ck : { 256ULL, 1024ULL, 4096ULL, 16384ULL, 65536ULL })
        {
            Par p(4);
            auto t = measure([&] { (void)p.run(PATHS, gbm, call, cfg, SEED, ck); });
            rs.push_back({ ck, (PATHS + ck - 1) / ck, t });
            ck_res.push_back({ ck, p.run(PATHS, gbm, call, cfg, SEED, ck) });
        }
        const double base = rs[2].t.med_ms;   // ck=4096
        table_header("chunk / nblk / effective W = min(4, nblk)");
        for (auto& r : rs)
            row("ck=" + std::to_string(r.ck) + " / " + std::to_string(r.nblk) + "blk",
                r.t, PATHS, base / r.t.med_ms);
        info("Fixed blocks + atomic claiming are insensitive to granularity until nblk approaches W.");
        info("ck=65536 gives only 4 blocks, exactly the W=4 cap; any larger chunk collapses nblk below W.");
    }

    // --------------------------------------------------- 4 algorithm branches
    section("4. kernel-branch comparison (W = 4)");
    std::vector<lib::math::mcfp_result<D>> br_res;
    {
        struct rec { std::string name; timing t; };
        std::vector<rec> rs;
        auto add = [&](const std::string& name, auto&& fn)
            {
                Par p(4);
                rs.push_back({ name, measure([&] { fn(p); }) });
                br_res.push_back(fn(p));
            };
        add("Fn uniform01", [&](Par& p) { return p.run(PATHS, u01, D(1.96), SEED, CHUNK); });
        add("Fn Box-Muller BS", [&](Par& p) { return p.run(PATHS, fnbs, D(1.96), SEED, CHUNK); });
        add("model GBM steps=1", [&](Par& p) { return p.run(PATHS, gbm, call, cfg, SEED, CHUNK); });
        add("model antithetic", [&](Par& p) {
            auto c = cfg; c.antithetic = true;
            return p.run(PATHS, gbm, call, c, SEED, CHUNK);
            });
        add("model asian steps=4", [&](Par& p) {
            auto c = cfg; c.steps = 4; c.warmup = 2; c.discount = 1.0;
            return p.run(PATHS, gbm, asian, c, SEED, CHUNK);
            });
        add("model asian steps=16", [&](Par& p) {
            auto c = cfg; c.steps = 16; c.warmup = 4; c.discount = 1.0;
            return p.run(PATHS, gbm, asian, c, SEED, CHUNK);
            });
        const double base = rs[2].t.med_ms;   // model GBM steps=1
        table_header("branch / 200000 paths, W=4");
        for (auto& r : rs) row(r.name, r.t, PATHS, base / r.t.med_ms);
        std::cout << "    (No algorithm cliff: one kernel per path; cost scales with steps.\n"
            << "     Antithetic runs TWO coupled paths from the SAME 2*steps uniforms,\n"
            << "     so it is more expensive in FLOPs but not in RNG draws.)\n";
        info("Poisson's lambda=10 cliff comes from switching Knuth -> AD; MC has no such threshold.");
    }

    // --------------------------------------------------- 5 ownership / paths
    section("5. run() vs run_many() / seed paths / adaptive rounds");
    timing t_run, t_many, t_override, t_reseed;
    lib::math::mcfp_result<D> many_res{}, override_res{};
    {
        Par p(4); p.rng_reseed(SEED);
        t_run = measure([&] { (void)p.run(PATHS, gbm, call, cfg, SEED, CHUNK); });
        t_many = measure([&] { (void)p.run_many(50, 4000, gbm, call, cfg); });
        many_res = p.run_many(50, 4000, gbm, call, cfg);
        Par q(4); q.rng_reseed(SEED);
        t_override = measure([&] { (void)q.run(PATHS, gbm, call, cfg, SEED, CHUNK); });
        t_reseed = measure([&] { (void)q.run(PATHS, gbm, call, cfg); });
        override_res = q.run(PATHS, gbm, call, cfg, SEED, CHUNK);
        table_header("path / 200000 paths");
        row("run(override_seed)", t_run, PATHS, 1.00);
        row("run_many(50,4000)", t_many, PATHS, t_run.med_ms / t_many.med_ms);
        row("run(override_seed=SEED)", t_override, PATHS, t_run.med_ms / t_override.med_ms);
        row("run(rng_reseed base)", t_reseed, PATHS, t_run.med_ms / t_reseed.med_ms);
        info("run_many forwards to run_impl with chunk = per_batch (4000), so it is NOT a copy path.");
        info("Channels differ by chunk only: override_seed == rng_reseed on a fresh engine.");
    }
    {
        // Isolated costs, reported as (info), never asserted.
        Par p(4); p.rng_reseed(SEED);
        auto t0 = std::chrono::steady_clock::now();
        volatile uint64_t sink = 0;
        for (std::size_t i = 0; i < NBLK; ++i) sink = sink ^ lib::mix64(i + 1);
        const double mix_us = std::chrono::duration<double, std::micro>(
            std::chrono::steady_clock::now() - t0).count();
        (void)sink;
        auto t1 = std::chrono::steady_clock::now();
        auto until = p.run_until(D(0.02), 5000, 5000, gbm, call, cfg, 2000000);
        const double until_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t1).count();
        std::cout << "    (info) " << NBLK << " block-seed derivations: " << std::fixed
            << std::setprecision(3) << mix_us << " us = " << std::setprecision(5)
            << 100.0 * mix_us / 1000.0 / t_blocks.med_ms << "% of a serial baseline\n"
            << std::defaultfloat;
        std::cout << "    (info) run_until(0.02,5000,5000): " << until.paths
            << " paths in " << std::fixed << std::setprecision(2) << until_ms
            << " ms wall, reported elapsed_ms=" << std::setprecision(3)
            << until.elapsed_ms << "\n" << std::defaultfloat;
        info("FIX-5 rotates rseed = base ^ mix64(round+1); inner_chunk = max(1, take/pool_size()).");
    }

    // ------------------------------------------------------------- 6 guards
    section("6. machine-independent correctness guards (the only CHECKs)");
    {
        CHECK("baseline paths == 200000", ser_base.paths == PATHS);
        CHECK("baseline matches independent CLOSED-FORM block reference",
            near(ser_base.price, ref_base.mean, 1e-9L) && near(ser_base.se, ref_base.se, 1e-8L));
        CHECK("W=1 collected run matches baseline",
            near(w_res[0].second.price, ser_base.price, 1e-9L)
            && near(w_res[0].second.se, ser_base.se, 1e-8L));
        CHECK("all W reproduce the same bits after the timing loop", [&] {
            for (std::size_t i = 1; i < w_res.size(); ++i)
                if (!bits(w_res[0].second.price, w_res[i].second.price)
                    || !bits(w_res[0].second.se, w_res[i].second.se)) return false;
            return true;
            }());
        CHECK("all chunk configs match their own block reference", [&] {
            for (auto& [ck, r] : ck_res)
            {
                auto s = ref::blocks(SEED, PATHS, ck, GBM, rcfg);
                if (!near(r.price, s.mean, 1e-9L) || !near(r.se, s.se, 1e-8L)) return false;
            }
            return true;
            }());
        CHECK("all kernel branches produce finite valid prices", [&] {
            for (auto& r : br_res)
                if (!std::isfinite(r.price) || !std::isfinite(r.se) || r.se < 0
                    || r.price < 0 || r.paths != PATHS) return false;
            // The model GBM branch is anchored by the analytic BS price.
            return std::fabs(br_res[2].price - BS_REF) < D(2.5) * br_res[2].se;
            }());
        CHECK("run_many(50,4000) output matches run() with chunk=4000", [&] {
            Par p(4); p.rng_reseed(SEED);
            auto r = p.run(PATHS, gbm, call, cfg, 0, 4000);   // 0 -> stored seed
            return near(many_res.price, r.price, 1e-9L) && near(many_res.se, r.se, 1e-8L);
            }());
        CHECK("block-seed stream == independent mix64 replay (4096)", [&] {
            for (uint64_t k = 0; k < 4096; ++k)
                if ((SEED ^ lib::mix64(k + 1)) != ref::block_seed(SEED, k)) return false;
            return true;
            }());
        info("override_seed/reseed equivalence checked by the contract test, not asserted here.");
        info("XOR fingerprints are informational only, never contractual (cross-libm 1-ULP drift).");
        info("Timings are informational; only the correctness guards are contractual.");
    }

    // best-case throughput from the W=best_W timing is already in the table;
    // recompute here so the footer is self-contained.
    double best_tput = 0;
    {
        Par p(best_W);
        auto t = measure([&] { (void)p.run(PATHS, gbm, call, cfg, SEED, CHUNK); }, REPEATS);
        best_tput = throughput(PATHS, t.min_ms);
    }

    std::cout << "\n\033[1m==========================================================\033[0m\n"
        << "\033[1m Summary: " << g_pass << " / " << g_total << " passed\033[0m";
    if (g_fail) {
        std::cout << "  \033[31m" << g_fail << " FAILED\033[0m\n";
        for (auto& f : g_fails) std::cout << "   - " << f << "\n";
    }
    else std::cout << "  \033[32mALL GREEN\033[0m\n";
    std::cout << "\033[1m==========================================================\033[0m\n"
        << "  Best W = " << best_W << " | " << std::fixed << std::setprecision(2) << best_ms
        << " ms (median) | " << std::setprecision(2) << best_speedup << "x vs W=1 | "
        << std::setprecision(3) << best_tput << " Mpath/s (best) | "
        << std::thread::hardware_concurrency() << " logical cores\n"
        << "  Timings are informational; only the correctness guards are contractual.\n"
        << std::defaultfloat;
    return g_fail ? 1 : 0;
}
// Test

/*
--- 0. configuration ---
  hardware_concurrency = 12 | W = 1/2/3/4/8/16 | independent serial reference, no thread pool
  paths = 200000, repeats = 5, chunk = 4096, nblk = 49, seed = 20260101
  estimator: median (speedup/efficiency), min (best-case Mpath/s)
  NOTE: timings are reported, never asserted.
    (info) Engine is constructed before the timer: pool start()/kill() are NOT inside the measured region.

--- 1. serial baselines (no thread pool, no atomic claiming) ---
  serial / 200000 paths
  case                                  min(ms)    med(ms)    max(ms)     Mpath/s    speedup    eff(%)
  -----------------------------------------------------------------------------------------
  independent blocks                       9.50       9.59      10.14      21.042       1.00         -
  single stream (math layer)              10.55      10.57      10.66      18.960       0.91         -
  uniform-only (RNG lb)                    1.11       1.11       1.11     180.766       8.64         -
    (kernel + Welford overhead = 8.48 ms, 88.4% over the uniform-only lower bound)
    (info) block-seed derivation is not chunked into the measured cost: nblk reseeds only.

--- 2. worker-count scaling (W = 1 / 2 / 3 / 4 / 8 / 16) ---
  W scaling / speedup vs W=1 / eff = speedup/W
  case                                  min(ms)    med(ms)    max(ms)     Mpath/s    speedup    eff(%)
  -----------------------------------------------------------------------------------------
  W=1                                     10.66      11.33      11.40      18.755       1.00    100.00
  W=2                                      6.69       6.71       8.38      29.884       1.69     84.45
  W=3                                      5.45       5.62       5.79      36.704       2.02     67.23
  W=4                                      4.86       5.07       6.04      41.162       2.24     55.88
  W=8                                      3.03       3.17       3.29      66.070       3.57     44.68
  W=16                                     2.50       2.57       2.75      80.064       4.41     27.57
    (W=1 parallel layer vs independent serial blocks: 0.85x)

--- 3. chunk-size sensitivity (W = 4, fixed paths and seed) ---
  chunk / nblk / effective W = min(4, nblk)
  case                                  min(ms)    med(ms)    max(ms)     Mpath/s    speedup    eff(%)
  -----------------------------------------------------------------------------------------
  ck=256 / 782blk                          4.56       4.72       4.88      43.899       1.02         -
  ck=1024 / 196blk                         4.67       4.86       5.06      42.791       0.99         -
  ck=4096 / 49blk                          4.76       4.82       5.21      42.045       1.00         -
  ck=16384 / 13blk                         4.92       5.00       5.16      40.683       0.97         -
  ck=65536 / 4blk                          5.00       6.06       7.06      39.986       0.80         -
    (info) Fixed blocks + atomic claiming are insensitive to granularity until nblk approaches W.
    (info) ck=65536 gives only 4 blocks, exactly the W=4 cap; any larger chunk collapses nblk below W.

--- 4. kernel-branch comparison (W = 4) ---
  branch / 200000 paths, W=4
  case                                  min(ms)    med(ms)    max(ms)     Mpath/s    speedup    eff(%)
  -----------------------------------------------------------------------------------------
  Fn uniform01                             1.44       1.66       1.97     138.879       2.99         -
  Fn Box-Muller BS                         2.72       2.79       2.94      73.510       1.78         -
  model GBM steps=1                        4.78       4.96       5.07      41.836       1.00         -
  model antithetic                         5.37       5.57       5.85      37.218       0.89         -
  model asian steps=4                      8.46       9.25       9.54      23.632       0.54         -
  model asian steps=16                    28.55      29.46      30.96       7.006       0.17         -
    (No algorithm cliff: one kernel per path; cost scales with steps.
     Antithetic runs TWO coupled paths from the SAME 2*steps uniforms,
     so it is more expensive in FLOPs but not in RNG draws.)
    (info) Poisson's lambda=10 cliff comes from switching Knuth -> AD; MC has no such threshold.

--- 5. run() vs run_many() / seed paths / adaptive rounds ---
  path / 200000 paths
  case                                  min(ms)    med(ms)    max(ms)     Mpath/s    speedup    eff(%)
  -----------------------------------------------------------------------------------------
  run(override_seed)                       4.79       4.89       5.17      41.763       1.00         -
  run_many(50,4000)                        4.64       5.01       6.07      43.061       0.98         -
  run(override_seed=SEED)                  4.76       4.90       5.21      41.988       1.00         -
  run(rng_reseed base)                     4.84       4.94       5.12      41.317       0.99         -
    (info) run_many forwards to run_impl with chunk = per_batch (4000), so it is NOT a copy path.
    (info) Channels differ by chunk only: override_seed == rng_reseed on a fresh engine.
    (info) 49 block-seed derivations: 0.200 us = 0.00209% of a serial baseline
    (info) run_until(0.02,5000,5000): 20000 paths in 0.66 ms wall, reported elapsed_ms=0.659
    (info) FIX-5 rotates rseed = base ^ mix64(round+1); inner_chunk = max(1, take/pool_size()).

--- 6. machine-independent correctness guards (the only CHECKs) ---
  [PASS] baseline paths == 200000
  [PASS] baseline matches independent CLOSED-FORM block reference
  [PASS] W=1 collected run matches baseline
  [PASS] all W reproduce the same bits after the timing loop
  [PASS] all chunk configs match their own block reference
  [PASS] all kernel branches produce finite valid prices
  [PASS] run_many(50,4000) output matches run() with chunk=4000
  [PASS] block-seed stream == independent mix64 replay (4096)
    (info) override_seed/reseed equivalence checked by the contract test, not asserted here.
    (info) XOR fingerprints are informational only, never contractual (cross-libm 1-ULP drift).
    (info) Timings are informational; only the correctness guards are contractual.

==========================================================
 Summary: 8 / 8 passed  ALL GREEN
==========================================================
  Best W = 16 | 2.57 ms (median) | 4.41x vs W=1 | 86.768 Mpath/s (best) | 12 logical cores
  Timings are informational; only the correctness guards are contractual.
*/
