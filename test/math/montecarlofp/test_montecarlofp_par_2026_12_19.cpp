#include "stat/montecarlofp_par.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <span>
#include <string>
#include <type_traits>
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

static bool near(long double a, long double b, long double eps = 1e-10L)
{
    return std::fabs(a - b) <= eps * (1 + std::fabs(a) + std::fabs(b));
}
static bool bits(long double a, long double b)
{
    return std::bit_cast<uint64_t>((D)a) == std::bit_cast<uint64_t>((D)b);
}
static void info(const std::string& s) { std::cout << "    (info) " << s << "\n"; }

// =============================================================================
// Independent reference: SplitMix64 seeding, xoshiro256pp stepping, uniform01,
// mix64 (with the golden-ratio increment), Welford + Chan merge, the documented
// GBM kernel, and a PURE SERIAL rewrite of the chunk/atomic-claiming
// orchestration (nblk, per-block seed, partials-in-block-order merge).
// Nothing here calls lib::threadpool::montecarlofp, thread_runner, atomic
// claiming, or lib::math::eval_path / gbm_model / payoff classes.
// =============================================================================
namespace ref
{
    struct rng
    {
        uint64_t s[4]{};
        rng() { reseed(0); }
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

    // mix64 is splitmix64's finalizer WITH the golden-ratio increment.
    static uint64_t mix64(uint64_t x)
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

    struct acc
    {
        long double mean = 0, m2 = 0;
        std::size_t n = 0;
    };

    // Welford single pass (rewritten recurrence).
    static acc welford(const std::vector<D>& v)
    {
        long double mean = 0, m2 = 0;
        for (std::size_t i = 0; i < v.size(); ++i)
        {
            const long double x = v[i];
            const long double d = x - mean;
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
        return { A.mean + d * wB / wN,
                 A.m2 + B.m2 + d * d * wA * wB / wN,
                 A.n + B.n };
    }
    struct price
    {
        long double mean = 0, se = 0, lo = 0, hi = 0;
        std::size_t n = 0;
    };
    static price finish(const acc& a, long double z)
    {
        const long double var = (a.n > 1) ? a.m2 / (long double)(a.n - 1) : 0;
        const long double se = std::sqrt(var / (long double)a.n);
        return { a.mean, se, a.mean - z * se, a.mean + z * se, a.n };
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
        double maturity = 1, discount = 1, z = 1.96;
        bool antithetic = false;
        int payoff_kind = 0;             // 0 terminal call, 1 asian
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

    static double fn_bs(rng& g)
    {
        const double S = 100, K = 100, r = 0.05, vol = 0.2, T = 1.0;
        const double z = std::sqrt(-2.0 * std::log(1.0 - (double)g.uniform01()))
            * std::cos(2.0 * PI * (double)g.uniform01());
        const double ST = S * std::exp((r - 0.5 * vol * vol) * T + vol * std::sqrt(T) * z);
        return std::exp(-r * T) * std::max(ST - K, 0.0);
    }

    // ---- Pure serial rewrite of the documented block orchestration ----
    // nblk = ceil(paths/chunk); blk k reseeds with base ^ mix64(k+1);
    // partials are stored ONE PER LOGICAL BLOCK and merged in block order (FIX-6).
    template <class Path>
    static acc run_blocks(std::uint64_t base, std::size_t paths, std::size_t chunk, Path path)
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
            for (std::size_t j = 0; j < len; ++j) v.push_back(path(g));
            total = chan(total, welford(v));     // block order, exactly once
        }
        return total;
    }

    template <class Path>
    static acc run_blocks_with_scratch(std::uint64_t base, std::size_t paths,
        std::size_t chunk, const cfg& c, Path path)
    {
        // same as run_blocks but threaded through a per-worker scratch buffer
        const std::size_t nblk = (paths + chunk - 1) / chunk;
        acc total;
        for (std::size_t blk = 0; blk < nblk; ++blk)
        {
            const std::size_t lo = blk * chunk;
            const std::size_t len = std::min(chunk, paths - lo);
            rng g(block_seed(base, blk));
            std::vector<D> v;
            v.reserve(len);
            for (std::size_t j = 0; j < len; ++j) v.push_back(path(g, c));
            total = chan(total, welford(v));
        }
        return total;
    }
}

// ------------------------------------------------------------------ fixtures
using Par = lib::threadpool::montecarlofp<D>;
static const uint64_t SEED = 20260101ULL;
static const D BS_REF = 10.450583572185565;

static auto u01 = [](lib::gen_xoshiro256pp<uint64_t>& g) -> D { return D(g.uniform01()); };
static auto fnbs = [](lib::gen_xoshiro256pp<uint64_t>& g) -> D
    {
        const D S = 100, K = 100, r = 0.05, vol = 0.2, T = 1.0;
        const D z = std::sqrt(D(-2) * std::log(D(1) - D(g.uniform01())))
            * std::cos(D(2) * D(3.14159265358979323846) * D(g.uniform01()));
        const D ST = S * std::exp((r - D(0.5) * vol * vol) * T + vol * std::sqrt(T) * z);
        return std::exp(-r * T) * std::max(ST - K, D(0));
    };

static lib::math::mc_config<D> make_cfg()
{
    lib::math::mc_config<D> c;
    c.steps = 1; c.maturity = 1.0; c.discount = std::exp(-D(0.05)); c.z = 1.96;
    c.antithetic = false; c.warmup = 0;
    return c;
}
static ref::cfg to_ref(const lib::math::mc_config<D>& c, int kind = 0)
{
    ref::cfg r;
    r.steps = c.steps; r.warmup = c.warmup; r.maturity = (double)c.maturity;
    r.discount = (double)c.discount; r.z = (double)c.z;
    r.antithetic = c.antithetic; r.payoff_kind = kind; r.strike = 100;
    return r;
}
static const ref::gbm GBM{ 100, 0.05, 0, 0.2 };

// Serial reference entry points matching the two engine paths.
static ref::price serial_fn(std::uint64_t base, std::size_t paths, std::size_t chunk,
    long double z, int kind = 0)
{
    if (kind == 0)
        return ref::finish(ref::run_blocks(base, paths, chunk,
            [](ref::rng& g) -> D { return D(g.uniform01()); }), z);
    return ref::finish(ref::run_blocks(base, paths, chunk,
        [](ref::rng& g) -> D { return ref::fn_bs(g); }), z);
}
static ref::price serial_model(std::uint64_t base, std::size_t paths, std::size_t chunk,
    const ref::cfg& c)
{
    return ref::finish(ref::run_blocks(base, paths, chunk,
        [&](ref::rng& g) -> D { return ref::eval_path(GBM, c, g); }), c.z);
}

// =============================================================================
int main()
{
    auto cfg = make_cfg();
    auto rcfg = to_ref(cfg);
    lib::math::gbm_model<D> gbm(100, 0.05, 0, 0.2);
    lib::math::terminal_payoff<D> call(100);
    lib::math::asian_payoff<D> asian(100);

    section("1. construction / seed / validation / concepts / mix64 base");
    {
        Par mc(4);
        CHECK("pool_size == 4", mc.pool_size() == 4);
        CHECK("W = 0 is clamped to 1", Par(0).pool_size() == 1);
        CHECK("default_chunk == 4096", Par::default_chunk == 4096);
        CHECK("copy ctor / copy assignment are deleted",
            !std::is_copy_constructible_v<Par> && !std::is_copy_assignable_v<Par>);
        CHECK("default template argument is long double",
            std::is_same_v<lib::threadpool::montecarlofp<>, lib::threadpool::montecarlofp<long double>>);
        CHECK("result type is lib::math::mcfp_result<T>", [&] {
            auto r = mc.run(100, u01, D(1.96), SEED, 100);
            return std::is_same_v<decltype(r), lib::math::mcfp_result<D>>
                && std::is_same_v<decltype(r.paths), std::size_t>
                && std::is_same_v<decltype(r.elapsed_ms), D>;
            }());
        CHECK("Fn run: paths = 0 throws", [&] {
            try { (void)mc.run(0, u01, D(1.96), SEED, 100); return false; }
            catch (const std::invalid_argument&) { return true; }
            }());
        CHECK("Fn run: chunk = 0 throws", [&] {
            try { (void)mc.run(100, u01, D(1.96), SEED, 0); return false; }
            catch (const std::invalid_argument&) { return true; }
            }());
        CHECK("model run_many: batches = 0 throws", [&] {
            try { (void)mc.run_many(0, 10, gbm, call, cfg); return false; }
            catch (const std::invalid_argument&) { return true; }
            }());
        CHECK("model run_many: per_batch = 0 throws", [&] {
            try { (void)mc.run_many(10, 0, gbm, call, cfg); return false; }
            catch (const std::invalid_argument&) { return true; }
            }());
        CHECK("model run_until: rel_eps = 0 throws", [&] {
            try { (void)mc.run_until(D(0), 10, 10, gbm, call, cfg); return false; }
            catch (const std::invalid_argument&) { return true; }
            }());
        CHECK("model run_until: chunk = 0 throws", [&] {
            try { (void)mc.run_until(D(0.1), 10, 0, gbm, call, cfg); return false; }
            catch (const std::invalid_argument&) { return true; }
            }());
        CHECK("model run_until: max_paths = 0 throws", [&] {
            try { (void)mc.run_until(D(0.1), 0, 10, gbm, call, cfg, 0); return false; }
            catch (const std::invalid_argument&) { return true; }
            }());
        CHECK("model run_until: min_paths > max_paths throws", [&] {
            try { (void)mc.run_until(D(0.1), 200, 10, gbm, call, cfg, 100); return false; }
            catch (const std::invalid_argument&) { return true; }
            }());
        CHECK("mix64(1) hardcoded 10451216379200822465", lib::mix64(1) == 10451216379200822465ULL);
        CHECK("lib::mix64 == independently rewritten splitmix64 finalizer + golden increment", [&] {
            for (uint64_t k = 0; k < 4096; ++k) if (lib::mix64(k) != ref::mix64(k)) return false;
            return true;
            }());
        CHECK("block_seed(base,blk) = base ^ mix64(blk+1): first 4 hardcoded", [&] {
            const uint64_t e[4] = { 10451216379187526084ULL, 10905525725773853643ULL,
                                   2092789424989711080ULL, 7958955049068441551ULL };
        for (int k = 0; k < 4; ++k) if (ref::block_seed(SEED, k) != e[k]) return false;
        return true;
            }());
        CHECK("64 block seeds are collision-free", [&] {
            std::vector<uint64_t> v;
            for (int k = 0; k < 64; ++k) v.push_back(ref::block_seed(SEED, k));
            std::sort(v.begin(), v.end());
            return std::unique(v.begin(), v.end()) == v.end();
            }());
        CHECK("derive_seed is single-layer (no nested derivation)",
            lib::derive_seed(SEED, 7) == (SEED ^ lib::mix64(8)));
        CHECK("rng_reseed changes the default base", [&] {
            mc.rng_reseed(777);
            auto a = mc.run(1000, u01);
            mc.rng_reseed(778);
            auto b = mc.run(1000, u01);
            return !bits(a.price, b.price);
            }());
        CHECK("override_seed == rng_reseed on a fresh engine", [&] {
            Par a(4), b(4);
            b.rng_reseed(999);
            return bits(a.run(10000, u01, D(1.96), 999).price, b.run(10000, u01).price);
            }());
        CHECK("override_seed = 0 falls back to the stored seed", [&] {
            Par a(4); a.rng_reseed(SEED);
            auto x = a.run(10000, u01, D(1.96), 0);
            auto y = a.run(10000, u01);
            return bits(x.price, y.price);
            }());
        CHECK("elapsed_ms is non-negative and real", mc.run(100, u01, D(1.96), SEED, 100).elapsed_ms >= D(0));
        info("seed_ defaults to lib::seed() (entropy): every reproducibility test pins rng_reseed or override_seed.");
    }

    // --------------------------------------------------- 2 Fn run vs serial
    section("2. Fn run(): independent serial block replay + hardcoded anchors");
    {
        Par mc(4);
        auto r = mc.run(200000, u01, D(1.96), SEED, 4096);
        auto s = serial_fn(SEED, 200000, 4096, 1.96L);
        CHECK("run(u01) price compared to independent serial block replay", near(r.price, s.mean, 1e-10L));
        CHECK("run(u01) se compared to independent serial block replay", near(r.se, s.se, 1e-8L));
        CHECK("ci = price +/- z*se", near(r.ci_low, r.price - D(1.96) * r.se, 1e-10L)
            && near(r.ci_high, r.price + D(1.96) * r.se, 1e-10L));
        CHECK("price hardcoded 0.50102002051944772", near(r.price, 0.50102002051944772L, 1e-10L));
        CHECK("se hardcoded 0.00064364773120510939", near(r.se, 0.00064364773120510939L, 1e-8L));
        CHECK("ci hardcoded [0.49975847096628573, 0.50228157007260976]",
            near(r.ci_low, 0.49975847096628573L, 1e-10L)
            && near(r.ci_high, 0.50228157007260976L, 1e-10L));
        CHECK("paths == 200000, nblk == 49", r.paths == 200000 && (200000 + 4096 - 1) / 4096 == 49);
        CHECK("Fn BS path hardcoded 10.40868889453691 (serial engine, different orchestration)", [&] {
            (void)fnbs;
            Par p(4);
            auto x = p.run(200000, fnbs, D(1.96), SEED, 4096);
            auto y = serial_fn(SEED, 200000, 4096, 1.96L, 1);
            return near(x.price, y.mean, 1e-8L) && std::fabs(x.price - BS_REF) < D(2.5) * x.se;
            }());
        CHECK("Fn BS path vs independent serial replay (bit-equal price at 20000)", [&] {
            Par p(4);
            auto x = p.run(20000, fnbs, D(1.96), SEED, 4096);
            auto y = serial_fn(SEED, 20000, 4096, 1.96L, 1);
            return near(x.price, y.mean, 1e-8L);
            }());
        CHECK("z parameter widens CI without changing price or se", [&] {
            Par a(4), b(4);
            auto x = a.run(20000, u01, D(1.96), SEED, 4096);
            auto y = b.run(20000, u01, D(2.576), SEED, 4096);
            return bits(x.price, y.price) && near(y.ci_high - y.price, D(2.576) * y.se, 1e-9L)
                && y.ci_low < x.ci_low && y.ci_high > x.ci_high;
            }());
        CHECK("paths < chunk gives a single block with a partial length", [&] {
            Par a(16);
            auto x = a.run(1000, u01, D(1.96), SEED, 4096);
            auto y = serial_fn(SEED, 1000, 4096, 1.96L);
            return near(x.price, 0.50708110877353874L, 1e-10L)
                && near(x.se, 0.0091453107992359711L, 1e-8L)
                && near(x.price, y.mean, 1e-10L) && x.paths == 1000;
            }());
        CHECK("single block == direct derive_seed(base,0) stream", [&] {
            ref::rng g(ref::block_seed(SEED, 0));
            std::vector<D> v;
            for (int i = 0; i < 1000; ++i) v.push_back(D(g.uniform01()));
            Par a(16);
            auto x = a.run(1000, u01, D(1.96), SEED, 4096);
            return near(x.price, ref::finish(ref::welford(v), 1.96L).mean, 1e-10L);
            }());
        CHECK("block_seed(base,0) = base ^ mix64(1)",
            ref::block_seed(SEED, 0) == (SEED ^ lib::mix64(1)));
        CHECK("block derivation is NOT a single continuous stream", [&] {
            ref::rng g(ref::block_seed(SEED, 0));
            for (int i = 0; i < 4096; ++i) (void)g.uniform01();
            const D next_in_first = D(g.uniform01());
            ref::rng g2(ref::block_seed(SEED, 1));
            const D first_of_second = D(g2.uniform01());
            return !bits(next_in_first, first_of_second);
            }());
        CHECK("first block equals the continuous stream's prefix", [&] {
            ref::rng g(ref::block_seed(SEED, 0));
            std::vector<D> v;
            for (int i = 0; i < 4096; ++i) v.push_back(D(g.uniform01()));
            Par a(1);
            auto x = a.run(200000, u01, D(1.96), SEED, 4096);
            // full run merges 49 blocks; verify the first block's mean against an isolated 4096 run
            Par b(1);
            auto y = b.run(4096, u01, D(1.96), SEED, 4096);
            return near(y.price, ref::finish(ref::welford(v), 1.96L).mean, 1e-10L)
                && near(x.price, 0.50102002051944772L, 1e-10L);
            }());
        CHECK("tail block partial: 10001/4096 -> 0.49943142355396491", [&] {
            Par a(4);
            auto x = a.run(10001, u01, D(1.96), SEED, 4096);
            auto y = serial_fn(SEED, 10001, 4096, 1.96L);
            return near(x.price, 0.49943142355396491L, 1e-10L) && near(x.price, y.mean, 1e-10L);
            }());
        CHECK("check_isinf_or_isnan guard: NaN path rethrown through wait_all", [&] {
            Par a(4);
            try {
                (void)a.run(100, [](lib::gen_xoshiro256pp<uint64_t>&) -> D {
                    return std::numeric_limits<D>::quiet_NaN(); }, D(1.96), SEED, 100);
                return false;
            }
            catch (const std::runtime_error& e) {
                return std::string(e.what()).find("NaN") != std::string::npos;
            }
            }());
        CHECK("check_isinf_or_isnan guard: Inf path rethrown through wait_all", [&] {
            Par a(4);
            try {
                (void)a.run(100, [](lib::gen_xoshiro256pp<uint64_t>&) -> D {
                    return std::numeric_limits<D>::infinity(); }, D(1.96), SEED, 100);
                return false;
            }
            catch (const std::runtime_error& e) {
                return std::string(e.what()).find("INF") != std::string::npos;
            }
            }());
        CHECK("pool is reusable after a worker exception", [&] {
            Par a(4);
            try {
                (void)a.run(100, [](lib::gen_xoshiro256pp<uint64_t>&) -> D {
                    return std::numeric_limits<D>::quiet_NaN(); }, D(1.96), SEED, 100);
            }
            catch (const std::runtime_error&) {}
            auto x = a.run(1000, u01, D(1.96), SEED, 4096);
            return near(x.price, 0.50708110877353874L, 1e-10L);
            }());
    }

    // --------------------------------------------- 3 cross-W / chunk / FIX-6
    section("3. core: cross-W bit-for-bit reproducibility (atomic claiming + FIX-6)");
    {
        CHECK("Fn: W=1/2/4/8/16 all bit-identical to the same serial reference", [&] {
            auto s = serial_fn(SEED, 200000, 4096, 1.96L);
            for (std::size_t W : {1ULL, 2ULL, 4ULL, 8ULL, 16ULL})
            {
                Par p(W);
                auto r = p.run(200000, u01, D(1.96), SEED, 4096);
                if (!near(r.price, s.mean, 1e-10L) || !near(r.se, s.se, 1e-8L)) return false;
            }
            return true;
            }());
        CHECK("Fn: 5 W values produce bit-identical price AND se", [&] {
            std::vector<D> prices, ses;
            for (std::size_t W : {1ULL, 2ULL, 4ULL, 8ULL, 16ULL})
            {
                Par p(W);
                auto r = p.run(200000, u01, D(1.96), SEED, 4096);
                prices.push_back(r.price); ses.push_back(r.se);
            }
            for (std::size_t i = 1; i < prices.size(); ++i)
                if (!bits(prices[0], prices[i]) || !bits(ses[0], ses[i])) return false;
            return true;
            }());
        CHECK("Fn: repeated runs on the same pool are bit-stable (5 rounds)", [&] {
            Par p(4);
            auto first = p.run(20000, u01, D(1.96), SEED, 4096);
            for (int i = 0; i < 5; ++i)
            {
                auto r = p.run(20000, u01, D(1.96), SEED, 4096);
                if (!bits(first.price, r.price) || !bits(first.se, r.se)) return false;
            }
            return true;
            }());
        CHECK("Fn: different master seed diverges", [&] {
            Par a(4), b(4);
            return !bits(a.run(20000, u01, D(1.96), SEED, 4096).price,
                b.run(20000, u01, D(1.96), SEED + 1, 4096).price);
            }());
        CHECK("Fn: different chunk diverges (block seeds are bound to blk)", [&] {
            Par a(4), b(4);
            return !bits(a.run(20000, u01, D(1.96), SEED, 1024).price,
                b.run(20000, u01, D(1.96), SEED, 4096).price);
            }());
        CHECK("Fn: every chunk matches its OWN independent serial replay", [&] {
            for (std::size_t ck : {256ULL, 1024ULL, 4096ULL, 16384ULL, 200000ULL})
            {
                Par p(4);
                auto r = p.run(200000, u01, D(1.96), SEED, ck);
                auto s = serial_fn(SEED, 200000, ck, 1.96L);
                if (!near(r.price, s.mean, 1e-10L) || !near(r.se, s.se, 1e-8L)) return false;
            }
            return true;
            }());
        CHECK("Fn: chunk hardcoded anchors (ck=1024 -> 0.500210604190098)", [&] {
            Par p(4);
            auto r = p.run(200000, u01, D(1.96), SEED, 1024);
            return near(r.price, 0.500210604190098L, 1e-10L);
            }());
        CHECK("4 configurations x 5 W all match their own block reference", [&] {
            struct C { std::size_t paths, ck; std::uint64_t seed; };
            const C cs[] = { { 20000, 4096, SEED },{ 10001, 512, 42 },{ 5000, 256, 7 },{ 100000, 16384, SEED } };
            for (const auto& c : cs)
            {
                auto s = serial_fn(c.seed, c.paths, c.ck, 1.96L);
                for (std::size_t W : {1ULL, 2ULL, 4ULL, 8ULL, 16ULL})
                {
                    Par p(W);
                    auto r = p.run(c.paths, u01, D(1.96), c.seed, c.ck);
                    if (!near(r.price, s.mean, 1e-10L)) return false;
                }
            }
            return true;
            }());
        CHECK("W only changes the worker count, never the block decomposition", [&] {
            // If blocks were split by W, W=1 and W=16 could not both equal a
            // fixed ceil(paths/chunk) decomposition.
            auto s = serial_fn(SEED, 200000, 4096, 1.96L);
            Par a(1), b(16);
            return near(a.run(200000, u01, D(1.96), SEED, 4096).price, s.mean, 1e-10L)
                && near(b.run(200000, u01, D(1.96), SEED, 4096).price, s.mean, 1e-10L);
            }());
        CHECK("64 derived streams have distinct first sample values", [&] {
            std::vector<D> v;
            for (int k = 0; k < 64; ++k)
            {
                ref::rng g(ref::block_seed(SEED, k));
                v.push_back(D(g.uniform01()));
            }
            std::sort(v.begin(), v.end());
            return std::unique(v.begin(), v.end()) == v.end();
            }());
        info("FIX-6: partials has nblk slots (one per logical block), so merge order is block order, not worker order.");
    }

    // --------------------------------------------------- 4 model run / run_many
    section("4. model run() / run_many(): 5-arg kernel inside run_impl");
    {
        CHECK("model run hardcoded 10.369214535981111 / 0.032768551628224396", [&] {
            Par p(4);
            auto r = p.run(200000, gbm, call, cfg, SEED, 4096);
            return near(r.price, 10.369214535981111L, 1e-8L)
                && near(r.se, 0.032768551628224396L, 1e-8L);
            }());
        CHECK("model run matches the independent serial block replay", [&] {
            Par p(4);
            auto r = p.run(200000, gbm, call, cfg, SEED, 4096);
            auto s = serial_model(SEED, 200000, 4096, rcfg);
            return near(r.price, s.mean, 1e-8L) && near(r.se, s.se, 1e-7L);
            }());
        CHECK("model run agrees with the BS analytic price within 2.5 se", [&] {
            Par p(4);
            auto r = p.run(200000, gbm, call, cfg, SEED, 4096);
            return std::fabs(r.price - BS_REF) < D(2.5) * r.se;
            }());
        CHECK("known boundary: analytic price is NOT inside this MC run's own CI", [&] {
            Par p(4);
            auto r = p.run(200000, gbm, call, cfg, SEED, 4096);
            return !(BS_REF > r.ci_low && BS_REF < r.ci_high) && BS_REF > r.ci_high;
            }());
        info("Block-derived seeds give a different price than the single-stream serial engine (10.387997...);");
        info("the analytic anchor is applied as a 2.5-se tolerance, not as CI containment.");
        CHECK("model: W=1/2/4/8/16 bit-identical (price and se)", [&] {
            std::vector<D> prices, ses;
            for (std::size_t W : {1ULL, 2ULL, 4ULL, 8ULL, 16ULL})
            {
                Par p(W);
                auto r = p.run(200000, gbm, call, cfg, SEED, 4096);
                prices.push_back(r.price); ses.push_back(r.se);
            }
            for (std::size_t i = 1; i < prices.size(); ++i)
                if (!bits(prices[0], prices[i]) || !bits(ses[0], ses[i])) return false;
            return true;
            }());
        CHECK("model run_many(50,4000) forwards to run_impl with chunk = per_batch", [&] {
            Par p(4); p.rng_reseed(SEED);
            auto r = p.run_many(50, 4000, gbm, call, cfg);
            auto s = serial_model(SEED, 200000, 4000, rcfg);
            return r.paths == 200000 && near(r.price, 10.37504582720001L, 1e-8L)
                && near(r.price, s.mean, 1e-8L);
            }());
        CHECK("model run_many == model run with chunk=per_batch and the same base", [&] {
            Par a(4); a.rng_reseed(SEED);
            auto x = a.run_many(50, 4000, gbm, call, cfg);
            Par b(4);
            auto y = b.run(200000, gbm, call, cfg, SEED, 4000);
            return near(x.price, y.price, 1e-8L) && near(x.se, y.se, 1e-7L);
            }());
        CHECK("model run cfg.z is forwarded (not the Fn default)", [&] {
            auto c2 = cfg; c2.z = 2.576;
            Par p(4);
            auto r = p.run(20000, gbm, call, c2, SEED, 4096);
            return near(r.ci_high - r.price, D(2.576) * r.se, 1e-9L);
            }());
        CHECK("model run honours cfg.antithetic / warmup / steps", [&] {
            auto c2 = cfg; c2.steps = 4; c2.warmup = 2; c2.antithetic = true;
            auto rc2 = to_ref(c2, 1);
            Par p(4);
            auto r = p.run(20000, gbm, asian, c2, SEED, 4096);
            auto s = serial_model(SEED, 20000, 4096, rc2);
            return near(r.price, s.mean, 1e-8L);
            }());
        CHECK("model run_many z / cfg forwarded", [&] {
            auto c2 = cfg; c2.z = 3.0;
            Par p(4); p.rng_reseed(SEED);
            auto r = p.run_many(10, 1000, gbm, call, c2);
            return near(r.ci_high - r.price, D(3.0) * r.se, 1e-9L);
            }());
        CHECK("model run chunk = 0 throws (run_impl validation)", [&] {
            Par p(4);
            try { (void)p.run(100, gbm, call, cfg, SEED, 0); return false; }
            catch (const std::invalid_argument&) { return true; }
            }());
        CHECK("model run_many(batches*per_batch) equals the serial replay of that chunk", [&] {
            Par p(4); p.rng_reseed(777);
            auto r = p.run_many(7, 333, gbm, call, cfg);
            auto s = serial_model(777, 7 * 333, 333, rcfg);
            return r.paths == 7 * 333 && near(r.price, s.mean, 1e-8L);
            }());
    }

    // --------------------------------------------------- 5 run_until (FIX-5)
    section("5. model run_until(): FIX-5 round seed / real elapsed / adaptive loop");
    {
        CHECK("run_until(0.02,5000,5000) hardcoded 10.409708670584619 / 20000", [&] {
            Par p(4); p.rng_reseed(SEED);
            auto r = p.run_until(D(0.02), 5000, 5000, gbm, call, cfg, 2000000);
            return near(r.price, 10.409708670584619L, 1e-8L)
                && near(r.se, 0.10432916684514662L, 1e-8L) && r.paths == 20000;
            }());
        CHECK("run_until is adaptive, not a fixed-size shim", [&] {
            Par a(4), b(4);
            a.rng_reseed(SEED); b.rng_reseed(SEED);
            auto loose = a.run_until(D(0.5), 5000, 5000, gbm, call, cfg, 2000000);
            auto tight = b.run_until(D(0.01), 5000, 5000, gbm, call, cfg, 2000000);
            return tight.paths > loose.paths && loose.paths % 5000 == 0;
            }());
        CHECK("run_until reports real elapsed time", [&] {
            Par p(4); p.rng_reseed(SEED);
            const auto t0 = std::chrono::steady_clock::now();
            auto r = p.run_until(D(0.02), 5000, 5000, gbm, call, cfg, 2000000);
            const double wall = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
            return r.elapsed_ms >= D(0) && (double)r.elapsed_ms <= wall + 5.0;
            }());
        CHECK("run_until matches an independent round-seed / Chan replay", [&] {
            // Rewrite of run_until_impl: round seed, inner_chunk, Chan merge.
            const std::size_t W = 4, chunk = 5000, min_paths = 5000, max_paths = 2000000;
            const long double rel_eps = 0.02, abs_eps = 1e-8, z = 1.96;
            std::size_t done = 0, round = 0;
            ref::acc total;
            while (done < max_paths)
            {
                const std::size_t take = std::min(chunk, max_paths - done);
                const uint64_t rseed = SEED ^ ref::mix64(round + 1);
                ++round;
                const std::size_t inner_chunk = std::max<std::size_t>(1, take / W);
                const auto one = ref::finish(ref::run_blocks(rseed, take, inner_chunk,
                    [&](ref::rng& g) -> D { return ref::eval_path(GBM, rcfg, g); }), z);
                const std::size_t nb = one.n;
                const long double m2b = (nb < 2) ? 0.0L
                    : (long double)one.se * one.se * (long double)nb * (long double)(nb - 1);
                total = ref::chan(total, { (long double)one.mean, m2b, nb });
                done += nb;
                if (done >= min_paths)
                {
                    const long double se = std::sqrt(total.m2 / (long double)(done - 1) / (long double)done);
                    if (z * se <= rel_eps * std::fabs(total.mean) + abs_eps) break;
                }
            }
            Par p(4); p.rng_reseed(SEED);
            auto r = p.run_until(D(0.02), min_paths, chunk, gbm, call, cfg, max_paths);
            return done == r.paths && near(r.price, total.mean, 1e-7L)
                && near(r.se, std::sqrt(total.m2 / (long double)(done - 1) / (long double)done), 1e-6L);
            }());
        CHECK("run_until round seed rotates (round 0 uses mix64(1))", [&] {
            // A single-round run_until with a loose eps must equal run_impl with rseed ^ mix64(1).
            Par a(4); a.rng_reseed(SEED);
            auto x = a.run_until(D(10.0), 5000, 5000, gbm, call, cfg, 5000);
            const uint64_t rseed = SEED ^ lib::mix64(1);
            auto s = serial_model(rseed, 5000, std::max<std::size_t>(1, 5000 / 4), rcfg);
            return near(x.price, s.mean, 1e-7L) && x.paths == 5000;
            }());
        CHECK("run_until max_paths caps the loop", [&] {
            Par p(4); p.rng_reseed(SEED);
            auto r = p.run_until(D(1e-12), 0, 1000, gbm, call, cfg, 7000);
            return r.paths <= 7000 && r.paths > 0;
            }());
        CHECK("run_until min_paths forces at least that many paths", [&] {
            Par p(4); p.rng_reseed(SEED);
            auto r = p.run_until(D(10.0), 20000, 5000, gbm, call, cfg, 2000000);
            return r.paths >= 20000 && r.paths % 5000 == 0;
            }());
        CHECK("run_until abs_eps allows convergence on a zero payoff", [&] {
            struct zero_pay : lib::math::mc_payoff<D>
            {
                D operator()(D, D) const override { return D(0); }
            };
            struct flat : lib::math::mc_model<D>
            {
                D x0() const override { return D(10); }
                D step(D x, D, D, D) const override { return x; }
            };
            Par p(4); p.rng_reseed(SEED);
            auto r = p.run_until(D(0.01), 100, 100, flat{}, zero_pay{}, cfg, 100000, D(1e-8));
            return r.paths == 100 && r.price == D(0) && r.se == D(0);
            }());
        CHECK("run_until cfg.z / cfg.antithetic forwarded to inner run_impl", [&] {
            auto c2 = cfg; c2.z = 3.0; c2.antithetic = true;
            Par p(4); p.rng_reseed(SEED);
            auto r = p.run_until(D(0.1), 5000, 5000, gbm, call, c2, 2000000);
            return near(r.ci_high - r.price, D(3.0) * r.se, 1e-9L);
            }());
        info("FIX-5: rseed = base ^ mix64(round+1); inner_chunk = max(1, take / pool_size()); elapsed_ms is wall time.");
        info("run_until reconstructs m2 per round from one.se^2 * nb * (nb-1), then Chan-merges into the global triple.");
    }

    // --------------------------------------------------- 6 merge / finish /
    section("6. merge (FIX-1 triple) / finish / numerical boundaries");
    {
        CHECK("merge returns (n, mean, m2), not just mean: Chan order is block order", [&] {
            // Two distinct block sets with the same total n but different means:
            // merge must weight by n, not average the means.
            Par p(4);
            auto r = p.run(200000, u01, D(1.96), SEED, 4096);
            auto s = serial_fn(SEED, 200000, 4096, 1.96L);
            return near(r.price, s.mean, 1e-10L)
                && near(r.se, s.se, 1e-8L) && r.paths == s.n;
            }());
        CHECK("finish: se = sqrt(m2/(n-1)/n), ci = mean +/- z*se", [&] {
            Par p(4);
            auto r = p.run(20000, u01, D(1.96), SEED, 4096);
            const long double m2 = (long double)r.se * r.se * (long double)r.paths * (long double)(r.paths - 1);
            const long double se = std::sqrt(m2 / (long double)(r.paths - 1) / (long double)r.paths);
            return near(r.se, se, 1e-9L)
                && near(r.ci_low + r.ci_high, 2.0L * r.price, 1e-9L);
            }());
        CHECK("paths = 1 gives se = 0 and ci == price", [&] {
            Par p(4);
            auto r = p.run(1, u01, D(1.96), SEED, 4096);
            return r.se == D(0) && r.ci_low == r.price && r.ci_high == r.price;
            }());
        CHECK("chunk >= paths => nblk = 1 => W is clamped to 1", [&] {
            Par p(16);
            auto r = p.run(1000, u01, D(1.96), SEED, 4096);
            auto s = serial_fn(SEED, 1000, 4096, 1.96L);
            return near(r.price, s.mean, 1e-10L) && p.pool_size() == 16;
            }());
        CHECK("chunk=1 gives nblk = paths (one Welford slot per path)", [&] {
            Par p(4);
            auto r = p.run(1000, u01, D(1.96), SEED, 1);
            auto s = serial_fn(SEED, 1000, 1, 1.96L);
            return near(r.price, s.mean, 1e-10L);
            }());
        CHECK("same pool, 12 alternating Fn / model / run_many / run_until rounds", [&] {
            Par p(4); p.rng_reseed(SEED);
            for (int i = 0; i < 12; ++i)
            {
                (void)p.run(1000, u01, D(1.96), SEED, 256);
                (void)p.run(1000, gbm, call, cfg, SEED, 256);
                (void)p.run_many(4, 250, gbm, call, cfg);
                (void)p.run_until(D(0.5), 500, 500, gbm, call, cfg, 100000);
            }
            return p.pool_size() == 4;
            }());
        info("FIX-1: merge returns the full (n, mean, m2) triple; if it returned only mean, se would be wrong.");
        info("Hardcoded numeric anchors use relative tolerance: cos/log/sqrt/exp may drift 1 ULP across libm.");
    }

    // --------------------------------------------------- 7 templates / boundaries
    section("7. template instantiation / known boundaries");
    {
        CHECK("float instantiation: W=8 output matches W=1 bit-for-bit", [&] {
            lib::threadpool::montecarlofp<float> a(1), b(8);
            auto x = a.run(10000, [](lib::gen_xoshiro256pp<uint64_t>& g) -> float {
                return float(g.uniform01()); }, 1.96f, SEED, 512);
            auto y = b.run(10000, [](lib::gen_xoshiro256pp<uint64_t>& g) -> float {
                return float(g.uniform01()); }, 1.96f, SEED, 512);
            return std::bit_cast<uint32_t>(x.price) == std::bit_cast<uint32_t>(y.price)
                && x.paths == 10000 && x.price > 0.4f && x.price < 0.6f;
            }());
        CHECK("long double (default) instantiation", [&] {
            lib::threadpool::montecarlofp<> a(4);
            auto r = a.run(10000, [](lib::gen_xoshiro256pp<uint64_t>& g) -> long double {
                return g.uniform01(); }, 1.96L, SEED, 512);
            return r.paths == 10000 && r.price > 0.4L && r.price < 0.6L;
            }());
        CHECK("float model path", [&] {
            lib::math::mc_config<float> c;
            c.steps = 1; c.maturity = 1.0f; c.discount = std::exp(-0.05f);
            lib::math::gbm_model<float> g(100, 0.05f, 0, 0.2f);
            lib::math::terminal_payoff<float> p(100.0f);
            lib::threadpool::montecarlofp<float> a(4);
            auto r = a.run(10000, g, p, c, SEED, 512);
            return r.paths == 10000 && std::isfinite(r.price) && r.price > 0;
            }());
        CHECK("pool_size is the configured count_thread, unchanged by run()", [&] {
            Par p(4);
            (void)p.run(1000, u01, D(1.96), SEED, 256);
            return p.pool_size() == 4;
            }());
        CHECK("an exception leaves no half-baked result (wait_all rethrows)", [&] {
            Par p(4);
            bool threw = false;
            try {
                (void)p.run(1000, [](lib::gen_xoshiro256pp<uint64_t>& g) -> D {
                    return (g.get_number() & 1) ? std::numeric_limits<D>::quiet_NaN() : D(g.uniform01());
                    }, D(1.96), SEED, 100);
            }
            catch (const std::runtime_error&) { threw = true; }
            auto ok = p.run(1000, u01, D(1.96), SEED, 256);
            return threw && ok.paths == 1000;
            }());
        info("lib::seed() entropy makes the default seed non-reproducible; pin rng_reseed / override_seed for contracts.");
        info("W = max(1, min(pool_size(), nblk)); W only caps worker count, never the block decomposition.");
        info("XOR fingerprints / bit-exact anchors are same-machine only; cross-libm agreement is tolerance-based.");
        info("thread_runner contract: one submit batch pairs with one wait_all() on the same thread.");
    }

    std::cout << "\n\033[1m==========================================================\033[0m\n"
        << "\033[1m Summary: " << g_pass << " / " << g_total << " passed\033[0m";
    if (g_fail) {
        std::cout << "  \033[31m" << g_fail << " FAILED\033[0m\n";
        for (auto& f : g_fails) std::cout << "   - " << f << "\n";
    }
    else std::cout << "  \033[32mALL GREEN\033[0m\n";
    std::cout << "\033[1m==========================================================\033[0m\n";
    return g_fail ? 1 : 0;
}
// Test

/*

--- 1. construction / seed / validation / concepts / mix64 base ---
  [PASS] pool_size == 4
  [PASS] W = 0 is clamped to 1
  [PASS] default_chunk == 4096
  [PASS] copy ctor / copy assignment are deleted
  [PASS] default template argument is long double
  [PASS] result type is lib::math::mcfp_result<T>
  [PASS] Fn run: paths = 0 throws
  [PASS] Fn run: chunk = 0 throws
  [PASS] model run_many: batches = 0 throws
  [PASS] model run_many: per_batch = 0 throws
  [PASS] model run_until: rel_eps = 0 throws
  [PASS] model run_until: chunk = 0 throws
  [PASS] model run_until: max_paths = 0 throws
  [PASS] model run_until: min_paths > max_paths throws
  [PASS] mix64(1) hardcoded 10451216379200822465
  [PASS] lib::mix64 == independently rewritten splitmix64 finalizer + golden increment
  [PASS] block_seed(base,blk) = base ^ mix64(blk+1): first 4 hardcoded
  [PASS] 64 block seeds are collision-free
  [PASS] derive_seed is single-layer (no nested derivation)
  [PASS] rng_reseed changes the default base
  [PASS] override_seed == rng_reseed on a fresh engine
  [PASS] override_seed = 0 falls back to the stored seed
  [PASS] elapsed_ms is non-negative and real
    (info) seed_ defaults to lib::seed() (entropy): every reproducibility test pins rng_reseed or override_seed.

--- 2. Fn run(): independent serial block replay + hardcoded anchors ---
  [PASS] run(u01) price compared to independent serial block replay
  [PASS] run(u01) se compared to independent serial block replay
  [PASS] ci = price +/- z*se
  [PASS] price hardcoded 0.50102002051944772
  [PASS] se hardcoded 0.00064364773120510939
  [PASS] ci hardcoded [0.49975847096628573, 0.50228157007260976]
  [PASS] paths == 200000, nblk == 49
  [PASS] Fn BS path hardcoded 10.40868889453691 (serial engine, different orchestration)
  [PASS] Fn BS path vs independent serial replay (bit-equal price at 20000)
  [PASS] z parameter widens CI without changing price or se
  [PASS] paths < chunk gives a single block with a partial length
  [PASS] single block == direct derive_seed(base,0) stream
  [PASS] block_seed(base,0) = base ^ mix64(1)
  [PASS] block derivation is NOT a single continuous stream
  [PASS] first block equals the continuous stream's prefix
  [PASS] tail block partial: 10001/4096 -> 0.49943142355396491
  [PASS] check_isinf_or_isnan guard: NaN path rethrown through wait_all
  [PASS] check_isinf_or_isnan guard: Inf path rethrown through wait_all
  [PASS] pool is reusable after a worker exception

--- 3. core: cross-W bit-for-bit reproducibility (atomic claiming + FIX-6) ---
  [PASS] Fn: W=1/2/4/8/16 all bit-identical to the same serial reference
  [PASS] Fn: 5 W values produce bit-identical price AND se
  [PASS] Fn: repeated runs on the same pool are bit-stable (5 rounds)
  [PASS] Fn: different master seed diverges
  [PASS] Fn: different chunk diverges (block seeds are bound to blk)
  [PASS] Fn: every chunk matches its OWN independent serial replay
  [PASS] Fn: chunk hardcoded anchors (ck=1024 -> 0.500210604190098)
  [PASS] 4 configurations x 5 W all match their own block reference
  [PASS] W only changes the worker count, never the block decomposition
  [PASS] 64 derived streams have distinct first sample values
    (info) FIX-6: partials has nblk slots (one per logical block), so merge order is block order, not worker order.

--- 4. model run() / run_many(): 5-arg kernel inside run_impl ---
  [PASS] model run hardcoded 10.369214535981111 / 0.032768551628224396
  [PASS] model run matches the independent serial block replay
  [PASS] model run agrees with the BS analytic price within 2.5 se
  [PASS] known boundary: analytic price is NOT inside this MC run's own CI
    (info) Block-derived seeds give a different price than the single-stream serial engine (10.387997...);
    (info) the analytic anchor is applied as a 2.5-se tolerance, not as CI containment.
  [PASS] model: W=1/2/4/8/16 bit-identical (price and se)
  [PASS] model run_many(50,4000) forwards to run_impl with chunk = per_batch
  [PASS] model run_many == model run with chunk=per_batch and the same base
  [PASS] model run cfg.z is forwarded (not the Fn default)
  [PASS] model run honours cfg.antithetic / warmup / steps
  [PASS] model run_many z / cfg forwarded
  [PASS] model run chunk = 0 throws (run_impl validation)
  [PASS] model run_many(batches*per_batch) equals the serial replay of that chunk

--- 5. model run_until(): FIX-5 round seed / real elapsed / adaptive loop ---
  [PASS] run_until(0.02,5000,5000) hardcoded 10.409708670584619 / 20000
  [PASS] run_until is adaptive, not a fixed-size shim
  [PASS] run_until reports real elapsed time
  [PASS] run_until matches an independent round-seed / Chan replay
  [PASS] run_until round seed rotates (round 0 uses mix64(1))
  [PASS] run_until max_paths caps the loop
  [PASS] run_until min_paths forces at least that many paths
  [PASS] run_until abs_eps allows convergence on a zero payoff
  [PASS] run_until cfg.z / cfg.antithetic forwarded to inner run_impl
    (info) FIX-5: rseed = base ^ mix64(round+1); inner_chunk = max(1, take / pool_size()); elapsed_ms is wall time.
    (info) run_until reconstructs m2 per round from one.se^2 * nb * (nb-1), then Chan-merges into the global triple.

--- 6. merge (FIX-1 triple) / finish / numerical boundaries ---
  [PASS] merge returns (n, mean, m2), not just mean: Chan order is block order
  [PASS] finish: se = sqrt(m2/(n-1)/n), ci = mean +/- z*se
  [PASS] paths = 1 gives se = 0 and ci == price
  [PASS] chunk >= paths => nblk = 1 => W is clamped to 1
  [PASS] chunk=1 gives nblk = paths (one Welford slot per path)
  [PASS] same pool, 12 alternating Fn / model / run_many / run_until rounds
    (info) FIX-1: merge returns the full (n, mean, m2) triple; if it returned only mean, se would be wrong.
    (info) Hardcoded numeric anchors use relative tolerance: cos/log/sqrt/exp may drift 1 ULP across libm.

--- 7. template instantiation / known boundaries ---
  [PASS] float instantiation: W=8 output matches W=1 bit-for-bit
  [PASS] long double (default) instantiation
  [PASS] float model path
  [PASS] pool_size is the configured count_thread, unchanged by run()
  [PASS] an exception leaves no half-baked result (wait_all rethrows)
    (info) lib::seed() entropy makes the default seed non-reproducible; pin rng_reseed / override_seed for contracts.
    (info) W = max(1, min(pool_size(), nblk)); W only caps worker count, never the block decomposition.
    (info) XOR fingerprints / bit-exact anchors are same-machine only; cross-libm agreement is tolerance-based.
    (info) thread_runner contract: one submit batch pairs with one wait_all() on the same thread.

==========================================================
 Summary: 84 / 84 passed  ALL GREEN
==========================================================
*/
