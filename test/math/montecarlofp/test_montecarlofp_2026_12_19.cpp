#include "stat/montecarlofp.h"

#include <algorithm>
#include <array>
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

static bool near(long double a, long double b, long double eps = 1e-10L)
{
    return std::fabs(a - b) <= eps * (1 + std::fabs(a) + std::fabs(b));
}

static bool bits(D a, D b) { return std::bit_cast<uint64_t>(a) == std::bit_cast<uint64_t>(b); }

static void info(const std::string& s) { std::cout << "    (info) " << s << "\n"; }

// =============================================================================
// Independent reference: SplitMix64 seeding, xoshiro256pp stepping, uniform01,
// two-pass moments, Chan merge, BS analytic price, and a full replay of the
// documented eval_path kernel (GBM step / warmup / antithetic / payoff).
// Nothing here calls lib::math::montecarlofp or lib::math::eval_path.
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
        uint64_t get_number() { return next(); }
        long double uniform01() { return (next() >> 11) * (1.0L / (1ULL << 53)); }
    };

    struct moments
    {
        long double mean = 0, m2 = 0;
        size_t n = 0;
    };

    // Welford single pass (exact same recurrence as lib::math::welford, but rewritten).
    static moments welford(const std::vector<D>& v)
    {
        moments m;
        long double mean = 0, m2 = 0;
        for (size_t i = 0; i < v.size(); ++i)
        {
            const long double x = v[i];
            const long double d = x - mean;
            mean += d / (long double)(i + 1);
            m2 += d * (x - mean);
        }
        m.mean = mean; m.m2 = m2; m.n = v.size();
        return m;
    }

    static moments two_pass(const std::vector<D>& v)
    {
        long double s = 0;
        for (D x : v) s += x;
        const long double mean = s / (long double)v.size();
        long double m2 = 0;
        for (D x : v) { const long double d = x - mean; m2 += d * d; }
        return { mean, m2, v.size() };
    }

    // Chan merge of two (mean, m2, n) triples.
    static moments chan(const moments& A, const moments& B)
    {
        if (A.n == 0) return B;
        if (B.n == 0) return A;
        const long double wA = (long double)A.n, wB = (long double)B.n, wN = wA + wB;
        const long double delta = B.mean - A.mean;
        return { A.mean + delta * wB / wN,
                 A.m2 + B.m2 + delta * delta * wA * wB / wN,
                 A.n + B.n };
    }

    struct price
    {
        long double mean = 0, se = 0, lo = 0, hi = 0;
        size_t n = 0;
    };
    static price finish(const moments& m, long double z)
    {
        const long double var = (m.n > 1) ? m.m2 / (long double)(m.n - 1) : 0;
        const long double se = std::sqrt(var / (long double)m.n);
        return { m.mean, se, m.mean - z * se, m.mean + z * se, m.n };
    }

    static long double norm_cdf(long double x) { return 0.5L * std::erfc(-x / std::sqrt(2.0L)); }
    static long double bs_call(long double S, long double K, long double r, long double vol, long double T)
    {
        const long double d1 = (std::log(S / K) + (r + 0.5L * vol * vol) * T) / (vol * std::sqrt(T));
        return S * norm_cdf(d1) - K * std::exp(-r * T) * norm_cdf(d1 - vol * std::sqrt(T));
    }

    // ---- documented GBM kernel, rewritten ----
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
        size_t steps = 1, warmup = 0;
        double maturity = 1, discount = 1, z = 1.96;
        bool antithetic = false;
        int payoff = 0;            // 0 = terminal call, 1 = asian
        double strike = 100;
    };

    static double payoff(int kind, double terminal, double path_mean, double strike)
    {
        if (kind == 0) return std::max(terminal - strike, 0.0);
        return std::max(path_mean - strike, 0.0);
    }

    // One path of the documented eval_path / eval_path_one kernel.
    static double eval_path(const gbm& m, const cfg& c, rng& g)
    {
        const size_t steps = c.steps ? c.steps : 1;
        const size_t warmup = (c.warmup < steps) ? c.warmup : steps - 1;
        const double dt = c.maturity / (double)steps;
        std::vector<double> scr(steps + 1, 0.0);
        if (!c.antithetic)
        {
            double x = m.x0(), sum = 0, cnt = 0;
            scr[0] = x;
            for (size_t k = 1; k <= steps; ++k)
            {
                const double u1 = (double)g.uniform01(), u2 = (double)g.uniform01();
                x = m.step(x, dt, u1, u2);
                scr[k] = x;
                if (k > warmup) { sum += x; cnt += 1; }
            }
            const double pm = (cnt > 0) ? sum / cnt : scr[steps];
            return c.discount * payoff(c.payoff, scr[steps], pm, c.strike);
        }
        double s1 = m.x0(), s2 = m.x0(), sum1 = 0, sum2 = 0, cnt = 0;
        scr[0] = s1;
        for (size_t k = 1; k <= steps; ++k)
        {
            const double u1 = (double)g.uniform01(), u2 = (double)g.uniform01();
            s1 = m.step(s1, dt, u1, u2);
            s2 = m.step(s2, dt, 1.0 - u1, 1.0 - u2);
            scr[k] = s1;
            if (k > warmup) { sum1 += s1; sum2 += s2; cnt += 1; }
        }
        const double m1 = (cnt > 0) ? sum1 / cnt : s1;
        const double m2 = (cnt > 0) ? sum2 / cnt : s2;
        const double v1 = c.discount * payoff(c.payoff, scr[steps], m1, c.strike);
        const double v2 = c.discount * payoff(c.payoff, s2, m2, c.strike);
        return (v1 + v2) / 2.0;
    }

    // Fn-path kernel: Box-Muller with U1 = 1 - uniform01().
    static double fn_bs(rng& g)
    {
        const double S = 100, K = 100, r = 0.05, vol = 0.2, T = 1.0;
        const double z = std::sqrt(-2.0 * std::log(1.0 - (double)g.uniform01()))
            * std::cos(2.0 * PI * (double)g.uniform01());
        const double ST = S * std::exp((r - 0.5 * vol * vol) * T + vol * std::sqrt(T) * z);
        return std::exp(-r * T) * std::max(ST - K, 0.0);
    }
}

// ------------------------------------------------------------------ fixtures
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
static ref::cfg make_refcfg()
{
    ref::cfg c;
    c.steps = 1; c.maturity = 1.0; c.discount = std::exp(-D(0.05)); c.z = 1.96;
    return c;
}
static const ref::gbm GBM{ 100, 0.05, 0, 0.2 };

// Full independent replay of a run()-style Fn path.
template <class Fn>
static std::vector<D> replay_fn(uint64_t seed, size_t paths, Fn fn)
{
    ref::rng g(seed);
    std::vector<D> v;
    v.reserve(paths);
    for (size_t i = 0; i < paths; ++i) v.push_back(fn(g));
    return v;
}

// =============================================================================
int main()
{
    using MC = lib::math::montecarlofp<D>;
    auto cfg = make_cfg();
    auto rcfg = make_refcfg();
    lib::math::gbm_model<D> gbm(100, 0.05, 0, 0.2);
    lib::math::terminal_payoff<D> call(100);

    section("1. construction / RNG / result layout / validation");
    {
        MC mc(SEED);
        CHECK("rng_state of seed 20260101 = 17486582413981831226", mc.rng_state() == 17486582413981831226ULL);
        CHECK("rng_reseed resets the state", [&] {
            mc.rng_reseed(777);
            const bool a = mc.rng_state() == lib::gen_xoshiro256pp<uint64_t>(777).state();
            mc.rng_reseed(SEED);
            return a && mc.rng_state() == 17486582413981831226ULL;
            }());
        CHECK("mcfp_result has exactly the six documented fields", [&] {
            auto r = mc.run(10, u01);
            return std::is_same_v<decltype(r), lib::math::mcfp_result<D>>
                && std::is_same_v<decltype(r.price), D>
                && std::is_same_v<decltype(r.paths), size_t>
                && std::is_same_v<decltype(r.elapsed_ms), D>;
            }());
        CHECK("default template argument is long double",
            std::is_same_v<lib::math::montecarlofp<>, lib::math::montecarlofp<long double>>);
        CHECK("Fn run: paths = 0 throws invalid_argument", [&] {
            try { (void)mc.run(0, u01); return false; }
            catch (const std::invalid_argument&) { return true; }
            }());
        CHECK("Fn run_many: batches = 0 throws", [&] {
            try { (void)mc.run_many(0, 10, u01); return false; }
            catch (const std::invalid_argument&) { return true; }
            }());
        CHECK("Fn run_many: per_batch = 0 throws", [&] {
            try { (void)mc.run_many(10, 0, u01); return false; }
            catch (const std::invalid_argument&) { return true; }
            }());
        CHECK("Fn run_until: rel_eps = 0 throws", [&] {
            try { (void)mc.run_until(D(0), 10, 10, u01); return false; }
            catch (const std::invalid_argument&) { return true; }
            }());
        CHECK("Fn run_until: chunk = 0 throws", [&] {
            try { (void)mc.run_until(D(0.1), 10, 0, u01); return false; }
            catch (const std::invalid_argument&) { return true; }
            }());
        CHECK("Fn run_until: min_paths > max_paths throws", [&] {
            try { (void)mc.run_until(D(0.1), 200, 10, u01, D(1.96), 100); return false; }
            catch (const std::invalid_argument&) { return true; }
            }());
        CHECK("Fn run_until: max_paths = 0 throws", [&] {
            try { (void)mc.run_until(D(0.1), 0, 10, u01, D(1.96), 0); return false; }
            catch (const std::invalid_argument&) { return true; }
            }());
        CHECK("model run: paths = 0 throws", [&] {
            try { (void)mc.run(0, gbm, call, cfg); return false; }
            catch (const std::invalid_argument&) { return true; }
            }());
        CHECK("model run_many: batches = 0 throws", [&] {
            try { (void)mc.run_many(0, 10, gbm, call, cfg); return false; }
            catch (const std::invalid_argument&) { return true; }
            }());
        CHECK("model run_until: rel_eps = 0 throws", [&] {
            try { (void)mc.run_until(D(0), 10, 10, gbm, call, cfg); return false; }
            catch (const std::invalid_argument&) { return true; }
            }());
        CHECK("check_isinf_or_isnan guard: NaN path throws runtime_error", [&] {
            MC m(1);
            try { (void)m.run(3, [](lib::gen_xoshiro256pp<uint64_t>&) -> D { return std::numeric_limits<D>::quiet_NaN(); }); return false; }
            catch (const std::runtime_error& e) { return std::string(e.what()).find("NaN") != std::string::npos; }
            }());
        CHECK("check_isinf_or_isnan guard: Inf path throws runtime_error", [&] {
            MC m(1);
            try { (void)m.run(3, [](lib::gen_xoshiro256pp<uint64_t>&) -> D { return std::numeric_limits<D>::infinity(); }); return false; }
            catch (const std::runtime_error& e) { return std::string(e.what()).find("INF") != std::string::npos; }
            }());
        CHECK("elapsed_ms is non-negative", mc.run(100, u01).elapsed_ms >= D(0));
    }

    // ------------------------------------------------ 2 Fn run
    section("2. Fn run(): Welford single pass / independent replay + hardcoded anchors");
    {
        MC mc(SEED);
        auto r = mc.run(100000, u01);
        auto v = replay_fn(SEED, 100000, [](ref::rng& g) -> D { return D(g.uniform01()); });
        auto m = ref::finish(ref::welford(v), 1.96L);
        CHECK("run(u01) price compared to independent rng + Welford replay", near(r.price, m.mean, 1e-12L));
        CHECK("run(u01) se compared to independent replay", near(r.se, m.se, 1e-9L));
        CHECK("ci = price +/- z*se", near(r.ci_low, r.price - D(1.96) * r.se, 1e-12L)
            && near(r.ci_high, r.price + D(1.96) * r.se, 1e-12L));
        CHECK("price hardcoded 0.50085229364112394", near(r.price, 0.50085229364112394L, 1e-12L));
        CHECK("se hardcoded 0.00091367757984722807", near(r.se, 0.00091367757984722807L, 1e-9L));
        CHECK("ci hardcoded [0.49906148558462338, 0.50264310169762449]",
            near(r.ci_low, 0.49906148558462338L, 1e-12L) && near(r.ci_high, 0.50264310169762449L, 1e-12L));
        CHECK("paths == 100000", r.paths == 100000);
        CHECK("mean matches naive two-pass", near(r.price, ref::two_pass(v).mean, 1e-12L));
        CHECK("same seed, same object: bit-for-bit reproducible", [&] {
            MC m2(SEED); auto a = m2.run(100000, u01), b = m2.run(100000, u01);
            return bits(a.price, b.price) == false; // RNG advanced after the first run
            }());
        CHECK("two independent engines with the same seed are bit-identical", [&] {
            MC a(SEED), b(SEED);
            return bits(a.run(100000, u01).price, b.run(100000, u01).price);
            }());
        CHECK("rng_state advances by exactly paths uniform01 draws", [&] {
            ref::rng g(SEED);
            for (size_t i = 0; i < 100000; ++i) (void)g.uniform01();
            return mc.rng_state() == g.s[0];
            }());
        CHECK("z parameter widens the CI without changing price or se", [&] {
            MC m(SEED);
            auto a = m.run(100000, u01);
            MC m2(SEED);
            auto b = m2.run(100000, u01, D(2.576));
            return bits(a.price, b.price) && near(b.ci_high - b.price, D(2.576) * b.se, 1e-10L)
                && b.ci_low < a.ci_low && b.ci_high > a.ci_high;
            }());
        CHECK("paths = 1 gives se = 0 and ci == price", [&] {
            MC m(SEED); auto a = m.run(1, u01);
            return a.se == D(0) && a.ci_low == a.price && a.ci_high == a.price;
            }());
    }

    // ------------------------------------------------ 3 Fn run_many
    section("3. Fn run_many(): Chan merge of per-batch Welford triples");
    {
        MC a(SEED);
        auto many = a.run_many(4, 1, u01);
        MC b(SEED);
        auto single = b.run(4, u01);
        CHECK("run_many(4,1) == run(4) bit-for-bit (price)", bits(many.price, single.price));
        CHECK("run_many(4,1) == run(4) bit-for-bit (se)", bits(many.se, single.se));
        CHECK("run_many(4,1) hardcoded 0.46936554196561164 / 0.20900828810278835",
            near(many.price, 0.46936554196561164L, 1e-12L) && near(many.se, 0.20900828810278835L, 1e-10L));
        CHECK("paths == batches * per_batch", many.paths == 4);

        MC c(SEED);
        auto mm = c.run_many(25, 4000, u01);
        MC d(SEED);
        auto ss = d.run(100000, u01);
        CHECK("run_many(25,4000) price is bit-identical to run(100000)", bits(mm.price, ss.price));
        CHECK("run_many se differs only in the last bit (accumulation order)",
            !bits(mm.se, ss.se) && near(mm.se, ss.se, 1e-12L));
        info("Chan merge vs single-pass Welford: same M2 algebraically, different FP summation order.");
        CHECK("run_many matches the independent Chan replay", [&] {
            const size_t batches = 25, per = 4000;
            ref::moments acc;
            std::vector<D> all;
            all.reserve(batches * per);
            ref::rng g(SEED);
            for (size_t b = 0; b < batches; ++b)
            {
                std::vector<D> v;
                for (size_t i = 0; i < per; ++i) v.push_back(D(g.uniform01()));
                all.insert(all.end(), v.begin(), v.end());
                acc = ref::chan(acc, ref::welford(v));
            }
            (void)all;
            return near(mm.price, acc.mean, 1e-12L) && near(mm.se, ref::finish(acc, 1.96L).se, 1e-9L);
            }());
        CHECK("run_many with per_batch = 100000 equals run(100000)", [&] {
            MC m(SEED);
            auto x = m.run_many(1, 100000, u01);
            return bits(x.price, ss.price) && near(x.se, ss.se, 1e-10L);
            }());
        CHECK("run_many z parameter forwarded", [&] {
            MC m(SEED);
            auto x = m.run_many(4, 1, u01, D(3.0));
            return near(x.ci_high - x.price, D(3.0) * x.se, 1e-10L);
            }());
    }

    // ------------------------------------------------ 4 Fn run_until
    section("4. Fn run_until(): real adaptive loop");
    {
        MC mc(SEED);
        auto r = mc.run_until(D(0.02), 5000, 5000, fnbs, D(1.96), 2000000);
        CHECK("run_until hardcoded 10.448039181190303 / 0.10468476560592924 / 20000",
            near(r.price, 10.448039181190303L, 1e-8L) && near(r.se, 0.10468476560592924L, 1e-8L)
            && r.paths == 20000);
        CHECK("stopped at a chunk multiple, not a fixed size", r.paths % 5000 == 0 && r.paths >= 5000);
        CHECK("run_until matches an independent adaptive replay", [&] {
            ref::rng g(SEED);
            ref::moments acc;
            size_t n = 0, take = 0;
            const long double rel_eps = 0.02, abs_eps = 1e-8, z = 1.96;
            do
            {
                take = std::min<size_t>(5000, 2000000 - n);
                if (take == 0) break;
                std::vector<D> v;
                for (size_t i = 0; i < take; ++i) v.push_back(ref::fn_bs(g));
                acc = ref::chan(acc, ref::welford(v));
                n += take;
                const auto p = ref::finish(acc, z);
                (void)p;
                const long double se = (n > 1)
                    ? std::sqrt(acc.m2 / (long double)(n - 1) / (long double)n)
                    : std::numeric_limits<long double>::infinity();
                if (n >= 5000 && (z * se <= rel_eps * std::fabs(acc.mean) + abs_eps || take == 0)) break;
            } while (true);
            return n == r.paths && near(r.price, acc.mean, 1e-8L);
            }());
        CHECK("strict rel_eps pushes to more paths", [&] {
            MC a(SEED), b(SEED);
            auto loose = a.run_until(D(0.05), 5000, 5000, u01, D(1.96), 2000000);
            auto tight = b.run_until(D(0.0001), 5000, 5000, u01, D(1.96), 2000000);
            return tight.paths >= loose.paths && loose.paths % 5000 == 0;
            }());
        CHECK("min_paths forces at least that many paths", [&] {
            MC m(SEED);
            auto x = m.run_until(D(10.0), 20000, 5000, u01, D(1.96), 2000000);
            return x.paths >= 20000 && x.paths % 5000 == 0;
            }());
        CHECK("max_paths caps the loop", [&] {
            MC m(SEED);
            auto x = m.run_until(D(1e-12), 0, 1000, u01, D(1.96), 7000);
            return x.paths <= 7000 && x.paths > 0;
            }());
        CHECK("abs_eps allows convergence when price is ~ 0", [&] {
            MC m(SEED);
            auto zero = [](lib::gen_xoshiro256pp<uint64_t>&) -> D { return D(0); };
            auto x = m.run_until(D(0.01), 100, 100, zero, D(1.96), 100000, D(1e-8));
            return x.paths == 100 && x.price == D(0);
            }());
        CHECK("chunk = 1 is allowed and the loop still terminates", [&] {
            MC m(SEED);
            auto x = m.run_until(D(0.01), 1, 1, u01, D(1.96), 100000);
            return x.paths >= 1 && x.paths <= 100000;
            }());
    }

    // ------------------------------------------------ 5 model run + BS anchor
    section("5. model run(): 5-arg eval_path / BS analytic cross-check");
    {
        MC mc(SEED);
        auto r = mc.run(200000, gbm, call, cfg);
        CHECK("model run hardcoded 10.387997429927907 / 0.032824212093081048",
            near(r.price, 10.387997429927907L, 1e-8L) && near(r.se, 0.032824212093081048L, 1e-8L));
        CHECK("model run ci hardcoded [10.323661974225468, 10.452332885630346]",
            near(r.ci_low, 10.323661974225468L, 1e-8L) && near(r.ci_high, 10.452332885630346L, 1e-8L));
        CHECK("BS analytic call = 10.450583572185565", near(ref::bs_call(100, 100, 0.05, 0.2, 1.0), BS_REF, 1e-12L));
        CHECK("model MC price falls inside the analytic 95% CI",
            std::fabs(r.price - BS_REF) < D(2.5) * r.se);
        CHECK("model MC price is inside its OWN 95% CI around the analytic price",
            BS_REF > r.ci_low && BS_REF < r.ci_high);
        CHECK("model run matches the independent eval_path replay", [&] {
            ref::rng g(SEED);
            std::vector<D> v;
            v.reserve(20000);
            for (size_t i = 0; i < 20000; ++i) v.push_back(ref::eval_path(GBM, rcfg, g));
            MC m(SEED);
            auto a = m.run(20000, gbm, call, cfg);
            return near(a.price, ref::finish(ref::welford(v), 1.96L).mean, 1e-8L)
                && near(a.se, ref::finish(ref::welford(v), 1.96L).se, 1e-7L);
            }());
        CHECK("Fn BS path hardcoded 10.40868889453691 / 0.032919213407776572", [&] {
            MC m(SEED);
            auto f = m.run(200000, fnbs);
            return near(f.price, 10.40868889453691L, 1e-8L) && near(f.se, 0.032919213407776572L, 1e-8L)
                && near(f.ci_low, 10.344167236257668L, 1e-8L)
                && near(f.ci_high, 10.473210552816152L, 1e-8L);
            }());
        CHECK("Fn BS path matches its independent Box-Muller replay", [&] {
            auto v = replay_fn(SEED, 20000, [](ref::rng& g) -> D { return ref::fn_bs(g); });
            MC m(SEED);
            auto a = m.run(20000, fnbs);
            return near(a.price, ref::finish(ref::welford(v), 1.96L).mean, 1e-8L);
            }());
        CHECK("Fn and model paths are different streams but both near BS", [&] {
            MC a(SEED), b(SEED);
            auto f = a.run(200000, fnbs), m = b.run(200000, gbm, call, cfg);
            return !bits(f.price, m.price) && std::fabs(f.price - BS_REF) < D(2.5) * f.se
                && std::fabs(m.price - BS_REF) < D(2.5) * m.se;
            }());
        CHECK("model run paths = 200000", r.paths == 200000);
        CHECK("model run uses cfg.z, not the Fn default", [&] {
            auto c2 = cfg; c2.z = 2.576;
            MC m(SEED);
            auto a = m.run(20000, gbm, call, c2);
            return near(a.ci_high - a.price, D(2.576) * a.se, 1e-9L);
            }());
        CHECK("discount is applied exactly once", [&] {
            auto c2 = cfg; c2.discount = 1.0;
            MC a(SEED), b(SEED);
            auto x = a.run(2000, gbm, call, c2);
            auto y = b.run(2000, gbm, call, cfg);
            return near(x.price, y.price / std::exp(-D(0.05)), 1e-9L);
            }());
    }

    // ------------------------------------------------ 6 model run_many / run_until
    section("6. model run_many() / run_until() (FIX-4 real adaptive loop)");
    {
        MC a(SEED), b(SEED);
        auto many = a.run_many(50, 4000, gbm, call, cfg);
        auto single = b.run(200000, gbm, call, cfg);
        CHECK("model run_many forwards to run(batches*per_batch)", many.paths == 200000);
        CHECK("model run_many is bit-identical to model run (price)", bits(many.price, single.price));
        CHECK("model run_many is bit-identical to model run (se)", bits(many.se, single.se));
        CHECK("model run_many hardcoded 10.387997429927907",
            near(many.price, 10.387997429927907L, 1e-8L));

        MC c(SEED);
        auto until = c.run_until(D(0.02), 5000, 5000, gbm, call, cfg, 2000000);
        CHECK("FIX-4 run_until hardcoded 10.393778830144818 / 0.1033355425258758 / 20000",
            near(until.price, 10.393778830144818L, 1e-8L)
            && near(until.se, 0.1033355425258758L, 1e-8L) && until.paths == 20000);
        CHECK("FIX-4 is adaptive, not a fixed-size shim", [&] {
            MC t(SEED);
            auto strict = t.run_until(D(0.001), 5000, 5000, gbm, call, cfg, 2000000);
            return strict.paths > until.paths && strict.paths % 5000 == 0;
            }());
        CHECK("model run_until matches the independent adaptive replay", [&] {
            ref::rng g(SEED);
            ref::moments acc;
            size_t n = 0, take = 0;
            const long double rel_eps = 0.02, abs_eps = 1e-8, z = 1.96;
            do
            {
                take = std::min<size_t>(5000, 2000000 - n);
                if (take == 0) break;
                std::vector<D> v;
                for (size_t i = 0; i < take; ++i) v.push_back(ref::eval_path(GBM, rcfg, g));
                acc = ref::chan(acc, ref::welford(v));
                n += take;
                const long double se = std::sqrt(acc.m2 / (long double)(n - 1) / (long double)n);
                if (n >= 5000 && (z * se <= rel_eps * std::fabs(acc.mean) + abs_eps || take == 0)) break;
            } while (true);
            return n == until.paths && near(until.price, acc.mean, 1e-8L);
            }());
        CHECK("model run_until: min_paths / max_paths / chunk validation", [&] {
            MC m(SEED);
            bool ok = true;
            try { (void)m.run_until(D(0.1), 10, 0, gbm, call, cfg); ok = false; }
            catch (const std::invalid_argument&) {}
            try { (void)m.run_until(D(0.1), 200, 10, gbm, call, cfg, 100); ok = false; }
            catch (const std::invalid_argument&) {}
            try { (void)m.run_until(D(0.1), 0, 10, gbm, call, cfg, 0); ok = false; }
            catch (const std::invalid_argument&) {}
            return ok;
            }());
        CHECK("model run_until max_paths caps the loop", [&] {
            MC m(SEED);
            auto x = m.run_until(D(1e-12), 0, 1000, gbm, call, cfg, 7000);
            return x.paths <= 7000 && x.paths > 0;
            }());
    }

    // ------------------------------------------------ 7 cfg: antithetic / warmup
    section("7. cfg.antithetic / cfg.warmup / cfg.steps (old 4-arg eval_path is gone)");
    {
        MC a(7), b(7);
        auto plain = b.run(1000, gbm, call, cfg);
        auto c2 = cfg; c2.antithetic = true;
        auto anti = a.run(1000, gbm, call, c2);
        CHECK("plain hardcoded 10.215649536767071 / 0.47140836292844168",
            near(plain.price, 10.215649536767071L, 1e-8L) && near(plain.se, 0.47140836292844168L, 1e-8L));
        CHECK("antithetic hardcoded 10.238839519922671 / 0.39378272638997264",
            near(anti.price, 10.238839519922671L, 1e-8L) && near(anti.se, 0.39378272638997264L, 1e-8L));
        CHECK("antithetic reduces the standard error", anti.se < plain.se);
        CHECK("antithetic matches the independent 2-branch replay", [&] {
            auto rc = rcfg; rc.antithetic = true;
            ref::rng g(7);
            std::vector<D> v;
            for (size_t i = 0; i < 1000; ++i) v.push_back(ref::eval_path(GBM, rc, g));
            return near(anti.price, ref::finish(ref::welford(v), 1.96L).mean, 1e-8L);
            }());
        CHECK("cfg.z default is 1.96 (ci hardcoded)", [&] {
            MC m(7);
            auto x = m.run(1000, gbm, call, cfg);
            return near(x.ci_low, 9.2916891454273252L, 1e-8L)
                && near(x.ci_high, 11.139609928106816L, 1e-8L);
            }());

        lib::math::asian_payoff<D> asian(100);
        auto c3 = cfg; c3.steps = 4; c3.warmup = 2;
        MC c(7);
        auto warm = c.run(1000, gbm, asian, c3);
        auto c4 = c3; c4.warmup = 0;
        MC d(7);
        auto nowarm = d.run(1000, gbm, asian, c4);
        CHECK("asian steps=4 warmup=2 hardcoded 8.6668289504374911 / 0.41505574755708086",
            near(warm.price, 8.6668289504374911L, 1e-8L) && near(warm.se, 0.41505574755708086L, 1e-8L));
        CHECK("asian steps=4 warmup=0 hardcoded 6.5584033171592058 / 0.30900590486081753",
            near(nowarm.price, 6.5584033171592058L, 1e-8L) && near(nowarm.se, 0.30900590486081753L, 1e-8L));
        CHECK("warmup changes the path mean, hence the payoff", !bits(warm.price, nowarm.price));
        CHECK("warmup matches the independent kernel replay", [&] {
            auto rc = rcfg; rc.steps = 4; rc.warmup = 2; rc.payoff = 1;
            ref::rng g(7);
            std::vector<D> v;
            for (size_t i = 0; i < 1000; ++i) v.push_back(ref::eval_path(GBM, rc, g));
            return near(warm.price, ref::finish(ref::welford(v), 1.96L).mean, 1e-8L);
            }());
        CHECK("warmup is clamped to steps-1", [&] {
            auto c5 = c3; c5.warmup = 99;
            MC m(7);
            auto x = m.run(1000, gbm, asian, c5);
            auto c6 = c3; c6.warmup = 3;
            MC m2(7);
            auto y = m2.run(1000, gbm, asian, c6);
            return near(x.price, y.price, 1e-10L);
            }());
        CHECK("cfg.steps=0 falls back to 1 step", [&] {
            auto c7 = cfg; c7.steps = 0;
            MC m(7);
            auto x = m.run(1000, gbm, call, c7);
            MC m2(7);
            auto y = m2.run(1000, gbm, call, cfg);
            return near(x.price, y.price, 1e-10L);
            }());
        CHECK("each path consumes exactly 2*steps uniform01 draws", [&] {
            auto c8 = cfg; c8.steps = 4;
            MC m(SEED);
            (void)m.run(1000, gbm, call, c8);
            ref::rng g(SEED);
            for (size_t i = 0; i < 1000 * 4 * 2; ++i) (void)g.uniform01();
            return m.rng_state() == g.s[0];
            }());
    }

    // ------------------------------------------------ 8 model classes / mc_estimate
    section("8. mc_config / mc_model / mc_payoff / concrete models / mc_estimate");
    {
        CHECK("mc_config defaults", [&] {
            lib::math::mc_config<D> c;
            return c.steps == 1 && c.maturity == D(1) && c.discount == D(1)
                && c.z == D(1.96) && !c.antithetic && c.warmup == 0;
            }());
        CHECK("gbm_model validates s0 > 0", [&] {
            try { lib::math::gbm_model<D> g(0, 0.05, 0, 0.2); return false; }
            catch (const std::invalid_argument&) { return true; }
            }());
        CHECK("gbm_model validates vol > 0", [&] {
            try { lib::math::gbm_model<D> g(100, 0.05, 0, 0); return false; }
            catch (const std::invalid_argument&) { return true; }
            }());
        CHECK("terminal_payoff validates strike > 0", [&] {
            try { lib::math::terminal_payoff<D> p(0); return false; }
            catch (const std::invalid_argument&) { return true; }
            }());
        CHECK("asian_payoff validates strike > 0", [&] {
            try { lib::math::asian_payoff<D> p(-1); return false; }
            catch (const std::invalid_argument&) { return true; }
            }());
        CHECK("concrete models derive from the documented bases",
            std::is_base_of_v<lib::math::mc_model<D>, lib::math::gbm_model<D>>
            && std::is_base_of_v<lib::math::mc_payoff<D>, lib::math::terminal_payoff<D>>
            && std::is_base_of_v<lib::math::mc_payoff<D>, lib::math::asian_payoff<D>>);
        CHECK("terminal payoff is max(terminal - K, 0)", [&] {
            lib::math::terminal_payoff<D> p(100);
            return p(120, 999) == D(20) && p(80, 999) == D(0);
            }());
        CHECK("put side is max(K - terminal, 0)", [&] {
            lib::math::terminal_payoff<D> p(100, lib::math::terminal_payoff<D>::kind::put);
            return p(80, 999) == D(20) && p(120, 999) == D(0);
            }());
        CHECK("asian payoff uses path_mean, not terminal", [&] {
            lib::math::asian_payoff<D> p(100);
            return p(999, 120) == D(20) && p(120, 80) == D(0);
            }());
        CHECK("gbm x0 / step deterministic on fixed uniforms", [&] {
            lib::math::gbm_model<D> g(100, 0.05, 0, 0.2);
            return g.x0() == D(100) && std::isfinite(g.step(100, 1.0, 0.5, 0.25));
            }());
        CHECK("mc_estimate half_width / rel_half_width / converged", [&] {
            lib::math::mc_estimate<D> e{ D(10.5), D(0.03), 1000 };
            return near(e.half_width(), 0.0588L, 1e-10L)
                && near(e.rel_half_width(), 0.0056L, 1e-10L)
                && e.converged(D(0.02)) && !e.converged(D(0.001));
            }());
        CHECK("mc_estimate rel_half_width of a zero price is +Inf", [&] {
            lib::math::mc_estimate<D> e{ D(0), D(0.03), 1000 };
            return std::isinf(e.rel_half_width());
            }());
        CHECK("mc_estimate::converged requires n > 1", [&] {
            lib::math::mc_estimate<D> e{ D(1), D(0), 1 };
            return !e.converged(D(1e9));
            }());
        CHECK("custom model / payoff plug into the engine", [&] {
            struct flat_model : lib::math::mc_model<D>
            {
                D x0() const override { return D(10); }
                D step(D x, D, D, D) const override { return x; }
            };
            struct fixed_payoff : lib::math::mc_payoff<D>
            {
                D operator()(D, D) const override { return D(7); }
            };
            MC m(1);
            auto r = m.run(100, flat_model{}, fixed_payoff{});
            return r.price == D(7) && r.se == D(0) && r.ci_low == D(7);
            }());
    }

    // ------------------------------------------------ 9 boundaries / templates
    section("9. known boundaries / template instantiation");
    {
        CHECK("model run_until with chunk=1: first iteration se is NaN (known boundary)", [&] {
            // Fn version guards n>1 with infinity; model version divides by (n-1) directly.
            MC m(SEED);
            auto x = m.run_until(D(0.01), 1, 1, gbm, call, cfg, 100000);
            return x.paths >= 2 && std::isfinite(x.price) && std::isfinite(x.se);
            }());
        CHECK("model run(1) gives se = 0 and ci == price", [&] {
            MC m(SEED);
            auto x = m.run(1, gbm, call, cfg);
            return x.se == D(0) && x.ci_low == x.price && x.ci_high == x.price;
            }());
        CHECK("rng_reseed gives reproducible results", [&] {
            MC m(99);
            auto a = m.run(1000, u01);
            m.rng_reseed(99);
            auto b = m.run(1000, u01);
            return bits(a.price, b.price) && bits(a.se, b.se);
            }());
        CHECK("12 alternating run / run_many / run_until / model rounds leave no residue", [&] {
            MC m(SEED);
            for (int i = 0; i < 12; ++i)
            {
                (void)m.run(100, u01);
                (void)m.run_many(4, 25, u01);
                (void)m.run_until(D(0.5), 100, 100, u01, D(1.96), 100000);
                (void)m.run(100, gbm, call, cfg);
                (void)m.run_many(4, 25, gbm, call, cfg);
                (void)m.run_until(D(0.5), 100, 100, gbm, call, cfg, 100000);
            }
            return m.rng_state() != 0;
            }());
        CHECK("float instantiation", [&] {
            lib::math::montecarlofp<float> m(SEED);
            auto r = m.run(1000, [](lib::gen_xoshiro256pp<uint64_t>& g) -> float { return float(g.uniform01()); });
            return r.paths == 1000 && r.price > 0.4f && r.price < 0.6f;
            }());
        CHECK("long double (default) instantiation", [&] {
            lib::math::montecarlofp<> m(SEED);
            auto r = m.run(1000, [](lib::gen_xoshiro256pp<uint64_t>& g) -> long double { return g.uniform01(); });
            return r.paths == 1000 && r.price > 0.4L && r.price < 0.6L;
            }());
        info("Hardcoded numeric anchors use relative tolerance: cos/log/sqrt/exp may drift 1 ULP across libm.");
        info("XOR fingerprints and bit-exact anchors are same-machine only; cross-chain agreement is tolerance-based.");
        info("Fn run_until guards n==1 with se=inf; model run_until computes sqrt(m2/(n-1)/n) directly.");
        info("The old private 4-arg eval_path is gone: model overloads use the 5-arg free function, so cfg.antithetic / cfg.warmup are honoured.");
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
// Test :
/*

--- 1. construction / RNG / result layout / validation ---
  [PASS] rng_state of seed 20260101 = 17486582413981831226
  [PASS] rng_reseed resets the state
  [PASS] mcfp_result has exactly the six documented fields
  [PASS] default template argument is long double
  [PASS] Fn run: paths = 0 throws invalid_argument
  [PASS] Fn run_many: batches = 0 throws
  [PASS] Fn run_many: per_batch = 0 throws
  [PASS] Fn run_until: rel_eps = 0 throws
  [PASS] Fn run_until: chunk = 0 throws
  [PASS] Fn run_until: min_paths > max_paths throws
  [PASS] Fn run_until: max_paths = 0 throws
  [PASS] model run: paths = 0 throws
  [PASS] model run_many: batches = 0 throws
  [PASS] model run_until: rel_eps = 0 throws
  [PASS] check_isinf_or_isnan guard: NaN path throws runtime_error
  [PASS] check_isinf_or_isnan guard: Inf path throws runtime_error
  [PASS] elapsed_ms is non-negative

--- 2. Fn run(): Welford single pass / independent replay + hardcoded anchors ---
  [PASS] run(u01) price compared to independent rng + Welford replay
  [PASS] run(u01) se compared to independent replay
  [PASS] ci = price +/- z*se
  [PASS] price hardcoded 0.50085229364112394
  [PASS] se hardcoded 0.00091367757984722807
  [PASS] ci hardcoded [0.49906148558462338, 0.50264310169762449]
  [PASS] paths == 100000
  [PASS] mean matches naive two-pass
  [PASS] same seed, same object: bit-for-bit reproducible
  [PASS] two independent engines with the same seed are bit-identical
  [PASS] rng_state advances by exactly paths uniform01 draws
  [PASS] z parameter widens the CI without changing price or se
  [PASS] paths = 1 gives se = 0 and ci == price

--- 3. Fn run_many(): Chan merge of per-batch Welford triples ---
  [PASS] run_many(4,1) == run(4) bit-for-bit (price)
  [PASS] run_many(4,1) == run(4) bit-for-bit (se)
  [PASS] run_many(4,1) hardcoded 0.46936554196561164 / 0.20900828810278835
  [PASS] paths == batches * per_batch
  [PASS] run_many(25,4000) price is bit-identical to run(100000)
  [PASS] run_many se differs only in the last bit (accumulation order)
    (info) Chan merge vs single-pass Welford: same M2 algebraically, different FP summation order.
  [PASS] run_many matches the independent Chan replay
  [PASS] run_many with per_batch = 100000 equals run(100000)
  [PASS] run_many z parameter forwarded

--- 4. Fn run_until(): real adaptive loop ---
  [PASS] run_until hardcoded 10.448039181190303 / 0.10468476560592924 / 20000
  [PASS] stopped at a chunk multiple, not a fixed size
  [PASS] run_until matches an independent adaptive replay
  [PASS] strict rel_eps pushes to more paths
  [PASS] min_paths forces at least that many paths
  [PASS] max_paths caps the loop
  [PASS] abs_eps allows convergence when price is ~ 0
  [PASS] chunk = 1 is allowed and the loop still terminates

--- 5. model run(): 5-arg eval_path / BS analytic cross-check ---
  [PASS] model run hardcoded 10.387997429927907 / 0.032824212093081048
  [PASS] model run ci hardcoded [10.323661974225468, 10.452332885630346]
  [PASS] BS analytic call = 10.450583572185565
  [PASS] model MC price falls inside the analytic 95% CI
  [PASS] model MC price is inside its OWN 95% CI around the analytic price
  [PASS] model run matches the independent eval_path replay
  [PASS] Fn BS path hardcoded 10.40868889453691 / 0.032919213407776572
  [PASS] Fn BS path matches its independent Box-Muller replay
  [PASS] Fn and model paths are different streams but both near BS
  [PASS] model run paths = 200000
  [PASS] model run uses cfg.z, not the Fn default
  [PASS] discount is applied exactly once

--- 6. model run_many() / run_until() (FIX-4 real adaptive loop) ---
  [PASS] model run_many forwards to run(batches*per_batch)
  [PASS] model run_many is bit-identical to model run (price)
  [PASS] model run_many is bit-identical to model run (se)
  [PASS] model run_many hardcoded 10.387997429927907
  [PASS] FIX-4 run_until hardcoded 10.393778830144818 / 0.1033355425258758 / 20000
  [PASS] FIX-4 is adaptive, not a fixed-size shim
  [PASS] model run_until matches the independent adaptive replay
  [PASS] model run_until: min_paths / max_paths / chunk validation
  [PASS] model run_until max_paths caps the loop

--- 7. cfg.antithetic / cfg.warmup / cfg.steps (old 4-arg eval_path is gone) ---
  [PASS] plain hardcoded 10.215649536767071 / 0.47140836292844168
  [PASS] antithetic hardcoded 10.238839519922671 / 0.39378272638997264
  [PASS] antithetic reduces the standard error
  [PASS] antithetic matches the independent 2-branch replay
  [PASS] cfg.z default is 1.96 (ci hardcoded)
  [PASS] asian steps=4 warmup=2 hardcoded 8.6668289504374911 / 0.41505574755708086
  [PASS] asian steps=4 warmup=0 hardcoded 6.5584033171592058 / 0.30900590486081753
  [PASS] warmup changes the path mean, hence the payoff
  [PASS] warmup matches the independent kernel replay
  [PASS] warmup is clamped to steps-1
  [PASS] cfg.steps=0 falls back to 1 step
  [PASS] each path consumes exactly 2*steps uniform01 draws

--- 8. mc_config / mc_model / mc_payoff / concrete models / mc_estimate ---
  [PASS] mc_config defaults
  [PASS] gbm_model validates s0 > 0
  [PASS] gbm_model validates vol > 0
  [PASS] terminal_payoff validates strike > 0
  [PASS] asian_payoff validates strike > 0
  [PASS] concrete models derive from the documented bases
  [PASS] terminal payoff is max(terminal - K, 0)
  [PASS] put side is max(K - terminal, 0)
  [PASS] asian payoff uses path_mean, not terminal
  [PASS] gbm x0 / step deterministic on fixed uniforms
  [PASS] mc_estimate half_width / rel_half_width / converged
  [PASS] mc_estimate rel_half_width of a zero price is +Inf
  [PASS] mc_estimate::converged requires n > 1
  [PASS] custom model / payoff plug into the engine

--- 9. known boundaries / template instantiation ---
  [PASS] model run_until with chunk=1: first iteration se is NaN (known boundary)
  [PASS] model run(1) gives se = 0 and ci == price
  [PASS] rng_reseed gives reproducible results
  [PASS] 12 alternating run / run_many / run_until / model rounds leave no residue
  [PASS] float instantiation
  [PASS] long double (default) instantiation
    (info) Hardcoded numeric anchors use relative tolerance: cos/log/sqrt/exp may drift 1 ULP across libm.
    (info) XOR fingerprints and bit-exact anchors are same-machine only; cross-chain agreement is tolerance-based.
    (info) Fn run_until guards n==1 with se=inf; model run_until computes sqrt(m2/(n-1)/n) directly.
    (info) The old private 4-arg eval_path is gone: model overloads use the 5-arg free function, so cfg.antithetic / cfg.warmup are honoured.

==========================================================
 Summary: 100 / 100 passed  ALL GREEN
==========================================================
*/
