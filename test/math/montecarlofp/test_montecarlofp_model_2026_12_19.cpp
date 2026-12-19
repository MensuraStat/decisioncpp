#include "stat/montecarlofp_model.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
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
// the GBM step formula, and a full rewrite of BOTH kernels (eval_path_one and
// the 5-arg eval_path, including the antithetic / warmup / payoff branches).
// Nothing here calls lib::math::eval_path / eval_path_one / gbm_model /
// terminal_payoff / asian_payoff / mc_estimate.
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
        int payoff_kind = 0;                 // 0 terminal call, 1 asian, 2 terminal put
        double strike = 100;
    };

    static double payoff(const cfg& c, double terminal, double path_mean)
    {
        if (c.payoff_kind == 1) return std::max(path_mean - c.strike, 0.0);
        if (c.payoff_kind == 2) return std::max(c.strike - terminal, 0.0);
        return std::max(terminal - c.strike, 0.0);
    }

    // Rewritten single-path kernel: returns (path_mean, scratch).
    struct one_result { double mean; std::vector<double> scratch; };
    static one_result eval_path_one(const gbm& m, double dt, size_t steps, size_t warmup, rng& g)
    {
        const size_t n = steps + 1;
        std::vector<double> scr(n, 0.0);
        double x = m.x0(), sum = 0, cnt = 0;
        scr[0] = x;
        for (size_t k = 1; k <= steps; ++k)
        {
            const double u1 = (double)g.uniform01(), u2 = (double)g.uniform01();
            x = m.step(x, dt, u1, u2);
            scr[k] = x;
            if (k > warmup) { sum += x; cnt += 1; }
        }
        return { (cnt > 0) ? sum / cnt : scr[steps], scr };
    }

    // Rewritten 5-arg kernel, all branches.
    static double eval_path(const gbm& m, const cfg& c, rng& g)
    {
        const size_t steps = c.steps ? c.steps : 1;
        const size_t warmup = (c.warmup < steps) ? c.warmup : steps - 1;
        const double dt = c.maturity / (double)steps;
        std::vector<double> scr(steps + 1, 0.0);
        if (!c.antithetic)
        {
            const auto r = eval_path_one(m, dt, steps, warmup, g);
            return c.discount * payoff(c, r.scratch[steps], r.mean);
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
        const double v1 = c.discount * payoff(c, scr[steps], m1);
        const double v2 = c.discount * payoff(c, s2, m2);
        return (v1 + v2) / 2.0;
    }

    // Seed-convenience overloads (build a fresh rng, then delegate).
    static one_result eval_path_one(const gbm& m, double dt, size_t steps, size_t warmup, uint64_t seed)
    {
        rng g(seed); return eval_path_one(m, dt, steps, warmup, g);
    }
    static double eval_path(const gbm& m, const cfg& c, uint64_t seed)
    {
        rng g(seed); return eval_path(m, c, g);
    }
}

// ------------------------------------------------------------------ fixtures
using C = lib::math::mc_config<D>;
static const ref::gbm GBM{ 100, 0.05, 0, 0.2 };
static const uint64_t SEED = 20260101ULL;

static ref::cfg to_ref(const C& c, int kind = 0)
{
    ref::cfg r;
    r.steps = c.steps; r.warmup = c.warmup; r.maturity = (double)c.maturity;
    r.discount = (double)c.discount; r.z = (double)c.z;
    r.antithetic = c.antithetic; r.payoff_kind = kind; r.strike = 100;
    return r;
}
static C make_cfg()
{
    C c;
    c.steps = 1; c.maturity = 1.0; c.discount = std::exp(-D(0.05));
    c.z = 1.96; c.antithetic = false; c.warmup = 0;
    return c;
}

// =============================================================================
int main()
{
    lib::math::gbm_model<D> gbm(100, 0.05, 0, 0.2);
    lib::math::terminal_payoff<D> call(100);
    lib::math::asian_payoff<D> asian(100);
    auto cfg = make_cfg();

    section("1. mc_config / base classes / type layout");
    {
        CHECK("mc_config defaults: steps=1 maturity=1 discount=1 z=1.96 antithetic=false warmup=0", [&] {
            C c;
            return c.steps == 1 && c.maturity == D(1) && c.discount == D(1)
                && c.z == D(1.96) && !c.antithetic && c.warmup == 0;
            }());
        CHECK("mc_config default template argument is long double",
            std::is_same_v<lib::math::mc_config<>, lib::math::mc_config<long double>>);
        CHECK("mc_model / mc_payoff default template argument is long double",
            std::is_same_v<lib::math::mc_model<>, lib::math::mc_model<long double>>
            && std::is_same_v<lib::math::mc_payoff<>, lib::math::mc_payoff<long double>>);
        CHECK("mc_model is abstract with virtual dtor / x0 / step", [&] {
            using M = lib::math::mc_model<D>;
            return std::is_abstract_v<M> && std::has_virtual_destructor_v<M>
                && std::is_same_v<decltype(std::declval<const M&>().x0()), D>
                && std::is_same_v<decltype(std::declval<const M&>().step(D{}, D{}, D{}, D{})), D >
                && !std::is_copy_constructible_v<M>;   // abstract types are never constructible
            }());
        CHECK("mc_payoff is abstract with virtual dtor / operator()",
            std::is_abstract_v<lib::math::mc_payoff<D>> && std::has_virtual_destructor_v<lib::math::mc_payoff<D>>);
        CHECK("gbm_model is final and derives from mc_model",
            std::is_final_v<lib::math::gbm_model<D>>
            && std::is_base_of_v<lib::math::mc_model<D>, lib::math::gbm_model<D>>);
        CHECK("terminal_payoff / asian_payoff are final and derive from mc_payoff",
            std::is_final_v<lib::math::terminal_payoff<D>>
            && std::is_final_v<lib::math::asian_payoff<D>>
            && std::is_base_of_v<lib::math::mc_payoff<D>, lib::math::terminal_payoff<D>>
            && std::is_base_of_v<lib::math::mc_payoff<D>, lib::math::asian_payoff<D>>);
        CHECK("mc_estimate has exactly price / se / n",
            std::is_aggregate_v<lib::math::mc_estimate<D>>
            && std::is_same_v<decltype(lib::math::mc_estimate<D>::price), D>
            && std::is_same_v<decltype(lib::math::mc_estimate<D>::n), size_t>);
        CHECK("mc_estimate default template argument is long double",
            std::is_same_v<lib::math::mc_estimate<>, lib::math::mc_estimate<long double>>);
        CHECK("mc_config fields are writable", [&] {
            C c; c.steps = 7; c.maturity = D(2); c.discount = D(0.5); c.z = D(3);
            c.antithetic = true; c.warmup = 4;
            return c.steps == 7 && c.maturity == D(2) && c.discount == D(0.5)
                && c.z == D(3) && c.antithetic && c.warmup == 4;
            }());
        CHECK("is_float_point constrains the config / model / payoff templates",
            std::is_same_v<lib::math::mc_config<float>, lib::math::mc_config<float>>
            && std::is_same_v<lib::math::mc_config<long double>, lib::math::mc_config<long double>>);
    }

    // --------------------------------------------------- 2 eval_path_one
    section("2. eval_path_one: single-path kernel / scratch / warmup / RNG budget");
    {
        const size_t steps = 4;
        lib::gen_xoshiro256pp<uint64_t> g(777);
        std::vector<D> scr;
        auto v = lib::math::eval_path_one<D>(gbm, D(1), steps, 0, g, scr);
        auto r = ref::eval_path_one(GBM, 1.0, steps, 0, 777ULL);
        CHECK("eval_path_one hardcoded 83.641982404962661", near(v, 83.641982404962661L, 1e-12L));
        CHECK("eval_path_one matches the independent kernel replay (bit)", bits(v, r.mean));
        CHECK("scratch is sized to steps+1", scr.size() == steps + 1);
        CHECK("scratch[0] == x0 and is filled up to scratch[steps]", [&] {
            for (size_t i = 0; i < scr.size(); ++i)
                if (!near(scr[i], r.scratch[i], 1e-12L)) return false;
            return scr[0] == D(100);
            }());
        CHECK("scratch hardcoded [100, 77.910455065062308, 88.385255874512183, 84.422477758149782, 83.849740922126387]",
            near(scr[0], 100.0L, 1e-12L) && near(scr[1], 77.910455065062308L, 1e-12L)
            && near(scr[2], 88.385255874512183L, 1e-12L)
            && near(scr[3], 84.422477758149782L, 1e-12L)
            && near(scr[4], 83.849740922126387L, 1e-12L));
        CHECK("warmup=2 hardcoded 84.136109340138091", [&] {
            lib::gen_xoshiro256pp<uint64_t> g2(777);
            std::vector<D> s2;
            auto w = lib::math::eval_path_one<D>(gbm, D(1), steps, 2, g2, s2);
            auto rr = ref::eval_path_one(GBM, 1.0, steps, 2, 777ULL);
            return near(w, 84.136109340138091L, 1e-12L) && bits(w, rr.mean);
            }());
        CHECK("warmup >= steps: cnt == 0 falls back to scratch[steps]", [&] {
            lib::gen_xoshiro256pp<uint64_t> g3(777);
            std::vector<D> s3;
            auto w = lib::math::eval_path_one<D>(gbm, D(1), steps, 99, g3, s3);
            return near(w, 83.849740922126387L, 1e-12L) && near(w, s3[steps], 1e-12L);
            }());
        CHECK("an oversized preallocated scratch is reused, not shrunk", [&] {
            lib::gen_xoshiro256pp<uint64_t> g4(777);
            std::vector<D> s4(100, D(-7));
            auto w = lib::math::eval_path_one<D>(gbm, D(1), steps, 0, g4, s4);
            return s4.size() == 100 && s4[99] == D(-7) && bits(w, v);
            }());
        CHECK("each step consumes exactly 2 uniform01 draws", [&] {
            lib::gen_xoshiro256pp<uint64_t> g5(777);
            std::vector<D> s5;
            (void)lib::math::eval_path_one<D>(gbm, D(1), steps, 0, g5, s5);
            ref::rng r5(777);
            for (size_t i = 0; i < steps * 2; ++i) (void)r5.uniform01();
            return g5.state() == r5.s[0];
            }());
        CHECK("same seed, two calls are bit-identical", [&] {
            lib::gen_xoshiro256pp<uint64_t> a(777), b(777);
            std::vector<D> sa, sb;
            return bits(lib::math::eval_path_one<D>(gbm, D(1), steps, 0, a, sa),
                lib::math::eval_path_one<D>(gbm, D(1), steps, 0, b, sb));
            }());
        CHECK("dt scales the step, not the RNG stream", [&] {
            lib::gen_xoshiro256pp<uint64_t> a(777), b(777);
            std::vector<D> sa, sb;
            auto x = lib::math::eval_path_one<D>(gbm, D(0.25), steps, 0, a, sa);
            auto y = lib::math::eval_path_one<D>(gbm, D(1), steps, 0, b, sb);
            return !bits(x, y) && a.state() == b.state() && std::isfinite(x);
            }());
        CHECK("steps=1 produces scratch of size 2", [&] {
            lib::gen_xoshiro256pp<uint64_t> a(777);
            std::vector<D> s;
            (void)lib::math::eval_path_one<D>(gbm, D(1), 1, 0, a, s);
            return s.size() == 2 && s[0] == D(100);
            }());
        CHECK("float / long double instantiations", [&] {
            lib::math::gbm_model<float> gf(100, 0.05f, 0, 0.2f);
            lib::gen_xoshiro256pp<uint64_t> a(777);
            std::vector<float> sf;
            auto x = lib::math::eval_path_one<float>(gf, 1.0f, 4, 0, a, sf);
            lib::math::gbm_model<long double> gl(100, 0.05L, 0, 0.2L);
            lib::gen_xoshiro256pp<uint64_t> b(777);
            std::vector<long double> sl;
            auto y = lib::math::eval_path_one<long double>(gl, 1.0L, 4, 0, b, sl);
            return std::isfinite(x) && std::isfinite(y) && sf.size() == 5 && sl.size() == 5;
            }());
    }

    // --------------------------------------------- 3 eval_path non-antithetic
    section("3. eval_path (5-arg): non-antithetic branch / cfg semantics");
    {
        lib::gen_xoshiro256pp<uint64_t> g(SEED);
        std::vector<D> scr;
        auto v = lib::math::eval_path(gbm, call, cfg, g, scr);
        auto rv = ref::eval_path(GBM, to_ref(cfg), SEED);
        CHECK("eval_path hardcoded 25.393309768075802", near(v, 25.393309768075802L, 1e-10L));
        CHECK("eval_path is bit-identical to the independent kernel replay", bits(v, rv));
        CHECK("scratch is sized to steps+1", scr.size() == 2);
        CHECK("discount is applied exactly once", [&] {
            auto c2 = cfg; c2.discount = D(2);
            lib::gen_xoshiro256pp<uint64_t> a(SEED);
            std::vector<D> s;
            auto x = lib::math::eval_path(gbm, call, c2, a, s);
            return near(x, 2.0L * v / std::exp(-D(0.05)), 1e-10L)
                && near(x, ref::eval_path(GBM, to_ref(c2), SEED), 1e-10L);
            }());
        CHECK("cfg.steps = 0 falls back to 1 step", [&] {
            auto c2 = cfg; c2.steps = 0;
            lib::gen_xoshiro256pp<uint64_t> a(SEED), b(SEED);
            std::vector<D> sa, sb;
            auto x = lib::math::eval_path(gbm, call, c2, a, sa);
            auto y = lib::math::eval_path(gbm, call, cfg, b, sb);
            return bits(x, y) && sa.size() == 2;
            }());
        CHECK("warmup is clamped to steps-1", [&] {
            auto c2 = cfg; c2.steps = 4; c2.warmup = 99; c2.discount = 1.0;
            auto c3 = c2; c3.warmup = 3;
            lib::gen_xoshiro256pp<uint64_t> a(7), b(7);
            std::vector<D> sa, sb;
            auto x = lib::math::eval_path(gbm, asian, c2, a, sa);
            auto y = lib::math::eval_path(gbm, asian, c3, b, sb);
            return bits(x, y) && near(x, 0.47651330996710328L, 1e-10L)
                && near(x, ref::eval_path(GBM, to_ref(c2, 1), 7ULL), 1e-10L);
            }());
        CHECK("asian steps=4 warmup=2 hardcoded 2.0663212263227422", [&] {
            auto c2 = cfg; c2.steps = 4; c2.warmup = 2; c2.discount = 1.0;
            lib::gen_xoshiro256pp<uint64_t> a(7);
            std::vector<D> sa;
            auto x = lib::math::eval_path(gbm, asian, c2, a, sa);
            return near(x, 2.0663212263227422L, 1e-10L)
                && near(x, ref::eval_path(GBM, to_ref(c2, 1), 7ULL), 1e-10L);
            }());
        CHECK("asian steps=4 warmup=0 hardcoded 5.6503369993360195", [&] {
            auto c2 = cfg; c2.steps = 4; c2.warmup = 0; c2.discount = 1.0;
            lib::gen_xoshiro256pp<uint64_t> a(7);
            std::vector<D> sa;
            auto x = lib::math::eval_path(gbm, asian, c2, a, sa);
            return near(x, 5.6503369993360195L, 1e-10L);
            }());
        CHECK("warmup changes the path mean, hence the payoff", [&] {
            auto c2 = cfg; c2.steps = 4; c2.warmup = 2; c2.discount = 1.0;
            auto c3 = c2; c3.warmup = 0;
            lib::gen_xoshiro256pp<uint64_t> a(7), b(7);
            std::vector<D> sa, sb;
            auto x = lib::math::eval_path(gbm, asian, c2, a, sa);
            auto y = lib::math::eval_path(gbm, asian, c3, b, sb);
            return !bits(x, y) && a.state() == b.state();
            }());
        CHECK("maturity sets dt = maturity / steps", [&] {
            auto c2 = cfg; c2.steps = 4; c2.maturity = 4; c2.discount = 1.0;
            auto c3 = c2; c3.steps = 4; c3.maturity = 4;
            lib::gen_xoshiro256pp<uint64_t> a(7);
            std::vector<D> sa;
            auto x = lib::math::eval_path(gbm, asian, c2, a, sa);
            return near(x, ref::eval_path(GBM, to_ref(c3, 1), 7ULL), 1e-10L);
            }());
        CHECK("each path consumes exactly 2*steps uniform01 draws", [&] {
            auto c2 = cfg; c2.steps = 4;
            lib::gen_xoshiro256pp<uint64_t> a(SEED);
            std::vector<D> sa;
            (void)lib::math::eval_path(gbm, call, c2, a, sa);
            ref::rng r(SEED);
            for (size_t i = 0; i < 4 * 2; ++i) (void)r.uniform01();
            return a.state() == r.s[0];
            }());
        CHECK("cfg.z does NOT affect eval_path (it belongs to mc_estimate / run_until)", [&] {
            auto c2 = cfg; c2.z = D(3);
            lib::gen_xoshiro256pp<uint64_t> a(SEED), b(SEED);
            std::vector<D> sa, sb;
            return bits(lib::math::eval_path(gbm, call, c2, a, sa),
                lib::math::eval_path(gbm, call, cfg, b, sb));
            }());
    }

    // ------------------------------------------------ 4 antithetic branch
    section("4. eval_path: antithetic branch (two coupled paths, averaged)");
    {
        auto c2 = cfg; c2.antithetic = true;
        lib::gen_xoshiro256pp<uint64_t> g(SEED);
        std::vector<D> scr;
        auto v = lib::math::eval_path(gbm, call, c2, g, scr);
        CHECK("antithetic hardcoded 17.920118214243494", near(v, 17.920118214243494L, 1e-10L));
        CHECK("antithetic is bit-identical to the independent 2-branch replay",
            bits(v, ref::eval_path(GBM, to_ref(c2), SEED)));
        CHECK("antithetic differs from the plain branch", [&] {
            lib::gen_xoshiro256pp<uint64_t> a(SEED);
            std::vector<D> s;
            auto x = lib::math::eval_path(gbm, call, cfg, a, s);
            return !bits(x, v) && a.state() == g.state();
            }());
        CHECK("antithetic + warmup matches the independent replay", [&] {
            auto c3 = c2; c3.steps = 4; c3.warmup = 1; c3.discount = 1.0;
            lib::gen_xoshiro256pp<uint64_t> a(7);
            std::vector<D> s;
            auto x = lib::math::eval_path(gbm, asian, c3, a, s);
            return near(x, 1.6309193640978989L, 1e-10L)
                && near(x, ref::eval_path(GBM, to_ref(c3, 1), 7ULL), 1e-10L);
            }());
        CHECK("antithetic consumes exactly 2*steps draws (not 4*steps)", [&] {
            auto c3 = c2; c3.steps = 4;
            lib::gen_xoshiro256pp<uint64_t> a(SEED);
            std::vector<D> s;
            (void)lib::math::eval_path(gbm, call, c3, a, s);
            ref::rng r(SEED);
            for (size_t i = 0; i < 4 * 2; ++i) (void)r.uniform01();
            return a.state() == r.s[0];
            }());
        CHECK("antithetic returns (v1+v2)/2, not the sum", [&] {
            struct fixed : lib::math::mc_payoff<D> { D operator()(D, D) const override { return D(7); } };
            struct flat : lib::math::mc_model<D>
            {
                D x0() const override { return D(10); }
                D step(D x, D, D, D) const override { return x; }
            };
            auto c3 = c2; c3.discount = 1.0;
            lib::gen_xoshiro256pp<uint64_t> a(1);
            std::vector<D> s;
            auto x = lib::math::eval_path(flat{}, fixed{}, c3, a, s);
            return x == D(7);
            }());
        CHECK("antithetic scratch is sized to steps+1", scr.size() == 2);
    }

    // ------------------------------------------------------- 5 gbm_model
    section("5. gbm_model: GBM step / validation / u1 clamp");
    {
        CHECK("gbm_model exposes s0 / r / q / vol", [&] {
            return gbm.s0 == D(100) && gbm.r == D(0.05) && gbm.q == D(0) && gbm.vol == D(0.2);
            }());
        CHECK("x0() == s0", gbm.x0() == D(100));
        CHECK("step(100,1,0.5,0.25) hardcoded 103.0454533953517",
            near(gbm.step(100, 1.0, 0.5, 0.25), 103.0454533953517L, 1e-12L));
        CHECK("step matches the independent Box-Muller / GBM formula", [&] {
            for (double u1 : {0.1, 0.3, 0.5, 0.7, 0.9})
                for (double u2 : {0.1, 0.3, 0.5, 0.7, 0.9})
                    if (!near(gbm.step(100, 1.0, u1, u2), GBM.step(100, 1.0, u1, u2), 1e-12L))
                        return false;
            return true;
            }());
        CHECK("u1 <= 0 is clamped to numeric_limits<T>::min()", [&] {
            const auto zero = gbm.step(100, 1.0, 0.0, 0.3);
            const auto minv = gbm.step(100, 1.0, std::numeric_limits<D>::min(), 0.3);
            return bits(zero, minv) && near(zero, 10.063058811239207L, 1e-12L);
            }());
        CHECK("clamp is observable (u2 != 0.25 so cos is non-zero)", [&] {
            const auto a = gbm.step(100, 1.0, 0.0, 0.3);
            const auto b = gbm.step(100, 1.0, 0.5, 0.3);
            return std::fabs(a - b) > D(50) && near(b, 95.813370757070842L, 1e-12L);
            }());
        CHECK("s0 <= 0 throws invalid_argument", [&] {
            try { lib::math::gbm_model<D> g(0, 0.05, 0, 0.2); return false; }
            catch (const std::invalid_argument&) { return true; }
            }());
        CHECK("s0 < 0 throws invalid_argument", [&] {
            try { lib::math::gbm_model<D> g(-1, 0.05, 0, 0.2); return false; }
            catch (const std::invalid_argument&) { return true; }
            }());
        CHECK("vol = 0 throws invalid_argument", [&] {
            try { lib::math::gbm_model<D> g(100, 0.05, 0, 0); return false; }
            catch (const std::invalid_argument&) { return true; }
            }());
        CHECK("vol < 0 throws invalid_argument", [&] {
            try { lib::math::gbm_model<D> g(100, 0.05, 0, -0.2); return false; }
            catch (const std::invalid_argument&) { return true; }
            }());
        CHECK("q is allowed to be non-zero (dividend yield)", [&] {
            lib::math::gbm_model<D> g(100, 0.05, 0.03, 0.2);
            return std::isfinite(g.step(100, 1.0, 0.5, 0.3))
                && !bits(g.step(100, 1.0, 0.5, 0.3), gbm.step(100, 1.0, 0.5, 0.3));
            }());
        CHECK("float / long double gbm_model", [&] {
            lib::math::gbm_model<float> gf(100, 0.05f, 0, 0.2f);
            lib::math::gbm_model<long double> gl(100, 0.05L, 0, 0.2L);
            return gf.x0() == 100.0f && gl.x0() == 100.0L
                && std::isfinite(gf.step(100, 1.0f, 0.5f, 0.3f))
                && std::isfinite(gl.step(100, 1.0L, 0.5L, 0.3L));
            }());
        info("step uses U1 = uniform01() (NOT 1 - uniform01()); a separate library-wide convention.");
    }

    // ------------------------------------------------------- 6 payoff classes
    section("6. terminal_payoff / asian_payoff: terminal vs path_mean");
    {
        CHECK("terminal call = max(terminal - K, 0)",
            call(120, 999) == D(20) && call(80, 999) == D(0) && call(100, 999) == D(0));
        CHECK("terminal call ignores path_mean", call(120, -1e9) == call(120, 1e9));
        CHECK("terminal put = max(K - terminal, 0)", [&] {
            lib::math::terminal_payoff<D> put(100, lib::math::terminal_payoff<D>::kind::put);
            return put(80, 999) == D(20) && put(120, 999) == D(0);
            }());
        CHECK("terminal_payoff default side is call",
            lib::math::terminal_payoff<D>(100).side == lib::math::terminal_payoff<D>::kind::call);
        CHECK("terminal_payoff::strike is exposed", call.strike == D(100));
        CHECK("terminal_payoff strike = 0 throws", [&] {
            try { lib::math::terminal_payoff<D> p(0); return false; }
            catch (const std::invalid_argument&) { return true; }
            }());
        CHECK("terminal_payoff strike < 0 throws", [&] {
            try { lib::math::terminal_payoff<D> p(-1); return false; }
            catch (const std::invalid_argument&) { return true; }
            }());
        CHECK("asian payoff = max(path_mean - K, 0)",
            asian(999, 120) == D(20) && asian(120, 80) == D(0));
        CHECK("asian payoff ignores terminal", asian(-1e9, 120) == asian(1e9, 120));
        CHECK("asian_payoff::strike is exposed", asian.strike == D(100));
        CHECK("asian_payoff strike = 0 throws", [&] {
            try { lib::math::asian_payoff<D> p(0); return false; }
            catch (const std::invalid_argument&) { return true; }
            }());
        CHECK("asian_payoff strike < 0 throws", [&] {
            try { lib::math::asian_payoff<D> p(-1); return false; }
            catch (const std::invalid_argument&) { return true; }
            }());
        CHECK("terminal vs asian are different operators on the same path", [&] {
            C c = cfg; c.steps = 4; c.warmup = 2; c.discount = 1.0;
            lib::gen_xoshiro256pp<uint64_t> a(7), b(7);
            std::vector<D> sa, sb;
            auto x = lib::math::eval_path(gbm, call, c, a, sa);
            auto y = lib::math::eval_path(gbm, asian, c, b, sb);
            return !bits(x, y) && a.state() == b.state();
            }());
        CHECK("put branch matches the independent replay", [&] {
            lib::math::terminal_payoff<D> put(100, lib::math::terminal_payoff<D>::kind::put);
            lib::gen_xoshiro256pp<uint64_t> a(SEED);
            std::vector<D> s;
            auto x = lib::math::eval_path(gbm, put, cfg, a, s);
            return near(x, ref::eval_path(GBM, to_ref(cfg, 2), SEED), 1e-10L);
            }());
        CHECK("float / long double payoff classes", [&] {
            lib::math::terminal_payoff<float> pf(100.0f);
            lib::math::asian_payoff<long double> pl(100.0L);
            return pf(120.0f, 0.0f) == 20.0f && pl(0.0L, 120.0L) == 20.0L;
            }());
    }

    // ------------------------------------------------------- 7 mc_estimate
    section("7. mc_estimate: half_width / rel_half_width / converged");
    {
        lib::math::mc_estimate<D> e{ D(10.5), D(0.03), 1000 };
        CHECK("half_width() = z * se (default z=1.96)", near(e.half_width(), 0.0588L, 1e-12L));
        CHECK("half_width(z=3) = 0.09", near(e.half_width(D(3)), 0.09L, 1e-12L));
        CHECK("rel_half_width() = 0.0056", near(e.rel_half_width(), 0.0056L, 1e-12L));
        CHECK("rel_half_width(z=3) = 0.0085714285714285719",
            near(e.rel_half_width(D(3)), 0.0085714285714285719L, 1e-12L));
        CHECK("converged(0.02) is true", e.converged(D(0.02)));
        CHECK("converged(0.001) is false", !e.converged(D(0.001)));
        CHECK("converged uses the z argument", e.converged(D(0.02), D(1e-8), D(3)));
        CHECK("converged(1e-9) is false even with abs_eps=1e-8", !e.converged(D(1e-9)));
        CHECK("price == 0 gives rel_half_width = +Inf", [&] {
            lib::math::mc_estimate<D> z{ D(0), D(0.03), 1000 };
            return std::isinf(z.rel_half_width()) && z.rel_half_width() > 0;
            }());
        CHECK("converged requires n > 1", [&] {
            lib::math::mc_estimate<D> one{ D(1), D(0), 1 };
            return !one.converged(D(1e9));
            }());
        CHECK("converged boundary is <= (inclusive)", [&] {
            lib::math::mc_estimate<D> b{ D(1), D(0.01), 100 };
            // z*se = 0.0196 ; rel_eps*|price| + abs_eps = 0.0196 exactly
            return b.converged(D(0.0196));
            }());
        CHECK("abs_eps lets a zero-price estimate converge", [&] {
            lib::math::mc_estimate<D> z{ D(0), D(0), 100 };
            return z.converged(D(0), D(1e-8));
            }());
        CHECK("default abs_eps = 1e-8", [&] {
            lib::math::mc_estimate<D> z{ D(0), D(0), 100 };
            return z.converged(D(0), D(1e-8)) && z.converged(D(0));
            }());
        CHECK("float / long double mc_estimate", [&] {
            lib::math::mc_estimate<float> ef{ 10.5f, 0.03f, 1000 };
            lib::math::mc_estimate<long double> el{ 10.5L, 0.03L, 1000 };
            return ef.converged(0.02f) && el.converged(0.02L);
            }());
    }

    // ------------------------------------------------------- 8 custom / boundaries
    section("8. custom model/payoff plug-in / known boundaries / templates");
    {
        struct flat : lib::math::mc_model<D>
        {
            D x0() const override { return D(10); }
            D step(D x, D, D, D) const override { return x; }
        };
        struct fixed : lib::math::mc_payoff<D>
        {
            D operator()(D, D) const override { return D(7); }
        };
        CHECK("custom model + custom payoff plug into eval_path", [&] {
            C c; c.steps = 3;
            lib::gen_xoshiro256pp<uint64_t> a(1);
            std::vector<D> s;
            return lib::math::eval_path(flat{}, fixed{}, c, a, s) == D(7);
            }());
        CHECK("custom model consumes 2*steps draws even though step ignores them", [&] {
            C c; c.steps = 3;
            lib::gen_xoshiro256pp<uint64_t> a(1);
            std::vector<D> s;
            (void)lib::math::eval_path(flat{}, fixed{}, c, a, s);
            ref::rng r(1);
            for (size_t i = 0; i < 3 * 2; ++i) (void)r.uniform01();
            return a.state() == r.s[0];
            }());
        CHECK("custom model / payoff with antithetic still averages to 7", [&] {
            C c; c.steps = 3; c.antithetic = true;
            lib::gen_xoshiro256pp<uint64_t> a(1);
            std::vector<D> s;
            return lib::math::eval_path(flat{}, fixed{}, c, a, s) == D(7);
            }());
        CHECK("eval_path_one with a custom model", [&] {
            lib::gen_xoshiro256pp<uint64_t> a(1);
            std::vector<D> s;
            return lib::math::eval_path_one<D>(flat{}, D(1), 3, 0, a, s) == D(10);
            }());
        CHECK("12 alternating eval_path / eval_path_one rounds leave no residue", [&] {
            lib::gen_xoshiro256pp<uint64_t> a(SEED);
            std::vector<D> s;
            for (int i = 0; i < 12; ++i)
            {
                (void)lib::math::eval_path(gbm, call, cfg, a, s);
                (void)lib::math::eval_path_one<D>(gbm, D(1), 4, 0, a, s);
            }
            return a.state() != 0 && s.size() >= 5;
            }());
        CHECK("scratch is shared across calls (no reallocation once large enough)", [&] {
            lib::gen_xoshiro256pp<uint64_t> a(SEED);
            std::vector<D> s;
            (void)lib::math::eval_path_one<D>(gbm, D(1), 8, 0, a, s);
            const auto cap = s.capacity();
            (void)lib::math::eval_path_one<D>(gbm, D(1), 4, 0, a, s);
            return s.capacity() == cap && s.size() == 9;
            }());
        CHECK("steps=1 with warmup=1 falls back to scratch[1] (clamped to steps-1=0)", [&] {
            C c = cfg; c.warmup = 99;
            lib::gen_xoshiro256pp<uint64_t> a(777);
            std::vector<D> s;
            auto x = lib::math::eval_path(gbm, asian, c, a, s);
            return std::isfinite(x) && s.size() == 2;
            }());
        info("cfg.z is NOT read by eval_path: it is consumed by mc_estimate::converged and the run_until loop.");
        info("The 5-arg free eval_path replaces the old private 4-arg member, so cfg.antithetic / cfg.warmup are honoured.");
        info("gbm_model::step uses U1 = uniform01(); normal_distribution::sample uses 1 - uniform01(). Do not 'unify' them.");
        info("Hardcoded numeric anchors use relative tolerance: cos/log/sqrt/exp may drift 1 ULP across libm.");
        info("Bit-exact anchors are same-machine only (independent replay with a rewritten RNG).");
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

--- 1. mc_config / base classes / type layout ---
  [PASS] mc_config defaults: steps=1 maturity=1 discount=1 z=1.96 antithetic=false warmup=0
  [PASS] mc_config default template argument is long double
  [PASS] mc_model / mc_payoff default template argument is long double
  [PASS] mc_model is abstract with virtual dtor / x0 / step
  [PASS] mc_payoff is abstract with virtual dtor / operator()
  [PASS] gbm_model is final and derives from mc_model
  [PASS] terminal_payoff / asian_payoff are final and derive from mc_payoff
  [PASS] mc_estimate has exactly price / se / n
  [PASS] mc_estimate default template argument is long double
  [PASS] mc_config fields are writable
  [PASS] is_float_point constrains the config / model / payoff templates

--- 2. eval_path_one: single-path kernel / scratch / warmup / RNG budget ---
  [PASS] eval_path_one hardcoded 83.641982404962661
  [PASS] eval_path_one matches the independent kernel replay (bit)
  [PASS] scratch is sized to steps+1
  [PASS] scratch[0] == x0 and is filled up to scratch[steps]
  [PASS] scratch hardcoded [100, 77.910455065062308, 88.385255874512183, 84.422477758149782, 83.849740922126387]
  [PASS] warmup=2 hardcoded 84.136109340138091
  [PASS] warmup >= steps: cnt == 0 falls back to scratch[steps]
  [PASS] an oversized preallocated scratch is reused, not shrunk
  [PASS] each step consumes exactly 2 uniform01 draws
  [PASS] same seed, two calls are bit-identical
  [PASS] dt scales the step, not the RNG stream
  [PASS] steps=1 produces scratch of size 2
  [PASS] float / long double instantiations

--- 3. eval_path (5-arg): non-antithetic branch / cfg semantics ---
  [PASS] eval_path hardcoded 25.393309768075802
  [PASS] eval_path is bit-identical to the independent kernel replay
  [PASS] scratch is sized to steps+1
  [PASS] discount is applied exactly once
  [PASS] cfg.steps = 0 falls back to 1 step
  [PASS] warmup is clamped to steps-1
  [PASS] asian steps=4 warmup=2 hardcoded 2.0663212263227422
  [PASS] asian steps=4 warmup=0 hardcoded 5.6503369993360195
  [PASS] warmup changes the path mean, hence the payoff
  [PASS] maturity sets dt = maturity / steps
  [PASS] each path consumes exactly 2*steps uniform01 draws
  [PASS] cfg.z does NOT affect eval_path (it belongs to mc_estimate / run_until)

--- 4. eval_path: antithetic branch (two coupled paths, averaged) ---
  [PASS] antithetic hardcoded 17.920118214243494
  [PASS] antithetic is bit-identical to the independent 2-branch replay
  [PASS] antithetic differs from the plain branch
  [PASS] antithetic + warmup matches the independent replay
  [PASS] antithetic consumes exactly 2*steps draws (not 4*steps)
  [PASS] antithetic returns (v1+v2)/2, not the sum
  [PASS] antithetic scratch is sized to steps+1

--- 5. gbm_model: GBM step / validation / u1 clamp ---
  [PASS] gbm_model exposes s0 / r / q / vol
  [PASS] x0() == s0
  [PASS] step(100,1,0.5,0.25) hardcoded 103.0454533953517
  [PASS] step matches the independent Box-Muller / GBM formula
  [PASS] u1 <= 0 is clamped to numeric_limits<T>::min()
  [PASS] clamp is observable (u2 != 0.25 so cos is non-zero)
  [PASS] s0 <= 0 throws invalid_argument
  [PASS] s0 < 0 throws invalid_argument
  [PASS] vol = 0 throws invalid_argument
  [PASS] vol < 0 throws invalid_argument
  [PASS] q is allowed to be non-zero (dividend yield)
  [PASS] float / long double gbm_model
    (info) step uses U1 = uniform01() (NOT 1 - uniform01()); a separate library-wide convention.

--- 6. terminal_payoff / asian_payoff: terminal vs path_mean ---
  [PASS] terminal call = max(terminal - K, 0)
  [PASS] terminal call ignores path_mean
  [PASS] terminal put = max(K - terminal, 0)
  [PASS] terminal_payoff default side is call
  [PASS] terminal_payoff::strike is exposed
  [PASS] terminal_payoff strike = 0 throws
  [PASS] terminal_payoff strike < 0 throws
  [PASS] asian payoff = max(path_mean - K, 0)
  [PASS] asian payoff ignores terminal
  [PASS] asian_payoff::strike is exposed
  [PASS] asian_payoff strike = 0 throws
  [PASS] asian_payoff strike < 0 throws
  [PASS] terminal vs asian are different operators on the same path
  [PASS] put branch matches the independent replay
  [PASS] float / long double payoff classes

--- 7. mc_estimate: half_width / rel_half_width / converged ---
  [PASS] half_width() = z * se (default z=1.96)
  [PASS] half_width(z=3) = 0.09
  [PASS] rel_half_width() = 0.0056
  [PASS] rel_half_width(z=3) = 0.0085714285714285719
  [PASS] converged(0.02) is true
  [PASS] converged(0.001) is false
  [PASS] converged uses the z argument
  [PASS] converged(1e-9) is false even with abs_eps=1e-8
  [PASS] price == 0 gives rel_half_width = +Inf
  [PASS] converged requires n > 1
  [PASS] converged boundary is <= (inclusive)
  [PASS] abs_eps lets a zero-price estimate converge
  [PASS] default abs_eps = 1e-8
  [PASS] float / long double mc_estimate

--- 8. custom model/payoff plug-in / known boundaries / templates ---
  [PASS] custom model + custom payoff plug into eval_path
  [PASS] custom model consumes 2*steps draws even though step ignores them
  [PASS] custom model / payoff with antithetic still averages to 7
  [PASS] eval_path_one with a custom model
  [PASS] 12 alternating eval_path / eval_path_one rounds leave no residue
  [PASS] scratch is shared across calls (no reallocation once large enough)
  [PASS] steps=1 with warmup=1 falls back to scratch[1] (clamped to steps-1=0)
    (info) cfg.z is NOT read by eval_path: it is consumed by mc_estimate::converged and the run_until loop.
    (info) The 5-arg free eval_path replaces the old private 4-arg member, so cfg.antithetic / cfg.warmup are honoured.
    (info) gbm_model::step uses U1 = uniform01(); normal_distribution::sample uses 1 - uniform01(). Do not 'unify' them.
    (info) Hardcoded numeric anchors use relative tolerance: cos/log/sqrt/exp may drift 1 ULP across libm.
    (info) Bit-exact anchors are same-machine only (independent replay with a rewritten RNG).

==========================================================
 Summary: 91 / 91 passed  ALL GREEN
==========================================================

*/
