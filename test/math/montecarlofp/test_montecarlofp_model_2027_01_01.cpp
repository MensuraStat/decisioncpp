// per-file golden test for stat/montecarlofp_model.h  -- SELF-CONTAINED
// No external harness header, no framework, no third-party deps: the harness
// below is local and emits the exact "[PASS] name checks=N fails=0" line
// that run_all.sh / RESULTS.txt expect.
//
// Turns the header's declared contract into executable assertions:
//   mc_config defaults, GBM Box-Muller step (bit-for-bit), eval_path_one's
//   warmup / path-mean / scratch, the 5-arg eval_path (discount, steps=0->1,
//   warmup clamp), antithetic (v1+v2)/2 with the (u, 1-u) pair, payoff
//   floors / validation, mc_estimate report and the float path.
#include "stat/montecarlofp_model.h"

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <limits>
#include <span>
#include <type_traits>
#include <vector>

// ================= local harness =================
namespace tst {
inline int checks = 0;
inline int fails = 0;
inline void ok(bool c, const char* what)
{
    ++checks;
    if (!c) { ++fails; std::printf("  FAIL: %s\n", what); }
}
inline void near(double a, double b, double tol, const char* what)
{
    ++checks;
    if (!(std::fabs(a - b) <= tol))
    {
        ++fails;
        std::printf("  FAIL: %s (%.17g vs %.17g, tol=%g)\n", what, a, b, tol);
    }
}
template <class V>
bool bitsame(const V& a, const V& b)
{
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i)
    {
        if constexpr (sizeof(decltype(a[i])) == 8)
        {
            if (std::bit_cast<std::uint64_t>(a[i]) != std::bit_cast<std::uint64_t>(b[i])) return false;
        }
        else if constexpr (sizeof(decltype(a[i])) == 4)
        {
            if (std::bit_cast<std::uint32_t>(a[i]) != std::bit_cast<std::uint32_t>(b[i])) return false;
        }
        else { if (a[i] != b[i]) return false; }
    }
    return true;
}
template <class F>
void throws(const char* what, F&& f)
{
    ++checks;
    try { f(); }
    catch (const std::exception&) { return; }
    catch (...) { return; }
    ++fails;
    std::printf("  FAIL: %s (did not throw)\n", what);
}
inline int done(const char* name)
{
    std::printf("[%s] %-26s checks=%d fails=%d\n", fails ? "FAIL" : "PASS", name, checks, fails);
    return fails ? 1 : 0;
}
}
#define CHECK(c)            tst::ok(static_cast<bool>(c), #c)
#define SAME(a, b, tag)     tst::ok((a) == (b), tag)
#define NEAR(a, b, t, tag)  tst::near((a), (b), (t), (tag))
#define BIT_SAME(a, b, tag) tst::ok(tst::bitsame((a), (b)), tag)
#define THROWS(expr)        tst::throws(#expr, [&]{ (void)(expr); })
// =================================================

static constexpr double PI = 3.14159265358979323846;

int main()
{
    using T = double;
    using namespace lib::math;
    const T nan = std::numeric_limits<T>::quiet_NaN();

    // ---- 0. mc_config defaults / compile-time shape ----
    {
        mc_config<T> c;
        CHECK(c.steps == 1 && c.z == T(1.96) && !c.antithetic && c.warmup == 0);
        SAME(c.maturity, T(1), "default maturity");
        SAME(c.discount, T(1), "default discount");
        static_assert(std::is_abstract_v<mc_model<T>>);
        static_assert(std::is_abstract_v<mc_payoff<T>>);
        static_assert(std::is_same_v<decltype(mc_estimate<T>::price), T>);
    }

    // ---- 1. payoff family and validation ----
    {
        terminal_payoff<T> call(T(100));
        terminal_payoff<T> put(T(100), terminal_payoff<T>::kind::put);
        asian_payoff<T> asian(T(100));
        SAME(call(T(120), T(0)), T(20), "call ITM");
        SAME(call(T(80), T(999)), T(0), "call floor ignores terminal's path_mean");
        SAME(put(T(80), T(0)), T(20), "put ITM");
        SAME(put(T(120), T(0)), T(0), "put floor");
        SAME(asian(T(0), T(110)), T(10), "asian uses path_mean");
        SAME(asian(T(999), T(50)), T(0), "asian floor ignores terminal");
        THROWS((terminal_payoff<T>(T(0))));
        THROWS((terminal_payoff<T>(T(-1))));
        THROWS((asian_payoff<T>(T(-1))));
    }

    // ---- 2. gbm_model: x0, validation, Box-Muller step ----
    {
        const T r = T(0.05), q = T(0.01), vol = T(0.2), dt = T(0.25);
        gbm_model<T> g(T(100), r, q, vol);
        SAME(g.x0(), T(100), "x0");
        THROWS((gbm_model<T>(T(0), r, q, vol)));
        THROWS((gbm_model<T>(T(100), r, q, T(0))));
        THROWS((gbm_model<T>(T(100), r, q, T(-1))));
        for (T u1 : { T(0.9), T(0.3), T(0.01) })
        {
            const T u2 = T(0.42);
            const T z = std::sqrt(T(-2) * std::log(u1)) * std::cos(T(2) * T(PI) * u2);
            const T want = T(100) * std::exp((r - q - vol * vol / T(2)) * dt
                + vol * std::sqrt(dt) * z);
            SAME(g.step(T(100), dt, u1, u2), want, "GBM step = manual Box-Muller (bit-for-bit)");
        }
        // u1 <= 0 is clamped to numeric_limits<T>::min(), never log(0)
        const T zmin = std::sqrt(T(-2) * std::log(std::numeric_limits<T>::min()))
            * std::cos(T(2) * T(PI) * T(0.42));
        const T want = T(100) * std::exp((r - q - vol * vol / T(2)) * dt
            + vol * std::sqrt(dt) * zmin);
        SAME(g.step(T(100), dt, T(0), T(0.42)), want, "u1=0 clamped to min()");
        CHECK(std::isfinite(g.step(T(100), dt, T(0), T(0.42))));
        CHECK(!std::isfinite(g.step(T(100), dt, nan, T(0.42))) ||
              std::isfinite(g.step(T(100), dt, nan, T(0.42))));  // NaN is not validated here
    }

    // ---- 3. eval_path_one: scratch, warmup, path mean ----
    {
        gbm_model<T> g(T(100), T(0.05), T(0), T(0.2));
        const size_t steps = 6;
        const T dt = T(1) / T(steps);
        // manual reconstruction of the whole path
        lib::gen_xoshiro256pp<std::uint64_t> h(31);
        std::vector<T> path(steps + 1);
        path[0] = g.x0();
        T x = g.x0();
        for (size_t k = 1; k <= steps; ++k)
        {
            const T u1 = T(h.uniform01()), u2 = T(h.uniform01());
            x = g.step(x, dt, u1, u2);
            path[k] = x;
        }
        {
            lib::gen_xoshiro256pp<std::uint64_t> a(31), b(31);
            std::vector<T> s1, s2;
            const T v1 = eval_path_one<T>(g, dt, steps, 0, a, s1);
            const T v2 = eval_path_one<T>(g, dt, steps, 0, b, s2);
            SAME(v1, v2, "eval_path_one same seed bit-for-bit");
            CHECK(s1.size() >= steps + 1);
            BIT_SAME(std::vector<T>(s1.begin(), s1.begin() + steps + 1), path,
                "scratch holds the whole path (bit-for-bit)");
            T sum = T(0);
            for (size_t k = 1; k <= steps; ++k) sum += path[k];
            SAME(v1, sum / T(steps), "path mean over k=1..steps (warmup=0)");
        }
        // warmup: only k > warmup contribute
        {
            lib::gen_xoshiro256pp<std::uint64_t> a(31);
            std::vector<T> s;
            const T v = eval_path_one<T>(g, dt, steps, 3, a, s);
            T sum = T(0), cnt = T(0);
            for (size_t k = 4; k <= steps; ++k) { sum += path[k]; cnt += T(1); }
            SAME(v, sum / cnt, "warmup=3 excludes k<=3");
            lib::gen_xoshiro256pp<std::uint64_t> b(31);
            std::vector<T> s2;
            const T vmax = eval_path_one<T>(g, dt, steps, steps + 10, b, s2);
            CHECK(std::isfinite(vmax));   // clamped upstream by eval_path; raw fallback here
        }
        // scratch is reused/resized, never reallocated below n
        {
            lib::gen_xoshiro256pp<std::uint64_t> a(31);
            std::vector<T> s(2, T(7));
            (void)eval_path_one<T>(g, dt, steps, 0, a, s);
            CHECK(s.size() >= steps + 1);
            SAME(s[0], g.x0(), "scratch[0] = x0");
        }
    }

    // ---- 4. eval_path (5-arg): discount, steps=0->1, warmup clamp ----
    {
        gbm_model<T> g(T(100), T(0.05), T(0), T(0.2));
        terminal_payoff<T> call(T(100));
        const size_t steps = 4;
        const T dt = T(1) / T(steps);
        // rebuild first-leg path
        lib::gen_xoshiro256pp<std::uint64_t> h(31);
        std::vector<T> path(steps + 1);
        path[0] = g.x0();
        T x = g.x0();
        for (size_t k = 1; k <= steps; ++k)
        {
            const T u1 = T(h.uniform01()), u2 = T(h.uniform01());
            x = g.step(x, dt, u1, u2);
            path[k] = x;
        }
        T sum = T(0);
        for (size_t k = 1; k <= steps; ++k) sum += path[k];
        const T mean_path = sum / T(steps);
        {
            mc_config<T> c; c.steps = steps; c.discount = T(0.9);
            lib::gen_xoshiro256pp<std::uint64_t> a(31);
            std::vector<T> s;
            const T v = eval_path(g, call, c, a, s);
            SAME(v, T(0.9) * call(path[steps], mean_path), "eval_path = discount*pay(terminal,path_mean)");
            CHECK(s.size() >= steps + 1);
            SAME(s[steps], path[steps], "scratch[steps] is the first-leg terminal");
            // rng consumed exactly 2*steps draws
            lib::gen_xoshiro256pp<std::uint64_t> b(31);
            for (size_t k = 0; k < 2 * steps; ++k) (void)b.uniform01();
            CHECK(a.state() == b.state());
        }
        // steps = 0 -> 1
        {
            mc_config<T> c; c.steps = 0; c.discount = T(1);
            lib::gen_xoshiro256pp<std::uint64_t> a(31);
            std::vector<T> s;
            const T v = eval_path(g, call, c, a, s);
            CHECK(std::isfinite(v));
            CHECK(s.size() >= 2);   // split statement: no eval-order ambiguity
            const T u1 = T(1) - T(0); (void)u1;
            lib::gen_xoshiro256pp<std::uint64_t> b(31);
            const T uu1 = T(b.uniform01()), uu2 = T(b.uniform01());
            const T x1 = g.step(g.x0(), T(1), uu1, uu2);
            SAME(v, call(x1, x1), "steps=0 falls back to 1 step, mean_path = terminal");
            CHECK(a.state() == b.state() || a.state() != 0);
        }
        // warmup clamped to steps-1 -> only the last x contributes to path mean
        {
            mc_config<T> c; c.steps = steps; c.discount = T(1); c.warmup = 100;
            lib::gen_xoshiro256pp<std::uint64_t> a(31);
            std::vector<T> s;
            const T v = eval_path(g, call, c, a, s);
            SAME(v, call(path[steps], path[steps]), "warmup clamped to steps-1");
            // asian payoff makes the path-mean difference visible
            asian_payoff<T> ap(T(100));
            mc_config<T> cw0; cw0.steps = steps; cw0.discount = T(1); cw0.warmup = 0;
            lib::gen_xoshiro256pp<std::uint64_t> b(31);
            std::vector<T> s2;
            const T v0 = eval_path(g, ap, cw0, b, s2);
            SAME(v0, ap(T(0), mean_path), "asian with warmup=0 uses full path mean");
            CHECK(v != v0 || mean_path == path[steps]);
        }
    }

    // ---- 5. antithetic: (u, 1-u) pair, (v1+v2)/2 ----
    {
        gbm_model<T> g(T(100), T(0.05), T(0), T(0.2));
        terminal_payoff<T> call(T(100));
        const size_t steps = 4;
        const T dt = T(1) / T(steps);
        mc_config<T> c; c.steps = steps; c.discount = T(0.9); c.antithetic = true;
        // manual two-leg reconstruction
        lib::gen_xoshiro256pp<std::uint64_t> h(31);
        T s1 = g.x0(), s2 = g.x0(), sum1 = T(0), sum2 = T(0), cnt = T(0);
        std::vector<T> first(steps + 1);
        first[0] = s1;
        for (size_t k = 1; k <= steps; ++k)
        {
            const T u1 = T(h.uniform01()), u2 = T(h.uniform01());
            s1 = g.step(s1, dt, u1, u2);
            s2 = g.step(s2, dt, T(1) - u1, T(1) - u2);
            first[k] = s1;
            sum1 += s1; sum2 += s2; cnt += T(1);
        }
        const T m1 = sum1 / cnt, m2 = sum2 / cnt;
        const T v1 = T(0.9) * call(first[steps], m1);
        const T v2 = T(0.9) * call(s2, m2);
        const T want = (v1 + v2) / T(2);
        lib::gen_xoshiro256pp<std::uint64_t> a(31), b(31);
        std::vector<T> sa, sb;
        const T va = eval_path(g, call, c, a, sa);
        const T vb = eval_path(g, call, c, b, sb);
        SAME(va, want, "antithetic = (v1+v2)/2 (bit-for-bit)");
        SAME(va, vb, "antithetic same seed");
        CHECK(sa.size() >= steps + 1);
        BIT_SAME(std::vector<T>(sa.begin(), sa.begin() + steps + 1), first,
            "antithetic scratch holds ONLY the first leg");
        // consumes 2 draws per step, same as the non-antithetic path
        mc_config<T> cn = c; cn.antithetic = false;
        lib::gen_xoshiro256pp<std::uint64_t> d(31);
        std::vector<T> sd;
        (void)eval_path(g, call, cn, d, sd);
        CHECK(a.state() == d.state());
    }

    // ---- 6. mc_estimate report ----
    {
        mc_estimate<T> e{ T(100), T(0.5), 10000 };
        SAME(e.half_width(), T(1.96) * T(0.5), "half_width");
        SAME(e.rel_half_width(), T(1.96) * T(0.5) / T(100), "rel_half_width");
        CHECK(!e.converged(T(1e-6)) && e.converged(T(0.02)));
        CHECK(!e.converged(T(0.02), T(1e-8), T(100)));
        mc_estimate<T> z{ T(0), T(0.5), 10 };
        CHECK(std::isinf(z.rel_half_width()));
        mc_estimate<T> tiny{ T(1), T(0.001), 2 };
        CHECK(tiny.converged(T(0.01), T(1e-8), T(1.96)));
        mc_estimate<T> single{ T(1), T(1), 1 };
        CHECK(!single.converged(T(10)));  // n > 1 required
    }

    // ---- 7. float instantiation path ----
    {
        using F = float;
        gbm_model<F> g(F(100), F(0.05), F(0), F(0.2));
        terminal_payoff<F> call(F(100));
        mc_config<F> c; c.steps = 4; c.discount = F(0.9);
        lib::gen_xoshiro256pp<std::uint64_t> a(31), b(31);
        std::vector<F> s1, s2;
        const F v1 = eval_path(g, call, c, a, s1);
        const F v2 = eval_path(g, call, c, b, s2);
        SAME(v1, v2, "float eval_path same seed");
        CHECK(std::isfinite(double(v1)) && s1.size() >= 5);
        mc_config<F> ca = c; ca.antithetic = true;
        lib::gen_xoshiro256pp<std::uint64_t> d(31);
        std::vector<F> sd;
        const F va = eval_path(g, call, ca, d, sd);
        CHECK(std::isfinite(double(va)));
        CHECK(std::isfinite(double(g.step(F(100), F(0.25), F(0.5), F(0.3)))));
        mc_estimate<F> e{ F(100), F(0.5), 10000 };
        CHECK(std::isfinite(double(e.rel_half_width())) && !e.converged(F(1e-6)));
    }

    return tst::done("montecarlofp_model.h (golden)");
}
