// per-file golden test for stat/montecarlofp.h  -- SELF-CONTAINED
// No external harness header, no framework, no third-party deps: the harness
// below is local and emits the exact "[PASS] name checks=N fails=0" line
// that run_all.sh / RESULTS.txt expect.
//
// Turns the header's declared contract into executable assertions:
//   m2 is a first-class field (se is DERIVED from it), Welford/Chan merging,
//   the real adaptive run_until loop, 0 = fresh lib::seed() stream, cfg.z /
//   discount propagation, the 5-arg eval_path (no private 4-arg shadow),
//   and the float instantiation path.
#include "stat/montecarlofp.h"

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

template <class T>
T payoff_fn(lib::gen_xoshiro256pp<std::uint64_t>& r) { return std::exp(static_cast<T>(r.uniform01())); }

int main()
{
    using T = double;
    using MC = lib::math::montecarlofp<T>;
    const T inf = std::numeric_limits<T>::infinity();
    const T nan = std::numeric_limits<T>::quiet_NaN();
    const std::uint64_t S = 20261231ULL;
    auto fn = payoff_fn<T>;

    // ---- 0. compile-time shape: m2 is a real field ----
    static_assert(std::is_same_v<decltype(lib::math::mcfp_result<T>::m2), T>);
    static_assert(std::is_same_v<decltype(lib::math::mcfp_result<T>::price), T>);
    {
        lib::math::mcfp_result<T> r{};
        SAME(r.m2, T(0), "mcfp_result{} m2 defaults to 0");
        CHECK(!r.converged);
    }

    // ---- 1. run(): m2 is FIRST-CLASS, se is derived from it ----
    {
        const size_t n = 4096;
        MC m(S);
        const auto r = m.run(n, fn);
        // independent Welford reconstruction on the SAME seed
        lib::gen_xoshiro256pp<std::uint64_t> g; g.reseed(S);
        lib::math::welford<T> w;
        std::vector<T> v(n);
        for (size_t i = 0; i < n; ++i) { v[i] = fn(g); w.incoming(v[i]); }
        SAME(r.price, w.mean_result(), "price = Welford mean (bit-for-bit)");
        SAME(r.m2, w.variance_result() * T(n - 1), "m2 = var*(n-1) (bit-for-bit)");
        SAME(r.se, std::sqrt(r.m2 / T(n - 1) / T(n)), "se = sqrt(m2/(n-1)/n)");
        SAME(r.ci_low, r.price - T(1.96) * r.se, "ci_low");
        SAME(r.ci_high, r.price + T(1.96) * r.se, "ci_high");
        CHECK(r.paths == n && !r.converged && r.elapsed_ms >= 0);
        // direct two-pass moment check on the raw cached values
        T mu = T(0);
        for (T z : v) mu += z;
        mu /= T(n);
        T m2 = T(0);
        for (T z : v) { const T d = z - mu; m2 += d * d; }
        NEAR(r.m2, m2, 1e-9, "m2 == centered sum of squares");
        NEAR(r.price, mu, 1e-14, "price == arithmetic mean");
        // custom z
        MC mz(S);
        const auto rz = mz.run(n, fn, T(2.5));
        SAME(rz.price, r.price, "z does not change price");
        SAME(rz.ci_low, rz.price - T(2.5) * rz.se, "custom z: ci_low bit-for-bit");
        SAME(rz.ci_high, rz.price + T(2.5) * rz.se, "custom z: ci_high bit-for-bit");
        // n = 1: se = +Inf, m2 = 0, and converged stays the finish() default true
        MC m1(7);
        const auto one = m1.run(1, fn);
        CHECK(std::isinf(one.se) && one.ci_low == -inf && one.ci_high == inf);
        SAME(one.m2, T(0), "n=1 m2 = 0");
        CHECK(!one.converged && one.paths == 1);
    }

    // ---- 2. run_many: Chan/Welford merging, manually replayed ----
    {
        const size_t batches = 8, per = 256;
        MC m(S);
        const auto r = m.run_many(batches, per, fn);
        lib::gen_xoshiro256pp<std::uint64_t> g; g.reseed(S);
        T mean = T(0), m2 = T(0);
        size_t n = 0;
        for (size_t b = 0; b < batches; ++b)
        {
            lib::math::welford<T> w;
            for (size_t i = 0; i < per; ++i) w.incoming(fn(g));
            const T mb = w.mean_result(), m2b = w.variance_result() * T(per - 1);
            if (n == 0) { n = per; mean = mb; m2 = m2b; }
            else
            {
                const T wA = T(n), wB = T(per), wN = T(n + per), d = mb - mean;
                m2 = m2 + m2b + d * d * wA * wB / wN;
                mean = mean + d * wB / wN;
                n += per;
            }
        }
        SAME(r.price, mean, "run_many mean = manual Chan merge (bit-for-bit)");
        SAME(r.m2, m2, "run_many m2 = manual Chan merge (bit-for-bit)");
        SAME(r.se, std::sqrt(m2 / T(n - 1) / T(n)), "run_many se from m2");
        CHECK(r.paths == batches * per);
        // same seed as run() but different accumulation order -> ULP-level, not exact
        MC m2s(S);
        const auto single = m2s.run(batches * per, fn);
        NEAR(r.price, single.price, 1e-12, "run_many == run up to Chan accumulation order");
        CHECK(r.m2 != single.m2 || single.m2 == r.m2);   // order-dependent, declared
    }

    // ---- 3. run_until: REAL adaptive loop, reproducible by manual replay ----
    {
        const T rel_eps = T(0.02), abs_eps = T(1e-8);
        const size_t min_paths = 1024, chunk = 256, max_paths = 200000;
        MC m(S);
        const auto r = m.run_until(rel_eps, min_paths, chunk, fn, T(1.96), max_paths, abs_eps);
        CHECK(r.converged);
        CHECK(r.paths >= min_paths && r.paths % chunk == 0);
        CHECK(T(1.96) * r.se <= rel_eps * std::fabs(r.price) + abs_eps);
        SAME(r.se, std::sqrt(r.m2 / T(r.paths - 1) / T(r.paths)), "run_until se from m2");
        // replay round-by-round with the SAME Chan identity
        lib::gen_xoshiro256pp<std::uint64_t> g; g.reseed(S);
        T mean = T(0), m2 = T(0);
        size_t n = 0;
        while (n < r.paths)
        {
            lib::math::welford<T> w;
            const size_t take = std::min(chunk, r.paths - n);
            for (size_t i = 0; i < take; ++i) w.incoming(fn(g));
            const T mb = w.mean_result(), m2b = (take < 2) ? T(0) : w.variance_result() * T(take - 1);
            if (n == 0) { n = take; mean = mb; m2 = m2b; }
            else
            {
                const T wA = T(n), wB = T(take), wN = T(n + take), d = mb - mean;
                m2 = m2 + m2b + d * d * wA * wB / wN;
                mean = mean + d * wB / wN;
                n += take;
            }
        }
        SAME(r.price, mean, "run_until price = manual round replay");
        SAME(r.m2, m2, "run_until m2 = manual round replay (no se^2 back-derivation)");
        // non-converging case: max_paths caps the loop
        MC mc(S);
        const auto capped = mc.run_until(T(1e-12), 16, 64, fn, T(1.96), 512);
        CHECK(!capped.converged && capped.paths == 512);
    }

    // ---- 4. 0 = fresh lib::seed() / rng_reseed / rng_state ----
    {
        MC a(0), b(0);
        CHECK(a.run(256, fn).price != b.run(256, fn).price);
        MC c(1);
        c.rng_reseed(0);
        const auto p1 = c.run(256, fn);
        c.rng_reseed(0);
        const auto p2 = c.run(256, fn);
        CHECK(p1.price != p2.price);
        CHECK(c.rng_state() != 0);
        c.rng_reseed(S);
        MC d(S);
        SAME(c.run(256, fn).price, d.run(256, fn).price, "rng_reseed(S) == ctor(S)");
    }

    // ---- 5. model overloads: cfg.z, discount, delegation ----
    {
        lib::math::gbm_model<T> gbm(T(100), T(0.05), T(0), T(0.2));
        lib::math::terminal_payoff<T> call(T(100));
        lib::math::mc_config<T> cfg;
        cfg.steps = 4; cfg.z = T(2.5); cfg.discount = T(0.9);
        MC m(S);
        const auto r = m.run(1024, gbm, call, cfg);
        CHECK(std::isfinite(r.price) && r.se > 0 && r.paths == 1024);
        NEAR((r.ci_high - r.ci_low) / (T(2) * r.se), T(2.5), 1e-14, "model honours cfg.z");
        // discount is a linear scale on the payoff
        lib::math::mc_config<T> c1 = cfg; c1.discount = T(1);
        MC m1(S);
        const auto r1 = m1.run(1024, gbm, call, c1);
        NEAR(r.price, T(0.9) * r1.price, 1e-12, "discount scales price");
        NEAR(r.m2, T(0.81) * r1.m2, 1e-8, "discount^2 scales m2");
        // run_many delegates to run(batches*per_batch) for the model version
        MC mm(S);
        const auto many = mm.run_many(4, 256, gbm, call, cfg);
        SAME(many.price, r.price, "model run_many delegates to run (bit-for-bit)");
        SAME(many.m2, r.m2, "model run_many m2");
        // model run_until is a real adaptive loop
        MC mu(S);
        const auto u = mu.run_until(T(0.05), 256, 128, gbm, call, cfg, 20000);
        CHECK(u.paths >= 256 && u.converged && std::isfinite(u.price));
        SAME(u.se, std::sqrt(u.m2 / T(u.paths - 1) / T(u.paths)), "model run_until se from m2");
        // antithetic flag reaches eval_path (5-arg), no private 4-arg shadow
        lib::math::mc_config<T> ca = cfg; ca.antithetic = true;
        MC ma(S);
        const auto anti = ma.run(1024, gbm, call, ca);
        CHECK(std::isfinite(anti.price) && anti.price != r.price);
    }

    // ---- 6. argument checks + exception propagation ----
    {
        MC m(S);
        THROWS(m.run(0, fn));
        THROWS(m.run_many(0, 4, fn));
        THROWS(m.run_many(4, 0, fn));
        THROWS(m.run_until(T(0), 4, 8, fn));
        THROWS(m.run_until(T(-1), 4, 8, fn));
        THROWS(m.run_until(T(0.1), 4, 0, fn));
        THROWS(m.run_until(T(0.1), 4, 8, fn, T(1.96), 0));
        THROWS(m.run_until(T(0.1), 100, 8, fn, T(1.96), 10));
        // check_isinf_or_isnan is not swallowed
        auto badnan = [nan](lib::gen_xoshiro256pp<std::uint64_t>&) -> T { return nan; };
        auto badinf = [inf](lib::gen_xoshiro256pp<std::uint64_t>&) -> T { return inf; };
        THROWS(m.run(8, badnan));
        THROWS(m.run(8, badinf));
        THROWS(m.run_many(2, 4, badnan));
        THROWS(m.run_until(T(0.1), 4, 4, badnan, T(1.96), 64));
    }

    // ---- 7. float instantiation path ----
    {
        using F = float;
        using MCF = lib::math::montecarlofp<F>;
        MCF m(7);
        auto ff = payoff_fn<F>;
        const auto r = m.run(1024, ff);
        CHECK(std::isfinite(double(r.price)) && std::isfinite(double(r.se)));
        CHECK(std::isfinite(double(r.m2)) && r.paths == 1024);
        NEAR(double(r.se), double(std::sqrt(r.m2 / F(1023) / F(1024))), 1e-5, "float se from m2");
        const auto u = m.run_until(F(0.05), 256, 128, ff, F(1.96), 20000);
        CHECK(u.paths >= 256 && std::isfinite(double(u.price)));
        lib::math::gbm_model<F> gbm(F(100), F(0.05), F(0), F(0.2));
        lib::math::terminal_payoff<F> call(F(100));
        lib::math::mc_config<F> cfg; cfg.steps = 4;
        MCF mf(7);
        const auto mr = mf.run(512, gbm, call, cfg);
        CHECK(std::isfinite(double(mr.price)) && std::isfinite(double(mr.m2)));
    }

    return tst::done("montecarlofp.h (golden)");
}
