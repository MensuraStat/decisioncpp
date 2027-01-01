// per-file test for stat/exponential_distribution.h  -- SELF-CONTAINED
// No external harness header, no framework, no third-party deps: the harness
// below is local and emits the exact "[PASS] name checks=N fails=0" line
// that run_all.sh / RESULTS.txt expect.
//
// The two "Reference distribution" headers had NO per-file test before this.
// Turns the declared contracts into executable assertions:
//   construction / moments, log_pdf <-> pdf, cdf + sf = 1, quantile inverse,
//   off-support honesty, log_likelihood / score / aic / bic identities,
//   fit = 1/mean, sample sanity and the float instantiation path.
#include "stat/exponential_distribution.h"

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <limits>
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
#define CHECK(c)           tst::ok(static_cast<bool>(c), #c)
#define NEAR(a, b, t, tag) tst::near((a), (b), (t), (tag))
#define THROWS(expr)       tst::throws(#expr, [&]{ (void)(expr); })
// =================================================

int main()
{
    using T = double;
    using E = lib::math::exponential_distribution<T>;
    const T inf = std::numeric_limits<T>::infinity();
    const T nan = std::numeric_limits<T>::quiet_NaN();

    // ---- 0. compile-time shape ----
    static_assert(std::is_same_v<decltype(std::declval<const E&>().score(
        std::declval<const std::vector<T>&>())), T>);
    static_assert(std::is_same_v<decltype(std::declval<const E&>().log_likelihood(
        std::declval<const std::vector<T>&>())), T>);

    // ---- 1. construction & degenerate hyper-parameters ----
    THROWS(E(T(0)));
    THROWS(E(T(-1)));
    THROWS(E(inf));
    THROWS(E(nan));
    {
        E e(T(2.5));
        NEAR(e.lambda(), T(2.5), 0, "lambda");
        NEAR(e.mean(), T(1) / T(2.5), 1e-16, "mean = 1/lambda");
        NEAR(e.var(), T(1) / (T(2.5) * T(2.5)), 1e-16, "var = 1/lambda^2");
        NEAR(e.sd(), e.mean(), 0, "sd = mean for exponential");
        NEAR(e.median(), std::log(T(2)) / T(2.5), 1e-16, "median = ln2/lambda");
    }

    // ---- 2. six-function identities ----
    {
        const T lam = T(0.75);
        E e(lam);
        for (T x : { T(0), T(0.05), T(0.5), T(1), T(2), T(5), T(10) })
        {
            NEAR(e.log_pdf(x), std::log(lam) - lam * x, 1e-14, "log_pdf = ln lambda - lambda x");
            NEAR(e.pdf(x), std::exp(e.log_pdf(x)), 1e-15, "pdf = exp(log_pdf)");
            NEAR(e.log_sf(x), -lam * x, 1e-15, "log_sf = -lambda x");
            NEAR(e.sf(x), std::exp(e.log_sf(x)), 1e-15, "sf = exp(log_sf)");
            // cdf + sf = 1, computed through -expm1 (no 1-sf cancellation)
            NEAR(e.cdf(x) + e.sf(x), T(1), 1e-14, "cdf + sf = 1");
            // x = 0 gives -Inf on both layers; NEAR would see NaN from Inf-Inf,
            // so compare the layers directly (also pins underflow agreement).
            CHECK(e.log_cdf(x) == std::log(-std::expm1(e.log_sf(x))));
            CHECK(e.cdf(x) == std::exp(e.log_cdf(x)));
            CHECK(e.pdf(x) >= T(0) && e.cdf(x) >= T(0) && e.cdf(x) <= T(1));
            CHECK(e.log_cdf(x) <= T(0) && e.log_sf(x) <= T(0));
        }
        // monotone cdf / decreasing pdf
        T prev = T(0);
        for (T x : { T(0), T(0.5), T(1), T(2), T(5), T(10) })
        {
            CHECK(e.cdf(x) >= prev);
            prev = e.cdf(x);
        }
        CHECK(e.pdf(T(0)) > e.pdf(T(1)) && e.pdf(T(1)) > e.pdf(T(5)));
    }

    // ---- 3. quantile = inverse of cdf, 200-step-free closed form ----
    {
        for (T lam : { T(0.25), T(1), T(2.5), T(10) })
        {
            E e(lam);
            T prev = T(0);
            for (T q : { T(0.025), T(0.25), T(0.5), T(0.75), T(0.975) })
            {
                const T x = e.quantile(q);
                NEAR(e.cdf(x), q, 1e-14, "cdf(quantile(q)) = q");
                CHECK(x > prev);
                prev = x;
            }
            NEAR(e.quantile(T(0.5)), e.median(), 1e-14, "quantile(.5) = median");
        }
        E e(T(1));
        THROWS(e.quantile(T(0)));
        THROWS(e.quantile(T(1)));
        THROWS(e.quantile(T(-0.1)));
        THROWS(e.quantile(T(1.1)));
        THROWS(e.quantile(nan));
        CHECK(e.quantile(T(1) - T(1e-12)) < inf);
    }

    // ---- 4. off-support honesty (NO clamp) ----
    {
        E e(T(2));
        CHECK(e.log_pdf(T(-1)) == -inf);
        CHECK(e.pdf(T(-1)) == T(0));
        CHECK(e.log_cdf(T(0)) == -inf);
        CHECK(e.cdf(T(0)) == T(0));
        CHECK(e.log_sf(T(0)) == T(0));
        CHECK(e.sf(T(0)) == T(1));
        CHECK(e.log_sf(T(-1)) == T(0));        // x < 0 -> 0, declared
        CHECK(e.sf(T(-1)) == T(1));
        CHECK(e.log_cdf(T(-1)) == -inf);
        CHECK(e.log_pdf(inf) == -inf);
        CHECK(e.pdf(inf) == T(0));
        CHECK(e.log_sf(inf) == -inf);
        CHECK(e.cdf(inf) == T(1));
        CHECK(e.log_cdf(inf) == T(0));
    }

    // ---- 5. statistics layer: ll / score / aic / bic identities ----
    {
        const T lam = T(1.8);
        E e(lam);
        const std::vector<T> x{ T(0.1), T(0.4), T(0.9), T(1.5), T(2.2), T(3.0) };
        T ll = T(0), sx = T(0);
        for (T v : x) { ll += e.log_pdf(v); sx += v; }
        NEAR(e.log_likelihood(x), ll, 1e-13, "log_likelihood = sum log_pdf");
        NEAR(e.score(x), T(x.size()) / lam - sx, 1e-13, "score = n/lambda - sum x");
        NEAR(e.aic(x), T(2) - T(2) * ll, 1e-13, "aic = 2 - 2ll (k=1)");
        NEAR(e.aic(x, 3), T(6) - T(2) * ll, 1e-13, "aic(k=3)");
        NEAR(e.bic(x), std::log(T(x.size())) - T(2) * ll, 1e-13, "bic = ln(n) - 2ll");
        NEAR(e.bic(x, 2), T(2) * std::log(T(x.size())) - T(2) * ll, 1e-13, "bic(k=2)");
        THROWS(e.bic(std::vector<T>{}));
        // -Inf from a negative x is NOT swallowed: check_isinf_or_isnan throws
        THROWS(e.log_likelihood(std::vector<T>{T(-1)}));
        NEAR(e.log_likelihood(std::vector<T>{}), T(0), 0, "empty ll = 0");
        // score is the derivative of ll wrt lambda, finite-difference check
        const T h = T(1e-6);
        E ep(lam + h), em(lam - h);
        const T fd = (ep.log_likelihood(x) - em.log_likelihood(x)) / (T(2) * h);
        NEAR(e.score(x), fd, 1e-6, "score matches d(ll)/d(lambda)");
    }

    // ---- 6. fit = 1 / sample mean ----
    {
        const std::vector<T> x{ T(0.2), T(0.5), T(0.8), T(1.3), T(2.2), T(4.0), T(0.1) };
        const T m = [&] { T s = 0; for (T v : x) s += v; return s / T(x.size()); }();
        E f = E::fit(x);
        NEAR(f.lambda(), T(1) / m, 1e-15, "fit -> lambda = 1/mean");
        NEAR(f.mean(), m, 1e-15, "fitted mean = sample mean");
        THROWS(E::fit(std::vector<T>{}));
        THROWS(E::fit(std::vector<T>{T(-1), T(-2)}));
    }

    // ---- 7. sample: u = 1 - uniform01(), so u in (0,1] ----
    {
        E e(T(1.5));
        lib::gen_xoshiro256pp<std::uint64_t> rng(20261231ULL);
        std::vector<T> v;
        v.reserve(20000);
        for (int i = 0; i < 20000; ++i) v.push_back(e.sample(rng));
        T s = T(0);
        bool all_finite = true, all_nonneg = true;
        for (T z : v)
        {
            s += z;
            if (!std::isfinite(z)) all_finite = false;
            if (z < T(0)) all_nonneg = false;
        }
        CHECK(all_finite && all_nonneg);
        NEAR(s / T(v.size()), e.mean(), 0.02, "sample mean ~ 1/lambda");
        // empirical P(X <= median) ~ 0.5
        std::size_t cnt = 0;
        for (T z : v) if (z <= e.median()) ++cnt;
        NEAR(T(cnt) / T(v.size()), T(0.5), 0.02, "empirical cdf at median ~ .5");
        // same seed => same stream (sample does not mutate the distribution)
        lib::gen_xoshiro256pp<std::uint64_t> r2(20261231ULL);
        CHECK(e.sample(r2) == v[0]);
    }

    // ---- 8. float instantiation path ----
    {
        using F = float;
        using EF = lib::math::exponential_distribution<F>;
        EF e(F(2));
        NEAR(double(e.mean()), 0.5, 1e-7, "float mean");
        NEAR(double(e.var()), 0.25, 1e-7, "float var");
        for (F x : { F(0), F(0.5), F(1), F(3) })
        {
            NEAR(double(e.cdf(x) + e.sf(x)), 1.0, 1e-6, "float cdf+sf");
            NEAR(double(e.pdf(x)), double(std::exp(e.log_pdf(x))), 1e-6, "float pdf");
        }
        NEAR(double(e.cdf(e.quantile(F(0.75)))), 0.75, 1e-5, "float cdf(quantile(.75))");
        EF f = EF::fit(std::vector<F>{ F(0.5), F(1), F(2) });
        CHECK(std::isfinite(f.lambda()) && f.lambda() > F(0));
        lib::gen_xoshiro256pp<std::uint64_t> rg(7);
        CHECK(std::isfinite(f.sample(rg)));
    }

    return tst::done("exponential_distribution.h");
}
