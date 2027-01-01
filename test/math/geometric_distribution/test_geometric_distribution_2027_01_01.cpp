// per-file test for stat/geometric_distribution.h  -- SELF-CONTAINED
// No external harness header, no framework, no third-party deps: the harness
// below is local and emits the exact "[PASS] name checks=N fails=0" line
// that run_all.sh / RESULTS.txt expect.
//
// The two "Reference distribution" headers had NO per-file test before this.
// Turns the declared contracts into executable assertions and guards the
// previously-missing return type on log_likelihood (MSVC C4430 / C4183).
#include "stat/geometric_distribution.h"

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
    using G = lib::math::geometric_distribution<T>;
    const T inf = std::numeric_limits<T>::infinity();
    const T nan = std::numeric_limits<T>::quiet_NaN();

    // ---- 0. compile-time shape: the C4430 regression guard ----
    // log_likelihood used to miss its return type (MSVC assumed int).
    static_assert(std::is_same_v<decltype(std::declval<const G&>().log_likelihood(
        std::declval<const std::vector<std::size_t>&>())), T>);
    static_assert(std::is_same_v<decltype(std::declval<const G&>().score(
        std::declval<const std::vector<std::size_t>&>())), T>);
    static_assert(std::is_same_v<decltype(std::declval<const G&>().aic(
        std::declval<const std::vector<std::size_t>&>())), T>);

    // ---- 1. construction & hyper-parameter bounds ----
    THROWS(G(T(0)));
    THROWS(G(T(1)));
    THROWS(G(T(-0.1)));
    THROWS(G(T(1.5)));
    THROWS(G(inf));
    THROWS(G(nan));
    {
        G g(T(0.25));
        NEAR(g.p(), T(0.25), 0, "p");
        NEAR(g.mean(), T(3), 1e-15, "mean = (1-p)/p");
        NEAR(g.var(), T(12), 1e-15, "var = (1-p)/p^2");
    }

    // ---- 2. density family: log_pdf / pdf / log_cdf / cdf / log_sf ----
    {
        for (T p : { T(0.1), T(0.25), T(0.5), T(0.9) })
        {
            G g(p);
            const T lq = std::log1p(-p);
            T cdf_prev = T(0);
            T mass = T(0);
            for (std::size_t k = 0; k <= 40; ++k)
            {
                NEAR(g.log_pdf(k), std::log(p) + T(k) * lq, 1e-13, "log_pdf = log p + k log(1-p)");
                CHECK(g.pdf(k) == std::exp(g.log_pdf(k)));
                NEAR(g.log_sf(k), (T(k) + T(1)) * lq, 1e-13, "log_sf = (k+1) log(1-p)");
                // cdf + exp(log_sf) = 1, no 1-Q cancellation in the log layer
                NEAR(g.cdf(k) + std::exp(g.log_sf(k)), T(1), 1e-13, "cdf + sf = 1");
                CHECK(g.log_cdf(k) == std::log(-std::expm1(g.log_sf(k))));
                CHECK(g.cdf(k) == std::exp(g.log_cdf(k)));
                CHECK(g.pdf(k) >= T(0) && g.cdf(k) >= T(0) && g.cdf(k) <= T(1));
                CHECK(g.log_cdf(k) <= T(0) && g.log_sf(k) <= T(0));
                CHECK(g.cdf(k) >= cdf_prev - 1e-14);
                cdf_prev = g.cdf(k);
                mass += g.pdf(k);
            }
            // Exact normalisation: bulk mass + right tail (sf at N=40) = 1.
            // For p=0.1 the tail is 0.9^41 ~ 0.013, so plain "mass ~ 1" would
            // be wrong; the identity holds for EVERY p.
            NEAR(mass + std::exp(g.log_sf(40)), T(1), 1e-9, "sum pdf(k) + sf(N) = 1");
            CHECK(mass <= T(1) + 1e-12);
        }
    }

    // ---- 3. quantile = inverse CDF (smallest k with cdf(k) >= u) ----
    {
        for (T p : { T(0.1), T(0.25), T(0.5), T(0.9) })
        {
            G g(p);
            CHECK(g.quantile(T(0)) == 0);
            std::size_t prev = 0;
            for (T u : { T(0.01), T(0.1), T(0.25), T(0.5), T(0.75), T(0.9), T(0.99) })
            {
                const std::size_t k = g.quantile(u);
                CHECK(g.cdf(k) >= u - 1e-12);
                if (k > 0) CHECK(g.cdf(k - 1) < u);
                CHECK(k >= prev);
                prev = k;
            }
            THROWS(g.quantile(T(-0.01)));
            THROWS(g.quantile(T(1)));
            THROWS(g.quantile(nan));
        }
    }

    // ---- 4. statistics layer: ll / score / aic / bic identities ----
    {
        const T p = T(0.3);
        G g(p);
        const std::vector<std::size_t> k{ 0, 1, 2, 0, 5, 3, 1, 9, 2, 0 };
        T ll = T(0), sk = T(0);
        for (std::size_t v : k) { ll += g.log_pdf(v); sk += T(v); }
        NEAR(g.log_likelihood(k), ll, 1e-13, "log_likelihood = sum log_pdf");
        NEAR(g.score(k), T(k.size()) / p - sk / (T(1) - p), 1e-13,
            "score = n/p - sum(k)/(1-p)");
        NEAR(g.aic(k), T(2) - T(2) * ll, 1e-13, "aic = 2 - 2ll");
        NEAR(g.bic(k), std::log(T(k.size())) - T(2) * ll, 1e-13, "bic = ln(n) - 2ll");
        NEAR(g.log_likelihood(std::vector<std::size_t>{}), T(0), 0, "empty ll = 0");
        THROWS(g.bic(std::vector<std::size_t>{}));
        // score is d(ll)/dp, finite-difference check
        const T h = T(1e-6);
        G gp(p + h), gm(p - h);
        const T fd = (gp.log_likelihood(k) - gm.log_likelihood(k)) / (T(2) * h);
        NEAR(g.score(k), fd, 1e-5, "score matches d(ll)/dp");
    }

    // ---- 5. fit = 1 / (1 + mean) ----
    {
        const std::vector<std::size_t> k{ 0, 1, 2, 0, 5, 3, 1, 9, 2, 0 };
        const T m = [&] { T s = 0; for (std::size_t v : k) s += T(v); return s / T(k.size()); }();
        G f = G::fit(k);
        NEAR(f.p(), T(1) / (T(1) + m), 1e-15, "fit -> p = 1/(1+mean)");
        NEAR(f.mean(), m, 1e-15, "fitted mean = sample mean");
        THROWS(G::fit(std::vector<std::size_t>{}));
    }

    // ---- 6. sample = quantile(uniform01()) ----
    {
        G g(T(0.25));
        // Two engines with the SAME seed: sample() must consume exactly one
        // uniform01() and feed it to quantile(), so the two streams agree.
        lib::gen_xoshiro256pp<std::uint64_t> a(20261231ULL), b(20261231ULL);
        std::vector<std::size_t> v;
        v.reserve(20000);
        bool all_match = true;
        for (int i = 0; i < 20000; ++i)
        {
            const std::size_t s = g.sample(a);
            const T u = static_cast<T>(b.uniform01());
            if (s != g.quantile(u)) all_match = false;
            v.push_back(s);
        }
        CHECK(all_match);   // ONE check for the whole 20000-draw stream
        T s = T(0);
        for (std::size_t z : v) s += T(z);
        NEAR(s / T(v.size()), g.mean(), 0.15, "sample mean ~ (1-p)/p");
        std::size_t zeros = 0;
        for (std::size_t z : v) if (z == 0) ++zeros;
        NEAR(T(zeros) / T(v.size()), g.pdf(0), 0.02, "empirical P(X=0) ~ p");
    }

    // ---- 7. float instantiation path ----
    {
        using F = float;
        using GF = lib::math::geometric_distribution<F>;
        GF g(F(0.25));
        NEAR(double(g.mean()), 3.0, 1e-6, "float mean");
        NEAR(double(g.var()), 12.0, 1e-5, "float var");
        for (std::size_t k = 0; k <= 5; ++k)
        {
            NEAR(double(g.cdf(k) + std::exp(g.log_sf(k))), 1.0, 1e-6, "float cdf+sf");
            NEAR(double(g.pdf(k)), double(std::exp(g.log_pdf(k))), 1e-6, "float pdf");
        }
        CHECK(std::isfinite(double(g.log_likelihood(std::vector<std::size_t>{0, 1, 2}))));
        GF f = GF::fit(std::vector<std::size_t>{0, 1, 2, 0, 4});
        CHECK(f.p() > F(0) && f.p() < F(1));
        lib::gen_xoshiro256pp<std::uint64_t> rg(7);
        CHECK(f.sample(rg) < std::size_t(1000));
    }

    return tst::done("geometric_distribution.h");
}
