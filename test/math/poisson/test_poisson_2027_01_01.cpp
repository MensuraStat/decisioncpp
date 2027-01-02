// per-file golden test for stat/poisson.h  -- SELF-CONTAINED
// No external harness header, no framework, no third-party deps: the harness
// below is local and emits the exact "[PASS] name checks=N fails=0" line
// that run_all.sh / RESULTS.txt expect.
//
// Turns the @note contract into executable assertions:
//   log_pdf = k ln(lambda) - lambda - lgamma(k+1), the TWO log_cdf/log_sf
//   branches, cdf = -expm1(log_sf) with clamp, the u=0 mapping in the rng
//   overload (templated sample(Uniform01) leaves it to the caller), Knuth
//   (<10) vs Ahrens-Dieter (>=10) reconstructed bit-for-bit, statistics layer
//   identity (score is d(ll)/d(lambda), score_log_lambda = lambda*score),
//   factories and the float instantiation path.
#include "stat/poisson.h"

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

int main()
{
    using T = double;
    using P = lib::math::poisson_distribution<T>;
    const T inf = std::numeric_limits<T>::infinity();
    const T nan = std::numeric_limits<T>::quiet_NaN();

    // ---- 0. compile-time / construction ----
    static_assert(std::is_same_v<decltype(std::declval<const P&>().log_pdf(size_t{})), T>);
    static_assert(std::is_same_v<decltype(std::declval<const P&>().score(
        std::declval<const std::vector<size_t>&>())), T>);
    {
        THROWS((P(T(0))));
        THROWS((P(T(-1))));
        THROWS((P(inf)));
        THROWS((P(nan)));
        P p(T(7));
        SAME(p.log_pdf(0), -T(7), "log_pdf(0) = -lambda");
    }

    // ---- 1. six-function identities on BOTH log_cdf/log_sf branches ----
    {
        for (T lam : { T(0.5), T(7), T(20), T(100) })
        {
            P p(lam);
            SAME(p.log_pdf(0), -lam, "log_pdf(0) = -lambda");
            T cdf_prev = T(0);
            for (size_t k : { size_t(0), size_t(3), size_t(9), size_t(25), size_t(60) })
            {
                // log_pdf closed form
                const T want_lp = T(k) * std::log(lam) - lam - std::lgamma(T(k + 1));
                SAME(p.log_pdf(k), want_lp, "log_pdf = k ln lambda - lambda - lgamma(k+1)");
                SAME(p.pmf(k), std::exp(p.log_pdf(k)), "pmf = exp(log_pdf)");
                // cdf = 1 - exp(log_sf), computed as -expm1(log_sf) and clamped
                SAME(p.cdf(k), -std::expm1(p.log_sf(k)), "cdf = -expm1(log_sf)");
                CHECK(p.cdf(k) >= T(0) && p.cdf(k) <= T(1));
                CHECK(p.cdf(k) + std::exp(p.log_sf(k)) == T(1) ||
                      std::fabs(p.cdf(k) + std::exp(p.log_sf(k)) - T(1)) < T(1e-14));
                CHECK(std::exp(p.log_cdf(k)) + std::exp(p.log_sf(k)) == T(1) ||
                      std::fabs(std::exp(p.log_cdf(k)) + std::exp(p.log_sf(k)) - T(1)) < T(1e-14));
                CHECK(p.log_cdf(k) <= T(0) && p.log_sf(k) <= T(0));
                CHECK(p.cdf(k) >= cdf_prev - T(1e-14));
                cdf_prev = p.cdf(k);
                CHECK(p.pmf(k) >= T(0) && p.pmf(k) <= T(1));
                // recurrence P(k+1)/P(k) = lambda/(k+1)
                NEAR(p.pmf(k + 1) / p.pmf(k), lam / T(k + 1), 1e-10, "Poisson ratio recurrence");
            }
            SAME(p.log_sf(std::numeric_limits<size_t>::max()), -inf, "log_sf(SIZE_MAX) = -Inf");
            // cdf clamp: far right tail saturates at 1 for large lambda
            CHECK(p.cdf(400) <= T(1) && p.cdf(400) >= T(0));
        }
        // k < lambda branch uses log_cdf's summation and log_sf = log1p(-exp(log_cdf))
        {
            P p(T(20));
            const T lcdf = p.log_cdf(3);
            SAME(p.log_sf(3), std::log1p(-std::exp(lcdf)), "k<lambda: log_sf from log_cdf");
            SAME(p.log_cdf(3), std::log(std::exp(lcdf)), "log_cdf roundtrip");
        }
    }

    // ---- 2. statistics layer: score is d(ll)/d(lambda) ----
    {
        for (T lam : { T(0.5), T(7), T(20) })
        {
            P p(lam);
            const std::vector<size_t> k{ 0, 1, 2, 3, 4, 7, 9 };
            T ll = T(0), sk = T(0);
            for (size_t v : k) { ll += p.log_pdf(v); sk += T(v); }
            SAME(p.log_likelihood(k), ll, "log_likelihood = sum log_pdf");
            const T sc = sk / lam - T(k.size());
            SAME(p.score(k), sc, "score = sum(k)/lambda - n  (d(ll)/dlambda)");
            SAME(p.score_log_lambda(k), lam * sc, "score_log_lambda = lambda*score");
            // finite-difference confirmation that score is d(ll)/d(lambda)
            const T h = T(1e-6);
            P pp(lam + h), pm(lam - h);
            const T fd = (pp.log_likelihood(k) - pm.log_likelihood(k)) / (T(2) * h);
            NEAR(p.score(k), fd, 1e-6, "score matches d(ll)/d(lambda)");
            SAME(p.aic(k, 2), T(4) - T(2) * ll, "aic = 2*params - 2ll");
            SAME(p.bic(k, k.size(), 2), std::log(T(k.size())) * T(2) - T(2) * ll,
                "bic = ln(n)*params - 2ll");
            SAME(p.aic(k), T(2) - T(2) * ll, "aic default params=1");
            THROWS(p.bic(k, 0));
            THROWS(p.bic(k, 3));
            SAME(p.log_likelihood(std::vector<size_t>{}), T(0), "empty ll = 0");
        }
    }

    // ---- 3. factories ----
    {
        const auto pr = P::from_rate(T(2), T(3.5));
        SAME(pr.log_pdf(0), -T(7), "from_rate -> lambda = rate*time_window");
        lib::math::welford<T> w;
        w.incoming(std::vector<T>{ T(1), T(2), T(3), T(4) });
        SAME(P::from_welford(w).log_pdf(0), -T(2.5), "from_welford -> lambda = mean");
        THROWS(P::from_rate(T(0), T(1)));
        THROWS(P::from_rate(T(-1), T(1)));
        THROWS(P::from_rate(T(1), T(0)));
        THROWS(P::from_rate(T(1), T(-1)));
    }

    // ---- 4. sampling: algorithm chosen at CONSTRUCTION, u=0 contract ----
    {
        // Knuth (lambda < 10): p *= U, stop when p <= exp(-lambda)
        {
            P p(T(4.5));
            lib::gen_xoshiro256pp<std::uint64_t> g(31), h(31);
            const size_t got = p.sample(g);
            const T L = std::exp(-T(4.5));
            T prod = T(1);
            size_t k = 0;
            do
            {
                const T u = T(h.uniform01());
                prod *= u > T(0) ? u : std::numeric_limits<T>::min();
                ++k;
            } while (prod > L);
            SAME(got, k - 1, "Knuth sample = manual product method (bit-for-bit)");
            CHECK(g.state() == h.state());
        }
        // Ahrens-Dieter (lambda >= 10): s -= log(U), stop when s > lambda
        {
            P p(T(20));
            lib::gen_xoshiro256pp<std::uint64_t> g(31), h(31);
            const size_t got = p.sample(g);
            T s = T(0);
            size_t k = 0;
            do
            {
                const T u = T(h.uniform01());
                s -= std::log(u > T(0) ? u : std::numeric_limits<T>::min());
                ++k;
            } while (s <= T(20));
            SAME(got, k - 1, "Ahrens-Dieter sample = manual exponential jump");
            CHECK(g.state() == h.state());
        }
        // templated sample(Uniform01) does NOT map u=0; caller owns it.
        // Knuth with u=0 collapses p to 0 immediately -> k=0 after one call.
        {
            P p(T(4.5));
            int calls = 0;
            auto u0 = [&]() -> T { ++calls; return T(0); };
            SAME(p.sample(u0), size_t(0), "templated sample with u=0 (caller's responsibility)");
            SAME(calls, 1, "templated sample does not substitute min() for u=0");
        }
        // rng overload: same seed -> same stream; E = Var = lambda
        for (T lam : { T(0.5), T(7), T(20) })
        {
            P p(lam);
            lib::gen_xoshiro256pp<std::uint64_t> a(42), b(42);
            std::vector<T> x, y;
            for (int i = 0; i < 4000; ++i)
            {
                x.push_back(T(p.sample(a)));
                y.push_back(T(p.sample(b)));
            }
            BIT_SAME(x, y, "sample same seed bit-for-bit");
            T m = T(0);
            for (T v : x) m += v;
            m /= T(x.size());
            T v2 = T(0);
            for (T v : x) { const T d = v - m; v2 += d * d; }
            v2 /= T(x.size());
            NEAR(m, lam, T(0.3), "sample mean ~ lambda");
            NEAR(v2, lam, T(0.8), "sample var ~ lambda (E = Var = lambda)");
            bool nonneg = true;
            for (T v : x) if (v < T(0) || !std::isfinite(v)) nonneg = false;
            CHECK(nonneg);
        }
    }

    // ---- 5. float instantiation path ----
    {
        using F = float;
        using PF = lib::math::poisson_distribution<F>;
        PF p(F(7));
        NEAR(double(p.log_pdf(0)), -7.0, 1e-6, "float log_pdf(0)");
        NEAR(double(p.cdf(3)), 0.0817654162447, 1e-6, "float cdf(3)");
        SAME(p.pmf(3), std::exp(p.log_pdf(3)), "float pmf = exp(log_pdf)");
        const std::vector<size_t> k{ 0, 1, 2, 3, 4 };
        CHECK(std::isfinite(double(p.log_likelihood(k))) && std::isfinite(double(p.score(k))));
        CHECK(std::isfinite(double(p.aic(k))) && std::isfinite(double(p.bic(k, k.size()))));
        lib::gen_xoshiro256pp<std::uint64_t> g(7), h(7);
        SAME(p.sample(g), p.sample(h), "float sample same seed");
        CHECK(std::isfinite(double(PF::from_rate(F(2), F(3.5)).log_pdf(0))));
    }

    return tst::done("poisson.h (golden)");
}
