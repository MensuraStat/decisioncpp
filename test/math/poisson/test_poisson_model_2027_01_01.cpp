// per-file golden test for stat/poisson_model.h  -- SELF-CONTAINED
// No external harness header, no framework, no third-party deps: the harness
// below is local and emits the exact "[PASS] name checks=N fails=0" line
// that run_all.sh / RESULTS.txt expect.
//
// Turns the model's contract into executable assertions:
//   un-fitted state rejects every statistic, fit(x) / fit(welford) via the
//   welford mean, forwarding to poisson_distribution (ll/aic/bic with n_),
//   var_of_lambda = lambda/n, Wald bounds (lower <= 0 throws domain_error,
//   never fabricated), custom z, and the float instantiation path.
#include "stat/poisson_model.h"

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
    using M = lib::math::poisson_model<T>;

    // ---- 0. un-fitted state ----
    {
        M m;
        SAME(m.fitted_n(), size_t(0), "fitted_n() = 0 before fit");
        THROWS(m.lambda());
        THROWS(m.distribution());
        THROWS(m.var_of_lambda());
        THROWS(m.std_error_lambda());
        THROWS(m.wald_lo());
        THROWS(m.wald_hi());
        THROWS(m.log_likelihood(std::vector<size_t>{1}));
        THROWS(m.aic(std::vector<size_t>{1}));
        THROWS(m.bic(std::vector<size_t>{1}));
        THROWS(m.fit(std::vector<T>{}));
    }

    // ---- 1. fit(x) = mean(welford), fitted_n = x.size() ----
    const std::vector<T> x{ T(1), T(3), T(2), T(4), T(0), T(2) };
    const std::vector<size_t> k{ 1, 3, 2, 4, 0, 2 };
    M m;
    {
        lib::math::welford<T> w;
        w.incoming(x);
        m.fit(x);
        SAME(m.fitted_n(), x.size(), "fitted_n = x.size()");
        SAME(m.lambda(), w.mean_result(), "lambda = welford mean (bit-for-bit)");
        SAME(m.lambda(), T(2), "lambda = 2");
    }

    // ---- 2. forwarding layer ----
    {
        const auto d = m.distribution();
        SAME(m.log_likelihood(k), d.log_likelihood(k), "log_likelihood forwarded bit-for-bit");
        SAME(m.aic(k), d.aic(k, 1), "aic(k) = distribution.aic(k, 1)");
        SAME(m.bic(k), d.bic(k, m.fitted_n(), 1), "bic(k) = distribution.bic(k, n_, 1)");
        // bic uses the FITTED n_, not k.size(): a wrong-length k is rejected
        THROWS(m.bic(std::vector<size_t>{1}));
        // income identity: ll = sum log_pdf on the SAME k
        T ll = T(0);
        for (size_t v : k) ll += d.log_pdf(v);
        SAME(m.log_likelihood(k), ll, "ll = sum log_pdf(k)");
        SAME(m.aic(k), T(2) - T(2) * ll, "aic = 2 - 2ll (one fitted parameter)");
        SAME(m.bic(k), std::log(T(m.fitted_n())) - T(2) * ll, "bic = ln(n) - 2ll");
        CHECK(std::isfinite(m.log_likelihood(std::vector<size_t>{})));
        // distribution() returns a fresh object each call, same lambda
        SAME(m.distribution().log_pdf(0), d.log_pdf(0), "distribution() is stable");
    }

    // ---- 3. uncertainty: var = lambda/n, se, Wald ----
    {
        const T var = m.lambda() / T(m.fitted_n());
        SAME(m.var_of_lambda(), var, "var_of_lambda = lambda/n");
        SAME(m.std_error_lambda(), std::sqrt(var), "std_error = sqrt(var)");
        SAME(m.wald_hi(), m.lambda() + T(1.96) * m.std_error_lambda(), "wald_hi");
        SAME(m.wald_lo(), m.lambda() - T(1.96) * m.std_error_lambda(), "wald_lo");
        CHECK(m.wald_lo() < m.lambda() && m.lambda() < m.wald_hi());
        // custom z
        const T z = T(2.5);
        SAME(m.wald_lo(z), m.lambda() - z * m.std_error_lambda(), "wald_lo(z)");
        SAME(m.wald_hi(z), m.lambda() + z * m.std_error_lambda(), "wald_hi(z)");
        CHECK(m.wald_lo(z) < m.wald_lo());
        CHECK(m.wald_hi(z) > m.wald_hi());
        // z = 0 -> both bounds equal lambda
        SAME(m.wald_lo(T(0)), m.lambda(), "wald_lo(0) = lambda");
        SAME(m.wald_hi(T(0)), m.lambda(), "wald_hi(0) = lambda");
    }

    // ---- 4. degenerate fit: wald_lo throws instead of fabricating a bound ----
    {
        M m3;
        m3.fit(std::vector<T>{ T(0), T(0), T(1), T(0) });
        SAME(m3.lambda(), T(0.25), "fit on near-zero sample");
        CHECK(m3.std_error_lambda() > T(0));
        CHECK(T(1.96) * m3.std_error_lambda() > m3.lambda());
        THROWS(m3.wald_lo());
        CHECK(m3.wald_hi() > m3.lambda());
        // all-zero sample: mean is 0 -> validate() rejects the fitted lambda
        M m4;
        THROWS(m4.fit(std::vector<T>{ T(0), T(0), T(0) }));
    }

    // ---- 5. fit(welford): count_result branch ----
    {
        lib::math::welford<T> w;
        w.incoming(x);
        CHECK(w.count_result() == x.size());
        M m2;
        m2.fit(w);
        SAME(m2.lambda(), m.lambda(), "fit(welford) lambda");
        SAME(m2.fitted_n(), m.fitted_n(), "fit(welford) n from count_result()");
        SAME(m2.var_of_lambda(), m.var_of_lambda(), "fit(welford) var");
        SAME(m2.log_likelihood(k), m.log_likelihood(k), "fit(welford) ll");
        // empty welford is unusable
        lib::math::welford<T> empty;
        M m5;
        THROWS(m5.fit(empty));
    }

    // ---- 6. float instantiation path ----
    {
        using F = float;
        using MF = lib::math::poisson_model<F>;
        MF m;
        THROWS(m.lambda());
        std::vector<F> xf{ F(1), F(3), F(2), F(4), F(0), F(2) };
        m.fit(xf);
        NEAR(double(m.lambda()), 2.0, 1e-6, "float lambda");
        CHECK(m.fitted_n() == 6);
        const std::vector<size_t> kf{ 1, 3, 2, 4, 0, 2 };
        CHECK(std::isfinite(double(m.log_likelihood(kf))));
        CHECK(std::isfinite(double(m.aic(kf))) && std::isfinite(double(m.bic(kf))));
        NEAR(double(m.var_of_lambda()), 2.0 / 6.0, 1e-6, "float var_of_lambda");
        NEAR(double(m.wald_hi()), 2.0 + 1.96 * double(m.std_error_lambda()), 1e-5, "float wald_hi");
        lib::math::welford<F> wf;
        wf.incoming(xf);
        MF m2; m2.fit(wf);
        SAME(m2.lambda(), m.lambda(), "float fit(welford)");
    }

    return tst::done("poisson_model.h (golden)");
}
