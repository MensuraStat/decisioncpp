// per-file golden test for stat/glm_regression.h  -- SELF-CONTAINED
// No external harness header, no framework, no third-party deps: the harness
// below is local and emits the exact "[PASS] name checks=N fails=0" line
// that run_all.sh / RESULTS.txt expect.
//
// Turns the declared contracts into executable assertions:
//   [0] input / exception contract
//   [1] gaussian == OLS: beta, deviance = RSS, dispersion = dev/(n-p), and
//       FULL log_likelihood / aic / bic bit-aligned with ols_regression
//       (guards the -(n-p)/2 collapse: two datasets whose deviance differs
//       by 30 orders of magnitude MUST NOT report the same AIC)
//   [2] parameter fields, cov and the inference surface
//   [3] link / variance / deviance kernels and predict / residuals / pearson
//   [4] poisson family (relative log-likelihood, log link, null deviance)
//   [5] binomial family, separation guard
//   [6] float path
#include "stat/glm_regression.h"
#include "stat/linear_regression.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <limits>
#include <type_traits>
#include <utility>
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

using T = double;
using G = lib::math::glm_regression<T>;
using O = lib::math::ols_regression<T>;
using K = lib::math::glm_kind;
using M = lib::math::matrix<T>;

static constexpr std::size_t N = 8, P = 2;

static M make_X()
{
    M X(N, P);
    for (std::size_t i = 0; i < N; ++i)
    {
        X(i, 0) = T(1);
        X(i, 1) = T(i) * T(0.5) - T(1.75);
    }
    return X;
}

// y = 2 + 0.9*x + scale*noise ; noise is FIXED so only the scale changes
static std::vector<T> make_y(T scale)
{
    static const T noise[N] = { T(1.3), T(-0.8), T(2.1), T(-1.6),
                               T(0.5), T(2.4), T(-1.1), T(0.7) };
    const M X = make_X();
    std::vector<T> y(N);
    for (std::size_t i = 0; i < N; ++i)
    {
        y[i] = T(2) + T(0.9) * X(i, 1) + scale * noise[i];
    }
    return y;
}

static std::vector<T> eta_of(const M& X, const std::vector<T>& beta)
{
    std::vector<T> e(X.rows());
    for (std::size_t i = 0; i < X.rows(); ++i)
    {
        T s = T(0);
        for (std::size_t j = 0; j < X.cols(); ++j) s += X(i, j) * beta[j];
        e[i] = s;
    }
    return e;
}

static T rss_of(const M& X, const std::vector<T>& y, const std::vector<T>& beta)
{
    const auto e = eta_of(X, beta);
    T s = T(0);
    for (std::size_t i = 0; i < y.size(); ++i)
    {
        const T d = y[i] - e[i];
        s += d * d;
    }
    return s;
}

static bool all_finite(const std::vector<T>& v)
{
    for (T x : v) if (!std::isfinite(x)) return false;
    return !v.empty();
}

int main()
{
    const M X = make_X();

    // ---------------------------------------------------------------- [0]
    {
        const std::vector<T> y = make_y(T(1));
        THROWS(G::fit(M(0, P), std::vector<T>{}, K::gaussian));
        THROWS(G::fit(M(N, 0), y, K::gaussian));
        THROWS(G::fit(X, std::vector<T>(N - 1), K::gaussian));
        THROWS(G::fit(M(1, P), std::vector<T>(1, T(1)), K::gaussian)); // n < p

        const G empty(G::parameter{});
        CHECK(empty.param().beta.empty());
        CHECK(empty.param().dispersion == T(1));
        CHECK(empty.param().kind == K::gaussian);
        CHECK(empty.param().est_dispersion == false);
    }

    // ---------------------------------------------------------------- [1]
    // The regression test for the "log_likelihood == -(n-p)/2" collapse.
    std::vector<T> aics;
    for (T scale : { T(1e-6), T(1), T(1e6) })
    {
        const std::vector<T> y = make_y(scale);
        const auto pr = G::fit(X, y, K::gaussian);
        const G g(pr);
        const O o(O::fit(X, y));
        const T rss = rss_of(X, y, pr.beta);

        BIT_SAME(pr.beta, o.param().beta, "gaussian IRLS beta == OLS beta");
        NEAR(pr.deviance, rss, T(1e-10) * (T(1) + std::fabs(rss)), "deviance == RSS");
        NEAR(pr.dispersion, rss / T(N - P), T(1e-10) * (T(1) + std::fabs(rss / T(N - P))),
            "dispersion = dev/(n-p) (unbiased, feeds cov)");

        // FULL gaussian likelihood, NOT -dev/(2*phi) == -(n-p)/2
        NEAR(g.log_likelihood(), o.log_likelihood(y), T(1e-12) *
            (T(1) + std::fabs(o.log_likelihood(y))), "gaussian ll == OLS ll");
        NEAR(g.aic(), o.aic(y), T(1e-12) * (T(1) + std::fabs(o.aic(y))), "gaussian aic == OLS aic");
        NEAR(g.bic(), o.bic(y), T(1e-12) * (T(1) + std::fabs(o.bic(y))), "gaussian bic == OLS bic");
        CHECK(g.log_likelihood() != -T(N - P) / T(2));  // no constant collapse
        CHECK(pr.null_deviance >= pr.deviance - T(1e-9) * (T(1) + pr.null_deviance));
        aics.push_back(g.aic());
    }
    CHECK(aics[0] < aics[1] && aics[1] < aics[2]); // AIC has real discriminating power

    // ---------------------------------------------------------------- [2]
    {
        const std::vector<T> y = make_y(T(1));
        const auto pr = G::fit(X, y, K::gaussian);
        const G g(pr);
        SAME(pr.df_residual, N - P, "df_residual == n-p");
        CHECK(pr.converged);
        CHECK(!pr.separated);
        CHECK(pr.est_dispersion);
        CHECK(pr.has_intercept);
        CHECK(pr.kind == K::gaussian);
        CHECK(pr.iterations >= 1 && pr.iterations <= 100);
        CHECK(pr.cov.rows() == P && pr.cov.cols() == P);
        NEAR(pr.cov(0, 1), pr.cov(1, 0), T(1e-15), "cov symmetric");
        CHECK(pr.cov(0, 0) > T(0) && pr.cov(1, 1) > T(0));

        const auto se = g.std_errors();
        const auto z = g.wald_z();
        const auto pv = g.p_values();
        const auto ci = g.confint();
        CHECK(se.size() == P && z.size() == P && pv.size() == P && ci.size() == P);
        CHECK(all_finite(se) && all_finite(z) && all_finite(pv));
        for (std::size_t j = 0; j < P; ++j)
        {
            NEAR(z[j], pr.beta[j] / se[j], T(1e-12), "wald_z = beta/se");
            CHECK(pv[j] >= T(0) && pv[j] <= T(1));
            CHECK(ci[j].first <= pr.beta[j] && pr.beta[j] <= ci[j].second);
        }
        NEAR(g.deviance_drop(), (pr.null_deviance - pr.deviance) / pr.dispersion,
            T(1e-12), "deviance_drop");
        NEAR(g.pseudo_r2(), T(1) - pr.deviance / pr.null_deviance, T(1e-15), "pseudo_r2");
    }

    // ---------------------------------------------------------------- [3]
    {
        SAME(G::link_inverse(T(0), K::gaussian), T(0), "identity link inverse");
        NEAR(G::link_inverse(T(0), K::poisson), T(1), T(1e-15), "log link inverse at 0");
        NEAR(G::link_inverse(T(0), K::binomial), T(0.5), T(1e-15), "logit link inverse at 0");
        NEAR(G::link_inverse(T(100), K::poisson), std::exp(T(30)), T(1e-15), "log link clamp");
        SAME(G::variance(T(2), K::gaussian), T(1), "gaussian V(mu)=1");
        NEAR(G::variance(T(2), K::poisson), T(2), T(1e-15), "poisson V(mu)=mu");
        NEAR(G::variance(T(0.25), K::binomial), T(0.1875), T(1e-15), "binomial V(mu)");
        SAME(G::dlink(T(2), K::gaussian), T(1), "gaussian dlink=1");
        NEAR(G::dlink(T(2), K::poisson), T(0.5), T(1e-15), "poisson dlink");
        NEAR(G::dev1(T(3), T(2), K::gaussian), T(1), T(1e-15), "gaussian unit deviance");
        NEAR(G::dev1(T(0), T(1), K::poisson), T(2), T(1e-15), "poisson unit deviance at y=0");

        const std::vector<T> y = make_y(T(1));
        const auto pr = G::fit(X, y, K::gaussian);
        const G g(pr);
        const auto e = g.predict(X);
        const auto mu = g.predict_response(X);
        const auto expect = eta_of(X, pr.beta);
        BIT_SAME(e, expect, "predict returns eta");
        BIT_SAME(mu, e, "identity link: predict_response == eta");
        const auto r = g.residuals(X, y);
        const T rss = rss_of(X, y, pr.beta);
        for (std::size_t i = 0; i < N; ++i)
            NEAR(r[i], y[i] - mu[i], T(1e-15), "residual = y - mu");
        NEAR(g.pearson_chi2(X, y), rss, T(1e-10) * (T(1) + rss), "pearson chi2 with V=1");
        THROWS(g.residuals(M(N, 3), y));
        THROWS(g.pearson_chi2(X, std::vector<T>(N - 1)));
    }

    // ---------------------------------------------------------------- [4]
    {
        const std::vector<T> yp{ T(1), T(0), T(2), T(1), T(3), T(0), T(2), T(1) };
        const auto pr = G::fit(X, yp, K::poisson);
        const G g(pr);
        CHECK(pr.kind == K::poisson);
        CHECK(!pr.est_dispersion);
        SAME(pr.dispersion, T(1), "poisson phi=1");
        // declared: -dev/2 is RELATIVE to the saturated model, valid for
        // ordering within one dataset, NOT comparable across datasets/families
        NEAR(g.log_likelihood(), -pr.deviance / T(2), T(1e-15), "poisson relative ll");
        NEAR(g.aic(), T(2) * T(P) + pr.deviance, T(1e-15), "poisson aic = 2p + dev");
        NEAR(g.bic(), T(P) * std::log(T(N)) + pr.deviance, T(1e-12), "poisson bic");
        CHECK(pr.null_deviance >= pr.deviance - T(1e-9) * (T(1) + pr.null_deviance));
        NEAR(g.pseudo_r2(), T(1) - pr.deviance / pr.null_deviance, T(1e-15), "poisson pseudo_r2");
        const auto e = g.predict(X);
        const auto mu = g.predict_response(X);
        for (std::size_t i = 0; i < N; ++i)
        {
            CHECK(mu[i] > T(0));
            NEAR(mu[i], std::exp(std::min(e[i], T(30))), T(1e-14) *
                (T(1) + mu[i]), "log link inverse");
        }
        NEAR(g.deviance_drop(), pr.null_deviance - pr.deviance, T(1e-12),
            "poisson deviance_drop (phi=1)");
    }

    // ---------------------------------------------------------------- [5]
    {
        const std::vector<T> yb{ T(0), T(0), T(1), T(0), T(1), T(1), T(1), T(0) };
        const auto pr = G::fit(X, yb, K::binomial);
        const G g(pr);
        CHECK(pr.kind == K::binomial);
        CHECK(!pr.est_dispersion);
        NEAR(g.log_likelihood(), -pr.deviance / T(2), T(1e-15), "binomial relative ll");
        const auto mu = g.predict_response(X);
        for (std::size_t i = 0; i < N; ++i)
            CHECK(mu[i] > T(0) && mu[i] < T(1));

        // perfect separation: x monotone in y -> IRLS drives |beta| past 30
        const std::vector<T> ys{ T(0), T(0), T(0), T(0), T(1), T(1), T(1), T(1) };
        const auto ps = G::fit(X, ys, K::binomial);
        const G gs(ps);
        CHECK(ps.separated || ps.converged);
        if (ps.separated)
        {
            CHECK(!ps.converged);
            const auto se = gs.std_errors();
            CHECK(std::all_of(se.begin(), se.end(), [](T v) { return std::isnan(v); }));
            for (std::size_t a = 0; a < P; ++a)
                for (std::size_t b = 0; b < P; ++b)
                    SAME(ps.cov(a, b), T(0), "separated cov zeroed");
        }
    }

    // ---------------------------------------------------------------- [6]
    {
        using F = float;
        using GF = lib::math::glm_regression<F>;
        lib::math::matrix<F> Xf(N, P);
        std::vector<F> yf(N);
        for (std::size_t i = 0; i < N; ++i)
        {
            Xf(i, 0) = F(1);
            Xf(i, 1) = F(i) * F(0.5) - F(1.75);
            yf[i] = F(2) + F(0.9) * Xf(i, 1) + F(0.5) * F(i % 3);
        }
        const auto pr = GF::fit(Xf, yf, K::gaussian);
        const GF g(pr);
        CHECK(pr.converged);
        CHECK(std::isfinite(double(g.log_likelihood())));
        CHECK(std::isfinite(double(g.aic())) && std::isfinite(double(g.bic())));
        CHECK(g.std_errors().size() == P);
    }

    return tst::done("glm_regression.h (golden)");
}
