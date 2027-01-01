// per-file golden test for stat/linear_regression.h  -- SELF-CONTAINED
// No external harness header, no framework, no third-party deps: the harness
// below is local and emits the exact "[PASS] name checks=N fails=0" line
// that run_all.sh / RESULTS.txt expect.
//
// Turns the "Conventions (declared, not implied)" block of linear_regression.h
// into executable assertions: MGS QR, RSS_w/sw, the 0.5*sum(log w) Jacobian,
// score with each weight applied ONCE, p+1 parameter counting, log_det as a
// DIAGNOSTIC ONLY, degenerate-fit rejection, Box-Muller sample, ridge's free
// intercept, and the float instantiation path.
#include "stat/linear_regression.h"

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
#define CHECK(c)           tst::ok(static_cast<bool>(c), #c)
#define SAME(a, b, tag)    tst::ok((a) == (b), tag)
#define NEAR(a, b, t, tag) tst::near((a), (b), (t), (tag))
#define BIT_SAME(a, b, tag) tst::ok(tst::bitsame((a), (b)), tag)
#define THROWS(expr)       tst::throws(#expr, [&]{ (void)(expr); })
// =================================================

static constexpr double PI = 3.14159265358979323846;

int main()
{
    using T = double;
    using M = lib::math::matrix<T>;
    using R = lib::math::ols_regression<T>;
    const T nan = std::numeric_limits<T>::quiet_NaN();
    const T inf = std::numeric_limits<T>::infinity();
    const size_t n = 30, p = 2;
    M X(n, p);
    std::vector<T> y(n);
    for (size_t i = 0; i < n; ++i)
    {
        X(i, 0) = T(1); X(i, 1) = T(i) / T(10);
        y[i] = T(2) + T(0.75) * X(i, 1) + T(i % 3) * T(0.02);
    }
    const auto par = R::fit(X, y);
    R r(par);

    // ---- 0. compile-time / fitted state ----
    static_assert(std::is_same_v<typename R::parameter::value_type, T>);
    CHECK(r.fitted() && r.fitted_p() == p);
    SAME(r.n_eff(), par.sw, "n_eff() = sw");
    SAME(r.param().sw, par.sw, "param() exposes sw");
    CHECK(r.param().has_intercept);
    {
        R inplace; inplace.fit_inplace(X, y);
        BIT_SAME(inplace.param().beta, par.beta, "fit_inplace == fit");
        SAME(inplace.param().sigma2, par.sigma2, "fit_inplace sigma2");
        R unfit;
        THROWS(unfit.predict(X));
        THROWS(unfit.param());
        THROWS(unfit.n_eff());
    }

    // ---- 1. QR / RSS_w / sw induction ----
    {
        auto q = R::qr_ls(X, y);
        BIT_SAME(q.beta, par.beta, "qr_ls beta == fit beta");
        CHECK(q.rdiag.size() == p);
        T rss = T(0);
        for (size_t i = 0; i < n; ++i)
        {
            T mu = T(0);
            for (size_t j = 0; j < p; ++j) mu += X(i, j) * par.beta[j];
            const T e = y[i] - mu;
            rss += e * e;
        }
        NEAR(par.sigma2, rss / T(n), 1e-14, "sigma2 = RSS_w / sw (OLS)");
        SAME(par.sw, T(n), "sw = n when w empty");
        // predict == X beta, bit-for-bit
        auto pr = r.predict(X);
        std::vector<T> manual(n, T(0));
        for (size_t i = 0; i < n; ++i)
            for (size_t j = 0; j < p; ++j) manual[i] += X(i, j) * par.beta[j];
        BIT_SAME(pr, manual, "predict == raw X beta");
        // input validation
        THROWS(R::fit(M(0, 2), {}, {}, T(0)));
        THROWS(R::fit(M(n, 0), y, {}, T(0)));
        THROWS(R::fit(X, std::vector<T>(3), {}, T(0)));
        THROWS(R::fit(X, y, std::vector<T>(3, T(1)), T(0)));
        THROWS(R::fit(X, y, {}, T(-1)));
        THROWS(R::fit(X, y, std::vector<T>(n, T(0)), T(0)));
        THROWS(R::fit(X, y, std::vector<T>(n, inf), T(0)));
        THROWS(R::fit(X, y, std::vector<T>(n, nan), T(0)));
        THROWS(R::qr_ls(M(3, 5), std::vector<T>(3)));
        M bad(n, 2);
        for (size_t i = 0; i < n; ++i) { bad(i, 0) = T(1); bad(i, 1) = T(2); }
        THROWS(R::fit(bad, y));
    }

    // ---- 2. score = X' diag(w)(y-XB)/sigma2, weight applied ONCE ----
    {
        auto g = r.score(X, y);
        std::vector<T> expect(p, T(0));
        for (size_t i = 0; i < n; ++i)
        {
            T mu = T(0);
            for (size_t j = 0; j < p; ++j) mu += X(i, j) * par.beta[j];
            const T e = y[i] - mu;
            for (size_t j = 0; j < p; ++j) expect[j] += X(i, j) * e;
        }
        for (size_t j = 0; j < p; ++j) expect[j] /= par.sigma2;
        BIT_SAME(g, expect, "score = X'(y-XB)/sigma2 (bit-for-bit)");
        CHECK(std::fabs(g[0]) < T(1e-8) && std::fabs(g[1]) < T(1e-8));  // normal equations
        std::vector<T> w(n, T(2));
        auto gw = r.score(X, y, w);
        std::vector<T> ew(p, T(0));
        for (size_t i = 0; i < n; ++i)
        {
            T mu = T(0);
            for (size_t j = 0; j < p; ++j) mu += X(i, j) * par.beta[j];
            const T e = (y[i] - mu) * w[i];   // ONCE
            for (size_t j = 0; j < p; ++j) ew[j] += X(i, j) * e;
        }
        for (size_t j = 0; j < p; ++j) ew[j] /= par.sigma2;
        BIT_SAME(gw, ew, "score WLS: weight applied ONCE");
        // ridge: subtract 2*lambda*beta, free intercept
        auto gr = r.score(X, y, {}, T(0.5));
        NEAR(g[1] - gr[1], T(2) * T(0.5) * par.beta[1], 1e-14, "ridge penalty on beta[1]");
        SAME(gr[0], g[0], "ridge does NOT penalise intercept");
        THROWS(r.score(M(3, 2), std::vector<T>(4), {}, T(0)));
    }

    // ---- 3. degenerate fit: sane_variance -> 0, require_variance rejects ----
    {
        M Xe(n, 2); std::vector<T> ye(n);
        for (size_t i = 0; i < n; ++i) { Xe(i, 0) = T(1); Xe(i, 1) = T(i); ye[i] = T(3) + T(2) * Xe(i, 1); }
        auto pe = R::fit(Xe, ye);
        SAME(pe.sigma2, T(0), "exact fit -> sigma2 = 0 (sane_variance)");
        R er(pe);
        CHECK(er.fitted());                     // fitted() only needs sigma2 >= 0
        THROWS(er.log_likelihood(ye));
        THROWS(er.score(Xe, ye));
        THROWS(er.aic(ye));
        THROWS(er.bic(ye));
        CHECK(er.predict(Xe).size() == n);      // predict stays legal
    }

    // ---- 4. concentrated log-likelihood: Jacobian, sw recomputed from w ----
    {
        const T ell = r.log_likelihood(y);
        const T base = T(-0.5) * T(n) * (std::log(T(2) * PI) + std::log(par.sigma2) + T(1));
        SAME(ell, base, "OLS ell = -0.5*n*(log(2pi)+log(sigma2)+1)");
        std::vector<T> w(n, T(2));
        const T corr = T(n) * std::log(T(2));
        const T ellw = T(-0.5) * (T(2) * n * (std::log(T(2) * PI) + std::log(par.sigma2) + T(1)) - corr);
        SAME(r.log_likelihood(y, w), ellw, "WLS ell = 0.5*sum(log w) - 0.5*sw*(...)");
        NEAR(r.log_likelihood(y, w) - ell, T(0.5) * corr - T(0.5) * T(n) * (std::log(T(2) * PI) + std::log(par.sigma2) + T(1)), 1e-12, "Jacobian + sw convention");
        // sw is recomputed from the w passed in, NOT checked against param_.sw
        std::vector<T> w2(n, T(0.5));
        T c2 = T(0), s2 = T(0);
        for (T v : w2) { c2 += std::log(v); s2 += v; }
        const T manual = T(-0.5) * (s2 * (std::log(T(2) * PI) + std::log(par.sigma2) + T(1)) - c2);
        SAME(r.log_likelihood(y, w2), manual, "log_likelihood(y,w) recomputes sw from w");
        CHECK(par.sw != s2);
        // AIC/BIC count p + 1
        SAME(r.aic(y), T(2) * T(p + 1) - T(2) * ell, "aic = 2(p+1) - 2ell");
        SAME(r.bic(y), std::log(T(n)) * T(p + 1) - T(2) * ell, "bic = ln(n)(p+1) - 2ell");
        SAME(r.log_likelihood(std::vector<T>{}), T(0), "empty y -> ell = 0");
        THROWS(r.bic(std::vector<T>{}));
        THROWS(r.log_likelihood(y, std::vector<T>(3, T(1))));
        THROWS(r.log_likelihood(y, std::vector<T>(n, T(0))));
    }

    // ---- 5. log_det_xtwx is DIAGNOSTIC ONLY ----
    {
        auto q = R::qr_ls(X, y);
        T ld = T(0);
        for (T v : q.rdiag) ld += T(2) * std::log(v);
        SAME(par.log_det_xtwx, ld, "log_det = 2*sum(log|diag(R)|)");
        const auto l1 = R::fit(X, y, {}, T(0.5));
        const auto l2 = R::fit(X, y, {}, T(2));
        CHECK(l1.log_det_xtwx != l2.log_det_xtwx);   // augmented design, NOT comparable
        CHECK(l1.beta[1] != l2.beta[1]);
        // log_det is not a likelihood term: ell is fully determined by sigma2/sw/corr
        R rr(l1);
        const T e1 = rr.log_likelihood(y);
        const T man = T(-0.5) * T(n) * (std::log(T(2) * PI) + std::log(l1.sigma2) + T(1));
        SAME(e1, man, "ell ignores log_det_xtwx");
    }

    // ---- 6. sample: u1 = 1 - uniform01(), Box-Muller ----
    {
        lib::gen_xoshiro256pp<std::uint64_t> a(11), b(11);
        auto s1 = r.sample(X, a), s2 = r.sample(X, b);
        BIT_SAME(s1, s2, "sample same seed bit-for-bit");
        lib::gen_xoshiro256pp<std::uint64_t> c(11);
        const T u1 = T(1) - T(c.uniform01());
        const T u2 = T(c.uniform01());
        const T z = std::sqrt(T(-2) * std::log(u1)) * std::cos(T(2) * PI * u2);
        const T mu = par.beta[0] * X(0, 0) + par.beta[1] * X(0, 1);
        SAME(s1[0], mu + std::sqrt(par.sigma2) * z, "Box-Muller first draw bit-for-bit");
        T sm = T(0);
        for (T v : s1) sm += v;
        NEAR(sm / T(s1.size()), T(3.1), 0.2, "sample mean ~ X beta");
        THROWS(r.sample(M(n, 3), a));
        R unfit;
        THROWS(unfit.sample(X, a));
    }

    // ---- 7. WLS / ridge / has_intercept paths ----
    {
        std::vector<T> w(n, T(2));
        const auto pw = R::fit(X, y, w);
        SAME(pw.sw, T(2) * n, "WLS sw = sum(w)");
        // sigma2 = RSS_w / sw on the ORIGINAL (unweighted) residuals
        T rssw = T(0);
        for (size_t i = 0; i < n; ++i)
        {
            T mu = T(0);
            for (size_t j = 0; j < p; ++j) mu += X(i, j) * pw.beta[j];
            const T e = y[i] - mu;
            rssw += w[i] * e * e;
        }
        NEAR(pw.sigma2, rssw / (T(2) * n), 1e-14, "WLS sigma2 = RSS_w/sw");
        const auto pr = R::fit(X, y, {}, T(0.5));
        CHECK(pr.beta.size() == p && std::isfinite(pr.beta[1]));
        CHECK(std::fabs(pr.beta[1]) < std::fabs(par.beta[1]));  // ridge shrinks slopes
        // has_intercept = false -> j=0 is penalised too
        const auto pno = R::fit(X, y, {}, T(0.5), false);
        R rn(pno);
        auto g0 = rn.score(X, y);
        auto gl = rn.score(X, y, {}, T(0.5));
        NEAR(g0[0] - gl[0], T(2) * T(0.5) * pno.beta[0], 1e-12, "has_intercept=false penalises j=0");
    }

    // ---- 8. float instantiation path ----
    {
        using F = float;
        using MF = lib::math::matrix<F>;
        using RF = lib::math::ols_regression<F>;
        MF Xf(n, 2); std::vector<F> yf(n);
        for (size_t i = 0; i < n; ++i)
        {
            Xf(i, 0) = F(1); Xf(i, 1) = F(i) / F(10);
            yf[i] = F(2) + F(0.75) * Xf(i, 1) + F(i % 3) * F(0.02);
        }
        const auto pf = RF::fit(Xf, yf);
        RF rf(pf);
        CHECK(rf.fitted() && rf.fitted_p() == 2);
        NEAR(double(pf.beta[1]), 0.75, 0.01, "float slope");
        CHECK(std::isfinite(double(rf.aic(yf))) && std::isfinite(double(rf.bic(yf))));
        CHECK(rf.score(Xf, yf).size() == 2);
        CHECK(std::isfinite(double(rf.log_likelihood(yf))));
        auto qf = RF::qr_ls(Xf, yf);
        NEAR(double(qf.beta[1]), double(pf.beta[1]), 1e-6, "float qr_ls == fit");
        lib::gen_xoshiro256pp<std::uint64_t> g(7);
        auto sf = rf.sample(Xf, g);
        CHECK(sf.size() == n && std::isfinite(sf[0]));
        const auto prf = RF::fit(Xf, yf, {}, F(0.5));
        CHECK(std::isfinite(double(prf.beta[1])));
    }

    return tst::done("linear_regression.h (golden)");
}
