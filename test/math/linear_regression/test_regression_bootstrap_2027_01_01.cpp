// per-file golden test for stat/regression_bootstrap.h  -- SELF-CONTAINED
// No external harness header, no framework, no third-party deps: the harness
// below is local and emits the exact "[PASS] name checks=N fails=0" line
// that run_all.sh / RESULTS.txt expect.
//
// Turns the header's declared contract into executable assertions:
//   ONE continuous RNG stream (NOT index-derived), mulhi64 bounded indexing,
//   0 = fresh, coeff_result mirrors (sd / mcse / bias / ci / basic_ci),
//   failed = failed_rows * p, NaN-clean statistics, WLS/ridge paths and float.
#include "stat/regression_bootstrap.h"

#include <algorithm>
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

// mirror of the private quantile(): linear interpolation on sorted clean data
template <class T>
T interp(const std::vector<T>& s, T q)
{
    if (s.empty()) return std::numeric_limits<T>::quiet_NaN();
    const T idx = q * T(s.size() - 1);
    const size_t i = static_cast<size_t>(idx);
    if (i >= s.size() - 1) return s.back();
    const T f = idx - T(i);
    return s[i] * (T(1) - f) + s[i + 1] * f;
}

int main()
{
    using T = double;
    using M = lib::math::matrix<T>;
    using MM = lib::math::ols_regression<T>;
    using RB = lib::math::regression_bootstrap<T>;
    const T inf = std::numeric_limits<T>::infinity();
    const size_t n = 30, p = 2, B = 64;
    const std::uint64_t base = 4242;
    M X(n, p);
    std::vector<T> y(n);
    for (size_t i = 0; i < n; ++i)
    {
        X(i, 0) = T(1); X(i, 1) = T(i) / T(10);
        y[i] = T(2) + T(0.75) * X(i, 1) + T(i % 3) * T(0.02);
    }
    const auto full = MM::fit(X, y);

    // ---- 0. compile-time / coeff_result shape ----
    static_assert(std::is_same_v<typename RB::model_type, MM>);
    static_assert(std::is_same_v<typename RB::parameter, typename MM::parameter>);

    // ---- 1. ONE continuous stream: manually reconstruct replicates 0 and 1 ----
    // run() calls rng.reseed(seed) ONCE, then consumes n draws per replicate.
    // This is the mirror image of the _par tile path (seed_for(base, r) per r).
    {
        auto res = RB::run(X, y, B, base);
        auto rebuild = [&](size_t skip) -> std::vector<T>
        {
            lib::gen_xoshiro256pp<std::uint64_t> g;
            g.reseed(base);
            std::vector<size_t> idx(n);
            for (size_t b = 0; b <= skip; ++b)
                for (size_t k = 0; k < n; ++k) idx[k] = RB::bounded(g, n);
            M Xb(n, p); std::vector<T> yb(n);
            for (size_t k = 0; k < n; ++k)
            {
                yb[k] = y[idx[k]];
                for (size_t j = 0; j < p; ++j) Xb(k, j) = X(idx[k], j);
            }
            return MM::fit(Xb, yb).beta;
        };
        const auto b0 = rebuild(0), b1 = rebuild(1);
        SAME(b0[0], res.replicates[0][0], "continuous stream reproduces replicate 0 (col 0)");
        SAME(b0[1], res.replicates[1][0], "continuous stream reproduces replicate 0 (col 1)");
        SAME(b1[0], res.replicates[0][1], "continuous stream reproduces replicate 1 (col 0)");
        SAME(b1[1], res.replicates[1][1], "continuous stream reproduces replicate 1 (col 1)");
        CHECK(b0[0] != b1[0]);
        // an INDEX-DERIVED seed (tile's seed_for(base,0)) is a DIFFERENT stream
        lib::gen_xoshiro256pp<std::uint64_t> gi;
        gi.reseed(lib::derive_seed(base, 0));
        std::vector<size_t> idx(n);
        for (size_t k = 0; k < n; ++k) idx[k] = RB::bounded(gi, n);
        M Xb(n, p); std::vector<T> yb(n);
        for (size_t k = 0; k < n; ++k)
        {
            yb[k] = y[idx[k]];
            for (size_t j = 0; j < p; ++j) Xb(k, j) = X(idx[k], j);
        }
        const auto bi = MM::fit(Xb, yb).beta;
        CHECK(bi[0] != b0[0]);   // continuous != index-derived, by design
    }

    // ---- 2. bounded() is mulhi64 indexing, NO rejection ----
    {
        lib::gen_xoshiro256pp<std::uint64_t> a(7), b(7);
        bool ok = true;
        for (int i = 0; i < 512; ++i)
        {
            const size_t v = RB::bounded(a, 13);
            const size_t manual = static_cast<size_t>(
                lib::mulhi64(b.get_number(), std::uint64_t(13)));
            if (v != manual || v >= 13) ok = false;
        }
        CHECK(ok);   // ONE check for the whole 512-draw stream
        lib::gen_xoshiro256pp<std::uint64_t> c(3);
        bool one = true;
        for (int i = 0; i < 32; ++i) if (RB::bounded(c, 1) != 0) one = false;
        CHECK(one);
    }

    // ---- 3. seed semantics ----
    {
        auto r1 = RB::run(X, y, B, base), r2 = RB::run(X, y, B, base);
        BIT_SAME(r1.replicates[0], r2.replicates[0], "same seed bit-for-bit");
        BIT_SAME(r1.replicates[1], r2.replicates[1], "same seed bit-for-bit [1]");
        auto f1 = RB::run(X, y, 32, 0), f2 = RB::run(X, y, 32, 0);
        CHECK(!tst::bitsame(f1.replicates[0], f2.replicates[0]));  // 0 = fresh
    }

    // ---- 4. coeff_result mirrors, computed from the clean replicates ----
    {
        auto r = RB::run(X, y, B, base);
        BIT_SAME(r.beta_hat, full.beta, "beta_hat = complete fit");
        CHECK(r.replicates.size() == p);
        BIT_SAME(r.se(), r.sd, "se() alias of sd");
        BIT_SAME(r.se_mean(), r.mcse, "se_mean() alias of mcse");
        CHECK(r.failed == 0);
        for (size_t j = 0; j < p; ++j)
        {
            const auto& v = r.replicates[j];
            CHECK(v.size() == B);
            std::vector<T> clean;
            for (T z : v) if (std::isfinite(z)) clean.push_back(z);
            T m = T(0), m2 = T(0);
            for (size_t i = 0; i < clean.size(); ++i)
            {
                const T d = clean[i] - m;
                m += d / T(i + 1);
                m2 += d * (clean[i] - m);
            }
            const T sd = std::sqrt(m2 / T(clean.size() - 1));
            NEAR(r.sd[j], sd, 1e-15, "sd = Welford sd(beta*)");
            NEAR(r.mcse[j], sd / std::sqrt(T(clean.size())), 1e-15, "mcse = sd/sqrt(B_valid)");
            NEAR(r.bias[j], m - full.beta[j], 1e-15, "bias = mean(beta*) - beta_hat");
            std::sort(clean.begin(), clean.end());
            const T lo = interp(clean, T(0.025)), hi = interp(clean, T(0.975));
            SAME(r.ci[j].first, lo, "ci lower = interpolated 0.025 quantile");
            SAME(r.ci[j].second, hi, "ci upper = interpolated 0.975 quantile");
            CHECK(r.ci[j].first <= r.ci[j].second);
            SAME(r.basic_ci[j].first, T(2) * full.beta[j] - hi, "basic_ci lower");
            SAME(r.basic_ci[j].second, T(2) * full.beta[j] - lo, "basic_ci upper");
            CHECK(r.basic_ci[j].first <= r.basic_ci[j].second);
        }
    }

    // ---- 5. input validation ----
    {
        THROWS(RB::run(M(0, 2), {}, B, base));
        THROWS(RB::run(M(n, 0), y, B, base));
        THROWS(RB::run(X, y, 0, base));
        THROWS(RB::run(X, std::vector<T>(3), B, base));
        THROWS(RB::run(X, y, B, base, T(0.05), std::vector<T>(3, T(1))));
        THROWS(RB::run(X, y, B, base, T(0.05), std::vector<T>(n, T(0))));
        THROWS(RB::run(X, y, B, base, T(0.05), std::vector<T>(n, inf)));
        THROWS(RB::run(X, y, B, base, T(0.05), {}, T(-1)));
    }

    // ---- 6. WLS / ridge / has_intercept forwarding ----
    {
        std::vector<T> w(n, T(2));
        auto rw = RB::run(X, y, 32, base, T(0.05), w);
        BIT_SAME(rw.beta_hat, MM::fit(X, y, w).beta, "WLS beta_hat = complete WLS fit");
        CHECK(rw.failed == 0 && rw.replicates.size() == p);
        auto rr = RB::run(X, y, 32, base, T(0.05), {}, T(0.5));
        BIT_SAME(rr.beta_hat, MM::fit(X, y, {}, T(0.5)).beta, "ridge beta_hat");
        CHECK(rr.failed == 0);
        auto rn = RB::run(X, y, 32, base, T(0.05), {}, T(0.5), false);
        BIT_SAME(rn.beta_hat, MM::fit(X, y, {}, T(0.5), false).beta, "has_intercept=false beta_hat");
        auto ra = RB::run(X, y, 32, base, T(0.1));
        CHECK(std::isfinite(ra.ci[0].first) && std::isfinite(ra.ci[0].second));
    }

    // ---- 7. failed accounting with REAL rank-deficient replicates ----
    // Column 2 is a sparse indicator (only row 0 is 1). A bootstrap sample that
    // never draws row 0 makes that column identically zero -> qr_ls throws ->
    // the whole row becomes p NaNs. Probability (29/30)^30 ~ 0.36 per replicate.
    {
        const size_t q = 3, BB = 200;
        M Xs(n, q); std::vector<T> ys(n);
        for (size_t i = 0; i < n; ++i)
        {
            Xs(i, 0) = T(1); Xs(i, 1) = T(i) / T(10);
            Xs(i, 2) = (i == 0) ? T(1) : T(0);
            ys[i] = T(2) + T(0.75) * Xs(i, 1) + T(0.3) * Xs(i, 2)
                + T(i % 5) * T(0.01);
        }
        const auto fulls = MM::fit(Xs, ys);
        auto r = RB::run(Xs, ys, BB, base);
        CHECK(r.failed > 0);                 // the failure path really fired
        CHECK(r.failed % q == 0);            // failed rows * p
        size_t nan_count = 0;
        for (size_t j = 0; j < q; ++j)
        {
            CHECK(r.replicates[j].size() == BB);
            for (T z : r.replicates[j]) if (!std::isfinite(z)) ++nan_count;
        }
        SAME(r.failed, nan_count, "failed = total NaN entries across [p][B]");
        BIT_SAME(r.beta_hat, fulls.beta, "beta_hat still the COMPLETE fit");
        for (size_t j = 0; j < q; ++j)
        {
            std::vector<T> clean;
            for (T z : r.replicates[j]) if (std::isfinite(z)) clean.push_back(z);
            CHECK(clean.size() >= 2);
            T m = T(0), m2 = T(0);
            for (size_t i = 0; i < clean.size(); ++i)
            {
                const T d = clean[i] - m;
                m += d / T(i + 1);
                m2 += d * (clean[i] - m);
            }
            const T sd = std::sqrt(m2 / T(clean.size() - 1));
            NEAR(r.sd[j], sd, 1e-14, "sd uses B_valid only (NaN rows)");
            NEAR(r.mcse[j], sd / std::sqrt(T(clean.size())), 1e-14, "mcse uses B_valid only");
            NEAR(r.bias[j], m - fulls.beta[j], 1e-14, "bias uses clean replicates");
            std::sort(clean.begin(), clean.end());
            SAME(r.ci[j].first, interp(clean, T(0.025)), "ci uses clean replicates");
            SAME(r.ci[j].second, interp(clean, T(0.975)), "ci upper uses clean replicates");
            SAME(r.basic_ci[j].first, T(2) * fulls.beta[j] - r.ci[j].second, "basic_ci lower");
            SAME(r.basic_ci[j].second, T(2) * fulls.beta[j] - r.ci[j].first, "basic_ci upper");
        }
    }

    // ---- 8. float instantiation path ----
    {
        using F = float;
        using MF = lib::math::matrix<F>;
        using RBF = lib::math::regression_bootstrap<F>;
        MF Xf(n, 2); std::vector<F> yf(n);
        for (size_t i = 0; i < n; ++i)
        {
            Xf(i, 0) = F(1); Xf(i, 1) = F(i) / F(10);
            yf[i] = F(2) + F(0.75) * Xf(i, 1) + F(i % 3) * F(0.02);
        }
        auto a = RBF::run(Xf, yf, 32, 99), b = RBF::run(Xf, yf, 32, 99);
        BIT_SAME(a.replicates[0], b.replicates[0], "float same seed bit-for-bit");
        CHECK(a.failed == 0 && a.replicates.size() == 2);
        CHECK(std::isfinite(double(a.sd[0])) && std::isfinite(double(a.mcse[0])));
        CHECK(std::isfinite(double(a.ci[0].first)) && a.ci[0].first <= a.ci[0].second);
        CHECK(std::isfinite(double(a.bias[0])));
        lib::gen_xoshiro256pp<std::uint64_t> g(7);
        CHECK(RBF::bounded(g, 13) < 13);
        auto rr = RBF::run(Xf, yf, 16, 99, F(0.05), {}, F(0.5));
        CHECK(std::isfinite(double(rr.beta_hat[1])));
    }

    return tst::done("regression_bootstrap.h (golden)");
}
