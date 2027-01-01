// per-file golden test for stat/linear_regression_par.h  -- SELF-CONTAINED
// No external harness header, no framework, no third-party deps: the harness
// below is local and emits the exact "[PASS] name checks=N fails=0" line
// that run_all.sh / RESULTS.txt expect.
//
// Turns the @note contract into executable assertions:
//   seed_for(base, r) anchoring (the TILE path), reproduction key (seed, B)
//   with W / nblk / chunk excluded, 0 = fresh, borrow-vs-own views,
//   self-owning result, NaN (= failed) accounting, linear-interpolation
//   quantiles, se/mcse/bias/basic_ci mirrors and the float path.
#include "stat/linear_regression_par.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <limits>
#include <memory>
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

// mirror of result::quantile (linear interpolation on a sorted clean vector)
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
    using P = lib::threadpool::ols_regression<T>;
    const T nan = std::numeric_limits<T>::quiet_NaN();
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

    // ---- 0. compile-time shape ----
    static_assert(!std::is_copy_constructible_v<P>);
    static_assert(!std::is_copy_assignable_v<P>);
    static_assert(std::is_same_v<typename P::parameter, typename MM::parameter>);

    // ---- 1. argument checks / dead state ----
    {
        P q(2);
        CHECK(q.get_all_ref().empty());
        THROWS(q.get_result());
        THROWS(q.run(M(0, 2), {}, B, base));
        THROWS(q.run(X, y, 0, base));
        THROWS(q.run(X, std::vector<T>(3), B, base));
        THROWS(q.run(X, y, B, base, std::vector<T>(3, T(1))));
        std::vector<T> ext(B * p);
        THROWS(q.fit_bootstrap(X, y, std::span<T>(ext.data(), B * p - 1), base));
        // fit() is a const forwarding of the complete serial fit
        BIT_SAME(q.fit(X, y).beta, full.beta, "fit() = complete serial fit");
        SAME(q.fit(X, y).sigma2, full.sigma2, "fit() sigma2");
        // W == 0 is normalised to 1 in the constructor
        P w0(0);
        auto v0 = w0.run(X, y, 8, base);
        CHECK(v0.size() == 8 * p);
    }

    // ---- 2. TILE anchor: replicate r is spawned from base ^ mix64(r+1) ----
    // Manual reconstruction of replicates 0 and 41 proves the seed depends ONLY
    // on the GLOBAL replicate index r, never on blk / chunk / W / claiming order.
    {
        P q(3);
        const auto v = q.run(X, y, B, base);
        auto rebuild = [&](size_t r) -> std::vector<T>
            {
                auto rng = lib::spawn(base, r);
                std::vector<size_t> idx(n);
                for (size_t k = 0; k < n; ++k)
                    idx[k] = static_cast<size_t>(lib::mulhi64(rng.get_number(), std::uint64_t(n)));
                M Xb(n, p); std::vector<T> yb(n);
                for (size_t k = 0; k < n; ++k)
                {
                    yb[k] = y[idx[k]];
                    for (size_t j = 0; j < p; ++j) Xb(k, j) = X(idx[k], j);
                }
                return MM::fit(Xb, yb).beta;
            };
        for (size_t r : { size_t(0), size_t(41) })
        {
            const auto bb = rebuild(r);
            CHECK(bb.size() == p);
            SAME(bb[0], v[r * p], "spawn(base,r) reproduces replicate r (col 0)");
            SAME(bb[1], v[r * p + 1], "spawn(base,r) reproduces replicate r (col 1)");
        }
        // seed_for(base,i+1) is a DIFFERENT key from seed_for(base,i)
        CHECK(rebuild(0)[0] != rebuild(1)[0]);
    }

    // ---- 3. reproduction key = (seed, B), W is NOT part of it ----
    {
        std::vector<T> ref;
        for (size_t W : { size_t(1), size_t(2), size_t(3), size_t(4), size_t(8) })
        {
            P q(W);
            auto v = q.run(X, y, B, base);
            CHECK(v.size() == B * p);
            if (W == 1) ref = v;
            else BIT_SAME(ref, v, "cross-W bit-for-bit (W excluded from key)");
        }
        P q(4);
        auto v = q.run(X, y, B, base);
        BIT_SAME(v, ref, "run() returns flat_ by value");
        CHECK(v.data() != q.get_all_ref().data());
        auto g = q.generate(X, y, B, base);
        BIT_SAME(g, v, "generate forwards to run()");
        std::vector<T> ext(B * p);
        q.fit_bootstrap(X, y, std::span<T>(ext.data(), ext.size()), base);
        BIT_SAME(ext, v, "fit_bootstrap writes the same flat_");
        CHECK(q.get_all_ref().size() == B * p);
        BIT_SAME(std::vector<T>(q.get_all_ref().begin(), q.get_all_ref().end()), v,
            "get_all_ref() borrows flat_");
        // re-run is deterministic and the borrowed view is refreshed
        auto v2 = q.run(X, y, B, base);
        BIT_SAME(v2, v, "re-run bit-for-bit");
    }

    // ---- 4. 0 = fresh lib::seed() stream ----
    {
        P a(2), b(2);
        auto va = a.run(X, y, 32, 0), vb = b.run(X, y, 32, 0);
        CHECK(!tst::bitsame(va, vb));
    }

    // ---- 5. self-owning result / compatibility overloads ----
    {
        std::unique_ptr<P::result> snap;
        {
            P q(2);
            q.run(X, y, B, base);
            snap = std::make_unique<P::result>(q.get_result());
        }
        // result outlives the executor
        CHECK(snap->size() == B * p && !snap->empty());
        CHECK(std::distance(snap->begin(), snap->end()) == static_cast<std::ptrdiff_t>(B * p));
        CHECK(snap->B() == B && snap->p() == p);
        SAME(snap->alpha(), T(0.05), "alpha");
        SAME(snap->beta(1), full.beta[1], "beta(j) = complete fit");
        BIT_SAME(snap->beta(), full.beta, "beta() = complete fit");
        BIT_SAME(snap->beta_hat(), full.beta, "beta_hat() = beta()");
        CHECK(snap->replicates(0).size() == B && snap->replicates().size() == p);
        CHECK(std::isfinite(snap->log_likelihood(y)));
        CHECK(std::isfinite(snap->aic(y)) && std::isfinite(snap->bic(y)));
        CHECK(snap->score(X, y).size() == p && snap->predict(X).size() == n);
        SAME(snap->fit().beta[1], full.beta[1], "fit() = complete fit");
        CHECK(std::isfinite(snap->model().param().sigma2));
        CHECK(snap->failed() == 0);
        // preferred constructor (shared_ptr snapshot) + compatibility overloads
        auto sh = std::make_shared<const std::vector<T>>(
            std::vector<T>(snap->begin(), snap->end()));
        P::result pref(sh, std::make_shared<const M>(X), std::make_shared<const std::vector<T>>(y),
            std::make_shared<const std::vector<T>>(), full, T(0), T(0.05), B, p);
        CHECK(pref.size() == B * p && std::isfinite(pref.log_likelihood(y)));
        std::vector<T> borrowed(snap->begin(), snap->end());
        P::result compat(std::span<const T>(borrowed.data(), borrowed.size()), &X, &y, nullptr,
            full, T(0), T(0.05), B, p);
        CHECK(compat.size() == B * p);
        CHECK(std::isfinite(compat.log_likelihood(y)) && std::isfinite(compat.aic(y)));
        CHECK(std::isfinite(compat.bic(y)) && compat.score(X, y).size() == p);
        P::result compat2(std::span<const T>(borrowed.data(), borrowed.size()), &X, &y, nullptr,
            std::vector<T>{}, full, T(0), T(0.05), B, p);
        CHECK(compat2.size() == B * p && std::isfinite(compat2.log_likelihood(y)));
    }

    // ---- 6. uncertainty mirrors: sd / mcse / bias / ci / basic_ci ----
    {
        P q(2);
        q.run(X, y, B, base);
        const auto r = q.get_result();
        const auto sd = r.sd(), mcse = r.mcse(), bias = r.bias();
        BIT_SAME(r.se(), sd, "se() is a compatibility ALIAS of sd (never sd/sqrt(B))");
        for (size_t j = 0; j < p; ++j)
        {
            auto v = r.replicates(j);
            CHECK(v.size() == B);
            // row-major flat -> replicates(j)
            for (size_t b = 0; b < B; ++b) SAME(v[b], q.get_all_ref()[b * p + j], "replicates(j) row-major");
            std::vector<T> clean;
            for (T z : v) if (std::isfinite(z)) clean.push_back(z);
            CHECK(clean.size() == B);
            T m = T(0), m2 = T(0);
            for (size_t i = 0; i < clean.size(); ++i)
            {
                const T d = clean[i] - m;
                m += d / T(i + 1);
                m2 += d * (clean[i] - m);
            }
            const T manual_sd = std::sqrt(m2 / T(clean.size() - 1));
            NEAR(sd[j], manual_sd, 1e-15, "sd = Welford sd of clean replicates");
            NEAR(mcse[j], sd[j] / std::sqrt(T(clean.size())), 1e-15, "mcse = sd/sqrt(B_valid)");
            NEAR(bias[j], m - full.beta[j], 1e-15, "bias = mean(beta*) - beta_hat");
            std::sort(clean.begin(), clean.end());
            const T lo = interp(clean, T(0.025)), hi = interp(clean, T(0.975));
            SAME(r.ci()[j].first, lo, "ci lower = interpolated 0.025 quantile");
            SAME(r.ci()[j].second, hi, "ci upper = interpolated 0.975 quantile");
            CHECK(r.ci()[j].first <= r.ci()[j].second);
            SAME(r.basic_ci()[j].first, T(2) * full.beta[j] - hi, "basic_ci lower");
            SAME(r.basic_ci()[j].second, T(2) * full.beta[j] - lo, "basic_ci upper");
            CHECK(r.basic_ci()[j].first <= r.basic_ci()[j].second);
        }
    }

    // ---- 7. NaN accounting: failed() counts NaN ENTRIES (= failed rows * p) ----
    {
        const size_t BB = 16;
        const auto full2 = MM::fit(X, y);
        std::vector<T> snap(BB * p, T(1.5));
        // two whole rows of NaNs -> 2 * p failed coefficients
        for (size_t j = 0; j < p; ++j) { snap[3 * p + j] = nan; snap[9 * p + j] = nan; }
        // plus one isolated NaN (a partial row is still counted entry-wise)
        snap[12 * p + 1] = nan;
        P::result cr(std::span<const T>(snap.data(), snap.size()), &X, &y, nullptr,
            full2, T(0), T(0.05), BB, p);
        CHECK(cr.failed() == 2 * p + 1);
        CHECK(cr.failed() == cr.size() - [&] { size_t k = 0; for (T z : snap) if (std::isfinite(z)) ++k; return k; }());
        const auto sd = cr.sd();
        const auto mcse = cr.mcse();
        const auto bias = cr.bias();
        const auto ci = cr.ci();
        for (size_t j = 0; j < p; ++j)
        {
            std::vector<T> clean;
            for (size_t b = 0; b < BB; ++b)
                if (std::isfinite(snap[b * p + j])) clean.push_back(snap[b * p + j]);
            CHECK(clean.size() == BB - (j == 1 ? 3 : 2));
            T m = T(0), m2 = T(0);
            for (size_t i = 0; i < clean.size(); ++i)
            {
                const T d = clean[i] - m;
                m += d / T(i + 1);
                m2 += d * (clean[i] - m);
            }
            NEAR(sd[j], std::sqrt(m2 / T(clean.size() - 1)), 1e-15, "sd uses B_valid only");
            NEAR(mcse[j], sd[j] / std::sqrt(T(clean.size())), 1e-15, "mcse uses B_valid only");
            NEAR(bias[j], m - full2.beta[j], 1e-15, "bias uses clean replicates");
            std::sort(clean.begin(), clean.end());
            SAME(ci[j].first, interp(clean, T(0.025)), "ci uses clean replicates");
            SAME(ci[j].second, interp(clean, T(0.975)), "ci upper uses clean replicates");
        }
        BIT_SAME(cr.se(), sd, "se() alias of sd even with NaN rows");
    }

    // ---- 8. float instantiation path ----
    {
        using F = float;
        using MF = lib::math::matrix<F>;
        using PF = lib::threadpool::ols_regression<F>;
        MF Xf(n, 2); std::vector<F> yf(n);
        for (size_t i = 0; i < n; ++i)
        {
            Xf(i, 0) = F(1); Xf(i, 1) = F(i) / F(10);
            yf[i] = F(2) + F(0.75) * Xf(i, 1) + F(i % 3) * F(0.02);
        }
        PF q(2);
        auto v = q.run(Xf, yf, 16, 99);
        CHECK(v.size() == 16 * 2);
        PF q2(4);
        auto v2 = q2.run(Xf, yf, 16, 99);
        BIT_SAME(v, v2, "float cross-W bit-for-bit");
        auto r = q.get_result();
        CHECK(r.B() == 16 && r.p() == 2 && r.failed() == 0);
        CHECK(std::isfinite(double(r.sd()[0])) && std::isfinite(double(r.mcse()[0])));
        CHECK(std::isfinite(double(r.log_likelihood(yf))));
        CHECK(std::isfinite(double(r.aic(yf))) && std::isfinite(double(r.bic(yf))));
    }

    return tst::done("linear_regression_par.h (golden)");
}

