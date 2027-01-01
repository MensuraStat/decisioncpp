// per-file golden test for stat/bayesian.h  -- SELF-CONTAINED
// No external harness header, no framework, no third-party deps: the harness below
// is local to this file and emits the exact "[PASS] name checks=N fails=0"
// line that run_all.sh / RESULTS.txt expect.
//
// Turns the @note declarations in bayesian.h into executable assertions:
//   sufficient-statistic induction, six-function identities, all THREE
//   gamma_pq branches, quantile inversion, off-support / NaN asymmetry,
//   MCMC participation and the float instantiation path.
#include "stat/bayesian.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <limits>
#include <span>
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
    template <class T>
    bool bitsame(const std::vector<T>& a, const std::vector<T>& b)
    {
        if (a.size() != b.size()) return false;
        for (size_t i = 0; i < a.size(); ++i)
        {
            if constexpr (sizeof(T) == 8)
            {
                if (std::bit_cast<std::uint64_t>(a[i]) != std::bit_cast<std::uint64_t>(b[i])) return false;
            }
            else if constexpr (sizeof(T) == 4)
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
#define NEAR(a, b, t, tag)  tst::near((a), (b), (t), (tag))
#define BIT_SAME(a, b, tag) tst::ok(tst::bitsame((a), (b)), tag)
#define THROWS(expr)        tst::throws(#expr, [&]{ (void)(expr); })
// =================================================================

int main()
{
    using T = double;
    using B = lib::math::bayesian<T>;
    const T inf = std::numeric_limits<T>::infinity();
    const T nan = std::numeric_limits<T>::quiet_NaN();

    // ---- 1. posterior = prior + sufficient statistics (induction step) ----
    // t carries the dimension: rate is beta + sum_t, NEVER beta + n.
    {
        B b(T(2), T(3));
        const std::size_t ks[] = { 4, 3, 0, 7, 1 };
        const T ts[] = { T(2), T(1.5), T(0.25), T(4), T(1.75) };
        T sk = T(0), st = T(0);
        for (std::size_t i = 0; i < 5; ++i)
        {
            b.update(ks[i], ts[i]);
            sk += T(ks[i]); st += ts[i];
            NEAR(b.sum_k(), sk, 0, "sum_k induction");
            NEAR(b.sum_t(), st, 0, "sum_t induction");
            NEAR(b.shape(), T(2) + sk, 0, "alpha + sum_k induction");
            NEAR(b.rate(), T(3) + st, 0, "beta + sum_t induction");
        }
        CHECK(b.rate() != T(3) + T(5));                 // beta + n would be wrong
        NEAR(b.mean(), b.shape() / b.rate(), 1e-14, "closed mean");
        NEAR(b.sd(), std::sqrt(b.shape()) / b.rate(), 1e-14, "closed sd");
        THROWS(b.update(1, T(0)));
        THROWS(b.update(1, inf));
    }

    // ---- 2/3. six-function identities across ALL THREE gamma_pq branches ----
    // small a -> series / CF only; big a -> Temme central branch + both outer paths.
    for (B b : { B(T(2), T(3)), B(T(1000), T(1)) })
    {
        const T a = b.shape(), rate = b.rate();
        const T k = a * std::log(rate) - std::lgamma(a);
        const T ctr = T(4) * std::sqrt(a);              // central-branch half width
        // (2) x < a+1 | (1) |x-a| <= 4*sqrt(a) | (3) x >= a+1
        std::vector<T> xs;
        for (T x : { T(0.05), T(0.3), T(1), T(5), a / T(2), a - ctr, a,
            a + ctr, a + T(1) + ctr, T(3)* a })
        {
            if (x > T(0)) xs.push_back(x / rate);       // x = rate * lambda
        }
        std::sort(xs.begin(), xs.end());
        xs.erase(std::unique(xs.begin(), xs.end()), xs.end());
        T prev_cdf = T(0);
        for (T lam : xs)
        {
            NEAR(b.log_pdf(lam) - b.log_pi(lam), k, 1e-10, "log_pdf - log_pi == a ln b - lgamma(a)");
            NEAR(b.pdf(lam), std::exp(b.log_pdf(lam)), 1e-14, "pdf = exp(log_pdf)");
            // both layers agree on underflow: log(0) == log_cdf == -Inf
            CHECK(b.cdf(lam) == std::exp(b.log_cdf(lam)));
            const T p = b.cdf(lam), q = std::exp(b.log_sf(lam));
            NEAR(p + q, T(1), 1e-10, "P + Q = 1 (every gamma_pq branch)");
            CHECK(p >= T(0) && p <= T(1) + 1e-12);
            CHECK(q >= T(0) && q <= T(1) + 1e-12);
            CHECK(b.log_cdf(lam) <= T(0) && b.log_sf(lam) <= T(0));
            CHECK(p >= prev_cdf - 1e-12);
            prev_cdf = p;
        }
        // central branch of the large-shape object: both log layers full precision
        if (a >= T(1000))
        {
            for (T lam : { (a - ctr / T(2)) / rate, a / rate, (a + ctr / T(2)) / rate })
            {
                NEAR(std::exp(b.log_cdf(lam)) + std::exp(b.log_sf(lam)), T(1), 1e-12,
                    "Temme central: Q direct, P+Q full precision");
                CHECK(std::isfinite(b.log_cdf(lam)) && std::isfinite(b.log_sf(lam)));
            }
        }
    }

    // ---- 4. quantile = inverse of P, 200 bisection steps ----
    {
        for (B b : { B(T(2), T(3)), B(T(1000), T(1)) })
        {
            T prev = T(0);
            for (T p : { T(0.025), T(0.25), T(0.5), T(0.75), T(0.975) })
            {
                const T q = b.quantile(p);
                NEAR(b.cdf(q), p, 2e-12, "cdf(quantile(p)) = p");
                CHECK(q > prev);                          // strictly increasing
                prev = q;
            }
            THROWS(b.quantile(T(0)));
            THROWS(b.quantile(T(1)));
            THROWS(b.quantile(nan));
            THROWS(b.quantile(T(-0.1)));
        }
    }

    // ---- 5. off-support / underflow / declared NaN asymmetry ----
    {
        B b(T(2), T(3));
        CHECK(b.log_pdf(+inf) == -inf);
        CHECK(b.log_cdf(+inf) == T(0) && b.cdf(+inf) == T(1));
        CHECK(b.log_sf(+inf) == -inf);
        CHECK(b.log_cdf(T(0)) == -inf && b.log_sf(T(0)) == T(0));
        CHECK(b.log_cdf(T(-1)) == -inf && b.log_sf(T(-1)) == T(0));
        CHECK(b.log_pi(T(0)) == -inf);                   // valid REJECT, not error
        CHECK(b.log_cdf(nan) == -inf);
        CHECK(b.log_sf(nan) == T(0));                    // ASYMMETRICAL, declared
        CHECK(b.log_pi_theta(std::log(T(2))) == b.log_pi(T(2)) + std::log(T(2)));
        auto f = b.log_pi_theta_callable();
        NEAR(f(std::vector<T>{std::log(T(2))}), b.log_pi_theta(std::log(T(2))), 0, "callable = log_pi_theta");
        CHECK(f(std::vector<T>{}) == -inf);
    }

    // ---- 6. MCMC participation: 0 = fresh, Jensen, two MCSE scales ----
    {
        B b(T(2), T(3));
        b.update(4, T(2)); b.update(3, T(1.5));
        lib::math::mcmcconfig<T> cfg;
        cfg.n_iter = 4000; cfg.burn_in = 200; cfg.thin = 10; cfg.sigma = T(0.6); cfg.seed = 7;
        const std::vector<T> x0{ T(0) };

        auto r1 = b.run_posterior(cfg, x0);
        auto r2 = b.run_posterior(cfg, x0);
        BIT_SAME(r1.axis(0), r2.axis(0), "run_posterior explicit seed bit-for-bit");

        lib::math::mcmcconfig<T> fresh = cfg; fresh.seed = 0;
        auto f1 = b.run_posterior(fresh, x0);
        auto f2 = b.run_posterior(fresh, x0);
        CHECK(!tst::bitsame(f1.axis(0), f2.axis(0)));   // 0 = fresh lib::seed() stream

        THROWS(b.run_posterior(cfg, std::vector<T>{}));
        THROWS(b.run_posterior(cfg, std::vector<T>{-inf}));  // lp_x must be FINITE

        auto s = b.summarize_posterior(cfg, x0);
        NEAR(s.mean_closed, b.mean(), 1e-14, "closed mean ALONGSIDE");
        NEAR(s.sd_closed, b.sd(), 1e-14, "closed sd ALONGSIDE");
        NEAR(s.n_rows, r1.n_rows, 0, "n_rows");

        const auto th = s.chain.axis(0);
        std::vector<T> lam;
        for (T v : th) lam.push_back(std::exp(v));
        const std::span<const T> sth(th.data(), th.size()), slam(lam.data(), lam.size());
        const T mean_th = lib::math::mean<T>(sth);
        NEAR(s.mean_mc, lib::math::mean<T>(slam), 1e-14, "mean_mc = mean(exp theta), NOT exp(mean theta)");
        CHECK(std::fabs(s.mean_mc - std::exp(mean_th)) > 1e-6);   // Jensen gap is real
        NEAR(s.mcse_theta, std::sqrt(lib::math::variance<T>(sth) / s.ess_), 1e-12, "mcse_theta (theta space)");
        NEAR(s.mcse_lambda, std::sqrt(lib::math::variance<T>(slam) / s.ess_), 1e-12, "mcse_lambda (lambda space)");
        CHECK(s.mcse_theta != s.mcse_lambda);            // different scales, declared
        CHECK(s.accept_rate >= T(0) && s.accept_rate <= T(1));
    }

    // ---- 7. float instantiation (P2-5: GLN table / eps4 / is_float_point) ----
    {
        using F = float;
        using BF = lib::math::bayesian<F>;
        BF b(F(2), F(3));
        b.update(4, F(2));
        const F a = b.shape(), rate = b.rate();
        const double k = double(a) * std::log(double(rate)) - std::lgamma(double(a));
        for (F x : { F(0.3), F(1), F(2), F(5) })
        {
            NEAR(double(b.log_pdf(x) - b.log_pi(x)), k, 2e-5, "float: log_pdf-log_pi");
            NEAR(double(b.cdf(x) + std::exp(b.log_sf(x))), 1.0, 2e-5, "float: P+Q=1");
        }
        NEAR(double(b.cdf(b.quantile(F(0.975)))), 0.975, 2e-4, "float: cdf(quantile(.975))");
        lib::math::mcmcconfig<F> cfg;
        cfg.n_iter = 1000; cfg.burn_in = 100; cfg.thin = 10; cfg.sigma = F(0.6); cfg.seed = 7;
        auto r = b.run_posterior(cfg, std::vector<F>{F(0)});
        CHECK(r.n_rows > 0 && r.accept_rate >= F(0) && r.accept_rate <= F(1));
    }

    return tst::done("bayesian.h (golden)");
}
