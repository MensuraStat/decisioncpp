// per-file golden test for stat/bayesian_par.h  -- SELF-CONTAINED
// No external harness header, no framework, no third-party deps: the harness
// below is local and emits the exact "[PASS] name checks=N fails=0" line
// that run_all.sh / RESULTS.txt expect.
//
// Turns the declarations in bayesian_par.h and the @note of mcmc_par.h into
// executable assertions:
//   require_ready BEFORE run_chains, dead-state boundary, forwarding identity,
//   cfg.seed ignored, reproduction key (base_seed,m,cfg) with W excluded,
//   0 = fresh lib::seed() stream, re-run, out-of-range, summarize() mirror,
//   Jensen / lambda-space mcse convention, and the float instantiation path.
#include "stat/bayesian_par.h"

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
#define SAME(a, b, tag)     tst::ok((a) == (b), tag)
#define NEAR(a, b, t, tag)  tst::near((a), (b), (t), (tag))
#define BIT_SAME(a, b, tag) tst::ok(tst::bitsame((a), (b)), tag)
#define THROWS(expr)        tst::throws(#expr, [&]{ (void)(expr); })
// =================================================

// mcse_theta is deliberately NOT part of the parallel mirror (bayesian_par.h).
template <class S>
concept has_mcse_theta = requires(const S & s) { s.mcse_theta; };
template <class S>
concept has_parallel_fields = requires(const S & s)
{
    s.theta; s.mean_closed; s.sd_closed; s.mean_mc;
    s.ess_total; s.mcse_lambda; s.rhat; s.accept_rate; s.n_rows;
};

int main()
{
    using T = double;
    using B = lib::math::bayesian<T>;
    using BP = lib::threadpool::bayesian<T>;
    using S = BP::posterior_summary;
    const T inf = std::numeric_limits<T>::infinity();
    const T nan = std::numeric_limits<T>::quiet_NaN();

    // ---- 0. compile-time shape of the wrapper ----
    static_assert(!std::is_copy_constructible_v<BP>);
    static_assert(!std::is_copy_assignable_v<BP>);
    static_assert(!has_mcse_theta<S>);       // no theta-space ESS report on this side
    static_assert(has_parallel_fields<S>);

    B model(T(2), T(3)); model.update(4, T(2)); model.update(3, T(1.5));
    lib::math::mcmcconfig<T> cfg;
    cfg.n_iter = 1500; cfg.burn_in = 100; cfg.thin = 10; cfg.sigma = T(0.6); cfg.seed = 7;
    const std::vector<T> x0{ T(0) };

    // ---- 1. construction / require_ready BEFORE run_chains ----
    // m < 2 is rejected by the owned executor in the member-init list; the
    // wrapper's own `if (m < 2)` guard is unreachable (dead check, declared).
    THROWS((BP(model, cfg, 1, 2, 2024)));
    {
        BP bp(model, cfg, 4, 2, 2024);
        THROWS(bp.run_chains(std::vector<T>{}));
        THROWS(bp.rhat());
        THROWS(bp.ess(0));
        THROWS(bp.accept_rate(0));
        THROWS(bp.mean_mc());
        THROWS(bp.mcse());
        THROWS(bp.axis(0));
        CHECK(bp.n_chains() == 4);
        CHECK(bp.n_rows() == 0);            // noexcept queries stay legal here
    }
    // W == 0 is normalised to 1 inside mcmc_par, not an error.
    {
        BP bp(model, cfg, 4, 0, 2024);
        bp.run_chains(x0);
        CHECK(std::isfinite(bp.rhat()) && bp.n_rows() > 0);
    }

    // ---- 2. forwarding layer: exact identity with the serial model ----
    {
        BP bp(model, cfg, 4, 2, 2024);
        bp.run_chains(x0);
        for (T x : { T(0.05), T(0.3), T(1), T(2), T(5) })
        {
            SAME(bp.log_pdf(x), model.log_pdf(x), "forwarded log_pdf");
            SAME(bp.pdf(x), model.pdf(x), "forwarded pdf");
            SAME(bp.cdf(x), model.cdf(x), "forwarded cdf");
            SAME(bp.log_cdf(x), model.log_cdf(x), "forwarded log_cdf");
            SAME(bp.log_sf(x), model.log_sf(x), "forwarded log_sf");
            SAME(bp.log_pi(x), model.log_pi(x), "forwarded log_pi");
        }
        SAME(bp.quantile(T(0.975)), model.quantile(T(0.975)), "forwarded quantile");
        SAME(bp.shape(), T(9), "shape = alpha + sum_k");
        SAME(bp.rate(), T(6.5), "rate = beta + sum_t (NOT beta + n)");
        SAME(bp.mean(), model.mean(), "forwarded mean");
        SAME(bp.var(), model.var(), "forwarded var");
        SAME(bp.sd(), model.sd(), "forwarded sd");
        SAME(bp.mode(), model.mode(), "forwarded mode");
        // off-support / declared NaN asymmetry must be forwarded, not invented
        CHECK(bp.log_pdf(inf) == -inf);
        CHECK(bp.log_cdf(inf) == T(0) && bp.cdf(inf) == T(1));
        CHECK(bp.log_sf(inf) == -inf);
        CHECK(bp.log_cdf(T(0)) == -inf && bp.log_sf(T(0)) == T(0));
        CHECK(bp.log_pi(T(0)) == -inf);       // valid REJECT, not error
        CHECK(bp.log_cdf(nan) == -inf);
        CHECK(bp.log_sf(nan) == T(0));        // ASYMMETRICAL, declared
    }

    // ---- 3. cfg.seed is IGNORED (set to 0 by the owned executor) ----
    {
        lib::math::mcmcconfig<T> other = cfg; other.seed = 99999;
        BP a(model, cfg, 4, 2, 2024), b(model, other, 4, 2, 2024);
        a.run_chains(x0); b.run_chains(x0);
        BIT_SAME(a.axis(0), b.axis(0), "cfg.seed ignored: theta bit-for-bit");
        SAME(a.rhat(), b.rhat(), "cfg.seed ignored: rhat");
        SAME(a.mean_mc(), b.mean_mc(), "cfg.seed ignored: mean_mc");
        SAME(a.mcse(), b.mcse(), "cfg.seed ignored: mcse");
    }

    // ---- 4. reproduction key = (base_seed, m, cfg); W is NOT part of it ----
    {
        BP ref(model, cfg, 4, 1, 2024);
        ref.run_chains(x0);
        const auto theta = ref.axis(0);
        const T r = ref.rhat(), mm = ref.mean_mc(), mc = ref.mcse();
        SAME(ref.n_chains(), std::size_t(4), "n_chains = m");
        CHECK(ref.n_rows() == theta.size());
        for (std::size_t W : { std::size_t(2), std::size_t(3), std::size_t(4), std::size_t(8) })
        {
            BP v(model, cfg, 4, W, 2024);
            v.run_chains(x0);
            BIT_SAME(v.axis(0), theta, "cross-W theta bit-for-bit");
            SAME(v.rhat(), r, "cross-W rhat");
            SAME(v.mean_mc(), mm, "cross-W mean_mc");
            SAME(v.mcse(), mc, "cross-W mcse");
            SAME(v.n_rows(), ref.n_rows(), "cross-W n_rows");
            for (std::size_t j = 0; j < ref.n_chains(); ++j)
            {
                SAME(v.ess(j), ref.ess(j), "cross-W ess(j)");
                SAME(v.accept_rate(j), ref.accept_rate(j), "cross-W accept_rate(j)");
            }
        }
    }

    // ---- 5. 0 = fresh lib::seed() stream (library-wide convention) ----
    {
        BP a(model, cfg, 4, 2, 0), b(model, cfg, 4, 2, 0);
        a.run_chains(x0); b.run_chains(x0);
        CHECK(!tst::bitsame(a.axis(0), b.axis(0)));
        CHECK(a.mean_mc() != b.mean_mc());
    }

    // ---- 6. wrapper can be re-run (clear_derived in the owned executor) ----
    {
        BP bp(model, cfg, 4, 2, 2024);
        bp.run_chains(x0);
        const auto v1 = bp.axis(0); const T r1 = bp.rhat();
        bp.run_chains(x0);
        BIT_SAME(bp.axis(0), v1, "re-run theta bit-for-bit");
        SAME(bp.rhat(), r1, "re-run rhat");
        SAME(bp.n_rows(), v1.size(), "re-run n_rows");
    }

    // ---- 7. out-of-range chain index / axis dimension ----
    {
        BP bp(model, cfg, 4, 2, 2024);
        bp.run_chains(x0);
        THROWS(bp.ess(4));
        THROWS(bp.ess(99));
        THROWS(bp.accept_rate(4));
        THROWS(bp.axis(1));                 // axis(d) needs d == 0 (theta only)
        CHECK(bp.axis(0).size() == bp.n_rows());
    }

    // ---- 8. summarize() mirror: every field traced to its source ----
    {
        BP bp(model, cfg, 4, 3, 2024);
        bp.run_chains(x0);
        const auto s = bp.summarize();
        const auto th = bp.axis(0);
        BIT_SAME(s.theta, th, "summary theta == axis(0)");
        SAME(s.mean_closed, model.mean(), "summary mean_closed");
        SAME(s.sd_closed, model.sd(), "summary sd_closed");
        SAME(s.mean_mc, bp.mean_mc(), "summary mean_mc");
        SAME(s.mcse_lambda, bp.mcse(), "summary mcse_lambda");
        SAME(s.rhat, bp.rhat(), "summary rhat");
        SAME(s.n_rows, bp.n_rows(), "summary n_rows");
        CHECK(s.theta.size() == s.n_rows);
        T e = T(0), ar = T(0);
        for (std::size_t j = 0; j < bp.n_chains(); ++j)
        {
            e += bp.ess(j); ar += bp.accept_rate(j);
            CHECK(bp.ess(j) > 0);
            CHECK(bp.accept_rate(j) >= 0 && bp.accept_rate(j) <= 1);
        }
        SAME(s.ess_total, e, "ess_total = sum_j ess_j");
        SAME(s.accept_rate, ar / T(bp.n_chains()), "accept_rate = mean_j ar_j");
        CHECK(s.accept_rate >= 0 && s.accept_rate <= 1);
        SAME(bp.mcse_lambda(), bp.mcse(), "mcse_lambda() alias of mcse()");
    }

    // ---- 9. lambda-space REPORT convention: Jensen + mcse identity ----
    {
        BP bp(model, cfg, 4, 3, 2024);
        bp.run_chains(x0);
        const auto th = bp.axis(0);
        std::vector<T> lam;
        for (T v : th) lam.push_back(std::exp(v));
        const std::span<const T> sl(lam.data(), lam.size()), st(th.data(), th.size());
        T ess_sum = T(0);
        for (std::size_t j = 0; j < bp.n_chains(); ++j) ess_sum += bp.ess(j);
        SAME(bp.mean_mc(), lib::math::mean<T>(sl), "mean_mc = mean(exp theta), NOT exp(mean theta)");
        CHECK(std::fabs(bp.mean_mc() - std::exp(lib::math::mean<T>(st))) > T(1e-4));
        SAME(bp.mcse(), std::sqrt(lib::math::variance<T>(sl) / ess_sum),
            "mcse = sqrt(variance(exp theta) / sum_j ess_j)");
        CHECK(std::isfinite(bp.rhat()) && std::isfinite(bp.mcse()));
        CHECK(bp.rhat() != T(1));          // real multi-chain rhat, no fake T(1)
    }

    // ---- 10. the callable passed to the executor is THIS model's ----
    {
        B other(T(50), T(2));             // closed mean = 25, far from 9/6.5
        BP a(model, cfg, 4, 2, 2024), b(other, cfg, 4, 2, 2024);
        a.run_chains(x0); b.run_chains(x0);
        CHECK(std::fabs(a.mean_mc() - b.mean_mc()) > T(1));
        CHECK(!tst::bitsame(a.axis(0), b.axis(0)));
        SAME(b.mean(), other.mean(), "wrapper uses the model it was given");
        SAME(a.mean(), model.mean(), "wrapper uses the model it was given (control)");
    }

    // ---- 11. float instantiation path ----
    {
        using F = float;
        using BF = lib::math::bayesian<F>;
        using BPF = lib::threadpool::bayesian<F>;
        BF mf(F(2), F(3)); mf.update(4, F(2));
        lib::math::mcmcconfig<F> cf;
        cf.n_iter = 500; cf.burn_in = 50; cf.thin = 10; cf.sigma = F(0.6); cf.seed = 7;
        BPF pf(mf, cf, 2, 2, 2024);
        THROWS(pf.axis(0));
        pf.run_chains(std::vector<F>{F(0)});
        const auto s = pf.summarize();
        CHECK(s.n_rows > 0 && s.theta.size() == s.n_rows);
        CHECK(std::isfinite(s.mean_mc) && std::isfinite(s.rhat) && std::isfinite(s.mcse_lambda));
        SAME(s.mcse_lambda, pf.mcse(), "float: summary mcse_lambda");
        SAME(s.mean_closed, mf.mean(), "float: summary mean_closed");
        CHECK(pf.n_chains() == 2 && pf.mcse_lambda() == pf.mcse());
    }

    return tst::done("bayesian_par.h (golden)");
}
