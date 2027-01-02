// per-file golden test for stat/glm_regression_par.h  -- SELF-CONTAINED
// No external harness header, no framework, no third-party deps: the harness
// below is local and emits the exact "[PASS] name checks=N fails=0" line
// that run_all.sh / RESULTS.txt expect.
//
// Turns the @note contract into executable assertions:
//   [0] pre-run state, fit() forwarding, exception contract
//   [1] run(): reproduction key (seed, B) independent of pool size W,
//       borrowed get_all_ref, full() == math-layer fit
//   [2] result statistics: beta/replicates/failed/valid_count/sd/se/mcse/
//       bias/ci/basic_ci, all computed on the VALID (non-NaN) subset
//   [3] argument-free log_likelihood / aic / bic / pseudo_r2 forwarding,
//       gaussian aligned with OLS (guards the -(n-p)/2 collapse on the par side)
//   [4] self-owning result outlives the executor
//   [5] generate() / fit_bootstrap() entry points
//   [6] poisson / binomial families and NaN replicate accounting
//   [7] float path
#include "stat/glm_regression_par.h"
#include "stat/linear_regression.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <limits>
#include <memory>
#include <span>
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
using P = lib::threadpool::glm_regression<T>;
using G = lib::math::glm_regression<T>;
using O = lib::math::ols_regression<T>;
using K = lib::math::glm_kind;
using M = lib::math::matrix<T>;

static constexpr std::size_t N = 8, PCOLS = 2, B = 24;
static constexpr std::uint64_t SEED = 77;

static M make_X()
{
    M X(N, PCOLS);
    for (std::size_t i = 0; i < N; ++i)
    {
        X(i, 0) = T(1);
        X(i, 1) = T(i) * T(0.5) - T(1.75);
    }
    return X;
}

static std::vector<T> make_y()
{
    static const T noise[N] = { T(1.3), T(-0.8), T(2.1), T(-1.6),
                               T(0.5), T(2.4), T(-1.1), T(0.7) };
    const M X = make_X();
    std::vector<T> y(N);
    for (std::size_t i = 0; i < N; ++i)
        y[i] = T(2) + T(0.9) * X(i, 1) + noise[i];
    return y;
}

static bool all_finite(const std::vector<T>& v)
{
    for (T x : v) if (!std::isfinite(x)) return false;
    return !v.empty();
}

int main()
{
    const M X = make_X();
    const std::vector<T> y = make_y();

    // ---------------------------------------------------------------- [0]
    {
        P q(2);
        CHECK(q.get_all_ref().empty());
        CHECK(q.full().beta.empty());
        THROWS(q.get_result());                       // before run()
        const auto pr0 = q.fit(X, y, K::gaussian);
        const auto pr1 = G::fit(X, y, K::gaussian);
        BIT_SAME(pr0.beta, pr1.beta, "par::fit forwards to math::fit");
        NEAR(pr0.deviance, pr1.deviance, T(1e-15), "par::fit deviance");

        THROWS(q.run(M(0, PCOLS), std::vector<T>{}, B, K::gaussian, SEED));
        THROWS(q.run(M(N, 0), y, B, K::gaussian, SEED));
        THROWS(q.run(X, std::vector<T>(N - 1), B, K::gaussian, SEED));
        THROWS(q.run(X, y, 0, K::gaussian, SEED));
        std::vector<T> bad(B * PCOLS + 1, T(0));
        THROWS(q.fit_bootstrap(X, y, std::span<T>(bad), K::gaussian, SEED));
    }

    // ---------------------------------------------------------------- [1]
    P q(2);
    const auto v = q.run(X, y, B, K::gaussian, SEED);
    CHECK(v.size() == B * PCOLS);
    CHECK(q.get_all_ref().size() == B * PCOLS);
    CHECK(q.get_all_ref().data() != v.data());       // borrowed view vs returned copy
    BIT_SAME(std::vector<T>(q.get_all_ref().begin(), q.get_all_ref().end()), v,
        "get_all_ref borrows flat_");

    const auto full = q.full();
    const auto math_full = G::fit(X, y, K::gaussian);
    BIT_SAME(full.beta, math_full.beta, "full() == math-layer fit");
    NEAR(full.deviance, math_full.deviance, T(1e-15), "full() deviance");
    CHECK(full.kind == K::gaussian && full.est_dispersion && full.converged);

    // reproduction key = (seed, B); pool size W is scheduling-only
    P q2(4);
    const auto v2 = q2.run(X, y, B, K::gaussian, SEED);
    BIT_SAME(v, v2, "cross-W bit-for-bit (seed, B)");
    P q3(2);
    const auto v3 = q3.run(X, y, B, K::gaussian, SEED + 1);
    CHECK(v != v3);                                   // different seed -> different draws

    // ---------------------------------------------------------------- [2]
    {
        const auto r = q.get_result();
        SAME(r.B(), B, "result B()");
        SAME(r.p(), PCOLS, "result p()");
        CHECK(r.alpha() == T(0.05));
        SAME(r.size(), B * PCOLS, "result size()");
        CHECK(!r.empty());
        BIT_SAME(r.beta(), full.beta, "result beta()");
        BIT_SAME(r.beta_hat(), full.beta, "result beta_hat()");
        SAME(r.beta(0), full.beta[0], "result beta(j)");
        CHECK(r.failed() == 0);                       // gaussian replicates all valid
        const auto vc = r.valid_count();
        CHECK(vc.size() == PCOLS);
        for (auto c : vc) SAME(c, B, "valid_count = B when nothing failed");

        const auto sd = r.sd(), se = r.se(), mcse = r.mcse(), bias = r.bias();
        BIT_SAME(sd, se, "se() is an alias of sd()");
        CHECK(all_finite(sd) && all_finite(mcse) && all_finite(bias));
        for (std::size_t j = 0; j < PCOLS; ++j)
            NEAR(mcse[j], sd[j] / std::sqrt(T(B)), T(1e-14), "mcse = sd/sqrt(B_valid)");

        const auto ci = r.ci(), bci = r.basic_ci();
        CHECK(ci.size() == PCOLS && bci.size() == PCOLS);
        for (std::size_t j = 0; j < PCOLS; ++j)
        {
            CHECK(ci[j].first <= ci[j].second);
            NEAR(bci[j].first, T(2) * full.beta[j] - ci[j].second, T(1e-14),
                "basic_ci lower");
            NEAR(bci[j].second, T(2) * full.beta[j] - ci[j].first, T(1e-14),
                "basic_ci upper");
        }

        const auto rep = r.replicates();
        CHECK(rep.size() == PCOLS);
        for (std::size_t j = 0; j < PCOLS; ++j)
        {
            BIT_SAME(rep[j], r.replicates(j), "replicates(j) column view");
            CHECK(rep[j].size() == B);
            // clean subset -> sd and bias recomputed with the same Welford pass
            std::vector<T> clean;
            for (T x : rep[j]) if (std::isfinite(x)) clean.push_back(x);
            T m = T(0), m2 = T(0);
            for (std::size_t i = 0; i < clean.size(); ++i)
            {
                const T d = clean[i] - m;
                m += d / T(i + 1);
                m2 += d * (clean[i] - m);
            }
            NEAR(sd[j], std::sqrt(m2 / T(clean.size() - 1)), T(1e-14), "sd from replicates");
            NEAR(bias[j], m - full.beta[j], T(1e-14), "bias from replicates");
        }
    }

    // ---------------------------------------------------------------- [3]
    {
        const auto r = q.get_result();
        const G g(full);
        const O o(O::fit(X, y));
        NEAR(r.log_likelihood(), g.log_likelihood(), T(1e-15), "result ll == math ll");
        NEAR(r.aic(), g.aic(), T(1e-15), "result aic == math aic");
        NEAR(r.bic(), g.bic(), T(1e-15), "result bic == math bic");
        NEAR(r.pseudo_r2(), g.pseudo_r2(), T(1e-15), "result pseudo_r2");
        NEAR(r.log_likelihood(), o.log_likelihood(y), T(1e-12) *
            (T(1) + std::fabs(o.log_likelihood(y))), "par gaussian ll == OLS ll");
        NEAR(r.aic(), o.aic(y), T(1e-12) * (T(1) + std::fabs(o.aic(y))),
            "par gaussian aic == OLS aic");
        CHECK(r.log_likelihood() != -T(N - PCOLS) / T(2));  // no constant collapse
        BIT_SAME(r.predict(X), g.predict(X), "result predict forwards");
        BIT_SAME(r.predict_response(X), g.predict_response(X), "result predict_response forwards");
        NEAR(r.model().log_likelihood(), r.log_likelihood(), T(1e-15), "result model()");
        BIT_SAME(r.fit().beta, full.beta, "result fit() snapshot");
        BIT_SAME(std::vector<T>(r.get_all().begin(), r.get_all().end()), v,
            "result get_all() owns a snapshot");
        CHECK(r.begin() + r.size() == r.end());
    }

    // ---------------------------------------------------------------- [4]
    {
        std::unique_ptr<P> heap = std::make_unique<P>(2);
        heap->run(X, y, B, K::gaussian, SEED);
        const auto r = heap->get_result();
        const auto ll_before = r.log_likelihood();
        const auto sd_before = r.sd();
        heap.reset();                                  // executor destroyed
        CHECK(r.B() == B && r.size() == B * PCOLS);
        CHECK(all_finite(sd_before));
        CHECK(std::isfinite(r.log_likelihood()) && r.log_likelihood() == ll_before);
        CHECK(all_finite(r.mcse()) && all_finite(r.bias()));
    }

    // ---------------------------------------------------------------- [5]
    {
        P q4(2);
        const auto g4 = q4.generate(X, y, B, K::gaussian, SEED);
        BIT_SAME(g4, v, "generate() == run()");
        std::vector<T> out(B * PCOLS, T(-999));
        q4.fit_bootstrap(X, y, std::span<T>(out), K::gaussian, SEED);
        BIT_SAME(out, v, "fit_bootstrap writes B*p flat beta");
    }

    // ---------------------------------------------------------------- [6]
    {
        const std::vector<T> yp{ T(1), T(0), T(2), T(1), T(3), T(0), T(2), T(1) };
        P qp(2);
        qp.run(X, yp, B, K::poisson, SEED);
        const auto rp = qp.get_result();
        CHECK(rp.fit().kind == K::poisson);
        CHECK(!rp.fit().est_dispersion);
        NEAR(rp.log_likelihood(), -rp.fit().deviance / T(2), T(1e-15),
            "poisson relative ll on par result");
        CHECK(rp.replicates().size() == PCOLS);
        CHECK(rp.failed() <= B * PCOLS);
        const auto sd = rp.sd();
        for (std::size_t j = 0; j < PCOLS; ++j)
            CHECK(std::isfinite(sd[j]) || std::isnan(sd[j]));

        const std::vector<T> yb{ T(0), T(0), T(1), T(0), T(1), T(1), T(1), T(0) };
        P qb(2);
        qb.run(X, yb, B, K::binomial, SEED);
        const auto rb = qb.get_result();
        CHECK(rb.fit().kind == K::binomial);
        NEAR(rb.log_likelihood(), -rb.fit().deviance / T(2), T(1e-15),
            "binomial relative ll on par result");
        const auto mu = rb.predict_response(X);
        for (T m : mu) CHECK(m > T(0) && m < T(1));
    }

    // ---------------------------------------------------------------- [7]
    {
        using F = float;
        using PF = lib::threadpool::glm_regression<F>;
        lib::math::matrix<F> Xf(N, PCOLS);
        std::vector<F> yf(N);
        for (std::size_t i = 0; i < N; ++i)
        {
            Xf(i, 0) = F(1);
            Xf(i, 1) = F(i) * F(0.5) - F(1.75);
            yf[i] = F(2) + F(0.9) * Xf(i, 1) + F(0.5) * F(i % 3);
        }
        PF qf(2);
        const auto vf = qf.run(Xf, yf, 16, K::gaussian, 99);
        CHECK(vf.size() == 16 * PCOLS);
        const auto rf = qf.get_result();
        SAME(rf.B(), std::size_t(16), "float result B()");
        CHECK(std::isfinite(double(rf.log_likelihood())));
        CHECK(std::isfinite(double(rf.aic())) && std::isfinite(double(rf.bic())));
        CHECK(all_finite(std::vector<T>(rf.get_all().begin(), rf.get_all().end()))
            || rf.failed() > 0);
    }

    return tst::done("glm_regression_par.h (golden)");
}
