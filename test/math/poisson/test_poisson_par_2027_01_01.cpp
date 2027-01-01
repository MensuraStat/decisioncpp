// per-file golden test for stat/poisson_par.h  -- SELF-CONTAINED
// No external harness header, no framework, no third-party deps: the harness
// below is local and emits the exact "[PASS] name checks=N fails=0" line
// that run_all.sh / RESULTS.txt expect.
//
// Turns the @note contracts into executable assertions:
//   TILE anchor spawn(base_seed, g) with out_data[g] at the GLOBAL index,
//   REPRODUCTION KEY = (seed, total_count) (W / chunk excluded), 0 = fresh,
//   the lambda/flat_ ownership state machine (get_result throws on mismatch,
//   pair_result is the explicit opt-in), result forwarding, and float path.
#include "stat/poisson_par.h"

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

int main()
{
    using T = double;
    using P = lib::threadpool::poisson_distribution<T>;
    using SD = lib::math::poisson_distribution<T>;
    const std::uint64_t S = 20261231ULL;

    // ---- 0. compile-time shape ----
    static_assert(!std::is_copy_constructible_v<P>);
    static_assert(!std::is_copy_assignable_v<P>);
    static_assert(std::is_same_v<decltype(std::declval<const P&>().get_all_ref()),
        std::span<const T>>);

    // ---- 1. TILE anchor: manual spawn(base_seed, g) reconstruction ----
    {
        const size_t n = 2048;
        const T lam = T(7);
        P p(3);
        const auto v = p.generate(lam, n, S, 256);
        CHECK(v.size() == n);
        SD pois(lam);
        std::vector<T> manual(n);
        for (size_t g = 0; g < n; ++g)
        {
            auto rng = lib::spawn(S, g);              // seed_for(base, i) = base ^ mix64(i+1)
            manual[g] = static_cast<T>(pois.sample(rng));
        }
        BIT_SAME(v, manual, "generate = per-GLOBAL-index spawn(base,i) (bit-for-bit)");
        // a single continuous stream is a DIFFERENT key
        std::vector<T> cont(n);
        lib::gen_xoshiro256pp<std::uint64_t> g; g.reseed(S);
        for (size_t i = 0; i < n; ++i) cont[i] = static_cast<T>(pois.sample(g));
        CHECK(!tst::bitsame(v, cont));
        CHECK(lib::seed_for(S, 0) != lib::seed_for(S, 1));
        bool nonneg = true;
        for (T z : v) if (!std::isfinite(z) || z < T(0)) nonneg = false;
        CHECK(nonneg);
        // get_all_ref / size / empty / operator[] / iterators
        CHECK(p.get_all_ref().size() == n && p.size() == n && !p.empty());
        BIT_SAME(std::vector<T>(p.get_all_ref().begin(), p.get_all_ref().end()), v,
            "get_all_ref borrows flat_");
        SAME(p[0], v[0], "operator[]");
        CHECK(std::distance(p.begin(), p.end()) == static_cast<std::ptrdiff_t>(n));
    }

    // ---- 2. REPRODUCTION KEY = (seed, total_count); W / chunk excluded ----
    {
        const size_t n = 2048;
        const T lam = T(7);
        P ref(1);
        const auto r = ref.generate(lam, n, S, 256);
        for (size_t W : { size_t(2), size_t(3), size_t(4), size_t(8) })
        {
            P q(W);
            const auto v = q.generate(lam, n, S, 256);
            BIT_SAME(r, v, "cross-W bit-for-bit");
        }
        for (size_t ch : { size_t(1), size_t(64), size_t(1024), size_t(4096), size_t(9000) })
        {
            P q(4);
            const auto v = q.generate(lam, n, S, ch);
            BIT_SAME(r, v, "cross-chunk bit-for-bit");
        }
        // different seed IS a different stream
        P q(2);
        CHECK(!tst::bitsame(r, q.generate(lam, n, S ^ 1, 256)));
        // 0 = fresh lib::seed()
        P a(2), b(2);
        CHECK(!tst::bitsame(a.generate(lam, 256, 0, 64), b.generate(lam, 256, 0, 64)));
        // total_count = 0 -> empty flat_, no throw
        P c(2);
        const auto z = c.generate(lam, 0, S, 64);
        CHECK(z.empty() && c.empty() && c.size() == 0);
        THROWS(c.get_result());
    }

    // ---- 3. result forwarding: same distribution over the flat_ counts ----
    {
        const T lam = T(7);
        const size_t n = 512;
        P p(4);
        p.generate(lam, n, S, 128);
        const auto r = p.get_result();
        SAME(r.lambda(), lam, "result lambda");
        CHECK(r.size() == n && !r.empty());
        BIT_SAME(std::vector<T>(r.get_all_ref().begin(), r.get_all_ref().end()),
            std::vector<T>(p.get_all_ref().begin(), p.get_all_ref().end()),
            "result borrows the same flat_");
        SD d(lam);
        const auto counts = r.counts();
        CHECK(counts.size() == n);
        for (size_t k : { size_t(0), size_t(3), size_t(7), size_t(20) })
        {
            SAME(r.pmf(k), d.pmf(k), "pmf forwarded bit-for-bit");
            SAME(r.log_pdf(k), d.log_pdf(k), "log_pdf forwarded bit-for-bit");
            SAME(r.cdf(k), d.cdf(k), "cdf forwarded bit-for-bit");
            SAME(r.log_cdf(k), d.log_cdf(k), "log_cdf forwarded bit-for-bit");
            SAME(r.log_sf(k), d.log_sf(k), "log_sf forwarded bit-for-bit");
            SAME(r.pmf(k), std::exp(r.log_pdf(k)), "pmf = exp(log_pdf)");
            CHECK(std::exp(r.log_cdf(k)) + std::exp(r.log_sf(k)) == T(1) ||
                  std::fabs(std::exp(r.log_cdf(k)) + std::exp(r.log_sf(k)) - T(1)) < T(1e-14));
        }
        SAME(r.log_likelihood(), d.log_likelihood(counts), "log_likelihood on counts");
        SAME(r.score(), d.score(counts), "score on counts");
        SAME(r.score_log_lambda(), d.score_log_lambda(counts), "score_log_lambda");
        SAME(r.aic(), d.aic(counts, 1), "aic");
        SAME(r.aic(3), d.aic(counts, 3), "aic(params)");
        SAME(r.bic(), d.bic(counts, counts.size(), 1), "bic uses s_.size() as n");
        SAME(r.bic(2), d.bic(counts, counts.size(), 2), "bic(params)");
        // model() fits the flat_ via welford mean (NOT the generating lambda)
        const auto mo = r.model();
        CHECK(std::isfinite(mo.lambda()) && mo.fitted_n() == n);
        lib::math::welford<T> w;
        w.incoming(std::vector<T>(p.get_all_ref().begin(), p.get_all_ref().end()));
        SAME(mo.lambda(), w.mean_result(), "model().lambda = welford mean of samples (bit-for-bit)");
        CHECK(std::isfinite(mo.std_error_lambda()) && std::isfinite(mo.wald_hi()));
    }

    // ---- 4. ownership state machine: generate / submit / get_result / pair_result ----
    {
        P q(2);
        // fresh: no internally generated flat_
        THROWS(q.get_result());
        q.generate(T(7), 512, S, 128);
        const auto before = std::vector<T>(q.get_all_ref().begin(), q.get_all_ref().end());
        SAME(q.get_result().lambda(), T(7), "generate -> get_result OK");

        // submit(λ, external): writes CALLER memory, flat_ untouched, λ updated
        std::vector<T> ext(256);
        q.submit(T(3), std::span<T>(ext.data(), ext.size()), 77, 64);
        BIT_SAME(std::vector<T>(q.get_all_ref().begin(), q.get_all_ref().end()), before,
            "external submit does NOT change flat_");
        bool filled = false;
        for (T z : ext) if (z != T(0)) filled = true;
        CHECK(filled);
        THROWS(q.get_result());      // λ / flat_ mismatch is observable
        const auto pr = q.pair_result(T(3));
        SAME(pr.lambda(), T(3), "pair_result is the explicit opt-in");
        CHECK(pr.size() == 512);
        SAME(pr.log_pdf(0), -T(3), "pair_result uses the chosen λ");
        SAME(pr.get_all_ref()[0], before[0], "pair_result borrows the OLD flat_");

        // re-generate restores a consistent pair
        q.generate(T(7), 512, S, 128);
        SAME(q.get_result().lambda(), T(7), "re-generate heals the mismatch");
        BIT_SAME(std::vector<T>(q.get_all_ref().begin(), q.get_all_ref().end()), before,
            "re-generate same seed bit-for-bit");

        // internal submit (targeting flat_) selects the "owned" branch
        P q2(2);
        q2.generate(T(7), 128, S, 32);
        const auto r2 = q2.get_result();
        SAME(r2.lambda(), T(7), "internal submit keeps the pair consistent");
        // pure submit never called generate -> flat_ empty
        P fresh(2);
        std::vector<T> e2(64);
        fresh.submit(T(5), std::span<T>(e2.data(), e2.size()), 9, 16);
        CHECK(fresh.get_all_ref().empty());
        THROWS(fresh.get_result());
        // empty span is an early return, does not disturb state
        P q3(2);
        q3.generate(T(7), 64, S, 16);
        q3.submit(T(9), std::span<T>());
        SAME(q3.get_result().lambda(), T(7), "empty span early-return leaves state alone");
    }

    // ---- 5. input validation ----
    {
        P p(2);
        std::vector<T> ext(64);
        THROWS(p.generate(T(0), 8, S, 16));
        THROWS(p.generate(T(-1), 8, S, 16));
        THROWS(p.generate(std::numeric_limits<T>::infinity(), 8, S, 16));
        THROWS(p.generate(T(7), 8, S, 0));
        THROWS(p.submit(T(0), std::span<T>(ext.data(), ext.size()), S, 16));
        THROWS(p.submit(T(7), std::span<T>(ext.data(), ext.size()), S, 0));
        // zero-size span: early return, no throw
        p.submit(T(7), std::span<T>());
    }

    // ---- 6. float instantiation path ----
    {
        using F = float;
        using PF = lib::threadpool::poisson_distribution<F>;
        using SF = lib::math::poisson_distribution<F>;
        PF a(2), b(4), c(3);
        const auto x = a.generate(F(7), 512, 99, 128);
        const auto y = b.generate(F(7), 512, 99, 128);
        const auto z = c.generate(F(7), 512, 99, 512);   // different chunk
        BIT_SAME(x, y, "float cross-W bit-for-bit");
        BIT_SAME(x, z, "float cross-chunk bit-for-bit");
        CHECK(x.size() == 512);
        const auto r = a.get_result();
        SAME(r.lambda(), F(7), "float result lambda");
        CHECK(std::isfinite(double(r.pmf(3))) && std::isfinite(double(r.log_likelihood())));
        CHECK(std::isfinite(double(r.score())) && std::isfinite(double(r.bic())));
        SF d(F(7));
        SAME(r.log_pdf(3), d.log_pdf(3), "float forwarding");
        const auto mo = r.model();
        CHECK(std::isfinite(double(mo.lambda())) && mo.fitted_n() == 512);
    }

    return tst::done("poisson_par.h (golden)");
}
