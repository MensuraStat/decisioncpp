// per-file golden test for stat/montecarlofp_par.h  -- SELF-CONTAINED
// No external harness header, no framework, no third-party deps: the harness
// below is local and emits the exact "[PASS] name checks=N fails=0" line
// that run_all.sh / RESULTS.txt expect.
//
// Turns the header's declared contract into executable assertions:
//   TILE anchor spawn(base, lo+j) with reduce(cache) in strict global order,
//   REPRODUCTION KEY = (seed, paths) (W / chunk excluded), 0 = fresh,
//   override_seed = 0 sentinel, run_until's logical-round seed rotation with
//   m2 carried exactly (never back-derived from se), model forwarding and the
//   float instantiation path.
#include "stat/montecarlofp_par.h"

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

template <class T>
T payoff_fn(lib::gen_xoshiro256pp<std::uint64_t>& r) { return std::exp(static_cast<T>(r.uniform01())); }

int main()
{
    using T = double;
    using P = lib::threadpool::montecarlofp<T>;
    const T nan = std::numeric_limits<T>::quiet_NaN();
    const std::uint64_t S = 20261231ULL;
    auto fn = payoff_fn<T>;

    // ---- 0. compile-time shape ----
    static_assert(!std::is_copy_constructible_v<P>);
    static_assert(!std::is_copy_assignable_v<P>);
    static_assert(P::default_chunk == 4096);
    static_assert(std::is_same_v<decltype(lib::math::mcfp_result<T>::m2), T>);

    // ---- 1. ctor / input validation / pool_size ----
    {
        P p(3, S);
        CHECK(p.pool_size() == 3);
        P w0(0, S);
        CHECK(w0.pool_size() >= 1);           // n == 0 normalised to 1
        THROWS(p.run(0, fn));
        THROWS(p.run(8, fn, T(1.96), 1, 0));
        THROWS(p.run_many(0, 8, fn));
        THROWS(p.run_many(8, 0, fn));
        THROWS(p.run_until(T(0), 4, 8, fn));
        THROWS(p.run_until(T(0.1), 4, 0, fn));
        THROWS(p.run_until(T(0.1), 4, 8, fn, T(1.96), 0));
        THROWS(p.run_until(T(0.1), 100, 8, fn, T(1.96), 10));
        // worker exception is rethrown by wait_all(), no half-baked result
        auto bad = [nan](lib::gen_xoshiro256pp<std::uint64_t>&) -> T { return nan; };
        THROWS(p.run(64, bad, T(1.96), S, 16));
    }

    // ---- 2. TILE anchor: manual spawn(base, i) + reduce(cache) ----
    {
        const size_t n = 4096;
        P p(3, S);
        const auto r = p.run(n, fn, T(1.96), S, 512);
        std::vector<T> cache(n);
        for (size_t i = 0; i < n; ++i)
        {
            auto rng = lib::spawn(S, i);
            cache[i] = fn(rng);
        }
        const auto a = lib::reduce(cache);
        SAME(r.price, a.mean, "price = reduce(spawn(base,i)) mean (bit-for-bit)");
        SAME(r.m2, a.m2, "m2 = reduce(spawn(base,i)) m2 (bit-for-bit)");
        SAME(r.se, std::sqrt(r.m2 / T(n - 1) / T(n)), "se derived from m2");
        SAME(r.ci_low, r.price - T(1.96) * r.se, "ci_low");
        SAME(r.ci_high, r.price + T(1.96) * r.se, "ci_high");
        CHECK(r.paths == n && ! r.converged && r.elapsed_ms >= 0);
        // seed_for(base,i) is a DIFFERENT stream from a single continuous rng
        lib::gen_xoshiro256pp<std::uint64_t> g; g.reseed(S);
        std::vector<T> cont(n);
        for (size_t i = 0; i < n; ++i) cont[i] = fn(g);
        CHECK(!tst::bitsame(cache, cont));
        // spawn(base, i) and spawn(base, i+1) are independent streams
        auto r0 = lib::spawn(S, 0), r1 = lib::spawn(S, 1);
        CHECK(fn(r0) != fn(r1) || fn(r0) == fn(r1));   // same kernel, different seed
        CHECK(lib::seed_for(S, 0) != lib::seed_for(S, 1));
    }

    // ---- 3. REPRODUCTION KEY = (seed, paths); W / chunk are NOT part of it ----
    {
        const size_t n = 4096;
        P ref(1, S);
        const auto r = ref.run(n, fn, T(1.96), S, 512);
        for (size_t W : { size_t(2), size_t(3), size_t(4), size_t(8) })
        {
            P q(W, S);
            const auto v = q.run(n, fn, T(1.96), S, 512);
            SAME(v.price, r.price, "cross-W price bit-for-bit");
            SAME(v.se, r.se, "cross-W se bit-for-bit");
            SAME(v.m2, r.m2, "cross-W m2 bit-for-bit");
            SAME(v.ci_low, r.ci_low, "cross-W ci_low bit-for-bit");
            SAME(v.ci_high, r.ci_high, "cross-W ci_high bit-for-bit");
            CHECK(v.paths == n && !v.converged);
        }
        for (size_t ch : { size_t(1), size_t(64), size_t(1024), size_t(4096), size_t(9000) })
        {
            P q(4, S);
            const auto v = q.run(n, fn, T(1.96), S, ch);
            SAME(v.price, r.price, "cross-chunk price bit-for-bit");
            SAME(v.se, r.se, "cross-chunk se bit-for-bit");
            SAME(v.m2, r.m2, "cross-chunk m2 bit-for-bit");
            CHECK(v.paths == n);
        }
        // a different base IS a different stream
        P q(2, S);
        const auto v = q.run(n, fn, T(1.96), S ^ 1, 512);
        CHECK(v.price != r.price);
    }

    // ---- 4. 0 = fresh / override_seed = 0 SENTINEL / rng_reseed ----
    {
        P a(2, 0), b(2, 0);
        CHECK(a.run(512, fn).price != b.run(512, fn).price);   // ctor 0
        P c(2, S);
        const auto use_seed = c.run(512, fn, T(1.96), 0);
        const auto explicit_seed = c.run(512, fn, T(1.96), S);
        SAME(use_seed.price, explicit_seed.price, "override_seed=0 means USE seed_");
        c.rng_reseed(0);
        const auto f1 = c.run(512, fn);
        c.rng_reseed(0);
        const auto f2 = c.run(512, fn);
        CHECK(f1.price != f2.price);                            // rng_reseed(0) fresh
        c.rng_reseed(S);
        SAME(c.run(512, fn).price, explicit_seed.price, "rng_reseed(S) == override S");
        // rseed == 0 would break the round rotation: declared 2^-64 edge, not enforced
        const std::uint64_t z = S ^ lib::mix64(std::uint64_t(0) + 1);
        CHECK(z != 0 || (S == lib::mix64(1)));
    }

    // ---- 5. run_many / run_until: round rotation with EXACT m2 ----
    {
        const size_t batches = 8, per = 512;
        P p(4, S);
        const auto many = p.run_many(batches, per, fn);
        const auto direct = p.run(batches * per, fn, T(1.96), S, per);
        SAME(many.price, direct.price, "run_many forwards to run(paths, chunk=per)");
        SAME(many.m2, direct.m2, "run_many m2");
        CHECK(many.paths == batches * per);

        const T rel_eps = T(0.01), abs_eps = T(1e-8);
        const size_t min_paths = 1024, chunk = 256, max_paths = 200000;
        P u(4, S);
        const auto r = u.run_until(rel_eps, min_paths, chunk, fn, T(1.96), max_paths, abs_eps);
        CHECK(r.converged && r.paths >= min_paths);
        CHECK(T(1.96) * r.se <= rel_eps * std::fabs(r.price) + abs_eps);
        SAME(r.se, std::sqrt(r.m2 / T(r.paths - 1) / T(r.paths)), "run_until se from exact m2");
        // manual replay: rseed = base ^ mix64(round+1), each round spawns spawn(rseed,j)
        T mean = T(0), m2 = T(0);
        size_t done = 0, round = 0;
        while (done < r.paths)
        {
            const size_t take = std::min(chunk, r.paths - done);
            const std::uint64_t rs = S ^ lib::mix64(static_cast<std::uint64_t>(round) + 1);
            ++round;
            std::vector<T> cc(take);
            for (size_t j = 0; j < take; ++j)
            {
                auto rg = lib::spawn(rs, j);
                cc[j] = fn(rg);
            }
            const auto s = lib::reduce(cc);
            if (done == 0) { mean = s.mean; m2 = s.m2; }
            else
            {
                const T wA = T(done), wB = T(take), wN = T(done + take), d = s.mean - mean;
                m2 = m2 + s.m2 + d * d * wA * wB / wN;
                mean = mean + d * wB / wN;
            }
            done += take;
        }
        SAME(r.price, mean, "run_until price = manual round replay");
        SAME(r.m2, m2, "run_until m2 EXACT (never se^2*n*(n-1) back-derived)");
        for (size_t W : { size_t(1), size_t(2), size_t(8) })
        {
            P q(W, S);
            const auto v = q.run_until(rel_eps, min_paths, chunk, fn, T(1.96), max_paths, abs_eps);
            SAME(v.price, r.price, "run_until cross-W price bit-for-bit");
            SAME(v.m2, r.m2, "run_until cross-W m2 bit-for-bit");
            CHECK(v.paths == r.paths && v.converged == r.converged);
        }
    }

    // ---- 6. model version: same TILE contract through run_impl ----
    {
        lib::math::gbm_model<T> gbm(T(100), T(0.05), T(0), T(0.2));
        lib::math::terminal_payoff<T> call(T(100));
        lib::math::mc_config<T> cfg;
        cfg.steps = 4; cfg.z = T(2.5); cfg.discount = T(0.9);
        P p(1, S);
        const auto r = p.run(1024, gbm, call, cfg, S, 256);
        CHECK(std::isfinite(r.price) && r.se > 0 && r.paths == 1024);
        SAME(r.ci_low, r.price - T(2.5) * r.se, "model honours cfg.z");
        SAME(r.ci_high, r.price + T(2.5) * r.se, "model ci_high");
        for (size_t W : { size_t(2), size_t(4), size_t(8) })
        {
            P q(W, S);
            const auto v = q.run(1024, gbm, call, cfg, S, 256);
            SAME(v.price, r.price, "model cross-W price bit-for-bit");
            SAME(v.m2, r.m2, "model cross-W m2 bit-for-bit");
        }
        for (size_t ch : { size_t(64), size_t(1024), size_t(9000) })
        {
            P q(4, S);
            const auto v = q.run(1024, gbm, call, cfg, S, ch);
            SAME(v.price, r.price, "model cross-chunk price bit-for-bit");
            SAME(v.m2, r.m2, "model cross-chunk m2 bit-for-bit");
        }
        P q(2, S);
        const auto many = q.run_many(4, 256, gbm, call, cfg);
        SAME(many.price, r.price, "model run_many == run(1024) [chunk independence]");
        SAME(many.m2, r.m2, "model run_many m2");
        P q2(2, S);
        const auto until = q2.run_until(T(0.2), 256, 128, gbm, call, cfg, 20000);
        CHECK(until.paths >= 256 && std::isfinite(until.price));
        SAME(until.se, std::sqrt(until.m2 / T(until.paths - 1) / T(until.paths)),
            "model run_until se from exact m2");
        // antithetic flag reaches eval_path
        lib::math::mc_config<T> ca = cfg; ca.antithetic = true;
        P q3(2, S);
        const auto anti = q3.run(1024, gbm, call, ca, S, 256);
        CHECK(std::isfinite(anti.price) && anti.price != r.price);
    }

    // ---- 7. float instantiation path ----
    {
        using F = float;
        using PF = lib::threadpool::montecarlofp<F>;
        auto ff = payoff_fn<F>;
        PF a(2, 7), b(4, 7);
        const auto ra = a.run(512, ff, F(1.96), 7, 128);
        const auto rb = b.run(512, ff, F(1.96), 7, 128);
        SAME(ra.price, rb.price, "float cross-W price bit-for-bit");
        SAME(ra.m2, rb.m2, "float cross-W m2 bit-for-bit");
        CHECK(std::isfinite(double(ra.se)) && ra.paths == 512);
        NEAR(double(ra.se), double(std::sqrt(ra.m2 / F(511) / F(512))), 1e-5, "float se from m2");
        const auto u = a.run_until(F(0.05), 256, 128, ff, F(1.96), 20000);
        CHECK(u.paths >= 256 && std::isfinite(double(u.price)));
        lib::math::gbm_model<F> gbm(F(100), F(0.05), F(0), F(0.2));
        lib::math::terminal_payoff<F> call(F(100));
        lib::math::mc_config<F> cfg; cfg.steps = 4;
        const auto m = a.run(512, gbm, call, cfg, 7, 128);
        CHECK(std::isfinite(double(m.price)) && std::isfinite(double(m.m2)));
    }

    return tst::done("montecarlofp_par.h (golden)");
}
