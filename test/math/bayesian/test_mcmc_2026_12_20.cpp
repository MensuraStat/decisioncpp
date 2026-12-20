// mcmc_test.cpp — self-contained test for mcmc.h
// Build: g++ -std=c++20 -O2 -Wall -Wextra -Wpedantic -I. mcmc_test.cpp -o t && ./t
// No third-party deps. Independent ref:: baselines are deliberately written
// without calling any lib::math:: diagnostic function.

#include "stat/mcmc.h"

#include <cstdio>
#include <cstdint>
#include <vector>
#include <span>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <functional>
#include <string>

using T = long double;

static int g_checks = 0;
static int g_fails = 0;

#define CHECK(cond)                                                            \
    do {                                                                       \
        ++g_checks;                                                            \
        if (!(cond)) {                                                         \
            ++g_fails;                                                         \
            std::printf("FAIL  %s:%d  %s\n", __FILE__, __LINE__, #cond);      \
        }                                                                      \
    } while (0)

#define CHECK_THROWS(expr, Ex)                                                 \
    do {                                                                       \
        ++g_checks;                                                            \
        bool caught = false;                                                   \
        try { expr; } catch (const Ex&) { caught = true; } catch (...) {}       \
        if (!caught) {                                                         \
            ++g_fails;                                                         \
            std::printf("FAIL  %s:%d  expected " #Ex " from " #expr "\n",     \
                __FILE__, __LINE__);                                           \
        }                                                                      \
    } while (0)

static bool bit_equal(const std::vector<T>& a, const std::vector<T>& b)
{
    if (a.size() != b.size()) { return false; }
    for (size_t i = 0; i < a.size(); ++i)
    {
        if (a[i] != b[i]) { return false; }   // NaN-free here; exact compare
    }
    return true;
}

static bool approx(T a, T b, T tol) { return std::abs(a - b) <= tol; }

static T gaussian_logpi(const std::vector<T>& z)
{
    return -T(0.5) * z[0] * z[0];            // pi(x) = N(0, 1)
}

// ---------------------------------------------------------------------------
// Independent serial baselines. These must not call lib::math:: diagnostics.
// ---------------------------------------------------------------------------
namespace ref
{
    T mean(const std::vector<T>& v)
    {
        if (v.empty()) { return T(0); }
        T s = T(0);
        for (T x : v) { s += x; }
        return s / T(v.size());
    }

    T variance(const std::vector<T>& v)       // unbiased, /(n-1)
    {
        const size_t n = v.size();
        if (n < 2) { return T(0); }
        const T m = mean(v);
        T s = T(0);
        for (T x : v) { s += (x - m) * (x - m); }
        return s / T(n - 1);
    }

    T autocov(const std::vector<T>& v, size_t lag)   // biased, /n
    {
        const size_t n = v.size();
        if (lag >= n || n < 2) { return T(0); }
        const T m = mean(v);
        T s = T(0);
        for (size_t i = 0; i + lag < n; ++i)
        {
            s += (v[i] - m) * (v[i + lag] - m);
        }
        return s / T(n);
    }

    T ess(const std::vector<T>& v)            // same algebra as the header
    {
        const size_t n = v.size();
        if (n < 2) { return T(0); }
        const T m = mean(v);
        T vv = T(0);
        for (T x : v) { vv += (x - m) * (x - m); }
        vv /= T(n);
        if (vv <= T(0)) { return T(0); }
        T rho_sum = T(1);
        for (size_t lag = 1; lag < n; ++lag)
        {
            const T rt = autocov(v, lag) / vv;
            const T rt1 = (lag + 1 < n) ? autocov(v, lag + 1) / vv : T(0);
            if (rt + rt1 <= T(0)) { break; }
            rho_sum += T(2) * rt;
        }
        const T e = T(n) / rho_sum;
        return e < T(0) ? T(0) : e;
    }
}

// ---------------------------------------------------------------------------
// 1. Constructor-level contract
// ---------------------------------------------------------------------------
static void test_config_validation()
{
    lib::math::mcmcconfig<> f;

    CHECK_THROWS((void)lib::math::mcmc<>([]() {
        lib::math::mcmcconfig<> g; g.sigma = T(0); return g;
        }()), std::invalid_argument);                       // sigma == 0

    CHECK_THROWS((void)lib::math::mcmc<>([]() {
        lib::math::mcmcconfig<> g; g.sigma = T(-1); return g;
        }()), std::invalid_argument);                       // sigma < 0

    CHECK_THROWS((void)lib::math::mcmc<>([]() {
        lib::math::mcmcconfig<> g; g.sigma = std::numeric_limits<T>::quiet_NaN(); return g;
        }()), std::invalid_argument);                       // sigma NaN

    CHECK_THROWS((void)lib::math::mcmc<>([]() {
        lib::math::mcmcconfig<> g; g.sigma = std::numeric_limits<T>::infinity(); return g;
        }()), std::invalid_argument);                       // sigma +Inf

    CHECK_THROWS((void)lib::math::mcmc<>([]() {
        lib::math::mcmcconfig<> g; g.thin = 0; return g;
        }()), std::invalid_argument);                       // thin < 1

    CHECK_THROWS((void)lib::math::mcmc<>([]() {
        lib::math::mcmcconfig<> g; g.n_iter = 100; g.burn_in = 100; return g;
        }()), std::invalid_argument);                       // burn_in >= n_iter

    lib::math::mcmc<> mc(f);                           // defaults must be valid
    (void)mc;

    lib::math::mcmcconfig<> fixed = f;
    fixed.seed = 42;
    lib::math::mcmc<> mc_fixed(fixed);
    CHECK(mc_fixed.seed_observe() == uint64_t(42));

    lib::math::mcmcconfig<> automatic = f;             // seed == 0 -> auto seed
    automatic.seed = 0;
    lib::math::mcmc<> mc_auto(automatic);
    CHECK(mc_auto.seed_observe() != uint64_t(0));
}

// ---------------------------------------------------------------------------
// 2. Result container
// ---------------------------------------------------------------------------
static void test_result_container()
{
    lib::math::mcmc_result<T> r;
    r.n_rows = 3; r.dim_ = 2;
    r.flat = { T(1), T(2), T(3), T(4), T(5), T(6) };

    CHECK(r.size() == 3);
    CHECK(r.dim() == 2);
    CHECK(!r.empty());
    CHECK(r.get_all_ref().size() == 6);
    CHECK(r.at(0, 0) == T(1));
    CHECK(r.at(2, 1) == T(6));
    CHECK_THROWS((void)r.at(3, 0), std::out_of_range);
    CHECK_THROWS((void)r.at(0, 2), std::out_of_range);

    auto a = r.axis(1);
    CHECK(a.size() == 3);
    CHECK(a[0] == T(2) && a[1] == T(4) && a[2] == T(6));

    lib::math::mcmc_result<T> e;
    CHECK(e.empty() && e.size() == 0 && e.dim() == 0);
}

// ---------------------------------------------------------------------------
// 3. Determinism / stream accounting
// ---------------------------------------------------------------------------
static lib::math::mcmc_result<T> make_chain(uint64_t seed)
{
    lib::math::mcmcconfig<> f;
    f.n_iter = 2000; f.burn_in = 200; f.thin = 5; f.sigma = T(0.7); f.seed = seed;
    lib::math::mcmc<> mc(f);
    return mc.run(gaussian_logpi, std::vector<T>{T(0)});
}

static void test_determinism_and_accounting()
{
    const auto r1 = make_chain(20261220);
    const auto r2 = make_chain(20261220);

    CHECK(bit_equal(r1.flat, r2.flat));
    CHECK(r1.n_rows == r2.n_rows);
    CHECK(r1.n_accepted == r2.n_accepted);
    CHECK(r1.n_accepted_post == r2.n_accepted_post);
    CHECK(r1.accept_rate == r2.accept_rate);

    const size_t post = 2000 - 200;
    CHECK(r1.n_rows == (post - 1) / 5 + 1);
    CHECK(approx(r1.accept_rate,
        T(r1.n_accepted_post) / T(post), T(1e-18L)));
    CHECK(r1.n_accepted <= 2000);
    CHECK(r1.n_accepted_post <= r1.n_accepted);
    CHECK(r1.n_accepted_post <= post);

    CHECK_THROWS((void)lib::math::mcmc<>([]() {
        lib::math::mcmcconfig<> f; f.n_iter = 100; f.burn_in = 10; return f;
        }()).run(gaussian_logpi, std::vector<T>{}), std::invalid_argument);
}

// ---------------------------------------------------------------------------
// 4. Inference-level guards: -Inf legal rejection, NaN/+Inf REJECT
// ---------------------------------------------------------------------------
static void test_logpi_and_logq_guards()
{
    lib::math::mcmcconfig<> f;
    f.n_iter = 400; f.burn_in = 20; f.thin = 5; f.sigma = T(0.7); f.seed = 7;

    auto nan_lp = [](const std::vector<T>& z) -> T {
        return z[0] > T(0.4) ? std::numeric_limits<T>::quiet_NaN()
            : -T(0.5) * z[0] * z[0];
        };
    lib::math::mcmc<> m1(f);
    CHECK_THROWS((void)m1.run(nan_lp, std::vector<T>{T(0)}), std::runtime_error);

    auto pinf_lp = [](const std::vector<T>& z) -> T {
        return z[0] > T(0.4) ? std::numeric_limits<T>::infinity()
            : -T(0.5) * z[0] * z[0];
        };
    lib::math::mcmc<> m2(f);
    CHECK_THROWS((void)m2.run(pinf_lp, std::vector<T>{T(0)}), std::runtime_error);

    auto neginf_lp = [](const std::vector<T>& z) -> T {
        return z[0] > T(0.4) ? -std::numeric_limits<T>::infinity()
            : -T(0.5) * z[0] * z[0];
        };
    lib::math::mcmc<> m3(f);
    auto r3 = m3.run(neginf_lp, std::vector<T>{T(0)});   // must NOT throw
    CHECK(r3.size() > 0);
    CHECK(r3.n_accepted < 400);                          // -Inf branch rejects

    auto nan_q = [](const std::vector<T>&, const std::vector<T>&) -> T {
        return std::numeric_limits<T>::quiet_NaN();
        };
    lib::math::mcmc<> m4(f);
    CHECK_THROWS((void)m4.run(gaussian_logpi, std::vector<T>{T(0)},
        lib::math::mcmc<>::default_random_walk(T(0.7)), nan_q), std::runtime_error);

    auto pinf_q = [](const std::vector<T>&, const std::vector<T>&) -> T {
        return std::numeric_limits<T>::infinity();
        };
    lib::math::mcmc<> m5(f);
    CHECK_THROWS((void)m5.run(gaussian_logpi, std::vector<T>{T(0)},
        lib::math::mcmc<>::default_random_walk(T(0.7)), pinf_q), std::runtime_error);

    auto neginf_q = [](const std::vector<T>&, const std::vector<T>&) -> T {
        return -std::numeric_limits<T>::infinity();
        };
    lib::math::mcmc<> m6(f);
    auto r6 = m6.run(gaussian_logpi, std::vector<T>{T(0)},
        lib::math::mcmc<>::default_random_walk(T(0.7)), neginf_q);
    CHECK(r6.size() > 0);                                // -Inf is a legal reject
}

// ---------------------------------------------------------------------------
// 5. u == 0 path. uniform01() == 0 needs the top 53 bits of next() to be
//    zero (p = 2^-53), so it is not constructible by seed search here. The
//    path is covered indirectly: the acceptance test consumes exactly one
//    uniform01() per iteration and no extra bit, so the same-seed chain above
//    remaining bit-identical proves the stream was not perturbed.
// ---------------------------------------------------------------------------
static void test_uniform01_stream_note()
{
    int n_zero = 0;
    for (uint64_t s = 1; s <= 4096; ++s)
    {
        lib::gen_xoshiro256pp<uint64_t> rng(s);
        if (rng.uniform01() == T(0)) { ++n_zero; }
    }
    CHECK(n_zero == 0);                                  // informational only
    std::printf("[note] uniform01()==0 in 4096 seeds: %d (expected 0, p=2^-53)\n", n_zero);
}

// ---------------------------------------------------------------------------
// 6. Diagnostics against independent ref:: baselines
// ---------------------------------------------------------------------------
static void test_diagnostics_against_ref()
{
    auto r = make_chain(777);
    std::vector<T> a = r.axis(0);
    std::span<const T> s(a);

    const T tol = T(1e-15L);
    CHECK(approx(lib::math::mean<T>(s), ref::mean(a), tol));
    CHECK(approx(lib::math::variance<T>(s), ref::variance(a), tol));
    CHECK(approx(lib::math::autocov<T>(s, 0), ref::autocov(a, 0), tol));
    CHECK(approx(lib::math::autocov<T>(s, 1), ref::autocov(a, 1), tol));
    CHECK(approx(lib::math::autocov<T>(s, 17), ref::autocov(a, 17), tol));
    CHECK(approx(lib::math::ess<T>(s), ref::ess(a), tol));

    // lag1_autocorr must use the SAME (/n) denominator as autocov.
    const T m = ref::mean(a);
    T v_n = T(0);
    for (T x : a) { v_n += (x - m) * (x - m); }
    v_n /= T(a.size());
    CHECK(approx(lib::math::lag1_autocorr<T>(s),
        ref::autocov(a, 1) / v_n, tol));

    // ess_all on the 1-D result must equal ess on that axis.
    auto es = lib::math::ess_all(r);
    CHECK(es.size() == r.dim());
    CHECK(approx(es[0], ref::ess(a), tol));

    // Degenerate static spans: documented zero returns.
    std::vector<T> empty;
    std::vector<T> one{ T(3) };
    std::vector<T> flat(20, T(3));
    CHECK(lib::math::mean<T>(empty) == T(0));
    CHECK(lib::math::variance<T>(one) == T(0));
    CHECK(lib::math::autocov<T>(flat, 20) == T(0));
    CHECK(lib::math::lag1_autocorr<T>(flat) == T(0));
    CHECK(lib::math::ess<T>(flat) == T(0));
}

// ---------------------------------------------------------------------------
// 7. rhat
// ---------------------------------------------------------------------------
static void test_rhat()
{
    std::vector<std::vector<T>> good;
    for (size_t j = 0; j < 4; ++j)
    {
        good.push_back(make_chain(1000 + j).axis(0));
    }
    const T rh = lib::math::rhat<T>(good);             // well-mixed chains
    CHECK(rh > T(0.9) && rh < T(1.2));
    std::printf("[note] rhat(4 independent chains) = %.6Lf\n", rh);

    std::vector<std::vector<T>> stuck{
        std::vector<T>(50, T(3)), std::vector<T>(50, T(3))
    };
    CHECK_THROWS((void)lib::math::rhat<T>(stuck), std::logic_error);

    std::vector<std::vector<T>> one{ std::vector<T>(50, T(3)) };
    CHECK(lib::math::rhat<T>(one) == T(1));             // current m<2 behaviour
}

// ---------------------------------------------------------------------------
// 8. Non-symmetric log_q: pins down the argument convention.
//
//    The header computes  log_alpha = (lp_y + q_yx) - (lp_x + q_xy)
//    with q_xy = log_q(x, y), q_yx = log_q(y, x).
//    That is the correct Metropolis-Hastings ratio ONLY under the convention
//        log_q(a, b) = log q(b | a)        ("from, to")
//    since q(x|y) is the reverse density.
//    Drift proposal: y = x + drift + sd * z, so
//        log q(b|a) = -(b - a - drift)^2 / (2 sd^2).
//    With pi = N(0,1) the chain must still have mean ~ 0; feeding the
//    opposite convention makes it run away (mean ~ 16), which proves this
//    test can actually distinguish the two orderings.
// ---------------------------------------------------------------------------
static void test_nonsymmetric_logq_convention()
{
    const T drift = T(1.0), sd = T(0.5);
    const T inv2s2 = T(1) / (T(2) * sd * sd);

    auto propose = [&](const std::vector<T>& x,
        lib::gen_xoshiro256pp<uint64_t>& rng, std::vector<T>& out)
        {
            lib::math::normal_distribution<T> n(T(0), T(1));
            out[0] = x[0] + drift + sd * n.sample(rng);
        };

    auto q_from_to = [&](const std::vector<T>& a, const std::vector<T>& b) -> T
        {
            const T d = b[0] - a[0] - drift;
            return -d * d * inv2s2;                        // log q(b | a)
        };
    auto q_target_cond = [&](const std::vector<T>& a, const std::vector<T>& b) -> T
        {
            const T d = a[0] - b[0] - drift;
            return -d * d * inv2s2;                        // log q(a | b)  [wrong order]
        };

    auto run_with = [&](const std::function<T(const std::vector<T>&,
        const std::vector<T>&)>& q)
        {
            lib::math::mcmcconfig<> f;
            f.n_iter = 200000; f.burn_in = 2000; f.thin = 5; f.seed = 12345;
            lib::math::mcmc<> mc(f);
            return mc.run(gaussian_logpi, std::vector<T>{T(0)}, propose, q).axis(0);
        };

    const auto good = run_with(q_from_to);
    const T mg = ref::mean(good), vg = ref::variance(good);
    CHECK(std::abs(mg) < T(0.15));                     // stationary mean ~ 0
    CHECK(vg > T(0.85) && vg < T(1.15));              // stationary var  ~ 1
    std::printf("[note] q(from,to):    mean=%.5Lf var=%.5Lf n=%zu\n",
        mg, vg, good.size());

    const auto bad = run_with(q_target_cond);
    const T mb = ref::mean(bad);
    CHECK(std::abs(mb) > T(5));                        // self-check: test has power
    std::printf("[note] q(target,cond): mean=%.5Lf n=%zu (must diverge)\n",
        mb, bad.size());
}

// ---------------------------------------------------------------------------
// 9. End-to-end smoke: default random walk against N(0,1)
// ---------------------------------------------------------------------------
static void test_end_to_end()
{
    lib::math::mcmcconfig<> f;
    f.n_iter = 60000; f.burn_in = 2000; f.thin = 5; f.sigma = T(1.0); f.seed = 4242;
    lib::math::mcmc<> mc(f);
    auto r = mc.run(gaussian_logpi, std::vector<T>{T(0)});
    auto a = r.axis(0);
    const T m = ref::mean(a), v = ref::variance(a);
    CHECK(std::abs(m) < T(0.15));
    CHECK(v > T(0.85) && v < T(1.15));
    CHECK(r.accept_rate > T(0) && r.accept_rate < T(1));
    std::printf("[note] default walk: mean=%.5Lf var=%.5Lf acc=%.4Lf n=%zu\n",
        m, v, r.accept_rate, a.size());
}

int main()
{
    std::printf("mcmc_test — GCC/MSVC C++20, no third-party deps\n");
    test_config_validation();
    test_result_container();
    test_determinism_and_accounting();
    test_logpi_and_logq_guards();
    test_uniform01_stream_note();
    test_diagnostics_against_ref();
    test_rhat();
    test_nonsymmetric_logq_convention();
    test_end_to_end();

    std::printf("checks=%d fails=%d %s\n", g_checks, g_fails,
        g_fails == 0 ? "ALL PASSED" : "FAILED");
    return g_fails == 0 ? 0 : 1;
}

// Test
/*
mcmc_test — GCC/MSVC C++20, no third-party deps
[note] uniform01()==0 in 4096 seeds: 0 (expected 0, p=2^-53)
[note] rhat(4 independent chains) = 0.999703
[note] q(from,to):    mean=0.07283 var=0.95731 n=39600
[note] q(target,cond): mean=16.07612 n=39600 (must diverge)
[note] default walk: mean=0.00524 var=0.99714 acc=0.7069 n=11600
checks=61 fails=0 ALL PASSED

*/
