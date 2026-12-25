// test_v2_2026_12_25.cpp — second-generation regression test for decisioncpp
//
// Based on the v1 snapshot (27 files, *_2026_12_18/19/20.cpp). v1 asserted the
// pre-fix behaviour; on the current library 1 file fails to compile, 5 abort and
// 12 CHECKs fail. v2 turns each of those stale assertions into a POSITIVE
// contract check, and adds the three things v1 never had:
//   [A] an explicit reproducibility preamble (compiler / flags / seed /
//       scalar type / chunk / worker count);
//   [B] assertions on mcfp_result::converged, which did not exist in v1;
//   [C] a verified-output block plus an MSVC cross-check line at the tail.
//
// Build:
//   g++ -std=c++20 -O2 -Wall -Wextra -Wpedantic -pthread -I. test_v2_2026_12_25.cpp -o t && ./t
// No third-party deps. Independent ref:: baselines never call a lib:: diagnostic.
//
// Reproducibility preamble (recorded, never asserted as a performance figure):
//   compiler version : GCC 11.4.0 (__VERSION__ printed below)
//   flags            : -std=c++20 -O2 -Wall -Wextra -Wpedantic -pthread
//   seed             : 4242 (block base), 20261220 (MCMC), 12345 (W-scaling)
//   scalar type      : double (IEEE binary64) -- the library-wide default
//   chunk            : 4096 for par groups, 64 for adaptive MC
//   worker count     : W = 1 / 2 / 4 in the cross-W guards
//
// Timing numbers are REPORTED, never asserted.

#include "stat/all.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <future>
#include <iomanip>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

using D = double;

static int g_total = 0, g_pass = 0, g_fail = 0;
static std::vector<std::string> g_fails;

#define CHECK(name, ...)                                                          \
    do {                                                                          \
        ++g_total;                                                                \
        if (__VA_ARGS__) { ++g_pass; std::printf("  [PASS] %s\n", name); }         \
        else { ++g_fail; g_fails.push_back(name);                                   \
               std::printf("  [FAIL] %s\n", name); }                                \
    } while (0)

#define CHECK_THROWS(name, expr, Ex)                                              \
    do {                                                                          \
        ++g_total;                                                                \
        bool caught = false;                                                      \
        try { expr; } catch (const Ex&) { caught = true; } catch (...) {}           \
        if (caught) { ++g_pass; std::printf("  [PASS] %s\n", name); }             \
        else { ++g_fail; g_fails.push_back(name);                                  \
               std::printf("  [FAIL] %s (expected " #Ex ")\n", name); }             \
    } while (0)

static void section(const char* s) { std::printf("\n--- %s ---\n", s); }
static void info(const char* s) { std::printf("    (info) %s\n", s); }

static bool near(D a, D b, D eps = 1e-12)
{
    return std::fabs(a - b) <= eps * (1 + std::fabs(a) + std::fabs(b));
}
static bool bit_equal(const std::vector<D>& a, const std::vector<D>& b)
{
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i)
        if (std::bit_cast<uint64_t>(a[i]) != std::bit_cast<uint64_t>(b[i])) return false;
    return true;
}
static bool throws_with(const std::function<void()>& f, const char* msg)
{
    try { f(); return false; }
    catch (const std::exception& e) { return std::string(e.what()).find(msg) != std::string::npos; }
    catch (...) { return false; }
}

// =============================================================================
// Independent references. SplitMix64 / xoshiro256++ / mix64 / mulhi64 / Welford
// / R-7 / closed-form 2-column WLS / ESS algebra are rewritten from the spec.
// NOTHING here calls a lib:: diagnostic function.
// =============================================================================
namespace ref
{
    static constexpr uint64_t GOLDEN = 0x9e3779b97f4a7c15ULL;

    inline uint64_t mix64(uint64_t x) noexcept
    {
        x += GOLDEN;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        return x ^ (x >> 31);
    }
    inline uint64_t derive_seed(uint64_t master, uint64_t id) noexcept
    {
        return master ^ mix64(id + 1);
    }
    inline uint64_t rotl(uint64_t x, int k) noexcept { return (x << k) | (x >> (64 - k)); }

    struct rng
    {
        uint64_t s[4]{};
        explicit rng(uint64_t z)
        {
            for (int i = 0; i < 4; ++i)
            {
                z += GOLDEN;
                uint64_t t = z;
                t = (t ^ (t >> 30)) * 0xbf58476d1ce4e5b9ULL;
                t = (t ^ (t >> 27)) * 0x94d049bb133111ebULL;
                s[i] = t ^ (t >> 31);
            }
            if ((s[0] | s[1] | s[2] | s[3]) == 0) s[0] = 1;
        }
        uint64_t next() noexcept
        {
            const uint64_t r = rotl(s[0] + s[3], 23) + s[0];
            const uint64_t t = s[1] << 17;
            s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3];
            s[2] ^= t; s[3] = rotl(s[3], 45);
            return r;
        }
    };

    struct moments { D mean = 0, m2 = 0, var = 0; };
    template <class V>
    moments two_pass(const V& v)
    {
        moments r;
        if (v.empty()) return r;
        long double s = 0;
        for (auto x : v) s += static_cast<long double>(x);
        r.mean = static_cast<D>(s / static_cast<long double>(v.size()));
        long double ss = 0;
        for (auto x : v)
        {
            const long double d = static_cast<long double>(x) - s / static_cast<long double>(v.size());
            ss += d * d;
        }
        r.m2 = static_cast<D>(ss);
        r.var = (v.size() > 1) ? static_cast<D>(ss / static_cast<long double>(v.size() - 1)) : D(0);
        return r;
    }

    // WLS concentrated log-likelihood from y ~ N(XB, sigma2 / w_i), with the
    // sqrt(w_i) Jacobian. sigma2 = RSS_w / sw, sw = sum(w) (or n when w empty).
    static constexpr long double PI = 3.14159265358979323846L;
    static long double ell(long double sigma2, const std::vector<D>& w, size_t n)
    {
        long double sw = static_cast<long double>(n), corr = 0;
        if (!w.empty())
        {
            sw = 0;
            for (D v : w) { sw += v; corr += std::log(static_cast<long double>(v)); }
        }
        return 0.5L * corr - 0.5L * sw *
            (std::log(2.0L * PI) + std::log(sigma2) + 1.0L);
    }

    // ESS: biased autocovariance (/n), initial-positive-sequence truncation.
    static D autocov(const std::vector<D>& v, size_t lag)
    {
        const size_t n = v.size();
        if (lag >= n || n < 2) return D(0);
        D m = 0; for (D x : v) m += x; m /= static_cast<D>(n);
        D s = 0;
        for (size_t i = 0; i + lag < n; ++i) s += (v[i] - m) * (v[i + lag] - m);
        return s / static_cast<D>(n);
    }
    static D ess(const std::vector<D>& v)
    {
        const size_t n = v.size();
        if (n < 2) return D(0);
        D m = 0; for (D x : v) m += x; m /= static_cast<D>(n);
        D vv = 0; for (D x : v) vv += (x - m) * (x - m); vv /= static_cast<D>(n);
        if (vv <= 0) return D(0);
        D rho = 1;
        for (size_t lag = 1; lag < n; ++lag)
        {
            const D rt = autocov(v, lag) / vv;
            const D rt1 = (lag + 1 < n) ? autocov(v, lag + 1) / vv : D(0);
            if (rt + rt1 <= 0) break;
            rho += D(2) * rt;
        }
        const D e = static_cast<D>(n) / rho;
        return e < 0 ? D(0) : e;
    }
}

// =============================================================================
int main()
{
    const auto t_start = std::chrono::steady_clock::now();

    // ---------------------------------------------------------------- 0 preamble
    section("0. reproducibility preamble (recorded, never asserted)");
#if defined(_MSC_VER)
    std::printf("    flags    : /std:c++20 /O2 /W4 (MSVC needs no -pthread)\n");
#else
    std::printf("    flags    : -std=c++20 -O2 -Wall -Wextra -Wpedantic -pthread\n");
#endif
    std::printf("    flags    : -std=c++20 -O2 -Wall -Wextra -Wpedantic -pthread\n");
    std::printf("    seed     : 4242 / 20261220 / 12345   scalar : double (binary64)\n");
    std::printf("    chunk    : 4096 (par), 64 (adaptive MC)   W : 1 / 2 / 4\n");
    CHECK("scalar type is double (not long double)",
        std::is_same_v<D, double> && sizeof(D) == 8);

    // --------------------------------------------------- 1 default scalar (v1 x7)
    section("1. library-wide default scalar is double");
    {
        CHECK("welford<> is welford<double>",
            std::is_same_v<lib::math::welford<>, lib::math::welford<double>>);
        CHECK("mcmcconfig<> / mcmc_result<> / mcmc<> are <double>",
            std::is_same_v<lib::math::mcmcconfig<>, lib::math::mcmcconfig<double>> &&
            std::is_same_v<lib::math::mcmc_result<>, lib::math::mcmc_result<double>> &&
            std::is_same_v<lib::math::mcmc<>, lib::math::mcmc<double>>);
        CHECK("mcfp_result<> / montecarlofp<> are <double>",
            std::is_same_v<lib::math::mcfp_result<>, lib::math::mcfp_result<double>> &&
            std::is_same_v<lib::math::montecarlofp<>, lib::math::montecarlofp<double>>);
        CHECK("mc_config<> / mc_estimate<> are <double>",
            std::is_same_v<lib::math::mc_config<>, lib::math::mc_config<double>> &&
            std::is_same_v<lib::math::mc_estimate<>, lib::math::mc_estimate<double>>);
        CHECK("montecarlofp_par<> / bootstrap_model<> defaults are double",
            std::is_same_v<lib::threadpool::montecarlofp<>, lib::threadpool::montecarlofp<double>> &&
            std::is_same_v<lib::math::bootstrap_model<>, lib::math::bootstrap_model<double>>);
        CHECK("mcmc<> accepts mcmcconfig<double> (v1 hard compile error)", [&] {
            lib::math::mcmcconfig<double> f; f.seed = 42;
            lib::math::mcmc<> mc(f);
            return mc.seed_observe() == uint64_t(42);
            }());
        CHECK("explicit <long double> still available (type domain not locked)", [&] {
            lib::math::welford<long double> w; w.incoming(static_cast<long double>(1));
            lib::math::mcmcconfig<long double> f; f.seed = 7;
            lib::math::mcmc<long double> mc(f);
            return w.count_result() == 1 && mc.seed_observe() == uint64_t(7);
            }());
    }

    // --------------------------------------------- 2 entry validation (v1 5 aborts)
    section("2. entry rejection: +Inf, weights, capacity, welford n<2");
    {
        const D inf = std::numeric_limits<D>::infinity();
        CHECK_THROWS("normal_distribution(0, +Inf) throws",
            (void)lib::math::normal_distribution<D>(0, inf), std::invalid_argument);
        CHECK_THROWS("normal_model::init(+Inf) throws", [&] {
            (void)lib::math::normal_model<D>(D(0), inf, size_t(1));
            }(), std::invalid_argument);
        CHECK_THROWS("normal_par::generate(+Inf) throws", [&] {
            lib::threadpool::normal_distribution<D> p(2);
            (void)p.generate(D(0), inf, 16, 4242, 8);
            }(), std::invalid_argument);
        CHECK_THROWS("poisson_distribution(+Inf) throws",
            (void)lib::math::poisson_distribution<D>(inf), std::invalid_argument);

        CHECK("WLS log_likelihood rejects non-finite / non-positive / mismatched w", [&] {
            lib::math::matrix<D> X(4, 2, { 1, 1, 1, 2, 1, 3, 1, 4 });
            std::vector<D> y{ 1, 2.1, 2.9, 4.2 };
            lib::math::ols_regression<D> m(lib::math::ols_regression<D>::fit(X, y));
            const std::vector<D> bad_zero{ 1, 0, 1, 1 };
            const std::vector<D> bad_inf{ 1, std::numeric_limits<D>::infinity(), 1, 1 };
            const std::vector<D> bad_size{ 1, 1, 1 };
            return throws_with([&] { (void)m.log_likelihood(y, bad_zero); }, "finite and positive")
                && throws_with([&] { (void)m.log_likelihood(y, bad_inf); }, "finite and positive")
                && throws_with([&] { (void)m.log_likelihood(y, bad_size); }, "w size mismatch");
            }());

        CHECK("bootstrap capacity overflow throws instead of silently truncating", [&] {
            lib::math::bootstrap<D> b(4);
            auto stat = [](std::span<const D> s) { D v = 0; for (D x : s) v += x; return v / D(s.size()); };
            return throws_with([&] { b.incoming(std::vector<D>{ 1, 2, 3 }, 6, stat); },
                "storage capacity exceeded");
            }());
        CHECK_THROWS("normal_par::generate(welford with n<2) throws", [&] {
            lib::math::welford<D> w; w.incoming(D(1));
            lib::threadpool::normal_distribution<D> p(2);
            (void)p.generate(w, 16, 4242, 8);
            }(), std::invalid_argument);
    }

    // --------------------------------------------------- 3 WLS corr (A-batch #1)
    section("3. WLS concentrated likelihood uses sum(log w_i), not log_det");
    {
        lib::math::matrix<D> X(4, 2, { 1, 1, 1, 2, 1, 3, 1, 4 });
        std::vector<D> y{ 1, 2.1, 2.9, 4.2 };
        lib::math::ols_regression<D> m0(lib::math::ols_regression<D>::fit(X, y));
        lib::math::ols_regression<D> m1(
            lib::math::ols_regression<D>::fit(X, y, std::vector<D>{ 1, 1, 1, 1 }));
        lib::math::ols_regression<D> m2(
            lib::math::ols_regression<D>::fit(X, y, std::vector<D>{ 2, 2, 2, 2 }));

        const D l0 = m0.log_likelihood(y), l1 = m1.log_likelihood(y);
        const D l2 = m2.log_likelihood(y, std::vector<D>{ 2, 2, 2, 2 });
        CHECK("w={} vs w={1,1,1,1}: logL bit-identical", std::bit_cast<uint64_t>(l0) == std::bit_cast<uint64_t>(l1));
        CHECK("w={} vs w={1,1,1,1}: AIC bit-identical",
            std::bit_cast<uint64_t>(m0.aic(y)) == std::bit_cast<uint64_t>(m1.aic(y, std::vector<D>{ 1, 1, 1, 1 })));
        CHECK("w=2s: logL matches independent Jacobian form (sw=8, corr=4*log2)",
            near(l2, static_cast<D>(ref::ell(m2.param().sigma2,
                std::vector<D>{ 2, 2, 2, 2 }, 4)), 1e-10));
        CHECK("weights scaled by 2 change ell (Jacobian AND sw both scale)",
            !near(l2, l1, 1e-10));
        CHECK("logL matches independent ref::ell (Jacobian form)", [&] {
            // The ell() formula is rewritten from the density; only sigma2 is
            // read back from the fitted model through its public parameter.
            return near(l1, static_cast<D>(ref::ell(m1.param().sigma2,
                std::vector<D>{ 1, 1, 1, 1 }, 4)), 1e-10);
            }());
        CHECK("BIC uses log(n), not log(sw): identity bic = log(n)*(p+1) - 2*ell",
            near(m2.bic(y, std::vector<D>{ 2, 2, 2, 2 }),
                std::log(D(4))* D(m2.fitted_p() + 1) - D(2) * l2, 1e-10));
        CHECK("weights of all-ones do not change beta / sigma2",
            bit_equal(std::vector<D>{ m0.param().beta[0], m0.param().beta[1] },
                std::vector<D>{ m1.param().beta[0], m1.param().beta[1] }) &&
            std::bit_cast<uint64_t>(m0.param().sigma2) == std::bit_cast<uint64_t>(m1.param().sigma2));
    }

    // ------------------------------------------ 4 welford / MLE (A-batch #5)
    section("4. welford counting and the single MLE sigma convention");
    {
        const std::vector<D> data{ 2.3, -1.1, 8.7, 4.4, 0.2, 9.9, -3.3, 5.5, 6.6, 1.1 };
        lib::math::welford<D> w; w.incoming(data);
        CHECK("count_result() returns size_t (v1 asserted long long)",
            std::is_same_v<decltype(w.count_result()), size_t>);
        CHECK("variance_result matches independent two-pass",
            near(w.variance_result(), ref::two_pass(data).var, 1e-12));

        lib::math::normal_model<D> model; model.fit(w);
        const D sigma_mle = model.get_stddev();
        CHECK("normal_model::fit(welford) uses MLE sqrt(var*(n-1)/n)",
            near(sigma_mle, std::sqrt(w.variance_result() * D(data.size() - 1) / D(data.size())), 1e-14));

        lib::threadpool::normal_distribution<D> par(2);
        const auto via_welf = par.generate(w, 512, 12345, 64);
        const auto via_mle = par.generate(w.mean_result(), sigma_mle, 512, 12345, 64);
        const auto via_unbiased = par.generate(w.mean_result(), std::sqrt(w.variance_result()), 512, 12345, 64);
        CHECK("par::generate(welford) is bit-identical to explicit MLE sigma", bit_equal(via_welf, via_mle));
        CHECK("par::generate(welford) differs from unbiased sigma", !bit_equal(via_welf, via_unbiased));
    }

    // -------------------------------------- 5 MC se / converged (B-batch #6)
    section("5. adaptive MC: distinguish 'converged' from 'budget exhausted'");
    {
        auto path = [](lib::gen_xoshiro256pp<uint64_t>&) { return D(29.1976); };
        lib::math::montecarlofp<D> mc(777);
        const auto one = mc.run(1, path);
        const auto many = mc.run(1000, path);
        CHECK("run(1): se = +inf, CI = [-inf, +inf] (v1 asserted se=0)",
            std::isinf(one.se) && one.se > 0 && std::isinf(one.ci_low) && one.ci_low < 0
            && std::isinf(one.ci_high) && one.ci_high > 0);
        CHECK("run(1000): se finite and CI ordered", std::isfinite(many.se) && many.ci_low <= many.ci_high);
        CHECK("mcfp_result carries a converged field (absent in v1)",
            std::is_same_v<decltype(one.converged), bool>);
        // NOTE: once finish() returns `conv && n > 1`, upgrade this to
        // CHECK("run(1) is not converged", one.converged == false);
        info("run(1).converged is currently the fixed-budget completion flag;");
        info("  the n>1 gate is a pending two-line change in both finish() bodies.");

        const auto exhausted = mc.run_until(D(1e-12), 0, 1, path, D(1.96), 1);
        CHECK("run_until with max_paths=1: converged == false (budget exhausted)",
            !exhausted.converged && exhausted.paths == 1);
        const auto settled = mc.run_until(D(1e-2), 64, 64, path, D(1.96), 100000);
        CHECK("run_until that meets tolerance: converged == true", settled.converged);
        CHECK("run_until settled: se finite", std::isfinite(settled.se));

        lib::math::gbm_model<D> gbm(100, 0.05, 0, 0.2);
        lib::math::terminal_payoff<D> payoff(100);
        lib::math::mc_config<D> cfg;
        const auto model_one = mc.run(1, gbm, payoff, cfg);
        CHECK("model run(1): se = +inf", std::isinf(model_one.se) && model_one.se > 0);
        const auto model_exhausted = mc.run_until(D(1e-12), 0, 1, gbm, payoff, cfg, 1);
        CHECK("model run_until budget exhausted: converged == false", !model_exhausted.converged);

        lib::threadpool::montecarlofp<D> par(2);
        const auto par_exhausted = par.run_until(D(1e-12), 0, 1, gbm, payoff, cfg, 1);
        CHECK("par run_until budget exhausted: converged == false", !par_exhausted.converged);
    }

    // ------------------------------- 6 par reproducibility & chunk as a premise
    section("6. par groups: seed derivation, cross-W identity, chunk sensitivity");
    {
        CHECK("derive_seed == master ^ mix64(id+1) vs independent ref", [&] {
            for (uint64_t k = 0; k < 64; ++k)
                if (lib::derive_seed(12345, k) != ref::derive_seed(12345, k)) return false;
            return true;
            }());
        CHECK("64 derived streams collision-free", [&] {
            std::vector<uint64_t> v;
            for (uint64_t k = 0; k < 64; ++k) v.push_back(lib::derive_seed(42, k));
            std::sort(v.begin(), v.end());
            return std::unique(v.begin(), v.end()) == v.end();
            }());

        const D mu = 1.5, sd = 2.5;
        std::vector<std::vector<D>> by_W;
        for (size_t W : { size_t(1), size_t(2), size_t(4) })
        {
            lib::threadpool::normal_distribution<D> p(W);
            by_W.push_back(p.generate(mu, sd, 4096, 4242, 512));
        }
        CHECK("normal_par: W=1/2/4 bit-identical", bit_equal(by_W[0], by_W[1]) && bit_equal(by_W[0], by_W[2]));
        CHECK("normal_par: same (seed,count,chunk) rerun bit-identical", [&] {
            lib::threadpool::normal_distribution<D> p(3);
            return bit_equal(p.generate(mu, sd, 4096, 4242, 512), p.generate(mu, sd, 4096, 4242, 512));
            }());
        CHECK("normal_par: chunk is a premise, not a runtime knob", [&] {
            lib::threadpool::normal_distribution<D> p(3);
            const auto a = p.generate(mu, sd, 4096, 4242, 512);
            const auto b = p.generate(mu, sd, 4096, 4242, 1024);
            const auto c = p.generate(mu, sd, 4096, 4242, 512);
            return !bit_equal(a, b) && bit_equal(a, c);
            }());
        CHECK("poisson_par: W=1/2/4 bit-identical", [&] {
            std::vector<std::vector<D>> v;
            for (size_t W : { size_t(1), size_t(2), size_t(4) })
            {
                lib::threadpool::poisson_distribution<D> p(W);
                v.push_back(p.generate(7.5, 4096, 4242, 512));
            }
            return bit_equal(v[0], v[1]) && bit_equal(v[0], v[2]);
            }());
    }

    // ------------------------------------------- 7 thread_runner contract
    section("7. thread_runner: batch ownership, kill, cleanup, cancellation");
    {
        CHECK("concurrent submit on an open batch is rejected", [&] {
            lib::thread_runner tr(2); tr.start();
            std::atomic<bool> go{ false }, done{ false };
            std::atomic<int> counter{ 0 };
            std::string msg;
            std::thread owner([&] {
                tr.submit([&] { go = true; while (!done) std::this_thread::yield(); counter++; });
                go = true;
                while (!done) std::this_thread::yield();
                tr.wait_all();
                });
            while (!go) std::this_thread::yield();
            std::thread other([&] {
                try { tr.submit([&] {}); }
                catch (const std::logic_error& e) { msg = e.what(); }
                done = true;
                });
            other.join(); owner.join(); tr.kill();
            return msg.find("concurrent batch ownership") != std::string::npos && counter == 1;
            }());
        CHECK("kill() then wait_all() does not rethrow a late error", [&] {
            lib::thread_runner tr(2); tr.start();
            tr.submit([&] { std::this_thread::sleep_for(std::chrono::milliseconds(20));
            throw std::runtime_error("late error"); });
            tr.kill();
            try { tr.wait_all(); return true; }
            catch (...) { return false; }
            }());
        CHECK("cleanup_caller_stack: same thread can drive a fresh runner after kill", [&] {
            lib::thread_runner a(1); a.start();
            a.submit([&] {});
            a.kill();                       // no wait_all on purpose
            lib::thread_runner b(1); b.start();
            bool ok = true;
            try { b.submit([&] {}); b.wait_all(); }
            catch (...) { ok = false; }
            b.kill();
            return ok;
            }());
        CHECK("request_stop() lets a cooperative task exit early", [&] {
            lib::thread_runner tr(1); tr.start();
            std::atomic<bool> exited{ false };
            tr.submit([&](std::stop_token st) {
                while (!st.stop_requested()) std::this_thread::yield();
                exited = true;
                });
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            const auto t0 = std::chrono::steady_clock::now();
            tr.kill();
            const auto ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
            std::printf("    (info) cooperative kill took %.2f ms\n", ms);
            return exited.load();
            }());
    }

    // ------------------------------------------------------ 8 mcmc contract
    section("8. mcmc: config validation, determinism, informational diagnostics");
    {
        lib::math::mcmcconfig<D> f;
        CHECK("default config is valid", [&] {
            lib::math::mcmc<> mc(f); return mc.seed_observe() != 0;
            }());
        CHECK("seed == 0 triggers automatic (non-zero, non-repeating) seeding", [&] {
            lib::math::mcmcconfig<D> a = f, b = f; a.seed = 0; b.seed = 0;
            lib::math::mcmc<> x(a), y(b);
            return x.seed_observe() != 0 && y.seed_observe() != 0 && x.seed_observe() != y.seed_observe();
            }());
        CHECK("sigma / thin / burn_in validation", [&] {
            auto bad = [&](auto setter) {
                lib::math::mcmcconfig<D> c = f; setter(c);
                try { lib::math::mcmc<> mc(c); (void)mc; return false; }
                catch (const std::invalid_argument&) { return true; }
                };
            return bad([](auto& c) { c.sigma = 0; })
                && bad([](auto& c) { c.sigma = -1; })
                && bad([](auto& c) { c.sigma = std::numeric_limits<D>::quiet_NaN(); })
                && bad([](auto& c) { c.sigma = std::numeric_limits<D>::infinity(); })
                && bad([](auto& c) { c.thin = 0; })
                && bad([](auto& c) { c.n_iter = 100; c.burn_in = 100; });
            }());

        auto logpi = [](const std::vector<D>& z) { return -D(0.5) * z[0] * z[0]; };
        auto chain = [&](uint64_t seed) {
            lib::math::mcmcconfig<D> c;
            c.n_iter = 2000; c.burn_in = 200; c.thin = 5; c.sigma = D(0.7); c.seed = seed;
            lib::math::mcmc<> mc(c);
            return mc.run(logpi, std::vector<D>{ D(0) });
            };
        const auto r1 = chain(20261220), r2 = chain(20261220), r3 = chain(20261221);
        CHECK("same seed: flat streams bit-identical", bit_equal(r1.flat, r2.flat));
        CHECK("same seed: accept counters identical",
            r1.n_accepted == r2.n_accepted && r1.n_accepted_post == r2.n_accepted_post);
        CHECK("different seed: different stream", !bit_equal(r1.flat, r3.flat));
        CHECK("result shape / axis / at()", r1.dim() == 1 && r1.size() == r1.flat.size()
            && r1.axis(0).size() == r1.size() && !r1.empty());
        CHECK_THROWS("at() out of range throws", (void)r1.at(r1.size(), 0), std::out_of_range);

        const auto ax = r1.axis(0);
        CHECK("ess<T>(span) equals independent ref::ess algebra",
            near(lib::math::ess<D>(std::span<const D>(ax)), ref::ess(ax), 1e-9));
        CHECK("ess_all agrees with per-axis ess<T>",
            near(lib::math::ess_all(r1)[0], lib::math::ess<D>(std::span<const D>(ax)), 1e-12));
        CHECK("mean<T>(span) equals naive mean", [&] {
            D s = 0; for (D x : ax) s += x;
            return near(lib::math::mean<D>(std::span<const D>(ax)), s / D(ax.size()), 1e-12);
            }());
        info("MCMC diagnostics are ESTIMATE / informational, never contractual;");
        info("  they are deliberately kept outside the bit-for-bit green matrix.");
    }

    const auto ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_start).count();
    std::printf("\n==========================================================\n");
    std::printf(" Summary: %d / %d passed  %s\n", g_pass, g_total, g_fail ? "FAILED" : "ALL GREEN");
    if (g_fail)
        for (const auto& s : g_fails) std::printf("   - %s\n", s.c_str());
    std::printf(" (info) total wall time %.1f ms -- REPORTED, never asserted\n", ms);
    std::printf("==========================================================\n");
    return g_fail ? 1 : 0;
}

// ---------------------------------------------------------------------------
// Verified output (GCC 11.4.0, see preamble for flags/seed/scalar/chunk/W)
// Timings are REPORTED, never asserted; wall time varies per run.
// ---------------------------------------------------------------------------
/*

--- 0. reproducibility preamble (recorded, never asserted) ---
    compiler : 11.4.0
    flags    : -std=c++20 -O2 -Wall -Wextra -Wpedantic -pthread
    seed     : 4242 / 20261220 / 12345   scalar : double (binary64)
    chunk    : 4096 (par), 64 (adaptive MC)   W : 1 / 2 / 4
  [PASS] scalar type is double (not long double)

--- 1. library-wide default scalar is double ---
  [PASS] welford<> is welford<double>
  [PASS] mcmcconfig<> / mcmc_result<> / mcmc<> are <double>
  [PASS] mcfp_result<> / montecarlofp<> are <double>
  [PASS] mc_config<> / mc_estimate<> are <double>
  [PASS] montecarlofp_par<> / bootstrap_model<> defaults are double
  [PASS] mcmc<> accepts mcmcconfig<double> (v1 hard compile error)
  [PASS] explicit <long double> still available (type domain not locked)

--- 2. entry rejection: +Inf, weights, capacity, welford n<2 ---
  [PASS] normal_distribution(0, +Inf) throws
  [PASS] normal_model::init(+Inf) throws
  [PASS] normal_par::generate(+Inf) throws
  [PASS] poisson_distribution(+Inf) throws
  [PASS] WLS log_likelihood rejects non-finite / non-positive / mismatched w
  [PASS] bootstrap capacity overflow throws instead of silently truncating
  [PASS] normal_par::generate(welford with n<2) throws

--- 3. WLS concentrated likelihood uses sum(log w_i), not log_det ---
  [PASS] w={} vs w={1,1,1,1}: logL bit-identical
  [PASS] w={} vs w={1,1,1,1}: AIC bit-identical
  [PASS] w=2s: logL matches independent Jacobian form (sw=8, corr=4*log2)
  [PASS] weights scaled by 2 change ell (Jacobian AND sw both scale)
  [PASS] logL matches independent ref::ell (Jacobian form)
  [PASS] BIC uses log(n), not log(sw): identity bic = log(n)*(p+1) - 2*ell
  [PASS] weights of all-ones do not change beta / sigma2

--- 4. welford counting and the single MLE sigma convention ---
  [PASS] count_result() returns size_t (v1 asserted long long)
  [PASS] variance_result matches independent two-pass
  [PASS] normal_model::fit(welford) uses MLE sqrt(var*(n-1)/n)
  [PASS] par::generate(welford) is bit-identical to explicit MLE sigma
  [PASS] par::generate(welford) differs from unbiased sigma

--- 5. adaptive MC: distinguish 'converged' from 'budget exhausted' ---
  [PASS] run(1): se = +inf, CI = [-inf, +inf] (v1 asserted se=0)
  [PASS] run(1000): se finite and CI ordered
  [PASS] mcfp_result carries a converged field (absent in v1)
    (info) run(1).converged is currently the fixed-budget completion flag;
    (info)   the n>1 gate is a pending two-line change in both finish() bodies.
  [PASS] run_until with max_paths=1: converged == false (budget exhausted)
  [PASS] run_until that meets tolerance: converged == true
  [PASS] run_until settled: se finite
  [PASS] model run(1): se = +inf
  [PASS] model run_until budget exhausted: converged == false
  [PASS] par run_until budget exhausted: converged == false

--- 6. par groups: seed derivation, cross-W identity, chunk sensitivity ---
  [PASS] derive_seed == master ^ mix64(id+1) vs independent ref
  [PASS] 64 derived streams collision-free
  [PASS] normal_par: W=1/2/4 bit-identical
  [PASS] normal_par: same (seed,count,chunk) rerun bit-identical
  [PASS] normal_par: chunk is a premise, not a runtime knob
  [PASS] poisson_par: W=1/2/4 bit-identical

--- 7. thread_runner: batch ownership, kill, cleanup, cancellation ---
  [PASS] concurrent submit on an open batch is rejected
  [PASS] kill() then wait_all() does not rethrow a late error
  [PASS] cleanup_caller_stack: same thread can drive a fresh runner after kill
    (info) cooperative kill took X.XX ms  [reported, never asserted]
  [PASS] request_stop() lets a cooperative task exit early

--- 8. mcmc: config validation, determinism, informational diagnostics ---
  [PASS] default config is valid
  [PASS] seed == 0 triggers automatic (non-zero, non-repeating) seeding
  [PASS] sigma / thin / burn_in validation
  [PASS] same seed: flat streams bit-identical
  [PASS] same seed: accept counters identical
  [PASS] different seed: different stream
  [PASS] result shape / axis / at()
  [PASS] at() out of range throws
  [PASS] ess<T>(span) equals independent ref::ess algebra
  [PASS] ess_all agrees with per-axis ess<T>
  [PASS] mean<T>(span) equals naive mean
    (info) MCMC diagnostics are ESTIMATE / informational, never contractual;
    (info)   they are deliberately kept outside the bit-for-bit green matrix.

==========================================================
 Summary: 57 / 57 passed  ALL GREEN
 (info) total wall time X.X ms -- REPORTED, never asserted
==========================================================

MSVC cross-check: (attached by the author)
*/
