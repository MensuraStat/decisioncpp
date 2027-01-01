// test_mcmc.cpp -- Regression tests for lib::math::mcmc<T> / mcmc_result<T> / statistical free functions
//
// Build and run (library is header-only, C++20):
//   g++ -std=c++20 -O2 -pthread -I/data/inputs test_mcmc.cpp -o test_mcmc && ./test_mcmc
//
// Coverage:
//   [1] Configuration validation and seed convention (0 = new stream, non-zero = reproducible)
//   [2] Shape, views, out-of-bounds access via at(), and acceptance rate definition of mcmc_result
//   [3] Bitwise equivalence between 2-argument run and 4-argument run (default_random_walk + symmetric_logq)
//   [4] mean / variance / autocov / lag1 / ess / ess_all / rhat for a standard normal target
//   [5] Numerical edge cases for degenerate inputs (empty, single point, constant, short-sample hand-computed values)
//   [6] Exception contracts: -Inf is a valid rejection; NaN/+Inf, log_q exceptions, empty x0, etc.
//   [7] Real-world consumption of mcmc_result by bayesian.h (run_posterior / summarize_posterior)
//   [8] Template instantiation for T = float

#include "stat/mcmc.h"
#include "stat/bayesian.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace
{
    int g_checks = 0;
    int g_failed = 0;

    void report(const char* expr, int line, const std::string& extra = {})
    {
        ++g_failed;
        std::cerr << "  [FAIL] line " << line << ": " << expr;
        if (!extra.empty()) { std::cerr << "  (" << extra << ")"; }
        std::cerr << '\n';
    }

#define CHECK(cond) \
    do { ++g_checks; if (!(cond)) { report(#cond, __LINE__); } } while (0)

#define CHECK_NEAR(a, b, tol) \
    do { ++g_checks; \
         const auto va_ = (a); const auto vb_ = (b); \
         if (!(std::isfinite(va_) && std::isfinite(vb_)) || \
             std::fabs(va_ - vb_) > (tol)) { \
             report(#a " ~ " #b, __LINE__, \
                    std::to_string(va_) + " vs " + std::to_string(vb_)); \
         } } while (0)

#define CHECK_THROWS_AS(EX, FN) \
    do { ++g_checks; bool ok_ = false; std::string what_; \
         try { FN(); } \
         catch (const EX& e) { ok_ = true; } \
         catch (const std::exception& e) { what_ = e.what(); } \
         catch (...) { what_ = "non-std exception"; } \
         if (!ok_) { report("throws " #EX " <- " #FN, __LINE__, what_); } \
       } while (0)

    void section(const char* name) { std::cout << "[RUN] " << name << '\n'; }

    // 目标密度：标准正态的非归一化 log 核（省略常数不影响 log_alpha）
    inline constexpr auto normal_log_pi = [](const auto& x)
        {
            using R = std::remove_cvref_t<decltype(x[0])>;
            R s = R(0);
            for (R v : x) { s += v * v; }
            return R(-0.5) * s;
        };

    using cfg_t = lib::math::mcmcconfig<double>;

    cfg_t small_cfg()
    {
        cfg_t c;
        c.n_iter = 1200;
        c.burn_in = 200;
        c.thin = 10;
        c.sigma = 0.7;
        c.seed = 12345;
        return c;
    }

    double inf() { return std::numeric_limits<double>::infinity(); }
    double nan() { return std::numeric_limits<double>::quiet_NaN(); }

    std::span<const double> view(const std::vector<double>& v)
    {
        return std::span<const double>(v.data(), v.size());
    }

    size_t expected_rows(const cfg_t& c)
    {
        const size_t post = c.n_iter - c.burn_in;
        return (post + c.thin - 1) / c.thin;
    }

    // ---------------------------------------------------------------- [1]
    void test_config_validation()
    {
        section("config validation & seed convention");
        cfg_t c = small_cfg();

        c.sigma = 0.0;
        CHECK_THROWS_AS(std::invalid_argument, [&] { lib::math::mcmc<double> k(c); });
        c.sigma = -1.0;
        CHECK_THROWS_AS(std::invalid_argument, [&] { lib::math::mcmc<double> k(c); });
        c.sigma = inf();
        CHECK_THROWS_AS(std::invalid_argument, [&] { lib::math::mcmc<double> k(c); });
        c.sigma = nan();
        CHECK_THROWS_AS(std::invalid_argument, [&] { lib::math::mcmc<double> k(c); });

        c.sigma = 0.7; c.thin = 0;
        CHECK_THROWS_AS(std::invalid_argument, [&] { lib::math::mcmc<double> k(c); });

        c.thin = 1; c.burn_in = c.n_iter;
        CHECK_THROWS_AS(std::invalid_argument, [&] { lib::math::mcmc<double> k(c); });
        c.burn_in = c.n_iter + 1;
        CHECK_THROWS_AS(std::invalid_argument, [&] { lib::math::mcmc<double> k(c); });

        cfg_t ok;
        ok.n_iter = 10; ok.burn_in = 1; ok.thin = 1; ok.seed = 0;
        lib::math::mcmc<double> fresh(ok);
        CHECK(fresh.seed_observe() != 0);              // 0 = lib::seed() 新流，永不返回 0

        ok.seed = 42;
        lib::math::mcmc<double> fixed(ok);
        CHECK(fixed.seed_observe() == 42);
    }

    // ---------------------------------------------------------------- [2]
    void test_result_shape()
    {
        section("mcmc_result shape / views / accept_rate");
        const cfg_t c = small_cfg();
        lib::math::mcmc<double> k(c);
        const auto r = k.run(normal_log_pi, std::vector<double>{ 0.5 });
        const size_t rows = expected_rows(c);
        const size_t post = c.n_iter - c.burn_in;

        CHECK(r.n_rows == rows);
        CHECK(r.size() == rows);
        CHECK(r.dim() == 1);
        CHECK(r.flat.size() == rows * r.dim());
        CHECK(!r.empty());
        CHECK(r.get_all_ref().size() == r.flat.size());
        CHECK(r.get_all_ref().data() == r.flat.data());
        CHECK(r.at(0, 0) == r.flat.front());
        CHECK(r.at(rows - 1, 0) == r.flat.back());

        const auto ax = r.axis(0);
        CHECK(ax.size() == rows);
        bool same = true;
        for (size_t i = 0; i < rows; ++i) { same = same && (ax[i] == r.at(i, 0)); }
        CHECK(same);

        CHECK_THROWS_AS(std::out_of_range, [&] { (void)r.at(rows, 0); });
        CHECK_THROWS_AS(std::out_of_range, [&] { (void)r.at(0, 1); });

        CHECK(r.accept_rate > 0.0 && r.accept_rate < 1.0);
        CHECK(r.n_accepted >= r.n_accepted_post);
        CHECK(r.n_accepted_post <= post);
        CHECK_NEAR(r.accept_rate, double(r.n_accepted_post) / double(post), 1e-15);

        bool finite = true;
        for (double v : r.flat) { finite = finite && std::isfinite(v); }
        CHECK(finite);
    }

    // ---------------------------------------------------------------- [3]
    void test_overload_equivalence()
    {
        section("2-arg run == 4-arg run(default_random_walk, symmetric_logq), bit-for-bit");
        const cfg_t c = small_cfg();
        const std::vector<double> x0{ 0.3 };

        lib::math::mcmc<double> a(c), b(c), d(c);
        const auto r1 = a.run(normal_log_pi, x0);
        const auto r2 = b.run(normal_log_pi, x0,
            lib::math::mcmc<double>::default_random_walk(c.sigma),
            lib::math::mcmc<double>::symmetric_logq());
        const auto r3 = d.run(normal_log_pi, x0);      // 同 seed 的第三个 kernel

        CHECK(r1.flat == r2.flat);
        CHECK(r1.flat == r3.flat);
        CHECK(r1.n_accepted == r2.n_accepted);
        CHECK(r1.n_accepted_post == r2.n_accepted_post);
        CHECK(r1.accept_rate == r2.accept_rate);
        CHECK(r1.n_rows == r2.n_rows);

        cfg_t other = c;
        other.seed = c.seed + 1;
        lib::math::mcmc<double> e(other);
        const auto r4 = e.run(normal_log_pi, x0);
        CHECK(r1.flat != r4.flat);                     // 显式非 0 seed 决定整条流
    }

    // ---------------------------------------------------------------- [4]
    void test_statistics_and_rhat()
    {
        section("statistical free functions on a long standard-normal chain");
        cfg_t c;
        c.n_iter = 60000; c.burn_in = 2000; c.thin = 10;
        c.sigma = 1.0; c.seed = 20240101;
        lib::math::mcmc<double> k(c);
        const auto r = k.run(normal_log_pi, std::vector<double>{ 0.0 });
        const auto ax = r.axis(0);
        const auto s = view(ax);

        const double m = lib::math::mean<double>(s);
        const double v = lib::math::variance<double>(s);
        const double a1 = lib::math::lag1_autocorr<double>(s);
        const double e = lib::math::ess<double>(s);

        CHECK_NEAR(m, 0.0, 0.15);
        CHECK_NEAR(v, 1.0, 0.20);
        CHECK(a1 > -1.0 && a1 < 1.0);
        CHECK(e > 0.0);
        CHECK(e <= double(ax.size()) * 2.0);          // Geyer positive sequence，噪声可轻微 inflate
        CHECK_NEAR(lib::math::autocov<double>(s, 0),
            v * double(s.size() - 1) / double(s.size()), 1e-12);

        const auto ea = lib::math::ess_all<double>(r);
        CHECK(ea.size() == r.dim());
        CHECK(ea[0] == e);                            // 同函数、同输入 -> 位级相等

        cfg_t c2 = c; c2.seed = 909090;
        lib::math::mcmc<double> k2(c2);
        const auto ax2 = k2.run(normal_log_pi, std::vector<double>{ 0.0 }).axis(0);
        std::vector<std::vector<double>> chains{ ax, ax2 };
        const double rh = lib::math::rhat<double>(
            std::span<const std::vector<double>>(chains.data(), chains.size()));
        CHECK(std::isfinite(rh) && rh > 0.9 && rh < 1.2);

        std::vector<std::vector<double>> one{ ax };
        CHECK_THROWS_AS(std::invalid_argument, [&]
            { (void)lib::math::rhat<double>(
                std::span<const std::vector<double>>(one.data(), one.size())); });
        std::vector<std::vector<double>> short_c{ { 1.0 },{ 1.0 } };
        CHECK_THROWS_AS(std::invalid_argument, [&]
            { (void)lib::math::rhat<double>(
                std::span<const std::vector<double>>(short_c.data(), short_c.size())); });
        std::vector<std::vector<double>> flat_c{ { 2, 2, 2, 2 },{ 2, 2, 2, 2 } };
        CHECK_THROWS_AS(std::logic_error, [&]
            { (void)lib::math::rhat<double>(
                std::span<const std::vector<double>>(flat_c.data(), flat_c.size())); });
    }

    // ---------------------------------------------------------------- [5]
    void test_edge_numeric()
    {
        section("degenerate / hand-computed numeric edges");
        const std::span<const double> empty{};
        CHECK(std::isnan(lib::math::mean<double>(empty)));
        CHECK(std::isnan(lib::math::variance<double>(empty)));
        CHECK(lib::math::autocov<double>(empty, 0) == 0.0);
        CHECK(lib::math::lag1_autocorr<double>(empty) == 0.0);
        CHECK(lib::math::ess<double>(empty) == 0.0);

        const std::vector<double> one{ 3.0 };
        CHECK(lib::math::mean<double>(view(one)) == 3.0);
        CHECK(std::isnan(lib::math::variance<double>(view(one))));
        CHECK(lib::math::autocov<double>(view(one), 0) == 0.0);
        CHECK(lib::math::lag1_autocorr<double>(view(one)) == 0.0);
        CHECK(lib::math::ess<double>(view(one)) == 0.0);

        const std::vector<double> four{ 1, 2, 3, 4 };
        const auto s = view(four);
        CHECK_NEAR(lib::math::mean<double>(s), 2.5, 1e-12);
        CHECK_NEAR(lib::math::variance<double>(s), 5.0 / 3.0, 1e-12);
        CHECK_NEAR(lib::math::autocov<double>(s, 0), 1.25, 1e-12);
        CHECK_NEAR(lib::math::autocov<double>(s, 1), 0.3125, 1e-12);
        CHECK_NEAR(lib::math::lag1_autocorr<double>(s), 0.25, 1e-12);
        CHECK(lib::math::autocov<double>(s, 4) == 0.0);       // lag >= n
        CHECK(lib::math::autocov<double>(s, 99) == 0.0);
        // lag=1 的 pair = (0.3125 + (-0.375)) / 1.25 < 0 -> 立即截断, ess == n
        CHECK_NEAR(lib::math::ess<double>(s), 4.0, 1e-12);

        const std::vector<double> constant{ 2, 2, 2, 2, 2 };
        const auto sc = view(constant);
        CHECK(lib::math::variance<double>(sc) == 0.0);
        CHECK(lib::math::lag1_autocorr<double>(sc) == 0.0);
        CHECK(lib::math::ess<double>(sc) == 0.0);

        // thin 大到只剩一行：variance 返回 NaN，mean 仍可用
        cfg_t c;
        c.n_iter = 100; c.burn_in = 10; c.thin = 1000; c.seed = 7;
        lib::math::mcmc<double> k(c);
        const auto r = k.run(normal_log_pi, std::vector<double>{ 0.0 });
        CHECK(r.n_rows == 1);
        CHECK(std::isfinite(lib::math::mean<double>(view(r.axis(0)))));
        CHECK(std::isnan(lib::math::variance<double>(view(r.axis(0)))));
        CHECK(lib::math::ess<double>(view(r.axis(0))) == 0.0);
    }

    // ---------------------------------------------------------------- [6]
    struct bad_after_first
    {
        double bad;
        mutable int calls = 0;
        double operator()(const std::vector<double>& x) const
        {
            if (++calls > 1) { return bad; }         // 第一次是 lp_x，之后是 lp_y
            return -0.5 * x[0] * x[0];
        }
    };
    struct bad_log_q
    {
        double value;
        double operator()(const std::vector<double>&, const std::vector<double>&) const
        {
            return value;
        }
    };

    void test_reject_and_errors()
    {
        section("-Inf is a valid reject; NaN/+Inf and log_q errors are not swallowed");
        cfg_t c;
        c.n_iter = 300; c.burn_in = 20; c.thin = 5; c.sigma = 1.2; c.seed = 31337;

        // 半直线支持集：log_pi 在 x<0 返回 -Inf，初始状态必须有限
        auto half = [](const std::vector<double>& x) -> double
            {
                if (x[0] < 0.0) { return -inf(); }
                return -0.5 * x[0] * x[0];
            };
        lib::math::mcmc<double> k(c);
        const auto r = k.run(half, std::vector<double>{ 1.0 });
        CHECK(r.n_rows == expected_rows(c));
        bool on_support = true;
        for (double v : r.flat) { on_support = on_support && (v >= 0.0); }
        CHECK(on_support);                             // 负候选全部被拒绝，状态从未越界

        CHECK_THROWS_AS(std::invalid_argument, [&]
            { lib::math::mcmc<double> t(c); (void)t.run(normal_log_pi, std::vector<double>{}); });

        // 初始 lp_x 非有限：check_isinf_or_isnan 在循环开始前抛
        CHECK_THROWS_AS(std::runtime_error, [&]
            { lib::math::mcmc<double> t(c); (void)t.run(half, std::vector<double>{ -1.0 }); });
        auto nan_pi = [](const std::vector<double>&) -> double { return nan(); };
        CHECK_THROWS_AS(std::runtime_error, [&]
            { lib::math::mcmc<double> t(c); (void)t.run(nan_pi, std::vector<double>{ 0.0 }); });

        // 候选 lp_y 的 NaN / +Inf 抛 "log_pi returned NaN or +Inf"
        bool caught = false; std::string msg;
        try
        {
            lib::math::mcmc<double> t(c);
            (void)t.run(bad_after_first{ nan() }, std::vector<double>{ 0.0 });
        }
        catch (const std::runtime_error& e) { caught = true; msg = e.what(); }
        CHECK(caught);
        CHECK(msg.find("log_pi returned NaN or +Inf") != std::string::npos);
        CHECK_THROWS_AS(std::runtime_error, [&]
            { lib::math::mcmc<double> t(c); (void)t.run(bad_after_first{ inf() }, std::vector<double>{ 0.0 }); });

        // log_q 的 NaN / +Inf 抛 "log_q returned NaN or +Inf"
        auto rw = lib::math::mcmc<double>::default_random_walk(c.sigma);
        CHECK_THROWS_AS(std::runtime_error, [&]
            { lib::math::mcmc<double> t(c);
        (void)t.run(normal_log_pi, std::vector<double>{ 0.0 }, rw, bad_log_q{ nan() }); });
        CHECK_THROWS_AS(std::runtime_error, [&]
            { lib::math::mcmc<double> t(c);
        (void)t.run(normal_log_pi, std::vector<double>{ 0.0 }, rw, bad_log_q{ inf() }); });
    }

    // ---------------------------------------------------------------- [7]
    void test_bayesian_consumes_mcmc()
    {
        section("bayesian.h really consumes mcmc_result<T>");
        lib::math::bayesian<double> model(2.0, 1.0);
        model.update(3, 2.0);
        model.update(5, 3.0);
        // shape = 2+8 = 10, rate = 1+5 = 6

        cfg_t c;
        c.n_iter = 20000; c.burn_in = 1000; c.thin = 10;
        c.sigma = 0.6; c.seed = 424242;

        const auto s = model.summarize_posterior(c, std::vector<double>{ 0.0 });
        CHECK(s.chain.dim() == 1);
        CHECK(s.n_rows == s.chain.n_rows);
        CHECK_NEAR(s.mean_closed, model.mean(), 1e-12);
        CHECK(s.ess_ > 0.0);
        CHECK(s.mcse_theta > 0.0);
        CHECK(s.mcse_lambda > 0.0);
        CHECK_NEAR(s.mean_mc, model.mean(), 0.15);
        CHECK_NEAR(s.accept_rate, s.chain.accept_rate, 1e-15);

        // 同 cfg / 同 seed 的 run_posterior 必须给出位级相同的链
        const auto r = model.run_posterior(c, std::vector<double>{ 0.0 });
        CHECK(r.flat == s.chain.flat);

        // log_pdf - log_pi == a*ln(b) - lgamma(a)：常数只在 log_alpha 里被抵消
        CHECK_NEAR(model.log_pdf(1.2) - model.log_pi(1.2),
            model.shape() * std::log(model.rate()) - std::lgamma(model.shape()),
            1e-12);
    }

    // ---------------------------------------------------------------- [8]
    void test_float_instantiation()
    {
        section("T = float instantiation");
        lib::math::mcmcconfig<float> c;
        c.n_iter = 200; c.burn_in = 20; c.thin = 5; c.sigma = 0.8f; c.seed = 99;
        lib::math::mcmc<float> k(c);
        const auto r = k.run(normal_log_pi, std::vector<float>{ 0.0f });
        CHECK(r.dim() == 1);
        CHECK(r.n_rows == 36);
        const auto ax = r.axis(0);
        const float m = lib::math::mean<float>(
            std::span<const float>(ax.data(), ax.size()));
        CHECK(std::isfinite(m));
        CHECK(lib::math::ess_all<float>(r).size() == 1);
    }
} // namespace

int main()
{
    test_config_validation();
    test_result_shape();
    test_overload_equivalence();
    test_statistics_and_rhat();
    test_edge_numeric();
    test_reject_and_errors();
    test_bayesian_consumes_mcmc();
    test_float_instantiation();

    std::cout << "\n[test_mcmc] " << (g_checks - g_failed) << " / " << g_checks
        << " checks passed";
    if (g_failed) { std::cout << "  -- " << g_failed << " FAILED"; }
    std::cout << '\n';
    return g_failed ? 1 : 0;
}
