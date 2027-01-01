// test_mcmc_par.cpp -- Regression tests for lib::threadpool::mcmc<T> (and its consumption by bayesian_par)
//
// Build and run (library is header-only, C++20, requires -pthread):
//   g++ -std=c++20 -O2 -pthread -I/data/inputs test_mcmc_par.cpp -o test_mcmc_par && ./test_mcmc_par
//
// Coverage:
//   [1] Constructor guard (m >= 2), require_ready guard when run_chains not called, parameter exceptions
//   [2] Normal multi-chain execution: n_rows / axis / rhat / ess(j) / accept_rate(j) / mean_mc / mcse
//       -- mean_mc is bit-for-bit identical to mean(exp(theta)), mcse is bit-for-bit identical to the consolidate formula
//   [3] Core contract: same (base_seed, m, cfg) yields bit-for-bit identical diagnostics for W=1/3/8
//   [4] run_chains_from with multiple starting points, re-running on the same executor, different base_seed produces different streams
//   [5] Worker exceptions are not swallowed: wait_all() rethrows the first task exception
//   [6] Real consumption of mcmc_par by bayesian_par (summarize fields are consistent with forwarded queries)
//   [7] Template instantiation for T = float

#include "stat/mcmc_par.h"
#include "stat/bayesian_par.h"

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

    inline constexpr auto normal_log_pi = [](const auto& x)
        {
            using R = std::remove_cvref_t<decltype(x[0])>;
            R s = R(0);
            for (R v : x) { s += v * v; }
            return R(-0.5) * s;
        };

    using cfg_t = lib::math::mcmcconfig<double>;
    using par_t = lib::threadpool::mcmc<double>;

    cfg_t base_cfg(uint64_t ignored_seed = 777)
    {
        cfg_t c;
        c.n_iter = 8000;
        c.burn_in = 1000;
        c.thin = 10;
        c.sigma = 0.9;
        c.seed = ignored_seed;              // mcmc_par 构造里被强制置 0（忽略）
        return c;
    }

    std::span<const double> view(const std::vector<double>& v)
    {
        return std::span<const double>(v.data(), v.size());
    }

    // ---------------------------------------------------------------- [1]
    void test_ctor_and_guards()
    {
        section("constructor / require_ready / argument guards");
        const cfg_t c = base_cfg();

        CHECK_THROWS_AS(std::invalid_argument, [&] { par_t p(c, 1, 2, 42); });
        CHECK_THROWS_AS(std::invalid_argument, [&] { par_t p(c, 0, 2, 42); });

        par_t p(c, 3, 2, 42);
        CHECK(p.n_chains() == 3);
        CHECK(p.n_rows() == 0);

        CHECK_THROWS_AS(std::logic_error, [&] { (void)p.rhat(); });
        CHECK_THROWS_AS(std::logic_error, [&] { (void)p.ess(0); });
        CHECK_THROWS_AS(std::logic_error, [&] { (void)p.accept_rate(0); });
        CHECK_THROWS_AS(std::logic_error, [&] { (void)p.mean_mc(); });
        CHECK_THROWS_AS(std::logic_error, [&] { (void)p.mcse(); });
        CHECK_THROWS_AS(std::logic_error, [&] { (void)p.axis(0); });

        CHECK_THROWS_AS(std::invalid_argument, [&]
            { p.run_chains(normal_log_pi, std::vector<double>{}); });

        const std::vector<std::vector<double>> wrong_size{ { 0.0 },{ 0.0 } };
        CHECK_THROWS_AS(std::invalid_argument, [&]
            { p.run_chains_from(normal_log_pi, wrong_size); });
        const std::vector<std::vector<double>> empty_start{ { 0.0 },{},{ 0.0 } };
        CHECK_THROWS_AS(std::invalid_argument, [&]
            { p.run_chains_from(normal_log_pi, empty_start); });
    }

    // ---------------------------------------------------------------- [2]
    void test_normal_run()
    {
        section("multi-chain run: diagnostics & consolidate identities");
        const cfg_t c = base_cfg();
        const size_t m = 4;
        const size_t per_chain = (c.n_iter - c.burn_in + c.thin - 1) / c.thin;  // 700

        par_t p(c, m, 2, 0xC0FFEEULL);
        p.run_chains(normal_log_pi, std::vector<double>{ 0.0 });

        CHECK(p.n_chains() == m);
        CHECK(p.n_rows() == m * per_chain);       // flat_ 是 chain-major 的池化 theta
        const auto th = p.axis(0);
        CHECK(th.size() == p.n_rows());

        const double rh = p.rhat();
        CHECK(std::isfinite(rh) && rh > 0.9 && rh < 1.2);

        double ess_sum = 0.0, ar_sum = 0.0;
        for (size_t j = 0; j < m; ++j)
        {
            const double e = p.ess(j), a = p.accept_rate(j);
            CHECK(std::isfinite(e) && e > 0.0);
            CHECK(a >= 0.0 && a <= 1.0);
            ess_sum += e; ar_sum += a;
        }
        CHECK_THROWS_AS(std::invalid_argument, [&] { (void)p.ess(m); });
        CHECK_THROWS_AS(std::invalid_argument, [&] { (void)p.accept_rate(m); });
        CHECK_THROWS_AS(std::invalid_argument, [&] { (void)p.axis(1); });

        const double mm = p.mean_mc(), mc = p.mcse();
        CHECK(std::isfinite(mm) && mm > 0.0);
        CHECK(std::isfinite(mc) && mc > 0.0 && mc < mm);

        // mean_mc = mean(exp(theta_i)) pointwise，绝不是 exp(mean(theta))
        std::vector<double> lam;
        lam.reserve(th.size());
        for (double v : th) { lam.push_back(std::exp(v)); }
        CHECK(mm == lib::math::mean<double>(view(lam)));
        CHECK_NEAR(mm, std::exp(0.5), 0.35);       // theta ~ N(0,1) -> E[exp(theta)] = e^0.5
        const double theta_mean = lib::math::mean<double>(view(th));
        CHECK(std::fabs(mm - std::exp(theta_mean)) > 0.2);   // Jensen gap 明显可见

        // mcse = sqrt(variance(exp theta) / sum_j ess_j)，与 consolidate 位级一致
        CHECK(mc == std::sqrt(lib::math::variance<double>(view(lam)) / ess_sum));

        // 打印一次诊断，方便人工核对收敛数量级
        std::cout << "       rhat=" << rh << "  mean_mc=" << mm
            << "  mcse=" << mc << "  ess_total=" << ess_sum
            << "  accept_rate_avg=" << ar_sum / double(m) << '\n';
    }

    // ---------------------------------------------------------------- [3]
    struct snapshot
    {
        double rhat{}, mean_mc{}, mcse{};
        std::vector<double> ess, accept_rate, axis;
        size_t rows{};
    };

    snapshot take(const cfg_t& c, size_t m, size_t W, uint64_t base_seed)
    {
        snapshot s;
        par_t p(c, m, W, base_seed);
        p.run_chains(normal_log_pi, std::vector<double>{ 0.0 });
        s.rhat = p.rhat();
        s.mean_mc = p.mean_mc();
        s.mcse = p.mcse();
        for (size_t j = 0; j < m; ++j)
        {
            s.ess.push_back(p.ess(j));
            s.accept_rate.push_back(p.accept_rate(j));
        }
        s.axis = p.axis(0);
        s.rows = p.n_rows();
        return s;                                 // p 在此析构（kill()），快照独立持有
    }

    void compare_bitwise(const snapshot& a, const snapshot& b, const char* tag)
    {
        ++g_checks;
        const bool ok = a.rhat == b.rhat && a.mean_mc == b.mean_mc &&
            a.mcse == b.mcse && a.ess == b.ess &&
            a.accept_rate == b.accept_rate && a.axis == b.axis &&
            a.rows == b.rows;
        if (!ok) { report(tag, __LINE__, "snapshots differ"); }
    }

    void test_W_scheduling_invariance()
    {
        section("scheduling invariance: W = 1 / 3 / 8 give bit-identical diagnostics");
        const cfg_t c = base_cfg();
        const size_t m = 4;
        const uint64_t base_seed = 0xC0FFEEULL;

        const snapshot s1 = take(c, m, 1, base_seed);   // 单 worker 顺序认领全部链
        const snapshot s3 = take(c, m, 3, base_seed);
        const snapshot s8 = take(c, m, 8, base_seed);   // W > m

        compare_bitwise(s1, s3, "W=1 vs W=3");
        compare_bitwise(s1, s8, "W=1 vs W=8");
        CHECK(s1.rows == m * ((c.n_iter - c.burn_in + c.thin - 1) / c.thin));
    }

    // ---------------------------------------------------------------- [4]
    void test_rerun_and_starts()
    {
        section("run_chains_from / re-run / base_seed matters");
        cfg_t c = base_cfg();
        c.n_iter = 1200; c.burn_in = 100; c.thin = 5; c.seed = 0;
        const size_t m = 4;

        par_t p(c, m, 2, 0xABCDEFULL);
        p.run_chains_from(normal_log_pi,
            std::vector<std::vector<double>>{ {-2.0}, { -0.5 }, { 0.5 }, { 3.0 } });
        CHECK(p.n_rows() == m * ((c.n_iter - c.burn_in + c.thin - 1) / c.thin));
        CHECK(std::isfinite(p.rhat()) && p.rhat() > 0.9 && p.rhat() < 1.3);
        const auto first = p.axis(0);

        // 同一 executor 可重跑（clear_derived）：不同起点 -> 不同轨迹
        p.run_chains(normal_log_pi, std::vector<double>{ 0.0 });
        CHECK(p.n_rows() == first.size());
        CHECK(p.axis(0) != first);
        CHECK(std::isfinite(p.mean_mc()));
        CHECK(std::isfinite(p.mcse()));

        // base_seed 决定每条链的 derive_seed(base, j)
        par_t q(c, m, 2, 0xABCDEEULL);
        q.run_chains(normal_log_pi, std::vector<double>{ 0.0 });
        CHECK(p.axis(0) != q.axis(0));
    }

    // ---------------------------------------------------------------- [5]
    struct bad_after_first
    {
        mutable int calls = 0;
        double operator()(const std::vector<double>& x) const
        {
            if (++calls > 1) { return std::numeric_limits<double>::quiet_NaN(); }
            return -0.5 * x[0] * x[0];
        }
    };

    void test_worker_exceptions()
    {
        section("worker exception is rethrown by wait_all (not swallowed)");
        cfg_t c = base_cfg();
        c.n_iter = 200; c.burn_in = 10; c.thin = 2;
        par_t p(c, 3, 2, 0x1234ULL);

        bool caught = false;
        std::string msg;
        try { p.run_chains(bad_after_first{}, std::vector<double>{ 0.0 }); }
        catch (const std::runtime_error& e) { caught = true; msg = e.what(); }
        catch (const std::exception& e) { msg = e.what(); }
        CHECK(caught);
        CHECK(msg.find("log_pi returned NaN or +Inf") != std::string::npos);
    }

    // ---------------------------------------------------------------- [6]
    void test_bayesian_par_link()
    {
        section("bayesian_par.h consumes mcmc_par.h");
        lib::math::bayesian<double> model(2.0, 1.0);
        model.update(3, 2.0);
        model.update(5, 3.0);
        // shape = 10, rate = 6, mean_closed = 10/6

        cfg_t c;
        c.n_iter = 6000; c.burn_in = 600; c.thin = 5;
        c.sigma = 0.8; c.seed = 999;                    // 被 mcmc_par 忽略
        const size_t m = 3;

        CHECK_THROWS_AS(std::invalid_argument, [&]
            { lib::threadpool::bayesian<double> bad(model, c, 1, 2, 1); });

        lib::threadpool::bayesian<double> bp(model, c, m, 2, 0x5EEDULL);
        CHECK(bp.n_chains() == m);
        CHECK_THROWS_AS(std::logic_error, [&] { (void)bp.rhat(); });

        bp.run_chains(std::vector<double>{ 0.0 });
        CHECK_THROWS_AS(std::invalid_argument, [&]
            { bp.run_chains(std::vector<double>{}); });

        const auto s = bp.summarize();
        CHECK(s.theta == bp.axis(0));
        CHECK(s.mean_closed == bp.mean());
        CHECK(s.sd_closed == bp.sd());
        CHECK(s.mean_mc == bp.mean_mc());
        CHECK(s.mcse_lambda == bp.mcse());
        CHECK(s.rhat == bp.rhat());

        double e_sum = 0.0, ar_sum = 0.0;
        for (size_t j = 0; j < m; ++j) { e_sum += bp.ess(j); ar_sum += bp.accept_rate(j); }
        CHECK(s.ess_total == e_sum);
        CHECK_NEAR(s.accept_rate, ar_sum / double(m), 1e-15);
        CHECK(s.n_rows == bp.n_rows());
        CHECK_NEAR(s.mean_mc, s.mean_closed, 0.30);
        CHECK(std::isfinite(s.mcse_lambda) && s.mcse_lambda > 0.0);

        // 密度族转发与 model 一致
        CHECK_NEAR(bp.log_pdf(1.2), model.log_pdf(1.2), 1e-15);
        CHECK_NEAR(bp.quantile(0.5), model.quantile(0.5), 1e-10);
    }

    // ---------------------------------------------------------------- [7]
    void test_float_instantiation()
    {
        section("T = float instantiation");
        lib::math::mcmcconfig<float> c;
        c.n_iter = 300; c.burn_in = 20; c.thin = 5; c.sigma = 0.8f; c.seed = 0;
        lib::threadpool::mcmc<float> p(c, 2, 2, 77);
        p.run_chains(normal_log_pi, std::vector<float>{ 0.0f });
        CHECK(p.n_chains() == 2);
        CHECK(p.n_rows() > 0);
        CHECK(std::isfinite(p.rhat()));
        CHECK(std::isfinite(p.mean_mc()));
        CHECK(p.axis(0).size() == p.n_rows());
    }
} // namespace

int main()
{
    test_ctor_and_guards();
    test_normal_run();
    test_W_scheduling_invariance();
    test_rerun_and_starts();
    test_worker_exceptions();
    test_bayesian_par_link();
    test_float_instantiation();

    std::cout << "\n[test_mcmc_par] " << (g_checks - g_failed) << " / " << g_checks
        << " checks passed";
    if (g_failed) { std::cout << "  -- " << g_failed << " FAILED"; }
    std::cout << '\n';
    return g_failed ? 1 : 0;
}
