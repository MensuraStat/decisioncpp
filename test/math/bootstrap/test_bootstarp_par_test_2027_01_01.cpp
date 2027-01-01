// test_bootstrap_par.cpp -- bootstrap 主题（并行侧）回归测试
//
// 编译运行（库为 header-only，C++20，需要 -pthread）：
//   g++ -std=c++20 -O2 -pthread -I/data/inputs test_bootstrap_par.cpp -o test_bootstrap_par && ./test_bootstrap_par
//
// 覆盖：
//   [1] stat_callback：三种 callable 形态 / 拷贝克隆 / 空回调抛错
//   [2] 构造与参数守卫：null pool、空数据、0 range、fit_with 守卫、空报告
//   [3] 核心契约：(seed, range) 是复现键，W 与 CHUNK 变化结果 bit-for-bit 相同
//   [4] 与串行流不同；逐轮 reseed(seed_for(base, i)) 可精确重现 par 的每一轮
//   [5] fit_process / fit_mean / fit_variance / incoming / 状态查询 / release
//   [6] 通道 (b)：fit_with 与通道 (a) 的 fit 在 n=2^k 时位级一致（mulhi64 == Lemire）
//   [7] 异常不被吞：worker 异常由 wait_all 重新抛出，且后续 batch 仍可用
//   [8] 共享 thread_runner：两个 executor 顺序跑，各自拿到自己的 batch
//   [9] linear_regression_par 的 row-bootstrap：W 不变性、result 全字段、fit_bootstrap、get_result 守卫
//   [10] T = float 实例化

#include "stat/bootstrap_par.h"
#include "stat/bootstrap.h"
#include "stat/bootstrap_model.h"
#include "stat/linear_regression_par.h"
#include "stat/regression_bootstrap.h"
#include "stat/thread_runner.h"
#include "stat/tile.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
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

    using parboot_t = lib::threadpool::bootstrap<double>;
    using serboot_t = lib::math::bootstrap<double>;
    using proc_t = typename serboot_t::get_all_process;
    using emp_t = lib::math::empirical<double>;
    using cb_t = lib::threadpool::stat_callback<double>;

    const std::vector<double> x8{ 1, 2, 3, 4, 5, 6, 7, 8 };
    const uint64_t BASE = 0xC0FFEEULL;

    auto mean_stat = [](std::span<const double> s) -> double
        {
            return std::accumulate(s.begin(), s.end(), 0.0) / double(s.size());
        };
    auto ptr_stat = [](const double* p, size_t n) -> double
        {
            return std::accumulate(p, p + n, 0.0) / double(n);
        };
    auto vec_stat = [](const std::vector<double>& v) -> double
        {
            return std::accumulate(v.begin(), v.end(), 0.0) / double(v.size());
        };
    auto var_stat = [](std::span<const double> s) -> double
        {
            double m = 0.0, m2 = 0.0;
            for (size_t i = 0; i < s.size(); ++i)
            {
                const double d = s[i] - m;
                m += d / double(i + 1);
                m2 += d * (s[i] - m);
            }
            return m2 / double(s.size() - 1);
        };

    std::span<const double> view(const std::vector<double>& v)
    {
        return std::span<const double>(v.data(), v.size());
    }
    double nan() { return std::numeric_limits<double>::quiet_NaN(); }

    // ---------------------------------------------------------------- [1]
    void test_stat_callback()
    {
        section("stat_callback: three callable forms, clone, empty guard");
        const std::vector<double> v{ 1, 2, 3, 4 };
        cb_t c1(mean_stat), c2(ptr_stat), c3(vec_stat);
        CHECK(static_cast<bool>(c1));
        CHECK(c1(v.data(), v.size()) == 2.5);
        CHECK(c2(v.data(), v.size()) == 2.5);
        CHECK(c3(v.data(), v.size()) == 2.5);

        cb_t copy = c1;                              // clone()
        CHECK(copy(v.data(), v.size()) == 2.5);
        cb_t assigned;
        assigned = c1;
        CHECK(assigned(v.data(), v.size()) == 2.5);
        cb_t moved = std::move(copy);
        CHECK(moved(v.data(), v.size()) == 2.5);

        cb_t empty;
        CHECK(!static_cast<bool>(empty));
        CHECK_THROWS_AS(std::logic_error, [&] { (void)empty(v.data(), v.size()); });
    }

    // ---------------------------------------------------------------- [2]
    void test_guards()
    {
        section("constructor / argument guards");
        const std::shared_ptr<lib::thread_runner> null;
        CHECK_THROWS_AS(std::invalid_argument, [&] { parboot_t bad(null, 5); });

        parboot_t b(2, 7);
        const std::vector<double> empty;
        CHECK_THROWS_AS(std::invalid_argument, [&] { b.incoming(empty, 5, mean_stat, BASE); });
        CHECK_THROWS_AS(std::invalid_argument, [&] { b.incoming(x8, 0, mean_stat, BASE); });
        CHECK_THROWS_AS(std::runtime_error, [&] { (void)b.get_all_process(); });

        emp_t emp(view(x8));
        CHECK_THROWS_AS(std::invalid_argument, [&]
            { (void)b.fit_with(emp, 0, 5, mean_stat, BASE); });
        CHECK_THROWS_AS(std::invalid_argument, [&]
            { (void)b.fit_with(emp, 8, 0, mean_stat, BASE); });
        CHECK_THROWS_AS(std::invalid_argument, [&]
            { (void)b.fit(empty, 5, mean_stat, BASE); });
    }

    // ---------------------------------------------------------------- [3]
    void test_reproduction_key()
    {
        section("reproduction key = (seed, range): W / CHUNK independent, bit-for-bit");
        const size_t B = 200;
        parboot_t e1(1, 3);        // W=1,  CHUNK=3
        parboot_t e8(8, 37);       // W=8,  CHUNK=37
        parboot_t e2(2, 20000);    // W=2,  CHUNK=20000 (single block)

        const auto f1 = e1.fit(x8, B, mean_stat, BASE);
        const auto f8 = e8.fit(x8, B, mean_stat, BASE);
        const auto f2 = e2.fit(x8, B, mean_stat, BASE);

        CHECK(f1.size() == B && f8.size() == B && f2.size() == B);
        CHECK(f1.get_all() == f8.get_all());
        CHECK(f1.get_all() == f2.get_all());
        CHECK(e1.get_all() == f1.get_all());
        CHECK(e8.get_all() == f8.get_all());
        CHECK(e1.get_all_ref() == f1.get_all());
        CHECK(e8.get_all_ref() == f8.get_all());
        CHECK(e1.get_all_as<std::deque<double>>().size() == B);

        const auto p1 = e1.get_all_process(), p8 = e8.get_all_process();
        CHECK(p1.sorted == p8.sorted);
        CHECK(p1.average == p8.average);
        CHECK(p1.standard_error == p8.standard_error);
        CHECK(p1.quantile(0.1) == p8.quantile(0.1));
        CHECK_NEAR(p1.average, 4.5, 0.15);

        const auto fd = e1.fit(x8, B, mean_stat, BASE + 1);
        CHECK(fd.get_all() != f1.get_all());         // 不同 base_seed 是不同流
    }

    // ---------------------------------------------------------------- [4]
    void test_serial_vs_par_stream()
    {
        section("par stream differs from serial; round-by-round replay is exact");
        const size_t B = 60;
        parboot_t par(4, 7);
        const auto pf = par.fit(x8, B, mean_stat, BASE);

        serboot_t ser(64, BASE);
        ser.incoming(x8, B, mean_stat);
        CHECK(pf.get_all() != ser.get_all());       // 声明：seed_for(base,i) != 单条串行流

        // 逐轮用 seed_for(base, i) 重播，必须位级重现 par 的 flat_data[round]
        std::vector<double> replay;
        replay.reserve(B);
        serboot_t one(1);
        const std::span<const double> sp = view(x8);
        for (size_t i = 0; i < B; ++i)
        {
            one.reset();
            one.rng_reseed(lib::seed_for(BASE, i));
            one.incoming(sp, 1, mean_stat);
            replay.push_back(one.get_all()[0]);
        }
        CHECK(replay == pf.get_all());
        CHECK(par.get_all() == replay);
    }

    // ---------------------------------------------------------------- [5]
    void test_surface()
    {
        section("full surface: fit_process / fit_mean / fit_variance / incoming / release");
        parboot_t b(3, 11);
        const size_t B = 120;

        const auto pp = b.fit_process(x8, B, mean_stat, BASE);
        const auto fp = b.fit(x8, B, mean_stat, BASE).process();
        CHECK(pp.size() == B);
        CHECK(pp.sorted == fp.sorted);
        CHECK(pp.average == fp.average);
        CHECK(pp.standard_error == fp.standard_error);
        CHECK(pp.confidence_interval().first == fp.confidence_interval().first);

        CHECK(b.fit_mean(x8, B, BASE) == b.fit(x8, B, mean_stat, BASE).average());
        CHECK(b.fit_variance(x8, B, BASE) == b.fit(x8, B, var_stat, BASE).variance());

        b.incoming(x8, 30, mean_stat, BASE);        // void 接口只 publish 状态
        CHECK(b.get_all().size() == 30);
        CHECK(b.get_all_ref().size() == 30);
        CHECK(b.get_all_as<std::deque<double>>().size() == 30);
        const auto gp = b.get_all_process();
        CHECK(gp.size() == 30);
        CHECK(gp.average == b.fit(x8, 30, mean_stat, BASE).average());

        b.release();
        CHECK(b.get_all().empty());
        CHECK(b.get_all_ref().empty());
        CHECK_THROWS_AS(std::runtime_error, [&] { (void)b.get_all_process(); });
        const auto again = b.fit(x8, 30, mean_stat, BASE);
        CHECK(again.size() == 30);                 // release 后仍可继续跑
    }

    // ---------------------------------------------------------------- [6]
    void test_fit_with_channel_b()
    {
        section("channel (b): fit_with == fit when n is a power of two");
        parboot_t b(4, 13);
        const size_t B = 100;
        emp_t emp(view(x8));

        const auto fw = b.fit_with(emp, 8, B, mean_stat, BASE);
        const auto f = b.fit(x8, B, mean_stat, BASE);
        CHECK(fw.size() == B);
        CHECK(fw.get_all() == f.get_all());        // mulhi64 与 Lemire 在 n=8 时一致
        CHECK(b.get_all() == f.get_all());         // 最后一次 publish 来自 fit

        const auto fwp = b.fit_with_process(emp, 8, B, mean_stat, BASE);
        const auto fwp2 = b.fit_with(emp, 8, B, mean_stat, BASE).process();
        CHECK(fwp.sorted == fwp2.sorted);
        CHECK(fwp.average == fwp2.average);

        // n 与 B 决定抽取规模：n=4 时统计量的取值集合发生变化
        const auto fw4 = b.fit_with(emp, 4, B, mean_stat, BASE);
        CHECK(fw4.get_all() != fw.get_all());
    }

    // ---------------------------------------------------------------- [7]
    void test_exception_propagation()
    {
        section("worker exceptions rethrown by wait_all (not swallowed)");
        parboot_t b(3, 5);
        auto boom = [](std::span<const double>) -> double
            {
                throw std::runtime_error("boom-from-stat");
            };
        bool caught = false;
        std::string msg;
        try { (void)b.fit(x8, 10, boom, BASE); }
        catch (const std::runtime_error& e) { caught = true; msg = e.what(); }
        catch (...) { msg = "wrong type"; }
        CHECK(caught);
        CHECK(msg.find("boom-from-stat") != std::string::npos);

        auto nan_stat = [](std::span<const double>) -> double { return nan(); };
        bool caught_nan = false;
        std::string msg_nan;
        try { (void)b.fit(x8, 10, nan_stat, BASE); }
        catch (const std::runtime_error& e) { caught_nan = true; msg_nan = e.what(); }
        catch (...) { msg_nan = "wrong type"; }
        CHECK(caught_nan);
        CHECK(msg_nan.find("NaN") != std::string::npos);

        // 异常之后池仍可用，且给出正常结果
        const auto ok = b.fit(x8, 20, mean_stat, BASE);
        CHECK(ok.size() == 20);
        bool finite = true;
        for (double v : ok.get_all()) { finite = finite && std::isfinite(v); }
        CHECK(finite);
    }

    // ---------------------------------------------------------------- [8]
    void test_shared_pool()
    {
        section("shared thread_runner: each executor keeps its own batch");
        auto pool = std::make_shared<lib::thread_runner>(3);
        pool->start();
        parboot_t a(pool, 7), c(pool, 11);           // 不同 CHUNK，共享 W=3

        const auto f1 = a.fit(x8, 40, mean_stat, BASE);
        const auto f2 = c.fit(x8, 40, mean_stat, BASE + 1);
        CHECK(f1.get_all() != f2.get_all());
        CHECK(a.get_all() == f1.get_all());          // 不会被另一 executor 的批次覆盖
        CHECK(c.get_all() == f2.get_all());
        const auto f3 = a.fit(x8, 40, mean_stat, BASE);
        CHECK(f3.get_all() == f1.get_all());
    }

    // ---------------------------------------------------------------- [9]
    void make_regression_data(lib::math::matrix<double>& X, std::vector<double>& y,
        size_t n)
    {
        X = lib::math::matrix<double>(n, 2);
        y.resize(n);
        for (size_t i = 0; i < n; ++i)
        {
            X(i, 0) = 1.0;
            X(i, 1) = 0.1 * double(i);
            y[i] = 2.0 + 3.0 * X(i, 1) + 0.1 * std::sin(double(i));
        }
    }

    void test_linear_regression_par()
    {
        section("linear_regression_par row-bootstrap: W invariance & result fields");
        using lrp_t = lib::threadpool::ols_regression<double>;
        lib::math::matrix<double> X(1, 1);          // matrix 无默认构造，占位后由赋值重建
        std::vector<double> y;
        make_regression_data(X, y, 30);
        const size_t B = 60, p = 2;
        const uint64_t seed = 424242ULL;

        lrp_t e1(1), e4(4);
        CHECK_THROWS_AS(std::logic_error, [&] { (void)e1.get_result(); });
        const auto flat1 = e1.run(X, y, B, seed);
        const auto flat4 = e4.run(X, y, B, seed);
        CHECK(flat1.size() == B * p && flat4.size() == B * p);
        CHECK(flat1 == flat4);                        // (seed, B) 复现，W 只决定谁领块
        CHECK(e1.get_all_ref().size() == B * p);

        const auto full = lib::math::ols_regression<double>::fit(X, y);
        const auto res = e1.get_result();
        CHECK(res.B() == B && res.p() == p);
        CHECK(res.beta() == full.beta);
        CHECK(res.beta_hat() == full.beta);
        CHECK(res.fit().beta == full.beta);
        CHECK(std::fabs(res.beta(1) - 3.0) < 0.1);
        CHECK(res.get_all().size() == B * p);
        CHECK(res.size() == B * p && !res.empty());
        CHECK(res.replicates(0).size() == B);
        CHECK(res.replicates().size() == p);
        CHECK(res.failed() == 0);

        const auto sd = res.sd(), mcse = res.mcse(), bias = res.bias();
        CHECK(sd == res.se());
        CHECK(sd.size() == p && mcse.size() == p && bias.size() == p);
        for (size_t j = 0; j < p; ++j)
        {
            CHECK(std::isfinite(sd[j]) && sd[j] > 0.0);
            CHECK_NEAR(mcse[j], sd[j] / std::sqrt(double(B)), 1e-12);
        }
        const auto ci = res.ci(), basic = res.basic_ci();
        for (size_t j = 0; j < p; ++j)
        {
            CHECK(ci[j].first <= ci[j].second);
            CHECK_NEAR(basic[j].first, 2.0 * res.beta(j) - ci[j].second, 1e-12);
            CHECK_NEAR(basic[j].second, 2.0 * res.beta(j) - ci[j].first, 1e-12);
        }
        lib::math::ols_regression<double> fitted(full);
        CHECK(res.predict(X) == fitted.predict(X));
        CHECK(std::isfinite(res.log_likelihood(y)));
        CHECK(std::isfinite(res.aic(y)) && std::isfinite(res.bic(y)));
        CHECK(res.score(X, y).size() == p);
        CHECK(std::isfinite(res.alpha()));

        // generate / fit_bootstrap 与 run 同源
        const auto gen = e1.generate(X, y, B, seed);
        CHECK(gen == flat1);
        std::vector<double> out(B * p, -1.0);
        e1.fit_bootstrap(X, y, std::span<double>(out), seed);
        CHECK(out == flat1);
        std::vector<double> bad_out(B * p + 1, -1.0);
        CHECK_THROWS_AS(std::invalid_argument, [&]
            { e1.fit_bootstrap(X, y, std::span<double>(bad_out), seed); });

        // result 自持有快照：executor 再跑一次也不影响已有 result
        const auto snap = res.get_all();
        (void)e1.run(X, y, B, seed + 1);
        CHECK(res.get_all().size() == snap.size());
        CHECK(res.beta() == full.beta);

        // 与串行 regression_bootstrap 是不同流（声明约定），只检查字段口径一致
        const auto sr = lib::math::regression_bootstrap<double>::run(X, y, B, seed);
        CHECK(sr.replicates.size() == p);
        CHECK(sr.beta_hat == full.beta);
        CHECK(sr.replicates[0].size() == B);
    }

    // ---------------------------------------------------------------- [10]
    void test_float_instantiation()
    {
        section("T = float instantiation");
        const std::vector<float> xf{ 1, 2, 4, 8 };
        auto statf = [](std::span<const float> s) -> float
            {
                return std::accumulate(s.begin(), s.end(), 0.0f) / float(s.size());
            };
        lib::threadpool::bootstrap<float> b(2, 5);
        const auto f = b.fit(xf, 20, statf, 99);
        CHECK(f.size() == 20);
        CHECK(std::isfinite(f.average()));
        CHECK(b.get_all().size() == 20);

        lib::math::matrix<float> X(12, 2);
        std::vector<float> y(12);
        for (size_t i = 0; i < 12; ++i)
        {
            X(i, 0) = 1.0f; X(i, 1) = 0.1f * float(i);
            y[i] = 2.0f + 3.0f * X(i, 1) + 0.01f;
        }
        lib::threadpool::ols_regression<float> lr(2);
        const auto flat = lr.run(X, y, 10, 77);
        CHECK(flat.size() == 20);
        CHECK(lr.get_result().beta().size() == 2);
    }
} // namespace

int main()
{
    test_stat_callback();
    test_guards();
    test_reproduction_key();
    test_serial_vs_par_stream();
    test_surface();
    test_fit_with_channel_b();
    test_exception_propagation();
    test_shared_pool();
    test_linear_regression_par();
    test_float_instantiation();

    std::cout << "\n[test_bootstrap_par] " << (g_checks - g_failed) << " / " << g_checks
        << " checks passed";
    if (g_failed) { std::cout << "  -- " << g_failed << " FAILED"; }
    std::cout << '\n';
    return g_failed ? 1 : 0;
}
