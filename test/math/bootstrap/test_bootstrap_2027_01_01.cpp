// test_bootstrap.cpp -- bootstrap theme (serial side) regression test
//
// Compile and run (library is header-only, C++20):
//   g++ -std=c++20 -O2 -pthread -I/data/inputs test_bootstrap.cpp -o test_bootstrap && ./test_bootstrap
//
// Coverage:
//   [1] math::bootstrap construction / rng interface / capacity guard / empty input / reset / release
//   [2] Channel (a) nonparametric resampling: Lemire indices, vector/span/C-array inputs, bitwise reproducibility with same seed,
//       three callable forms of invoke_stat
//   [3] Statistical layer manual values: sum/average/variance/sorted/sorted_as/R-7 quantile/interval
//   [4] get_all_process report layer: all fields, interval family, bca_interval 3-param / 2-param deleted, merge
//   [5] Exception contract: NaN/Inf statistics, capacity exceeded, empty distribution sample, incoming_raw truncation
//   [6] bootstrap_model / empirical: channel (b), fit / fit_with and channel (a) bitwise identical when n=2^k
//   [7] regression_bootstrap: coeff_result full field self-consistency and reproducibility, parameter guard
//   [8] T = float instantiation

#include "stat/bootstrap.h"
#include "stat/bootstrap_model.h"
#include "stat/regression_bootstrap.h"
#include "stat/linear_regression.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <iostream>
#include <vector>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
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

    // delete 的 2 参 bca_interval 必须在依赖上下文里检测才走 SFINAE
    template <class P>
    concept has_bca2 = requires(const P& q, double a, double b_)
    { q.bca_interval(a, b_); };

    using boot_t = lib::math::bootstrap<double>;
    using proc_t = typename boot_t::get_all_process;
    using emp_t = lib::math::empirical<double>;
    using param_t = typename emp_t::parameter;

    const std::vector<double> x8{ 1, 2, 3, 4, 5, 6, 7, 8 };
    const uint64_t seed_a = 20240101ULL;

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

    std::span<const double> view(const std::vector<double>& v)
    {
        return std::span<const double>(v.data(), v.size());
    }
    double nan() { return std::numeric_limits<double>::quiet_NaN(); }
    double inf() { return std::numeric_limits<double>::infinity(); }

    // 用独立实现重算一组有效值的样本标准差（Welford，与库同口径）
    double manual_sd(const std::vector<double>& v)
    {
        lib::math::welford<double> w;
        for (double t : v) { w.incoming(t); }
        return std::sqrt(w.variance_result());
    }
    std::vector<double> clean_of(const std::vector<double>& v)
    {
        std::vector<double> out;
        for (double t : v) { if (std::isfinite(t)) { out.push_back(t); } }
        return out;
    }
    double manual_mean(const std::vector<double>& v)
    {
        return std::accumulate(v.begin(), v.end(), 0.0) / double(v.size());
    }

    // ---------------------------------------------------------------- [1]
    void test_basics()
    {
        section("construction / rng surface / capacity / empty / reset / release");
        boot_t b(16, 777);
        CHECK(b.max_size() == 16);
        CHECK(b.empty());
        CHECK(b.size() == 0);
        CHECK(std::isnan(b.sum()));
        CHECK(std::isnan(b.average()));
        CHECK(std::isnan(b.variance()));
        CHECK(b.sorted().empty());
        CHECK(std::isnan(b.quantile(0.5)));
        CHECK(std::isnan(b.confidence_interval().first));
        CHECK(b.process().empty());

        b.rng_reseed(42);
        const uint64_t s42 = b.rng_state();
        CHECK(s42 == b.rng_engine().state());
        b.rng_discard(10);
        CHECK(b.rng_state() != s42);
        b.rng_reseed(42);
        CHECK(b.rng_state() == s42);

        boot_t cap(2);
        cap.incoming(x8, 2, mean_stat);
        CHECK(cap.size() == 2);
        CHECK_THROWS_AS(std::invalid_argument, [&] { cap.incoming(x8, 1, mean_stat); });
        CHECK(cap.size() == 2);                     // 容量检查发生在写入之前

        boot_t z(8);
        const std::vector<double> empty;
        z.incoming(empty, 5, mean_stat);
        CHECK(z.empty());
        z.incoming(x8, 0, mean_stat);
        CHECK(z.empty());

        boot_t r(16, 99);
        r.incoming(x8, 4, mean_stat);
        CHECK(r.size() == 4);
        r.reset();
        CHECK(r.empty() && r.max_size() == 16);
        r.incoming(x8, 4, mean_stat);
        CHECK(r.size() == 4);
        r.release();
        CHECK(r.empty());
        r.incoming(x8, 4, mean_stat);                // release 后仍可复用
        CHECK(r.size() == 4);
        r.shrink_to_fit();
        CHECK(r.size() == 4);
    }

    // ---------------------------------------------------------------- [2]
    void test_channel_a()
    {
        section("channel (a): nonparametric resampling & invoke_stat forms");
        boot_t a(64, seed_a);
        a.incoming(x8, 40, mean_stat);
        CHECK(a.size() == 40);
        CHECK(a.get_all().size() == 40);

        // 8 个来自 {1..8} 的抽样的均值：8*v 必为整数且落在 [8,64]
        bool legal = true;
        for (double v : a.get_all())
        {
            const double k = v * 8.0;
            legal = legal && v >= 1.0 && v <= 8.0 &&
                std::fabs(k - std::floor(k + 0.5)) < 1e-9;
        }
        CHECK(legal);
        CHECK_NEAR(a.average(), 4.5, 0.6);

        boot_t a2(64, seed_a);
        a2.incoming(x8, 40, mean_stat);
        CHECK(a.get_all() == a2.get_all());         // 同 seed 位级复现
        boot_t a3(64, seed_a + 1);
        a3.incoming(x8, 40, mean_stat);
        CHECK(a.get_all() != a3.get_all());

        const std::span<const double> sp = view(x8);
        boot_t as(64, seed_a);
        as.incoming(sp, 40, mean_stat);
        CHECK(as.get_all() == a.get_all());         // span 输入

        // 裸 C-array 作为 3 参 incoming 的实参会与 (D, B, fn, n=0) 重载歧义
        // （数组退化成 double* 后 !is_resampleable<D> 也成立），故用 std::array 覆盖同类输入。
        const std::array<double, 8> arr{ 1, 2, 3, 4, 5, 6, 7, 8 };
        boot_t ac(64, seed_a);
        ac.incoming(arr, 40, mean_stat);
        CHECK(ac.get_all() == a.get_all());         // 固定大小连续容器输入

        boot_t ap(64, seed_a), av(64, seed_a);
        ap.incoming(x8, 40, ptr_stat);
        av.incoming(x8, 40, vec_stat);
        CHECK(ap.get_all() == a.get_all());         // (const T*, size_t) 形态
        CHECK(av.get_all() == a.get_all());         // vector 形态

        // 统计量叠加：storage 追加而非覆盖
        a.incoming(x8, 10, mean_stat);
        CHECK(a.size() == 50);
        CHECK(a.get_all()[0] == a2.get_all()[0]);
    }

    // ---------------------------------------------------------------- [3]
    void test_statistics()
    {
        section("statistics layer: hand-computed values on {1,2,3,4,5}");
        const std::vector<double> five{ 1, 2, 3, 4, 5 };
        boot_t b(8);
        b.incoming_raw(five);
        CHECK(b.size() == 5);
        CHECK(b.sum() == 15.0);
        CHECK(b.average() == 3.0);
        CHECK_NEAR(b.variance(), 2.5, 1e-12);
        CHECK(b.sorted() == five);
        CHECK(b.get_all() == five);

        const auto dq = b.sorted_as<std::deque<double>>();
        const auto ga = b.get_all_as<std::deque<double>>();
        CHECK(dq.size() == 5 && ga.size() == 5);
        CHECK(dq.front() == 1.0 && dq.back() == 5.0);

        CHECK_NEAR(b.quantile(0.5), 3.0, 1e-12);   // R-7: idx = p*(n-1)
        CHECK_NEAR(b.quantile(0.1), 1.4, 1e-12);
        CHECK_NEAR(b.quantile(0.25), 2.0, 1e-12);
        CHECK_NEAR(b.quantile(2.0), 5.0, 1e-12);   // clamp 到 1
        CHECK_NEAR(b.quantile(-1.0), 1.0, 1e-12);  // clamp 到 0
        CHECK(std::isnan(b.quantile(nan())));
        CHECK(std::isnan(boot_t::quantile_sorted(std::vector<double>{}, 0.5)));
        CHECK(std::isnan(boot_t::quantile_sorted(five, nan())));

        const auto ci = b.confidence_interval(0.5);
        CHECK_NEAR(ci.first, 2.0, 1e-12);
        CHECK_NEAR(ci.second, 4.0, 1e-12);
        const auto ci05 = b.confidence_interval();
        CHECK_NEAR(ci05.first, boot_t::quantile_sorted(five, 0.025), 1e-15);
        CHECK_NEAR(ci05.second, boot_t::quantile_sorted(five, 0.975), 1e-15);

        // incoming_raw 超过 max_storage 时截断
        const std::vector<double> seven{ 1, 2, 3, 4, 5, 6, 7 };
        boot_t small(3);
        small.incoming_raw(seven);
        CHECK(small.size() == 3);
        CHECK(small.get_all() == std::vector<double>({ 1, 2, 3 }));
    }

    // ---------------------------------------------------------------- [4]
    void test_process()
    {
        section("get_all_process: fields, intervals, bca guard, merge");
        const std::vector<double> five{ 1, 2, 3, 4, 5 };
        boot_t b(8);
        b.incoming_raw(five);
        const proc_t p = b.process();

        CHECK(p.size() == 5 && !p.empty());
        CHECK_NEAR(p.average, 3.0, 1e-12);
        CHECK_NEAR(p.sum, 15.0, 1e-12);
        CHECK_NEAR(p.min, 1.0, 1e-12);
        CHECK_NEAR(p.max, 5.0, 1e-12);
        CHECK_NEAR(p.variance, 2.5, 1e-12);
        CHECK_NEAR(p.median, 3.0, 1e-12);
        CHECK_NEAR(p.iqr, 2.0, 1e-12);
        CHECK_NEAR(p.standard_deviation, std::sqrt(2.5), 1e-12);
        CHECK_NEAR(p.standard_error, std::sqrt(2.5) / std::sqrt(5.0), 1e-12);
        CHECK(p.mean() == p.average);
        CHECK(p.stddev() == p.standard_deviation);
        CHECK(p.se() == p.standard_error);
        CHECK(p.sorted == five);
        CHECK(p.get_all == five);
        CHECK_NEAR(p.quantile(0.1), 1.4, 1e-12);
        CHECK_NEAR(p.percentile(0.1), 1.4, 1e-12);

        const auto ci = p.confidence_interval(0.5);
        CHECK_NEAR(ci.first, 2.0, 1e-12);
        CHECK_NEAR(ci.second, 4.0, 1e-12);
        const auto basic = p.basic_interval(4.0, 0.5);
        CHECK_NEAR(basic.first, 4.0, 1e-12);       // 2*theta_hat - qhi
        CHECK_NEAR(basic.second, 6.0, 1e-12);
        CHECK_NEAR(p.bias(4.0), -1.0, 1e-12);
        const auto bc = p.bias_corrected_interval(4.0, 0.5);
        const auto bs = p.bias_shift_interval(4.0, 0.5);
        CHECK_NEAR(bc.first, 3.0, 1e-12);
        CHECK_NEAR(bc.second, 5.0, 1e-12);
        CHECK(bc.first == bs.first && bc.second == bs.second);

        // 真 Efron BCa：3 参可用，2 参被 delete（alpha 不能绑到 acceleration 槽）
        static_assert(requires(const proc_t& q, double a, double b_, double c)
            { q.bca_interval(a, b_, c); });
        static_assert(!has_bca2<proc_t>);           // 2 参重载已 delete
        const auto bca = p.bca_interval(3.0, 0.0, 0.5);
        CHECK(std::isfinite(bca.first) && std::isfinite(bca.second));
        CHECK(bca.first >= 1.0 && bca.second <= 5.0 && bca.first <= bca.second);
        CHECK(std::fabs(bca.first - ci.first) > 1e-6);   // 与百分位区间不同（z0 修正生效）
        // 复刻库内的 Phi^-1（200 步 bisection），令 den = 1 - a*(z0+za) 精确为 0
        auto phi = [](double z) { return 0.5 * std::erfc(-z / std::sqrt(2.0)); };
        auto phi_inv = [&phi](double q)
        {
            double lo = -12.0, hi = 12.0;
            for (int i = 0; i < 200; ++i)
            {
                const double mid = (lo + hi) * 0.5;
                if (phi(mid) < q) { lo = mid; } else { hi = mid; }
            }
            return (lo + hi) * 0.5;
        };
        const double z0 = phi_inv(2.0 / 5.0);          // less=2, B=5
        const double za = phi_inv(0.25);                // alpha/2
        const double singular_a = 1.0 / (z0 + za);
        CHECK_THROWS_AS(std::domain_error, [&]
            { (void)p.bca_interval(3.0, singular_a, 0.5); });

        // merge(proc)：sorted 合并重排，get_all 被清空，统计量从 sorted 重算
        const std::vector<double> other{ 10, 20 };
        boot_t b2(8);
        b2.incoming_raw(other);
        proc_t p2 = b2.process();
        p2.merge(p);
        CHECK(p2.sorted == std::vector<double>({ 1, 2, 3, 4, 5, 10, 20 }));
        CHECK(p2.get_all.empty());
        CHECK_NEAR(p2.average, 45.0 / 7.0, 1e-12);
        CHECK_NEAR(p2.median, 4.0, 1e-12);
        CHECK(std::isfinite(p2.standard_error));

        // merge(bootstrap)：与 proc 合并等价
        proc_t p3 = b.process();
        p3.merge(b2);
        CHECK(p3.sorted == p2.sorted);
        CHECK(p3.get_all.empty());
        CHECK(p3.average == p2.average);

        // sort_sorted 在外部打乱 sorted 后恢复一致
        proc_t p4 = b.process();
        std::reverse(p4.sorted.begin(), p4.sorted.end());
        p4.sort_sorted();
        CHECK(p4.sorted == five);
        CHECK_NEAR(p4.average, 3.0, 1e-12);

        // 单点报告：variance/standard_error 为 NaN
        const std::vector<double> one{ 7.0 };
        boot_t bo(2);
        bo.incoming_raw(one);
        const proc_t po = bo.process();
        CHECK_NEAR(po.average, 7.0, 1e-12);
        CHECK(std::isnan(po.variance));
        CHECK(std::isnan(po.standard_error));
        CHECK_NEAR(po.median, 7.0, 1e-12);
    }

    // ---------------------------------------------------------------- [5]
    struct bad_stat
    {
        double value;
        double operator()(std::span<const double>) const { return value; }
    };
    struct empty_dist
    {
        template <class URBG>
        std::vector<double> sample(lib::gen_xoshiro256pp<URBG>&, size_t) const
        {
            return {};
        }
    };

    void test_error_contract()
    {
        section("error contract: NaN/Inf statistic, capacity, empty distribution");
        boot_t b(4);
        CHECK_THROWS_AS(std::runtime_error, [&] { b.incoming(x8, 1, bad_stat{ nan() }); });
        CHECK_THROWS_AS(std::runtime_error, [&] { b.incoming(x8, 1, bad_stat{ inf() }); });
        CHECK(b.empty());

        boot_t c(4);
        CHECK_THROWS_AS(std::runtime_error, [&] { c.incoming(empty_dist{}, 1, mean_stat, 8); });
        CHECK(c.empty());

        // 通道 (b) 的容量守卫
        boot_t d(2);
        d.incoming(emp_t(view(x8)), 2, mean_stat, 8);
        CHECK_THROWS_AS(std::invalid_argument, [&] { d.incoming(emp_t(view(x8)), 1, mean_stat, 8); });
    }

    // ---------------------------------------------------------------- [6]
    void test_bootstrap_model()
    {
        section("bootstrap_model / empirical: channel (b) and n=2^k index identity");
        const std::span<const double> sp = view(x8);
        emp_t e(sp);
        CHECK(e.size() == 8);
        CHECK(e.with(param_t{}).size() == 8);       // with() 对 empirical 是 identity
        CHECK(emp_t().size() == 0);

        lib::math::bootstrap_model<double> model(e);
        const auto fitres = model.fit(sp, 30, mean_stat, seed_a);
        CHECK(fitres.size() == 30);

        // n=8 是 2 的幂：Lemire 无拒绝，mulhi64 索引与通道 (a) 位级一致
        boot_t direct(64, seed_a);
        direct.incoming(sp, 30, mean_stat);
        CHECK(fitres.get_all() == direct.get_all());

        const auto fw = model.fit_with(param_t{}, 8, 30, mean_stat, seed_a + 1);
        CHECK(fw.size() == 30);
        boot_t direct2(64, seed_a + 1);
        direct2.incoming(sp, 30, mean_stat);
        CHECK(fw.get_all() == direct2.get_all());

        // empirical::sample 的 n==0 表示使用原始样本大小
        boot_t dn(64, seed_a);
        dn.incoming(e, 5, mean_stat, 0);
        boot_t d8(64, seed_a);
        d8.incoming(e, 5, mean_stat, 8);
        CHECK(dn.get_all() == d8.get_all());

        CHECK_THROWS_AS(std::runtime_error, [&]
            { (void)model.fit_with(param_t{}, 0, 5, mean_stat, seed_a); });
        CHECK_THROWS_AS(std::invalid_argument, [&]
            { (void)model.fit(std::span<const double>{}, 5, mean_stat, seed_a); });

        // 默认构造的 model 持空 dist：fit_with 到达 bootstrap::incoming 时空样本抛错
        lib::math::bootstrap_model<double> def;
        CHECK_THROWS_AS(std::runtime_error, [&]
            { (void)def.fit_with(param_t{}, 8, 5, mean_stat, seed_a); });
        const auto defit = def.fit(sp, 10, mean_stat, seed_a);  // fit 会重建 D，不受空 dist 影响
        CHECK(defit.size() == 10);
    }

    // ---------------------------------------------------------------- [7]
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

    void test_regression_bootstrap()
    {
        section("regression_bootstrap: coeff_result fields, identities, guards");
        lib::math::matrix<double> X(1, 1);          // matrix 无默认构造，占位后由赋值重建
        std::vector<double> y;
        make_regression_data(X, y, 30);
        const size_t B = 150, p = 2;
        const uint64_t seed = 98765ULL;

        using rb_t = lib::math::regression_bootstrap<double>;
        const auto r = rb_t::run(X, y, B, seed);
        const auto full = lib::math::ols_regression<double>::fit(X, y);
        CHECK(r.beta_hat == full.beta);
        CHECK(r.replicates.size() == p);
        CHECK(r.sd.size() == p && r.mcse.size() == p);
        CHECK(r.bias.size() == p);
        CHECK(r.ci.size() == p && r.basic_ci.size() == p);
        CHECK(&r.se() == &r.sd);                    // se 只是 sd 的别名
        CHECK(&r.se_mean() == &r.mcse);
        CHECK(r.failed % p == 0 && r.failed <= B * p);

        for (size_t j = 0; j < p; ++j)
        {
            CHECK(r.replicates[j].size() == B);
            const auto v = clean_of(r.replicates[j]);
            CHECK(v.size() >= 2);
            CHECK_NEAR(r.sd[j], manual_sd(v), 1e-12);
            CHECK_NEAR(r.mcse[j], manual_sd(v) / std::sqrt(double(v.size())), 1e-12);
            CHECK_NEAR(r.bias[j], manual_mean(v) - r.beta_hat[j], 1e-12);
            CHECK(r.ci[j].first <= r.ci[j].second);
            CHECK_NEAR(r.basic_ci[j].first, 2.0 * r.beta_hat[j] - r.ci[j].second, 1e-12);
            CHECK_NEAR(r.basic_ci[j].second, 2.0 * r.beta_hat[j] - r.ci[j].first, 1e-12);
        }
        CHECK(std::fabs(r.beta_hat[0] - 2.0) < 0.1);
        CHECK(std::fabs(r.beta_hat[1] - 3.0) < 0.1);
        CHECK(r.sd[1] > 0.0);

        const auto r2 = rb_t::run(X, y, B, seed);
        CHECK(r2.replicates == r.replicates);       // 同 seed 位级复现
        const auto r3 = rb_t::run(X, y, B, seed + 1);
        CHECK(r3.replicates != r.replicates);

        const lib::math::matrix<double> emptyX(0, 0, std::vector<double>{});
        CHECK_THROWS_AS(std::invalid_argument, [&] { (void)rb_t::run(emptyX, y, B, seed); });
        const std::vector<double> short_y{ 1.0 };
        CHECK_THROWS_AS(std::invalid_argument, [&] { (void)rb_t::run(X, short_y, B, seed); });
        CHECK_THROWS_AS(std::invalid_argument, [&] { (void)rb_t::run(X, y, 0, seed); });
    }

    // ---------------------------------------------------------------- [8]
    void test_float_instantiation()
    {
        section("T = float instantiation");
        const std::vector<float> xf{ 1, 2, 4, 8 };
        auto statf = [](std::span<const float> s) -> float
        {
            return std::accumulate(s.begin(), s.end(), 0.0f) / float(s.size());
        };
        lib::math::bootstrap<float> b(16, 55);
        b.incoming(xf, 10, statf);
        CHECK(b.size() == 10);
        CHECK(std::isfinite(b.average()));
        const auto p = b.process();
        CHECK(p.size() == 10);
        CHECK(std::isfinite(p.standard_deviation));

        lib::math::empirical<float> e{ std::span<const float>(xf) };
        lib::math::bootstrap_model<float, lib::math::empirical<float>> m(e);
        const auto f = m.fit(std::span<const float>(xf), 10, statf, 55);
        CHECK(f.size() == 10);

        lib::math::matrix<float> X(12, 2);
        std::vector<float> y(12);
        for (size_t i = 0; i < 12; ++i)
        {
            X(i, 0) = 1.0f; X(i, 1) = 0.1f * float(i);
            y[i] = 2.0f + 3.0f * X(i, 1);
        }
        const auto rr = lib::math::regression_bootstrap<float>::run(X, y, 20, 33);
        CHECK(rr.beta_hat.size() == 2);
        CHECK(rr.replicates[0].size() == 20);
    }
} // namespace

int main()
{
    test_basics();
    test_channel_a();
    test_statistics();
    test_process();
    test_error_contract();
    test_bootstrap_model();
    test_regression_bootstrap();
    test_float_instantiation();

    std::cout << "\n[test_bootstrap] " << (g_checks - g_failed) << " / " << g_checks
              << " checks passed";
    if (g_failed) { std::cout << "  -- " << g_failed << " FAILED"; }
    std::cout << '\n';
    return g_failed ? 1 : 0;
}
