// test_normal_model.cpp -- Specialized regression tests for normal_model.h (model and fitting layers)
//
// Compile and run (header-only library, C++20):
//   g++ -std=c++20 -O2 -pthread -I/data/inputs test_normal_model.cpp -o test_normal_model && ./test_normal_model
//
// Coverage:
//   [1] Construction guards: default unfitted, init stddev/mean validation, n_ in three-parameter constructor
//   [2] fit(vector): sample count, constant samples, bit-level verification of MLE sigma = s²·(n−1)/n, repeated fit
//   [3] fit(welford): count<2, constant, exception type differences for NaN contamination
//   [4] sample: bit-level comparison with independent Box-Muller reference implementation (u1 = uniform01() excluding 0/1),
//       sample(rng,n), reproducibility, moment convergence, scaling relationship, SeedT template
//   [5] T = float instantiation
#include "stat/normal_model.h"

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
         catch (const EX& e) { ok_ = true; what_ = e.what(); } \
         catch (const std::exception& e) { what_ = e.what(); } \
         catch (...) { what_ = "non-std exception"; } \
         if (!ok_) { report("throws " #EX " <- " #FN, __LINE__, what_); } \
       } while (0)

    void section(const char* name) { std::cout << "[RUN] " << name << '\n'; }

    using model_t = lib::math::normal_model<double>;
    constexpr double PI = 3.14159265358979323846;
    double nan() { return std::numeric_limits<double>::quiet_NaN(); }
    double inf() { return std::numeric_limits<double>::infinity(); }

    // Box-Muller 独立参考实现（与 normal_model::sample 同算法，但独立书写）
    double ref_sample(lib::gen_xoshiro256pp<uint64_t>& rng, double mean, double stddev)
    {
        double u1 = rng.uniform01();
        while (!(u1 > 0.0) || !(u1 < 1.0)) { u1 = rng.uniform01(); }
        const double u2 = rng.uniform01();
        const double z = std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * PI * u2);
        return z * stddev + mean;
    }

    // ---------------------------------------------------------------- [1]
    void test_construction()
    {
        section("construction / init guards / fitted state");
        model_t def;
        CHECK(def.fitted_n() == 0);
        CHECK_THROWS_AS(std::logic_error, [&] { def.ensure_fitted(); });
        CHECK_THROWS_AS(std::logic_error, [&] { (void)def.get_mean(); });
        CHECK_THROWS_AS(std::logic_error, [&] { (void)def.get_stddev(); });
        lib::gen_xoshiro256pp<uint64_t> rng(1);
        CHECK_THROWS_AS(std::logic_error, [&] { (void)def.sample(rng); });
        CHECK_THROWS_AS(std::logic_error, [&] { (void)def.sample(rng, 5); });

        CHECK_THROWS_AS(std::invalid_argument, [&] { model_t bad(0.0, 0.0); });
        CHECK_THROWS_AS(std::invalid_argument, [&] { model_t bad(0.0, -1.0); });
        CHECK_THROWS_AS(std::invalid_argument, [&] { model_t bad(0.0, nan()); });
        CHECK_THROWS_AS(std::invalid_argument, [&] { model_t bad(0.0, inf()); });
        CHECK_THROWS_AS(std::invalid_argument, [&] { model_t bad(nan(), 2.0); });

        model_t m(2.0, 3.0);
        CHECK(m.get_mean() == 2.0);
        CHECK(m.get_stddev() == 3.0);
        CHECK(m.fitted_n() == 0);                 // 两参构造 n_ = 0
        bool threw = false;
        try { m.ensure_fitted(); }
        catch (...) { threw = true; }
        CHECK(!threw);

        model_t mn(2.0, 3.0, 17);
        CHECK(mn.fitted_n() == 17);
        CHECK(mn.get_mean() == m.get_mean() && mn.get_stddev() == m.get_stddev());

        // init 只挡 NaN 的 mean，不挡 ±Inf
        model_t mi(inf(), 2.0);
        CHECK(std::isinf(mi.get_mean()));
        model_t m2(-inf(), 2.0);
        CHECK(std::isinf(m2.get_mean()));
    }

    // ---------------------------------------------------------------- [2]
    void test_fit_vector()
    {
        section("fit(vector): guards and MLE sigma = s^2*(n-1)/n");
        model_t m;
        CHECK_THROWS_AS(std::invalid_argument, [&] { m.fit(std::vector<double>{}); });
        CHECK_THROWS_AS(std::invalid_argument, [&] { m.fit(std::vector<double>{ 1.0 }); });
        CHECK_THROWS_AS(std::invalid_argument, [&]
            { m.fit(std::vector<double>{ 2, 2, 2, 2 }); });   // 常量 -> variance 0

        const std::vector<double> five{ 1, 2, 3, 4, 5 };
        m.fit(five);
        CHECK(m.fitted_n() == 5);
        CHECK(m.get_mean() == 3.0);
        CHECK(m.get_stddev() == std::sqrt(2.0));  // unbiased 2.5 * 4/5 = 2.0

        // 用 welford 独立重算同一 MLE 公式，位级一致
        lib::math::welford<double> w;
        for (double v : five) { w.incoming(v); }
        const double var_mle = w.variance_result() * 4.0 / 5.0;
        CHECK(m.get_stddev() == std::sqrt(var_mle));
        CHECK(m.get_mean() == w.mean_result());

        // 变长数据 / 重复 fit 覆盖
        const std::vector<double> three{ 10, 12, 14 };
        m.fit(three);
        CHECK(m.fitted_n() == 3);
        CHECK(m.get_mean() == 12.0);
        lib::math::welford<double> w3;
        for (double v : three) { w3.incoming(v); }
        CHECK(m.get_stddev() == std::sqrt(w3.variance_result() * 2.0 / 3.0));

        model_t direct;
        direct.fit(w);
        CHECK(direct.get_mean() == 3.0);
        CHECK(direct.get_stddev() == std::sqrt(2.0));
        CHECK(direct.fitted_n() == 5);
    }

    // ---------------------------------------------------------------- [3]
    void test_fit_welford()
    {
        section("fit(welford): count / variance guards and NaN exception type");
        model_t m;
        lib::math::welford<double> empty;
        CHECK_THROWS_AS(std::invalid_argument, [&] { m.fit(empty); });
        lib::math::welford<double> one;
        one.incoming(4.0);
        CHECK_THROWS_AS(std::invalid_argument, [&] { m.fit(one); });
        lib::math::welford<double> constant;
        constant.incoming(std::vector<double>{ 7, 7, 7 });
        CHECK_THROWS_AS(std::invalid_argument, [&] { m.fit(constant); });

        // NaN 污染先经 welf.variance_result() 的 check_isinf_or_isnan -> runtime_error
        lib::math::welford<double> poisoned;
        poisoned.incoming(std::vector<double>{ 1.0, nan(), 3.0 });
        CHECK_THROWS_AS(std::runtime_error, [&] { m.fit(poisoned); });
        lib::math::welford<double> poisoned_inf;
        poisoned_inf.incoming(std::vector<double>{ 1.0, inf(), 3.0 });
        CHECK_THROWS_AS(std::runtime_error, [&] { m.fit(poisoned_inf); });

        lib::math::welford<double> good;
        good.incoming(std::vector<double>{ 1, 2, 3, 4, 5 });
        model_t a, b;
        a.fit(good);
        b.fit(std::vector<double>{ 1, 2, 3, 4, 5 });
        CHECK(a.get_mean() == b.get_mean());
        CHECK(a.get_stddev() == b.get_stddev());
        CHECK(a.fitted_n() == b.fitted_n());
    }

    // ---------------------------------------------------------------- [4]
    void test_sample()
    {
        section("sample: Box-Muller bit-exact reference / batch / moments / scaling");
        model_t m(2.0, 3.0);
        lib::gen_xoshiro256pp<uint64_t> g(20240101), r(20240101);
        bool same = true;
        for (int i = 0; i < 2000; ++i)
        {
            same = same && (m.sample(g) == ref_sample(r, 2.0, 3.0));
        }
        CHECK(same);
        CHECK(g.state() == r.state());             // 消耗的随机数个数相同

        lib::gen_xoshiro256pp<uint64_t> g2(20240101), r2(20240101);
        const auto batch = m.sample(g2, 500);
        CHECK(batch.size() == 500);
        bool batch_same = true;
        for (int i = 0; i < 500; ++i)
        {
            batch_same = batch_same && (batch[i] == ref_sample(r2, 2.0, 3.0));
        }
        CHECK(batch_same);

        model_t m2(2.0, 3.0);
        lib::gen_xoshiro256pp<uint64_t> g3(20240101);
        CHECK(m2.sample(g3, 500) == batch);        // 同 seed 位级复现
        lib::gen_xoshiro256pp<uint64_t> g4(20240102);
        CHECK(m2.sample(g4, 500) != batch);
        lib::gen_xoshiro256pp<uint64_t> empty_rng(5);
        CHECK(m.sample(empty_rng, 0).empty());

        // 大样本矩：μ=2, σ=3
        lib::gen_xoshiro256pp<uint64_t> big(777);
        const auto many = m.sample(big, 40000);
        lib::math::welford<double> w;
        for (double v : many) { w.incoming(v); }
        CHECK_NEAR(w.mean_result(), 2.0, 0.15);
        CHECK_NEAR(std::sqrt(w.variance_result()), 3.0, 0.15);
        bool finite = true;
        for (double v : many) { finite = finite && std::isfinite(v); }
        CHECK(finite);

        // 缩放关系：同 seed 下 z 序列相同
        model_t std_n(0.0, 1.0);
        lib::gen_xoshiro256pp<uint64_t> s1(99), s2(99);
        const auto z = std_n.sample(s1, 1000);
        const auto x = m.sample(s2, 1000);         // μ=2, σ=3
        bool linear = true;
        for (int i = 0; i < 1000; ++i)
        {
            linear = linear && std::fabs(x[i] - (2.0 + 3.0 * z[i])) < 1e-12;
        }
        CHECK(linear);

        // SeedT 模板参数：内部状态与 T 无关
        lib::gen_xoshiro256pp<uint32_t> q32(123);
        lib::gen_xoshiro256pp<uint64_t> q64(123);
        CHECK(m.sample(q32, 100) == m.sample(q64, 100));
    }

    // ---------------------------------------------------------------- [5]
    void test_float()
    {
        section("T = float instantiation");
        lib::math::normal_model<float> m;
        const std::vector<float> x{ 1, 2, 3, 4, 5 };
        m.fit(x);
        CHECK(m.fitted_n() == 5);
        CHECK(m.get_mean() == 3.0f);
        CHECK_NEAR(m.get_stddev(), std::sqrt(2.0f), 1e-6f);

        lib::math::normal_model<float> c(1.0f, 2.0f, 10);
        CHECK(c.fitted_n() == 10);
        lib::gen_xoshiro256pp<uint64_t> g(31);
        const auto s = c.sample(g, 100);
        CHECK(s.size() == 100);
        bool finite = true;
        for (float v : s) { finite = finite && std::isfinite(v); }
        CHECK(finite);
        CHECK_THROWS_AS(std::invalid_argument, [&]
            { lib::math::normal_model<float> bad(0.0f, 0.0f); });
        CHECK_THROWS_AS(std::logic_error, [&]
            { lib::math::normal_model<float> def; (void)def.get_mean(); });
    }
} // namespace

int main()
{
    test_construction();
    test_fit_vector();
    test_fit_welford();
    test_sample();
    test_float();

    std::cout << "\n[test_normal_model] " << (g_checks - g_failed) << " / " << g_checks
        << " checks passed";
    if (g_failed) { std::cout << "  -- " << g_failed << " FAILED"; }
    std::cout << '\n';
    return g_failed ? 1 : 0;
}
