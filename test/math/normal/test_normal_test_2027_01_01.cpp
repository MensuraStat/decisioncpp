// test_normal.cpp -- Dedicated regression tests for normal.h (serial distribution layer)
//
// Build and run (library is header-only, C++20):
//   g++ -std=c++20 -O2 -pthread -I/data/inputs test_normal.cpp -o test_normal && ./test_normal
//
// Coverage:
//   [1] Construction and fitted guard: parameter construction, Welford construction, two forms of fit, unfitted exception
//   [2] Density family: pdf / log_pdf / cdf / cdf_complement manual values and identities, shift and scale
//   [3] Quantile: p guard, upper/lower branches, monotonicity, symmetry, extreme p, cdf(quantile(p)) = p
//   [4] Inference layer: bit-level formula verification for log_likelihood / score / var_of_mu / var_of_sigma /
//       std_error_mu / std_error_sigma / aic / bic and n_=0 degeneration
//   [5] Sample: Box-Muller bit-level reference for u1 = 1 − uniform01(), different stream from normal_model,
//       batch, reproducibility, moment convergence
//   [6] T = float instantiation

#include "stat/normal.h"
#include "stat/normal_model.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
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

    using nor_t = lib::math::normal_distribution<double>;
    constexpr double PI = 3.14159265358979323846;
    constexpr double SQRT_2PI = 2.50662827463100050241;
    const std::vector<double> five{ 1, 2, 3, 4, 5 };
    double nan() { return std::numeric_limits<double>::quiet_NaN(); }
    double inf() { return std::numeric_limits<double>::infinity(); }

    // u1 = 1 − uniform01() 的 Box-Muller（normal.h 的约定）
    double ref_sample(lib::gen_xoshiro256pp<uint64_t>& rng, double mean, double stddev)
    {
        const double u1 = 1.0 - rng.uniform01();
        const double u2 = rng.uniform01();
        const double z = std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * PI * u2);
        return z * stddev + mean;
    }

    // ---------------------------------------------------------------- [1]
    void test_construction()
    {
        section("construction / fit / fitted guards");
        nor_t nd(2.0, 3.0);
        CHECK(nd.get_mean() == 2.0);
        CHECK(nd.get_stddev() == 3.0);
        CHECK(nd.fitted_n() == 0);                  // 参数构造 n_ = 0

        nor_t def;                                  // 未拟合
        // 注意：get_mean()/get_stddev() 是 noexcept，未拟合时会 terminate，故不触碰
        CHECK_THROWS_AS(std::logic_error, [&] { (void)def.log_likelihood(five); });
        CHECK_THROWS_AS(std::logic_error, [&]
            { double a = 0; double b = 0; def.score(five, a, b); });
        CHECK_THROWS_AS(std::logic_error, [&] { (void)def.var_of_mu(); });
        CHECK_THROWS_AS(std::logic_error, [&] { (void)def.var_of_sigma(); });
        CHECK_THROWS_AS(std::logic_error, [&] { (void)def.std_error_mu(); });
        CHECK_THROWS_AS(std::logic_error, [&] { (void)def.std_error_sigma(); });
        CHECK_THROWS_AS(std::logic_error, [&] { (void)def.aic(five); });
        CHECK_THROWS_AS(std::logic_error, [&] { (void)def.bic(five); });
        CHECK_THROWS_AS(std::logic_error, [&] { (void)def.pdf(0.0); });
        CHECK_THROWS_AS(std::logic_error, [&] { (void)def.cdf(0.0); });
        CHECK_THROWS_AS(std::logic_error, [&] { (void)def.cdf_complement(0.0); });
        CHECK_THROWS_AS(std::logic_error, [&] { (void)def.log_pdf(0.0); });
        CHECK_THROWS_AS(std::logic_error, [&] { (void)def.quantile(0.5); });

        nor_t fitted;
        fitted.fit(five);
        CHECK(fitted.fitted_n() == 5);
        CHECK(fitted.get_mean() == 3.0);
        CHECK(fitted.get_stddev() == std::sqrt(2.0));

        lib::math::welford<double> w;
        for (double v : five) { w.incoming(v); }
        nor_t from_w(w);
        CHECK(from_w.get_mean() == fitted.get_mean());
        CHECK(from_w.get_stddev() == fitted.get_stddev());
        CHECK(from_w.fitted_n() == fitted.fitted_n());

        nor_t from_w_fit;
        from_w_fit.fit(w);
        CHECK(from_w_fit.get_stddev() == from_w.get_stddev());
        CHECK(from_w_fit.fitted_n() == 5);

        CHECK_THROWS_AS(std::invalid_argument, [&]
            { nor_t t; t.fit(std::vector<double>{ 1.0 }); });
        CHECK_THROWS_AS(std::invalid_argument, [&]
            { nor_t t; t.fit(std::vector<double>{ 2, 2, 2 }); });
    }

    // ---------------------------------------------------------------- [2]
    void test_density_family()
    {
        section("pdf / log_pdf / cdf / cdf_complement: hand values & identities");
        nor_t std_n(0.0, 1.0);
        CHECK(std_n.pdf(0.0) == 1.0 / SQRT_2PI);   // exp(0)/(1*SQRT_2PI)
        CHECK(std_n.log_pdf(0.0) == -std::log(SQRT_2PI));
        CHECK(std_n.cdf(0.0) == 0.5);
        CHECK(std_n.cdf_complement(0.0) == 0.5);

        const double z975 = 1.959963984540054;
        CHECK_NEAR(std_n.cdf(z975), 0.975, 1e-14);
        CHECK_NEAR(std_n.cdf_complement(z975), 0.025, 1e-14);
        CHECK_NEAR(std_n.cdf(-z975), 0.025, 1e-14);

        bool log_pdf_ok = true, complement_ok = true;
        for (double x : std::vector<double>{ -3, -1, -0.25, 0, 0.5, 1.7, 4.2 })
        {
            log_pdf_ok = log_pdf_ok &&
                std::fabs(std::exp(std_n.log_pdf(x)) - std_n.pdf(x)) < 1e-15;
            complement_ok = complement_ok &&
                std::fabs(std_n.cdf(x) + std_n.cdf_complement(x) - 1.0) < 1e-14;
        }
        CHECK(log_pdf_ok);
        CHECK(complement_ok);

        // log_pdf 的解析式：−(x−μ)²/(2σ²) − lnσ − ½ln(2π)
        nor_t nd(2.0, 3.0);
        bool analytic = true;
        for (double x : std::vector<double>{ -1, 0, 2, 3.5, 7 })
        {
            const double d = x - 2.0;
            const double expect = -0.5 * d * d / 9.0 - std::log(3.0)
                - 0.5 * std::log(2.0 * PI);
            analytic = analytic && std::fabs(nd.log_pdf(x) - expect) < 1e-14;
        }
        CHECK(analytic);

        // 平移缩放：cdf 是标准化后的同一 erfc，位级一致
        for (double x : std::vector<double>{ -5, -1, 0, 2, 2.7, 9 })
        {
            CHECK(nd.cdf(x) == std_n.cdf((x - 2.0) / 3.0));
            CHECK(nd.cdf_complement(x) == std_n.cdf_complement((x - 2.0) / 3.0));
        }
        bool scale_ok = true;
        for (double x : std::vector<double>{ -5, -1, 0, 2, 2.7, 9 })
        {
            const double z = (x - 2.0) / 3.0;
            scale_ok = scale_ok &&
                std::fabs(nd.pdf(x) - std_n.pdf(z) / 3.0) < 1e-15 &&
                std::fabs(nd.log_pdf(x) - (std_n.log_pdf(z) - std::log(3.0))) < 1e-14;
        }
        CHECK(scale_ok);
        CHECK_NEAR(nd.pdf(2.0), 1.0 / (3.0 * SQRT_2PI), 1e-16);
    }

    // ---------------------------------------------------------------- [3]
    void test_quantile()
    {
        section("quantile: guards, both branches, monotonicity, symmetry");
        nor_t std_n(0.0, 1.0);
        CHECK_THROWS_AS(std::invalid_argument, [&] { (void)std_n.quantile(0.0); });
        CHECK_THROWS_AS(std::invalid_argument, [&] { (void)std_n.quantile(1.0); });
        CHECK_THROWS_AS(std::invalid_argument, [&] { (void)std_n.quantile(nan()); });
        CHECK_THROWS_AS(std::invalid_argument, [&] { (void)std_n.quantile(-0.5); });
        CHECK_THROWS_AS(std::invalid_argument, [&] { (void)std_n.quantile(1.5); });
        CHECK_THROWS_AS(std::invalid_argument, [&] { (void)std_n.quantile(inf()); });

        const std::vector<double> ps{ 0.000001, 0.001, 0.01, 0.1, 0.25, 0.499,
            0.5, 0.501, 0.75, 0.9, 0.99, 0.999, 0.999999 };
        bool roundtrip = true, monotone = true;
        double prev = -inf();
        std::vector<double> qs;
        for (double p : ps)
        {
            const double q = std_n.quantile(p);
            qs.push_back(q);
            roundtrip = roundtrip && std::isfinite(q) &&
                std::fabs(std_n.cdf(q) - p) < 1e-10;
            monotone = monotone && (q > prev);
            prev = q;
        }
        CHECK(roundtrip);
        CHECK(monotone);
        CHECK_NEAR(qs[6], 0.0, 1e-8);              // quantile(0.5) = μ（upper 分支）
        CHECK_NEAR(std_n.quantile(0.975), 1.959963984540054, 1e-6);
        CHECK_NEAR(std_n.quantile(0.025), -1.959963984540054, 1e-6);

        // 对称性：上下尾分位围绕 μ 对称
        nor_t nd(2.0, 3.0);
        CHECK_NEAR(nd.quantile(0.25) + nd.quantile(0.75), 4.0, 1e-7);
        CHECK_NEAR(nd.quantile(0.1) + nd.quantile(0.9), 4.0, 1e-7);
        CHECK_NEAR(nd.quantile(0.5), 2.0, 1e-7);
        CHECK_NEAR(nd.quantile(0.975), 2.0 + 3.0 * 1.959963984540054, 1e-6);
        CHECK_NEAR(nd.cdf(nd.quantile(0.2)), 0.2, 1e-10);
        CHECK_NEAR(nd.cdf(nd.quantile(0.8)), 0.8, 1e-10);
    }

    // ---------------------------------------------------------------- [4]
    void test_inference()
    {
        section("inference surface: bit-exact formulas & n_ = 0 degeneration");
        nor_t nd;
        nd.fit(five);                              // μ=3, σ=sqrt2, n=5
        const double mu = nd.get_mean(), sd = nd.get_stddev();
        const double v = sd * sd;

        double ll = 0.0;
        for (double x : five) { ll += nd.log_pdf(x); }
        CHECK(nd.log_likelihood(five) == ll);     // 同循环顺序 -> 位级
        CHECK(nd.aic(five) == 4.0 - 2.0 * nd.log_likelihood(five));
        CHECK(nd.bic(five) == 2.0 * std::log(5.0) - 2.0 * nd.log_likelihood(five));

        double d_mu = 0, d_sigma = 0;
        nd.score(five, d_mu, d_sigma);
        double s1 = 0, s2 = 0;
        for (double x : five) { const double d = x - mu; s1 += d; s2 += d * d; }
        CHECK(d_mu == s1 / v);
        CHECK(d_sigma == s2 / (v * sd) - 5.0 / sd);
        CHECK_NEAR(d_mu, 0.0, 1e-14);             // 拟合样本上 μ 的 score ≈ 0

        CHECK(nd.var_of_mu() == v / 5.0);
        CHECK(nd.var_of_sigma() == v / (2.0 * 5.0));
        CHECK(nd.std_error_mu() == std::sqrt(nd.var_of_mu()));
        CHECK(nd.std_error_sigma() == std::sqrt(nd.var_of_sigma()));

        // 两参构造 n_=0：ensure_fitted 通过但方差公式退化为 inf
        nor_t bare(2.0, 3.0);
        CHECK(std::isinf(bare.var_of_mu()));
        CHECK(std::isinf(bare.var_of_sigma()));
        CHECK(std::isinf(bare.std_error_mu()));
        CHECK(std::isinf(bare.std_error_sigma()));
    }

    // ---------------------------------------------------------------- [5]
    void test_sample()
    {
        section("sample: 1-uniform01 Box-Muller bit-exact; differs from normal_model");
        nor_t nd(2.0, 3.0);
        lib::gen_xoshiro256pp<uint64_t> g(20240101), r(20240101);
        bool same = true;
        for (int i = 0; i < 2000; ++i)
        {
            same = same && (nd.sample(g) == ref_sample(r, 2.0, 3.0));
        }
        CHECK(same);
        CHECK(g.state() == r.state());

        lib::gen_xoshiro256pp<uint64_t> g2(20240101), r2(20240101);
        const auto batch = nd.sample(g2, 500);
        CHECK(batch.size() == 500);
        bool batch_ok = true;
        for (int i = 0; i < 500; ++i)
        {
            batch_ok = batch_ok && (batch[i] == ref_sample(r2, 2.0, 3.0));
        }
        CHECK(batch_ok);
        lib::gen_xoshiro256pp<uint64_t> g3(20240101);
        nor_t nd2(2.0, 3.0);
        CHECK(nd2.sample(g3, 500) == batch);       // 同 seed 复现
        lib::gen_xoshiro256pp<uint64_t> g4(20240102);
        CHECK(nd2.sample(g4, 500) != batch);

        // 与 normal_model 的 u1 = uniform01() 是不同流
        lib::math::normal_model<double> md(2.0, 3.0);
        lib::gen_xoshiro256pp<uint64_t> a(555), b(555);
        CHECK(nd.sample(a, 100) != md.sample(b, 100));

        lib::gen_xoshiro256pp<uint64_t> big(777);
        const auto many = nd.sample(big, 40000);
        lib::math::welford<double> w;
        for (double x : many) { w.incoming(x); }
        CHECK_NEAR(w.mean_result(), 2.0, 0.15);
        CHECK_NEAR(std::sqrt(w.variance_result()), 3.0, 0.15);
        bool finite = true;
        for (double x : many) { finite = finite && std::isfinite(x); }
        CHECK(finite);

        // SeedT 模板参数
        lib::gen_xoshiro256pp<uint32_t> q32(88);
        lib::gen_xoshiro256pp<uint64_t> q64(88);
        CHECK(nd.sample(q32, 100) == nd.sample(q64, 100));
    }

    // ---------------------------------------------------------------- [6]
    void test_float()
    {
        section("T = float instantiation");
        lib::math::normal_distribution<float> f(1.0f, 2.0f);
        CHECK(f.get_mean() == 1.0f && f.get_stddev() == 2.0f);
        CHECK_NEAR(f.cdf(1.0f), 0.5f, 1e-6f);
        CHECK_NEAR(f.cdf_complement(1.0f), 0.5f, 1e-6f);
        CHECK(std::isfinite(f.pdf(1.0f)) && std::isfinite(f.log_pdf(1.0f)));
        CHECK_NEAR(f.quantile(0.5f), 1.0f, 1e-5f);
        CHECK_NEAR(f.cdf(f.quantile(0.8f)), 0.8f, 1e-5f);

        const std::vector<float> x{ 1, 2, 3, 4, 5 };
        f.fit(x);
        CHECK(f.fitted_n() == 5);
        CHECK_NEAR(f.get_mean(), 3.0f, 1e-6f);
        CHECK_NEAR(f.get_stddev(), std::sqrt(2.0f), 1e-6f);
        CHECK(std::isfinite(f.aic(x)) && std::isfinite(f.bic(x)));
        CHECK(std::isfinite(f.var_of_mu()) && std::isfinite(f.std_error_sigma()));

        lib::gen_xoshiro256pp<uint64_t> g(9);
        const auto s = f.sample(g, 200);
        CHECK(s.size() == 200);
        bool finite = true;
        for (float v : s) { finite = finite && std::isfinite(v); }
        CHECK(finite);
    }
} // namespace

int main()
{
    test_construction();
    test_density_family();
    test_quantile();
    test_inference();
    test_sample();
    test_float();

    std::cout << "\n[test_normal] " << (g_checks - g_failed) << " / " << g_checks
        << " checks passed";
    if (g_failed) { std::cout << "  -- " << g_failed << " FAILED"; }
    std::cout << '\n';
    return g_failed ? 1 : 0;
}
