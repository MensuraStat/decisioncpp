// test_normal_par.cpp -- Dedicated regression tests for normal_par.h (parallel chunked distribution layer)
//
// Build and run (header-only library, C++20, requires -pthread):
//   g++ -std=c++20 -O2 -pthread -I/data/inputs test_normal_par.cpp -o test_normal_par && ./test_normal_par
//
// Coverage:
//   [1] Construction and guards: W=0 fallback, stddev validation, chunk validation, total_count==0
//   [2] State and borrowed views: size/empty/begin/end/[], get_all_ref, get_result().get_all()
//   [3] Core contract: (seed, total_count) bit-for-bit under varying W/chunk;
//       lib::spawn per global index replay for bit-level consistency; prefix consistency; seed==0 new stream
//   [4] generate_into / generate(welford): Span output, MLE sigma, guard, flat_ semantics
//   [5] result all fields: density family forwarding, log_likelihood/aic/bic/score/variance/Wald/rms/fit/distribution
//   [6] result guards when not generated (division of labor between logic_error and invalid_argument)
//   [7] T = float instantiation
#include "stat/normal_par.h"
#include "stat/normal.h"
#include "stat/tile.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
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

    using par_t = lib::threadpool::normal_distribution<double>;
    using math_t = lib::math::normal_distribution<double>;
    const uint64_t SEED = 0xC0FFEEULL;
    double nan() { return std::numeric_limits<double>::quiet_NaN(); }
    double inf() { return std::numeric_limits<double>::infinity(); }

    // ---------------------------------------------------------------- [1]
    void test_construction_and_guards()
    {
        section("construction / argument guards / total_count == 0");
        par_t w0(0);                                 // 构造内 n==0 -> 1，不抛
        CHECK(w0.empty());

        par_t p(2);
        CHECK_THROWS_AS(std::invalid_argument, [&]
            { (void)p.generate(0.0, 0.0, 10, SEED); });
        CHECK_THROWS_AS(std::invalid_argument, [&]
            { (void)p.generate(0.0, -1.0, 10, SEED); });
        CHECK_THROWS_AS(std::invalid_argument, [&]
            { (void)p.generate(0.0, nan(), 10, SEED); });
        CHECK_THROWS_AS(std::invalid_argument, [&]
            { (void)p.generate(0.0, inf(), 10, SEED); });
        CHECK_THROWS_AS(std::invalid_argument, [&]
            { (void)p.generate(0.0, 1.0, 10, SEED, 0); });

        std::vector<double> out(10);
        CHECK_THROWS_AS(std::invalid_argument, [&]
            { p.generate_into(0.0, 0.0, std::span<double>(out), SEED, 1); });
        CHECK_THROWS_AS(std::invalid_argument, [&]
            { p.generate_into(0.0, 1.0, std::span<double>(out), SEED, 0); });
        // total_count == 0 的 generate_into 直接 return
        bool threw = false;
        try { p.generate_into(0.0, 1.0, std::span<double>(out.data(), 0), SEED, 1); }
        catch (...) { threw = true; }
        CHECK(!threw);

        const auto filled = p.generate(1.0, 2.0, 20, SEED, 8);
        CHECK(filled.size() == 20);
        const auto zero = p.generate(1.0, 2.0, 0, SEED);
        CHECK(zero.empty());
        CHECK(p.empty());
        CHECK(p.size() == 0);
        CHECK(p.get_all_ref().empty());
        CHECK(p.get_result().empty());
    }

    // ---------------------------------------------------------------- [2]
    void test_state_and_view()
    {
        section("state queries & zero-copy borrowed view");
        par_t p(3);
        const auto v = p.generate(2.0, 3.0, 100, SEED, 16);
        CHECK(p.size() == 100);
        CHECK(!p.empty());
        CHECK(p.end() - p.begin() == 100);
        CHECK(p.get_all_ref().size() == 100);
        CHECK(p.get_all_ref().data() == p.begin());  // 借用视图指向 flat_
        bool same = true;
        for (size_t i = 0; i < 100; ++i)
        {
            same = same && (p[i] == v[i]) && (p.get_all_ref()[i] == v[i]);
        }
        CHECK(same);
        CHECK(p.get_result().size() == 100);
        CHECK(p.get_result().get_all().data() == p.begin());
        CHECK(p.get_result().get_mean() == 2.0);
        CHECK(p.get_result().get_stddev() == 3.0);
    }

    // ---------------------------------------------------------------- [3]
    void test_reproduction_contract()
    {
        section("reproduction key = (seed, total_count): W / chunk independent");
        const size_t N = 1000;
        par_t p1(1);
        const auto ref = p1.generate(2.0, 3.0, N, SEED, 4096);
        CHECK(ref.size() == N);

        for (size_t W : std::vector<size_t>{ 1, 2, 4, 8 })
        {
            par_t p(W);
            for (size_t chunk : std::vector<size_t>{ 1, 7, 37, 4096, 5000 })
            {
                const auto got = p.generate(2.0, 3.0, N, SEED, chunk);
                CHECK(got == ref);                  // bit-for-bit
            }
        }

        // 逐全局索引重放：lib::spawn(seed, g) + math::normal_distribution::sample
        par_t p4(4);
        const auto got = p4.generate(2.0, 3.0, N, SEED, 37);
        math_t nd(2.0, 3.0);
        bool replay = true;
        for (size_t g = 0; g < N; ++g)
        {
            auto rng = lib::spawn(SEED, g);
            replay = replay && (got[g] == nd.sample(rng));
        }
        CHECK(replay);

        // 每个索引独立流：不同 total_count 的前缀一致
        par_t pp(4);
        const auto short_run = pp.generate(2.0, 3.0, 100, SEED, 9);
        CHECK(short_run.size() == 100);
        bool prefix = true;
        for (size_t i = 0; i < 100; ++i) { prefix = prefix && (ref[i] == short_run[i]); }
        CHECK(prefix);

        CHECK(p1.generate(2.0, 3.0, N, SEED + 1, 7) != ref);
        CHECK(p1.generate(3.0, 3.0, N, SEED, 7) != ref);

        // 线性缩放：同 seed 下共享同一 z 序列
        const auto base = p1.generate(0.0, 1.0, N, SEED, 7);
        bool linear = true;
        for (size_t i = 0; i < N; ++i)
        {
            linear = linear && std::fabs(ref[i] - (2.0 + 3.0 * base[i])) < 1e-12;
        }
        CHECK(linear);

        // seed == 0 = 新流：只检查合法完整结果
        const auto z1 = p1.generate(2.0, 3.0, 50, 0, 3);
        const auto z2 = p1.generate(2.0, 3.0, 50, 0, 3);
        CHECK(z1.size() == 50 && z2.size() == 50);
        bool finite = true;
        for (double x : z1) { finite = finite && std::isfinite(x); }
        for (double x : z2) { finite = finite && std::isfinite(x); }
        CHECK(finite);
    }

    // ---------------------------------------------------------------- [4]
    void test_generate_into_and_welford()
    {
        section("generate_into(Span) / generate(welford) / flat_ semantics");
        par_t p(4);
        const auto ref = p.generate(2.0, 3.0, 200, SEED, 16);

        std::vector<double> out(200, -1.0);
        p.generate_into(2.0, 3.0, std::span<double>(out), SEED, 16);
        CHECK(out == ref);
        // generate_into 只写 out：flat_ / mean_ / stddev_ 仍属于上一次 generate()
        CHECK(p.get_result().get_mean() == 2.0);
        CHECK(p.get_result().get_stddev() == 3.0);
        CHECK(p.size() == 200);
        bool flat_unchanged = true;
        for (size_t i = 0; i < 200; ++i) { flat_unchanged = flat_unchanged && (p[i] == ref[i]); }
        CHECK(flat_unchanged);

        // 自定义 Span（requires 只要求 data()/size()）
        struct span_like
        {
            double* p;
            size_t n;
            double* data() const { return p; }
            size_t size() const { return n; }
        };
        std::vector<double> out2(200, 0.0);
        p.generate_into(2.0, 3.0, span_like{ out2.data(), out2.size() }, SEED, 16);
        CHECK(out2 == ref);

        // welford 版本：σ 用 MLE = s²(n−1)/n
        const std::vector<double> x{ 1, 2, 3, 4, 5 };
        lib::math::welford<double> w;
        for (double v : x) { w.incoming(v); }
        const double sd_mle = std::sqrt(w.variance_result() * 4.0 / 5.0);
        const auto from_w = p.generate(w, 200, SEED, 16);
        CHECK(from_w == p.generate(w.mean_result(), sd_mle, 200, SEED, 16));
        CHECK(p.get_result().get_mean() == w.mean_result());
        CHECK(p.get_result().get_stddev() == sd_mle);
        CHECK(from_w.size() == 200);
        bool finite = true;
        for (double v : from_w) { finite = finite && std::isfinite(v); }
        CHECK(finite);

        lib::math::welford<double> tiny;
        CHECK_THROWS_AS(std::invalid_argument, [&] { (void)p.generate(tiny, 10, SEED); });
        tiny.incoming(3.0);
        CHECK_THROWS_AS(std::invalid_argument, [&] { (void)p.generate(tiny, 10, SEED); });
        lib::math::welford<double> constant;
        constant.incoming(std::vector<double>{ 7, 7, 7 });
        CHECK_THROWS_AS(std::invalid_argument, [&] { (void)p.generate(constant, 10, SEED); });
    }

    // ---------------------------------------------------------------- [5]
    void test_result_fields()
    {
        section("result: density forwarding, likelihood, score, Wald, rms, fit");
        const size_t N = 1000;
        par_t p(4);
        const auto v = p.generate(2.0, 3.0, N, SEED, 64);
        const auto r = p.get_result();
        math_t nd(2.0, 3.0);

        CHECK(r.get_mean() == 2.0 && r.get_stddev() == 3.0);
        CHECK(r.size() == N && !r.empty());
        CHECK(r.end() - r.begin() == N);
        CHECK(r.get_all().size() == N);

        // 密度族是向 math::normal_distribution 的转发，位级一致
        bool density_ok = true;
        for (double x : std::vector<double>{ -5, -1, 0, 2, 3.7, 9 })
        {
            density_ok = density_ok &&
                r.pdf(x) == nd.pdf(x) &&
                r.cdf(x) == nd.cdf(x) &&
                r.cdf_complement(x) == nd.cdf_complement(x) &&
                r.log_pdf(x) == nd.log_pdf(x);
        }
        CHECK(density_ok);
        CHECK(r.quantile(0.975) == nd.quantile(0.975));
        CHECK(r.distribution().get_mean() == 2.0);
        CHECK(r.distribution().get_stddev() == 3.0);

        double ll_sum = 0.0;
        for (double x : v) { ll_sum += nd.log_pdf(x); }
        CHECK_NEAR(r.log_likelihood(), ll_sum, 1e-9);   // 累加顺序不同，ULP 级差
        CHECK(r.aic() == 4.0 - 2.0 * r.log_likelihood());
        CHECK(r.bic() == 2.0 * std::log(static_cast<double>(N)) - 2.0 * r.log_likelihood());

        double d_mu = 0, d_sigma = 0, d_mu2 = 0, d_sigma2 = 0;
        nd.score(v, d_mu, d_sigma);
        r.score(d_mu2, d_sigma2);
        CHECK(d_mu == d_mu2);
        CHECK(d_sigma == d_sigma2);

        CHECK(r.var_of_mu() == 9.0 / static_cast<double>(N));
        CHECK(r.std_error_mu() == std::sqrt(r.var_of_mu()));
        CHECK(r.wald_lo() == 2.0 - 1.96 * r.std_error_mu());
        CHECK(r.wald_hi() == 2.0 + 1.96 * r.std_error_mu());
        CHECK(r.wald_lo(1.0) == 2.0 - r.std_error_mu());

        lib::math::welford<double> w;
        for (double x : v) { w.incoming(x); }
        CHECK(r.rms() == std::sqrt(w.variance_result()));
        CHECK(std::isfinite(r.rms()) && r.rms() > 0.0);

        const auto fitted = r.fit();
        CHECK(fitted.fitted_n() == N);
        CHECK_NEAR(fitted.get_mean(), w.mean_result(), 1e-12);
        CHECK_NEAR(fitted.get_stddev(), std::sqrt(w.variance_result()
            * static_cast<double>(N - 1) / static_cast<double>(N)), 1e-12);
    }

    // ---------------------------------------------------------------- [6]
    void test_result_guards()
    {
        section("result guards before any generate()");
        par_t p(2);
        const auto r = p.get_result();
        CHECK(r.size() == 0 && r.empty());
        CHECK(r.get_mean() == 0.0 && r.get_stddev() == 0.0);

        // stddev_ == 0：log_likelihood / aic 走 logic_error
        CHECK_THROWS_AS(std::logic_error, [&] { (void)r.log_likelihood(); });
        CHECK_THROWS_AS(std::logic_error, [&] { (void)r.aic(); });
        // 样本数不足：invalid_argument
        CHECK_THROWS_AS(std::invalid_argument, [&] { (void)r.bic(); });
        CHECK_THROWS_AS(std::invalid_argument, [&]
            { double a = 0; double b = 0; r.score(a, b); });
        CHECK_THROWS_AS(std::invalid_argument, [&] { (void)r.var_of_mu(); });
        CHECK_THROWS_AS(std::invalid_argument, [&] { (void)r.rms(); });
        CHECK_THROWS_AS(std::invalid_argument, [&] { (void)r.wald_lo(); });
        // 密度族转发时构造 (0,0) 分布 -> init 拒绝
        CHECK_THROWS_AS(std::invalid_argument, [&] { (void)r.pdf(0.0); });
        CHECK_THROWS_AS(std::invalid_argument, [&] { (void)r.quantile(0.5); });
        CHECK_THROWS_AS(std::invalid_argument, [&] { (void)r.distribution(); });
        CHECK_THROWS_AS(std::invalid_argument, [&] { (void)r.fit(); });
    }

    // ---------------------------------------------------------------- [7]
    void test_float()
    {
        section("T = float instantiation");
        lib::threadpool::normal_distribution<float> p(3);
        const auto v = p.generate(1.0f, 2.0f, 200, 77ULL, 16);
        CHECK(v.size() == 200);
        CHECK(p.size() == 200 && !p.empty());
        const auto r = p.get_result();
        CHECK(r.get_mean() == 1.0f && r.get_stddev() == 2.0f);
        CHECK(r.size() == 200);
        CHECK(std::isfinite(r.pdf(1.0f)));
        CHECK_NEAR(r.cdf(1.0f), 0.5f, 1e-6f);
        CHECK(std::isfinite(r.log_likelihood()));
        CHECK(std::isfinite(r.aic()) && std::isfinite(r.bic()));
        CHECK(std::isfinite(r.rms()));
        CHECK(std::isfinite(r.std_error_mu()));
        CHECK(r.fit().fitted_n() == 200);

        std::vector<float> out(100);
        p.generate_into(1.0f, 2.0f, std::span<float>(out), 77ULL, 8);
        bool prefix = true;
        for (size_t i = 0; i < 100; ++i) { prefix = prefix && (out[i] == v[i]); }
        CHECK(prefix);

        lib::math::welford<float> w;
        w.incoming(std::vector<float>{ 1, 2, 3, 4, 5 });
        const auto from_w = p.generate(w, 100, 88ULL, 8);
        CHECK(from_w.size() == 100);
        CHECK(std::isfinite(p.get_result().get_stddev()));
    }
} // namespace

int main()
{
    test_construction_and_guards();
    test_state_and_view();
    test_reproduction_contract();
    test_generate_into_and_welford();
    test_result_fields();
    test_result_guards();
    test_float();

    std::cout << "\n[test_normal_par] " << (g_checks - g_failed) << " / " << g_checks
        << " checks passed";
    if (g_failed) { std::cout << "  -- " << g_failed << " FAILED"; }
    std::cout << '\n';
    return g_failed ? 1 : 0;
}
