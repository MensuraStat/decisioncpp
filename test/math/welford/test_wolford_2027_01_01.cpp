
// test_welford.cpp -- Dedicated regression test for welford.h
//
// Compile and run (library is header-only, C++20):
//   g++ -std=c++20 -O2 -pthread -I/data/inputs test_welford.cpp -o test_welford && ./test_welford
//
// Coverage:
//   [1] Boundary cases for count / mean / variance with empty / single-point / constant sequences
//   [2] Manual calculation of {1,2,3,4,5} vs. step-by-step comparison with the online formula (independent reference implementation)
//   [3] Bit-exact consistency between incoming(vector) and individual incoming calls; reproduction via repeated construction
//   [4] Moment merging identity for set_diff: formula-level bit-exact consistency and consistency with overall fitting
//   [5] check_isinf_or_isnan integration: mean_result / variance_result throw after NaN / Inf contamination
//   [6] Clamping of variance_result and T=float instantiation; ULP-level cross-validation with lib::summary::reduce
//       (tile.h comment states that this check resides in the test layer)

#include "stat/welford.h"
#include "stat/tile.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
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
         catch (const EX& e) { ok_ = true; } \
         catch (const std::exception& e) { what_ = e.what(); } \
         catch (...) { what_ = "non-std exception"; } \
         if (!ok_) { report("throws " #EX " <- " #FN, __LINE__, what_); } \
       } while (0)

    void section(const char* name) { std::cout << "[RUN] " << name << '\n'; }

    using wf_t = lib::math::welford<double>;

    double nan() { return std::numeric_limits<double>::quiet_NaN(); }
    double inf() { return std::numeric_limits<double>::infinity(); }

    // 独立参考：朴素两遍矩（与在线 Welford 不同路径）
    struct moments
    {
        double mean = 0.0, m2 = 0.0;
    };
    moments two_pass(const std::vector<double>& v)
    {
        double s = 0.0;
        for (double x : v) { s += x; }
        const double m = s / double(v.size());
        double m2 = 0.0;
        for (double x : v) { m2 += (x - m) * (x - m); }
        return { m, m2 };
    }

    // ---------------------------------------------------------------- [1]
    void test_edges()
    {
        section("empty / single / constant edges");
        wf_t empty;
        CHECK(empty.count_result() == 0);
        CHECK(empty.mean_result() == 0.0);
        CHECK(empty.variance_result() == 0.0);

        wf_t one;
        one.incoming(3.75);
        CHECK(one.count_result() == 1);
        CHECK(one.mean_result() == 3.75);
        CHECK(one.variance_result() == 0.0);        // count <= 1 -> T(0)

        wf_t constant;
        constant.incoming(std::vector<double>{ 2, 2, 2, 2 });
        CHECK(constant.count_result() == 4);
        CHECK(constant.mean_result() == 2.0);
        CHECK(constant.variance_result() == 0.0);

        wf_t two;
        two.incoming(1.0); two.incoming(3.0);
        CHECK(two.mean_result() == 2.0);
        CHECK_NEAR(two.variance_result(), 2.0, 1e-12);
    }

    // ---------------------------------------------------------------- [2]
    void test_online_formula()
    {
        section("online Welford formula, step-by-step reference");
        const std::vector<double> five{ 1, 2, 3, 4, 5 };
        wf_t w;
        double count = 0.0, mean = 0.0, m2 = 0.0;
        bool step_ok = true;
        for (double x : five)
        {
            w.incoming(x);
            count += 1.0;
            const double d1 = x - mean;
            mean += d1 / count;
            const double d2 = x - mean;
            m2 += d1 * d2;
            step_ok = step_ok &&
                (w.mean_result() == mean) &&
                (w.count_result() == static_cast<size_t>(count));
        }
        CHECK(step_ok);
        CHECK(w.count_result() == 5);
        CHECK(w.mean_result() == 3.0);
        CHECK_NEAR(w.variance_result(), 2.5, 1e-12);
        CHECK_NEAR(m2 / 4.0, 2.5, 1e-12);

        const moments tp = two_pass(five);
        CHECK_NEAR(w.mean_result(), tp.mean, 1e-12);
        CHECK_NEAR(w.variance_result(), tp.m2 / 4.0, 1e-12);

        // 平移不变性：整体加常数不改变方差（浮点容差）
        wf_t shifted;
        for (double x : five) { shifted.incoming(x + 1000.0); }
        CHECK_NEAR(shifted.mean_result(), 1003.0, 1e-12);
        CHECK_NEAR(shifted.variance_result(), w.variance_result(), 1e-11);
    }

    // ---------------------------------------------------------------- [3]
    void test_incoming_vector()
    {
        section("incoming(vector) == element-wise incoming, bit-for-bit");
        const std::vector<double> data{ -3.5, 1.25, 8.0, 0.0, 17.5, -0.125 };
        wf_t a, b;
        a.incoming(data);
        for (double x : data) { b.incoming(x); }
        CHECK(a.count_result() == b.count_result());
        CHECK(a.mean_result() == b.mean_result());
        CHECK(a.variance_result() == b.variance_result());

        wf_t c;
        c.incoming(data);
        CHECK(c.mean_result() == a.mean_result());   // 同构造顺序复现
    }

    // ---------------------------------------------------------------- [4]
    void test_set_diff()
    {
        section("set_diff moment-merge identity");
        const std::vector<double> A{ 1, 2, 3, 4 };
        const std::vector<double> B{ 8, -2, 5, 0, 11 };
        wf_t wa, wb, whole;
        wa.incoming(A); wb.incoming(B);
        for (double x : A) { whole.incoming(x); }
        for (double x : B) { whole.incoming(x); }

        // 与 sum/set_diff 相同的标量输入下，按文档恒等式手算
        const double nA = 4.0, nB = 5.0, n = nA + nB;
        const double delta = wb.mean_result() - wa.mean_result();
        const double expect_mean = wa.mean_result() + delta * nB / n;
        const double expect_m2 = wa.variance_result() * (nA - 1.0)
            + (wb.variance_result() * (nB - 1.0) + delta * delta * nA * nB / n);

        wa.set_diff(wb);
        CHECK(wa.count_result() == 9);
        CHECK(wa.mean_result() == expect_mean);
        CHECK_NEAR(wa.variance_result() * 8.0, expect_m2, 1e-12);
        CHECK_NEAR(wa.mean_result(), whole.mean_result(), 1e-12);
        CHECK_NEAR(wa.variance_result(), whole.variance_result(), 1e-12);

        // 空块合并是 no-op
        wf_t base, none;
        base.incoming(A);
        const double before = base.mean_result();
        base.set_diff(none);
        CHECK(base.count_result() == 4);
        CHECK(base.mean_result() == before);
        none.set_diff(base);
        CHECK(none.count_result() == 4);            // 本空时退化为复制
        CHECK(none.mean_result() == before);

        // 与 lib::summary<T>::merge 的 mean 位级一致（同一 moment-merge 恒等式）。
        // welford 的 M2 私有，且经 variance_result()*(n-1) 读回会多一次舍入，
        // 所以这里只比对 mean，M2 由上面的公式级断言覆盖。
        lib::summary<double> sa, sb;
        sa.n = 4; sa.mean = 2.5; sa.m2 = 5.0;
        sb.n = 5; sb.mean = 4.4; sb.m2 = 94.8;
        const double expect_merge_mean =
            sa.mean + (sb.mean - sa.mean) * double(sb.n) / double(sa.n + sb.n);
        sa.merge(sb);
        CHECK(sa.n == 9);
        CHECK(sa.mean == expect_merge_mean);
    }

    // ---------------------------------------------------------------- [5]
    void test_error_contract()
    {
        section("check_isinf_or_isnan integration on result getters");
        wf_t wn;
        wn.incoming(1.0); wn.incoming(nan());       // incoming 不拒绝，结果取用才抛
        CHECK(wn.count_result() == 2);
        CHECK_THROWS_AS(std::runtime_error, [&] { (void)wn.mean_result(); });
        CHECK_THROWS_AS(std::runtime_error, [&] { (void)wn.variance_result(); });

        wf_t wi;
        wi.incoming(inf());
        CHECK_THROWS_AS(std::runtime_error, [&] { (void)wi.mean_result(); });

        wf_t wmix;
        wmix.incoming(std::vector<double>{ 1.0, 2.0, 3.0 });
        CHECK(std::isfinite(wmix.mean_result()));
        CHECK(std::isfinite(wmix.variance_result()));
    }

    // ---------------------------------------------------------------- [6]
    void test_float_and_cross_check()
    {
        section("T = float; ULP-level cross-check against lib::reduce");
        lib::math::welford<float> f;
        f.incoming(std::vector<float>{ 1, 2, 3, 4, 5 });
        CHECK(f.count_result() == 5);
        CHECK(f.mean_result() == 3.0f);
        CHECK_NEAR(f.variance_result(), 2.5f, 1e-6f);
        lib::math::welford<float> fe;
        CHECK(fe.variance_result() == 0.0f);

        // tile.h 的 @note：welford<T> 逐元素喂同一向量，是对 reduce() 的独立
        // 交叉校验（不是归约路径）；double 下两者差几个 ULP，standard_error 非位级相等。
        lib::gen_xoshiro256pp<uint64_t> rng(20240101);
        std::vector<double> returns;
        returns.reserve(20000);
        for (int i = 0; i < 20000; ++i)
        {
            returns.push_back((rng.uniform01() - 0.5) * 0.02);
        }
        wf_t w;
        w.incoming(returns);
        const lib::summary<double> s = lib::reduce<double>(returns);

        CHECK(s.n == returns.size());
        CHECK_NEAR(w.mean_result(), s.mean, 1e-15);
        CHECK_NEAR(w.variance_result(), s.variance(), 1e-15);
        const double se_w = std::sqrt(w.variance_result() / double(returns.size()));
        CHECK(se_w != s.standard_error());          // 声明：NOT bit-equal
        CHECK(std::fabs(se_w - s.standard_error()) < 1e-15);

        // float：reduce 在 common_type_t<float,double> 中累加，welford<float> 在 float 累加
        std::vector<float> rf;
        rf.reserve(20000);
        for (double v : returns) { rf.push_back(static_cast<float>(v)); }
        lib::math::welford<float> wf;
        wf.incoming(rf);
        const lib::summary<float> sf = lib::reduce<float>(rf);
        CHECK(sf.n == rf.size());
        CHECK(std::fabs(double(wf.mean_result()) - double(sf.mean)) < 1e-6);
        CHECK(std::fabs(double(wf.variance_result()) - double(sf.variance())) < 1e-6);
    }
} // namespace

int main()
{
    test_edges();
    test_online_formula();
    test_incoming_vector();
    test_set_diff();
    test_error_contract();
    test_float_and_cross_check();

    std::cout << "\n[test_welford] " << (g_checks - g_failed) << " / " << g_checks
        << " checks passed";
    if (g_failed) { std::cout << "  -- " << g_failed << " FAILED"; }
    std::cout << '\n';
    return g_failed ? 1 : 0;
}
