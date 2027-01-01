// test_bootstrap_model.cpp -- Specialized regression tests for bootstrap_model.h
//   empirical<T> contract + fit / fit_with chain of bootstrap_model<T, D>
//
// Build and run (header-only library, C++20):
//   g++ -std=c++20 -O2 -pthread -I/data/inputs test_bootstrap_model.cpp -o test_bootstrap_model && ./test_bootstrap_model
//
// Coverage:
//   [1] empirical construction / size / empty parameter type / fit / with identity / shared semantics
//   [2] empirical::sample: empty dist semantics, n==0 semantics, n>0 semantics, manual calculation of mulhi64 rejection-free index,
//       rng consumption, reproducibility with same seed
//   [3] bootstrap_model construction and fit guards (empty x / B==0), default-constructed fit rebuilds D
//   [4] fit channel (b): bit-level identical to direct call to bootstrap::incoming(D, B, stat, n);
//       bit-level identical to channel (a) when m=2^k (mulhi64 == rejection-free Lemire); reproducible key (seed, B)
//   [5] fit_with full contract: n==0 guard, empty sample exception for default-constructed model, parameter chain,
//       bit-level identical to fit when D=empirical / n=x.size()
//   [6] Custom parameterized D: full chain of four-piece set (fit / D(span) / with / sample) and numerical verification
//   [7] Exception and statistics contract: NaN/Inf statistics, three stat forms, seed=0 new stream
//   [8] T = float instantiation (including custom D)

#include "stat/bootstrap_model.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <memory>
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

    using emp_t = lib::math::empirical<double>;
    using param_t = typename emp_t::parameter;
    using model_t = lib::math::bootstrap_model<double>;
    using boot_t = lib::math::bootstrap<double>;

    const std::vector<double> x8{ 1, 2, 3, 4, 5, 6, 7, 8 };
    const uint64_t SEED = 20240101ULL;

    std::span<const double> view(const std::vector<double>& v)
    {
        return std::span<const double>(v.data(), v.size());
    }
    double nan() { return std::numeric_limits<double>::quiet_NaN(); }
    double inf() { return std::numeric_limits<double>::infinity(); }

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

    // 自定义参数化 D：验证文档要求的四件套契约。
    // fit 返回样本均值作为 shift；with 应用 shift；sample = empirical 抽样 + shift。
    struct shifted_dist
    {
        using value_type = double;
        struct parameter { double shift = 0.0; };

        static inline size_t fit_calls = 0;
        static inline double last_fit_mean = 0.0;
        static inline size_t last_fit_size = 0;

        std::shared_ptr<const std::vector<double>> x_;
        double shift_ = 0.0;

        shifted_dist() = default;
        explicit shifted_dist(std::span<const double> x)
            : x_(std::make_shared<const std::vector<double>>(x.begin(), x.end())) {
        }

        static parameter fit(std::span<const double> x)
        {
            ++fit_calls;
            last_fit_size = x.size();
            const double m = std::accumulate(x.begin(), x.end(), 0.0)
                / double(x.empty() ? 1 : x.size());
            last_fit_mean = m;
            return parameter{ m };
        }
        shifted_dist with(parameter p) const
        {
            shifted_dist c = *this;
            c.shift_ = p.shift;
            return c;
        }
        template <class URBG>
        std::vector<double> sample(lib::gen_xoshiro256pp<URBG>& rng, size_t n) const
        {
            if (!x_ || x_->empty()) { return {}; }
            const size_t m = x_->size();
            const size_t k = (n == 0) ? m : n;
            std::vector<double> out(k);
            for (auto& v : out)
            {
                const uint64_t r = rng.get_number();
                v = (*x_)[static_cast<size_t>(lib::mulhi64(r, static_cast<uint64_t>(m)))] + shift_;
            }
            return out;
        }
        size_t size() const { return x_ ? x_->size() : 0; }
    };

    // 自定义 D 的 float 版（局部类不允许成员模板，故定义在命名空间作用域）
    struct float_shift
    {
        using value_type = float;
        struct parameter { float s = 0.0f; };
        std::shared_ptr<const std::vector<float>> x_;
        float shift_ = 0.0f;
        float_shift() = default;
        explicit float_shift(std::span<const float> x)
            : x_(std::make_shared<const std::vector<float>>(x.begin(), x.end())) {
        }
        static parameter fit(std::span<const float>) { return parameter{ 1.0f }; }
        float_shift with(parameter p) const
        {
            float_shift c = *this; c.shift_ = p.s; return c;
        }
        template <class URBG>
        std::vector<float> sample(lib::gen_xoshiro256pp<URBG>& rng, size_t n) const
        {
            const size_t k = (n == 0) ? x_->size() : n;
            std::vector<float> out(k);
            for (auto& v : out)
            {
                const uint64_t r = rng.get_number();
                v = (*x_)[static_cast<size_t>(
                    lib::mulhi64(r, static_cast<uint64_t>(x_->size())))] + shift_;
            }
            return out;
        }
    };

    // ---------------------------------------------------------------- [1]
    void test_empirical_contract()
    {
        section("empirical: construction / parameter / fit / with identity");
        emp_t empty;
        CHECK(empty.size() == 0);
        CHECK(std::is_empty_v<param_t>);             // 文档：parameter 是空类型
        static_assert(std::is_same_v<typename emp_t::value_type, double>);

        emp_t e(view(x8));
        CHECK(e.size() == 8);
        emp_t ev{ std::vector<double>(x8) };
        CHECK(ev.size() == 8);
        CHECK(e.size() == ev.size());

        const param_t p = emp_t::fit(view(x8));
        (void)p;
        // 空 dist 的 sample 直接返回空向量
        lib::gen_xoshiro256pp<uint64_t> g0(SEED);
        CHECK(empty.sample(g0, 8).empty());
        CHECK(empty.sample(g0, 0).empty());

        // with() 是 identity：共享同一底层数据，同 rng 状态给出同样结果
        const emp_t w = e.with(p);
        CHECK(w.size() == e.size());
        lib::gen_xoshiro256pp<uint64_t> g1(SEED), g2(SEED);
        CHECK(e.sample(g1, 16) == w.sample(g2, 16));
        CHECK(g1.state() == g2.state());

        // 拷贝也是共享语义（shared_ptr<const vector>）
        emp_t c = e;
        lib::gen_xoshiro256pp<uint64_t> g3(SEED), g4(SEED);
        CHECK(c.sample(g3, 8) == e.sample(g4, 8));
    }

    // ---------------------------------------------------------------- [2]
    void test_empirical_sample()
    {
        section("empirical::sample: n==0 semantics, mulhi64 index, rng consumption");
        emp_t e(view(x8));
        lib::gen_xoshiro256pp<uint64_t> rng(SEED);

        const auto s8 = e.sample(rng, 8);
        CHECK(s8.size() == 8);
        bool in_set = true;
        for (double v : s8)
        {
            in_set = in_set && v >= 1.0 && v <= 8.0 &&
                std::fabs(v - std::floor(v + 0.5)) < 1e-12;
        }
        CHECK(in_set);                               // 抽取值必须来自原始样本

        // 与 mulhi64(r, m) 手算逐位一致（无 Lemire 拒绝）
        lib::gen_xoshiro256pp<uint64_t> manual(SEED);
        std::vector<double> expect(8);
        for (size_t i = 0; i < 8; ++i)
        {
            const uint64_t r = manual.get_number();
            expect[i] = x8[static_cast<size_t>(lib::mulhi64(r, uint64_t(8)))];
        }
        CHECK(s8 == expect);
        CHECK(rng.state() == manual.state());        // 消耗的随机数个数相同

        // n == 0 表示使用原始样本大小 m
        lib::gen_xoshiro256pp<uint64_t> r0(SEED);
        CHECK(e.sample(r0, 0) == s8);
        // n > 0 严格决定输出长度
        CHECK(e.sample(r0, 3).size() == 3);
        CHECK(e.sample(r0, 20).size() == 20);
        CHECK(e.sample(r0, 1).size() == 1);

        // 同 seed 复现，不同 seed 不同流
        lib::gen_xoshiro256pp<uint64_t> ra(SEED), rb(SEED + 1);
        const auto a = e.sample(ra, 32), b = e.sample(rb, 32);
        CHECK(a.size() == 32 && b.size() == 32);
        CHECK(a != b);
        lib::gen_xoshiro256pp<uint64_t> ra2(SEED);
        CHECK(e.sample(ra2, 32) == a);

        // 非 2 的幂的 m 也合法（mulhi64 不做拒绝，仍落在 [0, m-1]）
        const std::vector<double> x6{ 1, 2, 3, 4, 5, 6 };
        emp_t e6(view(x6));
        lib::gen_xoshiro256pp<uint64_t> r6(SEED);
        const auto s6 = e6.sample(r6, 50);
        CHECK(s6.size() == 50);
        bool ok6 = true;
        for (double v : s6) { ok6 = ok6 && v >= 1.0 && v <= 6.0; }
        CHECK(ok6);
    }

    // ---------------------------------------------------------------- [3]
    void test_model_construction_and_fit_guards()
    {
        section("bootstrap_model: construction & fit guards / rebuild semantics");
        model_t def;                                 // 默认构造持有空 dist
        emp_t e(view(x8));
        model_t with_d(e);
        static_assert(std::is_same_v<typename model_t::distribution_type, emp_t>);

        CHECK_THROWS_AS(std::invalid_argument, [&]
            { (void)def.fit(std::span<const double>{}, 20, mean_stat, SEED); });

        // fit 从 x 重建 D：即便 dist 为空也能正常工作
        const auto f_def = def.fit(view(x8), 20, mean_stat, SEED);
        const auto f_d = with_d.fit(view(x8), 20, mean_stat, SEED);
        CHECK(f_def.size() == 20 && f_d.size() == 20);
        CHECK(f_def.get_all() == f_d.get_all());     // 二者都从 x 重建同一 D

        // B == 0：bootstrap::incoming(D, B, ...) 直接 return，给出空结果
        const auto f0 = def.fit(view(x8), 0, mean_stat, SEED);
        CHECK(f0.empty());
        CHECK(f0.max_size() == 0);
        CHECK(std::isnan(f0.average()));
    }

    // ---------------------------------------------------------------- [4]
    void test_fit_channel_b()
    {
        section("fit goes through channel (b); bit-exact identities & reproduction key");
        const size_t B = 60;
        model_t m(emp_t(view(x8)));
        const auto f = m.fit(view(x8), B, mean_stat, SEED);
        CHECK(f.size() == B);
        CHECK(f.max_size() == B);                    // b(B, seed) 正好装满容量

        // 直调通道 (b)：D fitted(x).with(theta), n = x.size()
        const param_t theta = emp_t::fit(std::vector<double>(x8));
        boot_t direct(B, SEED);
        direct.incoming(emp_t(view(x8)).with(theta), B, mean_stat, x8.size());
        CHECK(f.get_all() == direct.get_all());

        // 通道 (a) 的 Lemire 在 m=8（2 的幂）时 threshold==0、无拒绝，与 mulhi64 一致
        boot_t channel_a(B, SEED);
        channel_a.incoming(x8, B, mean_stat);
        CHECK(f.get_all() == channel_a.get_all());

        // 复现键 = (seed, B)
        CHECK(m.fit(view(x8), B, mean_stat, SEED).get_all() == f.get_all());
        CHECK(m.fit(view(x8), B, mean_stat, SEED + 1).get_all() != f.get_all());
        const auto f40 = m.fit(view(x8), 40, mean_stat, SEED);
        CHECK(f40.size() == 40);
        bool prefix = true;
        for (size_t i = 0; i < 40; ++i) { prefix = prefix && (f40.get_all()[i] == f.get_all()[i]); }
        CHECK(prefix);                               // 同 seed 的前缀一致（单条连续流）

        // 数值合理性：bootstrap 均值围绕样本均值 4.5
        CHECK_NEAR(f.average(), 4.5, 0.3);
        CHECK(std::isfinite(f.variance()));

        // 报告层可用且与 process 同源
        const auto p = f.process();
        CHECK(p.size() == B);
        CHECK(p.average == f.average());
        CHECK(p.get_all == f.get_all());
    }

    // ---------------------------------------------------------------- [5]
    void test_fit_with()
    {
        section("fit_with: guards, parameter path, empty-dist exception");
        const size_t B = 50;
        model_t m(emp_t(view(x8)));
        model_t def;
        const param_t theta{};

        CHECK_THROWS_AS(std::runtime_error, [&]
            { (void)m.fit_with(theta, 0, B, mean_stat, SEED); });

        // 默认构造的 model：dist 为空 -> bootstrap::incoming 抛 "empty sample"
        bool caught = false; std::string msg;
        try { (void)def.fit_with(theta, 8, B, mean_stat, SEED); }
        catch (const std::runtime_error& e) { caught = true; msg = e.what(); }
        catch (...) { msg = "wrong type"; }
        CHECK(caught);
        CHECK(msg.find("distribution produced an empty sample") != std::string::npos);

        const auto fw = m.fit_with(theta, 8, B, mean_stat, SEED);
        CHECK(fw.size() == B);

        // 与直调通道 (b) 位级一致
        boot_t direct(B, SEED);
        direct.incoming(emp_t(view(x8)).with(theta), B, mean_stat, 8);
        CHECK(fw.get_all() == direct.get_all());

        // D=empirical、n=x.size()、同 seed 时 fit_with == fit
        const auto ff = m.fit(view(x8), B, mean_stat, SEED);
        CHECK(fw.get_all() == ff.get_all());

        // n 决定每轮抽取规模：n=4 与 n=8 给出不同结果
        const auto fw4 = m.fit_with(theta, 4, B, mean_stat, SEED);
        CHECK(fw4.get_all() != fw.get_all());
        CHECK(fw4.size() == B);
        CHECK(m.fit_with(theta, 8, B, mean_stat, SEED + 1).get_all() != fw.get_all());

        // fit_with 的 B==0 同样是空结果（incoming 直接 return）
        const auto fw0 = m.fit_with(theta, 8, 0, mean_stat, SEED);
        CHECK(fw0.empty());
    }

    // ---------------------------------------------------------------- [6]
    void test_custom_parameterised_D()
    {
        section("custom parameterised D: fit / D(span) / with / sample full chain");
        using custom_model = lib::math::bootstrap_model<double, shifted_dist>;
        static_assert(std::is_same_v<custom_model::distribution_type, shifted_dist>);

        const size_t B = 40;
        shifted_dist::fit_calls = 0;
        shifted_dist::last_fit_mean = 0.0;
        shifted_dist::last_fit_size = 0;

        custom_model m(shifted_dist(view(x8)));
        const auto f = m.fit(view(x8), B, mean_stat, SEED);

        // fit 调用了 D::fit，且传入的是完整 x 副本
        CHECK(shifted_dist::fit_calls == 1);
        CHECK(shifted_dist::last_fit_size == x8.size());
        CHECK_NEAR(shifted_dist::last_fit_mean, 4.5, 1e-12);
        CHECK(f.size() == B);

        // fit 内部链路：D(x).with(D::fit(x))，与直调位级一致
        boot_t direct(B, SEED);
        direct.incoming(shifted_dist(view(x8)).with(shifted_dist::fit(view(x8))),
            B, mean_stat, x8.size());
        CHECK(f.get_all() == direct.get_all());

        // 数值：等于 empirical 抽样均值 + shift(=4.5)
        boot_t base(B, SEED);
        base.incoming(emp_t(view(x8)), B, mean_stat, x8.size());
        bool shifted = true;
        for (size_t i = 0; i < B; ++i)
        {
            shifted = shifted && std::fabs(f.get_all()[i] - (base.get_all()[i] + 4.5)) < 1e-12;
        }
        CHECK(shifted);
        CHECK_NEAR(f.average(), base.average() + 4.5, 1e-12);

        // fit_with 走 dist.with(theta)，参数确实生效
        const auto fw2 = m.fit_with(shifted_dist::parameter{ 2.0 }, 8, B, mean_stat, SEED);
        CHECK(fw2.size() == B);
        CHECK_NEAR(fw2.average(), base.average() + 2.0, 1e-12);
        const auto fw10 = m.fit_with(shifted_dist::parameter{ 10.0 }, 8, B, mean_stat, SEED);
        CHECK_NEAR(fw10.average(), base.average() + 10.0, 1e-12);
        CHECK(fw2.get_all() != fw10.get_all());

        boot_t direct2(B, SEED);
        direct2.incoming(shifted_dist(view(x8)).with(shifted_dist::parameter{ 2.0 }),
            B, mean_stat, 8);
        CHECK(fw2.get_all() == direct2.get_all());

        // 默认构造的 custom model：fit 仍可重建；fit_with 因空 dist 抛错
        custom_model def;
        const auto df = def.fit(view(x8), B, mean_stat, SEED);
        CHECK(df.get_all() == f.get_all());
        CHECK_THROWS_AS(std::runtime_error, [&]
            { (void)def.fit_with(shifted_dist::parameter{ 1.0 }, 8, B, mean_stat, SEED); });
    }

    // ---------------------------------------------------------------- [7]
    struct bad_stat
    {
        double value;
        double operator()(std::span<const double>) const { return value; }
    };

    void test_error_and_stat_forms()
    {
        section("error contract / invoke_stat forms / seed=0 fresh stream");
        model_t m(emp_t(view(x8)));
        const size_t B = 20;

        CHECK_THROWS_AS(std::runtime_error, [&]
            { (void)m.fit(view(x8), B, bad_stat{ nan() }, SEED); });
        CHECK_THROWS_AS(std::runtime_error, [&]
            { (void)m.fit(view(x8), B, bad_stat{ inf() }, SEED); });
        CHECK_THROWS_AS(std::runtime_error, [&]
            { (void)m.fit_with(param_t{}, 8, B, bad_stat{ nan() }, SEED); });

        // 通道 (b) 复用 invoke_stat 的三种 callable 形态
        const auto a = m.fit(view(x8), B, mean_stat, SEED);
        const auto p = m.fit(view(x8), B, ptr_stat, SEED);
        const auto v = m.fit(view(x8), B, vec_stat, SEED);
        CHECK(p.get_all() == a.get_all());
        CHECK(v.get_all() == a.get_all());

        // seed == 0 = lib::seed() 新流：两次调用都是合法完整结果，不做数值断言
        const auto z1 = m.fit(view(x8), B, mean_stat, 0);
        const auto z2 = m.fit(view(x8), B, mean_stat, 0);
        CHECK(z1.size() == B && z2.size() == B);
        bool finite = true;
        for (double t : z1.get_all()) { finite = finite && std::isfinite(t); }
        for (double t : z2.get_all()) { finite = finite && std::isfinite(t); }
        CHECK(finite);
    }

    // ---------------------------------------------------------------- [8]
    void test_float_instantiation()
    {
        section("T = float instantiation (empirical + model + custom D)");
        const std::vector<float> xf{ 1, 2, 4, 8 };
        auto statf = [](std::span<const float> s) -> float
            {
                return std::accumulate(s.begin(), s.end(), 0.0f) / float(s.size());
            };
        lib::math::empirical<float> e{ std::span<const float>(xf) };
        CHECK(e.size() == 4);
        CHECK(std::is_empty_v<lib::math::empirical<float>::parameter>);
        lib::gen_xoshiro256pp<uint64_t> g(77);
        CHECK(e.sample(g, 0).size() == 4);

        lib::math::bootstrap_model<float> m(e);
        const auto f = m.fit(std::span<const float>(xf), 25, statf, 99);
        CHECK(f.size() == 25);
        CHECK(std::isfinite(f.average()));
        const auto fw = m.fit_with(lib::math::empirical<float>::parameter{},
            4, 25, statf, 99);
        CHECK(fw.get_all() == f.get_all());

        // 自定义 D 的 float 版：只需能编译并跑通链路
        lib::math::bootstrap_model<float, float_shift> cm{ float_shift{ std::span<const float>(xf) } };
        const auto cf = cm.fit(std::span<const float>(xf), 20, statf, 55);
        CHECK(cf.size() == 20);
        CHECK_NEAR(cf.average(), f.average() + 1.0f, 0.5f);
        const auto cw = cm.fit_with(float_shift::parameter{ 2.0f }, 4, 20, statf, 55);
        CHECK(cw.size() == 20);
        CHECK(std::isfinite(cw.average()));
    }
} // namespace

int main()
{
    test_empirical_contract();
    test_empirical_sample();
    test_model_construction_and_fit_guards();
    test_fit_channel_b();
    test_fit_with();
    test_custom_parameterised_D();
    test_error_and_stat_forms();
    test_float_instantiation();

    std::cout << "\n[test_bootstrap_model] " << (g_checks - g_failed) << " / " << g_checks
        << " checks passed";
    if (g_failed) { std::cout << "  -- " << g_failed << " FAILED"; }
    std::cout << '\n';
    return g_failed ? 1 : 0;
}
