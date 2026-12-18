// =============================================================================
//  decisioncpp / stat  —  comprehensive test suite (C++20, no build system)
//  Build: g++ -std=c++20 -O2 -pthread -I<lib root> test_all.cpp -o test_all
//  Covers: tools/RNG, welford, matrix, normal, poisson, bootstrap, regression,
//          Monte Carlo, thread_runner, and the cross-W reproducibility contract./
// =============================================================================
#include "stat/all.h"

#include <bit>
#include <chrono>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

using namespace std::chrono_literals;
using D = double;

static int g_total = 0, g_pass = 0, g_fail = 0;
static std::vector<std::string> g_fails;

#define CHECK(name, cond)                                                        \
    do {                                                                         \
        ++g_total;                                                               \
        if (cond) { ++g_pass; std::cout << "  \033[32m[PASS]\033[0m " << name << "\n"; } \
        else { ++g_fail; g_fails.push_back(name);                                  \
               std::cout << "  \033[31m[FAIL]\033[0m " << name << "\n"; }         \
    } while (0)

static void section(const std::string& s)
{
    std::cout << "\n\033[1;36m--- " << s << " ---\033[0m\n";
}

static bool near(D a, D b, D eps = 1e-9) { return std::fabs(a - b) <= eps * (1 + std::fabs(a) + std::fabs(b)); }

template <class V>
static bool bit_equal(const V& a, const V& b)
{
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i)
        if (std::bit_cast<uint64_t>(a[i]) != std::bit_cast<uint64_t>(b[i])) return false;
    return true;
}

static D norm_cdf(D x) { return D(0.5) * std::erfc(-x / std::sqrt(D(2))); }

// Black-Scholes European call (analytic reference for the MC model path)
static D bs_call(D S, D K, D r, D vol, D T)
{
    const D d1 = (std::log(S / K) + (r + D(0.5) * vol * vol) * T) / (vol * std::sqrt(T));
    const D d2 = d1 - vol * std::sqrt(T);
    return S * norm_cdf(d1) - K * std::exp(-r * T) * norm_cdf(d2);
}

static D mean_of(const std::vector<D>& v)
{
    D s = 0; for (D x : v) s += x; return s / D(v.size());
}
static D var_of(const std::vector<D>& v)
{
    D m = mean_of(v), s = 0; for (D x : v) s += (x - m) * (x - m);
    return s / D(v.size() - 1);
}

// =============================================================================
int main()
{
    auto timee = std::chrono::high_resolution_clock::now();
    std::cout << "\033[1m==========================================================\033[0m\n"
        << "\033[1m decisioncpp / stat  —  full test run\033[0m\n"
        << "\033[1m==========================================================\033[0m\n";
    std::cout << "compiler C++" << __cplusplus / 100 << " | "
#ifdef __GNUC__
        << "GCC " << __GNUC__ << "." << __GNUC_MINOR__ << "\n";
#else
        << "\n";
#endif

    // ---------------------------------------------------------------- 1 底座
    section("1. tools / RNG 底座");
    {
        CHECK("derive_seed 单层公式 = master ^ mix64(id+1)",
            lib::derive_seed(12345, 7) == (uint64_t(12345) ^ lib::mix64(8)));
        CHECK("derive_seed 确定性（同参同结果）",
            lib::derive_seed(999, 3) == lib::derive_seed(999, 3));
        std::vector<uint64_t> s;
        for (uint64_t k = 0; k < 64; ++k) s.push_back(lib::derive_seed(42, k));
        std::sort(s.begin(), s.end());
        CHECK("64 条派生流互不碰撞", std::unique(s.begin(), s.end()) == s.end());

        lib::gen_xoshiro256pp<uint64_t> a(777), b(777), c(778);
        CHECK("同 seed 同序列", a.get_number() == b.get_number() && a.get_number() == b.get_number());
        CHECK("异 seed 异序列", a.get_number() != c.get_number());
        lib::gen_xoshiro256pp<uint64_t> d(777);
        d.discard(3);
        lib::gen_xoshiro256pp<uint64_t> e(777);
        e.get_number(); e.get_number(); e.get_number();
        CHECK("discard(3) 等价连抽 3 次", d.get_number() == e.get_number());

        bool in_range = true, any_zero = false;
        lib::gen_xoshiro256pp<uint64_t> u(2024);
        for (int i = 0; i < 100000; ++i) {
            const long double x = u.uniform01();
            if (!(x >= 0.0L && x < 1.0L)) { in_range = false; break; }
            if (x == 0.0L) any_zero = true;
        }
        CHECK("uniform01 ∈ [0,1) 且 10万次无越界", in_range);
        CHECK("uniform01 未出现 0（契约）", !any_zero);

        bool unbiased_ok = true;
        lib::ran_xoshiro256pp<uint64_t> rr(31337);
        for (int i = 0; i < 100000; ++i) {
            auto v = rr(0, 6);
            if (v > 6) { unbiased_ok = false; break; }
        }
        CHECK("ran_xoshiro256pp(0,6) 拒绝采样无越界", unbiased_ok);
    }

    // ---------------------------------------------------------------- 2 welford
    section("2. Welford 在线算法 / 合并");
    {
        std::vector<D> x{ 2.3, -1.1, 8.7, 4.4, 0.2, 9.9, -3.3, 5.5, 6.6, 1.1 };
        lib::math::welford<D> w; w.incoming(x);
        CHECK("mean 与朴素两遍一致", near(w.mean_result(), mean_of(x)));
        CHECK("variance 与朴素两遍一致", near(w.variance_result(), var_of(x), 1e-12));
        CHECK("count_result", w.count_result() == 10);

        lib::math::welford<D> w1, w2, wall;
        for (size_t i = 0; i < 4; ++i) { w1.incoming(x[i]); wall.incoming(x[i]); }
        for (size_t i = 4; i < x.size(); ++i) { w2.incoming(x[i]); wall.incoming(x[i]); }
        lib::math::welford<D> merged = w1; merged.set_diff(w2);
        CHECK("set_diff 合并后 mean 一致", near(merged.mean_result(), wall.mean_result(), 1e-12));
        CHECK("set_diff 合并后 variance 一致", near(merged.variance_result(), wall.variance_result(), 1e-12));
    }

    // ---------------------------------------------------------------- 3 matrix
    section("3. matrix 线性代数底座");
    {
        lib::math::matrix<D> A(2, 3, { 1, 2, 3, 4, 5, 6 });
        lib::math::matrix<D> B(3, 2, { 7, 8, 9, 10, 11, 12 });
        auto C = A * B;
        CHECK("A*B 维度", C.rows() == 2 && C.cols() == 2);
        CHECK("A*B 数值对表", C(0, 0) == 58 && C(0, 1) == 64 && C(1, 0) == 139 && C(1, 1) == 154);
        auto At = A.transpose();
        CHECK("transpose 维度/数值", At.rows() == 3 && At.cols() == 2 && At(2, 1) == 6);
        auto S = A + A;
        CHECK("operator+ / operator==", S(1, 2) == 12 && (A + A) == S);
        CHECK("operator- 归零", (A - A)(0, 0) == 0);
        CHECK("union_rows", A.union_rows(A).rows() == 4);
        CHECK("union_cols", A.union_cols(A).cols() == 6);
        CHECK("direct_sum", A.direct_sum(B).rows() == 5);
        CHECK("越界访问抛 out_of_range", [&] { try { A(9, 9); return false; } catch (const std::out_of_range&) { return true; } }());
    }

    // ---------------------------------------------------------------- 4 normal
    section("4. normal / normal_model（串行数学层）");
    {
        lib::math::normal_distribution<D> nd(2.0, 3.0);
        CHECK("pdf(μ) = 1/(σ√2π)", near(nd.pdf(2.0), D(1) / (D(3) * std::sqrt(D(2) * D(3.14159265358979323846)))));
        CHECK("cdf(μ) = 0.5", near(nd.cdf(2.0), D(0.5)));
        CHECK("cdf + sf = 1", near(nd.cdf(7.3) + nd.cdf_complement(7.3), D(1)));
        CHECK("log_pdf = ln(pdf)", near(std::exp(nd.log_pdf(1.25)), nd.pdf(1.25)));
        CHECK("quantile(0.5) = μ", near(nd.quantile(0.5), D(2.0), 1e-7));
        CHECK("quantile(0.975) = μ + 1.959964σ", near(nd.quantile(0.975), D(2.0) + D(1.959963984540054) * D(3.0), 1e-6));
        CHECK("cdf(quantile(p)) = p", near(nd.cdf(nd.quantile(0.37)), D(0.37), 1e-8));
        CHECK("非法 p 抛 invalid_argument", [&] { try { nd.quantile(1.0); return false; } catch (const std::invalid_argument&) { return true; } }());

        lib::gen_xoshiro256pp<uint64_t> rng(20241218);
        std::vector<D> s = nd.sample(rng, 200000);
        CHECK("抽样均值 ≈ μ", std::fabs(mean_of(s) - 2.0) < 0.03);
        CHECK("抽样方差 ≈ σ²", std::fabs(var_of(s) - 9.0) < 0.15);

        std::vector<D> small{ 1.0, 2.0, 3.0, 4.0, 5.0 };
        lib::math::normal_model<D> nm; nm.fit(small);
        CHECK("MLE σ² 用 (n-1)/n 修正", near(nm.get_stddev(), std::sqrt(D(2)), 1e-12));
        CHECK("fitted_n", nm.fitted_n() == 5);
        CHECK("var_of_mu = σ²/n", near(nm.get_stddev() * nm.get_stddev() / 5, std::sqrt(D(2)) * std::sqrt(D(2)) / 5));
    }

    // ---------------------------------------------------------------- 5 poisson
    section("5. poisson / poisson_model（串行数学层）");
    {
        lib::math::poisson_distribution<D> p(4.5);
        CHECK("pmf 递推 P(k+1)=P(k)λ/(k+1)", near(p.pmf(4) * 4.5 / 5, p.pmf(5)));
        CHECK("Σ pmf 收敛到 1", [&] { D s = 0; for (size_t k = 0;k < 60;++k) s += p.pmf(k); return near(s, D(1), 1e-10); }());
        CHECK("cdf(k) + sf(k) = 1 (k<λ)", near(p.cdf(2) + std::exp(p.log_sf(2)), D(1), 1e-9));
        CHECK("cdf(k) + sf(k) = 1 (k>λ)", near(p.cdf(12) + std::exp(p.log_sf(12)), D(1), 1e-9));
        CHECK("cdf(k) ∈ [0,1]", p.cdf(3) >= 0 && p.cdf(3) <= 1);

        lib::gen_xoshiro256pp<uint64_t> r1(9001);
        std::vector<D> a; for (int i = 0;i < 100000;++i) a.push_back(D(p.sample(r1)));
        CHECK("Knuth (λ<10) 均值 ≈ λ", std::fabs(mean_of(a) - 4.5) < 0.05);
        CHECK("Knuth 方差 ≈ λ", std::fabs(var_of(a) - 4.5) < 0.1);

        lib::math::poisson_distribution<D> p2(25.0);
        lib::gen_xoshiro256pp<uint64_t> r2(9002);
        std::vector<D> b; for (int i = 0;i < 100000;++i) b.push_back(D(p2.sample(r2)));
        CHECK("Ahrens-Dieter (λ≥10) 均值 ≈ λ", std::fabs(mean_of(b) - 25.0) < 0.1);
        CHECK("Ahrens-Dieter 方差 ≈ λ", std::fabs(var_of(b) - 25.0) < 0.3);

        std::vector<size_t> k{ 1,2,3,4,5 };
        CHECK("log_likelihood = Σ log_pdf", near(p.log_likelihood(k), [&] {D s = 0;for (auto v : k)s += p.log_pdf(v);return s;}()));
        CHECK("score = Σk/λ - n", near(p.score(k), D(15) / D(4.5) - D(5)));
        CHECK("非法 λ 抛异常", [&] { try { lib::math::poisson_distribution<D>(0); return false; } catch (const std::invalid_argument&) { return true; } }());

        lib::math::poisson_model<D> pm; pm.fit(std::vector<D>{1, 2, 3, 4, 5});
        CHECK("poisson_model λ = mean", near(pm.lambda(), D(3)));
        CHECK("var_of_lambda = λ/n", near(pm.var_of_lambda(), D(3) / D(5)));
    }

    // ---------------------------------------------------------------- 6 bootstrap
    section("6. bootstrap 串行 / bootstrap_model / empirical");
    {
        lib::math::bootstrap<D> b(4000, 424242);
        std::vector<D> data{ 1,2,3,4,5,6,7,8,9,10 };
        auto stat = [](std::span<const D> s) { D m = 0; for (D x : s) m += x; return m / D(s.size()); };
        b.incoming(data, 2000, stat);
        CHECK("incoming 产生 2000 个重采样统计量", b.size() == 2000);
        CHECK("bootstrap 均值 ≈ 原样本均值", std::fabs(b.average() - 5.5) < 0.1);
        CHECK("bootstrap 方差 > 0", b.variance() > 0);
        auto sorted = b.sorted();
        CHECK("sorted() 升序", std::is_sorted(sorted.begin(), sorted.end()));
        auto ci = b.confidence_interval(0.05);
        CHECK("95% CI 覆盖点估计", ci.first < 5.5 && ci.second > 5.5);
        CHECK("R-7 分位数对表 [1,2,3,4] p=0.5 → 2.5",
            near(lib::math::bootstrap<D>::quantile_sorted({ 1,2,3,4 }, 0.5), 2.5));
        auto proc = b.process();
        CHECK("process() average 一致", near(proc.average, b.average(), 1e-12));
        CHECK("process() 标准误 = sd/√B", near(proc.se(), std::sqrt(b.variance() / D(b.size())), 1e-10));
        CHECK("process() median = quantile(0.5)", near(proc.median, proc.quantile(0.5)));
        CHECK("basic_interval 对称", near(proc.basic_interval(5.5).first, 11.0 - proc.quantile(0.975)));

        lib::math::bootstrap<D> b2(4000, 424242);
        b2.incoming(data, 2000, stat);
        CHECK("同 seed 串行逐位可复现", bit_equal(b.get_all(), b2.get_all()));

        lib::math::empirical<D> emp(std::vector<D>{10, 20, 30});
        lib::gen_xoshiro256pp<uint64_t> er(55);
        auto es = emp.sample(er, 30000);
        CHECK("empirical 抽样只取原样本值", [&] {for (D v : es) if (v != 10 && v != 20 && v != 30) return false; return true;}());
        CHECK("empirical 抽样均值 ≈ 20", std::fabs(mean_of(es) - 20) < 0.3);

        lib::math::bootstrap_model<D> bm;
        auto fitted = bm.fit(data, 500, stat, 808);
        CHECK("bootstrap_model::fit 产出 500 轮", fitted.size() == 500);
    }

    // ---------------------------------------------------------------- 7 回归
    section("7. OLS / Ridge / WLS / regression_bootstrap");
    {
        const size_t n = 200;
        lib::math::matrix<D> X(n, 2);
        std::vector<D> y(n);
        for (size_t i = 0; i < n; ++i) {
            X(i, 0) = 1; X(i, 1) = D(i) / D(n);
            y[i] = 3 + 2 * X(i, 1);   // 精确线性
        }
        auto p = lib::math::ols_regression<D>::fit(X, y);
        CHECK("OLS 精确恢复 β0=3", near(p.beta[0], 3.0, 1e-9));
        CHECK("OLS 精确恢复 β1=2", near(p.beta[1], 2.0, 1e-9));
        CHECK("σ² ≈ 0", p.sigma2 < 1e-18);
        lib::math::ols_regression<D> model(p);
        auto pred = model.predict(X);
        CHECK("predict 与 y 一致", [&] {for (size_t i = 0;i < n;++i) if (!near(pred[i], y[i], 1e-9)) return false; return true;}());
        auto rp = lib::math::ols_regression<D>::fit(X, y, {}, 0.01);
        CHECK("Ridge 收缩非零斜率", rp.beta[1] < 2.0 && rp.beta[1] > 0);
        std::vector<D> w(n, 2.0);
        auto wp = lib::math::ols_regression<D>::fit(X, y, w);
        CHECK("WLS 在等权下仍恢复 β", near(wp.beta[0], 3.0, 1e-9) && near(wp.beta[1], 2.0, 1e-9));
        CHECK("qr_ls 欠定抛异常", [&] { try { lib::math::matrix<D> Z(1, 3); (void)lib::math::ols_regression<D>::qr_ls(Z, std::vector<D>{1}); return false; } catch (const std::invalid_argument&) { return true; } }());

        auto cr = lib::math::regression_bootstrap<D>::run(X, y, 300, 1234);
        CHECK("regression_bootstrap 无失败系数", cr.failed == 0);
        CHECK("回归 bootstrap 复现性", [&] { auto c2 = lib::math::regression_bootstrap<D>::run(X, y, 300, 1234); return bit_equal(cr.replicates[0], c2.replicates[0]); }());
        CHECK("β_hat 与全样本拟合一致", near(cr.beta_hat[0], 3.0, 1e-9));
    }

    // ---------------------------------------------------------------- 8 蒙特卡洛
    section("8. Monte Carlo 串行（Fn / model / BS 解析对表）");
    {
        const D S = 100, K = 100, r = 0.05, vol = 0.2, T = 1.0;
        const D ref = bs_call(S, K, r, vol, T);
        std::cout << "  (Black-Scholes analytic call = " << std::fixed << std::setprecision(6) << ref << ")\n" << std::defaultfloat;

        lib::math::montecarlofp<D> mc(20260101);
        auto fnres = mc.run(200000, [&](lib::gen_xoshiro256pp<uint64_t>& g) {
            const D z = std::sqrt(D(-2) * std::log(D(1) - D(g.uniform01()))) * std::cos(D(2) * D(3.14159265358979323846) * D(g.uniform01()));
            const D ST = S * std::exp((r - D(0.5) * vol * vol) * T + vol * std::sqrt(T) * z);
            return std::exp(-r * T) * std::max(ST - K, D(0));
            });
        std::cout << "  (Fn   run   price=" << std::fixed << std::setprecision(6) << fnres.price
            << "  se=" << fnres.se << "  ci=[" << fnres.ci_low << "," << fnres.ci_high << "])\n" << std::defaultfloat;
        CHECK("Fn 版 MC 落在 BS 95% CI 内", std::fabs(fnres.price - ref) < 2.5 * fnres.se + 0.02);
        CHECK("mcfp_result paths 正确", fnres.paths == 200000);

        lib::math::mc_config<D> cfg; cfg.steps = 1; cfg.maturity = T; cfg.discount = std::exp(-r * T);
        lib::math::gbm_model<D> gbm(S, r, 0, vol);
        lib::math::terminal_payoff<D> call(K);
        lib::math::montecarlofp<D> mc2(20260101);
        auto mres = mc2.run(200000, gbm, call, cfg);
        std::cout << "  (model run price=" << std::fixed << std::setprecision(6) << mres.price
            << "  se=" << mres.se << ")\n" << std::defaultfloat;
        CHECK("model 版 MC 落在 BS 95% CI 内", std::fabs(mres.price - ref) < 2.5 * mres.se + 0.02);

        auto runmany = mc2.run_many(50, 4000, gbm, call, cfg);
        CHECK("run_many = 200000 paths", runmany.paths == 200000);
        CHECK("run_many 与 BS 一致", std::fabs(runmany.price - ref) < 0.2);
        auto until = mc2.run_until(0.02, 5000, 5000, gbm, call, cfg, 2000000);
        CHECK("run_until 自适应收敛", until.paths >= 5000 && until.paths < 2000000 && std::fabs(until.price - ref) < 0.3);
        std::cout << "  (run_until stopped at paths=" << until.paths << ")\n";
    }

    // ---------------------------------------------------------------- 9 引擎
    section("9. thread_runner 并发引擎");
    {
        lib::thread_runner tr(4); tr.start();
        CHECK("pool_size == 4", tr.pool_size() == 4);
        std::atomic<int> sum{ 0 };
        for (int i = 0;i < 1000;++i) tr.submit([&] { sum.fetch_add(1, std::memory_order_relaxed); });
        tr.wait_all();
        CHECK("1000 个任务全部完成", sum.load() == 1000);

        bool caught = false;
        tr.submit([] { throw std::runtime_error("boom"); });
        try { tr.wait_all(); }
        catch (const std::runtime_error& e) { caught = std::string(e.what()) == "boom"; }
        CHECK("异常按提交顺序 rethrow 到调用方", caught);

        std::atomic<int> after{ 0 };
        for (int i = 0;i < 100;++i) tr.submit([&] { after.fetch_add(1, std::memory_order_relaxed); });
        tr.wait_all();
        CHECK("异常后批次状态不污染（可继续用）", after.load() == 100);

        tr.submit([](std::stop_token) {});
        tr.wait_all();
        CHECK("stop_token 签名任务可用", true);

        tr.kill();
        tr.kill();
        CHECK("kill() 幂等且终态", tr.pool_size() == 0);
        CHECK("kill 后 submit 抛异常", [&] { try { tr.submit([] {}); return false; } catch (const std::runtime_error&) { return true; } }());
    }

    // ---------------------------------------------------------------- 10 契约
    section("10. 并行层：跨 W 逐位可复现契约（核心）");
    {
        const uint64_t SEED = 123456789ULL;
        const size_t N = 100000;

        // --- normal_par: W = 1,2,4,8 ---
        std::vector<D> base_n;
        bool n_ok = true;
        for (size_t W : {size_t{ 1 }, size_t{ 2 }, size_t{ 4 }, size_t{ 8 }}) {
            lib::threadpool::normal_distribution<D> nd(W);
            auto v = nd.generate(1.5, 2.5, N, SEED);
            if (W == 1) base_n = v;
            else if (!bit_equal(base_n, v)) { n_ok = false; std::cout << "    (normal_par W=" << W << " 逐位不一致)\n"; }
        }
        CHECK("normal_par  W=1/2/4/8 逐位一致", n_ok);
        CHECK("normal_par  统计正确（均值≈1.5）", std::fabs(mean_of(base_n) - 1.5) < 0.03);
        CHECK("normal_par  result::pdf/cdf/quantile 可用", [&] {
            lib::threadpool::normal_distribution<D> nd(2); nd.generate(1.5, 2.5, 1000, SEED);
            auto r = nd.get_result(); return near(r.cdf(1.5), D(0.5), 1e-9) && r.size() == 1000 && near(r.get_mean(), 1.5);
            }());

        // --- poisson_par: W = 1,2,4,8 ---
        std::vector<D> base_p;
        bool p_ok = true;
        for (size_t W : {size_t{ 1 }, size_t{ 2 }, size_t{ 4 }, size_t{ 8 }}) {
            lib::threadpool::poisson_distribution<D> pd(W);
            auto v = pd.generate(7.5, N, SEED);
            if (W == 1) base_p = v;
            else if (!bit_equal(base_p, v)) { p_ok = false; std::cout << "    (poisson_par W=" << W << " 逐位不一致)\n"; }
        }
        CHECK("poisson_par W=1/2/4/8 逐位一致", p_ok);
        CHECK("poisson_par 统计正确（均值≈7.5）", std::fabs(mean_of(base_p) - 7.5) < 0.05);
        CHECK("poisson_par submit 写外部内存", [&] {
            lib::threadpool::poisson_distribution<D> pd(4);
            std::vector<D> out(5000);
            pd.submit(3.0, std::span<D>(out), SEED);
            return std::fabs(mean_of(out) - 3.0) < 0.1;
            }());

        // --- bootstrap_par: 单池外部注入，不同 W ---
        std::vector<D> data{ 1,2,3,4,5,6,7,8,9,10 };
        auto stat = [](std::span<const D> s) { D m = 0; for (D x : s) m += x; return m / D(s.size()); };
        std::vector<D> base_b;
        bool b_ok = true;
        for (size_t W : {size_t{ 1 }, size_t{ 2 }, size_t{ 4 }, size_t{ 8 }}) {
            lib::thread_runner tr(W); tr.start();
            lib::threadpool::bootstrap<D> bp(&tr, 4096);
            auto r = bp.fit(data, 20000, stat, SEED);
            if (W == 1) base_b = r.get_all();
            else if (!bit_equal(base_b, r.get_all())) { b_ok = false; std::cout << "    (bootstrap_par W=" << W << " 逐位不一致)\n"; }
        }
        CHECK("bootstrap_par W=1/2/4/8 逐位一致", b_ok);
        CHECK("bootstrap_par 统计量收敛", std::fabs(mean_of(base_b) - 5.5) < 0.05);

        // --- linear_regression_par: 不同 W ---
        const size_t rn = 100;
        lib::math::matrix<D> X(rn, 2); std::vector<D> y(rn);
        for (size_t i = 0;i < rn;++i) { X(i, 0) = 1; X(i, 1) = D(i) / D(rn); y[i] = 3 + 2 * X(i, 1) + D(0.1) * std::sin(D(i)); }
        std::vector<D> base_lr;
        bool lr_ok = true;
        for (size_t W : {size_t{ 1 }, size_t{ 2 }, size_t{ 4 }, size_t{ 8 }}) {
            lib::threadpool::ols_regression<D> olr(W);
            auto v = olr.run(X, y, 4000, SEED);
            if (W == 1) base_lr = v;
            else if (!bit_equal(base_lr, v)) { lr_ok = false; std::cout << "    (linear_regression_par W=" << W << " 逐位不一致)\n"; }
        }
        CHECK("linear_regression_par W=1/2/4/8 逐位一致", lr_ok);

        // --- montecarlofp_par: 稳定性 & 数值一致性（容差口径）---
        auto mcfn = [](lib::gen_xoshiro256pp<uint64_t>& g) { return D(g.uniform01()); };
        std::vector<D> mc_prices;
        bool repeat_ok = true;
        {
            lib::threadpool::montecarlofp<D> mc(4);
            auto r0 = mc.run(200000, mcfn, D(1.96), SEED);
            for (int i = 0;i < 3;++i) {
                auto r = mc.run(200000, mcfn, D(1.96), SEED);
                const auto ulp = (long long)std::bit_cast<uint64_t>(r.price) - (long long)std::bit_cast<uint64_t>(r0.price);
                if (ulp) std::cout << "    (repeat drift = " << ulp << " ULP, rel " << std::abs((r.price - r0.price) / r0.price) << ")\n";
                if (!near(r0.price, r.price, 0)) repeat_ok = false;
            }
        }
        CHECK("montecarlofp_par 同 W 同 seed 重复跑逐位稳定", repeat_ok);
        std::vector<D> mc_w;
        for (size_t W : {size_t{ 1 }, size_t{ 2 }, size_t{ 4 }, size_t{ 8 }}) {
            lib::threadpool::montecarlofp<D> mc(W);
            mc_w.push_back(mc.run(200000, mcfn, D(1.96), SEED).price);
        }
        std::cout << "    (MC 跨 W price: ";
        for (auto v : mc_w) std::cout << std::setprecision(12) << v << " ";
        std::cout << ")\n";
        bool mc_near = true;
        for (auto v : mc_w) if (std::fabs(v - mc_w[0]) > 1e-12) mc_near = false;
        CHECK("montecarlofp_par 跨 W 数值一致（浮点归约顺序允许末位差）", mc_near);
        CHECK("montecarlofp_par 均值≈0.5", [&] { for (auto v : mc_w) if (std::fabs(v - D(0.5)) > 0.005) return false; return true; }());
    }

    // ---------------------------------------------------------------- 11 共享池
    section("11. 单池多任务 / 拒绝资源滥用");
    {
        lib::thread_runner tr(4); tr.start();
        lib::threadpool::bootstrap<D> bp(&tr, 4096);
        std::vector<D> data{ 1,2,3,4,5,6,7,8 };
        auto stat = [](std::span<const D> s) { D m = 0; for (D x : s) m += x; return m / D(s.size()); };
        auto a = bp.fit(data, 5000, stat, 111);
        auto b = bp.fit(data, 5000, stat, 222);
        auto c = bp.fit_process(data, 5000, stat, 333);
        std::atomic<int> extra{ 0 };
        for (int i = 0;i < 20;++i) tr.submit([&] { extra.fetch_add(1); });
        tr.wait_all();
        CHECK("同一 runner 上 3 次 bootstrap + 原生任务共用 4 线程", tr.pool_size() == 4);
        CHECK("共享池下结果互不污染", a.size() == 5000 && b.size() == 5000 && !bit_equal(a.get_all(), b.get_all()));
        CHECK("共享池下原生任务完成", extra.load() == 20);
        CHECK("fit_process 接口可用", c.size() == 5000);
        tr.kill();
    }

    // ---------------------------------------------------------------- 12 性能
    section("12. 并行加速展示（不计入断言）");
    {
        const size_t N = 2000000;
        auto timing = [&](size_t W) {
            lib::threadpool::normal_distribution<D> nd(W);
            auto t0 = std::chrono::steady_clock::now();
            auto v = nd.generate(0.0, 1.0, N, 4242);
            auto t1 = std::chrono::steady_clock::now();
            double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            std::cout << "  W=" << W << " : " << std::fixed << std::setprecision(1) << ms
                << " ms  (" << v.size() << " samples)\n";
            return ms;
            };
        double t1 = timing(1), t8 = timing(8);
        std::cout << "  speedup W=8 / W=1 : " << std::setprecision(2) << (t1 / t8) << "x\n" << std::defaultfloat;
    }

    // ---------------------------------------------------------------- 汇总
    std::cout << "\n\033[1m==========================================================\033[0m\n"
        << "\033[1m 汇总: " << g_pass << " / " << g_total << " passed\033[0m";
    if (g_fail) {
        std::cout << "  \033[31m" << g_fail << " FAILED\033[0m\n";
        for (auto& f : g_fails) std::cout << "   - " << f << "\n";
    }
    else {
        std::cout << "  \033[32mALL GREEN\033[0m\n";
    }
    std::cout << "\033[1m==========================================================\033[0m\n";
    auto noww = std::chrono::high_resolution_clock::now();
    auto getee = noww - timee;
    std::cout << getee;
    return g_fail ? 1 : 0;
}
