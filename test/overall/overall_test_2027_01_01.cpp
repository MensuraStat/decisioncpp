// =============================================================================
// decisioncpp overall test (single file)
//
// Compile: g++ -std=c++20 -O2 -Wall -Wextra -Wpedantic -pthread -I<stat directory> overall_test.cpp -o overall_test
// Run: ./overall_test
// Exit code: 0 = all passed; 1 = failures present
//
// Covers all 28 header files under the all.h umbrella header, grouped as:
// "Utilities / Deterministic Core → Distributions → Statistical Engine →
// Parallel Executor → Contracts". Focuses on verifying the library's two claimed contracts:
//   (1) scheduling-invariant by (seed, count): same (seed, count) yields bit-level identical results across W / chunk
//   (2) degenerate must be observable: degeneracy throws an exception instead of fabricating 0
// Also includes probes for fix points such as log-domain tails, ridge penalty_scale, sampling endpoint rejection, and BCa saturation.
// =============================================================================

#include "stat/all.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <iostream>
#include <limits>
#include <numeric>
#include <span>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace tst
{
    struct counter
    {
        std::size_t checks = 0;
        std::size_t fails = 0;
        std::string group;
        void begin(const char* g)
        {
            group = g;
            std::printf("\n--- %s ---\n", g);
        }
        void ok(bool c, const char* expr, int line)
        {
            ++checks;
            if (!c)
            {
                ++fails;
                std::printf("  [FAIL] L%d: %s\n", line, expr);
            }
        }
        std::size_t group_checks = 0, group_fails = 0;
        void start_group(const char* g)
        {
            begin(g);
            group_checks = checks;
            group_fails = fails;
        }
        void end_group()
        {
            std::size_t c = checks - group_checks, f = fails - group_fails;
            std::printf("[%s] %-26s checks=%zu fails=%zu\n", f ? "FAIL" : "PASS", group.c_str(), c, f);
        }
    };
    counter g;

    template <class T>
    bool bit_equal(const T& a, const T& b)
    {
        return std::memcmp(&a, &b, sizeof(T)) == 0;
    }
    template <class T>
    bool bit_equal_vec(const std::vector<T>& a, const std::vector<T>& b)
    {
        if (a.size() != b.size()) return false;
        return std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0;
    }
    template <class T>
    bool near(T a, T b, T rel = T(1e-10), T abs = T(1e-12))
    {
        if (std::isnan(a) || std::isnan(b)) return false;
        if (std::isinf(a) || std::isinf(b)) return a == b;
        return std::fabs(a - b) <= rel * std::max(std::fabs(a), std::fabs(b)) + abs;
    }
    template <class E, class F>
    bool throws(F&& f)
    {
        try { f(); }
        catch (const E&) { return true; }
        catch (...) { return false; }
        return false;
    }
}

#define CHECK(...)       tst::g.ok(static_cast<bool>(__VA_ARGS__), #__VA_ARGS__, __LINE__)
#define CHECK_THROWS(E, ...) tst::g.ok(tst::throws<E>([&]{ (void)(__VA_ARGS__); }), "throws " #E " : " #__VA_ARGS__, __LINE__)
#define GROUP(name)      tst::g.start_group(name)
#define END_GROUP()      tst::g.end_group()

using dbl = double;

// =============================================================================
//  1. tools / xoshiro256pp / welford / tile / thread_runner
// =============================================================================
static void test_core()
{
    GROUP("core: tools/rng/tile");

    CHECK(lib::seed() != 0);
    CHECK(lib::derive_seed(42, 0) != 0);
    CHECK(lib::seed_for(42, 7) == lib::derive_seed(42, 7));
    CHECK(lib::spawn(42, 7).state() == lib::spawn(42, 7).state());
    CHECK(lib::spawn(42, 7).state() != lib::spawn(42, 8).state());
    CHECK(lib::mix64(12345) == lib::mix64(12345));
    CHECK(lib::mulhi64(uint64_t{ 1 } << 63, 2) == 1);
    CHECK(lib::mulhi64(0, 12345) == 0);
    CHECK_THROWS(std::runtime_error, lib::check_isinf_or_isnan(std::numeric_limits<dbl>::quiet_NaN()));
    CHECK_THROWS(std::runtime_error, lib::check_isinf_or_isnan(std::numeric_limits<dbl>::infinity()));
    lib::check_isinf_or_isnan(-0.0);                       // -0.0 不是 NaN/Inf
    CHECK(true);

    // uniform01: [0,1) 2^53 网格
    lib::gen_xoshiro256pp<uint64_t> rng(20270101);
    bool in_range = true, any_pos = false;
    for (int i = 0; i < 2000; ++i)
    {
        const dbl u = rng.uniform01();
        if (!(u >= 0.0 && u < 1.0)) { in_range = false; break; }
        if (u > 0.0) any_pos = true;
    }
    CHECK(in_range);
    CHECK(any_pos);
    lib::gen_xoshiro256pp<uint64_t> r1(7), r2(7);
    CHECK(r1.get_number() == r2.get_number());
    r1.reseed(7); lib::gen_xoshiro256pp<uint64_t> r3(7); CHECK(r1.state() == r3.state());

    lib::ran_xoshiro256pp<uint64_t> rd(99);
    bool bounded = true;
    for (int i = 0; i < 1000; ++i) { const auto v = rd(3, 11); if (v < 3 || v > 11) { bounded = false; break; } }
    CHECK(bounded);

    // welford 在线方差 + set_diff 与 tile::summary::merge 的位级同一性
    lib::math::welford<dbl> w;
    const std::vector<dbl> xs{ 1.0, 2.5, -3.25, 8.0, 0.125, 4.75, -1.5, 6.0 };
    for (dbl x : xs) w.incoming(x);
    CHECK(tst::near(w.mean_result(), std::accumulate(xs.begin(), xs.end(), 0.0) / xs.size()));
    CHECK(w.count_result() == xs.size());
    CHECK(w.variance_result() > 0.0);

    lib::math::welford<dbl> wa, wb;
    for (std::size_t i = 0; i < 4; ++i) wa.incoming(xs[i]);
    for (std::size_t i = 4; i < xs.size(); ++i) wb.incoming(xs[i]);
    lib::summary<dbl> sa{ 4, wa.mean_result(), wa.variance_result() * 3.0 };
    lib::summary<dbl> sb{ 4, wb.mean_result(), wb.variance_result() * 3.0 };
    wa.set_diff(wb);
    sa.merge(sb);
    CHECK(tst::bit_equal(sa.mean, wa.mean_result()));    // mean 位级相同
    CHECK(tst::near(sa.m2, wa.variance_result() * (xs.size() - 1), 1e-14, 1e-14));

    const lib::summary<dbl> red = lib::reduce(xs);
    CHECK(red.n == xs.size());
    CHECK(tst::near(red.mean, w.mean_result(), 1e-14, 1e-14));
    CHECK(tst::near(red.variance(), w.variance_result(), 1e-12, 1e-12));
    CHECK(red.standard_error() > 0.0);
    lib::summary<dbl> e0;
    CHECK(e0.standard_error() == std::numeric_limits<dbl>::infinity());
    CHECK(e0.variance() == 0.0);

    lib::scheduler sch(1000, 4, 8);
    CHECK(sch.width() >= 4);
    CHECK(sch.njob() == (1000 + sch.width() - 1) / sch.width());

    // thread_runner 直接用法：N 个 submit + 同线程 wait_all
    {
        lib::thread_runner tr(3);
        CHECK(tr.pool_size() == 0 || tr.pool_size() == 3);
        CHECK_THROWS(std::runtime_error, tr.submit([] {}));   // 未 start
        tr.start();
        std::atomic<int> sum{ 0 };
        for (int i = 0; i < 30; ++i) tr.submit([&sum, i] { sum.fetch_add(i); });
        tr.wait_all();
        CHECK(sum.load() == 29 * 30 / 2);
        tr.kill();
        tr.kill();                                            // 幂等
        CHECK_THROWS(std::logic_error, tr.start());           // kill 后不可重启
    }

    END_GROUP();
}

// =============================================================================
//  2. matrix
// =============================================================================
static void test_matrix()
{
    GROUP("matrix");

    lib::math::matrix<dbl> A(2, 3);
    A(0, 0) = 1; A(0, 1) = 2; A(0, 2) = 3;
    A(1, 0) = 4; A(1, 1) = 5; A(1, 2) = 6;
    CHECK(A.rows() == 2 && A.cols() == 3 && A.size() == 6);
    const auto At = A.transpose();
    CHECK(At.rows() == 3 && At.cols() == 2);
    CHECK(tst::near(At(2, 0), A(0, 2)));
    CHECK_THROWS(std::out_of_range, A(2, 0));
    CHECK_THROWS(std::invalid_argument, lib::math::matrix<dbl>(2, 2, std::vector<dbl>{1, 2, 3}));

    lib::math::matrix<dbl> B(3, 2);
    B(0, 0) = 1; B(0, 1) = 2; B(1, 0) = 3; B(1, 1) = 4; B(2, 0) = 5; B(2, 1) = 6;
    const auto C = A * B;
    CHECK(C.rows() == 2 && C.cols() == 2);
    CHECK(tst::near(C(0, 0), 22.0));
    CHECK(tst::near(C(1, 1), 64.0));
    CHECK_THROWS(std::invalid_argument, A * A);

    lib::math::matrix<dbl> D(2, 3);
    D(0, 0) = 6; D(0, 1) = 1; D(0, 2) = 9; D(1, 0) = 0; D(1, 1) = 8; D(1, 2) = 2;
    const auto sum = A + D, dif = A - D, emin = A.elementwise_min(D);
    CHECK(tst::near(sum(0, 0), 7.0));
    CHECK(tst::near(dif(1, 2), 4.0));
    CHECK(tst::near(emin(0, 1), 1.0));
    CHECK(sum == (A + D));
    CHECK(A != D);
    lib::math::matrix<dbl> E = A; E += D;
    CHECK(E == sum);
    E -= D; CHECK(E == A);

    const auto ur = A.union_rows(D), uc = A.union_cols(D), ds = A.direct_sum(D);
    CHECK(ur.rows() == 4 && ur.cols() == 3);
    CHECK(uc.rows() == 2 && uc.cols() == 6);
    CHECK(ds.rows() == 4 && ds.cols() == 6);
    CHECK(tst::near(ur(3, 2), 2.0));
    CHECK(tst::near(uc(0, 3), 6.0));                 // D 的首列拼到索引 3
    CHECK_THROWS(std::invalid_argument, A.union_cols(At));

    END_GROUP();
}

// =============================================================================
//  3. 连续分布：normal / normal_model / exponential / geometric
// =============================================================================
static void test_distributions()
{
    GROUP("distributions: normal");

    const std::vector<dbl> obs{ 2.1, 3.4, 1.8, 4.2, 2.9, 3.1, 2.5, 3.8 };
    lib::math::normal_model<dbl> nm;
    nm.fit(obs);
    CHECK(nm.fitted_n() == obs.size());
    CHECK(tst::near(nm.get_mean(), std::accumulate(obs.begin(), obs.end(), 0.0) / obs.size()));
    CHECK(nm.get_stddev() > 0.0);
    CHECK_THROWS(std::logic_error, lib::math::normal_model<dbl>().get_mean());

    lib::math::normal_distribution<dbl> nd(nm.get_mean(), nm.get_stddev());
    CHECK(tst::near(nd.cdf(nm.get_mean()), 0.5, 1e-12, 1e-12));
    CHECK(tst::near(nd.cdf_complement(nm.get_mean()), 0.5, 1e-12, 1e-12));
    CHECK(tst::near(nd.cdf(1.0) + nd.cdf_complement(1.0), 1.0, 1e-12, 1e-12));
    CHECK(nd.pdf(nm.get_mean()) > 0.0);
    CHECK(tst::near(std::exp(nd.log_pdf(2.0)), nd.pdf(2.0)));
    for (dbl p : { 0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99 })
    {
        CHECK(tst::near(nd.cdf(nd.quantile(p)), p, 1e-9, 1e-9));
    }
    CHECK_THROWS(std::invalid_argument, nd.quantile(0.0));
    CHECK_THROWS(std::invalid_argument, nd.quantile(1.0));
    CHECK(std::isfinite(nd.log_likelihood(obs)));
    CHECK(std::isfinite(nd.aic(obs)) && std::isfinite(nd.bic(obs)));
    dbl dmu = 0, dsg = 0;
    nd.score(obs, dmu, dsg);
    CHECK(std::isfinite(dmu) && std::isfinite(dsg));
    CHECK(nd.var_of_mu() > 0 && nd.std_error_mu() > 0);
    CHECK(nd.var_of_sigma() > 0 && nd.std_error_sigma() > 0);

    // 两套 Box-Muller 流：合法但不可互换（已声明的契约差异）
    lib::gen_xoshiro256pp<uint64_t> s1(4242), s2(4242), s3(4242);
    const dbl a = nd.sample(s1), b = nm.sample(s2);
    CHECK(std::isfinite(a) && std::isfinite(b));
    CHECK(!tst::bit_equal(a, b));
    const auto many = nd.sample(s3, 2000);          // const 批量重载
    CHECK(many.size() == 2000);
    bool clean = true;
    for (dbl v : many) if (!std::isfinite(v)) { clean = false; break; }
    CHECK(clean);

    END_GROUP();

    GROUP("distributions: exponential");

    lib::math::exponential_distribution<dbl> ex(2.5);
    CHECK(tst::near(ex.mean(), 0.4));
    CHECK(tst::near(ex.var(), 0.16));
    CHECK(tst::near(ex.sd(), 0.4));
    CHECK(tst::near(ex.median(), std::log(2.0) / 2.5));
    CHECK(std::isinf(ex.log_pdf(-1.0)));
    CHECK(tst::near(ex.pdf(0.4), std::exp(ex.log_pdf(0.4))));
    for (dbl q : { 0.01, 0.25, 0.5, 0.75, 0.99 })
    {
        const dbl x = ex.quantile(q);
        CHECK(tst::near(ex.cdf(x), q, 1e-10, 1e-10));
        CHECK(tst::near(std::exp(ex.log_sf(x)), ex.sf(x)));
    }
    CHECK_THROWS(std::invalid_argument, ex.quantile(1.0));
    const std::vector<dbl> expdata{ 0.1, 0.3, 0.8, 1.2, 0.05, 0.6, 0.44 };
    const auto exf = lib::math::exponential_distribution<dbl>::fit(expdata);
    CHECK(tst::near(exf.lambda(), 1.0 / (std::accumulate(expdata.begin(), expdata.end(), 0.0) / expdata.size())));
    CHECK(std::isfinite(exf.log_likelihood(expdata)));
    CHECK(std::isfinite(exf.score(expdata)));
    CHECK(std::isfinite(exf.aic(expdata)) && std::isfinite(exf.bic(expdata)));

    // 端点拒绝：无 -0.0 / NaN / Inf / 负值（double 与 float）
    {
        lib::gen_xoshiro256pp<uint64_t> er(777);
        bool ok = true;
        for (int i = 0; i < 20000; ++i)
        {
            const dbl v = ex.sample(er);
            if (!std::isfinite(v) || v <= 0.0 || std::signbit(v)) { ok = false; break; }
        }
        CHECK(ok);
    }
    {
        lib::math::exponential_distribution<float> exf1(0.75f);
        lib::gen_xoshiro256pp<uint64_t> er(778);
        bool ok = true;
        for (int i = 0; i < 20000; ++i)
        {
            const float v = exf1.sample(er);
            if (!std::isfinite(v) || v <= 0.0f || std::signbit(v)) { ok = false; break; }
        }
        CHECK(ok);
    }

    END_GROUP();

    GROUP("distributions: geometric");

    lib::math::geometric_distribution<dbl> geo(0.3);
    CHECK(tst::near(geo.mean(), 0.7 / 0.3));
    CHECK(tst::near(geo.var(), 0.7 / (0.3 * 0.3)));
    CHECK(tst::near(geo.pdf(0), 0.3));
    CHECK(tst::near(std::exp(geo.log_pdf(3)), geo.pdf(3)));
    CHECK(tst::near(std::exp(geo.log_cdf(3)), geo.cdf(3)));
    CHECK(geo.cdf(0) < geo.cdf(1) && geo.cdf(1) < geo.cdf(2));
    for (dbl u : { 0.0, 0.2, 0.5, 0.9 })
    {
        const std::size_t k = geo.quantile(u);
        CHECK(geo.cdf(k) >= u || tst::near(geo.cdf(k), u, 1e-10, 1e-10));
    }
    CHECK_THROWS(std::invalid_argument, geo.quantile(1.0));
    const std::vector<std::size_t> gk{ 0, 1, 0, 4, 2, 0, 1, 7, 3 };
    const auto gf = lib::math::geometric_distribution<dbl>::fit(gk);
    CHECK(gf.p() > 0.0 && gf.p() < 1.0);
    CHECK(std::isfinite(gf.log_likelihood(gk)) && std::isfinite(gf.score(gk)));
    CHECK(std::isfinite(gf.aic(gk)) && std::isfinite(gf.bic(gk)));
    {
        lib::gen_xoshiro256pp<uint64_t> gr(31);
        bool ok = true;
        for (int i = 0; i < 2000; ++i) { const auto v = geo.sample(gr); if (v > 100000) { ok = false; break; } }
        CHECK(ok);
    }

    END_GROUP();

    GROUP("distributions: poisson");

    lib::math::poisson_distribution<dbl> po(3.5);
    CHECK(tst::near(po.log_pdf(0), -3.5));
    CHECK(tst::near(po.pmf(2), std::exp(po.log_pdf(2))));
    CHECK(tst::near(po.cdf(3) + std::exp(po.log_sf(3)), 1.0, 1e-10, 1e-10));
    CHECK(po.cdf(0) < po.cdf(1) && po.cdf(1) < po.cdf(10));
    CHECK(tst::near(std::exp(po.log_cdf(4)), po.cdf(4), 1e-9, 1e-9));
    CHECK(tst::near(lib::math::poisson_distribution<dbl>::from_rate(2.0, 1.75).log_pdf(3), po.log_pdf(3)));
    const std::vector<std::size_t> pk{ 3, 4, 2, 5, 3, 1, 6, 3 };
    CHECK(std::isfinite(po.log_likelihood(pk)));
    CHECK(std::isfinite(po.score(pk)) && std::isfinite(po.score_log_lambda(pk)));
    CHECK(std::isfinite(po.aic(pk)) && std::isfinite(po.bic(pk, pk.size())));
    CHECK_THROWS(std::invalid_argument, po.bic(pk, 3));
    CHECK_THROWS(std::invalid_argument, lib::math::poisson_distribution<dbl>(0.0));
    {
        lib::gen_xoshiro256pp<uint64_t> pr(5), pr2(5);
        const auto k1 = po.sample(pr), k2 = po.sample(pr2);
        CHECK(k1 == k2);                                  // 同 seed 确定性
        CHECK(k1 < 1000);
        // 自定义 Uniform01 入口 + u=0 由调用方处理
        const auto k3 = po.sample([n = 0]() mutable { return std::array<dbl, 8>{0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2}[(n++) % 8]; });
        CHECK(k3 < 1000);
    }
    {
        lib::math::poisson_model<dbl> pm;
        pm.fit(std::vector<dbl>{ 3, 4, 2, 5, 3, 1, 6, 3 });
        CHECK(tst::near(pm.lambda(), 27.0 / 8.0));
        CHECK(pm.fitted_n() == 8);
        CHECK(pm.wald_lo() < pm.lambda() && pm.wald_hi() > pm.lambda());
        CHECK(std::isfinite(pm.aic(pk)) && std::isfinite(pm.bic(pk)));
        CHECK(pm.distribution().pmf(3) > 0.0);
        CHECK_THROWS(std::logic_error, lib::math::poisson_model<dbl>().lambda());
    }

    END_GROUP();
}

// =============================================================================
//  4. bayesian 密度族 / mcmc 统计层
// =============================================================================
static void test_bayesian_and_mcmc()
{
    GROUP("bayesian: density family");

    lib::math::bayesian<dbl> by(2.5, 1.5);
    CHECK_THROWS(std::invalid_argument, lib::math::bayesian<dbl>(0.0, 1.0));
    by.update(4, 2.0);
    by.update(0, 1.0);                                   // k=0 合法
    CHECK(tst::near(by.shape(), 6.5));
    CHECK(tst::near(by.rate(), 4.5));
    CHECK(tst::near(by.mean(), 6.5 / 4.5));
    CHECK(tst::near(by.var(), 6.5 / (4.5 * 4.5)));
    CHECK(by.sd() > 0.0 && by.mode() > 0.0);
    CHECK(std::isinf(by.log_pi(-1.0)) && std::signbit(by.log_pi(-1.0)));
    CHECK(std::isfinite(by.log_pi_theta(0.0)));

    // log_pdf - log_pi == a ln b - lgamma(a)
    for (dbl lam : { 0.01, 0.3, 1.0, 2.0, 8.0 })
    {
        const dbl expect = by.shape() * std::log(by.rate()) - std::lgamma(by.shape());
        CHECK(tst::near(by.log_pdf(lam) - by.log_pi(lam), expect, 1e-13, 1e-12));
        CHECK(tst::near(by.pdf(lam), std::exp(by.log_pdf(lam))));
        CHECK(tst::near(by.cdf(lam), std::exp(by.log_cdf(lam))));
        CHECK(by.log_cdf(lam) <= 0.0);
        CHECK(by.log_sf(lam) <= 0.0 || tst::near(by.log_sf(lam), 0.0));
    }
    for (dbl p : { 0.001, 0.05, 0.25, 0.5, 0.75, 0.95, 0.999 })
    {
        const dbl q = by.quantile(p);
        CHECK(tst::near(by.cdf(q), p, 1e-8, 1e-8));
    }
    CHECK_THROWS(std::invalid_argument, by.quantile(0.0));
    CHECK(tst::near(by.log_cdf(std::numeric_limits<dbl>::infinity()), 0.0));
    CHECK(std::isinf(by.log_sf(std::numeric_limits<dbl>::infinity())));
    CHECK(std::isinf(by.log_cdf(0.0)) && std::signbit(by.log_cdf(0.0)));
    CHECK(tst::near(by.log_sf(0.0), 0.0));

    // log 域修复点：极端尾部必须给出有限值而非 -inf
    {
        lib::math::bayesian<dbl> big(1000.0, 1.0);
        const dbl lc = big.log_cdf(200.0);
        CHECK(std::isfinite(lc));
        CHECK(tst::near(lc, -813.5879802560016, 1e-10, 1e-8));
        const dbl ls = big.log_sf(3000.0);
        CHECK(std::isfinite(ls));
        CHECK(ls < -900.0 && ls > -1000.0);
        CHECK(big.cdf(200.0) >= 0.0);
    }
    {
        lib::math::bayesian<dbl> small(0.7, 2.0);
        const dbl ls = small.log_sf(1e100);
        CHECK(std::isfinite(ls));
        CHECK(tst::near(ls, -2e100, 1e-12, 1e90));
    }
    {
        lib::math::bayesian<dbl> b2(1000.0, 1.0);
        CHECK(tst::near(b2.cdf(b2.quantile(0.5)), 0.5, 1e-8, 1e-8)); // 中心渐近分支
    }

    END_GROUP();

    GROUP("bayesian: mcmc participation");

    lib::math::mcmcconfig<dbl> cfg;
    cfg.n_iter = 3000; cfg.burn_in = 200; cfg.thin = 5; cfg.sigma = 0.7; cfg.seed = 424242;
    const auto chain = by.run_posterior(cfg, { 0.0 });   // theta=0 -> lambda=1
    CHECK(chain.n_rows > 0);
    CHECK(chain.dim() == 1);
    CHECK(!chain.empty());
    CHECK(chain.accept_rate >= 0.0 && chain.accept_rate <= 1.0);
    CHECK_THROWS(std::out_of_range, chain.at(chain.n_rows, 0));
    const auto th = chain.axis(0);
    CHECK(th.size() == chain.n_rows);
    CHECK(std::isfinite(lib::math::mean<dbl>(std::span<const dbl>(th))));
    CHECK(std::isfinite(lib::math::variance<dbl>(std::span<const dbl>(th))));
    CHECK(std::isfinite(lib::math::autocov<dbl>(std::span<const dbl>(th), 1)));
    CHECK(std::isfinite(lib::math::lag1_autocorr<dbl>(std::span<const dbl>(th))));
    CHECK(lib::math::ess<dbl>(std::span<const dbl>(th)) > 0.0);
    CHECK(lib::math::ess_all<dbl>(chain).size() == 1);

    const auto ps = by.summarize_posterior(cfg, { 0.0 });
    CHECK(tst::near(ps.mean_closed, by.mean()));
    CHECK(tst::near(ps.sd_closed, by.sd()));
    CHECK(std::isfinite(ps.mean_mc) && ps.mean_mc > 0.0);
    CHECK(ps.ess_ > 0.0);
    CHECK(std::isfinite(ps.mcse_theta) && std::isfinite(ps.mcse_lambda));
    CHECK(ps.n_rows == chain.n_rows);

    // rhat 退化必须可观测：m<2 抛异常而不是伪造 1
    CHECK_THROWS(std::invalid_argument,
        lib::math::rhat<dbl>(std::span<const std::vector<dbl>>(std::vector<std::vector<dbl>>{ th })));
    {
        std::vector<std::vector<dbl>> two{ th, th };
        const std::span<const std::vector<dbl>> sp(two);
        CHECK(std::isfinite(lib::math::rhat<dbl>(sp)));
        // 非退化多链
        std::vector<std::vector<dbl>> c2;
        c2.push_back(th);
        std::vector<dbl> shifted;
        for (dbl v : th) shifted.push_back(v + 0.01 * v);
        c2.push_back(shifted);
        const std::span<const std::vector<dbl>> sp2(c2);
        CHECK(std::isfinite(lib::math::rhat<dbl>(sp2)));
        // 真正退化：链内方差为 0 时抛 logic_error 而非伪造 1
        std::vector<std::vector<dbl>> flat_chains(2, std::vector<dbl>(100, 1.0));
        const std::span<const std::vector<dbl>> sp3(flat_chains);
        CHECK_THROWS(std::logic_error, lib::math::rhat<dbl>(sp3));
    }
    CHECK_THROWS(std::invalid_argument, lib::math::mcmc<dbl>(lib::math::mcmcconfig<dbl>{ 100, 100, 1, 1.0, 1 }));
    {
        lib::math::mcmc<dbl> ke(cfg);
        CHECK(ke.seed_observe() == cfg.seed);
        CHECK_THROWS(std::invalid_argument, ke.run(by.log_pi_theta_callable(), {}));
    }

    END_GROUP();
}

// =============================================================================
//  5. bootstrap / bootstrap_model / regression_bootstrap
// =============================================================================
static void test_bootstrap()
{
    GROUP("bootstrap (serial)");

    const std::vector<dbl> x{ 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0 };
    const auto mean_stat = [](std::span<const dbl> s) -> dbl
        {
            return std::accumulate(s.begin(), s.end(), 0.0) / static_cast<dbl>(s.size());
        };

    lib::math::bootstrap<dbl> b(4096, 20270101);
    b.incoming(x, 300, mean_stat);                         // 通道 (a) 非参数
    CHECK(b.size() == 300);
    CHECK(!b.empty());
    CHECK(std::isfinite(b.sum()) && std::isfinite(b.average()));
    CHECK(b.variance() > 0.0);
    const auto sorted = b.sorted();
    CHECK(std::is_sorted(sorted.begin(), sorted.end()));
    CHECK(tst::near(b.quantile(0.5), lib::math::bootstrap<dbl>::quantile_sorted(sorted, 0.5)));
    const auto ci = b.confidence_interval(0.05);
    CHECK(ci.first <= ci.second);
    CHECK(b.get_all().size() == 300);
    CHECK(b.get_all_as<std::vector<dbl>>().size() == 300);

    const auto proc = b.process();
    CHECK(proc.size() == 300);
    CHECK(tst::near(proc.mean(), b.average(), 1e-12, 1e-12));
    CHECK(proc.stddev() > 0.0 && proc.se() > 0.0);
    CHECK(proc.confidence_interval().first <= proc.confidence_interval().second);
    CHECK(proc.basic_interval(4.5).first <= proc.basic_interval(4.5).second);
    CHECK(std::isfinite(proc.bias(4.5)));
    CHECK(proc.bias_shift_interval(4.5).first <= proc.bias_shift_interval(4.5).second);
    const auto bca = proc.bca_interval(4.5, 0.0, 0.05);  // 真实 Efron BCa
    CHECK(bca.first <= bca.second);
    CHECK(std::isfinite(bca.first) && std::isfinite(bca.second));

    // BCa 饱和：所有复制大于 theta_hat 时显式抛 domain_error
    {
        lib::math::bootstrap<dbl> sat(4096, 1);
        std::vector<dbl> allbig(200, 10.5);
        sat.incoming_raw(std::move(allbig));
        const auto pr = sat.process();
        CHECK_THROWS(std::domain_error, pr.bca_interval(5.0, 0.0, 0.05));
    }

    b.reset(); CHECK(b.empty());
    b.incoming(x, 10, mean_stat); CHECK(b.size() == 10);
    b.release(); CHECK(b.empty());
    CHECK_THROWS(std::invalid_argument, lib::math::bootstrap<dbl>(4, 1).incoming(x, 5, mean_stat));

    // 通道 (b) 分布驱动
    {
        lib::math::empirical<dbl> emp{ std::vector<dbl>(x) };
        lib::math::bootstrap<dbl> bb(4096, 99);
        bb.incoming(emp, 200, mean_stat, x.size());
        CHECK(bb.size() == 200);
        CHECK(std::isfinite(bb.average()));
        CHECK(emp.size() == x.size());
        lib::gen_xoshiro256pp<uint64_t> er(3);
        CHECK(emp.sample(er, 0).size() == x.size());
    }

    END_GROUP();

    GROUP("bootstrap_model / stat_callback");

    {
        lib::math::bootstrap_model<dbl> bm;
        auto r = bm.fit(std::span<const dbl>(x), 200, mean_stat, 12345);
        CHECK(r.size() == 200 && std::isfinite(r.average()));
        CHECK_THROWS(std::runtime_error,
            bm.fit_with(lib::math::empirical<dbl>::parameter{}, x.size(), 50, mean_stat, 777));
    }
    {
        lib::math::empirical<dbl> emp{ std::vector<dbl>(x) };
        lib::math::bootstrap_model<dbl> bm(emp);
        auto r = bm.fit_with(lib::math::empirical<dbl>::parameter{}, x.size(), 100, mean_stat, 555);
        CHECK(r.size() == 100);
    }
    {
        // const 可调用 + 可拷贝（stat_callback 的契约）
        const auto cb = [](std::span<const dbl> s) -> dbl
            {
                return std::accumulate(s.begin(), s.end(), 0.0) / static_cast<dbl>(s.size());
            };
        lib::threadpool::stat_callback<dbl> f(cb);
        CHECK(static_cast<bool>(f));
        CHECK(tst::near(f(x.data(), x.size()), 4.5));
        lib::threadpool::stat_callback<dbl> f2 = f;
        CHECK(tst::near(f2(x.data(), x.size()), 4.5));
        CHECK_THROWS(std::logic_error, lib::threadpool::stat_callback<dbl>()(x.data(), x.size()));
    }

    END_GROUP();
}

// =============================================================================
//  6. linear_regression / ridge / regression_bootstrap
// =============================================================================
struct reg_data
{
    lib::math::matrix<dbl> X{ 20, 3 };
    std::vector<dbl> y;
    std::vector<dbl> w;
    reg_data()
    {
        for (std::size_t i = 0; i < 20; ++i)
        {
            const dbl a = static_cast<dbl>(i) * 0.37;
            const dbl c = std::sin(static_cast<dbl>(i) * 1.1);
            X(i, 0) = 1.0; X(i, 1) = a; X(i, 2) = c;
            y.push_back(2.0 + 0.5 * a - 1.2 * c + 0.01 * std::cos(static_cast<dbl>(i)));
            w.push_back(0.5 + 0.05 * static_cast<dbl>(i % 5));
        }
    }
};

static void test_regression()
{
    GROUP("linear_regression: OLS/WLS");

    using model = lib::math::ols_regression<dbl>;
    const reg_data d10;
    const auto p = model::fit(d10.X, d10.y);
    CHECK(p.beta.size() == 3);
    CHECK(tst::near(p.beta[0], 2.0, 1e-2, 1e-2));
    CHECK(tst::near(p.beta[1], 0.5, 1e-2, 1e-2));
    CHECK(tst::near(p.beta[2], -1.2, 1e-2, 1e-2));
    CHECK(p.sigma2 > 0.0 && p.sw > 0.0);
    CHECK(p.penalty_scale.empty());                      // OLS 不带惩罚尺度

    model fitted(p);
    CHECK(fitted.fitted() && fitted.fitted_p() == 3);
    const auto pred = fitted.predict(d10.X);
    bool close = true;
    for (std::size_t i = 0; i < d10.y.size(); ++i) if (!tst::near(pred[i], d10.y[i], 1e-9, 0.02)) { close = false; break; }
    CHECK(close);
    CHECK(std::isfinite(fitted.log_likelihood(d10.y)));
    CHECK(std::isfinite(fitted.aic(d10.y)) && std::isfinite(fitted.bic(d10.y)));
    const auto g = fitted.score(d10.X, d10.y);
    CHECK(g.size() == 3);
    bool small = true;
    for (dbl v : g) if (std::fabs(v) > 1e-6) { small = false; break; }
    CHECK(small);                                        // OLS 最优解梯度 ~ 0

    lib::gen_xoshiro256pp<uint64_t> rr(9);
    CHECK(fitted.sample(d10.X, rr).size() == d10.y.size());
    CHECK_THROWS(std::logic_error, model().predict(d10.X));
    CHECK_THROWS(std::invalid_argument, model::fit(d10.X, std::vector<dbl>{1.0}));
    CHECK_THROWS(std::invalid_argument, model::fit(d10.X, d10.y, {}, -1.0));

    const auto pw = model::fit(d10.X, d10.y, d10.w);
    CHECK(pw.beta.size() == 3 && std::isfinite(pw.sigma2));
    const auto q = model::qr_ls(d10.X, d10.y);
    CHECK(q.beta.size() == 3 && q.rdiag.size() == 3);

    END_GROUP();

    GROUP("linear_regression: ridge score");

    const reg_data d11;
    using model = lib::math::ols_regression<dbl>;
    const dbl lambda = 2.0;
    const auto pr = model::fit(d11.X, d11.y, d11.w, lambda, true);
    CHECK(pr.penalty_scale.size() == 3);                 // 修复点：scale 入 parameter
    CHECK(pr.penalty_scale[0] == 1.0);
    CHECK(pr.penalty_scale[1] > 0.0 && pr.penalty_scale[2] > 0.0);

    model rf(pr);
    const auto gs = rf.score(d11.X, d11.y, d11.w, lambda);
    CHECK(gs.size() == 3);

    // 数值梯度：f(beta) = -RSS_w/(2 sigma2) - lambda * sum_{j>=1} (scale[j] beta[j])^2
    const auto objective = [&](const std::vector<dbl>& beta) -> dbl
        {
            dbl rss = 0.0, pen = 0.0;
            for (std::size_t i = 0; i < d11.y.size(); ++i)
            {
                dbl mu = 0.0;
                for (std::size_t j = 0; j < 3; ++j) mu += d11.X(i, j) * beta[j];
                const dbl e = d11.y[i] - mu;
                rss += d11.w[i] * e * e;
            }
            for (std::size_t j = 1; j < 3; ++j)
            {
                const dbl v = pr.penalty_scale[j] * beta[j];
                pen += v * v;
            }
            return -rss / (2.0 * pr.sigma2) - lambda * pen;
        };
    bool aligned = true;
    const dbl h = 1e-6;
    for (std::size_t j = 0; j < 3; ++j)
    {
        std::vector<dbl> up = pr.beta, dn = pr.beta;
        up[j] += h; dn[j] -= h;
        const dbl num = (objective(up) - objective(dn)) / (2.0 * h);
        if (!tst::near(gs[j], num, 1e-5, 1e-5)) { aligned = false; }
    }
    CHECK(aligned);                                      // score == 带 scale 的目标梯度

    // 反向对照：未缩放惩罚的梯度不应等于 score（除非 scale 恰好全 1）
    const auto g_unscaled = rf.score(d11.X, d11.y, {}, 0.0);
    CHECK(gs.size() == g_unscaled.size());
    CHECK(!tst::bit_equal(gs[1], g_unscaled[1]) || !tst::bit_equal(gs[2], g_unscaled[2]));

    END_GROUP();

    GROUP("regression_bootstrap (serial)");

    const reg_data d12;
    const auto cr = lib::math::regression_bootstrap<dbl>::run(d12.X, d12.y, 64, 8888, 0.05);
    CHECK(cr.beta_hat.size() == 3);
    CHECK(cr.sd.size() == 3 && cr.mcse.size() == 3 && cr.bias.size() == 3);
    CHECK(cr.ci.size() == 3 && cr.basic_ci.size() == 3);
    CHECK(cr.replicates.size() == 3);
    CHECK(cr.se().size() == 3 && cr.se_mean().size() == 3);
    CHECK(std::isfinite(cr.sd[1]) || std::isnan(cr.sd[1]));
    CHECK_THROWS(std::invalid_argument, lib::math::regression_bootstrap<dbl>::run(d12.X, std::vector<dbl>{1.0}, 10, 1));

    END_GROUP();
}

// =============================================================================
//  7. montecarlofp (serial / model / payoff)
// =============================================================================
static lib::math::mc_config<dbl> make_cfg()
{
    lib::math::mc_config<dbl> c;
    c.steps = 4; c.maturity = 1.0; c.discount = 0.98; c.z = 1.96;
    return c;
}
static lib::math::gbm_model<dbl> make_gbm() { return lib::math::gbm_model<dbl>(100.0, 0.05, 0.01, 0.2); }

static void test_montecarlo_serial()
{
    GROUP("montecarlofp (serial)");

    const auto mean_path = [](lib::gen_xoshiro256pp<uint64_t>& rng) -> dbl
        {
            return rng.uniform01();
        };
    lib::math::montecarlofp<dbl> mc(20270101);
    const auto r1 = mc.run(4000, mean_path);
    CHECK(r1.paths == 4000);
    CHECK(tst::near(r1.price, 0.5, 0.05, 0.0));
    CHECK(r1.se > 0.0 && r1.m2 > 0.0);
    CHECK(r1.ci_low < r1.price && r1.ci_high > r1.price);
    CHECK(!r1.converged);
    CHECK_THROWS(std::invalid_argument, mc.run(0, mean_path));

    lib::math::montecarlofp<dbl> mc2(20270102), mc3(20270102);
    const auto rm1 = mc2.run_many(10, 200, mean_path);
    const auto rm2 = mc3.run_many(10, 200, mean_path);
    CHECK(rm1.paths == 2000 && tst::bit_equal(rm1.price, rm2.price));

    const auto ru = mc.run_until(0.05, 100, 500, mean_path);
    CHECK(ru.paths >= 100);
    CHECK(std::isfinite(ru.price) && ru.se >= 0.0);
    CHECK_THROWS(std::invalid_argument, mc.run_until(0.0, 10, 10, mean_path));

    const auto cfg = make_cfg();
    const auto gbm = make_gbm();
    const lib::math::terminal_payoff<dbl> call(100.0);
    const lib::math::asian_payoff<dbl> asian(95.0);
    const auto rm = mc.run(2000, gbm, call, cfg);
    CHECK(rm.paths == 2000 && rm.price > 0.0 && rm.se > 0.0);
    const auto ra = mc.run(2000, gbm, asian, cfg);
    CHECK(ra.price > 0.0);
    CHECK(mc.run_many(4, 250, gbm, call, cfg).paths == 1000);
    const auto rmu = mc.run_until(0.2, 200, 500, gbm, call, cfg, 20000);
    CHECK(rmu.paths >= 200);

    // model 层直调
    {
        lib::gen_xoshiro256pp<uint64_t> rng(11), rng2(11);
        std::vector<dbl> scratch;
        const dbl v1 = lib::math::eval_path_one<dbl>(gbm, 0.25, 4, 0, rng, scratch);
        const dbl v2 = lib::math::eval_path_one<dbl>(gbm, 0.25, 4, 0, rng2, scratch);
        CHECK(tst::bit_equal(v1, v2));
        CHECK(std::isfinite(v1));
        auto cfg2 = cfg; cfg2.antithetic = true;
        const dbl a1 = lib::math::eval_path(gbm, call, cfg2, rng, scratch);
        CHECK(std::isfinite(a1) && a1 >= 0.0);
    }
    {
        lib::math::mc_estimate<dbl> e{ 10.0, 0.2, 100 };
        CHECK(tst::near(e.half_width(), 1.96 * 0.2));
        CHECK(tst::near(e.rel_half_width(), 1.96 * 0.2 / 10.0));
        CHECK(e.converged(0.1, 1e-8));
    }
    CHECK_THROWS(std::invalid_argument, lib::math::gbm_model<dbl>(0.0, 0.0, 0.0, 0.2));
    CHECK_THROWS(std::invalid_argument, lib::math::terminal_payoff<dbl>(0.0));

    END_GROUP();
}

// =============================================================================
//  8. 并行执行器：位级复现 + 各自 API 契约
// =============================================================================
static void test_parallel()
{
    GROUP("par: normal_distribution");

    {
        lib::threadpool::normal_distribution<dbl> p1(1), p4(4);
        const auto a = p1.generate(2.0, 3.0, 256, 20270101);
        const auto b = p4.generate(2.0, 3.0, 256, 20270101);
        CHECK(tst::bit_equal_vec(a, b));                 // (seed, count) 跨 W 位级一致
        const auto c = p1.generate(2.0, 3.0, 256, 20270101, 17);   // 不同 chunk
        CHECK(tst::bit_equal_vec(a, c));
        const auto res = p1.get_result();
        CHECK(res.size() == 256);
        CHECK(tst::near(res.get_mean(), 2.0) && tst::near(res.get_stddev(), 3.0));
        CHECK(tst::near(res.cdf(2.0), 0.5, 1e-12, 1e-12));
        CHECK(res.pdf(2.0) > 0.0 && std::isfinite(res.log_pdf(2.0)));
        CHECK(std::isfinite(res.quantile(0.9)));
        CHECK(std::isfinite(res.log_likelihood()) && std::isfinite(res.aic()) && std::isfinite(res.bic()));
        dbl mu = 0, sg = 0; res.score(mu, sg);
        CHECK(std::isfinite(mu) && std::isfinite(sg));
        CHECK(res.wald_lo() < res.get_mean() && res.wald_hi() > res.get_mean());
        CHECK(res.rms() > 0.0 && res.std_error_mu() > 0.0);
        CHECK(res.distribution().pdf(2.0) > 0.0);
        CHECK(tst::near(res.fit().get_mean(), 2.0, 0.2, 0.0));
        CHECK(p1.get_all_ref().size() == 256);
        std::vector<dbl> ext(64);
        p1.generate_into(2.0, 3.0, std::span<dbl>(ext), 77, 8);
        CHECK(std::isfinite(ext[0]));
        CHECK_THROWS(std::invalid_argument, p1.generate(0.0, -1.0, 10, 1));
    }

    END_GROUP();

    GROUP("par: poisson_distribution");

    {
        lib::threadpool::poisson_distribution<dbl> p1(1), p4(4);
        const auto a = p1.generate(3.5, 256, 20270101);
        const auto b = p4.generate(3.5, 256, 20270101);
        CHECK(tst::bit_equal_vec(a, b));
        const auto res = p1.get_result();
        CHECK(res.size() == 256 && res.lambda() == 3.5);
        CHECK(res.pmf(3) > 0.0 && std::isfinite(res.log_pdf(3)));
        CHECK(res.cdf(2) > 0.0 && std::isfinite(res.log_cdf(2)) && std::isfinite(res.log_sf(2)));
        CHECK(std::isfinite(res.log_likelihood()) && std::isfinite(res.score()));
        CHECK(std::isfinite(res.aic()) && std::isfinite(res.bic()));
        CHECK(res.model().lambda() > 0.0);
        CHECK(res.counts().size() == 256);
        // λ 与 flat_ 不一致时 get_result 必须抛，pair_result 是显式选择
        std::vector<dbl> ext(32);
        p1.submit(9.0, std::span<dbl>(ext), 5, 8);
        CHECK(std::isfinite(ext[0]));
        CHECK_THROWS(std::logic_error, p1.get_result());
        CHECK(tst::near(p1.pair_result(3.5).lambda(), 3.5));
        CHECK_THROWS(std::invalid_argument, p1.generate(0.0, 10, 1));
    }

    END_GROUP();

    GROUP("par: bootstrap");

    {
        const std::vector<dbl> x{ 1, 2, 3, 4, 5, 6, 7, 8 };
        const auto stat = [](const dbl* p, std::size_t n) -> dbl
            {
                dbl s = 0; for (std::size_t i = 0; i < n; ++i) s += p[i];
                return s / static_cast<dbl>(n);
            };
        lib::threadpool::bootstrap<dbl> b1(1, 64), b4(4, 64);
        const auto r1 = b1.fit(x, 200, stat, 20270101);
        const auto r4 = b4.fit(x, 200, stat, 20270101);
        CHECK(tst::bit_equal_vec(r1.get_all(), r4.get_all()));
        // CHUNK 变化不改复现键
        lib::threadpool::bootstrap<dbl> b2(2, 33);
        CHECK(tst::bit_equal_vec(r1.get_all(), b2.fit(x, 200, stat, 20270101).get_all()));
        CHECK(tst::bit_equal(b1.fit_mean(x, 200, 20270101), b4.fit_mean(x, 200, 20270101)));
        CHECK(tst::near(b1.fit_variance(x, 200, 20270101), b4.fit_variance(x, 200, 20270101), 1e-15, 1e-15));
        const auto pr = b1.fit_process(x, 200, stat, 20270101);
        CHECK(pr.size() == 200 && pr.stddev() > 0.0);
        CHECK(b1.get_all().size() == 200);
        CHECK(b1.get_all_process().size() == 200);
        CHECK_THROWS(std::invalid_argument,
            lib::threadpool::bootstrap<dbl>(std::shared_ptr<lib::thread_runner>{}));
        // 分布驱动通道
        lib::math::empirical<dbl> emp{ std::vector<dbl>(x) };
        const auto fw1 = b1.fit_with(emp, x.size(), 100, stat, 999);
        const auto fw4 = b4.fit_with(emp, x.size(), 100, stat, 999);
        CHECK(tst::bit_equal_vec(fw1.get_all(), fw4.get_all()));
    }

    END_GROUP();

    GROUP("par: linear_regression");

    {
        const reg_data d17;
        lib::threadpool::ols_regression<dbl> p1(1), p4(4);
        CHECK_THROWS(std::logic_error, p1.get_result()); // run 之前抛
        const auto f1 = p1.run(d17.X, d17.y, 64, 20270101, d17.w, 2.0);
        const auto f4 = p4.run(d17.X, d17.y, 64, 20270101, d17.w, 2.0);
        CHECK(tst::bit_equal_vec(f1, f4));               // (seed, B) 跨 W
        CHECK(f1.size() == 64 * 3);
        const auto res = p1.get_result();                // 自持有快照
        CHECK(res.B() == 64 && res.p() == 3);
        CHECK(res.beta().size() == 3 && res.beta_hat().size() == 3);
        CHECK(res.sd().size() == 3 && res.se().size() == 3 && res.mcse().size() == 3);
        CHECK(res.ci().size() == 3 && res.basic_ci().size() == 3);
        CHECK(res.replicates().size() == 3);
        CHECK(std::isfinite(res.log_likelihood(d17.y)));
        CHECK(std::isfinite(res.aic(d17.y)) && std::isfinite(res.bic(d17.y)));
        CHECK(res.fit().penalty_scale.size() == 3);
        // ridge 下 par::result::score 与 math::score 位级相同
        const auto sp = res.score(d17.X, d17.y);
        lib::math::ols_regression<dbl> mm(res.fit());
        const auto sm = mm.score(d17.X, d17.y, d17.w, 2.0);
        CHECK(sp.size() == sm.size());
        CHECK(tst::bit_equal_vec(sp, sm));
        CHECK(res.predict(d17.X).size() == d17.y.size());
        CHECK(res.get_all().size() == 64 * 3);
        CHECK_THROWS(std::invalid_argument, p1.run(d17.X, std::vector<dbl>{1.0}, 10, 1));
    }

    END_GROUP();

    GROUP("par: montecarlofp");

    {
        const auto fn = [](lib::gen_xoshiro256pp<uint64_t>& rng) -> dbl { return rng.uniform01(); };
        lib::threadpool::montecarlofp<dbl> m1(1, 20270101), m4(4, 20270101);
        CHECK(m1.pool_size() == 1 && m4.pool_size() == 4);
        const auto a = m1.run(2048, fn), b = m4.run(2048, fn);
        CHECK(tst::bit_equal(a.price, b.price));
        CHECK(tst::bit_equal(a.se, b.se));
        CHECK(tst::bit_equal(a.m2, b.m2));
        CHECK(a.paths == b.paths && a.converged == b.converged);
        const auto c = m1.run(2048, fn, 1.96, 0, 137);  // chunk 纯调度
        CHECK(tst::bit_equal(a.price, c.price));
        CHECK(tst::bit_equal(a.m2, c.m2));

        // run_until：W 无关，chunk 进入复现键（此处只验 W 无关）
        const auto u1 = m1.run_until(0.05, 500, 256, fn, 1.96, 20000);
        const auto u4 = m4.run_until(0.05, 500, 256, fn, 1.96, 20000);
        CHECK(tst::bit_equal(u1.price, u4.price));
        CHECK(u1.paths == u4.paths);
        const auto mm = m1.run_many(4, 256, fn);
        CHECK(mm.paths == 1024);

        // model 版
        const auto cfg = make_cfg();
        const auto gbm = make_gbm();
        const lib::math::terminal_payoff<dbl> call(100.0);
        const auto ma = m1.run(1024, gbm, call, cfg);
        const auto mb = m4.run(1024, gbm, call, cfg);
        CHECK(tst::bit_equal(ma.price, mb.price) && tst::bit_equal(ma.m2, mb.m2));
        CHECK(m1.run_many(4, 128, gbm, call, cfg).paths == 512);
        const auto mu = m1.run_until(0.3, 200, 256, gbm, call, cfg, 10000);
        CHECK(mu.paths >= 200 && std::isfinite(mu.price));
        CHECK_THROWS(std::invalid_argument, m1.run(0, fn));
    }

    END_GROUP();

    GROUP("par: mcmc / bayesian");

    {
        lib::math::mcmcconfig<dbl> cfg;
        cfg.n_iter = 2000; cfg.burn_in = 100; cfg.thin = 5; cfg.sigma = 0.6;
        const auto log_pi = [](const std::vector<dbl>& v) -> dbl
            {
                const dbl t = v[0];
                return -0.5 * t * t;                         // 标准正态（未归一化）
            };
        CHECK_THROWS(std::invalid_argument, lib::threadpool::mcmc<dbl>(cfg, 1, 1, 4242));
        lib::threadpool::mcmc<dbl> c1(cfg, 3, 1, 4242), c4(cfg, 3, 4, 4242);
        CHECK_THROWS(std::logic_error, c1.rhat());       // 未 run
        c1.run_chains(log_pi, { 0.0 });
        c4.run_chains(log_pi, { 0.0 });
        CHECK(c1.n_chains() == 3 && c4.n_chains() == 3);
        CHECK(tst::bit_equal(c1.rhat(), c4.rhat()));
        CHECK(tst::bit_equal(c1.mean_mc(), c4.mean_mc()));
        CHECK(tst::bit_equal(c1.mcse(), c4.mcse()));
        for (std::size_t j = 0; j < 3; ++j)
        {
            CHECK(tst::bit_equal(c1.ess(j), c4.ess(j)));
            CHECK(tst::bit_equal(c1.accept_rate(j), c4.accept_rate(j)));
        }
        CHECK(tst::bit_equal_vec(c1.axis(0), c4.axis(0)));
        CHECK_THROWS(std::invalid_argument, c1.axis(1));
        CHECK_THROWS(std::invalid_argument, c1.run_chains(log_pi, {}));
        c4.run_chains_from(log_pi, std::vector<std::vector<dbl>>(3, std::vector<dbl>{ 0.1 }));
        CHECK(std::isfinite(c4.rhat()));

        // bayesian_par：Companion 而非字段镜像，跨 W 位级不变
        lib::math::bayesian<dbl> model(3.0, 2.0);
        lib::threadpool::bayesian<dbl> bp1(model, cfg, 3, 1, 4242);
        lib::threadpool::bayesian<dbl> bp4(model, cfg, 3, 4, 4242);
        bp1.run_chains({ 0.0 });
        bp4.run_chains({ 0.0 });
        const auto s1 = bp1.summarize(), s4 = bp4.summarize();
        CHECK(tst::bit_equal_vec(s1.theta, s4.theta));
        CHECK(tst::bit_equal(s1.rhat, s4.rhat));
        CHECK(tst::bit_equal(s1.mean_mc, s4.mean_mc));
        CHECK(tst::bit_equal(s1.ess_total, s4.ess_total));
        CHECK(tst::bit_equal(s1.mcse_lambda, s4.mcse_lambda));
        CHECK(s1.n_rows > 0 && s1.accept_rate >= 0.0);
        CHECK(tst::near(bp1.log_pdf(1.0), model.log_pdf(1.0), 1e-15, 1e-15));
        CHECK(tst::near(bp1.cdf(1.0), model.cdf(1.0), 1e-15, 1e-15));
        CHECK(tst::near(bp1.quantile(0.5), model.quantile(0.5), 1e-14, 1e-14));
        CHECK(std::isfinite(bp1.mcse()) && std::isfinite(bp1.mean_mc()));
        CHECK_THROWS(std::invalid_argument, bp1.run_chains({}));
    }

    END_GROUP();
}

int main()
{
    std::printf("decisioncpp overall test -- C++20, all.h umbrella\n");
    test_core();
    test_matrix();
    test_distributions();
    test_bayesian_and_mcmc();
    test_bootstrap();
    test_regression();
    test_montecarlo_serial();
    test_parallel();

    std::printf("\n============================================\n");
    std::printf("=== overall: PASS=%zu FAIL=%zu checks=%zu ===\n",
        tst::g.checks - tst::g.fails, tst::g.fails, tst::g.checks);
    std::printf("============================================\n");
    return tst::g.fails == 0 ? 0 : 1;
}
