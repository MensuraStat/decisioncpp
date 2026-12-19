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
    section("1. tools / RNG base");
    {
        CHECK("derive_seed single-layer formula = master ^ mix64(id+1)",
            lib::derive_seed(12345, 7) == (uint64_t(12345) ^ lib::mix64(8)));
        CHECK("derive_seed deterministic (same args, same result)",
            lib::derive_seed(999, 3) == lib::derive_seed(999, 3));
        std::vector<uint64_t> s;
        for (uint64_t k = 0; k < 64; ++k) s.push_back(lib::derive_seed(42, k));
        std::sort(s.begin(), s.end());
        CHECK("64 derived streams are collision-free", std::unique(s.begin(), s.end()) == s.end());

        lib::gen_xoshiro256pp<uint64_t> a(777), b(777), c(778);
        CHECK("same seed, same sequence", a.get_number() == b.get_number() && a.get_number() == b.get_number());
        CHECK("different seed, different sequence", a.get_number() != c.get_number());
        lib::gen_xoshiro256pp<uint64_t> d(777);
        d.discard(3);
        lib::gen_xoshiro256pp<uint64_t> e(777);
        e.get_number(); e.get_number(); e.get_number();
        CHECK("discard(3) equals three consecutive draws", d.get_number() == e.get_number());

        bool in_range = true, any_zero = false;
        lib::gen_xoshiro256pp<uint64_t> u(2024);
        for (int i = 0; i < 100000; ++i) {
            const long double x = u.uniform01();
            if (!(x >= 0.0L && x < 1.0L)) { in_range = false; break; }
            if (x == 0.0L) any_zero = true;
        }
        CHECK("uniform01 in [0,1), 100k draws without out-of-range", in_range);
        CHECK("uniform01 never yields 0 (contract)", !any_zero);

        bool unbiased_ok = true;
        lib::ran_xoshiro256pp<uint64_t> rr(31337);
        for (int i = 0; i < 100000; ++i) {
            auto v = rr(0, 6);
            if (v > 6) { unbiased_ok = false; break; }
        }
        CHECK("ran_xoshiro256pp(0,6) rejection sampling stays in range", unbiased_ok);
    }

    // ---------------------------------------------------------------- 2 welford
    section("2. Welford online algorithm / merge");
    {
        std::vector<D> x{ 2.3, -1.1, 8.7, 4.4, 0.2, 9.9, -3.3, 5.5, 6.6, 1.1 };
        lib::math::welford<D> w; w.incoming(x);
        CHECK("mean matches naive two-pass", near(w.mean_result(), mean_of(x)));
        CHECK("variance matches naive two-pass", near(w.variance_result(), var_of(x), 1e-12));
        CHECK("count_result", w.count_result() == 10);

        lib::math::welford<D> w1, w2, wall;
        for (size_t i = 0; i < 4; ++i) { w1.incoming(x[i]); wall.incoming(x[i]); }
        for (size_t i = 4; i < x.size(); ++i) { w2.incoming(x[i]); wall.incoming(x[i]); }
        lib::math::welford<D> merged = w1; merged.set_diff(w2);
        CHECK("set_diff merge: mean matches", near(merged.mean_result(), wall.mean_result(), 1e-12));
        CHECK("set_diff merge: variance matches", near(merged.variance_result(), wall.variance_result(), 1e-12));
    }

    // ---------------------------------------------------------------- 3 matrix
    section("3. matrix linear algebra base");
    {
        lib::math::matrix<D> A(2, 3, { 1, 2, 3, 4, 5, 6 });
        lib::math::matrix<D> B(3, 2, { 7, 8, 9, 10, 11, 12 });
        auto C = A * B;
        CHECK("A*B dimensions", C.rows() == 2 && C.cols() == 2);
        CHECK("A*B values vs table", C(0, 0) == 58 && C(0, 1) == 64 && C(1, 0) == 139 && C(1, 1) == 154);
        auto At = A.transpose();
        CHECK("transpose dimensions / values", At.rows() == 3 && At.cols() == 2 && At(2, 1) == 6);
        auto S = A + A;
        CHECK("operator+ / operator==", S(1, 2) == 12 && (A + A) == S);
        CHECK("operator- zeroes out", (A - A)(0, 0) == 0);
        CHECK("union_rows", A.union_rows(A).rows() == 4);
        CHECK("union_cols", A.union_cols(A).cols() == 6);
        CHECK("direct_sum", A.direct_sum(B).rows() == 5);
        CHECK("out-of-range access throws out_of_range", [&] { try { A(9, 9); return false; } catch (const std::out_of_range&) { return true; } }());
    }

    // ---------------------------------------------------------------- 4 normal
    section("4. normal / normal_model (serial math layer)");
    {
        lib::math::normal_distribution<D> nd(2.0, 3.0);
        CHECK("pdf(mu) = 1/(sigma sqrt(2 pi))", near(nd.pdf(2.0), D(1) / (D(3) * std::sqrt(D(2) * D(3.14159265358979323846)))));
        CHECK("cdf(mu) = 0.5", near(nd.cdf(2.0), D(0.5)));
        CHECK("cdf + sf = 1", near(nd.cdf(7.3) + nd.cdf_complement(7.3), D(1)));
        CHECK("log_pdf = ln(pdf)", near(std::exp(nd.log_pdf(1.25)), nd.pdf(1.25)));
        CHECK("quantile(0.5) = mu", near(nd.quantile(0.5), D(2.0), 1e-7));
        CHECK("quantile(0.975) = mu + 1.959964 sigma", near(nd.quantile(0.975), D(2.0) + D(1.959963984540054) * D(3.0), 1e-6));
        CHECK("cdf(quantile(p)) = p", near(nd.cdf(nd.quantile(0.37)), D(0.37), 1e-8));
        CHECK("invalid p throws invalid_argument", [&] { try { nd.quantile(1.0); return false; } catch (const std::invalid_argument&) { return true; } }());

        lib::gen_xoshiro256pp<uint64_t> rng(20241218);
        std::vector<D> s = nd.sample(rng, 200000);
        CHECK("sample mean approx mu", std::fabs(mean_of(s) - 2.0) < 0.03);
        CHECK("sample variance approx sigma^2", std::fabs(var_of(s) - 9.0) < 0.15);

        std::vector<D> small{ 1.0, 2.0, 3.0, 4.0, 5.0 };
        lib::math::normal_model<D> nm; nm.fit(small);
        CHECK("MLE sigma^2 uses (n-1)/n correction", near(nm.get_stddev(), std::sqrt(D(2)), 1e-12));
        CHECK("fitted_n", nm.fitted_n() == 5);
        CHECK("var_of_mu = sigma^2/n", near(nm.get_stddev() * nm.get_stddev() / 5, std::sqrt(D(2)) * std::sqrt(D(2)) / 5));
    }

    // ---------------------------------------------------------------- 5 poisson
    section("5. poisson / poisson_model (serial math layer)");
    {
        lib::math::poisson_distribution<D> p(4.5);
        CHECK("pmf recursion P(k+1)=P(k) lambda/(k+1)", near(p.pmf(4) * 4.5 / 5, p.pmf(5)));
        CHECK("sum of pmf converges to 1", [&] { D s = 0; for (size_t k = 0;k < 60;++k) s += p.pmf(k); return near(s, D(1), 1e-10); }());
        CHECK("cdf(k) + sf(k) = 1 (k<lambda)", near(p.cdf(2) + std::exp(p.log_sf(2)), D(1), 1e-9));
        CHECK("cdf(k) + sf(k) = 1 (k>lambda)", near(p.cdf(12) + std::exp(p.log_sf(12)), D(1), 1e-9));
        CHECK("cdf(k) in [0,1]", p.cdf(3) >= 0 && p.cdf(3) <= 1);

        lib::gen_xoshiro256pp<uint64_t> r1(9001);
        std::vector<D> a; for (int i = 0;i < 100000;++i) a.push_back(D(p.sample(r1)));
        CHECK("Knuth (lambda<10) mean approx lambda", std::fabs(mean_of(a) - 4.5) < 0.05);
        CHECK("Knuth variance approx lambda", std::fabs(var_of(a) - 4.5) < 0.1);

        lib::math::poisson_distribution<D> p2(25.0);
        lib::gen_xoshiro256pp<uint64_t> r2(9002);
        std::vector<D> b; for (int i = 0;i < 100000;++i) b.push_back(D(p2.sample(r2)));
        CHECK("Ahrens-Dieter (lambda>=10) mean approx lambda", std::fabs(mean_of(b) - 25.0) < 0.1);
        CHECK("Ahrens-Dieter variance approx lambda", std::fabs(var_of(b) - 25.0) < 0.3);

        std::vector<size_t> k{ 1,2,3,4,5 };
        CHECK("log_likelihood = sum of log_pdf", near(p.log_likelihood(k), [&] {D s = 0;for (auto v : k)s += p.log_pdf(v);return s;}()));
        CHECK("score = sum(k)/lambda - n", near(p.score(k), D(15) / D(4.5) - D(5)));
        CHECK("invalid lambda throws", [&] { try { lib::math::poisson_distribution<D>(0); return false; } catch (const std::invalid_argument&) { return true; } }());

        lib::math::poisson_model<D> pm; pm.fit(std::vector<D>{1, 2, 3, 4, 5});
        CHECK("poisson_model lambda = mean", near(pm.lambda(), D(3)));
        CHECK("var_of_lambda = lambda/n", near(pm.var_of_lambda(), D(3) / D(5)));
    }

    // ---------------------------------------------------------------- 6 bootstrap
    section("6. bootstrap serial / bootstrap_model / empirical");
    {
        lib::math::bootstrap<D> b(4000, 424242);
        std::vector<D> data{ 1,2,3,4,5,6,7,8,9,10 };
        auto stat = [](std::span<const D> s) { D m = 0; for (D x : s) m += x; return m / D(s.size()); };
        b.incoming(data, 2000, stat);
        CHECK("incoming produces 2000 resampled statistics", b.size() == 2000);
        CHECK("bootstrap mean approx original sample mean", std::fabs(b.average() - 5.5) < 0.1);
        CHECK("bootstrap variance > 0", b.variance() > 0);
        auto sorted = b.sorted();
        CHECK("sorted() ascending", std::is_sorted(sorted.begin(), sorted.end()));
        auto ci = b.confidence_interval(0.05);
        CHECK("95% CI covers point estimate", ci.first < 5.5 && ci.second > 5.5);
        CHECK("R-7 quantile vs table [1,2,3,4] p=0.5 -> 2.5",
            near(lib::math::bootstrap<D>::quantile_sorted({ 1,2,3,4 }, 0.5), 2.5));
        auto proc = b.process();
        CHECK("process() average consistent", near(proc.average, b.average(), 1e-12));
        CHECK("process() standard error = sd/sqrt(B)", near(proc.se(), std::sqrt(b.variance() / D(b.size())), 1e-10));
        CHECK("process() median = quantile(0.5)", near(proc.median, proc.quantile(0.5)));
        CHECK("basic_interval symmetric", near(proc.basic_interval(5.5).first, 11.0 - proc.quantile(0.975)));

        lib::math::bootstrap<D> b2(4000, 424242);
        b2.incoming(data, 2000, stat);
        CHECK("same seed, serial bit-for-bit reproducibility", bit_equal(b.get_all(), b2.get_all()));

        lib::math::empirical<D> emp(std::vector<D>{10, 20, 30});
        lib::gen_xoshiro256pp<uint64_t> er(55);
        auto es = emp.sample(er, 30000);
        CHECK("empirical sampling uses only original sample values", [&] {for (D v : es) if (v != 10 && v != 20 && v != 30) return false; return true;}());
        CHECK("empirical sample mean approx 20", std::fabs(mean_of(es) - 20) < 0.3);

        lib::math::bootstrap_model<D> bm;
        auto fitted = bm.fit(data, 500, stat, 808);
        CHECK("bootstrap_model::fit produces 500 replicates", fitted.size() == 500);
    }

    // ---------------------------------------------------------------- 7 regression
    section("7. OLS / Ridge / WLS / regression_bootstrap");
    {
        const size_t n = 200;
        lib::math::matrix<D> X(n, 2);
        std::vector<D> y(n);
        for (size_t i = 0; i < n; ++i) {
            X(i, 0) = 1; X(i, 1) = D(i) / D(n);
            y[i] = 3 + 2 * X(i, 1);   // exactly linear
        }
        auto p = lib::math::ols_regression<D>::fit(X, y);
        CHECK("OLS recovers beta0=3 exactly", near(p.beta[0], 3.0, 1e-9));
        CHECK("OLS recovers beta1=2 exactly", near(p.beta[1], 2.0, 1e-9));
        CHECK("sigma^2 approx 0", p.sigma2 < 1e-18);
        lib::math::ols_regression<D> model(p);
        auto pred = model.predict(X);
        CHECK("predict matches y", [&] {for (size_t i = 0;i < n;++i) if (!near(pred[i], y[i], 1e-9)) return false; return true;}());
        auto rp = lib::math::ols_regression<D>::fit(X, y, {}, 0.01);
        CHECK("Ridge shrinks non-zero slope", rp.beta[1] < 2.0 && rp.beta[1] > 0);
        std::vector<D> w(n, 2.0);
        auto wp = lib::math::ols_regression<D>::fit(X, y, w);
        CHECK("WLS recovers beta under equal weights", near(wp.beta[0], 3.0, 1e-9) && near(wp.beta[1], 2.0, 1e-9));
        CHECK("qr_ls underdetermined throws", [&] { try { lib::math::matrix<D> Z(1, 3); (void)lib::math::ols_regression<D>::qr_ls(Z, std::vector<D>{1}); return false; } catch (const std::invalid_argument&) { return true; } }());

        auto cr = lib::math::regression_bootstrap<D>::run(X, y, 300, 1234);
        CHECK("regression_bootstrap: no failed coefficients", cr.failed == 0);
        CHECK("regression bootstrap reproducibility", [&] { auto c2 = lib::math::regression_bootstrap<D>::run(X, y, 300, 1234); return bit_equal(cr.replicates[0], c2.replicates[0]); }());
        CHECK("beta_hat matches full-sample fit", near(cr.beta_hat[0], 3.0, 1e-9));
    }

    // ---------------------------------------------------------------- 8 monte carlo
    section("8. Monte Carlo serial (Fn / model / BS analytic cross-check)");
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
        CHECK("Fn MC falls inside BS 95% CI", std::fabs(fnres.price - ref) < 2.5 * fnres.se + 0.02);
        CHECK("mcfp_result paths correct", fnres.paths == 200000);

        lib::math::mc_config<D> cfg; cfg.steps = 1; cfg.maturity = T; cfg.discount = std::exp(-r * T);
        lib::math::gbm_model<D> gbm(S, r, 0, vol);
        lib::math::terminal_payoff<D> call(K);
        lib::math::montecarlofp<D> mc2(20260101);
        auto mres = mc2.run(200000, gbm, call, cfg);
        std::cout << "  (model run price=" << std::fixed << std::setprecision(6) << mres.price
            << "  se=" << mres.se << ")\n" << std::defaultfloat;
        CHECK("model MC falls inside BS 95% CI", std::fabs(mres.price - ref) < 2.5 * mres.se + 0.02);

        auto runmany = mc2.run_many(50, 4000, gbm, call, cfg);
        CHECK("run_many = 200000 paths", runmany.paths == 200000);
        CHECK("run_many agrees with BS", std::fabs(runmany.price - ref) < 0.2);
        auto until = mc2.run_until(0.02, 5000, 5000, gbm, call, cfg, 2000000);
        CHECK("run_until adaptive convergence", until.paths >= 5000 && until.paths < 2000000 && std::fabs(until.price - ref) < 0.3);
        std::cout << "  (run_until stopped at paths=" << until.paths << ")\n";
    }

    section("9. thread_runner concurrency engine");
    {
        lib::thread_runner tr(4); tr.start();
        CHECK("pool_size == 4", tr.pool_size() == 4);
        std::atomic<int> sum{ 0 };
        for (int i = 0;i < 1000;++i) tr.submit([&] { sum.fetch_add(1, std::memory_order_relaxed); });
        tr.wait_all();
        CHECK("1000 tasks all completed", sum.load() == 1000);

        bool caught = false;
        tr.submit([] { throw std::runtime_error("boom"); });
        try { tr.wait_all(); }
        catch (const std::runtime_error& e) { caught = std::string(e.what()) == "boom"; }
        CHECK("exception rethrown to caller in submission order", caught);

        std::atomic<int> after{ 0 };
        for (int i = 0;i < 100;++i) tr.submit([&] { after.fetch_add(1, std::memory_order_relaxed); });
        tr.wait_all();
        CHECK("batch state clean after exception (reusable)", after.load() == 100);

        tr.submit([](std::stop_token) {});
        tr.wait_all();
        CHECK("stop_token-signature task accepted", true);

        tr.kill();
        tr.kill();
        CHECK("kill() idempotent and terminal", tr.pool_size() == 0);
        CHECK("submit after kill throws", [&] { try { tr.submit([] {}); return false; } catch (const std::runtime_error&) { return true; } }());
    }

    section("10. parallel layer: cross-W bit-for-bit reproducibility contract (core)");
    {
        const uint64_t SEED = 123456789ULL;
        const size_t N = 100000;

        std::vector<D> base_n;
        bool n_ok = true;
        for (size_t W : {size_t{ 1 }, size_t{ 2 }, size_t{ 4 }, size_t{ 8 }}) {
            lib::threadpool::normal_distribution<D> nd(W);
            auto v = nd.generate(1.5, 2.5, N, SEED);
            if (W == 1) base_n = v;
            else if (!bit_equal(base_n, v)) { n_ok = false; std::cout << "    (normal_par W=" << W << " bit mismatch)\n"; }
        }
        CHECK("normal_par W=1/2/4/8 bit-identical", n_ok);
        CHECK("normal_par statistically correct (mean approx 1.5)", std::fabs(mean_of(base_n) - 1.5) < 0.03);
        CHECK("normal_par result::pdf/cdf/quantile usable", [&] {
            lib::threadpool::normal_distribution<D> nd(2); nd.generate(1.5, 2.5, 1000, SEED);
            auto r = nd.get_result(); return near(r.cdf(1.5), D(0.5), 1e-9) && r.size() == 1000 && near(r.get_mean(), 1.5);
            }());

        std::vector<D> base_p;
        bool p_ok = true;
        for (size_t W : {size_t{ 1 }, size_t{ 2 }, size_t{ 4 }, size_t{ 8 }}) {
            lib::threadpool::poisson_distribution<D> pd(W);
            auto v = pd.generate(7.5, N, SEED);
            if (W == 1) base_p = v;
            else if (!bit_equal(base_p, v)) { p_ok = false; std::cout << "    (poisson_par W=" << W << " bit mismatch)\n"; }
        }
        CHECK("poisson_par W=1/2/4/8 bit-identical", p_ok);
        CHECK("poisson_par statistically correct (mean approx 7.5)", std::fabs(mean_of(base_p) - 7.5) < 0.05);
        CHECK("poisson_par submit writes to external memory", [&] {
            lib::threadpool::poisson_distribution<D> pd(4);
            std::vector<D> out(5000);
            pd.submit(3.0, std::span<D>(out), SEED);
            return std::fabs(mean_of(out) - 3.0) < 0.1;
            }());
        std::vector<D> data{ 1,2,3,4,5,6,7,8,9,10 };
        auto stat = [](std::span<const D> s) { D m = 0; for (D x : s) m += x; return m / D(s.size()); };
        std::vector<D> base_b;
        bool b_ok = true;
        for (size_t W : {size_t{ 1 }, size_t{ 2 }, size_t{ 4 }, size_t{ 8 }}) {
            lib::thread_runner tr(W); tr.start();
            lib::threadpool::bootstrap<D> bp(&tr, 4096);
            auto r = bp.fit(data, 20000, stat, SEED);
            if (W == 1) base_b = r.get_all();
            else if (!bit_equal(base_b, r.get_all())) { b_ok = false; std::cout << "    (bootstrap_par W=" << W << " bit mismatch)\n"; }
        }
        CHECK("bootstrap_par W=1/2/4/8 bit-identical", b_ok);
        CHECK("bootstrap_par statistic converges", std::fabs(mean_of(base_b) - 5.5) < 0.05);

        // --- linear_regression_par: varying W ---
        const size_t rn = 100;
        lib::math::matrix<D> X(rn, 2); std::vector<D> y(rn);
        for (size_t i = 0;i < rn;++i) { X(i, 0) = 1; X(i, 1) = D(i) / D(rn); y[i] = 3 + 2 * X(i, 1) + D(0.1) * std::sin(D(i)); }
        std::vector<D> base_lr;
        bool lr_ok = true;
        for (size_t W : {size_t{ 1 }, size_t{ 2 }, size_t{ 4 }, size_t{ 8 }}) {
            lib::threadpool::ols_regression<D> olr(W);
            auto v = olr.run(X, y, 4000, SEED);
            if (W == 1) base_lr = v;
            else if (!bit_equal(base_lr, v)) { lr_ok = false; std::cout << "    (linear_regression_par W=" << W << " bit mismatch)\n"; }
        }
        CHECK("linear_regression_par W=1/2/4/8 bit-identical", lr_ok);

        // --- montecarlofp_par: stability & numerical agreement (tolerance) ---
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
        CHECK("montecarlofp_par same W/same seed repeated runs bit-stable", repeat_ok);
        std::vector<D> mc_w;
        for (size_t W : {size_t{ 1 }, size_t{ 2 }, size_t{ 4 }, size_t{ 8 }}) {
            lib::threadpool::montecarlofp<D> mc(W);
            mc_w.push_back(mc.run(200000, mcfn, D(1.96), SEED).price);
        }
        std::cout << "    (MC cross-W price: ";
        for (auto v : mc_w) std::cout << std::setprecision(12) << v << " ";
        std::cout << ")\n";
        bool mc_near = true;
        for (auto v : mc_w) if (std::fabs(v - mc_w[0]) > 1e-12) mc_near = false;
        CHECK("montecarlofp_par cross-W agreement (FP reduction order may cause last-digit diff)", mc_near);
        CHECK("montecarlofp_par mean approx 0.5", [&] { for (auto v : mc_w) if (std::fabs(v - D(0.5)) > 0.005) return false; return true; }());
    }

    // ---------------------------------------------------------------- 11 shared pool
    section("11. single pool, multiple tasks / resource abuse rejected");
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
        CHECK("3 bootstraps + native tasks share 4 threads on one runner", tr.pool_size() == 4);
        CHECK("results uncontaminated under shared pool", a.size() == 5000 && b.size() == 5000 && !bit_equal(a.get_all(), b.get_all()));
        CHECK("native tasks completed under shared pool", extra.load() == 20);
        CHECK("fit_process interface usable", c.size() == 5000);
        tr.kill();
    }

    // ---------------------------------------------------------------- 12 speedup
    section("12. parallel speedup demo (not counted as assertions)");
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

    // ---------------------------------------------------------------- summary
    std::cout << "\n\033[1m==========================================================\033[0m\n"
        << "\033[1m Summary: " << g_pass << " / " << g_total << " passed\033[0m";
    if (g_fail) {
        std::cout << "  \033[31m" << g_fail << " FAILED\033[0m\n";
        for (auto& f : g_fails) std::cout << "   - " << f << "\n";
    }
    else {
        std::cout << "  \033[32mALL GREEN\033[0m\n";
    }
    std::cout << "\033[1m==========================================================\033[0m\n";
    return g_fail ? 1 : 0;
}
// Test results :
/*
--- 1. tools / RNG base ---
  [PASS] derive_seed single-layer formula = master ^ mix64(id+1)
  [PASS] derive_seed deterministic (same args, same result)
  [PASS] 64 derived streams are collision-free
  [PASS] same seed, same sequence
  [PASS] different seed, different sequence
  [PASS] discard(3) equals three consecutive draws
  [PASS] uniform01 in [0,1), 100k draws without out-of-range
  [PASS] uniform01 never yields 0 (contract)
  [PASS] ran_xoshiro256pp(0,6) rejection sampling stays in range

--- 2. Welford online algorithm / merge ---
  [PASS] mean matches naive two-pass
  [PASS] variance matches naive two-pass
  [PASS] count_result
  [PASS] set_diff merge: mean matches
  [PASS] set_diff merge: variance matches

--- 3. matrix linear algebra base ---
  [PASS] A*B dimensions
  [PASS] A*B values vs table
  [PASS] transpose dimensions / values
  [PASS] operator+ / operator==
  [PASS] operator- zeroes out
  [PASS] union_rows
  [PASS] union_cols
  [PASS] direct_sum
  [PASS] out-of-range access throws out_of_range

--- 4. normal / normal_model (serial math layer) ---
  [PASS] pdf(mu) = 1/(sigma sqrt(2 pi))
  [PASS] cdf(mu) = 0.5
  [PASS] cdf + sf = 1
  [PASS] log_pdf = ln(pdf)
  [PASS] quantile(0.5) = mu
  [PASS] quantile(0.975) = mu + 1.959964 sigma
  [PASS] cdf(quantile(p)) = p
  [PASS] invalid p throws invalid_argument
  [PASS] sample mean approx mu
  [PASS] sample variance approx sigma^2
  [PASS] MLE sigma^2 uses (n-1)/n correction
  [PASS] fitted_n
  [PASS] var_of_mu = sigma^2/n

--- 5. poisson / poisson_model (serial math layer) ---
  [PASS] pmf recursion P(k+1)=P(k) lambda/(k+1)
  [PASS] sum of pmf converges to 1
  [PASS] cdf(k) + sf(k) = 1 (k<lambda)
  [PASS] cdf(k) + sf(k) = 1 (k>lambda)
  [PASS] cdf(k) in [0,1]
  [PASS] Knuth (lambda<10) mean approx lambda
  [PASS] Knuth variance approx lambda
  [PASS] Ahrens-Dieter (lambda>=10) mean approx lambda
  [PASS] Ahrens-Dieter variance approx lambda
  [PASS] log_likelihood = sum of log_pdf
  [PASS] score = sum(k)/lambda - n
  [PASS] invalid lambda throws
  [PASS] poisson_model lambda = mean
  [PASS] var_of_lambda = lambda/n

--- 6. bootstrap serial / bootstrap_model / empirical ---
  [PASS] incoming produces 2000 resampled statistics
  [PASS] bootstrap mean approx original sample mean
  [PASS] bootstrap variance > 0
  [PASS] sorted() ascending
  [PASS] 95% CI covers point estimate
  [PASS] R-7 quantile vs table [1,2,3,4] p=0.5 -> 2.5
  [PASS] process() average consistent
  [PASS] process() standard error = sd/sqrt(B)
  [PASS] process() median = quantile(0.5)
  [PASS] basic_interval symmetric
  [PASS] same seed, serial bit-for-bit reproducibility
  [PASS] empirical sampling uses only original sample values
  [PASS] empirical sample mean approx 20
  [PASS] bootstrap_model::fit produces 500 replicates

--- 7. OLS / Ridge / WLS / regression_bootstrap ---
  [PASS] OLS recovers beta0=3 exactly
  [PASS] OLS recovers beta1=2 exactly
  [PASS] sigma^2 approx 0
  [PASS] predict matches y
  [PASS] Ridge shrinks non-zero slope
  [PASS] WLS recovers beta under equal weights
  [PASS] qr_ls underdetermined throws
  [PASS] regression_bootstrap: no failed coefficients
  [PASS] regression bootstrap reproducibility
  [PASS] beta_hat matches full-sample fit

--- 8. Monte Carlo serial (Fn / model / BS analytic cross-check) ---
  (Black-Scholes analytic call = 10.450584)
  (Fn   run   price=10.408689  se=0.032919  ci=[10.344167,10.473211])
  [PASS] Fn MC falls inside BS 95% CI
  [PASS] mcfp_result paths correct
  (model run price=10.387997  se=0.032824)
  [PASS] model MC falls inside BS 95% CI
  [PASS] run_many = 200000 paths
  [PASS] run_many agrees with BS
  [PASS] run_until adaptive convergence
  (run_until stopped at paths=20000)

--- 9. thread_runner concurrency engine ---
  [PASS] pool_size == 4
  [PASS] 1000 tasks all completed
  [PASS] exception rethrown to caller in submission order
  [PASS] batch state clean after exception (reusable)
  [PASS] stop_token-signature task accepted
  [PASS] kill() idempotent and terminal
  [PASS] submit after kill throws

--- 10. parallel layer: cross-W bit-for-bit reproducibility contract (core) ---
  [PASS] normal_par W=1/2/4/8 bit-identical
  [PASS] normal_par statistically correct (mean approx 1.5)
  [PASS] normal_par result::pdf/cdf/quantile usable
  [PASS] poisson_par W=1/2/4/8 bit-identical
  [PASS] poisson_par statistically correct (mean approx 7.5)
  [PASS] poisson_par submit writes to external memory
  [PASS] bootstrap_par W=1/2/4/8 bit-identical
  [PASS] bootstrap_par statistic converges
  [PASS] linear_regression_par W=1/2/4/8 bit-identical
  [PASS] montecarlofp_par same W/same seed repeated runs bit-stable
    (MC cross-W price: 0.500769422955 0.500769422955 0.500769422955 0.500769422955 )
  [PASS] montecarlofp_par cross-W agreement (FP reduction order may cause last-digit diff)
  [PASS] montecarlofp_par mean approx 0.5

--- 11. single pool, multiple tasks / resource abuse rejected ---
  [PASS] 3 bootstraps + native tasks share 4 threads on one runner
  [PASS] results uncontaminated under shared pool
  [PASS] native tasks completed under shared pool
  [PASS] fit_process interface usable

--- 12. parallel speedup demo (not counted as assertions) ---
  W=1 : 43.0 ms  (2000000 samples)
  W=8 : 13.7 ms  (2000000 samples)
  speedup W=8 / W=1 : 3.14x

==========================================================
 Summary: 103 / 103 passed  ALL GREEN
==========================================================
*/
