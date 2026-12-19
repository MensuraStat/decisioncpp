#include "stat/poisson_model.h"

#include <cmath>
#include <cstdint>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

using D = double;

static int g_total = 0, g_pass = 0, g_fail = 0;
static std::vector<std::string> g_fails;

#define CHECK(name, ...)                                                         \
    do {                                                                         \
        ++g_total;                                                               \
        if (__VA_ARGS__) { ++g_pass; std::cout << "  \033[32m[PASS]\033[0m " << name << "\n"; } \
        else { ++g_fail; g_fails.push_back(name);                                  \
               std::cout << "  \033[31m[FAIL]\033[0m " << name << "\n"; }         \
    } while (0)

static void section(const std::string& s)
{
    std::cout << "\n\033[1;36m--- " << s << " ---\033[0m\n";
}

static bool near(D a, D b, D eps = 1e-9) { return std::fabs(a - b) <= eps * (1 + std::fabs(a) + std::fabs(b)); }
static bool near_l(long double a, long double b, long double eps = 1e-11L)
{
    return std::fabs(a - b) <= eps * (1 + std::fabs(a) + std::fabs(b));
}

// -----------------------------------------------------------------------------
// Independent reference: naive two-pass mean and the Poisson definition.
// Never calls poisson_model, poisson_distribution or welford's fit path.
// -----------------------------------------------------------------------------
namespace ref
{
    template <class T>
    static long double mean(const std::vector<T>& v)
    {
        long double s = 0;
        for (auto x : v) s += static_cast<long double>(x);
        return s / static_cast<long double>(v.size());
    }

    static long double log_pdf(long double lambda, size_t k)
    {
        return static_cast<long double>(k) * std::log(lambda) - lambda
            - std::lgamma(static_cast<long double>(k + 1));
    }
    static long double pmf(long double lambda, size_t k)
    {
        return std::exp(log_pdf(lambda, k));
    }
    static long double log_likelihood(long double lambda, const std::vector<size_t>& k)
    {
        long double s = 0;
        for (auto v : k) s += log_pdf(lambda, v);
        return s;
    }
}

// Deterministic LCG, independent of the library's xoshiro256pp.
static uint64_t g_lcg = 0;
static long double lcg01()
{
    g_lcg = g_lcg * 6364136223846793005ULL + 1442695040888963407ULL;
    return (static_cast<long double>(g_lcg >> 11) + 0.5L) * (1.0L / 9007199254740992.0L);
}

// Hard-coded external anchors for the canonical sample {1,2,3,4,5}:
//   lambda = 3, n = 5, var = 3/5, se = sqrt(3/5)
static const std::vector<D> kData{ 1, 2, 3, 4, 5 };
static const std::vector<size_t> kCounts{ 1, 2, 3, 4, 5 };
static const D kLambda = 3.0;
static const D kVarOfLambda = 0.6;
static const D kStdError = 0.7745966692414834;
static const D kWaldLo = 1.4817905282866926;
static const D kWaldHi = 4.518209471713307;
static const D kLogLikelihood = -8.971267892896345;
static const D kAic = 19.94253578579269;
static const D kBic = 19.55197369822679;
static const D kPmf2 = 0.22404180765538786;
static const D kCdf5 = 0.9160820579686968;

static bool logic_not_fitted(const std::function<void()>& f)
{
    try { f(); return false; }
    catch (const std::logic_error& e) { return std::string(e.what()) == "poisson_fit is not fitted"; }
    catch (...) { return false; }
}

// =============================================================================
int main()
{
    section("1. default state / unfitted guards");
    {
        lib::math::poisson_model<D> m;
        CHECK("fitted_n() == 0 on default", m.fitted_n() == 0);
        CHECK("lambda() throws logic_error when unfitted",
            logic_not_fitted([&] { (void)m.lambda(); }));
        CHECK("distribution() throws logic_error when unfitted",
            logic_not_fitted([&] { (void)m.distribution(); }));
        CHECK("var_of_lambda() throws logic_error when unfitted",
            logic_not_fitted([&] { (void)m.var_of_lambda(); }));
        CHECK("std_error_lambda() throws logic_error when unfitted",
            logic_not_fitted([&] { (void)m.std_error_lambda(); }));
        CHECK("wald_lo() throws logic_error when unfitted",
            logic_not_fitted([&] { (void)m.wald_lo(); }));
        CHECK("wald_hi() throws logic_error when unfitted",
            logic_not_fitted([&] { (void)m.wald_hi(); }));
        CHECK("log_likelihood() throws logic_error when unfitted",
            logic_not_fitted([&] { (void)m.log_likelihood(kCounts); }));
        CHECK("aic() throws logic_error when unfitted",
            logic_not_fitted([&] { (void)m.aic(kCounts); }));
        CHECK("bic() throws logic_error when unfitted",
            logic_not_fitted([&] { (void)m.bic(kCounts); }));
    }

    // ------------------------------------------------------------- 2 fit(vector)
    section("2. fit(vector) / hard-coded anchors");
    {
        lib::math::poisson_model<D> m;
        m.fit(kData);
        CHECK("fitted_n() == 5", m.fitted_n() == 5);
        CHECK("lambda() == 3", near(m.lambda(), kLambda, 1e-14));
        CHECK("lambda() equals independent naive mean", near_l(m.lambda(), ref::mean(kData), 1e-14L));
        CHECK("var_of_lambda() == lambda/n = 0.6", near(m.var_of_lambda(), kVarOfLambda, 1e-14));
        CHECK("var_of_lambda() = lambda / fitted_n", near(m.var_of_lambda(), m.lambda() / D(m.fitted_n()), 1e-14));
        CHECK("std_error_lambda() == sqrt(0.6)", near(m.std_error_lambda(), kStdError, 1e-14));
        CHECK("std_error_lambda() == sqrt(var_of_lambda())",
            near(m.std_error_lambda(), std::sqrt(m.var_of_lambda()), 1e-14));
        CHECK("wald_lo(1.96) matches anchor", near(m.wald_lo(), kWaldLo, 1e-12));
        CHECK("wald_hi(1.96) matches anchor", near(m.wald_hi(), kWaldHi, 1e-12));
        CHECK("Wald interval is centred on lambda",
            near((m.wald_lo() + m.wald_hi()) / D(2), m.lambda(), 1e-12));
        CHECK("Wald width = 2 * z * std_error",
            near(m.wald_hi() - m.wald_lo(), D(2) * D(1.96) * m.std_error_lambda(), 1e-12));
        CHECK("custom z widens the interval",
            m.wald_lo(D(2.576)) < m.wald_lo() && m.wald_hi(D(2.576)) > m.wald_hi());
        CHECK("custom z anchors", near(m.wald_hi(D(2.576)), 4.995361019966062, 1e-12) &&
            near(m.wald_lo(D(2.576)), 1.0046389800339386, 1e-12));
    }

    // ------------------------------------------------------------- 3 distribution()
    section("3. distribution() is poisson_distribution(lambda)");
    {
        lib::math::poisson_model<D> m; m.fit(kData);
        auto d = m.distribution();
        CHECK("distribution().pmf(2) matches anchor", near(d.pmf(2), kPmf2, 1e-13));
        CHECK("distribution().pmf(2) matches independent reference",
            near_l(d.pmf(2), ref::pmf(3.0L, 2), 1e-12L));
        CHECK("distribution().cdf(5) matches naive-sum reference",
            near_l(d.cdf(5), [&] { long double s = 0; for (size_t i = 0; i <= 5; ++i) s += ref::pmf(3.0L, i); return s; }(), 1e-11L));
        CHECK("distribution().cdf(5) matches anchor", near(d.cdf(5), kCdf5, 1e-12));
        CHECK("distribution().log_pdf(0) = -lambda", near(d.log_pdf(0), -kLambda, 1e-14));
        CHECK("distribution() equals direct construction",
            near(d.pmf(4), lib::math::poisson_distribution<D>(kLambda).pmf(4), 1e-14));

        lib::math::poisson_model<D> big;
        big.fit(std::vector<D>{ 20, 22, 25, 28, 30 });
        auto bd = big.distribution();
        CHECK("lambda=25 fit selects the AD branch (pmf still correct)",
            near_l(bd.pmf(2), ref::pmf(25.0L, 2), 1e-11L));
        CHECK("lambda=25 uses fitted_n from dataset", big.fitted_n() == 5);
    }

    // ------------------------------------------------------------- 4 statistics layer
    section("4. log_likelihood / aic / bic forwarded with fitted state");
    {
        lib::math::poisson_model<D> m; m.fit(kData);
        const auto d = m.distribution();
        CHECK("log_likelihood(k) matches hard-coded anchor", near(m.log_likelihood(kCounts), kLogLikelihood, 1e-12));
        CHECK("log_likelihood(k) matches independent reference",
            near_l(m.log_likelihood(kCounts), ref::log_likelihood(3.0L, kCounts), 1e-11L));
        CHECK("log_likelihood(k) == distribution().log_likelihood(k)",
            near(m.log_likelihood(kCounts), d.log_likelihood(kCounts), 1e-14));
        CHECK("aic(k) matches hard-coded anchor", near(m.aic(kCounts), kAic, 1e-12));
        CHECK("aic(k) == distribution().aic(k, 1)",
            near(m.aic(kCounts), d.aic(kCounts, 1), 1e-14));
        CHECK("aic(k) = 2 - 2*log_likelihood(k)",
            near(m.aic(kCounts), D(2) - D(2) * m.log_likelihood(kCounts), 1e-12));
        CHECK("bic(k) matches hard-coded anchor", near(m.bic(kCounts), kBic, 1e-12));
        CHECK("bic(k) == distribution().bic(k, fitted_n, 1)",
            near(m.bic(kCounts), d.bic(kCounts, m.fitted_n(), 1), 1e-14));
        CHECK("bic(k) = ln(fitted_n) - 2*log_likelihood(k)",
            near(m.bic(kCounts), std::log(D(m.fitted_n())) - D(2) * m.log_likelihood(kCounts), 1e-12));
        CHECK("score(k) of the fitted distribution is 0 at MLE",
            near(d.score(kCounts), D(0), 1e-12));
        CHECK("score_log_lambda(k) of the fitted distribution is 0 at MLE",
            near(d.score_log_lambda(kCounts), D(0), 1e-12));
        CHECK("bic() uses fitted_n, not k.size() -> throws on size mismatch", [&] {
            try { (void)m.bic(std::vector<size_t>{ 1, 2, 3 }); return false; }
            catch (const std::invalid_argument& e)
            {
                return std::string(e.what()).find("bic: n must equal k.size()") != std::string::npos;
            } }());
            CHECK("empty k: log_likelihood = 0", m.log_likelihood(std::vector<size_t>{}) == D(0));
            CHECK("empty k: aic = 2", near(m.aic(std::vector<size_t>{}), D(2), 1e-12));
            CHECK("empty k: bic throws (fitted_n != 0)", [&] {
                try { (void)m.bic(std::vector<size_t>{}); return false; }
                catch (const std::invalid_argument&) { return true; } }());
    }

    // ------------------------------------------------------------- 5 fit(welford)
    section("5. fit(welford) / count_of branch");
    {
        lib::math::welford<D> w; w.incoming(kData);
        lib::math::poisson_model<D> m; m.fit(w);
        CHECK("fit(welford) sets n from count_result()", m.fitted_n() == 5 && m.fitted_n() == static_cast<size_t>(w.count_result()));
        CHECK("fit(welford) sets lambda from mean_result()", near(m.lambda(), w.mean_result(), 1e-14));
        CHECK("fit(welford) lambda matches anchor", near(m.lambda(), kLambda, 1e-14));

        lib::math::poisson_model<D> mv; mv.fit(kData);
        CHECK("fit(welford) == fit(vector) in lambda/n",
            near(m.lambda(), mv.lambda(), 1e-14) && m.fitted_n() == mv.fitted_n());
        CHECK("fit(welford) == fit(vector) in var/std_error/Wald",
            near(m.var_of_lambda(), mv.var_of_lambda(), 1e-14) &&
            near(m.std_error_lambda(), mv.std_error_lambda(), 1e-14) &&
            near(m.wald_lo(), mv.wald_lo(), 1e-13) && near(m.wald_hi(), mv.wald_hi(), 1e-13));
        CHECK("fit(welford) == fit(vector) in log_likelihood/aic/bic",
            near(m.log_likelihood(kCounts), mv.log_likelihood(kCounts), 1e-14) &&
            near(m.aic(kCounts), mv.aic(kCounts), 1e-14) &&
            near(m.bic(kCounts), mv.bic(kCounts), 1e-14));

        // Merge path: two halves merged by set_diff must fit identically.
        lib::math::welford<D> a, b;
        a.incoming(std::vector<D>(kData.begin(), kData.begin() + 2));
        b.incoming(std::vector<D>(kData.begin() + 2, kData.end()));
        a.set_diff(b);
        lib::math::poisson_model<D> mm; mm.fit(a);
        CHECK("fit(merged welford) agrees with full-sample fit",
            near(mm.lambda(), kLambda, 1e-13) && mm.fitted_n() == 5);

        lib::math::poisson_model<D> empty_model;
        CHECK("empty welford throws 'welford state unusable for fitting'", [&] {
            try { empty_model.fit(lib::math::welford<D>{}); return false; }
            catch (const std::invalid_argument& e)
            {
                return std::string(e.what()).find("welford state unusable for fitting") != std::string::npos;
            } }());
            CHECK("empty-welford fit leaves model unfitted", empty_model.fitted_n() == 0);

            lib::math::welford<D> neg; neg.incoming(std::vector<D>{ -1, -2 });
            CHECK("negative-mean welford hits validate()", [&] {
                try { lib::math::poisson_model<D> x; x.fit(neg); return false; }
                catch (const std::invalid_argument& e)
                {
                    return std::string(e.what()).find("fitted lambda must be finite and positive") != std::string::npos;
                } }());

                lib::math::welford<D> nanw; nanw.incoming(std::numeric_limits<D>::quiet_NaN());
                CHECK("NaN welford propagates the runtime_error guard", [&] {
                    try { lib::math::poisson_model<D> x; x.fit(nanw); return false; }
                    catch (const std::runtime_error& e)
                    {
                        return std::string(e.what()).find("NaN") != std::string::npos;
                    } }());
    }

    // ------------------------------------------------------------- 6 invalid input
    section("6. fit(vector) validation and re-fit");
    {
        lib::math::poisson_model<D> m;
        CHECK("empty sample throws 'fit needs at least 1 sample'", [&] {
            try { m.fit(std::vector<D>{}); return false; }
            catch (const std::invalid_argument& e)
            {
                return std::string(e.what()).find("fit needs at least 1 sample") != std::string::npos;
            } }());
            CHECK("all-zero sample rejects lambda = 0", [&] {
                try { m.fit(std::vector<D>{ 0, 0, 0 }); return false; }
                catch (const std::invalid_argument& e)
                {
                    return std::string(e.what()).find("fitted lambda must be finite and positive") != std::string::npos;
                } }());
                CHECK("negative-mean sample hits validate()", [&] {
                    try { m.fit(std::vector<D>{ -1, -2 }); return false; }
                    catch (const std::invalid_argument&) { return true; } }());
                // fit() assigns lambda_/n_ before validate(), so a rejected fit leaves
                // the state partially written instead of rolling back. Pin that boundary.
                lib::math::poisson_model<D> partial;
                try { partial.fit(std::vector<D>{ 0, 0, 0 }); }
                catch (const std::invalid_argument&) {}
                CHECK("failed validate() does not roll back fitted_n (known boundary)", partial.fitted_n() == 3);
                CHECK("... and lambda() exposes the invalid stored value",
                    near(partial.lambda(), D(0), 1e-14));
                CHECK("NaN sample propagates the runtime_error guard", [&] {
                    try { m.fit(std::vector<D>{ std::numeric_limits<D>::quiet_NaN() }); return false; }
                    catch (const std::runtime_error& e)
                    {
                        return std::string(e.what()).find("NaN") != std::string::npos;
                    } }());
                    CHECK("Inf sample propagates the runtime_error guard", [&] {
                        try { m.fit(std::vector<D>{ std::numeric_limits<D>::infinity() }); return false; }
                        catch (const std::runtime_error& e)
                        {
                            return std::string(e.what()).find("INF") != std::string::npos;
                        } }());

                        m.fit(kData);
                        CHECK("first fit: lambda=3, n=5", near(m.lambda(), kLambda, 1e-14) && m.fitted_n() == 5);
                        m.fit(std::vector<D>{ 2, 4, 6 });
                        CHECK("re-fit overwrites lambda and n", near(m.lambda(), D(4), 1e-14) && m.fitted_n() == 3);
                        CHECK("re-fit recomputes var_of_lambda", near(m.var_of_lambda(), D(4) / D(3), 1e-14));
                        CHECK("re-fit recomputes std_error", near(m.std_error_lambda(), std::sqrt(D(4) / D(3)), 1e-14));
                        CHECK("re-fit changes the distribution", near(m.distribution().pmf(0), std::exp(-D(4)), 1e-14));
                        CHECK("re-fit recomputes log_likelihood", near(m.log_likelihood(kCounts), [&] {
                            lib::math::poisson_distribution<D> d(4); return d.log_likelihood(kCounts); }(), 1e-14));
    }

    // ------------------------------------------------------------- 7 Wald domain
    section("7. Wald lower-bound domain error");
    {
        lib::math::poisson_model<D> m;
        m.fit(std::vector<D>{ 1 });
        CHECK("single observation: lambda=1, n=1, se=1",
            near(m.lambda(), D(1), 1e-14) && m.fitted_n() == 1 && near(m.std_error_lambda(), D(1), 1e-14));
        CHECK("wald_hi() is still valid", near(m.wald_hi(), D(2.96), 1e-12));
        CHECK("wald_lo() throws domain_error when lower bound <= 0", [&] {
            try { (void)m.wald_lo(); return false; }
            catch (const std::domain_error& e)
            {
                return std::string(e.what()).find("Wald lower bound <= 0") != std::string::npos;
            } }());
            CHECK("small custom z avoids the domain error", [&] {
                try { return m.wald_lo(D(0.5)) > D(0); }
                catch (...) { return false; } }());
            CHECK("domain condition lambda <= z^2 / n holds for z=1.96", D(1) <= D(1.96) * D(1.96) / D(1));

            lib::math::poisson_model<D> ok; ok.fit(kData);
            CHECK("canonical fit has a positive Wald lower bound", ok.wald_lo() > D(0));
            CHECK("wald_lo never exceeds lambda for the canonical fit", ok.wald_lo() < ok.lambda());
            CHECK("wald_hi never falls below lambda for the canonical fit", ok.wald_hi() > ok.lambda());
    }

    // ------------------------------------------------------------- 8 random data
    section("8. random count data vs independent naive mean");
    {
        g_lcg = 0x123456789abcdefULL;
        std::vector<D> v;
        for (int i = 0; i < 5000; ++i) v.push_back(std::floor(static_cast<D>(lcg01() * 20.0L)));
        const long double want = ref::mean(v);
        lib::math::poisson_model<D> m; m.fit(v);
        std::cout << "    (random fit: lambda=" << std::setprecision(12) << m.lambda()
            << ", n=" << m.fitted_n() << ", naive mean=" << static_cast<D>(want) << ")\n";
        CHECK("fitted_n == data size", m.fitted_n() == v.size());
        CHECK("lambda matches independent naive mean", near_l(m.lambda(), want, 1e-12L));
        CHECK("var_of_lambda = lambda/n", near(m.var_of_lambda(), m.lambda() / D(v.size()), 1e-14));
        CHECK("std_error = sqrt(var)", near(m.std_error_lambda(), std::sqrt(m.var_of_lambda()), 1e-13));
        CHECK("distribution pmf(10) matches independent reference",
            near_l(m.distribution().pmf(10), ref::pmf(want, 10), 1e-11L));

        // fit(welford) on the same data must agree exactly.
        lib::math::welford<D> w; w.incoming(v);
        lib::math::poisson_model<D> mw; mw.fit(w);
        CHECK("fit(welford) == fit(vector) on random data",
            near(m.lambda(), mw.lambda(), 1e-14) && m.fitted_n() == mw.fitted_n() &&
            near(m.var_of_lambda(), mw.var_of_lambda(), 1e-14));

        // log_likelihood of the data itself against the fitted MLE.
        std::vector<size_t> ks;
        ks.reserve(v.size());
        for (D x : v) ks.push_back(static_cast<size_t>(x));
        CHECK("fitted log_likelihood matches independent reference",
            near_l(m.log_likelihood(ks), ref::log_likelihood(want, ks), 1e-9L));
        CHECK("bic on full data uses fitted_n", near(m.bic(ks),
            std::log(D(m.fitted_n())) - D(2) * m.log_likelihood(ks), 1e-9));
    }

    // ------------------------------------------------------------- 9 template types
    section("9. template instantiation across floating types");
    {
        lib::math::poisson_model<float> f;
        lib::math::poisson_model<double> d;
        lib::math::poisson_model<long double> l;
        f.fit(std::vector<float>{ 1, 2, 3, 4, 5 });
        d.fit(std::vector<double>{ 1, 2, 3, 4, 5 });
        l.fit(std::vector<long double>{ 1, 2, 3, 4, 5 });
        CHECK("float: lambda = 3", near(static_cast<D>(f.lambda()), kLambda, 1e-6));
        CHECK("float: var_of_lambda = 0.6", near(static_cast<D>(f.var_of_lambda()), kVarOfLambda, 1e-6));
        CHECK("float: std_error = sqrt(0.6)", near(static_cast<D>(f.std_error_lambda()), kStdError, 1e-6));
        CHECK("float: wald_hi matches anchor", near(static_cast<D>(f.wald_hi()), kWaldHi, 1e-5));
        CHECK("double: log_likelihood matches anchor", near(d.log_likelihood(kCounts), kLogLikelihood, 1e-12));
        CHECK("long double: lambda = 3", near_l(l.lambda(), 3.0L, 1e-14L));
        CHECK("long double: var_of_lambda = 0.6", near_l(l.var_of_lambda(), 0.6L, 1e-14L));
        CHECK("long double: bic matches anchor", near_l(l.bic(kCounts), 19.55197369822679L, 1e-12L));
        CHECK("all three report fitted_n = 5",
            f.fitted_n() == 5 && d.fitted_n() == 5 && l.fitted_n() == 5);
        CHECK("concept is_float_point accepts floating types only",
            lib::is_float_point<D> && lib::is_float_point<long double> && !lib::is_float_point<int>);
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

--- 1. default state / unfitted guards ---
  [PASS] fitted_n() == 0 on default
  [PASS] lambda() throws logic_error when unfitted
  [PASS] distribution() throws logic_error when unfitted
  [PASS] var_of_lambda() throws logic_error when unfitted
  [PASS] std_error_lambda() throws logic_error when unfitted
  [PASS] wald_lo() throws logic_error when unfitted
  [PASS] wald_hi() throws logic_error when unfitted
  [PASS] log_likelihood() throws logic_error when unfitted
  [PASS] aic() throws logic_error when unfitted
  [PASS] bic() throws logic_error when unfitted

--- 2. fit(vector) / hard-coded anchors ---
  [PASS] fitted_n() == 5
  [PASS] lambda() == 3
  [PASS] lambda() equals independent naive mean
  [PASS] var_of_lambda() == lambda/n = 0.6
  [PASS] var_of_lambda() = lambda / fitted_n
  [PASS] std_error_lambda() == sqrt(0.6)
  [PASS] std_error_lambda() == sqrt(var_of_lambda())
  [PASS] wald_lo(1.96) matches anchor
  [PASS] wald_hi(1.96) matches anchor
  [PASS] Wald interval is centred on lambda
  [PASS] Wald width = 2 * z * std_error
  [PASS] custom z widens the interval
  [PASS] custom z anchors

--- 3. distribution() is poisson_distribution(lambda) ---
  [PASS] distribution().pmf(2) matches anchor
  [PASS] distribution().pmf(2) matches independent reference
  [PASS] distribution().cdf(5) matches naive-sum reference
  [PASS] distribution().cdf(5) matches anchor
  [PASS] distribution().log_pdf(0) = -lambda
  [PASS] distribution() equals direct construction
  [PASS] lambda=25 fit selects the AD branch (pmf still correct)
  [PASS] lambda=25 uses fitted_n from dataset

--- 4. log_likelihood / aic / bic forwarded with fitted state ---
  [PASS] log_likelihood(k) matches hard-coded anchor
  [PASS] log_likelihood(k) matches independent reference
  [PASS] log_likelihood(k) == distribution().log_likelihood(k)
  [PASS] aic(k) matches hard-coded anchor
  [PASS] aic(k) == distribution().aic(k, 1)
  [PASS] aic(k) = 2 - 2*log_likelihood(k)
  [PASS] bic(k) matches hard-coded anchor
  [PASS] bic(k) == distribution().bic(k, fitted_n, 1)
  [PASS] bic(k) = ln(fitted_n) - 2*log_likelihood(k)
  [PASS] score(k) of the fitted distribution is 0 at MLE
  [PASS] score_log_lambda(k) of the fitted distribution is 0 at MLE
  [PASS] bic() uses fitted_n, not k.size() -> throws on size mismatch
  [PASS] empty k: log_likelihood = 0
  [PASS] empty k: aic = 2
  [PASS] empty k: bic throws (fitted_n != 0)

--- 5. fit(welford) / count_of branch ---
  [PASS] fit(welford) sets n from count_result()
  [PASS] fit(welford) sets lambda from mean_result()
  [PASS] fit(welford) lambda matches anchor
  [PASS] fit(welford) == fit(vector) in lambda/n
  [PASS] fit(welford) == fit(vector) in var/std_error/Wald
  [PASS] fit(welford) == fit(vector) in log_likelihood/aic/bic
  [PASS] fit(merged welford) agrees with full-sample fit
  [PASS] empty welford throws 'welford state unusable for fitting'
  [PASS] empty-welford fit leaves model unfitted
  [PASS] negative-mean welford hits validate()
  [PASS] NaN welford propagates the runtime_error guard

--- 6. fit(vector) validation and re-fit ---
  [PASS] empty sample throws 'fit needs at least 1 sample'
  [PASS] all-zero sample rejects lambda = 0
  [PASS] negative-mean sample hits validate()
  [PASS] failed validate() does not roll back fitted_n (known boundary)
  [PASS] ... and lambda() exposes the invalid stored value
  [PASS] NaN sample propagates the runtime_error guard
  [PASS] Inf sample propagates the runtime_error guard
  [PASS] first fit: lambda=3, n=5
  [PASS] re-fit overwrites lambda and n
  [PASS] re-fit recomputes var_of_lambda
  [PASS] re-fit recomputes std_error
  [PASS] re-fit changes the distribution
  [PASS] re-fit recomputes log_likelihood

--- 7. Wald lower-bound domain error ---
  [PASS] single observation: lambda=1, n=1, se=1
  [PASS] wald_hi() is still valid
  [PASS] wald_lo() throws domain_error when lower bound <= 0
  [PASS] small custom z avoids the domain error
  [PASS] domain condition lambda <= z^2 / n holds for z=1.96
  [PASS] canonical fit has a positive Wald lower bound
  [PASS] wald_lo never exceeds lambda for the canonical fit
  [PASS] wald_hi never falls below lambda for the canonical fit

--- 8. random count data vs independent naive mean ---
    (random fit: lambda=9.3738, n=5000, naive mean=9.3738)
  [PASS] fitted_n == data size
  [PASS] lambda matches independent naive mean
  [PASS] var_of_lambda = lambda/n
  [PASS] std_error = sqrt(var)
  [PASS] distribution pmf(10) matches independent reference
  [PASS] fit(welford) == fit(vector) on random data
  [PASS] fitted log_likelihood matches independent reference
  [PASS] bic on full data uses fitted_n

--- 9. template instantiation across floating types ---
  [PASS] float: lambda = 3
  [PASS] float: var_of_lambda = 0.6
  [PASS] float: std_error = sqrt(0.6)
  [PASS] float: wald_hi matches anchor
  [PASS] double: log_likelihood matches anchor
  [PASS] long double: lambda = 3
  [PASS] long double: var_of_lambda = 0.6
  [PASS] long double: bic matches anchor
  [PASS] all three report fitted_n = 5
  [PASS] concept is_float_point accepts floating types only

==========================================================
 Summary: 96 / 96 passed  ALL GREEN
==========================================================
*/
