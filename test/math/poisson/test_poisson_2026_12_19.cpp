#include "stat/poisson.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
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
// Independent reference, written from the definition only:
//   P(X=k) = exp(k*ln(lambda) - lambda - lnGamma(k+1))
//   F(k)   = sum_{i=0..k} P(X=i)        (naive sum, long double)
//   sf(k)  = 1 - F(k)
// No call into lib::math::poisson_distribution.
// -----------------------------------------------------------------------------
namespace ref
{
    static long double log_pdf_ld(long double lambda, size_t k)
    {
        return static_cast<long double>(k) * std::log(lambda) - lambda
            - std::lgamma(static_cast<long double>(k + 1));
    }
    static long double pmf_ld(long double lambda, size_t k)
    {
        return std::exp(log_pdf_ld(lambda, k));
    }
    static long double cdf_ld(long double lambda, size_t k)
    {
        long double s = 0;
        for (size_t i = 0; i <= k; ++i) s += pmf_ld(lambda, i);
        return s;
    }
    static long double sf_ld(long double lambda, size_t k)
    {
        return 1.0L - cdf_ld(lambda, k);
    }
}

// Deterministic LCG, independent of the library's xoshiro256pp.
// Returns a value strictly inside (0,1): ((state>>11)+0.5) * 2^-53.
static uint64_t g_lcg = 0;
static long double lcg01()
{
    g_lcg = g_lcg * 6364136223846793005ULL + 1442695040888963407ULL;
    return (static_cast<long double>(g_lcg >> 11) + 0.5L) * (1.0L / 9007199254740992.0L);
}

template <class T>
struct lcg_uniform01
{
    T operator()() const { return static_cast<T>(lcg01()); }
};

// Independent re-implementations of the two documented sampling algorithms.
namespace ref
{
    template <class T, class Uniform01>
    static size_t knuth(T lambda, Uniform01 u)
    {
        const T L = std::exp(-lambda);
        T p = T(1);
        size_t k = 0;
        do { p *= u(); ++k; } while (p > L);
        return k - 1;
    }

    template <class T, class Uniform01>
    static size_t ahrens_dieter(T lambda, Uniform01 u)
    {
        T s = T(0);
        size_t k = 0;
        do { s -= std::log(u()); ++k; } while (s <= lambda);
        return k - 1;
    }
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

// Hard-coded external anchors for lambda = 4.5 (computed from exact formula).
static const D kLambda = 4.5;
static const D kPmf[] = {
    0.011108996538242306, 0.049990484422090, 0.112478589949703,
    0.168717884924555, 0.189807620540125, 0.170826858486112, 0.128120143864584
};
static const D kLogLikelihood = -10.38929127127388;
static const D kScore = -1.6666666666666665;
static const D kAicP1 = 22.77858254254776;
static const D kBicP1 = 22.38802045498186;

// Naive cdf table: k -> F(k), for lambda = 4.5.
struct CdfAnchor { size_t k; D f; };
static const CdfAnchor kCdf[] = {
    { 0,  0.011108996538242 },
    { 2,  0.173578070910036 },
    { 3,  0.342295955834591 },
    { 4,  0.532103576374716 },
    { 5,  0.702930434860828 },
    { 10, 0.993331327912818 },
    { 12, 0.999194862119679 },
    { 20, 0.999999985777130 }
};

static const std::vector<size_t> kSample{ 1, 2, 3, 4, 5 };

// Compare the library's sampler against a reference over a continuous U sequence.
template <class T, class RefFn>
static bool sample_sequence_matches(T lambda, uint64_t seed, int count, RefFn reference)
{
    lib::math::poisson_distribution<T> d(lambda);
    g_lcg = seed;
    std::vector<size_t> got;
    got.reserve(count);
    for (int i = 0; i < count; ++i) got.push_back(d.sample(lcg_uniform01<T>{}));
    g_lcg = seed;
    std::vector<size_t> want;
    want.reserve(count);
    for (int i = 0; i < count; ++i) want.push_back(reference(lcg_uniform01<T>{}));
    return got == want;
}

// =============================================================================
int main()
{
    section("1. constructor / factories / validation");
    {
        lib::math::poisson_distribution<D> d(kLambda);
        CHECK("valid lambda constructs", near(d.pmf(0), kPmf[0], 1e-12));

        auto throws_pos = [](D lam) {
            try { lib::math::poisson_distribution<D> x(lam); (void)x; return false; }
            catch (const std::invalid_argument& e)
            {
                return std::string(e.what()).find("finite and positive") != std::string::npos;
            }
            };
        CHECK("lambda = 0 throws invalid_argument", throws_pos(D(0)));
        CHECK("lambda < 0 throws invalid_argument", throws_pos(D(-1)));
        CHECK("lambda = NaN throws invalid_argument", throws_pos(std::numeric_limits<D>::quiet_NaN()));
        CHECK("lambda = +Inf throws invalid_argument", throws_pos(std::numeric_limits<D>::infinity()));

        auto fr = lib::math::poisson_distribution<D>::from_rate(D(2), D(2.25));
        CHECK("from_rate(2, 2.25) gives lambda = 4.5", near(fr.pmf(4), kPmf[4], 1e-12));
        CHECK("from_rate result equals direct construction",
            near(fr.log_pdf(6), d.log_pdf(6), 1e-12));
        auto bad_rate = [](D r, D t) {
            try { (void)lib::math::poisson_distribution<D>::from_rate(r, t); return false; }
            catch (const std::invalid_argument& e)
            {
                return std::string(e.what()).find("rate and time_window must be positive") != std::string::npos;
            }
            };
        CHECK("from_rate(0, 1) throws", bad_rate(D(0), D(1)));
        CHECK("from_rate(1, 0) throws", bad_rate(D(1), D(0)));
        CHECK("from_rate(1, -1) throws", bad_rate(D(1), D(-1)));

        lib::math::welford<D> w;
        w.incoming(std::vector<D>{ 1, 2, 3, 4, 5 });
        auto fw = lib::math::poisson_distribution<D>::from_welford(w);
        CHECK("from_welford uses mean_result() as lambda", near(w.mean_result(), D(3), 1e-14));
        CHECK("from_welford equals poisson_distribution(3)",
            near(fw.pmf(2), lib::math::poisson_distribution<D>(D(3)).pmf(2), 1e-12));
        CHECK("from_welford pmf matches independent reference",
            near_l(fw.pmf(2), ref::pmf_ld(3.0L, 2), 1e-12L));
    }

    // ------------------------------------------------------------- 2 log_pdf / pmf
    section("2. log_pdf / pmf vs hard-coded table and independent reference");
    {
        lib::math::poisson_distribution<D> d(kLambda);
        CHECK("log_pdf(0) = -lambda exactly", near(d.log_pdf(0), -kLambda, 1e-14));
        CHECK("pmf(0) = exp(-lambda)", near(d.pmf(0), std::exp(-kLambda), 1e-14));

        bool table_ok = true;
        for (size_t k = 0; k <= 6; ++k)
            if (!near(d.pmf(k), kPmf[k], 1e-12)) table_ok = false;
        CHECK("pmf(0..6) matches hard-coded table", table_ok);

        bool formula_ok = true;
        for (size_t k = 0; k <= 20; ++k)
            if (!near_l(d.log_pdf(k), ref::log_pdf_ld(4.5L, k), 1e-11L)) formula_ok = false;
        CHECK("log_pdf(0..20) = k*ln(lambda) - lambda - lgamma(k+1)", formula_ok);

        CHECK("pmf recursion P(k+1) = P(k)*lambda/(k+1)",
            near(d.pmf(4) * kLambda / D(5), d.pmf(5), 1e-12) &&
            near(d.pmf(0) * kLambda, d.pmf(1), 1e-12));
        CHECK("sum of pmf 0..59 converges to 1", [&] {
            D s = 0; for (size_t k = 0; k < 60; ++k) s += d.pmf(k);
            return near(s, D(1), 1e-10); }());
        CHECK("pmf is non-negative on 0..60", [&] {
            for (size_t k = 0; k <= 60; ++k) if (!(d.pmf(k) >= D(0))) return false; return true; }());
        CHECK("mode is floor(lambda) = 4", [&] {
            size_t best = 0; for (size_t k = 1; k < 30; ++k) if (d.pmf(k) > d.pmf(best)) best = k;
            return best == 4; }());
        CHECK("pmf decays in the tail", d.pmf(20) < d.pmf(10) && d.pmf(10) < d.pmf(4));
        CHECK("log_pdf = ln(pmf)", near(std::exp(d.log_pdf(7)), d.pmf(7), 1e-12));
    }

    // ------------------------------------------------------------- 3 cdf / sf
    section("3. cdf / log_cdf / log_sf vs naive-sum reference");
    {
        lib::math::poisson_distribution<D> d(kLambda);
        bool cdf_table_ok = true, logcdf_ok = true, logsf_ok = true;
        for (const auto& a : kCdf)
        {
            if (!near(d.cdf(a.k), a.f, 1e-11)) cdf_table_ok = false;
            if (!near(std::exp(d.log_cdf(a.k)), a.f, 1e-10)) logcdf_ok = false;
            const long double want_sf = 1.0L - static_cast<long double>(a.f);
            if (!near_l(std::exp(d.log_sf(a.k)), want_sf, 1e-8L)) logsf_ok = false;
        }
        CHECK("cdf(k) matches hard-coded naive-sum table", cdf_table_ok);
        CHECK("exp(log_cdf(k)) = cdf(k) on both branches", logcdf_ok);
        CHECK("exp(log_sf(k)) = 1 - cdf(k) on both branches", logsf_ok);

        CHECK("log_cdf(k) = log(F(k)), k = 0..20", [&] {
            for (size_t k = 0; k <= 20; ++k)
                if (!near_l(d.log_cdf(k), std::log(ref::cdf_ld(4.5L, k)), 1e-9L)) return false;
            return true; }());
        CHECK("log_sf(k) = log(1 - F(k)), k = 0..20", [&] {
            for (size_t k = 0; k <= 20; ++k)
                if (!near_l(d.log_sf(k), std::log(ref::sf_ld(4.5L, k)), 1e-8L)) return false;
            return true; }());
        CHECK("cdf(k) + sf(k) = 1 (k < lambda)", near(d.cdf(2) + std::exp(d.log_sf(2)), D(1), 1e-9));
        CHECK("cdf(k) + sf(k) = 1 (k > lambda)", near(d.cdf(12) + std::exp(d.log_sf(12)), D(1), 1e-9));
        CHECK("cdf(0) = pmf(0)", near(d.cdf(0), d.pmf(0), 1e-11));
        CHECK("cdf is monotone non-decreasing", [&] {
            for (size_t k = 1; k <= 40; ++k) if (d.cdf(k) < d.cdf(k - 1)) return false; return true; }());
        CHECK("cdf stays within [0,1]", [&] {
            for (size_t k = 0; k <= 40; ++k) if (d.cdf(k) < D(0) || d.cdf(k) > D(1)) return false; return true; }());
        CHECK("log_sf(size_t max) = -Inf",
            std::isinf(d.log_sf(std::numeric_limits<size_t>::max())) &&
            d.log_sf(std::numeric_limits<size_t>::max()) < D(0));
        CHECK("cdf at far tail approaches 1", near(d.cdf(60), D(1), 1e-12));
    }

    // ------------------------------------------------------------- 4 statistics layer
    section("4. log_likelihood / score / aic / bic");
    {
        lib::math::poisson_distribution<D> d(kLambda);
        CHECK("log_likelihood = sum of log_pdf", near(d.log_likelihood(kSample), [&] {
            D s = 0; for (auto v : kSample) s += d.log_pdf(v); return s; }(), 1e-12));
        CHECK("log_likelihood matches hard-coded anchor", near(d.log_likelihood(kSample), kLogLikelihood, 1e-12));
        CHECK("log_likelihood matches independent reference", near_l(d.log_likelihood(kSample), [&] {
            long double s = 0; for (auto v : kSample) s += ref::log_pdf_ld(4.5L, v); return s; }(), 1e-11L));
        CHECK("score = sum(k)/lambda - n", near(d.score(kSample), kScore, 1e-12));
        CHECK("score = 15/4.5 - 5", near(d.score(kSample), D(15) / kLambda - D(5), 1e-12));
        CHECK("score_log_lambda = lambda * score", near(d.score_log_lambda(kSample), kLambda * kScore, 1e-12));
        CHECK("score_log_lambda = sum(k) - n*lambda", near(d.score_log_lambda(kSample), D(15) - D(5) * kLambda, 1e-12));

        const D ll = d.log_likelihood(kSample);
        CHECK("aic default params = 1", near(d.aic(kSample), kAicP1, 1e-12));
        CHECK("aic = 2*params - 2*log_likelihood", near(d.aic(kSample), D(2) - D(2) * ll, 1e-12));
        CHECK("aic with params = 3", near(d.aic(kSample, 3), D(6) - D(2) * ll, 1e-12));
        CHECK("bic default params = 1", near(d.bic(kSample, 5), kBicP1, 1e-12));
        CHECK("bic = ln(n)*params - 2*log_likelihood",
            near(d.bic(kSample, 5), std::log(D(5)) - D(2) * ll, 1e-12));
        CHECK("bic with params = 2", near(d.bic(kSample, 5, 2), D(2) * std::log(D(5)) - D(2) * ll, 1e-12));
        CHECK("bic = 2*ln(5) - 2*ll explicit anchor",
            near(d.bic(kSample, 5, 2), 2.0L * std::log(5.0L) - 2.0L * kLogLikelihood, 1e-11));

        auto bic_throws = [&](size_t n) {
            try { (void)d.bic(kSample, n); return false; }
            catch (const std::invalid_argument& e)
            {
                return std::string(e.what()).find("bic: n must equal k.size()") != std::string::npos;
            }
            };
        CHECK("bic with n = 0 throws", bic_throws(0));
        CHECK("bic with n != k.size() throws", bic_throws(4));
        CHECK("bic with n > k.size() throws", bic_throws(9));

        const std::vector<size_t> empty;
        CHECK("empty sample: log_likelihood = 0", d.log_likelihood(empty) == D(0));
        CHECK("empty sample: score = 0", d.score(empty) == D(0));
        CHECK("empty sample: aic = 2", near(d.aic(empty), D(2), 1e-12));
        CHECK("empty sample: bic throws", [&] {
            try { (void)d.bic(empty, 0); return false; }
            catch (const std::invalid_argument&) { return true; } }());
    }

    // ------------------------------------------------------------- 5 Knuth (lambda < 10)
    section("5. Knuth product method (lambda < 10)");
    {
        const D lam = 4.5;
        CHECK("lambda=4.5 samples match independent Knuth reference",
            sample_sequence_matches(lam, 0x123456789abcdefULL, 3000,
                [lam](lcg_uniform01<D> u) { return ref::knuth(lam, u); }));
        CHECK("lambda=9.999 (just below threshold) uses Knuth",
            sample_sequence_matches(D(9.999), 0xfedcba9876543210ULL, 3000,
                [](lcg_uniform01<D> u) { return ref::knuth(D(9.999), u); }));

        lib::math::poisson_distribution<D> d(lam);
        g_lcg = 0xa5a5a5a5a5a5a5a5ULL;
        std::vector<D> s;
        s.reserve(100000);
        for (int i = 0; i < 100000; ++i) s.push_back(static_cast<D>(d.sample(lcg_uniform01<D>{})));
        std::cout << "    (Knuth lambda=4.5: mean=" << mean_of(s) << ", var=" << var_of(s) << ")\n";
        CHECK("Knuth sample mean approx lambda", std::fabs(mean_of(s) - lam) < 0.05);
        CHECK("Knuth sample variance approx lambda", std::fabs(var_of(s) - lam) < 0.1);
        CHECK("Knuth samples are integer-valued", [&] {
            for (D x : s) if (x != std::floor(x)) return false; return true; }());
        CHECK("Knuth samples are non-negative", [&] {
            for (D x : s) if (x < 0) return false; return true; }());
        CHECK("Knuth pmf reconstructed from samples", [&] {
            double p0 = std::count_if(s.begin(), s.end(), [](D x) { return x == 0; }) / double(s.size());
            return std::fabs(p0 - static_cast<double>(kPmf[0])) < 0.005; }());
    }

    // ------------------------------------------------------------- 6 Ahrens-Dieter
    section("6. Ahrens-Dieter exponential jump (lambda >= 10)");
    {
        const D lam = 25.0;
        CHECK("lambda=10 (at threshold) uses Ahrens-Dieter",
            sample_sequence_matches(D(10), 0x0fedcba987654321ULL, 3000,
                [](lcg_uniform01<D> u) { return ref::ahrens_dieter(D(10), u); }));
        CHECK("lambda=25 samples match independent AD reference",
            sample_sequence_matches(lam, 0x13579bdf2468ace0ULL, 3000,
                [lam](lcg_uniform01<D> u) { return ref::ahrens_dieter(lam, u); }));

        lib::math::poisson_distribution<D> d(lam);
        g_lcg = 0x5a5a5a5a5a5a5a5aULL;
        std::vector<D> s;
        s.reserve(100000);
        for (int i = 0; i < 100000; ++i) s.push_back(static_cast<D>(d.sample(lcg_uniform01<D>{})));
        std::cout << "    (AD lambda=25: mean=" << mean_of(s) << ", var=" << var_of(s) << ")\n";
        CHECK("AD sample mean approx lambda", std::fabs(mean_of(s) - lam) < 0.1);
        CHECK("AD sample variance approx lambda", std::fabs(var_of(s) - lam) < 0.3);
        CHECK("AD samples are non-negative integers", [&] {
            for (D x : s) if (x < 0 || x != std::floor(x)) return false; return true; }());
        CHECK("AD lambda=10 pmf(2) matches independent reference",
            near(lib::math::poisson_distribution<D>(D(10)).pmf(2), static_cast<D>(ref::pmf_ld(10.0L, 2)), 1e-11));
        CHECK("both algorithms share pmf definition",
            near(lib::math::poisson_distribution<D>(D(9.999)).pmf(0), std::exp(-D(9.999)), 1e-12) &&
            near(lib::math::poisson_distribution<D>(D(10)).pmf(0), std::exp(-D(10)), 1e-12));
    }

    // ------------------------------------------------------------- 7 rng overload
    section("7. sample(gen_xoshiro256pp&) overload and defensive fallback");
    {
        lib::math::poisson_distribution<D> d(kLambda);
        const uint64_t seed = 9001;
        lib::gen_xoshiro256pp<uint64_t> x1(seed), x2(seed);
        bool forward_ok = true;
        for (int i = 0; i < 5000; ++i)
        {
            const size_t a = d.sample(x1);
            const size_t b = d.sample([&x2]() -> D {
                const D u = static_cast<D>(x2.uniform01());
                return u > D(0) ? u : std::numeric_limits<D>::min();
                });
            if (a != b) { forward_ok = false; break; }
        }
        CHECK("rng overload forwards to sample(Uniform01) with cast+clamp", forward_ok);

        CHECK("rng overload is deterministic for the same seed", [&] {
            lib::gen_xoshiro256pp<uint64_t> a(4242), b(4242);
            for (int i = 0; i < 2000; ++i) if (d.sample(a) != d.sample(b)) return false;
            return true; }());
        CHECK("different seeds give different streams", [&] {
            lib::gen_xoshiro256pp<uint64_t> a(1), b(2);
            int diff = 0;
            for (int i = 0; i < 500; ++i) if (d.sample(a) != d.sample(b)) ++diff;
            return diff > 400; }());

        lib::gen_xoshiro256pp<uint64_t> x3(31337);
        std::vector<D> s;
        s.reserve(100000);
        for (int i = 0; i < 100000; ++i) s.push_back(static_cast<D>(d.sample(x3)));
        CHECK("rng overload mean approx lambda", std::fabs(mean_of(s) - kLambda) < 0.05);
        CHECK("rng overload variance approx lambda", std::fabs(var_of(s) - kLambda) < 0.1);

        CHECK("a 0 draw does not hang Knuth (returns k=0)",
            d.sample([]() -> D { return D(0); }) == 0);
        CHECK("a 0 draw does not hang Ahrens-Dieter (returns k=0)",
            lib::math::poisson_distribution<D>(D(25)).sample([]() -> D { return D(0); }) == 0);
        CHECK("clamped min() draw terminates safely",
            d.sample([]() -> D { return std::numeric_limits<D>::min(); }) == 0);
    }

    // ------------------------------------------------------------- 8 template types
    section("8. template instantiation and cross-type consistency");
    {
        lib::math::poisson_distribution<float> f(4.5f);
        lib::math::poisson_distribution<double> d(4.5);
        lib::math::poisson_distribution<long double> l(4.5L);
        CHECK("float pmf(4) matches anchor", near(static_cast<D>(f.pmf(4)), kPmf[4], 1e-6));
        CHECK("double pmf(4) matches anchor", near(d.pmf(4), kPmf[4], 1e-12));
        CHECK("long double pmf(4) matches anchor", near_l(l.pmf(4), 0.189807620540125L, 1e-13L));
        CHECK("float cdf(5) matches anchor", near(static_cast<D>(f.cdf(5)), 0.702930434860828, 1e-6));
        CHECK("long double cdf(5) matches anchor", near_l(l.cdf(5), 0.702930434860828L, 1e-12L));
        CHECK("float score matches double", near(static_cast<D>(f.score(kSample)), kScore, 1e-6));
        CHECK("long double log_likelihood matches double",
            near_l(l.log_likelihood(kSample), -10.38929127127388L, 1e-12L));
        CHECK("float from_rate matches double",
            near(static_cast<D>(lib::math::poisson_distribution<float>::from_rate(2.0f, 2.25f).pmf(4)), kPmf[4], 1e-6));
        CHECK("concept is_float_point accepts floating types only",
            lib::is_float_point<D> && lib::is_float_point<long double> && !lib::is_float_point<int>);
    }

    // ------------------------------------------------------------- 9 large lambda
    section("9. large-lambda stability of log_cdf / log_sf");
    {
        const D lam = 200;
        lib::math::poisson_distribution<D> d(lam);
        CHECK("cdf is 0 far below the mean", d.cdf(100) < 1e-12);
        CHECK("cdf is 1 far above the mean", near(d.cdf(400), D(1), 1e-15));
        CHECK("sf(300) is tiny but correctly resolved",
            std::exp(d.log_sf(300)) < 1e-9 && near(d.cdf(300), D(1), 1e-10));
        CHECK("log_cdf + log_sf complement at k = lambda",
            near(std::exp(d.log_cdf(200)) + std::exp(d.log_sf(200)), D(1), 1e-9));
        CHECK("log_sf is negative and finite at k = lambda",
            std::isfinite(d.log_sf(200)) && d.log_sf(200) < D(0));
        CHECK("cdf monotone across the bulk", [&] {
            for (size_t k = 150; k < 250; ++k) if (d.cdf(k + 1) < d.cdf(k)) return false;
            return true; }());
        CHECK("large-lambda cdf matches naive-sum reference", [&] {
            for (size_t k : {size_t{ 180 }, size_t{ 195 }, size_t{ 200 }, size_t{ 210 }, size_t{ 230 }})
                if (!near_l(d.cdf(k), ref::cdf_ld(200.0L, k), 1e-9L)) return false;
            return true; }());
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
//Test results :
/*

--- 1. constructor / factories / validation ---
  [PASS] valid lambda constructs
  [PASS] lambda = 0 throws invalid_argument
  [PASS] lambda < 0 throws invalid_argument
  [PASS] lambda = NaN throws invalid_argument
  [PASS] lambda = +Inf throws invalid_argument
  [PASS] from_rate(2, 2.25) gives lambda = 4.5
  [PASS] from_rate result equals direct construction
  [PASS] from_rate(0, 1) throws
  [PASS] from_rate(1, 0) throws
  [PASS] from_rate(1, -1) throws
  [PASS] from_welford uses mean_result() as lambda
  [PASS] from_welford equals poisson_distribution(3)
  [PASS] from_welford pmf matches independent reference

--- 2. log_pdf / pmf vs hard-coded table and independent reference ---
  [PASS] log_pdf(0) = -lambda exactly
  [PASS] pmf(0) = exp(-lambda)
  [PASS] pmf(0..6) matches hard-coded table
  [PASS] log_pdf(0..20) = k*ln(lambda) - lambda - lgamma(k+1)
  [PASS] pmf recursion P(k+1) = P(k)*lambda/(k+1)
  [PASS] sum of pmf 0..59 converges to 1
  [PASS] pmf is non-negative on 0..60
  [PASS] mode is floor(lambda) = 4
  [PASS] pmf decays in the tail
  [PASS] log_pdf = ln(pmf)

--- 3. cdf / log_cdf / log_sf vs naive-sum reference ---
  [PASS] cdf(k) matches hard-coded naive-sum table
  [PASS] exp(log_cdf(k)) = cdf(k) on both branches
  [PASS] exp(log_sf(k)) = 1 - cdf(k) on both branches
  [PASS] log_cdf(k) = log(F(k)), k = 0..20
  [PASS] log_sf(k) = log(1 - F(k)), k = 0..20
  [PASS] cdf(k) + sf(k) = 1 (k < lambda)
  [PASS] cdf(k) + sf(k) = 1 (k > lambda)
  [PASS] cdf(0) = pmf(0)
  [PASS] cdf is monotone non-decreasing
  [PASS] cdf stays within [0,1]
  [PASS] log_sf(size_t max) = -Inf
  [PASS] cdf at far tail approaches 1

--- 4. log_likelihood / score / aic / bic ---
  [PASS] log_likelihood = sum of log_pdf
  [PASS] log_likelihood matches hard-coded anchor
  [PASS] log_likelihood matches independent reference
  [PASS] score = sum(k)/lambda - n
  [PASS] score = 15/4.5 - 5
  [PASS] score_log_lambda = lambda * score
  [PASS] score_log_lambda = sum(k) - n*lambda
  [PASS] aic default params = 1
  [PASS] aic = 2*params - 2*log_likelihood
  [PASS] aic with params = 3
  [PASS] bic default params = 1
  [PASS] bic = ln(n)*params - 2*log_likelihood
  [PASS] bic with params = 2
  [PASS] bic = 2*ln(5) - 2*ll explicit anchor
  [PASS] bic with n = 0 throws
  [PASS] bic with n != k.size() throws
  [PASS] bic with n > k.size() throws
  [PASS] empty sample: log_likelihood = 0
  [PASS] empty sample: score = 0
  [PASS] empty sample: aic = 2
  [PASS] empty sample: bic throws

--- 5. Knuth product method (lambda < 10) ---
  [PASS] lambda=4.5 samples match independent Knuth reference
  [PASS] lambda=9.999 (just below threshold) uses Knuth
    (Knuth lambda=4.5: mean=4.50805, var=4.49284)
  [PASS] Knuth sample mean approx lambda
  [PASS] Knuth sample variance approx lambda
  [PASS] Knuth samples are integer-valued
  [PASS] Knuth samples are non-negative
  [PASS] Knuth pmf reconstructed from samples

--- 6. Ahrens-Dieter exponential jump (lambda >= 10) ---
  [PASS] lambda=10 (at threshold) uses Ahrens-Dieter
  [PASS] lambda=25 samples match independent AD reference
    (AD lambda=25: mean=25.007, var=25.0072)
  [PASS] AD sample mean approx lambda
  [PASS] AD sample variance approx lambda
  [PASS] AD samples are non-negative integers
  [PASS] AD lambda=10 pmf(2) matches independent reference
  [PASS] both algorithms share pmf definition

--- 7. sample(gen_xoshiro256pp&) overload and defensive fallback ---
  [PASS] rng overload forwards to sample(Uniform01) with cast+clamp
  [PASS] rng overload is deterministic for the same seed
  [PASS] different seeds give different streams
  [PASS] rng overload mean approx lambda
  [PASS] rng overload variance approx lambda
  [PASS] a 0 draw does not hang Knuth (returns k=0)
  [PASS] a 0 draw does not hang Ahrens-Dieter (returns k=0)
  [PASS] clamped min() draw terminates safely

--- 8. template instantiation and cross-type consistency ---
  [PASS] float pmf(4) matches anchor
  [PASS] double pmf(4) matches anchor
  [PASS] long double pmf(4) matches anchor
  [PASS] float cdf(5) matches anchor
  [PASS] long double cdf(5) matches anchor
  [PASS] float score matches double
  [PASS] long double log_likelihood matches double
  [PASS] float from_rate matches double
  [PASS] concept is_float_point accepts floating types only

--- 9. large-lambda stability of log_cdf / log_sf ---
  [PASS] cdf is 0 far below the mean
  [PASS] cdf is 1 far above the mean
  [PASS] sf(300) is tiny but correctly resolved
  [PASS] log_cdf + log_sf complement at k = lambda
  [PASS] log_sf is negative and finite at k = lambda
  [PASS] cdf monotone across the bulk
  [PASS] large-lambda cdf matches naive-sum reference

==========================================================
 Summary: 94 / 94 passed  ALL GREEN
==========================================================
*/
