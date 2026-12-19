#include "stat/normal.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

using D = double;
using Norm = lib::math::normal_distribution<D>;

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
static bool near_l(long double a, long double b, long double eps = 1e-12L)
{
    return std::fabs(a - b) <= eps * (1 + std::fabs(a) + std::fabs(b));
}
static bool bit_equal(const std::vector<D>& a, const std::vector<D>& b)
{
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i)
        if (std::bit_cast<uint64_t>(a[i]) != std::bit_cast<uint64_t>(b[i])) return false;
    return true;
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

// -----------------------------------------------------------------------------
// Independent reference: rewrite SplitMix64 + xoshiro256pp and the documented
// normal formulas from the header's @note block, in long double. NOTHING here
// calls lib::math::normal_distribution or normal_model. Hardcoded anchors below
// were produced by this reference and pinned into the test as literals.
//
//   f(x)       = exp(-(x-mu)^2/(2 sigma^2)) / (sigma sqrt(2 pi))
//   log f(x)   = -(x-mu)^2/(2 sigma^2) - ln sigma - ln sqrt(2 pi)
//   Phi(x)     = 0.5 erfc(-(x-mu)/(sigma sqrt(2)))
//   Phibar(x)  = 0.5 erfc( (x-mu)/(sigma sqrt(2)))
//   Z          = sqrt(-2 ln U1) cos(2 pi U2),  X = mu + sigma Z
// -----------------------------------------------------------------------------
namespace ref
{
    static const long double PI = 3.14159265358979323846264338327950288L;
    static const long double SQRT_2PI = 2.50662827463100050241576504880562275L;
    static const long double Z975 = 1.95996398454005423552L;

    struct rng
    {
        uint64_t s[4];
        static uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
        explicit rng(uint64_t z)
        {
            for (int i = 0; i < 4; ++i)
            {
                z += 0x9e3779b97f4a7c15ULL;
                uint64_t t = z;
                t = (t ^ (t >> 30)) * 0xbf58476d1ce4e5b9ULL;
                t = (t ^ (t >> 27)) * 0x94d049bb133111ebULL;
                s[i] = t ^ (t >> 31);
            }
            if ((s[0] | s[1] | s[2] | s[3]) == 0) s[0] = 1;
        }
        uint64_t next()
        {
            const uint64_t r = rotl(s[0] + s[3], 23) + s[0];
            const uint64_t t = s[1] << 17;
            s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3];
            s[2] ^= t; s[3] = rotl(s[3], 45);
            return r;
        }
        long double u01() { return static_cast<long double>(next() >> 11) * (1.0L / (1ULL << 53)); }
    };

    static long double pdf(long double x, long double mu, long double sd)
    {
        const long double d = x - mu;
        return std::exp(-0.5L * d * d / (sd * sd)) / (sd * SQRT_2PI);
    }
    static long double log_pdf(long double x, long double mu, long double sd)
    {
        const long double d = x - mu;
        return -0.5L * d * d / (sd * sd) - std::log(sd) - std::log(SQRT_2PI);
    }
    static long double cdf(long double x, long double mu, long double sd)
    {
        return 0.5L * std::erfc(-(x - mu) / sd / std::sqrt(2.0L));
    }
    static long double sf(long double x, long double mu, long double sd)
    {
        return 0.5L * std::erfc((x - mu) / sd / std::sqrt(2.0L));
    }
    // Independent inverse: 300-step bisection, no bracketing/doubling logic
    // shared with the library's quantile().
    static long double quantile(long double p, long double mu, long double sd)
    {
        long double lo = mu - 40 * sd, hi = mu + 40 * sd;
        for (int i = 0; i < 300; ++i)
        {
            const long double mid = (lo + hi) * 0.5L;
            if (cdf(mid, mu, sd) < p) lo = mid; else hi = mid;
        }
        return (lo + hi) * 0.5L;
    }
    static long double box_muller(rng& r, long double mu, long double sd)
    {
        const long double u1 = 1.0L - r.u01();
        const long double u2 = r.u01();
        const long double z = std::sqrt(-2.0L * std::log(u1)) * std::cos(2.0L * PI * u2);
        return z * sd + mu;
    }
    // Exact double-precision replay of the documented formula (PI in double,
    // U1 = 1 - uniform01()). Used for the strict bit-for-bit anchor.
    static const double PI_D = 3.14159265358979323846;
    static D sample_double(lib::gen_xoshiro256pp<uint64_t>& r, D mu, D sd)
    {
        const D u1 = D(1) - static_cast<D>(r.uniform01());
        const D u2 = static_cast<D>(r.uniform01());
        const D z = std::sqrt(D(-2.0) * std::log(u1)) * std::cos(D(2.0) * PI_D * u2);
        return z * sd + mu;
    }
}

static bool throws_with(const std::function<void()>& f, const std::string& msg)
{
    try { f(); return false; }
    catch (const std::exception& e) { return std::string(e.what()).find(msg) != std::string::npos; }
    catch (...) { return false; }
}

static const D kMu = 2.0, kSd = 3.0;
static const uint64_t kSeed = 20241218ULL;
static const std::vector<D> kX5{ 1, 2, 3, 4, 5 };

// =============================================================================
int main()
{
    section("1. construction / validation / unfitted state");
    {
        Norm def;
        CHECK("default ctor: fitted_n() == 0", def.fitted_n() == 0);
        // NOTE (known boundary): get_mean()/get_stddev() are noexcept but wrap
        // model_.get_mean()/get_stddev() which throw logic_error on an unfitted
        // model -> std::terminate. Never call them on a default-constructed object.
        Norm nd(kMu, kSd);
        CHECK("(mu, sigma) ctor: get_mean()", nd.get_mean() == kMu);
        CHECK("(mu, sigma) ctor: get_stddev()", nd.get_stddev() == kSd);
        CHECK("(mu, sigma) ctor: fitted_n() == 0", nd.fitted_n() == 0);
        CHECK("sigma = 0 throws",
            throws_with([] { (void)Norm(1, 0); }, "stddev must be positive and finite"));
        CHECK("sigma < 0 throws",
            throws_with([] { (void)Norm(1, -2); }, "stddev must be positive and finite"));
        CHECK("sigma = NaN throws",
            throws_with([] { (void)Norm(1, std::numeric_limits<D>::quiet_NaN()); }, "stddev must be positive and finite"));
        CHECK("mu = NaN throws",
            throws_with([] { (void)Norm(std::numeric_limits<D>::quiet_NaN(), 1); }, "mean must not be NaN"));
        CHECK("sigma = +Inf is accepted (init rejects only NaN / <= 0)", [&] {
            Norm inf_sd(1, std::numeric_limits<D>::infinity());
            return std::isinf(inf_sd.get_stddev()); }());

        CHECK("unfitted: log_likelihood throws logic_error",
            throws_with([&] { (void)def.log_likelihood(kX5); }, "normal_model is not initialized"));
        CHECK("unfitted: score throws logic_error",
            throws_with([&] { D a = 0, b = 0; def.score(kX5, a, b); }, "normal_model is not initialized"));
        CHECK("unfitted: var_of_mu throws logic_error",
            throws_with([&] { (void)def.var_of_mu(); }, "normal_model is not initialized"));
        CHECK("unfitted: std_error_sigma throws logic_error",
            throws_with([&] { (void)def.std_error_sigma(); }, "normal_model is not initialized"));
        CHECK("unfitted: aic / bic throw logic_error",
            throws_with([&] { (void)def.aic(kX5); }, "normal_model is not initialized") &&
            throws_with([&] { (void)def.bic(kX5); }, "normal_model is not initialized"));
        CHECK("unfitted: sample(rng) throws logic_error", [&] {
            lib::gen_xoshiro256pp<uint64_t> r(kSeed);
            return throws_with([&] { (void)def.sample(r); }, "normal_model is not initialized"); }());
        CHECK("unfitted: quantile(invalid p) throws invalid_argument BEFORE get_mean",
            throws_with([&] { (void)def.quantile(D(1)); }, "p must be in (0, 1)"));

        // ensure_fitted() checks NaN only, so (mu,sigma) with n_=0 divides by 0.
        CHECK("(mu, sigma) ctor: var_of_mu()/var_of_sigma() are +Inf (known boundary)",
            std::isinf(nd.var_of_mu()) && std::isinf(nd.var_of_sigma()) &&
            std::isinf(nd.std_error_mu()) && std::isinf(nd.std_error_sigma()));
        CHECK("fit(vector) with 0 samples throws",
            throws_with([&] { Norm f; f.fit(std::vector<D>{}); }, "fit needs at least 2 samples"));
        CHECK("fit(vector) with 1 sample throws",
            throws_with([&] { Norm f; f.fit(std::vector<D>{7}); }, "fit needs at least 2 samples"));
        CHECK("fit(welford) with empty state throws", [&] {
            lib::math::welford<D> w; Norm f;
            return throws_with([&] { f.fit(w); }, "welford state is not usable for fitting"); }());
        CHECK("ctor from empty welford throws", [&] {
            lib::math::welford<D> w;
            return throws_with([&] { (void)Norm(w); }, "welford state is not usable for fitting"); }());
        CHECK("fit(welford) with zero variance throws", [&] {
            lib::math::welford<D> w; for (int i = 0; i < 5; ++i) w.incoming(D(4));
            Norm f; return throws_with([&] { f.fit(w); }, "welford state is not usable for fitting"); }());
        CHECK("fit(vector) with constant data throws",
            throws_with([&] { Norm f; f.fit(std::vector<D>(5, D(4))); }, "welford state is not usable for fitting"));
        CHECK("is_float_point concept accepts floating types only",
            lib::is_float_point<D> && lib::is_float_point<long double> && !lib::is_float_point<int>);
    }

    // ------------------------------------------------------------- 2 pdf / log_pdf
    section("2. pdf / log_pdf vs independent formula and hardcoded anchors");
    {
        Norm nd(kMu, kSd);
        CHECK("pdf(mu) hardcoded = 0.13298076013381089",
            near(nd.pdf(kMu), 0.13298076013381089, 1e-15));
        CHECK("pdf(mu) = 1/(sigma sqrt(2 pi))",
            near(nd.pdf(kMu), D(1) / (kSd * std::sqrt(D(2) * D(3.14159265358979323846))), 1e-14));
        CHECK("pdf(mu) == ref::pdf", near_l(nd.pdf(kMu), ref::pdf(2, 2, 3), 1e-15L));
        CHECK("log_pdf(1.25) hardcoded = -2.0488008218727824",
            near(nd.log_pdf(D(1.25)), -2.0488008218727824, 1e-15));
        CHECK("log_pdf(7.3) hardcoded = -3.578106377428338",
            near(nd.log_pdf(D(7.3)), -3.578106377428338, 1e-15));
        CHECK("log_pdf = -d^2/(2 s^2) - ln s - ln sqrt(2 pi)", [&] {
            for (D x : { D(-4), D(0), D(1.25), D(2), D(7.3), D(11) })
            {
                const D d = x - kMu;
                const D want = -0.5 * d * d / (kSd * kSd) - std::log(kSd)
                    - std::log(D(2.50662827463100050241));
                if (!near(nd.log_pdf(x), want, 1e-14)) return false;
            }
            return true; }());
        CHECK("log_pdf == ref::log_pdf over 60 grid points", [&] {
            for (int i = -30; i <= 30; ++i)
            {
                const long double x = 2.0L + 0.25L * i;
                if (!near_l(nd.log_pdf(static_cast<D>(x)), ref::log_pdf(x, 2, 3), 1e-14L)) return false;
            }
            return true; }());
        CHECK("exp(log_pdf(x)) == pdf(x)", [&] {
            for (D x : { D(-4), D(1.25), D(2), D(7.3), D(11) })
                if (!near(std::exp(nd.log_pdf(x)), nd.pdf(x), 1e-14)) return false;
            return true; }());
        CHECK("pdf == ref::pdf over 60 grid points", [&] {
            for (int i = -30; i <= 30; ++i)
            {
                const long double x = 2.0L + 0.25L * i;
                if (!near_l(nd.pdf(static_cast<D>(x)), ref::pdf(x, 2, 3), 1e-14L)) return false;
            }
            return true; }());
        CHECK("pdf symmetric around mu", [&] {
            for (D t : { D(0.5), D(1), D(3), D(7) })
                if (!near(nd.pdf(kMu + t), nd.pdf(kMu - t), 1e-15)) return false;
            return true; }());
        CHECK("pdf maximal at mu", [&] {
            const D p = nd.pdf(kMu);
            for (D t : { D(0.1), D(0.5), D(1), D(3) })
                if (!(p > nd.pdf(kMu + t) && p > nd.pdf(kMu - t))) return false;
            return true; }());
        CHECK("pdf decays monotonically for x > mu", [&] {
            D last = nd.pdf(kMu);
            for (D x = kMu + 0.5; x < 20; x += 0.5)
            {
                if (!(nd.pdf(x) < last)) return false;
                last = nd.pdf(x);
            }
            return true; }());
        CHECK("pdf(+/-Inf) == 0", nd.pdf(std::numeric_limits<D>::infinity()) == 0 &&
            nd.pdf(-std::numeric_limits<D>::infinity()) == 0);
        CHECK("log_pdf(+Inf) == -Inf", std::isinf(nd.log_pdf(std::numeric_limits<D>::infinity())) &&
            nd.log_pdf(std::numeric_limits<D>::infinity()) < 0);
        CHECK("pdf(NaN) is NaN", std::isnan(nd.pdf(std::numeric_limits<D>::quiet_NaN())));
    }

    // ------------------------------------------------------------- 3 cdf / complement
    section("3. cdf / cdf_complement vs erfc reference");
    {
        Norm nd(kMu, kSd);
        CHECK("cdf(mu) == 0.5 exactly", nd.cdf(kMu) == D(0.5));
        CHECK("cdf_complement(mu) == 0.5 exactly", nd.cdf_complement(kMu) == D(0.5));
        CHECK("cdf(0.0) hardcoded = 0.25249253754692291",
            near(nd.cdf(D(0)), 0.25249253754692291, 1e-15));
        CHECK("cdf(7.3) hardcoded = 0.96135796553720502",
            near(nd.cdf(D(7.3)), 0.96135796553720502, 1e-15));
        CHECK("cdf(-4.0) hardcoded = 0.022750131948179207",
            near(nd.cdf(D(-4)), 0.022750131948179207, 1e-15));
        CHECK("cdf(11.0) hardcoded = 0.99865010196836991",
            near(nd.cdf(D(11)), 0.99865010196836991, 1e-15));
        CHECK("cdf_complement(7.3) hardcoded = 0.038642034462794977",
            near(nd.cdf_complement(D(7.3)), 0.038642034462794977, 1e-15));
        CHECK("cdf_complement(-4.0) hardcoded = 0.97724986805182079",
            near(nd.cdf_complement(D(-4)), 0.97724986805182079, 1e-15));
        CHECK("cdf == ref::cdf over 121 grid points", [&] {
            for (int i = -60; i <= 60; ++i)
            {
                const long double x = 2.0L + 0.2L * i;
                if (!near_l(nd.cdf(static_cast<D>(x)), ref::cdf(x, 2, 3), 1e-14L)) return false;
            }
            return true; }());
        CHECK("cdf_complement == ref::sf over 121 grid points", [&] {
            for (int i = -60; i <= 60; ++i)
            {
                const long double x = 2.0L + 0.2L * i;
                if (!near_l(nd.cdf_complement(static_cast<D>(x)), ref::sf(x, 2, 3), 1e-14L)) return false;
            }
            return true; }());
        CHECK("cdf + cdf_complement == 1", [&] {
            for (int i = -60; i <= 60; ++i)
                if (!near(nd.cdf(kMu + D(0.2) * i) + nd.cdf_complement(kMu + D(0.2) * i), D(1), 1e-14))
                    return false;
            return true; }());
        CHECK("symmetry: cdf(mu+t) == cdf_complement(mu-t)", [&] {
            for (D t : { D(0.2), D(1), D(3), D(8) })
                if (!near(nd.cdf(kMu + t), nd.cdf_complement(kMu - t), 1e-15)) return false;
            return true; }());
        CHECK("cdf strictly increasing", [&] {
            D last = 0;
            for (int i = -30; i <= 30; ++i)
            {
                const D v = nd.cdf(kMu + D(0.2) * i);
                if (!(v > last && v >= 0 && v <= 1)) return false;
                last = v;
            }
            return true; }());
        CHECK("cdf(-Inf) == 0, cdf(+Inf) == 1",
            nd.cdf(-std::numeric_limits<D>::infinity()) == 0 &&
            nd.cdf(std::numeric_limits<D>::infinity()) == 1);
        CHECK("sf(-Inf) == 1, sf(+Inf) == 0",
            nd.cdf_complement(-std::numeric_limits<D>::infinity()) == 1 &&
            nd.cdf_complement(std::numeric_limits<D>::infinity()) == 0);
        CHECK("cdf(NaN) is NaN", std::isnan(nd.cdf(std::numeric_limits<D>::quiet_NaN())));
    }

    // ------------------------------------------------------------- 4 quantile
    section("4. quantile / inverse-cdf consistency");
    {
        Norm nd(kMu, kSd);
        CHECK("p = 0 throws", throws_with([&] { (void)nd.quantile(D(0)); }, "p must be in (0, 1)"));
        CHECK("p = 1 throws", throws_with([&] { (void)nd.quantile(D(1)); }, "p must be in (0, 1)"));
        CHECK("p < 0 throws", throws_with([&] { (void)nd.quantile(D(-0.1)); }, "p must be in (0, 1)"));
        CHECK("p > 1 throws", throws_with([&] { (void)nd.quantile(D(1.1)); }, "p must be in (0, 1)"));
        CHECK("p = NaN throws",
            throws_with([&] { (void)nd.quantile(std::numeric_limits<D>::quiet_NaN()); }, "p must be in (0, 1)"));
        CHECK("quantile(0.5) == mu", near(nd.quantile(D(0.5)), kMu, 1e-13));
        CHECK("quantile(0.975) hardcoded = 7.8798919536201627",
            near(nd.quantile(D(0.975)), 7.8798919536201627, 1e-13));
        CHECK("quantile(0.025) hardcoded = -3.8798919536201627",
            near(nd.quantile(D(0.025)), -3.8798919536201627, 1e-13));
        CHECK("quantile(0.37) hardcoded = 1.0044399606895503",
            near(nd.quantile(D(0.37)), 1.0044399606895503, 1e-13));
        CHECK("quantile(0.001) hardcoded = -7.2706969185034406",
            near(nd.quantile(D(0.001)), -7.2706969185034406, 1e-12));
        CHECK("quantile(0.999) hardcoded = 11.270696918503441",
            near(nd.quantile(D(0.999)), 11.270696918503441, 1e-12));
        CHECK("quantile(0.975) = mu + 1.959963984540054 * sigma",
            near(nd.quantile(D(0.975)), kMu + D(1.959963984540054) * kSd, 1e-7));
        CHECK("quantile == independent bisection reference for 9 p values", [&] {
            for (D p : { D(0.001), D(0.025), D(0.1), D(0.37), D(0.5), D(0.63), D(0.9), D(0.975), D(0.999) })
                if (!near_l(nd.quantile(p), ref::quantile(p, 2, 3), 1e-10L)) return false;
            return true; }());
        CHECK("cdf(quantile(p)) == p", [&] {
            for (D p : { D(0.001), D(0.025), D(0.1), D(0.37), D(0.5), D(0.63), D(0.9), D(0.975), D(0.999) })
                if (!near(nd.cdf(nd.quantile(p)), p, 1e-12)) return false;
            return true; }());
        CHECK("quantile strictly increasing", [&] {
            D last = -std::numeric_limits<D>::infinity();
            for (int i = 1; i < 100; ++i)
            {
                const D v = nd.quantile(D(i) / D(100));
                if (!(v > last)) return false;
                last = v;
            }
            return true; }());
        CHECK("symmetry: quantile(p) + quantile(1-p) == 2 mu", [&] {
            for (D p : { D(0.025), D(0.1), D(0.37), D(0.5) })
                if (!near(nd.quantile(p) + nd.quantile(D(1) - p), D(2) * kMu, 1e-11)) return false;
            return true; }());
        CHECK("far tail p = 1e-12 remains finite with cdf(q) approx p", [&] {
            const D q = nd.quantile(D(1e-12));
            return std::isfinite(q) && near(nd.cdf(q), D(1e-12), 1e-9); }());
        CHECK("far tail p = 1 - 1e-12 remains finite", [&] {
            const D q = nd.quantile(D(1) - D(1e-12));
            return std::isfinite(q) && nd.cdf(q) > D(0.999); }());
    }

    // ------------------------------------------------------------- 5 fitting
    section("5. fit(vector) / fit(welford) / ctor from welford");
    {
        Norm a; a.fit(kX5);
        CHECK("fit(vector): fitted_n() == 5", a.fitted_n() == 5);
        CHECK("fit(vector): mean == 3", a.get_mean() == D(3));
        CHECK("fit(vector): sigma == sqrt(2) (MLE (n-1)/n correction)",
            near(a.get_stddev(), std::sqrt(D(2)), 1e-14));
        CHECK("fit(vector): sigma^2 == 2", near(a.get_stddev() * a.get_stddev(), D(2), 1e-14));

        lib::math::welford<D> w; for (D v : kX5) w.incoming(v);
        Norm b; b.fit(w);
        CHECK("fit(welford): mean / sigma / n match fit(vector)",
            b.fitted_n() == 5 && b.get_mean() == D(3) && near(b.get_stddev(), std::sqrt(D(2)), 1e-14));
        CHECK("ctor from welford: mean / sigma / n match fit(vector)", [&] {
            Norm c(w);
            return c.fitted_n() == 5 && c.get_mean() == D(3) &&
                near(c.get_stddev(), std::sqrt(D(2)), 1e-14); }());
        CHECK("welford set_diff merge then fit == full fit", [&] {
            lib::math::welford<D> w1, w2;
            for (size_t i = 0; i < 2; ++i) w1.incoming(kX5[i]);
            for (size_t i = 2; i < kX5.size(); ++i) w2.incoming(kX5[i]);
            w1.set_diff(w2);
            Norm c; c.fit(w1);
            return c.fitted_n() == 5 && c.get_mean() == D(3) &&
                near(c.get_stddev(), std::sqrt(D(2)), 1e-14); }());
        CHECK("fit() on a (mu,sigma)-constructed object replaces parameters", [&] {
            Norm c(100, 100); c.fit(kX5);
            return c.fitted_n() == 5 && c.get_mean() == D(3) &&
                near(c.get_stddev(), std::sqrt(D(2)), 1e-14); }());
        CHECK("repeated fit overwrites the old state", [&] {
            Norm c; c.fit(kX5);
            const std::vector<D> other{ 10, 12, 14, 16, 18, 20 };
            c.fit(other);
            // unbiased variance = 14, MLE variance = 14 * (n-1)/n = 70/6
            return c.fitted_n() == 6 && c.get_mean() == D(15) &&
                near(c.get_stddev() * c.get_stddev(), D(70) / D(6), 1e-13); }());
        CHECK("fitted pdf(mu) = 1/(sigma sqrt(2 pi))",
            near(a.pdf(a.get_mean()), D(1) / (a.get_stddev() * std::sqrt(D(2) * D(3.14159265358979323846))), 1e-14));
        CHECK("fitted cdf(mu) == 0.5", a.cdf(a.get_mean()) == D(0.5));
        CHECK("fitted quantile(0.5) == mu", near(a.quantile(D(0.5)), a.get_mean(), 1e-13));

        // Large random data: fit must reproduce the naive two-pass MLE.
        lib::gen_xoshiro256pp<uint64_t> r(999);
        Norm gen(5, 2);
        auto data = gen.sample(r, 20000);
        long double sm = 0;
        for (D v : data) sm += static_cast<long double>(v);
        const long double m = sm / data.size();
        long double ss = 0;
        for (D v : data) ss += (static_cast<long double>(v) - m) * (static_cast<long double>(v) - m);
        const long double sd = std::sqrt(ss / static_cast<long double>(data.size()));
        Norm f; f.fit(data);
        CHECK("fit on 20000 generated samples: n / mean / sigma vs naive two-pass MLE",
            f.fitted_n() == 20000 && near_l(f.get_mean(), m, 1e-13L) && near_l(f.get_stddev(), sd, 1e-12L));
    }

    // ------------------------------------------------------------- 6 likelihood / score / ic
    section("6. log_likelihood / score / aic / bic / variance");
    {
        Norm nd(kMu, kSd);
        CHECK("log_likelihood(x5 | N(2,3)) hardcoded = -10.921087442697245",
            near(nd.log_likelihood(kX5), -10.921087442697245, 1e-14));
        CHECK("aic(x5) hardcoded = 25.842174885394491",
            near(nd.aic(kX5), 25.842174885394491, 1e-14));
        CHECK("bic(x5) hardcoded = 25.061050710262692",
            near(nd.bic(kX5), 25.061050710262692, 1e-14));
        CHECK("log_likelihood == sum of log_pdf", [&] {
            D s = 0; for (D v : kX5) s += nd.log_pdf(v);
            return near(s, nd.log_likelihood(kX5), 1e-14); }());
        CHECK("log_likelihood == independent ref sum",
            near_l(nd.log_likelihood(kX5), [&] {
                long double s = 0; for (D v : kX5) s += ref::log_pdf(v, 2, 3); return s; }(), 1e-13L));
        CHECK("aic = 2*2 - 2*ll (two parameters)", near(nd.aic(kX5), D(4) - D(2) * nd.log_likelihood(kX5), 1e-14));
        CHECK("bic = 2 ln(n) - 2*ll", near(nd.bic(kX5), D(2) * std::log(D(kX5.size())) - D(2) * nd.log_likelihood(kX5), 1e-14));
        CHECK("empty sample: log_likelihood == 0, aic == 4", [&] {
            const std::vector<D> e;
            return nd.log_likelihood(e) == 0 && near(nd.aic(e), D(4), 1e-14); }());
        CHECK("empty sample: bic == -Inf (ln 0)", [&] {
            const std::vector<D> e;
            const D v = nd.bic(e);
            return std::isinf(v) && v < 0; }());

        D dmu = 99, dsig = 99;
        nd.score(kX5, dmu, dsig);
        CHECK("score d_mu = sum(x-mu)/sigma^2 = 5/9",
            near(dmu, D(5) / D(9), 1e-14));
        CHECK("score d_sigma = sum(x-mu)^2/sigma^3 - n/sigma = -10/9",
            near(dsig, D(-10) / D(9), 1e-14));
        CHECK("score == independent formula", [&] {
            D s1 = 0, s2 = 0;
            for (D v : kX5) { const D d = v - kMu; s1 += d; s2 += d * d; }
            return near(dmu, s1 / (kSd * kSd), 1e-14) &&
                near(dsig, s2 / (kSd * kSd * kSd) - D(kX5.size()) / kSd, 1e-14); }());

        Norm f; f.fit(kX5);
        CHECK("fitted log_likelihood hardcoded = -8.827560617423227",
            near(f.log_likelihood(kX5), -8.827560617423227, 1e-14));
        CHECK("fitted aic hardcoded = 21.655121234846454",
            near(f.aic(kX5), 21.655121234846454, 1e-14));
        CHECK("fitted bic hardcoded = 20.873997059714655",
            near(f.bic(kX5), 20.873997059714655, 1e-14));
        CHECK("score vanishes at the MLE", [&] {
            D a = 99, b = 99; f.score(kX5, a, b);
            return std::fabs(a) < 1e-12 && std::fabs(b) < 1e-12; }());
        CHECK("var_of_mu = sigma^2/n = 0.4", near(f.var_of_mu(), D(0.4), 1e-14));
        CHECK("var_of_sigma = sigma^2/(2n) = 0.2", near(f.var_of_sigma(), D(0.2), 1e-14));
        CHECK("var_of_mu == sigma^2/fitted_n",
            near(f.var_of_mu(), f.get_stddev() * f.get_stddev() / D(f.fitted_n()), 1e-14));
        CHECK("var_of_sigma == sigma^2/(2*fitted_n)",
            near(f.var_of_sigma(), f.get_stddev() * f.get_stddev() / (D(2) * D(f.fitted_n())), 1e-14));
        CHECK("std_error_mu = sqrt(var_of_mu) = 0.63245553203367587",
            near(f.std_error_mu(), 0.63245553203367587, 1e-14));
        CHECK("std_error_sigma = sqrt(var_of_sigma) = 0.44721359549995794",
            near(f.std_error_sigma(), 0.44721359549995794, 1e-14));
        CHECK("fitted log_likelihood == independent ref sum",
            near_l(f.log_likelihood(kX5), [&] {
                long double s = 0; for (D v : kX5) s += ref::log_pdf(v, 3, std::sqrt(2.0L)); return s; }(), 1e-13L));
        CHECK("(mu,sigma) ctor: log_likelihood still computable (ensure_fitted checks NaN only)",
            near(nd.log_likelihood(kX5), -10.921087442697245, 1e-14));
    }

    // ------------------------------------------------------------- 7 Box-Muller
    section("7. Box-Muller sampling vs independent reference");
    {
        Norm nd(kMu, kSd);
        lib::gen_xoshiro256pp<uint64_t> r(kSeed);
        const std::vector<D> anchors{
            -4.2339394389289582, 1.1898696437459650, 1.1615172219383632,
             3.4555515144264583, 1.8063688744061349, 3.1013829954911212,
             0.67053530032910813, 2.7425745530491142
        };
        bool anchors_ok = true;
        for (size_t i = 0; i < anchors.size(); ++i)
            if (!near(nd.sample(r), anchors[i], 1e-14)) anchors_ok = false;
        CHECK("first 8 samples of seed 20241218 match hardcoded anchors", anchors_ok);

        lib::gen_xoshiro256pp<uint64_t> a(kSeed), b(kSeed);
        bool strict_ok = true;
        for (int i = 0; i < 100000; ++i)
        {
            const D lib_v = nd.sample(a);
            const D ref_v = ref::sample_double(b, kMu, kSd);
            if (std::bit_cast<uint64_t>(lib_v) != std::bit_cast<uint64_t>(ref_v))
            {
                std::cout << "    (bit mismatch at draw " << i << ": " << std::setprecision(17)
                    << lib_v << " vs " << ref_v << ")\n";
                strict_ok = false; break;
            }
        }
        CHECK("100000 draws bit-identical to exact documented-formula replay", strict_ok);

        ref::rng rr(kSeed);
        lib::gen_xoshiro256pp<uint64_t> ld_rng(kSeed);  // fresh: a already consumed 100000 draws
        bool ld_ok = true;
        for (int i = 0; i < 10000; ++i)
        {
            const long double v = ref::box_muller(rr, 2.0L, 3.0L);
            const D got = nd.sample(ld_rng);
            if (!near_l(got, v, 1e-12L)) { ld_ok = false; break; }
        }
        CHECK("10000 draws agree with long-double independent reference", ld_ok);

        lib::gen_xoshiro256pp<uint64_t> s1(kSeed), s2(kSeed);
        auto many = nd.sample(s1, 5000);
        std::vector<D> one_by_one; one_by_one.reserve(5000);
        for (int i = 0; i < 5000; ++i) one_by_one.push_back(nd.sample(s2));
        CHECK("sample(rng, n) size", many.size() == 5000);
        CHECK("sample(rng, n) == n single sample() calls (bit-identical)", bit_equal(many, one_by_one));
        CHECK("sample(rng, n) and single sample() leave rng in the same state",
            s1.state() == s2.state() && s1.get_number() == s2.get_number());

        lib::gen_xoshiro256pp<uint64_t> z(kSeed);
        const uint64_t before = z.state();
        auto zero = nd.sample(z, 0);
        CHECK("sample(rng, 0) is empty and consumes no uniforms",
            zero.empty() && z.state() == before);

        lib::gen_xoshiro256pp<uint64_t> p(kSeed), q(kSeed + 1);
        CHECK("different seed gives a different stream", nd.sample(p) != nd.sample(q));
        CHECK("all generated samples are finite", [&] {
            lib::gen_xoshiro256pp<uint64_t> g(kSeed);
            for (int i = 0; i < 100000; ++i) if (!std::isfinite(nd.sample(g))) return false;
            return true; }());
        CHECK("normal_model::sample uses U, distribution::sample uses 1-U (design difference)", [&] {
            lib::math::normal_model<D> m(kMu, kSd);
            lib::gen_xoshiro256pp<uint64_t> g1(kSeed), g2(kSeed);
            return nd.sample(g1) != m.sample(g2); }());
        CHECK("N(0,1) sample equals the ref z value", [&] {
            Norm unit(0, 1);
            lib::gen_xoshiro256pp<uint64_t> g(kSeed);
            ref::rng rr2(kSeed);
            const long double u1 = 1.0L - rr2.u01(), u2 = rr2.u01();
            const long double z = std::sqrt(-2.0L * std::log(u1)) * std::cos(2.0L * ref::PI * u2);
            return near_l(unit.sample(g), z, 1e-12L); }());
    }

    // ------------------------------------------------------------- 8 statistical correctness
    section("8. statistical correctness / determinism / affine invariance");
    {
        Norm nd(kMu, kSd);
        lib::gen_xoshiro256pp<uint64_t> r(kSeed);
        auto v = nd.sample(r, 200000);
        std::cout << "    (N=200000: mean=" << mean_of(v) << ", var=" << var_of(v) << ")\n";
        CHECK("sample size", v.size() == 200000);
        CHECK("sample mean approx mu (|err| < 0.03)", std::fabs(mean_of(v) - kMu) < 0.03);
        CHECK("sample variance approx sigma^2 (|err| < 0.15)", std::fabs(var_of(v) - D(9)) < 0.15);
        CHECK("empirical P(X <= mu) approx 0.5", [&] {
            const double f = std::count_if(v.begin(), v.end(), [](D x) { return x <= 2.0; }) / double(v.size());
            return std::fabs(f - 0.5) < 0.01; }());
        CHECK("empirical P(X <= mu + sigma) approx Phi(1)", [&] {
            const double f = std::count_if(v.begin(), v.end(), [](D x) { return x <= 5.0; }) / double(v.size());
            return std::fabs(f - 0.84134474606854293) < 0.01; }());
        CHECK("same seed yields a bit-identical vector", [&] {
            lib::gen_xoshiro256pp<uint64_t> g(kSeed);
            return bit_equal(v, nd.sample(g, 200000)); }());
        CHECK("different seed yields a different vector", [&] {
            lib::gen_xoshiro256pp<uint64_t> g(kSeed + 7);
            return !bit_equal(v, nd.sample(g, 200000)); }());

        Norm shifted(7, 3), scaled(2, 6);
        lib::gen_xoshiro256pp<uint64_t> g1(kSeed), g2(kSeed), g3(kSeed);
        const D s0 = nd.sample(g1), s1 = shifted.sample(g2), s2 = scaled.sample(g3);
        CHECK("location: N(mu+5, sigma) = N(mu, sigma) + 5", near(s1, s0 + D(5), 1e-12));
        CHECK("scale: N(mu, 2 sigma) = mu + 2 (X - mu)", near(s2, kMu + D(2) * (s0 - kMu), 1e-12));
        CHECK("affine invariance across 10000 draws", [&] {
            lib::gen_xoshiro256pp<uint64_t> a(kSeed), b(kSeed);
            for (int i = 0; i < 10000; ++i)
            {
                const D x = nd.sample(a), y = shifted.sample(b);
                if (!near(y, x + D(5), 1e-11)) return false;
            }
            return true; }());
    }

    // ------------------------------------------------------------- 9 template types
    section("9. template instantiation across floating types");
    {
        lib::math::normal_distribution<float> f(2.0f, 3.0f);
        lib::math::normal_distribution<double> d(2.0, 3.0);
        lib::math::normal_distribution<long double> l(2.0L, 3.0L);
        CHECK("float: get_mean / get_stddev", f.get_mean() == 2.0f && f.get_stddev() == 3.0f);
        CHECK("double: get_mean / get_stddev", d.get_mean() == 2.0 && d.get_stddev() == 3.0);
        CHECK("long double: get_mean / get_stddev", l.get_mean() == 2.0L && l.get_stddev() == 3.0L);
        CHECK("float: pdf(mu) / cdf(mu)",
            near(f.pdf(2.0f), 0.13298076f, 1e-6f) && std::fabs(f.cdf(2.0f) - 0.5f) < 1e-6f);
        CHECK("long double: pdf(mu) / cdf(mu)",
            near_l(l.pdf(2.0L), 0.13298076013381089L, 1e-16L) && l.cdf(2.0L) == 0.5L);
        CHECK("all three: quantile(0.975) approx 7.87989195362",
            near(static_cast<D>(f.quantile(0.975f)), 7.87989195362, 1e-5) &&
            near(d.quantile(0.975), 7.87989195362, 1e-10) &&
            near_l(l.quantile(0.975L), 7.8798919536201627L, 1e-12L));
        CHECK("all three: sample(rng) is finite", [&] {
            lib::gen_xoshiro256pp<uint64_t> r(kSeed);
            return std::isfinite(f.sample(r)) && std::isfinite(d.sample(r)) && std::isfinite(l.sample(r)); }());
        CHECK("all three: fit(vector) reaches the MLE", [&] {
            std::vector<float> xf{ 1,2,3,4,5 };
            std::vector<double> xd{ 1,2,3,4,5 };
            std::vector<long double> xl{ 1,2,3,4,5 };
            f.fit(xf); d.fit(xd); l.fit(xl);
            return f.fitted_n() == 5 && d.fitted_n() == 5 && l.fitted_n() == 5 &&
                near(f.get_stddev(), std::sqrt(2.0f), 1e-6f) &&
                near(d.get_stddev(), std::sqrt(D(2)), 1e-14) &&
                near_l(l.get_stddev(), std::sqrt(2.0L), 1e-15L); }());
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
// Test results:
/*

--- 1. construction / validation / unfitted state ---
  [PASS] default ctor: fitted_n() == 0
  [PASS] (mu, sigma) ctor: get_mean()
  [PASS] (mu, sigma) ctor: get_stddev()
  [PASS] (mu, sigma) ctor: fitted_n() == 0
  [PASS] sigma = 0 throws
  [PASS] sigma < 0 throws
  [PASS] sigma = NaN throws
  [PASS] mu = NaN throws
  [PASS] sigma = +Inf is accepted (init rejects only NaN / <= 0)
  [PASS] unfitted: log_likelihood throws logic_error
  [PASS] unfitted: score throws logic_error
  [PASS] unfitted: var_of_mu throws logic_error
  [PASS] unfitted: std_error_sigma throws logic_error
  [PASS] unfitted: aic / bic throw logic_error
  [PASS] unfitted: sample(rng) throws logic_error
  [PASS] unfitted: quantile(invalid p) throws invalid_argument BEFORE get_mean
  [PASS] (mu, sigma) ctor: var_of_mu()/var_of_sigma() are +Inf (known boundary)
  [PASS] fit(vector) with 0 samples throws
  [PASS] fit(vector) with 1 sample throws
  [PASS] fit(welford) with empty state throws
  [PASS] ctor from empty welford throws
  [PASS] fit(welford) with zero variance throws
  [PASS] fit(vector) with constant data throws
  [PASS] is_float_point concept accepts floating types only

--- 2. pdf / log_pdf vs independent formula and hardcoded anchors ---
  [PASS] pdf(mu) hardcoded = 0.13298076013381089
  [PASS] pdf(mu) = 1/(sigma sqrt(2 pi))
  [PASS] pdf(mu) == ref::pdf
  [PASS] log_pdf(1.25) hardcoded = -2.0488008218727824
  [PASS] log_pdf(7.3) hardcoded = -3.578106377428338
  [PASS] log_pdf = -d^2/(2 s^2) - ln s - ln sqrt(2 pi)
  [PASS] log_pdf == ref::log_pdf over 60 grid points
  [PASS] exp(log_pdf(x)) == pdf(x)
  [PASS] pdf == ref::pdf over 60 grid points
  [PASS] pdf symmetric around mu
  [PASS] pdf maximal at mu
  [PASS] pdf decays monotonically for x > mu
  [PASS] pdf(+/-Inf) == 0
  [PASS] log_pdf(+Inf) == -Inf
  [PASS] pdf(NaN) is NaN

--- 3. cdf / cdf_complement vs erfc reference ---
  [PASS] cdf(mu) == 0.5 exactly
  [PASS] cdf_complement(mu) == 0.5 exactly
  [PASS] cdf(0.0) hardcoded = 0.25249253754692291
  [PASS] cdf(7.3) hardcoded = 0.96135796553720502
  [PASS] cdf(-4.0) hardcoded = 0.022750131948179207
  [PASS] cdf(11.0) hardcoded = 0.99865010196836991
  [PASS] cdf_complement(7.3) hardcoded = 0.038642034462794977
  [PASS] cdf_complement(-4.0) hardcoded = 0.97724986805182079
  [PASS] cdf == ref::cdf over 121 grid points
  [PASS] cdf_complement == ref::sf over 121 grid points
  [PASS] cdf + cdf_complement == 1
  [PASS] symmetry: cdf(mu+t) == cdf_complement(mu-t)
  [PASS] cdf strictly increasing
  [PASS] cdf(-Inf) == 0, cdf(+Inf) == 1
  [PASS] sf(-Inf) == 1, sf(+Inf) == 0
  [PASS] cdf(NaN) is NaN

--- 4. quantile / inverse-cdf consistency ---
  [PASS] p = 0 throws
  [PASS] p = 1 throws
  [PASS] p < 0 throws
  [PASS] p > 1 throws
  [PASS] p = NaN throws
  [PASS] quantile(0.5) == mu
  [PASS] quantile(0.975) hardcoded = 7.8798919536201627
  [PASS] quantile(0.025) hardcoded = -3.8798919536201627
  [PASS] quantile(0.37) hardcoded = 1.0044399606895503
  [PASS] quantile(0.001) hardcoded = -7.2706969185034406
  [PASS] quantile(0.999) hardcoded = 11.270696918503441
  [PASS] quantile(0.975) = mu + 1.959963984540054 * sigma
  [PASS] quantile == independent bisection reference for 9 p values
  [PASS] cdf(quantile(p)) == p
  [PASS] quantile strictly increasing
  [PASS] symmetry: quantile(p) + quantile(1-p) == 2 mu
  [PASS] far tail p = 1e-12 remains finite with cdf(q) approx p
  [PASS] far tail p = 1 - 1e-12 remains finite

--- 5. fit(vector) / fit(welford) / ctor from welford ---
  [PASS] fit(vector): fitted_n() == 5
  [PASS] fit(vector): mean == 3
  [PASS] fit(vector): sigma == sqrt(2) (MLE (n-1)/n correction)
  [PASS] fit(vector): sigma^2 == 2
  [PASS] fit(welford): mean / sigma / n match fit(vector)
  [PASS] ctor from welford: mean / sigma / n match fit(vector)
  [PASS] welford set_diff merge then fit == full fit
  [PASS] fit() on a (mu,sigma)-constructed object replaces parameters
  [PASS] repeated fit overwrites the old state
  [PASS] fitted pdf(mu) = 1/(sigma sqrt(2 pi))
  [PASS] fitted cdf(mu) == 0.5
  [PASS] fitted quantile(0.5) == mu
  [PASS] fit on 20000 generated samples: n / mean / sigma vs naive two-pass MLE

--- 6. log_likelihood / score / aic / bic / variance ---
  [PASS] log_likelihood(x5 | N(2,3)) hardcoded = -10.921087442697245
  [PASS] aic(x5) hardcoded = 25.842174885394491
  [PASS] bic(x5) hardcoded = 25.061050710262692
  [PASS] log_likelihood == sum of log_pdf
  [PASS] log_likelihood == independent ref sum
  [PASS] aic = 2*2 - 2*ll (two parameters)
  [PASS] bic = 2 ln(n) - 2*ll
  [PASS] empty sample: log_likelihood == 0, aic == 4
  [PASS] empty sample: bic == -Inf (ln 0)
  [PASS] score d_mu = sum(x-mu)/sigma^2 = 5/9
  [PASS] score d_sigma = sum(x-mu)^2/sigma^3 - n/sigma = -10/9
  [PASS] score == independent formula
  [PASS] fitted log_likelihood hardcoded = -8.827560617423227
  [PASS] fitted aic hardcoded = 21.655121234846454
  [PASS] fitted bic hardcoded = 20.873997059714655
  [PASS] score vanishes at the MLE
  [PASS] var_of_mu = sigma^2/n = 0.4
  [PASS] var_of_sigma = sigma^2/(2n) = 0.2
  [PASS] var_of_mu == sigma^2/fitted_n
  [PASS] var_of_sigma == sigma^2/(2*fitted_n)
  [PASS] std_error_mu = sqrt(var_of_mu) = 0.63245553203367587
  [PASS] std_error_sigma = sqrt(var_of_sigma) = 0.44721359549995794
  [PASS] fitted log_likelihood == independent ref sum
  [PASS] (mu,sigma) ctor: log_likelihood still computable (ensure_fitted checks NaN only)

--- 7. Box-Muller sampling vs independent reference ---
  [PASS] first 8 samples of seed 20241218 match hardcoded anchors
  [PASS] 100000 draws bit-identical to exact documented-formula replay
  [PASS] 10000 draws agree with long-double independent reference
  [PASS] sample(rng, n) size
  [PASS] sample(rng, n) == n single sample() calls (bit-identical)
  [PASS] sample(rng, n) and single sample() leave rng in the same state
  [PASS] sample(rng, 0) is empty and consumes no uniforms
  [PASS] different seed gives a different stream
  [PASS] all generated samples are finite
  [PASS] normal_model::sample uses U, distribution::sample uses 1-U (design difference)
  [PASS] N(0,1) sample equals the ref z value

--- 8. statistical correctness / determinism / affine invariance ---
    (N=200000: mean=1.99587, var=9.03649)
  [PASS] sample size
  [PASS] sample mean approx mu (|err| < 0.03)
  [PASS] sample variance approx sigma^2 (|err| < 0.15)
  [PASS] empirical P(X <= mu) approx 0.5
  [PASS] empirical P(X <= mu + sigma) approx Phi(1)
  [PASS] same seed yields a bit-identical vector
  [PASS] different seed yields a different vector
  [PASS] location: N(mu+5, sigma) = N(mu, sigma) + 5
  [PASS] scale: N(mu, 2 sigma) = mu + 2 (X - mu)
  [PASS] affine invariance across 10000 draws

--- 9. template instantiation across floating types ---
  [PASS] float: get_mean / get_stddev
  [PASS] double: get_mean / get_stddev
  [PASS] long double: get_mean / get_stddev
  [PASS] float: pdf(mu) / cdf(mu)
  [PASS] long double: pdf(mu) / cdf(mu)
  [PASS] all three: quantile(0.975) approx 7.87989195362
  [PASS] all three: sample(rng) is finite
  [PASS] all three: fit(vector) reaches the MLE

==========================================================
 Summary: 139 / 139 passed  ALL GREEN
==========================================================
*/
