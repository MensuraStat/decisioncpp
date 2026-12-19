#include "stat/normal_model.h"
#include "stat/normal.h"          // section 7: layer-boundary comparison only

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
using Model = lib::math::normal_model<D>;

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
// Independent reference. NOTHING here calls lib::math::normal_model.
//
//   SplitMix64 seeding + xoshiro256pp rewritten from the algorithm spec.
//   Welford-equivalent two-pass MLE:  var_mle = (1/n) sum (x - mean)^2.
//   Box-Muller with the MODEL-layer convention: U1 = uniform01()  (NOT 1-U),
//   Z = sqrt(-2 ln U1) cos(2 pi U2),  X = mean + stddev * Z.
//
// Hardcoded anchors below were produced by this reference and pinned as literals.
// -----------------------------------------------------------------------------
namespace ref
{
    static const long double PI = 3.14159265358979323846264338327950288L;
    static const double PI_D = 3.14159265358979323846;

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

    struct mle
    {
        long double mean, var_unbiased, var_mle, sigma;
    };
    static mle fit(const std::vector<long double>& x)
    {
        long double sm = 0;
        for (long double v : x) sm += v;
        const long double m = sm / static_cast<long double>(x.size());
        long double ss = 0;
        for (long double v : x) ss += (v - m) * (v - m);
        const long double n = static_cast<long double>(x.size());
        const long double vu = ss / (n - 1);
        const long double vm = ss / n;
        return mle{ m, vu, vm, std::sqrt(vm) };
    }

    // Model-layer Box-Muller, long double, U1 = U.
    static long double box_muller(rng& r, long double mu, long double sd)
    {
        const long double u1 = r.u01();
        const long double u2 = r.u01();
        const long double z = std::sqrt(-2.0L * std::log(u1)) * std::cos(2.0L * PI * u2);
        return z * sd + mu;
    }

    // Exact double-precision replay of the documented formula, for the strict
    // bit-for-bit anchor. No while loop is needed: uniform01() never yields 0.
    static D sample_double(lib::gen_xoshiro256pp<uint64_t>& r, D mu, D sd)
    {
        const D u1 = static_cast<D>(r.uniform01());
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

static const uint64_t kSeed = 20241218ULL;
static const std::vector<D> kX5{ 1, 2, 3, 4, 5 };
static const std::vector<D> kOther{ 10, 12, 14, 16, 18, 20 };

// =============================================================================
int main()
{
    section("1. construction / validation / unfitted state");
    {
        Model def;
        CHECK("default ctor: fitted_n() == 0", def.fitted_n() == 0);
        CHECK("default ctor: get_mean throws logic_error",
            throws_with([&] { (void)def.get_mean(); }, "normal_model is not initialized"));
        CHECK("default ctor: get_stddev throws logic_error",
            throws_with([&] { (void)def.get_stddev(); }, "normal_model is not initialized"));
        CHECK("default ctor: ensure_fitted throws logic_error",
            throws_with([&] { def.ensure_fitted(); }, "normal_model is not initialized"));
        CHECK("default ctor: sample(rng) throws logic_error", [&] {
            lib::gen_xoshiro256pp<uint64_t> r(kSeed);
            return throws_with([&] { (void)def.sample(r); }, "normal_model is not initialized"); }());
        CHECK("default ctor: sample(rng, n) throws logic_error", [&] {
            lib::gen_xoshiro256pp<uint64_t> r(kSeed);
            return throws_with([&] { (void)def.sample(r, 3); }, "normal_model is not initialized"); }());
        CHECK("error message is exactly 'normal_model is not initialized'", [&] {
            try { def.ensure_fitted(); return false; }
            catch (const std::logic_error& e) { return std::string(e.what()) == "normal_model is not initialized"; } }());

        CHECK("sigma = 0 throws",
            throws_with([] { (void)Model(1, 0); }, "stddev must be positive and finite"));
        CHECK("sigma < 0 throws",
            throws_with([] { (void)Model(1, -2); }, "stddev must be positive and finite"));
        CHECK("sigma = NaN throws",
            throws_with([] { (void)Model(1, std::numeric_limits<D>::quiet_NaN()); }, "stddev must be positive and finite"));
        CHECK("mu = NaN throws",
            throws_with([] { (void)Model(std::numeric_limits<D>::quiet_NaN(), 1); }, "mean must not be NaN"));
        CHECK("sigma = +Inf is accepted (init rejects only NaN / <= 0)", [&] {
            Model a(2, std::numeric_limits<D>::infinity());
            return std::isinf(a.get_stddev()) && a.get_mean() == D(2); }());
        CHECK("mu = +Inf is accepted (init rejects NaN only)", [&] {
            Model a(std::numeric_limits<D>::infinity(), 2);
            return std::isinf(a.get_mean()) && a.get_stddev() == D(2); }());

        Model ab(2, 3), abn(2, 3, 7);
        CHECK("ctor(a,b): fitted_n() == 0", ab.fitted_n() == 0);
        CHECK("ctor(a,b): get_mean / get_stddev", ab.get_mean() == D(2) && ab.get_stddev() == D(3));
        CHECK("ctor(a,b,n): fitted_n() == n", abn.fitted_n() == 7);
        CHECK("ctor(a,b,n): get_mean / get_stddev", abn.get_mean() == D(2) && abn.get_stddev() == D(3));
        CHECK("ctor(a,b,0) equals ctor(a,b)", [&] {
            Model c(2, 3, 0);
            return c.fitted_n() == ab.fitted_n() && c.get_mean() == ab.get_mean() &&
                c.get_stddev() == ab.get_stddev(); }());
        CHECK("ensure_fitted checks NaN only, so n=0 still allows sampling", [&] {
            lib::gen_xoshiro256pp<uint64_t> r(kSeed);
            return std::isfinite(ab.sample(r)); }());
        CHECK("is_float_point concept accepts floating types only",
            lib::is_float_point<D> && lib::is_float_point<long double> && !lib::is_float_point<int>);
    }

    // ------------------------------------------------------------- 2 fit(vector)
    section("2. fit(vector): MLE anchors");
    {
        Model f; f.fit(kX5);
        CHECK("fitted_n() == 5", f.fitted_n() == 5);
        CHECK("mean == 3", f.get_mean() == D(3));
        CHECK("sigma == sqrt(2) (MLE (n-1)/n correction)",
            near(f.get_stddev(), std::sqrt(D(2)), 1e-14));
        CHECK("sigma hardcoded = 1.4142135623730951",
            near(f.get_stddev(), 1.4142135623730951, 1e-15));
        CHECK("sigma^2 == 2", near(f.get_stddev() * f.get_stddev(), D(2), 1e-14));
        CHECK("unbiased variance would be 2.5 (rejected by MLE)",
            near(var_of(kX5), D(2.5), 1e-14) &&
            std::fabs(f.get_stddev() * f.get_stddev() - var_of(kX5)) > D(0.1));
        CHECK("fit matches independent two-pass MLE", [&] {
            std::vector<long double> x(kX5.begin(), kX5.end());
            const auto r = ref::fit(x);
            return near_l(f.get_mean(), r.mean, 1e-15L) &&
                near_l(f.get_stddev(), r.sigma, 1e-15L); }());
        CHECK("independent reference reports var_unbiased=2.5, var_mle=2", [&] {
            std::vector<long double> x(kX5.begin(), kX5.end());
            const auto r = ref::fit(x);
            return near_l(r.var_unbiased, 2.5L, 1e-15L) && near_l(r.var_mle, 2.0L, 1e-15L); }());
        CHECK("fit(other): n / mean / sigma vs hardcoded MLE", [&] {
            Model g; g.fit(kOther);
            // unbiased var = 14, MLE var = 14*5/6 = 70/6
            return g.fitted_n() == 6 && g.get_mean() == D(15) &&
                near(g.get_stddev() * g.get_stddev(), D(70) / D(6), 1e-13) &&
                near(g.get_stddev(), 3.4156502553198661, 1e-13); }());
        CHECK("fit(other) matches independent two-pass MLE", [&] {
            Model g; g.fit(kOther);
            std::vector<long double> y(kOther.begin(), kOther.end());
            const auto r = ref::fit(y);
            return near_l(g.get_mean(), r.mean, 1e-15L) &&
                near_l(g.get_stddev(), r.sigma, 1e-14L); }());
        CHECK("fit on 20000 generated samples vs naive two-pass MLE", [&] {
            lib::gen_xoshiro256pp<uint64_t> r(999);
            Model gen(5, 2);
            auto data = gen.sample(r, 20000);
            std::vector<long double> x(data.begin(), data.end());
            const auto e = ref::fit(x);
            Model h; h.fit(data);
            return h.fitted_n() == 20000 && near_l(h.get_mean(), e.mean, 1e-13L) &&
                near_l(h.get_stddev(), e.sigma, 1e-12L); }());

        CHECK("fit(vector) with 0 samples throws",
            throws_with([] { Model f; f.fit(std::vector<D>{}); }, "fit needs at least 2 samples"));
        CHECK("fit(vector) with 1 sample throws",
            throws_with([] { Model f; f.fit(std::vector<D>{7}); }, "fit needs at least 2 samples"));
        CHECK("fit(vector) with constant data throws",
            throws_with([] { Model f; f.fit(std::vector<D>(5, D(4))); }, "welford state is not usable for fitting"));
        // NaN is rejected one layer BELOW normal_model, by welford's
        // check_isinf_or_isnan guard (runtime_error, "Abnormal result (NaN)").
        CHECK("fit(vector) with NaN data throws welford's runtime_error", [&] {
            std::vector<D> x{ 1, 2, std::numeric_limits<D>::quiet_NaN(), 4, 5 };
            Model f;
            try { f.fit(x); return false; }
            catch (const std::runtime_error& e) {
                return std::string(e.what()).find("Abnormal result") != std::string::npos;
            } }());
    }

    // ------------------------------------------------------------- 3 fit(welford)
    section("3. fit(welford): count_of branch / merge / rejection paths");
    {
        lib::math::welford<D> w; for (D v : kX5) w.incoming(v);
        Model f; f.fit(w);
        CHECK("fit(welford): n / mean / sigma match fit(vector)",
            f.fitted_n() == 5 && f.get_mean() == D(3) && near(f.get_stddev(), std::sqrt(D(2)), 1e-14));
        CHECK("count_of uses welford::count_result()", w.count_result() == 5 && f.fitted_n() == 5);

        CHECK("welford set_diff merge then fit == full fit", [&] {
            lib::math::welford<D> w1, w2;
            for (size_t i = 0; i < 2; ++i) w1.incoming(kX5[i]);
            for (size_t i = 2; i < kX5.size(); ++i) w2.incoming(kX5[i]);
            w1.set_diff(w2);
            Model g; g.fit(w1);
            return g.fitted_n() == 5 && g.get_mean() == D(3) &&
                near(g.get_stddev(), std::sqrt(D(2)), 1e-14); }());
        CHECK("fit(welford) with empty state throws", [&] {
            lib::math::welford<D> e; Model f;
            return throws_with([&] { f.fit(e); }, "welford state is not usable for fitting"); }());
        CHECK("fit(welford) with single observation throws", [&] {
            lib::math::welford<D> e; e.incoming(D(7)); Model f;
            return throws_with([&] { f.fit(e); }, "welford state is not usable for fitting"); }());
        CHECK("fit(welford) with zero variance throws", [&] {
            lib::math::welford<D> e; for (int i = 0; i < 5; ++i) e.incoming(D(4));
            Model f; return throws_with([&] { f.fit(e); }, "welford state is not usable for fitting"); }());
        CHECK("fit(welford) with NaN state throws welford's runtime_error", [&] {
            lib::math::welford<D> e;
            e.incoming(D(1)); e.incoming(std::numeric_limits<D>::quiet_NaN()); e.incoming(D(3));
            Model f;
            try { f.fit(e); return false; }
            catch (const std::runtime_error& ex) {
                return std::string(ex.what()).find("Abnormal result") != std::string::npos;
            } }());
            CHECK("fit(vector) and fit(welford) agree on 20000 samples", [&] {
                lib::gen_xoshiro256pp<uint64_t> r(555);
                Model gen(5, 2);
                auto data = gen.sample(r, 20000);
                lib::math::welford<D> w; w.incoming(data);
                Model a, b; a.fit(data); b.fit(w);
                return a.fitted_n() == b.fitted_n() && a.get_mean() == b.get_mean() &&
                    near(a.get_stddev(), b.get_stddev(), 1e-14); }());
    }

    // ------------------------------------------------------------- 4 transactional fit
    section("4. transactional fit: failed fit never mutates the state");
    {
        // Key contrast with poisson_model: there, lambda_/n_ are assigned BEFORE
        // validate(), so a failed fit leaves a partially fitted object. Here,
        // fit(welford) computes everything and calls init() LAST, and init()
        // validates BEFORE assigning -> a failed fit is a true no-op.
        Model f; f.fit(kX5);
        const size_t n0 = f.fitted_n();
        const D m0 = f.get_mean(), s0 = f.get_stddev();

        CHECK("failed fit(1 sample) keeps the previous fit", [&] {
            try { f.fit(std::vector<D>{1}); }
            catch (...) {}
            return f.fitted_n() == n0 && f.get_mean() == m0 && f.get_stddev() == s0; }());
        CHECK("failed fit(0 samples) keeps the previous fit", [&] {
            try { f.fit(std::vector<D>{}); }
            catch (...) {}
            return f.fitted_n() == n0 && f.get_mean() == m0 && f.get_stddev() == s0; }());
        CHECK("failed fit(constant data) keeps the previous fit", [&] {
            try { f.fit(std::vector<D>(5, D(4))); }
            catch (...) {}
            return f.fitted_n() == n0 && f.get_mean() == m0 && f.get_stddev() == s0; }());
        CHECK("failed fit(empty welford) keeps the previous fit", [&] {
            lib::math::welford<D> e;
            try { f.fit(e); }
            catch (...) {}
            return f.fitted_n() == n0 && f.get_mean() == m0 && f.get_stddev() == s0; }());
        CHECK("failed fit(NaN data) keeps the previous fit", [&] {
            std::vector<D> x{ 1, 2, std::numeric_limits<D>::quiet_NaN(), 4, 5 };
            try { f.fit(x); }
            catch (...) {}
            return f.fitted_n() == n0 && f.get_mean() == m0 && f.get_stddev() == s0; }());
        CHECK("an unfitted model stays unfitted after a failed fit", [&] {
            Model u;
            try { u.fit(std::vector<D>(5, D(4))); }
            catch (...) {}
            return u.fitted_n() == 0 &&
                throws_with([&] { (void)u.get_mean(); }, "normal_model is not initialized"); }());
        CHECK("repeated successful fit overwrites the old state", [&] {
            f.fit(kOther);
            return f.fitted_n() == 6 && f.get_mean() == D(15) &&
                near(f.get_stddev() * f.get_stddev(), D(70) / D(6), 1e-13); }());
        CHECK("fit() replaces ctor-given (a,b,n) parameters", [&] {
            Model g(100, 100, 99); g.fit(kX5);
            return g.fitted_n() == 5 && g.get_mean() == D(3) &&
                near(g.get_stddev(), std::sqrt(D(2)), 1e-14); }());
    }

    // ------------------------------------------------------------- 5 Box-Muller U-stream
    section("5. Box-Muller sampling (U1 = U) vs independent reference");
    {
        Model f; f.fit(kX5);
        lib::gen_xoshiro256pp<uint64_t> r(kSeed);
        const std::vector<D> anchors{
             2.3069532436804718, 2.8517258382886825, 2.9158913036984742,
             5.8629155245775211, 0.70810557034454868, 3.2633154517578280,
             1.5892685758571232, 3.1111543798891930
        };
        bool anchors_ok = true;
        for (size_t i = 0; i < anchors.size(); ++i)
            if (!near(f.sample(r), anchors[i], 1e-14)) anchors_ok = false;
        CHECK("fitted model: first 8 draws of seed 20241218 match hardcoded anchors", anchors_ok);

        Model c(2, 3);
        lib::gen_xoshiro256pp<uint64_t> r2(kSeed);
        const std::vector<D> anchors_c{
             0.52982581678136281, 1.6854630043375295, 1.8215785114652942,
             8.0731609441790218, -2.8618422789191347, 2.5585764245874783,
            -0.99261326933315146, 2.2357940473347018
        };
        bool anchors_c_ok = true;
        for (size_t i = 0; i < anchors_c.size(); ++i)
            if (!near(c.sample(r2), anchors_c[i], 1e-14)) anchors_c_ok = false;
        CHECK("ctor(2,3): first 8 draws of seed 20241218 match hardcoded anchors", anchors_c_ok);

        lib::gen_xoshiro256pp<uint64_t> a(kSeed), b(kSeed);
        bool strict_ok = true;
        for (int i = 0; i < 100000; ++i)
        {
            const D lib_v = f.sample(a);
            const D ref_v = ref::sample_double(b, f.get_mean(), f.get_stddev());
            if (std::bit_cast<uint64_t>(lib_v) != std::bit_cast<uint64_t>(ref_v))
            {
                std::cout << "    (bit mismatch at draw " << i << ": " << std::setprecision(17)
                    << lib_v << " vs " << ref_v << ")\n";
                strict_ok = false; break;
            }
        }
        CHECK("100000 draws bit-identical to exact U-formula replay", strict_ok);
        CHECK("the while(u1<=0 || u1>=1) guard never fires under uniform01 contract", strict_ok);

        ref::rng rr(kSeed);
        lib::gen_xoshiro256pp<uint64_t> ld_rng(kSeed);
        bool ld_ok = true;
        for (int i = 0; i < 10000; ++i)
        {
            const long double v = ref::box_muller(rr, 3.0L, std::sqrt(2.0L));
            const D got = f.sample(ld_rng);
            if (!near_l(got, v, 1e-12L)) { ld_ok = false; break; }
        }
        CHECK("10000 draws agree with long-double independent U-reference", ld_ok);

        CHECK("ctor(a,b,n): n does not change the sampling stream", [&] {
            Model g(2, 3, 7);
            lib::gen_xoshiro256pp<uint64_t> p(kSeed), q(kSeed);
            for (int i = 0; i < 1000; ++i)
                if (std::bit_cast<uint64_t>(c.sample(p)) != std::bit_cast<uint64_t>(g.sample(q)))
                    return false;
            return true; }());
        CHECK("all generated samples are finite", [&] {
            lib::gen_xoshiro256pp<uint64_t> g(kSeed);
            for (int i = 0; i < 100000; ++i) if (!std::isfinite(f.sample(g))) return false;
            return true; }());
    }

    // ------------------------------------------------------------- 6 sample(rng, n)
    section("6. sample(rng, n) / determinism / statistical correctness");
    {
        Model f; f.fit(kX5);
        lib::gen_xoshiro256pp<uint64_t> s1(kSeed), s2(kSeed);
        auto many = f.sample(s1, 5000);
        std::vector<D> one_by_one; one_by_one.reserve(5000);
        for (int i = 0; i < 5000; ++i) one_by_one.push_back(f.sample(s2));
        CHECK("sample(rng, n) size", many.size() == 5000);
        CHECK("sample(rng, n) == n single sample() calls (bit-identical)", bit_equal(many, one_by_one));
        CHECK("sample(rng, n) and single sample() leave rng in the same state",
            s1.state() == s2.state() && s1.get_number() == s2.get_number());

        lib::gen_xoshiro256pp<uint64_t> z(kSeed);
        const uint64_t before = z.state();
        auto zero = f.sample(z, 0);
        CHECK("sample(rng, 0) is empty and consumes no uniforms",
            zero.empty() && z.state() == before);
        // Known boundary (lazy ensure_fitted): sample(rng,n) loops n times over
        // sample(rng), so with n=0 the fitted-state check is NEVER reached.
        CHECK("ensure_fitted is lazy: unfitted sample(rng,0) does NOT throw", [&] {
            Model u; lib::gen_xoshiro256pp<uint64_t> g(kSeed);
            try { return u.sample(g, 0).empty(); }
            catch (...) { return false; } }());
        CHECK("unfitted sample(rng,1) throws logic_error", [&] {
            Model u; lib::gen_xoshiro256pp<uint64_t> g(kSeed);
            return throws_with([&] { (void)u.sample(g, 1); }, "normal_model is not initialized"); }());

        lib::gen_xoshiro256pp<uint64_t> p(kSeed), q(kSeed + 1);
        CHECK("different seed gives a different stream", f.sample(p) != f.sample(q));
        CHECK("same seed yields a bit-identical vector", [&] {
            lib::gen_xoshiro256pp<uint64_t> g(kSeed);
            return bit_equal(f.sample(g, 5000), many); }());

        lib::gen_xoshiro256pp<uint64_t> r(kSeed);
        auto v = f.sample(r, 200000);
        std::cout << "    (N=200000: mean=" << mean_of(v) << ", var=" << var_of(v) << ")\n";
        CHECK("sample mean approx fitted mu", std::fabs(mean_of(v) - f.get_mean()) < 0.03);
        CHECK("sample variance approx sigma^2", std::fabs(var_of(v) - D(2)) < 0.05);
        CHECK("empirical P(X <= mu) approx 0.5", [&] {
            const double frac = std::count_if(v.begin(), v.end(), [](D x) { return x <= 3.0; }) / double(v.size());
            return std::fabs(frac - 0.5) < 0.01; }());
        CHECK("location: N(mu+5, sigma) = N(mu, sigma) + 5", [&] {
            Model shifted(8, std::sqrt(D(2)));
            lib::gen_xoshiro256pp<uint64_t> g1(kSeed), g2(kSeed);
            for (int i = 0; i < 10000; ++i)
                if (!near(shifted.sample(g1), f.sample(g2) + D(5), 1e-11)) return false;
            return true; }());
        CHECK("scale: N(mu, 2 sigma) = mu + 2 (X - mu)", [&] {
            Model scaled(3, D(2) * std::sqrt(D(2)));
            lib::gen_xoshiro256pp<uint64_t> g1(kSeed), g2(kSeed);
            for (int i = 0; i < 10000; ++i)
                if (!near(scaled.sample(g1), D(3) + D(2) * (f.sample(g2) - D(3)), 1e-10)) return false;
            return true; }());
    }

    // ------------------------------------------------------------- 7 design difference
    section("7. layer boundary: model uses U, distribution uses 1-U");
    {
        // normal_distribution::sample() takes U1 = 1 - uniform01();
        // normal_model::sample()      takes U1 =     uniform01(), plus a while guard.
        // Same parameters, same seed -> different streams BY DESIGN.
        lib::math::normal_distribution<D> nd(3, std::sqrt(D(2)));
        Model f; f.fit(kX5);
        lib::gen_xoshiro256pp<uint64_t> a(kSeed), b(kSeed);
        CHECK("same seed, different streams (U vs 1-U)", f.sample(a) != nd.sample(b));
        CHECK("model draw equals the U-reference, not the 1-U reference", [&] {
            lib::gen_xoshiro256pp<uint64_t> g(kSeed);
            ref::rng rr(kSeed);
            return near_l(f.sample(g), ref::box_muller(rr, 3.0L, std::sqrt(2.0L)), 1e-12L); }());
        CHECK("distribution draw equals the 1-U reference", [&] {
            lib::gen_xoshiro256pp<uint64_t> g(kSeed);
            ref::rng rr(kSeed);
            const long double u1 = 1.0L - rr.u01(), u2 = rr.u01();
            const long double z = std::sqrt(-2.0L * std::log(u1)) * std::cos(2.0L * ref::PI * u2);
            return near_l(nd.sample(g), z * std::sqrt(2.0L) + 3.0L, 1e-12L); }());
        CHECK("fitted distribution and fitted model agree on parameters", [&] {
            lib::math::normal_distribution<D> d; d.fit(kX5);
            return d.fitted_n() == f.fitted_n() && d.get_mean() == f.get_mean() &&
                near(d.get_stddev(), f.get_stddev(), 1e-14); }());
        CHECK("model ctor(a,b,n) can carry a fitted_n that fit(vector) would never set", [&] {
            Model g(3, std::sqrt(D(2)), 12345);
            return g.fitted_n() == 12345 && g.get_mean() == D(3); }());
    }

    // ------------------------------------------------------------- 8 template types
    section("8. template instantiation across floating types");
    {
        lib::math::normal_model<float> f(2.0f, 3.0f);
        lib::math::normal_model<double> d(2.0, 3.0);
        lib::math::normal_model<long double> l(2.0L, 3.0L);
        CHECK("float: get_mean / get_stddev", f.get_mean() == 2.0f && f.get_stddev() == 3.0f);
        CHECK("double: get_mean / get_stddev", d.get_mean() == 2.0 && d.get_stddev() == 3.0);
        CHECK("long double: get_mean / get_stddev", l.get_mean() == 2.0L && l.get_stddev() == 3.0L);

        lib::gen_xoshiro256pp<uint64_t> r(kSeed);
        CHECK("all three: sample(rng) is finite", [&] {
            lib::gen_xoshiro256pp<uint64_t> g(kSeed);
            return std::isfinite(f.sample(g)) && std::isfinite(d.sample(g)) && std::isfinite(l.sample(g)); }());
        CHECK("all three: fit(vector) reaches the MLE", [&] {
            std::vector<float> xf{ 1,2,3,4,5 };
            std::vector<double> xd{ 1,2,3,4,5 };
            std::vector<long double> xl{ 1,2,3,4,5 };
            f.fit(xf); d.fit(xd); l.fit(xl);
            return f.fitted_n() == 5 && d.fitted_n() == 5 && l.fitted_n() == 5 &&
                near(f.get_stddev(), std::sqrt(2.0f), 1e-6f) &&
                near(d.get_stddev(), std::sqrt(D(2)), 1e-14) &&
                near_l(l.get_stddev(), std::sqrt(2.0L), 1e-15L); }());
        CHECK("all three: sample(rng, n) size and finiteness", [&] {
            lib::gen_xoshiro256pp<uint64_t> g(kSeed);
            auto a = f.sample(g, 100);
            auto b = d.sample(g, 100);
            auto c = l.sample(g, 100);
            return a.size() == 100 && b.size() == 100 && c.size() == 100 &&
                std::isfinite(a[0]) && std::isfinite(b[0]) && std::isfinite(c[0]); }());
        CHECK("unfitted state throws for every floating type", [&] {
            lib::math::normal_model<float> uf;
            lib::math::normal_model<long double> ul;
            return throws_with([&] { (void)uf.get_mean(); }, "normal_model is not initialized") &&
                throws_with([&] { (void)ul.get_stddev(); }, "normal_model is not initialized"); }());
        CHECK("is_unsigned SeedT concept: uint32_t rng is accepted", [&] {
            lib::gen_xoshiro256pp<uint32_t> g(42u);
            return std::isfinite(d.sample(g)); }());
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

--- 1. construction / validation / unfitted state ---
  [PASS] default ctor: fitted_n() == 0
  [PASS] default ctor: get_mean throws logic_error
  [PASS] default ctor: get_stddev throws logic_error
  [PASS] default ctor: ensure_fitted throws logic_error
  [PASS] default ctor: sample(rng) throws logic_error
  [PASS] default ctor: sample(rng, n) throws logic_error
  [PASS] error message is exactly 'normal_model is not initialized'
  [PASS] sigma = 0 throws
  [PASS] sigma < 0 throws
  [PASS] sigma = NaN throws
  [PASS] mu = NaN throws
  [PASS] sigma = +Inf is accepted (init rejects only NaN / <= 0)
  [PASS] mu = +Inf is accepted (init rejects NaN only)
  [PASS] ctor(a,b): fitted_n() == 0
  [PASS] ctor(a,b): get_mean / get_stddev
  [PASS] ctor(a,b,n): fitted_n() == n
  [PASS] ctor(a,b,n): get_mean / get_stddev
  [PASS] ctor(a,b,0) equals ctor(a,b)
  [PASS] ensure_fitted checks NaN only, so n=0 still allows sampling
  [PASS] is_float_point concept accepts floating types only

--- 2. fit(vector): MLE anchors ---
  [PASS] fitted_n() == 5
  [PASS] mean == 3
  [PASS] sigma == sqrt(2) (MLE (n-1)/n correction)
  [PASS] sigma hardcoded = 1.4142135623730951
  [PASS] sigma^2 == 2
  [PASS] unbiased variance would be 2.5 (rejected by MLE)
  [PASS] fit matches independent two-pass MLE
  [PASS] independent reference reports var_unbiased=2.5, var_mle=2
  [PASS] fit(other): n / mean / sigma vs hardcoded MLE
  [PASS] fit(other) matches independent two-pass MLE
  [PASS] fit on 20000 generated samples vs naive two-pass MLE
  [PASS] fit(vector) with 0 samples throws
  [PASS] fit(vector) with 1 sample throws
  [PASS] fit(vector) with constant data throws
  [PASS] fit(vector) with NaN data throws welford's runtime_error

--- 3. fit(welford): count_of branch / merge / rejection paths ---
  [PASS] fit(welford): n / mean / sigma match fit(vector)
  [PASS] count_of uses welford::count_result()
  [PASS] welford set_diff merge then fit == full fit
  [PASS] fit(welford) with empty state throws
  [PASS] fit(welford) with single observation throws
  [PASS] fit(welford) with zero variance throws
  [PASS] fit(welford) with NaN state throws welford's runtime_error
  [PASS] fit(vector) and fit(welford) agree on 20000 samples

--- 4. transactional fit: failed fit never mutates the state ---
  [PASS] failed fit(1 sample) keeps the previous fit
  [PASS] failed fit(0 samples) keeps the previous fit
  [PASS] failed fit(constant data) keeps the previous fit
  [PASS] failed fit(empty welford) keeps the previous fit
  [PASS] failed fit(NaN data) keeps the previous fit
  [PASS] an unfitted model stays unfitted after a failed fit
  [PASS] repeated successful fit overwrites the old state
  [PASS] fit() replaces ctor-given (a,b,n) parameters

--- 5. Box-Muller sampling (U1 = U) vs independent reference ---
  [PASS] fitted model: first 8 draws of seed 20241218 match hardcoded anchors
  [PASS] ctor(2,3): first 8 draws of seed 20241218 match hardcoded anchors
  [PASS] 100000 draws bit-identical to exact U-formula replay
  [PASS] the while(u1<=0 || u1>=1) guard never fires under uniform01 contract
  [PASS] 10000 draws agree with long-double independent U-reference
  [PASS] ctor(a,b,n): n does not change the sampling stream
  [PASS] all generated samples are finite

--- 6. sample(rng, n) / determinism / statistical correctness ---
  [PASS] sample(rng, n) size
  [PASS] sample(rng, n) == n single sample() calls (bit-identical)
  [PASS] sample(rng, n) and single sample() leave rng in the same state
  [PASS] sample(rng, 0) is empty and consumes no uniforms
  [PASS] ensure_fitted is lazy: unfitted sample(rng,0) does NOT throw
  [PASS] unfitted sample(rng,1) throws logic_error
  [PASS] different seed gives a different stream
  [PASS] same seed yields a bit-identical vector
    (N=200000: mean=2.99581, var=1.99196)
  [PASS] sample mean approx fitted mu
  [PASS] sample variance approx sigma^2
  [PASS] empirical P(X <= mu) approx 0.5
  [PASS] location: N(mu+5, sigma) = N(mu, sigma) + 5
  [PASS] scale: N(mu, 2 sigma) = mu + 2 (X - mu)

--- 7. layer boundary: model uses U, distribution uses 1-U ---
  [PASS] same seed, different streams (U vs 1-U)
  [PASS] model draw equals the U-reference, not the 1-U reference
  [PASS] distribution draw equals the 1-U reference
  [PASS] fitted distribution and fitted model agree on parameters
  [PASS] model ctor(a,b,n) can carry a fitted_n that fit(vector) would never set

--- 8. template instantiation across floating types ---
  [PASS] float: get_mean / get_stddev
  [PASS] double: get_mean / get_stddev
  [PASS] long double: get_mean / get_stddev
  [PASS] all three: sample(rng) is finite
  [PASS] all three: fit(vector) reaches the MLE
  [PASS] all three: sample(rng, n) size and finiteness
  [PASS] unfitted state throws for every floating type
  [PASS] is_unsigned SeedT concept: uint32_t rng is accepted

==========================================================
 Summary: 84 / 84 passed  ALL GREEN
==========================================================

*/
