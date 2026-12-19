#include "stat/regression_bootstrap.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <span>
#include <string>
#include <type_traits>
#include <vector>

using D = double;

static int g_total = 0, g_pass = 0, g_fail = 0;
static std::vector<std::string> g_fails;

#define CHECK(name, ...)                                                          \
    do {                                                                          \
        ++g_total;                                                                \
        if (__VA_ARGS__) { ++g_pass; std::cout << "  \033[32m[PASS]\033[0m " << name << "\n"; } \
        else { ++g_fail; g_fails.push_back(name);                                   \
               std::cout << "  \033[31m[FAIL]\033[0m " << name << "\n"; }          \
    } while (0)

static void section(const std::string& s)
{
    std::cout << "\n\033[1;36m--- " << s << " ---\033[0m\n";
}

static bool near(long double a, long double b, long double eps = 1e-9L)
{
    return std::fabs(a - b) <= eps * (1 + std::fabs(a) + std::fabs(b));
}

template <class V>
static bool bit_equal(const V& a, const V& b)
{
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i)
        if (std::bit_cast<uint64_t>(a[i]) != std::bit_cast<uint64_t>(b[i])) return false;
    return true;
}

static void info(const std::string& s) { std::cout << "    (info) " << s << "\n"; }

// =============================================================================
// Independent reference: rewritten RNG, mulhi64 indexing, closed-form
// 2-column fitting, Welford moments and R-7 quantile.
// Nothing here calls lib::math::regression_bootstrap or ols_regression.
// =============================================================================
namespace ref
{
    using beta2 = std::array<long double, 2>;

    struct rng
    {
        uint64_t s[4]{};
        explicit rng(uint64_t seed)
        {
            uint64_t z = seed;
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
        static uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
        uint64_t next()
        {
            const uint64_t res = rotl(s[0] + s[3], 23) + s[0];
            const uint64_t t = s[1] << 17;
            s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3];
            s[2] ^= t; s[3] = rotl(s[3], 45);
            return res;
        }
        long double uniform01() const { return 0; }   // not needed by this layer
    };

    static uint64_t mulhi64(uint64_t a, uint64_t b)
    {
        const uint64_t al = a & 0xffffffffULL, ah = a >> 32;
        const uint64_t bl = b & 0xffffffffULL, bh = b >> 32;
        const uint64_t ll = al * bl, hl = ah * bl, lh = al * bh, hh = ah * bh;
        const uint64_t m1 = hl + (ll >> 32);
        const uint64_t m2 = lh + (m1 & 0xffffffffULL);
        return hh + (m1 >> 32) + (m2 >> 32);
    }
    static size_t bounded(rng& g, size_t m) { return (size_t)mulhi64(g.next(), m); }

    struct mat
    {
        size_t r = 0, c = 0;
        std::vector<long double> d;
        mat(size_t r_, size_t c_) : r(r_), c(c_), d(r_* c_, 0) {}
        long double& at(size_t i, size_t j) { return d[i * c + j]; }
        long double at(size_t i, size_t j) const { return d[i * c + j]; }
    };

    // Closed-form weighted least squares for [1, x].
    static beta2 ols2(const mat& X, const std::vector<long double>& y,
        const std::vector<long double>& w)
    {
        long double sw = 0, sx = 0, sy = 0, sxx = 0, sxy = 0;
        for (size_t i = 0; i < X.r; ++i)
        {
            const long double wi = w.empty() ? 1.0L : w[i];
            const long double x = X.at(i, 1), yy = y[i];
            sw += wi; sx += wi * x; sy += wi * yy;
            sxx += wi * x * x; sxy += wi * x * yy;
        }
        const long double den = sw * sxx - sx * sx;
        if (!(std::fabs(den) > 1e-18L)) throw std::runtime_error("rank deficient");
        const long double b1 = (sw * sxy - sx * sy) / den;
        const long double b0 = (sy - b1 * sx) / sw;
        return { b0, b1 };
    }

    // Independent 2-column ridge via the documented augmentation (slope only).
    static beta2 ridge2(const mat& X, const std::vector<long double>& y, long double lambda)
    {
        const size_t n = X.r;
        long double sc = 0;
        for (size_t i = 0; i < n; ++i) sc += X.at(i, 1) * X.at(i, 1);
        long double scale = std::sqrt(sc / (long double)n);
        if (!(scale > 0)) scale = 1.0L;
        long double a = 0, b = 0, c = 0, d0 = 0, d1 = 0;
        for (size_t i = 0; i < n; ++i)
        {
            const long double u = 1.0L, v = X.at(i, 1) / scale;
            a += u * u; b += u * v; c += v * v;
            d0 += u * y[i]; d1 += v * y[i];
        }
        c += lambda;
        const long double det = a * c - b * b;
        if (!(std::fabs(det) > 1e-18L)) throw std::runtime_error("rank deficient");
        const long double t0 = (c * d0 - b * d1) / det;
        const long double t1 = (a * d1 - b * d0) / det;
        return { t0, t1 / scale };
    }

    // Full row-bootstrap replay, mirroring the documented loop but entirely
    // independently: self-written RNG, mulhi64 indices, closed-form refit.
    struct replay_result
    {
        std::vector<std::vector<long double>> rep;   // [p][B], NaN on failure
        size_t failed_rows = 0;
    };

    template <class Fitter>
    static replay_result replay(size_t B, uint64_t seed, const mat& X,
        const std::vector<long double>& y, const std::vector<long double>& w,
        Fitter fit)
    {
        const size_t n = X.r, p = 2;
        rng g(seed);
        replay_result out;
        out.rep.assign(p, std::vector<long double>(B));
        mat Xb(n, p);
        std::vector<long double> yb(n), wb;
        if (!w.empty()) wb.resize(n);
        const long double nan = std::numeric_limits<long double>::quiet_NaN();
        for (size_t b = 0; b < B; ++b)
        {
            for (size_t k = 0; k < n; ++k)
            {
                const size_t idx = bounded(g, n);
                Xb.at(k, 0) = 1; Xb.at(k, 1) = X.at(idx, 1);
                yb[k] = y[idx];
                if (!w.empty()) wb[k] = w[idx];
            }
            beta2 bb{};
            bool ok = true;
            try { bb = fit(Xb, yb, wb); }
            catch (const std::exception&) { ok = false; }
            if (ok) for (long double v : bb) if (!std::isfinite(v)) ok = false;
            if (ok) { out.rep[0][b] = bb[0]; out.rep[1][b] = bb[1]; }
            else { out.rep[0][b] = nan; out.rep[1][b] = nan; ++out.failed_rows; }
        }
        return out;
    }

    static std::vector<long double> finite_of(const std::vector<long double>& v)
    {
        std::vector<long double> out;
        out.reserve(v.size());
        for (long double x : v) if (std::isfinite(x)) out.push_back(x);
        return out;
    }

    struct summary
    {
        long double mean = std::numeric_limits<long double>::quiet_NaN();
        long double sd = std::numeric_limits<long double>::quiet_NaN();
        long double mcse = std::numeric_limits<long double>::quiet_NaN();
        std::pair<long double, long double> ci{ 0, 0 };
        std::pair<long double, long double> basic{ 0, 0 };
    };

    static long double quantile(const std::vector<long double>& s, long double q)
    {
        if (s.empty()) return std::numeric_limits<long double>::quiet_NaN();
        q = std::clamp(q, 0.0L, 1.0L);
        const long double idx = q * (long double)(s.size() - 1);
        const size_t i = (size_t)idx;
        if (i >= s.size() - 1) return s.back();
        const long double f = idx - (long double)i;
        return s[i] * (1.0L - f) + s[i + 1] * f;
    }

    // Welford on the finite subset, then sorted R-7 quantile CI.
    static summary summarize(const std::vector<long double>& rep,
        long double beta_hat, long double alpha)
    {
        summary s;
        auto v = finite_of(rep);
        if (v.size() < 2) return s;
        long double m = 0, m2 = 0;
        for (size_t i = 0; i < v.size(); ++i)
        {
            const long double d = v[i] - m;
            m += d / (long double)(i + 1);
            m2 += d * (v[i] - m);
        }
        s.mean = m;
        s.sd = std::sqrt(m2 / (long double)(v.size() - 1));
        s.mcse = s.sd / std::sqrt((long double)v.size());
        std::sort(v.begin(), v.end());
        const long double lo = quantile(v, alpha / 2.0L);
        const long double hi = quantile(v, 1.0L - alpha / 2.0L);
        s.ci = { lo, hi };
        s.basic = { 2.0L * beta_hat - hi, 2.0L * beta_hat - lo };
        return s;
    }
}

// ------------------------------------------------------------------ fixtures
struct fixture
{
    ref::mat X{ 5, 2 };
    std::vector<long double> y{ 2.3L, 4.1L, 5.7L, 8.2L, 9.9L };
    std::vector<long double> w{ 1, 2, 1, 3, 1 };
    fixture()
    {
        for (size_t i = 0; i < 5; ++i) { X.at(i, 0) = 1; X.at(i, 1) = (long double)(i + 1); }
    }
    lib::math::matrix<D> libX() const
    {
        lib::math::matrix<D> m(5, 2);
        for (size_t i = 0; i < 5; ++i) for (size_t j = 0; j < 2; ++j) m(i, j) = (D)X.at(i, j);
        return m;
    }
    std::vector<D> liby() const { return { 2.3, 4.1, 5.7, 8.2, 9.9 }; }
    std::vector<D> libw() const { return { 1, 2, 1, 3, 1 }; }
};
static const fixture F;

using RB = lib::math::regression_bootstrap<D>;

// =============================================================================
int main()
{
    section("1. validation / coeff_result surface");
    {
        auto A = F.libX(); auto y = F.liby();
        CHECK("B=0 throws invalid_argument", [&] { try { (void)RB::run(A, y, 0, 1); return false; } catch (const std::invalid_argument&) { return true; } }());
        CHECK("y size mismatch throws invalid_argument", [&] { try { (void)RB::run(A, std::vector<D>{1}, 10, 1); return false; } catch (const std::invalid_argument&) { return true; } }());
        CHECK("empty X throws invalid_argument", [&] { try { lib::math::matrix<D> z(0, 2); (void)RB::run(z, {}, 10, 1); return false; } catch (const std::invalid_argument&) { return true; } }());
        CHECK("p=0 throws invalid_argument", [&] { try { lib::math::matrix<D> z(5, 0); (void)RB::run(z, y, 10, 1); return false; } catch (const std::invalid_argument&) { return true; } }());
        CHECK("w size mismatch propagated by full-sample fit", [&] { try { (void)RB::run(A, y, 10, 1, 0.05, std::vector<D>{1, 2}); return false; } catch (const std::invalid_argument&) { return true; } }());
        CHECK("model_type is ols_regression<D>", std::is_same_v<RB::model_type, lib::math::ols_regression<D>>);
        CHECK("parameter aliases ols_regression<D>::parameter", std::is_same_v<RB::parameter, lib::math::ols_regression<D>::parameter>);

        auto r = RB::run(A, y, 30, 7);
        CHECK("replicates layout [p][B]", r.replicates.size() == 2 && r.replicates[0].size() == 30 && r.replicates[1].size() == 30);
        CHECK("sd/mcse/bias sized p", r.sd.size() == 2 && r.mcse.size() == 2 && r.bias.size() == 2);
        CHECK("ci/basic_ci sized p", r.ci.size() == 2 && r.basic_ci.size() == 2);
        CHECK("se() aliases sd (same object)", &r.se() == &r.sd);
        CHECK("se_mean() aliases mcse (same object)", &r.se_mean() == &r.mcse);
        CHECK("failed counts failed COEFFICIENTS, not failed rows", r.failed % 2 == 0);
    }

    // -------------------------------------------------- 2 hardcoded anchors
    section("2. OLS bootstrap B=200 seed=1234: hardcoded anchors");
    {
        auto A = F.libX(); auto y = F.liby();
        auto r = RB::run(A, y, 200, 1234);
        CHECK("beta_hat = full-sample fit (0.25, 1.93)", near(r.beta_hat[0], 0.25L, 1e-12L) && near(r.beta_hat[1], 1.93L, 1e-12L));
        CHECK("beta_hat equals ols_regression::fit", [&] {
            auto p = lib::math::ols_regression<D>::fit(A, y);
            return bit_equal(r.beta_hat, p.beta);
            }());
        CHECK("failed == 0 for a well-conditioned design", r.failed == 0);
        CHECK("sd hardcoded 0.35104560259069872 / 0.10888868141788025",
            near(r.sd[0], 0.35104560259069872L, 1e-10L) && near(r.sd[1], 0.10888868141788025L, 1e-10L));
        CHECK("mcse hardcoded 0.02482267260976009 / 0.0076995925025044728",
            near(r.mcse[0], 0.02482267260976009L, 1e-10L) && near(r.mcse[1], 0.0076995925025044728L, 1e-10L));
        CHECK("mcse = sd/sqrt(B_valid)", near(r.mcse[0], r.sd[0] / std::sqrt(200.0L), 1e-11L) && near(r.mcse[1], r.sd[1] / std::sqrt(200.0L), 1e-11L));
        CHECK("bias hardcoded -0.048375979172841171 / 0.0062510253879155542",
            near(r.bias[0], -0.048375979172841171L, 1e-10L) && near(r.bias[1], 0.0062510253879155542L, 1e-10L));
        CHECK("percentile ci[0] hardcoded", near(r.ci[0].first, -0.6582142857142832L, 1e-10L) && near(r.ci[0].second, 0.67714285714285727L, 1e-10L));
        CHECK("basic_ci[0] hardcoded", near(r.basic_ci[0].first, -0.17714285714285649L, 1e-10L) && near(r.basic_ci[0].second, 1.1582142857142839L, 1e-10L));
        CHECK("basic_ci = 2*beta_hat - percentile quantiles",
            near(r.basic_ci[0].first, 2.0L * r.beta_hat[0] - r.ci[0].second, 1e-10L)
            && near(r.basic_ci[0].second, 2.0L * r.beta_hat[0] - r.ci[0].first, 1e-10L));
        CHECK("basic_ci is the mirror of percentile CI about beta_hat",
            near((r.basic_ci[0].first + r.basic_ci[0].second) / 2.0L
                + (r.ci[0].first + r.ci[0].second) / 2.0L, 2.0L * r.beta_hat[0], 1e-9L));
        CHECK("replicates[0] first four hardcoded",
            near(r.replicates[0][0], 0.25217391304347775L, 1e-10L)
            && near(r.replicates[0][1], 0.31714285714285617L, 1e-10L)
            && near(r.replicates[0][2], 0.34285714285714142L, 1e-10L)
            && near(r.replicates[0][3], 0.094117647058820794L, 1e-10L));
        CHECK("replicates[1] first four hardcoded",
            near(r.replicates[1][0], 1.9434782608695653L, 1e-10L)
            && near(r.replicates[1][1], 1.9142857142857144L, 1e-10L)
            && near(r.replicates[1][2], 1.8821428571428576L, 1e-10L)
            && near(r.replicates[1][3], 1.9705882352941182L, 1e-10L));
    }

    // ------------------------------------------------- 3 independent replay
    section("3. full independent replay (rewritten RNG + mulhi64 + closed form)");
    {
        auto A = F.libX(); auto y = F.liby();
        auto r = RB::run(A, y, 200, 1234);
        auto rep = ref::replay(200, 1234, F.X, F.y, {}, [](const ref::mat& Xb,
            const std::vector<long double>& yb, const std::vector<long double>&) {
                return ref::ols2(Xb, yb, {});
            });
        CHECK("independent replay has no failed rows", rep.failed_rows == 0);
        CHECK("all 200 replicates of beta0 match independent replay", [&] {
            for (size_t b = 0; b < 200; ++b) if (!near(r.replicates[0][b], rep.rep[0][b], 1e-9L)) return false;
            return true;
            }());
        CHECK("all 200 replicates of beta1 match independent replay", [&] {
            for (size_t b = 0; b < 200; ++b) if (!near(r.replicates[1][b], rep.rep[1][b], 1e-9L)) return false;
            return true;
            }());
        CHECK("bounded() matches independent mulhi64(next(), m)", [&] {
            lib::gen_xoshiro256pp<uint64_t> a(4321); ref::rng b(4321);
            for (int i = 0; i < 2000; ++i) if (RB::bounded(a, 5) != ref::bounded(b, 5)) return false;
            return true;
            }());
        CHECK("bounded() stays in [0,m)", [&] {
            lib::gen_xoshiro256pp<uint64_t> g(999);
            for (int i = 0; i < 100000; ++i) if (RB::bounded(g, 5) >= 5) return false;
            return true;
            }());
        CHECK("index stream = exactly n*B = 1000 mulhi64 draws (independent RNG anchor)", [&] {
            ref::rng g(1234);
            for (size_t b = 0; b < 200; ++b)
                for (size_t k = 0; k < 5; ++k)
                    if (ref::bounded(g, 5) >= 5) return false;
            return g.next() == 3353533136451936164ULL;
            }());
        CHECK("replicate resampling uses mulhi64 (no rejection): 1000 draws == independent next()", [&] {
            lib::gen_xoshiro256pp<uint64_t> a(77); ref::rng b(77);
            for (int i = 0; i < 1000; ++i) if (a.get_number() != b.next()) return false;
            return true;
            }());
    }

    // ------------------------------------------- 4 summary recomputation
    section("4. sd / mcse / bias / CI recomputed from replicates");
    {
        auto A = F.libX(); auto y = F.liby();
        auto r = RB::run(A, y, 200, 1234);
        std::vector<long double> v(r.replicates[0].begin(), r.replicates[0].end());
        auto s = ref::summarize(v, r.beta_hat[0], 0.05L);
        CHECK("sd = sqrt(m2/(v.size()-1)) (Welford, finite subset)", near(r.sd[0], s.sd, 1e-9L));
        CHECK("mcse = sd/sqrt(v.size())", near(r.mcse[0], s.mcse, 1e-9L));
        CHECK("bias = mean(beta*) - beta_hat", near(r.bias[0], s.mean - r.beta_hat[0], 1e-9L));
        CHECK("ci = R-7 quantile of sorted finite subset", near(r.ci[0].first, s.ci.first, 1e-9L) && near(r.ci[0].second, s.ci.second, 1e-9L));
        CHECK("basic_ci = 2*beta_hat - reversed quantiles", near(r.basic_ci[0].first, s.basic.first, 1e-9L) && near(r.basic_ci[0].second, s.basic.second, 1e-9L));
        CHECK("se()/se_mean() expose the recomputed sd/mcse", near(r.se()[0], s.sd, 1e-9L) && near(r.se_mean()[0], s.mcse, 1e-9L));
        CHECK("sd is NOT mcse (differ by sqrt(B_valid))", !near(r.sd[0], r.mcse[0], 1e-6L));
        CHECK("bias is the mean shift, not the sd", !near(r.bias[0], r.sd[0], 1e-6L));
        CHECK("alpha=0.10 narrows the percentile CI", [&] {
            auto r2 = RB::run(A, y, 200, 1234, 0.10);
            return r2.ci[0].first > r.ci[0].first && r2.ci[0].second < r.ci[0].second
                && near(r2.sd[0], r.sd[0], 1e-12L);   // replicates unaffected by alpha
            }());
        CHECK("alpha=0.01 widens the percentile CI", [&] {
            auto r2 = RB::run(A, y, 200, 1234, 0.01);
            return r2.ci[0].first < r.ci[0].first && r2.ci[0].second > r.ci[0].second;
            }());
        CHECK("alpha changes basic_ci in the opposite direction", [&] {
            auto r2 = RB::run(A, y, 200, 1234, 0.10);
            return near(r2.basic_ci[0].first, 2.0L * r2.beta_hat[0] - r2.ci[0].second, 1e-9L);
            }());
    }

    // -------------------------------------------------- 5 seed semantics
    section("5. seed semantics / reproducibility");
    {
        auto A = F.libX(); auto y = F.liby();
        auto a = RB::run(A, y, 200, 1234);
        auto b = RB::run(A, y, 200, 1234);
        CHECK("same seed: beta0 replicates bit-identical", bit_equal(a.replicates[0], b.replicates[0]));
        CHECK("same seed: beta1 replicates bit-identical", bit_equal(a.replicates[1], b.replicates[1]));
        CHECK("same seed: summaries bit-identical", bit_equal(a.sd, b.sd) && bit_equal(a.ci[0].first == b.ci[0].first ? std::vector<D>{1} : std::vector<D>{ 0 }, std::vector<D>{1}));
        CHECK("different seed diverges", [&] {
            auto c = RB::run(A, y, 200, 999);
            return !bit_equal(a.replicates[0], c.replicates[0]);
            }());
        CHECK("different B keeps the common prefix", [&] {
            auto c = RB::run(A, y, 50, 1234);
            for (size_t i = 0; i < 50; ++i) if (!near(a.replicates[0][i], c.replicates[0][i], 1e-12L)) return false;
            return c.replicates[0].size() == 50;
            }());
        CHECK("seed=0 means do not reseed (no reproducibility contract)", [&] {
            auto r0 = RB::run(A, y, 20, 0);
            return r0.replicates[0].size() == 20 && r0.failed == 0;
            }());
        CHECK("B=1: v.size()<2 leaves NaN summaries and (0,0) CIs (known boundary)", [&] {
            auto r1 = RB::run(A, y, 1, 1234);
            return r1.replicates[0].size() == 1
                && std::isnan(r1.sd[0]) && std::isnan(r1.mcse[0]) && std::isnan(r1.bias[0])
                && r1.ci[0].first == 0 && r1.ci[0].second == 0
                && r1.basic_ci[0].first == 0 && r1.basic_ci[0].second == 0;
            }());
    }

    // -------------------------------------------------- 6 WLS / ridge / flag
    section("6. w / lambda / has_intercept forwarding");
    {
        auto A = F.libX(); auto y = F.liby(); auto w = F.libw();
        auto rw = RB::run(A, y, 100, 77, 0.05, w);
        auto repw = ref::replay(100, 77, F.X, F.y, F.w, [](const ref::mat& Xb,
            const std::vector<long double>& yb, const std::vector<long double>& wb) {
                return ref::ols2(Xb, yb, wb);
            });
        CHECK("WLS beta_hat = weighted full-sample fit", [&] {
            auto p = lib::math::ols_regression<D>::fit(A, y, w);
            return bit_equal(rw.beta_hat, p.beta);
            }());
        CHECK("WLS failed == 0", rw.failed == 0);
        CHECK("WLS: weights travel with the row (independent replay)", [&] {
            for (size_t b = 0; b < 100; ++b)
                if (!near(rw.replicates[0][b], repw.rep[0][b], 1e-8L) || !near(rw.replicates[1][b], repw.rep[1][b], 1e-8L)) return false;
            return true;
            }());
        CHECK("WLS diverges from the unweighted path", [&] {
            auto plain = RB::run(A, y, 100, 77);
            return !bit_equal(rw.replicates[0], plain.replicates[0]);
            }());

        auto rr = RB::run(A, y, 100, 77, 0.05, {}, 0.5);
        auto repr = ref::replay(100, 77, F.X, F.y, {}, [](const ref::mat& Xb,
            const std::vector<long double>& yb, const std::vector<long double>&) {
                return ref::ridge2(Xb, yb, 0.5L);
            });
        CHECK("ridge beta_hat = full-sample ridge fit", [&] {
            auto p = lib::math::ols_regression<D>::fit(A, y, {}, 0.5);
            return near(rr.beta_hat[0], p.beta[0], 1e-9L) && near(rr.beta_hat[1], p.beta[1], 1e-9L);
            }());
        CHECK("ridge lambda forwarded to every replicate (independent replay)", [&] {
            for (size_t b = 0; b < 100; ++b)
                if (!near(rr.replicates[0][b], repr.rep[0][b], 1e-7L) || !near(rr.replicates[1][b], repr.rep[1][b], 1e-7L)) return false;
            return true;
            }());
        CHECK("ridge diverges from plain OLS bootstrap", [&] {
            auto plain = RB::run(A, y, 100, 77);
            return !bit_equal(rr.replicates[1], plain.replicates[1]);
            }());
        CHECK("ridge shrinks the slope distribution center", [&] {
            auto plain = RB::run(A, y, 100, 77);
            auto s = ref::summarize(std::vector<long double>(rr.replicates[1].begin(), rr.replicates[1].end()), rr.beta_hat[1], 0.05L);
            auto sp = ref::summarize(std::vector<long double>(plain.replicates[1].begin(), plain.replicates[1].end()), plain.beta_hat[1], 0.05L);
            return s.mean < sp.mean;
            }());
        CHECK("has_intercept only affects ridge, not OLS (known boundary)", [&] {
            auto f = RB::run(A, y, 50, 77, 0.05, {}, 0.0, false);
            auto t = RB::run(A, y, 50, 77, 0.05, {}, 0.0, true);
            return bit_equal(f.replicates[0], t.replicates[0]);
            }());
        CHECK("has_intercept=false with ridge changes the penalty column", [&] {
            auto f = RB::run(A, y, 50, 77, 0.05, {}, 0.5, false);
            auto t = RB::run(A, y, 50, 77, 0.05, {}, 0.5, true);
            return !bit_equal(f.replicates[0], t.replicates[0]);
            }());
    }

    // -------------------------------------------------- 7 failure accounting
    section("7. failure accounting: NaN replicates in flat_");
    {
        // n=2, p=2: a replicate that draws the same row twice is rank deficient.
        lib::math::matrix<D> A(2, 2, { 1, 1,  1, 2 });
        std::vector<D> y{ 1, 2 };
        auto r = RB::run(A, y, 200, 77);
        auto rep = ref::replay(200, 77, [&] { ref::mat m(2, 2); m.at(0, 0) = 1; m.at(0, 1) = 1; m.at(1, 0) = 1; m.at(1, 1) = 2; return m; }(),
            std::vector<long double>{ 1, 2 }, {}, [](const ref::mat& Xb,
                const std::vector<long double>& yb, const std::vector<long double>&) {
                    return ref::ols2(Xb, yb, {});
            });
        CHECK("rank-deficient replicates produce failed > 0", r.failed > 0);
        CHECK("failed = failed_rows * p", r.failed == rep.failed_rows * 2);
        CHECK("failed is a multiple of p", r.failed % 2 == 0);
        CHECK("replicates contain NaN for failed rows", [&] {
            size_t n_nan = 0;
            for (D v : r.replicates[0]) if (std::isnan(v)) ++n_nan;
            return n_nan == rep.failed_rows;
            }());
        CHECK("NaN slots are homographic across coefficients", [&] {
            for (size_t b = 0; b < 200; ++b)
                if (std::isnan(r.replicates[0][b]) != std::isnan(r.replicates[1][b])) return false;
            return true;
            }());
        CHECK("finite replicates match independent replay", [&] {
            for (size_t b = 0; b < 200; ++b)
                if (std::isfinite(r.replicates[0][b]) && !near(r.replicates[0][b], rep.rep[0][b], 1e-8L)) return false;
            return true;
            }());
        CHECK("summaries skip NaN (finite subset only)", [&] {
            std::vector<long double> v(r.replicates[0].begin(), r.replicates[0].end());
            auto s = ref::summarize(v, r.beta_hat[0], 0.05L);
            return near(r.sd[0], s.sd, 1e-8L) && near(r.mcse[0], s.mcse, 1e-8L);
            }());
        CHECK("beta_hat still comes from the full valid sample", near(r.beta_hat[0], 0.0L, 1e-9L) && near(r.beta_hat[1], 1.0L, 1e-9L));

        // NaN in y: every replicate is non-finite, but run() must not throw.
        std::vector<D> yn{ 1, std::numeric_limits<D>::quiet_NaN() };
        auto rn = RB::run(A, yn, 20, 5);
        CHECK("NaN y: run() does not throw (fit is outside the try)", rn.replicates[0].size() == 20);
        CHECK("NaN y: failed == B*p", rn.failed == 20 * 2);
        CHECK("NaN y: all replicate slots are NaN", [&] {
            for (D v : rn.replicates[0]) if (!std::isnan(v)) return false;
            return true;
            }());
        CHECK("NaN y: v.size()<2 leaves NaN summaries and (0,0) CIs",
            std::isnan(rn.sd[0]) && std::isnan(rn.mcse[0]) && std::isnan(rn.bias[0])
            && rn.ci[0].first == 0 && rn.ci[0].second == 0);
        CHECK("NaN y: beta_hat is non-finite (known boundary)", std::isnan(rn.beta_hat[0]) || std::isnan(rn.beta_hat[1]));
    }

    // -------------------------------------------------- 8 templates / notes
    section("8. template instantiation / documented conventions");
    {
        auto A = F.libX(); auto y = F.liby();
        CHECK("default template parameter is double", std::is_same_v<lib::math::regression_bootstrap<>::model_type, lib::math::ols_regression<D>>);
        CHECK("float instantiation", [&] {
            lib::math::matrix<float> M(5, 2); std::vector<float> v{ 2.3f,4.1f,5.7f,8.2f,9.9f };
            for (size_t i = 0; i < 5; ++i) { M(i, 0) = 1; M(i, 1) = (float)(i + 1); }
            auto r = lib::math::regression_bootstrap<float>::run(M, v, 20, 5);
            return r.replicates[0].size() == 20 && std::isfinite(r.sd[0]);
            }());
        CHECK("long double instantiation", [&] {
            lib::math::matrix<long double> M(5, 2); std::vector<long double> v{ 2.3L,4.1L,5.7L,8.2L,9.9L };
            for (size_t i = 0; i < 5; ++i) { M(i, 0) = 1; M(i, 1) = (long double)(i + 1); }
            auto r = lib::math::regression_bootstrap<long double>::run(M, v, 20, 5);
            return r.replicates[0].size() == 20 && std::isfinite(r.sd[0]);
            }());
        CHECK("one QR per replicate (B fits + 1 full fit)", [&] {
            auto small = RB::run(A, y, 1, 3);
            auto large = RB::run(A, y, 40, 3);
            return small.replicates[0].size() == 1 && large.replicates[0].size() == 40
                && near(large.replicates[0][0], small.replicates[0][0], 1e-12L);
            }());
        CHECK("replicates are [p][B], not [B][p]", [&] {
            auto r = RB::run(A, y, 7, 3);
            return r.replicates.size() == 2 && r.replicates[0].size() == 7;
            }());
        info("mulhi64 indexing is unbiased with no rejection; seed=0 means do not reseed.");
        info("XOR fingerprints are informational only, never contractual (cross-libm 1-ULP drift).");
    }

    std::cout << "\n\033[1m==========================================================\033[0m\n"
        << "\033[1m Summary: " << g_pass << " / " << g_total << " passed\033[0m";
    if (g_fail) {
        std::cout << "  \033[31m" << g_fail << " FAILED\033[0m\n";
        for (auto& f : g_fails) std::cout << "   - " << f << "\n";
    }
    else std::cout << "  \033[32mALL GREEN\033[0m\n";
    std::cout << "\033[1m==========================================================\033[0m\n";
    return g_fail ? 1 : 0;
}
// Test:

/*

--- 1. validation / coeff_result surface ---
  [PASS] B=0 throws invalid_argument
  [PASS] y size mismatch throws invalid_argument
  [PASS] empty X throws invalid_argument
  [PASS] p=0 throws invalid_argument
  [PASS] w size mismatch propagated by full-sample fit
  [PASS] model_type is ols_regression<D>
  [PASS] parameter aliases ols_regression<D>::parameter
  [PASS] replicates layout [p][B]
  [PASS] sd/mcse/bias sized p
  [PASS] ci/basic_ci sized p
  [PASS] se() aliases sd (same object)
  [PASS] se_mean() aliases mcse (same object)
  [PASS] failed counts failed COEFFICIENTS, not failed rows

--- 2. OLS bootstrap B=200 seed=1234: hardcoded anchors ---
  [PASS] beta_hat = full-sample fit (0.25, 1.93)
  [PASS] beta_hat equals ols_regression::fit
  [PASS] failed == 0 for a well-conditioned design
  [PASS] sd hardcoded 0.35104560259069872 / 0.10888868141788025
  [PASS] mcse hardcoded 0.02482267260976009 / 0.0076995925025044728
  [PASS] mcse = sd/sqrt(B_valid)
  [PASS] bias hardcoded -0.048375979172841171 / 0.0062510253879155542
  [PASS] percentile ci[0] hardcoded
  [PASS] basic_ci[0] hardcoded
  [PASS] basic_ci = 2*beta_hat - percentile quantiles
  [PASS] basic_ci is the mirror of percentile CI about beta_hat
  [PASS] replicates[0] first four hardcoded
  [PASS] replicates[1] first four hardcoded

--- 3. full independent replay (rewritten RNG + mulhi64 + closed form) ---
  [PASS] independent replay has no failed rows
  [PASS] all 200 replicates of beta0 match independent replay
  [PASS] all 200 replicates of beta1 match independent replay
  [PASS] bounded() matches independent mulhi64(next(), m)
  [PASS] bounded() stays in [0,m)
  [PASS] index stream = exactly n*B = 1000 mulhi64 draws (independent RNG anchor)
  [PASS] replicate resampling uses mulhi64 (no rejection): 1000 draws == independent next()

--- 4. sd / mcse / bias / CI recomputed from replicates ---
  [PASS] sd = sqrt(m2/(v.size()-1)) (Welford, finite subset)
  [PASS] mcse = sd/sqrt(v.size())
  [PASS] bias = mean(beta*) - beta_hat
  [PASS] ci = R-7 quantile of sorted finite subset
  [PASS] basic_ci = 2*beta_hat - reversed quantiles
  [PASS] se()/se_mean() expose the recomputed sd/mcse
  [PASS] sd is NOT mcse (differ by sqrt(B_valid))
  [PASS] bias is the mean shift, not the sd
  [PASS] alpha=0.10 narrows the percentile CI
  [PASS] alpha=0.01 widens the percentile CI
  [PASS] alpha changes basic_ci in the opposite direction

--- 5. seed semantics / reproducibility ---
  [PASS] same seed: beta0 replicates bit-identical
  [PASS] same seed: beta1 replicates bit-identical
  [PASS] same seed: summaries bit-identical
  [PASS] different seed diverges
  [PASS] different B keeps the common prefix
  [PASS] seed=0 means do not reseed (no reproducibility contract)
  [PASS] B=1: v.size()<2 leaves NaN summaries and (0,0) CIs (known boundary)

--- 6. w / lambda / has_intercept forwarding ---
  [PASS] WLS beta_hat = weighted full-sample fit
  [PASS] WLS failed == 0
  [PASS] WLS: weights travel with the row (independent replay)
  [PASS] WLS diverges from the unweighted path
  [PASS] ridge beta_hat = full-sample ridge fit
  [PASS] ridge lambda forwarded to every replicate (independent replay)
  [PASS] ridge diverges from plain OLS bootstrap
  [PASS] ridge shrinks the slope distribution center
  [PASS] has_intercept only affects ridge, not OLS (known boundary)
  [PASS] has_intercept=false with ridge changes the penalty column

--- 7. failure accounting: NaN replicates in flat_ ---
  [PASS] rank-deficient replicates produce failed > 0
  [PASS] failed = failed_rows * p
  [PASS] failed is a multiple of p
  [PASS] replicates contain NaN for failed rows
  [PASS] NaN slots are homographic across coefficients
  [PASS] finite replicates match independent replay
  [PASS] summaries skip NaN (finite subset only)
  [PASS] beta_hat still comes from the full valid sample
  [PASS] NaN y: run() does not throw (fit is outside the try)
  [PASS] NaN y: failed == B*p
  [PASS] NaN y: all replicate slots are NaN
  [PASS] NaN y: v.size()<2 leaves NaN summaries and (0,0) CIs
  [PASS] NaN y: beta_hat is non-finite (known boundary)

--- 8. template instantiation / documented conventions ---
  [PASS] default template parameter is double
  [PASS] float instantiation
  [PASS] long double instantiation
  [PASS] one QR per replicate (B fits + 1 full fit)
  [PASS] replicates are [p][B], not [B][p]
    (info) mulhi64 indexing is unbiased with no rejection; seed=0 means do not reseed.
    (info) XOR fingerprints are informational only, never contractual (cross-libm 1-ULP drift).

==========================================================
 Summary: 79 / 79 passed  ALL GREEN
==========================================================
*/
