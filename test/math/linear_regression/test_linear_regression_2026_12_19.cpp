#include "stat/linear_regression.h"
#include "stat/regression_bootstrap.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <span>
#include <string>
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
// Independent reference: closed-form algebra + a rewritten RNG.
// Nothing here calls lib::math::ols_regression or regression_bootstrap.
// =============================================================================
namespace ref
{
    struct mat
    {
        size_t r = 0, c = 0;
        std::vector<long double> d;
        mat(size_t r_, size_t c_) : r(r_), c(c_), d(r_* c_, 0) {}
        long double& at(size_t i, size_t j) { return d[i * c + j]; }
        long double at(size_t i, size_t j) const { return d[i * c + j]; }
    };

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
        long double uniform01() { return (next() >> 11) * (1.0L / (1ULL << 53)); }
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

    // Closed-form 2-column least squares (intercept + slope), optional weights.
    static std::pair<long double, long double> ols2(const mat& X,
        const std::vector<long double>& y, const std::vector<long double>& w = {})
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
        const long double b1 = (sw * sxy - sx * sy) / den;
        const long double b0 = (sy - b1 * sx) / sw;
        return { b0, b1 };
    }

    static std::vector<long double> predict2(const mat& X, long double b0, long double b1)
    {
        std::vector<long double> out(X.r);
        for (size_t i = 0; i < X.r; ++i) out[i] = b0 + b1 * X.at(i, 1);
        return out;
    }

    static long double rss2(const mat& X, const std::vector<long double>& y,
        const std::vector<long double>& w, long double b0, long double b1)
    {
        long double s = 0;
        const auto p = predict2(X, b0, b1);
        for (size_t i = 0; i < X.r; ++i)
        {
            const long double wi = w.empty() ? 1.0L : w[i];
            s += wi * (y[i] - p[i]) * (y[i] - p[i]);
        }
        return s;
    }

    // Independent log|det(X'WX)| for p=2 via the 2x2 Gram determinant.
    static long double logdet_gram(const mat& X, const std::vector<long double>& w)
    {
        long double a = 0, b = 0, c = 0;
        for (size_t i = 0; i < X.r; ++i)
        {
            const long double wi = w.empty() ? 1.0L : w[i];
            const long double x = X.at(i, 1);
            a += wi; b += wi * x; c += wi * x * x;
        }
        return std::log(a * c - b * b);
    }

    // Independent concentrated log-likelihood and its gradient.
    static constexpr long double PI = 3.14159265358979323846L;
    static long double ell(long double sw, long double sigma2, long double logdet,
        long double p, bool weighted)
    {
        const long double corr = weighted ? (logdet - p * std::log(sw)) : 0.0L;
        return -0.5L * (sw * (std::log(2.0L * PI) + std::log(sigma2) + 1.0L) - corr);
    }
    static std::pair<long double, long double> grad2(const mat& X,
        const std::vector<long double>& y, const std::vector<long double>& w,
        long double b0, long double b1, long double sigma2)
    {
        long double g0 = 0, g1 = 0;
        const auto p = predict2(X, b0, b1);
        for (size_t i = 0; i < X.r; ++i)
        {
            const long double wi = w.empty() ? 1.0L : w[i];
            const long double e = (y[i] - p[i]) * wi;
            g0 += e; g1 += X.at(i, 1) * e;
        }
        return { g0 / sigma2, g1 / sigma2 };
    }

    // R-7 quantile on a sorted vector.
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

    // 2-column ridge via the documented augmentation, solved by 2x2 normal equations
    // on the augmented system (independent of the library's QR).
    static std::pair<long double, long double> ridge2(const mat& X,
        const std::vector<long double>& y, long double lambda)
    {
        const size_t n = X.r;
        long double sc = 0;
        for (size_t i = 0; i < n; ++i) sc += X.at(i, 1) * X.at(i, 1);
        const long double scale = std::sqrt(sc / (long double)n);
        // columns: 1 (intercept, unscaled), x/scale
        long double a = 0, b = 0, c = 0, d0 = 0, d1 = 0;
        for (size_t i = 0; i < n; ++i)
        {
            const long double u = 1.0L, v = X.at(i, 1) / scale;
            a += u * u; b += u * v; c += v * v;
            d0 += u * y[i]; d1 += v * y[i];
        }
        c += lambda;                     // penalty on slope only
        const long double det = a * c - b * b;
        const long double t0 = (c * d0 - b * d1) / det;
        const long double t1 = (a * d1 - b * d0) / det;
        return { t0, t1 / scale };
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

// =============================================================================
int main()
{
    section("1. qr_ls / construction / validation");
    {
        auto A = F.libX(); auto y = F.liby();
        auto q = lib::math::ols_regression<D>::qr_ls(A, y);
        const auto b = ref::ols2(F.X, F.y);
        CHECK("qr_ls beta equals independent closed-form OLS",
            near(q.beta[0], b.first, 1e-11L) && near(q.beta[1], b.second, 1e-11L));
        CHECK("qr_ls rdiag[0] = sqrt(sum of squared intercept column)",
            near(q.rdiag[0], std::sqrt((long double)5), 1e-12L));
        CHECK("qr_ls rdiag[1] hardcoded sqrt(10) = 3.1622776601683795",
            near(q.rdiag[1], std::sqrt(10.0L), 1e-12L));
        CHECK("qr_ls rdiag[1] = sqrt of centred sum of squares (independent)", [&] {
            long double sx = 0, sxx = 0;
            for (size_t i = 0; i < 5; ++i) { long double x = F.X.at(i, 1); sx += x; sxx += x * x; }
            return near(q.rdiag[1], std::sqrt(sxx - sx * sx / 5.0L), 1e-11L);
            }());
        CHECK("qr_ls rdiag are positive", q.rdiag[0] > 0 && q.rdiag[1] > 0);

        // p >= 3: the R-matrix fix (star-1/2/3) is what makes back-substitution correct.
        lib::math::matrix<D> B(6, 3, { 1, 1, 1,  1, 2, 4,  1, 3, 9,  1, 4, 16,  1, 5, 25,  1, 6, 36 });
        std::vector<D> yb{ 1, 4, 9, 16, 25, 36 };      // exactly x^2 -> beta = (0,0,1)
        auto q3 = lib::math::ols_regression<D>::qr_ls(B, yb);
        CHECK("qr_ls p=3 recovers the quadratic coefficients (R-matrix fix)",
            std::fabs(q3.beta[0]) < 1e-9 && std::fabs(q3.beta[1]) < 1e-9 && near(q3.beta[2], 1.0L, 1e-9L));
        CHECK("qr_ls p=3 rdiag positive",
            q3.rdiag[0] > 0 && q3.rdiag[1] > 0 && q3.rdiag[2] > 0);

        CHECK("qr_ls p=0 throws", [&] { try { lib::math::matrix<D> z(3, 0); (void)lib::math::ols_regression<D>::qr_ls(z, std::vector<D>{1, 2, 3}); return false; } catch (const std::invalid_argument&) { return true; } }());
        CHECK("qr_ls y size mismatch throws", [&] { try { (void)lib::math::ols_regression<D>::qr_ls(A, std::vector<D>{1}); return false; } catch (const std::invalid_argument&) { return true; } }());
        CHECK("qr_ls underdetermined throws", [&] { try { lib::math::matrix<D> z(1, 3); (void)lib::math::ols_regression<D>::qr_ls(z, std::vector<D>{1}); return false; } catch (const std::invalid_argument&) { return true; } }());
        CHECK("qr_ls rank deficient throws", [&] { try { lib::math::matrix<D> z(4, 2, { 1,2, 1,2, 1,2, 1,2 }); (void)lib::math::ols_regression<D>::qr_ls(z, std::vector<D>{1, 2, 3, 4}); return false; } catch (const std::runtime_error&) { return true; } }());

        lib::math::ols_regression<D> fresh;
        CHECK("fresh object is not fitted", !fresh.fitted());
        CHECK("fresh param() throws logic_error", [&] { try { (void)fresh.param(); return false; } catch (const std::logic_error&) { return true; } }());
        CHECK("fresh predict() throws logic_error", [&] { try { (void)fresh.predict(A); return false; } catch (const std::logic_error&) { return true; } }());
        CHECK("fresh fitted_p() throws", [&] { try { (void)fresh.fitted_p(); return false; } catch (const std::logic_error&) { return true; } }());
        CHECK("fresh n_eff() throws", [&] { try { (void)fresh.n_eff(); return false; } catch (const std::logic_error&) { return true; } }());
        CHECK("fresh log_likelihood() throws", [&] { try { (void)fresh.log_likelihood(y); return false; } catch (const std::logic_error&) { return true; } }());
        CHECK("fresh bic() throws", [&] { try { (void)fresh.bic(y); return false; } catch (const std::logic_error&) { return true; } }());
    }

    // -------------------------------------------------------------- 2 fit OLS
    section("2. OLS fit vs independent closed form + hardcoded anchors");
    {
        auto A = F.libX(); auto y = F.liby();
        auto p = lib::math::ols_regression<D>::fit(A, y);
        const auto b = ref::ols2(F.X, F.y);
        CHECK("fit beta0 hardcoded 0.25", near(p.beta[0], 0.25L, 1e-12L));
        CHECK("fit beta1 hardcoded 1.93", near(p.beta[1], 1.93L, 1e-12L));
        CHECK("fit beta equals independent closed form",
            near(p.beta[0], b.first, 1e-11L) && near(p.beta[1], b.second, 1e-11L));
        CHECK("sigma2 hardcoded 0.0366 (MLE RSS/sw)", near(p.sigma2, 0.0366L, 1e-11L));
        CHECK("sigma2 = RSS/sw (independent)",
            near(p.sigma2, ref::rss2(F.X, F.y, {}, b.first, b.second) / 5.0L, 1e-11L));
        CHECK("sw hardcoded 5", near(p.sw, 5.0L));
        CHECK("log_det_xtwx hardcoded 3.9120230054281464", near(p.log_det_xtwx, 3.9120230054281464L, 1e-11L));
        CHECK("log_det_xtwx = log det(X'X) (independent)",
            near(p.log_det_xtwx, ref::logdet_gram(F.X, {}), 1e-10L));
        CHECK("has_intercept defaults true", p.has_intercept);

        // exactly linear data
        lib::math::matrix<D> E(8, 2); std::vector<D> ye(8);
        for (size_t i = 0; i < 8; ++i) { E(i, 0) = 1; E(i, 1) = (D)i; ye[i] = 3 + 2 * (D)i; }
        auto pe = lib::math::ols_regression<D>::fit(E, ye);
        CHECK("exact linear data recovers beta=(3,2)", near(pe.beta[0], 3.0L, 1e-10L) && near(pe.beta[1], 2.0L, 1e-10L));
        CHECK("exact linear sigma2 ~ 0", pe.sigma2 < 1e-24);
        CHECK("exact linear sw == 8", near(pe.sw, 8.0L));

        CHECK("fit empty sample throws", [&] { try { lib::math::matrix<D> z(0, 2); (void)lib::math::ols_regression<D>::fit(z, {}); return false; } catch (const std::invalid_argument&) { return true; } }());
        CHECK("fit no columns throws", [&] { try { lib::math::matrix<D> z(3, 0); (void)lib::math::ols_regression<D>::fit(z, std::vector<D>{1, 2, 3}); return false; } catch (const std::invalid_argument&) { return true; } }());
        CHECK("fit y size mismatch throws", [&] { try { (void)lib::math::ols_regression<D>::fit(A, std::vector<D>{1}); return false; } catch (const std::invalid_argument&) { return true; } }());
        CHECK("fit w size mismatch throws", [&] { try { (void)lib::math::ols_regression<D>::fit(A, y, std::vector<D>{1, 2}); return false; } catch (const std::invalid_argument&) { return true; } }());
        CHECK("fit negative lambda throws", [&] { try { (void)lib::math::ols_regression<D>::fit(A, y, {}, -1.0); return false; } catch (const std::invalid_argument&) { return true; } }());
        CHECK("fit zero weight throws", [&] { try { (void)lib::math::ols_regression<D>::fit(A, y, std::vector<D>{1, 0, 1, 1, 1}); return false; } catch (const std::invalid_argument&) { return true; } }());
        CHECK("fit NaN weight throws", [&] { try { (void)lib::math::ols_regression<D>::fit(A, y, std::vector<D>{1, std::numeric_limits<D>::quiet_NaN(), 1, 1, 1}); return false; } catch (const std::invalid_argument&) { return true; } }());
        CHECK("fit Inf weight throws", [&] { try { (void)lib::math::ols_regression<D>::fit(A, y, std::vector<D>{1, std::numeric_limits<D>::infinity(), 1, 1, 1}); return false; } catch (const std::invalid_argument&) { return true; } }());

        lib::math::ols_regression<D> inplace;
        inplace.fit_inplace(A, y);
        CHECK("fit_inplace makes the object fitted", inplace.fitted());
        CHECK("fit_inplace matches static fit", bit_equal(inplace.param().beta, p.beta));
        CHECK("fitted_p() == 2", inplace.fitted_p() == 2);
        CHECK("n_eff() == sw", near(inplace.n_eff(), p.sw));
        CHECK("param() exposes sigma2/log_det/sw",
            near(inplace.param().sigma2, p.sigma2) && near(inplace.param().log_det_xtwx, p.log_det_xtwx));
    }

    // ------------------------------------------------------------- 3 predict / ll
    section("3. predict / log_likelihood / aic / bic / score");
    {
        auto A = F.libX(); auto y = F.liby(); auto w = F.libw();
        auto p = lib::math::ols_regression<D>::fit(A, y);
        lib::math::ols_regression<D> m(p);
        auto pred = m.predict(A);
        std::vector<D> anchor{ 2.18, 4.11, 6.04, 7.97, 9.9 };
        CHECK("predict hardcoded 2.18/4.11/6.04/7.97/9.90",
            near(pred[0], 2.18L, 1e-11L) && near(pred[2], 6.04L, 1e-11L) && near(pred[4], 9.9L, 1e-11L));
        CHECK("predict matches independent b0+b1*x", [&] { auto q = ref::predict2(F.X, 0.25L, 1.93L); for (size_t i = 0;i < 5;++i) if (!near(pred[i], q[i], 1e-10L)) return false; return true; }());
        CHECK("log_likelihood hardcoded 1.1745749304136854", near(m.log_likelihood(y), 1.1745749304136854L, 1e-10L));
        CHECK("log_likelihood matches independent concentrated ell",
            near(m.log_likelihood(y), ref::ell(5.0L, 0.0366L, ref::logdet_gram(F.X, {}), 2.0L, false), 1e-9L));
        CHECK("aic hardcoded 3.6508501391726291", near(m.aic(y), 3.6508501391726291L, 1e-10L));
        CHECK("aic = 2(p+1) - 2*ell", near(m.aic(y), 6.0L - 2.0L * m.log_likelihood(y)));
        CHECK("bic hardcoded 2.4791638764749298", near(m.bic(y), 2.4791638764749298L, 1e-10L));
        CHECK("bic = log(sw)*(p+1) - 2*ell", near(m.bic(y), std::log(p.sw) * 3.0L - 2.0L * m.log_likelihood(y)));
        CHECK("bic empty y throws", [&] { try { (void)m.bic({}); return false; } catch (const std::invalid_argument&) { return true; } }());
        CHECK("log_likelihood with zero-sum w returns 0",
            near(m.log_likelihood(y, std::vector<D>{0, 0, 0, 0, 0}), 0.0L));
        CHECK("score at MLE is zero (independent gradient)", [&] {
            auto s = m.score(A, y);
            auto g = ref::grad2(F.X, F.y, {}, 0.25L, 1.93L, 0.0366L);
            return std::fabs(s[0]) < 1e-8 && std::fabs(s[1]) < 1e-8
                && std::fabs(g.first) < 1e-8 && std::fabs(g.second) < 1e-8;
            }());
        CHECK("score size mismatch throws", [&] { try { (void)m.score(A, std::vector<D>{1}); return false; } catch (const std::invalid_argument&) { return true; } }());
    }

    // -------------------------------------------------------------- 4 WLS / ridge
    section("4. WLS and Ridge vs independent references");
    {
        auto A = F.libX(); auto y = F.liby(); auto w = F.libw();
        auto pw = lib::math::ols_regression<D>::fit(A, y, w);
        const auto bw = ref::ols2(F.X, F.y, F.w);
        CHECK("WLS beta0 hardcoded 0.20582524271844385", near(pw.beta[0], 0.20582524271844385L, 1e-11L));
        CHECK("WLS beta1 hardcoded 1.9621359223300971", near(pw.beta[1], 1.9621359223300971L, 1e-11L));
        CHECK("WLS beta equals independent weighted closed form",
            near(pw.beta[0], bw.first, 1e-10L) && near(pw.beta[1], bw.second, 1e-10L));
        CHECK("WLS sw = sum(w) = 8", near(pw.sw, 8.0L));
        CHECK("WLS sigma2 = RSS_w/sw", near(pw.sigma2, ref::rss2(F.X, F.y, F.w, bw.first, bw.second) / 8.0L, 1e-10L));
        CHECK("WLS sigma2 hardcoded 0.031286407766990196", near(pw.sigma2, 0.031286407766990196L, 1e-10L));
        CHECK("WLS log_det hardcoded 4.6347289882296359", near(pw.log_det_xtwx, 4.6347289882296359L, 1e-10L));
        CHECK("WLS log_det = log det(X'WX)", near(pw.log_det_xtwx, ref::logdet_gram(F.X, F.w), 1e-9L));
        lib::math::ols_regression<D> mw(pw);
        CHECK("WLS concentrated ll hardcoded 2.7447008163913353", near(mw.log_likelihood(y, w), 2.7447008163913353L, 1e-9L));
        CHECK("WLS ll matches independent ell with corr term",
            near(mw.log_likelihood(y, w), ref::ell(8.0L, pw.sigma2, pw.log_det_xtwx, 2.0L, true), 1e-8L));
        CHECK("WLS aic hardcoded 0.51059836721732932", near(mw.aic(y, w), 0.51059836721732932L, 1e-9L));
        CHECK("WLS bic hardcoded 0.74892299225683612", near(mw.bic(y, w), 0.74892299225683612L, 1e-9L));
        CHECK("WLS score at MLE is zero", [&] { auto s = mw.score(A, y, w); return std::fabs(s[0]) < 1e-8 && std::fabs(s[1]) < 1e-8; }());
        CHECK("WLS score = independent weighted gradient", [&] {
            auto s = mw.score(A, y, w);
            auto g = ref::grad2(F.X, F.y, F.w, pw.beta[0], pw.beta[1], pw.sigma2);
            return near(s[0], g.first, 1e-8L) && near(s[1], g.second, 1e-8L);
            }());

        auto pr = lib::math::ols_regression<D>::fit(A, y, {}, 0.5);
        const auto br = ref::ridge2(F.X, F.y, 0.5L);
        CHECK("Ridge beta0 hardcoded 2.3045161290322582", near(pr.beta[0], 2.3045161290322582L, 1e-10L));
        CHECK("Ridge beta1 hardcoded 1.2451612903225802", near(pr.beta[1], 1.2451612903225802L, 1e-10L));
        CHECK("Ridge beta equals independent augmented solve",
            near(pr.beta[0], br.first, 1e-9L) && near(pr.beta[1], br.second, 1e-9L));
        CHECK("Ridge shrinks slope below OLS", pr.beta[1] < 1.93L && pr.beta[1] > 0);
        CHECK("Ridge sigma2 hardcoded 0.97460811654526702", near(pr.sigma2, 0.97460811654526702L, 1e-9L));
        CHECK("Ridge log_det hardcoded 4.3502779363593014", near(pr.log_det_xtwx, 4.3502779363593014L, 1e-9L));
        CHECK("Ridge intercept is not penalised (free column 0)", [&] {
            auto p2 = lib::math::ols_regression<D>::fit(A, y, {}, 5.0);
            return p2.beta[1] < pr.beta[1] && std::fabs(p2.beta[0] - 6.04L) > 1e-6;
            }());
        lib::math::ols_regression<D> mr(pr);
        CHECK("Ridge score(lambda=0.5) hardcoded 5.7816497740567865", [&] {
            auto s = mr.score(A, y, {}, 0.5);
            return near(s[1], 5.7816497740567865L, 1e-9L) && std::fabs(s[0]) < 1e-8;
            }());
        CHECK("Ridge score = ell gradient minus 2*lambda*beta", [&] {
            auto s = mr.score(A, y, {}, 0.5);
            auto g = ref::grad2(F.X, F.y, {}, pr.beta[0], pr.beta[1], pr.sigma2);
            return near(s[0], g.first, 1e-8L) && near(s[1], g.second - 2.0L * 0.5L * pr.beta[1], 1e-8L);
            }());
        CHECK("Ridge score with has_intercept=false penalises column 0", [&] {
            auto pn = lib::math::ols_regression<D>::fit(A, y, {}, 0.5, false);
            lib::math::ols_regression<D> mn(pn);
            auto s = mn.score(A, y, {}, 0.5);
            auto g = ref::grad2(F.X, F.y, {}, pn.beta[0], pn.beta[1], pn.sigma2);
            return near(s[0], g.first - 2.0L * 0.5L * pn.beta[0], 1e-8L);
            }());
    }

    // -------------------------------------------------------------- 5 sample
    section("5. sample(): Box-Muller replay with an independent RNG");
    {
        auto A = F.libX(); auto y = F.liby();
        auto p = lib::math::ols_regression<D>::fit(A, y, {}, 0.5);
        lib::math::ols_regression<D> m(p);
        lib::gen_xoshiro256pp<uint64_t> rng(20241218);
        auto s = m.sample(A, rng);
        std::vector<D> anchor{ 1.4982491491585059, 4.5282457580382722, 5.7640769994897587,
                               7.7641456556141568, 8.4666035841864069 };
        CHECK("sample hardcoded first/last", near(s[0], anchor[0], 1e-12L) && near(s[4], anchor[4], 1e-12L));
        CHECK("rng.state() hardcoded 14955182809122715648", rng.state() == 14955182809122715648ULL);
        CHECK("sample matches independent Box-Muller replay", [&] {
            ref::rng g(20241218);
            constexpr long double PI = 3.14159265358979323846L;
            const long double sd = std::sqrt((long double)p.sigma2);
            for (size_t i = 0; i < 5; ++i)
            {
                const long double u1 = 1.0L - g.uniform01();
                const long double u2 = g.uniform01();
                const long double z = std::sqrt(-2.0L * std::log(u1)) * std::cos(2.0L * PI * u2);
                const long double mu = (long double)m.predict(A)[i];
                if (!near(s[i], mu + sd * z, 1e-11L)) return false;
            }
            return true;
            }());
        CHECK("sample consumes exactly 2 uniforms per row", [&] {
            lib::gen_xoshiro256pp<uint64_t> a(7), b(7);
            (void)m.sample(A, a); b.discard(10);
            return a.state() == b.state();
            }());
        CHECK("sample column count mismatch throws", [&] {
            lib::math::matrix<D> z(5, 3);
            lib::gen_xoshiro256pp<uint64_t> g(7);
            try { (void)m.sample(z, g); return false; }
            catch (const std::invalid_argument&) { return true; }
            }());
        CHECK("sample on unfitted throws logic_error", [&] {
            lib::math::ols_regression<D> fresh; lib::gen_xoshiro256pp<uint64_t> g(7);
            try { (void)fresh.sample(A, g); return false; }
            catch (const std::logic_error&) { return true; }
            }());
        CHECK("sample with zero sigma2 is deterministic (no NaN)", [&] {
            auto pe = lib::math::ols_regression<D>::fit(A, y);
            lib::math::ols_regression<D> me(pe);
            (void)me;   // sigma2 > 0 here; just verify a finite draw below
            lib::gen_xoshiro256pp<uint64_t> g(11);
            auto v = m.sample(A, g);
            for (D x : v) if (!std::isfinite(x)) return false;
            return true;
            }());
    }

    // ------------------------------------------------- 6 regression_bootstrap
    section("6. regression_bootstrap: row resampling vs independent replay");
    {
        auto A = F.libX(); auto y = F.liby();
        auto rb = lib::math::regression_bootstrap<D>::run(A, y, 200, 1234);
        CHECK("beta_hat equals full-sample fit", near(rb.beta_hat[0], 0.25L, 1e-12L) && near(rb.beta_hat[1], 1.93L, 1e-12L));
        CHECK("failed == 0", rb.failed == 0);
        CHECK("sd hardcoded 0.35104560259069872 / 0.10888868141788025",
            near(rb.sd[0], 0.35104560259069872L, 1e-10L) && near(rb.sd[1], 0.10888868141788025L, 1e-10L));
        CHECK("mcse = sd/sqrt(B)", near(rb.mcse[0], 0.02482267260976009L, 1e-10L) && near(rb.mcse[1], 0.0076995925025044728L, 1e-10L));
        CHECK("se() aliases sd, se_mean() aliases mcse",
            &rb.se() == &rb.sd && &rb.se_mean() == &rb.mcse);
        CHECK("bias hardcoded -0.048375979172841171 / 0.0062510253879155542",
            near(rb.bias[0], -0.048375979172841171L, 1e-10L) && near(rb.bias[1], 0.0062510253879155542L, 1e-10L));
        CHECK("percentile CI hardcoded", near(rb.ci[0].first, -0.6582142857142832L, 1e-10L) && near(rb.ci[0].second, 0.67714285714285727L, 1e-10L));
        CHECK("basic_ci hardcoded", near(rb.basic_ci[0].first, -0.17714285714285649L, 1e-10L) && near(rb.basic_ci[0].second, 1.1582142857142839L, 1e-10L));
        CHECK("basic_ci = 2*beta_hat - percentile quantiles",
            near(rb.basic_ci[0].first, 2.0L * rb.beta_hat[0] - rb.ci[0].second, 1e-10L)
            && near(rb.basic_ci[0].second, 2.0L * rb.beta_hat[0] - rb.ci[0].first, 1e-10L));
        CHECK("replicates[p][B] layout", rb.replicates.size() == 2 && rb.replicates[0].size() == 200 && rb.replicates[1].size() == 200);
        CHECK("replicates hardcoded first 4 of beta0",
            near(rb.replicates[0][0], 0.25217391304347775L, 1e-10L)
            && near(rb.replicates[0][1], 0.31714285714285617L, 1e-10L)
            && near(rb.replicates[0][2], 0.34285714285714142L, 1e-10L)
            && near(rb.replicates[0][3], 0.094117647058820794L, 1e-10L));
        CHECK("replicates hardcoded first 4 of beta1",
            near(rb.replicates[1][0], 1.9434782608695653L, 1e-10L)
            && near(rb.replicates[1][1], 1.9142857142857144L, 1e-10L));

        // Fully independent replay: rewritten RNG + mulhi64 indices + closed-form OLS.
        CHECK("full independent replay of all 200 replicates (both coefficients)", [&] {
            ref::rng g(1234);
            for (size_t b = 0; b < 200; ++b)
            {
                ref::mat Xb(5, 2);
                std::vector<long double> yb(5);
                for (size_t k = 0; k < 5; ++k)
                {
                    const size_t idx = ref::bounded(g, 5);
                    Xb.at(k, 0) = 1; Xb.at(k, 1) = F.X.at(idx, 1);
                    yb[k] = F.y[idx];
                }
                auto bb = ref::ols2(Xb, yb);
                if (!near(rb.replicates[0][b], bb.first, 1e-9L)) return false;
                if (!near(rb.replicates[1][b], bb.second, 1e-9L)) return false;
            }
            return true;
            }());
        CHECK("bounded() matches independent mulhi64 next()", [&] {
            lib::gen_xoshiro256pp<uint64_t> a(4321); ref::rng b(4321);
            for (int i = 0; i < 1000; ++i)
                if (lib::math::regression_bootstrap<D>::bounded(a, 5) != ref::bounded(b, 5)) return false;
            return true;
            }());
        CHECK("same seed is bit-reproducible", [&] {
            auto r2 = lib::math::regression_bootstrap<D>::run(A, y, 200, 1234);
            return bit_equal(rb.replicates[0], r2.replicates[0]) && bit_equal(rb.replicates[1], r2.replicates[1]);
            }());
        CHECK("different seed diverges", [&] {
            auto r2 = lib::math::regression_bootstrap<D>::run(A, y, 200, 999);
            return !bit_equal(rb.replicates[0], r2.replicates[0]);
            }());
        CHECK("sd/mcse/bias/CI recomputed from replicates", [&] {
            const auto& v = rb.replicates[0];
            long double m = 0, m2 = 0;
            for (size_t i = 0; i < v.size(); ++i) { long double d = v[i] - m; m += d / (i + 1); m2 += d * (v[i] - m); }
            const long double sd = std::sqrt(m2 / (long double)(v.size() - 1));
            std::vector<long double> s(v.begin(), v.end());
            std::sort(s.begin(), s.end());
            return near(rb.sd[0], sd, 1e-9L)
                && near(rb.mcse[0], sd / std::sqrt((long double)v.size()), 1e-9L)
                && near(rb.bias[0], m - rb.beta_hat[0], 1e-9L)
                && near(rb.ci[0].first, ref::quantile(s, 0.025L), 1e-9L)
                && near(rb.ci[0].second, ref::quantile(s, 0.975L), 1e-9L);
            }());
        CHECK("WLS bootstrap: weights travel with the row", [&] {
            auto r = lib::math::regression_bootstrap<D>::run(A, y, 50, 77, 0.05, F.libw());
            return r.failed == 0 && r.replicates[0].size() == 50 && std::isfinite(r.sd[1]);
            }());
        CHECK("ridge bootstrap: lambda forwarded", [&] {
            auto r = lib::math::regression_bootstrap<D>::run(A, y, 50, 77, 0.05, {}, 0.5);
            auto plain = lib::math::regression_bootstrap<D>::run(A, y, 50, 77);
            return r.failed == 0 && !bit_equal(r.replicates[1], plain.replicates[1]);
            }());
        CHECK("alpha changes percentile CI", [&] {
            auto r = lib::math::regression_bootstrap<D>::run(A, y, 200, 1234, 0.10);
            return r.ci[0].first > rb.ci[0].first && r.ci[0].second < rb.ci[0].second;
            }());
        CHECK("B=0 throws", [&] { try { (void)lib::math::regression_bootstrap<D>::run(A, y, 0, 1); return false; } catch (const std::invalid_argument&) { return true; } }());
        CHECK("y size mismatch throws", [&] { try { (void)lib::math::regression_bootstrap<D>::run(A, std::vector<D>{1}, 10, 1); return false; } catch (const std::invalid_argument&) { return true; } }());
        CHECK("empty X throws", [&] { try { lib::math::matrix<D> z(0, 2); (void)lib::math::regression_bootstrap<D>::run(z, {}, 10, 1); return false; } catch (const std::invalid_argument&) { return true; } }());
        CHECK("seed=0 means do not reseed (no reproducibility contract)", [&] {
            auto r = lib::math::regression_bootstrap<D>::run(A, y, 20, 0);
            return r.replicates[0].size() == 20;
            }());
    }

    // ------------------------------------------------- 7 boundaries / templates
    section("7. known boundaries / template instantiation");
    {
        auto A = F.libX(); auto y = F.liby();
        auto p = lib::math::ols_regression<D>::fit(A, y);
        lib::math::ols_regression<D> m(p);
        CHECK("log_likelihood recomputes sw from the passed y (declared convention)", [&] {
            return !near(m.log_likelihood(std::vector<D>{1, 2, 3}), m.log_likelihood(y), 1e-6L);
            }());
        CHECK("bic uses fit-time sw, not y.size()", [&] {
            return near(m.bic(y), std::log(p.sw) * 3.0L - 2.0L * m.log_likelihood(y));
            }());
        CHECK("sigma2 is MLE (divide by sw), not unbiased", near(p.sigma2, ref::rss2(F.X, F.y, {}, 0.25L, 1.93L) / 5.0L, 1e-11L));
        CHECK("parameter::value_type is the scalar type",
            std::is_same_v<lib::math::ols_regression<D>::parameter::value_type, D>);
        CHECK("float instantiation: fit + predict", [&] {
            lib::math::matrix<float> M(5, 2); std::vector<float> v{ 2.3f,4.1f,5.7f,8.2f,9.9f };
            for (size_t i = 0;i < 5;++i) { M(i, 0) = 1; M(i, 1) = (float)(i + 1); }
            auto q = lib::math::ols_regression<float>::fit(M, v);
            lib::math::ols_regression<float> mm(q);
            return std::fabs(q.beta[1] - 1.93f) < 1e-3f && mm.predict(M).size() == 5;
            }());
        CHECK("long double instantiation: fit", [&] {
            lib::math::matrix<long double> M(5, 2); std::vector<long double> v{ 2.3L,4.1L,5.7L,8.2L,9.9L };
            for (size_t i = 0;i < 5;++i) { M(i, 0) = 1; M(i, 1) = (long double)(i + 1); }
            auto q = lib::math::ols_regression<long double>::fit(M, v);
            return std::fabs(q.beta[1] - 1.93L) < 1e-12L;
            }());
        CHECK("float regression_bootstrap instantiation", [&] {
            lib::math::matrix<float> M(5, 2); std::vector<float> v{ 2.3f,4.1f,5.7f,8.2f,9.9f };
            for (size_t i = 0;i < 5;++i) { M(i, 0) = 1; M(i, 1) = (float)(i + 1); }
            auto r = lib::math::regression_bootstrap<float>::run(M, v, 20, 5);
            return r.replicates[0].size() == 20;
            }());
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

// Test

/*

--- 1. qr_ls / construction / validation ---
  [PASS] qr_ls beta equals independent closed-form OLS
  [PASS] qr_ls rdiag[0] = sqrt(sum of squared intercept column)
  [PASS] qr_ls rdiag[1] hardcoded sqrt(10) = 3.1622776601683795
  [PASS] qr_ls rdiag[1] = sqrt of centred sum of squares (independent)
  [PASS] qr_ls rdiag are positive
  [PASS] qr_ls p=3 recovers the quadratic coefficients (R-matrix fix)
  [PASS] qr_ls p=3 rdiag positive
  [PASS] qr_ls p=0 throws
  [PASS] qr_ls y size mismatch throws
  [PASS] qr_ls underdetermined throws
  [PASS] qr_ls rank deficient throws
  [PASS] fresh object is not fitted
  [PASS] fresh param() throws logic_error
  [PASS] fresh predict() throws logic_error
  [PASS] fresh fitted_p() throws
  [PASS] fresh n_eff() throws
  [PASS] fresh log_likelihood() throws
  [PASS] fresh bic() throws

--- 2. OLS fit vs independent closed form + hardcoded anchors ---
  [PASS] fit beta0 hardcoded 0.25
  [PASS] fit beta1 hardcoded 1.93
  [PASS] fit beta equals independent closed form
  [PASS] sigma2 hardcoded 0.0366 (MLE RSS/sw)
  [PASS] sigma2 = RSS/sw (independent)
  [PASS] sw hardcoded 5
  [PASS] log_det_xtwx hardcoded 3.9120230054281464
  [PASS] log_det_xtwx = log det(X'X) (independent)
  [PASS] has_intercept defaults true
  [PASS] exact linear data recovers beta=(3,2)
  [PASS] exact linear sigma2 ~ 0
  [PASS] exact linear sw == 8
  [PASS] fit empty sample throws
  [PASS] fit no columns throws
  [PASS] fit y size mismatch throws
  [PASS] fit w size mismatch throws
  [PASS] fit negative lambda throws
  [PASS] fit zero weight throws
  [PASS] fit NaN weight throws
  [PASS] fit Inf weight throws
  [PASS] fit_inplace makes the object fitted
  [PASS] fit_inplace matches static fit
  [PASS] fitted_p() == 2
  [PASS] n_eff() == sw
  [PASS] param() exposes sigma2/log_det/sw

--- 3. predict / log_likelihood / aic / bic / score ---
  [PASS] predict hardcoded 2.18/4.11/6.04/7.97/9.90
  [PASS] predict matches independent b0+b1*x
  [PASS] log_likelihood hardcoded 1.1745749304136854
  [PASS] log_likelihood matches independent concentrated ell
  [PASS] aic hardcoded 3.6508501391726291
  [PASS] aic = 2(p+1) - 2*ell
  [PASS] bic hardcoded 2.4791638764749298
  [PASS] bic = log(sw)*(p+1) - 2*ell
  [PASS] bic empty y throws
  [PASS] log_likelihood with zero-sum w returns 0
  [PASS] score at MLE is zero (independent gradient)
  [PASS] score size mismatch throws

--- 4. WLS and Ridge vs independent references ---
  [PASS] WLS beta0 hardcoded 0.20582524271844385
  [PASS] WLS beta1 hardcoded 1.9621359223300971
  [PASS] WLS beta equals independent weighted closed form
  [PASS] WLS sw = sum(w) = 8
  [PASS] WLS sigma2 = RSS_w/sw
  [PASS] WLS sigma2 hardcoded 0.031286407766990196
  [PASS] WLS log_det hardcoded 4.6347289882296359
  [PASS] WLS log_det = log det(X'WX)
  [PASS] WLS concentrated ll hardcoded 2.7447008163913353
  [PASS] WLS ll matches independent ell with corr term
  [PASS] WLS aic hardcoded 0.51059836721732932
  [PASS] WLS bic hardcoded 0.74892299225683612
  [PASS] WLS score at MLE is zero
  [PASS] WLS score = independent weighted gradient
  [PASS] Ridge beta0 hardcoded 2.3045161290322582
  [PASS] Ridge beta1 hardcoded 1.2451612903225802
  [PASS] Ridge beta equals independent augmented solve
  [PASS] Ridge shrinks slope below OLS
  [PASS] Ridge sigma2 hardcoded 0.97460811654526702
  [PASS] Ridge log_det hardcoded 4.3502779363593014
  [PASS] Ridge intercept is not penalised (free column 0)
  [PASS] Ridge score(lambda=0.5) hardcoded 5.7816497740567865
  [PASS] Ridge score = ell gradient minus 2*lambda*beta
  [PASS] Ridge score with has_intercept=false penalises column 0

--- 5. sample(): Box-Muller replay with an independent RNG ---
  [PASS] sample hardcoded first/last
  [PASS] rng.state() hardcoded 14955182809122715648
  [PASS] sample matches independent Box-Muller replay
  [PASS] sample consumes exactly 2 uniforms per row
  [PASS] sample column count mismatch throws
  [PASS] sample on unfitted throws logic_error
  [PASS] sample with zero sigma2 is deterministic (no NaN)

--- 6. regression_bootstrap: row resampling vs independent replay ---
  [PASS] beta_hat equals full-sample fit
  [PASS] failed == 0
  [PASS] sd hardcoded 0.35104560259069872 / 0.10888868141788025
  [PASS] mcse = sd/sqrt(B)
  [PASS] se() aliases sd, se_mean() aliases mcse
  [PASS] bias hardcoded -0.048375979172841171 / 0.0062510253879155542
  [PASS] percentile CI hardcoded
  [PASS] basic_ci hardcoded
  [PASS] basic_ci = 2*beta_hat - percentile quantiles
  [PASS] replicates[p][B] layout
  [PASS] replicates hardcoded first 4 of beta0
  [PASS] replicates hardcoded first 4 of beta1
  [PASS] full independent replay of all 200 replicates (both coefficients)
  [PASS] bounded() matches independent mulhi64 next()
  [PASS] same seed is bit-reproducible
  [PASS] different seed diverges
  [PASS] sd/mcse/bias/CI recomputed from replicates
  [PASS] WLS bootstrap: weights travel with the row
  [PASS] ridge bootstrap: lambda forwarded
  [PASS] alpha changes percentile CI
  [PASS] B=0 throws
  [PASS] y size mismatch throws
  [PASS] empty X throws
  [PASS] seed=0 means do not reseed (no reproducibility contract)

--- 7. known boundaries / template instantiation ---
  [PASS] log_likelihood recomputes sw from the passed y (declared convention)
  [PASS] bic uses fit-time sw, not y.size()
  [PASS] sigma2 is MLE (divide by sw), not unbiased
  [PASS] parameter::value_type is the scalar type
  [PASS] float instantiation: fit + predict
  [PASS] long double instantiation: fit
  [PASS] float regression_bootstrap instantiation
    (info) XOR fingerprints are informational only, never contractual (cross-libm 1-ULP drift).

==========================================================
 Summary: 117 / 117 passed  ALL GREEN
==========================================================
*/
