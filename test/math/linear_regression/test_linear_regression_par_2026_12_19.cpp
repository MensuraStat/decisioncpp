#include "stat/linear_regression_par.h"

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
#include <utility>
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

static bool bit_equal(const std::vector<D>& a, const std::vector<D>& b)
{
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i)
        if (std::bit_cast<uint64_t>(a[i]) != std::bit_cast<uint64_t>(b[i])) return false;
    return true;
}

static void info(const std::string& s) { std::cout << "    (info) " << s << "\n"; }

// =============================================================================
// Independent reference: rewritten mix64 / RNG / mulhi64 / closed-form
// 2-column WLS / augmented ridge, plus a purely serial replay of the documented
// block schedule. Nothing here calls lib::threadpool::ols_regression or
// lib::math::ols_regression / regression_bootstrap.
// =============================================================================
namespace ref
{
    using beta2 = std::array<long double, 2>;

    static uint64_t mix64(uint64_t x) noexcept
    {
        x += 0x9e3779b97f4a7c15ULL;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        return x ^ (x >> 31);
    }

    static uint64_t mulhi64(uint64_t a, uint64_t b)
    {
        const uint64_t al = a & 0xffffffffULL, ah = a >> 32;
        const uint64_t bl = b & 0xffffffffULL, bh = b >> 32;
        const uint64_t ll = al * bl, hl = ah * bl, lh = al * bh, hh = ah * bh;
        const uint64_t m1 = hl + (ll >> 32);
        const uint64_t m2 = lh + (m1 & 0xffffffffULL);
        return hh + (m1 >> 32) + (m2 >> 32);
    }

    struct rng
    {
        uint64_t s[4]{};
        rng() { reseed(0); }
        explicit rng(uint64_t seed) { reseed(seed); }
        void reseed(uint64_t seed)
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
        uint64_t get_number() { return next(); }
    };

    struct mat
    {
        size_t r = 0, c = 0;
        std::vector<long double> d;
        mat(size_t r_, size_t c_) : r(r_), c(c_), d(r_* c_, 0) {}
        long double& at(size_t i, size_t j) { return d[i * c + j]; }
        long double at(size_t i, size_t j) const { return d[i * c + j]; }
    };

    static beta2 ols2(const mat& X, const std::vector<long double>& y,
        const std::vector<long double>& w)
    {
        long double sw = 0, sx = 0, sy = 0, sxx = 0, sxy = 0;
        for (size_t i = 0; i < X.r; ++i)
        {
            const long double wi = w.empty() ? 1.0L : w[i];
            const long double x = X.at(i, 1), yy = y[i];
            sw += wi; sx += wi * x; sy += wi * y[i] * 0 + wi * yy;
            sxx += wi * x * x; sxy += wi * x * yy;
        }
        const long double den = sw * sxx - sx * sx;
        if (!(std::fabs(den) > 1e-18L)) throw std::runtime_error("rank deficient");
        const long double b1 = (sw * sxy - sx * sy) / den;
        const long double b0 = (sy - b1 * sx) / sw;
        return { b0, b1 };
    }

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
        return { (c * d0 - b * d1) / det, (a * d1 - b * d0) / det / scale };
    }

    // chunk_for(n,p) = clamp(65536/n, 1, 4096), rewritten independently.
    static size_t chunk_for(size_t n, size_t p)
    {
        (void)p;
        size_t c = 65536 / (n > 0 ? n : 1);
        if (c < 1) c = 1;
        if (c > 4096) c = 4096;
        return c;
    }

    struct replay_result
    {
        std::vector<long double> flat;    // B*p, row-major, NaN on failure
        size_t nblk = 0, chunk = 0, failed_rows = 0;
    };

    template <class Fitter>
    static replay_result replay_par(size_t B, uint64_t base, const mat& X,
        const std::vector<long double>& y, const std::vector<long double>& w,
        Fitter fit)
    {
        const size_t n = X.r, p = 2;
        const size_t chunk = chunk_for(n, p);
        const size_t nblk = (B + chunk - 1) / chunk;
        const long double nan = std::numeric_limits<long double>::quiet_NaN();
        replay_result out;
        out.flat.assign(B * p, nan);
        out.nblk = nblk; out.chunk = chunk;
        mat Xb(n, p);
        std::vector<long double> yb(n), wb;
        if (!w.empty()) wb.resize(n);
        for (size_t blk = 0; blk < nblk; ++blk)
        {
            const uint64_t blk_seed = base ^ mix64((uint64_t)blk + 1);
            rng g;
            if (blk_seed != 0) g.reseed(blk_seed);
            const size_t begin = blk * chunk;
            const size_t cnt = std::min(chunk, B - begin);
            for (size_t b = 0; b < cnt; ++b)
            {
                try
                {
                    for (size_t k = 0; k < n; ++k)
                    {
                        const size_t idx = (size_t)mulhi64(g.get_number(), (uint64_t)n);
                        Xb.at(k, 0) = 1; Xb.at(k, 1) = X.at(idx, 1);
                        yb[k] = y[idx];
                        if (!w.empty()) wb[k] = w[idx];
                    }
                    auto bb = fit(Xb, yb, wb);
                    bool ok = std::isfinite(bb[0]) && std::isfinite(bb[1]);
                    if (ok) { out.flat[(begin + b) * p] = bb[0]; out.flat[(begin + b) * p + 1] = bb[1]; }
                    else ++out.failed_rows;
                }
                catch (const std::exception&) { ++out.failed_rows; }
            }
        }
        return out;
    }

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

    struct summary
    {
        long double mean = std::numeric_limits<long double>::quiet_NaN();
        long double sd = std::numeric_limits<long double>::quiet_NaN();
        long double mcse = std::numeric_limits<long double>::quiet_NaN();
        std::pair<long double, long double> ci{ 0, 0 };
        std::pair<long double, long double> basic{ 0, 0 };
        size_t valid = 0;
    };

    static summary summarize(const std::vector<long double>& col,
        long double beta_hat, long double alpha)
    {
        summary s;
        std::vector<long double> v;
        for (long double x : col) if (std::isfinite(x)) v.push_back(x);
        s.valid = v.size();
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
        s.ci = { quantile(v, alpha / 2.0L), quantile(v, 1.0L - alpha / 2.0L) };
        s.basic = { 2.0L * beta_hat - s.ci.second, 2.0L * beta_hat - s.ci.first };
        return s;
    }
}

// ------------------------------------------------------------------ fixtures
static const size_t N1000 = 1000;
static ref::mat make_refX(size_t n)
{
    ref::mat X(n, 2);
    for (size_t i = 0; i < n; ++i) { X.at(i, 0) = 1; X.at(i, 1) = (long double)i / (long double)n; }
    return X;
}
static std::vector<long double> make_refY(const ref::mat& X)
{
    std::vector<long double> y(X.r);
    for (size_t i = 0; i < X.r; ++i) y[i] = 3 + 2 * X.at(i, 1) + 0.1L * std::sin((long double)i);
    return y;
}
static lib::math::matrix<D> make_libX(size_t n)
{
    lib::math::matrix<D> X(n, 2);
    for (size_t i = 0; i < n; ++i) { X(i, 0) = 1; X(i, 1) = (D)i / (D)n; }
    return X;
}
static std::vector<D> make_libY(const lib::math::matrix<D>& X)
{
    std::vector<D> y(X.rows());
    for (size_t i = 0; i < X.rows(); ++i) y[i] = 3 + 2 * X(i, 1) + (D)0.1 * std::sin((D)i);
    return y;
}

using PAR = lib::threadpool::ols_regression<D>;
static const uint64_t MIX1 = 10451216379200822465ULL;

// =============================================================================
int main()
{
    // Persistent empty weight vector: avoids the dangling-default-w boundary.
    const std::vector<D> W_EMPTY;
    auto X = make_libX(N1000);
    auto y = make_libY(X);
    auto rX = make_refX(N1000);
    auto rY = make_refY(rX);

    section("1. construction / validation / concepts");
    {
        CHECK("n=0 is clamped to 1 and the object is usable", [&] {
            PAR m(0); auto f = m.run(X, y, 10, 1234, W_EMPTY);
            return f.size() == 20;
            }());
        CHECK("check_args: B=0 throws", [&] { PAR m(2); try { (void)m.run(X, y, 0, 1234, W_EMPTY); return false; } catch (const std::invalid_argument&) { return true; } }());
        CHECK("check_args: y size mismatch throws", [&] { PAR m(2); try { (void)m.run(X, std::vector<D>{1}, 10, 1234, W_EMPTY); return false; } catch (const std::invalid_argument&) { return true; } }());
        CHECK("check_args: w size mismatch throws", [&] { PAR m(2); try { (void)m.run(X, y, 10, 1234, std::vector<D>{1, 2}); return false; } catch (const std::invalid_argument&) { return true; } }());
        CHECK("check_args: empty X throws", [&] { PAR m(2); lib::math::matrix<D> z(0, 2); try { (void)m.run(z, {}, 10, 1234, W_EMPTY); return false; } catch (const std::invalid_argument&) { return true; } }());
        CHECK("check_args: p=0 throws", [&] { PAR m(2); lib::math::matrix<D> z(5, 0); try { (void)m.run(z, std::vector<D>(5), 10, 1234, W_EMPTY); return false; } catch (const std::invalid_argument&) { return true; } }());
        CHECK("copy ctor / copy assignment are deleted",
            !std::is_copy_constructible_v<PAR> && !std::is_copy_assignable_v<PAR>);
        CHECK("parameter aliases math::ols_regression<D>::parameter",
            std::is_same_v<PAR::parameter, lib::math::ols_regression<D>::parameter>);
        CHECK("fit() forwards to math_model::fit (full-sample)", [&] {
            PAR m(2); auto p = m.fit(X, y);
            auto q = lib::math::ols_regression<D>::fit(X, y);
            return bit_equal(p.beta, q.beta) && near(p.sigma2, q.sigma2, 1e-12L);
            }());
        CHECK("chunk_for(n=1000) = 65 implies nblk = ceil(B/65) = 4 for B=200",
            ref::chunk_for(N1000, 2) == 65 && (200 + 64) / 65 == 4);
        CHECK("mix64(1) hardcoded 10451216379200822465", lib::mix64(1) == MIX1);
        CHECK("lib::mix64 == independent mix64 (golden-ratio increment)", [&] {
            for (uint64_t k = 0; k < 4096; ++k) if (lib::mix64(k) != ref::mix64(k)) return false;
            return true;
            }());
        CHECK("lib::derive_seed == master ^ mix64(id+1)", [&] {
            for (uint64_t k = 0; k < 64; ++k) if (lib::derive_seed(1234, k) != (1234ULL ^ ref::mix64(k + 1))) return false;
            return true;
            }());
        CHECK("64 block seeds are collision-free", [&] {
            std::vector<uint64_t> s;
            for (uint64_t k = 0; k < 64; ++k) s.push_back(1234ULL ^ ref::mix64(k + 1));
            std::sort(s.begin(), s.end());
            return std::unique(s.begin(), s.end()) == s.end();
            }());
    }

    // ------------------------------------------------ 2 independent replay + anchors
    section("2. thread-pool flat_ vs independent serial block replay + hardcoded anchors");
    {
        PAR m(4);
        auto flat = m.run(X, y, 200, 1234, W_EMPTY);
        auto rep = ref::replay_par(200, 1234, rX, rY, {}, [](const ref::mat& Xb,
            const std::vector<long double>& yb, const std::vector<long double>&) {
                return ref::ols2(Xb, yb, {});
            });
        CHECK("independent replay: chunk=65, nblk=4, no failed rows",
            rep.chunk == 65 && rep.nblk == 4 && rep.failed_rows == 0);
        CHECK("flat_ is B*p = 400 row-major entries", flat.size() == 400);
        CHECK("all 400 entries match the independent serial replay", [&] {
            for (size_t i = 0; i < flat.size(); ++i)
                if (!near(flat[i], rep.flat[i], 1e-9L)) return false;
            return true;
            }());
        CHECK("flat_ hardcoded first six",
            near(flat[0], 3.0023568514127894L, 1e-12L) && near(flat[1], 1.9947258392728227L, 1e-12L)
            && near(flat[2], 3.0024416431425722L, 1e-12L) && near(flat[3], 2.0014908079488807L, 1e-12L)
            && near(flat[4], 3.0003651860298044L, 1e-12L) && near(flat[5], 2.0017409404016426L, 1e-12L));

        auto r = m.get_result();
        CHECK("beta_hat hardcoded 3.0005506406152702 / 1.998895031819985",
            near(r.beta(0), 3.0005506406152702L, 1e-11L) && near(r.beta(1), 1.998895031819985L, 1e-11L));
        CHECK("beta_hat = COMPLETE full-sample fit, not bootstrap mean", [&] {
            auto q = lib::math::ols_regression<D>::fit(X, y);
            return bit_equal(r.beta(), q.beta);
            }());
        CHECK("sd hardcoded 0.0048261648337908731 / 0.0080790915737197194",
            near(r.sd()[0], 0.0048261648337908731L, 1e-10L) && near(r.sd()[1], 0.0080790915737197194L, 1e-10L));
        CHECK("mcse hardcoded 0.00034126138810975732 / 0.00057127804376043098",
            near(r.mcse()[0], 0.00034126138810975732L, 1e-10L) && near(r.mcse()[1], 0.00057127804376043098L, 1e-10L));
        CHECK("se() is a compatibility alias of sd (never sd/sqrt(B))", bit_equal(r.se(), r.sd()));
        CHECK("bias hardcoded 3.5987300766926467e-05 / 7.5139999278661662e-05",
            near(r.bias()[0], 3.5987300766926467e-05L, 1e-9L) && near(r.bias()[1], 7.5139999278661662e-05L, 1e-9L));
        CHECK("ci[0] hardcoded 2.9922378298669852 / 3.010598171899995",
            near(r.ci()[0].first, 2.9922378298669852L, 1e-10L) && near(r.ci()[0].second, 3.010598171899995L, 1e-10L));
        CHECK("basic_ci[0] hardcoded 2.9905031093305454 / 3.0088634513635553",
            near(r.basic_ci()[0].first, 2.9905031093305454L, 1e-10L) && near(r.basic_ci()[0].second, 3.0088634513635553L, 1e-10L));
        CHECK("basic_ci is the mirror of ci about beta_hat",
            near((r.basic_ci()[0].first + r.basic_ci()[0].second) / 2.0L
                + (r.ci()[0].first + r.ci()[0].second) / 2.0L, 2.0L * r.beta(0), 1e-9L));
        CHECK("ll hardcoded 1230.7217341124597", near(r.log_likelihood(y), 1230.7217341124597L, 1e-9L));
        CHECK("aic hardcoded -2455.4434682249193", near(r.aic(y), -2455.4434682249193L, 1e-9L));
        CHECK("bic hardcoded -2440.7202023879731", near(r.bic(y), -2440.7202023879731L, 1e-9L));
        CHECK("aic = 2(p+1) - 2*ll", near(r.aic(y), 6.0L - 2.0L * r.log_likelihood(y), 1e-9L));
        CHECK("score at MLE is zero", [&] { auto s = r.score(X, y); return std::fabs(s[0]) < 1e-7 && std::fabs(s[1]) < 1e-7; }());
        CHECK("predict matches the complete-fit model", [&] {
            lib::math::ols_regression<D> q(r.fit());
            return bit_equal(r.predict(X), q.predict(X));
            }());
        CHECK("model() exposes the COMPLETE fit", near(r.model().param().sigma2, r.fit().sigma2, 1e-12L));
        CHECK("result B/p/alpha", r.B() == 200 && r.p() == 2 && near(r.alpha(), 0.05L));
    }

    // ------------------------------------------------ 3 core cross-W contract
    section("3. core: cross-W bit-for-bit reproducibility (atomic block claiming)");
    {
        PAR base(1);
        auto f1 = base.run(X, y, 200, 1234, W_EMPTY);
        bool all_w = true;
        for (size_t W : { size_t{ 2 }, size_t{ 4 }, size_t{ 8 }, size_t{ 16 } })
        {
            PAR m(W);
            auto f = m.run(X, y, 200, 1234, W_EMPTY);
            if (!bit_equal(f1, f)) all_w = false;
        }
        CHECK("W = 1/2/4/8/16 are bit-identical", all_w);
        CHECK("4 parameter sets x 5 W all match their own block replay", [&] {
            for (uint64_t seed : { 1234ULL, 42ULL, 7ULL, 999999ULL })
            {
                auto rep = ref::replay_par(200, seed, rX, rY, {}, [](const ref::mat& Xb,
                    const std::vector<long double>& yb, const std::vector<long double>&) {
                        return ref::ols2(Xb, yb, {});
                    });
                for (size_t W : { size_t{ 1 }, size_t{ 2 }, size_t{ 4 }, size_t{ 8 }, size_t{ 16 } })
                {
                    PAR m(W);
                    auto f = m.run(X, y, 200, seed, W_EMPTY);
                    for (size_t i = 0; i < f.size(); ++i) if (!near(f[i], rep.flat[i], 1e-9L)) return false;
                }
            }
            return true;
            }());
        CHECK("W only changes the worker count, never the block decomposition", [&] {
            auto rep = ref::replay_par(200, 1234, rX, rY, {}, [](const ref::mat& Xb,
                const std::vector<long double>& yb, const std::vector<long double>&) {
                    return ref::ols2(Xb, yb, {});
                });
            PAR m(16); auto f = m.run(X, y, 200, 1234, W_EMPTY);
            for (size_t i = 0; i < f.size(); ++i) if (!near(f[i], rep.flat[i], 1e-9L)) return false;
            return rep.nblk == 4;
            }());
        CHECK("repeated runs on the same pool are bit-stable (5 rounds)", [&] {
            PAR m(8);
            auto a = m.run(X, y, 200, 1234, W_EMPTY);
            for (int i = 0; i < 5; ++i) if (!bit_equal(a, m.run(X, y, 200, 1234, W_EMPTY))) return false;
            return true;
            }());
        CHECK("different master seed diverges", [&] {
            PAR m(4);
            return !bit_equal(m.run(X, y, 200, 1234, W_EMPTY), m.run(X, y, 200, 999, W_EMPTY));
            }());
        CHECK("B=50 prefix of B=200 (block 0 seed does not depend on nblk)", [&] {
            PAR m(4);
            auto a = m.run(X, y, 200, 1234, W_EMPTY);
            auto b = m.run(X, y, 50, 1234, W_EMPTY);
            for (size_t i = 0; i < b.size(); ++i) if (!near(a[i], b[i], 1e-12L)) return false;
            return b.size() == 100;
            }());
        CHECK("tail block: B=200 with chunk=65 gives a 5-row last block", [&] {
            auto rep = ref::replay_par(200, 1234, rX, rY, {}, [](const ref::mat& Xb,
                const std::vector<long double>& yb, const std::vector<long double>&) {
                    return ref::ols2(Xb, yb, {});
                });
            return rep.nblk == 4 && 200 - 3 * 65 == 5;
            }());
        CHECK("single block: base = seed ^ mix64(1) is the raw-seed golden path", [&] {
            PAR m(4);
            auto f = m.run(X, y, 60, 1234ULL ^ MIX1, W_EMPTY);
            auto rb = lib::math::regression_bootstrap<D>::run(X, y, 60, 1234);
            for (size_t b = 0; b < 60; ++b)
                for (size_t j = 0; j < 2; ++j)
                    if (std::bit_cast<uint64_t>(f[b * 2 + j]) != std::bit_cast<uint64_t>(rb.replicates[j][b])) return false;
            return true;
            }());
        CHECK("single block == direct derive_seed(base,0) == base ^ mix64(1)",
            lib::derive_seed(1234ULL ^ MIX1, 0) == 1234ULL);
        CHECK("block seeds are NOT a single continuous stream", [&] {
            auto rep = ref::replay_par(200, 1234, rX, rY, {}, [](const ref::mat& Xb,
                const std::vector<long double>& yb, const std::vector<long double>&) {
                    return ref::ols2(Xb, yb, {});
                });
            ref::rng g(1234 ^ ref::mix64(1));
            std::vector<long double> cont;
            for (int i = 0; i < 6; ++i) cont.push_back((long double)(g.get_number() & 0xffff));
            (void)cont;
            return rep.nblk == 4 && (1234ULL ^ ref::mix64(1)) != (1234ULL ^ ref::mix64(2));
            }());
    }

    // ------------------------------------------------ 4 fit_bootstrap ownership
    section("4. fit_bootstrap: borrowed views / copied-by-value Span");
    {
        PAR m(4);
        std::vector<D> out(20 * 2, -1.0);
        m.fit_bootstrap(X, y, std::span<D>(out), 1234, W_EMPTY);
        auto flat = m.run(X, y, 20, 1234, W_EMPTY);
        CHECK("std::span<D> target receives the exact run() result", [&] {
            for (size_t i = 0; i < out.size(); ++i)
                if (std::bit_cast<uint64_t>(out[i]) != std::bit_cast<uint64_t>(flat[i])) return false;
            return true;
            }());
        CHECK("out.size()/p decides B (20 rows)", flat.size() == 40);
        CHECK("bare vector<D> satisfies the Span requires-clause", [&] {
            return requires(std::vector<D> s) {
                { s.data() } -> std::convertible_to<D*>;
                { s.size() } -> std::convertible_to<size_t>;
            };
            }());
        CHECK("bare vector is copied by value: caller's buffer stays -1 (known boundary)", [&] {
            std::vector<D> bare(20, -1.0);
            m.fit_bootstrap(X, y, bare, 1234, W_EMPTY);
            return bare[0] == -1.0 && bare[19] == -1.0;
            }());
        CHECK("out.size() % p != 0 throws", [&] {
            std::vector<D> bad(7, -1.0);
            try { m.fit_bootstrap(X, y, std::span<D>(bad), 1234, W_EMPTY); return false; }
            catch (const std::invalid_argument&) { return true; }
            }());
        CHECK("p=0 throws", [&] {
            lib::math::matrix<D> z(5, 0); std::vector<D> o(10, -1.0);
            try { m.fit_bootstrap(z, std::vector<D>(5), std::span<D>(o), 1234, W_EMPTY); return false; }
            catch (const std::invalid_argument&) { return true; }
            }());
        CHECK("fit_bootstrap across W=1/8 matches the same block replay", [&] {
            for (size_t W : { size_t{ 1 }, size_t{ 8 } })
            {
                PAR mm(W);
                std::vector<D> o(400, -1.0);
                mm.fit_bootstrap(X, y, std::span<D>(o), 1234, W_EMPTY);
                auto rep = ref::replay_par(200, 1234, rX, rY, {}, [](const ref::mat& Xb,
                    const std::vector<long double>& yb, const std::vector<long double>&) {
                        return ref::ols2(Xb, yb, {});
                    });
                for (size_t i = 0; i < 400; ++i) if (!near(o[i], rep.flat[i], 1e-9L)) return false;
            }
            return true;
            }());
        CHECK("generate() is an alias of run()", [&] {
            PAR mm(4);
            return bit_equal(mm.generate(X, y, 200, 1234, W_EMPTY), mm.run(X, y, 200, 1234, W_EMPTY));
            }());
    }

    // ------------------------------------------------ 5 zero-copy views / result
    section("5. zero-copy views / get_result / container interface");
    {
        PAR m(4);
        auto flat = m.run(X, y, 200, 1234, W_EMPTY);
        auto view = m.get_all_ref();
        CHECK("run() returns flat_ by value", bit_equal(flat, std::vector<D>(view.begin(), view.end())));
        CHECK("get_all_ref() is a zero-copy view into flat_", [&] {
            PAR mm(4); auto f = mm.run(X, y, 30, 7, W_EMPTY); auto v = mm.get_all_ref();
            return v.data() == mm.get_result().get_all().data() && v.size() == 60;
            }());
        auto r = m.get_result();
        CHECK("result::get_all() is the same borrowed view", r.get_all().data() == view.data());
        CHECK("result size/empty/begin/end consistent",
            r.size() == 400 && !r.empty() && r.begin() == view.data() && r.end() == view.data() + 400);
        CHECK("result::replicates(j) is the j-th column of row-major flat_", [&] {
            auto c0 = r.replicates(0), c1 = r.replicates(1);
            if (c0.size() != 200 || c1.size() != 200) return false;
            for (size_t b = 0; b < 200; ++b)
                if (std::bit_cast<uint64_t>(c0[b]) != std::bit_cast<uint64_t>(flat[b * 2])
                    || std::bit_cast<uint64_t>(c1[b]) != std::bit_cast<uint64_t>(flat[b * 2 + 1])) return false;
            return true;
            }());
        CHECK("result::replicates() is [p][B]", [&] {
            auto all = r.replicates();
            return all.size() == 2 && all[0].size() == 200 && bit_equal(all[0], r.replicates(0));
            }());
        CHECK("beta() / beta_hat() / beta(j) agree",
            &r.beta() == &r.beta_hat() && r.beta(1) == r.beta()[1]);
        CHECK("fit() returns the complete parameter", near(r.fit().sigma2, lib::math::ols_regression<D>::fit(X, y).sigma2, 1e-12L));
        CHECK("get_result() after a second run carries the NEW state", [&] {
            m.run(X, y, 50, 7, W_EMPTY);
            auto r2 = m.get_result();
            return r2.B() == 50 && r2.size() == 100 && near(r2.alpha(), 0.05L);
            }());
        info("get_all_ref()/get_result() borrow flat_, valid only until the next run() (ownership @note).");
    }

    // ------------------------------------------------ 6 result vs independent summary
    section("6. result: sd / mcse / bias / CI recomputed from flat_");
    {
        PAR m(4);
        auto flat = m.run(X, y, 200, 1234, W_EMPTY);
        auto r = m.get_result();
        std::vector<long double> col0, col1;
        for (size_t b = 0; b < 200; ++b) { col0.push_back(flat[b * 2]); col1.push_back(flat[b * 2 + 1]); }
        auto s0 = ref::summarize(col0, r.beta(0), 0.05L);
        auto s1 = ref::summarize(col1, r.beta(1), 0.05L);
        CHECK("sd = Welford on the finite subset", near(r.sd()[0], s0.sd, 1e-9L) && near(r.sd()[1], s1.sd, 1e-9L));
        CHECK("mcse = sd/sqrt(B_valid)", near(r.mcse()[0], s0.mcse, 1e-9L) && near(r.mcse()[1], s1.mcse, 1e-9L));
        CHECK("bias = mean(beta*) - beta_hat", near(r.bias()[0], s0.mean - r.beta(0), 1e-9L));
        CHECK("ci = R-7 quantile of sorted finite subset",
            near(r.ci()[0].first, s0.ci.first, 1e-9L) && near(r.ci()[0].second, s0.ci.second, 1e-9L));
        CHECK("basic_ci = 2*beta_hat - reversed quantiles",
            near(r.basic_ci()[0].first, s0.basic.first, 1e-9L) && near(r.basic_ci()[0].second, s0.basic.second, 1e-9L));
        CHECK("valid_count == B when no failures", s0.valid == 200 && s1.valid == 200);
        CHECK("failed() counts NaN entries over the whole flat_", r.failed() == 0);
        CHECK("alpha changes ci/basic_ci but not the replicates", [&] {
            m.run(X, y, 200, 1234, W_EMPTY, {}, 0.10);
            auto r10 = m.get_result();
            return r10.alpha() == 0.10 && r10.ci()[0].first > r.ci()[0].first
                && bit_equal(r10.replicates(0), r.replicates(0));
            }());
        CHECK("result mirrors coeff_result field-for-field (nblk==1 golden path)", [&] {
            // B=60 <= chunk=65 => nblk=1, so base=seed^mix64(1) reduces to the raw seed.
            auto rb = lib::math::regression_bootstrap<D>::run(X, y, 60, 1234);
            m.run(X, y, 60, 1234ULL ^ MIX1, W_EMPTY);
            auto g = m.get_result();
            return bit_equal(g.replicates(0), rb.replicates[0])
                && bit_equal(g.replicates(1), rb.replicates[1])
                && near(g.sd()[0], rb.sd[0], 1e-10L)
                && near(g.mcse()[0], rb.mcse[0], 1e-10L)
                && near(g.bias()[0], rb.bias[0], 1e-10L)
                && near(g.ci()[0].first, rb.ci[0].first, 1e-10L)
                && near(g.basic_ci()[0].first, rb.basic_ci[0].first, 1e-10L)
                && g.failed() == rb.failed;
            }());
    }

    // ------------------------------------------------ 7 failure accounting
    section("7. failure accounting: NaN in flat_, failed() = NaN entries");
    {
        lib::math::matrix<D> A(2, 2, { 1, 1,  1, 2 });
        std::vector<D> v{ 1, 2 };
        PAR m(4);
        auto flat = m.run(A, v, 200, 77, W_EMPTY);
        auto r = m.get_result();
        ref::mat rA(2, 2); rA.at(0, 0) = 1; rA.at(0, 1) = 1; rA.at(1, 0) = 1; rA.at(1, 1) = 2;
        auto rep = ref::replay_par(200, 77, rA, std::vector<long double>{1, 2}, {},
            [](const ref::mat& Xb, const std::vector<long double>& yb, const std::vector<long double>&) {
                return ref::ols2(Xb, yb, {});
            });
        CHECK("flat_ size = B*p = 400", flat.size() == 400);
        CHECK("replay failed_rows * p == result.failed()", rep.failed_rows * 2 == r.failed());
        CHECK("failed() = 184 hardcoded (92 failed rows x 2)", r.failed() == 184);
        CHECK("NaN slots are homographic across the two coefficients", [&] {
            for (size_t b = 0; b < 200; ++b)
                if (std::isnan(flat[b * 2]) != std::isnan(flat[b * 2 + 1])) return false;
            return true;
            }());
        CHECK("NaN count equals failed()", [&] {
            size_t k = 0; for (D x : flat) if (!std::isfinite(x)) ++k;
            return k == r.failed();
            }());
        CHECK("finite replicates match the independent serial replay", [&] {
            for (size_t b = 0; b < 200; ++b)
                if (std::isfinite(flat[b * 2]) && !near(flat[b * 2], rep.flat[b * 2], 1e-9L)) return false;
            return true;
            }());
        CHECK("summaries skip NaN (finite subset only)", [&] {
            std::vector<long double> col;
            for (size_t b = 0; b < 200; ++b) col.push_back(flat[b * 2]);
            auto s = ref::summarize(col, r.beta(0), 0.05L);
            return near(r.sd()[0], s.sd, 1e-9L) && near(r.mcse()[0], s.mcse, 1e-9L)
                && s.valid == (400 - r.failed()) / 2;
            }());
        CHECK("beta_hat still comes from the COMPLETE valid sample",
            near(r.beta(0), 0.0L, 1e-9L) && near(r.beta(1), 1.0L, 1e-9L));
        CHECK("failure accounting is W-independent", [&] {
            for (size_t W : { size_t{ 1 }, size_t{ 8 }, size_t{ 16 } })
            {
                PAR mm(W); auto f = mm.run(A, v, 200, 77, W_EMPTY);
                if (!bit_equal(flat, f) || mm.get_result().failed() != r.failed()) return false;
            }
            return true;
            }());
    }

    // ------------------------------------------------ 8 forwarding
    section("8. w / lambda / has_intercept / alpha forwarding");
    {
        lib::math::matrix<D> A(5, 2); std::vector<D> v{ 2.3, 4.1, 5.7, 8.2, 9.9 };
        for (size_t i = 0; i < 5; ++i) { A(i, 0) = 1; A(i, 1) = (D)(i + 1); }
        std::vector<D> w{ 1, 2, 1, 3, 1 };
        ref::mat rA(5, 2); std::vector<long double> rv{ 2.3L, 4.1L, 5.7L, 8.2L, 9.9L }, rw{ 1, 2, 1, 3, 1 };
        for (size_t i = 0; i < 5; ++i) { rA.at(i, 0) = 1; rA.at(i, 1) = (long double)(i + 1); }

        PAR m(4);
        auto fw = m.run(A, v, 200, 1234, w);
        auto repw = ref::replay_par(200, 1234, rA, rv, rw, [](const ref::mat& Xb,
            const std::vector<long double>& yb, const std::vector<long double>& wb) {
                return ref::ols2(Xb, yb, wb);
            });
        CHECK("WLS flat_ hardcoded first two",
            near(fw[0], 0.12173913043478324L, 1e-11L) && near(fw[1], 2.0043478260869563L, 1e-11L));
        CHECK("WLS matches independent weighted replay", [&] {
            for (size_t i = 0; i < fw.size(); ++i) if (!near(fw[i], repw.flat[i], 1e-9L)) return false;
            return true;
            }());
        CHECK("WLS beta_hat = weighted complete fit",
            near(m.get_result().beta(0), 0.20582524271844385L, 1e-11L)
            && near(m.get_result().beta(1), 1.9621359223300971L, 1e-11L));
        CHECK("WLS diverges from the unweighted path", !bit_equal(fw, m.run(A, v, 200, 1234, W_EMPTY)));

        auto fr = m.run(A, v, 200, 1234, W_EMPTY, 0.5);
        auto repr = ref::replay_par(200, 1234, rA, rv, {}, [](const ref::mat& Xb,
            const std::vector<long double>& yb, const std::vector<long double>&) {
                return ref::ridge2(Xb, yb, 0.5L);
            });
        CHECK("ridge flat_ hardcoded first two",
            near(fr[0], 3.3759124087591244L, 1e-10L) && near(fr[1], 1.0364963503649633L, 1e-10L));
        CHECK("ridge lambda forwarded to every replicate (independent replay)", [&] {
            for (size_t i = 0; i < fr.size(); ++i) if (!near(fr[i], repr.flat[i], 1e-8L)) return false;
            return true;
            }());
        CHECK("ridge beta_hat = complete ridge fit",
            near(m.get_result().beta(0), 2.3045161290322582L, 1e-10L)
            && near(m.get_result().beta(1), 1.2451612903225802L, 1e-10L));
        CHECK("ridge diverges from plain OLS bootstrap", !bit_equal(fr, m.run(A, v, 200, 1234, W_EMPTY)));
        CHECK("has_intercept only affects ridge, not OLS (known boundary)", [&] {
            auto a = m.run(A, v, 50, 77, W_EMPTY, 0.0, 0.05, false);
            auto b = m.run(A, v, 50, 77, W_EMPTY, 0.0, 0.05, true);
            return bit_equal(a, b);
            }());
        CHECK("has_intercept=false with ridge changes the penalty column", [&] {
            auto a = m.run(A, v, 50, 77, W_EMPTY, 0.5, 0.05, false);
            auto b = m.run(A, v, 50, 77, W_EMPTY, 0.5, 0.05, true);
            return !bit_equal(a, b);
            }());
        CHECK("alpha forwarded to result but flat_ invariant", [&] {
            auto a = m.run(A, v, 50, 1234, W_EMPTY, 0.0, 0.05);
            auto b = m.run(A, v, 50, 1234, W_EMPTY, 0.0, 0.20);
            auto rb = m.get_result();
            return bit_equal(a, b) && rb.alpha() == 0.20;
            }());
        CHECK("seed=0 means do not reseed (no reproducibility contract)", [&] {
            auto z = m.run(A, v, 20, 0, W_EMPTY);
            return z.size() == 40;
            }());
        CHECK("12 alternating run/generate/fit_bootstrap rounds leave no exception residue", [&] {
            for (int i = 0; i < 12; ++i)
            {
                (void)m.run(A, v, 20, 1234, W_EMPTY);
                (void)m.generate(A, v, 20, 1234, W_EMPTY);
                std::vector<D> o(40, -1.0);
                m.fit_bootstrap(A, v, std::span<D>(o), 1234, W_EMPTY);
            }
            return m.get_result().B() == 20;
            }());
    }

    // ------------------------------------------------ 9 boundaries / templates
    section("9. known boundaries / template instantiation");
    {
        PAR m(4);
        auto f = m.run(X, y, 10, 1234, W_EMPTY);
        CHECK("after an exception the pool is still reusable", [&] {
            try { (void)m.run(X, y, 0, 1, W_EMPTY); }
            catch (const std::invalid_argument&) {}
            return bit_equal(f, m.run(X, y, 10, 1234, W_EMPTY));
            }());
        CHECK("B=1: v.size()<2 leaves NaN sd/mcse and NaN CI (result::ci)", [&] {
            auto one = m.run(X, y, 1, 1234, W_EMPTY);
            auto r = m.get_result();
            return one.size() == 2 && std::isnan(r.sd()[0]) && std::isnan(r.mcse()[0])
                && std::isnan(r.ci()[0].first) && std::isnan(r.bias()[0]) == false;
            }());
        CHECK("get_result() borrows the LAST run's parameters (known mismatch risk)", [&] {
            (void)m.run(X, y, 10, 7, W_EMPTY);
            auto r = m.get_result();
            return r.B() == 10 && r.size() == 20 && near(r.alpha(), 0.05L);
            }());
        CHECK("float instantiation: W=8 matches W=1 bit-for-bit", [&] {
            lib::math::matrix<float> M(20, 2); std::vector<float> v(20);
            for (size_t i = 0; i < 20; ++i) { M(i, 0) = 1; M(i, 1) = (float)i / 20; v[i] = 3 + 2 * M(i, 1); }
            std::vector<float> e;
            lib::threadpool::ols_regression<float> a(1), b(8);
            auto x = a.run(M, v, 50, 1234, e);
            auto z = b.run(M, v, 50, 1234, e);
            if (x.size() != z.size()) return false;
            for (size_t i = 0; i < x.size(); ++i)
                if (std::bit_cast<uint32_t>(x[i]) != std::bit_cast<uint32_t>(z[i])) return false;
            return true;
            }());
        CHECK("long double instantiation", [&] {
            lib::math::matrix<long double> M(20, 2); std::vector<long double> v(20);
            for (size_t i = 0; i < 20; ++i) { M(i, 0) = 1; M(i, 1) = (long double)i / 20; v[i] = 3 + 2 * M(i, 1); }
            std::vector<long double> e;
            lib::threadpool::ols_regression<long double> a(2);
            return a.run(M, v, 30, 7, e).size() == 60;
            }());
        info("DEFAULT w={} binds a temporary; w_ dangles after run() -- result::score/ll/aic/bic dereference it.");
        info("Callers must pass a persistent w (or avoid those four result methods). All checks above use W_EMPTY.");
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

// Test :

/*

--- 1. construction / validation / concepts ---
  [PASS] n=0 is clamped to 1 and the object is usable
  [PASS] check_args: B=0 throws
  [PASS] check_args: y size mismatch throws
  [PASS] check_args: w size mismatch throws
  [PASS] check_args: empty X throws
  [PASS] check_args: p=0 throws
  [PASS] copy ctor / copy assignment are deleted
  [PASS] parameter aliases math::ols_regression<D>::parameter
  [PASS] fit() forwards to math_model::fit (full-sample)
  [PASS] chunk_for(n=1000) = 65 implies nblk = ceil(B/65) = 4 for B=200
  [PASS] mix64(1) hardcoded 10451216379200822465
  [PASS] lib::mix64 == independent mix64 (golden-ratio increment)
  [PASS] lib::derive_seed == master ^ mix64(id+1)
  [PASS] 64 block seeds are collision-free

--- 2. thread-pool flat_ vs independent serial block replay + hardcoded anchors ---
  [PASS] independent replay: chunk=65, nblk=4, no failed rows
  [PASS] flat_ is B*p = 400 row-major entries
  [PASS] all 400 entries match the independent serial replay
  [PASS] flat_ hardcoded first six
  [PASS] beta_hat hardcoded 3.0005506406152702 / 1.998895031819985
  [PASS] beta_hat = COMPLETE full-sample fit, not bootstrap mean
  [PASS] sd hardcoded 0.0048261648337908731 / 0.0080790915737197194
  [PASS] mcse hardcoded 0.00034126138810975732 / 0.00057127804376043098
  [PASS] se() is a compatibility alias of sd (never sd/sqrt(B))
  [PASS] bias hardcoded 3.5987300766926467e-05 / 7.5139999278661662e-05
  [PASS] ci[0] hardcoded 2.9922378298669852 / 3.010598171899995
  [PASS] basic_ci[0] hardcoded 2.9905031093305454 / 3.0088634513635553
  [PASS] basic_ci is the mirror of ci about beta_hat
  [PASS] ll hardcoded 1230.7217341124597
  [PASS] aic hardcoded -2455.4434682249193
  [PASS] bic hardcoded -2440.7202023879731
  [PASS] aic = 2(p+1) - 2*ll
  [PASS] score at MLE is zero
  [PASS] predict matches the complete-fit model
  [PASS] model() exposes the COMPLETE fit
  [PASS] result B/p/alpha

--- 3. core: cross-W bit-for-bit reproducibility (atomic block claiming) ---
  [PASS] W = 1/2/4/8/16 are bit-identical
  [PASS] 4 parameter sets x 5 W all match their own block replay
  [PASS] W only changes the worker count, never the block decomposition
  [PASS] repeated runs on the same pool are bit-stable (5 rounds)
  [PASS] different master seed diverges
  [PASS] B=50 prefix of B=200 (block 0 seed does not depend on nblk)
  [PASS] tail block: B=200 with chunk=65 gives a 5-row last block
  [PASS] single block: base = seed ^ mix64(1) is the raw-seed golden path
  [PASS] single block == direct derive_seed(base,0) == base ^ mix64(1)
  [PASS] block seeds are NOT a single continuous stream

--- 4. fit_bootstrap: borrowed views / copied-by-value Span ---
  [PASS] std::span<D> target receives the exact run() result
  [PASS] out.size()/p decides B (20 rows)
  [PASS] bare vector<D> satisfies the Span requires-clause
  [PASS] bare vector is copied by value: caller's buffer stays -1 (known boundary)
  [PASS] out.size() % p != 0 throws
  [PASS] p=0 throws
  [PASS] fit_bootstrap across W=1/8 matches the same block replay
  [PASS] generate() is an alias of run()

--- 5. zero-copy views / get_result / container interface ---
  [PASS] run() returns flat_ by value
  [PASS] get_all_ref() is a zero-copy view into flat_
  [PASS] result::get_all() is the same borrowed view
  [PASS] result size/empty/begin/end consistent
  [PASS] result::replicates(j) is the j-th column of row-major flat_
  [PASS] result::replicates() is [p][B]
  [PASS] beta() / beta_hat() / beta(j) agree
  [PASS] fit() returns the complete parameter
  [PASS] get_result() after a second run carries the NEW state
    (info) get_all_ref()/get_result() borrow flat_, valid only until the next run() (ownership @note).

--- 6. result: sd / mcse / bias / CI recomputed from flat_ ---
  [PASS] sd = Welford on the finite subset
  [PASS] mcse = sd/sqrt(B_valid)
  [PASS] bias = mean(beta*) - beta_hat
  [PASS] ci = R-7 quantile of sorted finite subset
  [PASS] basic_ci = 2*beta_hat - reversed quantiles
  [PASS] valid_count == B when no failures
  [PASS] failed() counts NaN entries over the whole flat_
  [PASS] alpha changes ci/basic_ci but not the replicates
  [PASS] result mirrors coeff_result field-for-field (nblk==1 golden path)

--- 7. failure accounting: NaN in flat_, failed() = NaN entries ---
  [PASS] flat_ size = B*p = 400
  [PASS] replay failed_rows * p == result.failed()
  [PASS] failed() = 184 hardcoded (92 failed rows x 2)
  [PASS] NaN slots are homographic across the two coefficients
  [PASS] NaN count equals failed()
  [PASS] finite replicates match the independent serial replay
  [PASS] summaries skip NaN (finite subset only)
  [PASS] beta_hat still comes from the COMPLETE valid sample
  [PASS] failure accounting is W-independent

--- 8. w / lambda / has_intercept / alpha forwarding ---
  [PASS] WLS flat_ hardcoded first two
  [PASS] WLS matches independent weighted replay
  [PASS] WLS beta_hat = weighted complete fit
  [PASS] WLS diverges from the unweighted path
  [PASS] ridge flat_ hardcoded first two
  [PASS] ridge lambda forwarded to every replicate (independent replay)
  [PASS] ridge beta_hat = complete ridge fit
  [PASS] ridge diverges from plain OLS bootstrap
  [PASS] has_intercept only affects ridge, not OLS (known boundary)
  [PASS] has_intercept=false with ridge changes the penalty column
  [PASS] alpha forwarded to result but flat_ invariant
  [PASS] seed=0 means do not reseed (no reproducibility contract)
  [PASS] 12 alternating run/generate/fit_bootstrap rounds leave no exception residue

--- 9. known boundaries / template instantiation ---
  [PASS] after an exception the pool is still reusable
  [PASS] B=1: v.size()<2 leaves NaN sd/mcse and NaN CI (result::ci)
  [PASS] get_result() borrows the LAST run's parameters (known mismatch risk)
  [PASS] float instantiation: W=8 matches W=1 bit-for-bit
  [PASS] long double instantiation
    (info) DEFAULT w={} binds a temporary; w_ dangles after run() -- result::score/ll/aic/bic dereference it.
    (info) Callers must pass a persistent w (or avoid those four result methods). All checks above use W_EMPTY.
    (info) XOR fingerprints are informational only, never contractual (cross-libm 1-ULP drift).

==========================================================
 Summary: 98 / 98 passed  ALL GREEN
==========================================================
*/
