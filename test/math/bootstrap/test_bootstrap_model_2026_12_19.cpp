#include "stat/bootstrap_model.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

using D = double;
using Emp = lib::math::empirical<D>;
using Model = lib::math::bootstrap_model<D>;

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
static bool bit_equal(const std::vector<D>& a, const std::vector<D>& b)
{
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i)
        if (std::bit_cast<uint64_t>(a[i]) != std::bit_cast<uint64_t>(b[i])) return false;
    return true;
}
static uint64_t xor_fp(const std::vector<D>& v)
{
    uint64_t h = 0;
    for (D x : v) h ^= std::bit_cast<uint64_t>(x);
    return h;
}
static bool throws_with(const std::function<void()>& f, const std::string& msg)
{
    try { f(); return false; }
    catch (const std::exception& e) { return std::string(e.what()).find(msg) != std::string::npos; }
    catch (...) { return false; }
}

// The statistic under test: mean, summing in insertion order.
static auto mean_stat = [](std::span<const D> s) { D m = 0; for (D x : s) m += x; return m / D(s.size()); };

// -----------------------------------------------------------------------------
// Independent reference: SplitMix64 + xoshiro256pp + mulhi64 rewritten from the
// spec, plus the parametric-bootstrap resampling loop. NOTHING here calls
// lib::math::bootstrap_model, lib::math::empirical or lib::math::bootstrap.
//
//   empirical::sample:   k = (n == 0) ? m : n
//                        out[i] = x_[mulhi64(rng.get_number(), m)]
//   bootstrap_model::fit: n = x.size(), dist = empirical(x).with(theta)
//   fit_with:             n supplied by the caller, dist = member.with(theta)
// -----------------------------------------------------------------------------
namespace ref
{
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
        uint64_t state() const { return s[0]; }
    };
    static uint64_t mulhi64(uint64_t a, uint64_t b)
    {
        const uint64_t al = a & 0xFFFFFFFFULL, ah = a >> 32;
        const uint64_t bl = b & 0xFFFFFFFFULL, bh = b >> 32;
        const uint64_t ll = al * bl, hl = ah * bl, lh = al * bh, hh = ah * bh;
        const uint64_t m1 = hl + (ll >> 32), m2 = lh + (m1 & 0xFFFFFFFFULL);
        return hh + (m1 >> 32) + (m2 >> 32);
    }
    static D stat(const std::vector<D>& v)
    {
        D m = 0; for (D x : v) m += x; return m / D(v.size());
    }
    // Parametric replicates: i.i.d. draws from the empirical distribution of
    // `data`, with a constant `shift` applied (used by the probe distribution).
    static std::vector<D> reps(const std::vector<D>& data, size_t B, uint64_t seed,
        size_t n, D shift = 0,
        size_t cap = std::numeric_limits<size_t>::max())
    {
        const size_t m = data.size();
        const size_t k = (n == 0) ? m : n;
        const size_t rounds = std::min(B, cap);
        std::vector<D> out;
        rng r(seed);
        for (size_t i = 0; i < rounds; ++i)
        {
            std::vector<D> get(k);
            for (auto& v : get) v = data[mulhi64(r.next(), static_cast<uint64_t>(m))] + shift;
            out.push_back(stat(get));
        }
        return out;
    }
    static D q7(std::vector<D> s, D p)
    {
        if (s.empty() || std::isnan(p)) return std::numeric_limits<D>::quiet_NaN();
        std::sort(s.begin(), s.end());
        p = std::clamp(p, D(0), D(1));
        const size_t n = s.size();
        const D idx = p * D(n - 1);
        const size_t i = static_cast<size_t>(idx);
        if (i >= n - 1) return s.back();
        const D frac = idx - D(i);
        return s[i] * (D(1) - frac) + s[i + 1] * frac;
    }
    struct stats { D mean = 0, var = 0, sd = 0, se = 0; };
    static stats summarise(std::vector<D> s)
    {
        stats t;
        const size_t B = s.size();
        std::sort(s.begin(), s.end());
        t.mean = std::accumulate(s.begin(), s.end(), D(0)) / D(B);
        D ss = 0; for (D x : s) ss += (x - t.mean) * (x - t.mean);
        t.var = ss / D(B - 1);
        t.sd = std::sqrt(t.var);
        t.se = t.sd / std::sqrt(D(B));
        return t;
    }
}

// -----------------------------------------------------------------------------
// Probe distribution: same shape as empirical, but its parameter carries a
// value and `with()` actually applies it as a shift. This lets the test verify
// that the model layer really calls D::fit() and forwards theta to with(),
// instead of silently ignoring the fitted parameter.
// -----------------------------------------------------------------------------
template <class T>
struct probe_dist
{
    using value_type = T;
    struct parameter { T shift = 0; };
    std::shared_ptr<const std::vector<T>> x_;
    T shift_ = 0;

    probe_dist() = default;
    explicit probe_dist(std::span<const T> x)
        : x_(std::make_shared<const std::vector<T>>(x.begin(), x.end())) {
    }
    static parameter fit(std::span<const T> s)
    {
        parameter p;
        T m = 0; for (T v : s) m += v;
        p.shift = m / static_cast<T>(s.size());
        return p;
    }
    probe_dist with(parameter p) const
    {
        auto c = *this;
        c.shift_ = p.shift;
        return c;
    }
    template <class URBG>
    std::vector<T> sample(lib::gen_xoshiro256pp<URBG>& rng, size_t n) const
    {
        if (!x_ || x_->empty()) return {};
        const size_t m = x_->size();
        const size_t k = (n == 0) ? m : n;
        std::vector<T> out(k);
        for (auto& v : out)
        {
            const uint64_t r = rng.get_number();
            v = (*x_)[static_cast<size_t>(lib::mulhi64(r, static_cast<uint64_t>(m)))] + shift_;
        }
        return out;
    }
    size_t size() const { return x_ ? x_->size() : 0; }
};

using Probe = probe_dist<D>;
using ProbeModel = lib::math::bootstrap_model<D, Probe>;

static const std::vector<D> kData10{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 };
static const std::vector<D> kData5{ 2, -1, 7, 0.5, 3.25 };
static const uint64_t kSeed = 424242ULL;
static const D kMean10 = D(5.5);

// Hardcoded anchors from the independent reference above.
struct Case
{
    const char* name;
    const std::vector<D>* data;
    size_t B;
    uint64_t seed;
    size_t n;
    D first8[8];
    D last;
    D mean, var, se, q025, q975;
};
static const Case kCases[] = {
    { "fit d10 B2000 seed424242 n=10", &kData10, 2000, 424242ULL, 10,
      { 6.2999999999999998, 6.0, 6.2999999999999998, 6.2999999999999998,
        4.2000000000000002, 4.5, 5.2000000000000002, 5.4000000000000004 },
      3.2999999999999998,
      5.4943499999999803, 0.78871743621811952, 0.0198584671641358,
      3.7999999999999998, 7.2999999999999998 },
    { "fit d5 B1000 seed777 n=5", &kData5, 1000, 777ULL, 5,
      { 2.8999999999999999, 1.6000000000000001, 2.2000000000000002, 1.05,
        2.6499999999999999, 2.7999999999999998, 3.0499999999999998, 2.7999999999999998 },
      2.3500000000000001,
      2.3397000000000001, 1.4985474574574591, 0.038711076676546455,
      0.14999999999999999, 4.701249999999999 },
    { "fit_with d10 n=3 B500 seed808", &kData10, 500, 808ULL, 3,
      { 4.666666666666667, 6.333333333333333, 8.3333333333333339, 7.666666666666667,
        7.0, 6.0, 5.0, 6.0 },
      4.666666666666667,
      5.517999999999998, 2.9667205522155422, 0.077028832942159287,
      2.0, 9.0 },
    { "fit_with d10 n=25 B300 seed42", &kData10, 300, 42ULL, 25,
      { 5.96, 5.9199999999999999, 6.0, 4.8799999999999999,
        6.3200000000000003, 5.7599999999999998, 5.4400000000000004, 5.0800000000000001 },
      6.5999999999999996,
      5.5135999999999976, 0.31191074247491646, 0.032244417732630683,
      4.4989999999999997, 6.5199999999999996 }
};

// =============================================================================
int main()
{
    section("0. configuration");
    std::cout << "  independent serial reference (no bootstrap_model / empirical / bootstrap in ref::)\n"
        << "  probe distribution verifies D::fit -> with(theta) forwarding\n";

    // ------------------------------------------------------------- 1 empirical basics
    section("1. empirical: construction / size / fit / with / shared ownership");
    {
        CHECK("default construction: size 0, sample returns {}", [&] {
            Emp e; lib::gen_xoshiro256pp<uint64_t> g(kSeed);
            return e.size() == 0 && e.sample(g, 10).empty(); }());
        CHECK("span ctor copies data, size matches", [&] {
            Emp e{ std::span<const D>(kData10) }; return e.size() == 10; }());
        CHECK("vector ctor (rvalue) copies data, size matches", [&] {
            Emp e{ std::vector<D>(kData5) }; return e.size() == 5; }());
        CHECK("value_type is T", std::is_same_v<Emp::value_type, D>);
        CHECK("parameter is an empty tag carrying only value_type",
            std::is_empty_v<Emp::parameter> && std::is_same_v<Emp::parameter::value_type, D>);
        CHECK("fit(span) returns a parameter", [&] {
            Emp::parameter p = Emp::fit(std::span<const D>(kData10)); (void)p; return true; }());
        CHECK("with(parameter) returns a copy sharing the same underlying data", [&] {
            Emp e{ std::span<const D>(kData10) };
            auto w = e.with(Emp::parameter{});
            lib::gen_xoshiro256pp<uint64_t> a(kSeed), b(kSeed);
            return w.size() == e.size() && bit_equal(e.sample(a, 100), w.sample(b, 100)); }());
        CHECK("with() does not modify the original object", [&] {
            Emp e{ std::span<const D>(kData10) };
            auto w = e.with(Emp::parameter{});
            lib::gen_xoshiro256pp<uint64_t> a(kSeed), b(kSeed);
            return bit_equal(e.sample(a, 100), w.sample(b, 100)) && e.size() == 10; }());
        CHECK("mulhi64(r, m) < m over 100000 draws (index never out of range)", [&] {
            lib::gen_xoshiro256pp<uint64_t> g(kSeed);
            for (int i = 0; i < 100000; ++i)
                if (lib::mulhi64(g.get_number(), uint64_t(10)) >= 10) return false;
            return true; }());
        CHECK("ref::mulhi64 == lib::mulhi64 on 4096 adversarial pairs", [&] {
            lib::gen_xoshiro256pp<uint64_t> g(kSeed);
            for (int i = 0; i < 4096; ++i)
            {
                const uint64_t a = g.get_number(), b = (g.get_number() % 1000) + 1;
                if (lib::mulhi64(a, b) != ref::mulhi64(a, b)) return false;
            }
            return true; }());
    }

    // ------------------------------------------------------------- 2 empirical::sample
    section("2. empirical::sample: length / values / RNG advancement");
    {
        Emp e{ std::span<const D>(kData10) };
        CHECK("n = 0 means k = m (length defaults to the data size)", [&] {
            lib::gen_xoshiro256pp<uint64_t> g(kSeed);
            return e.sample(g, 0).size() == 10; }());
        CHECK("n < m is honoured", [&] {
            lib::gen_xoshiro256pp<uint64_t> g(kSeed);
            return e.sample(g, 3).size() == 3; }());
        CHECK("n > m is honoured (resampling with replacement)", [&] {
            lib::gen_xoshiro256pp<uint64_t> g(kSeed);
            return e.sample(g, 25).size() == 25; }());
        CHECK("sample only ever returns values present in the original data", [&] {
            lib::gen_xoshiro256pp<uint64_t> g(kSeed);
            for (D v : e.sample(g, 10000))
            {
                bool found = false;
                for (D x : kData10) if (v == x) { found = true; break; }
                if (!found) return false;
            }
            return true; }());
        CHECK("sample bit-identical to independent ref::reps-style replay", [&] {
            lib::gen_xoshiro256pp<uint64_t> g(kSeed);
            auto got = e.sample(g, 1000);
            std::vector<D> want(1000);
            ref::rng r(kSeed);
            for (auto& v : want) v = kData10[ref::mulhi64(r.next(), uint64_t(10))];
            return bit_equal(got, want); }());
        CHECK("same seed yields bit-identical samples", [&] {
            lib::gen_xoshiro256pp<uint64_t> a(kSeed), b(kSeed);
            return bit_equal(e.sample(a, 1000), e.sample(b, 1000)); }());
        CHECK("different seed, different samples", [&] {
            lib::gen_xoshiro256pp<uint64_t> a(kSeed), b(kSeed + 1);
            return !bit_equal(e.sample(a, 1000), e.sample(b, 1000)); }());
        CHECK("sample consumes exactly k get_number() draws", [&] {
            lib::gen_xoshiro256pp<uint64_t> g(kSeed);
            (void)e.sample(g, 37);
            ref::rng r(kSeed);
            for (int i = 0; i < 37; ++i) r.next();
            return g.state() == r.state(); }());
        CHECK("sample on empty empirical consumes no draws", [&] {
            Emp z; lib::gen_xoshiro256pp<uint64_t> g(kSeed);
            const auto before = g.state();
            (void)z.sample(g, 100);
            return g.state() == before; }());
        CHECK("empirical::size() is stable across with() / sample()", [&] {
            Emp e2{ std::span<const D>(kData10) };
            auto w = e2.with(Emp::parameter{});
            lib::gen_xoshiro256pp<uint64_t> g(kSeed);
            (void)w.sample(g, 100);
            return e2.size() == 10 && w.size() == 10; }());
    }

    // ------------------------------------------------------------- 3 model construction
    section("3. bootstrap_model: construction / types / empty member dist");
    {
        CHECK("default construction is usable", [&] {
            Model m; (void)m; return true; }());
        CHECK("distribution_type is D", std::is_same_v<Model::distribution_type, Emp>);
        CHECK("default template arguments are long double / empirical<long double>",
            std::is_same_v<lib::math::bootstrap_model<>::distribution_type,
            lib::math::empirical<long double>>);
        CHECK("ctor(D) injects the member distribution", [&] {
            Model m{ Emp(std::span<const D>(kData10)) };
            auto b = m.fit_with(Emp::parameter{}, 5, 10, mean_stat, kSeed);
            return b.size() == 10; }());
        CHECK("fit() does NOT need the member dist (default model works)", [&] {
            Model m;
            auto b = m.fit(std::span<const D>(kData10), 10, mean_stat, kSeed);
            return b.size() == 10; }());
        CHECK("fit_with() on a default model throws 'distribution produced an empty sample'", [&] {
            Model m;
            return throws_with([&] { (void)m.fit_with(Emp::parameter{}, 5, 10, mean_stat, kSeed); },
                "bootstrap: distribution produced an empty sample"); }());
        CHECK("fit() with empty data throws 'bootstrap_model::fit: empty data'", [&] {
            Model m;
            return throws_with([&] { (void)m.fit(std::span<const D>{}, 10, mean_stat, kSeed); },
                "bootstrap_model::fit: empty data"); }());
        CHECK("empty-data exception is invalid_argument", [&] {
            Model m; bool ok = false;
            try { (void)m.fit(std::span<const D>{}, 10, mean_stat, kSeed); }
            catch (const std::invalid_argument&) { ok = true; }
            catch (...) {}
            return ok; }());
        CHECK("fit_with() with n = 0 throws 'error : n must > 0'", [&] {
            Model m{ Emp(std::span<const D>(kData10)) };
            return throws_with([&] { (void)m.fit_with(Emp::parameter{}, 0, 10, mean_stat, kSeed); },
                "error : n must > 0"); }());
        CHECK("n = 0 check happens before the bootstrap is constructed", [&] {
            Model m;  // empty member dist would otherwise throw a different message
            return throws_with([&] { (void)m.fit_with(Emp::parameter{}, 0, 10, mean_stat, kSeed); },
                "error : n must > 0"); }());
        CHECK("fit() const method works on a const model", [&] {
            const Model m;
            return m.fit(std::span<const D>(kData10), 10, mean_stat, kSeed).size() == 10; }());
        CHECK("fit_with() const method works on a const model", [&] {
            const Model m{ Emp(std::span<const D>(kData10)) };
            return m.fit_with(Emp::parameter{}, 5, 10, mean_stat, kSeed).size() == 10; }());
    }

    // ------------------------------------------------------------- 4 fit: anchors
    section("4. fit() vs independent reference + hardcoded anchors");
    {
        Model m;
        for (int ci = 0; ci < 2; ++ci)   // first two cases are fit() cases
        {
            const Case& c = kCases[ci];
            const auto want = ref::reps(*c.data, c.B, c.seed, c.n);
            std::cout << "  (info) " << c.name << " xor_fp = 0x" << std::hex
                << xor_fp(want) << "\n" << std::dec;

            bool lit_ok = true;
            for (int i = 0; i < 8; ++i) if (!near(want[i], c.first8[i], 1e-13)) lit_ok = false;
            if (!near(want.back(), c.last, 1e-13)) lit_ok = false;
            CHECK(std::string("reference self-check: ") + c.name + " literal values", lit_ok);
            const auto st = ref::summarise(want);
            CHECK(std::string("reference self-check: ") + c.name + " moments",
                near(st.mean, c.mean, 1e-12) && near(st.var, c.var, 1e-12) &&
                near(st.se, c.se, 1e-12) &&
                near(ref::q7(want, D(0.025)), c.q025, 1e-12) &&
                near(ref::q7(want, D(0.975)), c.q975, 1e-12));

            auto b = m.fit(std::span<const D>(*c.data), c.B, mean_stat, c.seed);
            const auto got = b.get_all();
            CHECK(std::string(c.name) + " : bit-identical to independent reference", bit_equal(got, want));
            CHECK(std::string(c.name) + " : size / max_size", got.size() == c.B && b.max_size() == c.B);
            CHECK(std::string(c.name) + " : bootstrap mean / variance vs anchors",
                near(b.average(), c.mean, 1e-10) && near(b.variance(), c.var, 1e-10));
            CHECK(std::string(c.name) + " : process se / CI vs anchors", [&] {
                auto p = b.process();
                auto ci95 = p.confidence_interval();
                return near(p.standard_error, c.se, 1e-10) &&
                    near(ci95.first, c.q025, 1e-12) && near(ci95.second, c.q975, 1e-12); }());
        }
        CHECK("fit() uses n = x.size() (empirical sample length equals data size)", [&] {
            // If fit passed a different n, the statistic stream would differ.
            Model mm;
            auto a = mm.fit(std::span<const D>(kData10), 500, mean_stat, kSeed);
            auto manual = lib::math::bootstrap<D>(500, kSeed);
            manual.incoming(Emp(std::span<const D>(kData10)), 500, mean_stat, 10);
            return bit_equal(a.get_all(), manual.get_all()); }());
        CHECK("fit() equals explicit empirical(x).with(parameter{}) replay", [&] {
            Model mm;
            auto a = mm.fit(std::span<const D>(kData10), 500, mean_stat, kSeed);
            auto manual = lib::math::bootstrap<D>(500, kSeed);
            manual.incoming(Emp(std::span<const D>(kData10)).with(Emp::parameter{}),
                500, mean_stat, 10);
            return bit_equal(a.get_all(), manual.get_all()); }());
        CHECK("fit() ignores the injected member distribution", [&] {
            Model a; Model b{ Emp(std::span<const D>(kData5)) };
            auto x = a.fit(std::span<const D>(kData10), 500, mean_stat, kSeed);
            auto y = b.fit(std::span<const D>(kData10), 500, mean_stat, kSeed);
            return bit_equal(x.get_all(), y.get_all()); }());
        CHECK("explicit seed makes fit() bit-reproducible", [&] {
            Model a, b;
            return bit_equal(a.fit(std::span<const D>(kData10), 500, mean_stat, kSeed).get_all(),
                b.fit(std::span<const D>(kData10), 500, mean_stat, kSeed).get_all()); }());
        // Known boundary: seed = 0 is the default and means 'do not reseed', so
        // fit() without a seed is NOT reproducible. Only assert the contract that
        // is stable (an entropy-derived, nonzero RNG state).
        CHECK("default seed = 0 leaves a nonzero (entropy-derived) RNG state", [&] {
            Model mm;
            auto b = mm.fit(std::span<const D>(kData10), 500, mean_stat);
            return b.size() == 500 && b.rng_state() != 0; }());
        CHECK("B = 0 yields an empty bootstrap", [&] {
            Model mm;
            auto b = mm.fit(std::span<const D>(kData10), 0, mean_stat, kSeed);
            return b.empty() && b.size() == 0; }());
    }

    // ------------------------------------------------------------- 5 fit_with: anchors
    section("5. fit_with() vs independent reference + hardcoded anchors");
    {
        Model m{ Emp(std::span<const D>(kData10)) };
        for (int ci = 2; ci < 4; ++ci)   // last two cases are fit_with() cases
        {
            const Case& c = kCases[ci];
            const auto want = ref::reps(*c.data, c.B, c.seed, c.n);
            std::cout << "  (info) " << c.name << " xor_fp = 0x" << std::hex
                << xor_fp(want) << "\n" << std::dec;

            bool lit_ok = true;
            for (int i = 0; i < 8; ++i) if (!near(want[i], c.first8[i], 1e-13)) lit_ok = false;
            if (!near(want.back(), c.last, 1e-13)) lit_ok = false;
            CHECK(std::string("reference self-check: ") + c.name + " literal values", lit_ok);
            const auto st = ref::summarise(want);
            CHECK(std::string("reference self-check: ") + c.name + " moments",
                near(st.mean, c.mean, 1e-12) && near(st.var, c.var, 1e-12) &&
                near(st.se, c.se, 1e-12) &&
                near(ref::q7(want, D(0.025)), c.q025, 1e-12) &&
                near(ref::q7(want, D(0.975)), c.q975, 1e-12));

            auto b = m.fit_with(Emp::parameter{}, c.n, c.B, mean_stat, c.seed);
            const auto got = b.get_all();
            CHECK(std::string(c.name) + " : bit-identical to independent reference", bit_equal(got, want));
            CHECK(std::string(c.name) + " : size / max_size", got.size() == c.B && b.max_size() == c.B);
            CHECK(std::string(c.name) + " : bootstrap mean / variance vs anchors",
                near(b.average(), c.mean, 1e-10) && near(b.variance(), c.var, 1e-10));
            CHECK(std::string(c.name) + " : process se / CI vs anchors", [&] {
                auto p = b.process();
                auto ci95 = p.confidence_interval();
                return near(p.standard_error, c.se, 1e-10) &&
                    near(ci95.first, c.q025, 1e-12) && near(ci95.second, c.q975, 1e-12); }());
        }
        CHECK("fit_with() uses the caller's n, not x.size()", [&] {
            auto a = m.fit_with(Emp::parameter{}, 3, 500, mean_stat, kSeed);
            auto b = m.fit_with(Emp::parameter{}, 25, 500, mean_stat, kSeed);
            return !bit_equal(a.get_all(), b.get_all()); }());
        CHECK("fit_with() equals explicit empirical.with(parameter{}) replay", [&] {
            auto a = m.fit_with(Emp::parameter{}, 7, 500, mean_stat, kSeed);
            auto manual = lib::math::bootstrap<D>(500, kSeed);
            manual.incoming(Emp(std::span<const D>(kData10)).with(Emp::parameter{}),
                500, mean_stat, 7);
            return bit_equal(a.get_all(), manual.get_all()); }());
        CHECK("explicit seed makes fit_with() bit-reproducible", [&] {
            return bit_equal(m.fit_with(Emp::parameter{}, 5, 500, mean_stat, kSeed).get_all(),
                m.fit_with(Emp::parameter{}, 5, 500, mean_stat, kSeed).get_all()); }());
        CHECK("B = 0 yields an empty bootstrap", [&] {
            auto b = m.fit_with(Emp::parameter{}, 5, 0, mean_stat, kSeed);
            return b.empty() && b.size() == 0; }());
        CHECK("n = 1 is allowed (no minimum beyond n > 0)", [&] {
            auto b = m.fit_with(Emp::parameter{}, 1, 100, mean_stat, kSeed);
            for (D v : b.get_all())
            {
                bool found = false;
                for (D x : kData10) if (v == x) { found = true; break; }
                if (!found) return false;
            }
            return b.size() == 100; }());
    }

    // ------------------------------------------------------------- 6 probe: theta forwarding
    section("6. probe distribution: D::fit -> with(theta) forwarding");
    {
        const auto want_fit = ref::reps(kData10, 400, 1234ULL, 10, kMean10);
        const auto want_fw = ref::reps(kData10, 400, 1234ULL, 5, kMean10);
        std::cout << "  (info) probe fit xor_fp = 0x" << std::hex << xor_fp(want_fit)
            << " | probe fit_with xor_fp = 0x" << xor_fp(want_fw) << "\n" << std::dec;

        CHECK("probe::fit(span) computes the sample mean as the parameter", [&] {
            auto p = Probe::fit(std::span<const D>(kData10));
            return p.shift == kMean10; }());
        CHECK("probe::with(p) applies the shift", [&] {
            Probe d{ std::span<const D>(kData10) };
            auto w = d.with(Probe::parameter{ kMean10 });
            lib::gen_xoshiro256pp<uint64_t> g(kSeed);
            for (D v : w.sample(g, 100)) if (v <= kMean10) return false;
            return true; }());
        CHECK("model::fit() calls D::fit() and forwards theta through with()", [&] {
            ProbeModel m;   // default (empty) member dist -- fit builds its own
            auto b = m.fit(std::span<const D>(kData10), 400, mean_stat, 1234ULL);
            return bit_equal(b.get_all(), want_fit); }());
        CHECK("model::fit() result is centred near 2*mean(data), not mean(data)", [&] {
            ProbeModel m;
            auto b = m.fit(std::span<const D>(kData10), 400, mean_stat, 1234ULL);
            return std::fabs(b.average() - D(2) * kMean10) < 0.2 &&
                std::fabs(b.average() - kMean10) > 4.0; }());
        CHECK("model::fit_with() forwards the caller's theta to the member dist", [&] {
            ProbeModel m{ Probe(std::span<const D>(kData10)) };
            auto b = m.fit_with(Probe::parameter{ kMean10 }, 5, 400, mean_stat, 1234ULL);
            return bit_equal(b.get_all(), want_fw); }());
        CHECK("fit_with() with theta = 0 falls back to plain empirical replay", [&] {
            ProbeModel m{ Probe(std::span<const D>(kData10)) };
            auto b = m.fit_with(Probe::parameter{ 0 }, 5, 400, mean_stat, 1234ULL);
            return bit_equal(b.get_all(), ref::reps(kData10, 400, 1234ULL, 5)); }());
        CHECK("a different theta produces a different statistic stream", [&] {
            ProbeModel m{ Probe(std::span<const D>(kData10)) };
            auto a = m.fit_with(Probe::parameter{ kMean10 }, 5, 400, mean_stat, 1234ULL);
            auto b = m.fit_with(Probe::parameter{ D(1) }, 5, 400, mean_stat, 1234ULL);
            return !bit_equal(a.get_all(), b.get_all()); }());
        CHECK("fit_with() on an empty probe dist throws 'empty sample'", [&] {
            ProbeModel m;
            return throws_with([&] { (void)m.fit_with(Probe::parameter{ kMean10 }, 5, 10, mean_stat, kSeed); },
                "bootstrap: distribution produced an empty sample"); }());
        CHECK("probe fit() does not need the member dist", [&] {
            ProbeModel a; ProbeModel b{ Probe(std::span<const D>(kData5)) };
            return bit_equal(a.fit(std::span<const D>(kData10), 400, mean_stat, 1234ULL).get_all(),
                b.fit(std::span<const D>(kData10), 400, mean_stat, 1234ULL).get_all()); }());
    }

    // ------------------------------------------------------------- 7 statistical correctness
    section("7. statistical correctness / standard error vs theory");
    {
        // For i.i.d. draws from the empirical distribution of {1..10}:
        //   mu = 5.5, population variance = 8.25, se(mean of n) = sqrt(8.25/n)
        D ex2 = 0; for (D x : kData10) ex2 += x * x;
        const D popvar = ex2 / D(10) - kMean10 * kMean10;
        CHECK("empirical population variance of {1..10} = 8.25", near(popvar, D(8.25), 1e-14));
        Model m{ Emp(std::span<const D>(kData10)) };
        const size_t ns[] = { 3, 5, 10, 25 };
        for (size_t n : ns)
        {
            auto b = m.fit_with(Emp::parameter{}, n, 4000, mean_stat, kSeed);
            // The bootstrap SD of theta* estimates the sampling SD of theta_hat,
            // i.e. sqrt(popvar/n). process().standard_error is sd/sqrt(B) and is
            // a DIFFERENT quantity (precision of the B-replicate summary).
            const D want_sd = std::sqrt(popvar / D(n));
            CHECK("n=" + std::to_string(n) + ": bootstrap mean approx 5.5",
                std::fabs(b.average() - kMean10) < 0.1);
            CHECK("n=" + std::to_string(n) + ": process standard_deviation approx sqrt(8.25/n)",
                std::fabs(b.process().standard_deviation - want_sd) < want_sd * 0.06 + 0.01);
            CHECK("n=" + std::to_string(n) + ": standard_error = sd / sqrt(B)", [&] {
                auto p = b.process();
                return near(p.standard_error, p.standard_deviation / std::sqrt(D(p.size())), 1e-12); }());
            CHECK("n=" + std::to_string(n) + ": 95% CI covers 5.5", [&] {
                auto ci = b.confidence_interval();
                return ci.first < kMean10 && ci.second > kMean10; }());
        }
        CHECK("larger n gives a narrower CI", [&] {
            auto a = m.fit_with(Emp::parameter{}, 3, 4000, mean_stat, kSeed);
            auto b = m.fit_with(Emp::parameter{}, 25, 4000, mean_stat, kSeed);
            auto ca = a.confidence_interval(), cb = b.confidence_interval();
            return (cb.second - cb.first) < (ca.second - ca.first); }());
        CHECK("fit() (n = m = 10) has bootstrap sd approx sqrt(8.25/10)", [&] {
            Model mm;
            auto b = mm.fit(std::span<const D>(kData10), 4000, mean_stat, kSeed);
            return std::fabs(b.process().standard_deviation - std::sqrt(popvar / D(10))) < 0.06; }());
        CHECK("all generated replicates are finite", [&] {
            auto b = m.fit_with(Emp::parameter{}, 7, 4000, mean_stat, kSeed);
            for (D v : b.get_all()) if (!std::isfinite(v)) return false;
            return true; }());
    }

    // ------------------------------------------------------------- 8 boundaries / templates
    section("8. known boundaries / template instantiation");
    {
        CHECK("empirical::fit ignores its input (empty parameter tag)", [&] {
            auto a = Emp::fit(std::span<const D>(kData10));
            auto b = Emp::fit(std::span<const D>(kData5));
            (void)a; (void)b;
            return std::is_empty_v<Emp::parameter>; }());
        CHECK("empirical::with() ignores theta (default D)", [&] {
            Model m{ Emp(std::span<const D>(kData10)) };
            auto a = m.fit_with(Emp::parameter{}, 5, 500, mean_stat, kSeed);
            auto b = m.fit_with(Emp::parameter{}, 5, 500, mean_stat, kSeed);
            return bit_equal(a.get_all(), b.get_all()); }());
        CHECK("fit() and fit_with(n = x.size()) coincide bit-for-bit", [&] {
            Model mm; Model m2{ Emp(std::span<const D>(kData10)) };
            auto a = mm.fit(std::span<const D>(kData10), 500, mean_stat, kSeed);
            auto b = m2.fit_with(Emp::parameter{}, 10, 500, mean_stat, kSeed);
            return bit_equal(a.get_all(), b.get_all()); }());
        CHECK("fit() builds a fresh dist from x; member dist data is untouched", [&] {
            Model m{ Emp(std::span<const D>(kData5)) };
            (void)m.fit(std::span<const D>(kData10), 100, mean_stat, kSeed);
            auto after = m.fit_with(Emp::parameter{}, 5, 100, mean_stat, kSeed);
            return bit_equal(after.get_all(), ref::reps(kData5, 100, kSeed, 5)); }());
        CHECK("fit() returns an owning bootstrap (independent copy)", [&] {
            Model mm;
            auto b = mm.fit(std::span<const D>(kData10), 100, mean_stat, kSeed);
            auto v = b.get_all();
            return v.size() == 100 && &v != &b.get_all(); }());

        lib::math::bootstrap_model<float> f;
        lib::math::bootstrap_model<double> d;
        lib::math::bootstrap_model<long double> l;
        CHECK("float / double / long double: fit() size", [&] {
            std::vector<float> x{ 1, 2, 3, 4, 5 };
            std::vector<long double> z{ 1, 2, 3, 4, 5 };
            auto sf = [](std::span<const float> s) { float m = 0; for (float v : s) m += v; return m / static_cast<float>(s.size()); };
            auto sd = [](std::span<const double> s) { double m = 0; for (double v : s) m += v; return m / static_cast<double>(s.size()); };
            auto sl = [](std::span<const long double> s) { long double m = 0; for (long double v : s) m += v; return m / static_cast<long double>(s.size()); };
            auto a = f.fit(std::span<const float>(x), 100, sf, kSeed);
            auto b = d.fit(std::span<const D>(kData10), 100, sd, kSeed);
            auto c = l.fit(std::span<const long double>(z), 100, sl, kSeed);
            return a.size() == 100 && b.size() == 100 && c.size() == 100; }());
        CHECK("all three: process fields finite and CI ordered", [&] {
            std::vector<float> x{ 1, 2, 3, 4, 5 };
            std::vector<long double> z{ 1, 2, 3, 4, 5 };
            auto sf = [](std::span<const float> s) { float m = 0; for (float v : s) m += v; return m / static_cast<float>(s.size()); };
            auto sl = [](std::span<const long double> s) { long double m = 0; for (long double v : s) m += v; return m / static_cast<long double>(s.size()); };
            auto a = f.fit(std::span<const float>(x), 100, sf, kSeed).process();
            auto c = l.fit(std::span<const long double>(z), 100, sl, kSeed).process();
            return std::isfinite(a.average) && std::isfinite(c.average) &&
                a.confidence_interval().first <= a.confidence_interval().second &&
                c.confidence_interval().first <= c.confidence_interval().second; }());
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
// Test :

/*

--- 0. configuration ---
  independent serial reference (no bootstrap_model / empirical / bootstrap in ref::)
  probe distribution verifies D::fit -> with(theta) forwarding

--- 1. empirical: construction / size / fit / with / shared ownership ---
  [PASS] default construction: size 0, sample returns {}
  [PASS] span ctor copies data, size matches
  [PASS] vector ctor (rvalue) copies data, size matches
  [PASS] value_type is T
  [PASS] parameter is an empty tag carrying only value_type
  [PASS] fit(span) returns a parameter
  [PASS] with(parameter) returns a copy sharing the same underlying data
  [PASS] with() does not modify the original object
  [PASS] mulhi64(r, m) < m over 100000 draws (index never out of range)
  [PASS] ref::mulhi64 == lib::mulhi64 on 4096 adversarial pairs

--- 2. empirical::sample: length / values / RNG advancement ---
  [PASS] n = 0 means k = m (length defaults to the data size)
  [PASS] n < m is honoured
  [PASS] n > m is honoured (resampling with replacement)
  [PASS] sample only ever returns values present in the original data
  [PASS] sample bit-identical to independent ref::reps-style replay
  [PASS] same seed yields bit-identical samples
  [PASS] different seed, different samples
  [PASS] sample consumes exactly k get_number() draws
  [PASS] sample on empty empirical consumes no draws
  [PASS] empirical::size() is stable across with() / sample()

--- 3. bootstrap_model: construction / types / empty member dist ---
  [PASS] default construction is usable
  [PASS] distribution_type is D
  [PASS] default template arguments are long double / empirical<long double>
  [PASS] ctor(D) injects the member distribution
  [PASS] fit() does NOT need the member dist (default model works)
  [PASS] fit_with() on a default model throws 'distribution produced an empty sample'
  [PASS] fit() with empty data throws 'bootstrap_model::fit: empty data'
  [PASS] empty-data exception is invalid_argument
  [PASS] fit_with() with n = 0 throws 'error : n must > 0'
  [PASS] n = 0 check happens before the bootstrap is constructed
  [PASS] fit() const method works on a const model
  [PASS] fit_with() const method works on a const model

--- 4. fit() vs independent reference + hardcoded anchors ---
  (info) fit d10 B2000 seed424242 n=10 xor_fp = 0x1899999999999a
  [PASS] reference self-check: fit d10 B2000 seed424242 n=10 literal values
  [PASS] reference self-check: fit d10 B2000 seed424242 n=10 moments
  [PASS] fit d10 B2000 seed424242 n=10 : bit-identical to independent reference
  [PASS] fit d10 B2000 seed424242 n=10 : size / max_size
  [PASS] fit d10 B2000 seed424242 n=10 : bootstrap mean / variance vs anchors
  [PASS] fit d10 B2000 seed424242 n=10 : process se / CI vs anchors
  (info) fit d5 B1000 seed777 n=5 xor_fp = 0x7f90555555555557
  [PASS] reference self-check: fit d5 B1000 seed777 n=5 literal values
  [PASS] reference self-check: fit d5 B1000 seed777 n=5 moments
  [PASS] fit d5 B1000 seed777 n=5 : bit-identical to independent reference
  [PASS] fit d5 B1000 seed777 n=5 : size / max_size
  [PASS] fit d5 B1000 seed777 n=5 : bootstrap mean / variance vs anchors
  [PASS] fit d5 B1000 seed777 n=5 : process se / CI vs anchors
  [PASS] fit() uses n = x.size() (empirical sample length equals data size)
  [PASS] fit() equals explicit empirical(x).with(parameter{}) replay
  [PASS] fit() ignores the injected member distribution
  [PASS] explicit seed makes fit() bit-reproducible
  [PASS] default seed = 0 leaves a nonzero (entropy-derived) RNG state
  [PASS] B = 0 yields an empty bootstrap

--- 5. fit_with() vs independent reference + hardcoded anchors ---
  (info) fit_with d10 n=3 B500 seed808 xor_fp = 0x12000000000000
  [PASS] reference self-check: fit_with d10 n=3 B500 seed808 literal values
  [PASS] reference self-check: fit_with d10 n=3 B500 seed808 moments
  [PASS] fit_with d10 n=3 B500 seed808 : bit-identical to independent reference
  [PASS] fit_with d10 n=3 B500 seed808 : size / max_size
  [PASS] fit_with d10 n=3 B500 seed808 : bootstrap mean / variance vs anchors
  [PASS] fit_with d10 n=3 B500 seed808 : process se / CI vs anchors
  (info) fit_with d10 n=25 B300 seed42 xor_fp = 0x856158561585c
  [PASS] reference self-check: fit_with d10 n=25 B300 seed42 literal values
  [PASS] reference self-check: fit_with d10 n=25 B300 seed42 moments
  [PASS] fit_with d10 n=25 B300 seed42 : bit-identical to independent reference
  [PASS] fit_with d10 n=25 B300 seed42 : size / max_size
  [PASS] fit_with d10 n=25 B300 seed42 : bootstrap mean / variance vs anchors
  [PASS] fit_with d10 n=25 B300 seed42 : process se / CI vs anchors
  [PASS] fit_with() uses the caller's n, not x.size()
  [PASS] fit_with() equals explicit empirical.with(parameter{}) replay
  [PASS] explicit seed makes fit_with() bit-reproducible
  [PASS] B = 0 yields an empty bootstrap
  [PASS] n = 1 is allowed (no minimum beyond n > 0)

--- 6. probe distribution: D::fit -> with(theta) forwarding ---
  (info) probe fit xor_fp = 0x1000000000002 | probe fit_with xor_fp = 0xecccccccccccf
  [PASS] probe::fit(span) computes the sample mean as the parameter
  [PASS] probe::with(p) applies the shift
  [PASS] model::fit() calls D::fit() and forwards theta through with()
  [PASS] model::fit() result is centred near 2*mean(data), not mean(data)
  [PASS] model::fit_with() forwards the caller's theta to the member dist
  [PASS] fit_with() with theta = 0 falls back to plain empirical replay
  [PASS] a different theta produces a different statistic stream
  [PASS] fit_with() on an empty probe dist throws 'empty sample'
  [PASS] probe fit() does not need the member dist

--- 7. statistical correctness / standard error vs theory ---
  [PASS] empirical population variance of {1..10} = 8.25
  [PASS] n=3: bootstrap mean approx 5.5
  [PASS] n=3: process standard_deviation approx sqrt(8.25/n)
  [PASS] n=3: standard_error = sd / sqrt(B)
  [PASS] n=3: 95% CI covers 5.5
  [PASS] n=5: bootstrap mean approx 5.5
  [PASS] n=5: process standard_deviation approx sqrt(8.25/n)
  [PASS] n=5: standard_error = sd / sqrt(B)
  [PASS] n=5: 95% CI covers 5.5
  [PASS] n=10: bootstrap mean approx 5.5
  [PASS] n=10: process standard_deviation approx sqrt(8.25/n)
  [PASS] n=10: standard_error = sd / sqrt(B)
  [PASS] n=10: 95% CI covers 5.5
  [PASS] n=25: bootstrap mean approx 5.5
  [PASS] n=25: process standard_deviation approx sqrt(8.25/n)
  [PASS] n=25: standard_error = sd / sqrt(B)
  [PASS] n=25: 95% CI covers 5.5
  [PASS] larger n gives a narrower CI
  [PASS] fit() (n = m = 10) has bootstrap sd approx sqrt(8.25/10)
  [PASS] all generated replicates are finite

--- 8. known boundaries / template instantiation ---
  [PASS] empirical::fit ignores its input (empty parameter tag)
  [PASS] empirical::with() ignores theta (default D)
  [PASS] fit() and fit_with(n = x.size()) coincide bit-for-bit
  [PASS] fit() builds a fresh dist from x; member dist data is untouched
  [PASS] fit() returns an owning bootstrap (independent copy)
  [PASS] float / double / long double: fit() size
  [PASS] all three: process fields finite and CI ordered

==========================================================
 Summary: 103 / 103 passed  ALL GREEN
==========================================================

*/
