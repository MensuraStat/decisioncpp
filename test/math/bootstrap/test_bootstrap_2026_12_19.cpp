#include "stat/bootstrap.h"
#include "stat/bootstrap_model.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <deque>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

using D = double;
using BS = lib::math::bootstrap<D>;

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
static D mean_of(const std::vector<D>& v)
{
    D s = 0; for (D x : v) s += x; return s / D(v.size());
}
static D var_of(const std::vector<D>& v)
{
    D m = mean_of(v), s = 0; for (D x : v) s += (x - m) * (x - m);
    return s / D(v.size() - 1);
}

// The statistic under test: mean, summing in insertion order.
static auto mean_stat = [](std::span<const D> s) { D m = 0; for (D x : s) m += x; return m / D(s.size()); };

// -----------------------------------------------------------------------------
// Independent reference: rewritten from the documented algorithm. NOTHING here
// calls lib::math::bootstrap. SplitMix64 seeding, xoshiro256pp stepping, mulhi64
// and Lemire-style rejection sampling are reimplemented from the spec, so the
// resampling loop itself is independently checked.
//
//   Nonparametric: X* ~ i.i.d. F_hat_n; get[j] = src[bounded(rng, 0, n-1)]
//   Parametric:    dist.sample(rng_engine(), n) -- empirical uses
//                  mulhi64(rng.get_number(), m), identically to bounded(0,m-1)
//                  up to the negligible (2^64 mod m)/2^64 rejection probability.
//   Quantile: R-7 / type-7, idx = p*(n-1), linear interpolation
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
        void discard(uint64_t n) { while (n-- > 0) next(); }
    };

    static uint64_t mulhi64(uint64_t a, uint64_t b)
    {
        const uint64_t al = a & 0xFFFFFFFFULL, ah = a >> 32;
        const uint64_t bl = b & 0xFFFFFFFFULL, bh = b >> 32;
        const uint64_t ll = al * bl, hl = ah * bl, lh = al * bh, hh = ah * bh;
        const uint64_t m1 = hl + (ll >> 32), m2 = lh + (m1 & 0xFFFFFFFFULL);
        return hh + (m1 >> 32) + (m2 >> 32);
    }

    static uint64_t bounded(rng& r, uint64_t a, uint64_t b)
    {
        if (a > b) { uint64_t c = b; b = a; a = c; }
        const uint64_t range = b - a + 1;
        if (range == 0) return r.next();
        const uint64_t threshold = (uint64_t{ 0 } - range) % range;
        uint64_t lo, hi;
        do {
            const uint64_t x = r.next();
            lo = x * range;
            hi = mulhi64(x, range);
        } while (lo < threshold);
        return a + hi;
    }

    static D stat(const std::vector<D>& v)
    {
        D m = 0; for (D x : v) m += x; return m / D(v.size());
    }

    // Continue drawing from an existing RNG state (for accumulated incoming calls).
    static void append_replicates(rng& r, std::vector<D>& out,
        const std::vector<D>& data, size_t rounds)
    {
        const size_t n = data.size();
        for (size_t i = 0; i < rounds; ++i)
        {
            std::vector<D> get(n);
            for (size_t j = 0; j < n; ++j) get[j] = data[bounded(r, 0, n - 1)];
            out.push_back(stat(get));
        }
    }
    static std::vector<D> replicates(const std::vector<D>& data, size_t B, uint64_t seed,
        size_t cap = std::numeric_limits<size_t>::max())
    {
        std::vector<D> out;
        rng r(seed);
        append_replicates(r, out, data, std::min(B, cap));
        return out;
    }

    static std::vector<D> empirical_replicates(const std::vector<D>& data, size_t B,
        uint64_t seed, size_t n,
        size_t cap = std::numeric_limits<size_t>::max())
    {
        const size_t m = data.size();
        const size_t k = (n == 0) ? m : n;
        std::vector<D> out;
        rng r(seed);
        const size_t rounds = std::min(B, cap);
        for (size_t i = 0; i < rounds; ++i)
        {
            std::vector<D> get(k);
            for (auto& v : get) v = data[mulhi64(r.next(), static_cast<uint64_t>(m))];
            out.push_back(stat(get));
        }
        return out;
    }

    static D q7(std::vector<D> s, D p)
    {
        if (s.empty()) return std::numeric_limits<D>::quiet_NaN();
        if (std::isnan(p)) return std::numeric_limits<D>::quiet_NaN();
        std::sort(s.begin(), s.end());
        p = std::clamp(p, D(0), D(1));
        const size_t n = s.size();
        const D idx = p * D(n - 1);
        const size_t i = static_cast<size_t>(idx);
        if (i >= n - 1) return s.back();
        const D frac = idx - D(i);
        return s[i] * (D(1) - frac) + s[i + 1] * frac;
    }

    struct stats
    {
        D mean = 0, var = 0, sd = 0, se = 0, sum = 0;
        D min = 0, max = 0, median = 0, iqr = 0;
    };
    static stats summarise(std::vector<D> s)
    {
        stats t;
        const size_t B = s.size();
        std::sort(s.begin(), s.end());
        t.sum = std::accumulate(s.begin(), s.end(), D(0));
        t.mean = t.sum / D(B);
        D ss = 0; for (D x : s) ss += (x - t.mean) * (x - t.mean);
        t.var = ss / D(B - 1);
        t.sd = std::sqrt(t.var);
        t.se = t.sd / std::sqrt(D(B));
        t.min = s.front(); t.max = s.back();
        t.median = q7(s, D(0.5));
        t.iqr = q7(s, D(0.75)) - q7(s, D(0.25));
        return t;
    }
}

static bool throws_with(const std::function<void()>& f, const std::string& msg)
{
    try { f(); return false; }
    catch (const std::exception& e) { return std::string(e.what()).find(msg) != std::string::npos; }
    catch (...) { return false; }
}

static const std::vector<D> kData10{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 };
static const std::vector<D> kData5{ 2, -1, 7, 0.5, 3.25 };
static const uint64_t kSeed = 424242ULL;

// Hardcoded anchors produced by the independent reference above (literal values
// use tolerances; whole-vector integrity uses bit_equal against the same-machine
// independent reference, never an XOR fingerprint).
struct Case
{
    const char* name;
    const std::vector<D>* data;
    size_t B;
    uint64_t seed;
    D first8[8];
    D last;
    D mean, var, sd, se, sum, median, iqr, q025, q975;
};

static const Case kCases[] = {
    { "A d10 B2000 seed424242", &kData10, 2000, 424242ULL,
      { 6.2999999999999998, 6.0, 6.2999999999999998, 6.2999999999999998,
        4.2000000000000002, 4.5, 5.2000000000000002, 5.4000000000000004 },
      3.2999999999999998,
      5.4943499999999803, 0.78871743621811952, 0.88809765015910247, 0.0198584671641358,
      10988.699999999961, 5.5, 1.1999999999999993, 3.7999999999999998, 7.2999999999999998 },
    { "B d10 B500 seed808", &kData10, 500, 808ULL,
      { 6.7000000000000002, 6.2999999999999998, 6.0, 6.0,
        4.2999999999999998, 7.5999999999999996, 4.2000000000000002, 5.2999999999999998 },
      6.0999999999999996,
      5.4996000000000036, 0.84825635270541311, 0.92100833476435662, 0.04118874488753968,
      2749.800000000002, 5.4000000000000004, 1.1999999999999993, 3.7000000000000002, 7.3049999999999962 },
    { "C d10 B1000 seed7", &kData10, 1000, 7ULL,
      { 5.4000000000000004, 3.3999999999999999, 4.5999999999999996, 6.2000000000000002,
        4.7000000000000002, 5.4000000000000004, 4.4000000000000004, 6.5999999999999996 },
      5.9000000000000004,
      5.4874000000000054, 0.8002615015015031, 0.89457336283923805, 0.028288893606882245,
      5487.4000000000051, 5.5, 1.2249999999999996, 3.7000000000000002, 7.0999999999999996 },
    { "D d5 B3000 seed999", &kData5, 3000, 999ULL,
      { 1.45, 2.1000000000000001, 3.6499999999999999, 1.8999999999999999,
        1.3999999999999999, 3.6499999999999999, 0.80000000000000004, 3.5 },
      3.25,
      2.3888833333332982, 1.5916077889852198, 1.2615893900097686, 0.023033365573917761,
      7166.649999999895, 2.3500000000000001, 1.7000000000000002, 0.14999999999999999, 4.9500000000000002 }
};

// A distribution that refuses to produce samples, for the empty-sample guard.
struct EmptyDist
{
    std::vector<D> sample(lib::gen_xoshiro256pp<uint64_t>&, size_t) const { return {}; }
};

// =============================================================================
int main()
{
    section("0. configuration");
    std::cout << "  independent serial reference (no bootstrap<T> in ref::) | R-7 quantile | 5 anchors\n";

    // ------------------------------------------------------------- 1 construction / RNG
    section("1. construction / RNG control");
    {
        CHECK("explicit seed: rng_state hardcoded SplitMix64 value 14436730839898477291", [&] {
            BS b(4000, kSeed);
            return b.rng_state() == 14436730839898477291ULL; }());
        CHECK("rng_state equals independently rewritten ref::rng(seed).state()", [&] {
            BS b(4000, kSeed); ref::rng r(kSeed);
            return b.rng_state() == r.state(); }());
        CHECK("rng_state equals gen_xoshiro256pp(seed).state()", [&] {
            BS b(4000, kSeed);
            lib::gen_xoshiro256pp<uint64_t> g(kSeed);
            return b.rng_state() == g.state(); }());
        CHECK("seed = 0 means 'do not reseed': two default objects differ, both nonzero", [&] {
            BS a(10, 0), b(10, 0);
            return a.rng_state() != 0 && b.rng_state() != 0 && a.rng_state() != b.rng_state(); }());
        CHECK("fresh object: empty, size 0, max_size preserved", [&] {
            BS b(4000, kSeed);
            return b.empty() && b.size() == 0 && b.max_size() == 4000; }());
        CHECK("rng_reseed makes two objects agree", [&] {
            BS a(10, 0), b(10, 999);
            a.rng_reseed(kSeed); b.rng_reseed(kSeed);
            return a.rng_state() == b.rng_state() && a.rng_state() == 14436730839898477291ULL; }());
        CHECK("rng_discard(3) hardcoded state 18000210623578332077", [&] {
            BS b(10, kSeed); b.rng_discard(3);
            return b.rng_state() == 18000210623578332077ULL; }());
        CHECK("rng_discard(3) equals three next() on an independent ref::rng", [&] {
            BS b(10, kSeed); b.rng_discard(3);
            ref::rng r(kSeed); r.discard(3);
            return b.rng_state() == r.state(); }());
        CHECK("rng_engine() exposes the same underlying state", [&] {
            BS b(10, kSeed); b.rng_discard(5);
            return b.rng_engine().state() == b.rng_state(); }());
        CHECK("ran_xoshiro256pp(0,9) first 12 draws hardcoded (rejection sampling)", [&] {
            const uint64_t want[12] = { 0, 5, 6, 9, 4, 3, 3, 8, 8, 7, 3, 9 };
            lib::ran_xoshiro256pp<uint64_t> r(kSeed);
            for (int i = 0; i < 12; ++i) if (r(0, 9) != want[i]) return false;
            return true; }());
        CHECK("rejection threshold for m=10 equals 2^64 mod 10 = 6",
            (uint64_t{ 0 } - uint64_t(10)) % uint64_t(10) == 6);
        CHECK("ref::mulhi64 == lib::mulhi64 on 4096 adversarial pairs", [&] {
            lib::gen_xoshiro256pp<uint64_t> g(kSeed);
            for (int i = 0; i < 4096; ++i)
            {
                const uint64_t a = g.get_number(), b = (g.get_number() % 1000) + 1;
                if (lib::mulhi64(a, b) != ref::mulhi64(a, b)) return false;
            }
            return true; }());
        CHECK("ref::bounded == lib::ran_xoshiro256pp over 10000 draws", [&] {
            lib::ran_xoshiro256pp<uint64_t> a(kSeed);
            ref::rng r(kSeed);
            for (int i = 0; i < 10000; ++i) if (a(0, 9) != ref::bounded(r, 0, 9)) return false;
            return true; }());
    }

    // ------------------------------------------------------------- 2 independent anchors
    section("2. nonparametric incoming vs independent serial reference + hardcoded anchors");
    {
        for (const Case& c : kCases)
        {
            const auto want = ref::replicates(*c.data, c.B, c.seed);
            const uint64_t fp = xor_fp(want);
            // Informational only: an XOR fingerprint flips on any single last-bit
            // difference across libm / build chains, so it is never contractual.
            std::cout << "  (info) " << c.name << " xor_fp = 0x" << std::hex << fp << "\n" << std::dec;

            bool lit_ok = true;
            for (int i = 0; i < 8; ++i) if (!near(want[i], c.first8[i], 1e-13)) lit_ok = false;
            if (!near(want.back(), c.last, 1e-13)) lit_ok = false;
            CHECK(std::string("reference self-check: ") + c.name + " literal values", lit_ok);
            const auto st = ref::summarise(want);
            CHECK(std::string("reference self-check: ") + c.name + " moments",
                near(st.mean, c.mean, 1e-12) && near(st.var, c.var, 1e-12) &&
                near(st.sd, c.sd, 1e-12) && near(st.se, c.se, 1e-12) &&
                near(st.sum, c.sum, 1e-9) && near(st.median, c.median, 1e-12) &&
                near(st.iqr, c.iqr, 1e-12) &&
                near(ref::q7(want, D(0.025)), c.q025, 1e-12) &&
                near(ref::q7(want, D(0.975)), c.q975, 1e-12));

            BS b(c.B + 100, c.seed);
            b.incoming(*c.data, c.B, mean_stat);
            const auto got = b.get_all();
            CHECK(std::string(c.name) + " : bit-identical to independent reference", bit_equal(got, want));
            CHECK(std::string(c.name) + " : size / max_size", got.size() == c.B && b.max_size() == c.B + 100);
            CHECK(std::string(c.name) + " : insertion-order mean / variance vs anchors",
                near(b.average(), c.mean, 1e-10) && near(b.variance(), c.var, 1e-10));
            CHECK(std::string(c.name) + " : sorted-order process moments vs anchors", [&] {
                auto p = b.process();
                return near(p.average, c.mean, 1e-10) && near(p.variance, c.var, 1e-10) &&
                    near(p.standard_deviation, c.sd, 1e-10) && near(p.standard_error, c.se, 1e-10) &&
                    near(p.sum, c.sum, 1e-9) && near(p.median, c.median, 1e-10) &&
                    near(p.iqr, c.iqr, 1e-10); }());
            CHECK(std::string(c.name) + " : R-7 CI endpoints vs anchors", [&] {
                auto ci = b.confidence_interval();
                return near(ci.first, c.q025, 1e-12) && near(ci.second, c.q975, 1e-12); }());
        }
        CHECK("independent reference is deterministic (same args, same bits)",
            bit_equal(ref::replicates(kData10, 500, kSeed), ref::replicates(kData10, 500, kSeed)));
        CHECK("different seed, different replicates",
            !bit_equal(ref::replicates(kData10, 500, kSeed), ref::replicates(kData10, 500, kSeed + 1)));
    }

    // ------------------------------------------------------------- 3 nonparametric incoming
    section("3. nonparametric incoming: capacity / accumulation / containers / stat forms");
    {
        CHECK("capacity truncation: rounds = min(range, max_storage)", [&] {
            BS b(100, kSeed);
            b.incoming(kData10, 500, mean_stat);
            return bit_equal(b.get_all(), ref::replicates(kData10, 500, kSeed, 100)) && b.size() == 100; }());
        CHECK("second incoming() with full storage is a no-op", [&] {
            BS b(100, kSeed);
            b.incoming(kData10, 500, mean_stat);
            const auto before = b.get_all();
            b.incoming(kData10, 500, mean_stat);
            return bit_equal(b.get_all(), before) && b.size() == 100; }());
        CHECK("two incoming() calls continue the same RNG stream", [&] {
            BS b(4000, kSeed);
            b.incoming(kData10, 300, mean_stat);
            b.incoming(kData10, 700, mean_stat);
            ref::rng r(kSeed);
            std::vector<D> want;
            ref::append_replicates(r, want, kData10, 300);
            ref::append_replicates(r, want, kData10, 700);
            return bit_equal(b.get_all(), want) && b.size() == 1000; }());
        CHECK("partial capacity on the second call respects remaining room", [&] {
            BS b(500, kSeed);
            b.incoming(kData10, 300, mean_stat);
            b.incoming(kData10, 700, mean_stat);
            ref::rng r(kSeed);
            std::vector<D> want;
            ref::append_replicates(r, want, kData10, 300);
            ref::append_replicates(r, want, kData10, 200);
            return bit_equal(b.get_all(), want) && b.size() == 500; }());
        CHECK("empty data is a no-op", [&] {
            BS b(100, kSeed); std::vector<D> z;
            b.incoming(z, 100, mean_stat);
            return b.empty(); }());
        CHECK("range = 0 is a no-op", [&] {
            BS b(100, kSeed);
            b.incoming(kData10, 0, mean_stat);
            return b.empty(); }());
        CHECK("vector / array / span inputs agree bit-for-bit", [&] {
            std::array<D, 10> a{}; for (int i = 0; i < 10; ++i) a[i] = D(i + 1);
            std::span<const D> sp(kData10);
            BS v(100, kSeed), x(100, kSeed), y(100, kSeed);
            v.incoming(kData10, 50, mean_stat);
            x.incoming(a, 50, mean_stat);
            y.incoming(sp, 50, mean_stat);
            return bit_equal(v.get_all(), x.get_all()) && bit_equal(v.get_all(), y.get_all()); }());
        CHECK("is_resampleable accepts vector / array / span",
            lib::is_resampleable<std::vector<D>> && lib::is_resampleable<std::array<D, 10>> &&
            lib::is_resampleable<std::span<const D>>);
        // Known compile-time boundary: deque satisfies is_resampleable but
        // require_contiguous() static_asserts. Cannot be probed at runtime.
        CHECK("deque passes the concept but is not contiguous (compile-time boundary)",
            lib::is_resampleable<std::deque<D>> && !std::contiguous_iterator<lib::iterator_t<std::deque<D>>>);

        CHECK("invoke_stat: span / (const T*, size_t) / vector forms all work", [&] {
            auto f2 = [](const D* p, size_t n) { D s = 0; for (size_t i = 0; i < n; ++i) s += p[i]; return s / D(n); };
            auto f3 = [](const std::vector<D>& v) { D s = 0; for (D x : v) s += x; return s / D(v.size()); };
            BS a(100, kSeed), b(100, kSeed), c(100, kSeed);
            a.incoming(kData10, 50, mean_stat);
            b.incoming(kData10, 50, f2);
            c.incoming(kData10, 50, f3);
            return bit_equal(a.get_all(), b.get_all()) && bit_equal(a.get_all(), c.get_all()); }());
        CHECK("stat returning NaN throws before any emplace_back", [&] {
            BS b(100, kSeed);
            const bool ok = throws_with([&] { b.incoming(kData10, 5, [](std::span<const D>) {
                return std::numeric_limits<D>::quiet_NaN(); }); }, "Abnormal result (NaN)");
            return ok && b.size() == 0; }());
        CHECK("stat returning Inf throws before any emplace_back", [&] {
            BS b(100, kSeed);
            const bool ok = throws_with([&] { b.incoming(kData10, 5, [](std::span<const D>) {
                return std::numeric_limits<D>::infinity(); }); }, "Abnormal result (INF)");
            return ok && b.size() == 0; }());
        CHECK("same seed yields bit-identical replicates across two objects", [&] {
            BS a(4000, kSeed), b(4000, kSeed);
            a.incoming(kData10, 2000, mean_stat);
            b.incoming(kData10, 2000, mean_stat);
            return bit_equal(a.get_all(), b.get_all()); }());
    }

    // ------------------------------------------------------------- 4 parametric incoming
    section("4. parametric incoming (distribution path) / empirical equivalence");
    {
        CHECK("empirical path bit-identical to independent reference", [&] {
            BS b(4000, kSeed);
            lib::math::empirical<D> e(kData10);
            b.incoming(e, 2000, mean_stat, 10);
            return bit_equal(b.get_all(), ref::empirical_replicates(kData10, 2000, kSeed, 10)); }());
        CHECK("n = 0 means k = m (empirical sample length defaults to data size)", [&] {
            BS b(4000, 808ULL);
            lib::math::empirical<D> e(kData10);
            b.incoming(e, 500, mean_stat, 0);
            return bit_equal(b.get_all(), ref::empirical_replicates(kData10, 500, 808ULL, 0)) &&
                b.size() == 500; }());
        CHECK("nonparametric and parametric empirical coincide bit-for-bit", [&] {
            BS a(4000, kSeed), b(4000, kSeed);
            lib::math::empirical<D> e(kData10);
            a.incoming(kData10, 2000, mean_stat);
            b.incoming(e, 2000, mean_stat, 10);
            // Both reduce to mulhi64(next(), m); the rejection probability
            // (2^64 mod m)/2^64 = 6/2^64 is negligible.
            return bit_equal(a.get_all(), b.get_all()); }());
        CHECK("parametric path respects max_storage", [&] {
            BS b(100, kSeed);
            lib::math::empirical<D> e(kData10);
            b.incoming(e, 500, mean_stat, 10);
            return bit_equal(b.get_all(), ref::empirical_replicates(kData10, 500, kSeed, 10, 100)) &&
                b.size() == 100; }());
        CHECK("B = 0 is a no-op", [&] {
            BS b(100, kSeed);
            lib::math::empirical<D> e(kData10);
            b.incoming(e, 0, mean_stat, 10);
            return b.empty(); }());
        CHECK("empty sample throws 'bootstrap: distribution produced an empty sample'", [&] {
            BS b(100, kSeed);
            return throws_with([&] { b.incoming(EmptyDist{}, 5, mean_stat, 10); },
                "bootstrap: distribution produced an empty sample"); }());
        CHECK("empty-sample exception leaves storage empty", [&] {
            BS b(100, kSeed);
            try { b.incoming(EmptyDist{}, 5, mean_stat, 10); }
            catch (...) {}
            return b.size() == 0; }());
        CHECK("parametric second call continues the same RNG engine", [&] {
            BS a(4000, kSeed), b(4000, kSeed);
            lib::math::empirical<D> e(kData10);
            a.incoming(e, 1000, mean_stat, 10);
            b.incoming(e, 300, mean_stat, 10);
            b.incoming(e, 700, mean_stat, 10);
            return bit_equal(a.get_all(), b.get_all()); }());
        CHECK("different n changes the statistic stream", [&] {
            BS a(4000, kSeed), b(4000, kSeed);
            lib::math::empirical<D> e(kData10);
            a.incoming(e, 500, mean_stat, 10);
            b.incoming(e, 500, mean_stat, 3);
            return !bit_equal(a.get_all(), b.get_all()); }());
    }

    // ------------------------------------------------------------- 5 raw / reset / views
    section("5. incoming_raw / reset / release / views");
    {
        CHECK("incoming_raw replaces storage verbatim", [&] {
            BS b(100, kSeed);
            b.incoming_raw(std::vector<D>{ 5, 3, 9, 1 });
            return bit_equal(b.get_all(), std::vector<D>{ 5, 3, 9, 1 }); }());
        CHECK("incoming_raw truncates to max_storage", [&] {
            BS b(3, kSeed);
            b.incoming_raw(kData10);
            return bit_equal(b.get_all(), std::vector<D>{ 1, 2, 3 }) && b.size() == 3; }());
        CHECK("reset() clears but keeps capacity (reuse)", [&] {
            BS b(100, kSeed);
            b.incoming(kData10, 100, mean_stat);
            const auto cap = b.get_all().capacity();
            b.reset();
            return b.empty() && b.get_all().capacity() == cap && cap >= 100; }());
        CHECK("after reset, the RNG continues from where it left off", [&] {
            BS b(1000, kSeed);
            b.incoming(kData10, 100, mean_stat);
            b.reset();
            b.incoming(kData10, 100, mean_stat);
            ref::rng r(kSeed);
            std::vector<D> consumed;                 // first 100 rounds before reset
            ref::append_replicates(r, consumed, kData10, 100);
            std::vector<D> want;                     // 100 rounds after reset
            ref::append_replicates(r, want, kData10, 100);
            return bit_equal(b.get_all(), want); }());
        CHECK("release() truly frees memory", [&] {
            BS b(100, kSeed);
            b.incoming(kData10, 100, mean_stat);
            b.release();
            return b.empty() && b.get_all().capacity() == 0 && b.max_size() == 100; }());
        CHECK("shrink_to_fit() does not drop elements", [&] {
            BS b(100, kSeed);
            b.incoming(kData10, 100, mean_stat);
            const auto before = b.get_all();
            b.shrink_to_fit();
            return bit_equal(b.get_all(), before); }());
        CHECK("get_all() is a const reference to storage", [&] {
            BS b(100, kSeed);
            b.incoming_raw(std::vector<D>{ 1, 2, 3 });
            return &b.get_all() == &b.get_all() && b.get_all().size() == 3; }());
        CHECK("get_all_as<Out>() copies the same values", [&] {
            BS b(100, kSeed);
            b.incoming_raw(std::vector<D>{ 4, 1, 7 });
            auto v = b.get_all_as<std::vector<D>>();
            return bit_equal(v, std::vector<D>{ 4, 1, 7 }); }());
        CHECK("sorted() is an ascending snapshot and does not reorder storage", [&] {
            BS b(100, kSeed);
            b.incoming_raw(std::vector<D>{ 4, 1, 7 });
            auto s = b.sorted();
            return std::is_sorted(s.begin(), s.end()) &&
                bit_equal(b.get_all(), std::vector<D>{ 4, 1, 7 }); }());
        CHECK("sorted_as<Out>() is ascending", [&] {
            BS b(100, kSeed);
            b.incoming_raw(std::vector<D>{ 4, 1, 7 });
            auto s = b.sorted_as<std::vector<D>>();
            return std::is_sorted(s.begin(), s.end()) && s.size() == 3; }());
        CHECK("sorted() on empty storage returns {}", [&] {
            BS b(10, kSeed); return b.sorted().empty() && b.sorted_as<std::vector<D>>().empty(); }());
    }

    // ------------------------------------------------------------- 6 moments / guards
    section("6. sum / average / variance / abnormal-result guards");
    {
        CHECK("empty: sum / average / variance are NaN", [&] {
            BS b(10, kSeed);
            return std::isnan(b.sum()) && std::isnan(b.average()) && std::isnan(b.variance()); }());
        CHECK("size 1: variance is NaN", [&] {
            BS b(10, kSeed); b.incoming_raw(std::vector<D>{ 3 });
            return std::isnan(b.variance()) && b.average() == D(3); }());
        CHECK("sum / average / variance on a known sample", [&] {
            BS b(10, kSeed);
            b.incoming_raw(std::vector<D>{ 1, 2, 3, 4, 5 });
            return b.sum() == D(15) && b.average() == D(3) && b.variance() == D(2.5); }());
        CHECK("variance uses Welford (unbiased, n-1)", [&] {
            BS b(4000, kSeed); b.incoming(kData10, 2000, mean_stat);
            return near(b.variance(), var_of(b.get_all()), 1e-12); }());
        CHECK("NaN injected via incoming_raw makes sum() throw", [&] {
            BS b(10, kSeed);
            b.incoming_raw(std::vector<D>{ 1, 2, std::numeric_limits<D>::quiet_NaN() });
            return throws_with([&] { (void)b.sum(); }, "Abnormal result (NaN)"); }());
        CHECK("NaN injected via incoming_raw makes average() throw", [&] {
            BS b(10, kSeed);
            b.incoming_raw(std::vector<D>{ 1, 2, std::numeric_limits<D>::quiet_NaN() });
            return throws_with([&] { (void)b.average(); }, "Abnormal result (NaN)"); }());
        CHECK("Inf injected via incoming_raw makes sum() throw", [&] {
            BS b(10, kSeed);
            b.incoming_raw(std::vector<D>{ 1, 2, std::numeric_limits<D>::infinity() });
            return throws_with([&] { (void)b.sum(); }, "Abnormal result (INF)"); }());
        CHECK("incoming_raw does NOT validate its input (guard is deferred)", [&] {
            BS b(10, kSeed);
            b.incoming_raw(std::vector<D>{ 1, 2, std::numeric_limits<D>::quiet_NaN() });
            return b.size() == 3 && !b.empty(); }());
        CHECK("process() on NaN-bearing storage throws from the constructor's guards", [&] {
            BS b(10, kSeed);
            b.incoming_raw(std::vector<D>{ 1, 2, std::numeric_limits<D>::quiet_NaN() });
            // get_all_process_impl(bootstrap&) initialises sum/average/variance
            // from t.sum()/t.average()/t.variance(), so the deferred guard fires
            // during process(), before any snapshot is built.
            return throws_with([&] { (void)b.process(); }, "Abnormal result (NaN)"); }());
    }

    // ------------------------------------------------------------- 7 R-7 quantile
    section("7. R-7 quantile / confidence_interval (bootstrap and process)");
    {
        const std::vector<D> s4{ 1, 2, 3, 4 };
        CHECK("R-7 p=0 -> 1", near(BS::quantile_sorted(s4, D(0)), D(1), 1e-14));
        CHECK("R-7 p=0.25 -> 1.75", near(BS::quantile_sorted(s4, D(0.25)), D(1.75), 1e-14));
        CHECK("R-7 p=0.5 -> 2.5 (linear interpolation)", near(BS::quantile_sorted(s4, D(0.5)), D(2.5), 1e-14));
        CHECK("R-7 p=0.75 -> 3.25", near(BS::quantile_sorted(s4, D(0.75)), D(3.25), 1e-14));
        CHECK("R-7 p=1 -> 4 (back())", near(BS::quantile_sorted(s4, D(1)), D(4), 1e-14));
        CHECK("location is clamped to [0,1]", near(BS::quantile_sorted(s4, D(-1)), D(1), 1e-14) &&
            near(BS::quantile_sorted(s4, D(2)), D(4), 1e-14));
        CHECK("NaN location -> NaN", std::isnan(BS::quantile_sorted(s4, std::numeric_limits<D>::quiet_NaN())));
        CHECK("empty sorted -> NaN", std::isnan(BS::quantile_sorted({}, D(0.5))));
        CHECK("quantile_sorted matches independent ref::q7 on 101 locations", [&] {
            for (int i = 0; i <= 100; ++i)
            {
                const D p = D(i) / D(100);
                if (!near(BS::quantile_sorted(s4, p), ref::q7(s4, p), 1e-14)) return false;
            }
            return true; }());
        CHECK("bootstrap::quantile uses sorted()", [&] {
            BS b(10, kSeed); b.incoming_raw(std::vector<D>{ 4, 1, 3, 2 });
            return near(b.quantile(D(0.5)), D(2.5), 1e-14); }());
        CHECK("empty bootstrap: quantile NaN / CI = (NaN, NaN)", [&] {
            BS b(10, kSeed);
            const auto ci = b.confidence_interval();
            return std::isnan(b.quantile(D(0.5))) && std::isnan(ci.first) && std::isnan(ci.second); }());
        CHECK("alpha = 0.05 CI hardcoded [3.7999999999999998, 7.2999999999999998]", [&] {
            BS b(4000, kSeed); b.incoming(kData10, 2000, mean_stat);
            const auto ci = b.confidence_interval();
            return near(ci.first, 3.7999999999999998, 1e-12) && near(ci.second, 7.2999999999999998, 1e-12); }());
        CHECK("alpha = 0.10 CI hardcoded [4, 7]", [&] {
            BS b(4000, kSeed); b.incoming(kData10, 2000, mean_stat);
            const auto ci = b.confidence_interval(D(0.10));
            return near(ci.first, D(4), 1e-12) && near(ci.second, D(7), 1e-12); }());
        CHECK("alpha = 0.01 CI hardcoded [3.2000000000000002, 7.7000000000000002]", [&] {
            BS b(4000, kSeed); b.incoming(kData10, 2000, mean_stat);
            const auto ci = b.confidence_interval(D(0.01));
            return near(ci.first, 3.2000000000000002, 1e-12) && near(ci.second, 7.7000000000000002, 1e-12); }());
        CHECK("bootstrap and process confidence_interval agree for 3 alphas", [&] {
            BS b(4000, kSeed); b.incoming(kData10, 2000, mean_stat);
            auto p = b.process();
            for (D al : { D(0.05), D(0.10), D(0.01) })
            {
                auto x = b.confidence_interval(al), y = p.confidence_interval(al);
                if (!near(x.first, y.first, 1e-12) || !near(x.second, y.second, 1e-12)) return false;
            }
            return true; }());
    }

    // ------------------------------------------------------------- 8 process interface
    section("8. get_all_process: full interface vs independent anchors");
    {
        BS b(4000, kSeed);
        b.incoming(kData10, 2000, mean_stat);
        auto p = b.process();
        const auto want = ref::replicates(kData10, 2000, kSeed);
        const auto st = ref::summarise(want);

        CHECK("size / empty / sorted / get_all sizes", p.size() == 2000 && !p.empty() &&
            p.sorted.size() == 2000 && p.get_all.size() == 2000);
        CHECK("sorted is ascending, get_all is the insertion-order snapshot",
            std::is_sorted(p.sorted.begin(), p.sorted.end()) &&
            bit_equal(std::vector<D>(p.sorted.begin(), p.sorted.end()), b.sorted()) &&
            bit_equal(std::vector<D>(p.get_all.begin(), p.get_all.end()), b.get_all()));
        CHECK("average / sum / min / max hardcoded", near(p.average, st.mean, 1e-9) &&
            near(p.sum, st.sum, 1e-9) && p.min == st.min && p.max == st.max);
        CHECK("variance / standard_deviation / standard_error hardcoded",
            near(p.variance, st.var, 1e-9) && near(p.standard_deviation, st.sd, 1e-9) &&
            near(p.standard_error, st.se, 1e-9));
        CHECK("standard_error = s / sqrt(B)", near(p.standard_error,
            p.standard_deviation / std::sqrt(D(p.size())), 1e-14));
        CHECK("median / iqr hardcoded", near(p.median, st.median, 1e-9) && near(p.iqr, st.iqr, 1e-9));
        CHECK("mean()/stddev()/se() aliases", near(p.mean(), p.average, 1e-14) &&
            near(p.stddev(), p.standard_deviation, 1e-14) && near(p.se(), p.standard_error, 1e-14));
        CHECK("percentile() == quantile()", [&] {
            for (D q : { D(0.025), D(0.25), D(0.5), D(0.75), D(0.975) })
                if (!near(p.percentile(q), p.quantile(q), 1e-14)) return false;
            return true; }());
        CHECK("quantile() matches independent ref::q7 over 101 locations", [&] {
            for (int i = 0; i <= 100; ++i)
            {
                const D q = D(i) / D(100);
                if (!near(p.quantile(q), ref::q7(want, q), 1e-12)) return false;
            }
            return true; }());
        // Known boundary: R-7 interpolation s[i]*(1-frac)+s[i+1]*frac on
        // duplicated values can jitter by ~1 ULP, so monotonicity is only
        // contractual up to a tolerance (measured worst case ~8.88e-16).
        CHECK("quantile() monotone up to 1-ULP interpolation jitter", [&] {
            D prev = -std::numeric_limits<D>::infinity();
            for (int i = 0; i <= 1000; ++i)
            {
                const D q = p.quantile(D(i) / D(1000));
                if (q < prev - D(1e-12)) return false;
                prev = q;
            }
            return true; }());
        CHECK("bias(theta_hat) = average - theta_hat", near(p.bias(D(5.5)), p.average - D(5.5), 1e-14));
        CHECK("basic_interval hardcoded [3.7000000000000002, 7.2000000000000002]", [&] {
            auto bi = p.basic_interval(D(5.5));
            return near(bi.first, 3.7000000000000002, 1e-12) && near(bi.second, 7.2000000000000002, 1e-12); }());
        CHECK("basic_interval = (2*theta - qhi, 2*theta - qlo)", [&] {
            auto bi = p.basic_interval(D(5.5));
            return near(bi.first, D(2) * D(5.5) - p.quantile(D(0.975)), 1e-14) &&
                near(bi.second, D(2) * D(5.5) - p.quantile(D(0.025)), 1e-14); }());
        CHECK("bias_corrected_interval shifts the percentile CI by -bias", [&] {
            auto bc = p.bias_corrected_interval(D(5.5)), ci = p.confidence_interval();
            const D bias = p.bias(D(5.5));
            return near(bc.first, ci.first - bias, 1e-14) && near(bc.second, ci.second - bias, 1e-14); }());
        CHECK("bca_interval == bias_corrected_interval (shift approximation, NOT Efron BCa)", [&] {
            auto a = p.bca_interval(D(5.5)), c = p.bias_corrected_interval(D(5.5));
            return near(a.first, c.first, 1e-14) && near(a.second, c.second, 1e-14); }());
        CHECK("empty process: all statistical fields are NaN", [&] {
            BS e(10, kSeed); auto q = e.process();
            return q.empty() && q.size() == 0 && std::isnan(q.average) && std::isnan(q.sum) &&
                std::isnan(q.variance) && std::isnan(q.standard_deviation) &&
                std::isnan(q.standard_error) && std::isnan(q.median) && std::isnan(q.quantile(D(0.5))); }());
    }

    // ------------------------------------------------------------- 9 merge / boundaries
    section("9. merge / sort_sorted / known boundaries / template instantiation");
    {
        BS a(4000, kSeed), c(4000, 808ULL);
        a.incoming(kData10, 500, mean_stat);
        c.incoming(kData10, 500, mean_stat);
        auto p = a.process(), q = c.process();

        CHECK("merge(process) concatenates sorted and clears get_all", [&] {
            p.merge(q);
            return p.size() == 1000 && p.get_all.empty() && p.sorted.size() == 1000 &&
                std::is_sorted(p.sorted.begin(), p.sorted.end()); }());
        CHECK("merge(process) recomputes moments from the sorted snapshot", [&] {
            auto all = ref::replicates(kData10, 500, kSeed);
            auto other = ref::replicates(kData10, 500, 808ULL);
            all.insert(all.end(), other.begin(), other.end());
            const auto st = ref::summarise(all);
            return near(p.average, st.mean, 1e-9) && near(p.sum, st.sum, 1e-9) &&
                near(p.variance, st.var, 1e-9) && near(p.standard_error, st.se, 1e-9) &&
                near(p.min, st.min, 1e-9) && near(p.max, st.max, 1e-9); }());
        CHECK("merge(bootstrap) also reorders and clears get_all", [&] {
            BS d(4000, 7ULL); d.incoming(kData10, 500, mean_stat);
            p.merge(d);
            return p.size() == 1500 && p.get_all.empty() &&
                std::is_sorted(p.sorted.begin(), p.sorted.end()); }());
        CHECK("merge(empty) is a no-op", [&] {
            BS e(10, kSeed);
            const auto before = p.sorted;
            p.merge(e); p.merge(e.process());
            return p.size() == before.size() && bit_equal(std::vector<D>(p.sorted.begin(), p.sorted.end()),
                std::vector<D>(before.begin(), before.end())); }());
        CHECK("sort_sorted() keeps get_all cleared and preserves size", [&] {
            p.sort_sorted();
            return p.size() == 1500 && p.get_all.empty() &&
                std::is_sorted(p.sorted.begin(), p.sorted.end()); }());
        CHECK("process() recomputes from sorted, so average differs in last digits from bootstrap::average()", [&] {
            BS b(4000, kSeed); b.incoming(kData10, 2000, mean_stat);
            auto s = b.process();
            // Accumulation order (sorted vs insertion) is the only difference.
            return std::bit_cast<uint64_t>(s.average) != std::bit_cast<uint64_t>(b.average()) &&
                near(s.average, b.average(), 1e-12); }());
        CHECK("process() and bootstrap::variance agree within accumulation-order tolerance", [&] {
            BS b(4000, kSeed); b.incoming(kData10, 2000, mean_stat);
            return near(b.process().variance, b.variance(), 1e-10); }());
        CHECK("get_all_process has value_type = T",
            std::is_same_v<BS::get_all_process::value_type, D>);
        CHECK("get_all_process_impl<Out> is constructible with a vector Out",
            std::is_same_v<BS::get_all_process_impl<std::vector<D>>::value_type, D>);

        lib::math::bootstrap<float> f(100, kSeed);
        lib::math::bootstrap<double> d(100, kSeed);
        lib::math::bootstrap<long double> l(100, kSeed);
        CHECK("float / double / long double: incoming and size", [&] {
            std::vector<float> x{ 1, 2, 3, 4, 5 };
            std::vector<double> y{ 1, 2, 3, 4, 5 };
            std::vector<long double> z{ 1, 2, 3, 4, 5 };
            auto sf = [](std::span<const float> s) { float m = 0; for (float v : s) m += v; return m / float(s.size()); };
            auto sd = [](std::span<const double> s) { double m = 0; for (double v : s) m += v; return m / double(s.size()); };
            auto sl = [](std::span<const long double> s) { long double m = 0; for (long double v : s) m += v; return m / static_cast<long double>(s.size()); };
            f.incoming(x, 100, sf); d.incoming(y, 100, sd); l.incoming(z, 100, sl);
            return f.size() == 100 && d.size() == 100 && l.size() == 100; }());
        CHECK("all three: process fields finite and CI ordered", [&] {
            auto a1 = f.process();
            auto a2 = d.process();
            auto a3 = l.process();
            return std::isfinite(a1.average) && std::isfinite(a2.average) && std::isfinite(a3.average) &&
                a1.confidence_interval().first <= a1.confidence_interval().second &&
                a2.confidence_interval().first <= a2.confidence_interval().second &&
                a3.confidence_interval().first <= a3.confidence_interval().second; }());
        CHECK("default template argument is long double",
            std::is_same_v<lib::math::bootstrap<>::get_all_process::value_type, long double>);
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
-- - 0. configuration-- -
independent serial reference(no bootstrap<T> in ref::) | R - 7 quantile | 5 anchors

-- - 1. construction / RNG control-- -
[PASS] explicit seed: rng_state hardcoded SplitMix64 value 14436730839898477291
[PASS] rng_state equals independently rewritten ref::rng(seed).state()
[PASS] rng_state equals gen_xoshiro256pp(seed).state()
[PASS] seed = 0 means 'do not reseed' : two default objects differ, both nonzero
[PASS] fresh object : empty, size 0, max_size preserved
[PASS] rng_reseed makes two objects agree
[PASS] rng_discard(3) hardcoded state 18000210623578332077
[PASS] rng_discard(3) equals three next() on an independent ref::rng
[PASS] rng_engine() exposes the same underlying state
[PASS] ran_xoshiro256pp(0, 9) first 12 draws hardcoded(rejection sampling)
[PASS] rejection threshold for m = 10 equals 2 ^ 64 mod 10 = 6
[PASS] ref::mulhi64 == lib::mulhi64 on 4096 adversarial pairs
[PASS] ref::bounded == lib::ran_xoshiro256pp over 10000 draws

-- - 2. nonparametric incoming vs independent serial reference + hardcoded anchors-- -
(info)A d10 B2000 seed424242 xor_fp = 0x1899999999999a
[PASS] reference self - check: A d10 B2000 seed424242 literal values
[PASS] reference self - check : A d10 B2000 seed424242 moments
[PASS] A d10 B2000 seed424242 : bit - identical to independent reference
[PASS] A d10 B2000 seed424242 : size / max_size
[PASS] A d10 B2000 seed424242 : insertion - order mean / variance vs anchors
[PASS] A d10 B2000 seed424242 : sorted - order process moments vs anchors
[PASS] A d10 B2000 seed424242 : R - 7 CI endpoints vs anchors
(info) B d10 B500 seed808 xor_fp = 0x36555555555555
[PASS] reference self - check : B d10 B500 seed808 literal values
[PASS] reference self - check : B d10 B500 seed808 moments
[PASS] B d10 B500 seed808 : bit - identical to independent reference
[PASS] B d10 B500 seed808 : size / max_size
[PASS] B d10 B500 seed808 : insertion - order mean / variance vs anchors
[PASS] B d10 B500 seed808 : sorted - order process moments vs anchors
[PASS] B d10 B500 seed808 : R - 7 CI endpoints vs anchors
(info) C d10 B1000 seed7 xor_fp = 0x2e99999999999a
[PASS] reference self - check : C d10 B1000 seed7 literal values
[PASS] reference self - check : C d10 B1000 seed7 moments
[PASS] C d10 B1000 seed7 : bit - identical to independent reference
[PASS] C d10 B1000 seed7 : size / max_size
[PASS] C d10 B1000 seed7 : insertion - order mean / variance vs anchors
[PASS] C d10 B1000 seed7 : sorted - order process moments vs anchors
[PASS] C d10 B1000 seed7 : R - 7 CI endpoints vs anchors
(info) D d5 B3000 seed999 xor_fp = 0xff9faaaaaaaaaaa9
[PASS] reference self - check : D d5 B3000 seed999 literal values
[PASS] reference self - check : D d5 B3000 seed999 moments
[PASS] D d5 B3000 seed999 : bit - identical to independent reference
[PASS] D d5 B3000 seed999 : size / max_size
[PASS] D d5 B3000 seed999 : insertion - order mean / variance vs anchors
[PASS] D d5 B3000 seed999 : sorted - order process moments vs anchors
[PASS] D d5 B3000 seed999 : R - 7 CI endpoints vs anchors
[PASS] independent reference is deterministic(same args, same bits)
[PASS] different seed, different replicates

-- - 3. nonparametric incoming : capacity / accumulation / containers / stat forms-- -
[PASS] capacity truncation : rounds = min(range, max_storage)
[PASS] second incoming() with full storage is a no - op
[PASS] two incoming() calls continue the same RNG stream
[PASS] partial capacity on the second call respects remaining room
[PASS] empty data is a no - op
[PASS] range = 0 is a no - op
[PASS] vector / array / span inputs agree bit - for - bit
[PASS] is_resampleable accepts vector / array / span
[PASS] deque passes the concept but is not contiguous(compile - time boundary)
[PASS] invoke_stat: span / (const T*, size_t) / vector forms all work
[PASS] stat returning NaN throws before any emplace_back
[PASS] stat returning Inf throws before any emplace_back
[PASS] same seed yields bit - identical replicates across two objects

-- - 4. parametric incoming(distribution path) / empirical equivalence-- -
[PASS] empirical path bit - identical to independent reference
[PASS] n = 0 means k = m(empirical sample length defaults to data size)
[PASS] nonparametric and parametric empirical coincide bit - for - bit
[PASS] parametric path respects max_storage
[PASS] B = 0 is a no - op
[PASS] empty sample throws 'bootstrap: distribution produced an empty sample'
[PASS] empty - sample exception leaves storage empty
[PASS] parametric second call continues the same RNG engine
[PASS] different n changes the statistic stream

-- - 5. incoming_raw / reset / release / views-- -
[PASS] incoming_raw replaces storage verbatim
[PASS] incoming_raw truncates to max_storage
[PASS] reset() clears but keeps capacity(reuse)
[PASS] after reset, the RNG continues from where it left off
[PASS] release() truly frees memory
[PASS] shrink_to_fit() does not drop elements
[PASS] get_all() is a const reference to storage
[PASS] get_all_as<Out>() copies the same values
[PASS] sorted() is an ascending snapshot and does not reorder storage
[PASS] sorted_as<Out>() is ascending
[PASS] sorted() on empty storage returns {}

-- - 6. sum / average / variance / abnormal - result guards-- -
[PASS] empty: sum / average / variance are NaN
[PASS] size 1 : variance is NaN
[PASS] sum / average / variance on a known sample
[PASS] variance uses Welford(unbiased, n - 1)
[PASS] NaN injected via incoming_raw makes sum() throw
[PASS] NaN injected via incoming_raw makes average() throw
[PASS] Inf injected via incoming_raw makes sum() throw
[PASS] incoming_raw does NOT validate its input(guard is deferred)
[PASS] process() on NaN - bearing storage throws from the constructor's guards

-- - 7. R - 7 quantile / confidence_interval(bootstrap and process) -- -
[PASS] R - 7 p = 0 -> 1
[PASS] R - 7 p = 0.25 -> 1.75
[PASS] R - 7 p = 0.5 -> 2.5 (linear interpolation)
[PASS] R - 7 p = 0.75 -> 3.25
[PASS] R - 7 p = 1 -> 4 (back())
[PASS] location is clamped to[0, 1]
[PASS] NaN location->NaN
[PASS] empty sorted->NaN
[PASS] quantile_sorted matches independent ref::q7 on 101 locations
[PASS] bootstrap::quantile uses sorted()
[PASS] empty bootstrap : quantile NaN / CI = (NaN, NaN)
[PASS] alpha = 0.05 CI hardcoded[3.7999999999999998, 7.2999999999999998]
[PASS] alpha = 0.10 CI hardcoded[4, 7]
[PASS] alpha = 0.01 CI hardcoded[3.2000000000000002, 7.7000000000000002]
[PASS] bootstrap and process confidence_interval agree for 3 alphas

-- - 8. get_all_process: full interface vs independent anchors-- -
[PASS] size / empty / sorted / get_all sizes
[PASS] sorted is ascending, get_all is the insertion - order snapshot
[PASS] average / sum / min / max hardcoded
[PASS] variance / standard_deviation / standard_error hardcoded
[PASS] standard_error = s / sqrt(B)
[PASS] median / iqr hardcoded
[PASS] mean() / stddev() / se() aliases
[PASS] percentile() == quantile()
[PASS] quantile() matches independent ref::q7 over 101 locations
[PASS] quantile() monotone up to 1 - ULP interpolation jitter
[PASS] bias(theta_hat) = average - theta_hat
[PASS] basic_interval hardcoded[3.7000000000000002, 7.2000000000000002]
[PASS] basic_interval = (2 * theta - qhi, 2 * theta - qlo)
[PASS] bias_corrected_interval shifts the percentile CI by - bias
[PASS] bca_interval == bias_corrected_interval(shift approximation, NOT Efron BCa)
[PASS] empty process : all statistical fields are NaN

-- - 9. merge / sort_sorted / known boundaries / template instantiation-- -
[PASS] merge(process) concatenates sorted and clears get_all
[PASS] merge(process) recomputes moments from the sorted snapshot
[PASS] merge(bootstrap) also reorders and clears get_all
[PASS] merge(empty) is a no - op
[PASS] sort_sorted() keeps get_all cleared and preserves size
[PASS] process() recomputes from sorted, so average differs in last digits from bootstrap::average()
[PASS] process() and bootstrap::variance agree within accumulation - order tolerance
[PASS] get_all_process has value_type = T
[PASS] get_all_process_impl<Out> is constructible with a vector Out
[PASS] float / double / long double: incoming and size
[PASS] all three : process fields finite and CI ordered
[PASS] default template argument is long double

==========================================================
Summary : 128 / 128 passed  ALL GREEN
==========================================================
*/
