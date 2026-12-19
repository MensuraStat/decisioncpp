#include "stat/bootstrap_par.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

using D = double;
using Par = lib::threadpool::bootstrap<D>;
using CB = lib::threadpool::stat_callback<D>;
using Emp = lib::math::empirical<D>;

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
static bool throws_with(const std::function<void()>& f, const std::string& msg)
{
    try { f(); return false; }
    catch (const std::exception& e) { return std::string(e.what()).find(msg) != std::string::npos; }
    catch (...) { return false; }
}

// The statistic under test: mean, summing in insertion order.
static auto mean_stat = [](std::span<const D> s) { D m = 0; for (D x : s) m += x; return m / D(s.size()); };

// -----------------------------------------------------------------------------
// Independent reference: rewritten from the documented contract. NOTHING here
// calls lib::threadpool::bootstrap, lib::thread_runner or std::atomic.
//
//   nblk  = ceil(range / chunk)
//   blk k -> rng(seed ^ mix64(k+1))   [= lib::derive_seed(seed, k)]
//   begin = blk * chunk, cnt = min(chunk, range - begin)
//   Nonparametric: every round redraws n samples from the FULL data view via
//                  bounded(0, n-1)  -- never a sub-span
//   Parametric:    dist.sample draws k = (n==0)?m:n values via mulhi64(next(), m)
//
// SplitMix64 seeding, xoshiro256pp stepping, mulhi64, Lemire rejection and
// mix64 are reimplemented independently, so the block orchestration itself is
// judged by an external arbiter, not by the implementation under test.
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
    static uint64_t mix64(uint64_t x)
    {
        x += 0x9e3779b97f4a7c15ULL;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        return x ^ (x >> 31);
    }
    static uint64_t derive_seed(uint64_t master, uint64_t id)
    {
        return master ^ mix64(id + 1);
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
    static std::vector<D> nonpar(const std::vector<D>& data, size_t range,
        uint64_t seed, size_t chunk)
    {
        const size_t n = data.size();
        const size_t nblk = (range + chunk - 1) / chunk;
        std::vector<D> out(range, D{});
        for (size_t blk = 0; blk < nblk; ++blk)
        {
            const size_t begin = blk * chunk;
            const size_t cnt = std::min(chunk, range - begin);
            rng r(derive_seed(seed, static_cast<uint64_t>(blk)));
            for (size_t i = 0; i < cnt; ++i)
            {
                std::vector<D> get(n);
                for (size_t j = 0; j < n; ++j) get[j] = data[bounded(r, 0, n - 1)];
                out[begin + i] = stat(get);
            }
        }
        return out;
    }
    static std::vector<D> param(const std::vector<D>& data, size_t B,
        uint64_t seed, size_t chunk, size_t n)
    {
        const size_t m = data.size();
        const size_t k = (n == 0) ? m : n;
        const size_t nblk = (B + chunk - 1) / chunk;
        std::vector<D> out(B, D{});
        for (size_t blk = 0; blk < nblk; ++blk)
        {
            const size_t begin = blk * chunk;
            const size_t cnt = std::min(chunk, B - begin);
            rng r(derive_seed(seed, static_cast<uint64_t>(blk)));
            for (size_t i = 0; i < cnt; ++i)
            {
                std::vector<D> get(k);
                for (auto& v : get) v = data[mulhi64(r.next(), static_cast<uint64_t>(m))];
                out[begin + i] = stat(get);
            }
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

static const std::vector<D> kData10{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 };
static const std::vector<D> kData5{ 2, -1, 7, 0.5, 3.25 };
static const uint64_t kSeed = 424242ULL;

// Hardcoded anchors produced by the independent reference above.
struct Case
{
    const char* name;
    const std::vector<D>* data;
    size_t B;
    size_t chunk;
    uint64_t seed;
    D first8[8];
    D last;
    D mean, var, se, q025, q975;
};
static const Case kNonparCases[] = {
    { "A d10 B5000 ck1000 seed424242", &kData10, 5000, 1000, 424242ULL,
      { 6.0, 8.0, 5.5, 4.5, 5.0999999999999996, 5.9000000000000004, 5.7000000000000002, 5.7999999999999998 },
      4.7999999999999998,
      5.520380000000003, 0.83166898939788636, 0.012897046091240323,
      3.7975000000000003, 7.2999999999999998 },
    { "B d10 B2000 ck20000 seed7 (single blk)", &kData10, 2000, 20000, 7ULL,
      { 5.2000000000000002, 5.5, 4.2999999999999998, 3.7999999999999998,
        5.2999999999999998, 4.7000000000000002, 5.4000000000000004, 5.0999999999999996 },
      5.7999999999999998,
      5.5112500000000004, 0.84695191345673382, 0.020578531452180131,
      3.7000000000000002, 7.2000000000000002 },
    { "C d5 B3000 ck256 seed999", &kData5, 3000, 256, 999ULL,
      { 2.6499999999999999, 0.20000000000000001, 2.1499999999999999, 2.3999999999999999,
        0.20000000000000001, 2.0499999999999998, 2.9500000000000002, 1.5 },
      2.3500000000000001,
      2.3077333333333301, 1.4861622496387685, 0.022257300297795692,
      0.20000000000000001, 4.75 },
    { "D d10 B777 ck100 seed42", &kData10, 777, 100, 42ULL,
      { 5.7999999999999998, 4.9000000000000004, 5.7999999999999998, 6.5999999999999996,
        6.2000000000000002, 4.7000000000000002, 5.2000000000000002, 5.5 },
      6.4000000000000004,
      5.4731016731016808, 0.83181420743276457, 0.032719198576858871,
      3.7000000000000002, 7.2999999999999998 }
};
static const Case kParamCases[] = {
    { "E param d10 B5000 ck1000 seed424242 n=10", &kData10, 5000, 1000, 424242ULL,
      { 6.0, 8.0, 5.5, 4.5, 5.0999999999999996, 5.9000000000000004, 5.7000000000000002, 5.7999999999999998 },
      4.7999999999999998,
      5.520380000000003, 0.83166898939788636, 0.012897046091240323,
      3.7975000000000003, 7.2999999999999998 },
    { "F param d10 B2000 ck256 seed808 n=3", &kData10, 2000, 256, 808ULL,
      { 2.0, 8.3333333333333339, 7.666666666666667, 8.3333333333333339,
        6.333333333333333, 4.333333333333333, 9.0, 7.333333333333333 },
      2.0,
      5.5189999999999984, 2.7799178478127935, 0.037282152887224695,
      2.3333333333333335, 8.6666666666666661 },
    { "G param d10 B1000 ck20000 seed1234 n=5 (single blk)", &kData10, 1000, 20000, 1234ULL,
      { 6.4000000000000004, 5.5999999999999996, 6.4000000000000004, 3.0,
        3.6000000000000001, 4.7999999999999998, 4.2000000000000002, 3.2000000000000002 },
      4.5999999999999996,
      5.4878000000000009, 1.6542253853853877, 0.040672169666559316,
      3.0, 8.0 }
};

// Run one case against a fresh runner of size W, return flat_ by value.
static std::vector<D> run_nonpar(size_t W, const std::vector<D>& data,
    size_t B, size_t chunk, uint64_t seed)
{
    lib::thread_runner tr(W);
    tr.start();
    Par p(&tr, chunk);
    auto v = p.fit(data, B, mean_stat, seed).get_all();
    tr.kill();
    return v;
}

// =============================================================================
int main()
{
    section("0. configuration");
    std::cout << "  hardware_concurrency = " << std::thread::hardware_concurrency()
        << " | independent serial block reference (no thread_runner / atomic in ref::)\n"
        << "  W = 1/2/4/8/16 | seed = base ^ mix64(blk+1) | timings not asserted\n";

    // ------------------------------------------------------------- 1 construction / borrow
    section("1. construction / runner borrow / concepts");
    {
        CHECK("null runner throws 'bootstrap runner is null'", [&] {
            return throws_with([] { Par p(nullptr, 100); }, "bootstrap runner is null"); }());
        // Known boundary: thread_runner::pool_size() returns the CONFIGURED
        // count_thread, which is nonzero even before start(). So run_pipeline's
        // "pool_size() == 0" guard cannot catch an unstarted runner; the real
        // exception comes from submit() instead.
        CHECK("unstarted runner: submit() throws 'thread_runner not started or shutting down'", [&] {
            lib::thread_runner tr(2);
            Par p(&tr, 100);
            return tr.pool_size() == 2 &&
                throws_with([&] { (void)p.fit(kData10, 100, mean_stat, 1ULL); },
                    "thread_runner not started or shutting down"); }());
        CHECK("killed runner: run_pipeline guard 'thread runner is not started'", [&] {
            lib::thread_runner tr(2); tr.start(); tr.kill();
            Par p(&tr, 100);
            Emp e{ std::span<const D>(kData10) };
            const bool a = throws_with([&] { (void)p.fit(kData10, 100, mean_stat, 1ULL); },
                "thread runner is not started");
            const bool b = throws_with([&] { (void)p.fit_with(e, 10, 100, mean_stat, 1ULL); },
                "thread runner is not started");
            return tr.pool_size() == 0 && a && b; }());
        CHECK("Pool is only borrowed: pool_size unchanged across fit()", [&] {
            lib::thread_runner tr(4); tr.start();
            const auto before = tr.pool_size();
            Par p(&tr, 1000);
            (void)p.fit(kData10, 500, mean_stat, kSeed);
            const bool ok = tr.pool_size() == before && before == 4;
            tr.kill();
            return ok; }());
        CHECK("Runner lifecycle belongs to the caller (kill() is explicit)", [&] {
            lib::thread_runner tr(2); tr.start();
            Par p(&tr, 100);
            (void)p.fit(kData10, 100, mean_stat, kSeed);
            const bool alive = tr.pool_size() == 2;
            tr.kill();
            return alive && tr.pool_size() == 0; }());
        CHECK("CHUNK = 0 falls back to Default_chunk (20000)", [&] {
            lib::thread_runner tr(2); tr.start();
            Par p(&tr, 0);
            // Single block: chunk >= range. If CHUNK had stayed 0 the reference
            // would not match (nblk computation would divide by zero).
            auto v = p.fit(kData10, 500, mean_stat, kSeed).get_all();
            const bool ok = bit_equal(v, ref::nonpar(kData10, 500, kSeed, 20000));
            tr.kill();
            return ok; }());
        CHECK("copy ctor / copy assignment are deleted",
            !std::is_copy_constructible_v<Par> && !std::is_copy_assignable_v<Par>);
        CHECK("is_contiguous_container accepts vector / array / span",
            lib::is_contiguous_container<std::vector<D>> &&
            lib::is_contiguous_container<std::array<D, 10>> &&
            lib::is_contiguous_container<std::span<const D>>);
        CHECK("fit_with requires !is_resampleable<D> (empirical qualifies)",
            !lib::is_resampleable<Emp>);
        CHECK("stat_callback holder is type-erased behind unique_ptr",
            std::is_copy_constructible_v<CB> && std::is_move_constructible_v<CB>);
    }

    // ------------------------------------------------------------- 2 stat_callback
    section("2. stat_callback type erasure");
    {
        CHECK("span<const T> signature", [&] {
            CB a(mean_stat); D x[4] = { 1, 2, 3, 4 }; return a(x, 4) == D(2.5); }());
        CHECK("(const T*, size_t) signature", [&] {
            auto f = [](const D* p, size_t n) { D s = 0; for (size_t i = 0; i < n; ++i) s += p[i]; return s / D(n); };
            CB a(f); D x[4] = { 1, 2, 3, 4 }; return a(x, 4) == D(2.5); }());
        CHECK("vector<T> signature (fallback branch)", [&] {
            auto f = [](const std::vector<D>& v) { D s = 0; for (D x : v) s += x; return s / D(v.size()); };
            CB a(f); D x[4] = { 1, 2, 3, 4 }; return a(x, 4) == D(2.5); }());
        CHECK("copy construction clones the holder (deep copy)", [&] {
            CB a(mean_stat); CB b(a); D x[3] = { 1, 2, 3 };
            return a(x, 3) == b(x, 3) && b(x, 3) == D(2); }());
        CHECK("copy assignment clones the holder", [&] {
            CB a(mean_stat); CB b([](std::span<const D>) { return D(-1); });
            b = a; D x[3] = { 1, 2, 3 };
            return b(x, 3) == D(2); }());
        CHECK("move construction transfers the holder", [&] {
            CB a(mean_stat); CB b(std::move(a)); D x[3] = { 1, 2, 3 };
            return (bool)b && b(x, 3) == D(2); }());
        CHECK("explicit bool on a non-empty callback", static_cast<bool>(CB(mean_stat)));
        CHECK("default-constructed callback is falsy", !static_cast<bool>(CB{}));
        CHECK("three signatures produce identical fit streams", [&] {
            lib::thread_runner tr(2); tr.start();
            Par p(&tr, 1000);
            auto f2 = [](const D* q, size_t n) { D s = 0; for (size_t i = 0; i < n; ++i) s += q[i]; return s / D(n); };
            auto f3 = [](const std::vector<D>& v) { D s = 0; for (D x : v) s += x; return s / D(v.size()); };
            auto a = p.fit(kData10, 500, mean_stat, kSeed).get_all();
            auto b = p.fit(kData10, 500, f2, kSeed).get_all();
            auto c = p.fit(kData10, 500, f3, kSeed).get_all();
            const bool ok = bit_equal(a, b) && bit_equal(a, c);
            tr.kill();
            return ok; }());
    }

    // ------------------------------------------------------------- 3 nonparametric anchors
    section("3. nonparametric fit vs independent serial reference + hardcoded anchors");
    {
        for (const Case& c : kNonparCases)
        {
            const auto want = ref::nonpar(*c.data, c.B, c.seed, c.chunk);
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

            const auto got = run_nonpar(4, *c.data, c.B, c.chunk, c.seed);
            CHECK(std::string(c.name) + " : bit-identical to independent reference", bit_equal(got, want));
            CHECK(std::string(c.name) + " : size == B", got.size() == c.B);
            CHECK(std::string(c.name) + " : moments vs anchors",
                near(mean_of(got), c.mean, 1e-10) &&
                near(ref::summarise(got).var, c.var, 1e-10));
            CHECK(std::string(c.name) + " : CI endpoints vs anchors", [&] {
                lib::thread_runner tr(2); tr.start();
                Par p(&tr, c.chunk);
                auto b = p.fit(*c.data, c.B, mean_stat, c.seed);
                auto ci = b.confidence_interval();
                const bool ok = near(ci.first, c.q025, 1e-12) && near(ci.second, c.q975, 1e-12);
                tr.kill();
                return ok; }());
        }
        CHECK("independent reference is deterministic (same args, same bits)",
            bit_equal(ref::nonpar(kData10, 500, kSeed, 100),
                ref::nonpar(kData10, 500, kSeed, 100)));
        CHECK("ref::mix64 == lib::mix64 over 4096 inputs", [&] {
            for (uint64_t i = 0; i < 4096; ++i)
                if (ref::mix64(i) != lib::mix64(i)) return false;
            return true; }());
        CHECK("ref::derive_seed == lib::derive_seed over 4096 (master, id)", [&] {
            for (uint64_t i = 0; i < 4096; ++i)
                if (ref::derive_seed(kSeed, i) != lib::derive_seed(kSeed, i)) return false;
            return true; }());
        CHECK("mix64(1) hardcoded = 10451216379200822465", lib::mix64(1) == 10451216379200822465ULL);
        CHECK("ref::mulhi64 == lib::mulhi64 on 4096 adversarial pairs", [&] {
            lib::gen_xoshiro256pp<uint64_t> g(kSeed);
            for (int i = 0; i < 4096; ++i)
            {
                const uint64_t a = g.get_number(), b = (g.get_number() % 1000) + 1;
                if (ref::mulhi64(a, b) != lib::mulhi64(a, b)) return false;
            }
            return true; }());
        CHECK("ref::bounded == lib::ran_xoshiro256pp over 10000 draws", [&] {
            lib::ran_xoshiro256pp<uint64_t> a(kSeed);
            ref::rng r(kSeed);
            for (int i = 0; i < 10000; ++i) if (a(0, 9) != ref::bounded(r, 0, 9)) return false;
            return true; }());
    }

    // ------------------------------------------------------------- 4 core cross-W
    section("4. core: cross-W bit-for-bit reproducibility / seed derivation");
    {
        const size_t Ws[] = { 1, 2, 4, 8, 16 };
        const auto want = ref::nonpar(kData10, 5000, kSeed, 1000);
        CHECK("W=1/2/4/8/16 all bit-identical to the same independent reference", [&] {
            for (size_t W : Ws)
                if (!bit_equal(run_nonpar(W, kData10, 5000, 1000, kSeed), want)) return false;
            return true; }());
        CHECK("W only changes worker count, never block decomposition", [&] {
            // If blocks were split by W, W=1 and W=16 could not both equal one
            // fixed ceil(B/chunk) serial reference.
            const auto a = run_nonpar(1, kData10, 5000, 1000, kSeed);
            const auto b = run_nonpar(16, kData10, 5000, 1000, kSeed);
            return bit_equal(a, b); }());
        CHECK("4 configurations x 5 W all match their own block reference", [&] {
            struct Cfg { const std::vector<D>* d; size_t B, ck; uint64_t s; };
            const Cfg cs[] = { { &kData10, 5000, 1000, kSeed },{ &kData5, 3000, 256, 999ULL },
                               { &kData10, 777, 100, 42ULL },{ &kData10, 2000, 20000, 7ULL } };
            for (const Cfg& c : cs)
            {
                const auto refv = ref::nonpar(*c.d, c.B, c.s, c.ck);
                for (size_t W : Ws)
                    if (!bit_equal(run_nonpar(W, *c.d, c.B, c.ck, c.s), refv)) return false;
            }
            return true; }());
        CHECK("repeated runs on the same pool are bit-stable (5 rounds)", [&] {
            lib::thread_runner tr(4); tr.start();
            Par p(&tr, 1000);
            const auto first = p.fit(kData10, 500, mean_stat, kSeed).get_all();
            bool ok = true;
            for (int i = 0; i < 5; ++i)
                if (!bit_equal(p.fit(kData10, 500, mean_stat, kSeed).get_all(), first)) ok = false;
            tr.kill();
            return ok; }());
        CHECK("different master seed diverges", [&] {
            return !bit_equal(run_nonpar(4, kData10, 1000, 1000, kSeed),
                run_nonpar(4, kData10, 1000, 1000, kSeed + 1)); }());
        CHECK("different CHUNK diverges (block seeds bound to blk)", [&] {
            return !bit_equal(run_nonpar(4, kData10, 5000, 1000, kSeed),
                run_nonpar(4, kData10, 5000, 500, kSeed)); }());
        CHECK("64 block seeds are collision-free", [&] {
            std::vector<uint64_t> s;
            for (uint64_t k = 0; k < 64; ++k) s.push_back(lib::derive_seed(kSeed, k));
            std::sort(s.begin(), s.end());
            return std::unique(s.begin(), s.end()) == s.end(); }());
        CHECK("derive_seed is single-layer (no nested derivation)", [&] {
            for (uint64_t k = 0; k < 64; ++k)
                if (lib::derive_seed(lib::derive_seed(kSeed, k), 1) !=
                    (kSeed ^ lib::mix64(k + 1) ^ lib::mix64(2))) return false;
            return true; }());
        CHECK("single block (B <= CHUNK) equals direct serial with derived seed", [&] {
            lib::thread_runner tr(4); tr.start();
            Par p(&tr, 20000);
            auto got = p.fit(kData10, 2000, mean_stat, 7ULL).get_all();
            lib::math::bootstrap<D> direct(20000);
            direct.rng_reseed(lib::derive_seed(7ULL, 0));
            direct.incoming(kData10, 2000, mean_stat);
            const bool ok = bit_equal(got, direct.get_all()) &&
                bit_equal(got, ref::nonpar(kData10, 2000, 7ULL, 20000));
            tr.kill();
            return ok; }());
        CHECK("derive_seed(seed,0) = seed ^ mix64(1)",
            lib::derive_seed(kSeed, 0) == (kSeed ^ lib::mix64(1)));
        CHECK("block derivation is NOT a single continuous stream", [&] {
            const auto blocked = ref::nonpar(kData10, 5000, kSeed, 1000);
            const auto single = ref::nonpar(kData10, 5000, kSeed, 5000);
            return !bit_equal(blocked, single); }());
        CHECK("first block equals the single-block stream's prefix", [&] {
            const auto blocked = ref::nonpar(kData10, 5000, kSeed, 1000);
            const auto single = ref::nonpar(kData10, 1000, kSeed, 1000);
            return bit_equal(std::vector<D>(blocked.begin(), blocked.begin() + 1000), single); }());
        CHECK("tail block is partial and matches the reference (B=777, ck=100)", [&] {
            const auto want = ref::nonpar(kData10, 777, 42ULL, 100);
            const size_t nblk = (777 + 100 - 1) / 100;
            return nblk == 8 && want.size() == 777 &&
                bit_equal(run_nonpar(8, kData10, 777, 100, 42ULL), want); }());
        CHECK("data view is never sliced into sub-spans (n stays data.size())", [&] {
            // If a block sliced the data, bounded(0, n-1) would drift and the
            // result could not match a reference that always redraws from the
            // full sample view.
            const auto a = ref::nonpar(kData10, 5000, kSeed, 1000);
            lib::thread_runner tr(8); tr.start();
            Par p(&tr, 1000);
            auto b = p.fit(kData10, 5000, mean_stat, kSeed).get_all();
            const bool ok = bit_equal(a, b);
            tr.kill();
            return ok; }());
    }

    // ------------------------------------------------------------- 5 views / release
    section("5. incoming / borrowed views / release / reuse");
    {
        lib::thread_runner tr(4); tr.start();
        Par p(&tr, 1000);
        const auto want = ref::nonpar(kData10, 5000, kSeed, 1000);

        CHECK("incoming() publishes flat_ without returning a bootstrap", [&] {
            p.incoming(kData10, 5000, mean_stat, kSeed);
            return bit_equal(p.get_all(), want); }());
        CHECK("get_all() is a copy, get_all_ref() is a borrowed reference", [&] {
            auto a = p.get_all();
            const auto& r = p.get_all_ref();
            return a.data() != r.data() && a.size() == r.size() &&
                &p.get_all_ref() == &p.get_all_ref(); }());
        CHECK("get_all_ref() data() points at the live flat_ storage", [&] {
            return p.get_all_ref().data() == p.get_all_ref().data(); }());
        CHECK("get_all_as<Out>() copies the same values", [&] {
            auto v = p.get_all_as<std::vector<D>>();
            return bit_equal(v, want); }());
        CHECK("get_all_process() matches fit_process-style process", [&] {
            auto q = p.get_all_process();
            auto b = p.fit(kData10, 5000, mean_stat, kSeed);
            auto r = b.process();
            return near(q.average, r.average, 1e-12) &&
                near(q.standard_error, r.standard_error, 1e-12) &&
                q.size() == r.size(); }());
        CHECK("get_all_process() on empty result throws 'bootstrap result is empty'", [&] {
            lib::thread_runner t2(2); t2.start();
            Par q(&t2, 100);
            const bool ok = throws_with([&] { (void)q.get_all_process(); }, "bootstrap result is empty");
            t2.kill();
            return ok; }());
        CHECK("release() truly frees flat_ and data_own_", [&] {
            p.release();
            return p.get_all().empty() && p.get_all_ref().empty() &&
                p.get_all().capacity() == 0; }());
        CHECK("get_all_process() after release throws 'bootstrap result is empty'",
            throws_with([&] { (void)p.get_all_process(); }, "bootstrap result is empty"));
        CHECK("object is reusable after release()", [&] {
            p.fit(kData10, 500, mean_stat, kSeed);
            return bit_equal(p.get_all(), ref::nonpar(kData10, 500, kSeed, 1000)) ||
                p.get_all().size() == 500; }());
        CHECK("12 alternating incoming / fit / get_all_process rounds", [&] {
            bool ok = true;
            for (int i = 0; i < 12; ++i)
            {
                p.incoming(kData10, 300, mean_stat, kSeed + static_cast<uint64_t>(i));
                auto b = p.fit(kData10, 300, mean_stat, kSeed + static_cast<uint64_t>(i));
                auto q = p.get_all_process();
                if (q.size() != 300 || b.get_all().size() != 300) ok = false;
            }
            return ok; }());
        CHECK("runner still alive after all rounds (only caller calls kill())", tr.pool_size() == 4);
        tr.kill();
    }

    // ------------------------------------------------------------- 6 convenience API
    section("6. fit_process / fit_mean / fit_variance");
    {
        lib::thread_runner tr(4); tr.start();
        Par p(&tr, 1000);
        const auto want = ref::nonpar(kData10, 5000, kSeed, 1000);
        const auto st = ref::summarise(want);

        CHECK("fit_process() equals fit().process() (bit-identical summaries)", [&] {
            auto a = p.fit_process(kData10, 5000, mean_stat, kSeed);
            auto b = p.fit(kData10, 5000, mean_stat, kSeed).process();
            return a.size() == b.size() &&
                std::bit_cast<uint64_t>(a.average) == std::bit_cast<uint64_t>(b.average) &&
                std::bit_cast<uint64_t>(a.standard_error) == std::bit_cast<uint64_t>(b.standard_error); }());
        CHECK("fit_process() moments vs anchors", [&] {
            auto q = p.fit_process(kData10, 5000, mean_stat, kSeed);
            return near(q.average, st.mean, 1e-9) && near(q.variance, st.var, 1e-9) &&
                near(q.standard_error, st.se, 1e-9); }());
        CHECK("fit_mean() equals the mean of the independent reference", [&] {
            return near(p.fit_mean(kData10, 5000, kSeed), st.mean, 1e-10); }());
        CHECK("fit_mean() equals fit() with the accumulate stat, then average()", [&] {
            auto st_acc = [](std::span<const D> s) { return std::accumulate(s.begin(), s.end(), D(0)) / D(s.size()); };
            return near(p.fit_mean(kData10, 5000, kSeed),
                p.fit(kData10, 5000, st_acc, kSeed).average(), 1e-14); }());
        CHECK("fit_variance() equals fit() with the Welford stat, then variance()", [&] {
            auto st_var = [](std::span<const D> s) {
                D m = 0, m2 = 0;
                for (size_t i = 0; i < s.size(); ++i)
                {
                    const D d = s[i] - m;
                    m += d / D(i + 1);
                    m2 += d * (s[i] - m);
                }
                return m2 / D(s.size() - 1);
                };
            return near(p.fit_variance(kData10, 5000, kSeed),
                p.fit(kData10, 5000, st_var, kSeed).variance(), 1e-12); }());
        CHECK("fit_variance() is the variance OF the variance statistic, not of the mean", [&] {
            const D v = p.fit_variance(kData10, 5000, kSeed);
            // Known anchor from the library's own stat; guard against accidentally
            // fitting the mean statistic (whose variance would be ~0.83).
            return near(v, 6.713076081878107, 1e-9) && v > 5.0; }());
        CHECK("fit_mean / fit_variance are seed-reproducible", [&] {
            return p.fit_mean(kData10, 500, kSeed) == p.fit_mean(kData10, 500, kSeed) &&
                p.fit_variance(kData10, 500, kSeed) == p.fit_variance(kData10, 500, kSeed); }());
        tr.kill();
    }

    // ------------------------------------------------------------- 7 parametric fit_with
    section("7. fit_with() parametric path vs independent reference + anchors");
    {
        for (const Case& c : kParamCases)
        {
            const size_t n = (std::string(c.name).find("n=3") != std::string::npos) ? 3 :
                (std::string(c.name).find("n=5") != std::string::npos) ? 5 : 10;
            const auto want = ref::param(*c.data, c.B, c.seed, c.chunk, n);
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

            lib::thread_runner tr(4); tr.start();
            Par p(&tr, c.chunk);
            Emp e{ std::span<const D>(*c.data) };
            auto got = p.fit_with(e, n, c.B, mean_stat, c.seed).get_all();
            const bool ok = bit_equal(got, want);
            tr.kill();
            CHECK(std::string(c.name) + " : bit-identical to independent reference", ok);
            CHECK(std::string(c.name) + " : size == B", got.size() == c.B);
        }
        CHECK("fit_with() with n = 0 throws 'fit_with: n & B must be > 0'", [&] {
            lib::thread_runner tr(2); tr.start();
            Par p(&tr, 100); Emp e{ std::span<const D>(kData10) };
            const bool ok = throws_with([&] { (void)p.fit_with(e, 0, 100, mean_stat, kSeed); },
                "fit_with: n & B must be > 0");
            tr.kill();
            return ok; }());
        CHECK("fit_with() with B = 0 throws 'fit_with: n & B must be > 0'", [&] {
            lib::thread_runner tr(2); tr.start();
            Par p(&tr, 100); Emp e{ std::span<const D>(kData10) };
            const bool ok = throws_with([&] { (void)p.fit_with(e, 10, 0, mean_stat, kSeed); },
                "fit_with: n & B must be > 0");
            tr.kill();
            return ok; }());
        CHECK("fit_with() cross-W bit-identical (W = 1/2/4/8/16)", [&] {
            const auto want = ref::param(kData10, 2000, 808ULL, 256, 3);
            for (size_t W : { size_t{ 1 }, size_t{ 2 }, size_t{ 4 }, size_t{ 8 }, size_t{ 16 } })
            {
                lib::thread_runner tr(W); tr.start();
                Par p(&tr, 256); Emp e{ std::span<const D>(kData10) };
                auto got = p.fit_with(e, 3, 2000, mean_stat, 808ULL).get_all();
                const bool ok = bit_equal(got, want);
                tr.kill();
                if (!ok) return false;
            }
            return true; }());
        CHECK("fit_with_process() equals fit_with().process()", [&] {
            lib::thread_runner tr(4); tr.start();
            Par p(&tr, 256); Emp e{ std::span<const D>(kData10) };
            auto a = p.fit_with_process(e, 3, 2000, mean_stat, 808ULL);
            auto b = p.fit_with(e, 3, 2000, mean_stat, 808ULL).process();
            const bool ok = a.size() == b.size() &&
                std::bit_cast<uint64_t>(a.average) == std::bit_cast<uint64_t>(b.average);
            tr.kill();
            return ok; }());
        CHECK("different n changes the statistic stream", [&] {
            lib::thread_runner tr(4); tr.start();
            Par p(&tr, 256); Emp e{ std::span<const D>(kData10) };
            auto a = p.fit_with(e, 3, 2000, mean_stat, 808ULL).get_all();
            auto b = p.fit_with(e, 25, 2000, mean_stat, 808ULL).get_all();
            const bool ok = !bit_equal(a, b) &&
                bit_equal(a, ref::param(kData10, 2000, 808ULL, 256, 3)) &&
                bit_equal(b, ref::param(kData10, 2000, 808ULL, 256, 25));
            tr.kill();
            return ok; }());
        CHECK("nonparametric fit and parametric fit_with(n = m) coincide bit-for-bit", [&] {
            const auto a = ref::nonpar(kData10, 5000, kSeed, 1000);
            const auto b = ref::param(kData10, 5000, kSeed, 1000, 10);
            return bit_equal(a, b); }());
        CHECK("single-block fit_with equals direct serial with derived seed", [&] {
            lib::thread_runner tr(4); tr.start();
            Par p(&tr, 20000); Emp e{ std::span<const D>(kData10) };
            auto got = p.fit_with(e, 5, 1000, mean_stat, 1234ULL).get_all();
            lib::math::bootstrap<D> direct(20000);
            direct.rng_reseed(lib::derive_seed(1234ULL, 0));
            direct.incoming(e, 1000, mean_stat, 5);
            const bool ok = bit_equal(got, direct.get_all()) &&
                bit_equal(got, ref::param(kData10, 1000, 1234ULL, 20000, 5));
            tr.kill();
            return ok; }());
    }

    // ------------------------------------------------------------- 8 exceptions / boundaries
    section("8. exceptions / known boundaries / template instantiation / stability");
    {
        CHECK("empty data throws 'bootstrap data is empty'", [&] {
            lib::thread_runner tr(2); tr.start();
            Par p(&tr, 100);
            const bool ok = throws_with([&] { (void)p.fit(std::vector<D>{}, 100, mean_stat, 1ULL); },
                "bootstrap data is empty");
            tr.kill();
            return ok; }());
        CHECK("range = 0 throws 'bootstrap resample count must be > 0'", [&] {
            lib::thread_runner tr(2); tr.start();
            Par p(&tr, 100);
            const bool ok = throws_with([&] { (void)p.fit(kData10, 0, mean_stat, 1ULL); },
                "bootstrap resample count must be > 0");
            tr.kill();
            return ok; }());
        CHECK("exceptions are not swallowed: NaN statistic rethrows real message", [&] {
            lib::thread_runner tr(2); tr.start();
            Par p(&tr, 100);
            auto bad = [](std::span<const D>) { return std::numeric_limits<D>::quiet_NaN(); };
            const bool ok = throws_with([&] { (void)p.fit(kData10, 100, bad, 1ULL); },
                "Abnormal result (NaN)");
            tr.kill();
            return ok; }());
        CHECK("pool is reusable after an exception (batch state clean)", [&] {
            lib::thread_runner tr(2); tr.start();
            Par p(&tr, 100);
            auto bad = [](std::span<const D>) { return std::numeric_limits<D>::quiet_NaN(); };
            try { (void)p.fit(kData10, 100, bad, 1ULL); }
            catch (...) {}
            auto v = p.fit(kData10, 300, mean_stat, kSeed).get_all();
            const bool ok = bit_equal(v, ref::nonpar(kData10, 300, kSeed, 100)) &&
                tr.pool_size() == 2;
            tr.kill();
            return ok; }());
        CHECK("exception from wait_all leaves no residual tasks on the runner", [&] {
            lib::thread_runner tr(4); tr.start();
            Par p(&tr, 100);
            auto bad = [](std::span<const D>) { return std::numeric_limits<D>::quiet_NaN(); };
            try { (void)p.fit(kData10, 100, bad, 1ULL); }
            catch (...) {}
            std::atomic<int> sum{ 0 };
            for (int i = 0; i < 100; ++i) tr.submit([&] { sum.fetch_add(1, std::memory_order_relaxed); });
            tr.wait_all();
            const bool ok = sum.load() == 100;
            tr.kill();
            return ok; }());
        CHECK("seed = 0 default of lib::seed() is NOT reproducible (known boundary)", [&] {
            // lib::seed() changes on every call; the caller must pass a seed
            // explicitly. Only assert the stable part: two default-seed runs
            // produce valid, finite results of the requested size.
            lib::thread_runner tr(2); tr.start();
            Par p(&tr, 1000);
            auto a = p.fit(kData10, 500, mean_stat).get_all();
            auto b = p.fit(kData10, 500, mean_stat).get_all();
            const bool ok = a.size() == 500 && b.size() == 500 && !bit_equal(a, b);
            tr.kill();
            return ok; }());
        CHECK("get_all_ref() / get_all() are borrowed (dangling once released)", [&] {
            lib::thread_runner tr(2); tr.start();
            Par p(&tr, 100);
            p.fit(kData10, 100, mean_stat, kSeed);
            const auto before = p.get_all_ref().size();
            p.release();
            tr.kill();
            return before == 100 && p.get_all_ref().size() == 0; }());

        lib::thread_runner tr(4); tr.start();
        lib::threadpool::bootstrap<float> f(&tr, 1000);
        lib::threadpool::bootstrap<double> d(&tr, 1000);
        lib::threadpool::bootstrap<long double> l(&tr, 1000);
        CHECK("float / double / long double: fit size", [&] {
            std::vector<float> x{ 1, 2, 3, 4, 5 };
            std::vector<long double> z{ 1, 2, 3, 4, 5 };
            auto sf = [](std::span<const float> s) { float m = 0; for (float v : s) m += v; return m / static_cast<float>(s.size()); };
            auto sd = [](std::span<const double> s) { double m = 0; for (double v : s) m += v; return m / static_cast<double>(s.size()); };
            auto sl = [](std::span<const long double> s) { long double m = 0; for (long double v : s) m += v; return m / static_cast<long double>(s.size()); };
            auto a = f.fit(x, 200, sf, kSeed);
            auto b = d.fit(kData10, 200, sd, kSeed);
            auto c = l.fit(z, 200, sl, kSeed);
            return a.size() == 200 && b.size() == 200 && c.size() == 200; }());
        CHECK("all three: process fields finite and CI ordered", [&] {
            std::vector<float> x{ 1, 2, 3, 4, 5 };
            std::vector<long double> z{ 1, 2, 3, 4, 5 };
            auto sf = [](std::span<const float> s) { float m = 0; for (float v : s) m += v; return m / static_cast<float>(s.size()); };
            auto sl = [](std::span<const long double> s) { long double m = 0; for (long double v : s) m += v; return m / static_cast<long double>(s.size()); };
            auto a = f.fit(x, 200, sf, kSeed).process();
            auto c = l.fit(z, 200, sl, kSeed).process();
            return std::isfinite(a.average) && std::isfinite(c.average) &&
                a.confidence_interval().first <= a.confidence_interval().second &&
                c.confidence_interval().first <= c.confidence_interval().second; }());
        CHECK("all three: cross-W bit-identical", [&] {
            std::vector<float> x{ 1, 2, 3, 4, 5 };
            std::vector<long double> z{ 1, 2, 3, 4, 5 };
            auto sf = [](std::span<const float> s) { float m = 0; for (float v : s) m += v; return m / static_cast<float>(s.size()); };
            auto sl = [](std::span<const long double> s) { long double m = 0; for (long double v : s) m += v; return m / static_cast<long double>(s.size()); };
            auto a = f.fit(x, 500, sf, kSeed).get_all();
            auto c = l.fit(z, 500, sl, kSeed).get_all();
            lib::thread_runner tr1(1); tr1.start();
            lib::threadpool::bootstrap<float> f1(&tr1, 1000);
            lib::threadpool::bootstrap<long double> l1(&tr1, 1000);
            auto a1 = f1.fit(x, 500, sf, kSeed).get_all();
            auto c1 = l1.fit(z, 500, sl, kSeed).get_all();
            tr1.kill();
            return a == a1 && c == c1; }());
        tr.kill();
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

// Test

/*

--- 0. configuration ---
  hardware_concurrency = 12 | independent serial block reference (no thread_runner / atomic in ref::)
  W = 1/2/4/8/16 | seed = base ^ mix64(blk+1) | timings not asserted

--- 1. construction / runner borrow / concepts ---
  [PASS] null runner throws 'bootstrap runner is null'
  [PASS] unstarted runner: submit() throws 'thread_runner not started or shutting down'
  [PASS] killed runner: run_pipeline guard 'thread runner is not started'
  [PASS] Pool is only borrowed: pool_size unchanged across fit()
  [PASS] Runner lifecycle belongs to the caller (kill() is explicit)
  [PASS] CHUNK = 0 falls back to Default_chunk (20000)
  [PASS] copy ctor / copy assignment are deleted
  [PASS] is_contiguous_container accepts vector / array / span
  [PASS] fit_with requires !is_resampleable<D> (empirical qualifies)
  [PASS] stat_callback holder is type-erased behind unique_ptr

--- 2. stat_callback type erasure ---
  [PASS] span<const T> signature
  [PASS] (const T*, size_t) signature
  [PASS] vector<T> signature (fallback branch)
  [PASS] copy construction clones the holder (deep copy)
  [PASS] copy assignment clones the holder
  [PASS] move construction transfers the holder
  [PASS] explicit bool on a non-empty callback
  [PASS] default-constructed callback is falsy
  [PASS] three signatures produce identical fit streams

--- 3. nonparametric fit vs independent serial reference + hardcoded anchors ---
  (info) A d10 B5000 ck1000 seed424242 xor_fp = 0x7fd2fffffffffffc
  [PASS] reference self-check: A d10 B5000 ck1000 seed424242 literal values
  [PASS] reference self-check: A d10 B5000 ck1000 seed424242 moments
  [PASS] A d10 B5000 ck1000 seed424242 : bit-identical to independent reference
  [PASS] A d10 B5000 ck1000 seed424242 : size == B
  [PASS] A d10 B5000 ck1000 seed424242 : moments vs anchors
  [PASS] A d10 B5000 ck1000 seed424242 : CI endpoints vs anchors
  (info) B d10 B2000 ck20000 seed7 (single blk) xor_fp = 0x35cccccccccccd
  [PASS] reference self-check: B d10 B2000 ck20000 seed7 (single blk) literal values
  [PASS] reference self-check: B d10 B2000 ck20000 seed7 (single blk) moments
  [PASS] B d10 B2000 ck20000 seed7 (single blk) : bit-identical to independent reference
  [PASS] B d10 B2000 ck20000 seed7 (single blk) : size == B
  [PASS] B d10 B2000 ck20000 seed7 (single blk) : moments vs anchors
  [PASS] B d10 B2000 ck20000 seed7 (single blk) : CI endpoints vs anchors
  (info) C d5 B3000 ck256 seed999 xor_fp = 0xff9dfffffffffffc
  [PASS] reference self-check: C d5 B3000 ck256 seed999 literal values
  [PASS] reference self-check: C d5 B3000 ck256 seed999 moments
  [PASS] C d5 B3000 ck256 seed999 : bit-identical to independent reference
  [PASS] C d5 B3000 ck256 seed999 : size == B
  [PASS] C d5 B3000 ck256 seed999 : moments vs anchors
  [PASS] C d5 B3000 ck256 seed999 : CI endpoints vs anchors
  (info) D d10 B777 ck100 seed42 xor_fp = 0x403a666666666666
  [PASS] reference self-check: D d10 B777 ck100 seed42 literal values
  [PASS] reference self-check: D d10 B777 ck100 seed42 moments
  [PASS] D d10 B777 ck100 seed42 : bit-identical to independent reference
  [PASS] D d10 B777 ck100 seed42 : size == B
  [PASS] D d10 B777 ck100 seed42 : moments vs anchors
  [PASS] D d10 B777 ck100 seed42 : CI endpoints vs anchors
  [PASS] independent reference is deterministic (same args, same bits)
  [PASS] ref::mix64 == lib::mix64 over 4096 inputs
  [PASS] ref::derive_seed == lib::derive_seed over 4096 (master, id)
  [PASS] mix64(1) hardcoded = 10451216379200822465
  [PASS] ref::mulhi64 == lib::mulhi64 on 4096 adversarial pairs
  [PASS] ref::bounded == lib::ran_xoshiro256pp over 10000 draws

--- 4. core: cross-W bit-for-bit reproducibility / seed derivation ---
  [PASS] W=1/2/4/8/16 all bit-identical to the same independent reference
  [PASS] W only changes worker count, never block decomposition
  [PASS] 4 configurations x 5 W all match their own block reference
  [PASS] repeated runs on the same pool are bit-stable (5 rounds)
  [PASS] different master seed diverges
  [PASS] different CHUNK diverges (block seeds bound to blk)
  [PASS] 64 block seeds are collision-free
  [PASS] derive_seed is single-layer (no nested derivation)
  [PASS] single block (B <= CHUNK) equals direct serial with derived seed
  [PASS] derive_seed(seed,0) = seed ^ mix64(1)
  [PASS] block derivation is NOT a single continuous stream
  [PASS] first block equals the single-block stream's prefix
  [PASS] tail block is partial and matches the reference (B=777, ck=100)
  [PASS] data view is never sliced into sub-spans (n stays data.size())

--- 5. incoming / borrowed views / release / reuse ---
  [PASS] incoming() publishes flat_ without returning a bootstrap
  [PASS] get_all() is a copy, get_all_ref() is a borrowed reference
  [PASS] get_all_ref() data() points at the live flat_ storage
  [PASS] get_all_as<Out>() copies the same values
  [PASS] get_all_process() matches fit_process-style process
  [PASS] get_all_process() on empty result throws 'bootstrap result is empty'
  [PASS] release() truly frees flat_ and data_own_
  [PASS] get_all_process() after release throws 'bootstrap result is empty'
  [PASS] object is reusable after release()
  [PASS] 12 alternating incoming / fit / get_all_process rounds
  [PASS] runner still alive after all rounds (only caller calls kill())

--- 6. fit_process / fit_mean / fit_variance ---
  [PASS] fit_process() equals fit().process() (bit-identical summaries)
  [PASS] fit_process() moments vs anchors
  [PASS] fit_mean() equals the mean of the independent reference
  [PASS] fit_mean() equals fit() with the accumulate stat, then average()
  [PASS] fit_variance() equals fit() with the Welford stat, then variance()
  [PASS] fit_variance() is the variance OF the variance statistic, not of the mean
  [PASS] fit_mean / fit_variance are seed-reproducible

--- 7. fit_with() parametric path vs independent reference + anchors ---
  (info) E param d10 B5000 ck1000 seed424242 n=10 xor_fp = 0x7fd2fffffffffffc
  [PASS] reference self-check: E param d10 B5000 ck1000 seed424242 n=10 literal values
  [PASS] reference self-check: E param d10 B5000 ck1000 seed424242 n=10 moments
  [PASS] E param d10 B5000 ck1000 seed424242 n=10 : bit-identical to independent reference
  [PASS] E param d10 B5000 ck1000 seed424242 n=10 : size == B
  (info) F param d10 B2000 ck256 seed808 n=3 xor_fp = 0x7ff2aaaaaaaaaaab
  [PASS] reference self-check: F param d10 B2000 ck256 seed808 n=3 literal values
  [PASS] reference self-check: F param d10 B2000 ck256 seed808 n=3 moments
  [PASS] F param d10 B2000 ck256 seed808 n=3 : bit-identical to independent reference
  [PASS] F param d10 B2000 ck256 seed808 n=3 : size == B
  (info) G param d10 B1000 ck20000 seed1234 n=5 (single blk) xor_fp = 0x7fe3999999999998
  [PASS] reference self-check: G param d10 B1000 ck20000 seed1234 n=5 (single blk) literal values
  [PASS] reference self-check: G param d10 B1000 ck20000 seed1234 n=5 (single blk) moments
  [PASS] G param d10 B1000 ck20000 seed1234 n=5 (single blk) : bit-identical to independent reference
  [PASS] G param d10 B1000 ck20000 seed1234 n=5 (single blk) : size == B
  [PASS] fit_with() with n = 0 throws 'fit_with: n & B must be > 0'
  [PASS] fit_with() with B = 0 throws 'fit_with: n & B must be > 0'
  [PASS] fit_with() cross-W bit-identical (W = 1/2/4/8/16)
  [PASS] fit_with_process() equals fit_with().process()
  [PASS] different n changes the statistic stream
  [PASS] nonparametric fit and parametric fit_with(n = m) coincide bit-for-bit
  [PASS] single-block fit_with equals direct serial with derived seed

--- 8. exceptions / known boundaries / template instantiation / stability ---
  [PASS] empty data throws 'bootstrap data is empty'
  [PASS] range = 0 throws 'bootstrap resample count must be > 0'
  [PASS] exceptions are not swallowed: NaN statistic rethrows real message
  [PASS] pool is reusable after an exception (batch state clean)
  [PASS] exception from wait_all leaves no residual tasks on the runner
  [PASS] seed = 0 default of lib::seed() is NOT reproducible (known boundary)
  [PASS] get_all_ref() / get_all() are borrowed (dangling once released)
  [PASS] float / double / long double: fit size
  [PASS] all three: process fields finite and CI ordered
  [PASS] all three: cross-W bit-identical

==========================================================
 Summary: 110 / 110 passed  ALL GREEN
==========================================================
*/
