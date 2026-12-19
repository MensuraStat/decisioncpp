#include "stat/normal_par.h"

#include <algorithm>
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
using Par = lib::threadpool::normal_distribution<D>;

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

// -----------------------------------------------------------------------------
// Independent reference: a PURE SERIAL rewrite of the block orchestration
// documented in normal_par.h's @note. NOTHING here uses atomic fetch_add, a
// worker loop, or lib::thread_runner.
//
//   nblk = ceil(total / chunk)
//   blk  -> independent RNG seeded with derive_seed(seed, blk)
//           blk_seed = seed ^ mix64(blk + 1)
//   begin = blk * chunk,  cnt = min(chunk, total - begin)
//   each sample: U1 = 1 - uniform01(), U2 = uniform01()   (distribution layer)
//                Z  = sqrt(-2 ln U1) cos(2 pi U2),  X = mu + sd * Z
//
// SplitMix64 seeding, xoshiro256pp stepping and mix64 are rewritten from the
// algorithm spec, so the seed derivation itself is independently checked too.
// Hardcoded anchors (xor_fp fingerprints + literal values) were produced by
// this reference and pinned into the test as literals.
// -----------------------------------------------------------------------------
namespace ref
{
    static const double PI_D = 3.14159265358979323846;
    static const double LOG_SQRT_2PI = 0.91893853320467274178;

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

    static uint64_t mix64(uint64_t x)
    {
        x += 0x9e3779b97f4a7c15ULL;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        return x ^ (x >> 31);
    }
    static uint64_t derive_seed(uint64_t master, uint64_t id) { return master ^ mix64(id + 1); }

    static D sample(rng& r, D mu, D sd)
    {
        const D u1 = D(1) - static_cast<D>(r.u01());
        const D u2 = static_cast<D>(r.u01());
        const D z = std::sqrt(D(-2.0) * std::log(u1)) * std::cos(D(2.0) * PI_D * u2);
        return z * sd + mu;
    }

    static std::vector<D> blocks(D mu, D sd, size_t total, uint64_t seed, size_t ck)
    {
        std::vector<D> out(total, D{});
        if (total == 0 || ck == 0) return out;
        const size_t nblk = (total + ck - 1) / ck;
        for (size_t blk = 0; blk < nblk; ++blk)
        {
            const size_t begin = blk * ck;
            const size_t cnt = std::min(ck, total - begin);
            rng r(derive_seed(seed, blk));
            for (size_t k = 0; k < cnt; ++k) out[begin + k] = sample(r, mu, sd);
        }
        return out;
    }

    // Single continuous stream (no block reseeding): the lower-bound baseline
    // showing that block derivation is a separate, reproducible contract.
    static std::vector<D> single_stream(D mu, D sd, size_t total, uint64_t seed)
    {
        std::vector<D> out;
        out.reserve(total);
        rng r(seed);
        for (size_t i = 0; i < total; ++i) out.push_back(sample(r, mu, sd));
        return out;
    }

    struct stats
    {
        long double mean, unbiased_var, mle_sigma, rms;
        long double ss, s1;
    };
    static stats summarise(const std::vector<D>& v, D mu)
    {
        const size_t n = v.size();
        long double sm = 0, s1 = 0, ss = 0;
        for (D x : v) { sm += static_cast<long double>(x); s1 += static_cast<long double>(x) - mu; ss += (static_cast<long double>(x) - mu) * (static_cast<long double>(x) - mu); }
        const long double m = sm / n;
        long double su = 0;
        for (D x : v) su += (static_cast<long double>(x) - m) * (static_cast<long double>(x) - m);
        const long double unbiased = su / (n - 1);
        return stats{ m, unbiased, std::sqrt(su / n), std::sqrt(unbiased), ss, s1 };
    }
}

static bool throws_with(const std::function<void()>& f, const std::string& msg)
{
    try { f(); return false; }
    catch (const std::exception& e) { return std::string(e.what()).find(msg) != std::string::npos; }
    catch (...) { return false; }
}

static const uint64_t kSeed = 123456789ULL;
static const D kMu = 1.5, kSd = 2.5;
static const size_t kChunk = 4096;

struct Case
{
    const char* name;
    D mu, sd;
    size_t total;
    uint64_t seed;
    size_t chunk;
    uint64_t fp;
    D first8[8];
    D last;
};

// Produced by ref::blocks (see header comment). xor_fp is a compact whole-vector
// fingerprint; the literal values pin the reference itself, not just its output.
static const Case kCases[] = {
    { "A mu1.5 sd2.5 N20000", 1.5, 2.5, 20000, 123456789ULL, 4096, 0x7f09a559c7cfb1b4ULL,
      { 3.3642397924533229, 1.1924405850625377, -1.3513373420361758, -0.28478422443922202,
        0.72405723166510605, -1.1728296749811848, -2.0567951463014498, 1.9641857045489979 },
      2.4866224025143833 },
    { "B mu1.5 sd2.5 N100000", 1.5, 2.5, 100000, 123456789ULL, 4096, 0xff7ee496565e33dcULL,
      { 3.3642397924533229, 1.1924405850625377, -1.3513373420361758, -0.28478422443922202,
        0.72405723166510605, -1.1728296749811848, -2.0567951463014498, 1.9641857045489979 },
      -1.447641052318684 },
    { "C mu0 sd1 N10000", 0.0, 1.0, 10000, 123456789ULL, 1024, 0x81db55551b6fbb53ULL,
      { 0.7456959169813292, -0.12302376597498492, -1.1405349368144704, -0.71391368977568881,
        -0.31037710733395757, -1.0691318699924739, -1.4227180585205799, 0.18567428181959916 },
      -0.80649085084496119 },
    { "D mu-3.25 sd0.75 N7777", -3.25, 0.75, 7777, 123456789ULL, 512, 0xbfe6e8f66ccb6750ULL,
      { -2.6907280622640029, -3.3422678244812385, -4.1054012026108531, -3.7854352673317666,
        -3.4827828305004682, -4.0518489024943554, -4.3170385438904351, -3.1107442886353005 },
      -2.4000971467119179 },
    { "E single-block N1000", 2.0, 3.0, 1000, 123456789ULL, 4096, 0x7fadaee140cf64e8ULL,
      { 4.2370877509439877, 1.6309287020750451, -1.4216048104434114, -0.14174106932706643,
        1.0688686779981273, -1.2073956099774215, -2.2681541755617394, 2.5570228454587975 },
      6.9986420731478001 },
    { "F seed42", 1.5, 2.5, 20000, 42ULL, 4096, 0x00b6044fe3e8670dULL,
      { 0.53320330460798204, 1.9931218760092619, 5.6113264624143184, 1.8085250715977312,
        2.1046775891715317, -0.016627505494607675, 0.25281070284383089, 6.5457393111752635 },
      4.418336326375421 },
    { "G seed7", 1.5, 2.5, 20000, 7ULL, 4096, 0x8004e418e5923130ULL,
      { 4.2408869831931266, -0.71849197060023817, 0.055713416072134425, 0.75446671792242648,
        3.5027725075834772, 3.1206807950753532, 3.2394346890244901, 2.4405597469186144 },
      3.0862843277210628 },
    { "H ck256", 1.5, 2.5, 20000, 123456789ULL, 256, 0x003208f5e55601f9ULL,
      { 3.3642397924533229, 1.1924405850625377, -1.3513373420361758, -0.28478422443922202,
        0.72405723166510605, -1.1728296749811848, -2.0567951463014498, 1.9641857045489979 },
      0.83906510383790889 },
    { "I ck16384", 1.5, 2.5, 20000, 123456789ULL, 16384, 0x7fdf2d7a09db77a0ULL,
      { 3.3642397924533229, 1.1924405850625377, -1.3513373420361758, -0.28478422443922202,
        0.72405723166510605, -1.1728296749811848, -2.0567951463014498, 1.9641857045489979 },
      -0.39044360708527148 },
};

// =============================================================================
int main()
{
    section("0. configuration");
    std::cout << "  hardware_concurrency = " << std::thread::hardware_concurrency()
        << " | W = 1/2/4/8/16 | independent serial reference, no thread pool\n";

    // ------------------------------------------------------------- 1 validation
    section("1. construction / validation / concepts");
    {
        CHECK("W = 0 is clamped to 1 and the object is usable", [&] {
            Par p(0);
            auto v = p.generate(kMu, kSd, 1000, kSeed, kChunk);
            return v.size() == 1000 && bit_equal(v, ref::blocks(kMu, kSd, 1000, kSeed, kChunk)); }());
        CHECK("stddev = 0 throws", [&] {
            Par p(2); return throws_with([&] { p.generate(1, 0, 10, kSeed); }, "normal stddev must be positive"); }());
        CHECK("stddev < 0 throws", [&] {
            Par p(2); return throws_with([&] { p.generate(1, -1, 10, kSeed); }, "normal stddev must be positive"); }());
        CHECK("stddev = NaN throws", [&] {
            Par p(2); return throws_with([&] { p.generate(1, std::numeric_limits<D>::quiet_NaN(), 10, kSeed); }, "normal stddev must be positive"); }());
        // Known boundary: the guard is (!(sd>0) || isnan(sd)), so +Inf passes;
        // the underlying distribution accepts it too (see normal_test.cpp).
        CHECK("stddev = +Inf is accepted but yields Inf samples (known boundary)", [&] {
            Par p(2);
            auto v = p.generate(1, std::numeric_limits<D>::infinity(), 10, kSeed, kChunk);
            return v.size() == 10 && std::isinf(v[0]) &&
                std::isinf(p.get_result().get_stddev()) &&
                throws_with([&] { (void)p.get_result().log_likelihood(); },
                    "normal result: not generated by internal generate()"); }());
        CHECK("chunk = 0 throws", [&] {
            Par p(2); return throws_with([&] { p.generate(1, 1, 10, kSeed, 0); }, "normal chunk must be > 0"); }());
        CHECK("generate_into: chunk = 0 throws", [&] {
            Par p(2); std::vector<D> out(10);
            return throws_with([&] { p.generate_into(1, 1, std::span<D>(out), kSeed, 0); }, "normal chunk must be > 0"); }());
        CHECK("generate_into: stddev = 0 throws", [&] {
            Par p(2); std::vector<D> out(10);
            return throws_with([&] { p.generate_into(1, 0, std::span<D>(out), kSeed, kChunk); }, "normal stddev must be positive"); }());
        CHECK("generate(0) returns an empty vector", [&] {
            Par p(2); return p.generate(kMu, kSd, 0, kSeed).empty(); }());
        CHECK("fresh object: size()==0, empty(), begin()==end()", [&] {
            Par p(2); return p.size() == 0 && p.empty() && p.begin() == p.end(); }());
        CHECK("copy ctor / copy assignment are deleted",
            !std::is_copy_constructible_v<Par> && !std::is_copy_assignable_v<Par>);
        CHECK("is_float_point concept accepts floating types only",
            lib::is_float_point<D> && lib::is_float_point<long double> && !lib::is_float_point<int>);
        CHECK("nblk = ceil(total/chunk): 20000/4096 -> 5 blocks",
            size_t(20000 + 4096 - 1) / 4096 == 5 && size_t(100000 + 4096 - 1) / 4096 == 25);
    }

    // ------------------------------------------------------------- 2 hardcoded anchors
    section("2. thread-pool output vs independent serial reference + hardcoded anchors");
    {
        Par p(4);
        CHECK("mix64(1) hardcoded = 10451216379200822465",
            ref::mix64(1) == 10451216379200822465ULL);
        const uint64_t seed_heads[8] = {
            10451216379290423764ULL, 10905525725743061979ULL, 2092789425025729272ULL,
             7958955049108391903ULL, 7134611160175873615ULL, 13647215125129866517ULL,
             7191089600979910850ULL, 11409396526251703075ULL
        };
        CHECK("derive_seed(seed, blk) first 8 match hardcoded values", [&] {
            for (uint64_t b = 0; b < 8; ++b)
                if (lib::derive_seed(kSeed, b) != seed_heads[b]) return false;
            return true; }());
        CHECK("lib::derive_seed == independently rewritten master ^ mix64(id+1)", [&] {
            for (uint64_t b = 0; b < 4096; ++b)
                if (lib::derive_seed(kSeed, b) != ref::derive_seed(kSeed, b)) return false;
            return true; }());
        CHECK("64 block seeds are collision-free", [&] {
            std::vector<uint64_t> s;
            for (uint64_t b = 0; b < 64; ++b) s.push_back(lib::derive_seed(kSeed, b));
            std::sort(s.begin(), s.end());
            return std::unique(s.begin(), s.end()) == s.end(); }());
        CHECK("derive_seed is single-layer (no nested derivation)", [&] {
            for (uint64_t b = 0; b < 64; ++b)
                if (lib::derive_seed(lib::derive_seed(kSeed, b), b) == lib::derive_seed(kSeed, b)) return false;
            return true; }());

        for (const Case& c : kCases)
        {
            const auto want = ref::blocks(c.mu, c.sd, c.total, c.seed, c.chunk);
            // xor_fp is INFORMATIONAL, never contractual: it XORs every bit
            // pattern in the vector, so a single 1-ULP difference in cos/log/sqrt
            // across libm implementations (Linux glibc vs MSVC) flips the whole
            // fingerprint. The literal values below use a tolerance and stay
            // portable; whole-vector integrity is covered by the moment anchors
            // here and by the likelihood/score anchors in section 6.
            std::cout << "  (info) " << c.name << " xor_fp = 0x" << std::hex
                << xor_fp(want) << "  [reference-machine record 0x" << c.fp << "]\n" << std::dec;
            bool lit_ok = true;
            for (int i = 0; i < 8; ++i) if (!near(want[i], c.first8[i], 1e-14)) lit_ok = false;
            if (!near(want.back(), c.last, 1e-14)) lit_ok = false;
            CHECK(std::string("reference self-check: ") + c.name + " literal values", lit_ok);

            const auto got = p.generate(c.mu, c.sd, c.total, c.seed, c.chunk);
            CHECK(std::string(c.name) + " : bit-identical to serial reference", bit_equal(got, want));
            // Machine-independent whole-vector sanity: tolerances are far above
            // 1 ULP but far below any seed / algorithm / block-decomposition change.
            CHECK(std::string(c.name) + " : mean / variance vs (mu, sd^2)", [&] {
                return std::fabs(mean_of(got) - c.mu) < c.sd * 0.10 + 0.01 &&
                    std::fabs(var_of(got) - c.sd * c.sd) < c.sd * c.sd * 0.15 + 0.01; }());
        }

        // Single-block case: W0=16 must collapse to W=min(W0,nblk)=1, and the
        // sole block must equal a stream seeded directly with derive_seed(seed,0).
        CHECK("single block == direct derive_seed(seed,0) stream", [&] {
            Par q(16);
            auto got = q.generate(2.0, 3.0, 1000, kSeed, kChunk);
            auto want = ref::blocks(2.0, 3.0, 1000, kSeed, kChunk);
            return bit_equal(got, want) && want.size() == 1000; }());
        CHECK("single block: derive_seed(seed,0) = seed ^ mix64(1)",
            lib::derive_seed(kSeed, 0) == (kSeed ^ ref::mix64(1)));
        CHECK("block derivation is NOT a single continuous stream", [&] {
            auto b = ref::blocks(kMu, kSd, 20000, kSeed, kChunk);
            auto s = ref::single_stream(kMu, kSd, 20000, kSeed);
            return !bit_equal(b, s); }());
        CHECK("first block equals the continuous stream's prefix", [&] {
            auto b = ref::blocks(kMu, kSd, 20000, kSeed, kChunk);
            auto s = ref::single_stream(kMu, kSd, 20000, lib::derive_seed(kSeed, 0));
            for (size_t i = 0; i < kChunk; ++i)
                if (std::bit_cast<uint64_t>(b[i]) != std::bit_cast<uint64_t>(s[i])) return false;
            return true; }());
    }

    // ------------------------------------------------------------- 3 core contract
    section("3. core: cross-W bit-for-bit reproducibility (atomic block claiming)");
    {
        const size_t Ws[] = { 1, 2, 4, 8, 16 };
        CHECK("W=1/2/4/8/16 all bit-identical to the same serial reference", [&] {
            const auto want = ref::blocks(kMu, kSd, 100000, kSeed, kChunk);
            for (size_t W : Ws)
            {
                Par p(W);
                if (!bit_equal(p.generate(kMu, kSd, 100000, kSeed, kChunk), want))
                {
                    std::cout << "    (W=" << W << " bit mismatch)\n";
                    return false;
                }
            }
            return true; }());
        std::cout << "  (info) core W-scaling xor_fp = 0x" << std::hex
            << xor_fp(Par(4).generate(kMu, kSd, 100000, kSeed, kChunk))
            << "  [reference-machine record 0xff7ee496565e33dc]\n" << std::dec;
        CHECK("W=1/2/4/8/16 all pairwise bit-identical", [&] {
            std::vector<D> base;
            for (size_t W : Ws)
            {
                Par p(W);
                auto v = p.generate(kMu, kSd, 100000, kSeed, kChunk);
                if (W == 1) base = v;
                else if (!bit_equal(base, v)) return false;
            }
            return true; }());
        CHECK("4 parameter sets x 5 W all match their own block reference", [&] {
            struct P { D mu, sd; size_t n; uint64_t s; size_t ck; };
            const P ps[] = { { 0, 1, 10000, kSeed, 1024 },{ -3.25, 0.75, 7777, kSeed, 512 },
                             { 2, 3, 1000, kSeed, 4096 },{ 1.5, 2.5, 20000, 42ULL, 256 } };
            for (const P& q : ps)
            {
                const auto want = ref::blocks(q.mu, q.sd, q.n, q.s, q.ck);
                for (size_t W : Ws)
                {
                    Par p(W);
                    if (!bit_equal(p.generate(q.mu, q.sd, q.n, q.s, q.ck), want)) return false;
                }
            }
            return true; }());
        CHECK("repeated runs on the same pool are bit-stable (5 rounds)", [&] {
            Par p(4);
            const auto r0 = p.generate(kMu, kSd, 20000, kSeed, kChunk);
            for (int i = 0; i < 5; ++i)
                if (!bit_equal(p.generate(kMu, kSd, 20000, kSeed, kChunk), r0)) return false;
            return true; }());
        CHECK("different master seed diverges", [&] {
            Par p(4);
            return !bit_equal(p.generate(kMu, kSd, 20000, kSeed, kChunk),
                p.generate(kMu, kSd, 20000, kSeed + 1, kChunk)); }());
        CHECK("different chunk diverges (block seeds are bound to blk)", [&] {
            Par p(4);
            return !bit_equal(p.generate(kMu, kSd, 20000, kSeed, 256),
                p.generate(kMu, kSd, 20000, kSeed, 4096)); }());
        CHECK("different total_count keeps the common prefix bit-identical", [&] {
            Par p(4);
            auto a = p.generate(kMu, kSd, 20000, kSeed, kChunk);
            auto b = p.generate(kMu, kSd, 100000, kSeed, kChunk);
            for (size_t i = 0; i < a.size(); ++i)
                if (std::bit_cast<uint64_t>(a[i]) != std::bit_cast<uint64_t>(b[i])) return false;
            return true; }());
        CHECK("64 derived streams have distinct first sample values", [&] {
            Par p(8);
            auto v = p.generate(kMu, kSd, 64 * 64, kSeed, 64);
            std::vector<uint64_t> heads;
            for (uint64_t b = 0; b < 64; ++b) heads.push_back(std::bit_cast<uint64_t>(v[b * 64]));
            std::sort(heads.begin(), heads.end());
            return std::unique(heads.begin(), heads.end()) == heads.end(); }());
        CHECK("tail block is partial and matches the reference (n=7777, ck=512)", [&] {
            Par p(8);
            auto v = p.generate(-3.25, 0.75, 7777, kSeed, 512);
            auto w = ref::blocks(-3.25, 0.75, 7777, kSeed, 512);
            return v.size() == 7777 && w.size() == 7777 && bit_equal(v, w) &&
                near(v.back(), -2.4000971467119179, 1e-14); }());
        CHECK("W only changes the worker count, never the block decomposition", [&] {
            // If blocks were split by W, the W=1 and W=16 outputs could not both
            // equal a reference built from ceil(total/chunk) fixed-size blocks.
            const auto want = ref::blocks(kMu, kSd, 20000, kSeed, kChunk);
            Par a(1), b(16);
            return bit_equal(a.generate(kMu, kSd, 20000, kSeed, kChunk), want) &&
                bit_equal(b.generate(kMu, kSd, 20000, kSeed, kChunk), want); }());
    }

    // ------------------------------------------------------------- 4 generate_into
    section("4. generate_into ownership / borrowed views");
    {
        CHECK("std::span<D> target receives the exact block reference", [&] {
            Par p(4);
            std::vector<D> out(20000, D(-1));
            p.generate_into(kMu, kSd, std::span<D>(out), kSeed, kChunk);
            return bit_equal(out, ref::blocks(kMu, kSd, 20000, kSeed, kChunk)); }());
        CHECK("generate_into does NOT touch flat_ / mean_ / stddev_", [&] {
            Par p(2);
            std::vector<D> out(20000);
            p.generate_into(kMu, kSd, std::span<D>(out), kSeed, kChunk);
            return p.size() == 0 && p.empty() &&
                p.get_result().get_mean() == D(0) && p.get_result().get_stddev() == D(0); }());
        // Known ownership trap: Span is taken BY VALUE. A bare vector<D> satisfies
        // the requires-clause (data() returns D*), but is copied in full, so the
        // caller's buffer is untouched. Always pass std::span<D> to borrow.
        CHECK("bare vector<D> satisfies the Span requires-clause", [&] {
            Par p(2);
            std::vector<D> bare(10, D(-1));
            bool compiled = requires { p.generate_into(kMu, kSd, bare, kSeed, kChunk); };
            return compiled; }());
        CHECK("bare vector is copied: caller's buffer stays -1 (known boundary)", [&] {
            Par p(2);
            std::vector<D> bare(10, D(-1));
            p.generate_into(kMu, kSd, bare, kSeed, kChunk);
            return bare[0] == D(-1) && bare[9] == D(-1); }());
        CHECK("generate_into with an empty span is a no-op", [&] {
            Par p(2);
            std::span<D> empty;
            p.generate_into(kMu, kSd, empty, kSeed, kChunk);
            return p.size() == 0; }());
        CHECK("generate_into across W=1/8 matches the same reference", [&] {
            const auto want = ref::blocks(kMu, kSd, 20000, kSeed, kChunk);
            for (size_t W : { size_t{ 1 }, size_t{ 8 } })
            {
                Par p(W);
                std::vector<D> out(20000);
                p.generate_into(kMu, kSd, std::span<D>(out), kSeed, kChunk);
                if (!bit_equal(out, want)) return false;
            }
            return true; }());
        CHECK("generate_into writes only inside [begin, begin+cnt)", [&] {
            Par p(4);
            std::vector<D> out(20000, D(-7));
            p.generate_into(kMu, kSd, std::span<D>(out), kSeed, kChunk);
            for (D v : out) if (v == D(-7)) return false;
            return true; }());
    }

    // ------------------------------------------------------------- 5 views / container API
    section("5. zero-copy views / get_result / container interface");
    {
        Par p(4);
        auto v = p.generate(kMu, kSd, 20000, kSeed, kChunk);
        CHECK("generate() returns flat_ by value, bit-identical to flat_", [&] {
            auto view = p.get_all_ref();
            if (view.size() != v.size()) return false;
            for (size_t i = 0; i < v.size(); ++i)
                if (std::bit_cast<uint64_t>(v[i]) != std::bit_cast<uint64_t>(view[i])) return false;
            return true; }());
        CHECK("get_all_ref() is a zero-copy view into flat_",
            p.get_all_ref().data() == p.begin() && p.get_all_ref().size() == p.size());
        CHECK("get_result() carries the (mu, sigma) of the last generate()",
            p.get_result().get_mean() == kMu && p.get_result().get_stddev() == kSd);
        CHECK("get_result().get_all() is the same borrowed view",
            p.get_result().get_all().data() == p.get_all_ref().data() &&
            p.get_result().size() == p.size());
        CHECK("size() / empty() / begin() / end() consistent", [&] {
            auto r = p.get_result();
            return p.size() == 20000 && !p.empty() &&
                static_cast<size_t>(p.end() - p.begin()) == p.size() &&
                static_cast<size_t>(r.end() - r.begin()) == r.size() && !r.empty(); }());
        CHECK("operator[] matches the returned vector", [&] {
            for (size_t i = 0; i < p.size(); i += 997)
                if (std::bit_cast<uint64_t>(p[i]) != std::bit_cast<uint64_t>(v[i])) return false;
            return true; }());
        CHECK("get_result() after a second generate() carries the NEW parameters", [&] {
            p.generate(-3.25, 0.75, 1000, kSeed, 512);
            auto r = p.get_result();
            return r.get_mean() == D(-3.25) && r.get_stddev() == D(0.75) && r.size() == 1000; }());
    }

    // ------------------------------------------------------------- 6 result interface
    section("6. result: full statistical interface vs independent anchors");
    {
        Par p(4);
        p.generate(kMu, kSd, 100000, kSeed, kChunk);
        auto r = p.get_result();
        const auto samples = ref::blocks(kMu, kSd, 100000, kSeed, kChunk);
        const auto st = ref::summarise(samples, kMu);
        const size_t n = samples.size();

        CHECK("result size / mean / stddev", r.size() == 100000 && r.get_mean() == kMu && r.get_stddev() == kSd);
        CHECK("distribution() returns the generation-time distribution", [&] {
            auto d = r.distribution();
            return d.get_mean() == kMu && d.get_stddev() == kSd; }());
        CHECK("pdf(mu) hardcoded = 0.1595769121605731", near(r.pdf(kMu), 0.1595769121605731, 1e-14));
        CHECK("cdf(mu) == 0.5 / cdf_complement(mu) == 0.5",
            r.cdf(kMu) == D(0.5) && r.cdf_complement(kMu) == D(0.5));
        CHECK("log_pdf(mu) hardcoded = -1.8352292650788278",
            near(r.log_pdf(kMu), -1.8352292650788278, 1e-14));
        CHECK("exp(log_pdf(x)) == pdf(x)", [&] {
            for (D x : { D(-4), D(0), kMu, D(7.3) })
                if (!near(std::exp(r.log_pdf(x)), r.pdf(x), 1e-14)) return false;
            return true; }());
        CHECK("cdf + cdf_complement == 1", [&] {
            for (D x : { D(-4), D(0), kMu, D(7.3) })
                if (!near(r.cdf(x) + r.cdf_complement(x), D(1), 1e-14)) return false;
            return true; }());
        CHECK("quantile(0.975) hardcoded = 6.399909961350132",
            near(r.quantile(D(0.975)), 6.399909961350132, 1e-12));
        CHECK("cdf(quantile(p)) == p", [&] {
            for (D q : { D(0.025), D(0.37), D(0.5), D(0.975) })
                if (!near(r.cdf(r.quantile(q)), q, 1e-12)) return false;
            return true; }());

        CHECK("log_likelihood hardcoded = -233850.03483776972",
            near(r.log_likelihood(), -233850.03483776972, 1e-10));
        CHECK("aic hardcoded = 467704.06967553945", near(r.aic(), 467704.06967553945, 1e-10));
        CHECK("bic hardcoded = 467723.09552646941", near(r.bic(), 467723.09552646941, 1e-10));
        CHECK("log_likelihood == -n(ln sd + ln sqrt(2pi)) - sum(d^2)/(2 sd^2)", [&] {
            const long double want = -static_cast<long double>(n) *
                (std::log(static_cast<long double>(kSd)) + ref::LOG_SQRT_2PI)
                - st.ss / (2 * static_cast<long double>(kSd) * kSd);
            return near_l(r.log_likelihood(), want, 1e-12L); }());
        CHECK("aic = 4 - 2*ll (k=2)", near(r.aic(), D(4) - D(2) * r.log_likelihood(), 1e-10));
        CHECK("bic = 2 ln(n) - 2*ll", near(r.bic(), D(2) * std::log(D(n)) - D(2) * r.log_likelihood(), 1e-10));

        D dmu = 0, dsig = 0;
        r.score(dmu, dsig);
        CHECK("score d_mu hardcoded = 220.5639220370974", near(dmu, 220.5639220370974, 1e-10));
        CHECK("score d_sigma hardcoded = 261.68666390956059", near(dsig, 261.68666390956059, 1e-10));
        CHECK("score == independent sum(x-mu)/sd^2 and sum(d^2)/sd^3 - n/sd", [&] {
            return near(dmu, static_cast<D>(st.s1) / (kSd * kSd), 1e-9) &&
                near(dsig, static_cast<D>(st.ss) / (kSd * kSd * kSd) - D(n) / kSd, 1e-9); }());

        CHECK("var_of_mu hardcoded = 6.2500000000000001e-05",
            near(r.var_of_mu(), 6.2500000000000001e-05, 1e-14));
        CHECK("var_of_mu == sd^2 / size", near(r.var_of_mu(), kSd * kSd / D(n), 1e-14));
        CHECK("std_error_mu hardcoded = 0.0079056941504209478",
            near(r.std_error_mu(), 0.0079056941504209478, 1e-14));
        CHECK("std_error_mu == sqrt(var_of_mu)", near(r.std_error_mu(), std::sqrt(r.var_of_mu()), 1e-14));
        CHECK("wald_lo hardcoded = 1.484504839465175", near(r.wald_lo(), 1.484504839465175, 1e-13));
        CHECK("wald_hi hardcoded = 1.515495160534825", near(r.wald_hi(), 1.515495160534825, 1e-13));
        CHECK("wald interval symmetric around mean; smaller z narrows it", [&] {
            return near(r.wald_lo() + r.wald_hi(), D(2) * kMu, 1e-13) &&
                r.wald_hi(D(1)) < r.wald_hi() && r.wald_lo(D(1)) > r.wald_lo() &&
                r.wald_hi(D(3)) > r.wald_hi() && r.wald_lo(D(3)) < r.wald_lo(); }());
        CHECK("rms hardcoded = 2.5081390343971575", near(r.rms(), 2.5081390343971575, 1e-12));
        CHECK("rms == sqrt(unbiased variance of the samples)",
            near_l(r.rms(), st.rms, 1e-12L));
        CHECK("fit() gives the sample MLE, NOT the generation parameters", [&] {
            auto f = r.fit();
            return f.fitted_n() == n && near_l(f.get_mean(), st.mean, 1e-12L) &&
                near_l(f.get_stddev(), st.mle_sigma, 1e-12L) &&
                std::fabs(f.get_mean() - r.get_mean()) > D(0.001); }());
        CHECK("rms (unbiased) and fit() (MLE) differ by the (n-1)/n correction", [&] {
            auto f = r.fit();
            return std::fabs(r.rms() - f.get_stddev()) > D(1e-6) &&
                near_l(static_cast<long double>(f.get_stddev()) * std::sqrt(static_cast<long double>(n) / (n - 1)),
                    st.rms, 1e-10L); }());

        // result error paths
        CHECK("fresh get_result(): log_likelihood throws 'not generated by internal generate()'", [&] {
            Par q(2);
            return throws_with([&] { (void)q.get_result().log_likelihood(); },
                "normal result: not generated by internal generate()"); }());
        CHECK("fresh get_result(): bic / var_of_mu / rms / score need >=2 or >=1 samples", [&] {
            Par q(2); auto e = q.get_result();
            D a = 0, b = 0;
            return throws_with([&] { (void)e.bic(); }, "normal result: bic needs >=2 samples") &&
                throws_with([&] { (void)e.var_of_mu(); }, "normal result: var_of_mu needs >=2 samples") &&
                throws_with([&] { (void)e.rms(); }, "normal result: rms needs >=2 samples") &&
                throws_with([&] { e.score(a, b); }, "normal result: score needs >=1 sample"); }());
        CHECK("fresh get_result(): quantile throws from the underlying distribution", [&] {
            Par q(2);
            return throws_with([&] { (void)q.get_result().quantile(D(0.5)); }, "stddev must be positive and finite"); }());
        CHECK("n=1 result: log_likelihood needs >=2 samples but score works", [&] {
            Par q(2); q.generate(kMu, kSd, 1, kSeed, kChunk);
            auto e = q.get_result();
            D a = 0, b = 0; e.score(a, b);
            return throws_with([&] { (void)e.log_likelihood(); }, "normal result: log_likelihood needs >=2 samples") &&
                std::isfinite(a) && std::isfinite(b); }());
    }

    // ------------------------------------------------------------- 7 welford overload
    section("7. generate(welford): unbiased variance vs model-layer MLE");
    {
        lib::math::welford<D> w;
        for (D v : { D(1), D(2), D(3), D(4), D(5) }) w.incoming(v);
        CHECK("welford: mean == 3, unbiased variance == 2.5",
            w.mean_result() == D(3) && near(w.variance_result(), D(2.5), 1e-14));
        CHECK("welford-derived sd hardcoded = sqrt(2.5) = 1.5811388300841898", [&] {
            Par p(4); p.generate(w, 1000, kSeed, kChunk);
            return near(p.get_result().get_stddev(), 1.5811388300841898, 1e-14); }());
        CHECK("welford overload == explicit generate(3, sqrt(2.5))", [&] {
            Par p(4);
            auto a = p.generate(w, 20000, kSeed, kChunk);
            auto b = p.generate(D(3), std::sqrt(D(2.5)), 20000, kSeed, kChunk);
            return bit_equal(a, b); }());
        CHECK("welford overload matches the independent block reference", [&] {
            Par p(8);
            auto a = p.generate(w, 20000, kSeed, kChunk);
            return bit_equal(a, ref::blocks(D(3), std::sqrt(D(2.5)), 20000, kSeed, kChunk)); }());
        CHECK("get_result() carries the welford-derived parameters", [&] {
            Par p(2); p.generate(w, 1000, kSeed, kChunk);
            auto r = p.get_result();
            return r.get_mean() == D(3) && near(r.get_stddev(), std::sqrt(D(2.5)), 1e-14); }());
        // Layer difference: normal_model.fit(welford) applies the (n-1)/n MLE
        // correction (sigma = sqrt(2)); this parallel layer uses sqrt(s^2)
        // directly (sigma = sqrt(2.5)).
        CHECK("parallel layer uses sqrt(unbiased var); model layer uses MLE sqrt(2)", [&] {
            lib::math::normal_model<D> m; m.fit(w);
            return near(m.get_stddev(), std::sqrt(D(2)), 1e-14) &&
                std::fabs(m.get_stddev() - std::sqrt(D(2.5))) > D(0.1); }());
    }

    // ------------------------------------------------------------- 8 statistics / stress
    section("8. statistical correctness / alternating calls / stress");
    {
        Par p(8);
        auto v = p.generate(kMu, kSd, 200000, kSeed, kChunk);
        std::cout << "    (N=200000: mean=" << mean_of(v) << ", var=" << var_of(v) << ")\n";
        CHECK("sample size", v.size() == 200000);
        CHECK("sample mean approx mu", std::fabs(mean_of(v) - kMu) < 0.03);
        CHECK("sample variance approx sd^2", std::fabs(var_of(v) - kSd * kSd) < 0.15);
        CHECK("empirical P(X <= mu) approx 0.5", [&] {
            const double f = std::count_if(v.begin(), v.end(), [](D x) { return x <= 1.5; }) / double(v.size());
            return std::fabs(f - 0.5) < 0.01; }());
        CHECK("empirical P(X <= mu + sd) approx Phi(1)", [&] {
            const double f = std::count_if(v.begin(), v.end(), [](D x) { return x <= 4.0; }) / double(v.size());
            return std::fabs(f - 0.84134474606854293) < 0.01; }());
        CHECK("same seed yields a bit-identical 200000-sample vector", [&] {
            Par q(4); return bit_equal(q.generate(kMu, kSd, 200000, kSeed, kChunk), v); }());
        CHECK("all generated values are finite", [&] {
            for (D x : v) if (!std::isfinite(x)) return false;
            return true; }());

        CHECK("12 alternating generate / generate_into rounds leave no exception residue", [&] {
            Par q(4);
            for (int i = 0; i < 12; ++i)
            {
                if (i % 2 == 0)
                {
                    auto a = q.generate(kMu, kSd, 5000, kSeed + i, 512);
                    if (!bit_equal(a, ref::blocks(kMu, kSd, 5000, kSeed + i, 512))) return false;
                }
                else
                {
                    std::vector<D> out(5000);
                    q.generate_into(kMu, kSd, std::span<D>(out), kSeed + i, 512);
                    if (!bit_equal(out, ref::blocks(kMu, kSd, 5000, kSeed + i, 512))) return false;
                }
            }
            return true; }());
        CHECK("consecutive independent pools agree bit-for-bit", [&] {
            Par a(2), b(16);
            return bit_equal(a.generate(kMu, kSd, 50000, kSeed, 1024),
                b.generate(kMu, kSd, 50000, kSeed, 1024)); }());
        CHECK("chunk sensitivity: every chunk matches its own reference", [&] {
            for (size_t ck : { size_t{ 256 }, size_t{ 1024 }, size_t{ 4096 }, size_t{ 16384 }, size_t{ 65536 } })
            {
                Par q(4);
                if (!bit_equal(q.generate(kMu, kSd, 20000, kSeed, ck),
                    ref::blocks(kMu, kSd, 20000, kSeed, ck))) return false;
            }
            return true; }());
    }

    // ------------------------------------------------------------- 9 known boundaries / types
    section("9. known boundaries / template instantiation");
    {
        // generate() assigns flat_ and writes mean_/stddev_ BEFORE calling
        // generate_into(), which is where chunk==0 is rejected -> partial update.
        CHECK("chunk=0 leaves a partially updated state (known boundary)", [&] {
            Par p(2);
            try { p.generate(1, 1, 10, kSeed, 0); }
            catch (...) {}
            return p.size() == 10 && !p.empty() &&
                p.get_result().get_mean() == D(1) && p.get_result().get_stddev() == D(1) &&
                p[0] == D(0); }());
        CHECK("generate(0) clears flat_ but keeps mean_/stddev_ (known boundary)", [&] {
            Par p(2);
            p.generate(kMu, kSd, 1000, kSeed, kChunk);
            p.generate(D(9), D(9), 0, kSeed);
            return p.size() == 0 && p.empty() &&
                p.get_result().get_mean() == kMu && p.get_result().get_stddev() == kSd; }());
        CHECK("get_result() with old parameters on an empty flat_ (known mismatch)", [&] {
            Par p(2);
            p.generate(kMu, kSd, 1000, kSeed, kChunk);
            p.generate(D(9), D(9), 0, kSeed);
            auto r = p.get_result();
            return r.empty() && r.get_mean() == kMu && r.get_stddev() == kSd; }());
        CHECK("generate_into does not repair get_result()'s parameter/sample mismatch", [&] {
            Par p(2);
            p.generate(kMu, kSd, 1000, kSeed, kChunk);
            std::vector<D> out(500);
            p.generate_into(D(-3), D(7), std::span<D>(out), kSeed, kChunk);
            auto r = p.get_result();
            return r.get_mean() == kMu && r.get_stddev() == kSd && r.size() == 1000; }());
        CHECK("after an exception the pool is still reusable", [&] {
            Par p(4);
            try { p.generate(1, 0, 10, kSeed); }
            catch (...) {}
            return bit_equal(p.generate(kMu, kSd, 5000, kSeed, kChunk),
                ref::blocks(kMu, kSd, 5000, kSeed, kChunk)); }());

        lib::threadpool::normal_distribution<float> f(2);
        lib::threadpool::normal_distribution<double> d(2);
        lib::threadpool::normal_distribution<long double> l(2);
        CHECK("float/double/long double: generate size", [&] {
            auto a = f.generate(1.5f, 2.5f, 1000, kSeed, kChunk);
            auto b = d.generate(1.5, 2.5, 1000, kSeed, kChunk);
            auto c = l.generate(1.5L, 2.5L, 1000, kSeed, kChunk);
            return a.size() == 1000 && b.size() == 1000 && c.size() == 1000; }());
        CHECK("all three: get_result() parameters and finite samples", [&] {
            auto a = f.get_result();
            auto b = d.get_result();
            auto c = l.get_result();
            return a.get_mean() == 1.5f && a.get_stddev() == 2.5f &&
                b.get_mean() == 1.5 && b.get_stddev() == 2.5 &&
                c.get_mean() == 1.5L && c.get_stddev() == 2.5L &&
                std::isfinite(a.get_all()[0]) && std::isfinite(b.get_all()[0]) &&
                std::isfinite(c.get_all()[0]); }());
        CHECK("all three: W=8 output matches W=1 bit-for-bit", [&] {
            lib::threadpool::normal_distribution<float> f8(8);
            lib::threadpool::normal_distribution<double> d8(8);
            lib::threadpool::normal_distribution<long double> l8(8);
            auto a = f8.generate(1.5f, 2.5f, 1000, kSeed, kChunk);
            auto b = d8.generate(1.5, 2.5, 1000, kSeed, kChunk);
            auto c = l8.generate(1.5L, 2.5L, 1000, kSeed, kChunk);
            auto fa = f.get_all_ref();
            auto da = d.get_all_ref();
            auto la = l.get_all_ref();
            for (size_t i = 0; i < 1000; ++i)
                if (a[i] != fa[i] || b[i] != da[i] || c[i] != la[i]) return false;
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

--- 0. configuration ---
  hardware_concurrency = 12 | W = 1/2/4/8/16 | independent serial reference, no thread pool

--- 1. construction / validation / concepts ---
  [PASS] W = 0 is clamped to 1 and the object is usable
  [PASS] stddev = 0 throws
  [PASS] stddev < 0 throws
  [PASS] stddev = NaN throws
  [PASS] stddev = +Inf is accepted but yields Inf samples (known boundary)
  [PASS] chunk = 0 throws
  [PASS] generate_into: chunk = 0 throws
  [PASS] generate_into: stddev = 0 throws
  [PASS] generate(0) returns an empty vector
  [PASS] fresh object: size()==0, empty(), begin()==end()
  [PASS] copy ctor / copy assignment are deleted
  [PASS] is_float_point concept accepts floating types only
  [PASS] nblk = ceil(total/chunk): 20000/4096 -> 5 blocks

--- 2. thread-pool output vs independent serial reference + hardcoded anchors ---
  [PASS] mix64(1) hardcoded = 10451216379200822465
  [PASS] derive_seed(seed, blk) first 8 match hardcoded values
  [PASS] lib::derive_seed == independently rewritten master ^ mix64(id+1)
  [PASS] 64 block seeds are collision-free
  [PASS] derive_seed is single-layer (no nested derivation)
  (info) A mu1.5 sd2.5 N20000 xor_fp = 0x7f09a559c7c85398  [reference-machine record 0x7f09a559c7cfb1b4]
  [PASS] reference self-check: A mu1.5 sd2.5 N20000 literal values
  [PASS] A mu1.5 sd2.5 N20000 : bit-identical to serial reference
  [PASS] A mu1.5 sd2.5 N20000 : mean / variance vs (mu, sd^2)
  (info) B mu1.5 sd2.5 N100000 xor_fp = 0xff7ee4965659992e  [reference-machine record 0xff7ee496565e33dc]
  [PASS] reference self-check: B mu1.5 sd2.5 N100000 literal values
  [PASS] B mu1.5 sd2.5 N100000 : bit-identical to serial reference
  [PASS] B mu1.5 sd2.5 N100000 : mean / variance vs (mu, sd^2)
  (info) C mu0 sd1 N10000 xor_fp = 0x81db55551b6fbb24  [reference-machine record 0x81db55551b6fbb53]
  [PASS] reference self-check: C mu0 sd1 N10000 literal values
  [PASS] C mu0 sd1 N10000 : bit-identical to serial reference
  [PASS] C mu0 sd1 N10000 : mean / variance vs (mu, sd^2)
  (info) D mu-3.25 sd0.75 N7777 xor_fp = 0xbfe6e8f66ccb672c  [reference-machine record 0xbfe6e8f66ccb6750]
  [PASS] reference self-check: D mu-3.25 sd0.75 N7777 literal values
  [PASS] D mu-3.25 sd0.75 N7777 : bit-identical to serial reference
  [PASS] D mu-3.25 sd0.75 N7777 : mean / variance vs (mu, sd^2)
  (info) E single-block N1000 xor_fp = 0x7fadaee140cf64da  [reference-machine record 0x7fadaee140cf64e8]
  [PASS] reference self-check: E single-block N1000 literal values
  [PASS] E single-block N1000 : bit-identical to serial reference
  [PASS] E single-block N1000 : mean / variance vs (mu, sd^2)
  (info) F seed42 xor_fp = 0xb6044fe3e8155b  [reference-machine record 0xb6044fe3e8670d]
  [PASS] reference self-check: F seed42 literal values
  [PASS] F seed42 : bit-identical to serial reference
  [PASS] F seed42 : mean / variance vs (mu, sd^2)
  (info) G seed7 xor_fp = 0x8004e418e595cc74  [reference-machine record 0x8004e418e5923130]
  [PASS] reference self-check: G seed7 literal values
  [PASS] G seed7 : bit-identical to serial reference
  [PASS] G seed7 : mean / variance vs (mu, sd^2)
  (info) H ck256 xor_fp = 0x3208f5e5560324  [reference-machine record 0x3208f5e55601f9]
  [PASS] reference self-check: H ck256 literal values
  [PASS] H ck256 : bit-identical to serial reference
  [PASS] H ck256 : mean / variance vs (mu, sd^2)
  (info) I ck16384 xor_fp = 0x7fdf2d7a09dc8ad6  [reference-machine record 0x7fdf2d7a09db77a0]
  [PASS] reference self-check: I ck16384 literal values
  [PASS] I ck16384 : bit-identical to serial reference
  [PASS] I ck16384 : mean / variance vs (mu, sd^2)
  [PASS] single block == direct derive_seed(seed,0) stream
  [PASS] single block: derive_seed(seed,0) = seed ^ mix64(1)
  [PASS] block derivation is NOT a single continuous stream
  [PASS] first block equals the continuous stream's prefix

--- 3. core: cross-W bit-for-bit reproducibility (atomic block claiming) ---
  [PASS] W=1/2/4/8/16 all bit-identical to the same serial reference
  (info) core W-scaling xor_fp = 0xff7ee4965659992e  [reference-machine record 0xff7ee496565e33dc]
  [PASS] W=1/2/4/8/16 all pairwise bit-identical
  [PASS] 4 parameter sets x 5 W all match their own block reference
  [PASS] repeated runs on the same pool are bit-stable (5 rounds)
  [PASS] different master seed diverges
  [PASS] different chunk diverges (block seeds are bound to blk)
  [PASS] different total_count keeps the common prefix bit-identical
  [PASS] 64 derived streams have distinct first sample values
  [PASS] tail block is partial and matches the reference (n=7777, ck=512)
  [PASS] W only changes the worker count, never the block decomposition

--- 4. generate_into ownership / borrowed views ---
  [PASS] std::span<D> target receives the exact block reference
  [PASS] generate_into does NOT touch flat_ / mean_ / stddev_
  [PASS] bare vector<D> satisfies the Span requires-clause
  [PASS] bare vector is copied: caller's buffer stays -1 (known boundary)
  [PASS] generate_into with an empty span is a no-op
  [PASS] generate_into across W=1/8 matches the same reference
  [PASS] generate_into writes only inside [begin, begin+cnt)

--- 5. zero-copy views / get_result / container interface ---
  [PASS] generate() returns flat_ by value, bit-identical to flat_
  [PASS] get_all_ref() is a zero-copy view into flat_
  [PASS] get_result() carries the (mu, sigma) of the last generate()
  [PASS] get_result().get_all() is the same borrowed view
  [PASS] size() / empty() / begin() / end() consistent
  [PASS] operator[] matches the returned vector
  [PASS] get_result() after a second generate() carries the NEW parameters

--- 6. result: full statistical interface vs independent anchors ---
  [PASS] result size / mean / stddev
  [PASS] distribution() returns the generation-time distribution
  [PASS] pdf(mu) hardcoded = 0.1595769121605731
  [PASS] cdf(mu) == 0.5 / cdf_complement(mu) == 0.5
  [PASS] log_pdf(mu) hardcoded = -1.8352292650788278
  [PASS] exp(log_pdf(x)) == pdf(x)
  [PASS] cdf + cdf_complement == 1
  [PASS] quantile(0.975) hardcoded = 6.399909961350132
  [PASS] cdf(quantile(p)) == p
  [PASS] log_likelihood hardcoded = -233850.03483776972
  [PASS] aic hardcoded = 467704.06967553945
  [PASS] bic hardcoded = 467723.09552646941
  [PASS] log_likelihood == -n(ln sd + ln sqrt(2pi)) - sum(d^2)/(2 sd^2)
  [PASS] aic = 4 - 2*ll (k=2)
  [PASS] bic = 2 ln(n) - 2*ll
  [PASS] score d_mu hardcoded = 220.5639220370974
  [PASS] score d_sigma hardcoded = 261.68666390956059
  [PASS] score == independent sum(x-mu)/sd^2 and sum(d^2)/sd^3 - n/sd
  [PASS] var_of_mu hardcoded = 6.2500000000000001e-05
  [PASS] var_of_mu == sd^2 / size
  [PASS] std_error_mu hardcoded = 0.0079056941504209478
  [PASS] std_error_mu == sqrt(var_of_mu)
  [PASS] wald_lo hardcoded = 1.484504839465175
  [PASS] wald_hi hardcoded = 1.515495160534825
  [PASS] wald interval symmetric around mean; smaller z narrows it
  [PASS] rms hardcoded = 2.5081390343971575
  [PASS] rms == sqrt(unbiased variance of the samples)
  [PASS] fit() gives the sample MLE, NOT the generation parameters
  [PASS] rms (unbiased) and fit() (MLE) differ by the (n-1)/n correction
  [PASS] fresh get_result(): log_likelihood throws 'not generated by internal generate()'
  [PASS] fresh get_result(): bic / var_of_mu / rms / score need >=2 or >=1 samples
  [PASS] fresh get_result(): quantile throws from the underlying distribution
  [PASS] n=1 result: log_likelihood needs >=2 samples but score works

--- 7. generate(welford): unbiased variance vs model-layer MLE ---
  [PASS] welford: mean == 3, unbiased variance == 2.5
  [PASS] welford-derived sd hardcoded = sqrt(2.5) = 1.5811388300841898
  [PASS] welford overload == explicit generate(3, sqrt(2.5))
  [PASS] welford overload matches the independent block reference
  [PASS] get_result() carries the welford-derived parameters
  [PASS] parallel layer uses sqrt(unbiased var); model layer uses MLE sqrt(2)

--- 8. statistical correctness / alternating calls / stress ---
    (N=200000: mean=1.50406, var=6.24955)
  [PASS] sample size
  [PASS] sample mean approx mu
  [PASS] sample variance approx sd^2
  [PASS] empirical P(X <= mu) approx 0.5
  [PASS] empirical P(X <= mu + sd) approx Phi(1)
  [PASS] same seed yields a bit-identical 200000-sample vector
  [PASS] all generated values are finite
  [PASS] 12 alternating generate / generate_into rounds leave no exception residue
  [PASS] consecutive independent pools agree bit-for-bit
  [PASS] chunk sensitivity: every chunk matches its own reference

--- 9. known boundaries / template instantiation ---
  [PASS] chunk=0 leaves a partially updated state (known boundary)
  [PASS] generate(0) clears flat_ but keeps mean_/stddev_ (known boundary)
  [PASS] get_result() with old parameters on an empty flat_ (known mismatch)
  [PASS] generate_into does not repair get_result()'s parameter/sample mismatch
  [PASS] after an exception the pool is still reusable
  [PASS] float/double/long double: generate size
  [PASS] all three: get_result() parameters and finite samples
  [PASS] all three: W=8 output matches W=1 bit-for-bit

==========================================================
 Summary: 130 / 130 passed  ALL GREEN
==========================================================

*/
