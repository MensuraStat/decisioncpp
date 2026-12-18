#include "stat/xoshiro256pp.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <span>
#include <string>
#include <thread>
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

// -----------------------------------------------------------------------------
// Independent reference implementation of SplitMix64 seeding + xoshiro256pp.
// Deliberately written from the algorithm spec, not from the library, so it acts
// as an external anchor for "seed -> state -> stream".
// -----------------------------------------------------------------------------
namespace ref
{
    constexpr uint64_t GOLDEN = 0x9e3779b97f4a7c15ULL;

    inline uint64_t rotl(uint64_t x, int k) noexcept { return (x << k) | (x >> (64 - k)); }

    inline uint64_t mix64(uint64_t x) noexcept
    {
        x += GOLDEN;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        return x ^ (x >> 31);
    }

    inline uint64_t derive_seed(uint64_t master, uint64_t id) noexcept { return master ^ mix64(id + 1); }

    struct state { uint64_t s[4]; };

    inline state init(uint64_t z) noexcept
    {
        state st{};
        uint64_t w = z;
        for (int i = 0; i < 4; ++i)
        {
            w += GOLDEN;
            uint64_t t = w;
            t = (t ^ (t >> 30)) * 0xbf58476d1ce4e5b9ULL;
            t = (t ^ (t >> 27)) * 0x94d049bb133111ebULL;
            st.s[i] = t ^ (t >> 31);
        }
        if ((st.s[0] | st.s[1] | st.s[2] | st.s[3]) == 0) st.s[0] = 1;
        return st;
    }

    inline uint64_t next(state& st) noexcept
    {
        uint64_t* s = st.s;
        const uint64_t result = rotl(s[0] + s[3], 23) + s[0];
        const uint64_t t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = rotl(s[3], 45);
        return result;
    }
}

// Hard-coded anchors for seed = 777 (computed once from the algorithm spec).
static const uint64_t kFirst8[8] = {
    2066146677187504009ULL, 6759878664999814329ULL,
    16424726015236065913ULL, 18244198480441598654ULL,
    8194254421694452376ULL, 5499412818764421531ULL,
    17273664922212256331ULL, 12271725194930375112ULL
};
static const uint64_t kStateInit777 = 8779521957703021134ULL;
static const uint64_t kStateAfterOne = 11588921111143331949ULL;
static const uint64_t kMix64of8 = 11409396526365357622ULL;
static const uint64_t kDerive12345id7 = 11409396526365345295ULL;

// =============================================================================
int main()
{
    section("1. lib::seed() entropy source");
    {
        bool nonzero = true;
        std::vector<uint64_t> v;
        for (int i = 0; i < 1000; ++i) { uint64_t s = lib::seed(); if (!s) nonzero = false; v.push_back(s); }
        CHECK("seed() never returns 0", nonzero);
        auto sorted = v; std::sort(sorted.begin(), sorted.end());
        CHECK("1000 consecutive calls are distinct", std::unique(sorted.begin(), sorted.end()) == sorted.end());
        CHECK("thread_local counter + clock + id hash produce avalanche",
            [&] { double avg = 0; for (size_t i = 1; i < v.size(); ++i) avg += std::popcount(v[i] ^ v[i - 1]);
        avg /= double(v.size() - 1); return avg > 24.0 && avg < 40.0; }());

        uint64_t a = 0, b = 1;
        std::thread t1([&] { a = lib::seed(); });
        std::thread t2([&] { b = lib::seed(); });
        t1.join(); t2.join();
        CHECK("two threads get different seeds", a != b && a && b);
    }

    // ------------------------------------------------------------ 2 seed -> state
    section("2. init / state(): seed to state table");
    {
        lib::gen_xoshiro256pp<uint64_t> g(777);
        CHECK("state() after construction = SplitMix64 slot 0 (seed 777)", g.state() == kStateInit777);
        CHECK("state() matches independent reference", g.state() == ref::init(777).s[0]);
        g.get_number();
        CHECK("state() after one draw matches reference", g.state() == kStateAfterOne);
        CHECK("state() after one draw = reference slot 0", g.state() == [&] { auto st = ref::init(777); ref::next(st); return st.s[0]; }());

        ref::state st = ref::init(777);
        CHECK("SplitMix64 fills 4 distinct non-zero slots", [&] {
            return st.s[0] && st.s[1] && st.s[2] && st.s[3] &&
                st.s[0] != st.s[1] && st.s[1] != st.s[2] && st.s[2] != st.s[3]; }());
        CHECK("all-zero state guard keeps slot 0 non-zero", ref::init(0).s[0] != 0);
    }

    // ------------------------------------------------------------ 3 next stream
    section("3. get_number() stream vs table and reference");
    {
        lib::gen_xoshiro256pp<uint64_t> g(777);
        bool table_ok = true;
        for (int i = 0; i < 8; ++i) if (g.get_number() != kFirst8[i]) table_ok = false;
        CHECK("first 8 outputs for seed 777 match hard-coded table", table_ok);

        lib::gen_xoshiro256pp<uint64_t> a(777), b(777), c(778);
        CHECK("same seed, same stream (first 64)", [&] {
            for (int i = 0; i < 64; ++i) if (a.get_number() != b.get_number()) return false; return true; }());
        CHECK("different seed, different stream", c.get_number() != kFirst8[0]);

        lib::gen_xoshiro256pp<uint64_t> d(20241218ULL);
        ref::state rs = ref::init(20241218ULL);
        bool ref_ok = true;
        for (int i = 0; i < 10000; ++i) if (d.get_number() != ref::next(rs)) { ref_ok = false; break; }
        CHECK("10000 outputs match independent xoshiro256pp reference", ref_ok);
    }

    // ------------------------------------------------------------ 4 reseed/discard
    section("4. reseed / discard / state forwarding");
    {
        for (uint64_t n : {uint64_t{ 0 }, uint64_t{ 1 }, uint64_t{ 3 }, uint64_t{ 1000 }})
        {
            lib::gen_xoshiro256pp<uint64_t> x(999), y(999);
            x.discard(n);
            for (uint64_t i = 0; i < n; ++i) y.get_number();
            CHECK("discard(n) equals n consecutive draws (n=" + std::to_string(n) + ")",
                x.get_number() == y.get_number() && x.state() == y.state());
        }

        lib::gen_xoshiro256pp<uint64_t> g(777);
        g.discard(5);
        g.reseed(777);
        CHECK("reseed restores state()", g.state() == kStateInit777);
        CHECK("reseed restores the original stream", g.get_number() == kFirst8[0]);
        lib::gen_xoshiro256pp<uint64_t> h(777);
        CHECK("default ctor with explicit seed is deterministic", h.get_number() == kFirst8[0]);
    }

    // ------------------------------------------------------------ 5 uniform01
    section("5. uniform01() contract");
    {
        lib::gen_xoshiro256pp<uint64_t> u(2024);
        ref::state rs = ref::init(2024);
        bool in_range = true, any_zero = false, bit_exact = true;
        for (int i = 0; i < 100000; ++i)
        {
            const long double x = u.uniform01();
            const long double e = static_cast<long double>(ref::next(rs) >> 11) * (1.0L / (1ULL << 53));
            if (!(x >= 0.0L && x < 1.0L)) in_range = false;
            if (x == 0.0L) any_zero = true;
            if (x != e) bit_exact = false;
        }
        CHECK("uniform01 in [0,1), 100k draws without out-of-range", in_range);
        CHECK("uniform01 never yields 0 (contract)", !any_zero);
        CHECK("uniform01 = (next() >> 11) * 2^-53, bit-exact vs reference", bit_exact);
        CHECK("uniform01 mean approx 0.5", [&] {
            lib::gen_xoshiro256pp<uint64_t> v(4321); D s = 0;
            for (int i = 0; i < 100000; ++i) s += static_cast<D>(v.uniform01());
            return std::fabs(s / 100000.0 - 0.5) < 0.005; }());
    }

    // ------------------------------------------------------------ 6 mix64/derive
    section("6. mix64 / derive_seed single-layer contract");
    {
        CHECK("mix64(8) hard-coded anchor", lib::mix64(8) == kMix64of8);
        CHECK("mix64 matches reference finalizer", lib::mix64(123456789ULL) == ref::mix64(123456789ULL));
        CHECK("derive_seed = master ^ mix64(id+1)",
            lib::derive_seed(12345, 7) == (uint64_t(12345) ^ lib::mix64(8)));
        CHECK("derive_seed(12345,7) hard-coded anchor", lib::derive_seed(12345, 7) == kDerive12345id7);
        CHECK("derive_seed deterministic", lib::derive_seed(999, 3) == lib::derive_seed(999, 3));
        CHECK("derive_seed matches reference", lib::derive_seed(42, 17) == ref::derive_seed(42, 17));

        std::vector<uint64_t> by_id, by_master;
        for (uint64_t k = 0; k < 4096; ++k) { by_id.push_back(lib::derive_seed(42, k)); by_master.push_back(lib::derive_seed(k, 7)); }
        std::vector<uint64_t> a = by_id, b = by_master;
        std::sort(a.begin(), a.end()); std::sort(b.begin(), b.end());
        CHECK("4096 block ids derive collision-free streams", std::unique(a.begin(), a.end()) == a.end());
        CHECK("4096 masters derive collision-free streams (xor is bijective)", std::unique(b.begin(), b.end()) == b.end());

        CHECK("mix64 avalanche: adjacent inputs differ in ~32 bits", [&] {
            double avg = 0; for (int k = 0; k < 2000; ++k) avg += std::popcount(lib::mix64(k) ^ lib::mix64(k + 1));
            avg /= 2000.0; return avg > 24.0 && avg < 40.0; }());
        CHECK("master ^ mix64(id+1) is a single layer, no nested mixing",
            lib::derive_seed(lib::derive_seed(7, 1), 2) != lib::derive_seed(7, 2));
    }

    // ------------------------------------------------------------ 7 ran integer
    section("7. ran_xoshiro256pp unbiased integer sampling");
    {
        lib::ran_xoshiro256pp<uint64_t> r(31337);
        bool in_range = true;
        std::vector<int> hist(7, 0);
        for (int i = 0; i < 70000; ++i)
        {
            auto v = r(0, 6);
            if (v > 6) { in_range = false; break; }
            ++hist[v];
        }
        CHECK("r(0,6) rejection sampling stays in range", in_range);
        CHECK("r(0,6) uniform within 5% of expected", [&] {
            for (int c : hist) if (std::fabs(c - 10000) > 500) return false; return true; }());

        lib::ran_xoshiro256pp<uint64_t> f(555), g(555);
        CHECK("reversed bounds (6,0) equal (0,6)", [&] {
            for (int i = 0; i < 200; ++i) if (f(6, 0) != g(0, 6)) return false; return true; }());
        lib::ran_xoshiro256pp<uint64_t> s(555);
        CHECK("single-point range always returns that point", [&] {
            for (int i = 0; i < 200; ++i) if (s(9, 9) != 9) return false; return true; }());
        CHECK("same seed, same integer stream", [&] {
            lib::ran_xoshiro256pp<uint64_t> x(808), y(808);
            for (int i = 0; i < 200; ++i) if (x(0, 1000) != y(0, 1000)) return false; return true; }());

        lib::ran_xoshiro256pp<uint64_t> full(777);
        lib::gen_xoshiro256pp<uint64_t> raw(777);
        CHECK("full uint64 range falls back to raw get_number()",
            full(0, std::numeric_limits<uint64_t>::max()) == raw.get_number());
        CHECK("reseed / discard forwarded to underlying engine", [&] {
            lib::ran_xoshiro256pp<uint64_t> x(777), y(777);
            x.reseed(777); x.discard(3);
            y.reseed(777); for (int i = 0; i < 3; ++i) y.rng_engine().get_number();
            return x.rng_engine().get_number() == y.rng_engine().get_number() && x.state() == y.state(); }());
    }

    // ------------------------------------------------------------ 8 block contract
    section("8. parallel layer: derive_seed as the block-stream contract");
    {
        const uint64_t MASTER = 123456789ULL;
        const size_t BLOCKS = 8, PER_BLOCK = 500;

        auto block_stream = [&](size_t order_reverse, std::vector<uint64_t>& out)
            {
                out.clear();
                for (size_t k = 0; k < BLOCKS; ++k)
                {
                    const size_t blk = order_reverse ? BLOCKS - 1 - k : k;
                    lib::gen_xoshiro256pp<uint64_t> g(lib::derive_seed(MASTER, blk));
                    for (size_t i = 0; i < PER_BLOCK; ++i) out.push_back(g.get_number());
                }
            };

        std::vector<uint64_t> seq, seq2, rev;
        block_stream(false, seq); block_stream(false, seq2); block_stream(true, rev);
        CHECK("block concatenation reproducible bit-for-bit", seq == seq2);
        CHECK("seed is bound to blk (reversed order differs)", seq != rev);

        std::vector<uint64_t> heads;
        for (size_t blk = 0; blk < BLOCKS; ++blk)
        {
            lib::gen_xoshiro256pp<uint64_t> g(lib::derive_seed(MASTER, blk));
            heads.push_back(g.get_number());
        }
        auto sorted_heads = heads; std::sort(sorted_heads.begin(), sorted_heads.end());
        CHECK("8 block streams start from distinct states", std::unique(sorted_heads.begin(), sorted_heads.end()) == sorted_heads.end());
        CHECK("block heads match independent reference", [&] {
            for (size_t blk = 0; blk < BLOCKS; ++blk)
            {
                auto st = ref::init(ref::derive_seed(MASTER, blk)); if (ref::next(st) != heads[blk]) return false;
            }
            return true; }());

        lib::gen_xoshiro256pp<uint64_t> single(lib::derive_seed(MASTER, 0));
        bool same_as_single = true;
        for (auto v : seq) if (v != single.get_number()) { same_as_single = false; break; }
        CHECK("derived block streams are NOT slices of one stream", !same_as_single);

        // blk fixes the seed; the same blk re-derived anywhere gives the same bits.
        CHECK("re-deriving any blk reproduces its stream", [&] {
            for (size_t blk : {size_t{ 0 }, size_t{ 3 }, size_t{ 7 }})
            {
                lib::gen_xoshiro256pp<uint64_t> a(lib::derive_seed(MASTER, blk));
                lib::gen_xoshiro256pp<uint64_t> b(lib::derive_seed(MASTER, blk));
                for (size_t i = 0; i < PER_BLOCK; ++i) if (a.get_number() != b.get_number()) return false;
            }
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
// Test results :
/*

--- 1. lib::seed() entropy source ---
  [PASS] seed() never returns 0
  [PASS] 1000 consecutive calls are distinct
  [PASS] thread_local counter + clock + id hash produce avalanche
  [PASS] two threads get different seeds

--- 2. init / state(): seed to state table ---
  [PASS] state() after construction = SplitMix64 slot 0 (seed 777)
  [PASS] state() matches independent reference
  [PASS] state() after one draw matches reference
  [PASS] state() after one draw = reference slot 0
  [PASS] SplitMix64 fills 4 distinct non-zero slots
  [PASS] all-zero state guard keeps slot 0 non-zero

--- 3. get_number() stream vs table and reference ---
  [PASS] first 8 outputs for seed 777 match hard-coded table
  [PASS] same seed, same stream (first 64)
  [PASS] different seed, different stream
  [PASS] 10000 outputs match independent xoshiro256pp reference

--- 4. reseed / discard / state forwarding ---
  [PASS] discard(n) equals n consecutive draws (n=0)
  [PASS] discard(n) equals n consecutive draws (n=1)
  [PASS] discard(n) equals n consecutive draws (n=3)
  [PASS] discard(n) equals n consecutive draws (n=1000)
  [PASS] reseed restores state()
  [PASS] reseed restores the original stream
  [PASS] default ctor with explicit seed is deterministic

--- 5. uniform01() contract ---
  [PASS] uniform01 in [0,1), 100k draws without out-of-range
  [PASS] uniform01 never yields 0 (contract)
  [PASS] uniform01 = (next() >> 11) * 2^-53, bit-exact vs reference
  [PASS] uniform01 mean approx 0.5

--- 6. mix64 / derive_seed single-layer contract ---
  [PASS] mix64(8) hard-coded anchor
  [PASS] mix64 matches reference finalizer
  [PASS] derive_seed = master ^ mix64(id+1)
  [PASS] derive_seed(12345,7) hard-coded anchor
  [PASS] derive_seed deterministic
  [PASS] derive_seed matches reference
  [PASS] 4096 block ids derive collision-free streams
  [PASS] 4096 masters derive collision-free streams (xor is bijective)
  [PASS] mix64 avalanche: adjacent inputs differ in ~32 bits
  [PASS] master ^ mix64(id+1) is a single layer, no nested mixing

--- 7. ran_xoshiro256pp unbiased integer sampling ---
  [PASS] r(0,6) rejection sampling stays in range
  [PASS] r(0,6) uniform within 5% of expected
  [PASS] reversed bounds (6,0) equal (0,6)
  [PASS] single-point range always returns that point
  [PASS] same seed, same integer stream
  [PASS] full uint64 range falls back to raw get_number()
  [PASS] reseed / discard forwarded to underlying engine

--- 8. parallel layer: derive_seed as the block-stream contract ---
  [PASS] block concatenation reproducible bit-for-bit
  [PASS] seed is bound to blk (reversed order differs)
  [PASS] 8 block streams start from distinct states
  [PASS] block heads match independent reference
  [PASS] derived block streams are NOT slices of one stream
  [PASS] re-deriving any blk reproduces its stream

==========================================================
 Summary: 48 / 48 passed  ALL GREEN
==========================================================
*/
