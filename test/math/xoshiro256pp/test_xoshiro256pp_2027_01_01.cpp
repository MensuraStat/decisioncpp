// test_xoshiro256pp.cpp -- Dedicated regression tests for xoshiro256pp.h
//
// Build and run (header-only library, C++20):
//   g++ -std=c++20 -O2 -pthread -I/data/inputs test_xoshiro256pp.cpp -o test_xoshiro256pp && ./test_xoshiro256pp
//
// Coverage:
//   [1] lib::seed(): non-zero, multiple calls in same thread produce different values
//   [2] Independent reference implementation of SplitMix64 init + xoshiro256++ next(), bit-level comparison
//   [3] gen_xoshiro256pp: state() / reseed reset / discard(n) / uniform01 grid contract
//   [4] ran_xoshiro256pp: operator()(a,b) boundaries, a>b swap, range==0 degenerates to raw,
//       Lemire without rejection equals mulhi64, rng_engine()/state()/discard forwarding, uniformity rough check
//   [5] mix64 / derive_seed: identity, zero fallback, (master,id) distinguishability
//   [6] Template instantiation: other unsigned T types; same seed reproducibility / different seed divergence

#include "stat/xoshiro256pp.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace
{
    int g_checks = 0;
    int g_failed = 0;

    void report(const char* expr, int line, const std::string& extra = {})
    {
        ++g_failed;
        std::cerr << "  [FAIL] line " << line << ": " << expr;
        if (!extra.empty()) { std::cerr << "  (" << extra << ")"; }
        std::cerr << '\n';
    }

#define CHECK(cond) \
    do { ++g_checks; if (!(cond)) { report(#cond, __LINE__); } } while (0)

    void section(const char* name) { std::cout << "[RUN] " << name << '\n'; }

    // 独立参考实现（照头注释的算法重写，不调用被测类型）
    uint64_t ref_rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
    uint64_t ref_splitmix(uint64_t& z)
    {
        z += 0x9e3779b97f4a7c15ULL;
        uint64_t t = z;
        t = (t ^ (t >> 30)) * 0xbf58476d1ce4e5b9ULL;
        t = (t ^ (t >> 27)) * 0x94d049bb133111ebULL;
        return t ^ (t >> 31);
    }
    struct ref_gen
    {
        std::array<uint64_t, 4> s{};
        explicit ref_gen(uint64_t seed)
        {
            uint64_t z = seed;
            for (auto& v : s) { v = ref_splitmix(z); }
            if ((s[0] | s[1] | s[2] | s[3]) == 0) { s[0] = 1; }
        }
        uint64_t next()
        {
            const uint64_t result = ref_rotl(s[0] + s[3], 23) + s[0];
            const uint64_t t = s[1] << 17;
            s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3];
            s[2] ^= t; s[3] = ref_rotl(s[3], 45);
            return result;
        }
        uint64_t uniform01_bits() { return next() >> 11; }
    };

    // ---------------------------------------------------------------- [1]
    void test_lib_seed()
    {
        section("lib::seed()");
        std::set<uint64_t> seen;
        bool nonzero = true;
        for (int i = 0; i < 100; ++i)
        {
            const uint64_t s = lib::seed();
            nonzero = nonzero && (s != 0);           // 返回 seed_ ? seed_ : 1
            seen.insert(s);
        }
        CHECK(nonzero);
        CHECK(seen.size() > 90);                     // tl_counter + 纳秒时间保证分流
    }

    // ---------------------------------------------------------------- [2]
    void test_algorithm_reference()
    {
        section("SplitMix64 init + xoshiro256++ next(): bit-exact reference");
        for (uint64_t seed : std::vector<uint64_t>{ 0ULL, 1ULL, 42ULL,
            0x9e3779b97f4a7c15ULL, 0xFFFFFFFFFFFFFFFFULL })
        {
            lib::gen_xoshiro256pp<uint64_t> g(seed);
            ref_gen r(seed);
            bool same = true;
            for (int i = 0; i < 1000; ++i)
            {
                same = same && (g.get_number() == r.next());
            }
            CHECK(same);
            CHECK(g.state() == r.s[0]);              // state() 返回 original[0]

            lib::gen_xoshiro256pp<uint64_t> g2(seed);
            ref_gen r2(seed);
            bool same01 = true;
            for (int i = 0; i < 1000; ++i)
            {
                same01 = same01 &&
                    (static_cast<uint64_t>(g2.uniform01() * static_cast<double>(1ULL << 53))
                        == r2.uniform01_bits());
            }
            CHECK(same01);
        }
    }

    // ---------------------------------------------------------------- [3]
    void test_gen_surface()
    {
        section("gen_xoshiro256pp surface: reseed / discard / uniform01 grid");
        lib::gen_xoshiro256pp<uint64_t> g(777);
        std::vector<uint64_t> first;
        for (int i = 0; i < 20; ++i) { first.push_back(g.get_number()); }
        const uint64_t state_after = g.state();

        g.reseed(777);
        std::vector<uint64_t> replay;
        for (int i = 0; i < 20; ++i) { replay.push_back(g.get_number()); }
        CHECK(first == replay);
        CHECK(g.state() == state_after);

        lib::gen_xoshiro256pp<uint64_t> h(777);
        h.discard(10);
        lib::gen_xoshiro256pp<uint64_t> h2(777);
        for (int i = 0; i < 10; ++i) { (void)h2.get_number(); }
        CHECK(h.state() == h2.state());             // discard(10) == 10 次 next()
        CHECK(h.get_number() == first[10]);

        lib::gen_xoshiro256pp<uint64_t> u(20240101);
        bool grid_ok = true, range_ok = true;
        for (int i = 0; i < 5000; ++i)
        {
            const double v = u.uniform01();
            range_ok = range_ok && (v >= 0.0 && v < 1.0);
            const double scaled = v * static_cast<double>(1ULL << 53);
            grid_ok = grid_ok &&
                (std::fabs(scaled - std::floor(scaled)) < 1e-6);  // 2^-53 网格
        }
        CHECK(range_ok);
        CHECK(grid_ok);

        lib::gen_xoshiro256pp<uint64_t> a(5), b(5), c(6);
        CHECK(a.get_number() == b.get_number());
        CHECK(a.get_number() != c.get_number());
    }

    // ---------------------------------------------------------------- [4]
    void test_ran_surface()
    {
        section("ran_xoshiro256pp: Lemire rejection, a>b, range==0, engine access");
        lib::ran_xoshiro256pp<uint64_t> r(12345);

        // 基本边界与 a>b 交换
        bool in_range = true;
        for (int i = 0; i < 5000; ++i)
        {
            const uint64_t v = r(3, 9);
            in_range = in_range && (v >= 3 && v <= 9);
        }
        CHECK(in_range);
        lib::ran_xoshiro256pp<uint64_t> ra(999), rb(999);
        bool swapped = true;
        for (int i = 0; i < 200; ++i)
        {
            swapped = swapped && (ra(10, 2) == rb(2, 10));
        }
        CHECK(swapped);
        CHECK(ra.state() == rb.state());             // 交换不额外消耗随机数

        // 单点区间：range==1，threshold=0，永远返回 a
        lib::ran_xoshiro256pp<uint64_t> r1(7);
        bool single = true;
        for (int i = 0; i < 50; ++i) { single = single && (r1(42, 42) == 42); }
        CHECK(single);

        // range == 0（b-a+1 溢出）退化为 raw get_number()
        lib::ran_xoshiro256pp<uint64_t> rz(555);
        lib::gen_xoshiro256pp<uint64_t> gz(555);
        bool raw_ok = true;
        for (int i = 0; i < 200; ++i)
        {
            raw_ok = raw_ok && (rz(0, UINT64_MAX) == gz.get_number());
        }
        CHECK(raw_ok);
        CHECK(rz.state() == gz.state());

        // range 为 2 的幂时 threshold=0 无拒绝，等于 mulhi64(x, range)
        lib::ran_xoshiro256pp<uint64_t> rp(4242);
        lib::gen_xoshiro256pp<uint64_t> gp(4242);
        bool lemire_ok = true;
        for (int i = 0; i < 1000; ++i)
        {
            const uint64_t x = gp.get_number();
            lemire_ok = lemire_ok && (rp(5, 12) == 5 + lib::mulhi64(x, uint64_t(8)));
        }
        CHECK(lemire_ok);
        CHECK(rp.state() == gp.state());

        // rng_engine() 暴露的是同一底层引擎
        lib::ran_xoshiro256pp<uint64_t> re(31);
        CHECK(re.state() == re.rng_engine().state());
        const uint64_t direct = re.rng_engine().get_number();
        CHECK(re.state() == re.rng_engine().state());
        lib::ran_xoshiro256pp<uint64_t> re2(31);
        CHECK(re2.rng_engine().get_number() == direct);

        lib::ran_xoshiro256pp<uint64_t> rd(31);
        rd.discard(7);
        lib::gen_xoshiro256pp<uint64_t> gd(31);
        gd.discard(7);
        CHECK(rd.state() == gd.state());

        // 均匀性粗检：8 个桶各抽 8000 次，计数应在 ±25% 内
        lib::ran_xoshiro256pp<uint64_t> ru(2027);
        std::array<size_t, 8> hist{};
        for (int i = 0; i < 64000; ++i) { ++hist[static_cast<size_t>(ru(0, 7))]; }
        bool uniform = true;
        for (size_t c : hist) { uniform = uniform && (c > 7000 && c < 9000); }
        CHECK(uniform);

        const lib::ran_xoshiro256pp<uint64_t> s1(88), s2(88), s3(89);
        CHECK(s1.state() == s2.state());
        CHECK(s1.state() != s3.state());
    }

    // ---------------------------------------------------------------- [5]
    void test_mix64_and_derive_seed()
    {
        section("mix64 / derive_seed");
        // mix64 = SplitMix64 finalizer 的一步
        uint64_t z = 0;
        CHECK(lib::mix64(0) == ref_splitmix(z));
        bool mix_ok = true;
        for (uint64_t v : std::vector<uint64_t>{ 1ULL, 42ULL, 1ULL << 63, UINT64_MAX })
        {
            uint64_t zz = v;                         // 二者都先做 z += GOLDEN 再混合
            mix_ok = mix_ok && (lib::mix64(v) == ref_splitmix(zz));
        }
        CHECK(mix_ok);

        const uint64_t base = 0xC0FFEEULL;
        bool identity = true;
        std::set<uint64_t> seeds;
        for (uint64_t id = 0; id < 1000; ++id)
        {
            const uint64_t s = lib::derive_seed(base, id);
            identity = identity && (s == (base ^ lib::mix64(id + 1)));
            seeds.insert(s);
        }
        CHECK(identity);
        CHECK(seeds.size() == 1000);                 // (master,id) 无碰撞
        CHECK(lib::derive_seed(base, 0) != lib::derive_seed(base + 1, 0));

        // 零兜底：master == mix64(id+1) 时 s 会是 0
        const uint64_t id = 7;
        const uint64_t zero_master = lib::mix64(id + 1);
        CHECK((zero_master ^ lib::mix64(id + 1)) == 0);
        CHECK(lib::derive_seed(zero_master, id) == 0x9e3779b97f4a7c15ULL);
        CHECK(lib::derive_seed(base, id) != 0);
    }

    // ---------------------------------------------------------------- [6]
    void test_template_instantiation()
    {
        section("template instantiation over unsigned types");
        lib::gen_xoshiro256pp<uint32_t> g32(123);
        lib::gen_xoshiro256pp<uint64_t> g64(123);
        CHECK(g32.get_number() == g64.get_number());  // 内部状态与 T 无关

        lib::ran_xoshiro256pp<unsigned> r32(999);
        lib::ran_xoshiro256pp<uint64_t> r64(999);
        bool same = true;
        for (int i = 0; i < 100; ++i) { same = same && (r32(0, 15) == r64(0, 15)); }
        CHECK(same);

        lib::ran_xoshiro256pp<unsigned long long> rr(1);
        CHECK(rr(0, 100) <= 100);
    }
} // namespace

int main()
{
    test_lib_seed();
    test_algorithm_reference();
    test_gen_surface();
    test_ran_surface();
    test_mix64_and_derive_seed();
    test_template_instantiation();

    std::cout << "\n[test_xoshiro256pp] " << (g_checks - g_failed) << " / " << g_checks
        << " checks passed";
    if (g_failed) { std::cout << "  -- " << g_failed << " FAILED"; }
    std::cout << '\n';
    return g_failed ? 1 : 0;
}
