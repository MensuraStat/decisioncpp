// per-file test for stat/xoshiro256pp.h
#include "stat/xoshiro256pp.h"
#include "test_util.h"

#include <vector>
#include <set>
int main()
{
    using G = lib::gen_xoshiro256pp<uint64_t>;
    CHECK(lib::seed() != 0);
    CHECK(lib::seed() != lib::seed());   // clock + tl_counter + stack address
    G g(42), h(42);
    std::vector<uint64_t> a, b;
    for (int i = 0; i < 256; ++i) { a.push_back(g.get_number()); b.push_back(h.get_number()); }
    BIT_SAME(a, b, "same seed bit-for-bit");
    G k(43);
    bool diff = false;
    for (int i = 0; i < 256; ++i) if (k.get_number() != a[i]) diff = true;
    CHECK(diff);
    g.reseed(42);
    G fresh(42);
    CHECK(g.state() == fresh.state());
    CHECK(g.get_number() == a[0]);
    // discard(n) == n calls to get_number()
    G d1(777), d2(777);
    d1.discard(100);
    for (int i = 0; i < 100; ++i) d2.get_number();
    CHECK(d1.get_number() == d2.get_number());
    // uniform01 in [0,1), 2^53 grid
    G u(9);
    for (int i = 0; i < 4096; ++i) { double v = u.uniform01(); CHECK(v >= 0.0 && v < 1.0); }
    // splitmix derivation: deterministic, single global convention
    CHECK(lib::derive_seed(1234, 0) == (1234ULL ^ lib::mix64(1)));
    CHECK(lib::derive_seed(1234, 7) == (1234ULL ^ lib::mix64(8)));
    CHECK(lib::mix64(0) == lib::mix64(0));
    // ran_xoshiro256pp: Lemire bounded, unbiased, same seed bit-for-bit
    lib::ran_xoshiro256pp<uint64_t> r1(5), r2(5);
    std::vector<uint64_t> q1, q2;
    for (int i = 0; i < 512; ++i) { q1.push_back(r1(3, 9)); q2.push_back(r2(3, 9)); }
    BIT_SAME(q1, q2, "bounded draws bit-for-bit");
    for (auto v : q1) CHECK(v >= 3 && v <= 9);
    std::set<uint64_t> seen(q1.begin(), q1.end());
    CHECK(seen.size() == 7);
    r1.reseed(5); r2.reseed(5);
    r1.discard(3); r2.rng_engine().discard(3);
    CHECK(r1(0, 1000) == r2(0, 1000));
    return tst::done("xoshiro256pp.h");
}
