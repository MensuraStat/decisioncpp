// per-file test for stat/bootstrap_model.h
#include "stat/bootstrap_model.h"
#include "test_util.h"

#include <vector>
#include <span>
int main()
{
    using E = lib::math::empirical<double>;
    std::vector<double> x{2,4,6,8};
    E e(std::span<const double>(x.data(), x.size()));
    CHECK(e.size() == 4);
    static_assert(std::is_same_v<decltype(E::fit(std::span<const double>(x))), E::parameter>);
    E same = e.with(E::parameter{});
    CHECK(same.size() == 4);
    lib::gen_xoshiro256pp<uint64_t> g1(11), g2(11);
    auto s1 = e.sample(g1, 0);            // n==0 -> original size m
    auto s2 = e.sample(g2, 4);
    CHECK(s1.size() == 4 && s2.size() == 4);
    BIT_SAME(s1, s2, "empirical sample same seed bit-for-bit");
    for (double v : s1) CHECK(v == 2 || v == 4 || v == 6 || v == 8);
    E empty;
    lib::gen_xoshiro256pp<uint64_t> g3(1);
    CHECK(empty.sample(g3, 3).empty());

    lib::math::bootstrap_model<double> m;
    auto stat = [](std::span<const double> s){ double a = 0; for (double v : s) a += v; return a / double(s.size()); };
    auto b = m.fit(std::span<const double>(x.data(), x.size()), 64, stat, 99);
    CHECK(b.size() == 64);
    THROWS(m.fit(std::span<const double>(), 4, stat, 1));
    // default-constructed dist -> fit_with throws "distribution produced an empty sample"
    THROWS((m.fit_with(E::parameter{}, 4, 4, stat, 1)));
    lib::math::bootstrap_model<double> m2(e);
    auto b2 = m2.fit_with(E::parameter{}, 4, 32, stat, 7);
    CHECK(b2.size() == 32);
    THROWS((m2.fit_with(E::parameter{}, 0, 4, stat, 1)));
    return tst::done("bootstrap_model.h");
}
