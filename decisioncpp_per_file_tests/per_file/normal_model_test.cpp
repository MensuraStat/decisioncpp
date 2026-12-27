// per-file test for stat/normal_model.h
#include "stat/normal_model.h"
#include "test_util.h"

#include <vector>
int main()
{
    using NM = lib::math::normal_model<double>;
    std::vector<double> x{2,4,4,4,5,5,7,9};
    NM m;
    THROWS(m.get_mean());
    m.fit(x);
    NEAR(m.get_mean(), 5.0, 1e-14, "mean");
    // MLE sigma = sqrt(s^2*(n-1)/n), NOT the unbiased sd
    NEAR(m.get_stddev(), std::sqrt(32.0 / 8.0), 1e-14, "sigma MLE");
    CHECK(m.fitted_n() == 8);
    lib::math::welford<double> w; w.incoming(x);
    NM m2; m2.fit(w);
    NEAR(m2.get_stddev(), m.get_stddev(), 1e-14, "fit(welford) == fit(x)");
    THROWS(m.fit(std::vector<double>{1}));
    THROWS((NM(1, 0)));
    THROWS((NM(std::numeric_limits<double>::quiet_NaN(), 1)));
    // sample: same seed bit-for-bit, vector form
    lib::gen_xoshiro256pp<uint64_t> g1(42), g2(42);
    CHECK(std::isfinite(m.sample(g1)));
    g1.reseed(42);
    NEAR(m.sample(g1), m.sample(g2), 0, "sample same seed");
    lib::gen_xoshiro256pp<uint64_t> g3(3), g4(3);
    auto v1 = m.sample(g3, 64), v2 = m.sample(g4, 64);
    CHECK(v1.size() == 64);
    BIT_SAME(v1, v2, "vector sample same seed");
    return tst::done("normal_model.h");
}
