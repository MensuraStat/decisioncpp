// per-file test for stat/regression_bootstrap.h
#include "stat/regression_bootstrap.h"
#include "test_util.h"

#include <vector>
int main()
{
    using M = lib::math::matrix<double>;
    using RB = lib::math::regression_bootstrap<double>;
    const size_t n = 30;
    M X(n, 2); std::vector<double> y(n);
    for (size_t i = 0; i < n; ++i) {
        X(i,0) = 1; X(i,1) = double(i) / 10.0;
        y[i] = 2.0 + 0.75 * X(i,1) + double(i % 3) * 0.02;
    }
    auto r1 = RB::run(X, y, 64, 4242);
    auto r2 = RB::run(X, y, 64, 4242);
    CHECK(r1.beta_hat.size() == 2 && r1.replicates.size() == 2);
    BIT_SAME(r1.replicates[0], r2.replicates[0], "replicates same seed bit-for-bit");
    BIT_SAME(r1.replicates[1], r2.replicates[1], "replicates[1] bit-for-bit");
    CHECK(r1.sd.size() == 2 && r1.mcse.size() == 2 && r1.bias.size() == 2);
    CHECK(r1.ci.size() == 2 && r1.basic_ci.size() == 2);
    NEAR(r1.se()[0], r1.sd[0], 0, "se() alias of sd");
    NEAR(r1.se_mean()[0], r1.mcse[0], 0, "se_mean() alias of mcse");
    NEAR(r1.mcse[1], r1.sd[1] / std::sqrt(64.0), 1e-12, "mcse = sd/sqrt(B_valid)");
    CHECK(r1.failed == 0);
    CHECK(r1.ci[1].first <= r1.ci[1].second);
    CHECK(r1.basic_ci[1].first <= r1.basic_ci[1].second);
    // bounded() in [0, m)
    lib::gen_xoshiro256pp<uint64_t> g(7);
    for (int i = 0; i < 256; ++i) CHECK(RB::bounded(g, 13) < 13);
    THROWS(RB::run(M(0, 0), {}, 4, 1));
    THROWS(RB::run(X, std::vector<double>(3), 4, 1));
    return tst::done("regression_bootstrap.h");
}
