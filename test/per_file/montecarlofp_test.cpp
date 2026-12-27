// per-file test for stat/montecarlofp.h
#include "stat/montecarlofp.h"
#include "test_util.h"

#include <vector>
int main()
{
    using MC = lib::math::montecarlofp<double>;
    auto fn = [](lib::gen_xoshiro256pp<uint64_t>& r){ return r.uniform01(); };
    MC m1(123), m2(123);
    auto a = m1.run(2048, fn), b = m2.run(2048, fn);
    NEAR(a.price, b.price, 0, "run same seed bit-for-bit");
    NEAR(a.se, b.se, 0, "se bit-for-bit");
    NEAR(a.price, 0.5, 0.05, "uniform01 mean ~ 0.5");
    CHECK(a.paths == 2048 && a.se > 0 && a.converged);
    NEAR(a.ci_low, a.price - 1.96 * a.se, 1e-14, "ci_low");
    NEAR(a.ci_high, a.price + 1.96 * a.se, 1e-14, "ci_high");
    CHECK(a.elapsed_ms >= 0);
    // run_many uses Chan/Welford merging: same value up to accumulation order
    MC m3(123);
    auto c = m3.run_many(8, 256, fn);
    NEAR(c.price, a.price, 1e-12, "run_many == run up to Chan accumulation order");
    NEAR(c.se, a.se, 1e-14, "run_many se");
    // run_until: real adaptive loop
    MC m4(999);
    auto d = m4.run_until(0.01, 1024, 256, fn, 1.96, 200000);
    CHECK(d.paths >= 1024 && d.paths % 256 == 0);
    CHECK(d.converged);
    CHECK(1.96 * d.se <= 0.01 * std::fabs(d.price) + 1e-8);
    // model overloads
    lib::math::gbm_model<double> gbm(100, 0.05, 0.01, 0.2);
    lib::math::terminal_payoff<double> call(100);
    lib::math::mc_config<double> cfg; cfg.steps = 4;
    MC m5(7), m6(7);
    auto e = m5.run(512, gbm, call, cfg), f = m6.run(512, gbm, call, cfg);
    NEAR(e.price, f.price, 0, "model run same seed");
    CHECK(std::isfinite(e.price) && e.se >= 0);
    MC m7(7);
    auto g = m7.run_many(4, 128, gbm, call, cfg);
    NEAR(g.price, e.price, 0, "model run_many delegates to run");
    MC m8(7);
    auto h = m8.run_until(0.2, 256, 128, gbm, call, cfg, 20000);
    CHECK(h.paths >= 256 && std::isfinite(h.price));
    // argument checks
    THROWS(m1.run(0, fn));
    THROWS(m1.run_many(0, 4, fn));
    THROWS(m1.run_until(0, 4, 8, fn));
    THROWS(m1.run_until(0.1, 4, 0, fn));
    MC mr(1); mr.rng_reseed(123);
    CHECK(mr.rng_state() != 0);
    return tst::done("montecarlofp.h");
}
