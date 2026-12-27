// per-file test for stat/montecarlofp_model.h
#include "stat/montecarlofp_model.h"
#include "test_util.h"

#include <vector>
int main()
{
    using C = lib::math::mc_config<double>;
    C cfg; CHECK(cfg.steps == 1 && cfg.z == 1.96 && !cfg.antithetic && cfg.warmup == 0);
    lib::math::gbm_model<double> gbm(100, 0.05, 0.01, 0.2);
    lib::math::terminal_payoff<double> call(100), put(100, lib::math::terminal_payoff<double>::kind::put);
    lib::math::asian_payoff<double> asian(100);
    NEAR(call(120, 0), 20, 0, "call payoff");
    NEAR(call(80, 0), 0, 0, "call payoff floor");
    NEAR(put(80, 0), 20, 0, "put payoff");
    NEAR(asian(0, 110), 10, 0, "asian payoff");
    THROWS((lib::math::gbm_model<double>(0, 0.05, 0.01, 0.2)));
    THROWS((lib::math::terminal_payoff<double>(-1)));
    // eval_path: deterministic given the same rng seed and cfg
    C c; c.steps = 8; c.antithetic = false;
    lib::gen_xoshiro256pp<uint64_t> g1(31), g2(31);
    std::vector<double> s1, s2;
    double v1 = lib::math::eval_path(gbm, call, c, g1, s1);
    double v2 = lib::math::eval_path(gbm, call, c, g2, s2);
    NEAR(v1, v2, 0, "eval_path same seed bit-for-bit");
    CHECK(std::isfinite(v1) && s1.size() >= 9);
    // antithetic path also deterministic
    C ca = c; ca.antithetic = true;
    lib::gen_xoshiro256pp<uint64_t> g3(31), g4(31);
    std::vector<double> s3, s4;
    NEAR(lib::math::eval_path(gbm, call, ca, g3, s3),
         lib::math::eval_path(gbm, call, ca, g4, s4), 0, "antithetic same seed");
    // eval_path_one
    lib::gen_xoshiro256pp<uint64_t> g5(4), g6(4);
    std::vector<double> sc1, sc2;
    NEAR(lib::math::eval_path_one(gbm, c.maturity / c.steps, c.steps, 0, g5, sc1),
         lib::math::eval_path_one(gbm, c.maturity / c.steps, c.steps, 0, g6, sc2), 0,
         "eval_path_one same seed");
    // mc_estimate report
    lib::math::mc_estimate<double> est{100, 0.5, 10000};
    NEAR(est.half_width(), 0.98, 1e-14, "half_width");
    NEAR(est.rel_half_width(), 0.0098, 1e-14, "rel_half_width");
    CHECK(!est.converged(1e-6) && est.converged(0.02));
    lib::math::mc_estimate<double> zero{0, 0.5, 10};
    CHECK(std::isinf(zero.rel_half_width()));
    return tst::done("montecarlofp_model.h");
}
