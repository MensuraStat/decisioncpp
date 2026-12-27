// per-file test for stat/montecarlofp_par.h
#include "stat/montecarlofp_par.h"
#include "test_util.h"

#include <vector>
int main()
{
    using T = double;
    using P = lib::threadpool::montecarlofp<T>;
    auto fn = [](lib::gen_xoshiro256pp<uint64_t>& r){ return r.uniform01(); };
    auto probe = [&](size_t W){
        P p(W);
        return p.run(4096, fn, T(1.96), 999, 512);
    };
    auto base = probe(1);
    for (size_t W : {2u, 4u, 8u}) {
        auto r = probe(W);
        NEAR(r.price, base.price, 0, "price bit-for-bit across W");
        NEAR(r.se, base.se, 0, "se bit-for-bit across W");
        NEAR(r.ci_low, base.ci_low, 0, "ci_low bit-for-bit");
        NEAR(r.ci_high, base.ci_high, 0, "ci_high bit-for-bit");
        CHECK(r.paths == 4096 && r.converged);
        CHECK(r.elapsed_ms >= 0);   // wall-clock, informational only
    }
    NEAR(base.price, 0.5, 0.05, "uniform01 mean ~ 0.5");
    NEAR(base.ci_low, base.price - 1.96 * base.se, 1e-14, "ci_low");
    NEAR(base.ci_high, base.price + 1.96 * base.se, 1e-14, "ci_high");
    // run_many / run_until (Fn), deterministic under fixed rng_reseed
    P p(4);
    p.rng_reseed(123);
    auto many = p.run_many(8, 512, fn);
    CHECK(many.paths == 4096);
    P p2(4); p2.rng_reseed(123);
    auto runu = p2.run_until(0.01, 1024, 256, fn, 1.96, 200000);
    CHECK(runu.paths >= 1024 && runu.converged);
    P p3(4); p3.rng_reseed(123);
    auto runu2 = p3.run_until(0.01, 1024, 256, fn, 1.96, 200000);
    NEAR(runu.price, runu2.price, 0, "run_until same seed bit-for-bit");
    CHECK(p.pool_size() == 4);
    // model overloads
    lib::math::gbm_model<T> gbm(100, 0.05, 0.01, 0.2);
    lib::math::terminal_payoff<T> call(100);
    lib::math::mc_config<T> cfg; cfg.steps = 4;
    P pm(2);
    auto a = pm.run(1024, gbm, call, cfg, 77, 256);
    P pm2(4);
    auto b2 = pm2.run(1024, gbm, call, cfg, 77, 256);
    NEAR(a.price, b2.price, 0, "model run W-independent");
    CHECK(std::isfinite(a.price) && a.se >= 0 && a.paths == 1024);
    auto mm = pm.run_many(4, 256, gbm, call, cfg);
    CHECK(mm.paths == 1024);
    P pm3(2); pm3.rng_reseed(77);
    auto mu = pm3.run_until(0.2, 256, 128, gbm, call, cfg, 20000);
    CHECK(mu.paths >= 256 && std::isfinite(mu.price));
    // argument checks
    THROWS(p.run(0, fn));
    THROWS(p.run(8, fn, 1.96, 1, 0));
    THROWS(p.run_many(0, 8, fn));
    THROWS(P(2).run_until(0, 4, 8, fn));
    return tst::done("montecarlofp_par.h");
}
