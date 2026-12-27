// per-file test for stat/mcmc_par.h
#include "stat/mcmc_par.h"
#include "test_util.h"

#include <vector>
int main()
{
    using T = double;
    using C = lib::math::mcmcconfig<T>;
    C cfg; cfg.n_iter = 4000; cfg.burn_in = 200; cfg.thin = 10; cfg.sigma = 0.6; cfg.seed = 999; // cfg.seed IGNORED
    auto log_pi = [](const std::vector<T>& x){ return -0.5 * x[0] * x[0]; };
    auto probe = [&](size_t W, std::vector<T>& base){
        lib::threadpool::mcmc<T> mp(cfg, 4, W, 2024);
        CHECK(mp.n_chains() == 4);
        mp.run_chains(log_pi, std::vector<T>{0.0});
        NEAR(mp.rhat(), 0.999013431349, 1e-9, "rhat fixed");
        CHECK(mp.rhat() != T(1));           // never fake T(1)
        NEAR(mp.mean_mc(), 1.65566283795, 1e-9, "mean_mc fixed");
        NEAR(mp.mcse(), 0.0651641869509, 1e-9, "mcse fixed");
        auto v = mp.axis(0);
        CHECK(v.size() == mp.n_rows() && mp.n_rows() > 0);
        if (W == 1) base = v; else BIT_SAME(base, v, "W-independent chain bit-for-bit");
        for (size_t j = 0; j < mp.n_chains(); ++j) {
            CHECK(mp.ess(j) > 0);
            CHECK(mp.accept_rate(j) >= 0 && mp.accept_rate(j) <= 1);
        }
        THROWS(mp.axis(1));
        THROWS(mp.ess(99));
    };
    // W-independent diagnostics, bit-for-bit
    std::vector<T> base;
    for (size_t W : {1u, 2u, 4u, 8u}) probe(W, base);
    // run_chains_from: different name on purpose (avoids overload ambiguity)
    {
        lib::threadpool::mcmc<T> mp(cfg, 4, 2, 2024);
        std::vector<std::vector<T>> x0s(4, std::vector<T>{0.0});
        THROWS(mp.run_chains_from(log_pi, std::vector<std::vector<T>>(3, std::vector<T>{0.0})));
        THROWS(mp.run_chains(log_pi, std::vector<T>{}));
        THROWS(mp.mean_mc());   // require_ready() throws before run
        mp.run_chains_from(log_pi, x0s);
        CHECK(std::isfinite(mp.rhat()));
        mp.run_chains(log_pi, std::vector<T>{0.0});  // re-run clears derived slots
        CHECK(std::isfinite(mp.mcse()));
    }
    THROWS((lib::threadpool::mcmc<T>(cfg, 1, 2, 2024)));
    return tst::done("mcmc_par.h");
}
