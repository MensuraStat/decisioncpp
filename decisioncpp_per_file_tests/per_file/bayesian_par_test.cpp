// per-file test for stat/bayesian_par.h
#include "stat/bayesian_par.h"
#include "test_util.h"

#include <vector>
int main()
{
    using T = double;
    using B = lib::math::bayesian<T>;
    B model(2.0, 3.0); model.update(4, 2.0); model.update(3, 1.5);
    lib::math::mcmcconfig<T> cfg;
    cfg.n_iter = 4000; cfg.burn_in = 200; cfg.thin = 10; cfg.sigma = 0.6; cfg.seed = 7;
    THROWS((lib::threadpool::bayesian<T>(model, cfg, 1, 2, 2024)));   // m >= 2
    lib::threadpool::bayesian<T> bp(model, cfg, 4, 4, 2024);
    THROWS(bp.run_chains(std::vector<T>{}));
    bp.run_chains(std::vector<T>{0.0});
    // forwarded six functions == serial model
    for (T x : {0.3, 1.0, 2.0}) {
        NEAR(bp.log_pdf(x), model.log_pdf(x), 0, "forwarded log_pdf");
        NEAR(bp.pdf(x), model.pdf(x), 0, "forwarded pdf");
        NEAR(bp.cdf(x), model.cdf(x), 0, "forwarded cdf");
        NEAR(bp.log_cdf(x), model.log_cdf(x), 0, "forwarded log_cdf");
        NEAR(bp.log_sf(x), model.log_sf(x), 0, "forwarded log_sf");
        NEAR(bp.log_pi(x), model.log_pi(x), 0, "forwarded log_pi");
    }
    NEAR(bp.quantile(0.975), model.quantile(0.975), 0, "forwarded quantile");
    NEAR(bp.shape(), 9.0, 0, "shape"); NEAR(bp.rate(), 6.5, 0, "rate");
    NEAR(bp.mean(), model.mean(), 0, "mean"); NEAR(bp.var(), model.var(), 0, "var");
    NEAR(bp.sd(), model.sd(), 0, "sd"); NEAR(bp.mode(), model.mode(), 0, "mode");
    // diagnostics forwarded from the owned executor
    CHECK(std::isfinite(bp.rhat()) && bp.rhat() != 1);
    NEAR(bp.mcse_lambda(), bp.mcse(), 0, "mcse_lambda alias of mcse()");
    CHECK(std::isfinite(bp.mean_mc()) && std::isfinite(bp.mcse()));
    CHECK(bp.n_chains() == 4 && bp.n_rows() > 0);
    CHECK(bp.axis(0).size() == bp.n_rows());
    T essum = 0;
    for (size_t j = 0; j < bp.n_chains(); ++j) {
        CHECK(bp.ess(j) > 0 && bp.accept_rate(j) >= 0);
        essum += bp.ess(j);
    }
    auto s = bp.summarize();
    NEAR(s.mean_closed, model.mean(), 0, "summary mean_closed");
    NEAR(s.sd_closed, model.sd(), 0, "summary sd_closed");
    NEAR(s.mean_mc, bp.mean_mc(), 0, "summary mean_mc");
    NEAR(s.mcse_lambda, bp.mcse(), 0, "summary mcse_lambda");
    NEAR(s.rhat, bp.rhat(), 0, "summary rhat");
    NEAR(s.ess_total, essum, 1e-12, "ess_total = sum_j ess_j");
    CHECK(s.accept_rate >= 0 && s.accept_rate <= 1);
    CHECK(s.n_rows == bp.n_rows() && s.theta.size() == bp.n_rows());
    return tst::done("bayesian_par.h");
}
