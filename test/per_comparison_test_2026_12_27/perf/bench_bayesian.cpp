// perf: serial bayesian posterior vs bayesian_par multi-chain, W scaling
#include "stat/bayesian.h"
#include "stat/bayesian_par.h"
#include "perf_util.h"

using T = double;
static constexpr std::size_t M = 4;
static constexpr std::uint64_t BASE = 2024;
#ifndef PERF_REPS
#define PERF_REPS 3
#endif
static constexpr int REPS = PERF_REPS;

static lib::math::bayesian<T> make_model() {
    lib::math::bayesian<T> b(T(2), T(3));
    b.update(4, T(2)); b.update(3, T(1.5));
    return b;
}

template <class P>
static std::vector<T> digest(const P& p) {
    auto s = p.summarize();
    std::vector<T> d = s.theta;
    d.push_back(s.mean_closed); d.push_back(s.sd_closed);
    d.push_back(s.mean_mc);     d.push_back(s.mcse_lambda);
    d.push_back(s.rhat);        d.push_back(s.ess_total);
    d.push_back(s.accept_rate);
    for (std::size_t j = 0; j < p.n_chains(); ++j) d.push_back(p.ess(j));
    return d;
}

int main() {
    lib::math::mcmcconfig<T> cfg;
    cfg.n_iter = 4000; cfg.burn_in = 200; cfg.thin = 10; cfg.sigma = T(0.6); cfg.seed = 7;
    auto model = make_model();

    pf::title("bayesian / run_chains", "m=4 chains, n_iter=4000, thin=10, min of 3");
    pf::note("serial run_posterior is ONE chain (no rhat); bayesian_par is m>=2 chains.");
    pf::note("=> different contracts, listed for context only, not cross-compared.");
    {
        auto [ms, s] = pf::bench(REPS, [&] {
            return model.summarize_posterior(cfg, std::vector<T>{T(0)});
        });
        (void)s;
        pf::row("serial*", 0, ms, ms, true);
    }

    std::vector<T> golden;
    double base_ms = 0;
    for (std::size_t W : {1u, 2u, 4u, 8u, 16u}) {
        lib::threadpool::bayesian<T> bp(model, cfg, M, W, BASE); // pool OUTSIDE timing
        auto [ms, d] = pf::bench(REPS, [&] {
            bp.run_chains(std::vector<T>{T(0)});
            return digest(bp);
        });
        if (W == 1) { base_ms = ms; golden = d; }
        pf::row("par", int(W), ms, base_ms, pf::bitsame(golden, d));
        PF_SAME(bp.mcse_lambda(), bp.mcse(), "mcse_lambda alias of mcse");
        PF_CHECK(std::isfinite(bp.rhat()) && bp.rhat() != T(1));
    }

    // forwarded six functions are the SERIAL model's, independent of W
    {
        lib::threadpool::bayesian<T> bp(model, cfg, M, 2, BASE);
        for (T x : {T(0.3), T(1), T(2)}) {
            PF_SAME(bp.log_pdf(x),   model.log_pdf(x),   "forwarded log_pdf");
            PF_SAME(bp.pdf(x),       model.pdf(x),       "forwarded pdf");
            PF_SAME(bp.log_cdf(x),   model.log_cdf(x),   "forwarded log_cdf");
            PF_SAME(bp.cdf(x),       model.cdf(x),       "forwarded cdf");
            PF_SAME(bp.log_sf(x),    model.log_sf(x),    "forwarded log_sf");
            PF_SAME(bp.log_pi(x),    model.log_pi(x),    "forwarded log_pi");
        }
        PF_SAME(bp.quantile(T(0.975)), model.quantile(T(0.975)), "forwarded quantile");
    }
    return pf::done("bench_bayesian");
}
