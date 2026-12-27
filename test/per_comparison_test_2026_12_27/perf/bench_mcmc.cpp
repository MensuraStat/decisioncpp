// perf: multi-chain MCMC executor W scaling, with diagnostics bit-checks
#include "stat/mcmc.h"
#include "stat/mcmc_par.h"
#include "perf_util.h"

using T = double;
static constexpr std::size_t M = 4;
static constexpr std::uint64_t BASE = 2024;
#ifndef PERF_REPS
#define PERF_REPS 3
#endif
static constexpr int REPS = PERF_REPS;

static auto log_pi = [](const std::vector<T>& x) { return T(-0.5) * x[0] * x[0]; };

// diagnostics digest: everything that must be W-independent, one vector
template <class P>
static std::vector<T> digest(const P& p) {
    std::vector<T> d = p.axis(0);
    d.push_back(p.rhat());
    d.push_back(p.mean_mc());
    d.push_back(p.mcse());
    for (std::size_t j = 0; j < p.n_chains(); ++j) {
        d.push_back(p.ess(j));
        d.push_back(p.accept_rate(j));
    }
    return d;
}

int main() {
    lib::math::mcmcconfig<T> cfg;
    cfg.n_iter = 4000; cfg.burn_in = 200; cfg.thin = 10; cfg.sigma = T(0.6); cfg.seed = 7;

    pf::title("mcmc / run_chains", "m=4 chains, n_iter=4000, thin=10, min of 3");
    pf::note("serial single-chain run is listed for context ONLY: multi-chain rhat/ess");
    pf::note("and chain-major pooled diagnostics have no serial equivalent object.");
    {
        lib::math::mcmc<T> s(cfg);
        auto [ms, r] = pf::bench(REPS, [&] {
            lib::math::mcmc<T> one(cfg);
            return one.run(log_pi, std::vector<T>{T(0)});
        });
        (void)s; (void)r;
        pf::note("serial(1 chain) row: different contract, NOT compared against any W.");
        pf::row("serial*", 0, ms, ms, true);
    }

    std::vector<T> golden;
    double base_ms = 0;
    for (std::size_t W : {1u, 2u, 4u, 8u, 16u}) {
        lib::threadpool::mcmc<T> mp(cfg, M, W, BASE);  // pool built OUTSIDE timing
        auto [ms, d] = pf::bench(REPS, [&] {
            mp.run_chains(log_pi, std::vector<T>{T(0)});
            return digest(mp);
        });
        if (W == 1) { base_ms = ms; golden = d; }
        pf::row("par", int(W), ms, base_ms, pf::bitsame(golden, d));
        PF_CHECK(mp.rhat() != T(1));   // never the fake T(1) of rhat(m<2)
    }
    return pf::done("bench_mcmc");
}
