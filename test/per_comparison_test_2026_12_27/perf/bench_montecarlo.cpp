// perf: serial montecarlofp vs parallel montecarlofp (Fn + model), W scaling
#include "stat/montecarlofp.h"
#include "stat/montecarlofp_par.h"
#include "perf_util.h"
#include <string>

using T = double;
static constexpr std::size_t N = 100000;
static constexpr std::size_t CHUNK = 4096;
static constexpr std::uint64_t SEED = 123;
#ifndef PERF_REPS
#define PERF_REPS 3
#endif
static constexpr int REPS = PERF_REPS;

static auto fn = [](lib::gen_xoshiro256pp<std::uint64_t>& r) { return r.uniform01(); };

int main() {
    pf::title("montecarlo / Fn", "paths=100000, chunk=4096, min of 3, warmup=1");
    pf::note("serial uses ONE global RNG stream; parallel re-seeds per block.");
    pf::note("=> multi-block serial/parallel bit-identity is NOT a library promise.");

    // serial baseline (informational only, different stream by design)
    {
        lib::math::montecarlofp<T> mc(SEED);
        auto [ms, r] = pf::bench(REPS, [&] {
            mc.rng_reseed(SEED);              // same work on every timed run
            return mc.run(N, fn);
        });
        (void)r;
        pf::note("serial row: informational only, NOT compared against any W.");
        pf::row("serial", 0, ms, ms, true);
    }

    std::vector<T> golden;
    double base_ms = 0;
    for (std::size_t W : {1u, 2u, 4u, 8u, 16u}) {
        lib::threadpool::montecarlofp<T> p(W);   // pool construction: timed OUTSIDE
        p.rng_reseed(SEED);
        auto [ms, r] = pf::bench(REPS, [&] {
            p.rng_reseed(SEED);
            return p.run(N, fn, T(1.96), 0, CHUNK);
        });
        if (W == 1) { base_ms = ms; golden = std::vector<T>{r.price, r.se, r.ci_low, r.ci_high}; }
        const bool v = pf::bitsame(golden, std::vector<T>{r.price, r.se, r.ci_low, r.ci_high});
        pf::row("par(Fn)", int(W), ms, base_ms, v);
    }

    // declared golden path: ONE block, base = seed ^ mix64(1), equals serial reseed.
    {
        pf::note("golden: range<=chunk, base=seed^mix64(1) == serial rng(seed^mix64(1))");
        const std::size_t n1 = 2048;
        const std::uint64_t derived = SEED ^ lib::mix64(1);
        lib::math::montecarlofp<T> s(derived);
        auto sr = s.run(n1, fn);
        lib::threadpool::montecarlofp<T> p(4);
        auto pr = p.run(n1, fn, T(1.96), SEED, 4096);   // blk0 -> SEED^mix64(1) == derived
        PF_SAME(sr.price, pr.price, "single-block price");
        PF_SAME(sr.se, pr.se, "single-block se");
        PF_SAME(sr.ci_low, pr.ci_low, "single-block ci_low");
        PF_CHECK(sr.paths == pr.paths);
    }

    // model overload: GBM 4 steps, heavier kernel, same W scaling
    pf::title("montecarlo / model", "GBM steps=4, paths=20000, chunk=4096, min of 3");
    lib::math::gbm_model<T> gbm(100, 0.05, 0.01, 0.2);
    lib::math::terminal_payoff<T> call(100);
    lib::math::mc_config<T> cfg; cfg.steps = 4;
    std::vector<T> mgold;
    double mbase = 0;
    for (std::size_t W : {1u, 2u, 4u, 8u, 16u}) {
        lib::threadpool::montecarlofp<T> p(W);
        auto [ms, r] = pf::bench(REPS, [&] {
            p.rng_reseed(SEED);
            return p.run(20000, gbm, call, cfg, 0, CHUNK);
        });
        if (W == 1) { mbase = ms; mgold = std::vector<T>{r.price, r.se, r.ci_low, r.ci_high}; }
        const bool v = pf::bitsame(mgold, std::vector<T>{r.price, r.se, r.ci_low, r.ci_high});
        pf::row("par(model)", int(W), ms, mbase, v);
    }
    return pf::done("bench_montecarlo");
}
