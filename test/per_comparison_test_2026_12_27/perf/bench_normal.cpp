// perf: serial normal_distribution::sample vs threadpool normal_distribution::generate
#include "stat/normal.h"
#include "stat/normal_par.h"
#include "perf_util.h"

using T = double;
static constexpr std::size_t N = 100000;
static constexpr std::size_t CHUNK = 4096;
static constexpr std::uint64_t SEED = 777;
#ifndef PERF_REPS
#define PERF_REPS 3
#endif
static constexpr int REPS = PERF_REPS;

int main() {
    pf::title("normal / generate", "n=100000, mu=1.5 sd=0.8, chunk=4096, min of 3");
    pf::note("serial uses ONE global RNG stream; parallel derives blk_seed=seed^mix64(k+1).");

    {
        lib::math::normal_distribution<T> d(T(1.5), T(0.8));
        lib::gen_xoshiro256pp<std::uint64_t> rng(SEED);
        auto [ms, v] = pf::bench(REPS, [&] {
            rng.reseed(SEED);
            return d.sample(rng, N);
        });
        (void)v;
        pf::note("serial row: informational only, NOT compared against any W.");
        pf::row("serial", 0, ms, ms, true);
    }

    std::vector<T> golden;
    double base_ms = 0;
    for (std::size_t W : {1u, 2u, 4u, 8u, 16u}) {
        lib::threadpool::normal_distribution<T> p(W);
        auto [ms, v] = pf::bench(REPS, [&] {
            return p.generate(T(1.5), T(0.8), N, SEED, CHUNK);
        });
        if (W == 1) { base_ms = ms; golden = v; }
        pf::row("par", int(W), ms, base_ms, pf::bitsame(golden, v));
    }

    // declared golden path: one block, base = seed ^ mix64(1)
    {
        pf::note("golden: n<=chunk, base=seed^mix64(1) == serial rng(seed^mix64(1))");
        const std::size_t n1 = 2048;
        const std::uint64_t derived = SEED ^ lib::mix64(1);
        lib::math::normal_distribution<T> d(T(1.5), T(0.8));
        lib::gen_xoshiro256pp<std::uint64_t> rng(derived);
        auto s = d.sample(rng, n1);
        lib::threadpool::normal_distribution<T> p(4);
        auto q = p.generate(T(1.5), T(0.8), n1, SEED, 4096);  // blk0 -> SEED^mix64(1)
        PF_BIT_SAME(s, q, "single-block normal bit-for-bit");
    }
    return pf::done("bench_normal");
}
