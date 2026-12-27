// perf: serial poisson_distribution::sample vs threadpool poisson_distribution::generate
#include "stat/poisson.h"
#include "stat/poisson_par.h"
#include "perf_util.h"

using T = double;
static constexpr std::size_t N = 100000;
static constexpr std::size_t CHUNK = 4096;
static constexpr std::uint64_t SEED = 4242;
#ifndef PERF_REPS
#define PERF_REPS 3
#endif
static constexpr int REPS = PERF_REPS;

int main() {
    pf::title("poisson / generate", "lambda=7 (Knuth), n=100000, chunk=4096, min of 3");
    pf::note("serial uses ONE global RNG stream; parallel derives blk_seed=seed^mix64(k+1).");

    {
        lib::math::poisson_distribution<T> d(T(7));
        lib::gen_xoshiro256pp<std::uint64_t> rng(SEED);
        auto [ms, v] = pf::bench(REPS, [&] {
            rng.reseed(SEED);
            std::vector<T> out(N);
            for (std::size_t i = 0; i < N; ++i) out[i] = static_cast<T>(d.sample(rng));
            return out;
        });
        (void)v;
        pf::note("serial row: informational only, NOT compared against any W.");
        pf::row("serial", 0, ms, ms, true);
    }

    std::vector<T> golden;
    double base_ms = 0;
    for (std::size_t W : {1u, 2u, 4u, 8u, 16u}) {
        lib::threadpool::poisson_distribution<T> p(W);
        auto [ms, v] = pf::bench(REPS, [&] {
            return p.generate(T(7), N, SEED, CHUNK);
        });
        if (W == 1) { base_ms = ms; golden = v; }
        pf::row("par", int(W), ms, base_ms, pf::bitsame(golden, v));
    }

    // declared golden path: one block, base = seed ^ mix64(1)
    {
        pf::note("golden: n<=chunk, base=seed^mix64(1) == serial rng(seed^mix64(1))");
        const std::size_t n1 = 2048;
        const std::uint64_t derived = SEED ^ lib::mix64(1);
        lib::math::poisson_distribution<T> d(T(7));
        lib::gen_xoshiro256pp<std::uint64_t> rng(derived);
        std::vector<T> s(n1);
        for (std::size_t i = 0; i < n1; ++i) s[i] = static_cast<T>(d.sample(rng));
        lib::threadpool::poisson_distribution<T> p(4);
        auto q = p.generate(T(7), n1, SEED, 4096);  // blk0 -> SEED^mix64(1)
        PF_BIT_SAME(s, q, "single-block poisson bit-for-bit");
    }

    // second algorithm branch (lambda >= 10) -- same W scaling, different kernel
    pf::title("poisson / generate", "lambda=20 (Ahrens-Dieter), n=50000, chunk=4096, min of 3");
    std::vector<T> g2;
    double b2 = 0;
    for (std::size_t W : {1u, 2u, 4u, 8u, 16u}) {
        lib::threadpool::poisson_distribution<T> p(W);
        auto [ms, v] = pf::bench(REPS, [&] {
            return p.generate(T(20), 50000, SEED, CHUNK);
        });
        if (W == 1) { b2 = ms; g2 = v; }
        pf::row("par", int(W), ms, b2, pf::bitsame(g2, v));
    }
    return pf::done("bench_poisson");
}
