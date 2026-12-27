// perf: serial math::bootstrap::incoming vs threadpool::bootstrap::fit, W scaling
#include "stat/bootstrap.h"
#include "stat/bootstrap_par.h"
#include "stat/thread_runner.h"
#include "perf_util.h"
#include <span>

using T = double;
static constexpr std::size_t B = 4096;
static constexpr std::size_t CHUNK = 512;     // 8 logical blocks
static constexpr std::uint64_t SEED = 777;
#ifndef PERF_REPS
#define PERF_REPS 3
#endif
static constexpr int REPS = PERF_REPS;

static auto stat = [](std::span<const T> s) {
    T a = T(0); for (T v : s) a += v; return a / T(s.size());
};

int main() {
    std::vector<T> x{1,2,3,4,5,6,7,8,9,10};
    pf::title("bootstrap / fit", "B=4096, n=10, CHUNK=512 (8 blocks), min of 3");
    pf::note("serial uses ONE global RNG stream; parallel re-seeds per block.");
    pf::note("single-block case below IS declared bit-identical (base=seed^mix64(1)).");

    {
        lib::math::bootstrap<T> b(B, SEED);
        auto [ms, v] = pf::bench(REPS, [&] {
            b.reset(); b.rng_reseed(SEED);
            b.incoming(x, B, stat);
            return b.get_all();
        });
        (void)v;
        pf::note("serial row: informational only, NOT compared against any W.");
        pf::row("serial", 0, ms, ms, true);
    }

    std::vector<T> golden;
    double base_ms = 0;
    for (std::size_t W : {1u, 2u, 4u, 8u, 16u}) {
        lib::thread_runner runner(W, 1024);   // external pool: OWNS the lifecycle
        runner.start();                       // pool construction OUTSIDE timed region
        lib::threadpool::bootstrap<T> bs(&runner, CHUNK);
        auto [ms, v] = pf::bench(REPS, [&] { return bs.fit(x, B, stat, SEED).get_all(); });
        if (W == 1) { base_ms = ms; golden = v; }
        pf::row("par", int(W), ms, base_ms, pf::bitsame(golden, v));
        // declared contract: fit() consumes ITS OWN batch (by-value return)
        PF_BIT_SAME(v, bs.get_all(), "fit consumes its own batch");
        runner.kill();
    }

    // declared golden path: one block
    {
        pf::note("golden: B<=CHUNK, base=seed^mix64(1) == serial rng(seed^mix64(1))");
        const std::size_t b1 = 512;
        const std::uint64_t derived = SEED ^ lib::mix64(1);
        lib::math::bootstrap<T> s(b1, derived);
        s.incoming(x, b1, stat);
        lib::thread_runner runner(4, 1024); runner.start();
        lib::threadpool::bootstrap<T> bs(&runner, 512);
        auto q = bs.fit(x, b1, stat, SEED).get_all();
        PF_BIT_SAME(s.get_all(), q, "single-block bootstrap bit-for-bit");
        runner.kill();
    }

    // stat_callback exceptions are propagated, never swallowed (no timing here)
    {
        lib::thread_runner runner(2, 1024); runner.start();
        lib::threadpool::bootstrap<T> bs(&runner, 64);
        bool got = false;
        try {
            bs.fit(x, 8, [](std::span<const T>) -> T { throw std::runtime_error("cb_boom"); }, 1);
        } catch (const std::runtime_error& e) { got = std::string(e.what()) == "cb_boom"; }
        PF_CHECK(got);
        runner.kill();
    }
    return pf::done("bench_bootstrap");
}
