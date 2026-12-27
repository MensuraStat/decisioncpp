// perf: serial regression_bootstrap::run vs threadpool::ols_regression::run, W scaling
#include "stat/regression_bootstrap.h"
#include "stat/linear_regression_par.h"
#include "perf_util.h"

using T = double;
static constexpr std::size_t N = 30;
static constexpr std::size_t P = 2;
static constexpr std::uint64_t SEED = 4242;
#ifndef PERF_REPS
#define PERF_REPS 3
#endif
static constexpr int REPS = PERF_REPS;

int main() {
    lib::math::matrix<T> X(N, P);
    std::vector<T> y(N);
    for (std::size_t i = 0; i < N; ++i) {
        X(i,0) = 1; X(i,1) = T(i) / T(10);
        y[i] = T(2) + T(0.75) * X(i,1) + T(i % 3) * T(0.02);
    }

    // ---- single-block declared golden path ----
    pf::title("regression / golden", "B=512, n=30, p=2, one block (chunk_for=2184), min of 3");
    pf::note("@note: nblk==1 with base=seed^mix64(1) is the raw-seed golden path.");
    {
        auto sr = lib::math::regression_bootstrap<T>::run(X, y, 512, SEED);
        std::vector<T> flat_sr(512 * P);
        for (std::size_t j = 0; j < P; ++j)
            for (std::size_t b = 0; b < 512; ++b) flat_sr[b * P + j] = sr.replicates[j][b];

        const std::uint64_t base = SEED ^ lib::mix64(1);
        lib::threadpool::ols_regression<T> p(4);
        auto [ms, v] = pf::bench(REPS, [&] { return p.run(X, y, 512, base); });
        PF_BIT_SAME(flat_sr, v, "raw-seed golden path bit-for-bit");
        pf::row("par(golden)", 4, ms, ms, true);
    }

    // ---- multi-block W scaling ----
    pf::title("regression / multi-block", "B=4096, n=30, p=2, chunk_for=2184 (2 blocks), min of 3");
    std::vector<T> golden;
    double base_ms = 0;
    for (std::size_t W : {1u, 2u, 4u, 8u, 16u}) {
        lib::threadpool::ols_regression<T> p(W);   // owns its runner; built OUTSIDE timing
        auto [ms, v] = pf::bench(REPS, [&] { return p.run(X, y, 4096, SEED); });
        if (W == 1) { base_ms = ms; golden = v; }
        pf::row("par", int(W), ms, base_ms, pf::bitsame(golden, v));
        auto r = p.get_result();
        PF_CHECK(r.failed() == 0);
    }
    return pf::done("bench_regression");
}
