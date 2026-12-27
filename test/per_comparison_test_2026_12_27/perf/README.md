# decisioncpp Performance Comparison Tests

English | [中文](https://github.com/MensuraStat/decisioncpp/blob/master/test/per_comparison_test_2026_12_27/perf/README_zh.md)

Seven benchmark programs. They answer **one** question: for a fixed workload and a
fixed seed, how does wall-clock change as the worker count `W` grows — **and does
the result stay bit-for-bit identical?**

## The one rule that matters

| | Status |
|---|---|
| Wall-clock (`min_ms`, `vs W=1`) | **INFORMATIONAL ONLY** — never asserted |
| Bit-for-bit identity across W | **ASSERTED** — a faster W that changes one bit is a `FAIL` |

This is deliberate. The library promises computational reproducibility, not speed:
`W` decides which worker claims a block; it never enters seed derivation or
indexing. A performance test that reported timing without the bit-check would be
measuring something the library does not promise.

## Layout and usage

```
decisioncpp/
  stat/                 # 25 headers
  test/
    per_file/           # functional per-header tests (see ../per_file/README.md)
    perf/
      README.md         # this file
      README_zh.md      # Chinese translation
      perf_util.h
      bench_*.cpp       # 7 programs
      run_perf.sh
      RESULTS.txt       # one complete run, pinned at the end
```

```bash
cd test/perf
./run_perf.sh
# explicit root:         ./run_perf.sh /path/to/decisioncpp
# more stable numbers:   PERF_REPS=7 ./run_perf.sh
# another compiler:      CXX=clang++ ./run_perf.sh
```

Build flags: `-std=c++20 -O2 -Wall -Wextra -Wpedantic -pthread -I<root> -I<dir> -DPERF_REPS=3`.
No framework, no third-party deps, no CMake — consistent with `header-only /
standard library only`. `RESULTS.txt` is one complete GCC-side run; the MSVC side
still needs a separate run along the project's established independent
cross-verification path.

## Measurement conventions

- Timer: `std::chrono::steady_clock`. **min of `PERF_REPS` timed runs** (default 3),
  plus one **untimed warmup**, to reduce scheduling/cache noise.
- **Pool construction / `start()` / `kill()` are OUTSIDE the timed region.** The
  number measures steady-state `run()` wall-clock, not one-off thread startup.
  Executors are constructed once per W, then reused across reps.
- Every timed run is given the **same explicit non-zero seed** so all reps do
  identical work. `seed == 0` (fresh `lib::seed()` stream) is never benchmarked.
- `W` sweep: `1 / 2 / 4 / 8 / 16`. `vs W=1` is `W1_ms / W_ms` (higher = faster).
- `elapsed_ms` inside library results is wall-clock too; it is excluded from the
  bit-for-bit contract and never participates in a comparison.

## Coverage matrix

| Program | Workload | Bit-check |
|---|---|---|
| `bench_montecarlo.cpp` | Fn `paths=100000`; model GBM 4 steps `paths=20000`; chunk 4096 | `price/se/ci_low/ci_high` vs W=1, plus single-block golden |
| `bench_normal.cpp` | Box-Muller `n=100000`, chunk 4096 | full sample vector vs W=1, plus single-block golden |
| `bench_poisson.cpp` | Knuth `λ=7, n=100000`; Ahrens-Dieter `λ=20, n=50000`; chunk 4096 | full sample vector vs W=1, plus single-block golden |
| `bench_bootstrap.cpp` | `B=4096, n=10`, CHUNK 512 (8 blocks) | replicates vs W=1; `fit` consumes its own batch; single-block golden; exception propagation |
| `bench_regression.cpp` | `B=512` single-block golden; `B=4096` 2-block sweep | raw-seed golden path; flat replicates vs W=1; `failed()==0` |
| `bench_mcmc.cpp` | `m=4` chains, `n_iter=4000`, `thin=10` | diagnostic digest (`axis(0)`, `rhat`, `mean_mc`, `mcse`, per-chain `ess`/`accept_rate`) vs W=1 |
| `bench_bayesian.cpp` | `m=4` chains, `n_iter=4000`, `thin=10` | `summarize()` digest vs W=1; `mcse_lambda` alias; forwarded six functions == serial model |

`W=1` is the baseline. For every other W the produced vector (or a digest of all
diagnostics) is compared with `std::bit_cast` on each element — no tolerance, no
approximation.

## Three kinds of "serial vs parallel" (read this before comparing columns)

The serial rows are **context only** and are never cross-compared. There are three
distinct situations, all declared in the headers' `@note` blocks:

1. **Different stream by design** (`montecarlo`, `normal`, `poisson`, `bootstrap`):
   the serial engine runs ONE global RNG stream; each parallel block re-seeds from
   `base ^ mix64(blk+1)`. Multi-block serial/parallel bit-identity is **not** a
   library promise. Only the `range <= chunk` single-block case is declared
   identical, and each program asserts it with `base` set so that
   `blk0_seed = base ^ mix64(1) == serial_rng_seed`.
2. **Declared golden path** (`regression`): `nblk==1` with
   `base = seed ^ mix64(1)` reproduces the serial raw-seed stream bit-for-bit;
   `bench_regression` asserts the whole flat replicate array, not just a scalar.
3. **No serial equivalent object** (`mcmc`, `bayesian`): the parallel side is an
   `m>=2` multi-chain executor with `rhat`, per-chain ESS and chain-major pooled
   diagnostics. The serial side is one chain with no such report. They are marked
   `serial*` and are not comparable.

## What the numbers mean (and do not mean)

One recorded run: GCC 11.4.0, `-O2`, **3 logical CPUs visible**, `PERF_REPS=3`.

- Compute-bound kernels scale: `poisson λ=20` `3.10x` at W=8, `normal` `2.69x`,
  `poisson λ=7` `2.77x` at W=4, `mcmc` `2.03x` at W=4.
- Lightweight kernels do **not** scale: the Fn-only Monte Carlo kernel is dominated
  by pool overhead (`0.63x`–`0.95x` for W>1). Parallelism is not a free win.
- W beyond the core count is allowed by the contract but costs wall-clock:
  `bootstrap` at W=16 drops to `0.18x` of W=1; `mcmc` to `0.92x`. Diagnostics stay
  bit-for-bit identical in every one of those rows.

**These are not performance guarantees.** They depend on core count, load, cache
state, allocator and compiler. Re-run `./run_perf.sh` on your own machine; the
output that is reproducible across machines is the `bit-for-bit` column.

## Deliberate boundaries

- No timing thresholds, no regression gate on `min_ms`, no p-values. Wall-clock is
  printed, never judged.
- No third-party benchmark framework; no CPU pinning, no `taskset`, no frequency
  governor control.
- The tests assert **only contracts already written in `@note` / `@warning`**.
  They introduce no new promises on behalf of the library — in particular no
  speedup claim.
