# decisioncpp Per-File Tests

English | [中文](https://github.com/MensuraStat/decisioncpp/blob/master/test/per_file_2026_12_27/README.md)

25 headers, 25 standalone `*_test.cpp` files. **Each test includes exactly the one
`stat/*.h` it verifies** (plus `test_util.h`, which depends on no library code).
One test, one process, one independent compilation — so "every header is
self-contained" is not asserted by a static scan, it is proven by building each TU.

## Layout

Place this directory at `test/per_file/` in the repository:

```
decisioncpp/
  stat/                 # 25 headers
  test/
    per_file/
      README.md         # this file (English)
      README_zh.md      # Chinese translation
      test_util.h
      *_test.cpp        # 25 files
      run_all.sh
      RESULTS.txt       # one complete verification run, pinned at the end
```

`run_all.sh` treats `../..` as the repository root (the directory containing
`stat/`), so:

```bash
cd test/per_file
./run_all.sh
# or explicitly:      ./run_all.sh /path/to/decisioncpp
# or another compiler: CXX=clang++ ./run_all.sh
```

Build flags: `-std=c++20 -O2 -Wall -Wextra -Wpedantic -pthread -I<repo_root> -I<this_dir>`.
No framework, no third-party deps, no CMake — consistent with the library's own
`header-only / standard library only` contract. `RESULTS.txt` is the output of one
complete GCC-side run; the MSVC side still needs a separate run along the project's
established independent cross-verification path.

## Judgment conventions

- **Same-seed bit-for-bit**: `BIT_SAME` compares the bit pattern of every element
  via `std::bit_cast`; no tolerance, no approximation.
- **Worker-count independence**: every parallel header runs `W = 1 / 2 / 4 / 8`
  against the W=1 baseline bit-for-bit. W decides only which worker claims a
  block; it never enters seed derivation or indexing.
- **Identities**: `NEAR(a, b, tol, tag)` checks `|a-b| <= tol`; `tol = 0` requires
  exact equality.
- **Exceptions**: `THROWS(expr)` requires a `std::exception`; read it together with
  the contract location noted in the test.
- `elapsed_ms` is wall-clock and informational; it is excluded from the
  bit-for-bit contract and never participates in a comparison.

## Coverage matrix (what each header verifies)

| Header | Main coverage |
|---|---|
| `tools.h` | all concepts; `mulhi64` exact values/boundaries; `check_isinf_or_isnan` |
| `matrix.h` | construction/out-of-range, transpose, mul/add/sub/compare, `elementwise_min`, direct sum, row/column union, `matrix<bool>` data paths |
| `welford.h` | online mean/variance (n-1), Chan `set_diff` merging equivalent to one-pass Welford |
| `xoshiro256pp.h` | `seed()` stream, same-seed bit-for-bit, `discard`, `uniform01` grid, `mix64`/`derive_seed`, Lemire bounded draws |
| `thread_runner.h` | submit->wait_all pairing, real exception text rethrown then runner reused, contract violations throw `logic_error`, [1] cooperative stop_token, [2]/[4] cross-thread kill does not poison |
| `bootstrap.h` | channel (a) same-seed bit-for-bit, R-7 quantile, full `process()` report surface, `merge` clears `get_all`, capacity/NaN checks, three callable shapes |
| `bootstrap_model.h` | `empirical` contract, `n==0` uses the original sample size, `fit`/`fit_with`, default empty dist throws |
| `bootstrap_par.h` | `stat_callback` three shapes and deep copy, W-independence, fit consumes ITS OWN batch, full surface, exception rethrown by `wait_all` |
| `linear_regression.h` | MGS + one reorthogonalisation, `qr_ls`, WLS Jacobian and `sw` convention, ridge never penalises the intercept, score vs numeric gradient, degenerate fit is observable |
| `regression_bootstrap.h` | row bootstrap bit-for-bit, `mcse=sd/sqrt(B_valid)`, `se`/`se_mean` aliases, `bounded` |
| `linear_regression_par.h` | W-independence, `get_result` self-owning snapshot outliving the executor, compatibility overload `w=nullptr` does not segfault, full result surface |
| `montecarlofp_model.h` | 5-arg `eval_path` / `eval_path_one`, antithetic path determinism, GBM / three payoffs, `mc_estimate` |
| `montecarlofp.h` | Fn trio + model trio, same-seed bit-for-bit, Chan merge tolerance, adaptive `run_until` convergence criterion |
| `montecarlofp_par.h` | price/se/ci bit-for-bit across W, inner chunking by logical rounds never by W, `elapsed_ms` informational |
| `normal_model.h` | unfitted throws, MLE sigma (NOT the unbiased sd), same-seed sampling bit-for-bit |
| `normal.h` | identity family (`log_pdf` / `cdf+sf` / quantile inverse), score vs numeric gradient, AIC/BIC, Box-Muller |
| `normal_par.h` | W-independence, `generate_into` / `generate(welford)`, full result surface, argument checks |
| `poisson.h` | both algorithms (λ<10 / λ≥10), `cdf+sf=1`, upper-tail `expm1` path, sample moments E=Var=λ, statistics layer |
| `poisson_model.h` | fitting, forwarding, `var_of_lambda` / Wald, lower bound <= 0 throws `domain_error` |
| `poisson_par.h` | W-independence, `submit` writes CALLER memory and does NOT change `flat_` (declared convention), full result surface |
| `mcmc.h` | ctor checks, same-seed chain bit-for-bit, free statistics functions, `rhat` m<2 / degenerate, `ess_all` |
| `bayesian.h` | `alpha+Σk, beta+Σt`, six-function identities, `log_cdf(+Inf)=0` and other boundaries, GL-node-targeted grid of the large-shape asymptotic branch, MCMC participation and the two MCSE fields |
| `mcmc_par.h` | chain IS the logical block, W-independent bit-for-bit, `rhat` never the fake 1, `run_chains_from`, re-run clears derived slots |
| `bayesian_par.h` | m>=2, six forwarded functions agree with the serial model, `mcse_lambda` alias, `summarize` mirror fields and `Σ ess_j` |
| `all.h` | umbrella self-containedness, all three namespaces, integrated smoke |

## Deliberate boundaries

- `matrix<bool>` uses a `std::vector<bool>` proxy, so the tests exercise only the
  `.data[]` paths and never instantiate `T& operator()`. This is an existing type
  boundary of the library, not something this test suite rewrites.
- `thread_runner`'s queue-full `overflow_error` races with workers dequeuing, and
  nested `wait_all` needs an injected wait window; neither is asserted as an
  unreliable invariant.
- The tests assert **only contracts already written in `@note` / `@warning`**;
  they introduce no new promises on behalf of the library.
