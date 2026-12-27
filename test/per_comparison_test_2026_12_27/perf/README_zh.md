# decisioncpp 性能对比测试

[English](https://github.com/MensuraStat/decisioncpp/blob/master/test/per_comparison_test_2026_12_27/perf/README.md) | 中文

七个基准程序，只回答**一个**问题：固定工作量、固定 seed 下，worker 数 `W` 增长时墙钟怎么变——**以及结果是否仍然逐位一致**。

## 唯一要紧的一条规矩

| | 性质 |
|---|---|
| 墙钟（`min_ms`、`vs W=1`） | **仅信息性**，绝不参与断言 |
| 跨 W 的逐位一致 | **硬断言**，某个 W 更快但变了一个 bit 就是 `FAIL` |

这是刻意的。库承诺的是计算路径上的工程可复现性，不是速度：`W` 只决定谁领块，不进派生与下标。只报时间不验位的性能测试，测的是库没承诺过的东西。

## 目录与跑法

```
decisioncpp/
  stat/                 # 25 个头
  test/
    per_file/           # 逐文件功能测试（见 ../per_file/README.md）
    perf/
      README.md         # 英文
      README_zh.md      # 本文件
      perf_util.h
      bench_*.cpp       # 7 个程序
      run_perf.sh
      RESULTS.txt       # 一次完整运行，钉在文件尾
```

```bash
cd test/perf
./run_perf.sh
# 显式指定根：      ./run_perf.sh /path/to/decisioncpp
# 数字更稳：        PERF_REPS=7 ./run_perf.sh
# 换编译器：        CXX=clang++ ./run_perf.sh
```

编译口径：`-std=c++20 -O2 -Wall -Wextra -Wpedantic -pthread -I<root> -I<dir> -DPERF_REPS=3`。
零框架、零第三方依赖、零 CMake——跟 `header-only / standard library only` 一致。
`RESULTS.txt` 是 GCC 侧一次完整运行的输出；MSVC 侧仍需按项目既定的独立交叉核验路径另跑。

## 计时口径

- 计时器 `std::chrono::steady_clock`，取 **`PERF_REPS` 次计时运行的最小值**（默认 3），
  外加一次**不计时的预热**，压调度/缓存噪声。
- **池构造 / `start()` / `kill()` 在计时区之外**，测的是稳态 `run()` 墙钟，不是一次性的线程启动开销。
  每个 W 只构造一次 executor，reps 内复用。
- 每次计时运行都给**同一个显式非零 seed**，保证各 rep 做完全相同的功；
  `seed == 0`（新 `lib::seed()` 流）不进基准。
- `W` 扫描：`1 / 2 / 4 / 8 / 16`；`vs W=1` 为 `W1_ms / W_ms`（越大越快）。
- 库结果里的 `elapsed_ms` 同样是墙钟，排除在逐位契约之外，不参与比较。

## 覆盖矩阵

| 程序 | 工作量 | 逐位核验 |
|---|---|---|
| `bench_montecarlo.cpp` | Fn `paths=100000`；model GBM 4 步 `paths=20000`；chunk 4096 | `price/se/ci_low/ci_high` 对 W=1，外加单块 golden |
| `bench_normal.cpp` | Box-Muller `n=100000`，chunk 4096 | 整条样本向量对 W=1，外加单块 golden |
| `bench_poisson.cpp` | Knuth `λ=7, n=100000`；Ahrens-Dieter `λ=20, n=50000`；chunk 4096 | 整条样本向量对 W=1，外加单块 golden |
| `bench_bootstrap.cpp` | `B=4096, n=10`，CHUNK 512（8 块） | replicates 对 W=1；fit 消费自己那批；单块 golden；异常传播 |
| `bench_regression.cpp` | `B=512` 单块 golden；`B=4096` 双块扫描 | raw-seed golden path；flat replicates 对 W=1；`failed()==0` |
| `bench_mcmc.cpp` | `m=4` 链，`n_iter=4000`，`thin=10` | 诊断摘要（`axis(0)`、`rhat`、`mean_mc`、`mcse`、每链 `ess`/`accept_rate`）对 W=1 |
| `bench_bayesian.cpp` | `m=4` 链，`n_iter=4000`，`thin=10` | `summarize()` 摘要对 W=1；`mcse_lambda` 别名；六函数转发与串行一致 |

以 `W=1` 为基线，其余 W 产出的向量（或全部诊断拼成的摘要）逐元素用 `std::bit_cast` 比位型，
无容差、无近似。

## 三种「串行 vs 并行」，比对列之前先读这段

串行行**仅供参照，从不参与交叉比对**。头文件 `@note` 里已声明三种不同情形：

1. **流本来就不同**（`montecarlo` / `normal` / `poisson` / `bootstrap`）：
   串行是一条全局 RNG 流，并行每块 `base ^ mix64(blk+1)` 重播种。
   多块时「串行/并行逐位一致」**不是库的承诺**。只有 `range <= chunk` 的单块情形被声明为一致，
   各程序都断言了它，且把 `base` 设成让 `blk0_seed = base ^ mix64(1) == 串行 rng seed`。
2. **声明过的 golden path**（`regression`）：`nblk==1` 且 `base = seed ^ mix64(1)` 时
   逐位复现串行 raw-seed 流；`bench_regression` 验的是整块 flat replicates，不是一个标量。
3. **没有串行对等物**（`mcmc` / `bayesian`）：并行侧是 `m>=2` 多链执行器，
   带 `rhat`、每链 ESS、chain-major 汇总诊断；串行侧是单链，没有这类报表。
   标为 `serial*`，不可比。

## 数字说明什么、不说明什么

记录的一次运行：GCC 11.4.0、`-O2`、**可见 3 个逻辑 CPU**、`PERF_REPS=3`。

- 计算密集的核能扩：`poisson λ=20` 在 W=8 达 `3.10x`，`normal` `2.69x`，
  `poisson λ=7` 在 W=4 达 `2.77x`，`mcmc` 在 W=4 达 `2.03x`。
- 轻量核不扩：纯 Fn 蒙特卡洛被池开销吃掉，W>1 只有 `0.63x`–`0.95x`。并行不是白拿的。
- W 超过核数，契约允许但墙钟要付账：`bootstrap` 在 W=16 掉到 W=1 的 `0.18x`，
  `mcmc` 掉到 `0.92x`。**这些行的诊断仍然逐位一致**。

**这些不是性能保证。** 它们取决于核数、负载、缓存状态、分配器和编译器。
请在自己机器上重跑 `./run_perf.sh`；能跨机器复现的输出是 `bit-for-bit` 那一列。

## 刻意的边界

- 不设耗时阈值、不做 `min_ms` 回归门禁、不算 p 值。墙钟只打印，不评判。
- 不引第三方 benchmark 框架；不绑核、不 `taskset`、不控频率调节器。
- 测试**只断言已写在 `@note` / `@warning` 里的契约**，不替库新增承诺——尤其不新增任何加速比承诺。
