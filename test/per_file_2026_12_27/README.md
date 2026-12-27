# decisioncpp 逐文件测试（per-file tests）

[English](https://github.com/MensuraStat/decisioncpp/blob/master/test/per_file_2026_12_27/English.md) | 中文

25 个头文件，25 个独立 `*_test.cpp`。**每个测试只包含它要验证的那一个 `stat/*.h`**
（外加不依赖任何库代码的 `test_util.h`），一个测试一个进程、一次独立编译 —— 所以
「逐头自包含」不是靠静态扫描声明的，而是每个 TU 真编出来的。

## 目录约定

把本目录放到仓库的 `test/per_file/`：

```
decisioncpp/
  stat/                 # 25 个头
  test/
    per_file/
      README.md
      test_util.h
      *_test.cpp         # 25 个
      run_all.sh
      RESULTS.txt        # 一次完整验证的输出，钉在这里
```

`run_all.sh` 默认把 `../..` 当仓库根（即包含 `stat/` 的目录），所以直接：

```bash
cd test/per_file
./run_all.sh
# 也可显式指定： ./run_all.sh /path/to/decisioncpp
# 换编译器：      CXX=clang++ ./run_all.sh
```

编译口径：`-std=c++20 -O2 -Wall -Wextra -Wpedantic -pthread -I<repo_root> -I<本目录>`。
零框架、零第三方依赖、零 CMake —— 跟库本身 `header-only / standard library only` 一致。
`RESULTS.txt` 是 GCC 侧一次完整运行的输出；MSVC 侧仍需按项目既定的独立交叉核验路径另跑。

## 判定口径

- **同 seed 逐位**：`BIT_SAME` 用 `std::bit_cast` 比每个元素的位型，不做容差近似。
- **W 无关**：并行头统一跑 `W = 1 / 2 / 4 / 8`，与 W=1 基线逐位对拍；W 只决定谁领块，不进派生与下标。
- **恒等式**：`NEAR(a, b, tol, tag)` 用 `|a-b| <= tol`，tol=0 即要求逐位相等。
- **异常**：`THROWS(expr)` 只要求抛出 `std::exception`，配合文案里注明的契约位置读。
- `elapsed_ms` 属于墙钟、信息性，排除在逐位契约之外，不参与对拍。

## 覆盖矩阵（每头主要验什么）

| 头 | 主要覆盖 |
|---|---|
| `tools.h` | 全部 concept、`mulhi64` 精确值/边界、`check_isinf_or_isnan` |
| `matrix.h` | 构造/越界、转置、乘/加减/比较、`elementwise_min`、直和、行列拼接、`matrix<bool>` 数据路径 |
| `welford.h` | 在线均值/方差(n-1)、Chan `set_diff` 合并等价一次性 Welford |
| `xoshiro256pp.h` | `seed()` 流、同 seed 逐位、`discard`、`uniform01` 网格、`mix64`/`derive_seed`、Lemire 有界 |
| `thread_runner.h` | submit→wait_all 配对、异常原文重抛后复用、契约违规抛 `logic_error`、[1] stop_token 协作、[2]/[4] 跨线程 kill 不毒化 |
| `bootstrap.h` | 通道 (a) 同 seed 逐位、R-7 分位、`process()` 报表全套、`merge` 清 `get_all`、容量/NaN 检查、三种 callable 形态 |
| `bootstrap_model.h` | `empirical` 契约、`n==0` 用原样本量、`fit`/`fit_with`、默认空 dist 抛异常 |
| `bootstrap_par.h` | `stat_callback` 三形态与深拷贝、W 无关、fit 消费自己那批、全表面、异常由 `wait_all` 重抛 |
| `linear_regression.h` | MGS+一次重正交、`qr_ls`、WLS Jacobian 与 `sw` 口径、ridge 不罚截距、score 对数值梯度、退化拟合可观察 |
| `regression_bootstrap.h` | 行 bootstrap 逐位、`mcse=sd/sqrt(B_valid)`、`se`/`se_mean` 别名、`bounded` 有界 |
| `linear_regression_par.h` | W 无关、`get_result` 自持快照活过 executor、兼容重载 `w=nullptr` 不段错误、全套 result 表面 |
| `montecarlofp_model.h` | 5-arg `eval_path`/`eval_path_one`、对偶变量路径确定性、GBM/三种 payoff、`mc_estimate` |
| `montecarlofp.h` | Fn 三件套 + model 三件套、同 seed 逐位、Chan 合并容差、自适应 `run_until` 收敛判据 |
| `montecarlofp_par.h` | price/se/ci 跨 W 逐位、逻辑轮次不按 W 切、`elapsed_ms` 信息性 |
| `normal_model.h` | 未 fitted 抛、MLE sigma（非无偏 sd）、同 seed 采样逐位 |
| `normal.h` | 六类恒等（`log_pdf`/`cdf+sf`/分位互逆）、score 对数值梯度、AIC/BIC、Box-Muller |
| `normal_par.h` | W 无关、`generate_into`/`generate(welford)`、result 全套、参数校验 |
| `poisson.h` | 两种算法（λ<10 / λ≥10）、`cdf+sf=1`、上尾 `expm1` 路径、样本矩 E=Var=λ、统计层 |
| `poisson_model.h` | 拟合、转发、`var_of_lambda`/Wald、下界≤0 抛 `domain_error` |
| `poisson_par.h` | W 无关、`submit` 写调用方内存且不改 `flat_` 的声明口径、result 全套 |
| `mcmc.h` | ctor 校验、同 seed 链逐位、自由统计函数、`rhat` m<2/退化、`ess_all` |
| `bayesian.h` | `alpha+Σk, beta+Σt`、六函数恒等、`log_cdf(+Inf)=0` 等边界、大 shape 渐近分支的 GL 节点定向网格、MCMC 参与与双 MCSE |
| `mcmc_par.h` | 链即逻辑块、W 无关逐位、`rhat` 非假 1、`run_chains_from`、re-run 清派生 |
| `bayesian_par.h` | m>=2、六函数转发与串行一致、`mcse_lambda` 别名、`summarize` 镜像字段与 `Σ ess_j` |
| `all.h` | 伞形自包含、三命名空间综合冒烟 |

## 刻意的边界

- `matrix<bool>` 用 `std::vector<bool>` 代理，测试只走 `.data[]` 路径，不实例化 `T& operator()`；
  这是库既有的类型边界，不在本次测试范围内改写。
- `thread_runner` 的队列满 `overflow_error` 与 worker 取任务存在竞态，不做不可靠断言；
  `nested wait_all` 需要插入等待窗口，同样不构造。
- 测试只断言**已经写在 `@note` / `@warning` 里的契约**，不替库新增承诺。
