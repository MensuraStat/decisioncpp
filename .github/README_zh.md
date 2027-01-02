# **decisioncpp**

[English](https://github.com/MensuraStat/decisioncpp/blob/master/README.md) | 中文

纯头文件 C++20 统计库，专注**数值稳定性**、**位级一致**与**零构建依赖**。

![C++20](https://img.shields.io/badge/C%2B%2B-20-blue) ![纯头文件](https://img.shields.io/badge/header--only-yes-2ea44f?style=flat-square)
![统计库](https://img.shields.io/badge/statistics-library-blue?style=flat-square) ![许可证](https://img.shields.io/badge/license-MIT-green)
[![stat/ 头文件](https://github.com/MensuraStat/decisioncpp/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/MensuraStat/decisioncpp/actions/workflows/ci.yml?query=branch%3Amaster)

- **语言要求：** C++20 或更高版本
- **依赖：** 无（仅标准库）
- **集成方式：** 把 `stat/` 拷进你的 include 路径，无构建步骤、无需链接。[stat](https://github.com/MensuraStat/decisioncpp/tree/master/stat)
- **测试文档：** [测试文档](https://github.com/MensuraStat/decisioncpp/tree/master/test)
- **站点：** [mensurastat.github.io/decisioncpp/](https://mensurastat.github.io/decisioncpp/)

## 设计要点

**纯头文件、C++ 标准库、无第三方依赖、基于 STL 的结构**

包含**统计模型**、**统计引擎**与**统计分布**：

- MSVC 与 GCC 的测试结果一致
- 数值精度高、稳定且可复现
- 确定性种子控制与可复现的随机流
- 概念与约束（C++20）

内置线程池，用于高性能任务处理：

- 工作线程数不影响结果
- 底层线程资源管理器：
  - 并发等待任务 + 并行处理任务
  - 确定性异常传播
  - 调度解耦
  - 生命周期可控

三层结构（单向依赖）：

- `lib::tools` —— 概念、通用工具与确定性核心（xoshiro256++ / SplitMix64 种子派生）
- `lib::math` —— 统计模型、引擎与分布（`stat/...math` 与 `stat/..._model`）
- `lib::threadpool` —— 建立在前两层之上的并行执行器（`stat/..._par.h`）

每个头自带精确的 include，单个头即可拷进任意项目。

## 环境要求

需要支持 C++20 的编译器，例如：

- GCC 11+
- Clang 14+
- MSVC VS2019 16.11+（`/std:c++20`）或 VS2022 17+
- AppleClang Xcode 16+ / macOS 15 SDK

## 快速开始

第一步：把 `stat/` 拷进 include 路径，然后 `#include "stat/..."`（或直接 `#include "stat/all.h"`）。

第二步：在 `lib` 命名空间下调用所需工具，按接口传入与取出数据。

第三步：调用返回结果的函数或成员函数。

例如：

```cpp
//  示例：example.cpp
#include "stat/normal_model.h"  // 按需加入所需头文件
#include "stat/xoshiro256pp.h"
#include <vector>
#include <iostream>

int main() 
{
    lib::math::normal_model<double> m;  
    m.fit(std::vector<double>{1.0, 2.0, 3.0, 4.0});  // 收集数据
    lib::gen_xoshiro256pp<uint64_t> rng(42);         // 确定性种子（可复现的随机流）
    std::cout << m.get_mean() << " " << m.get_stddev() << " " << m.sample(rng) << "\n"; 
    // 调用成员函数输出结果
    return 0;
}
```

编译命令：`g++ -std=c++20 -I/path/to/decisioncpp -O2 -pthread example.cpp -o example`

（使用线程池时 GCC/Clang 需加 `-pthread`；MSVC 无需额外参数）

更多用法见测试文档预览：[测试文档](https://github.com/MensuraStat/decisioncpp/tree/master/test)

## AI使用

此处AI用于项目与代码审查、补充注释，并辅助起草部分实现内容。AI生成代码绝不会被直接复制：任何进入代码仓库的AI起草代码，都必须经过两条已记录路径之一——双模型共识、对每条建议的作者审查、GCC编译与运行，以及独立的MSVC交叉验证。完整披露信息请参阅项目公告。[公告](https://github.com/MensuraStat/decisioncpp/blob/master/project-announcement.txt)

作者始终秉持 : AI本质上是一台概率机器，可能会出错，每一条建议在上线前都会经过人工审核的原则

## 发布

**见此处 ->** [发布](https://github.com/MensuraStat/decisioncpp/blob/master/docs/release.md)

## 许可证

MIT 许可证（以下为具法律效力的英文原文，中文译述不替代原文）：

```
Copyright (c) 2026 MensuraStat

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
