
# **decisioncpp**

   English | [中文](https://github.com/MensuraStat/decisioncpp/blob/master/.github/README_zh.md)

   Header-only C++20 statistics library focused on **numerical stability**,
   **bit-for-bit reproducibility**, and **zero build dependencies**.

   ![C++20](https://img.shields.io/badge/C%2B%2B-20-blue) ![header-only](https://img.shields.io/badge/header--only-yes-2ea44f?style=flat-square)
   ![Statistics](https://img.shields.io/badge/statistics-library-blue?style=flat-square) ![License](https://img.shields.io/badge/license-MIT-green)
   [![stat/ headers](https://github.com/MensuraStat/decisioncpp/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/MensuraStat/decisioncpp/actions/workflows/ci.yml?query=branch%3Amaster)

  - **Language:** C++20 or later
  - **Dependencies:** None (standard library only)
  - **Integration:** Copy `stat/` into your include path. No build step, no linking. [stat](https://github.com/MensuraStat/decisioncpp/tree/master/stat)
  - **Test document:** [test document](https://github.com/MensuraStat/decisioncpp/tree/master/test)
  - **Site:** [mensurastat.github.io/decisioncpp/](https://mensurastat.github.io/decisioncpp/)

## Design highlights

The library is header-only, uses only the C++ standard library, has no third-party dependencies, and follows an STL-based structure.

It provides **statistical models**, **statistical engines**, and **statistical distributions**:
 - MSVC and GCC test results are consistent
 - High numerical accuracy, stability and reproducibility
 - Deterministic seed control and reproducible random streams
 - Concepts and constraints (C++20)

A built-in thread pool handles high-performance task processing:
  - Worker count does not affect results
  - Underlying thread resource manager:
     - Concurrent waiting tasks + parallel processing tasks
     - Deterministic exception propagation
     - Scheduling decoupling
     - Controllable lifecycle

Three-layer structure (one-way dependencies):
- `lib::tools` — concepts, general utilities, and the determinism core
  (xoshiro256++ / SplitMix64 seeding)
- `lib::math` — statistical models, engines, and distributions (`stat/...math` and `stat/..._model`)
- `lib::threadpool` — parallel executors built on the two layers (`stat/..._par.h`)

Each header carries its own exact set of includes, so any single header can be copied into any project.

## Environment

Requires a C++20-capable compiler, for example:
  - GCC 11+
  - Clang 14+
  - MSVC VS2019 16.11+ (/std:c++20) or VS2022 17+
  - AppleClang Xcode 16+ / macOS 15 SDK

## Quick Start

First: copy `stat/` into your include path, then `#include "stat/..."` (or `#include "stat/all.h"` directly).

Then: call the tools you need under the `lib` namespace, passing data through their interfaces.

Finally: call the function or member that returns the result.

For example:
```cpp
// example.cpp
#include "stat/normal_model.h"  // Add the header files you need
#include "stat/xoshiro256pp.h"
#include <vector>
#include <iostream>

int main() 
{
    lib::math::normal_model<double> m;  
    m.fit(std::vector<double>{1.0, 2.0, 3.0, 4.0});  // Collect data
    lib::gen_xoshiro256pp<uint64_t> rng(42);         // Deterministic seed (reproducible stream)
    std::cout << m.get_mean() << " " << m.get_stddev() << " " << m.sample(rng) << "\n"; 
    // Call function to output the result
    return 0;
}
```

Compile command: `g++ -std=c++20 -I/path/to/decisioncpp -O2 -pthread example.cpp -o example`

(-pthread on GCC/Clang when using the thread pool; MSVC needs no extra flag)

For more usage examples, see the [test document](https://github.com/MensuraStat/decisioncpp/tree/master/test).

## AI usage

AI is used here for project and code review, supplementary notes, and as
assistance in drafting part of the implementation. AI output is never copied
in directly: any AI-drafted code that enters the repository goes through one
of the two documented paths — dual-model consensus, author review of every
suggestion, GCC compile-and-run, then an independent MSVC cross-check, with
the verified output attached at the end of each file. See the
[project announcement](https://github.com/MensuraStat/decisioncpp/blob/master/project-announcement.txt)
for the full disclosure.

The author consistently adheres to the principle that AI is essentially a probabilistic machine and can make mistakes, and that every suggestion undergoes manual review before going live.

## Release

**bit-for-bit**

Project's first version : [v0.1.0](https://github.com/MensuraStat/decisioncpp/releases)

## License

MIT License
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

