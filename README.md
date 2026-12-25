# decisioncpp  
   Header-only C++20 statistics library focused on **numerical stability**,
   **bit-for-bit reproducibility**, and **zero build dependencies**.
   
   ![C++20](https://img.shields.io/badge/C%2B%2B-20-blue) ![header-only](https://img.shields.io/badge/header--only-yes-2ea44f?style=flat-square)
   ![Statistics](https://img.shields.io/badge/statistics-library-blue?style=flat-square) ![License](https://img.shields.io/badge/license-MIT-green) 
   ![Compilers](https://img.shields.io/badge/compilers-GCC%20%7C%20Clang%20%7C%20MSVC-007396?style=flat-square)
   [![Reproducibility CI](https://github.com/MensuraStat/decisioncpp/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/MensuraStat/decisioncpp/actions/workflows/ci.yml?query=branch%3Amaster)
  - **Language:** C++20 or later 
  - **Dependencies:** None (standard library only)
  - **Integration:** Copy `stat/` into your include path. No build step, no linking. [stat](https://github.com/MensuraStat/decisioncpp/tree/master/stat)
  - **Test document:** [test document](https://github.com/MensuraStat/decisioncpp/tree/master/test) 
  - **Site:** [mensurastat.github.io/decisioncpp/](https://mensurastat.github.io/decisioncpp/)

## Design highlights
 **Header-only, C++ standard library, no third-party dependencies, STL-based structure**
 
 With ****statistical models****, ****statistical engines****, and ****statistical distributions****
 - MSVC and GCC test results are consistent
 - High numerical accuracy, stability and reproducibility
 - Deterministic seed control and reproducible random streams
 - Concepts and constraints (C++20)
   
 Built-in thread pool for high-performance task processing 
  - Worker count does not affect results
  - Underlying thread resource manager:
     - Concurrent waiting tasks + parallel processing tasks
     - Deterministic exception propagation
     - Scheduling decoupling
     - Lifecycle controllable

Three-layer structure (single-direction dependencies)
- `lib::tools` — concepts, general utilities, and the determinism core
  (xoshiro256++ / SplitMix64 seeding)
- `lib::math` — statistical models, engines, and distributions (`stat/...math &stat/..._model`)
- `lib::threadpool` — parallel executors built on the two layers (`stat/..._par.h`)
 
Each header carries its own exact includes, so a single header can be copied into any project.

## Environment

 Environmental requirements: A compiler that supports C++20 ,For example:
  - GCC 11+
  - Clang 14+
  - MSVC VS2019 16.11+ (/std:c++20) or VS2022 17+
  - AppleClang Xcode 16+ / macOS 15 SDK

## Quick Start

First: copy `stat/` into your include path, then `#include "stat/..."` (or directly `#include "stat/all.h"`)

Then: Call the tools you need under the `lib` namespace, By adopting interface input and output data

Finally: Call the function or member that returns the result.

For example :
```cpp
//  example.cpp
#include "stat/normal_model.h"  //Add the header files you need
#include "stat/xoshiro256pp.h"
#include <vector>
#include <iostream>

int main() 
{
    lib::math::normal_model<double> m;  
    m.fit(std::vector<double>{1.0, 2.0, 3.0, 4.0});  // Collect data
    lib::gen_xoshiro256pp<uint64_t> rng(42);         //Deterministic seed (reproducible stream)
    std::cout << m.get_mean() << " " << m.get_stddev() << " " << m.sample(rng) << "\n"; 
    //Call function to output the result
    return 0;
}
``` 
Compile command : `g++ -std=c++20 -I/path/to/decisioncpp -O2 -pthread example.cpp -o example`

   (-pthread on GCC/Clang when using the thread pool; MSVC needs no extra flag)

Learn more usage through the test document preview: [test document](https://github.com/MensuraStat/decisioncpp/tree/master/test)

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
