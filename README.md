# decisioncpp
   stat — C++20 Statistics Library
## Introduction
   C++20 Statistics Library
- include :
   - Statistical tools
   - Statistical model
   - Statistical engine
   - Statistical distribution
   - Thread pool executor implementation

- Realization of structure and methods :
   - STL structure
   - Callable mathematical functions
   - C++ Standard Library realize
## Environment
   - Environmental requirements:
      A compiler that supports C++20 ,For example:
        - GCC            11+
        - Clang          14+
        - MSVC           VS2019 16.6
        - AppleClang     Xcode 16+ / macOS 15 SDK
## Structure Introduction
  - **lib::'tools'** is the basic utility function module of this library,  
     - containing various general-purpose utility functions and concepts.     
  - **lib::math::'function'** is the statistical achieve module of this library 
     - containing various statistical functions and models,dependency lib::'tools'   
  - **lib::threadpool::'function'** is the parallel statistical achieve module of this library
     - implemented using lib::'tools' and lib::math::'function'  
## Project URL
  -     https://mensurastat.github.io/decisioncpp/
  -     https://github.com/MensuraStat/decisioncpp/

