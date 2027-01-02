#pragma once

/// scheduling-invariant by (seed, count)---------------------------------------------------------------------
/// ***                            Welcome to the world of statistics !                                   ***
/// ==========================================================================================================
/// ||                                 ##  Introduction & Usage  ##                                         ||
/// ||------------------------------------------------------------------------------------------------------||
/// ||   - This is a C++20 statistics library that includes statistical tools, statistical models, and more.||
/// ||   - Environmental requirements:                                                                      ||
/// ||       * A compiler that supports C++20 ,For example:                                                 ||
/// ||          - GCC            11+                                                                        ||
/// ||          - Clang          14+                                                                        ||
/// ||          - MSVC           VS2019 16.11+ (/std:c++20) or VS2022 17+                                   ||
/// ||          - AppleClang     Xcode 16+ / macOS 15 SDK                                                   ||
/// ||   - Structure & Dependency :                                                                         ||
/// ||       * lib::'tools' | * lib::math::'function'  |  * lib::threadpool::'function'                     ||
/// ||         - lib::'tools' is the basic utility function module of this library,                         ||
/// ||             containing various general-purpose utility functions and concepts.                       ||       
/// ||       * lib::math::'function' is the statistical achieve module of this library,                     ||
/// ||             containing various statistical functions and models,dependency lib::'tools'              ||     
/// ||       * lib::threadpool::'function' is the parallel statistical achieve module of this library,      ||
/// ||             implemented using lib::'tools' and lib::math::'function'                                 ||
/// ||   - Add this header file or the header file below to implement the corresponding function.           ||
/// ||   - Data search website :                                                                            ||
/// ||        *   https://mensurastat.github.io/decisioncpp/                                                ||
/// ||        *   https://github.com/MensuraStat/decisioncpp                                                ||
/// ||   - Welcome everyone to the project !                                                                ||
/// ||                                                                           --- from @MensuraStat      ||
/// ==========================================================================================================
/// 
/// ============================================================
/// * all.h — Convenience umbrella header for the entire library (for external users / tests to #include only)
/// * Convention: This file may include all other headers;
/// * However, any header within the library is [FORBIDDEN] from reverse-including "all.h".
/// * Internal dependencies within the library should be precise to specific headers to maintain single-file copyability.
/// * Also recommended for new users.
/// ============================================================ 
/// Simply #include "stat/all.h" (or the specific header you need) and build YOUR
/// code with C++20. No CMake, no third-party libs, no platform APIs required./

/* Underlying Tools & Mathematical Tools */
#include "tools.h"
#include "thread_runner.h"
#include "tile.h"
/* xoshiro256++ */
#include "xoshiro256pp.h"
/* welford */
#include "welford.h"
/* matrix */
#include "matrix.h"
/* exponential distribution */
#include "exponential_distribution.h"
/* geometric distribution.h */
#include "geometric_distribution.h"
/* bootstrap  */
#include "bootstrap.h"
#include "bootstrap_model.h"
#include "bootstrap_par.h"
/* linear regression */
#include "linear_regression.h"
#include "regression_bootstrap.h"
#include "linear_regression_par.h"
/* Monte Carlo */
#include "montecarlofp.h"
#include "montecarlofp_model.h"
#include "montecarlofp_par.h"
/* normal */
#include "normal.h"
#include "normal_model.h"
#include "normal_par.h"
/* poisson */
#include "poisson.h"
#include "poisson_model.h"
#include "poisson_par.h"
/* Bayesian */
#include "mcmc.h"
#include "bayesian.h"
#include "mcmc_par.h"
#include "bayesian_par.h"
/* glm regression */
#include "glm_regression.h"
#include "glm_regression_par.h"
/* auto differentiation*/
#include "auto_differentiation.h"
