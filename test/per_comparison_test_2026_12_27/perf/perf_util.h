#pragma once
// perf harness -- two different things, kept strictly apart:
//   * wall-clock (steady_clock) is INFORMATIONAL ONLY: never asserted.
//   * bit-for-bit identity IS asserted: a W that changes the result is a FAIL,
//     no matter how fast it was.
// No framework, no third-party deps, no CMake -- same convention as the library.

#include <cstdio>
#include <cstdint>
#include <cmath>
#include <bit>
#include <chrono>
#include <vector>
#include <span>
#include <limits>
#include <utility>
#include <string>

namespace pf {
inline int checks = 0;
inline int fails = 0;

inline void ok(bool c, const char* what) {
    ++checks;
    if (!c) { ++fails; std::printf("  FAIL: %s\n", what); }
}

inline bool bitsame_scalar(double a, double b) {
    return std::bit_cast<std::uint64_t>(a) == std::bit_cast<std::uint64_t>(b);
}
inline bool bitsame_scalar(float a, float b) {
    return std::bit_cast<std::uint32_t>(a) == std::bit_cast<std::uint32_t>(b);
}

template <class T>
bool bitsame(const std::vector<T>& a, const std::vector<T>& b) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if constexpr (sizeof(T) == 8) {
            if (std::bit_cast<std::uint64_t>(a[i]) != std::bit_cast<std::uint64_t>(b[i])) return false;
        } else if constexpr (sizeof(T) == 4) {
            if (std::bit_cast<std::uint32_t>(a[i]) != std::bit_cast<std::uint32_t>(b[i])) return false;
        } else if (a[i] != b[i]) return false;
    }
    return true;
}
template <class T>
bool bitsame(std::span<const T> a, std::span<const T> b) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if constexpr (sizeof(T) == 8) {
            if (std::bit_cast<std::uint64_t>(a[i]) != std::bit_cast<std::uint64_t>(b[i])) return false;
        } else if constexpr (sizeof(T) == 4) {
            if (std::bit_cast<std::uint32_t>(a[i]) != std::bit_cast<std::uint32_t>(b[i])) return false;
        } else if (a[i] != b[i]) return false;
    }
    return true;
}

inline double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
}

// min of `reps` timed runs, plus ONE untimed warmup. Returns (best_ms, last result).
// Pool construction / warmup are deliberately OUTSIDE the timed region: this
// measures steady-state run() wall-clock, not one-off thread startup.
template <class F>
auto bench(int reps, F&& f) -> std::pair<double, decltype(f())> {
    using R = decltype(f());
    (void)f();                                  // warmup, not timed
    double best = std::numeric_limits<double>::infinity();
    R last{};
    for (int i = 0; i < reps; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        last = f();
        const double d = ms_since(t0);
        if (d < best) best = d;
    }
    return { best, std::move(last) };
}

inline void title(const char* name, const char* workload) {
    std::printf("\n=== %s ===\n  workload: %s\n", name, workload);
    std::printf("  %-11s %-5s %12s %11s   %s\n",
        "impl", "W", "min_ms", "vs W=1", "bit-for-bit");
}

inline void row(const char* impl, int W, double ms, double base, bool verified) {
    std::printf("  %-11s %-5d %12.3f %10.2fx   %s\n",
        impl, W, ms, base > 0 ? base / ms : 0.0, verified ? "OK" : "FAIL");
    ok(verified, "bit-for-bit identity at this W");
}

inline void note(const char* s) { std::printf("  # %s\n", s); }

inline int done(const char* name) {
    std::printf("[%s] %-24s checks=%d fails=%d\n", fails ? "FAIL" : "PASS", name, checks, fails);
    return fails ? 1 : 0;
}
}

#define PF_CHECK(c)              pf::ok(static_cast<bool>(c), #c)
#define PF_BIT_SAME(a, b, tag)   pf::ok(pf::bitsame((a), (b)), tag)
#define PF_SAME(a, b, tag)       pf::ok(pf::bitsame_scalar((a), (b)), tag)
