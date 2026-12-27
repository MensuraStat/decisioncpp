#pragma once
// per-file test harness: no third-party deps, no framework, one process per header.
#include <cstdio>
#include <cstdint>
#include <cmath>
#include <bit>
#include <vector>
#include <span>
#include <limits>
#include <exception>
#include <string>

namespace tst {
inline int checks = 0;
inline int fails = 0;
inline void ok(bool c, const char* what) {
    ++checks;
    if (!c) { ++fails; std::printf("  FAIL: %s\n", what); }
}
inline void near(double a, double b, double tol, const char* what) {
    ++checks;
    if (!(std::fabs(a - b) <= tol)) {
        ++fails;
        std::printf("  FAIL: %s (%.17g vs %.17g, tol=%g)\n", what, a, b, tol);
    }
}
template <class T>
bool bitsame(const std::vector<T>& a, const std::vector<T>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if constexpr (sizeof(T) == 8) {
            if (std::bit_cast<std::uint64_t>(a[i]) != std::bit_cast<std::uint64_t>(b[i])) return false;
        } else if constexpr (sizeof(T) == 4) {
            if (std::bit_cast<std::uint32_t>(a[i]) != std::bit_cast<std::uint32_t>(b[i])) return false;
        } else {
            if (a[i] != b[i]) return false;
        }
    }
    return true;
}
template <class F>
void throws(const char* what, F&& f) {
    ++checks;
    try { f(); }
    catch (const std::exception&) { return; }
    catch (...) { return; }
    ++fails;
    std::printf("  FAIL: %s (did not throw)\n", what);
}
inline int done(const char* name) {
    std::printf("[%s] %-26s checks=%d fails=%d\n", fails ? "FAIL" : "PASS", name, checks, fails);
    return fails ? 1 : 0;
}
}
#define CHECK(c)            tst::ok(static_cast<bool>(c), #c)
#define NEAR(a, b, t, tag)  tst::near((a), (b), (t), (tag))
#define BIT_SAME(a, b, tag) tst::ok(tst::bitsame((a), (b)), tag)
#define THROWS(expr)        tst::throws(#expr, [&]{ (void)(expr); })
