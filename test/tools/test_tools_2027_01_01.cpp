// ============================================================
// Per-file test for stat/tools.h
// Self-contained: no third-party dependencies, no test framework, single-process single-header file.
// Compile: g++ -std=c++20 -O2 -Wall -Wextra -pthread -I<directory containing tools.h> tools_test.cpp -o tools_test && ./tools_test
//
// Coverage:
//   1) All concepts (positive examples + negative examples, compile-time static_assert)
//   2) check_isinf_or_isnan (normal values / NaN / ±Inf / integer types / exception types and messages)
//   3) mulhi64 (boundary values + deterministic large-scale cross-validation with __int128 reference implementation)
// ============================================================
#include "stat/tools.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <exception>
#include <limits>
#include <list>
#include <map>
#include <set>
#include <span>
#include <string>
#include <type_traits>
#include <vector>

// ---------- 极简 harness（与仓库 test_util.h 风格一致） ----------
namespace tst {
    inline int checks = 0;
    inline int fails = 0;
    inline void ok(bool c, const char* what) {
        ++checks;
        if (!c) { ++fails; std::printf("  FAIL: %s\n", what); }
    }
    template <class F>
    void throws_runtime(const char* what, F&& f) {
        ++checks;
        try { f(); }
        catch (const std::runtime_error&) { return; }
        catch (const std::exception& e) {
            ++fails; std::printf("  FAIL: %s (wrong type: %s)\n", what, e.what()); return;
        }
        catch (...) { ++fails; std::printf("  FAIL: %s (non-std exception)\n", what); return; }
        ++fails; std::printf("  FAIL: %s (did not throw)\n", what);
    }
    inline int done(const char* name) {
        std::printf("[%s] %-26s checks=%d fails=%d\n", fails ? "FAIL" : "PASS", name, checks, fails);
        return fails ? 1 : 0;
    }
}
#define CHECK(c)            tst::ok(static_cast<bool>(c), #c)
#define THROWS_RUNTIME(e)   tst::throws_runtime(#e, [&]{ (void)(e); })

int main()
{
    // ============================================================
    // 1) concepts —— 标量族
    // ============================================================
    using T = double;
    static_assert(lib::is_number<T>);
    static_assert(lib::is_number<int> && lib::is_number<unsigned long long>);
    static_assert(lib::is_number<const volatile double>);   // remove_cv_t
    static_assert(!lib::is_number<std::string>);
    static_assert(lib::is_number<bool>);                     // bool 是 integral

    static_assert(lib::is_integral<int> && lib::is_integral<const long>);
    static_assert(!lib::is_integral<double> && !lib::is_integral<std::string>);

    static_assert(lib::is_float_point<float> && lib::is_float_point<long double>);
    static_assert(lib::is_float_point<const volatile T>);
    static_assert(!lib::is_float_point<int>);

    static_assert(lib::is_bool<bool> && lib::is_bool<const bool>);
    static_assert(!lib::is_bool<int> && !lib::is_bool<std::true_type>);

    static_assert(lib::is_unsigned<uint64_t> && lib::is_unsigned<unsigned char>);
    static_assert(!lib::is_unsigned<bool>);                 // 显式排除 bool
    static_assert(!lib::is_unsigned<int64_t>);
    static_assert(!lib::is_unsigned<double>);

    static_assert(lib::is_pointer<int*> && lib::is_pointer<const double* const>);
    static_assert(!lib::is_pointer<int&> && !lib::is_pointer<std::vector<int>>);

    static_assert(lib::is_array<int[3]> && lib::is_array<int(&)[3]>);
    static_assert(lib::is_array<int[]> && lib::is_unbounded_array<int[]>);
    static_assert(!lib::is_unbounded_array<int[3]>);
    static_assert(!lib::is_array<std::array<int, 3>>);

    // ============================================================
    // 2) concepts —— 容器族
    // ============================================================
    static_assert(lib::is_container<std::vector<T>>);
    static_assert(lib::is_container<std::array<T, 4>>);
    static_assert(lib::is_container<std::map<int, T>>);
    static_assert(!lib::is_container<int>);

    static_assert(lib::is_associative_container<std::map<int, T>>);
    static_assert(!lib::is_associative_container<std::set<int>>);   // 无 mapped_type
    static_assert(!lib::is_associative_container<std::vector<T>>);

    static_assert(lib::is_set_like<std::set<int>>);
    static_assert(!lib::is_set_like<std::map<int, T>>);
    static_assert(!lib::is_set_like<std::vector<T>>);

    static_assert(lib::is_tree_like<std::map<int, T>>);             // 有 node_type
    static_assert(lib::is_tree_like<std::set<int>>);
    static_assert(!lib::is_tree_like<std::vector<T>>);

    static_assert(lib::is_sequence_container<std::vector<T>>);
    static_assert(lib::is_sequence_container<std::deque<T>>);
    static_assert(!lib::is_sequence_container<std::map<int, T>>);
    static_assert(!lib::is_sequence_container<std::set<int>>);

    static_assert(std::same_as<lib::element_type_t<std::vector<T>>, T>);
    static_assert(std::same_as<lib::element_type_t<const std::vector<T>>, T>); // remove_cvref
    static_assert(std::same_as<lib::element_type_t<std::array<int, 3>>, int>);

    static_assert(lib::is_resampleable<std::vector<T>>);
    static_assert(lib::is_resampleable<std::array<T, 4>>);
    static_assert(lib::is_resampleable<std::deque<T>>);
    static_assert(!lib::is_resampleable<std::list<T>>);            // 非随机访问
    static_assert(!lib::is_resampleable<std::vector<std::string>>); // 元素非数值

    static_assert(lib::is_borrowed_view<std::span<const T>>);
    static_assert(lib::is_borrowed_view<std::span<T>>);
    static_assert(!lib::is_borrowed_view<std::list<T>>);

    static_assert(lib::is_contiguous_container<std::vector<T>>);
    static_assert(lib::is_contiguous_container<std::span<const T>>);
    static_assert(!lib::is_contiguous_container<std::list<T>>);

    static_assert(lib::is_output_container<std::vector<T>, std::vector<T>>);
    static_assert(!lib::is_output_container<std::array<T, 3>, std::vector<T>>); // 无迭代器对构造
    static_assert(!lib::is_output_container<int, std::vector<T>>);

    CHECK(true);    // 让 concepts 的编译期检查也计入运行时报告

    // ============================================================
    // 3) check_isinf_or_isnan
    // ============================================================
    lib::check_isinf_or_isnan(T(1.5));
    lib::check_isinf_or_isnan(T(0.0));
    lib::check_isinf_or_isnan(-T(0.0));
    lib::check_isinf_or_isnan(std::numeric_limits<T>::max());
    lib::check_isinf_or_isnan(std::numeric_limits<T>::lowest());
    lib::check_isinf_or_isnan(std::numeric_limits<T>::denorm_min());
    lib::check_isinf_or_isnan(float(1.0f));
    lib::check_isinf_or_isnan(static_cast<long double>(1.0L));
    lib::check_isinf_or_isnan(42);                       // is_number 允许整型
    lib::check_isinf_or_isnan(uint64_t(0));
    CHECK(true);                                         // 上面全部未抛

    THROWS_RUNTIME(lib::check_isinf_or_isnan(std::numeric_limits<T>::quiet_NaN()));
    THROWS_RUNTIME(lib::check_isinf_or_isnan(-std::numeric_limits<T>::quiet_NaN()));
    THROWS_RUNTIME(lib::check_isinf_or_isnan(std::numeric_limits<float>::quiet_NaN()));
    THROWS_RUNTIME(lib::check_isinf_or_isnan(std::numeric_limits<T>::infinity()));
    THROWS_RUNTIME(lib::check_isinf_or_isnan(-std::numeric_limits<T>::infinity()));

    // 异常消息区分 NaN / INF
    bool nan_msg = false, inf_msg = false;
    try { lib::check_isinf_or_isnan(std::numeric_limits<T>::quiet_NaN()); }
    catch (const std::runtime_error& e) { nan_msg = std::string(e.what()).find("NaN") != std::string::npos; }
    try { lib::check_isinf_or_isnan(std::numeric_limits<T>::infinity()); }
    catch (const std::runtime_error& e) { inf_msg = std::string(e.what()).find("INF") != std::string::npos; }
    CHECK(nan_msg);
    CHECK(inf_msg);

    // ============================================================
    // 4) mulhi64 —— 边界值
    // ============================================================
    CHECK(lib::mulhi64(0, 12345) == 0);
    CHECK(lib::mulhi64(12345, 0) == 0);
    CHECK(lib::mulhi64(0, 0) == 0);
    CHECK(lib::mulhi64(1, 0xFFFFFFFFFFFFFFFFULL) == 0);
    CHECK(lib::mulhi64(0xFFFFFFFFFFFFFFFFULL, 1) == 0);
    CHECK(lib::mulhi64(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL) == 0xFFFFFFFFFFFFFFFEULL);
    CHECK(lib::mulhi64(1ULL << 63, 2) == 1);
    CHECK(lib::mulhi64(2, 1ULL << 63) == 1);
    CHECK(lib::mulhi64(1ULL << 63, 1ULL << 63) == 0x4000000000000000ULL);
    CHECK(lib::mulhi64(0xFFFFFFFFULL, 0xFFFFFFFFULL) == 0);          // (2^32-1)^2 < 2^64
    CHECK(lib::mulhi64(0x100000000ULL, 0x100000000ULL) == 1);        // 2^32 * 2^32 = 2^64
    CHECK(lib::mulhi64(0x123456789ABCDEF0ULL, 1ULL << 32) == (0x123456789ABCDEF0ULL >> 32));

    // 交换律（high-half 乘法满足交换律）
    CHECK(lib::mulhi64(0xDEADBEEFCAFEBABEULL, 0x0123456789ABCDEFULL) ==
        lib::mulhi64(0x0123456789ABCDEFULL, 0xDEADBEEFCAFEBABEULL));

    // ============================================================
    // 5) mulhi64 —— 与独立参考实现交叉验证
    // ============================================================
#if defined(__SIZEOF_INT128__)
    auto ref_mulhi = [](uint64_t a, uint64_t b) noexcept -> uint64_t {
        return static_cast<uint64_t>((static_cast<unsigned __int128>(a) * b) >> 64);
        };
#else
    // 无 __int128 的平台：用另一套 32 位分解写法作为参考
    auto ref_mulhi = [](uint64_t a, uint64_t b) noexcept -> uint64_t {
        const uint64_t a0 = a & 0xFFFFFFFFULL, a1 = a >> 32;
        const uint64_t b0 = b & 0xFFFFFFFFULL, b1 = b >> 32;
        const uint64_t p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0, p11 = a1 * b1;
        const uint64_t mid = (p00 >> 32) + (p01 & 0xFFFFFFFFULL) + (p10 & 0xFFFFFFFFULL);
        return p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
        };
#endif

    // 定向边界组合
    const uint64_t edges[] = {
        0ULL, 1ULL, 2ULL, 0xFFFFFFFFULL, 0x100000000ULL,
        0x7FFFFFFFFFFFFFFFULL, 0x8000000000000000ULL,
        0xFFFFFFFFFFFFFFFEULL, 0xFFFFFFFFFFFFFFFFULL,
        0x5555555555555555ULL, 0xAAAAAAAAAAAAAAAAULL,
        0x0123456789ABCDEFULL, 0xDEADBEEFCAFEBABEULL
    };
    int edge_bad = 0;
    for (uint64_t a : edges)
        for (uint64_t b : edges)
            if (lib::mulhi64(a, b) != ref_mulhi(a, b)) ++edge_bad;
    CHECK(edge_bad == 0);

    // 确定性伪随机（SplitMix64 步进，不依赖 <random>，跨平台可复现）
    uint64_t sa = 0x9E3779B97F4A7C15ULL, sb = 0xBF58476D1CE4E5B9ULL;
    auto next = [](uint64_t& s) noexcept -> uint64_t {
        s += 0x9E3779B97F4A7C15ULL;
        uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
        };
    int rand_bad = 0;
    constexpr int N = 20000;
    for (int i = 0; i < N; ++i) {
        const uint64_t a = next(sa), b = next(sb);
        if (lib::mulhi64(a, b) != ref_mulhi(a, b)) ++rand_bad;
        if (lib::mulhi64(a, b) != lib::mulhi64(b, a)) ++rand_bad;
    }
    CHECK(rand_bad == 0);

    // 与 2^32 相乘 == 逻辑右移 32 位
    int shift_bad = 0;
    for (int i = 0; i < 1000; ++i) {
        const uint64_t x = next(sa);
        if (lib::mulhi64(x, 1ULL << 32) != (x >> 32)) ++shift_bad;
    }
    CHECK(shift_bad == 0);

    return tst::done("tools.h");
}
