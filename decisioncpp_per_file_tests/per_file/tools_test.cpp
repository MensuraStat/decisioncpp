// per-file test for stat/tools.h
#include "stat/tools.h"
#include "test_util.h"

#include <vector>
#include <span>
#include <array>
#include <list>
int main()
{
    using T = double;
    static_assert(lib::is_number<T> && lib::is_float_point<T>);
    static_assert(lib::is_integral<int> && lib::is_unsigned<uint64_t>);
    static_assert(lib::is_bool<bool> && lib::is_pointer<int*> && lib::is_array<int[3]>);
    static_assert(lib::is_container<std::vector<T>>);
    static_assert(lib::is_resampleable<std::vector<T>>);
    static_assert(lib::is_borrowed_view<std::span<const T>>);
    static_assert(lib::is_contiguous_container<std::vector<T>>);
    static_assert(!lib::is_resampleable<std::list<T>>);
    static_assert(lib::is_output_container<std::vector<T>, std::vector<T>>);
    static_assert(std::same_as<lib::element_type_t<std::vector<T>>, T>);
    CHECK(true);

    // mulhi64: exact 64x64 -> high 64 bits
    CHECK(lib::mulhi64(0, 12345) == 0);
    CHECK(lib::mulhi64(1, 0xFFFFFFFFFFFFFFFFULL) == 0);
    CHECK(lib::mulhi64(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL) == 0xFFFFFFFFFFFFFFFEULL);
    CHECK(lib::mulhi64(1ULL << 63, 2) == 1);
    CHECK(lib::mulhi64(0x123456789ABCDEF0ULL, 1ULL << 32) == 0x123456789ABCDEF0ULL >> 32);
    for (uint64_t x : std::vector<uint64_t>{uint64_t(1), uint64_t(7), uint64_t(1) << 40, 0xFFFFFFFFFFFFFFFFULL}) {
        CHECK(lib::mulhi64(x, 1ULL << 32) == x >> 32);
    }
    lib::check_isinf_or_isnan(T(1.5));
    THROWS(lib::check_isinf_or_isnan(std::numeric_limits<T>::quiet_NaN()));
    THROWS(lib::check_isinf_or_isnan(std::numeric_limits<T>::infinity()));
    return tst::done("tools.h");
}
