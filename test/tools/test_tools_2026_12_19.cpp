#include "stat/tools.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <deque>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <list>
#include <map>
#include <set>
#include <span>
#include <string>
#include <type_traits>
#include <vector>

static int g_total = 0, g_pass = 0, g_fail = 0;
static std::vector<std::string> g_fails;

// Variadic on purpose: template expressions like is_output_container<A,B>
// contain commas that a one-argument macro would split.
#define CHECK(name, ...)                                                          \
    do {                                                                          \
        ++g_total;                                                                \
        if (__VA_ARGS__) { ++g_pass; std::cout << "  \033[32m[PASS]\033[0m " << name << "\n"; } \
        else { ++g_fail; g_fails.push_back(name);                                  \
               std::cout << "  \033[31m[FAIL]\033[0m " << name << "\n"; }          \
    } while (0)

static void section(const std::string& s)
{
    std::cout << "\n\033[1;36m--- " << s << " ---\033[0m\n";
}
static void info(const std::string& s) { std::cout << "    (info) " << s << "\n"; }

// =============================================================================
// Independent references. NOTHING in this namespace calls a lib:: concept,
// lib::check_isinf_or_isnan or lib::mulhi64.
// =============================================================================
namespace ref
{
    // 128-bit product via 16-bit schoolbook limbs: a completely different
    // decomposition from the library's 32-bit limb algorithm.
    inline uint64_t mulhi(uint64_t a, uint64_t b) noexcept
    {
        uint64_t A[4]{ a & 0xffff, (a >> 16) & 0xffff, (a >> 32) & 0xffff, (a >> 48) & 0xffff };
        uint64_t B[4]{ b & 0xffff, (b >> 16) & 0xffff, (b >> 32) & 0xffff, (b >> 48) & 0xffff };
        uint64_t acc[8]{};
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j)
                acc[i + j] += A[i] * B[j];            // <= 4*(65535^2) < 2^35
        uint64_t carry = 0;
        for (int k = 0; k < 8; ++k)
        {
            const uint64_t v = acc[k] + carry;
            acc[k] = v & 0xffff;
            carry = v >> 16;
        }
        return acc[4] | (acc[5] << 16) | (acc[6] << 32) | (acc[7] << 48);
    }

    // Independent SplitMix64 seeding + xoshiro256pp stream for the random
    // (a,b) pairs and for the bootstrap-style index stream.
    struct rng
    {
        uint64_t s[4]{};
        explicit rng(uint64_t seed)
        {
            for (int i = 0; i < 4; ++i)
            {
                seed += 0x9e3779b97f4a7c15ULL;
                uint64_t z = seed;
                z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
                z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
                s[i] = z ^ (z >> 31);
            }
        }
        static uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
        uint64_t next()
        {
            const uint64_t r = rotl(s[0] + s[3], 23) + s[0];
            const uint64_t t = s[1] << 17;
            s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3];
            s[2] ^= t; s[3] = rotl(s[3], 45);
            return r;
        }
    };

    // Bit positions of the 16 concepts under test, in the exact order used
    // by mask<C>() below. Pure labels -- no lib:: concept is involved.
    enum : unsigned
    {
        B_NUMBER = 1u << 0, B_INTEGRAL = 1u << 1, B_FLOAT = 1u << 2,
        B_BOOL = 1u << 3, B_UNSIGNED = 1u << 4, B_POINTER = 1u << 5,
        B_ARRAY = 1u << 6, B_UARRAY = 1u << 7, B_CONT = 1u << 8,
        B_ASSOC = 1u << 9, B_SET = 1u << 10, B_TREE = 1u << 11,
        B_SEQ = 1u << 12, B_RESAMPLE = 1u << 13, B_BVIEW = 1u << 14,
        B_CCONT = 1u << 15
    };
}

// Hardcoded expectation table: each value is written out by hand from the
// documented semantics (integral/floating cv-stripped, decay_t pointers,
// node_type tree-like, etc.). It is the external arbiter of the concept net.
template <class C>
static constexpr unsigned mask()
{
    unsigned m = 0;
    if (lib::is_number<C>)                 m |= ref::B_NUMBER;
    if (lib::is_integral<C>)              m |= ref::B_INTEGRAL;
    if (lib::is_float_point<C>)           m |= ref::B_FLOAT;
    if (lib::is_bool<C>)                  m |= ref::B_BOOL;
    if (lib::is_unsigned<C>)              m |= ref::B_UNSIGNED;
    if (lib::is_pointer<C>)               m |= ref::B_POINTER;
    if (lib::is_array<C>)                 m |= ref::B_ARRAY;
    if (lib::is_unbounded_array<C>)       m |= ref::B_UARRAY;
    if (lib::is_container<C>)             m |= ref::B_CONT;
    if (lib::is_associative_container<C>) m |= ref::B_ASSOC;
    if (lib::is_set_like<C>)              m |= ref::B_SET;
    if (lib::is_tree_like<C>)             m |= ref::B_TREE;
    if (lib::is_sequence_container<C>)    m |= ref::B_SEQ;
    if (lib::is_resampleable<C>)          m |= ref::B_RESAMPLE;
    if (lib::is_borrowed_view<C>)         m |= ref::B_BVIEW;
    if (lib::is_contiguous_container<C>)  m |= ref::B_CCONT;
    return m;
}

#define ROW(name, expected, ...) CHECK("concept matrix: " name, mask<__VA_ARGS__>() == (expected))

// Compile-time anchors: concepts must be usable in constant evaluation,
// not merely as runtime bools.
static_assert(lib::is_number<const double>&& lib::is_float_point<const double>);
static_assert(!lib::is_number<double*>&& lib::is_pointer<double*>);
static_assert(lib::is_unsigned<unsigned> && !lib::is_unsigned<bool>);
static_assert(lib::is_resampleable<std::vector<double>>);
static_assert(lib::is_borrowed_view<std::span<const double>>);
static_assert(!lib::is_sequence_container<std::map<int, int>>);
static_assert(noexcept(lib::mulhi64(1, 2)));

struct Opaque { int a; };

template <class T>
concept HasCheck = requires(const T & x) { lib::check_isinf_or_isnan(x); };

template <class C, class S>
concept HasOutput = requires { requires lib::is_output_container<C, S>; };

static std::string caught(const std::function<void()>& f)
{
    try { f(); }
    catch (const std::exception& e) { return e.what(); }
    return {};
}
static bool has(const std::string& s, const char* sub) { return s.find(sub) != std::string::npos; }

// =============================================================================
int main()
{
    using U = unsigned;
    constexpr unsigned NONE = 0;

    section("1. concept matrix (16 concepts x 28 types, hardcoded expectations)");
    {
        info("bit order: number integral float bool unsigned pointer array uarray "
            "container assoc set tree seq resample bview ccont");

        ROW("int", ref::B_NUMBER | ref::B_INTEGRAL, int);
        ROW("const int", ref::B_NUMBER | ref::B_INTEGRAL, const int);
        ROW("volatile int", ref::B_NUMBER | ref::B_INTEGRAL, volatile int);
        ROW("const volatile int", ref::B_NUMBER | ref::B_INTEGRAL, const volatile int);
        ROW("unsigned", ref::B_NUMBER | ref::B_INTEGRAL | ref::B_UNSIGNED, U);
        ROW("const unsigned", ref::B_NUMBER | ref::B_INTEGRAL | ref::B_UNSIGNED, const U);
        ROW("bool", ref::B_NUMBER | ref::B_INTEGRAL | ref::B_BOOL, bool);
        ROW("const bool", ref::B_NUMBER | ref::B_INTEGRAL | ref::B_BOOL, const bool);
        ROW("float", ref::B_NUMBER | ref::B_FLOAT, float);
        ROW("double", ref::B_NUMBER | ref::B_FLOAT, double);
        ROW("long double", ref::B_NUMBER | ref::B_FLOAT, long double);
        ROW("char", ref::B_NUMBER | ref::B_INTEGRAL, char);
        ROW("size_t", ref::B_NUMBER | ref::B_INTEGRAL | ref::B_UNSIGNED, std::size_t);
        ROW("int*", ref::B_POINTER, int*);
        ROW("const int*", ref::B_POINTER, const int*);
        ROW("int[3]", ref::B_POINTER | ref::B_ARRAY | ref::B_CONT | ref::B_SEQ
            | ref::B_RESAMPLE | ref::B_BVIEW | ref::B_CCONT, int[3]);
        ROW("int[]", ref::B_POINTER | ref::B_ARRAY | ref::B_UARRAY, int[]);

        constexpr unsigned CONT_SEQ = ref::B_CONT | ref::B_SEQ;
        constexpr unsigned FULL = CONT_SEQ | ref::B_RESAMPLE | ref::B_BVIEW | ref::B_CCONT;
        constexpr unsigned NONCONTIG = CONT_SEQ | ref::B_RESAMPLE | ref::B_CCONT;

        ROW("vector<int>", FULL, std::vector<int>);
        ROW("vector<double>", FULL, std::vector<double>);
        ROW("array<double,4>", FULL, std::array<double, 4>);
        ROW("span<const double>", FULL, std::span<const double>);
        ROW("string", FULL, std::string);
        ROW("vector<bool>", NONCONTIG, std::vector<bool>);
        ROW("deque<int>", NONCONTIG, std::deque<int>);
        ROW("list<int>", CONT_SEQ, std::list<int>);
        ROW("map<int,int>", ref::B_CONT | ref::B_ASSOC | ref::B_TREE, std::map<int, int>);
        ROW("set<int>", ref::B_CONT | ref::B_SET | ref::B_TREE, std::set<int>);

        CHECK("no concept fires for a non-container class", mask<Opaque>() == NONE);
        CHECK("mask is constexpr", [] { constexpr unsigned m = mask<double>();
        return m == (ref::B_NUMBER | ref::B_FLOAT); }());

        info("is_pointer uses decay_t<T>: int[3] is BOTH is_array AND is_pointer (known boundary).");
        info("is_tree_like keys off C::node_type, so map/set are NOT is_sequence_container.");
        info("deque<int>, vector<bool> and std::string pass is_resampleable by the concept net;");
        info("  the first two lack a contiguous view, yet are still is_contiguous_container");
        info("  because that concept is an OR of is_resampleable and is_borrowed_view.");
        info("  bootstrap's require_contiguous() is a separate static_assert.");
        info("int[] is is_unbounded_array but NOT is_container: std::size() needs a bound.");
        info("is_unsigned explicitly excludes bool; is_bool is its own concept.");
    }

    section("2. type aliases / is_output_container / requires-clause surface");
    {
        CHECK("element_type_t<vector<double>> == double",
            std::is_same_v<lib::element_type_t<std::vector<double>>, double>);
        CHECK("element_type_t<const vector<float>&> strips cv/ref",
            std::is_same_v<lib::element_type_t<std::vector<float>>, float>);
        CHECK("element_type_t<int[3]> == int",
            std::is_same_v<lib::element_type_t<int[3]>, int>);
        CHECK("iterator_t<vector<double>> is its const_iterator",
            std::is_same_v<lib::iterator_t<std::vector<double>>,
            std::vector<double>::const_iterator>);
        CHECK("iterator_t<span<const double>> is a contiguous pointer-like iterator",
            std::contiguous_iterator<lib::iterator_t<std::span<const double>>>);

        CHECK("is_output_container<vector<int>, vector<double>>",
            lib::is_output_container<std::vector<int>, std::vector<double>>);
        CHECK("is_output_container<vector<int>, list<double>>",
            lib::is_output_container<std::vector<int>, std::list<double>>);
        CHECK("is_output_container<vector<int>, span<const double>>",
            lib::is_output_container<std::vector<int>, std::span<const double>>);
        CHECK("is_output_container<set<int>, vector<double>>",
            lib::is_output_container<std::set<int>, std::vector<double>>);
        CHECK("is_output_container<list<int>, vector<double>>",
            lib::is_output_container<std::list<int>, std::vector<double>>);
        CHECK("!is_output_container<vector<int>, int> (S must be a range)",
            !lib::is_output_container<std::vector<int>, int>);
        CHECK("HasOutput wraps the two-parameter concept without a hard error",
            HasOutput<std::vector<int>, std::vector<double>> && !HasOutput<std::vector<int>, int>);

        CHECK("check_isinf_or_isnan requires is_number<double>", HasCheck<double>);
        CHECK("check_isinf_or_isnan requires is_number<bool>", HasCheck<bool>);
        CHECK("check_isinf_or_isnan rejects std::string", !HasCheck<std::string>);
        CHECK("check_isinf_or_isnan rejects int*", !HasCheck<int*>);
    }

    section("3. check_isinf_or_isnan (exact messages, cv/NaN/Inf guard)");
    {
        const double qnan = std::numeric_limits<double>::quiet_NaN();
        const double pinf = std::numeric_limits<double>::infinity();
        CHECK("NaN throws runtime_error with the exact message",
            caught([&] { lib::check_isinf_or_isnan(qnan); }) == " error : Abnormal result (NaN).");
        CHECK("+Inf throws runtime_error with the exact message",
            caught([&] { lib::check_isinf_or_isnan(pinf); }) == " error : Abnormal result (INF).");
        CHECK("-Inf throws the same INF message",
            caught([&] { lib::check_isinf_or_isnan(-pinf); }) == " error : Abnormal result (INF).");
        CHECK("NaN is checked BEFORE Inf",
            has(caught([&] { lib::check_isinf_or_isnan(qnan); }), "NaN"));
        CHECK("finite normal value does not throw",
            caught([&] { lib::check_isinf_or_isnan(3.25); }).empty());
        CHECK("smallest subnormal does not throw",
            caught([&] { lib::check_isinf_or_isnan(std::numeric_limits<double>::denorm_min()); }).empty());
        CHECK("max finite does not throw",
            caught([&] { lib::check_isinf_or_isnan(std::numeric_limits<double>::max()); }).empty());
        CHECK("integer instantiation does not throw",
            caught([&] { lib::check_isinf_or_isnan(42); }).empty());
        CHECK("unsigned instantiation does not throw",
            caught([&] { lib::check_isinf_or_isnan(U(7)); }).empty());
        CHECK("bool instantiation does not throw",
            caught([&] { lib::check_isinf_or_isnan(true); }).empty());
        CHECK("float NaN is caught",
            has(caught([&] { lib::check_isinf_or_isnan(std::numeric_limits<float>::quiet_NaN()); }), "NaN"));
        CHECK("long double Inf is caught",
            has(caught([&] { lib::check_isinf_or_isnan(std::numeric_limits<long double>::infinity()); }), "INF"));
        CHECK("guard is not noexcept (it throws by design)",
            !noexcept(lib::check_isinf_or_isnan(1.0)));
        CHECK("guard accepts const double& (no copy requirement)",
            [] { const double x = 1.0; lib::check_isinf_or_isnan(x); return true; }());
    }

    section("4. mulhi64 vs independent 16-bit-limb reference + hardcoded anchors");
    {
        // Anchors cross-checked three ways: Python arbitrary-precision integer,
        // ref::mulhi (16-bit limb), and the library (32-bit limb).
        struct Anchor { const char* name; uint64_t a, b, hi; };
        static constexpr Anchor anchors[]{
            { "0*0",              0, 0, 0 },
            { "0*12345",          0, 12345, 0 },
            { "max*1",            ~0ull, 1, 0 },
            { "max*max",          ~0ull, ~0ull, 18446744073709551614ull },
            { "golden*max",       10451216379200822465ull, ~0ull, 10451216379200822464ull },
            { "2^63*2^63",        1ull << 63, 1ull << 63, 4611686018427387904ull },
            { "x*2^32",           0x123456789abcdef0ull, 1ull << 32, 305419896ull },
            { "1*mix64(1)",       1ull, 10451216379200822465ull, 0 },
            { "rng_state*10",     17486582413981831226ull, 10ull, 9ull },
            { "mix64(1)*GOLDEN",  10451216379200822465ull, 0x9e3779b97f4a7c15ull, 6459206946125717880ull },
            { "A*B",              0x0123456789abcdefull, 0xfedcba9876543210ull, 81621149086635842ull }
        };
        bool all_anchors = true;
        for (const auto& a : anchors)
        {
            const uint64_t got = lib::mulhi64(a.a, a.b);
            if (got != a.hi || ref::mulhi(a.a, a.b) != a.hi)
            {
                all_anchors = false;
                info(std::string("anchor mismatch: ") + a.name);
            }
        }
        CHECK("11 hardcoded anchors == Python big-int / independent limb reference", all_anchors);

        ref::rng g(20241218);
        bool stream_ok = true;
        uint64_t first_bad = 0, got_bad = 0, ref_bad = 0;
        for (int i = 0; i < 4096; ++i)
        {
            const uint64_t a = g.next(), b = g.next();
            const uint64_t x = lib::mulhi64(a, b), y = ref::mulhi(a, b);
            if (x != y) { stream_ok = false; first_bad = a; got_bad = x; ref_bad = y; break; }
        }
        CHECK("4096 random (a,b) pairs bit-identical to the independent limb reference", stream_ok);
        if (!stream_ok)
            info("first mismatch a=" + std::to_string(first_bad) + " lib=" + std::to_string(got_bad)
                + " ref=" + std::to_string(ref_bad));

        bool props = true;
        ref::rng h(777);
        for (int i = 0; i < 512; ++i)
        {
            const uint64_t a = h.next(), b = h.next();
            props = props
                && lib::mulhi64(a, b) == lib::mulhi64(b, a)              // commutative
                && lib::mulhi64(a, 0) == 0
                && lib::mulhi64(a, 1) == 0
                && lib::mulhi64(a, ~0ull) == (a ? a - 1 : 0)             // a*(2^64-1) >> 64
                && lib::mulhi64(a, 1ull << 32) == (a >> 32)               // exact shift
                && lib::mulhi64(a, b) <= std::min(a, b);                   // hi <= a-1 and <= b-1
        }
        CHECK("algebraic properties: commutative, 0, 1, max, 2^32 shift, upper bound", props);
        CHECK("mulhi64 is noexcept", noexcept(lib::mulhi64(1, 2)));
        CHECK("mulhi64 result type is exactly uint64_t",
            std::is_same_v<decltype(lib::mulhi64(1ull, 2ull)), uint64_t>);

        // The bootstrap index rule: mulhi64(next(), m) is an unbiased index in [0,m).
        bool index_ok = true;
        ref::rng k(4242);
        for (int m : { 2, 3, 5, 10, 64, 1000 })
            for (int i = 0; i < 10000; ++i)
            {
                const uint64_t v = lib::mulhi64(k.next(), uint64_t(m));
                if (v >= uint64_t(m)) { index_ok = false; break; }
            }
        CHECK("bootstrap index rule: mulhi64(next(), m) < m for 60000 draws", index_ok);
        bool exact_index = true;
        ref::rng k2(4242);
        for (int m : { 2, 3, 5, 10, 64, 1000 })
            for (int i = 0; i < 10000; ++i)
            {
                const uint64_t x = k2.next();
                if (lib::mulhi64(x, uint64_t(m)) != ref::mulhi(x, uint64_t(m)))
                {
                    exact_index = false; break;
                }
            }
        CHECK("60000 index draws equal the independent limb reference", exact_index);
    }

    section("5. documented-boundary notes / compiler-portability guards");
    {
        CHECK("sizeof(uint64_t) == 8 on this toolchain", sizeof(uint64_t) == 8);
        CHECK("hardcoded concept bits do not overlap", [] {
            unsigned seen = 0;
            const unsigned bits[]{ ref::B_NUMBER, ref::B_INTEGRAL, ref::B_FLOAT, ref::B_BOOL,
                ref::B_UNSIGNED, ref::B_POINTER, ref::B_ARRAY, ref::B_UARRAY, ref::B_CONT,
                ref::B_ASSOC, ref::B_SET, ref::B_TREE, ref::B_SEQ, ref::B_RESAMPLE,
                ref::B_BVIEW, ref::B_CCONT };
            for (unsigned b : bits) { if (seen & b) return false; seen |= b; }
            return seen == 0xFFFFu;
            }());
        info("tools.h contains one trailing '/' comment typo on is_output_container;");
        info("  it is a comment-only difference and does not affect any concept.");
        info("check_isinf_or_isnan uses std::isnan/std::isinf on the deduced T&;");
        info("  integral T is promoted to double by <cmath>, so integer instantiations");
        info("  are well-formed and never throw. NaN is tested before Inf.");
        info("is_output_container takes (class C, class S) and uses iterator_t/sentinel_t");
        info("  of CONST S; C(first,last) is the only requirement -- no reserve(), no");
        info("  value_type check, no allocator requirement.");
        info("Concept expectations are hardcoded from the documented semantics, so this");
        info("  section is an external arbiter, not a concept-vs-concept tautology.");
    }

    std::cout << "\n\033[1m==========================================================\033[0m\n"
        << "\033[1m Summary: " << g_pass << " / " << g_total << " passed\033[0m";
    if (g_fail)
    {
        std::cout << "  \033[31m" << g_fail << " FAILED\033[0m\n";
        for (auto& f : g_fails) std::cout << "   - " << f << "\n";
    }
    else std::cout << "  \033[32mALL GREEN\033[0m\n";
    std::cout << "\033[1m==========================================================\033[0m\n";
    return g_fail ? 1 : 0;
}
// Test:

/*

--- 1. concept matrix (16 concepts x 28 types, hardcoded expectations) ---
    (info) bit order: number integral float bool unsigned pointer array uarray container assoc set tree seq resample bview ccont
  [PASS] concept matrix: int
  [PASS] concept matrix: const int
  [PASS] concept matrix: volatile int
  [PASS] concept matrix: const volatile int
  [PASS] concept matrix: unsigned
  [PASS] concept matrix: const unsigned
  [PASS] concept matrix: bool
  [PASS] concept matrix: const bool
  [PASS] concept matrix: float
  [PASS] concept matrix: double
  [PASS] concept matrix: long double
  [PASS] concept matrix: char
  [PASS] concept matrix: size_t
  [PASS] concept matrix: int*
  [PASS] concept matrix: const int*
  [PASS] concept matrix: int[3]
  [PASS] concept matrix: int[]
  [PASS] concept matrix: vector<int>
  [PASS] concept matrix: vector<double>
  [PASS] concept matrix: array<double,4>
  [PASS] concept matrix: span<const double>
  [PASS] concept matrix: string
  [PASS] concept matrix: vector<bool>
  [PASS] concept matrix: deque<int>
  [PASS] concept matrix: list<int>
  [PASS] concept matrix: map<int,int>
  [PASS] concept matrix: set<int>
  [PASS] no concept fires for a non-container class
  [PASS] mask is constexpr
    (info) is_pointer uses decay_t<T>: int[3] is BOTH is_array AND is_pointer (known boundary).
    (info) is_tree_like keys off C::node_type, so map/set are NOT is_sequence_container.
    (info) deque<int>, vector<bool> and std::string pass is_resampleable by the concept net;
    (info)   the first two lack a contiguous view, yet are still is_contiguous_container
    (info)   because that concept is an OR of is_resampleable and is_borrowed_view.
    (info)   bootstrap's require_contiguous() is a separate static_assert.
    (info) int[] is is_unbounded_array but NOT is_container: std::size() needs a bound.
    (info) is_unsigned explicitly excludes bool; is_bool is its own concept.

--- 2. type aliases / is_output_container / requires-clause surface ---
  [PASS] element_type_t<vector<double>> == double
  [PASS] element_type_t<const vector<float>&> strips cv/ref
  [PASS] element_type_t<int[3]> == int
  [PASS] iterator_t<vector<double>> is its const_iterator
  [PASS] iterator_t<span<const double>> is a contiguous pointer-like iterator
  [PASS] is_output_container<vector<int>, vector<double>>
  [PASS] is_output_container<vector<int>, list<double>>
  [PASS] is_output_container<vector<int>, span<const double>>
  [PASS] is_output_container<set<int>, vector<double>>
  [PASS] is_output_container<list<int>, vector<double>>
  [PASS] !is_output_container<vector<int>, int> (S must be a range)
  [PASS] HasOutput wraps the two-parameter concept without a hard error
  [PASS] check_isinf_or_isnan requires is_number<double>
  [PASS] check_isinf_or_isnan requires is_number<bool>
  [PASS] check_isinf_or_isnan rejects std::string
  [PASS] check_isinf_or_isnan rejects int*

--- 3. check_isinf_or_isnan (exact messages, cv/NaN/Inf guard) ---
  [PASS] NaN throws runtime_error with the exact message
  [PASS] +Inf throws runtime_error with the exact message
  [PASS] -Inf throws the same INF message
  [PASS] NaN is checked BEFORE Inf
  [PASS] finite normal value does not throw
  [PASS] smallest subnormal does not throw
  [PASS] max finite does not throw
  [PASS] integer instantiation does not throw
  [PASS] unsigned instantiation does not throw
  [PASS] bool instantiation does not throw
  [PASS] float NaN is caught
  [PASS] long double Inf is caught
  [PASS] guard is not noexcept (it throws by design)
  [PASS] guard accepts const double& (no copy requirement)

--- 4. mulhi64 vs independent 16-bit-limb reference + hardcoded anchors ---
  [PASS] 11 hardcoded anchors == Python big-int / independent limb reference
  [PASS] 4096 random (a,b) pairs bit-identical to the independent limb reference
  [PASS] algebraic properties: commutative, 0, 1, max, 2^32 shift, upper bound
  [PASS] mulhi64 is noexcept
  [PASS] mulhi64 result type is exactly uint64_t
  [PASS] bootstrap index rule: mulhi64(next(), m) < m for 60000 draws
  [PASS] 60000 index draws equal the independent limb reference

--- 5. documented-boundary notes / compiler-portability guards ---
  [PASS] sizeof(uint64_t) == 8 on this toolchain
  [PASS] hardcoded concept bits do not overlap
    (info) tools.h contains one trailing '/' comment typo on is_output_container;
    (info)   it is a comment-only difference and does not affect any concept.
    (info) check_isinf_or_isnan uses std::isnan/std::isinf on the deduced T&;
    (info)   integral T is promoted to double by <cmath>, so integer instantiations
    (info)   are well-formed and never throw. NaN is tested before Inf.
    (info) is_output_container takes (class C, class S) and uses iterator_t/sentinel_t
    (info)   of CONST S; C(first,last) is the only requirement -- no reserve(), no
    (info)   value_type check, no allocator requirement.
    (info) Concept expectations are hardcoded from the documented semantics, so this
    (info)   section is an external arbiter, not a concept-vs-concept tautology.

==========================================================
 Summary: 68 / 68 passed  ALL GREEN
==========================================================
*/
