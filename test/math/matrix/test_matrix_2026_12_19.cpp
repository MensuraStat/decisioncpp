#include "stat/matrix.h"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numeric>
#include <span>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

using D = double;

static int g_total = 0, g_pass = 0, g_fail = 0;
static std::vector<std::string> g_fails;

#define CHECK(name, ...)                                                          \
    do {                                                                          \
        ++g_total;                                                                \
        if (__VA_ARGS__) { ++g_pass; std::cout << "  \033[32m[PASS]\033[0m " << name << "\n"; } \
        else { ++g_fail; g_fails.push_back(name);                                   \
               std::cout << "  \033[31m[FAIL]\033[0m " << name << "\n"; }          \
    } while (0)

static void section(const std::string& s)
{
    std::cout << "\n\033[1;36m--- " << s << " ---\033[0m\n";
}
static void info(const std::string& s) { std::cout << "    (info) " << s << "\n"; }

// =============================================================================
// Independent reference: every operation is rewritten over a plain
// (rows, cols, std::vector<T>) triple with handwritten loops. Nothing here
// calls any member of lib::math::matrix; the library's matrix_data() is used
// only as the readback channel for comparison.
// =============================================================================
namespace ref
{
    template <class T>
    struct raw
    {
        std::size_t r = 0, c = 0;
        std::vector<T> v;
        raw(std::size_t r_, std::size_t c_) : r(r_), c(c_), v(r_* c_, T{}) {}
        raw(std::size_t r_, std::size_t c_, std::vector<T> v_) : r(r_), c(c_), v(std::move(v_)) {}
        const T& at(std::size_t i, std::size_t j) const { return v[i * c + j]; }
        T& at(std::size_t i, std::size_t j) { return v[i * c + j]; }
    };

    template <class T>
    static raw<T> mul(const raw<T>& A, const raw<T>& B)
    {
        raw<T> R(A.r, B.c);
        for (std::size_t i = 0; i < A.r; ++i)
            for (std::size_t k = 0; k < A.c; ++k)
            {
                const T a = A.at(i, k);
                for (std::size_t j = 0; j < B.c; ++j)
                    R.at(i, j) += a * B.at(k, j);
            }
        return R;
    }
    template <class T>
    static raw<T> transpose(const raw<T>& A)
    {
        raw<T> R(A.c, A.r);
        for (std::size_t i = 0; i < A.r; ++i)
            for (std::size_t j = 0; j < A.c; ++j)
                R.at(j, i) = A.at(i, j);
        return R;
    }
    template <class T>
    static raw<T> add(const raw<T>& A, const raw<T>& B)
    {
        raw<T> R(A.r, A.c);
        for (std::size_t i = 0; i < A.v.size(); ++i) R.v[i] = A.v[i] + B.v[i];
        return R;
    }
    template <class T>
    static raw<T> sub(const raw<T>& A, const raw<T>& B)
    {
        raw<T> R(A.r, A.c);
        for (std::size_t i = 0; i < A.v.size(); ++i) R.v[i] = A.v[i] - B.v[i];
        return R;
    }
    template <class T>
    static raw<T> neg(const raw<T>& A)
    {
        raw<T> R(A.r, A.c);
        for (std::size_t i = 0; i < A.v.size(); ++i) R.v[i] = -A.v[i];
        return R;
    }
    template <class T>
    static raw<T> emin(const raw<T>& A, const raw<T>& B)
    {
        raw<T> R(A.r, A.c);
        for (std::size_t i = 0; i < A.v.size(); ++i)
            R.v[i] = (A.v[i] < B.v[i]) ? A.v[i] : B.v[i];
        return R;
    }
    template <class T>
    static raw<T> dsum(const raw<T>& A, const raw<T>& B)
    {
        raw<T> R(A.r + B.r, A.c + B.c);
        for (std::size_t i = 0; i < A.r; ++i)
            for (std::size_t j = 0; j < A.c; ++j)
                R.at(i, j) = A.at(i, j);
        for (std::size_t i = 0; i < B.r; ++i)
            for (std::size_t j = 0; j < B.c; ++j)
                R.at(A.r + i, A.c + j) = B.at(i, j);
        return R;
    }
    template <class T>
    static raw<T> urows(const raw<T>& A, const raw<T>& B)
    {
        raw<T> R(A.r + B.r, A.c);
        for (std::size_t i = 0; i < A.r; ++i)
            for (std::size_t j = 0; j < A.c; ++j)
                R.at(i, j) = A.at(i, j);
        for (std::size_t i = 0; i < B.r; ++i)
            for (std::size_t j = 0; j < B.c; ++j)
                R.at(A.r + i, j) = B.at(i, j);
        return R;
    }
    template <class T>
    static raw<T> ucols(const raw<T>& A, const raw<T>& B)
    {
        raw<T> R(A.r, A.c + B.c);
        for (std::size_t i = 0; i < A.r; ++i)
        {
            for (std::size_t j = 0; j < A.c; ++j) R.at(i, j) = A.at(i, j);
            for (std::size_t j = 0; j < B.c; ++j) R.at(i, A.c + j) = B.at(i, j);
        }
        return R;
    }

    template <class T>
    static bool same(const raw<T>& a, const lib::math::matrix<T>& b)
    {
        if (a.r != b.rows() || a.c != b.cols() || a.v.size() != b.size()) return false;
        const auto& d = b.matrix_data();
        for (std::size_t i = 0; i < a.v.size(); ++i)
            if (!(a.v[i] == d[i])) return false;
        return true;
    }
    template <class T>
    static bool same_raw(const raw<T>& a, const raw<T>& b)
    {
        return a.r == b.r && a.c == b.c && a.v == b.v;
    }
}

using M = lib::math::matrix<D>;

static M A() { return M(2, 3, { 1, 2, 3, 4, 5, 6 }); }
static M B() { return M(3, 2, { 7, 8, 9, 10, 11, 12 }); }
static ref::raw<D> rA() { return ref::raw<D>(2, 3, { 1, 2, 3, 4, 5, 6 }); }
static ref::raw<D> rB() { return ref::raw<D>(3, 2, { 7, 8, 9, 10, 11, 12 }); }

// Probe whether a binary op is callable (declaration-level SFINAE only).
template <class X>
concept HasMul = requires(const X & a, const X & b) { a* b; };
template <class T>
concept CanMatrix = requires { typename lib::math::matrix<T>; };

// =============================================================================
int main()
{
    section("1. construction / shape / access / exceptions / iterators / concepts");
    {
        M a = A(), b = B();
        CHECK("A is 2x3, size 6", a.rows() == 2 && a.cols() == 3 && a.size() == 6);
        CHECK("B is 3x2, size 6", b.rows() == 3 && b.cols() == 2 && b.size() == 6);
        CHECK("row-major flat layout hardcoded", [&] {
            const auto& d = a.matrix_data();
            return d.size() == 6 && d[0] == 1 && d[1] == 2 && d[2] == 3
                && d[3] == 4 && d[4] == 5 && d[5] == 6;
            }());
        CHECK("operator() reads row-major", a(0, 0) == 1 && a(0, 2) == 3 && a(1, 0) == 4 && a(1, 2) == 6);
        CHECK("const operator() reads row-major", [&] {
            const M& c = a;
            return c(1, 1) == 5 && c(0, 1) == 2;
            }());
        CHECK("operator() is a mutable reference", [&] {
            a(1, 1) = 55; const bool ok = a(1, 1) == 55; a(1, 1) = 5; return ok;
            }());
        CHECK("default ctor (r,c) zero-initializes", [&] {
            M z(2, 2);
            for (auto v : z.matrix_data()) if (v != D(0)) return false;
            return z.rows() == 2 && z.cols() == 2 && z.size() == 4;
            }());
        CHECK("data-size mismatch throws invalid_argument", [&] {
            try { M bad(2, 3, { 1, 2, 3 }); (void)bad; return false; }
            catch (const std::invalid_argument& e) {
                return std::string(e.what()).find("Data size mismatch") != std::string::npos;
            }
            }());
        CHECK("out-of-range access throws out_of_range", [&] {
            try { (void)a(9, 9); return false; }
            catch (const std::out_of_range& e) {
                return std::string(e.what()).find("Matrix index out of range") != std::string::npos;
            }
            }());
        CHECK("out-of-range on const matrix throws out_of_range", [&] {
            const M& c = a;
            try { (void)c(0, 3); return false; }
            catch (const std::out_of_range&) { return true; }
            }());
        CHECK("out-of-range checks BOTH bounds independently", [&] {
            try { (void)a(0, 3); return false; }
            catch (const std::out_of_range&) {}
            try { (void)a(2, 0); return false; }
            catch (const std::out_of_range&) {}
            return true;
            }());
        CHECK("empty 0x0 matrix is valid", [&] {
            M z(0, 0);
            return z.rows() == 0 && z.cols() == 0 && z.size() == 0 && z.begin() == z.end();
            }());
        CHECK("empty 0x3 and 3x0 matrices are valid", [&] {
            M z1(0, 3), z2(3, 0);
            return z1.size() == 0 && z2.size() == 0 && z1.cols() == 3 && z2.rows() == 3;
            }());
        CHECK("begin/end iterate the flat data", [&] {
            std::vector<D> v(a.begin(), a.end());
            return v == std::vector<D>({ 1, 2, 3, 4, 5, 6 });
            }());
        CHECK("const begin/end iterate the flat data", [&] {
            const M& c = a;
            std::vector<D> v(c.begin(), c.end());
            return v == std::vector<D>({ 1, 2, 3, 4, 5, 6 });
            }());
        CHECK("begin/end/matrix_data non-const are noexcept", [&] {
            M m(1, 1);
            return noexcept(m.begin()) && noexcept(m.end()) && noexcept(m.matrix_data());
            }());
        CHECK("matrix_data() is the actual storage (not a copy)", [&] {
            auto& d = a.matrix_data();
            d[0] = 99;
            const bool ok = a(0, 0) == 99;
            d[0] = 1;
            return ok;
            }());
        CHECK("is_number accepts integral and floating types", [] {
            return lib::is_number<int> && lib::is_number<unsigned> && lib::is_number<double>
                && lib::is_number<long double> && !lib::is_number<std::string>;
            }());
        CHECK("matrix<T> requires is_number<T>", [] {
            return !CanMatrix<std::string> && CanMatrix<double>;
            }());
        info("size() returns data.size() = rows*cols, not the number of rows.");
        info("check_matrix only checks upper bounds (size_t cannot be negative).");
    }

    // ------------------------------------------------------------ 2 transpose / ==
    section("2. transpose / operator== / operator!=");
    {
        auto a = A();
        auto ra = rA();
        auto t = a.transpose();
        CHECK("transpose dimensions 3x2", t.rows() == 3 && t.cols() == 2 && t.size() == 6);
        CHECK("transpose hardcoded [2,1] = 6", t(2, 1) == 6);
        CHECK("transpose hardcoded flat {1,4,2,5,3,6}", [&] {
            const auto& d = t.matrix_data();
            return d == std::vector<D>({ 1, 4, 2, 5, 3, 6 });
            }());
        CHECK("transpose matches independent double-loop reference", ref::same(ref::transpose(ra), t));
        CHECK("transpose is an involution", [&] {
            auto tt = t.transpose();
            return ref::same(ra, tt) && tt == a;
            }());
        CHECK("transpose of a non-square 3x2", [&] {
            auto b = B();
            auto bt = b.transpose();
            return ref::same(ref::transpose(rB()), bt) && bt.rows() == 2 && bt.cols() == 3;
            }());
        CHECK("operator== is true for equal shape and data", A() == A());
        CHECK("operator== is false for different data", [&] {
            auto x = A(); x(0, 0) = 42; return !(x == A());
            }());
        CHECK("operator== is false for different shape, same flat data", [&] {
            M p(2, 3, { 1, 2, 3, 4, 5, 6 });
            M q(3, 2, { 1, 2, 3, 4, 5, 6 });
            return !(p == q);
            }());
        CHECK("operator!= is the negation of operator==", [&] {
            auto x = A(); x(1, 2) = 0;
            return (A() != x) && !(A() != A());
            }());
        CHECK("transpose of empty 0x0 is empty", [&] {
            M z(0, 0); auto zt = z.transpose();
            return zt.rows() == 0 && zt.cols() == 0 && zt.size() == 0;
            }());
    }

    // ------------------------------------------------------------ 3 operator*
    section("3. operator* vs independent triple-loop reference");
    {
        auto a = A(), b = B();
        auto c = a * b;
        CHECK("A*B dimensions 2x2", c.rows() == 2 && c.cols() == 2 && c.size() == 4);
        CHECK("A*B hardcoded 58,64,139,154",
            c(0, 0) == 58 && c(0, 1) == 64 && c(1, 0) == 139 && c(1, 1) == 154);
        CHECK("A*B matches independent triple-loop reference", ref::same(ref::mul(rA(), rB()), c));
        CHECK("operator* result is zero-initialized before accumulation", [&] {
            M z(2, 2); auto r = z * z;
            for (auto v : r.matrix_data()) if (v != D(0)) return false;
            return r.rows() == 2 && r.cols() == 2;
            }());
        CHECK("cols/rows mismatch throws invalid_argument", [&] {
            try { (void)(a * a); return false; }
            catch (const std::invalid_argument& e) {
                return std::string(e.what()).find("cols/rows mismatch") != std::string::npos;
            }
            }());
        CHECK("non-square 3x2 * 2x3 matches reference", [&] {
            auto x = B(); auto r = x * a;   // 3x2 * 2x3 -> 3x3
            return r.rows() == 3 && r.cols() == 3 && ref::same(ref::mul(rB(), rA()), r);
            }());
        CHECK("identity matrix is a right neutral element", [&] {
            M I(3, 3, { 1,0,0, 0,1,0, 0,0,1 });
            auto r = a * I;
            ref::raw<D> ri(3, 3, { 1,0,0, 0,1,0, 0,0,1 });
            return ref::same(ref::mul(rA(), ri), r) && r == a;
            }());
        CHECK("identity matrix is a left neutral element", [&] {
            M I(3, 3, { 1,0,0, 0,1,0, 0,0,1 });
            auto b = B();
            auto l = I * b;
            ref::raw<D> ri(3, 3, { 1,0,0, 0,1,0, 0,0,1 });
            return ref::same(ref::mul(ri, rB()), l) && l == b;
            }());
        CHECK("A * (3x0) gives a 2x0 empty result", [&] {
            M z(3, 0);
            auto r = a * z;
            return r.rows() == 2 && r.cols() == 0 && r.size() == 0;
            }());
        CHECK("(0x3) * (3x2) gives a 0x2 empty result", [&] {
            M z(0, 3);
            auto r = z * b;
            return r.rows() == 0 && r.cols() == 2 && r.size() == 0;
            }());
        CHECK("operator*(matrix<bool>) is disabled by requires", [] {
            return !HasMul<lib::math::matrix<bool>> && HasMul<lib::math::matrix<double>>;
            }());
        CHECK("float multiplication matches independent reference", [&] {
            lib::math::matrix<float> f(2, 3, { 1,2,3,4,5,6 });
            lib::math::matrix<float> g(3, 2, { 7,8,9,10,11,12 });
            ref::raw<float> rf(2, 3, { 1,2,3,4,5,6 }), rg(3, 2, { 7,8,9,10,11,12 });
            return ref::same(ref::mul(rf, rg), f * g);
            }());
        info("operator* uses the i-k-j loop order (accumulates into result(i,j)).");
        info("requires (!lib::is_bool<T>) excludes bool multiplication; bool is is_integral hence is_number.");
    }

    // --------------------------------------------------- 4 elementwise_min
    section("4. elementwise_min (numeric min / bool AND)");
    {
        auto a = A();
        M x(2, 3, { 3, 1, 4, 1, 5, 9 });
        auto e = a.elementwise_min(x);
        CHECK("numeric min hardcoded {1,1,3,1,5,6}",
            e.matrix_data() == std::vector<D>({ 1, 1, 3, 1, 5, 6 }));
        CHECK("numeric min matches independent elementwise reference",
            ref::same(ref::emin(rA(), ref::raw<D>(2, 3, { 3, 1, 4, 1, 5, 9 })), e));
        CHECK("min is commutative in value", [&] {
            auto f = x.elementwise_min(a);
            return f == e;
            }());
        CHECK("min with itself is identity", a.elementwise_min(a) == a);
        CHECK("min dimensions mismatch throws invalid_argument", [&] {
            try { (void)a.elementwise_min(B()); return false; }
            catch (const std::invalid_argument& e2) {
                return std::string(e2.what()).find("dimensions must match") != std::string::npos;
            }
            }());
        CHECK("min with negative / zero values", [&] {
            M p(1, 3, { -1, 0, 7 }), q(1, 3, { -5, 0, 3 });
            auto r = p.elementwise_min(q);
            return r.matrix_data() == std::vector<D>({ -5, 0, 3 });
            }());
        CHECK("bool branch is logical AND, hardcoded {1,0,0,1}", [&] {
            lib::math::matrix<bool> p(2, 2, { true, false, true, true });
            lib::math::matrix<bool> q(2, 2, { true, true, false, true });
            auto r = p.elementwise_min(q);
            std::vector<bool> got(r.matrix_data().begin(), r.matrix_data().end());
            return got == std::vector<bool>({ true, false, false, true });
            }());
        CHECK("bool elementwise_min dimensions mismatch throws", [&] {
            lib::math::matrix<bool> p(2, 2, { true, false, true, true });
            lib::math::matrix<bool> q(1, 1, { true });
            try { (void)p.elementwise_min(q); return false; }
            catch (const std::invalid_argument&) { return true; }
            }());
        info("Function is named elementwise_min and commented as Intersection / operator&, but no operator& is defined.");
        info("if constexpr (lib::is_bool<T>) branch uses &&; numeric branch uses std::min semantics.");
    }

    // --------------------------------------------------- 5 direct_sum
    section("5. direct_sum (block-diagonal layout)");
    {
        auto a = A(), b = B();
        auto d = a.direct_sum(b);
        CHECK("direct_sum dimensions (2+3)x(3+2) = 5x5",
            d.rows() == 5 && d.cols() == 5 && d.size() == 25);
        CHECK("direct_sum hardcoded 5x5 layout", [&] {
            const std::vector<D> exp = {
                1,2,3,0,0,
                4,5,6,0,0,
                0,0,0,7,8,
                0,0,0,9,10,
                0,0,0,11,12 };
            return d.matrix_data() == exp;
            }());
        CHECK("direct_sum matches independent block reference", ref::same(ref::dsum(rA(), rB()), d));
        CHECK("direct_sum upper-left block is exactly A", [&] {
            for (std::size_t i = 0; i < 2; ++i)
                for (std::size_t j = 0; j < 3; ++j)
                    if (d(i, j) != a(i, j)) return false;
            return true;
            }());
        CHECK("direct_sum lower-right block is exactly B", [&] {
            for (std::size_t i = 0; i < 3; ++i)
                for (std::size_t j = 0; j < 2; ++j)
                    if (d(2 + i, 3 + j) != b(i, j)) return false;
            return true;
            }());
        CHECK("direct_sum off-diagonal blocks are zero", [&] {
            for (std::size_t i = 0; i < 2; ++i)
                for (std::size_t j = 3; j < 5; ++j)
                    if (d(i, j) != D(0)) return false;
            for (std::size_t i = 2; i < 5; ++i)
                for (std::size_t j = 0; j < 3; ++j)
                    if (d(i, j) != D(0)) return false;
            return true;
            }());
        CHECK("direct_sum(A, A) matches independent reference", [&] {
            auto r = a.direct_sum(a);
            return r.rows() == 4 && r.cols() == 6 && ref::same(ref::dsum(rA(), rA()), r);
            }());
        CHECK("direct_sum with a 0x0 matrix is identity-like", [&] {
            M z(0, 0);
            auto r = a.direct_sum(z);
            return r.rows() == 2 && r.cols() == 3 && r == a;
            }());
        info("fill A writes directly into result.data[i*(c1+c2)+j]; fill B goes through result(...).");
    }

    // --------------------------------------------------- 6 union_rows / union_cols
    section("6. union_rows / union_cols (concatenation)");
    {
        auto a = A(), b = B();
        auto ur = a.union_rows(a);
        auto uc = a.union_cols(a);
        CHECK("union_rows hardcodes 4x3", ur.rows() == 4 && ur.cols() == 3 && ur.size() == 12);
        CHECK("union_rows hardcoded [3,2] = 6", ur(3, 2) == 6);
        CHECK("union_rows == [A;A] exactly", [&] {
            std::vector<D> exp = { 1,2,3,4,5,6,1,2,3,4,5,6 };
            return ur.matrix_data() == exp;
            }());
        CHECK("union_rows matches independent reference", ref::same(ref::urows(rA(), rA()), ur));
        CHECK("union_rows with 3x2 B (same cols) matches reference", [&] {
            M c(3, 3, { 1,2,3,4,5,6,7,8,9 });
            ref::raw<D> rc(3, 3, { 1,2,3,4,5,6,7,8,9 });
            return ref::same(ref::urows(rA(), rc), a.union_rows(c));
            }());
        CHECK("union_rows column mismatch throws", [&] {
            try { (void)a.union_rows(b); return false; }
            catch (const std::invalid_argument& e) {
                return std::string(e.what()).find("column count mismatch") != std::string::npos;
            }
            }());
        CHECK("union_rows with empty 0x3 is identity-like", [&] {
            M z(0, 3);
            return a.union_rows(z) == a;
            }());
        CHECK("union_cols hardcodes 2x6", uc.rows() == 2 && uc.cols() == 6 && uc.size() == 12);
        CHECK("union_cols hardcoded [1,0]=4, [1,3]=4", uc(1, 0) == 4 && uc(1, 3) == 4);
        CHECK("union_cols == [A A] exactly", [&] {
            std::vector<D> exp = { 1,2,3,1,2,3,4,5,6,4,5,6 };
            return uc.matrix_data() == exp;
            }());
        CHECK("union_cols matches independent reference", ref::same(ref::ucols(rA(), rA()), uc));
        CHECK("union_cols with 2x2 C (same rows) matches reference", [&] {
            M c(2, 2, { 9,8,7,6 });
            ref::raw<D> rc(2, 2, { 9,8,7,6 });
            return ref::same(ref::ucols(rA(), rc), a.union_cols(c));
            }());
        CHECK("union_cols row mismatch throws", [&] {
            try { (void)a.union_cols(b); return false; }
            catch (const std::invalid_argument& e) {
                return std::string(e.what()).find("row count mismatch") != std::string::npos;
            }
            }());
        CHECK("union_cols with empty 2x0 is identity-like", [&] {
            M z(2, 0);
            return a.union_cols(z) == a;
            }());
        CHECK("union_rows / union_cols are NOT commutative in shape", [&] {
            auto u1 = a.union_rows(a), u2 = a.union_cols(a);
            return u1.rows() != u2.rows() && u1.cols() != u2.cols();
            }());
    }

    // --------------------------------------------------- 7 arithmetic
    section("7. operator+ / += / - / -= / unary-");
    {
        auto a = A();
        CHECK("operator+ hardcoded [1,2] = 12", (A() + A())(1, 2) == 12);
        CHECK("operator+ flat hardcoded {2,4,6,8,10,12}", [&] {
            auto s = A() + A();
            return s.matrix_data() == std::vector<D>({ 2,4,6,8,10,12 });
            }());
        CHECK("operator+ matches independent reference", ref::same(ref::add(rA(), rA()), A() + A()));
        CHECK("operator+ dimensions mismatch throws", [&] {
            try { (void)(A() + B()); return false; }
            catch (const std::invalid_argument& e) {
                return std::string(e.what()).find("dimensions must match") != std::string::npos;
            }
            }());
        CHECK("operator+= doubles in place", [&] {
            auto m = A(); m += A();
            return m.matrix_data() == std::vector<D>({ 2,4,6,8,10,12 })
                && ref::same(ref::add(rA(), rA()), m);
            }());
        CHECK("operator+= returns *this (reference)", [&] {
            auto m = A(); auto& r = (m += A());
            return &r == &m && m(1, 2) == 12;
            }());
        CHECK("operator+= with self is safe (no iterator invalidation)", [&] {
            auto m = A(); m += m;
            return m.matrix_data() == std::vector<D>({ 2,4,6,8,10,12 });
            }());
        CHECK("operator+= dimensions mismatch throws", [&] {
            auto m = A();
            try { m += B(); return false; }
            catch (const std::invalid_argument&) { return m == A(); }
            }());
        CHECK("operator- zeroes out A-A", [&] {
            auto d = A() - A();
            for (auto v : d.matrix_data()) if (v != D(0)) return false;
            return d.rows() == 2 && d.cols() == 3;
            }());
        CHECK("operator- hardcoded A - C", [&] {
            M c(2, 3, { 1,0,1,0,1,0 });
            auto d = A() - c;
            return d.matrix_data() == std::vector<D>({ 0,2,2,4,4,6 });
            }());
        CHECK("operator- matches independent reference", [&] {
            ref::raw<D> rc(2, 3, { 1,0,1,0,1,0 });
            M c(2, 3, { 1,0,1,0,1,0 });
            return ref::same(ref::sub(rA(), rc), A() - c);
            }());
        CHECK("operator- dimensions mismatch throws", [&] {
            try { (void)(A() - B()); return false; }
            catch (const std::invalid_argument&) { return true; }
            }());
        CHECK("operator-= subtracts in place", [&] {
            auto m = A(); M c(2, 3, { 1,0,1,0,1,0 }); m -= c;
            return m.matrix_data() == std::vector<D>({ 0,2,2,4,4,6 });
            }());
        CHECK("operator-= returns *this (reference)", [&] {
            auto m = A(); auto& r = (m -= A());
            return &r == &m && m(0, 0) == 0;
            }());
        CHECK("operator-= dimensions mismatch throws", [&] {
            auto m = A();
            try { m -= B(); return false; }
            catch (const std::invalid_argument&) { return m == A(); }
            }());
        CHECK("unary- hardcoded [0,0] = -1", (-A())(0, 0) == -1);
        CHECK("unary- flat hardcoded {-1,-2,-3,-4,-5,-6}", [&] {
            auto n = -A();
            return n.matrix_data() == std::vector<D>({ -1,-2,-3,-4,-5,-6 });
            }());
        CHECK("unary- matches independent reference", ref::same(ref::neg(rA()), -A()));
        CHECK("unary- is an involution", -(-A()) == A());
        CHECK("A + (-A) == 0", [&] {
            auto s = A() + (-A());
            for (auto v : s.matrix_data()) if (v != D(0)) return false;
            return true;
            }());
        CHECK("(A + A) - A == A", [&] {
            auto r = (A() + A()) - A();
            return r == A();
            }());
        CHECK("unsigned unary- wraps modulo 2^32 (known boundary)", [&] {
            lib::math::matrix<unsigned> u(1, 2, { 1u, 7u });
            auto n = -u;
            return n(0, 0) == 4294967295u && n(0, 1) == 4294967289u;
            }());
        info("Arithmetic writes result.data[i] directly (no bounds re-check); shape is validated up front.");
    }

    // --------------------------------------------------- 8 templates / boundaries
    section("8. template instantiation / known boundaries");
    {
        CHECK("int instantiation: full pipeline matches independent references", [&] {
            lib::math::matrix<int> a(2, 3, { 1,2,3,4,5,6 }), b(3, 2, { 7,8,9,10,11,12 });
            ref::raw<int> ra(2, 3, { 1,2,3,4,5,6 }), rb(3, 2, { 7,8,9,10,11,12 });
            auto c = a * b;
            return ref::same(ref::mul(ra, rb), c) && c(0, 0) == 58 && c(1, 1) == 154
                && ref::same(ref::transpose(ra), a.transpose())
                && ref::same(ref::dsum(ra, rb), a.direct_sum(b))
                && ref::same(ref::urows(ra, ra), a.union_rows(a))
                && ref::same(ref::ucols(ra, ra), a.union_cols(a))
                && ref::same(ref::add(ra, ra), a + a)
                && ref::same(ref::neg(ra), -a);
            }());
        CHECK("float instantiation: ==, transpose, min", [&] {
            lib::math::matrix<float> a(2, 3, { 1,2,3,4,5,6 });
            lib::math::matrix<float> x(2, 3, { 3,1,4,1,5,9 });
            ref::raw<float> ra(2, 3, { 1,2,3,4,5,6 }), rx(2, 3, { 3,1,4,1,5,9 });
            return ref::same(ref::transpose(ra), a.transpose())
                && ref::same(ref::emin(ra, rx), a.elementwise_min(x))
                && a == a && !(a != a);
            }());
        CHECK("long double instantiation: operator*", [&] {
            lib::math::matrix<long double> a(2, 3, { 1,2,3,4,5,6 });
            lib::math::matrix<long double> b(3, 2, { 7,8,9,10,11,12 });
            ref::raw<long double> ra(2, 3, { 1,2,3,4,5,6 }), rb(3, 2, { 7,8,9,10,11,12 });
            return ref::same(ref::mul(ra, rb), a * b);
            }());
        CHECK("unsigned instantiation: += / -= / unary-", [&] {
            lib::math::matrix<unsigned> a(1, 3, { 5u, 7u, 9u });
            lib::math::matrix<unsigned> b(1, 3, { 2u, 3u, 4u });
            a += b;
            const bool ok1 = (a(0, 0) == 7u && a(0, 2) == 13u);
            a -= b;
            return ok1 && (a(0, 0) == 5u && a(0, 2) == 9u);
            }());
        CHECK("matrix<bool> satisfies is_number and elementwise_min works", [&] {
            lib::math::matrix<bool> p(2, 2, { true, false, true, true });
            lib::math::matrix<bool> q(2, 2, { true, true, false, true });
            auto r = p.elementwise_min(q);
            std::vector<bool> got(r.matrix_data().begin(), r.matrix_data().end());
            return lib::is_number<bool> && lib::is_bool<bool>
                && got == std::vector<bool>({ true, false, false, true });
            }());
        CHECK("matrix<bool> unary- works via vector<bool> proxy assignment", [&] {
            lib::math::matrix<bool> p(1, 2, { true, false });
            auto n = -p;
            std::vector<bool> got(n.matrix_data().begin(), n.matrix_data().end());
            return got == std::vector<bool>({ true, false });
            }());
        CHECK("all operations are const-correct on a const source", [&] {
            const M a = A(), b = B();
            return ref::same(ref::mul(rA(), rB()), a * b)
                && ref::same(ref::transpose(rA()), a.transpose())
                && ref::same(ref::dsum(rA(), rB()), a.direct_sum(b))
                && (a == A()) && !(a != A());
            }());
        CHECK("chained operations keep the independent-reference result", [&] {
            M c(2, 3, { 1,0,1,0,1,0 });
            ref::raw<D> rc(2, 3, { 1,0,1,0,1,0 });
            auto r = (A() + A()) - c;
            return ref::same(ref::sub(ref::add(rA(), rA()), rc), r);
            }());
        CHECK("empty matrices survive + / - / * / unary-", [&] {
            M z(0, 0);
            return (z + z).size() == 0 && (z - z).size() == 0
                && (z * z).size() == 0 && (-z).size() == 0;
            }());
        info("KNOWN BOUNDARY: matrix<bool> non-const operator() cannot compile -- std::vector<bool>");
        info("  returns a proxy, so 'T& operator()' cannot bind. Only matrix_data() / proxy-based");
        info("  writes (elementwise_min, unary-) work for bool. Verified by -fsyntax-only, not asserted here.");
        info("matrix_data() const overload is NOT declared noexcept (the non-const one is).");
        info("No operator& is defined despite the Intersection comment; use elementwise_min().");
        info("operator== uses exact != on T; for floating-point tables here all values are exact integers.");
    }

    std::cout << "\n\033[1m==========================================================\033[0m\n"
        << "\033[1m Summary: " << g_pass << " / " << g_total << " passed\033[0m";
    if (g_fail) {
        std::cout << "  \033[31m" << g_fail << " FAILED\033[0m\n";
        for (auto& f : g_fails) std::cout << "   - " << f << "\n";
    }
    else std::cout << "  \033[32mALL GREEN\033[0m\n";
    std::cout << "\033[1m==========================================================\033[0m\n";
    return g_fail ? 1 : 0;
}

// Test :

/*

--- 1. construction / shape / access / exceptions / iterators / concepts ---
  [PASS] A is 2x3, size 6
  [PASS] B is 3x2, size 6
  [PASS] row-major flat layout hardcoded
  [PASS] operator() reads row-major
  [PASS] const operator() reads row-major
  [PASS] operator() is a mutable reference
  [PASS] default ctor (r,c) zero-initializes
  [PASS] data-size mismatch throws invalid_argument
  [PASS] out-of-range access throws out_of_range
  [PASS] out-of-range on const matrix throws out_of_range
  [PASS] out-of-range checks BOTH bounds independently
  [PASS] empty 0x0 matrix is valid
  [PASS] empty 0x3 and 3x0 matrices are valid
  [PASS] begin/end iterate the flat data
  [PASS] const begin/end iterate the flat data
  [PASS] begin/end/matrix_data non-const are noexcept
  [PASS] matrix_data() is the actual storage (not a copy)
  [PASS] is_number accepts integral and floating types
  [PASS] matrix<T> requires is_number<T>
    (info) size() returns data.size() = rows*cols, not the number of rows.
    (info) check_matrix only checks upper bounds (size_t cannot be negative).

--- 2. transpose / operator== / operator!= ---
  [PASS] transpose dimensions 3x2
  [PASS] transpose hardcoded [2,1] = 6
  [PASS] transpose hardcoded flat {1,4,2,5,3,6}
  [PASS] transpose matches independent double-loop reference
  [PASS] transpose is an involution
  [PASS] transpose of a non-square 3x2
  [PASS] operator== is true for equal shape and data
  [PASS] operator== is false for different data
  [PASS] operator== is false for different shape, same flat data
  [PASS] operator!= is the negation of operator==
  [PASS] transpose of empty 0x0 is empty

--- 3. operator* vs independent triple-loop reference ---
  [PASS] A*B dimensions 2x2
  [PASS] A*B hardcoded 58,64,139,154
  [PASS] A*B matches independent triple-loop reference
  [PASS] operator* result is zero-initialized before accumulation
  [PASS] cols/rows mismatch throws invalid_argument
  [PASS] non-square 3x2 * 2x3 matches reference
  [PASS] identity matrix is a right neutral element
  [PASS] identity matrix is a left neutral element
  [PASS] A * (3x0) gives a 2x0 empty result
  [PASS] (0x3) * (3x2) gives a 0x2 empty result
  [PASS] operator*(matrix<bool>) is disabled by requires
  [PASS] float multiplication matches independent reference
    (info) operator* uses the i-k-j loop order (accumulates into result(i,j)).
    (info) requires (!lib::is_bool<T>) excludes bool multiplication; bool is is_integral hence is_number.

--- 4. elementwise_min (numeric min / bool AND) ---
  [PASS] numeric min hardcoded {1,1,3,1,5,6}
  [PASS] numeric min matches independent elementwise reference
  [PASS] min is commutative in value
  [PASS] min with itself is identity
  [PASS] min dimensions mismatch throws invalid_argument
  [PASS] min with negative / zero values
  [PASS] bool branch is logical AND, hardcoded {1,0,0,1}
  [PASS] bool elementwise_min dimensions mismatch throws
    (info) Function is named elementwise_min and commented as Intersection / operator&, but no operator& is defined.
    (info) if constexpr (lib::is_bool<T>) branch uses &&; numeric branch uses std::min semantics.

--- 5. direct_sum (block-diagonal layout) ---
  [PASS] direct_sum dimensions (2+3)x(3+2) = 5x5
  [PASS] direct_sum hardcoded 5x5 layout
  [PASS] direct_sum matches independent block reference
  [PASS] direct_sum upper-left block is exactly A
  [PASS] direct_sum lower-right block is exactly B
  [PASS] direct_sum off-diagonal blocks are zero
  [PASS] direct_sum(A, A) matches independent reference
  [PASS] direct_sum with a 0x0 matrix is identity-like
    (info) fill A writes directly into result.data[i*(c1+c2)+j]; fill B goes through result(...).

--- 6. union_rows / union_cols (concatenation) ---
  [PASS] union_rows hardcodes 4x3
  [PASS] union_rows hardcoded [3,2] = 6
  [PASS] union_rows == [A;A] exactly
  [PASS] union_rows matches independent reference
  [PASS] union_rows with 3x2 B (same cols) matches reference
  [PASS] union_rows column mismatch throws
  [PASS] union_rows with empty 0x3 is identity-like
  [PASS] union_cols hardcodes 2x6
  [PASS] union_cols hardcoded [1,0]=4, [1,3]=4
  [PASS] union_cols == [A A] exactly
  [PASS] union_cols matches independent reference
  [PASS] union_cols with 2x2 C (same rows) matches reference
  [PASS] union_cols row mismatch throws
  [PASS] union_cols with empty 2x0 is identity-like
  [PASS] union_rows / union_cols are NOT commutative in shape

--- 7. operator+ / += / - / -= / unary- ---
  [PASS] operator+ hardcoded [1,2] = 12
  [PASS] operator+ flat hardcoded {2,4,6,8,10,12}
  [PASS] operator+ matches independent reference
  [PASS] operator+ dimensions mismatch throws
  [PASS] operator+= doubles in place
  [PASS] operator+= returns *this (reference)
  [PASS] operator+= with self is safe (no iterator invalidation)
  [PASS] operator+= dimensions mismatch throws
  [PASS] operator- zeroes out A-A
  [PASS] operator- hardcoded A - C
  [PASS] operator- matches independent reference
  [PASS] operator- dimensions mismatch throws
  [PASS] operator-= subtracts in place
  [PASS] operator-= returns *this (reference)
  [PASS] operator-= dimensions mismatch throws
  [PASS] unary- hardcoded [0,0] = -1
  [PASS] unary- flat hardcoded {-1,-2,-3,-4,-5,-6}
  [PASS] unary- matches independent reference
  [PASS] unary- is an involution
  [PASS] A + (-A) == 0
  [PASS] (A + A) - A == A
  [PASS] unsigned unary- wraps modulo 2^32 (known boundary)
    (info) Arithmetic writes result.data[i] directly (no bounds re-check); shape is validated up front.

--- 8. template instantiation / known boundaries ---
  [PASS] int instantiation: full pipeline matches independent references
  [PASS] float instantiation: ==, transpose, min
  [PASS] long double instantiation: operator*
  [PASS] unsigned instantiation: += / -= / unary-
  [PASS] matrix<bool> satisfies is_number and elementwise_min works
  [PASS] matrix<bool> unary- works via vector<bool> proxy assignment
  [PASS] all operations are const-correct on a const source
  [PASS] chained operations keep the independent-reference result
  [PASS] empty matrices survive + / - / * / unary-
    (info) KNOWN BOUNDARY: matrix<bool> non-const operator() cannot compile -- std::vector<bool>
    (info)   returns a proxy, so 'T& operator()' cannot bind. Only matrix_data() / proxy-based
    (info)   writes (elementwise_min, unary-) work for bool. Verified by -fsyntax-only, not asserted here.
    (info) matrix_data() const overload is NOT declared noexcept (the non-const one is).
    (info) No operator& is defined despite the Intersection comment; use elementwise_min().
    (info) operator== uses exact != on T; for floating-point tables here all values are exact integers.

==========================================================
 Summary: 104 / 104 passed  ALL GREEN
==========================================================
*/
