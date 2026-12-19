#include "stat/welford.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

using D = double;

static int g_total = 0, g_pass = 0, g_fail = 0;
static std::vector<std::string> g_fails;

#define CHECK(name, ...)                                                         \
    do {                                                                         \
        ++g_total;                                                               \
        if (__VA_ARGS__) { ++g_pass; std::cout << "  \033[32m[PASS]\033[0m " << name << "\n"; } \
        else { ++g_fail; g_fails.push_back(name);                                  \
               std::cout << "  \033[31m[FAIL]\033[0m " << name << "\n"; }         \
    } while (0)

static void section(const std::string& s)
{
    std::cout << "\n\033[1;36m--- " << s << " ---\033[0m\n";
}

static bool near(D a, D b, D eps = 1e-9) { return std::fabs(a - b) <= eps * (1 + std::fabs(a) + std::fabs(b)); }
static bool near_l(long double a, long double b, long double eps = 1e-12L)
{
    return std::fabs(a - b) <= eps * (1 + std::fabs(a) + std::fabs(b));
}

// -----------------------------------------------------------------------------
// Independent reference: naive two-pass moments in long double.
// Written from the definition (mean, sum of squared deviations, s^2 = M2/(n-1)),
// never calling lib::math::welford, so it is an external anchor.
// -----------------------------------------------------------------------------
namespace ref
{
    struct moments { long double mean = 0, m2 = 0, var = 0; };

    template <class T>
    moments two_pass(const std::vector<T>& v)
    {
        moments r;
        if (v.empty()) return r;
        long double s = 0;
        for (auto x : v) s += static_cast<long double>(x);
        r.mean = s / static_cast<long double>(v.size());
        for (auto x : v)
        {
            const long double d = static_cast<long double>(x) - r.mean;
            r.m2 += d * d;
        }
        r.var = (v.size() > 1) ? r.m2 / static_cast<long double>(v.size() - 1) : 0.0L;
        return r;
    }
}

// Deterministic LCG, independent of the library's RNG.
static uint64_t g_lcg = 0x123456789abcdefULL;
static long double lcg01()
{
    g_lcg = g_lcg * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<long double>(g_lcg >> 11) * (1.0L / (1ULL << 53));
}

// Hard-coded anchors for the 10-point table (exact rational values):
//   mean = 343/100, M2 = 167861/1000, s^2 = 167861/9000
static const std::vector<D> kTable{ 2.3, -1.1, 8.7, 4.4, 0.2, 9.9, -3.3, 5.5, 6.6, 1.1 };
static const D kMeanTable = 3.43;
static const D kM2Table = 167.861;
static const D kVarTable = 18.651222222222223;
static const D kMeanSplit = 3.43;
static const D kVarSplit = 18.651222222222223;
static const D kDeltaSplit = -0.24166666666666667;

template <class T>
static lib::math::welford<T> feed(const std::vector<T>& v)
{
    lib::math::welford<T> w;
    w.incoming(v);
    return w;
}

// =============================================================================
int main()
{
    section("1. empty state / constructor invariants");
    {
        lib::math::welford<D> w;
        CHECK("count_result() == 0 on empty", w.count_result() == 0);
        CHECK("mean_result() == 0 on empty", w.mean_result() == D(0));
        CHECK("variance_result() == 0 on empty (count <= 1 branch)", w.variance_result() == D(0));
        CHECK("count_result() returns long long",
            std::is_same_v<decltype(w.count_result()), long long>);
        CHECK("default template argument is long double",
            std::is_same_v<lib::math::welford<>, lib::math::welford<long double>>);

        lib::math::welford<D> empty_other;
        w.set_diff(empty_other);
        CHECK("set_diff with empty other is a no-op",
            w.count_result() == 0 && w.mean_result() == D(0) && w.variance_result() == D(0));
    }

    // ------------------------------------------------------------- 2 one / two points
    section("2. one-point and two-point closed forms");
    {
        lib::math::welford<D> one;
        one.incoming(D(3.7));
        CHECK("single point: count == 1", one.count_result() == 1);
        CHECK("single point: mean == x", near(one.mean_result(), D(3.7)));
        CHECK("single point: variance == 0", one.variance_result() == D(0));

        lib::math::welford<D> two;
        two.incoming(D(1.25));
        two.incoming(D(-3.75));
        CHECK("two points: mean = (a+b)/2", near(two.mean_result(), D(-1.25)));
        CHECK("two points: M2 = (a-b)^2/2, s^2 = M2/(n-1)", near(two.variance_result(), D(12.5)));
        CHECK("two points: matches two-pass reference",
            near(two.mean_result(), static_cast<D>(ref::two_pass(std::vector<D>{ D(1.25), D(-3.75) }).mean)) &&
            near(two.variance_result(), static_cast<D>(ref::two_pass(std::vector<D>{ D(1.25), D(-3.75) }).var)));

        lib::math::welford<D> dup;
        dup.incoming(D(5)); dup.incoming(D(5)); dup.incoming(D(5));
        CHECK("constant series: variance == 0", dup.variance_result() == D(0));
        CHECK("constant series: mean == constant", near(dup.mean_result(), D(5)));
    }

    // ------------------------------------------------------------- 3 table anchors
    section("3. hard-coded 10-point table anchors");
    {
        lib::math::welford<D> w = feed(kTable);
        CHECK("count == 10", w.count_result() == 10);
        CHECK("mean matches exact rational 343/100", near(w.mean_result(), kMeanTable, 1e-14));
        CHECK("variance matches exact rational 167861/9000", near(w.variance_result(), kVarTable, 1e-14));
        CHECK("M2 = variance * (n-1) = 167861/1000", near(w.variance_result() * D(9), kM2Table, 1e-13));
        const ref::moments r = ref::two_pass(kTable);
        CHECK("table mean matches independent two-pass", near_l(w.mean_result(), r.mean));
        CHECK("table variance matches independent two-pass", near_l(w.variance_result(), r.var));
        CHECK("table M2 matches independent two-pass", near_l(w.variance_result() * D(9), r.m2));

        lib::math::welford<D> scalar, vec;
        for (D x : kTable) scalar.incoming(x);
        vec.incoming(kTable);
        CHECK("incoming(vector) == repeated incoming(scalar)",
            scalar.count_result() == vec.count_result() &&
            near(scalar.mean_result(), vec.mean_result(), 1e-14) &&
            near(scalar.variance_result(), vec.variance_result(), 1e-14));
        CHECK("empty vector incoming is a no-op", [&] {
            lib::math::welford<D> e; e.incoming(std::vector<D>{});
            return e.count_result() == 0 && e.mean_result() == D(0); }());
    }

    // ------------------------------------------------------------- 4 online vs two-pass
    section("4. online accumulation vs independent two-pass (random data)");
    {
        g_lcg = 0x123456789abcdefULL;
        std::vector<D> v;
        for (int i = 0; i < 20000; ++i) v.push_back(static_cast<D>((lcg01() - 0.5L) * 200.0L));
        lib::math::welford<D> w = feed(v);
        const ref::moments r = ref::two_pass(v);
        CHECK("20000 points: count correct", w.count_result() == static_cast<long long>(v.size()));
        CHECK("20000 points: mean matches two-pass", near_l(w.mean_result(), r.mean, 1e-10L));
        CHECK("20000 points: variance matches two-pass", near_l(w.variance_result(), r.var, 1e-10L));
        CHECK("20000 points: variance is positive", w.variance_result() > 0);

        // Incremental calls must equal one batch call on the concatenation.
        lib::math::welford<D> inc;
        for (size_t i = 0; i < v.size(); i += 137)
        {
            std::vector<D> chunk(v.begin() + i, v.begin() + std::min(i + 137, v.size()));
            inc.incoming(chunk);
        }
        CHECK("chunked incoming equals single batch",
            near(inc.mean_result(), w.mean_result(), 1e-12) &&
            near(inc.variance_result(), w.variance_result(), 1e-12));

        // Shift invariance: adding a constant shifts mean, leaves variance intact.
        std::vector<D> shifted = v;
        for (auto& x : shifted) x += D(1000);
        lib::math::welford<D> ws = feed(shifted);
        CHECK("shift by +1000 moves mean by +1000", near(ws.mean_result(), w.mean_result() + D(1000), 1e-9));
        CHECK("shift by +1000 leaves variance unchanged", near(ws.variance_result(), w.variance_result(), 1e-8));
    }

    // ------------------------------------------------------------- 5 set_diff / Chan
    section("5. set_diff() merge contract (Chan et al.)");
    {
        lib::math::welford<D> a, b, all;
        for (size_t i = 0; i < 4; ++i) { a.incoming(kTable[i]); all.incoming(kTable[i]); }
        for (size_t i = 4; i < kTable.size(); ++i) { b.incoming(kTable[i]); all.incoming(kTable[i]); }
        CHECK("split 4/6: delta = mu_B - mu_A", near(b.mean_result() - a.mean_result(), kDeltaSplit, 1e-14));
        lib::math::welford<D> merged = a; merged.set_diff(b);
        CHECK("merged count = nA + nB", merged.count_result() == 10);
        CHECK("merged mean matches exact rational", near(merged.mean_result(), kMeanSplit, 1e-14));
        CHECK("merged variance matches exact rational", near(merged.variance_result(), kVarSplit, 1e-13));
        CHECK("merged mean == single-pass mean", near(merged.mean_result(), all.mean_result(), 1e-14));
        CHECK("merged variance == single-pass variance", near(merged.variance_result(), all.variance_result(), 1e-13));
        CHECK("merged variance matches independent two-pass",
            near_l(merged.variance_result(), ref::two_pass(kTable).var, 1e-12L));
        CHECK("source object a unchanged after set_diff",
            a.count_result() == 4 && near(a.mean_result(), static_cast<D>(ref::two_pass(std::vector<D>(kTable.begin(), kTable.begin() + 4)).mean)));

        lib::math::welford<D> rev = b; rev.set_diff(a);
        CHECK("merge is order-independent in mean", near(rev.mean_result(), merged.mean_result(), 1e-14));
        CHECK("merge is order-independent in variance", near(rev.variance_result(), merged.variance_result(), 1e-13));

        lib::math::welford<D> from_empty; from_empty.set_diff(b);
        CHECK("empty.merge(B) reproduces B",
            from_empty.count_result() == b.count_result() &&
            near(from_empty.mean_result(), b.mean_result(), 1e-14) &&
            near(from_empty.variance_result(), b.variance_result(), 1e-13));
        lib::math::welford<D> self = a; self.set_diff(a);
        std::vector<D> doubled; for (int k = 0; k < 2; ++k) for (size_t i = 0; i < 4; ++i) doubled.push_back(kTable[i]);
        CHECK("self-merge equals feeding the data twice",
            self.count_result() == 8 && near(self.mean_result(), static_cast<D>(ref::two_pass(doubled).mean), 1e-13) &&
            near(self.variance_result(), static_cast<D>(ref::two_pass(doubled).var), 1e-12));
    }

    // ------------------------------------------------------------- 6 multi-block merge
    section("6. chained multi-block merge equals full pass");
    {
        g_lcg = 0xfeedface12345678ULL;
        std::vector<D> v;
        for (int i = 0; i < 9000; ++i) v.push_back(static_cast<D>((lcg01() - 0.5L) * 1000.0L));
        const ref::moments r = ref::two_pass(v);

        lib::math::welford<D> chain;
        size_t off = 0;
        for (size_t sz : {size_t{ 1 }, size_t{ 7 }, size_t{ 100 }, size_t{ 2000 }, size_t{ 3000 }, size_t{ 3892 }})
        {
            lib::math::welford<D> part;
            part.incoming(std::vector<D>(v.begin() + off, v.begin() + off + sz));
            chain.set_diff(part);
            off += sz;
        }
        CHECK("chained merge covers all 9000 points", chain.count_result() == 9000 && off == v.size());
        CHECK("chained merge mean matches two-pass", near_l(chain.mean_result(), r.mean, 1e-10L));
        CHECK("chained merge variance matches two-pass", near_l(chain.variance_result(), r.var, 1e-9L));
        lib::math::welford<D> full = feed(v);
        CHECK("chained merge agrees with full single pass",
            near(chain.mean_result(), full.mean_result(), 1e-10) &&
            near(chain.variance_result(), full.variance_result(), 1e-9));

        // Large-offset data: the classic case where naive sums fail.
        std::vector<D> big;
        for (int i = 0; i < 10000; ++i) big.push_back(D(1e9) + static_cast<D>(lcg01() - 0.5L));
        const ref::moments rb = ref::two_pass(big);
        lib::math::welford<D> wb;
        lib::math::welford<D> half1, half2;
        half1.incoming(std::vector<D>(big.begin(), big.begin() + 5000));
        half2.incoming(std::vector<D>(big.begin() + 5000, big.end()));
        wb.set_diff(half1); wb.set_diff(half2);
        CHECK("large-offset merge: count correct", wb.count_result() == 10000);
        CHECK("large-offset merge: variance matches two-pass", near_l(wb.variance_result(), rb.var, 1e-6L));
        CHECK("large-offset merge: mean matches two-pass", near_l(wb.mean_result(), rb.mean, 1e-9L));
    }

    // ------------------------------------------------------------- 7 numerical stability
    section("7. numerical stability vs naive sum-of-squares");
    {
        g_lcg = 0xabcdef0123456789ULL;
        std::vector<D> big;
        for (int i = 0; i < 10000; ++i) big.push_back(D(1e9) + static_cast<D>(lcg01() - 0.5L));
        const ref::moments r = ref::two_pass(big);
        lib::math::welford<D> w = feed(big);

        D s = 0, s2 = 0;
        for (D x : big) { s += x; s2 += x * x; }
        const D naive_var = (s2 - s * s / D(big.size())) / D(big.size() - 1);

        const long double ew = std::fabs(static_cast<long double>(w.variance_result()) - r.var);
        const long double en = std::fabs(static_cast<long double>(naive_var) - r.var);
        std::cout << "    (two-pass var = " << std::setprecision(12) << r.var
            << ", welford = " << w.variance_result()
            << ", naive = " << naive_var << ")\n";
        CHECK("Welford variance close to two-pass at 1e9 offset", ew < 1e-6L);
        CHECK("Welford far more accurate than naive sum-of-squares", en > ew * 1000.0L);
        CHECK("Welford mean at 1e9 offset matches two-pass", near_l(w.mean_result(), r.mean, 1e-9L));
    }

    // ------------------------------------------------------------- 8 invalid results
    section("8. check_isinf_or_isnan guard on result accessors");
    {
        const D nan_v = std::numeric_limits<D>::quiet_NaN();
        const D inf_v = std::numeric_limits<D>::infinity();

        lib::math::welford<D> wn; wn.incoming(nan_v);
        bool nan_caught = false;
        try { (void)wn.mean_result(); }
        catch (const std::runtime_error& e)
        {
            nan_caught = std::string(e.what()).find("NaN") != std::string::npos;
        }
        CHECK("NaN in data -> mean_result() throws runtime_error with NaN", nan_caught);
        bool nan_var_caught = false;
        try { (void)wn.variance_result(); }
        catch (const std::runtime_error&) { nan_var_caught = true; }
        CHECK("NaN in data -> variance_result() throws", nan_var_caught);
        CHECK("NaN does not corrupt count_result()", wn.count_result() == 1);

        lib::math::welford<D> wi; wi.incoming(inf_v);
        bool inf_caught = false;
        try { (void)wi.mean_result(); }
        catch (const std::runtime_error& e)
        {
            inf_caught = std::string(e.what()).find("INF") != std::string::npos;
        }
        CHECK("Inf in data -> mean_result() throws runtime_error with INF", inf_caught);

        lib::math::welford<D> ok = feed(kTable);
        CHECK("clean data does not trigger guards",
            near(ok.mean_result(), kMeanTable, 1e-14) && near(ok.variance_result(), kVarTable, 1e-14));
    }

    // ------------------------------------------------------------- 9 template types
    section("9. template instantiation across floating types");
    {
        lib::math::welford<float> wf;
        lib::math::welford<double> wd;
        lib::math::welford<long double> wl;
        for (D x : kTable) { wf.incoming(static_cast<float>(x)); wd.incoming(x); wl.incoming(static_cast<long double>(x)); }
        CHECK("float instantiation: mean", near(static_cast<D>(wf.mean_result()), kMeanTable, 1e-6));
        CHECK("float instantiation: variance", near(static_cast<D>(wf.variance_result()), kVarTable, 1e-5));
        CHECK("double instantiation: variance", near(wd.variance_result(), kVarTable, 1e-13));
        CHECK("long double instantiation: mean", near_l(wl.mean_result(), 3.43L, 1e-12L));
        CHECK("long double instantiation: variance", near_l(wl.variance_result(), 18.651222222222223L, 1e-12L));
        CHECK("all three report count 10",
            wf.count_result() == 10 && wd.count_result() == 10 && wl.count_result() == 10);
    }

    // ---------------------------------------------------------------- summary
    std::cout << "\n\033[1m==========================================================\033[0m\n"
        << "\033[1m Summary: " << g_pass << " / " << g_total << " passed\033[0m";
    if (g_fail) {
        std::cout << "  \033[31m" << g_fail << " FAILED\033[0m\n";
        for (auto& f : g_fails) std::cout << "   - " << f << "\n";
    }
    else {
        std::cout << "  \033[32mALL GREEN\033[0m\n";
    }
    std::cout << "\033[1m==========================================================\033[0m\n";
    return g_fail ? 1 : 0;
}
// Total test
/*

--- 1. empty state / constructor invariants ---
  [PASS] count_result() == 0 on empty
  [PASS] mean_result() == 0 on empty
  [PASS] variance_result() == 0 on empty (count <= 1 branch)
  [PASS] count_result() returns long long
  [PASS] default template argument is long double
  [PASS] set_diff with empty other is a no-op

--- 2. one-point and two-point closed forms ---
  [PASS] single point: count == 1
  [PASS] single point: mean == x
  [PASS] single point: variance == 0
  [PASS] two points: mean = (a+b)/2
  [PASS] two points: M2 = (a-b)^2/2, s^2 = M2/(n-1)
  [PASS] two points: matches two-pass reference
  [PASS] constant series: variance == 0
  [PASS] constant series: mean == constant

--- 3. hard-coded 10-point table anchors ---
  [PASS] count == 10
  [PASS] mean matches exact rational 343/100
  [PASS] variance matches exact rational 167861/9000
  [PASS] M2 = variance * (n-1) = 167861/1000
  [PASS] table mean matches independent two-pass
  [PASS] table variance matches independent two-pass
  [PASS] table M2 matches independent two-pass
  [PASS] incoming(vector) == repeated incoming(scalar)
  [PASS] empty vector incoming is a no-op

--- 4. online accumulation vs independent two-pass (random data) ---
  [PASS] 20000 points: count correct
  [PASS] 20000 points: mean matches two-pass
  [PASS] 20000 points: variance matches two-pass
  [PASS] 20000 points: variance is positive
  [PASS] chunked incoming equals single batch
  [PASS] shift by +1000 moves mean by +1000
  [PASS] shift by +1000 leaves variance unchanged

--- 5. set_diff() merge contract (Chan et al.) ---
  [PASS] split 4/6: delta = mu_B - mu_A
  [PASS] merged count = nA + nB
  [PASS] merged mean matches exact rational
  [PASS] merged variance matches exact rational
  [PASS] merged mean == single-pass mean
  [PASS] merged variance == single-pass variance
  [PASS] merged variance matches independent two-pass
  [PASS] source object a unchanged after set_diff
  [PASS] merge is order-independent in mean
  [PASS] merge is order-independent in variance
  [PASS] empty.merge(B) reproduces B
  [PASS] self-merge equals feeding the data twice

--- 6. chained multi-block merge equals full pass ---
  [PASS] chained merge covers all 9000 points
  [PASS] chained merge mean matches two-pass
  [PASS] chained merge variance matches two-pass
  [PASS] chained merge agrees with full single pass
  [PASS] large-offset merge: count correct
  [PASS] large-offset merge: variance matches two-pass
  [PASS] large-offset merge: mean matches two-pass

--- 7. numerical stability vs naive sum-of-squares ---
    (two-pass var = 0.0848901032304, welford = 0.0848901216692, naive = -2516.83408341)
  [PASS] Welford variance close to two-pass at 1e9 offset
  [PASS] Welford far more accurate than naive sum-of-squares
  [PASS] Welford mean at 1e9 offset matches two-pass

--- 8. check_isinf_or_isnan guard on result accessors ---
  [PASS] NaN in data -> mean_result() throws runtime_error with NaN
  [PASS] NaN in data -> variance_result() throws
  [PASS] NaN does not corrupt count_result()
  [PASS] Inf in data -> mean_result() throws runtime_error with INF
  [PASS] clean data does not trigger guards

--- 9. template instantiation across floating types ---
  [PASS] float instantiation: mean
  [PASS] float instantiation: variance
  [PASS] double instantiation: variance
  [PASS] long double instantiation: mean
  [PASS] long double instantiation: variance
  [PASS] all three report count 10

==========================================================
 Summary: 63 / 63 passed  ALL GREEN
==========================================================
*/
