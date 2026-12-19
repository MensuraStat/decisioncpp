#include "stat/linear_regression_par.h"
#include "stat/regression_bootstrap.h"
#include "stat/linear_regression.h"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <span>
#include <string>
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

static bool near(long double a, long double b, long double eps = 1e-9L)
{
    return std::fabs(a - b) <= eps * (1 + std::fabs(a) + std::fabs(b));
}

static bool bit_equal(const std::vector<D>& a, const std::vector<D>& b)
{
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i)
        if (std::bit_cast<uint64_t>(a[i]) != std::bit_cast<uint64_t>(b[i])) return false;
    return true;
}

static void info(const std::string& s) { std::cout << "    (info) " << s << "\n"; }

// ---------------------------------------------------------------- timing
struct timing
{
    double min_ms = 0, med_ms = 0, max_ms = 0;
};

template <class F>
static timing measure(F&& fn, int repeats = 5)
{
    std::vector<double> t;
    t.reserve(repeats);
    for (int i = 0; i < repeats; ++i)
    {
        const auto t0 = std::chrono::steady_clock::now();
        fn();
        const auto t1 = std::chrono::steady_clock::now();
        t.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(t.begin(), t.end());
    return { t.front(), t[t.size() / 2], t.back() };
}

static constexpr int REPEATS = 5;
static double throughput(size_t work, double min_ms)
{
    return work / (min_ms * 1000.0);      // Mrepl/s (or Msamp/s), best case
}

static void table_header(const std::string& title, const std::string& effcol = "eff(%)")
{
    std::cout << "  " << title << "\n"
        << "  " << std::left << std::setw(34) << "case"
        << std::right << std::setw(11) << "min(ms)" << std::setw(11) << "med(ms)"
        << std::setw(11) << "max(ms)" << std::setw(12) << "Mrepl/s"
        << std::setw(11) << "speedup" << std::setw(10) << effcol << "\n"
        << "  " << std::string(89, '-') << "\n";
}

static void row(const std::string& name, const timing& t, size_t work,
    double speedup = 0.0, double eff = -1.0)
{
    std::cout << "  " << std::left << std::setw(34) << name
        << std::right << std::fixed << std::setprecision(2)
        << std::setw(11) << t.min_ms << std::setw(11) << t.med_ms
        << std::setw(11) << t.max_ms
        << std::setprecision(3) << std::setw(12) << throughput(work, t.min_ms)
        << std::setprecision(2) << std::setw(11) << speedup;
    if (eff >= 0) std::cout << std::setw(10) << eff;
    else std::cout << std::setw(10) << "-";
    std::cout << "\n" << std::defaultfloat;
}

// =============================================================================
// Independent reference: rewritten mix64 / RNG / mulhi64 / closed-form 2-column
// WLS, plus a purely serial block orchestrator. Nothing here calls
// lib::threadpool::ols_regression. `ref::` is the external arbiter (closed form);
// `serial::` uses the library's serial math layer for cost attribution.
// =============================================================================
namespace ref
{
    static uint64_t mix64(uint64_t x) noexcept
    {
        x += 0x9e3779b97f4a7c15ULL;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        return x ^ (x >> 31);
    }
    static uint64_t mulhi64(uint64_t a, uint64_t b)
    {
        const uint64_t al = a & 0xffffffffULL, ah = a >> 32;
        const uint64_t bl = b & 0xffffffffULL, bh = b >> 32;
        const uint64_t ll = al * bl, hl = ah * bl, lh = al * bh, hh = ah * bh;
        const uint64_t m1 = hl + (ll >> 32);
        const uint64_t m2 = lh + (m1 & 0xffffffffULL);
        return hh + (m1 >> 32) + (m2 >> 32);
    }
    struct rng
    {
        uint64_t s[4]{};
        rng() { reseed(0); }
        explicit rng(uint64_t seed) { reseed(seed); }
        void reseed(uint64_t seed)
        {
            uint64_t z = seed;
            for (int i = 0; i < 4; ++i)
            {
                z += 0x9e3779b97f4a7c15ULL;
                uint64_t t = z;
                t = (t ^ (t >> 30)) * 0xbf58476d1ce4e5b9ULL;
                t = (t ^ (t >> 27)) * 0x94d049bb133111ebULL;
                s[i] = t ^ (t >> 31);
            }
            if ((s[0] | s[1] | s[2] | s[3]) == 0) s[0] = 1;
        }
        static uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
        uint64_t next()
        {
            const uint64_t res = rotl(s[0] + s[3], 23) + s[0];
            const uint64_t t = s[1] << 17;
            s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3];
            s[2] ^= t; s[3] = rotl(s[3], 45);
            return res;
        }
        uint64_t get_number() { return next(); }
    };

    struct mat
    {
        size_t r = 0, c = 0;
        std::vector<long double> d;
        mat(size_t r_, size_t c_) : r(r_), c(c_), d(r_* c_, 0) {}
        long double& at(size_t i, size_t j) { return d[i * c + j]; }
        long double at(size_t i, size_t j) const { return d[i * c + j]; }
    };
    using beta2 = std::array<long double, 2>;

    static beta2 ols2(const mat& X, const std::vector<long double>& y,
        const std::vector<long double>& w)
    {
        long double sw = 0, sx = 0, sy = 0, sxx = 0, sxy = 0;
        for (size_t i = 0; i < X.r; ++i)
        {
            const long double wi = w.empty() ? 1.0L : w[i];
            const long double x = X.at(i, 1), yy = y[i];
            sw += wi; sx += wi * x; sy += wi * yy;
            sxx += wi * x * x; sxy += wi * x * yy;
        }
        const long double den = sw * sxx - sx * sx;
        if (!(std::fabs(den) > 1e-18L)) throw std::runtime_error("rank deficient");
        const long double b1 = (sw * sxy - sx * sy) / den;
        return { (sy - b1 * sx) / sw, b1 };
    }

    static size_t chunk_for(size_t n, size_t p)
    {
        (void)p;
        size_t c = 65536 / (n > 0 ? n : 1);
        if (c < 1) c = 1;
        if (c > 4096) c = 4096;
        return c;
    }

    // Purely serial block orchestration with a CLOSED-FORM fit (external arbiter).
    static std::vector<long double> replay(size_t B, uint64_t base, const mat& X,
        const std::vector<long double>& y, const std::vector<long double>& w)
    {
        const size_t n = X.r, p = 2;
        const size_t chunk = chunk_for(n, p);
        const size_t nblk = (B + chunk - 1) / chunk;
        const long double nan = std::numeric_limits<long double>::quiet_NaN();
        std::vector<long double> flat(B * p, nan);
        mat Xb(n, p);
        std::vector<long double> yb(n), wb;
        if (!w.empty()) wb.resize(n);
        std::vector<size_t> idx(n);
        for (size_t blk = 0; blk < nblk; ++blk)
        {
            const uint64_t blk_seed = base ^ mix64((uint64_t)blk + 1);
            rng g;
            if (blk_seed != 0) g.reseed(blk_seed);
            const size_t begin = blk * chunk;
            const size_t cnt = std::min(chunk, B - begin);
            for (size_t b = 0; b < cnt; ++b)
            {
                try
                {
                    for (size_t k = 0; k < n; ++k) idx[k] = (size_t)mulhi64(g.get_number(), (uint64_t)n);
                    for (size_t k = 0; k < n; ++k)
                    {
                        Xb.at(k, 0) = 1; Xb.at(k, 1) = X.at(idx[k], 1);
                        yb[k] = y[idx[k]];
                        if (!w.empty()) wb[k] = w[idx[k]];
                    }
                    auto bb = ols2(Xb, yb, wb);
                    if (std::isfinite(bb[0]) && std::isfinite(bb[1]))
                    {
                        flat[(begin + b) * p] = bb[0];
                        flat[(begin + b) * p + 1] = bb[1];
                    }
                }
                catch (const std::exception&) {}
            }
        }
        return flat;
    }
}

namespace serial
{
    // Same block orchestration, but using the library's serial math layer.
    // This is the fair "no thread-pool tax" performance baseline.
    static std::vector<D> blocks(const lib::math::matrix<D>& X, const std::vector<D>& y,
        size_t B, uint64_t base, const std::vector<D>& w = {}, D lambda = 0,
        bool has_intercept = true)
    {
        const size_t n = X.rows(), p = X.cols();
        const size_t chunk = ref::chunk_for(n, p);
        const size_t nblk = (B + chunk - 1) / chunk;
        const D nan = std::numeric_limits<D>::quiet_NaN();
        std::vector<D> flat(B * p, nan);
        std::vector<size_t> idx(n);
        for (size_t blk = 0; blk < nblk; ++blk)
        {
            const uint64_t blk_seed = base ^ ref::mix64((uint64_t)blk + 1);
            ref::rng g;
            if (blk_seed != 0) g.reseed(blk_seed);
            const size_t begin = blk * chunk;
            const size_t cnt = std::min(chunk, B - begin);
            for (size_t b = 0; b < cnt; ++b)
            {
                try
                {
                    for (size_t k = 0; k < n; ++k)
                        idx[k] = (size_t)ref::mulhi64(g.get_number(), (uint64_t)n);
                    lib::math::matrix<D> Xb(n, p);
                    std::vector<D> yb(n), wb;
                    if (!w.empty()) wb.resize(n);
                    for (size_t k = 0; k < n; ++k)
                    {
                        yb[k] = y[idx[k]];
                        if (!w.empty()) wb[k] = w[idx[k]];
                        for (size_t j = 0; j < p; ++j) Xb(k, j) = X(idx[k], j);
                    }
                    auto bb = lib::math::ols_regression<D>::fit(Xb, yb, wb, lambda, has_intercept).beta;
                    bool ok = bb.size() == p;
                    for (size_t j = 0; ok && j < p; ++j) ok = std::isfinite(bb[j]);
                    for (size_t j = 0; j < p; ++j)
                        flat[(begin + b) * p + j] = ok ? bb[j] : nan;
                }
                catch (const std::exception&) {}
            }
        }
        return flat;
    }

    // RNG/index lower bound: draw exactly n*B indices, no Xb/QR at all.
    static void index_only(size_t n, size_t B, uint64_t base)
    {
        const size_t chunk = ref::chunk_for(n, 2);
        const size_t nblk = (B + chunk - 1) / chunk;
        std::vector<size_t> idx(n);
        size_t sink = 0;
        for (size_t blk = 0; blk < nblk; ++blk)
        {
            const uint64_t blk_seed = base ^ ref::mix64((uint64_t)blk + 1);
            ref::rng g;
            if (blk_seed != 0) g.reseed(blk_seed);
            const size_t begin = blk * chunk;
            const size_t cnt = std::min(chunk, B - begin);
            for (size_t b = 0; b < cnt; ++b)
                for (size_t k = 0; k < n; ++k)
                    sink += idx[k] = (size_t)ref::mulhi64(g.get_number(), (uint64_t)n);
        }
        if (sink == static_cast<size_t>(-1)) std::cout << "";    // prevent optimising away
    }
}

// ------------------------------------------------------------------ fixtures
static lib::math::matrix<D> makeX(size_t n, size_t p = 2)
{
    lib::math::matrix<D> X(n, p);
    for (size_t i = 0; i < n; ++i)
    {
        X(i, 0) = 1;
        X(i, 1) = (D)i / (D)n;
        if (p > 2) X(i, 2) = X(i, 1) * X(i, 1);
    }
    return X;
}
static std::vector<D> makeY(const lib::math::matrix<D>& X)
{
    std::vector<D> y(X.rows());
    for (size_t i = 0; i < X.rows(); ++i)
        y[i] = 3 + 2 * X(i, 1) + (D)0.1 * std::sin((D)i);
    return y;
}
static ref::mat makeRefX(size_t n)
{
    ref::mat X(n, 2);
    for (size_t i = 0; i < n; ++i) { X.at(i, 0) = 1; X.at(i, 1) = (long double)i / (long double)n; }
    return X;
}
static std::vector<long double> makeRefY(const ref::mat& X)
{
    std::vector<long double> y(X.r);
    for (size_t i = 0; i < X.r; ++i) y[i] = 3 + 2 * X.at(i, 1) + 0.1L * std::sin((long double)i);
    return y;
}

using PAR = lib::threadpool::ols_regression<D>;

// =============================================================================
int main()
{
    // Persistent empty weight vector: the default w={} is a temporary and w_
    // stores its address (result::score/ll/aic/bic dereference it).
    const std::vector<D> W_EMPTY;

    const size_t N = 50;
    const size_t B = 10000;
    const uint64_t SEED = 1234;
    auto X = makeX(N);
    auto y = makeY(X);
    auto rX = makeRefX(N);
    auto rY = makeRefY(rX);
    const size_t CHUNK = ref::chunk_for(N, 2);
    const size_t NBLK = (B + CHUNK - 1) / CHUNK;

    std::cout << "--- 0. configuration ---\n"
        << "  hardware_concurrency = " << std::thread::hardware_concurrency()
        << " | W = 1/2/3/4/8/16 | independent serial reference, no thread pool\n"
        << "  N = " << N << " rows, p = 2, B = " << B << " replicates, repeats = " << REPEATS
        << ", chunk = " << CHUNK << ", nblk = " << NBLK << ", seed = " << SEED << "\n"
        << "  estimator: median (speedup/efficiency), min (best-case Mrepl/s)\n"
        << "  NOTE: timings are reported, never asserted.\n";

    // ------------------------------------------------------------- 1 baselines
    section("1. serial baselines (no thread pool, no atomic claiming)");
    timing t_blocks, t_stream, t_index;
    {
        t_blocks = measure([&] { (void)serial::blocks(X, y, B, SEED, W_EMPTY); });
        t_stream = measure([&] { (void)lib::math::regression_bootstrap<D>::run(X, y, B, SEED); });
        t_index = measure([&] { serial::index_only(N, B, SEED); });
        const double ov = t_blocks.med_ms - t_index.med_ms;
        table_header("serial / B=10000 replicates");
        row("independent blocks", t_blocks, B, 1.00);
        row("single stream (math layer)", t_stream, B, t_blocks.med_ms / t_stream.med_ms);
        row("index-only (RNG lb)", t_index, B, t_blocks.med_ms / t_index.med_ms);
        std::cout << "    (fit + matrix-build overhead = " << std::fixed << std::setprecision(2)
            << ov << " ms, " << std::setprecision(1)
            << 100.0 * ov / t_blocks.med_ms << "% over the index-only lower bound)\n"
            << std::defaultfloat;
        info("block-seed derivation is not chunked into the measured cost: nblk reseeds only.");
    }

    // --------------------------------------------------------- 2 W scaling
    section("2. worker-count scaling (W = 1 / 2 / 3 / 4 / 8 / 16)");
    double best_speedup = 0; size_t best_W = 1; double best_ms = 0, best_min = 0;
    std::vector<std::pair<size_t, std::vector<D>>> w_flat;
    {
        std::vector<std::pair<size_t, timing>> ts;
        for (size_t W : { size_t{ 1 }, size_t{ 2 }, size_t{ 3 }, size_t{ 4 }, size_t{ 8 }, size_t{ 16 } })
        {
            PAR m(W);
            auto t = measure([&] { (void)m.run(X, y, B, SEED, W_EMPTY); });
            ts.push_back({ W, t });
            w_flat.push_back({ W, std::vector<D>(m.get_all_ref().begin(), m.get_all_ref().end()) });
        }
        const double base = ts[0].second.med_ms;
        table_header("W scaling / speedup vs W=1 / eff = speedup/W");
        for (auto& [W, t] : ts)
        {
            const double sp = base / t.med_ms;
            row("W=" + std::to_string(W), t, B, sp, 100.0 * sp / (double)W);
            if (sp > best_speedup) { best_speedup = sp; best_W = W; best_ms = t.med_ms; best_min = t.min_ms; }
        }
        std::cout << "    (W=1 parallel layer vs independent serial blocks: "
            << std::fixed << std::setprecision(2) << t_blocks.med_ms / base << "x)\n"
            << "    (fastest W = " << best_W << ", " << std::setprecision(2) << best_speedup
            << "x over W=1, best-case " << std::setprecision(3) << throughput(B, best_min)
            << " Mrepl/s on " << std::thread::hardware_concurrency() << " logical cores)\n"
            << std::defaultfloat;
        (void)best_ms;
    }

    // ------------------------------------------------- 3 n / chunk sensitivity
    section("3. n / chunk sensitivity (chunk = clamp(65536/n, 1, 4096))");
    std::vector<std::pair<size_t, std::vector<D>>> n_flat;
    {
        struct rec { size_t n, chunk, nblk; timing t; };
        std::vector<rec> rs;
        for (size_t n : { size_t{ 16 }, size_t{ 32 }, size_t{ 50 }, size_t{ 128 }, size_t{ 256 }, size_t{ 512 } })
        {
            auto Xn = makeX(n); auto yn = makeY(Xn);
            PAR m(4);
            auto t = measure([&] { (void)m.run(Xn, yn, 2000, SEED, W_EMPTY); });
            const size_t ck = ref::chunk_for(n, 2);
            rs.push_back({ n, ck, (2000 + ck - 1) / ck, t });
            n_flat.push_back({ n, std::vector<D>(m.get_all_ref().begin(), m.get_all_ref().end()) });
        }
        const double base = rs[0].t.med_ms;
        table_header("n / chunk / nblk / B=2000, W=4", "ns/repl");
        for (auto& r : rs)
        {
            std::string name = "n=" + std::to_string(r.n) + " / ck=" + std::to_string(r.chunk)
                + " / " + std::to_string(r.nblk) + "blk";
            row(name, r.t, 2000, base / r.t.med_ms, r.t.med_ms * 1e6 / 2000.0);
        }
        std::cout << "    (chunk is NOT a tunable parameter here: chunk_for(n) is fixed by n.\n"
            "     Increasing n changes BOTH the chunk and the per-replicate QR cost;\n"
            "     read ns/repl, not the speedup column.)\n";
    }

    // --------------------------------------------------- 4 algorithm branches
    section("4. algorithm-branch comparison (W = 4)");
    std::vector<std::vector<D>> branch_flat;
    {
        struct rec { std::string name; timing t; std::vector<D> flat; };
        std::vector<rec> rs;
        auto add = [&](const std::string& name, auto&& fn)
            {
                auto t = measure([&] { fn(); });
                rs.push_back({ name, t,{} });
            };
        PAR m(4);
        add("OLS p=2", [&] { (void)m.run(X, y, B, SEED, W_EMPTY); });
        {
            std::vector<D> w(N, 1.0);
            for (size_t i = 0; i < N; ++i) w[i] = (D)(1 + i % 3);
            add("WLS p=2 (weighted)", [&] { (void)m.run(X, y, B, SEED, w); });
        }
        add("Ridge p=2 (augmented)", [&] { (void)m.run(X, y, B, SEED, W_EMPTY, 0.5); });
        {
            auto X3 = makeX(N, 3); auto y3 = makeY(X3);
            add("OLS p=3 (extra column)", [&] { (void)m.run(X3, y3, B, SEED, W_EMPTY); });
        }
        const double base = rs[0].t.med_ms;
        table_header("branch / B=10000, W=4");
        for (auto& r : rs) row(r.name, r.t, B, base / r.t.med_ms);
        std::cout << "    (No lambda=10-style cliff here: every replicate runs the same MGS QR.\n"
            "     Ridge augments A to (n+p) x p; p=3 adds one Gram-Schmidt column;\n"
            "     occasional scheduling spikes show up in max, the median absorbs them.)\n";
        // collect one flat per branch for guards
        branch_flat.push_back(std::vector<D>(m.get_all_ref().begin(), m.get_all_ref().end()));
        (void)branch_flat;
    }

    // ------------------------------------------------------ 5 ownership / copy
    section("5. ownership / return-by-value copy cost");
    std::vector<D> span_out;
    {
        PAR m(4);
        std::vector<D> out(B * 2, -1.0);
        timing t_run = measure([&] { (void)m.run(X, y, B, SEED, W_EMPTY); });
        timing t_span = measure([&] { m.fit_bootstrap(X, y, std::span<D>(out), SEED, W_EMPTY); });
        table_header("ownership / B=10000");
        row("run() returns flat_ by value", t_run, B, 1.00);
        row("fit_bootstrap(span) + copy", t_span, B, t_run.med_ms / t_span.med_ms);
        const double copy_delta = t_span.med_ms - t_run.med_ms;
        std::cout << "    (fit_bootstrap runs once THEN std::copy(flat_) into the borrowed span:\n"
            "     one extra B*p copy on top of run() -- it is NOT a zero-copy path.)\n"
            << "    (info) median delta = " << std::fixed << std::setprecision(3)
            << copy_delta << " ms; the run-to-run spread is "
            << std::setprecision(2) << (t_run.max_ms - t_run.min_ms)
            << " ms, so the copy is below this machine's timing resolution.\n"
            << std::defaultfloat;
        // Measure the copy in isolation so its price tag is resolvable.
        {
            PAR mc(4);
            (void)mc.run(X, y, B, SEED, W_EMPTY);
            const auto src = mc.get_all_ref();
            std::vector<D> dst(src.size());
            constexpr int LOOPS = 200;
            const auto a = std::chrono::steady_clock::now();
            for (int i = 0; i < LOOPS; ++i) std::copy(src.begin(), src.end(), dst.begin());
            const auto b = std::chrono::steady_clock::now();
            const double ns = std::chrono::duration<double, std::nano>(b - a).count() / LOOPS;
            std::cout << "    (info) isolated std::copy(B*p=20000 doubles = 160 KB): "
                << std::fixed << std::setprecision(1) << ns << " ns = "
                << std::setprecision(4) << 100.0 * ns / 1e6 / t_run.med_ms
                << "% of a 1-run median (" << std::setprecision(2) << t_run.med_ms << " ms)\n"
                << std::defaultfloat;
        }
        // Sub-microsecond view accessors: report ns, never the throughput formula.
        auto nanos = [](auto&& fn) {
            double best = 1e18;
            for (int i = 0; i < 5; ++i)
            {
                const auto a = std::chrono::steady_clock::now();
                fn();
                const auto b = std::chrono::steady_clock::now();
                best = std::min(best, std::chrono::duration<double, std::nano>(b - a).count());
            }
            return best;
            };
        std::cout << "    (info) get_all_ref() zero-copy        : "
            << std::fixed << std::setprecision(1) << nanos([&] { (void)m.get_all_ref(); })
            << " ns\n"
            << "    (info) result::replicates(j) column  : "
            << nanos([&] { (void)m.get_result().replicates(0); }) << " ns\n"
            << std::defaultfloat;
        span_out = out;
    }

    // ----------------------------------------------------------- 6 guards
    section("6. machine-independent correctness guards (the only CHECKs)");
    {
        auto baseline = serial::blocks(X, y, B, SEED, W_EMPTY);
        auto arbiter = ref::replay(B, SEED, rX, rY, {});
        CHECK("baseline size == B*p", baseline.size() == B * 2);
        CHECK("baseline matches independent CLOSED-FORM block reference", [&] {
            for (size_t i = 0; i < baseline.size(); ++i)
                if (!near(baseline[i], arbiter[i], 1e-9L)) return false;
            return true;
            }());
        CHECK("W=1 collected flat_ matches baseline", [&] {
            for (auto& [W, f] : w_flat) if (W == 1) return bit_equal(f, baseline);
            return false;
            }());
        CHECK("all W reproduce the same bits after the timing loop", [&] {
            for (auto& [W, f] : w_flat) if (!bit_equal(f, baseline)) return false;
            return true;
            }());
        CHECK("all n/chunk configs match their own block reference", [&] {
            for (auto& [n, f] : n_flat)
            {
                auto Xn = makeX(n); auto yn = makeY(Xn);
                auto b = serial::blocks(Xn, yn, 2000, SEED, W_EMPTY);
                if (!bit_equal(f, b)) return false;
            }
            return true;
            }());
        CHECK("all algorithm branches produce finite valid betas", [&] {
            PAR m(4);
            std::vector<D> w(N, 1.0);
            for (size_t i = 0; i < N; ++i) w[i] = (D)(1 + i % 3);
            for (auto f : { m.run(X, y, 500, SEED, W_EMPTY),
                            m.run(X, y, 500, SEED, w),
                            m.run(X, y, 500, SEED, W_EMPTY, 0.5) })
            {
                if (f.size() != 1000) return false;
                for (D v : f) if (!std::isfinite(v)) return false;
            }
            auto X3 = makeX(N, 3); auto y3 = makeY(X3);
            auto f3 = m.run(X3, y3, 500, SEED, W_EMPTY);
            if (f3.size() != 1500) return false;
            for (D v : f3) if (!std::isfinite(v)) return false;
            return true;
            }());
        CHECK("fit_bootstrap(span) output matches run() result", [&] {
            PAR m(4);
            auto f = m.run(X, y, B, SEED, W_EMPTY);
            return f.size() == span_out.size()
                && std::equal(f.begin(), f.end(), span_out.begin(),
                    [](D a, D b) { return std::bit_cast<uint64_t>(a) == std::bit_cast<uint64_t>(b); });
            }());
        CHECK("index stream == independent mulhi64 replay (no rejection)", [&] {
            lib::gen_xoshiro256pp<uint64_t> a(SEED ^ ref::mix64(1));
            ref::rng b(SEED ^ ref::mix64(1));
            for (size_t i = 0; i < N * 1000; ++i)
                if (a.get_number() != b.get_number()) return false;
            return true;
            }());
        info("DEFAULT w={} binds a temporary; w_ dangles after run(). All runs pass W_EMPTY.");
        info("XOR fingerprints are informational only, never contractual (cross-libm 1-ULP drift).");
    }

    std::cout << "\n\033[1m==========================================================\033[0m\n"
        << "\033[1m Summary: " << g_pass << " / " << g_total << " passed\033[0m";
    if (g_fail) {
        std::cout << "  \033[31m" << g_fail << " FAILED\033[0m\n";
        for (auto& f : g_fails) std::cout << "   - " << f << "\n";
    }
    else std::cout << "  \033[32mALL GREEN\033[0m\n";
    std::cout << "\033[1m==========================================================\033[0m\n"
        << "  Best W = " << best_W << " | " << std::fixed << std::setprecision(2) << best_ms
        << " ms (median) | " << std::setprecision(2) << best_speedup << "x vs W=1 | "
        << std::setprecision(3) << throughput(B, best_min) << " Mrepl/s (best) | "
        << std::thread::hardware_concurrency() << " logical cores\n"
        << "  Timings are informational; only the correctness guards are contractual.\n"
        << std::defaultfloat;
    return g_fail ? 1 : 0;
}
// Test
/*
* --- 0. configuration ---
  hardware_concurrency = 12 | W = 1/2/3/4/8/16 | independent serial reference, no thread pool
  N = 50 rows, p = 2, B = 10000 replicates, repeats = 5, chunk = 1310, nblk = 8, seed = 1234
  estimator: median (speedup/efficiency), min (best-case Mrepl/s)
  NOTE: timings are reported, never asserted.

--- 1. serial baselines (no thread pool, no atomic claiming) ---
  serial / B=10000 replicates
  case                                  min(ms)    med(ms)    max(ms)     Mrepl/s    speedup    eff(%)
  -----------------------------------------------------------------------------------------
  independent blocks                      16.77      16.90      20.32       0.596       1.00         -
  single stream (math layer)              16.61      17.10      17.39       0.602       0.99         -
  index-only (RNG lb)                      3.35       3.36       3.41       2.982       5.03         -
    (fit + matrix-build overhead = 13.54 ms, 80.1% over the index-only lower bound)
    (info) block-seed derivation is not chunked into the measured cost: nblk reseeds only.

--- 2. worker-count scaling (W = 1 / 2 / 3 / 4 / 8 / 16) ---
  W scaling / speedup vs W=1 / eff = speedup/W
  case                                  min(ms)    med(ms)    max(ms)     Mrepl/s    speedup    eff(%)
  -----------------------------------------------------------------------------------------
  W=1                                     14.38      15.32      16.70       0.695       1.00    100.00
  W=2                                      7.89       7.91       8.81       1.268       1.94     96.92
  W=3                                      5.92       6.67       7.91       1.691       2.30     76.55
  W=4                                      4.26       5.11       5.71       2.346       3.00     74.91
  W=8                                      4.18       4.35       4.98       2.391       3.52     43.99
  W=16                                     4.09       4.20       4.65       2.445       3.65     22.83
    (W=1 parallel layer vs independent serial blocks: 1.10x)
    (fastest W = 16, 3.65x over W=1, best-case 2.445 Mrepl/s on 12 logical cores)

--- 3. n / chunk sensitivity (chunk = clamp(65536/n, 1, 4096)) ---
  n / chunk / nblk / B=2000, W=4
  case                                  min(ms)    med(ms)    max(ms)     Mrepl/s    speedup   ns/repl
  -----------------------------------------------------------------------------------------
  n=16 / ck=4096 / 1blk                    1.59       2.02       2.77       1.260       1.00   1008.35
  n=32 / ck=2048 / 1blk                    2.20       2.45       3.31       0.908       0.82   1222.85
  n=50 / ck=1310 / 2blk                    1.91       2.14       2.59       1.046       0.94   1071.85
  n=128 / ck=512 / 4blk                    2.12       2.23       3.68       0.942       0.90   1116.25
  n=256 / ck=256 / 8blk                    3.32       3.78      15.16       0.602       0.53   1890.20
  n=512 / ck=128 / 16blk                   6.32       6.66       9.80       0.317       0.30   3331.45
    (chunk is NOT a tunable parameter here: chunk_for(n) is fixed by n.
     Increasing n changes BOTH the chunk and the per-replicate QR cost;
     read ns/repl, not the speedup column.)

--- 4. algorithm-branch comparison (W = 4) ---
  branch / B=10000, W=4
  case                                  min(ms)    med(ms)    max(ms)     Mrepl/s    speedup    eff(%)
  -----------------------------------------------------------------------------------------
  OLS p=2                                  4.27       4.60       6.37       2.343       1.00         -
  WLS p=2 (weighted)                       4.66       5.06       5.18       2.146       0.91         -
  Ridge p=2 (augmented)                    5.20       5.42       7.24       1.924       0.85         -
  OLS p=3 (extra column)                   6.00       6.40       7.54       1.667       0.72         -
    (No lambda=10-style cliff here: every replicate runs the same MGS QR.
     Ridge augments A to (n+p) x p; p=3 adds one Gram-Schmidt column;
     occasional scheduling spikes show up in max, the median absorbs them.)

--- 5. ownership / return-by-value copy cost ---
  ownership / B=10000
  case                                  min(ms)    med(ms)    max(ms)     Mrepl/s    speedup    eff(%)
  -----------------------------------------------------------------------------------------
  run() returns flat_ by value             4.08       4.46       5.66       2.451       1.00         -
  fit_bootstrap(span) + copy               4.22       4.45       6.13       2.367       1.00         -
    (fit_bootstrap runs once THEN std::copy(flat_) into the borrowed span:
     one extra B*p copy on top of run() -- it is NOT a zero-copy path.)
    (info) median delta = -0.018 ms; the run-to-run spread is 1.58 ms, so the copy is below this machine's timing resolution.
    (info) isolated std::copy(B*p=20000 doubles = 160 KB): 2679.0 ns = 0.0600% of a 1-run median (4.46 ms)
    (info) get_all_ref() zero-copy        : 0.0 ns
    (info) result::replicates(j) column  : 9300.0 ns

--- 6. machine-independent correctness guards (the only CHECKs) ---
  [PASS] baseline size == B*p
  [PASS] baseline matches independent CLOSED-FORM block reference
  [PASS] W=1 collected flat_ matches baseline
  [PASS] all W reproduce the same bits after the timing loop
  [PASS] all n/chunk configs match their own block reference
  [PASS] all algorithm branches produce finite valid betas
  [PASS] fit_bootstrap(span) output matches run() result
  [PASS] index stream == independent mulhi64 replay (no rejection)
    (info) DEFAULT w={} binds a temporary; w_ dangles after run(). All runs pass W_EMPTY.
    (info) XOR fingerprints are informational only, never contractual (cross-libm 1-ULP drift).

==========================================================
 Summary: 8 / 8 passed  ALL GREEN
==========================================================
  Best W = 16 | 4.20 ms (median) | 3.65x vs W=1 | 2.445 Mrepl/s (best) | 12 logical cores
  Timings are informational; only the correctness guards are contractual.

*/
