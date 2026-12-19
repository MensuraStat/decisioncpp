#include "stat/poisson_par.h"
#include "stat/poisson.h"
#include "stat/poisson_model.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

using D = double;
using Par = lib::threadpool::poisson_distribution<D>;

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
static bool near_l(long double a, long double b, long double eps = 1e-11L)
{
    return std::fabs(a - b) <= eps * (1 + std::fabs(a) + std::fabs(b));
}

// Poisson samples are exact integers; == is therefore a bit-level comparison.
template <class T>
static bool bit_equal(const std::vector<T>& a, const std::vector<T>& b)
{
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) if (!(a[i] == b[i])) return false;
    return true;
}
// Strictly bit-for-bit for double, via the IEEE-754 bit pattern.
static bool bit_equal_d(const std::vector<D>& a, const std::vector<D>& b)
{
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i)
        if (std::bit_cast<uint64_t>(a[i]) != std::bit_cast<uint64_t>(b[i])) return false;
    return true;
}

// -----------------------------------------------------------------------------
// Independent reference for the PARALLEL ORCHESTRATION ONLY.
// Re-implements the documented block contract as a plain serial loop:
//   nblk = ceil(total / chunk)
//   blk uses rng seeded by derive_seed(base_seed, blk)
//   begin = blk*chunk, cnt = min(chunk, total - begin)
// It deliberately uses the already-verified lower layers (gen_xoshiro256pp,
// serial poisson_distribution, derive_seed) but NOT the atomic block claiming,
// the W workers, or thread_runner. Same (lambda,total,seed,chunk) must agree
// bit-for-bit -- that is the reproducibility contract under test.
// -----------------------------------------------------------------------------
namespace ref
{
    template <class T>
    std::vector<T> generate(T lambda, size_t total_count, uint64_t base_seed, size_t chunk)
    {
        std::vector<T> out(total_count, T{});
        if (total_count == 0) return out;
        const size_t nblk = (total_count + chunk - 1) / chunk;
        lib::math::poisson_distribution<T> pois(lambda);
        for (size_t blk = 0; blk < nblk; ++blk)
        {
            const size_t begin = blk * chunk;
            const size_t cnt = std::min(chunk, total_count - begin);
            auto rng = lib::gen_xoshiro256pp<uint64_t>(
                lib::derive_seed(base_seed, static_cast<uint64_t>(blk)));
            for (size_t k = 0; k < cnt; ++k)
                out[begin + k] = static_cast<T>(pois.sample(rng));
        }
        return out;
    }

    template <class T>
    static long double mean(const std::vector<T>& v)
    {
        long double s = 0;
        for (auto x : v) s += static_cast<long double>(x);
        return s / static_cast<long double>(v.size());
    }
}

static D mean_of(const std::vector<D>& v)
{
    D s = 0; for (D x : v) s += x; return s / D(v.size());
}
static D var_of(const std::vector<D>& v)
{
    D m = mean_of(v), s = 0; for (D x : v) s += (x - m) * (x - m);
    return s / D(v.size() - 1);
}

static const D kLambda = 7.5;
static const uint64_t kSeed = 123456789ULL;
static const size_t kChunk = 4096;

// Helper: build a par object with a given W and generate with fixed arguments.
static std::vector<D> gen_with_W(size_t W, D lambda, size_t total, uint64_t seed, size_t chunk)
{
    Par p(W);
    return p.generate(lambda, total, seed, chunk);
}

// Mirrors the requires-clause on submit(): data() must yield T*, not const T*.
template <class S>
concept SubmitSpan = requires(S s) {
    { s.data() } -> std::convertible_to<D*>;
    { s.size() } -> std::convertible_to<size_t>;
};

static bool throws_invalid(const std::function<void()>& f, const std::string& msg)
{
    try { f(); return false; }
    catch (const std::invalid_argument& e) { return std::string(e.what()).find(msg) != std::string::npos; }
    catch (...) { return false; }
}

// =============================================================================
int main()
{
    section("1. construction / argument validation");
    {
        Par default_par;
        CHECK("default ctor (hardware_concurrency) is usable", default_par.empty() && default_par.size() == 0);
        Par zero_worker(0);
        auto v = zero_worker.generate(kLambda, 100, kSeed, 64);
        CHECK("W = 0 is normalised to 1 worker", v.size() == 100);

        Par p(4);
        CHECK("generate with lambda = 0 throws",
            throws_invalid([&] { (void)p.generate(D(0), 100, kSeed); }, "poisson lambda must be finite and positive"));
        CHECK("generate with lambda < 0 throws",
            throws_invalid([&] { (void)p.generate(D(-1), 100, kSeed); }, "poisson lambda must be finite and positive"));
        CHECK("generate with NaN lambda throws",
            throws_invalid([&] { (void)p.generate(std::numeric_limits<D>::quiet_NaN(), 100, kSeed); }, "poisson lambda must be finite and positive"));
        CHECK("generate with Inf lambda throws",
            throws_invalid([&] { (void)p.generate(std::numeric_limits<D>::infinity(), 100, kSeed); }, "poisson lambda must be finite and positive"));
        CHECK("submit with invalid lambda throws",
            throws_invalid([&] { std::vector<D> o(10); p.submit(D(0), std::span<D>(o), kSeed); }, "poisson lambda must be finite and positive"));
        CHECK("chunk = 0 throws",
            throws_invalid([&] { (void)p.generate(kLambda, 100, kSeed, 0); }, "poisson chunk must be > 0"));
        CHECK("submit with chunk = 0 throws",
            throws_invalid([&] { std::vector<D> o(10); p.submit(kLambda, std::span<D>(o), kSeed, 0); }, "poisson chunk must be > 0"));

        auto z = p.generate(kLambda, 0, kSeed);
        CHECK("generate(total = 0) returns empty", z.empty());
        CHECK("generate(total = 0) clears the cache", p.empty() && p.size() == 0 && p.get_all_ref().empty());

        std::vector<D> o(10, D(-99));
        p.submit(kLambda, std::span<D>(o), kSeed);
        CHECK("submit writes the caller's buffer", o[0] != D(-99));
        std::vector<D> untouched;
        p.submit(D(99), std::span<D>(untouched), kSeed); // no-op zero-size span
        CHECK("submit(total = 0) returns before updating lambda_",
            near(p.get_result().lambda(), kLambda, 1e-14));
        CHECK("Span concept: span<T> / vector<T> accepted, span<const T> rejected",
            SubmitSpan<std::span<D>> && SubmitSpan<std::vector<D>> && !SubmitSpan<std::span<const D>>);

        CHECK("copy construction is deleted", !std::is_copy_constructible_v<Par>);
        CHECK("copy assignment is deleted", !std::is_copy_assignable_v<Par>);
    }

    // ------------------------------------------------------------- 2 independent block reference
    section("2. block orchestration vs independent serial reference (bit-for-bit)");
    {
        Par p(4);
        {
            const size_t total = 10000, chunk = 4096;   // 3 blocks: 4096 + 4096 + 1808
            auto got = p.generate(kLambda, total, kSeed, chunk);
            auto want = ref::generate(kLambda, total, kSeed, chunk);
            CHECK("lambda=7.5 total=10000 chunk=4096 (3 blocks, tail 1808)",
                got.size() == total && bit_equal_d(got, want));
        }
        {
            const size_t total = 10000, chunk = 137;    // 73 blocks, tail 136
            auto got = p.generate(kLambda, total, kSeed, chunk);
            auto want = ref::generate(kLambda, total, kSeed, chunk);
            CHECK("chunk=137 yields 73 blocks with a 136-sample tail",
                got.size() == total && bit_equal_d(got, want));
        }
        {
            const size_t total = 8000, chunk = 1000;    // 8 blocks, AD branch
            auto got = p.generate(D(25), total, kSeed, chunk);
            auto want = ref::generate(D(25), total, kSeed, chunk);
            CHECK("lambda=25 (Ahrens-Dieter branch) 8 blocks",
                got.size() == total && bit_equal_d(got, want));
        }
        {
            const size_t total = 5000, chunk = 4096;    // 2 blocks, tail 904
            auto got = p.generate(kLambda, total, kSeed, chunk);
            auto want = ref::generate(kLambda, total, kSeed, chunk);
            CHECK("non-multiple total: 2 blocks with a 904-sample tail",
                got.size() == total && bit_equal_d(got, want));
        }
        {
            // Single block: chunk >= total => nblk = 1, seed = derive_seed(base, 0).
            const size_t total = 10000, chunk = 10000;
            auto got = p.generate(kLambda, total, kSeed, chunk);
            auto want = ref::generate(kLambda, total, kSeed, chunk);
            CHECK("single block (chunk >= total) matches reference", bit_equal_d(got, want));
            lib::math::poisson_distribution<D> serial(kLambda);
            auto rng = lib::gen_xoshiro256pp<uint64_t>(lib::derive_seed(kSeed, 0));
            std::vector<D> direct(total);
            for (size_t i = 0; i < total; ++i) direct[i] = static_cast<D>(serial.sample(rng));
            CHECK("single block equals serial stream seeded by derive_seed(seed, 0)",
                bit_equal_d(got, direct));
            CHECK("blk 0 seed = seed ^ mix64(1)", lib::derive_seed(kSeed, 0) == (kSeed ^ lib::mix64(1)));
        }
        {
            bool all_ok = true;
            for (uint64_t s : {uint64_t{ 1 }, uint64_t{ 42 }, uint64_t{ 0xfeedfaceULL }, uint64_t{ 0xffffffffffffffffULL }})
            {
                auto got = p.generate(kLambda, 3000, s, 256);
                auto want = ref::generate(kLambda, 3000, s, 256);
                if (!bit_equal_d(got, want)) all_ok = false;
            }
            CHECK("four independent master seeds all match the reference", all_ok);
        }
        auto returned = p.generate(kLambda, 3000, kSeed, 256);
        auto borrowed = std::vector<D>(p.get_all_ref().begin(), p.get_all_ref().end());
        CHECK("generate() returned vector equals get_all_ref() contents",
            bit_equal_d(returned, borrowed));
    }

    // ------------------------------------------------------------- 3 cross-W reproducibility
    section("3. cross-W bit-for-bit reproducibility contract (core)");
    {
        const std::vector<size_t> Ws{ 1, 2, 4, 8, 16 };
        struct Case { D lambda; size_t total; uint64_t seed; size_t chunk; const char* label; };
        const std::vector<Case> cases{
            { kLambda, 10000, kSeed, 4096, "lambda=7.5 / 3 blocks" },
            { kLambda, 10000, kSeed, 137,  "lambda=7.5 / 73 blocks" },
            { D(25),   8000,  kSeed, 1000, "lambda=25 / 8 blocks" },
            { kLambda, 10000, kSeed, 10000,"single block" }
        };
        for (const auto& c : cases)
        {
            const auto base = gen_with_W(1, c.lambda, c.total, c.seed, c.chunk);
            bool ok = true;
            for (size_t W : Ws)
            {
                auto v = gen_with_W(W, c.lambda, c.total, c.seed, c.chunk);
                if (!bit_equal_d(base, v)) { ok = false; std::cout << "    (mismatch at W=" << W << ")\n"; }
            }
            CHECK(std::string("W=1/2/4/8/16 identical: ") + c.label, ok);
        }

        Par p(4);
        auto a = p.generate(kLambda, 6000, kSeed, 512);
        auto b = p.generate(kLambda, 6000, kSeed, 512);
        auto c = p.generate(kLambda, 6000, kSeed, 512);
        CHECK("same object, repeated generate is bit-stable", bit_equal_d(a, b) && bit_equal_d(b, c));

        auto s1 = p.generate(kLambda, 6000, kSeed, 512);
        auto s2 = p.generate(kLambda, 6000, kSeed + 1, 512);
        CHECK("different master seed gives a different sample stream", !bit_equal_d(s1, s2));
        auto k1 = p.generate(kLambda, 6000, kSeed, 512);
        auto k2 = p.generate(kLambda, 6000, kSeed, 1024);
        CHECK("different chunk changes block seeds hence samples", !bit_equal_d(k1, k2));
        CHECK("changing chunk still matches its own independent reference",
            bit_equal_d(k2, ref::generate(kLambda, 6000, kSeed, 1024)));

        // Every seed is still reproducible against the lower-layer anchor.
        CHECK("derive_seed depends only on blk, not on W",
            lib::derive_seed(kSeed, 0) == (kSeed ^ lib::mix64(1)) &&
            lib::derive_seed(kSeed, 72) == (kSeed ^ lib::mix64(73)));
        CHECK("64 consecutive block seeds are collision-free", [&] {
            std::vector<uint64_t> v;
            for (uint64_t k = 0; k < 64; ++k) v.push_back(lib::derive_seed(kSeed, k));
            std::sort(v.begin(), v.end());
            return std::unique(v.begin(), v.end()) == v.end(); }());
    }

    // ------------------------------------------------------------- 4 submit / ownership
    section("4. submit() semantics, ownership and known boundaries");
    {
        Par p(4);
        CHECK("get_result() on a never-used object throws (lambda_ = 0)", [&] {
            Par fresh(1);
            try { (void)fresh.get_result(); return false; }
            catch (const std::invalid_argument& e)
            {
                return std::string(e.what()).find("lambda must be finite and positive") != std::string::npos;
            } }());
            CHECK("size() / empty() on a never-used object", p.empty() && p.size() == 0);

            // Pure submit: flat_ stays empty, get_all_ref() does NOT point to external.
            std::vector<D> ext(3000, D(-1));
            p.submit(kLambda, std::span<D>(ext), kSeed, 256);
            CHECK("pure submit leaves flat_ empty", p.empty() && p.size() == 0);
            CHECK("pure submit writes only external memory", bit_equal_d(ext, ref::generate(kLambda, 3000, kSeed, 256)));
            CHECK("after pure submit, get_result() has empty samples but the new lambda", [&] {
                auto r = p.get_result();
                return r.empty() && r.size() == 0 && near(r.lambda(), kLambda, 1e-14); }());
            CHECK("get_all_ref() after pure submit is still flat_, not external",
                p.get_all_ref().empty() && p.get_all_ref().size() != ext.size());

            // generate() owns flat_; submit() afterwards updates lambda_ but NOT flat_.
            auto owned = p.generate(kLambda, 4000, kSeed, 512);
            CHECK("generate() populates flat_", p.size() == 4000 && !p.empty());
            CHECK("get_all_ref() is a zero-copy view of flat_",
                p.get_all_ref().data() == &p[0] && p.get_all_ref().size() == p.size());
            CHECK("begin()/end()/operator[] agree with flat_",
                p.begin() == &p[0] && p.end() == p.begin() + p.size() && p[0] == owned[0]);

            std::vector<D> ext2(2000, D(-1));
            p.submit(D(25), std::span<D>(ext2), 0xabcdefULL, 128);
            CHECK("submit() writes the second external buffer",
                bit_equal_d(ext2, ref::generate(D(25), 2000, 0xabcdefULL, 128)));
            CHECK("submit() does not modify flat_",
                p.size() == 4000 && bit_equal_d(std::vector<D>(p.get_all_ref().begin(), p.get_all_ref().end()), owned));
            // Documented boundary: get_result() pairs the NEW lambda with the OLD flat_.
            CHECK("submit() updates lambda_ (get_result pairs new lambda with OLD flat_)",
                near(p.get_result().lambda(), D(25), 1e-14));
            CHECK("... while get_result() samples are still the old flat_",
                p.get_result().size() == 4000 && bit_equal_d(
                    std::vector<D>(p.get_result().get_all_ref().begin(), p.get_result().get_all_ref().end()), owned));

            // Span is taken BY VALUE. A plain vector satisfies the concept but is
            // copied, so the caller's buffer is never written. Always pass a
            // borrowed view (std::span<T>) -- pin this ownership trap explicitly.
            std::vector<D> ext3(1000, D(-1));
            p.submit(kLambda, ext3, kSeed, 64);
            CHECK("plain vector satisfies the concept but is copied (caller unchanged)",
                SubmitSpan<std::vector<D>> && ext3[0] == D(-1) && ext3.size() == 1000);
            CHECK("borrowed std::span<T> over the same buffer writes correctly", [&] {
                std::vector<D> ext4(1000, D(-1));
                p.submit(kLambda, std::span<D>(ext4), kSeed, 64);
                return bit_equal_d(ext4, ref::generate(kLambda, 1000, kSeed, 64)); }());

            // Empty submit returns before lambda_ = lambda.
            p.generate(kLambda, 100, kSeed, 64);
            std::vector<D> nothing;
            p.submit(D(99), std::span<D>(nothing), kSeed);
            CHECK("submit(total = 0) returns before updating lambda_",
                near(p.get_result().lambda(), kLambda, 1e-14));
            CHECK("submit(total = 0) leaves flat_ intact", p.size() == 100);

            // generate(total = 0) clears flat_ BEFORE lambda_ = lambda.
            auto before = p.get_result().lambda();
            p.generate(D(99), 0, kSeed);
            CHECK("generate(total = 0) clears flat_ but keeps the old lambda (documented order)",
                p.empty() && near(p.get_result().lambda(), before, 1e-14));
    }

    // ------------------------------------------------------------- 5 result statistics layer
    section("5. result: pdf/cdf/counts/likelihood/model");
    {
        Par p(4);
        auto v = p.generate(kLambda, 5000, kSeed, 256);
        auto r = p.get_result();
        lib::math::poisson_distribution<D> d(kLambda);
        CHECK("result::lambda()", near(r.lambda(), kLambda, 1e-14));
        CHECK("result::size() / empty() / get_all_ref()",
            r.size() == 5000 && !r.empty() && r.get_all_ref().size() == 5000);
        CHECK("result::begin()/end() span the borrowed view",
            r.begin() == r.get_all_ref().data() && r.end() == r.begin() + r.size());
        CHECK("result::pdf(k) = serial pmf(k)", [&] {
            for (size_t k = 0; k <= 20; ++k) if (!near(r.pdf(k), d.pmf(k), 1e-13)) return false;
            return true; }());
        CHECK("result::cdf(k) = serial cdf(k)", [&] {
            for (size_t k = 0; k <= 20; ++k) if (!near(r.cdf(k), d.cdf(k), 1e-11)) return false;
            return true; }());
        CHECK("result::log_pdf(k) = serial log_pdf(k)", [&] {
            for (size_t k = 0; k <= 20; ++k) if (!near(r.log_pdf(k), d.log_pdf(k), 1e-12)) return false;
            return true; }());
        CHECK("result::log_cdf(k) = serial log_cdf(k)", [&] {
            for (size_t k = 0; k <= 20; ++k) if (!near(r.log_cdf(k), d.log_cdf(k), 1e-9)) return false;
            return true; }());
        CHECK("result::log_sf(k) = serial log_sf(k)", [&] {
            for (size_t k = 0; k <= 20; ++k) if (!near(r.log_sf(k), d.log_sf(k), 1e-8)) return false;
            return true; }());

        auto c = r.counts();
        CHECK("result::counts() size equals sample count", c.size() == v.size());
        CHECK("result::counts() is the sample cast to size_t", [&] {
            for (size_t i = 0; i < c.size(); ++i) if (c[i] != static_cast<size_t>(v[i])) return false;
            return true; }());
        CHECK("result::log_likelihood() == serial log_likelihood(counts)",
            near(r.log_likelihood(), d.log_likelihood(c), 1e-12));
        CHECK("result::score() == serial score(counts)", near(r.score(), d.score(c), 1e-12));
        CHECK("result::score_log_lambda() == serial score_log_lambda(counts)",
            near(r.score_log_lambda(), d.score_log_lambda(c), 1e-12));
        CHECK("result::aic() == serial aic(counts, 1)", near(r.aic(), d.aic(c, 1), 1e-12));
        CHECK("result::aic(3) == serial aic(counts, 3)", near(r.aic(3), d.aic(c, 3), 1e-12));
        CHECK("result::bic() == serial bic(counts, size, 1)",
            near(r.bic(), d.bic(c, r.size(), 1), 1e-12));
        CHECK("result::bic(2) == serial bic(counts, size, 2)",
            near(r.bic(2), d.bic(c, r.size(), 2), 1e-12));
        CHECK("result::bic() = ln(n) - 2*log_likelihood",
            near(r.bic(), std::log(D(r.size())) - D(2) * r.log_likelihood(), 1e-12));

        auto m = r.model();
        CHECK("result::model().fitted_n() == sample count", m.fitted_n() == r.size());
        CHECK("result::model().lambda() == independent naive mean",
            near_l(m.lambda(), ref::mean(v), 1e-12L));
        CHECK("result::model().var_of_lambda() = lambda/n",
            near(m.var_of_lambda(), m.lambda() / D(m.fitted_n()), 1e-14));
        CHECK("result::model().distribution() uses the FITTED lambda",
            near(m.distribution().pmf(7), lib::math::poisson_distribution<D>(m.lambda()).pmf(7), 1e-13));
        CHECK("result::pdf() uses the GENERATING lambda, not the fitted one",
            near(r.pdf(7), d.pmf(7), 1e-13) &&
            near(m.distribution().pmf(7), r.pdf(7), 0.01));
        CHECK("model() fits the data, not the generating lambda (statistical gap)",
            std::fabs(m.lambda() - kLambda) < D(0.5) && !near(m.lambda(), kLambda, 1e-6));

        // Empty result (generate(0) after a real fit): model() must reject empty data.
        p.generate(kLambda, 0, kSeed);
        CHECK("empty result: model() throws 'fit needs at least 1 sample'", [&] {
            try { (void)p.get_result().model(); return false; }
            catch (const std::invalid_argument& e)
            {
                return std::string(e.what()).find("fit needs at least 1 sample") != std::string::npos;
            } }());
            CHECK("empty result: counts()/log_likelihood()/aic() are well defined",
                p.get_result().counts().empty() && p.get_result().log_likelihood() == D(0) &&
                near(p.get_result().aic(), D(2), 1e-12));
            CHECK("empty result: bic() throws", [&] {
                try { (void)p.get_result().bic(); return false; }
                catch (const std::invalid_argument&) { return true; } }());
    }

    // ------------------------------------------------------------- 6 statistical correctness
    section("6. sampling correctness on both algorithm branches");
    {
        Par p(4);
        auto small = p.generate(kLambda, 100000, 0x13579bdfULL, 4096);
        std::cout << "    (lambda=7.5 Knuth: mean=" << mean_of(small) << ", var=" << var_of(small) << ")\n";
        CHECK("Knuth branch: size", small.size() == 100000);
        CHECK("Knuth branch: mean approx lambda", std::fabs(mean_of(small) - kLambda) < 0.05);
        CHECK("Knuth branch: variance approx lambda", std::fabs(var_of(small) - kLambda) < 0.15);
        CHECK("Knuth branch: non-negative integer samples", [&] {
            for (D x : small) if (x < 0 || x != std::floor(x)) return false; return true; }());
        CHECK("Knuth branch: empirical pmf(0) approx exp(-lambda)", [&] {
            const double f = std::count_if(small.begin(), small.end(), [](D x) { return x == 0; }) / double(small.size());
            return std::fabs(f - std::exp(-kLambda)) < 0.0003; }());

        auto big = p.generate(D(25), 100000, 0x2468ace0ULL, 4096);
        std::cout << "    (lambda=25 AD: mean=" << mean_of(big) << ", var=" << var_of(big) << ")\n";
        CHECK("AD branch: size", big.size() == 100000);
        CHECK("AD branch: mean approx lambda", std::fabs(mean_of(big) - D(25)) < 0.15);
        CHECK("AD branch: variance approx lambda", std::fabs(var_of(big) - D(25)) < 0.4);
        CHECK("AD branch: non-negative integer samples", [&] {
            for (D x : big) if (x < 0 || x != std::floor(x)) return false; return true; }());
        CHECK("statistical result also equals the independent block reference",
            bit_equal_d(big, ref::generate(D(25), 100000, 0x2468ace0ULL, 4096)));
    }

    // ------------------------------------------------------------- 7 lifecycle / interleaving
    section("7. repeated calls and interleaved generate/submit");
    {
        Par p(8);
        bool ok = true;
        for (int i = 0; i < 12; ++i)
        {
            const D lam = (i % 2) ? D(25) : kLambda;
            const uint64_t s = kSeed + static_cast<uint64_t>(i);
            const size_t total = 1000 + static_cast<size_t>(i) * 37;
            const size_t chunk = 64 + static_cast<size_t>(i) * 11;
            auto g = p.generate(lam, total, s, chunk);
            if (!bit_equal_d(g, ref::generate(lam, total, s, chunk))) ok = false;
            if (p.size() != total || !near(p.get_result().lambda(), lam, 1e-14)) ok = false;
            std::vector<D> ext(total / 2);
            p.submit(lam, std::span<D>(ext), s + 1000, chunk);
            if (!bit_equal_d(ext, ref::generate(lam, total / 2, s + 1000, chunk))) ok = false;
            if (p.size() != total) ok = false;   // submit must not disturb flat_
        }
        CHECK("12 interleaved generate/submit rounds stay consistent", ok);
        CHECK("no exception state leaks from wait_all()", [&] {
            try { auto q = p.generate(kLambda, 100, kSeed, 32); return q.size() == 100; }
            catch (...) { return false; } }());
    }

    // ------------------------------------------------------------- 8 template types
    section("8. template instantiation across floating types");
    {
        lib::threadpool::poisson_distribution<float> f(2);
        lib::threadpool::poisson_distribution<double> d(2);
        lib::threadpool::poisson_distribution<long double> l(2);
        auto fv = f.generate(7.5f, 4000, kSeed, 256);
        auto dv = d.generate(7.5, 4000, kSeed, 256);
        auto lv = l.generate(7.5L, 4000, kSeed, 256);
        CHECK("float: matches independent reference", bit_equal(fv, ref::generate(7.5f, 4000, kSeed, 256)));
        CHECK("double: matches independent reference", bit_equal_d(dv, ref::generate(7.5, 4000, kSeed, 256)));
        CHECK("long double: matches independent reference", bit_equal(lv, ref::generate(7.5L, 4000, kSeed, 256)));
        CHECK("all three report the same size", fv.size() == 4000 && dv.size() == 4000 && lv.size() == 4000);
        CHECK("float result::lambda()", near(static_cast<D>(f.get_result().lambda()), kLambda, 1e-6));
        CHECK("long double result::lambda()", near_l(l.get_result().lambda(), 7.5L, 1e-14L));
        CHECK("concept is_float_point accepts floating types only",
            lib::is_float_point<D> && lib::is_float_point<long double> && !lib::is_float_point<int>);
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
// Test results:
/*

--- 1. construction / argument validation ---
  [PASS] default ctor (hardware_concurrency) is usable
  [PASS] W = 0 is normalised to 1 worker
  [PASS] generate with lambda = 0 throws
  [PASS] generate with lambda < 0 throws
  [PASS] generate with NaN lambda throws
  [PASS] generate with Inf lambda throws
  [PASS] submit with invalid lambda throws
  [PASS] chunk = 0 throws
  [PASS] submit with chunk = 0 throws
  [PASS] generate(total = 0) returns empty
  [PASS] generate(total = 0) clears the cache
  [PASS] submit writes the caller's buffer
  [PASS] submit(total = 0) returns before updating lambda_
  [PASS] Span concept: span<T> / vector<T> accepted, span<const T> rejected
  [PASS] copy construction is deleted
  [PASS] copy assignment is deleted

--- 2. block orchestration vs independent serial reference (bit-for-bit) ---
  [PASS] lambda=7.5 total=10000 chunk=4096 (3 blocks, tail 1808)
  [PASS] chunk=137 yields 73 blocks with a 136-sample tail
  [PASS] lambda=25 (Ahrens-Dieter branch) 8 blocks
  [PASS] non-multiple total: 2 blocks with a 904-sample tail
  [PASS] single block (chunk >= total) matches reference
  [PASS] single block equals serial stream seeded by derive_seed(seed, 0)
  [PASS] blk 0 seed = seed ^ mix64(1)
  [PASS] four independent master seeds all match the reference
  [PASS] generate() returned vector equals get_all_ref() contents

--- 3. cross-W bit-for-bit reproducibility contract (core) ---
  [PASS] W=1/2/4/8/16 identical: lambda=7.5 / 3 blocks
  [PASS] W=1/2/4/8/16 identical: lambda=7.5 / 73 blocks
  [PASS] W=1/2/4/8/16 identical: lambda=25 / 8 blocks
  [PASS] W=1/2/4/8/16 identical: single block
  [PASS] same object, repeated generate is bit-stable
  [PASS] different master seed gives a different sample stream
  [PASS] different chunk changes block seeds hence samples
  [PASS] changing chunk still matches its own independent reference
  [PASS] derive_seed depends only on blk, not on W
  [PASS] 64 consecutive block seeds are collision-free

--- 4. submit() semantics, ownership and known boundaries ---
  [PASS] get_result() on a never-used object throws (lambda_ = 0)
  [PASS] size() / empty() on a never-used object
  [PASS] pure submit leaves flat_ empty
  [PASS] pure submit writes only external memory
  [PASS] after pure submit, get_result() has empty samples but the new lambda
  [PASS] get_all_ref() after pure submit is still flat_, not external
  [PASS] generate() populates flat_
  [PASS] get_all_ref() is a zero-copy view of flat_
  [PASS] begin()/end()/operator[] agree with flat_
  [PASS] submit() writes the second external buffer
  [PASS] submit() does not modify flat_
  [PASS] submit() updates lambda_ (get_result pairs new lambda with OLD flat_)
  [PASS] ... while get_result() samples are still the old flat_
  [PASS] plain vector satisfies the concept but is copied (caller unchanged)
  [PASS] borrowed std::span<T> over the same buffer writes correctly
  [PASS] submit(total = 0) returns before updating lambda_
  [PASS] submit(total = 0) leaves flat_ intact
  [PASS] generate(total = 0) clears flat_ but keeps the old lambda (documented order)

--- 5. result: pdf/cdf/counts/likelihood/model ---
  [PASS] result::lambda()
  [PASS] result::size() / empty() / get_all_ref()
  [PASS] result::begin()/end() span the borrowed view
  [PASS] result::pdf(k) = serial pmf(k)
  [PASS] result::cdf(k) = serial cdf(k)
  [PASS] result::log_pdf(k) = serial log_pdf(k)
  [PASS] result::log_cdf(k) = serial log_cdf(k)
  [PASS] result::log_sf(k) = serial log_sf(k)
  [PASS] result::counts() size equals sample count
  [PASS] result::counts() is the sample cast to size_t
  [PASS] result::log_likelihood() == serial log_likelihood(counts)
  [PASS] result::score() == serial score(counts)
  [PASS] result::score_log_lambda() == serial score_log_lambda(counts)
  [PASS] result::aic() == serial aic(counts, 1)
  [PASS] result::aic(3) == serial aic(counts, 3)
  [PASS] result::bic() == serial bic(counts, size, 1)
  [PASS] result::bic(2) == serial bic(counts, size, 2)
  [PASS] result::bic() = ln(n) - 2*log_likelihood
  [PASS] result::model().fitted_n() == sample count
  [PASS] result::model().lambda() == independent naive mean
  [PASS] result::model().var_of_lambda() = lambda/n
  [PASS] result::model().distribution() uses the FITTED lambda
  [PASS] result::pdf() uses the GENERATING lambda, not the fitted one
  [PASS] model() fits the data, not the generating lambda (statistical gap)
  [PASS] empty result: model() throws 'fit needs at least 1 sample'
  [PASS] empty result: counts()/log_likelihood()/aic() are well defined
  [PASS] empty result: bic() throws

--- 6. sampling correctness on both algorithm branches ---
    (lambda=7.5 Knuth: mean=7.49517, var=7.50507)
  [PASS] Knuth branch: size
  [PASS] Knuth branch: mean approx lambda
  [PASS] Knuth branch: variance approx lambda
  [PASS] Knuth branch: non-negative integer samples
  [PASS] Knuth branch: empirical pmf(0) approx exp(-lambda)
    (lambda=25 AD: mean=24.9912, var=25.1388)
  [PASS] AD branch: size
  [PASS] AD branch: mean approx lambda
  [PASS] AD branch: variance approx lambda
  [PASS] AD branch: non-negative integer samples
  [PASS] statistical result also equals the independent block reference

--- 7. repeated calls and interleaved generate/submit ---
  [PASS] 12 interleaved generate/submit rounds stay consistent
  [PASS] no exception state leaks from wait_all()

--- 8. template instantiation across floating types ---
  [PASS] float: matches independent reference
  [PASS] double: matches independent reference
  [PASS] long double: matches independent reference
  [PASS] all three report the same size
  [PASS] float result::lambda()
  [PASS] long double result::lambda()
  [PASS] concept is_float_point accepts floating types only

==========================================================
 Summary: 99 / 99 passed  ALL GREEN
==========================================================
*/
