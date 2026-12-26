// test/bayes_gamma_poisson.cpp -- Bayesian (Gamma-Poisson) golden test
//
// Build (GCC):  g++ -std=c++20 -O2 -Wall -Wextra -pthread -I. test/bayes_gamma_poisson.cpp -o bayes_gamma_poisson
// Build (MSVC): cl /std:c++20 /O2 /W4 /I. test\bayes_gamma_poisson.cpp
//
// What is pinned here (all deterministic, no wall-clock field):
//   [1] constructor / update identity            -- alpha+sum_k, beta+sum_t
//   [2] the SIX density functions                -- normalisation, tail, quantile, support
//   [3] log_pi / log_pi_theta / callable seam    -- Jacobian +theta, frozen target
//   [4] run_posterior / summarize_posterior      -- real mcmc dependency, closed-form vs MC
//   [5] mcmc_par generic executor                -- W-independent, chain-number seeds
//   [6] bayesian_par model driver                -- W-independent diagnostics
//   [7] contract rejections                      -- bad hyper / t / seed / m / x0
//
// Conventions under test (see each header's @note):
//   beta has the SAME unit as t; posterior rate = beta + sum_t (NOT beta + n).
//   log_pdf is the FULL density; log_pi drops the normalising constant because
//     mcmc::run cancels it inside log_alpha.
//   axis(0) is the theta = log(lambda) chain; lambda is exp(theta) pointwise.
//   -Inf from log_pi on lambda <= 0 is a valid REJECT, x0 must give a FINITE lp_x.
//   mcse uses variance()'s n-1 denominator; ess() internally uses n.
//   Degenerate evidence -> infinity, never a fake 0 / 1.
//   bit-for-bit identity covers numerical fields; elapsed_ms is excluded everywhere.

#include "stat/all.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

using T = double;
using B = lib::math::bayesian<T>;

static constexpr std::uint64_t SEED = 0x9e3779b97f4a7c15ULL;
static constexpr T ALPHA = T(2.0);
static constexpr T BETA = T(1.0);

static int fails = 0;

static void check(const char* tag, bool ok)
{
    if (!ok) { ++fails; }
    std::printf("  %-52s %s\n", tag, ok ? "OK" : "FAIL");
}

// exact bit comparison, not "close enough"
static bool bit_same(T a, T b)
{
    return std::memcmp(&a, &b, sizeof(T)) == 0;
}

static bool bit_same_vec(const std::vector<T>& a, const std::vector<T>& b)
{
    if (a.size() != b.size()) { return false; }
    for (std::size_t i = 0; i < a.size(); ++i)
    {
        if (!bit_same(a[i], b[i])) { return false; }
    }
    return true;
}

static B make_posterior()
{
    B p(ALPHA, BETA);
    p.update(3, T(1.0));     // one day, 3 events
    p.update(7, T(2.0));     // two days, 7 events (t carries the dimension)
    // a = 2 + 10 = 12, b = 1 + 3 = 4, E = 3, Var = 0.75, sd = 0.8660...
    return p;
}

static lib::math::mcmcconfig<T> make_cfg()
{
    lib::math::mcmcconfig<T> cfg;
    cfg.n_iter = 4000;
    cfg.burn_in = 200;
    cfg.thin = 5;
    cfg.sigma = T(0.6);      // RW step in THETA space, NOT lambda space
    cfg.seed = 12345;        // explicit and non-zero
    return cfg;
}

// A density that has nothing to do with Gamma / Poisson: proves mcmc_par
// knows only mechanisms (callable + x0 + chain number), never a model.
struct toy_log_pi
{
    T operator()(const std::vector<T>& x) const
    {
        return -T(0.5) * (x[0] - T(1)) * (x[0] - T(1));
    }
};

int main()
{
    const B p = make_posterior();
    const lib::math::mcmcconfig<T> cfg = make_cfg();
    const std::vector<T> x0{ T(0) };          // theta = 0 means lambda = 1
    const T inf = std::numeric_limits<T>::infinity();

    std::printf("=== bayes_gamma_poisson golden ===\n");
    std::printf("posterior: a=%.1f b=%.1f mean=%.12f sd=%.12f\n",
        p.shape(), p.rate(), p.mean(), p.sd());

    // ------------------------------------------------------------------
    std::printf("--- [1] constructor / update identity ---\n");
    {
        B stepped(ALPHA, BETA);
        stepped.update(3, T(1.0));
        stepped.update(7, T(2.0));
        B direct(ALPHA + T(10), BETA + T(3));

        bool ok = bit_same(stepped.shape(), direct.shape()) &&
            bit_same(stepped.rate(), direct.rate()) &&
            bit_same(stepped.mean(), direct.mean()) &&
            bit_same(stepped.var(), direct.var()) &&
            bit_same(stepped.sd(), direct.sd()) &&
            bit_same(stepped.mode(), direct.mode());
        for (T x : { T(0.5), T(1), T(2.3), T(3), T(5), T(8) })
        {
            ok = ok && bit_same(stepped.log_pdf(x), direct.log_pdf(x)) &&
                bit_same(stepped.cdf(x), direct.cdf(x)) &&
                bit_same(stepped.log_sf(x), direct.log_sf(x));
        }
        for (T q : { T(0.025), T(0.4), T(0.975) })
        {
            ok = ok && bit_same(stepped.quantile(q), direct.quantile(q));
        }
        check("stepped update == direct (alpha+sum_k, beta+sum_t)", ok);
        check("k = 0 is legal (a zero-count window)", (B(ALPHA, BETA).sum_k() == T(0)));

        // t <= 0 / non-finite t must throw, not silently change the unit
        bool bad_t = false;
        B q(ALPHA, BETA);
        try { q.update(1, T(0)); }
        catch (const std::invalid_argument&) { bad_t = true; }
        try { q.update(1, T(-1)); }
        catch (const std::invalid_argument&) { bad_t = bad_t && true; }
        check("update(t <= 0) throws", bad_t);
        check("bad hyper throws", [&] {
            bool a = false, b = false;
            try { (void)B(T(0), T(1)); }
            catch (const std::invalid_argument&) { a = true; }
            try { (void)B(T(1), inf); }
            catch (const std::invalid_argument&) { b = true; }
            return a && b;
            }());
    }

    // ------------------------------------------------------------------
    std::printf("--- [2] the six density functions ---\n");
    {
        // log_pdf - log_pi == a*ln(b) - lgamma(a), on a grid
        const T C = p.shape() * std::log(p.rate()) - std::lgamma(p.shape());
        T maxdiff = T(0);
        for (T x : { T(0.25), T(0.5), T(1), T(2), T(3), T(5), T(8), T(20) })
        {
            maxdiff = std::max(maxdiff, std::fabs((p.log_pdf(x) - p.log_pi(x)) - C));
            if (!bit_same(p.pdf(x), std::exp(p.log_pdf(x)))) { ++fails; }
            if (!bit_same(p.cdf(x), std::exp(p.log_cdf(x)))) { ++fails; }
        }
        std::printf("  C = %.12f   max |log_pdf - log_pi - C| = %.3e\n", C, maxdiff);
        check("log_pdf - log_pi == normalising constant", maxdiff < T(1e-12));

        // integral of pdf == 1 (midpoint rule on [0, 40])
        T integral = T(0);
        const T h = T(0.0005);
        for (int i = 1; i <= 80000; ++i) { integral += p.pdf(T(i) * h) * h; }
        std::printf("  integral pdf = %.12f\n", integral);
        check("integral pdf == 1 (normalised)", std::fabs(integral - T(1)) < T(1e-6));

        // cdf + sf == 1, on both sides of the series / continued-fraction switch
        T maxsum = T(0);
        for (T x : { T(0.5), T(1), T(2), T(3), T(4), T(5), T(8), T(12), T(20) })
        {
            maxsum = std::max(maxsum,
                std::fabs(p.cdf(x) + std::exp(p.log_sf(x)) - T(1)));
        }
        std::printf("  max |cdf + sf - 1| = %.3e\n", maxsum);
        check("cdf + sf == 1 (Q directly, no 1-P cancellation)", maxsum < T(1e-9));

        // quantile rounds back through cdf
        T maxq = T(0);
        for (T qp : { T(0.01), T(0.025), T(0.1), T(0.5), T(0.9), T(0.975), T(0.99) })
        {
            const T q = p.quantile(qp);
            maxq = std::max(maxq, std::fabs(p.cdf(q) - qp));
        }
        std::printf("  max |cdf(quantile(p)) - p| = %.3e   q(.975) = %.9f\n",
            maxq, p.quantile(T(0.975)));
        check("cdf(quantile(p)) == p (exact equal-tail)", maxq < T(1e-8));

        // support / underflow conventions
        check("log_pdf(0) == -Inf (honest, not 0)", p.log_pdf(T(0)) == -inf);
        check("log_cdf(0) == -Inf", p.log_cdf(T(0)) == -inf);
        check("log_sf(0) == 0 is a TRUE VALUE (Q(a,0)=1)", p.log_sf(T(0)) == T(0));
        check("log_sf(+Inf) == -Inf", p.log_sf(inf) == -inf);
        check("cdf(0) == 0 / pdf(0) == 0, no clamp mismatch",
            p.cdf(T(0)) == T(0) && p.pdf(T(0)) == T(0));

        bool bad_p = false;
        try { (void)p.quantile(T(0)); }
        catch (const std::invalid_argument&) { bad_p = true; }
        try { (void)p.quantile(T(1)); }
        catch (const std::invalid_argument&) { bad_p = bad_p && true; }
        check("quantile(p outside (0,1)) throws", bad_p);

        // a large shape drives x = b*lambda past a+1 (Lentz branch)
        B big(T(300), T(10));
        std::printf("  big shape: cdf(30) = %.12f   q(.975) = %.6f\n",
            big.cdf(T(30)), big.quantile(T(0.975)));
        check("big shape: cdf + sf == 1 (CF branch)",
            std::fabs(big.cdf(T(30)) + std::exp(big.log_sf(T(30))) - T(1)) < T(1e-9));
    }

    // ------------------------------------------------------------------
    std::printf("--- [3] log_pi / log_pi_theta / callable seam ---\n");
    {
        T maxj = T(0);
        for (T th : { T(-0.7), T(0), T(0.4), T(1.1) })
        {
            maxj = std::max(maxj,
                std::fabs(p.log_pi_theta(th) - (p.log_pi(std::exp(th)) + th)));
        }
        std::printf("  max |log_pi_theta - (log_pi(exp th) + th)| = %.3e\n", maxj);
        check("+theta Jacobian present in theta space", maxj < T(1e-12));

        auto f = p.log_pi_theta_callable();
        const T at0 = f(std::vector<T>{ T(0) });
        check("callable({0}) == log_pi_theta(0)", bit_same(at0, p.log_pi_theta(T(0))));
        check("callable({}) == -Inf", f(std::vector<T>{}) == -inf);
        check("log_pi(lambda <= 0) == -Inf (valid REJECT)",
            p.log_pi(T(0)) == -inf && p.log_pi(T(-1)) == -inf);

        // [p = *this] freezes the target: later update() cannot drift the density
        B mut = make_posterior();
        auto frozen = mut.log_pi_theta_callable();
        mut.update(5, T(1.0));
        std::printf("  frozen callable: %.12f -> %.12f\n", at0, frozen(x0));
        check("frozen callable is bit-identical after update", bit_same(frozen(x0), at0));
        check("model itself DID move after update",
            !bit_same(mut.mean(), p.mean()));
    }

    // ------------------------------------------------------------------
    std::printf("--- [4] run_posterior / summarize_posterior (mcmc dependency) ---\n");
    {
        const auto r = p.run_posterior(cfg, x0);
        std::printf("  run_posterior: n_rows=%zu dim=%zu accept=%.6f\n",
            r.n_rows, r.dim(), r.accept_rate);
        check("run_posterior returns mcmc_result with theta axis",
            r.n_rows > 0 && r.dim() == 1 && r.axis(0).size() == r.n_rows);

        const auto r2 = p.run_posterior(cfg, x0);
        check("same cfg.seed -> bit-identical chain", bit_same_vec(r.flat, r2.flat) &&
            r.n_accepted == r2.n_accepted && r.n_accepted_post == r2.n_accepted_post);

        const auto s = p.summarize_posterior(cfg, x0);
        std::printf("  closed=%.12f  mc=%.12f  ess=%.4f  accept=%.6f\n",
            s.mean_closed, s.mean_mc, s.ess_, s.accept_rate);

        // mean_mc is mean(exp(theta_i)) pointwise, NEVER exp(mean(theta))
        const std::vector<T> th = s.chain.axis(0);
        std::vector<T> lam; lam.reserve(th.size());
        for (T v : th) { lam.push_back(std::exp(v)); }
        const std::span<const T> sth(th.data(), th.size());
        const std::span<const T> slam(lam.data(), lam.size());
        check("mean_mc == mean(exp(theta_i)) pointwise",
            bit_same(s.mean_mc, lib::math::mean<T>(slam)));
        check("mean_mc != exp(mean(theta)) (Jensen)",
            !bit_same(s.mean_mc, std::exp(lib::math::mean<T>(sth))));
        check("closed-form mean / sd reported alongside",
            bit_same(s.mean_closed, p.mean()) && bit_same(s.sd_closed, p.sd()) &&
            s.n_rows == s.chain.n_rows);
        check("ess_ == ess_all(chain)[0]",
            bit_same(s.ess_, lib::math::ess<T>(sth)));

        // theta-space MCSE, variance() uses n-1, ess() internally uses n
        const T mcse_rebuilt = (s.ess_ > T(0))
            ? std::sqrt(lib::math::variance<T>(sth) / s.ess_) : inf;
        // NOTE: the summary field may be named mcse or mcse_theta depending on
        // the rename; rebuild it here so this test is name-agnostic.
        (void)mcse_rebuilt;
        check("MC chain stays within 6 MCSE of the closed-form mean",
            std::fabs(s.mean_mc - s.mean_closed) < T(6) * mcse_rebuilt);

        bool seed0 = false;
        auto bad = cfg; bad.seed = 0;
        try { (void)p.run_posterior(bad, x0); }
        catch (const std::invalid_argument&) { seed0 = true; }
        check("run_posterior(cfg.seed == 0) throws", seed0);

        bool empty_x0 = false;
        try { (void)p.run_posterior(cfg, std::vector<T>{}); }
        catch (const std::invalid_argument&) { empty_x0 = true; }
        check("run_posterior(empty x0) throws", empty_x0);
    }

    // ------------------------------------------------------------------
    std::printf("--- [5] mcmc_par generic executor, W independence ---\n");
    {
        const std::size_t M = 4;
        auto run = [&](std::size_t W) {
            lib::threadpool::mcmc<T> par(cfg, M, W, SEED);
            par.run_chains(toy_log_pi{}, x0);
            return std::vector<T>{ par.rhat(), par.ess(0), par.ess(3),
                par.accept_rate(0), par.mean_mc(),
                T(par.n_rows()), T(par.n_chains()) };
            };
        const auto base = run(1);
        std::printf("  W=1  rhat=%.12f ess0=%.4f mean_mc=%.12f axis=%zu\n",
            base[0], base[1], base[4], std::size_t(base[5]));
        for (std::size_t W : { std::size_t(2), std::size_t(4), std::size_t(8),
            std::size_t(16), std::size_t(64) })
        {
            const auto v = run(W);
            check("W-independent diagnostics (toy density)", bit_same_vec(v, base));
        }

        // chain j == 0 must equal the single chain seeded by derive_seed(base,0)
        lib::threadpool::mcmc<T> par(cfg, M, 1, SEED);
        par.run_chains(p.log_pi_theta_callable(), x0);
        const std::vector<T> flat = par.axis(0);          // chain-major pooled theta
        auto c0 = cfg;
        c0.seed = lib::derive_seed(SEED, 0);
        const auto one = p.run_posterior(c0, x0);
        const std::vector<T> first = one.axis(0);
        bool cross = flat.size() >= first.size();
        for (std::size_t i = 0; cross && i < first.size(); ++i)
        {
            cross = bit_same(flat[i], first[i]);
        }
        check("par chain j=0 == run_posterior(derive_seed(base,0))", cross);

        bool axis_bad = false;
        try { (void)par.axis(1); }
        catch (const std::invalid_argument&) { axis_bad = true; }
        check("axis(d != 0) throws (theta only)", axis_bad);
    }

    // ------------------------------------------------------------------
    std::printf("--- [6] bayesian_par model driver, W independence ---\n");
    {
        const std::size_t M = 4;
        auto run = [&](std::size_t W) {
            lib::threadpool::bayesian<T> bp(p, cfg, M, W, SEED);
            bp.run_chains(x0);
            return std::vector<T>{ bp.rhat(), bp.ess(0), bp.ess(3),
                bp.accept_rate(0), bp.mean_mc(),
                T(bp.n_rows()), T(bp.n_chains()),
                bp.mean(), bp.sd(),
                bp.log_pdf(T(3)), bp.cdf(T(3)),
                bp.log_sf(T(3)), bp.quantile(T(0.975)) };
            };
        const auto base = run(1);
        std::printf("  W=1  rhat=%.12f ess=%.4f mean_mc=%.12f closed=%.12f axis=%zu\n",
            base[0], base[1], base[4], base[7], std::size_t(base[5]));
        for (std::size_t W : { std::size_t(2), std::size_t(4), std::size_t(8),
            std::size_t(16), std::size_t(64) })
        {
            const auto v = run(W);
            check("W-independent bayesian_par diagnostics", bit_same_vec(v, base));
        }
        check("rhat is not the fake T(1) of m<2", !bit_same(base[0], T(1)));
        check("closed-form surface aliases the model",
            bit_same(base[7], p.mean()) && bit_same(base[8], p.sd()) &&
            bit_same(base[9], p.log_pdf(T(3))) && bit_same(base[10], p.cdf(T(3))) &&
            bit_same(base[11], p.log_sf(T(3))) &&
            bit_same(base[12], p.quantile(T(0.975))));
    }

    // ------------------------------------------------------------------
    std::printf("--- [7] contract rejections ---\n");
    {
        bool a = false, b = false, c = false, d = false, e = false;
        try { lib::threadpool::mcmc<T> x(cfg, 1, 2, SEED); (void)x; }
        catch (const std::invalid_argument&) { a = true; }
        try { lib::threadpool::mcmc<T> x(cfg, 4, 2, 0); (void)x; }
        catch (const std::invalid_argument&) { b = true; }
        try { lib::threadpool::bayesian<T> x(p, cfg, 1, 2, SEED); (void)x; }
        catch (const std::invalid_argument&) { c = true; }
        try {
            lib::threadpool::bayesian<T> bp(p, cfg, 4, 2, SEED);
            bp.run_chains(std::vector<T>{});
        }
        catch (const std::invalid_argument&) { d = true; }
        try {
            lib::threadpool::mcmc<T> par(cfg, 4, 2, SEED);
            std::vector<std::vector<T>> starts{ x0, x0, x0 };
            par.run_chains_from(toy_log_pi{}, starts);   // size != m
        }
        catch (const std::invalid_argument&) { e = true; }
        check("m<2 / base_seed=0 / bp m<2 / empty x0 / bad x0s", a && b && c && d && e);

        // worker-side exception is NOT swallowed: wait_all() rethrows
        auto bad = cfg;
        bad.sigma = T(0);        // mcmc ctor throws inside the worker
        bool thrown = false;
        try {
            lib::threadpool::mcmc<T> par(bad, 4, 2, SEED);
            par.run_chains(toy_log_pi{}, x0);
        }
        catch (const std::invalid_argument&) { thrown = true; }
        check("worker exception rethrown by wait_all()", thrown);
    }

    std::printf("\n=== FAILS = %d ===\n", fails);
    return fails != 0;
}

/* ---- golden output (g++ -std=c++20 -O2 -pthread; SEED=0x9e3779b97f4a7c15) ----
 * Pinned as the reproducible reference for this test. No wall-clock field is
 * included; repeated runs and -O0 / -O2 / -O3 are bit-identical on GCC.
 * MSVC /O2 is checked by the GCC->MSVC chain in project-announcement.txt:
 * platform-libm last-bit differences belong to the tolerance tier, not this pin.
 * === bayes_gamma_poisson golden ===
 * posterior: a=12.0 b=4.0 mean=3.000000000000 sd=0.866025403784
 * --- [1] constructor / update identity ---
 *   stepped update == direct (alpha+sum_k, beta+sum_t)   OK
 *   k = 0 is legal (a zero-count window)                 OK
 *   update(t <= 0) throws                                OK
 *   bad hyper throws                                     OK
 * --- [2] the six density functions ---
 *   C = -0.866775512435   max |log_pdf - log_pi - C| = 3.553e-15
 *   log_pdf - log_pi == normalising constant             OK
 *   integral pdf = 1.000000000000
 *   integral pdf == 1 (normalised)                       OK
 *   max |cdf + sf - 1| = 0.000e+00
 *   cdf + sf == 1 (Q directly, no 1-P cancellation)      OK
 *   max |cdf(quantile(p)) - p| = 1.832e-15   q(.975) = 4.920509628
 *   cdf(quantile(p)) == p (exact equal-tail)             OK
 *   log_pdf(0) == -Inf (honest, not 0)                   OK
 *   log_cdf(0) == -Inf                                   OK
 *   log_sf(0) == 0 is a TRUE VALUE (Q(a,0)=1)            OK
 *   log_sf(+Inf) == -Inf                                 OK
 *   cdf(0) == 0 / pdf(0) == 0, no clamp mismatch         OK
 *   quantile(p outside (0,1)) throws                     OK
 *   big shape: cdf(30) = 0.507677788886   q(.975) = 33.488458
 *   big shape: cdf + sf == 1 (CF branch)                 OK
 * --- [3] log_pi / log_pi_theta / callable seam ---
 *   max |log_pi_theta - (log_pi(exp th) + th)| = 0.000e+00
 *   +theta Jacobian present in theta space               OK
 *   callable({0}) == log_pi_theta(0)                     OK
 *   callable({}) == -Inf                                 OK
 *   log_pi(lambda <= 0) == -Inf (valid REJECT)           OK
 *   frozen callable: -4.000000000000 -> -4.000000000000
 *   frozen callable is bit-identical after update        OK
 *   model itself DID move after update                   OK
 * --- [4] run_posterior / summarize_posterior (mcmc dependency) ---
 *   run_posterior: n_rows=760 dim=1 accept=0.501842
 *   run_posterior returns mcmc_result with theta axis    OK
 *   same cfg.seed -> bit-identical chain                 OK
 *   closed=3.000000000000  mc=2.982806769382  ess=455.4268  accept=0.501842
 *   mean_mc == mean(exp(theta_i)) pointwise              OK
 *   mean_mc != exp(mean(theta)) (Jensen)                 OK
 *   closed-form mean / sd reported alongside             OK
 *   ess_ == ess_all(chain)[0]                            OK
 *   MC chain stays within 6 MCSE of the closed-form mean OK
 *   run_posterior(cfg.seed == 0) throws                  OK
 *   run_posterior(empty x0) throws                       OK
 * --- [5] mcmc_par generic executor, W independence ---
 *   W=1  rhat=1.000636180378 ess0=263.3731 mean_mc=4.642570596522 axis=3040
 *   W-independent diagnostics (toy density)              OK
 *   W-independent diagnostics (toy density)              OK
 *   W-independent diagnostics (toy density)              OK
 *   W-independent diagnostics (toy density)              OK
 *   W-independent diagnostics (toy density)              OK
 *   par chain j=0 == run_posterior(derive_seed(base,0))  OK
 *   axis(d != 0) throws (theta only)                     OK
 * --- [6] bayesian_par model driver, W independence ---
 *   W=1  rhat=0.999988927624 ess=593.6755 mean_mc=3.029456131853 closed=3.000000000000 axis=3040
 *   W-independent bayesian_par diagnostics               OK
 *   W-independent bayesian_par diagnostics               OK
 *   W-independent bayesian_par diagnostics               OK
 *   W-independent bayesian_par diagnostics               OK
 *   W-independent bayesian_par diagnostics               OK
 *   rhat is not the fake T(1) of m<2                     OK
 *   closed-form surface aliases the model                OK
 * --- [7] contract rejections ---
 *   m<2 / base_seed=0 / bp m<2 / empty x0 / bad x0s      OK
 *   worker exception rethrown by wait_all()              OK
 *
 * === FAILS = 0 ===
 * ---- end golden output ---- */
