// per-file test for stat/mcmc.h
#include "stat/mcmc.h"
#include "test_util.h"

#include <vector>
#include <span>
int main()
{
    using T = double;
    using C = lib::math::mcmcconfig<T>;
    C cfg; CHECK(cfg.n_iter == 20000 && cfg.burn_in == 200 && cfg.thin == 20);
    // ctor checks
    THROWS((lib::math::mcmc<T>(C{100, 10, 1, 0.0, 1})));
    THROWS((lib::math::mcmc<T>(C{100, 10, 0, 1.0, 1})));
    THROWS((lib::math::mcmc<T>(C{100, 100, 1, 1.0, 1})));
    // run: same explicit seed -> bit-for-bit; accept_rate in [0,1]; result surface
    C c; c.n_iter = 3000; c.burn_in = 200; c.thin = 10; c.sigma = 0.7; c.seed = 123;
    auto log_pi = [](const std::vector<T>& x){ return -0.5 * x[0] * x[0]; };
    lib::math::mcmc<T> m1(c), m2(c);
    CHECK(m1.seed_observe() == 123);
    auto r1 = m1.run(log_pi, std::vector<T>{0.0}), r2 = m2.run(log_pi, std::vector<T>{0.0});
    BIT_SAME(r1.axis(0), r2.axis(0), "mcmc run same seed bit-for-bit");
    CHECK(r1.n_rows > 0 && r1.dim() == 1 && r1.flat.size() == r1.n_rows * r1.dim());
    CHECK(r1.accept_rate >= 0 && r1.accept_rate <= 1);
    NEAR(r1.at(0, 0), r1.axis(0)[0], 0, "at()");
    CHECK(r1.get_all_ref().size() == r1.flat.size());
    THROWS(r1.at(r1.n_rows, 0));
    THROWS(m1.run(log_pi, std::vector<T>{}));
    // default_random_walk / symmetric_logq are usable with the explicit run()
    auto prop = lib::math::mcmc<T>::default_random_walk(T(0.5));
    auto lq = lib::math::mcmc<T>::symmetric_logq();
    auto r3 = m1.run(log_pi, std::vector<T>{0.0}, prop, lq);
    CHECK(r3.n_rows > 0);
    // free statistics functions
    std::vector<T> v{1,2,3,4,5};
    auto s = std::span<const T>(v.data(), v.size());
    NEAR(lib::math::mean<T>(s), 3.0, 1e-14, "mean");
    NEAR(lib::math::variance<T>(s), 2.5, 1e-14, "variance (n-1)");
    NEAR(lib::math::autocov(s, 0), 2.0, 1e-14, "autocov lag0 = population var");
    CHECK(std::isfinite(lib::math::lag1_autocorr(s)));
    // alternating chain: rho_odd<0 -> rho_sum=1 -> ess = n
    std::vector<T> alt(200);
    for (size_t i = 0; i < alt.size(); ++i) alt[i] = (i % 2) ? T(1) : T(-1);
    auto sa = std::span<const T>(alt.data(), alt.size());
    NEAR(lib::math::ess<T>(sa), T(alt.size()), 1e-12, "ess on anti-correlated chain");
    CHECK(lib::math::ess<T>(std::span<const T>(v.data(), 1)) == 0);
    // rhat: m<2 fake 1, >=2 real, degenerate W=0 throws
    std::vector<std::vector<T>> one{v};
    NEAR(lib::math::rhat<T>(std::span<const std::vector<T>>(one.data(), 1)), T(1), 0, "rhat m<2");
    std::vector<std::vector<T>> two{alt, std::vector<T>(alt.rbegin(), alt.rend())};
    const T rh = lib::math::rhat<T>(std::span<const std::vector<T>>(two.data(), 2));
    CHECK(std::isfinite(rh) && rh != T(1) && rh > T(0.9));  // var_hat=(1-1/n)W+B/n
    std::vector<std::vector<T>> flat{std::vector<T>(100, 1.0), std::vector<T>(100, 1.0)};
    THROWS(lib::math::rhat<T>(std::span<const std::vector<T>>(flat.data(), 2)));
    // ess_all over result dims
    auto ea = lib::math::ess_all<T>(r1);
    CHECK(ea.size() == 1 && ea[0] > 0);
    return tst::done("mcmc.h");
}
