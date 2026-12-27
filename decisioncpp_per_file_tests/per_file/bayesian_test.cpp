// per-file test for stat/bayesian.h
#include "stat/bayesian.h"
#include "test_util.h"

#include <vector>
#include <span>
int main()
{
    using T = double;
    using B = lib::math::bayesian<T>;
    const T inf = std::numeric_limits<T>::infinity();
    B b(2.0, 3.0);
    NEAR(b.alpha(), 2.0, 0, "alpha"); NEAR(b.beta(), 3.0, 0, "beta");
    THROWS((B(0.0, 1.0)));
    THROWS((B(1.0, 0.0)));
    b.update(4, 2.0); b.update(3, 1.5);
    NEAR(b.shape(), 9.0, 0, "alpha + sum_k");
    NEAR(b.rate(), 6.5, 0, "beta + sum_t (NOT beta + n)");
    NEAR(b.sum_k(), 7.0, 0, "sum_k"); NEAR(b.sum_t(), 3.5, 0, "sum_t");
    NEAR(b.mean(), b.shape() / b.rate(), 1e-14, "closed mean");
    NEAR(b.var(), b.shape() / (b.rate() * b.rate()), 1e-14, "closed var");
    NEAR(b.sd(), std::sqrt(b.var()), 1e-14, "closed sd");
    NEAR(b.mode(), (b.shape() - 1) / b.rate(), 1e-14, "mode");
    THROWS(b.update(1, 0));
    THROWS(b.update(1, inf));
    // six-function family + exact identity
    const T a = b.shape(), rr = b.rate();
    const T k = a * std::log(rr) - std::lgamma(a);
    for (T x : {0.05, 0.3, 1.0, 2.0, 5.0}) {
        NEAR(b.log_pdf(x) - b.log_pi(x), k, 1e-12, "log_pdf-log_pi constant");
        NEAR(b.pdf(x), std::exp(b.log_pdf(x)), 1e-14, "pdf=exp(log_pdf)");
        NEAR(std::log(b.cdf(x)), b.log_cdf(x), 1e-14, "cdf=exp(log_cdf)");
        NEAR(b.cdf(x) + std::exp(b.log_sf(x)), 1.0, 1e-12, "cdf+sf=1");
        NEAR(b.log_pi(x) + std::log(x), b.log_pi_theta(std::log(x)), 1e-12, "theta Jacobian");
    }
    NEAR(b.cdf(b.quantile(0.975)), 0.975, 2e-14, "cdf(quantile(.975))");
    THROWS(b.quantile(0)); THROWS(b.quantile(1));
    // boundary / honest values
    CHECK(b.log_pdf(+inf) == -inf);
    CHECK(b.log_cdf(+inf) == 0 && b.cdf(+inf) == 1);
    CHECK(b.log_sf(+inf) == -inf);
    CHECK(b.log_cdf(0) == -inf && b.log_sf(0) == 0);
    CHECK(b.log_cdf(-1) == -inf && b.log_sf(-1) == 0);
    CHECK(b.log_pi(0) == -inf);   // valid REJECT, not an error
    CHECK(b.log_cdf(std::numeric_limits<T>::quiet_NaN()) == -inf);
    CHECK(b.log_sf(std::numeric_limits<T>::quiet_NaN()) == 0);  // declared asymmetry
    // large-shape Temme branch: GL-node-targeted central grid
    {
        B big(1e5, 1.0);
        int bad = 0;
        for (int i = -140; i <= 140; ++i) {
            T x = 1e5 + T(i) * std::sqrt(1e5) / T(10);
            for (T off : {T(0), T(1e-12), T(-1e-12), T(1e-9), T(-1e-9), T(1e-6), T(-1e-6)}) {
                T xx = x + off;
                T c = big.cdf(xx), s = std::exp(big.log_sf(xx));
                if (std::fabs(c + s - T(1)) > 1e-8) ++bad;
                if (!(c >= 0 && c <= 1 + 1e-12)) ++bad;
            }
        }
        CHECK(bad == 0);
    }
    // MCMC participation + posterior_summary
    lib::math::mcmcconfig<T> cfg;
    cfg.n_iter = 4000; cfg.burn_in = 200; cfg.thin = 10; cfg.sigma = 0.6; cfg.seed = 7;
    auto r1 = b.run_posterior(cfg, std::vector<T>{0.0});
    auto r2 = b.run_posterior(cfg, std::vector<T>{0.0});
    BIT_SAME(r1.axis(0), r2.axis(0), "run_posterior same seed bit-for-bit");
    THROWS(b.run_posterior(cfg, std::vector<T>{}));
    auto s = b.summarize_posterior(cfg, std::vector<T>{0.0});
    NEAR(s.mean_closed, b.mean(), 1e-14, "closed mean reported alongside");
    NEAR(s.sd_closed, b.sd(), 1e-14, "closed sd reported alongside");
    CHECK(std::isfinite(s.mean_mc) && s.mean_mc > 0);   // mean(exp theta) pointwise
    CHECK(s.ess_ > 0 && std::isfinite(s.mcse_theta) && std::isfinite(s.mcse_lambda));
    CHECK(s.accept_rate >= 0 && s.accept_rate <= 1 && s.n_rows > 0);
    CHECK(s.chain.size() == r1.n_rows);
    return tst::done("bayesian.h");
}
