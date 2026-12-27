// per-file test for stat/poisson.h
#include "stat/poisson.h"
#include "test_util.h"

#include <vector>
int main()
{
    using P = lib::math::poisson_distribution<double>;
    for (double lam : {0.5, 7.0, 20.0}) {   // Knuth (<10) and Ahrens-Dieter (>=10)
        P p(lam);
        for (size_t k = 0; k <= 40; ++k) {
            NEAR(p.pmf(k), std::exp(p.log_pdf(k)), 1e-14, "pmf=exp(log_pdf)");
            NEAR(p.cdf(k) + std::exp(p.log_sf(k)), 1.0, 1e-12, "cdf+sf=1");
            NEAR(p.cdf(k), -std::expm1(p.log_sf(k)), 1e-14, "cdf=-expm1(log_sf)");
            CHECK(p.cdf(k) >= 0 && p.cdf(k) <= 1);
        }
        NEAR(p.log_pdf(0), -lam, 1e-14, "log_pdf(0)=-lambda");
        // log_cdf/log_sf complement identity
        for (size_t k : {0u, 5u, 12u, 30u}) {
            NEAR(std::exp(p.log_cdf(k)) + std::exp(p.log_sf(k)), 1.0, 1e-12, "exp(logcdf)+exp(logsf)");
        }
        // E=Var=lambda via sample moments on a fixed stream
        lib::gen_xoshiro256pp<uint64_t> g1(42), g2(42);
        std::vector<double> a, b;
        for (int i = 0; i < 2000; ++i) { a.push_back(double(p.sample(g1))); b.push_back(double(p.sample(g2))); }
        BIT_SAME(a, b, "sample same seed bit-for-bit");
        double m = 0; for (double v : a) m += v; m /= a.size();
        double v2 = 0; for (double v : a) v2 += (v - m) * (v - m); v2 /= a.size();
        NEAR(m, lam, 0.3, "sample mean ~ lambda");
        NEAR(v2, lam, 0.8, "sample var ~ lambda");
        // statistics layer
        std::vector<size_t> k{0, 1, 2, 3, 4};
        double ll = 0; for (size_t q : k) ll += p.log_pdf(q);
        NEAR(p.log_likelihood(k), ll, 1e-14, "log_likelihood");
        CHECK(std::isfinite(p.score(k)) && std::isfinite(p.score_log_lambda(k)));
        CHECK(std::isfinite(p.aic(k)) && std::isfinite(p.bic(k, k.size())));
        THROWS(p.bic(k, 0));
    }
    // factories and checks
    auto pr = P::from_rate(2.0, 3.5);
    NEAR(pr.log_pdf(0), -7.0, 1e-14, "from_rate");
    lib::math::welford<double> w; w.incoming(std::vector<double>{1,2,3,4});
    NEAR(P::from_welford(w).log_pdf(0), -2.5, 1e-14, "from_welford");
    THROWS((P(-1)));
    THROWS(P::from_rate(0, 1));
    THROWS(P::from_rate(1, 0));
    return tst::done("poisson.h");
}
