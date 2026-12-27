// per-file test for stat/normal.h
#include "stat/normal.h"
#include "test_util.h"

#include <vector>
#include <span>
int main()
{
    using N = lib::math::normal_distribution<double>;
    N d(2.0, 3.0);
    NEAR(d.get_mean(), 2.0, 0, "mean");
    NEAR(d.get_stddev(), 3.0, 0, "stddev");
    for (double x : {-4.0, -1.0, 2.0, 5.0, 11.0}) {
        NEAR(d.log_pdf(x), std::log(d.pdf(x)), 1e-14, "log_pdf = log(pdf)");
        NEAR(d.cdf(x) + d.cdf_complement(x), 1.0, 1e-14, "cdf+sf=1");
        CHECK(d.pdf(x) >= 0 && std::isfinite(d.log_pdf(x)));
    }
    NEAR(d.pdf(2.0), 1.0 / (3.0 * 2.50662827463100050241), 1e-14, "peak pdf");
    CHECK(d.cdf(-30) < 1e-10 && d.cdf_complement(30) < 1e-10);
    // quantile inverse of cdf
    for (double p : {0.01, 0.1, 0.5, 0.9, 0.975}) {
        double q = d.quantile(p);
        NEAR(d.cdf(q), p, 1e-9, "cdf(quantile(p))");
    }
    THROWS(d.quantile(0));
    THROWS(d.quantile(1));
    THROWS(d.quantile(std::numeric_limits<double>::quiet_NaN()));
    std::vector<double> x{0.5, 1.5, 2.0, 2.5, 3.5};
    double ll = 0; for (double v : x) ll += d.log_pdf(v);
    NEAR(d.log_likelihood(x), ll, 1e-14, "log_likelihood = sum log_pdf");
    double dmu, ds; d.score(x, dmu, ds);
    CHECK(std::isfinite(dmu) && std::isfinite(ds));
    // score vs finite difference of log_likelihood
    auto ll_of = [&](double mu, double sd){
        N t(mu, sd); double s = 0; for (double v : x) s += t.log_pdf(v); return s;
    };
    const double h = 1e-5;
    NEAR(dmu, (ll_of(2.0 + h, 3.0) - ll_of(2.0 - h, 3.0)) / (2 * h), 1e-5, "score d_mu");
    NEAR(ds, (ll_of(2.0, 3.0 + h) - ll_of(2.0, 3.0 - h)) / (2 * h), 1e-5, "score d_sigma");
    CHECK(std::isfinite(d.aic(x)) && std::isfinite(d.bic(x)));
    CHECK(std::isinf(d.var_of_mu()));  // ctor (mu,sd) has fitted_n()==0
    CHECK(std::isinf(d.var_of_sigma()));
    return tst::done("normal.h");
}
