// per-file test for stat/poisson_model.h
#include "stat/poisson_model.h"
#include "test_util.h"

#include <vector>
int main()
{
    using M = lib::math::poisson_model<double>;
    M m;
    THROWS(m.lambda());
    THROWS(m.distribution());
    THROWS(m.log_likelihood(std::vector<size_t>{1}));
    std::vector<double> x{1,3,2,4,0,2};
    m.fit(x);
    NEAR(m.lambda(), 2.0, 1e-14, "fitted lambda");
    CHECK(m.fitted_n() == 6);
    std::vector<size_t> k{1,3,2,4,0,2};
    NEAR(m.log_likelihood(k), m.distribution().log_likelihood(k), 1e-14, "forwarded ll");
    CHECK(std::isfinite(m.aic(k)) && std::isfinite(m.bic(k)));
    NEAR(m.var_of_lambda(), 2.0 / 6.0, 1e-14, "var_of_lambda");
    NEAR(m.std_error_lambda(), std::sqrt(2.0 / 6.0), 1e-14, "std_error");
    NEAR(m.wald_hi(), 2.0 + 1.96 * m.std_error_lambda(), 1e-14, "wald_hi");
    NEAR(m.wald_lo(), 2.0 - 1.96 * m.std_error_lambda(), 1e-14, "wald_lo");
    lib::math::welford<double> w; w.incoming(x);
    M m2; m2.fit(w);
    NEAR(m2.lambda(), m.lambda(), 1e-14, "fit(welford)");
    M m3; m3.fit(std::vector<double>{0,0,1,0});
    THROWS(m3.wald_lo());   // lower bound <= 0 -> domain_error, not fabricated
    THROWS(m3.fit(std::vector<double>{}));
    return tst::done("poisson_model.h");
}
