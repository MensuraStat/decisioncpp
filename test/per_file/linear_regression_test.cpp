// per-file test for stat/linear_regression.h
#include "stat/linear_regression.h"
#include "test_util.h"

#include <vector>
#include <span>
int main()
{
    using M = lib::math::matrix<double>;
    using R = lib::math::ols_regression<double>;
    const size_t n = 30;
    M X(n, 2); std::vector<double> y(n);
    for (size_t i = 0; i < n; ++i) {
        X(i,0) = 1; X(i,1) = double(i) / 10.0;
        y[i] = 2.0 + 0.75 * X(i,1) + double(i % 3) * 0.02;
    }
    auto p = R::fit(X, y);
    CHECK(p.beta.size() == 2);
    NEAR(p.beta[0], 2.0, 0.05, "intercept");
    NEAR(p.beta[1], 0.75, 0.05, "slope");
    CHECK(p.sigma2 > 0 && p.sw == double(n) && p.has_intercept);
    // qr_ls agrees with fit on the same design
    auto q = R::qr_ls(X, y);
    NEAR(q.beta[1], p.beta[1], 1e-12, "qr_ls == fit");
    CHECK(q.rdiag.size() == 2);
    // predict / fitted state
    R rr(p);
    CHECK(rr.fitted() && rr.fitted_p() == 2 && rr.n_eff() == double(n));
    auto pred = rr.predict(X);
    CHECK(pred.size() == n);
    // concentrated log-likelihood with w: 0.5*sum(log w) Jacobian term
    std::vector<double> w(n, 2.0);
    const double ell1 = rr.log_likelihood(y), ell2 = rr.log_likelihood(y, w);
    // ell = 0.5*sum(log w) - 0.5*sw*(log(2pi)+log(sigma2)+1), sw=sum(w)
    const double expected = 0.5 * double(n) * std::log(2.0)
        - 0.5 * double(n) * (std::log(2 * 3.14159265358979323846) + std::log(p.sigma2) + 1.0);
    NEAR(ell2 - ell1, expected, 1e-12, "w jacobian + sw convention");
    CHECK(std::isfinite(ell1) && std::isfinite(ell2));
    THROWS(rr.log_likelihood(y, std::vector<double>(3, 1.0)));
    // score: each weight applied once; ridge never penalises intercept
    auto g = rr.score(X, y);
    CHECK(g.size() == 2 && std::isfinite(g[0]) && std::isfinite(g[1]));
    auto gr = rr.score(X, y, {}, 0.5);
    CHECK(std::isfinite(gr[1]));
    CHECK(std::isfinite(rr.aic(y)) && std::isfinite(rr.bic(y)));
    THROWS(rr.bic(std::vector<double>{}));
    // fit_inplace + sample
    R inplace;
    inplace.fit_inplace(X, y);
    lib::gen_xoshiro256pp<uint64_t> g1(5), g2(5);
    auto s1 = inplace.sample(X, g1), s2 = inplace.sample(X, g2);
    BIT_SAME(s1, s2, "sample same seed bit-for-bit");
    // WLS + ridge paths
    auto pw = R::fit(X, y, w);
    CHECK(pw.sw == 2.0 * n);
    auto pr = R::fit(X, y, {}, 0.5);
    CHECK(pr.beta.size() == 2 && std::isfinite(pr.beta[1]));
    THROWS(R::fit(X, y, {}, -1.0));
    THROWS(R::fit(X, y, std::vector<double>(3, 1.0)));
    // rank deficiency observable, not faked
    M bad(n, 2);
    for (size_t i = 0; i < n; ++i) { bad(i,0) = 1; bad(i,1) = 2 * X(i,0); }
    THROWS(R::fit(bad, y));
    R unfit;
    THROWS(unfit.predict(X));
    return tst::done("linear_regression.h");
}
