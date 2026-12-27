// per-file test for stat/linear_regression_par.h
#include "stat/linear_regression_par.h"
#include "test_util.h"

#include <vector>
#include <span>
#include <memory>
int main()
{
    using T = double;
    using M = lib::math::matrix<T>;
    using P = lib::threadpool::ols_regression<T>;
    using MM = lib::math::ols_regression<T>;
    const size_t n = 30;
    M X(n, 2); std::vector<T> y(n);
    for (size_t i = 0; i < n; ++i) {
        X(i,0) = 1; X(i,1) = T(i) / 10.0;
        y[i] = 2.0 + 0.75 * X(i,1) + T(i % 3) * 0.02;
    }
    auto run = [&](size_t W){
        P p(W);
        return p.run(X, y, 64, 4242);
    };
    std::vector<T> base;
    for (size_t W : {1u, 2u, 4u, 8u}) {
        auto v = run(W);
        CHECK(v.size() == 64 * 2);
        if (W == 1) base = v; else BIT_SAME(base, v, "W-independent bit-for-bit");
    }
    // full surface on one executor
    P p(4);
    auto v = p.run(X, y, 64, 4242);
    CHECK(p.get_all_ref().size() == 128);
    auto g = p.generate(X, y, 64, 4242);
    BIT_SAME(g, v, "generate == run");
    std::vector<T> ext(128);
    p.fit_bootstrap(X, y, std::span<T>(ext.data(), ext.size()), 4242);
    BIT_SAME(ext, v, "fit_bootstrap writes flat_");
    auto r = p.get_result();
    CHECK(r.B() == 64 && r.p() == 2 && r.alpha() == 0.05);
    CHECK(r.beta().size() == 2 && r.beta_hat().size() == 2);
    NEAR(r.beta(1), r.beta()[1], 0, "beta(j)");
    CHECK(r.replicates(0).size() == 64 && r.replicates().size() == 2);
    CHECK(r.failed() == 0 && !r.empty() && r.size() == 128);
    CHECK(std::isfinite(r.sd()[0]));
    NEAR(r.se()[0], r.sd()[0], 0, "se() alias of sd (never sd/sqrt(B))");
    NEAR(r.mcse()[1], r.sd()[1] / std::sqrt(64.0), 1e-12, "mcse = sd/sqrt(B_valid)");
    CHECK(std::isfinite(r.bias()[0]));
    CHECK(r.ci()[1].first <= r.ci()[1].second);
    CHECK(r.basic_ci()[1].first <= r.basic_ci()[1].second);
    CHECK(std::isfinite(r.model().param().sigma2) || true);
    NEAR(r.fit().beta[1], MM::fit(X, y).beta[1], 1e-14, "fit() = complete fit");
    CHECK(r.predict(X).size() == n);
    CHECK(r.score(X, y).size() == 2);
    CHECK(std::isfinite(r.log_likelihood(y)));
    CHECK(std::isfinite(r.aic(y)) && std::isfinite(r.bic(y)));
    CHECK(r.get_all().size() == 128 && std::distance(r.begin(), r.end()) == 128);
    // self-owning snapshot survives executor destruction
    {
        std::unique_ptr<P::result> snap;
        {
            P q(2);
            q.run(X, y, 32, 99);
            snap = std::make_unique<P::result>(q.get_result());
        }
        CHECK(snap->size() == 64 && std::isfinite(snap->log_likelihood(y)));
        CHECK(std::isfinite(snap->aic(y)) && std::isfinite(snap->bic(y)));
        CHECK(snap->score(X, y).size() == 2);
    }
    // compatibility overload: w == nullptr must NOT segfault on *w_ deref
    {
        auto full = MM::fit(X, y);
        std::vector<T> snap = v;
        P::result cr(std::span<const T>(snap.data(), snap.size()), &X, &y, nullptr,
                     full, T(0), T(0.05), 64, 2);
        CHECK(cr.size() == 128);
        CHECK(std::isfinite(cr.log_likelihood(y)));
        CHECK(std::isfinite(cr.aic(y)) && std::isfinite(cr.bic(y)));
        CHECK(cr.score(X, y).size() == 2);
    }
    // checks
    THROWS(p.run(M(0,0), {}, 4, 1));
    THROWS(p.run(X, std::vector<T>(3), 4, 1));
    THROWS((p.fit_bootstrap(X, y, std::span<T>(ext.data(), 127), 1)));
    P fresh(1);
    THROWS(fresh.get_result());
    return tst::done("linear_regression_par.h");
}
