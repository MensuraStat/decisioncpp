// per-file test for stat/poisson_par.h
#include "stat/poisson_par.h"
#include "test_util.h"

#include <vector>
#include <span>
int main()
{
    using P = lib::threadpool::poisson_distribution<double>;
    auto run = [](size_t W){
        P p(W);
        return p.generate(7.0, 2048, 12345, 256);
    };
    std::vector<double> base;
    for (size_t W : {1u, 2u, 4u, 8u}) {
        auto v = run(W);
        CHECK(v.size() == 2048);
        if (W == 1) base = v; else BIT_SAME(base, v, "W-independent bit-for-bit");
    }
    for (double v : base) CHECK(std::isfinite(v) && v >= 0);
    P p(4);
    p.generate(7.0, 512, 999, 128);
    CHECK(p.size() == 512 && p.get_all_ref().size() == 512);
    NEAR(p[0], p.get_result().get_all_ref()[0], 0, "operator[]");
    auto r = p.get_result();
    NEAR(r.lambda(), 7.0, 0, "result lambda");
    CHECK(r.size() == 512 && r.counts().size() == 512);
    for (size_t k : {0u, 3u, 7u, 20u}) {
        NEAR(r.pmf(k), std::exp(r.log_pdf(k)), 1e-14, "pmf=exp(log_pdf)");
        NEAR(std::exp(r.log_cdf(k)) + std::exp(r.log_sf(k)), 1.0, 1e-12, "cdf+sf=1");
        CHECK(r.cdf(k) >= 0 && r.cdf(k) <= 1);
    }
    CHECK(std::isfinite(r.log_likelihood()) && std::isfinite(r.score()));
    CHECK(std::isfinite(r.score_log_lambda()) && std::isfinite(r.aic()) && std::isfinite(r.bic()));
    NEAR(r.model().lambda(), 7.0, 2.0, "fitted model lambda");
    // submit(λ, external): writes caller memory, does NOT change flat_
    std::vector<double> ext(256);
    const auto before = p.get_all_ref();
    p.submit(3.0, std::span<double>(ext.data(), ext.size()), 77, 64);
    CHECK(p.get_all_ref().size() == 512);          // flat_ untouched
    CHECK(p.get_result().lambda() == 3.0);         // λ updated (declared mismatch)
    bool all_zero = true; for (double v : ext) if (v != 0.0) all_zero = false;
    CHECK(!all_zero);
    THROWS(p.generate(0.0, 8, 1));
    THROWS(p.generate(7.0, 8, 1, 0));
    THROWS(p.submit(0.0, std::span<double>(ext), 1));
    return tst::done("poisson_par.h");
}
