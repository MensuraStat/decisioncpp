// per-file test for stat/normal_par.h
#include "stat/normal_par.h"
#include "test_util.h"

#include <vector>
#include <span>
int main()
{
    using P = lib::threadpool::normal_distribution<double>;
    auto run = [](size_t W){
        P p(W);
        return p.generate(1.5, 0.8, 2048, 12345, 256);
    };
    std::vector<double> base;
    for (size_t W : {1u, 2u, 4u, 8u}) {
        auto v = run(W);
        CHECK(v.size() == 2048);
        if (W == 1) base = v; else BIT_SAME(base, v, "W-independent bit-for-bit");
    }
    // all draws finite, mean/std roughly right
    for (double v : base) CHECK(std::isfinite(v));
    P p(4);
    auto r = p.generate(1.5, 0.8, 512, 999, 128);
    CHECK(p.size() == 512 && !p.empty());
    NEAR(p[0], r[0], 0, "operator[]");
    CHECK(p.get_all_ref().size() == 512);
    CHECK(std::distance(p.begin(), p.end()) == 512);
    auto res = p.get_result();
    NEAR(res.get_mean(), 1.5, 0, "result mean");
    NEAR(res.get_stddev(), 0.8, 0, "result stddev");
    CHECK(res.size() == 512 && !res.empty() && res.get_all().size() == 512);
    for (double x : {0.0, 1.5, 3.0}) {
        NEAR(res.log_pdf(x), std::log(res.pdf(x)), 1e-14, "log_pdf=log(pdf)");
        NEAR(res.cdf(x) + res.cdf_complement(x), 1.0, 1e-14, "cdf+sf=1");
        NEAR(res.cdf(res.quantile(0.5)), 0.5, 1e-9, "quantile(.5)");
    }
    CHECK(std::isfinite(res.log_likelihood()) && std::isfinite(res.aic()) && std::isfinite(res.bic()));
    double dmu, ds; res.score(dmu, ds);
    CHECK(std::isfinite(dmu) && std::isfinite(ds));
    CHECK(res.var_of_mu() > 0 && res.std_error_mu() > 0);
    CHECK(res.wald_lo() < res.get_mean() && res.wald_hi() > res.get_mean());
    CHECK(res.rms() > 0);
    NEAR(res.distribution().get_stddev(), 0.8, 0, "distribution()");
    CHECK(std::isfinite(res.fit().get_mean()));
    // generate_into external span (zero-copy into caller memory)
    std::vector<double> ext(256);
    p.generate_into(0.0, 1.0, std::span<double>(ext.data(), ext.size()), 77, 64);
    bool all_zero = true; for (double v : ext) if (v != 0.0) all_zero = false;
    CHECK(!all_zero);
    // generate(welford) path
    lib::math::welford<double> w; w.incoming(std::vector<double>{1,2,3,4,5,6,7,8});
    auto g = p.generate(w, 128, 31, 64);
    CHECK(g.size() == 128);
    // argument checks
    THROWS(p.generate(0, 0.0, 8, 1));
    THROWS(p.generate(0, 1.0, 8, 1, 0));
    THROWS(p.generate_into(0, 1.0, std::span<double>(ext), 1, 0));
    THROWS((p.generate(lib::math::welford<double>{}, 8, 1)));
    return tst::done("normal_par.h");
}
