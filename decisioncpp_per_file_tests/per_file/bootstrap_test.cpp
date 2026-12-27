// per-file test for stat/bootstrap.h
#include "stat/bootstrap.h"
#include "test_util.h"

#include <vector>
#include <numeric>
#include <span>
int main()
{
    using B = lib::math::bootstrap<double>;
    std::vector<double> x{1,2,3,4,5,6,7,8,9,10};
    auto mean_stat = [](std::span<const double> s){
        double a = 0; for (double v : s) a += v; return a / double(s.size());
    };
    // channel (a): same seed bit-for-bit
    B b1(1024, 123), b2(1024, 123);
    b1.incoming(x, 128, mean_stat);
    b2.incoming(x, 128, mean_stat);
    BIT_SAME(b1.get_all(), b2.get_all(), "channel (a) same seed bit-for-bit");
    CHECK(b1.size() == 128);
    NEAR(b1.average(), 5.5, 0.6, "bootstrap mean near sample mean");
    CHECK(b1.variance() > 0);
    NEAR(b1.sum(), b1.average() * 128, 1e-12, "sum/average identity");
    // R-7 quantile on known sorted data
    std::vector<double> s{1,2,3,4,5};
    NEAR(B::quantile_sorted(s, 0.0), 1.0, 0, "q0");
    NEAR(B::quantile_sorted(s, 0.5), 3.0, 0, "median");
    NEAR(B::quantile_sorted(s, 1.0), 5.0, 0, "q1");
    NEAR(B::quantile_sorted(s, 0.25), 2.0, 0, "R-7 q.25");
    auto ci = b1.confidence_interval(0.05);
    CHECK(ci.first <= ci.second);
    // invoke_stat: three callable shapes
    B b3(1024, 7);
    b3.incoming(x, 8, [](const double* p, size_t){ return p[0]; });
    CHECK(b3.size() == 8);
    B b4(1024, 7);
    b4.incoming(x, 8, [](const std::vector<double>& v){ return v.front(); });
    CHECK(b4.size() == 8);
    // incoming_raw + process() report surface
    B b5(64, 0);
    b5.incoming_raw(std::vector<double>{3,1,4,1,5,9,2,6});
    auto p = b5.process();
    NEAR(p.mean(), 3.875, 1e-14, "process mean");
    NEAR(p.median, 3.5, 1e-14, "process median");
    CHECK(p.stddev() > 0 && p.se() > 0);
    NEAR(p.se(), p.stddev() / std::sqrt(double(p.size())), 1e-14, "se = s/sqrt(B)");
    NEAR(p.iqr, p.percentile(0.75) - p.percentile(0.25), 1e-14, "iqr");
    NEAR(p.bias(3.875), 0.0, 1e-14, "bias");
    CHECK(p.confidence_interval().first <= p.confidence_interval().second);
    CHECK(p.basic_interval(3.875).first <= p.basic_interval(3.875).second);
    CHECK(p.bca_interval(3.875).first <= p.bca_interval(3.875).second);
    p.merge(b5);
    CHECK(p.size() == 16);
    CHECK(p.get_all.empty());           // merge clears get_all, sorted carries forward
    // reuse / capacity / checks
    b1.reset(); CHECK(b1.empty());
    b1.release(); CHECK(b1.empty());
    B cap(4, 1);
    THROWS(cap.incoming(x, 5, mean_stat));
    B nan(64, 1);
    THROWS(nan.incoming(x, 4, [](std::span<const double>){ return std::numeric_limits<double>::quiet_NaN(); }));
    B b6(64, 0);
    b6.incoming_raw({1,2,3});
    auto out = b6.get_all_as<std::vector<float>>();
    CHECK(out.size() == 3);
    return tst::done("bootstrap.h");
}
