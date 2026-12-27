// per-file test for stat/welford.h
#include "stat/welford.h"
#include "test_util.h"

#include <vector>
int main()
{
    using W = lib::math::welford<double>;
    std::vector<double> x{2, 4, 4, 4, 5, 5, 7, 9};
    W w; w.incoming(x);
    CHECK(w.count_result() == x.size());
    NEAR(w.mean_result(), 5.0, 1e-14, "mean");
    // unbiased sample variance with n-1
    NEAR(w.variance_result(), 32.0 / 7.0, 1e-14, "variance (n-1)");
    W empty;
    NEAR(empty.variance_result(), 0.0, 0, "empty variance");
    NEAR(empty.mean_result(), 0.0, 0, "empty mean");
    // set_diff / Chan merging == one-pass Welford on concatenated data
    W a, b, whole;
    std::vector<double> left{1, 2, 3, 4}, right{10, 12, 14};
    a.incoming(left); b.incoming(right);
    whole.incoming(left); whole.incoming(right);
    a.set_diff(b);
    NEAR(a.mean_result(), whole.mean_result(), 1e-14, "merge mean");
    NEAR(a.variance_result(), whole.variance_result(), 1e-14, "merge variance");
    CHECK(a.count_result() == whole.count_result());
    return tst::done("welford.h");
}
