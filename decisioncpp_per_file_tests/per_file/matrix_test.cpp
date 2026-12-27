// per-file test for stat/matrix.h
#include "stat/matrix.h"
#include "test_util.h"

#include <vector>
int main()
{
    using M = lib::math::matrix<double>;
    M a(2, 3);
    CHECK(a.rows() == 2 && a.cols() == 3 && a.size() == 6);
    a(0,0) = 1; a(0,1) = 2; a(0,2) = 3;
    a(1,0) = 4; a(1,1) = 5; a(1,2) = 6;
    THROWS(a(2, 0));
    THROWS(a(0, 3));
    THROWS(M(2, 3, std::vector<double>{1,2}));
    CHECK(a.matrix_data().size() == 6);
    CHECK(std::distance(a.begin(), a.end()) == 6);

    M at = a.transpose();
    CHECK(at.rows() == 3 && at.cols() == 2);
    NEAR(at(2, 1), a(1, 2), 0, "transpose");
    M id(2, 2); id(0,0) = 1; id(1,1) = 1;
    M p = id * a;
    CHECK(p == a);
    CHECK(!(p != a));
    THROWS(a * a);
    M s = a + a, d = a - a;
    NEAR(s(1,1), 10, 0, "add");
    NEAR(d(1,1), 0, 0, "sub");
    s += M(2,3);
    CHECK(s == a + a);
    d -= M(2,3);
    NEAR(d(1,1), 0, 0, "compound sub");
    M em = a.elementwise_min(s);
    CHECK(em == a);
    M neg = -a;
    NEAR(neg(0,0), -1, 0, "unary minus");

    M b(1, 2); b(0,0) = 9; b(0,1) = 8;
    M ds = a.direct_sum(b);
    CHECK(ds.rows() == 3 && ds.cols() == 5);
    NEAR(ds(2, 3), 9, 0, "direct_sum B");
    M ur = a.union_rows(M(1, 3));
    CHECK(ur.rows() == 3 && ur.cols() == 3);
    M uc = a.union_cols(M(2, 1));
    CHECK(uc.rows() == 2 && uc.cols() == 4);
    THROWS(a.union_rows(b));
    THROWS(a.union_cols(b));

    // matrix<bool>: std::vector<bool> proxy -- exercise the data[] paths, not operator()
    std::vector<bool> raw{true, false, true, true}, raw2{true, true, false, true};
    lib::math::matrix<bool> bm(2, 2, raw), bm2(2, 2, raw2);
    auto bmin = bm.elementwise_min(bm2);
    const auto& vmin = bmin.matrix_data();
    CHECK(vmin[0] && !vmin[1] && !vmin[2] && vmin[3]);
    auto bneg = -bm;
    CHECK(bneg.matrix_data()[0]);
    return tst::done("matrix.h");
}
