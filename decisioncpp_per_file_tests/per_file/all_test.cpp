// per-file test for stat/all.h
#include "stat/all.h"
#include "test_util.h"

#include <vector>
#include <span>
int main()
{
    // umbrella: self-contained, all three namespaces, no reverse include
    CHECK(lib::is_float_point<double>);
    lib::math::welford<double> w; w.incoming(std::vector<double>{1,2,3,4});
    NEAR(w.mean_result(), 2.5, 1e-14, "umbrella welford");
    lib::math::bayesian<double> b(2.0, 3.0); b.update(3, 1.0);
    NEAR(b.rate(), 4.0, 0, "umbrella bayesian rate");
    lib::thread_runner runner(2); runner.start();
    lib::threadpool::bootstrap<double> bs(&runner, 64);
    std::vector<double> x{1,2,3,4,5};
    auto stat = [](std::span<const double> s){ double a = 0; for (double v : s) a += v; return a / double(s.size()); };
    CHECK(bs.fit(x, 32, stat, 55).size() == 32);
    runner.kill();
    lib::threadpool::normal_distribution<double> nd(2);
    auto v = nd.generate(0.0, 1.0, 64, 7, 32);
    CHECK(v.size() == 64);
    lib::math::montecarlofp<double> mc(1);
    auto mr = mc.run(64, [](lib::gen_xoshiro256pp<uint64_t>& r){ return r.uniform01(); });
    CHECK(mr.paths == 64);
    return tst::done("all.h");
}
