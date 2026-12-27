// per-file test for stat/bootstrap_par.h
#include "stat/bootstrap_par.h"
#include "test_util.h"

#include <vector>
#include <span>
#include <functional>
int main()
{
    using T = double;
    using CB = lib::threadpool::stat_callback<T>;
    std::vector<T> x{1,2,3,4,5,6,7,8,9,10};
    auto stat = [](std::span<const T> s){ T a = 0; for (T v : s) a += v; return a / T(s.size()); };
    // stat_callback: three callable shapes (span / (p,n) / vector), deep copy
    {
        CB c1(stat);
        CB c1copy(c1);
        NEAR(c1(x.data(), x.size()), c1copy(x.data(), x.size()), 0, "callback copy");
        CB c2([](const T* p, size_t n){ return p[0] + T(n); });
        NEAR(c2(x.data(), x.size()), 11.0, 0, "(p,n) shape");
        CB c3([](const std::vector<T>& v){ return v.front(); });
        NEAR(c3(x.data(), x.size()), 1.0, 0, "vector shape");
        CHECK(static_cast<bool>(c1) && !static_cast<bool>(CB{}));
    }
    auto fit = [&](size_t W){
        lib::thread_runner runner(W, 1024); runner.start();
        lib::threadpool::bootstrap<T> bs(&runner, 64);
        auto out = bs.fit(x, 128, stat, 777);
        CHECK(tst::bitsame(out.get_all(), bs.get_all()));   // fit consumes ITS OWN batch
        runner.kill();
        return out.get_all();
    };
    std::vector<T> base;
    for (size_t W : {1u, 2u, 4u, 8u}) {
        auto v = fit(W);
        CHECK(v.size() == 128);
        if (W == 1) base = v; else BIT_SAME(base, v, "W-independent bit-for-bit");
    }
    // full surface on one runner
    lib::thread_runner runner(4, 1024); runner.start();
    lib::threadpool::bootstrap<T> bs(&runner, 64);
    bs.incoming(x, 64, stat, 777);
    CHECK(bs.get_all().size() == 64 && bs.get_all_ref().size() == 64);
    auto as = bs.get_all_as<std::vector<float>>();
    CHECK(as.size() == 64);
    auto proc = bs.get_all_process();
    CHECK(proc.size() == 64 && std::isfinite(proc.mean()));
    auto fp = bs.fit_process(x, 64, stat, 777);
    CHECK(fp.size() == 64);
    NEAR(bs.fit_mean(x, 64, 777), bs.fit(x, 64, stat, 777).average(), 1e-14, "fit_mean");
    CHECK(std::isfinite(bs.fit_variance(x, 64, 777)));
    // fit_with / fit_with_process (channel b via empirical<T>)
    lib::math::empirical<T> e(std::span<const T>(x.data(), x.size()));
    auto fw = bs.fit_with(e, 4, 32, stat, 31);
    CHECK(fw.size() == 32);
    auto fwp = bs.fit_with_process(e, 4, 32, stat, 31);
    CHECK(fwp.size() == 32);
    THROWS((bs.fit_with(e, 0, 4, stat, 1)));
    THROWS((bs.fit_with(e, 4, 0, stat, 1)));
    // exception propagation: stat throws, wait_all rethrows the real exception
    bool got = false;
    try {
        bs.fit(x, 8, [](std::span<const T>) -> T { throw std::runtime_error("cb_boom"); }, 1);
    } catch (const std::runtime_error& ex) { got = std::string(ex.what()) == "cb_boom"; }
    CHECK(got);
    bs.release();
    CHECK(bs.get_all().empty());
    THROWS(bs.get_all_process());
    runner.kill();
    // null runner / empty data / zero range
    THROWS((lib::threadpool::bootstrap<T>(nullptr)));
    lib::thread_runner r2(2); r2.start();
    lib::threadpool::bootstrap<T> bs2(&r2, 8);
    THROWS(bs2.fit(std::vector<T>{}, 4, stat, 1));
    r2.kill();
    return tst::done("bootstrap_par.h");
}
