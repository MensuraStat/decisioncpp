// per-file test for stat/thread_runner.h
#include "stat/thread_runner.h"
#include "test_util.h"

#include <thread>
#include <atomic>
#include <chrono>
#include <vector>
int main()
{
    // basic batch: submit N -> wait_all on SAME thread
    {
        lib::thread_runner r(4);
        CHECK(r.pool_size() == 4);   // ctor pre-sets count_thread; kill() drops it to 0
        r.start();
        CHECK(r.pool_size() == 4);
        std::atomic<int> sum{0};
        for (int i = 0; i < 64; ++i) r.submit([&sum]{ sum.fetch_add(1); });
        r.wait_all();
        CHECK(sum.load() == 64);
        r.kill();
        CHECK(r.pool_size() == 0);
        r.kill();                       // idempotent
        THROWS(r.start());              // terminal: cannot restart
    }
    // exception propagation in submission order, then runner stays usable
    {
        lib::thread_runner r(2); r.start();
        r.submit([]{ throw std::runtime_error("boom42"); });
        bool got = false;
        try { r.wait_all(); } catch (const std::runtime_error& e) { got = std::string(e.what()) == "boom42"; }
        CHECK(got);
        r.submit([]{});
        r.wait_all();
        CHECK(true);
        r.kill();
    }
    // contract violations
    {
        lib::thread_runner a(2), b(2); a.start(); b.start();
        a.submit([]{});
        THROWS(b.submit([]{}));         // interleaved submit across runners
        a.wait_all();
        // concurrent batch ownership from another thread
        a.submit([]{});
        std::atomic<bool> threw{false};
        std::thread t([&]{ try { a.submit([]{}); } catch (...) { threw = true; } });
        t.join();
        CHECK(threw.load());
        a.wait_all();
        a.kill(); b.kill();
    }
    // [1] cooperative stop_token before join
    {
        lib::thread_runner r(1); r.start();
        std::atomic<bool> started{false}, stopped{false};
        r.submit([&](std::stop_token st){
            started = true;
            while (!st.stop_requested()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            stopped = true;
        });
        while (!started.load()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        r.kill();
        CHECK(stopped.load());
    }
    // [2]/[4] cross-thread kill must not poison the batch owner's later runners
    {
        lib::thread_runner a(2); a.start();
        std::atomic<bool> submitted{false}, poisoned{false}, kill_done{false};
        std::thread owner([&]{
            a.submit([]{});            // open batch owned by owner thread
            submitted = true;
            while (!kill_done.load()) std::this_thread::yield();
            lib::thread_runner b(2); b.start();
            try { b.submit([]{}); b.wait_all(); }
            catch (...) { poisoned = true; }
            b.kill();
        });
        while (!submitted.load()) std::this_thread::yield();
        a.kill();
        kill_done = true;
        owner.join();
        CHECK(!poisoned.load());
    }
    // submit before start / null-free surface
    {
        lib::thread_runner r(1);
        THROWS(r.submit([]{}));
    }
    return tst::done("thread_runner.h");
}
