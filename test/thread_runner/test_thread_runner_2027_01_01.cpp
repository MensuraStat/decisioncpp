// test_thread_runner.cpp -- Dedicated regression tests for thread_runner.h
//
// Build and run (library is header-only, requires C++20 and -pthread):
//   g++ -std=c++20 -O2 -pthread -I/data/inputs test_thread_runner.cpp -o test_thread_runner && ./test_thread_runner
//
// Coverage:
//   [1] Constructor / start idempotency / pool_size / submit throws when not started / start throws after kill
//   [2] Both submit overloads with stop_token propagation, execution settlement, multiple batches, large batch, empty wait_all
//   [3] wait_all rethrows the first exception in submission order, and a new batch can start after pop-before-rethrow
//   [4] Batch ownership guard: interleaved submit, wait_all across runners, submit across threads, cross-thread wait_all no-op
//   [5] kill idempotency and termination: pool_size drops to zero, submit throws, cannot restart
//   [6] Invariant [1]: kill()/dtor requests stop before join; tasks observing stop_token can exit
//   [7] Invariant [2]: kill on same thread cleans up thread_local residual batch; subsequent runner not poisoned
//   [8] Invariant [4]: cross-thread kill registers batch owner; owner's next enqueue/wait_all cleans up itself
//   [9] Queued tasks abandoned and marked settled: wait_all after kill neither hangs nor rethrows, and tasks indeed not executed
//   [10] Approximate verification of Invariant [3]: queue full throws without committing seq/stack; wait_all and new batch work normally
//   [11] dtor implicitly kills without hanging

#include "stat/thread_runner.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <iostream>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace
{
    int g_checks = 0;
    int g_failed = 0;

    void report(const char* expr, int line, const std::string& extra = {})
    {
        ++g_failed;
        std::cerr << "  [FAIL] line " << line << ": " << expr;
        if (!extra.empty()) { std::cerr << "  (" << extra << ")"; }
        std::cerr << '\n';
    }

#define CHECK(cond) \
    do { ++g_checks; if (!(cond)) { report(#cond, __LINE__); } } while (0)

#define CHECK_THROWS_AS(EX, FN) \
    do { ++g_checks; bool ok_ = false; std::string what_; \
         try { FN(); } \
         catch (const EX& e) { ok_ = true; what_ = e.what(); } \
         catch (const std::exception& e) { what_ = e.what(); } \
         catch (...) { what_ = "non-std exception"; } \
         if (!ok_) { report("throws " #EX " <- " #FN, __LINE__, what_); } \
       } while (0)

    void section(const char* name) { std::cout << "[RUN] " << name << '\n'; }

    void nap() { std::this_thread::sleep_for(std::chrono::milliseconds(1)); }
    template <class Pred>
    void wait_until(Pred p, int limit_ms = 5000)
    {
        for (int i = 0; i < limit_ms && !p(); ++i) { nap(); }
    }

    // ---------------------------------------------------------------- [1]
    void test_ctor_start()
    {
        section("ctor / start idempotent / pool_size / start guards");
        lib::thread_runner r0(0, 0);              // n==0 -> 1, max_==0 -> 1024
        CHECK(r0.pool_size() == 1);
        CHECK_THROWS_AS(std::runtime_error, [&] { r0.submit([] {}); });
        r0.start();
        CHECK(r0.pool_size() == 1);
        r0.start();                               // 幂等
        CHECK(r0.pool_size() == 1);

        lib::thread_runner r4(4);
        CHECK(r4.pool_size() == 4);
        r4.start();
        CHECK(r4.pool_size() == 4);
        r4.kill();
        CHECK(r4.pool_size() == 0);
        CHECK_THROWS_AS(std::logic_error, [&] { r4.start(); });  // kill 后不可重启
        CHECK_THROWS_AS(std::runtime_error, [&] { r4.submit([] {}); });
    }

    // ---------------------------------------------------------------- [2]
    void test_submit_and_wait()
    {
        section("two submit overloads / stop_token / batch execution");
        lib::thread_runner r(3);
        r.start();
        std::atomic<int> a{ 0 }, b{ 0 }, token_ok{ 0 };

        r.submit([&] { ++a; });                    // void()
        r.submit(std::function<void(std::stop_token)>(
            [&](std::stop_token st)
            {
                if (!st.stop_requested()) { ++token_ok; }
                ++b;
            }));                                  // void(stop_token)
        r.wait_all();
        CHECK(a == 1);
        CHECK(b == 1);
        CHECK(token_ok == 1);                     // 正常运行期间未请求 stop

        r.wait_all();                             // 无批次时直接返回
        CHECK(a == 1);

        std::atomic<int> total{ 0 };
        for (int i = 0; i < 200; ++i) { r.submit([&] { ++total; }); }
        r.wait_all();
        CHECK(total == 200);                      // 全部结算后才返回

        for (int i = 0; i < 50; ++i) { r.submit([&] { ++total; }); }
        r.wait_all();
        CHECK(total == 250);                      // 第二批次的 seq 接续
    }

    // ---------------------------------------------------------------- [3]
    void test_exception_propagation()
    {
        section("wait_all rethrows the first error in submission order");
        lib::thread_runner r(2);
        r.start();
        r.submit([] {});
        r.submit([] { throw std::runtime_error("first-boom"); });
        r.submit([] { throw std::logic_error("second-boom"); });

        bool caught = false;
        std::string msg;
        try { r.wait_all(); }
        catch (const std::runtime_error& e) { caught = true; msg = e.what(); }
        catch (...) { msg = "wrong type"; }
        CHECK(caught);
        CHECK(msg == "first-boom");               // pending_errors_.lower_bound(first)

        // pop BEFORE rethrow：异常后 stack 已弹出，新批次正常
        std::atomic<int> n{ 0 };
        r.submit([&] { ++n; });
        r.wait_all();
        CHECK(n == 1);
        r.submit([] { throw std::runtime_error("again"); });
        bool caught2 = false;
        try { r.wait_all(); }
        catch (const std::runtime_error&) { caught2 = true; }
        CHECK(caught2);
    }

    // ---------------------------------------------------------------- [4]
    void test_batch_ownership()
    {
        section("batch ownership guards / cross-thread wait_all no-op");
        lib::thread_runner a(2), b(2);
        a.start(); b.start();
        std::atomic<int> x{ 0 };

        a.submit([&] { ++x; });                   // 开一个属于 a 的批次
        CHECK_THROWS_AS(std::logic_error, [&] { b.submit([&] { ++x; }); });   // 交错 submit
        CHECK_THROWS_AS(std::logic_error, [&] { b.wait_all(); });             // 不匹配最近 submit

        // 另一个线程没有 thread_local 批次栈：wait_all 是 no-op，不抛也不结算
        std::atomic<bool> other_threw{ false };
        std::thread t([&]
            {
                try { b.wait_all(); }
                catch (...) { other_threw = true; }
            });
        t.join();
        CHECK(!other_threw);

        // 另一线程并发 submit 同一 runner -> concurrent batch ownership
        std::atomic<bool> threw{ false };
        std::mutex wm;
        std::string what;
        std::thread t2([&]
            {
                try { a.submit([&] { ++x; }); }
                catch (const std::logic_error& e)
                {
                    threw = true;
                    std::lock_guard<std::mutex> g(wm);
                    what = e.what();
                }
                catch (...) {}
            });
        t2.join();
        CHECK(threw == true);
        CHECK(what.find("concurrent batch ownership") != std::string::npos);

        a.wait_all();                             // 守卫抛出均未 commit，原批次仍可正常结算
        CHECK(x == 1);

        // 一个线程一次一个 runner：顺序使用两个 runner 均正常
        lib::thread_runner c(2);
        c.start();
        std::atomic<int> y{ 0 };
        c.submit([&] { ++y; });
        c.wait_all();
        b.submit([&] { ++y; });
        b.wait_all();
        CHECK(y == 2);
    }

    // ---------------------------------------------------------------- [5]
    void test_kill_basics()
    {
        section("kill: idempotent & terminal");
        lib::thread_runner r(2);
        r.start();
        std::atomic<int> n{ 0 };
        r.submit([&] { ++n; });
        r.wait_all();
        CHECK(n == 1);
        r.kill();
        CHECK(r.pool_size() == 0);
        r.kill();                                 // 幂等
        CHECK(r.pool_size() == 0);
        CHECK_THROWS_AS(std::runtime_error, [&] { r.submit([] {}); });
        CHECK_THROWS_AS(std::logic_error, [&] { r.start(); });
    }

    // ---------------------------------------------------------------- [6]
    void test_stop_token_invariant()
    {
        section("Invariant [1]: request_stop before join, honoring task exits");
        lib::thread_runner r(1);
        r.start();
        std::atomic<bool> entered{ false }, saw_stop{ false }, finished{ false };
        r.submit(std::function<void(std::stop_token)>(
            [&](std::stop_token st)
            {
                entered = true;
                for (int i = 0; i < 5000 && !st.stop_requested(); ++i) { nap(); }
                saw_stop = st.stop_requested();
                finished = true;
            }));
        wait_until([&] { return entered.load(); });
        CHECK(entered == true);

        std::thread killer([&] { r.kill(); });
        killer.join();                            // 若未 request_stop 会挂在这里
        CHECK(saw_stop == true);
        CHECK(finished == true);                  // 已在运行的任务确实跑完
        CHECK(r.pool_size() == 0);

        bool threw = false;
        try { r.wait_all(); }
        catch (...) { threw = true; }
        CHECK(!threw);                            // pending errors 已清空
    }

    // ---------------------------------------------------------------- [7]
    void test_same_thread_kill_cleanup()
    {
        section("Invariant [2]: same-thread kill cleans thread_local batch stack");
        {
            lib::thread_runner dead(2);
            dead.start();
            dead.submit([] {});
            dead.kill();                          // 故意不 wait_all，留下残留 stack
        }                                         // dtor 再 kill（幂等）

        lib::thread_runner fresh(2);
        fresh.start();
        std::atomic<int> n{ 0 };
        fresh.submit([&] { ++n; });
        bool threw = false;
        std::string msg;
        try { fresh.wait_all(); }
        catch (const std::exception& e) { threw = true; msg = e.what(); }
        CHECK(!threw);                            // 不被旧 runner 毒化
        CHECK(n == 1);
    }

    // ---------------------------------------------------------------- [8]
    void test_cross_thread_kill_cleanup()
    {
        section("Invariant [4]: cross-thread kill registers owner for later drain");
        lib::thread_runner dead(2);
        dead.start();
        dead.submit([] {});                       // owner = 当前线程，故意不 wait_all
        std::thread killer([&] { dead.kill(); });
        killer.join();

        bool threw = false;
        try { dead.wait_all(); }                  // drain_pending_cleanup 清掉 stale 条目
        catch (...) { threw = true; }
        CHECK(!threw);

        lib::thread_runner fresh(2);
        fresh.start();
        std::atomic<int> n{ 0 };
        fresh.submit([&] { ++n; });               // enqueue 里的 drain 同样生效
        bool threw2 = false;
        try { fresh.wait_all(); }
        catch (...) { threw2 = true; }
        CHECK(!threw2);
        CHECK(n == 1);
    }

    // ---------------------------------------------------------------- [9]
    void test_abandon_queued()
    {
        section("kill abandons queued tasks & marks them settled");
        lib::thread_runner r(1, 16);
        r.start();
        std::atomic<bool> entered{ false }, finished{ false };
        std::atomic<int> ran{ 0 };
        r.submit(std::function<void(std::stop_token)>(
            [&](std::stop_token st)
            {
                entered = true;
                for (int i = 0; i < 5000 && !st.stop_requested(); ++i) { nap(); }
                ++ran;
                finished = true;
            }));
        wait_until([&] { return entered.load(); });
        CHECK(entered == true);
        for (int i = 0; i < 5; ++i) { r.submit([&] { ++ran; }); }  // 全部排队

        std::thread killer([&] { r.kill(); });
        killer.join();
        CHECK(finished == true);                  // running 任务完成
        CHECK(ran == 1);                          // queued 5 个被 abandon，从未执行

        bool threw = false;
        try { r.wait_all(); }                     // settled 覆盖 + errors 清空 -> 不挂不抛
        catch (...) { threw = true; }
        CHECK(!threw);
        CHECK(r.pool_size() == 0);
    }

    // ---------------------------------------------------------------- [10]
    void test_queue_full()
    {
        section("Invariant [3] approximation: queue-full throw commits nothing");
        lib::thread_runner r(1, 3);               // max_queue_size_ = 3
        r.start();
        std::atomic<bool> entered{ false }, release{ false };
        r.submit(std::function<void(std::stop_token)>(
            [&](std::stop_token st)
            {
                entered = true;
                for (int i = 0; i < 5000 && !st.stop_requested() && !release; ++i) { nap(); }
            }));
        wait_until([&] { return entered.load(); });
        CHECK(entered == true);
        for (int i = 0; i < 3; ++i) { r.submit([] {}); }  // 队列恰好装满
        CHECK_THROWS_AS(std::overflow_error, [&] { r.submit([] {}); });

        release = true;
        r.wait_all();                             // 只等已 commit 的 4 个 seq，不挂
        CHECK(r.pool_size() == 1);

        std::atomic<int> n{ 0 };
        r.submit([&] { ++n; });
        r.wait_all();
        CHECK(n == 1);                            // 溢出后 seq / stack 未被污染
    }

    // ---------------------------------------------------------------- [11]
    void test_dtor_implicit_kill()
    {
        section("dtor implicitly kills without hanging");
        std::atomic<bool> entered{ false }, saw_stop{ false };
        {
            lib::thread_runner r(1);
            r.start();
            r.submit(std::function<void(std::stop_token)>(
                [&](std::stop_token st)
                {
                    entered = true;
                    for (int i = 0; i < 5000 && !st.stop_requested(); ++i) { nap(); }
                    saw_stop = st.stop_requested();
                }));
            wait_until([&] { return entered.load(); });
            CHECK(entered == true);
        }                                         // dtor -> kill() -> request_stop -> join
        CHECK(saw_stop == true);
    }
} // namespace

int main()
{
    test_ctor_start();
    test_submit_and_wait();
    test_exception_propagation();
    test_batch_ownership();
    test_kill_basics();
    test_stop_token_invariant();
    test_same_thread_kill_cleanup();
    test_cross_thread_kill_cleanup();
    test_abandon_queued();
    test_queue_full();
    test_dtor_implicit_kill();

    std::cout << "\n[test_thread_runner] " << (g_checks - g_failed) << " / " << g_checks
        << " checks passed";
    if (g_failed) { std::cout << "  -- " << g_failed << " FAILED"; }
    std::cout << '\n';
    return g_failed ? 1 : 0;
}
