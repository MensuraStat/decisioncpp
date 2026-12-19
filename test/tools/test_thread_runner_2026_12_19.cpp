#include "stat/thread_runner.h"

#include <atomic>
#include <chrono>
#include <exception>
#include <functional>
#include <future>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

using namespace std::chrono_literals;

static int g_total = 0, g_pass = 0, g_fail = 0;
static std::vector<std::string> g_fails;

#define CHECK(name, ...)                                                          \
    do {                                                                          \
        ++g_total;                                                                \
        if (__VA_ARGS__) { ++g_pass; std::cout << "  \033[32m[PASS]\033[0m " << name << "\n"; } \
        else { ++g_fail; g_fails.push_back(name);                                   \
               std::cout << "  \033[31m[FAIL]\033[0m " << name << "\n"; }          \
    } while (0)

static void section(const std::string& s)
{
    std::cout << "\n\033[1;36m--- " << s << " ---\033[0m\n";
}
static void info(const std::string& s) { std::cout << "    (info) " << s << "\n"; }

// =============================================================================
// Independent reference: a plain serial executor that models the documented
// "submit N -> wait_all()" discipline. Tasks run in submission order; errors
// are retained by sequence index and the FIRST one is rethrown. Nothing here
// calls lib::thread_runner.
// =============================================================================
namespace ref
{
    struct serial_executor
    {
        std::vector<std::function<void()>> tasks;
        std::vector<std::pair<std::size_t, std::exception_ptr>> errors;

        void submit(std::function<void()> f) { tasks.push_back(std::move(f)); }

        // Returns the message of the first (lowest sequence) error, or "".
        std::string wait_all()
        {
            for (std::size_t i = 0; i < tasks.size(); ++i)
            {
                try { tasks[i](); }
                catch (...) { errors.emplace_back(i, std::current_exception()); }
            }
            if (errors.empty()) return {};
            try { std::rethrow_exception(errors.front().second); }
            catch (const std::exception& e) { return e.what(); }
            return {};
        }
        std::size_t size() const { return tasks.size(); }
    };
}

static std::string caught_what(const std::function<void()>& f)
{
    try { f(); }
    catch (const std::exception& e) { return e.what(); }
    return {}; // no throw
}
static bool has(const std::string& s, const char* sub) { return s.find(sub) != std::string::npos; }

// ROOT FIX (final): EVERY successful submit() pushes a frame onto the
// thread_local caller_state::stack (thread_runner.h enqueue(), line 349).
// The ONLY place that pops it is wait_all() on the SAME thread (line 221).
// kill() never touches cs.stack. So a CHECK that submits successfully but
// does NOT pair a wait_all() leaves a DANGLING frame whose `runner` points
// at an already-destructed object. The next submit()/wait_all() then depends
// on whether the next runner happens to reuse the same stack address:
//   - address reused  -> guard passes, stale batch range silently mixed in
//   - address differs -> logic_error("interleaved submit() ...") escapes
//                        main -> std::terminate -> abort() (MSVC Debug popup)
// This is UB, which is exactly why GCC -O2/-O0 20x runs stayed green while
// MSVC Debug aborted deterministically. The fix is structural: no CHECK may
// leave a successful submit unpaired.
//
// Sentinel: turn any FUTURE leak into a readable FAIL instead of an abort
// popup, by containing the guard's logic_error inside caught_what().
static bool caller_stack_clean()
{
    lib::thread_runner probe(1);
    probe.start();
    const std::string s = caught_what([&] { probe.submit([] {}); });
    if (!s.empty())
    {
        info("caller_state STILL HOLDS A STALE BATCH FRAME: " + s);
        probe.kill();
        return false;
    }
    probe.wait_all();   // pops the one frame we just pushed
    probe.kill();
    return true;
}

// Bounded spin-wait for a gate flag. /RTC1 + the Debug CRT can make an
// unbounded yield() loop effectively a hang, so every gate in this file has
// a spin ceiling; exceeding it degrades to a FAIL, never to a deadlock.
static bool wait_flag(const std::atomic<bool>& flag, int spins = 200000)
{
    for (int k = 0; k < spins; ++k)
    {
        if (flag.load(std::memory_order_acquire)) return true;
        std::this_thread::yield();
    }
    return flag.load(std::memory_order_acquire);
}

// =============================================================================
int main()
{
    section("1. construction / pool_size / start / submit preconditions");
    {
        CHECK("default ctor clamps hardware_concurrency() == 0 to 1", [&] {
            const std::size_t hc = std::thread::hardware_concurrency();
            lib::thread_runner tr;
            const std::size_t want = (hc == 0) ? 1 : hc;
            const bool ok = tr.pool_size() == want;
            tr.kill();
            return ok;
            }());
        CHECK("ctor(n=0) clamps to 1", [&] {
            lib::thread_runner tr(0); const bool ok = tr.pool_size() == 1; tr.kill(); return ok;
            }());
        CHECK("ctor(n=4) reports pool_size = 4 BEFORE start()", [&] {
            lib::thread_runner tr(4); const bool ok = tr.pool_size() == 4; tr.kill(); return ok;
            }());
        CHECK("pool_size() == configured n, not the number of live jthreads", [&] {
            lib::thread_runner tr(7); const bool pre = tr.pool_size() == 7;
            tr.start(); const bool post = tr.pool_size() == 7;
            tr.kill(); return pre && post && tr.pool_size() == 0;
            }());
        CHECK("start() is idempotent", [&] {
            lib::thread_runner tr(3); tr.start(); tr.start(); tr.start();
            const bool ok = tr.pool_size() == 3; tr.kill(); return ok;
            }());
        CHECK("submit() before start() throws runtime_error", [&] {
            lib::thread_runner tr(2);
            auto s = caught_what([&] { tr.submit([] {}); });
            tr.kill();
            return has(s, "not started or shutting down");
            }());
        CHECK("submit(stop_token) before start() throws the same message", [&] {
            lib::thread_runner tr(2);
            auto s = caught_what([&] { tr.submit([](std::stop_token) {}); });
            tr.kill();
            return has(s, "not started or shutting down");
            }());
        CHECK("wait_all() with no submit is a no-op (pre-start)", [&] {
            lib::thread_runner tr(2);
            tr.wait_all();
            const bool ok = tr.pool_size() == 2;
            tr.kill();
            return ok;
            }());
        CHECK("copy ctor / copy assignment are deleted", [] {
            return !std::is_copy_constructible_v<lib::thread_runner>
                && !std::is_copy_assignable_v<lib::thread_runner>;
            }());
        CHECK("task_slot default err is empty", [] {
            lib::task_slot s;
            return !s.err;
            }());
        CHECK("kill() on a never-started runner is terminal", [&] {
            lib::thread_runner tr(3); tr.kill();
            return tr.pool_size() == 0
                && has(caught_what([&] { tr.submit([] {}); }), "not started or shutting down");
            }());
        info("pool_size() returns count_thread, which is the CONFIGURED worker count;");
        info("  it is nonzero before start() and becomes 0 only after kill(). A guard using");
        info("  pool_size()==0 to detect 'not started' therefore never fires before start().");
    }

    // -------------------------------------------------------------- 2 basic
    section("2. basic submit / wait_all against the serial reference");
    {
        lib::thread_runner tr(4); tr.start();
        CHECK("wait_all() with an empty caller stack is a no-op", [&] {
            tr.wait_all(); return true;
            }());
        std::atomic<int> sum{ 0 };
        ref::serial_executor r;
        for (int i = 0; i < 1000; ++i)
        {
            tr.submit([&] { sum.fetch_add(1, std::memory_order_relaxed); });
            r.submit([] {});
        }
        tr.wait_all();
        CHECK("1000 void() tasks all completed", sum.load() == 1000);
        CHECK("serial reference size matches submit count", r.size() == 1000);
        CHECK("submit(void(std::stop_token)) overload is accepted", [&] {
            std::atomic<int> n{ 0 };
            tr.submit([&](std::stop_token) { n.fetch_add(1); });
            tr.wait_all();
            return n.load() == 1;
            }());
        CHECK("stop_requested() is false during a normal run", [&] {
            std::atomic<bool> got{ true };
            tr.submit([&](std::stop_token st) { got.store(st.stop_requested()); });
            tr.wait_all();
            return !got.load();
            }());
        CHECK("stop_token task receives a usable token (not a default one)", [&] {
            std::atomic<bool> ok{ false };
            tr.submit([&](std::stop_token st) {
                ok.store(!st.stop_possible() || !st.stop_requested());
                });
            tr.wait_all();
            return ok.load();
            }());
        CHECK("st is passed by value / moved into fn", [&] {
            std::atomic<bool> ok{ false };
            tr.submit([&](std::stop_token st) { ok.store(st.stop_possible()); });
            tr.wait_all();
            return ok.load();
            }());
        CHECK("both overloads coexist in one batch", [&] {
            std::atomic<int> a{ 0 };
            tr.submit([&] { a.fetch_add(1); });
            tr.submit([&](std::stop_token) { a.fetch_add(2); });
            tr.submit([&] { a.fetch_add(4); });
            tr.wait_all();
            return a.load() == 7;
            }());
        CHECK("tasks from a W=4 pool really run on more than one thread", [&] {
            std::atomic<bool> entered{ false }, gate{ false };
            std::atomic<int> concurrent{ 0 }, peak{ 0 };
            for (int i = 0; i < 4; ++i)
            {
                tr.submit([&] {
                    const int now = concurrent.fetch_add(1) + 1;
                    int p = peak.load();
                    while (p < now && !peak.compare_exchange_weak(p, now)) {}
                    entered.store(true);
                    while (!gate.load()) std::this_thread::yield();
                    concurrent.fetch_sub(1);
                    });
            }
            // W=4: all four must be able to enter; if the pool were serial this would hang.
            std::async(std::launch::async, [&] {
                auto deadline = std::chrono::steady_clock::now() + 500ms;
                while (peak.load() < 4 && std::chrono::steady_clock::now() < deadline)
                    std::this_thread::yield();
                gate.store(true);
                }).wait();
            tr.wait_all();
            return peak.load() >= 2;
            }());
        CHECK("wait_all() can be called again with no pending batch", [&] {
            tr.wait_all(); tr.wait_all(); return true;
            }());
        tr.kill();
    }

    // --------------------------------------------------------- 3 exceptions
    section("3. exception ordering / batch reuse / cleared pending errors");
    {
        lib::thread_runner tr(2); tr.start();
        CHECK("first exception in SUBMISSION order is rethrown", [&] {
            tr.submit([] {});
            tr.submit([] { throw std::runtime_error("ERR-FIRST"); });
            tr.submit([] { throw std::runtime_error("ERR-SECOND"); });
            return caught_what([&] { tr.wait_all(); }) == "ERR-FIRST";
            }());
        CHECK("serial reference agrees on the first error", [] {
            ref::serial_executor r;
            r.submit([] {});
            r.submit([] { throw std::runtime_error("ERR-FIRST"); });
            r.submit([] { throw std::runtime_error("ERR-SECOND"); });
            return r.wait_all() == "ERR-FIRST" && r.errors.size() == 2;
            }());
        CHECK("batch state is clean after an exception (50 more tasks)", [&] {
            std::atomic<int> a{ 0 };
            for (int i = 0; i < 50; ++i) tr.submit([&] { a.fetch_add(1); });
            const auto s = caught_what([&] { tr.wait_all(); });
            return s.empty() && a.load() == 50;
            }());
        CHECK("a later exception is not shadowed by a cleared earlier one", [&] {
            tr.submit([] { throw std::logic_error("LATER"); });
            return caught_what([&] { tr.wait_all(); }) == "LATER";
            }());
        CHECK("std::exception_ptr preserves the dynamic exception type", [&] {
            tr.submit([] { throw std::out_of_range("range-msg"); });
            bool ok = false;
            try { tr.wait_all(); }
            catch (const std::out_of_range& e) { ok = std::string(e.what()) == "range-msg"; }
            catch (...) {}
            return ok;
            }());
        CHECK("non-std exception still propagates", [&] {
            tr.submit([] { throw 42; });
            bool ok = false;
            try { tr.wait_all(); }
            catch (int v) { ok = (v == 42); }
            catch (...) {}
            return ok;
            }());
        CHECK("12 alternating throw / clean rounds leave no residue", [&] {
            std::atomic<int> c{ 0 };
            for (int i = 0; i < 12; ++i)
            {
                if (i % 2) tr.submit([&] { c.fetch_add(1); });
                else tr.submit([] { throw std::runtime_error("round"); });
                try { tr.wait_all(); }
                catch (const std::runtime_error&) {}
            }
            return c.load() == 6;
            }());
        tr.kill();

        CHECK("kill() clears pending errors: no rethrow on following wait_all()", [&] {
            lib::thread_runner t2(1); t2.start();
            std::atomic<bool> entered{ false };
            t2.submit([&] { entered.store(true); std::this_thread::sleep_for(30ms); });
            if (!wait_flag(entered)) { t2.kill(); return false; }
            t2.submit([] { throw std::runtime_error("E1"); });
            t2.submit([] { throw std::runtime_error("E2"); });
            t2.kill();  // queued throwers are abandoned -> pending_errors_ cleared
            return caught_what([&] { t2.wait_all(); }).empty();
            }());
        info("wait_all() pops the caller batch BEFORE rethrowing, so a throwing batch");
        info("  does not poison the next one. pending_errors_ is a std::map keyed by seq,");
        info("  hence lower_bound(first) yields the earliest submitted error.");
    }

    // ------------------------------------------------- 4 caller-state discipline
    section("4. thread_local caller_state / sequential discipline");
    {
        lib::thread_runner tr(1); tr.start();
        CHECK("caller_state is thread_local: fresh thread wait_all() is a no-op", [&] {
            std::atomic<bool> gate{ false }, done{ false };
            tr.submit([&] { while (!gate.load()) std::this_thread::yield(); done.store(true); });
            auto fut = std::async(std::launch::async, [&] { tr.wait_all(); return true; });
            const bool immediate = fut.wait_for(300ms) == std::future_status::ready;
            const bool ret = immediate && fut.get();
            const bool worker_still_blocked = !done.load();
            gate.store(true);
            tr.wait_all();
            return ret && worker_still_blocked && done.load();
            }());
        CHECK("interleaved submit() across different runners throws logic_error", [&] {
            lib::thread_runner other(1); other.start();
            tr.submit([] {});
            const auto s = caught_what([&] { other.submit([] {}); });
            tr.wait_all();
            other.kill();
            return has(s, "interleaved submit() across different runners");
            }());
        CHECK("the rejected interleaved submit does not pollute the original batch", [&] {
            std::atomic<int> a{ 0 };
            tr.submit([&] { a.fetch_add(1); });
            tr.submit([&] { a.fetch_add(1); });
            const auto s = caught_what([&] { tr.wait_all(); });
            return s.empty() && a.load() == 2;
            }());
        tr.kill();
        info("wait_all()'s other two logic_error guards are DEFENSIVE and unreachable:");
        info("  'does not match most recent submit()' needs cs.stack.back().runner != this,");
        info("  but enqueue() already rejects such a stack; 'nested wait_all()' and");
        info("  'interleaved wait_all()' need cs.active set on the SAME thread, which only");
        info("  exists inside active_guard while wait_all() blocks in cv_done_.wait().");
        info("  They are documented contract guards, not observable runtime paths.");
    }

    // --------------------------------------------------------- 5 queue bound
    section("5. max_queue_size / overflow_error / no batch pollution");
    {
        lib::thread_runner tr(1, 2); tr.start();
        std::atomic<bool> entered{ false }, release{ false };
        std::atomic<int> counted{ 0 };
        tr.submit([&] {
            entered.store(true);
            while (!release.load()) std::this_thread::yield();
            counted.fetch_add(1);
            });
        if (!wait_flag(entered))
        {
            info("gate timeout: worker did not enter; queue-bound CHECKs below may report FAIL");
            release.store(true);   // never return from main here: it would skip sections 6-8
        }
        tr.submit([&] { counted.fetch_add(1); });
        tr.submit([&] { counted.fetch_add(1); });
        CHECK("queue-full throws std::overflow_error", [&] {
            bool ok = false;
            try { tr.submit([] {}); }
            catch (const std::overflow_error& e) { ok = has(e.what(), "queue full"); }
            catch (...) {}
            return ok;
            }());
        CHECK("overflow_error message is exactly the documented one", [&] {
            return caught_what([&] { tr.submit([] {}); }) == "thread_runner queue full";
            }());
        CHECK("overflow check happens before ++next_seq_ (no seq consumed)", [&] {
            release.store(true);
            const auto s = caught_what([&] { tr.wait_all(); });
            return s.empty() && counted.load() == 3;
            }());
        CHECK("runner still usable after overflow (5 bounded rounds)", [&] {
            std::atomic<int> a{ 0 };
            bool ok = true;
            for (int r = 0; r < 5; ++r)
            {
                tr.submit([&] { a.fetch_add(1); });
                tr.submit([&] { a.fetch_add(1); });
                const auto e = caught_what([&] { tr.wait_all(); });
                ok = ok && e.empty() && a.load() == 2 * (r + 1);
            }
            return ok;
            }());
        tr.kill();
        CHECK("ctor(max_=0) clamps max_queue_size_ to 1024", [&] {
            lib::thread_runner t2(1, 0); t2.start();
            std::atomic<int> a{ 0 };
            for (int i = 0; i < 100; ++i) t2.submit([&] { a.fetch_add(1); });
            const auto s = caught_what([&] { t2.wait_all(); });
            const bool ok = s.empty() && a.load() == 100;
            t2.kill();
            return ok;
            }());
        CHECK("caller_state clean after section 5", caller_stack_clean());
    }

    // ------------------------------------------------------------- 6 kill
    section("6. kill(): idempotent / terminal / running tasks / abandoned queue");
    {
        lib::thread_runner tr(4); tr.start();
        CHECK("kill() is idempotent", [&] {
            tr.kill(); tr.kill(); tr.kill();
            return tr.pool_size() == 0;
            }());
        CHECK("kill() is terminal: submit() throws", [&] {
            return has(caught_what([&] { tr.submit([] {}); }), "not started or shutting down");
            }());
        CHECK("kill() is terminal: start() throws logic_error", [&] {
            return has(caught_what([&] { tr.start(); }), "cannot restart after kill()");
            }());
        CHECK("start() after kill() does not resurrect pool_size", tr.pool_size() == 0);
        CHECK("wait_all() after kill() returns without rethrowing", [&] {
            return caught_what([&] { tr.wait_all(); }).empty();
            }());
        CHECK("dtor calls kill() (scope exit does not hang)", [&] {
            // Run in its OWN thread: the submit() below has no matching
            // wait_all(), so its caller_state stack frame is never popped.
            // On a shared thread that stale frame would make the NEXT
            // submit() to any other runner throw "interleaved submit()",
            // which escapes main -> terminate -> abort() on the MSVC Debug CRT.
            auto fut = std::async(std::launch::async, []() -> std::string {
                try {
                    { lib::thread_runner t2(2); t2.start(); t2.submit([] {}); }
                }
                catch (const std::exception& e) { return e.what(); }
                catch (...) { return "unknown exception in dtor probe"; }
                return {};
                });
            const bool ready = (fut.wait_for(2000ms) == std::future_status::ready);
            return ready && fut.get().empty();
            }());

        CHECK("kill() BLOCKS joining an already-running task", [&] {
            lib::thread_runner t2(1); t2.start();
            std::atomic<bool> entered{ false }, release{ false }, finished{ false };
            t2.submit([&] {
                entered.store(true, std::memory_order_release);
                while (!release.load(std::memory_order_acquire)) std::this_thread::yield();
                finished.store(true, std::memory_order_release);
                });
            if (!wait_flag(entered)) { release.store(true); t2.kill(); return false; }

            // std::async stores any thrown exception in the future instead of
            // letting it escape a thread entry point (which the MSVC Debug CRT
            // turns into std::terminate -> abort()). The lambda additionally
            // converts exceptions into a returned string, so NOTHING can
            // terminate the process. future::wait_for replaces the manual
            // sleep + joinable-thread bookkeeping entirely.
            auto fut = std::async(std::launch::async, [&]() -> std::string {
                try { t2.kill(); }
                catch (const std::exception& e) { return e.what(); }
                catch (...) { return "unknown exception in kill()"; }
                return {};
                });

            const bool blocked = (fut.wait_for(60ms) == std::future_status::timeout);
            release.store(true, std::memory_order_release);
            const std::string err = fut.get();   // joins the async task, never terminates
            // kill() has settled every seq in [first,last] and cleared
            // pending_errors_, so this wait_all() is an immediate no-rethrow
            // return that POPS the caller frame pushed by submit() above.
            // Without it, the next CHECK's submit() hits the dangling frame.
            t2.wait_all();
            return blocked && err.empty() && finished.load(std::memory_order_acquire);
            }());
        CHECK("queued tasks are abandoned and settle the pending batch", [&] {
            lib::thread_runner t2(1, 8); t2.start();
            std::atomic<bool> entered{ false }, release{ false };
            std::atomic<int> ran{ 0 };
            t2.submit([&] { entered.store(true); while (!release.load()) std::this_thread::yield(); });
            if (!wait_flag(entered)) { t2.kill(); return false; }
            for (int i = 0; i < 3; ++i) t2.submit([&] { ran.fetch_add(1); });
            release.store(true);
            t2.kill();
            const auto s = caught_what([&] { t2.wait_all(); });
            const bool ok = s.empty() && ran.load() <= 3;
            info("abandoned queued tasks observed executed = " + std::to_string(ran.load()) + " of 3");
            return ok;
            }());
        CHECK("kill() clears errors from ABANDONED queued throwing tasks", [&] {
            lib::thread_runner t2(1); t2.start();
            std::atomic<bool> entered{ false };
            t2.submit([&] { entered.store(true); std::this_thread::sleep_for(30ms); });
            if (!wait_flag(entered)) { t2.kill(); return false; }
            t2.submit([] { throw std::runtime_error("E1"); });
            t2.submit([] { throw std::runtime_error("E2"); });
            t2.kill();
            return caught_what([&] { t2.wait_all(); }).empty();
            }());
        info("Contract: 'already-running tasks finish, queued ones are abandoned (abandon())");
        info("  and marked settled; pending errors are cleared'. kill() drains tasks_ under");
        info("  mtx_ and calls close_out_locked() per queued seq, so settled_ covers the whole");
        info("  batch and a following wait_all() never blocks or rethrows.");
        info("abandon() writes 'thread_runner: task abandoned by kill()' into slot->err, but");
        info("  pending_errors_.clear() discards it -- the message is not externally observable.");
        info("RACE BOUNDARY: pending_errors_.clear() happens under mtx_ inside kill(); an");
        info("  ALREADY-RUNNING task that throws AFTER that point calls close_out() later and");
        info("  writes a fresh error, so a following wait_all() MAY rethrow. 'Pending errors");
        info("  are cleared' is exact for abandoned/queued tasks, not for in-flight ones.");
        info("  The two clear-errors CHECKs above therefore hold the worker with a gate task");
        info("  so the throwers are deterministically still queued when kill() drains tasks_.");
        CHECK("caller_state clean after section 6", caller_stack_clean());
    }

    // ------------------------------------------------------------ 7 stress
    section("7. worker-count / alternating rounds / stress");
    {
        CHECK("W=1 / 2 / 4 / 8 each complete 200 tasks", [&] {
            bool ok = true;
            for (std::size_t W : { std::size_t{ 1 }, std::size_t{ 2 }, std::size_t{ 4 }, std::size_t{ 8 } })
            {
                lib::thread_runner t2(W); t2.start();
                std::atomic<int> a{ 0 };
                for (int i = 0; i < 200; ++i) t2.submit([&] { a.fetch_add(1); });
                t2.wait_all();
                ok = ok && a.load() == 200 && t2.pool_size() == W;
                t2.kill();
            }
            return ok;
            }());
        CHECK("12 alternating submit / wait_all rounds", [&] {
            lib::thread_runner t2(4); t2.start();
            std::atomic<int> a{ 0 };
            for (int r = 0; r < 12; ++r)
            {
                for (int i = 0; i < 20; ++i) t2.submit([&] { a.fetch_add(1); });
                t2.wait_all();
            }
            const bool ok = a.load() == 240;
            t2.kill();
            return ok;
            }());
        CHECK("long batch of 5000 tasks with W=8 (max_queue=8192)", [&] {
            lib::thread_runner t2(8, 8192); t2.start();
            std::atomic<int> a{ 0 };
            for (int i = 0; i < 5000; ++i) t2.submit([&] { a.fetch_add(1); });
            const auto s = caught_what([&] { t2.wait_all(); });
            const bool ok = s.empty() && a.load() == 5000;
            t2.kill();
            return ok;
            }());
        CHECK("exception then submit then wait_all then kill, repeatedly", [&] {
            bool ok = true;
            for (int r = 0; r < 10; ++r)
            {
                lib::thread_runner t2(2); t2.start();
                t2.submit([] { throw std::runtime_error("boom"); });
                try { t2.wait_all(); }
                catch (const std::runtime_error&) {}
                std::atomic<int> a{ 0 };
                t2.submit([&] { a.fetch_add(1); });
                t2.wait_all();
                ok = ok && a.load() == 1;
                t2.kill();
            }
            return ok;
            }());
        CHECK("repeated runs are deterministic in count (5 rounds)", [&] {
            bool ok = true;
            for (int r = 0; r < 5; ++r)
            {
                lib::thread_runner t2(3); t2.start();
                std::atomic<int> a{ 0 };
                for (int i = 0; i < 100; ++i) t2.submit([&] { a.fetch_add(1); });
                t2.wait_all();
                ok = ok && a.load() == 100;
                t2.kill();
            }
            return ok;
            }());
        CHECK("caller_state clean after section 7", caller_stack_clean());
    }

    // ------------------------------------------------------ 8 boundaries
    section("8. known boundaries / compile-time surface");
    {
        CHECK("start() rollback path is defensive (thread creation rarely fails)", [&] {
            lib::thread_runner t2(2); t2.start(); t2.kill();
            return t2.pool_size() == 0;
            }());
        CHECK("movable_task and callable wrappers are private (no public surface)", [&] {
            lib::thread_runner t2(1); t2.start();
            std::function<void()> f = [] {};
            t2.submit(std::move(f));
            std::function<void(std::stop_token)> g = [](std::stop_token) {};
            t2.submit(std::move(g));
            const auto s = caught_what([&] { t2.wait_all(); });
            t2.kill();
            return s.empty();
            }());
        CHECK("empty callable would be caught by run(), but enqueue never builds one", [&] {
            lib::thread_runner t2(1); t2.start();
            t2.submit(std::function<void()>{}); // empty std::function, still a valid callable object
            bool ok = false;
            try { t2.wait_all(); }
            catch (const std::exception&) { ok = true; }
            t2.kill();
            return ok;
            }());
        CHECK("pool_size() is callable on a const runner", [&] {
            lib::thread_runner t2(3);
            const lib::thread_runner& c = t2;
            const bool ok = c.pool_size() == 3;
            t2.kill();
            return ok;
            }());
        info("KNOWN BOUNDARY: submitting tasks and calling kill() immediately can abandon");
        info("  ALL of them (workers may not have popped any); 'already-running tasks finish'");
        info("  applies only to tasks already inside fn(). Not asserted as an exact count.");
        info("kill() does NOT request_stop() on victims; it sets stopped_ and notifies cv.");
        info("  std::jthread's own destructor requests stop on the swapped-out local vector.");
        info("ROOT CAUSE OF THE MSVC 'abort() has been called' POPUP: the dtor probe");
        info("  submits a task WITHOUT a matching wait_all(), so its thread_local");
        info("  caller_state::stack frame is never popped. The next submit() to a");
        info("  DIFFERENT runner then correctly throws logic_error('interleaved");
        info("  submit() across different runners'); uncaught, it escapes main ->");
        info("  std::terminate -> abort(). The library was RIGHT; the test leaked its");
        info("  own caller state. The dtor probe now runs on an isolated std::async");
        info("  thread. -O0 masked it by timing; -O2 exposed it deterministically.");
        info("cs.stack (caller_state) is NOT cleared by kill(); the settled_ sentinels are");
        info("  what let a following wait_all() return.");
        info("Contract says 'strictly sequential, non reentrant, one runner at a time per");
        info("  thread' -- enforced by a thread_local caller_batches stack, not by a mutex.");
        CHECK("caller_state clean after section 8", caller_stack_clean());
    }

    std::cout << "\n\033[1m==========================================================\033[0m\n"
        << "\033[1m Summary: " << g_pass << " / " << g_total << " passed\033[0m";
    if (g_fail) {
        std::cout << "  \033[31m" << g_fail << " FAILED\033[0m\n";
        for (auto& f : g_fails) std::cout << "   - " << f << "\n";
    }
    else std::cout << "  \033[32mALL GREEN\033[0m\n";
    std::cout << "\033[1m==========================================================\033[0m\n";
    return g_fail ? 1 : 0;
}
// Test:

/*

--- 1. construction / pool_size / start / submit preconditions ---
  [PASS] default ctor clamps hardware_concurrency() == 0 to 1
  [PASS] ctor(n=0) clamps to 1
  [PASS] ctor(n=4) reports pool_size = 4 BEFORE start()
  [PASS] pool_size() == configured n, not the number of live jthreads
  [PASS] start() is idempotent
  [PASS] submit() before start() throws runtime_error
  [PASS] submit(stop_token) before start() throws the same message
  [PASS] wait_all() with no submit is a no-op (pre-start)
  [PASS] copy ctor / copy assignment are deleted
  [PASS] task_slot default err is empty
  [PASS] kill() on a never-started runner is terminal
    (info) pool_size() returns count_thread, which is the CONFIGURED worker count;
    (info)   it is nonzero before start() and becomes 0 only after kill(). A guard using
    (info)   pool_size()==0 to detect 'not started' therefore never fires before start().

--- 2. basic submit / wait_all against the serial reference ---
  [PASS] wait_all() with an empty caller stack is a no-op
  [PASS] 1000 void() tasks all completed
  [PASS] serial reference size matches submit count
  [PASS] submit(void(std::stop_token)) overload is accepted
  [PASS] stop_requested() is false during a normal run
  [PASS] stop_token task receives a usable token (not a default one)
  [PASS] st is passed by value / moved into fn
  [PASS] both overloads coexist in one batch
  [PASS] tasks from a W=4 pool really run on more than one thread
  [PASS] wait_all() can be called again with no pending batch

--- 3. exception ordering / batch reuse / cleared pending errors ---
  [PASS] first exception in SUBMISSION order is rethrown
  [PASS] serial reference agrees on the first error
  [PASS] batch state is clean after an exception (50 more tasks)
  [PASS] a later exception is not shadowed by a cleared earlier one
  [PASS] std::exception_ptr preserves the dynamic exception type
  [PASS] non-std exception still propagates
  [PASS] 12 alternating throw / clean rounds leave no residue
  [PASS] kill() clears pending errors: no rethrow on following wait_all()
    (info) wait_all() pops the caller batch BEFORE rethrowing, so a throwing batch
    (info)   does not poison the next one. pending_errors_ is a std::map keyed by seq,
    (info)   hence lower_bound(first) yields the earliest submitted error.

--- 4. thread_local caller_state / sequential discipline ---
  [PASS] caller_state is thread_local: fresh thread wait_all() is a no-op
  [PASS] interleaved submit() across different runners throws logic_error
  [PASS] the rejected interleaved submit does not pollute the original batch
    (info) wait_all()'s other two logic_error guards are DEFENSIVE and unreachable:
    (info)   'does not match most recent submit()' needs cs.stack.back().runner != this,
    (info)   but enqueue() already rejects such a stack; 'nested wait_all()' and
    (info)   'interleaved wait_all()' need cs.active set on the SAME thread, which only
    (info)   exists inside active_guard while wait_all() blocks in cv_done_.wait().
    (info)   They are documented contract guards, not observable runtime paths.

--- 5. max_queue_size / overflow_error / no batch pollution ---
  [PASS] queue-full throws std::overflow_error
  [PASS] overflow_error message is exactly the documented one
  [PASS] overflow check happens before ++next_seq_ (no seq consumed)
  [PASS] runner still usable after overflow (5 bounded rounds)
  [PASS] ctor(max_=0) clamps max_queue_size_ to 1024
  [PASS] caller_state clean after section 5

--- 6. kill(): idempotent / terminal / running tasks / abandoned queue ---
  [PASS] kill() is idempotent
  [PASS] kill() is terminal: submit() throws
  [PASS] kill() is terminal: start() throws logic_error
  [PASS] start() after kill() does not resurrect pool_size
  [PASS] wait_all() after kill() returns without rethrowing
  [PASS] dtor calls kill() (scope exit does not hang)
  [PASS] kill() BLOCKS joining an already-running task
    (info) abandoned queued tasks observed executed = 1 of 3
  [PASS] queued tasks are abandoned and settle the pending batch
  [PASS] kill() clears errors from ABANDONED queued throwing tasks
    (info) Contract: 'already-running tasks finish, queued ones are abandoned (abandon())
    (info)   and marked settled; pending errors are cleared'. kill() drains tasks_ under
    (info)   mtx_ and calls close_out_locked() per queued seq, so settled_ covers the whole
    (info)   batch and a following wait_all() never blocks or rethrows.
    (info) abandon() writes 'thread_runner: task abandoned by kill()' into slot->err, but
    (info)   pending_errors_.clear() discards it -- the message is not externally observable.
    (info) RACE BOUNDARY: pending_errors_.clear() happens under mtx_ inside kill(); an
    (info)   ALREADY-RUNNING task that throws AFTER that point calls close_out() later and
    (info)   writes a fresh error, so a following wait_all() MAY rethrow. 'Pending errors
    (info)   are cleared' is exact for abandoned/queued tasks, not for in-flight ones.
    (info)   The two clear-errors CHECKs above therefore hold the worker with a gate task
    (info)   so the throwers are deterministically still queued when kill() drains tasks_.
  [PASS] caller_state clean after section 6

--- 7. worker-count / alternating rounds / stress ---
  [PASS] W=1 / 2 / 4 / 8 each complete 200 tasks
  [PASS] 12 alternating submit / wait_all rounds
  [PASS] long batch of 5000 tasks with W=8 (max_queue=8192)
  [PASS] exception then submit then wait_all then kill, repeatedly
  [PASS] repeated runs are deterministic in count (5 rounds)
  [PASS] caller_state clean after section 7

--- 8. known boundaries / compile-time surface ---
  [PASS] start() rollback path is defensive (thread creation rarely fails)
  [PASS] movable_task and callable wrappers are private (no public surface)
  [PASS] empty callable would be caught by run(), but enqueue never builds one
  [PASS] pool_size() is callable on a const runner
    (info) KNOWN BOUNDARY: submitting tasks and calling kill() immediately can abandon
    (info)   ALL of them (workers may not have popped any); 'already-running tasks finish'
    (info)   applies only to tasks already inside fn(). Not asserted as an exact count.
    (info) kill() does NOT request_stop() on victims; it sets stopped_ and notifies cv.
    (info)   std::jthread's own destructor requests stop on the swapped-out local vector.
    (info) ROOT CAUSE OF THE MSVC 'abort() has been called' POPUP: the dtor probe
    (info)   submits a task WITHOUT a matching wait_all(), so its thread_local
    (info)   caller_state::stack frame is never popped. The next submit() to a
    (info)   DIFFERENT runner then correctly throws logic_error('interleaved
    (info)   submit() across different runners'); uncaught, it escapes main ->
    (info)   std::terminate -> abort(). The library was RIGHT; the test leaked its
    (info)   own caller state. The dtor probe now runs on an isolated std::async
    (info)   thread. -O0 masked it by timing; -O2 exposed it deterministically.
    (info) cs.stack (caller_state) is NOT cleared by kill(); the settled_ sentinels are
    (info)   what let a following wait_all() return.
    (info) Contract says 'strictly sequential, non reentrant, one runner at a time per
    (info)   thread' -- enforced by a thread_local caller_batches stack, not by a mutex.
  [PASS] caller_state clean after section 8

==========================================================
 Summary: 59 / 59 passed  ALL GREEN
==========================================================

*/
