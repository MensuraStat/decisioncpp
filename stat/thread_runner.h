#pragma once

#include <thread>
#include <algorithm>
#include <mutex>
#include <functional>
#include <atomic>
#include <condition_variable>
#include <vector>
#include <stop_token>
#include <queue>
#include <stdexcept>
#include <exception>
#include <memory>
#include <map>
#include <cstddef>
#include <iterator>
#include <utility>

/// This implementation is not a general-purpose thread pool, but a utility specifically provided for the developers of this library.

/// @note thread_runner — fixed-size worker pool (std::jthread + stop_token)
///
/// Public surface:
///   ctor(n, max_queue) / start() / submit(void()|void(stop_token)) -> void
///   wait_all() / kill() / pool_size() / dtor
///
/// Contract:
///   submit N -> wait_all() on the SAME thread, strictly sequential, non
///   reentrant, one runner at a time per thread. An open batch is owned by
///   exactly one thread until wait_all() settles it; a concurrent submit()
///   from another thread throws logic_error. Violations throw logic_error.
///   kill() is idempotent and terminal; already-running tasks finish (tasks
///   that observe the stop_token are asked to stop first), queued ones are
///   abandoned (abandon()) and marked settled; pending errors are cleared,
///   so a following wait_all() returns without rethrowing.
///
///  @note Invariants:
///   [1] kill()/dtor now request_stop() on workers before join(), so tasks
///       that honor the stop_token can exit instead of blocking forever.
///   [2] kill()/dtor clean this thread's leftover thread_local batch stack
///       entries owned by `this`, so a killed runner no longer poisons the
///       calling thread for later runners.
///   [3] enqueue() is exception-safe: the task is pushed BEFORE seq/batch
///       state is committed, so a throw (e.g. bad_alloc) cannot leave a
///       pending seq that wait_all() would wait on forever.
///   [4] kill() on another thread registers the batch owner, so the owner's
///       next enqueue()/wait_all() drains its stale thread_local entries;
///       cross-thread kill no longer poisons later runners on that thread.

namespace lib
{
    struct task_slot
    {
        std::exception_ptr err{};
    };

    class thread_runner
    {
        struct movable_task
        {
            std::function<void(std::stop_token)> fn;
            std::shared_ptr<task_slot> slot;
            std::size_t seq{ 0 };

            explicit movable_task(std::function<void(std::stop_token)> f)
                : fn(std::move(f)), slot(std::make_shared<task_slot>()) {}

            movable_task(movable_task&&) noexcept = default;
            movable_task& operator=(movable_task&&) noexcept = default;
            movable_task(const movable_task&) = delete;
            movable_task& operator=(const movable_task&) = delete;

            void run(std::stop_token st) noexcept
            {
                try { fn(std::move(st)); }
                catch (...) { slot->err = std::current_exception(); }
            }

            void abandon()
            {
                if (!slot->err)
                {
                    slot->err = std::make_exception_ptr(
                        std::runtime_error("thread_runner: task abandoned by kill()"));
                }
            }
        };

        struct batch_range
        {
            std::size_t first{ 0 };
            std::size_t last{ 0 };
            const thread_runner* runner{ nullptr };
        };

        struct caller_batches
        {
            std::vector<batch_range> stack;
            const thread_runner* active{ nullptr };
        };

        static caller_batches& caller_state()
        {
            static thread_local caller_batches s;
            return s;
        }

        std::queue<movable_task> tasks_;
        mutable std::mutex mtx_;
        std::condition_variable cv;
        std::condition_variable cv_done_;
        std::vector<std::jthread> work;
        std::size_t count_thread{ 0 };      // only touched under mtx_
        bool started_{ false };             // guarded by mtx_
        bool stopped_{ true };              // guarded by mtx_
        bool killed_{ false };              // guarded by mtx_
        std::thread::id batch_owner_{};     // guarded by mtx_; owner of the OPEN batch
        std::size_t max_queue_size_;

        std::size_t next_seq_{ 0 };
        std::size_t finished_{ 0 };
        std::size_t done_count_{ 0 };
        std::map<std::size_t, bool> settled_;
        std::map<std::size_t, std::exception_ptr> pending_errors_;

        // drop this thread's leftover batch state owned by `this`
        void cleanup_caller_stack() noexcept
        {
            auto& cs = caller_state();
            if (cs.active == this) { cs.active = nullptr; }
            while (!cs.stack.empty() && cs.stack.back().runner == this)
            {
                cs.stack.pop_back();
            }
        }

        //  kill() may be called from a DIFFERENT thread than the batch owner:
        //     cleanup_caller_stack() above only reaches the CALLING thread's
        //     thread_local state. Remember the owner so its next enqueue()/wait_all()
        //     drains the stale entries itself. Pointer values are compared, never
        //     dereferenced, so an already-destroyed runner is harmless here.
        inline static std::mutex cleanup_mtx_;
        inline static std::map<std::thread::id,
            std::vector<const thread_runner*>> cleanup_registry_;

        void note_cleanup_for_owner() noexcept   // called under mtx_
        {
            const auto id = batch_owner_;
            if (id == std::thread::id{} || id == std::this_thread::get_id()) { return; }
            try
            {
                std::lock_guard<std::mutex> g(cleanup_mtx_);
                cleanup_registry_[id].push_back(this);
            }
            catch (...) { /* best effort: fall back to the old behavior */ }
        }

        void drain_pending_cleanup() noexcept
        {
            std::vector<const thread_runner*> dead;
            {
                std::lock_guard<std::mutex> g(cleanup_mtx_);
                auto it = cleanup_registry_.find(std::this_thread::get_id());
                if (it == cleanup_registry_.end()) { return; }
                dead.swap(it->second);
                cleanup_registry_.erase(it);
            }
            auto& cs = caller_state();
            for (const auto* r : dead)
            {
                if (cs.active == r) { cs.active = nullptr; }
                cs.stack.erase(std::remove_if(cs.stack.begin(), cs.stack.end(),
                    [r](const batch_range& b) { return b.runner == r; }), cs.stack.end());
            }
        }

    public:
        explicit thread_runner(std::size_t n = std::thread::hardware_concurrency(),
            std::size_t max_ = 1024)
            : count_thread(n == 0 ? 1 : n), max_queue_size_(max_ == 0 ? 1024 : max_) {
        }

        void start()
        {
            std::vector<std::jthread> fresh;
            std::size_t target_threads = 0;

            {
                std::lock_guard<std::mutex> lock(mtx_);
                if (killed_)
                {
                    throw std::logic_error("thread_runner: cannot restart after kill()");
                }
                if (started_) { return; }
                started_ = true;
                stopped_ = false;
                target_threads = count_thread;
                fresh.reserve(target_threads);
            }

            try
            {
                for (std::size_t i = 0; i < target_threads; ++i)
                {
                    fresh.emplace_back([this](std::stop_token st)
                        {
                            for (;;)
                            {
                                movable_task task{ std::function<void(std::stop_token)>{} };
                                {
                                    std::unique_lock<std::mutex> lock(mtx_);
                                    cv.wait(lock, [this, &st]
                                        { return !tasks_.empty() || stopped_ || st.stop_requested(); });
                                    if ((stopped_ || st.stop_requested()) && tasks_.empty()) { break; }
                                    if (tasks_.empty()) { continue; }
                                    task = std::move(tasks_.front());
                                    tasks_.pop();
                                }
                                task.run(st);
                                close_out(task);
                            }
                        }
                    );
                }
            }
            catch (...)
            {
                {
                    std::lock_guard<std::mutex> lock(mtx_);
                    started_ = false;
                    stopped_ = true;
                    for (auto& t : fresh) { t.request_stop(); }
                }
                cv.notify_all();
                for (auto& t : fresh) { if (t.joinable()) { t.join(); } }
                throw;
            }

            {
                std::lock_guard<std::mutex> lock(mtx_);
                if (killed_)
                {
                    work.insert(work.end(), std::make_move_iterator(fresh.begin()),
                        std::make_move_iterator(fresh.end()));
                    cv.notify_all();
                    return;
                }
                work.swap(fresh);
                count_thread = work.size();
            }
            cv.notify_all();
        }

        void submit(std::function<void(std::stop_token)> task)
        {
            enqueue(std::move(task));
        }

        void submit(std::function<void()> task)
        {
            enqueue([task = std::move(task)](std::stop_token) { task(); });
        }

        void wait_all()
        {
            drain_pending_cleanup(); 
            auto& cs = caller_state();
            if (cs.stack.empty()) { return; }
            if (cs.stack.back().runner != this)
            {
                throw std::logic_error("thread_runner: wait_all() does not match most recent submit()");
            }
            if (cs.active == this)
            {
                throw std::logic_error("thread_runner: nested wait_all() on same runner");
            }
            if (cs.active != nullptr)
            {
                throw std::logic_error("thread_runner: interleaved wait_all() across runners");
            }

            struct active_guard
            {
                caller_batches& c;
                const thread_runner* prev;
                active_guard(caller_batches& c_, const thread_runner* self)
                    : c(c_), prev(c_.active) {
                    c_.active = self;
                }
                ~active_guard() { c.active = prev; }
            } guard(cs, this);

            const batch_range own = cs.stack.back();
            cs.stack.pop_back(); // pop BEFORE rethrow
            if (own.last == 0) { return; }

            const std::size_t first = own.first;
            const std::size_t mine = own.last;
            std::exception_ptr err;

            {
                std::unique_lock<std::mutex> lock(mtx_);
                cv_done_.wait(lock, [&]
                    { return settled_in_range(first, mine) >= (mine - first + 1); });

                auto it = pending_errors_.lower_bound(first);
                while (it != pending_errors_.end() && it->first <= mine)
                {
                    if (!err && it->second) { err = it->second; }
                    it = pending_errors_.erase(it);
                }

                auto sit = settled_.lower_bound(first);
                while (sit != settled_.end() && sit->first <= mine)
                {
                    sit = settled_.erase(sit);
                }
                if (batch_owner_ == std::this_thread::get_id())
                {
                    batch_owner_ = std::thread::id{};
                }
            }
            if (err) { std::rethrow_exception(err); }
        }

        void kill()
        {
            std::vector<std::jthread> victims;
            {
                std::lock_guard<std::mutex> lock(mtx_);
                if (killed_) { victims.swap(work); }
                else
                {
                    stopped_ = true;
                    killed_ = true;
                    started_ = false;
                    while (!tasks_.empty())
                    {
                        movable_task t = std::move(tasks_.front());
                        tasks_.pop();
                        const std::size_t seq = t.seq;
                        t.abandon();
                        close_out_locked(t, seq);
                    }
                    pending_errors_.clear();
                    note_cleanup_for_owner(); 
                    batch_owner_ = std::thread::id{};
                    victims.swap(work);
                    count_thread = 0;
                }
            }
            cv.notify_all();
            for (auto& t : victims) { t.request_stop(); }
            cv.notify_all();
            for (auto& t : victims) { if (t.joinable()) { t.join(); } }
            cleanup_caller_stack();
        }

        std::size_t pool_size() const
        {
            std::lock_guard<std::mutex> lock(mtx_);
            return count_thread;
        }

        ~thread_runner() { kill(); }

        thread_runner(const thread_runner&) = delete;
        thread_runner& operator=(const thread_runner&) = delete;

    private:
        std::size_t settled_in_range(std::size_t first, std::size_t last) const
        {
            std::size_t n = 0;
            for (auto it = settled_.lower_bound(first);
                it != settled_.end() && it->first <= last; ++it) 
            {
                ++n;
            }
            return n;
        }

        void close_out(movable_task& t)
        {
            std::lock_guard<std::mutex> lock(mtx_);
            close_out_locked(t, t.seq);
        }

        void close_out_locked(movable_task& t, std::size_t seq)
        {
            if (t.slot->err && !killed_)
            {
                pending_errors_[seq] = t.slot->err;
            }
            if (seq > finished_) { finished_ = seq; }
            settled_.emplace(seq, true);
            ++done_count_;
            cv_done_.notify_all();
        }

        template <class F>
        void enqueue(F&& f)
        {
            movable_task task(std::function<void(std::stop_token)>(std::forward<F>(f)));

            std::unique_lock<std::mutex> lock(mtx_);
            if (!started_ || stopped_ || killed_)
            {
                throw std::runtime_error("thread_runner not started or shutting down");
            }
            if (tasks_.size() >= max_queue_size_)
            {
                throw std::overflow_error("thread_runner queue full");
            }

            drain_pending_cleanup();
            auto& cs = caller_state();
            if (!cs.stack.empty() && cs.stack.back().runner != this)
            {
                throw std::logic_error("thread_runner: interleaved submit() across different runners");
            }
            if (batch_owner_ != std::thread::id{} &&
                batch_owner_ != std::this_thread::get_id())
            {
                throw std::logic_error("thread_runner: concurrent batch ownership");
            }

            // every possibly-throwing allocation happens BEFORE any commit
            const bool new_batch = (cs.stack.empty() || cs.stack.back().last == 0);
            if (new_batch) { cs.stack.reserve(cs.stack.size() + 1); }
            const std::size_t seq = next_seq_ + 1;   // provisional, not visible yet
            task.seq = seq;

            tasks_.push(std::move(task));   // may throw; nothing committed yet

            next_seq_ = seq;                // commit
            batch_owner_ = std::this_thread::get_id();
            if (new_batch)
            {
                cs.stack.push_back(batch_range{ seq, seq, this });  // no allocation after reserve
            }
            else
            {
                cs.stack.back().last = seq;
            }

            lock.unlock();
            cv.notify_all();
        }
    };
}
//