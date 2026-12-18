#pragma once

#include <thread>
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

/// @note thread_runner — fixed-size worker pool (std::jthread + stop_token)
///
/// Public surface:
///   ctor(n, max_queue) / start() / submit(void()|void(stop_token)) -> void
///   wait_all() / kill() / pool_size() / dtor
///
/// Contract:
///   submit N -> wait_all() on the SAME thread, strictly sequential, non
///   reentrant, one runner at a time per thread. Violations throw logic_error.
///   kill() is idempotent and terminal; already-running tasks finish, queued
///   ones are abandoned (abandon()) and marked settled; pending errors are
///   cleared, so a following wait_all() returns without rethrowing./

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
                : fn(std::move(f)), slot(std::make_shared<task_slot>()) {
            }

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
        std::size_t max_queue_size_;

        std::size_t next_seq_{ 0 };
        std::size_t finished_{ 0 };
        std::size_t done_count_{ 0 };
        std::map<std::size_t, bool> settled_;
        std::map<std::size_t, std::exception_ptr> pending_errors_;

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
                        });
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
                    if (next_seq_ > finished_)
                    {
                        finished_ = next_seq_;
                        done_count_ = next_seq_;
                        settled_.emplace(next_seq_, true);
                    }
                    pending_errors_.clear();
                    victims.swap(work);
                    count_thread = 0;
                }
            }
            cv.notify_all();
            for (auto& t : victims) { if (t.joinable()) { t.join(); } }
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
                it != settled_.end() && it->first <= last; ++it) {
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
            if (t.slot->err)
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

            auto& cs = caller_state();
            if (!cs.stack.empty() && cs.stack.back().runner != this)
            {
                throw std::logic_error("thread_runner: interleaved submit() across different runners");
            }

            const std::size_t seq = ++next_seq_;
            task.seq = seq;

            if (cs.stack.empty() || cs.stack.back().last == 0)
            {
                cs.stack.push_back(batch_range{ seq, seq, this });
            }
            else
            {
                cs.stack.back().last = seq;
            }

            tasks_.push(std::move(task));
            lock.unlock();
            cv.notify_all();
        }
    };
}
//