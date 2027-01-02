#pragma once

#include <vector>
#include <mutex>
#include <exception>
#include <atomic>
#include <memory>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <algorithm>
#include <cstddef>
#include <thread>
#include <concepts>
#include <numeric>
#include <type_traits>

#include "bootstrap.h"
#include "bootstrap_model.h"
#include "tools.h"
#include "thread_runner.h"
#include "tile.h"

/// @note** Contract (golden / CI judgment, not relying on caller to remember)
///  1) Pool: Owns a std::shared_ptr<lib::thread_runner>. Default construction
///     makes and starts its own pool -- aligned IN BEHAVIOUR with the other
///     _par headers (owned value member + work.start() + dtor kill()), but this
///     is the ONLY _par header holding the pool by shared_ptr, so several
///     executors can share one pool and its W workers.
///     Lifecycle belongs to the refcount: thread_runner::~thread_runner() calls
///     the idempotent kill() when the last owner goes away, so callers need not
///     and MUST NOT kill() a shared pool early. This is a caller-owned convention,
///     not enforced by the library: kill() on a live shared_ptr still works.
///     n == 0 -> 1 worker (same guard as the other _par ctors), NOT a null pool;
///     the old bootstrap(lib::thread_runner*) ctor is gone, a raw pointer no
///     longer compiles. One pool, one batch.
///     Sharing does NOT relax the serialization requirement (see @warning):
///     two executors on one pool still MUST run sequentially; concurrent
///     batches on one pool throw logic_error("thread_runner: concurrent batch
///     ownership") from thread_runner, and which batch wins is unspecified.
///  2) Serialization point: batch_mtx_ encloses the entire batch (submit W items +
///     wait_all + publish); two run_pipeline-based operations cannot overlap. It is
///     released before run_pipeline returns, so get_all* / get_all_ref readers are
///     NOT covered by it -- those are caller-serialized (see @warning).
///  3) Worker does not capture this: own / flat / view / atomic are all held by value via shared_ptr.
///     run_pipeline returns the produced batch BY VALUE; fit() consumes that return,
///     never a lock-free re-read of the shared flat_ slot. Worker state dies on return.
///  4) Seed: round i (GLOBAL resample index, not block number) uses
///     lib::seed_for(base, i) = derive_seed(base, i) = base ^ mix64(i+1),
///     resolved from tile.h; each round re-seeds independently, never using
///     rng_discard and never continuing one global stream. REPRODUCTION KEY =
///     (seed, range): neither CHUNK nor W nor which worker claims a block is
///     part of it -- they only decide how rounds are sliced and claimed.
///     flat_data[round] is written at the global index, so changing CHUNK
///     re-slices tasks without re-numbering any round. tile's derive_seed
///     never returns 0, so rng_reseed's fresh-stream fallback is unreachable.
///    The serial path reseeds from base verbatim while this path uses
///     seed_for(base, i), so the two are DIFFERENT deterministic streams for
///     EVERY range (measured: range == 1 already differs); reproducing this
///     path serially requires reseed(seed_for(base, i)) before each round.
///     0 = fresh lib::seed() stream (library-wide convention, changes on every
///     call); explicit non-zero seed for reproducibility. run_pipeline AND
///     fit_with_impl both resolve 0 at entry, before any round derivation.
///  5) Data: Blocks only slice "round intervals"; each round redraws with replacement from the full sample view, never slicing sub-spans
///     (otherwise n in pick_dist(0, n-1) inside math::bootstrap::incoming would drift).
///  6) Exceptions: Not swallowed. thread_runner::wait_all() rethrows the first task exception in submission order,
///     this header does not catch or print; the upper layer sees the real exception, not half results.
///  7) get_all_ref / begin / end are ZERO-COPY borrowed views. The library does NOT
///     extend publish_mtx_ past the accessor: the returned reference is valid only
///     until the next publish (any incoming / fit / fit_with) or object death.
///     Holding such a view while ANY thread publishes is a DATA RACE => UB; the
///     library neither detects nor prevents it -- the caller pays for the speed.
///     Use get_all() / get_all_as() / get_all_process() to pay the O(B) copy and
///     own the data. reset() reuses, release() truly returns the memory.
/// @warning NOT thread-safe with respect to concurrent calls; the caller owns the
///   serialization cost. The library guarantees only that ONE fit()/fit_process()/
///   fit_mean()/fit_variance() call receives ITS OWN batch (run_pipeline returns
///   it by value), never a different batch's replicates. It does NOT guarantee:
///     - which batch the published flat_ / get_all* / get_all_ref / get_all_process
///       reflect under concurrent runs: that is the LAST published batch;
///     - any synchronization for zero-copy borrowed views (see 7): racing a view
///       with a publish is UB, not a "logical wrong answer".
///   Callers MUST externally serialize runs against state readers, or pay for
///   get_all()/get_all_as()/get_all_process() copies and serialize those reads too.
///   fit_with()/fit_with_process() hold batch_mtx_ across submit -> wait_all ->
///   publish and are batch-self-consistent by construction; they are NOT a
///   concurrency-safe substitute for caller serialization. A shared pool does
///   not change any of the above: batch_mtx_ is per-executor, so two executors
///   sharing one runner must still be serialized by the caller; thread_runner
///   rejects a second owner instead of corrupting the first batch.


namespace lib
{
    namespace threadpool
    {
        template <lib::is_float_point T = double>
        class stat_callback
        {
            struct holder_base
            {
                virtual ~holder_base() = default;
                virtual T call(const T* p, size_t n) const = 0;
                virtual std::unique_ptr<holder_base> clone() const = 0;
            };
            template <class F>
            struct holder : holder_base
            {
                F f;
                explicit holder(F fn) : f(std::move(fn)) {}
                T call(const T* p, size_t n) const override
                {
                    if constexpr (std::is_invocable_r_v<T, const F&, std::span<const T>>)
                    {
                        return f(std::span<const T>(p, n));
                    }
                    else if constexpr (std::is_invocable_r_v<T, const F&, const T*, size_t>) { return f(p, n); }
                    else
                    {
                        return f(std::vector<T>(p, p + n));
                    }
                }
                std::unique_ptr<holder_base> clone() const override
                {
                    return std::make_unique<holder<F>>(f);
                }
            };
            std::unique_ptr<holder_base> h_;

        public:
            stat_callback() = default;
            template <class F>
                requires (!std::same_as<std::remove_cvref_t<F>, stat_callback>) &&
                      std::copy_constructible<std::decay_t<F>>
            stat_callback(F&& fn)
                : h_(std::make_unique<holder<std::decay_t<F>>>(std::forward<F>(fn))) {}

            stat_callback(stat_callback&&) noexcept = default;
            stat_callback& operator=(stat_callback&&) noexcept = default;
            stat_callback(const stat_callback& o) : h_(o.h_ ? o.h_->clone() : nullptr) {}
            stat_callback& operator=(const stat_callback& o)
            {
                if (this != &o) h_ = o.h_ ? o.h_->clone() : nullptr;
                return *this;
            }
            T operator()(const T* p, size_t n) const
            {
                if (!h_) { throw std::logic_error("stat_callback: empty callback invoked"); }
                return h_->call(p, n);
            }
            explicit operator bool() const noexcept { return static_cast<bool>(h_); }
        };

        template <lib::is_float_point T = double >
        class bootstrap
        {
            static constexpr size_t Default_chunk = 20000;

            std::shared_ptr<lib::thread_runner> runner_;
            size_t CHUNK = Default_chunk;
            std::mutex         batch_mtx_;
            mutable std::mutex publish_mtx_;

            std::vector<T>   data_own_;
            size_t           data_size_{ 0 };
            stat_callback<T> fn_;
            size_t           rounds_{ 0 };
            uint64_t         base_seed_{ 0 };
            std::vector<T>   flat_;

            template <class Fn>
                requires std::copy_constructible<std::decay_t<Fn>>
            std::vector<T> run_pipeline(const T* first, size_t n, size_t range,
                Fn&& fn, uint64_t seed)
            {
                if (n == 0)     throw std::invalid_argument("bootstrap data is empty");
                if (range == 0) throw std::invalid_argument("bootstrap resample count must be > 0");
                if (!runner_)   throw std::runtime_error("bootstrap runner is null");

                std::lock_guard<std::mutex> batch(batch_mtx_);
                if (runner_->pool_size() == 0)
                    throw std::runtime_error("thread runner is not started");
                const size_t chunk = CHUNK;
                const size_t W = runner_->pool_size();
                const size_t nblk = (range + chunk - 1) / chunk;

                auto own = std::make_shared<std::vector<T>>(first, first + n);
                auto flat = std::make_shared<std::vector<T>>(range, T{});
                auto next = std::make_shared<std::atomic<size_t>>(0);
                auto cb = std::make_shared<stat_callback<T>>(std::forward<Fn>(fn));
                const size_t data_size = own->size();
                const size_t rounds = range;
                const uint64_t bseed = seed == 0 ? lib::seed() : seed;
                T* const flat_data = flat->data();

                for (size_t w = 0; w < W; ++w)
                {
                    runner_->submit([own, flat, next, cb, data_size, rounds, bseed, nblk, flat_data, chunk]
                        {
                            lib::math::bootstrap<T> one(chunk);
                            const std::span<const T> view(own->data(), data_size);
                            for (;;)
                            {
                                const size_t blk = next->fetch_add(1, std::memory_order_relaxed);
                                if (blk >= nblk) break;
                                const size_t begin = blk * chunk;
                                const size_t cnt = std::min<size_t>(chunk, rounds - begin);
                                one.reset();
                                for (size_t j = 0; j < cnt; ++j)
                                {
                                    const size_t round = begin + j;
                                    one.rng_reseed(lib::seed_for(bseed, round));
                                    one.incoming(view, 1, *cb);
                                    flat_data[round] = one.get_all()[0];
                                    one.reset();
                                }
                            }
                        }
                    );
                }

                runner_->wait_all();
                std::vector<T> produced = std::move(*flat);
                {
                    std::lock_guard<std::mutex> pub(publish_mtx_);
                    data_own_ = std::move(*own);
                    data_size_ = data_own_.size();
                    fn_ = *cb;
                    rounds_ = rounds;
                    base_seed_ = bseed;
                    flat_ = produced;              // publish a copy for state queries
                }
                return produced;                   // O(1) move: fit() consumes ITS OWN batch
            }

        public:
            explicit bootstrap(std::size_t n = std::thread::hardware_concurrency(),
                std::size_t max_ = Default_chunk)
                : runner_(std::make_shared<lib::thread_runner>(n == 0 ? 1 : n)),
                CHUNK(max_ == 0 ? Default_chunk : max_)
            {
                runner_->start();
            }

            explicit bootstrap(std::shared_ptr<lib::thread_runner> r,
                std::size_t max_ = Default_chunk)
                : runner_(std::move(r)), CHUNK(max_ == 0 ? Default_chunk : max_)
            {
                if (!runner_) { throw std::invalid_argument("bootstrap runner is null"); }
            }


            template <lib::is_contiguous_container IN, typename Fn>
            void incoming(const IN& data, size_t range, Fn&& fn, uint64_t seed_ = lib::seed())
            {
                run_pipeline(std::data(data), std::size(data), range,
                    std::forward<Fn>(fn), seed_);
            }

            template <lib::is_contiguous_container IN, typename Stat>
            lib::math::bootstrap<T> fit(const IN& x, size_t B, Stat&& stat, uint64_t seed = lib::seed())
            {
                std::vector<T> produced = run_pipeline(std::data(x), std::size(x), B,
                    std::forward<Stat>(stat), seed);
                lib::math::bootstrap<T> out(B);
                out.incoming_raw(std::move(produced));
                return out;
            }

            template <lib::is_contiguous_container IN, typename Stat>
            typename lib::math::bootstrap<T>::get_all_process
                fit_process(const IN& x, size_t B, Stat&& stat, uint64_t seed = lib::seed())
            {
                return fit(x, B, std::forward<Stat>(stat), seed).process();
            }

            template <class D, typename Stat>
                requires (!lib::is_resampleable<D>)
            lib::math::bootstrap<T> fit_with(const D& dist, size_t n, size_t B,
                Stat&& stat, uint64_t seed = lib::seed())
            {
                if (n == 0 || B == 0) throw std::invalid_argument("fit_with: n & B must be > 0");
                return fit_with_impl(dist, n, B, std::forward<Stat>(stat), seed);
            }

            template <class D, typename Stat>
                requires (!lib::is_resampleable<D>)
            typename lib::math::bootstrap<T>::get_all_process
                fit_with_process(const D& dist, size_t n, size_t B, Stat&& stat,
                    uint64_t seed = lib::seed())
            {
                return fit_with(dist, n, B, std::forward<Stat>(stat), seed).process();
            }

            template <lib::is_contiguous_container IN>
            T fit_mean(const IN& x, size_t B, uint64_t seed = lib::seed())
            {
                return fit(x, B, [](std::span<const T> s)
                    {
                        return std::accumulate(s.begin(), s.end(), T(0)) / T(s.size());
                    }, seed).average();
            }
            template <lib::is_contiguous_container IN>
            T fit_variance(const IN& x, size_t B, uint64_t seed = lib::seed())
            {
                return fit(x, B, [](std::span<const T> s)
                    {
                        T m = 0, m2 = 0;
                        for (size_t i = 0; i < s.size(); ++i)
                        {
                            const T d = s[i] - m;
                            m += d / T(i + 1);
                            m2 += d * (s[i] - m);
                        }
                        return m2 / T(s.size() - 1);
                    }, seed).variance();
            }

            std::vector<T> get_all()
            {
                std::lock_guard<std::mutex> pub(publish_mtx_);
                return flat_;
            }
            template <class Out>
                requires lib::is_output_container<Out, std::vector<T>>
            Out get_all_as()
            {
                std::lock_guard<std::mutex> pub(publish_mtx_);
                return Out(flat_.begin(), flat_.end());
            }
            const std::vector<T>& get_all_ref()
            {
                std::lock_guard<std::mutex> pub(publish_mtx_);
                return flat_;
            }
            void release()
            {
                std::lock_guard<std::mutex> pub(publish_mtx_);
                std::vector<T>().swap(flat_);
                std::vector<T>().swap(data_own_);
                data_size_ = 0; rounds_ = 0;
            }

            using Proc = typename lib::math::bootstrap<T>::get_all_process;
            Proc get_all_process()
            {
                std::vector<T> r;
                {
                    std::lock_guard<std::mutex> pub(publish_mtx_);
                    r = flat_;
                }
                if (r.empty()) throw std::runtime_error("bootstrap result is empty");
                lib::math::bootstrap<T> agg(r.size());
                agg.incoming_raw(std::move(r));
                return Proc(agg);
            }

            ~bootstrap() = default;
            bootstrap(const bootstrap&) = delete;
            bootstrap& operator=(const bootstrap&) = delete;

        private:
            template <class D, typename Stat>
                requires std::copy_constructible<std::decay_t<Stat>>
            lib::math::bootstrap<T> fit_with_impl(const D& dist, size_t n, size_t B,
                Stat&& fn, uint64_t seed)
            {
                std::lock_guard<std::mutex> batch(batch_mtx_);
                if (runner_->pool_size() == 0)
                    throw std::runtime_error("thread runner is not started");
                const size_t chunk = CHUNK;
                const size_t W = runner_->pool_size();
                const size_t nblk = (B + chunk - 1) / chunk;
                auto flat = std::make_shared<std::vector<T>>(B, T{});
                auto next = std::make_shared<std::atomic<size_t>>(0);
                auto cb = std::make_shared<stat_callback<T>>(std::forward<Stat>(fn));
                T* const flat_data = flat->data();
                const uint64_t bseed = seed == 0 ? lib::seed() : seed;
                D copy_dist{ dist };
                for (size_t w = 0; w < W; ++w)
                {
                    runner_->submit([flat, next, cb, n, B, bseed, nblk, flat_data, copy_dist, chunk]
                        {
                            lib::math::bootstrap<T> one(chunk);
                            for (;;)
                            {
                                const size_t blk = next->fetch_add(1, std::memory_order_relaxed);
                                if (blk >= nblk) break;
                                const size_t begin = blk * chunk;
                                const size_t cnt = std::min<size_t>(chunk, B - begin);
                                one.reset();
                                for (size_t j = 0; j < cnt; ++j)
                                {
                                    const size_t round = begin + j;
                                    one.rng_reseed(lib::seed_for(bseed, round));
                                    one.incoming(copy_dist, 1, *cb, n);
                                    flat_data[round] = one.get_all()[0];
                                    one.reset();
                                }
                            }
                        }
                    );
                }
                runner_->wait_all();

                std::lock_guard<std::mutex> pub(publish_mtx_);
                flat_ = std::move(*flat);
                // Publish the SAME batch's metadata: channel (b) has no
                // original data view, so data_own_ is genuinely empty here.
                std::vector<T>().swap(data_own_);
                data_size_ = 0;
                fn_ = *cb;
                rounds_ = B;
                base_seed_ = bseed;
                lib::math::bootstrap<T> out(B);
                out.incoming_raw(flat_);
                return out;
            }
        };
    }
}