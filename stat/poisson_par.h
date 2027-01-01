#pragma once

#include <thread>
#include <vector>
#include <queue>
#include <mutex>
#include <cmath>
#include <exception>
#include <cstdint>
#include <span>
#include <atomic>
#include <memory>
#include <algorithm>
#include "poisson.h"
#include "thread_runner.h"
#include "poisson_model.h"
#include "tools.h"
#include "xoshiro256pp.h"
#include "tile.h"

/// @note get_all_ref() returns a zero-copy borrowed view (std::span<const T>) of the internal cache.
///       Validity: until the next generate(), a submit() targeting the internal  
///        flat_, or object destruction.
///       generate()/submit() are serialized by submit_mtx_, but READING this view
///       get_result() carries the λ that produced the CURRENT flat_; it throws
///       logic_error if λ and flat_ come from different calls, so pdf/cdf/
///       log_pdf always see a consistent pair.
///       concurrently with them still needs caller-side synchronisation.
/// @note Ownership & lifetime:
///       - generate(λ, n)        owns its samples in flat_; get_all_ref()/get_result() are valid.
///       - submit(λ, external)   writes the CALLER's memory; samples are NOT owned by this object.
///                               get_all_ref() still refers to flat_ (last generate), NOT to `external`.
///                               To inspect submit() output, build a result over the caller's span.
/// @note Contract:
///       - submit(λ, external) updates λ but does NOT change flat_.
///         get_result() then THROWS logic_error (λ / flat_ mismatch);
///         pair_result(λ) is the explicit opt-in to pair a chosen λ with flat_.
///       - Pure submit (never called generate): flat_ is empty and
///         get_result() throws logic_error. Use
///         lib::math::poisson_distribution<T>(λ) directly, or call generate().
///
///  @note Reproducibility contract (parallel, tiled):
///       Sample i (GLOBAL index) uses lib::spawn(seed, i) = gen_xoshiro256pp seeded
///       by lib::seed_for(seed, i) = derive_seed(seed, i) = seed ^ mix64(i+1),
///       resolved from tile.h; each sample is one independent stream, never a
///       slice of one block stream. REPRODUCTION KEY = (seed, total_count):
///       neither chunk nor W nor which worker claims a block is part of it --
///       chunk / nblk / fetch_add only decide how indices are sliced and claimed,
///       out_data[begin + k] is written at the GLOBAL index, and tile derive_seed
///       never returns 0, so no fresh-stream fallback can fire mid-run.
///       Same (seed, total_count) reproduces bit-for-bit for EVERY pool size W.

namespace lib
{
	namespace threadpool
	{
		template <lib::is_float_point T = double>
		class poisson_distribution
		{
			static constexpr size_t Default_chunk = 4096;

			lib::thread_runner work;
			std::recursive_mutex submit_mtx_;
			std::vector<T> flat_;
			T lambda_{};
			T flat_lambda_{};        // lambda that produced the CURRENT flat_
			bool flat_owned_{ false }; // flat_ was filled by generate()/internal submit

			static void check_lambda(T lambda)
			{
				if (!(lambda > T(0)) || !std::isfinite(lambda))
				{
					throw std::invalid_argument("poisson lambda must be finite and positive");
				}
			}
		public:
			explicit poisson_distribution(size_t n = std::thread::hardware_concurrency())
				: work(n == 0 ? 1 : n)
			{
				work.start();
			}

			std::vector<T> generate(T lambda, size_t total_count,
				uint64_t seed_ = lib::seed(), size_t chunk = Default_chunk)
			{
				check_lambda(lambda);
				std::lock_guard<std::recursive_mutex> lock(submit_mtx_);
				if (total_count == 0) { flat_.clear(); return {}; }

				flat_.assign(total_count, T{});
				lambda_ = lambda;
				flat_lambda_ = lambda;
				flat_owned_ = true;
				submit(lambda, std::span<T>(flat_), seed_, chunk);
				return flat_;
			}

			template <class Span>
				requires requires(Span s) 
			{
					{ s.data() } -> std::convertible_to<T*>;
					{ s.size() } -> std::convertible_to<size_t>;
			}
			void submit(T lambda, Span out, uint64_t seed_ = lib::seed(),
				size_t chunk = Default_chunk)
			{
				check_lambda(lambda);
				if (chunk == 0)
				{
					throw std::invalid_argument("poisson chunk must be > 0");
				}
				const size_t total_count = static_cast<size_t>(out.size());
				if (total_count == 0) { return; }

				std::lock_guard<std::recursive_mutex> sl(submit_mtx_);
				const size_t W0 = work.pool_size();
				if (W0 == 0) { throw std::runtime_error("thread pool is stopped"); }

				const size_t nblk = (total_count + chunk - 1) / chunk;
				const size_t W = std::max<size_t>(1, std::min(W0, nblk));

				T* const out_data = out.data();
				lambda_ = lambda;
				if (out_data == flat_.data() && total_count == flat_.size())
			        { flat_lambda_ = lambda; flat_owned_ = true; }
				auto next = std::make_shared<std::atomic<size_t>>(0);
				const uint64_t base_seed = seed_ == 0 ? lib::seed() : seed_;
				const size_t total = total_count;
				const size_t ck = chunk;

				for (size_t w = 0; w < W; ++w)
				{
					work.submit([=]
						{
							lib::math::poisson_distribution<T> pois(lambda);
							for (;;)
							{
								const size_t blk = next->fetch_add(1, std::memory_order_relaxed);
								if (blk >= nblk) { break; }
								const size_t begin = blk * ck;
								const size_t cnt = std::min(ck, total - begin);

								for (size_t k = 0; k < cnt; ++k)
								{
									const size_t g = begin + k;
									auto rng = lib::spawn(base_seed, g);
									out_data[g] = static_cast<T>(pois.sample(rng));
								}
							}
						}
					);
				}
				work.wait_all();
			}

			class result
			{
				std::span<const T> s_;
				lib::math::poisson_distribution<T> dist_;
				T lambda_;
			public:
				result(std::span<const T> s, T lam) : s_(s), dist_(lam), lambda_(lam) {}

				T pmf(size_t k) const { return dist_.pmf(k); }
				T cdf(size_t k) const { return dist_.cdf(k); }
				T log_pdf(size_t k) const { return dist_.log_pdf(k); }
				T log_cdf(size_t k) const { return dist_.log_cdf(k); }
				T log_sf(size_t k) const { return dist_.log_sf(k); }
				T lambda() const noexcept { return lambda_; }

				std::vector<size_t> counts() const
				{
					std::vector<size_t> v; v.reserve(s_.size());
					for (T x : s_) v.push_back(static_cast<size_t>(x));
					return v;
				}
				T log_likelihood() const { return dist_.log_likelihood(counts()); }
				T score()          const { return dist_.score(counts()); }
				T score_log_lambda() const { return dist_.score_log_lambda(counts()); }
				T aic(size_t params = 1) const { return dist_.aic(counts(), params); }
				T bic(size_t params = 1) const { return dist_.bic(counts(), s_.size(), params); }

				lib::math::poisson_model<T> model() const
				{
					lib::math::poisson_model<T> m;
					std::vector<T> x(s_.begin(), s_.end());
					m.fit(x);
					return m;
				}
				std::span<const T> get_all_ref() const noexcept { return s_; }
				size_t   size()  const noexcept { return s_.size(); }
				bool     empty() const noexcept { return s_.empty(); }
				const T* begin() const noexcept { return s_.data(); }
				const T* end()   const noexcept { return s_.data() + s_.size(); }
			};

			std::span<const T> get_all_ref() const noexcept
			{
				return std::span<const T>(flat_);
			}
			result get_result() const
			{
				if (!flat_owned_ || flat_.empty())
	                { throw std::logic_error("poisson_par: get_result() has no internally generated flat_"); }
				if (lambda_ != flat_lambda_)
			    {
					throw std::logic_error("poisson_par: get_result() would pair flat_ of a different lambda with lambda_; use pair_result(lambda) explicitly");
				}
				return result(std::span<const T>(flat_), lambda_);
			}
			// Explicit escape hatch for the documented "knowingly pair a new lambda
			// with the old flat_" case; opt-in, never silent.
			result pair_result(T lambda) const
			   { return result(std::span<const T>(flat_), lambda); }
			size_t   size()  const noexcept { return flat_.size(); }
			bool     empty() const noexcept { return flat_.empty(); }
			const T* begin() const noexcept { return flat_.data(); }
			const T* end()   const noexcept { return flat_.data() + flat_.size(); }
			const T& operator[](size_t i) const noexcept { return flat_[i]; }

			~poisson_distribution() { work.kill(); }
			poisson_distribution(const poisson_distribution&) = delete;
			poisson_distribution& operator=(const poisson_distribution&) = delete;
		};
	}
}