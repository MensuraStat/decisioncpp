#pragma once

#include <thread>
#include <mutex>
#include <vector>
#include <stdexcept>
#include <cmath>
#include <cstdint>
#include <exception>
#include <span>
#include <atomic>
#include <memory>
#include <algorithm>
#include "normal.h"
#include "normal_model.h"
#include "welford.h"
#include "thread_runner.h"
#include "tools.h"
#include "xoshiro256pp.h"
#include "tile.h"

/// @note get_all_ref() returns a zero-copy borrowed view (std::span<const T>).
///       Valid until the next generate()/generate_into() or destruction.
///       generate() calls are serialized by submit_mtx_, but READING this view
///       concurrently with a generate() still needs caller-side synchronisation.
///       get_result() additionally carries the (μ, σ) used by the last generate(),
///       so pdf/cdf/quantile can be evaluated without re-deriving the distribution.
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
		class normal_distribution
		{
			static constexpr size_t Default_chunk = 4096;

			lib::thread_runner work;
			std::recursive_mutex submit_mtx_;
			std::vector<T> flat_;
			T mean_{};
			T stddev_{};

		public:
			explicit normal_distribution(size_t n = std::thread::hardware_concurrency())
				: work(n == 0 ? 1 : n)
			{
				work.start();
			}

			std::vector<T> generate(T mean, T stddev, size_t total_count,
				uint64_t seed_ = lib::seed(), size_t chunk = Default_chunk)
			{
				if (!(stddev > 0) || !std::isfinite(stddev))
				{
					throw std::invalid_argument("normal stddev must be positive");
				}
				std::lock_guard<std::recursive_mutex> lock(submit_mtx_);
				if (total_count == 0) { flat_.clear(); return {}; }

				flat_.assign(total_count, T{});
				mean_ = mean;
				stddev_ = stddev;
				generate_into(mean, stddev, std::span<T>(flat_), seed_, chunk);
				return flat_;
			}

			std::vector<T> generate(const lib::math::welford<T>& welf, size_t total_count,
				uint64_t seed_ = lib::seed(), size_t chunk = Default_chunk)
			{
				const size_t n = welf.count_result();
				if (n < 2) throw std::invalid_argument("generate(welford): need >= 2 samples");
				const T var_mle = welf.variance_result() * static_cast<T>(n - 1) / static_cast<T>(n);
				return generate(welf.mean_result(), std::sqrt(var_mle), total_count, seed_, chunk);
			}

			template <class Span>
				requires requires(Span s)
			{
				{ s.data() } -> std::convertible_to<T*>;
				{ s.size() } -> std::convertible_to<size_t>;
			}
			void generate_into(T mean, T stddev, Span out,
				uint64_t seed_ = lib::seed(), size_t chunk = Default_chunk)
			{
				if (!(stddev > 0) || !std::isfinite(stddev))
				{
					throw std::invalid_argument("normal stddev must be positive");
				}
				if (chunk == 0)
				{
					throw std::invalid_argument("normal chunk must be > 0");
				}
				const size_t total_count = static_cast<size_t>(out.size());
				if (total_count == 0) { return; }

				std::lock_guard<std::recursive_mutex> submit_lock(submit_mtx_);

				const size_t W0 = work.pool_size();
				if (W0 == 0) { throw std::runtime_error("thread pool is stopped"); }

				const size_t nblk = (total_count + chunk - 1) / chunk;
				const size_t W = std::max<size_t>(1, std::min(W0, nblk));

				T* const out_data = out.data();
				auto next = std::make_shared<std::atomic<size_t>>(0);
				const uint64_t base_seed = seed_ == 0 ? lib::seed() : seed_;
				const size_t total = total_count;
				const size_t ck = chunk;

				for (size_t w = 0; w < W; ++w)
				{
					work.submit([=]
						{
							lib::math::normal_distribution<T> nor(mean, stddev);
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
									out_data[g] = nor.sample(rng);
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
				T mean_, stddev_;
				static constexpr T LOG_SQRT_2PI = static_cast<T>(0.91893853320467274178);
			public:
				result(std::span<const T> s, T mu, T sd)
					: s_(s), mean_(mu), stddev_(sd) {
				}

				T pdf(T x) const { return lib::math::normal_distribution<T>(mean_, stddev_).pdf(x); }
				T cdf(T x) const { return lib::math::normal_distribution<T>(mean_, stddev_).cdf(x); }
				T cdf_complement(T x) const { return lib::math::normal_distribution<T>(mean_, stddev_).cdf_complement(x); }
				T log_pdf(T x) const { return lib::math::normal_distribution<T>(mean_, stddev_).log_pdf(x); }
				T quantile(T p) const { return lib::math::normal_distribution<T>(mean_, stddev_).quantile(p); }
				T get_mean()   const { return mean_; }
				T get_stddev() const { return stddev_; }

				T log_likelihood() const
				{
					if (!(stddev_ > 0) || !std::isfinite(stddev_))
					{
						throw std::logic_error("normal result: not generated by internal generate()");
					}
					const size_t n = s_.size();
					if (n < 2) throw std::invalid_argument("normal result: log_likelihood needs >=2 samples");
					const T inv2v = T(1) / (T(2) * stddev_ * stddev_);
					T ss = 0;
					for (T v : s_) { const T d = v - mean_; ss += d * d; }
					return -static_cast<T>(n) * (std::log(stddev_) + LOG_SQRT_2PI) - ss * inv2v;
				}
				T aic() const { return T(4) - T(2) * log_likelihood(); }   // k=2
				T bic() const
				{
					const size_t n = s_.size();
					if (n < 2) throw std::invalid_argument("normal result: bic needs >=2 samples");
					return T(2) * std::log(static_cast<T>(n)) - T(2) * log_likelihood();
				}
				void score(T& d_mu, T& d_sigma) const
				{
					const size_t n = s_.size();
					if (n == 0) throw std::invalid_argument("normal result: score needs >=1 sample");
					const T v = stddev_ * stddev_;
					T s1 = 0, s2 = 0;
					for (T x : s_) { const T d = x - mean_; s1 += d; s2 += d * d; }
					d_mu = s1 / v;
					d_sigma = s2 / (v * stddev_) - n / stddev_;
				}
				T var_of_mu() const
				{
					if (s_.size() < 2) throw std::invalid_argument("normal result: var_of_mu needs >=2 samples");
					return stddev_ * stddev_ / static_cast<T>(s_.size());
				}
				T std_error_mu() const { return std::sqrt(var_of_mu()); }
				T wald_lo(T z = T(1.96)) const { return mean_ - z * std_error_mu(); }
				T wald_hi(T z = T(1.96)) const { return mean_ + z * std_error_mu(); }
				T rms() const
				{
					if (s_.size() < 2) throw std::invalid_argument("normal result: rms needs >=2 samples");
					lib::math::welford<T> w;
					for (T x : s_) w.incoming(x);
					return std::sqrt(w.variance_result());
				}
				std::span<const T> get_all() const noexcept { return s_; }
				size_t   size()  const noexcept { return s_.size(); }
				bool     empty() const noexcept { return s_.empty(); }
				const T* begin() const noexcept { return s_.data(); }
				const T* end()   const noexcept { return s_.data() + s_.size(); }
				lib::math::normal_distribution<T> distribution() const
				{
					return lib::math::normal_distribution<T>(mean_, stddev_);
				}
				lib::math::normal_distribution<T> fit() const
				{
					lib::math::welford<T> w;
					for (T x : s_) w.incoming(x);
					return lib::math::normal_distribution<T>(w);
				}
			};

			std::span<const T> get_all_ref() const noexcept { return { flat_.data(), flat_.size() }; }
			result get_result() const { return result(get_all_ref(), mean_, stddev_); }

			size_t   size()  const noexcept { return flat_.size(); }
			bool     empty() const noexcept { return flat_.empty(); }
			const T* begin() const noexcept { return flat_.data(); }
			const T* end()   const noexcept { return flat_.data() + flat_.size(); }
			const T& operator[](size_t i) const noexcept { return flat_[i]; }

			~normal_distribution() = default;
			normal_distribution(const normal_distribution&) = delete;
			normal_distribution& operator=(const normal_distribution&) = delete;
		};
	}
}
