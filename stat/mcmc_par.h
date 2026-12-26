#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>
#include <span>
#include <cmath>
#include <limits>
#include <mutex>
#include <atomic>
#include <stdexcept>
#include <utility>
#include <algorithm>
#include "tools.h"
#include "xoshiro256pp.h"
#include "thread_runner.h"
#include "mcmc.h"

/// @note mcmc_par -- generic multi-chain executor, the sixth _par engine.
///   Chain j IS the logical block: cj.seed = derive_seed(base_seed, j),
///   claimed by atomic fetch_add, theta_[j] / accept_rate_[j] written by address.
///   W only decides WHICH worker claims a chain, never a chain's seed or contents.
///   => same (base_seed, m, cfg) reproduces the ONE set of diagnostics bit-for-bit
///      for EVERY pool size W. No chunk, no second block semantics, no W in any
///      computation path (the lesson of montecarlofp_par FIX-7).
///   cfg.seed is IGNORED (set to 0 here); base_seed must be explicit and non-zero,
///   otherwise mcmc's ctor would fall back to lib::seed() (clock + thread id + stack).
///   run_chains / run_chains_from fill internal slots and return void: no result
///   struct, no mcmc_result<T>, no per-chain array is ever delivered. mcmc_result<T>
///   is consumed in-place inside the worker (axis(0) + accept_rate only).
///   Derived diagnostics are computed ONCE in consolidate(), BEFORE flattening:
///   rhat from m >= 2 chains (never the fake T(1) of rhat m<2), ess per chain,
///   then ONE chain-major flat theta array for pooled-draw statistics only.
///   mean_mc = mean(exp(theta_i)) pointwise, NEVER exp(mean(theta)) (Jensen);
///   mcse = sqrt(variance(exp theta) / sum_j ess_j), lambda-space REPORT convention
///   (variance uses n-1, ess internally uses n). Degenerate -> +Inf, never fake 0.
///   Statistics layer recognizes only (theta draws, j, m, cfg), not a report object.
///   Exceptions are not swallowed: wait_all() rethrows in submission order.
/// @warning kill() waits for in-flight chains; mcmc::run exposes no stop_token,
///   so there is no cooperative cancellation here.

namespace lib
{
	namespace threadpool
	{
		template <lib::is_float_point T = double>
		class mcmc
		{
		private:
			lib::thread_runner         work;
			std::mutex                 mtx_;

			lib::math::mcmcconfig<T>   cfg_;          // frozen at construction
			std::size_t                m_, W_;
			std::uint64_t              base_seed_;

			// ---- internal slots, never delivered ----
			std::vector<std::vector<T>> theta_;         // m chain slots, indexed by j
			std::vector<T>              flat_;          // chain-major pooled theta
			std::vector<T>              ess_;           // per-chain, order-independent
			std::vector<T>              accept_rate_;
			T                           rhat_, mean_mc_, mcse_;
			bool                        ready_ = false;

			static T inf() { return std::numeric_limits<T>::infinity(); }

		public:
			explicit mcmc(const lib::math::mcmcconfig<T>& cfg,
				std::size_t m, std::size_t W, std::uint64_t base_seed)
				: work(W == 0 ? 1 : W)
				, cfg_(cfg)
				, m_(m), W_(W == 0 ? 1 : W)
				, base_seed_(base_seed)
				, theta_(m), ess_(m, T(0)), accept_rate_(m, T(0))
				, rhat_(T(0)), mean_mc_(inf()), mcse_(inf())
			{
				if (m_ < 2)
				{
					throw std::invalid_argument("mcmc_par: m must be >= 2 (rhat needs >= 2 chains)");
				}
				if (base_seed_ == 0)
				{
					throw std::invalid_argument("mcmc_par: base_seed must be explicit and non-zero");
				}
				cfg_.seed = 0;                    // ignored on purpose
				work.start();
			}

			// ---- execution: one input, internal slots, void ----
			template <class LogPi>
				requires std::copy_constructible<std::decay_t<LogPi>>
			void run_chains(LogPi&& log_pi, const std::vector<T>& x0)
			{
				if (x0.empty())
				{
					throw std::invalid_argument("mcmc_par: x0 must be non-empty");
				}
				std::lock_guard<std::mutex> lock(mtx_);
				std::vector<std::vector<T>> starts(m_, x0);
				run_impl(std::forward<LogPi>(log_pi), starts);
			}

			// different name on purpose: an overload taking vector<vector<T>>
			// makes run_chains(fn, {0}) ambiguous.
			template <class LogPi>
				requires std::copy_constructible<std::decay_t<LogPi>>
			void run_chains_from(LogPi&& log_pi,
				const std::vector<std::vector<T>>& x0s)
			{
				if (x0s.size() != m_)
				{
					throw std::invalid_argument("mcmc_par: x0s.size() must equal m");
				}
				for (const auto& s : x0s)
				{
					if (s.empty())
					{
						throw std::invalid_argument("mcmc_par: every x0 must be non-empty");
					}
				}
				std::lock_guard<std::mutex> lock(mtx_);
				run_impl(std::forward<LogPi>(log_pi), x0s);
			}

			// ---- statistics layer: each query returns a single T ----
			T rhat() const { require_ready(); return rhat_; }

			T ess(std::size_t j) const
			{
				require_ready();
				check_chain(j); 
				return ess_[j];
			}

			T accept_rate(std::size_t j) const
			{
				require_ready();
				check_chain(j); 
				return accept_rate_[j];
			}

			T mean_mc() const { require_ready(); return mean_mc_; }
			T mcse()    const { require_ready(); return mcse_; }

			std::size_t n_chains() const noexcept { return m_; }
			std::size_t n_rows()   const noexcept { return flat_.size(); }

			// ONE flat theta array, chain-major; no chain identity.
			std::vector<T> axis(std::size_t d) const
			{
				require_ready();
				if (d != 0)
				{
					throw std::invalid_argument("mcmc_par: axis(d) needs d == 0 (theta only)");
				}
				return flat_;
			}

			~mcmc() { work.kill(); }

			mcmc(const mcmc&) = delete;
			mcmc& operator=(const mcmc&) = delete;

		private:
			void require_ready() const
			{
				if (!ready_)
				{
					throw std::logic_error("mcmc_par: run_chains() has not been called");
				}
			}
			void check_chain(std::size_t j) const
			{
				if (j >= m_)
				{
					throw std::invalid_argument("mcmc_par: chain index out of range");
				}
			}

			void clear_derived()
			{
				for (auto& v : theta_) { v.clear(); }
				flat_.clear();
				std::fill(ess_.begin(), ess_.end(), T(0));
				std::fill(accept_rate_.begin(), accept_rate_.end(), T(0));
				rhat_ = T(0); mean_mc_ = inf(); mcse_ = inf();
				ready_ = false;
			}

			template <class LogPi>
			void run_impl(LogPi&& log_pi, const std::vector<std::vector<T>>& starts)
			{
				clear_derived();                    // par can be re-run; poisson cannot
				std::decay_t<LogPi> fn(std::forward<LogPi>(log_pi));
				std::atomic<std::size_t> next{ 0 };

				for (std::size_t i = 0; i < W_; ++i)
				{
					work.submit([&, fn]() mutable
						{
							for (;;)
							{
								const std::size_t j = next.fetch_add(1);
								if (j >= m_) { break; }
								auto cj = cfg_;
								cj.seed = lib::derive_seed(base_seed_,
									static_cast<std::uint64_t>(j));
								lib::math::mcmc<T> ke(cj);
								auto r = ke.run(fn, starts[j]);  // engine result consumed IN PLACE
								theta_[j] = r.axis(0);
								accept_rate_[j] = r.accept_rate;
							}
						}
					);
				}
				work.wait_all();                     // rethrows in submission order
				consolidate();
			}

			void consolidate()
			{
				// rhat from m >= 2 chains, BEFORE any flattening.
				rhat_ = lib::math::rhat<T>(
					std::span<const std::vector<T>>(theta_.data(), theta_.size()));

				std::size_t total = 0;
				for (const auto& v : theta_) { total += v.size(); }
				flat_.reserve(total);
				std::vector<T> lam; lam.reserve(total);
				T ess_sum = T(0);

				for (std::size_t j = 0; j < m_; ++j)
				{
					const std::span<const T> s(theta_[j].data(), theta_[j].size());
					ess_[j] = lib::math::ess<T>(s);       // one O(n^2) pass per chain
					ess_sum += ess_[j];
					flat_.insert(flat_.end(), theta_[j].begin(), theta_[j].end());
					for (T v : theta_[j]) { lam.push_back(std::exp(v)); }
				}

				const std::span<const T> sl(lam.data(), lam.size());
				mean_mc_ = lam.empty() ? inf() : lib::math::mean<T>(sl);
				mcse_ = (ess_sum > T(0) && !lam.empty())
					? std::sqrt(lib::math::variance<T>(sl) / ess_sum) : inf();
				ready_ = true;
			}
		};
	}
}
