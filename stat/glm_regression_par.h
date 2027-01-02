#pragma once

#include <thread>
#include <cstddef>
#include <vector>
#include <mutex>
#include <cstdint>
#include <span>
#include <limits>
#include <atomic>
#include <memory>
#include <algorithm>
#include <stdexcept>
#include "tools.h"
#include "matrix.h"
#include "thread_runner.h"
#include "glm_regression.h"
#include "xoshiro256pp.h"
#include "tile.h"

/// glm_regression_par.h -- parallel row-bootstrap GLM (gaussian / binomial / poisson)
///
/// @note Layout mirrors linear_regression_par.h; the nested result mirrors
///   math::regression_bootstrap::coeff_result field-for-field (beta_hat / sd /
///   mcse / bias / ci / basic_ci / replicates / failed). Differences from the
///   OLS result: there is no weight vector and no ridge lambda; GLM has no
///   score() at the math layer; log_likelihood / aic / bic are ARGUMENT-FREE
///   (they read the deviance held in the fitted parameter), and there is an
///   extra pseudo_r2(). `se` is an alias of sd, never sd/sqrt(B).
///
/// @note Replicate failure is stricter than OLS: a bootstrap sample can make
///   IRLS separate or not converge, so a replicate is NaN when the fit threw,
///   separated, or returned non-finite beta. `failed()` counts NaN COEFFICIENT
///   slots (failed_rows * p), and sd/mcse/ci/bias are computed on the VALID
///   subset -- use valid_count(j) / B_valid, never the passed-in B.
///
/// @note Ownership: get_all_ref() borrows flat_ (valid until next run()).
///   get_result() returns a SELF-OWNING snapshot (copies flat_, holds shared
///   ownership of X/y), so a result may outlive the executor.

namespace lib
{
	namespace threadpool
	{
		template <lib::is_float_point T = double>
		class glm_regression
		{
			using math_model = lib::math::glm_regression<T>;
			typename math_model::parameter param_;
		public:
			using parameter = typename math_model::parameter;
			using glm_kind = lib::math::glm_kind;
		private:
			std::mutex submit_mtx_;
			std::vector<T> flat_;                       // B x p, row-major（只装 beta）
			std::shared_ptr<const lib::math::matrix<T>> X_;
			std::shared_ptr<const std::vector<T>> y_;
			parameter full_;    
			glm_kind kind_{ glm_kind::gaussian };
			T tol_{ T(1e-8) }, alpha_{ T(0.05) };
			bool has_intercept_{ true };
			std::size_t max_iter_{ 100 };
			std::size_t B_{ 0 }, p_{ 0 };
			uint64_t seed_{ 0 };

			static void check_args(const lib::math::matrix<T>& X,
				const std::vector<T>& y, std::size_t B)
			{
				if (X.rows() == 0 || X.cols() == 0 || B == 0)
				{
					throw std::invalid_argument("glm_regression: empty input");
				}
				if (y.size() != X.rows())
				{
					throw std::invalid_argument("glm_regression: y size mismatch");
				}
			}
			static std::size_t chunk_for(std::size_t n, std::size_t p)
			{
				std::size_t c = 65536 / (n > 0 ? n : 1);
				if (c < 1) c = 1;
				if (c > 4096) c = 4096;
				(void)p;
				return c;
			}
			lib::thread_runner work;
		public:
			explicit glm_regression(std::size_t n = std::thread::hardware_concurrency())
				: work(n == 0 ? 1 : n)
			{
				work.start();
			}

			parameter fit(const lib::math::matrix<T>& X, const std::vector<T>& y,
				glm_kind kind, bool has_intercept = true,
				T tol = T(1e-8), std::size_t max_iter = 100) const
			{
				return math_model::fit(X, y, kind, has_intercept, tol, max_iter);
			}

			std::vector<T> run(const lib::math::matrix<T>& X, const std::vector<T>& y,
				std::size_t B, glm_kind kind, uint64_t seed = lib::seed(),
				T tol = T(1e-8), T alpha = T(0.05),
				bool has_intercept = true, std::size_t max_iter = 100)
			{
				check_args(X, y, B);
				const std::size_t nrows = X.rows(), p = X.cols();
				std::lock_guard<std::mutex> lock(submit_mtx_);
				const std::size_t work_size = work.pool_size();
				if (work_size == 0) throw std::runtime_error("thread pool is stopped");
				const std::size_t chunk = chunk_for(nrows, p);
				const std::size_t nblk = (B + chunk - 1) / chunk;
				const std::size_t W = std::max<std::size_t>(1, std::min(work_size, nblk));

				full_ = math_model::fit(X, y, kind, has_intercept, tol, max_iter);
				auto Xc = std::make_shared<const lib::math::matrix<T>>(X);
				auto yc = std::make_shared<const std::vector<T>>(y);
				X_ = Xc; y_ = yc;
				kind_ = kind; tol_ = tol; alpha_ = alpha;
				has_intercept_ = has_intercept; max_iter_ = max_iter;
				B_ = B; p_ = p; seed_ = seed;

				const uint64_t base = seed == 0 ? lib::seed() : seed;
				auto next = std::make_shared<std::atomic<std::size_t>>(0);
				auto out_buf = std::make_shared<std::vector<T>>(
					B * p, std::numeric_limits<T>::quiet_NaN());
				const std::size_t ncols = p, Bv = B, ck = chunk, nb = nblk;
				const glm_kind kd = kind;
				const T tl = tol;
				const std::size_t mi = max_iter;
				const bool hi = has_intercept;

				for (std::size_t i = 0; i < W; ++i)
				{
					work.submit([Xc, yc, next, out_buf,
						nrows, ncols, Bv, ck, nb, base, kd, tl, mi, hi]
						{
							T* const out = out_buf->data();
							std::vector<std::size_t> idx(nrows);
							for (;;)
							{
								const std::size_t blk = next->fetch_add(1, std::memory_order_relaxed);
								if (blk >= nb) break;
								const std::size_t begin = blk * ck;
								const std::size_t cnt = std::min(ck, Bv - begin);
								for (std::size_t b = 0; b < cnt; ++b)
								{
									auto rng = lib::spawn(base, begin + b);
									T* const dst = out + (begin + b) * ncols;
									try
									{
										for (std::size_t k = 0; k < nrows; ++k)
											idx[k] = static_cast<std::size_t>(
												lib::mulhi64(rng.get_number(),
													static_cast<uint64_t>(nrows)));
										lib::math::matrix<T> Xb(nrows, ncols);
										std::vector<T> yb(nrows);
										for (std::size_t k = 0; k < nrows; ++k)
										{
											yb[k] = (*yc)[idx[k]];
											for (std::size_t j = 0; j < ncols; ++j)
												Xb(k, j) = (*Xc)(idx[k], j);
										}
										const auto r = math_model::fit(Xb, yb, kd, hi, tl, mi);
										bool ok = r.beta.size() == ncols && !r.separated;
										for (std::size_t j = 0; ok && j < ncols; ++j)
											ok = std::isfinite(r.beta[j]);
										for (std::size_t j = 0; j < ncols; ++j)
											dst[j] = ok ? r.beta[j]
											: std::numeric_limits<T>::quiet_NaN();
									}
									catch (...)
									{
										for (std::size_t j = 0; j < ncols; ++j)
											dst[j] = std::numeric_limits<T>::quiet_NaN();
									}
								}
							}
						}
					);
				}
				work.wait_all();
				flat_ = std::move(*out_buf);
				return flat_;
			}

			std::vector<T> generate(const lib::math::matrix<T>& X, const std::vector<T>& y,
				std::size_t B, glm_kind kind, uint64_t seed = lib::seed(),
				T tol = T(1e-8), T alpha = T(0.05),
				bool has_intercept = true, std::size_t max_iter = 100)
			{
				return run(X, y, B, kind, seed, tol, alpha, has_intercept, max_iter);
			}

			template <class Span>
				requires requires(Span s)
			{
				{ s.data() } -> std::convertible_to<T*>;
				{ s.size() } -> std::convertible_to<std::size_t>;
			}
			void fit_bootstrap(const lib::math::matrix<T>& X, const std::vector<T>& y,
				Span out, glm_kind kind, uint64_t seed = lib::seed(),
				T tol = T(1e-8), T alpha = T(0.05),
				bool has_intercept = true, std::size_t max_iter = 100)
			{
				const std::size_t p = X.cols();
				if (p == 0 || out.size() % p != 0)
					throw std::invalid_argument("fit_bootstrap: out.size() must be a multiple of p");
				auto v = run(X, y, out.size() / p, kind, seed, tol, alpha, has_intercept, max_iter);
				std::copy(v.begin(), v.end(), out.data());
			}

			// 全样本完整拟合的快照（run 之后可用）
			const parameter& full() const noexcept { return full_; }

			std::span<const T> get_all_ref() const noexcept
			{
				return std::span<const T>(flat_.data(), flat_.size());
			}

			// ============================================================
			//  result: mirrors math::regression_bootstrap::coeff_result
			//  Self-owning: holds a snapshot of flat_ + shared X/y, so it
			//  outlives the executor. Statistics are computed on the VALID
			//  (non-NaN) subset of each coefficient column.
			// ============================================================
			class result
			{
				std::shared_ptr<const std::vector<T>> flat_own_;  // owns B x p snapshot
				std::span<const T> s_;                            // view into *flat_own_
				std::shared_ptr<const lib::math::matrix<T>> X_;
				std::shared_ptr<const std::vector<T>> y_;
				math_model model_;                                // built from COMPLETE fit
				parameter full_;
				T alpha_;
				std::size_t B_, p_;

				static T quantile(const std::vector<T>& s, T q)
				{
					if (s.empty()) return std::numeric_limits<T>::quiet_NaN();
					if (std::isnan(q)) return std::numeric_limits<T>::quiet_NaN();
					q = std::clamp(q, T(0), T(1));
					const T idx = q * T(s.size() - 1);
					const std::size_t i = static_cast<std::size_t>(idx);
					if (i >= s.size() - 1) return s.back();
					const T f = idx - T(i);
					return s[i] * (T(1) - f) + s[i + 1] * f;
				}

				// non-NaN draws of coefficient j
				std::vector<T> clean(std::size_t j) const
				{
					std::vector<T> v;
					v.reserve(B_);
					for (std::size_t b = 0; b < B_; ++b)
					{
						const T x = s_[b * p_ + j];
						if (std::isfinite(x)) v.push_back(x);
					}
					return v;
				}
				std::size_t valid_count(std::size_t j) const
				{
					std::size_t k = 0;
					for (std::size_t b = 0; b < B_; ++b)
						if (std::isfinite(s_[b * p_ + j])) ++k;
					return k;
				}

			public:
				result(std::shared_ptr<const std::vector<T>> snap,
					std::shared_ptr<const lib::math::matrix<T>> X,
					std::shared_ptr<const std::vector<T>> y,
					parameter full, T alpha, std::size_t B, std::size_t p)
					: flat_own_(std::move(snap))
					, s_(flat_own_ ? flat_own_->data() : nullptr, flat_own_ ? flat_own_->size() : 0)
					, X_(std::move(X)), y_(std::move(y))
					, model_(full)
					, full_(std::move(full))
					, alpha_(alpha), B_(B), p_(p) {
				}

				// ---- beta ----
				const std::vector<T>& beta()     const noexcept { return full_.beta; }
				const std::vector<T>& beta_hat() const noexcept { return full_.beta; }
				T beta(std::size_t j) const { return full_.beta.at(j); }
				std::size_t B() const noexcept { return B_; }
				std::size_t p() const noexcept { return p_; }
				T alpha() const noexcept { return alpha_; }

				// ---- replicates (raw, NaN included), column-major like coeff_result ----
				std::vector<T> replicates(std::size_t j) const
				{
					std::vector<T> v(B_);
					for (std::size_t b = 0; b < B_; ++b) v[b] = s_[b * p_ + j];
					return v;
				}
				std::vector<std::vector<T>> replicates() const
				{
					std::vector<std::vector<T>> out(p_);
					for (std::size_t j = 0; j < p_; ++j) out[j] = replicates(j);
					return out;
				}
				// failed = number of NaN COEFFICIENT slots (failed_rows * p)
				std::size_t failed() const noexcept
				{
					std::size_t k = 0;
					for (std::size_t i = 0; i < s_.size(); ++i)
						if (!std::isfinite(s_[i])) ++k;
					return k;
				}
				// valid draws per coefficient (B_valid), for reporting honestly
				std::vector<std::size_t> valid_count() const
				{
					std::vector<std::size_t> out(p_);
					for (std::size_t j = 0; j < p_; ++j) out[j] = valid_count(j);
					return out;
				}

				// ---- uncertainty (computed on valid subset) ----
				std::vector<T> sd() const                          // sd(beta*)
				{
					std::vector<T> out(p_, std::numeric_limits<T>::quiet_NaN());
					for (std::size_t j = 0; j < p_; ++j)
					{
						const auto v = clean(j);
						if (v.size() < 2) continue;
						T m = T(0), m2 = T(0);
						for (std::size_t i = 0; i < v.size(); ++i)
						{
							const T d = v[i] - m;
							m += d / T(i + 1);
							m2 += d * (v[i] - m);
						}
						out[j] = std::sqrt(m2 / T(v.size() - 1));
					}
					return out;
				}
				std::vector<T> se() const { return sd(); }         // alias, never sd/sqrt(B)
				std::vector<T> mcse() const                        // sd/sqrt(B_valid)
				{
					std::vector<T> out = sd();
					for (std::size_t j = 0; j < p_; ++j)
					{
						if (std::isfinite(out[j]))
							out[j] /= std::sqrt(T(valid_count(j)));
					}
					return out;
				}
				std::vector<T> bias() const
				{
					std::vector<T> out(p_, std::numeric_limits<T>::quiet_NaN());
					for (std::size_t j = 0; j < p_; ++j)
					{
						const auto v = clean(j);
						if (v.empty()) continue;
						T sum = T(0);
						for (T x : v) sum += x;
						out[j] = sum / T(v.size()) - full_.beta[j];
					}
					return out;
				}
				std::vector<std::pair<T, T>> ci() const 
				{
					std::vector<std::pair<T, T>> out(p_);
					for (std::size_t j = 0; j < p_; ++j)
					{
						auto v = clean(j);
						if (v.size() < 2)
						{
							const T nan = std::numeric_limits<T>::quiet_NaN();
							out[j] = { nan, nan };
							continue;
						}
						std::sort(v.begin(), v.end());
						out[j] = { quantile(v, alpha_ / T(2)), quantile(v, T(1) - alpha_ / T(2)) };
					}
					return out;
				}
				std::vector<std::pair<T, T>> basic_ci() const  
				{
					auto c = ci();
					for (std::size_t j = 0; j < p_; ++j)
					{
						if (std::isfinite(c[j].first))
						{
							c[j] = { T(2) * full_.beta[j] - c[j].second,
									 T(2) * full_.beta[j] - c[j].first };
						}
					}
					return c;
				}
				const math_model& model() const noexcept { return model_; }
				parameter fit() const { return full_; }
				std::vector<T> predict(const lib::math::matrix<T>& X) const { return model_.predict(X); }
				std::vector<T> predict_response(const lib::math::matrix<T>& X) const { return model_.predict_response(X); }
				T log_likelihood() const { return model_.log_likelihood(); }
				T aic()  const { return model_.aic(); }
				T bic()  const { return model_.bic(); }
				T pseudo_r2() const { return model_.pseudo_r2(); }

				std::span<const T> get_all() const noexcept { return s_; }
				std::size_t size() const noexcept { return s_.size(); }
				bool empty() const noexcept { return s_.empty(); }
				const T* begin() const noexcept { return s_.data(); }
				const T* end()   const noexcept { return s_.data() + s_.size(); }
			};
			result get_result() const
			{
				if (B_ == 0 || !X_ || !y_)
					throw std::logic_error("glm_regression: get_result() before run()");
				auto snap = std::make_shared<const std::vector<T>>(flat_);
				return result(snap, X_, y_, full_, alpha_, B_, p_);
			}

			~glm_regression() = default;
			glm_regression(const glm_regression&) = delete;
			glm_regression& operator=(const glm_regression&) = delete;
		};
	}
}
