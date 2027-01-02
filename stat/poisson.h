#pragma once

#include <cstdint>
#include <cmath>
#include <stdexcept>
#include <vector>
#include <limits>
#include "tools.h"
#include "welford.h"
#include "xoshiro256pp.h"

/// @note  Poisson: P(X=k) = exp(k·lnλ − λ − lnΓ(k+1)),  F(k)=Σ_{i≤k}P(X=i)
///        λ = rate·time_window        (from_rate)
///        λ = mean(welford)           (from_welford / poisson_model)
///        λ <  10 : Knuth product method. L=e^(−λ); p←p·U; stop when p≤L, return k−1
///        λ ≥ 10 : Ahrens–Dieter exponential jump. s←s−ln(U); stop when s>λ, return k−1
///        Both methods share the same distribution: E = Var = λ;
///          the threshold is fixed during construction, and samples are assigned only once.
///        Contract: uniform01() ∈ [0,1) — 2^53 equally-spaced grid points, includes 0
///          (probability 2^-53), excludes 1; both methods share this.
///        The rng overload maps a 0 draw to numeric_limits<T>::min() so log(U) stays finite;
///          callers using the templated sample(Uniform01) entry must handle u=0 themselves.
///        The statistics layer (log_likelihood / score / aic / bic) only recognizes (λ, n, k), not the fitted state./

namespace lib
{
	namespace math
	{
		template <lib::is_float_point T = double>
		class poisson_distribution
		{
		private:
			T lambda;
			T log_lambda;
			T exp_minus_lambda;
			enum class algo { knuth, ahrens_dieter };
			algo algori;

			template <class Uniform01>
			size_t sample_knuth(Uniform01 uniform01) const
			{
				T p = T(1);
				size_t k = 0;
				do { p *= uniform01(); ++k; } while (p > exp_minus_lambda);
				return k - 1;                 // k≥1
			}

			template <class Uniform01>
			size_t sample_ahrens_dieter(Uniform01 uniform01) const
			{
				T s = T(0);
				size_t k = 0;
				do { s -= std::log(uniform01()); ++k; } while (s <= lambda);
				return k - 1;                // k≥1
			}

		public:
			explicit poisson_distribution(T lambda_)
				: lambda(lambda_)
				, log_lambda(std::log(lambda_))
				, exp_minus_lambda(std::exp(-lambda_))
				, algori(lambda_ < T(10) ? algo::knuth : algo::ahrens_dieter)
			{
				if (!(lambda > T(0)) || !std::isfinite(lambda))
				{
					throw std::invalid_argument("lambda must be finite and positive");
				}
			}

			static poisson_distribution from_rate(T rate, T time_window)
			{
				if (!(rate > T(0)) || !(time_window > T(0)))
				{
					throw std::invalid_argument("rate and time_window must be positive");
				}
				return poisson_distribution(rate * time_window);
			}

			static poisson_distribution from_welford(const lib::math::welford<T>& welf)
			{
				return poisson_distribution(welf.mean_result());
			}

			template <class Uniform01>
			size_t sample(Uniform01 uniform01) const
			{
				switch (algori)
				{
				case algo::knuth: { return sample_knuth(uniform01); }
				case algo::ahrens_dieter: { return sample_ahrens_dieter(uniform01); }
				}
				return 0;
			}

			template <lib::is_unsigned SeedT = uint64_t>
			size_t sample(lib::gen_xoshiro256pp<SeedT>& xos) const
			{
				return sample([&xos]() -> T
					{
						const T u = static_cast<T>(xos.uniform01());
						return u > T(0) ? u : std::numeric_limits<T>::min();
					});
			}

			T log_pdf(size_t k) const
			{   // k=0 → 0·lnλ − λ − lnΓ(1) = −λ
				return static_cast<T>(k) * log_lambda - lambda
					- std::lgamma(static_cast<T>(k + 1));
			}

			T pmf(size_t k) const
			{
				return std::exp(log_pdf(k));
			}

			T log_cdf(size_t k) const
			{
				if (static_cast<T>(k) >= lambda)
				{
					const T lsf = log_sf(k);
					if (lsf >= T(0)) return -std::numeric_limits<T>::infinity();
					// log(1-sf) via log1p(-exp(lsf)): log(-expm1(lsf)) loses all
					// information when lsf is very negative (expm1 -> -1, log -> 0).
					return lsf > T(-0.5)
						 ? std::log(-std::expm1(lsf))
						 : std::log1p(-std::exp(lsf));
				}

				T mx = log_pdf(0);
				for (size_t i = 1; i <= k; ++i)
				{
					const T v = log_pdf(i);
					if (v > mx) { mx = v; }
				}
				T s = T(0);
				for (size_t i = 0; i <= k; ++i)
				{
					s += std::exp(log_pdf(i) - mx);
				}
				return mx + std::log(s);
			}
			T log_sf(size_t k) const
			{
				if (k == std::numeric_limits<size_t>::max())
					return -std::numeric_limits<T>::infinity();
				if (static_cast<T>(k) < lambda) {
					const T lcdf = log_cdf(k);
					if (lcdf >= T(0)) return -std::numeric_limits<T>::infinity();
					// log(1-cdf) = log1p(-exp(lcdf)); keeps the -exp(lcdf) term
					// instead of rounding 1-exp(lcdf) to 1 in the far lower tail.
					return std::log1p(-std::exp(lcdf));
				}
				const size_t start = k + 1;
				size_t max_idx = start;
				const T log_pmax = log_pdf(max_idx);
				T s = T(1);
				T r = T(1);
				const T tiny = std::numeric_limits<T>::min();
				for (size_t i = max_idx; i != std::numeric_limits<size_t>::max(); )
				{
					++i;
					r *= lambda / static_cast<T>(i);
					if (r <= tiny) { break; }
					s += r;
				}
				return log_pmax + std::log(s);
			}

			T cdf(size_t k) const
			{
				// cdf(k) = 1 - P(X > k) = 1 - exp(log_sf(k))
				const T v = -std::expm1(log_sf(k));
				return v < T(0) ? T(0) : (v > T(1) ? T(1) : v);
			}

			T log_likelihood(const std::vector<size_t>& k) const
			{
				T s = T(0);
				for (size_t v : k) { s += log_pdf(v); }
				return s;
			}

			T score(const std::vector<size_t>& k) const
			{
				T s = T(0);
				for (size_t v : k) { s += static_cast<T>(v); }
				const T n = static_cast<T>(k.size());
				return s / lambda - n;
			}

			T score_log_lambda(const std::vector<size_t>& k) const
			{
				return lambda * score(k);
			}

			T aic(const std::vector<size_t>& k, size_t params = 1) const
			{
				return T(2) * static_cast<T>(params) - T(2) * log_likelihood(k);
			}

			T bic(const std::vector<size_t>& k, size_t n, size_t params = 1) const
			{
				if (n == 0 || n != k.size())
				{
					throw std::invalid_argument("bic: n must equal k.size() and be > 0");
				}
				return std::log(static_cast<T>(n)) * static_cast<T>(params)
					- T(2) * log_likelihood(k);
			}
		};
	}
}