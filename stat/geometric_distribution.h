#pragma once

#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>
#include <cstdint>
#include "tools.h"
#include "xoshiro256pp.h"
#include "welford.h"

/// @note Geometric(p) on k = 0,1,2,... (failures before first success).
///   log_pdf(k) = log(p) + k*log1p(-p) ; log_sf(k) = (k+1)*log1p(-p) ;
///   log_cdf(k) = log(-expm1(log_sf(k))) ; cdf = exp(log_cdf).
///   quantile(u) = ceil(log1p(-u)/log1p(-p) - 1) with an inverse-CDF repair
///   loop, u in [0,1); sample(rng) = quantile(uniform01()).
///   aic/bic take params = number of free parameters (default 1 = p), the same
///   slot as normal's `k` / poisson's `params` / exponential's `k`.
///   fit() is the MLE p = 1/(1+mean(k)), via welford online variance.

namespace lib
{
	namespace math
	{
		template <lib::is_float_point T = double>
		class geometric_distribution
		{
			T p_;
			T lp_;
			T lq_;
		public:
			geometric_distribution(T p) : p_(p), lp_(std::log(p)), lq_(std::log1p(-p))
			{
				if (!(p > T(0)) || !(p < T(1)) || !std::isfinite(p))
				{
					throw std::invalid_argument("need finite p in (0,1)");
				}
			}
			T p() const noexcept { return p_; }
			T mean() const noexcept { return ( T(1) - p_) / p_; }
			T var()  const noexcept { return (T(1) - p_) / ( p_ * p_ ); }

			T log_pdf(size_t k) const { return lp_ + static_cast<T>(k) * lq_; }
			T pdf(size_t k) const { return std::exp(log_pdf(k)); }
			T log_sf(size_t k) const { return (static_cast<T>(k) + T(1)) * lq_; }
			T log_cdf(size_t k) const { return std::log(-std::expm1(log_sf(k))); }
			T cdf(size_t k) const { return std::exp(log_cdf(k)); }

			size_t quantile(T u) const
			{
				if (!(u >= T(0)) || !(u < T(1)) || std::isnan(u))
				{
					throw std::invalid_argument("u must be in [0,1)");
				}
				const T t = std::log1p(-u) / lq_;
				if (!std::isfinite(t) || t > static_cast<T>(std::numeric_limits<size_t>::max()))
				{
					throw std::overflow_error("geometric quantile: inverse CDF out of size_t range");
				}
				const T target = std::log1p(-u);
				size_t k = (t > T(1)) ? static_cast<size_t>(std::ceil(t - T(1))) : size_t(0);
				while (k > 0 && log_sf(k - 1) <= target) { --k; }
				while (log_sf(k) > target) { ++k; }
				return k;
			}

			T log_likelihood(const std::vector<std::size_t>& k) const 
			{
				T s = T(0);
				for (auto v : k) { s += log_pdf(v); }
				lib::check_isinf_or_isnan(s); 
				return s;
			}
			T score(const std::vector<std::size_t>& k) const 
			{ 
				T s = T(0);
				for (auto v : k) { s += T(v); }
				return T(k.size()) / p_ - s / (T(1) - p_);
			}
			T aic(const std::vector<std::size_t>& k) const { return T(2) - T(2) * log_likelihood(k); }
			T bic(const std::vector<std::size_t>& k) const 
			{
				if (k.empty()) { throw std::invalid_argument("bic: empty"); }
				return std::log(T(k.size())) - T(2) * log_likelihood(k);
			}

			template <lib::is_unsigned SeedT = std::uint64_t>
			std::size_t sample(lib::gen_xoshiro256pp<SeedT>& rng) const 
			{
				return quantile(static_cast<T>(rng.uniform01())); 
			}
			static geometric_distribution fit(const std::vector<std::size_t>& k)
			{
				if (k.empty()) throw std::invalid_argument("fit: empty");
				lib::math::welford<T> w;
				for (auto v : k) { w.incoming(T(v)); }
				return geometric_distribution(T(1) / (T(1) + w.mean_result()));
			}
		};
	}
}