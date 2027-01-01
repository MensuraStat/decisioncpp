#pragma once

#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>
#include "tools.h"
#include "xoshiro256pp.h"
#include "welford.h"

/// @note Exponential(rate lambda), support x >= 0.
///   log_pdf = log(lambda) - lambda*x ; log_cdf = log(-expm1(-lambda*x)) ;
///   log_sf  = -lambda*x ; quantile = -log1p(-q)/lambda ; E = sd = 1/lambda.
///   aic/bic take k = number of free parameters (default 1 = lambda), the same
///   slot as normal's `k` and poisson's `params`.
///   sample uses the inverse CDF with u = 1 - uniform01(). BOTH endpoints are
///   REJECTED and redrawn: u == 1 gives -log(1) = -0.0, u == 0 gives +Inf
///   (reachable for T=float when the cast rounds uniform01() to 1). Redrawing
///   instead of returning a fabricated 0 keeps the distribution free of atoms.
///   fit() is the MLE lambda = 1/mean(x), via welford online variance.

namespace lib
{
	namespace math
	{
		template <lib::is_float_point T = double>
		class exponential_distribution
		{
			T lambda_;
			T log_lamdba_;

			static T ninf() { return -std::numeric_limits<T>::infinity(); }
		public:
			explicit exponential_distribution(T lambda) : lambda_(lambda), log_lamdba_(std::log(lambda))
			{
				if(!(lambda_ > 0) ||! std::isfinite(lambda_) || ! std::isfinite(log_lamdba_))
				   { throw  std::invalid_argument("lambda must be finite and positive");}
			}

			T lambda() const noexcept { return lambda_; }
			T mean() const noexcept { return T(1) / lambda_; }
			T var()  const noexcept { return T(1) / (lambda_ * lambda_); }
			T sd()   const noexcept { return T(1) / lambda_; }
			T median() const noexcept { return std::log(T(2)) / lambda_; }

			T log_pdf(T x) const { if (x < T(0)) return ninf(); return log_lamdba_ - lambda_ * x; }
			T pdf(T x)     const { return std::exp(log_pdf(x)); }
			T log_cdf(T x) const { if (!(x > T(0))) return ninf(); return std::log(-std::expm1(-lambda_ * x)); }
			T cdf(T x) const { return std::exp(log_cdf(x)); }
			T log_sf(T x) const { if (x < T(0)) { return T(0); } return -lambda_ * x; }
			T sf(T x) const { return std::exp(log_sf(x)); }

			T quantile(T q) const
			{
				if (!(q > T(0)) || !(q < T(1)) || std::isnan(q))
				{
					throw std::invalid_argument("q must be in (0, 1)");
				}
				return -std::log1p(-q) / lambda_;
			}

			T log_likelihood(const std::vector<T>& x) const 
			{
				T s = T(0); for (T v : x) { s += log_pdf(v); }
				lib::check_isinf_or_isnan(s); return s;
			}
			T score(const std::vector<T>& x) const
			{  
				T s = T(0); for (T v : x) { s += v; }
				return static_cast<T>(x.size()) / lambda_ - s;
			}

			T aic(const std::vector<T>& x, size_t k = 1) const
			{
				return T(2) * static_cast<T>(k) - T(2) * log_likelihood(x);
			}
			
			T bic(const std::vector<T>& x, size_t k = 1) const
			{
				if (x.empty()) { throw std::invalid_argument("bic : x empty."); }
				return std::log(static_cast<T>(x.size())) * static_cast<T>(k) - T(2) * log_likelihood(x);
			}

			template <lib::is_unsigned SeedT = std::uint64_t>
			T sample(lib::gen_xoshiro256pp<SeedT>& rng) const
			{
				T u;
				do { u = T(1) - static_cast<T>(rng.uniform01()); } while (!(u > T(0)) || !(u < T(1)));
				return -std::log(u) / lambda_;
			}
			static exponential_distribution fit(const std::vector<T>& x)
			{
				if (x.empty()) { throw std::invalid_argument("fit : x empty."); }
				lib::math::welford<T> w;
				for (auto i : x) { w.incoming(i); }
				const T m = w.mean_result();
				if (!(m > T(0))) { throw std::invalid_argument("welford state unusable for fitting"); }
				return exponential_distribution(T(1) / m);
			}
		};
	}
}