#pragma once

#include <vector>
#include <cmath>
#include <stdexcept>
#include <limits>
#include <cstdint>
#include "tools.h"
#include "welford.h"
#include "xoshiro256pp.h"
#include "normal_model.h"

///@note **
///  f(x)   = (1/(σ√(2π))) · exp(−(x−μ)²/(2σ²))
///  Q(z) = ½·erfc(z / √2)
///  Φ(x) = Q(−(x−μ) / σ)
///  Φ̄(x) = Q((x−μ) / σ)
///  log f(x) = −(x−μ)² / (2σ²) − ln σ − ½ln(2π)
///  Z = √(−2 ln U₁) · cos(2π U₂)
///  X = μ + σZ    *
///  U₁ is taken as 1 − uniform01() (mirrored grid), then BOTH endpoints are
///  REJECTED and u₁ redrawn from uniform01() until u₁ ∈ (0,1), so ln U₁ stays
///  finite: no z=0 midpoint collapse, no +Inf. Only the ~2^-53 (or ~2^-25 for
///  T=float, where the cast can round uniform01() to 0 or 1) endpoint draw
///  changes; every other draw keeps the historical stream.
///  normal_model::sample uses the DIRECT uniform01() grid: both are valid
///  Box-Muller maps but NOT the same deterministic stream. Aligning the two
///  requires changing the INITIAL draw to uniform01() (stream-breaking: pair
///  with regenerated golden files).  

namespace lib
{
	namespace math
	{
		template <lib::is_float_point T = double>
		class normal_distribution
		{
		private:
			normal_model<T> model_;

			static constexpr T SQRT_2PI = static_cast<T>(2.50662827463100050241);
			static constexpr T PI = static_cast<T>(3.14159265358979323846);
			//  Q(z)=½erfc(z/√2)
			static T norm_sf(T z)
			{
				return static_cast<T>(0.5) *
					std::erfc(z / std::sqrt(static_cast<T>(2)));
			}

			void ensure_fitted() const { model_.ensure_fitted(); }

		public:
			normal_distribution() = default;
			normal_distribution(T a, T b) : model_(a, b) {}

			normal_distribution(const lib::math::welford<T>& welf)
			{
				model_.fit(welf);
			}

			void fit(const std::vector<T>& x) { model_.fit(x); }
			void fit(const lib::math::welford<T>& welf) { model_.fit(welf); }

			size_t fitted_n() const noexcept { return model_.fitted_n(); }

			//  ℓ(θ) = Σ log f(xᵢ)
			T log_likelihood(const std::vector<T>& x) const
			{
				ensure_fitted();
				T s = T(0);
				for (T v : x) { s += log_pdf(v); }
				return s;
			}

			//  score  ∂ℓ/∂μ = (Σx − nμ)/σ² ,  ∂ℓ/∂σ = Σ(x−μ)²/σ³ − n/σ
			void score(const std::vector<T>& x, T& d_mu, T& d_sigma) const
			{
				ensure_fitted();
				const T n = static_cast<T>(x.size());
				const T mean = model_.get_mean();
				const T stddev = model_.get_stddev();
				T s1 = T(0), s2 = T(0);
				for (T v : x)
				{
					const T d = v - mean;
					s1 += d; s2 += d * d;
				}
				d_mu = s1 / (stddev * stddev);
				d_sigma = s2 / (stddev * stddev * stddev) - n / stddev;
			}

			// Var(μ̂)=σ²/n , Var(σ̂)=σ²/(2n)
			T var_of_mu() const
			{
				ensure_fitted();
				const T s = model_.get_stddev();
				return s * s / static_cast<T>(model_.fitted_n());
			}
			T var_of_sigma() const
			{
				ensure_fitted();
				const T s = model_.get_stddev();
				return s * s / (T(2) * static_cast<T>(model_.fitted_n()));
			}
			T std_error_mu()    const { return std::sqrt(var_of_mu()); }
			T std_error_sigma() const { return std::sqrt(var_of_sigma()); }

			T aic(const std::vector<T>& x) const { return T(2) * 2 - T(2) * log_likelihood(x); }
			T bic(const std::vector<T>& x) const
			{
				return T(2) * std::log(static_cast<T>(x.size())) - T(2) * log_likelihood(x);
			}

			template <lib::is_unsigned SeedT = uint64_t>
			T sample(lib::gen_xoshiro256pp<SeedT>& rng) const
			{
				T u1 = T(1) - static_cast<T>(rng.uniform01());
				T u2 = static_cast<T>(rng.uniform01());
				while (!(u1 > T(0)) || !(u1 < T(1)))
				{
					u1 = static_cast<T>(rng.uniform01());
				}
				T z = std::sqrt(static_cast<T>(-2.0) * std::log(u1)) * std::cos(static_cast<T>(2.0) * PI * u2);
				return z * model_.get_stddev() + model_.get_mean();
			}

			template <lib::is_unsigned SeedT = uint64_t >
			std::vector<T> sample(lib::gen_xoshiro256pp<SeedT>& rng, size_t n) const
			{
				std::vector<T> result;
				result.reserve(n);
				for (size_t i = 0; i < n; ++i)
				{
					result.push_back(sample(rng));
				}
				return result;
			}

			T pdf(T x) const
			{
				const T mean = model_.get_mean();
				const T stddev = model_.get_stddev();
				T diff = x - mean;
				return std::exp(static_cast<T>(-0.5) * diff
					* diff / (stddev * stddev)) / (stddev * SQRT_2PI);
			}

			// Φ(x) = ½erfc(−(x−μ)/(σ√2))
			T cdf(T x) const
			{
				return norm_sf(-(x - model_.get_mean()) / model_.get_stddev());
			}

			// Q(x) = ½erfc((x−μ)/(σ√2))
			T cdf_complement(T x) const
			{
				return norm_sf((x - model_.get_mean()) / model_.get_stddev());
			}

			T quantile(T p) const
			{
				if (!(p > T(0)) || !(p < T(1)) || std::isnan(p))
				{
					throw std::invalid_argument("p must be in (0, 1)");
				}
				const T mean = model_.get_mean();
				const T stddev = model_.get_stddev();
				const bool upper = (p >= T(0.5));
				const T tail = upper ? (T(1) - p) : p;

				T bound = mean;
				T span = stddev;
				for (int g = 0; g < 64; ++g)
				{
					bound = mean + (upper ? span : -span);
					const T tail_prob = upper ? cdf_complement(bound) : cdf(bound);
					if (tail_prob < tail) { break; }
					if (g == 63) { return bound; }
					span *= T(2);
				}
				T lo = upper ? mean : bound;
				T hi = upper ? bound : mean;
				for (int i = 0; i < 200; ++i)
				{
					const T mid = (lo + hi) * T(0.5);
					// Bisect on the SMALL tail. cdf(mid) < p saturates when p -> 1
				    // (double cannot resolve 1-p), which costs ~6 digits there;
					// cdf_complement(mid) > tail keeps full precision.
				    if (upper ? (cdf_complement(mid) > tail) : (cdf(mid) > tail))
					{
						if (upper) { lo = mid; }
						else { hi = mid; }
					}
					else
					{
						if (upper) { hi = mid; }
						else { lo = mid; }
					}
					if (std::abs(hi - lo) <= std::numeric_limits<T>::epsilon()
						* (std::abs(mid) + std::abs(stddev)))
					{
						break;
					}
				}
				return (lo + hi) * T(0.5);
			}

			T log_pdf(T x) const
			{
				const T mean = model_.get_mean();
				const T stddev = model_.get_stddev();
				T diff = x - mean;
				return static_cast<T>(-0.5) * diff * diff / (stddev * stddev)
					- std::log(stddev) - std::log(SQRT_2PI);
			}

			T get_mean()   const noexcept { return model_.get_mean(); }
			T get_stddev() const noexcept { return model_.get_stddev(); }
		};
	}
}