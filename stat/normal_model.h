#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <limits>
#include <vector>
#include "tools.h"
#include "welford.h"
#include "xoshiro256pp.h"

///@note Model + fitting layer: holds (μ, σ) and n_; enters the fitted state after fit() is called.
///       Equivalent to poisson_model: both fit(x) and fit(welford) go through Welford's
///       online variance (fit(x) feeds a welford first), with sigma MLE = s²·(n−1)/n.
///       getters / sample throw logic_error if parameters are not fitted./

namespace lib
{
	namespace math
	{
		template <lib::is_float_point T = double>
		class normal_model
		{
		private:
			T mean;
			T stddev;
			size_t n_ = 0;

			static constexpr T PI = static_cast<T>(3.14159265358979323846);

			void init(T a, T b, size_t n)
			{
				if (!(b > T(0)) || !std::isfinite(b))
				{
					throw std::invalid_argument("stddev must be positive and finite");
				}
				if (std::isnan(a))
				{
					throw std::invalid_argument("mean must not be NaN");
				}
				mean = a; stddev = b; n_ = n;
			}

			template <class W>
			static size_t count_of(const W& w)
			{
				if constexpr (requires { w.count_result(); })
				{
					return static_cast<size_t>(w.count_result());
				}
				else { return size_t{ 0 }; }
			}

		public:
			normal_model()
				: mean(std::numeric_limits<T>::quiet_NaN()),
				stddev(std::numeric_limits<T>::quiet_NaN()) {
			}

			normal_model(T a, T b) { init(a, b, 0); }
			normal_model(T a, T b, size_t n) { init(a, b, n); }

			void fit(const std::vector<T>& x)
			{
				if (x.size() < 2)
				{
					throw std::invalid_argument("fit needs at least 2 samples");
				}
				lib::math::welford<T> w;
				for (T v : x) { w.incoming(v); }

				fit(w);
			}

			void fit(const lib::math::welford<T>& welf)
			{
				const size_t n = count_of(welf);
				if (n < 2)
				{
					throw std::invalid_argument("welford state is not usable for fitting");
				}

				const T var_unbiased = welf.variance_result();
				if (!(var_unbiased > T(0)) || std::isnan(var_unbiased))
				{
					throw std::invalid_argument("welford state is not usable for fitting");
				}
				const T var_mle = var_unbiased * static_cast<T>(n - 1) / static_cast<T>(n);
				init(welf.mean_result(), std::sqrt(var_mle), n);
			}

			void ensure_fitted() const
			{
				if (std::isnan(stddev) || std::isnan(mean))
				{
					throw std::logic_error("normal_model is not initialized");
				}
			}

			size_t fitted_n() const noexcept { return n_; }

			template <lib::is_unsigned SeedT = uint64_t>
			T sample(lib::gen_xoshiro256pp<SeedT>& rng) const
			{
				ensure_fitted();
				T u1 = static_cast<T>(rng.uniform01());
				T u2 = static_cast<T>(rng.uniform01());
				while (!(u1 > T(0)) || !(u1 < T(1)))
				{
					u1 = static_cast<T>(rng.uniform01());
				}
				/* Box-Muller transform */
				T z = std::sqrt(static_cast<T>(-2.0) * std::log(u1))
					* std::cos(static_cast<T>(2.0) * PI * u2);
				return z * stddev + mean;
			}

			template <lib::is_unsigned SeedT = uint64_t>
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

			T get_mean()   const { ensure_fitted(); return mean; }
			T get_stddev() const { ensure_fitted(); return stddev; }
		};
	}
}