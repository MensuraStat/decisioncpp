#pragma once

/* model*/

#include <cmath>
#include <stdexcept>
#include "poisson.h"
#include "welford.h"
#include "tools.h"

namespace lib
{
	namespace math
	{
		template <lib::is_float_point T = double>
		class poisson_model
		{
		private:
			T lambda_{};
			size_t n_ = 0;

			static size_t count_of(const lib::math::welford<T>& w)
			{
				if constexpr (requires { w.count_result(); })
				{
					return static_cast<size_t>(w.count_result());
				}
				else { return size_t{ 0 }; }
			}

			void validate() const
			{
				if (!(lambda_ > T(0)) || !std::isfinite(lambda_))
				{
					throw std::invalid_argument("fitted lambda must be finite and positive");
				}
			}

		public:
			poisson_model() = default;

			void fit(const std::vector<T>& x)
			{
				if (x.empty()) { throw std::invalid_argument("fit needs at least 1 sample"); }
				lib::math::welford<T> w;
				for (T v : x) { w.incoming(v); }
				lambda_ = w.mean_result();
				n_ = x.size();
				validate();
			}

			void fit(const welford<T>& w)
			{
				const T m = w.mean_result();
				const size_t n = count_of(w);
				if (n == 0 || !(m > T(0)))
				{
					throw std::invalid_argument("welford state unusable for fitting");
				}
				lambda_ = m;
				n_ = n;
				validate();
			}

			size_t fitted_n() const noexcept { return n_; }

			T lambda() const
			{
				if (n_ == 0) { throw std::logic_error("poisson_fit is not fitted"); }
				return lambda_;
			}

			poisson_distribution<T> distribution() const
			{
				if (n_ == 0) { throw std::logic_error("poisson_fit is not fitted"); }
				return poisson_distribution<T>(lambda_);
			}

			T log_likelihood(const std::vector<size_t>& k) const
			{
				return distribution().log_likelihood(k);
			}

			T aic(const std::vector<size_t>& k) const
			{
				return distribution().aic(k, 1);
			}

			T bic(const std::vector<size_t>& k) const
			{
				return distribution().bic(k, n_, 1);
			}

			T var_of_lambda() const
			{
				if (n_ == 0) { throw std::logic_error("poisson_fit is not fitted"); }
				return lambda_ / static_cast<T>(n_);
			}

			T std_error_lambda() const { return std::sqrt(var_of_lambda()); }

			T wald_lo(T z = T(1.96)) const
			{
				const T d = z * std_error_lambda();
				if (!(lambda_ > d))
				{
					throw std::domain_error("Wald lower bound <= 0; use a transformed interval");
				}
				return lambda_ - d;
			}

			T wald_hi(T z = T(1.96)) const
			{
				return lambda_ + z * std_error_lambda();
			}
		};
	}
}