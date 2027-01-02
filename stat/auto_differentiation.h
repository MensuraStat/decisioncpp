#pragma once

#include <cmath>
#include <cstddef>
#include <compare>
#include <stdexcept>
#include <array>
#include "tools.h"

namespace lib
{
	namespace math
	{
		template <lib::is_float_point T, std::size_t N>
		class auto_differentiation
		{
			static constexpr void check_d(T d_)
			{
				if (!std::isfinite(d_)) { throw std::domain_error("auto_differentiation: derivative is not finite"); }
			}
			static constexpr void check_v(T v_)
			{
				if (!std::isfinite(v_)) { throw std::domain_error("auto_differentiation: value is not finite"); }
			}
		public:
			using value_type = T;

			T v{};
			std::array<T, N> d{};

			constexpr auto_differentiation() = default;
			constexpr auto_differentiation(T value) : v(value) { check_v(v); }

			static constexpr auto_differentiation seed(T value, std::size_t k)
			{
				if (k >= N) throw std::out_of_range("auto_differentiation::seed: index out of range");
				auto_differentiation r(value);
				r.d[k] = T(1);
				return r;
			}
			constexpr std::size_t size() const noexcept { return N; }
			constexpr T value() const noexcept { return v; }
			constexpr T derivative(std::size_t k) const
			{
				if (k >= N) throw std::out_of_range("auto_differentiation::derivative: index out of range");
				return d[k];
			}

			friend constexpr std::partial_ordering operator <=>
				(const auto_differentiation& a, const auto_differentiation& b) noexcept
			{
				return a.v <=> b.v;
			}
			friend constexpr bool operator ==
				(const auto_differentiation& a, const auto_differentiation& b) noexcept
			{
				return a.v == b.v;
			}

			friend constexpr auto_differentiation operator +
				(const auto_differentiation& a, const auto_differentiation& b)
			{
				return bin(a, b, [](T x, T y) { return x + y; },
					[](T da, T db, T, T) { return da + db; });
			}
			friend constexpr auto_differentiation operator -
				(const auto_differentiation& a, const auto_differentiation& b)
			{
				return bin(a, b, [](T x, T y) { return x - y; },
					[](T da, T db, T, T) { return da - db; });
			}
			friend constexpr auto_differentiation operator *
				(const auto_differentiation& a, const auto_differentiation& b)
			{
				return bin(a, b, [](T x, T y) { return x * y; },
					[](T da, T db, T x, T y) { return da * y + db * x; });
			}
			friend constexpr auto_differentiation operator/
				(const auto_differentiation& a, const auto_differentiation& b)
			{
				return bin(a, b, [](T x, T y) { return x / y; },
					[](T da, T db, T x, T y) 
					{
						const T r = x / y;
						return (da - r * db) / y;
					});
			}
			friend constexpr auto_differentiation operator-
				(const auto_differentiation& a)
			{
				return unary(a, [](T x) { return -x; }, [](T) { return T(-1); });
			}

			constexpr auto_differentiation& operator+=(const auto_differentiation& b) { *this = *this + b; return *this; }
			constexpr auto_differentiation& operator-=(const auto_differentiation& b) { *this = *this - b; return *this; }
			constexpr auto_differentiation& operator*=(const auto_differentiation& b) { *this = *this * b; return *this; }
			constexpr auto_differentiation& operator/=(const auto_differentiation& b) { *this = *this / b; return *this; }

			template <class FV, class FD>
			friend constexpr auto_differentiation transform
			(const auto_differentiation& a, FV fv, FD deriv_factor)
			{
				return auto_differentiation::unary(a, fv, deriv_factor);
			}

			friend constexpr auto_differentiation exp(const auto_differentiation& a)
			{
				return unary(a, [](T x) { return std::exp(x); },
					[](T x) { return std::exp(x); });
			}
			friend constexpr auto_differentiation log(const auto_differentiation& a)
			{
				return unary(a, [](T x) { return std::log(x); },
					[](T x) { return T(1) / x; });
			}
			friend constexpr auto_differentiation log1p(const auto_differentiation& a)
			{
				return unary(a, [](T x) { return std::log1p(x); },
					[](T x) { return T(1) / (T(1) + x); });
			}
			friend constexpr auto_differentiation expm1(const auto_differentiation& a)
			{
				return unary(a, [](T x) { return std::expm1(x); },
					[](T x) { return std::exp(x); });
			}
			friend constexpr auto_differentiation sqrt(const auto_differentiation& a)
			{
				return unary(a, [](T x) { return std::sqrt(x); },
					[](T x) { return T(0.5) / std::sqrt(x); });
			}
			friend constexpr auto_differentiation erfc(const auto_differentiation& a)
			{
				// Literal inside the lambda, not a local constexpr captured by
				// reference: captureless lambdas referring to a local constexpr
				// are rejected by MSVC (C3493). -2/sqrt(pi).
				return unary(a, [](T x) { return std::erfc(x); },
					[](T x) { return T(-1.12837916709551257390) * std::exp(-x * x); });
			}
			friend constexpr auto_differentiation pow(const auto_differentiation& a, T e)
			{
				return unary(a, [e](T x) { return std::pow(x, e); },
					[e](T x) { return e * std::pow(x, e - T(1)); });
			}

			friend constexpr auto_differentiation sin(const auto_differentiation& a)
			{
				return unary(a, [](T x) { return std::sin(x); }, [](T x) { return std::cos(x); });
			}
			friend constexpr auto_differentiation cos(const auto_differentiation& a)
			{
				return unary(a, [](T x) { return std::cos(x); }, [](T x) { return -std::sin(x); });
			}
			friend constexpr auto_differentiation tan(const auto_differentiation& a)
			{
				return unary(a, [](T x) { return std::tan(x); },
					[](T x) { const T c = std::cos(x); return T(1) / (c * c); });
			}
			friend constexpr auto_differentiation asin(const auto_differentiation& a)
			{
				return unary(a, [](T x) { return std::asin(x); },
					[](T x) { return T(1) / std::sqrt(T(1) - x * x); });
			}
			friend constexpr auto_differentiation acos(const auto_differentiation& a)
			{
				return unary(a, [](T x) { return std::acos(x); },
					[](T x) { return T(-1) / std::sqrt(T(1) - x * x); });
			}
			friend constexpr auto_differentiation atan(const auto_differentiation& a)
			{
				return unary(a, [](T x) { return std::atan(x); },
					[](T x) { return T(1) / (T(1) + x * x); });
			}
			friend constexpr auto_differentiation sinh(const auto_differentiation& a)
			{
				return unary(a, [](T x) { return std::sinh(x); }, [](T x) { return std::cosh(x); });
			}
			friend constexpr auto_differentiation cosh(const auto_differentiation& a)
			{
				return unary(a, [](T x) { return std::cosh(x); }, [](T x) { return std::sinh(x); });
			}
			friend constexpr auto_differentiation tanh(const auto_differentiation& a)
			{
				return unary(a, [](T x) { return std::tanh(x); },
					[](T x) { const T c = std::cosh(x); return T(1) / (c * c); });
			}

			friend constexpr auto_differentiation fabs(const auto_differentiation& a)
			{
				return unary(a, [](T x) { return std::fabs(x); },
					[](T x) { return x > T(0) ? T(1) : (x < T(0) ? T(-1) : T(0)); });
			}
			friend constexpr auto_differentiation min
			(const auto_differentiation& a, const auto_differentiation& b)
			{
				return b.v < a.v ? b : a;
			}
			friend constexpr auto_differentiation max
			(const auto_differentiation& a, const auto_differentiation& b)
			{
				return a.v < b.v ? b : a;
			}
			friend constexpr auto_differentiation clamp
			(const auto_differentiation& a, const auto_differentiation& lo, const auto_differentiation& hi)
			{
				return a.v < lo.v ? lo : (hi.v < a.v ? hi : a);
			}

		private:
			template <class FV, class FD>
			static constexpr auto_differentiation bin
			(const auto_differentiation& a, const auto_differentiation& b, FV fv, FD dir_deriv)
			{
				auto_differentiation r;
				r.v = fv(a.v, b.v);
				check_v(r.v);
				for (std::size_t k = 0; k < N; ++k)
				{
					if (a.d[k] == T(0) && b.d[k] == T(0))
					{
						r.d[k] = T(0);
						continue;
					}
					r.d[k] = dir_deriv(a.d[k], b.d[k], a.v, b.v);
					check_d(r.d[k]);
				}
				return r;
			}
			template <class FV, class FD>
			static constexpr auto_differentiation unary
			(const auto_differentiation& a, FV fv, FD deriv_factor)
			{
				auto_differentiation r;
				r.v = fv(a.v);
				check_v(r.v);
				for (std::size_t k = 0; k < N; ++k)
				{
					if (a.d[k] == T(0)) { r.d[k] = T(0); continue; }
					r.d[k] = deriv_factor(a.v) * a.d[k];
					check_d(r.d[k]);
				}
				return r;
			}
		};
	}
}
