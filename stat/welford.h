#pragma once

#include <cmath>
#include <exception>
#include <vector>
#include "tools.h"

///@ note **
///   n ← n+1
///   δ₁ = x − μₙ₋₁
///   μₙ  = μₙ₋₁ + δ₁/n
///   δ₂ = x − μₙ
///   M2ₙ = M2ₙ₋₁ + δ₁·δ₂
///   s²  = M2/(n−1)
///   δ= μ_B − μ_A
///   n = n_A + n_B
///   μ = (n_A·μ_A + n_B·μ_B) / n
///   M2 = M2_A + M2_B + δ²·(n_A·n_B) / n 

namespace lib
{
	namespace math
	{
		template <lib::is_float_point T = double>
		struct welford
		{
			void incoming(T x)
			{
				count += 1;
				T delta1 = x - mean; 
				mean += delta1 / static_cast<T>(count); 
				T delta2 = x - mean; 
				M2 += delta1 * delta2;
			}
			void incoming(const std::vector<T>& data)
			{
				for (const auto& x : data) { incoming(x); }
			}

			void set_diff(const welford<T>& other)
			{
				if (other.count == 0) return;
				const T nA = static_cast<T>(count);
				const T nB = static_cast<T>(other.count);
				const T n = nA + nB;
				const T delta = other.mean - mean;
				mean += delta * nB / n;
				M2 += other.M2 + delta * delta * nA * nB / n;
				count += other.count;
			}
			T mean_result() const
			{     
				lib::check_isinf_or_isnan(mean); 
				return mean;
			}
			T variance_result() const
			{
				lib::check_isinf_or_isnan(M2); 
				if (count <= 1) return T(0);
				const T v = M2 / static_cast<T>(count - 1);
				return v > T(0) ? v : T(0);
			}
			size_t count_result() const
			{
				return count;
			}
		private:
			size_t count = 0; 
			T M2 = 0.0; 
			T mean = 0.0;
		};
	}
}