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
///   M2 = M2_A + M2_B + δ²·(n_A·n_B) / n   *

namespace lib
{
	namespace math
	{
		template <lib::is_float_point T = long double>
		struct welford
		{
			//data update
			void incoming(T x)
			{
				count += 1;
				T delta1 = x - mean; //Translating new data minus average data yields the deviation (新数据 - 平均数据 得到偏差)
				mean += delta1 / count;     // Data deviation -> Averaging deviation  (数据偏差 -> 平均化偏差)
				T delta2 = x - mean; // Process new data(处理新数据)
				//Accumulate the new data deviation and old data deviation together (将新数据偏差和旧数据偏差累计到一起)
				M2 += delta1 * delta2;
			}
			void incoming(const std::vector<T>& data)
			{
				for (const auto& x : data) { incoming(x); }
			}

			//Process new data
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
			{                        // return data differences result 
				lib::check_isinf_or_isnan(mean); // -> libtools.h *
				return mean;
			}
			T variance_result() const
				//If the data size is greater than 1, return the average fluctuation; otherwise, return 0.0.
			{
				lib::check_isinf_or_isnan(M2); // -> libtools.h *
				return (count > 1) ? M2 / (count - 1) : T(0);
			}
			long long count_result() const
			{
				return count;
			}  //return sample	
		private:
			long long count = 0;    //data(数据)
			T M2 = 0.0;    //Accumulated deviation(累计偏差)
			T mean = 0.0;  //average value of data calculation(数据计算的平均值)
		};
	}
}