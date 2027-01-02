#pragma once

#include <stdexcept>
#include <vector>
#include <cstddef>
#include "tools.h"

namespace lib
{
	namespace math
	{
		/* Matrix  */
		template <lib::is_number T>
		class  matrix
		{
		private:
			size_t x; //  rows
			size_t y; //  cols
			std::vector<T> data; // Number of Matrix 

			void check_matrix(size_t i, size_t j) const
			{
				if (i >= x || j >= y)
				{  // Out of matrix range
					throw std::out_of_range("error :  Matrix index out of range ");
				}
			}
		public:
			/*   x * y = data ; Initialized as 0  */
			matrix(size_t x_, size_t y_) :
				x(x_), y(y_), data(x_* y_, T{}) {
			}  //data == 0;
			matrix() = default;
			/* Have data */
			matrix(size_t x_, size_t y_, std::vector<T> data_) :
				x(x_), y(y_), data(std::move(data_))
			{
				if (data.size() != x * y)
				{                   //Data mismatch or no parameters 
					throw std::invalid_argument("error : Data size mismatch && No data ...");
				}
			}
			//-------------------------------
			/*  Access data */
			T& operator()(size_t xx, size_t yy)
			{
				check_matrix(xx, yy); //check
				return data[xx * y + yy]; //Return visit data
			}
			const T& operator()(size_t xx, size_t yy) const
			{
				check_matrix(xx, yy);
				return data[xx * y + yy];
			} //Access
			//-------------------------------
			/* Matrix size */
			size_t rows() const { return x; }
			size_t cols() const { return y; }
			size_t size() const { return data.size(); }
			auto begin() noexcept { return data.begin(); }
			auto end()   noexcept { return data.end(); }
			auto begin() const noexcept { return data.begin(); }
			auto end()   const noexcept { return data.end(); }
			//------------------------------
			/* Matrix data return */
			std::vector<T>& matrix_data() noexcept { return data; }
			const std::vector<T>& matrix_data() const { return data; }
			//------------------------------
			/* Matrix transpose */
			matrix<T> transpose() const
			{
				matrix<T> result(y, x);
				for (size_t i = 0; i < x; ++i)
				{
					for (size_t j = 0; j < y; ++j)
					{  //transpose 
						result(j, i) = (*this)(i, j);
					}
				}
				return result;
			}

			/* multiplication */
			matrix<T> operator*(const matrix<T>& other) const
				requires (!lib::is_bool<T>)
			{
				if (this->y != other.x)
				{
					throw std::invalid_argument("error [ operator* ] : cols/rows mismatch");
				}
				matrix<T> result(this->x, other.y);
				for (size_t i = 0; i < this->x; ++i)
				{
					for (size_t k = 0; k < this->y; ++k)
					{
						const T a = (*this)(i, k);
						for (size_t j = 0; j < other.y; ++j)
						{
							result(i, j) += a * other(k, j);
						}
					}
				}
				return result;
			}
			/* Intersection /*/
			matrix<T> elementwise_min(const matrix<T>& other) const
			{
				if (this->x != other.x || this->y != other.y)
				{
					throw std::invalid_argument("error [ operator& ] : matrix dimensions must match");
				}

				matrix<T> result(this->x, this->y);

				for (size_t i = 0; i < data.size(); ++i)
				{
					if constexpr (lib::is_bool<T>)
					{
						result.data[i] = data[i] && other.data[i];
					}
					else if constexpr (lib::is_number<T>)
					{
						result.data[i] = (data[i] < other.data[i]) ? data[i] : other.data[i];
					}
					else
					{
						static_assert(lib::is_bool<T> || lib::is_number<T>,
							"operator& only supports bool, integral, and floating-point types");
					}
				}
				return result;
			}

			matrix<T> direct_sum(const matrix<T>& other) const
			{
				matrix<T> result(this->x + other.x, this->y + other.y);

				// fill A
				for (size_t i = 0; i < this->x; ++i)
				{
					for (size_t j = 0; j < this->y; ++j)
					{
						result.data[i * (this->y + other.y) + j] = data[i * this->y + j];
					}
				}

				/* fill B*/
				for (size_t i = 0; i < other.x; ++i)
				{
					for (size_t j = 0; j < other.y; ++j)
					{
						result(this->x + i, this->y + j) = other(i, j);
					}
				}
				return result;
			}
			matrix<T> union_rows(const matrix<T>& other) const
			{
				if (this->y != other.y)
					throw std::invalid_argument("union_rows: column count mismatch");

				matrix<T> result(this->x + other.x, this->y);

				// Copy current matrix data
				for (size_t i = 0; i < this->x; ++i)
				{
					for (size_t j = 0; j < this->y; ++j)
					{
						result(i, j) = (*this)(i, j);
					}
				}
				// Append another matrix
				for (size_t i = 0; i < other.x; ++i)
				{
					for (size_t j = 0; j < other.y; ++j)
					{
						result(this->x + i, j) = other(i, j);
					}
				}

				return result;
			}

			/* Column union (horizontal concatenation, requires the same number of rows) */
			matrix<T> union_cols(const matrix<T>& other) const
			{
				if (this->x != other.x)
					throw std::invalid_argument("union_cols: row count mismatch");

				matrix<T> result(this->x, this->y + other.y);

				for (size_t i = 0; i < this->x; ++i)
				{
					for (size_t j = 0; j < this->y; ++j)
					{
						result(i, j) = (*this)(i, j);
					}
					for (size_t j = 0; j < other.y; ++j)
					{
						result(i, this->y + j) = other(i, j);
					}
				}

				return result;
			}

			bool operator!=(const matrix<T>& o) const { return !(*this == o); }

			bool operator==(const matrix<T>& other) const
			{
				if (this->x != other.x || this->y != other.y) { return false; }
				for (size_t i = 0; i < data.size(); ++i)
				{
					if (data[i] != other.data[i]) { return false; }
				}
				return true;
			}
			/* + */
			matrix<T> operator+(const matrix<T>& other) const
			{
				if (this->x != other.x || this->y != other.y)
				{
					throw std::invalid_argument("error [ operator+ ] : matrix dimensions must match");
				}

				matrix<T> result(this->x, this->y);
				for (size_t i = 0; i < data.size(); ++i)
				{
					result.data[i] = data[i] + other.data[i];
				}
				return result;
			}

			/* Compound addition (in-place) */
			matrix<T>& operator+=(const matrix<T>& other)
			{
				if (this->x != other.x || this->y != other.y)
				{
					throw std::invalid_argument("error [ operator+= ] : matrix dimensions must match");
				}

				for (size_t i = 0; i < data.size(); ++i)
				{
					data[i] += other.data[i];
				}
				return *this;
			}
			/* - */
			matrix<T> operator-(const matrix<T>& other) const
			{
				if (this->x != other.x || this->y != other.y)
				{
					throw std::invalid_argument("error [ operator- ] : matrix dimensions must match");
				}

				matrix<T> result(this->x, this->y);
				for (size_t i = 0; i < data.size(); ++i)
				{
					result.data[i] = data[i] - other.data[i];
				}
				return result;
			}

			/* Compound subtraction (in-place) */
			matrix<T>& operator-=(const matrix<T>& other)
			{
				if (this->x != other.x || this->y != other.y)
				{
					throw std::invalid_argument("error [ operator-= ] : matrix dimensions must match");
				}

				for (size_t i = 0; i < data.size(); ++i)
				{
					data[i] -= other.data[i];
				}
				return *this;
			}
			matrix<T> operator-() const
			{
				matrix<T> result(this->x, this->y);
				for (size_t i = 0; i < data.size(); ++i)
				{
					if constexpr (lib::is_bool<T>)
					{
						result.data[i] = data[i]; 
					}
					else if constexpr (std::is_unsigned_v<T>)
					{
						result.data[i] = T(0) - data[i];   
					}
					else
					{
						result.data[i] = -data[i];  
					}
				}
				return result;
			}
		};
	}
}