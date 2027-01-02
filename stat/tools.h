#pragma once

#include <concepts>
#include <type_traits>
#include <chrono>
#include <cmath>
#include <ranges>
#include <iterator>
#include <stdexcept>
#include <utility>
#include <cstdint>

namespace lib
{
	//=====================================
	template <typename T>
	/*Must be a number*/
	concept is_number = std::is_integral_v<std::remove_cv_t<T>> ||
		std::is_floating_point_v<std::remove_cv_t<T>>;
	template <typename T>
	concept is_integral = std::is_integral_v<std::remove_cv_t<T>>;
	template <typename T>
	/*Must be a number*/
	concept is_float_point = std::is_floating_point_v<std::remove_cv_t<T>>;
	/* Must bool*/
	template <typename T>
	concept is_bool = std::same_as<std::remove_cv_t<T>, bool>;
	//Must
	template <typename T>
	concept is_unsigned = std::is_unsigned_v<std::remove_cv_t<T>> && !std::same_as<std::remove_cv_t<T>, bool>;;
	//pointer
	template <typename T>
	concept is_pointer = std::is_pointer_v<std::decay_t<T>>;
	//array
	template <typename T>
	concept is_array = std::is_array_v<std::remove_cvref_t<T>>;
	/* Unbounded array */
	template <typename T>
	concept is_unbounded_array = std::is_array_v<std::remove_cvref_t<T>> &&
		std::extent_v<std::remove_cvref_t<T>> == 0;

	template <class C>
	concept is_container = requires(const C & c)
	{
		{ std::begin(c) } -> std::input_iterator;
		{ std::end(c) }   -> std::sentinel_for<decltype(std::begin(c))>;
		{ std::size(c) }  -> std::convertible_to<std::size_t>;
	};

	template <class C>
	concept is_associative_container = is_container<C> &&
		requires { typename C::key_type; typename C::mapped_type; };

	template <class C>
	concept is_set_like = is_container<C> &&
		requires { typename C::key_type; } &&
	(!requires { typename C::mapped_type; });

	template <class C>
	concept is_tree_like = std::ranges::input_range<const C&> &&
		requires { typename C::node_type; };

	template <class C>
	concept is_sequence_container = is_container<C> &&
		(!is_associative_container<C>) &&
		(!is_set_like<C>) && (!is_tree_like<C>);
	template <class C>
	using iterator_t = decltype(std::begin(std::declval<const C&>()));

	template <class C>
	using element_type_t = std::remove_cvref_t<decltype(*std::begin(std::declval<const C&>()))>;

	template <class C>
	concept is_resampleable = is_sequence_container<C> &&
		std::random_access_iterator<iterator_t<C>> &&
		is_number<element_type_t<C>> &&
		requires(const C & c)
	{
		c[std::size(c) - 1];
		iterator_t<C>{}, std::size(c);
	};

	// Borrowed contiguous view (span & co.). No C::size() member on span,
	// so use ranges::sized_range; also require a numeric element type.
	template <class C>
	concept is_borrowed_view = std::ranges::contiguous_range<const C&> &&
		std::ranges::sized_range<const C&> &&
		is_number<element_type_t<C>>;

	template <class C>
	concept is_contiguous_container = is_resampleable<C> || is_borrowed_view<C>;

	// Output container: constructible from the iterator/sentinel pair that
	// bootstrap actually passes (storage.begin(), storage.end()). /
	template <class C, class S>
	concept is_output_container = requires(std::ranges::iterator_t<const S> first,
		std::ranges::sentinel_t<const S> last)
	{
		C(first, last);
	}&& std::ranges::random_access_range<C>&&
		std::ranges::random_access_range<const C>&&
		std::sortable<std::ranges::iterator_t<C>>;
	//=====================================
	template <typename T>
		requires is_number<T>
	static void check_isinf_or_isnan(const T& data)
	{
		if (std::isnan(data))
		{
			throw std::runtime_error(" error : Abnormal result (NaN).");
		}
		if (std::isinf(data))
		{
			throw std::runtime_error(" error : Abnormal result (INF).");
		}
	}

	//====================================
	inline uint64_t mulhi64(uint64_t a, uint64_t b) noexcept
	{
		uint64_t a_lo = a & 0xFFFFFFFF;
		uint64_t a_hi = a >> 32;
		uint64_t b_lo = b & 0xFFFFFFFF;
		uint64_t b_hi = b >> 32;

		uint64_t lo_lo = a_lo * b_lo;
		uint64_t hi_lo = a_hi * b_lo;
		uint64_t lo_hi = a_lo * b_hi;
		uint64_t hi_hi = a_hi * b_hi;

		uint64_t mid1 = hi_lo + (lo_lo >> 32);
		uint64_t mid2 = lo_hi + (mid1 & 0xFFFFFFFF);

		return hi_hi + (mid1 >> 32) + (mid2 >> 32);
	}
}