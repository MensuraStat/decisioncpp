#pragma once

#include <cstdint>
#include <cmath>
#include <chrono>
#include <ctime>
#include <thread>
#include <functional>
#include "tools.h"

///@note **
///  result = rotl(s0 + s3, 23) + s0
///  t = s1 << 17
///  s2 ⊕ = s0, s3 ⊕ = s1, s1 ⊕ = s2, s0 ⊕ = s3
///  s2 ⊕ = t
///  s3 = rotl(s3, 45)
///  return result
///  z        ← z + 0x9E3779B97F4A7C15
///  t = z
///  t = (t ⊕(t >> 30)) · 0xBF58476D1CE4E5B9
///  t = (t ⊕(t >> 27)) · 0x94D049BB133111EB
///	 s[i] = t ⊕(t >> 31)
///  U = (next() >> 11) · 2⁻⁵³
/// x·R = (x_hi·R_hi)·2⁶⁴ + (x_hi·R_lo + x_lo·R_hi)·2³² + x_lo·R_lo
/// hi = x_hi·R_hi + ⌊(mid1 + (mid2 >> 32)) / 2³²⌋   
///  U = (next() >> 11) · 2⁻⁵³  ∈ [0,1), 2^53 equally-spaced grid points
///      (0 included with probability 2^-53; 1 excluded). Callers needing log(U)
///      must handle u=0 explicitly.

namespace lib
{
	inline uint64_t seed()
	{
		uint64_t seed_ = 0;

		seed_ ^= static_cast<uint64_t>(std::time(nullptr));
		auto now = std::chrono::high_resolution_clock::now();
		seed_ ^= static_cast<uint64_t>(
			std::chrono::duration_cast<std::chrono::nanoseconds>
			(now.time_since_epoch()).count());

		static thread_local uint64_t tl_counter = 0;
		seed_ ^= ++tl_counter;

		seed_ ^= std::hash<std::thread::id>{}(std::this_thread::get_id());

		seed_ ^= reinterpret_cast<uint64_t>(&seed_);

		// SplitMix64 finalizer /
		seed_ ^= seed_ >> 33;
		seed_ *= 0xff51afd7ed558ccd;
		seed_ ^= seed_ >> 33;
		seed_ *= 0xc4ceb9fe1a85ec53;
		seed_ ^= seed_ >> 33;

		return seed_ ? seed_ : 1;
	}

	template <lib::is_unsigned T>
	class gen_xoshiro256pp
	{
	private:
		uint64_t original[4];

		void init(uint64_t z)
		{
			for (size_t i = 0; i < 4; ++i)
			{
				z += 0x9e3779b97f4a7c15;              /* Golden Ratio */
				uint64_t t = z;
				/* Mix (SplitMix64) */
				t = (t ^ (t >> 30)) * 0xbf58476d1ce4e5b9;
				t = (t ^ (t >> 27)) * 0x94d049bb133111eb;
				original[i] = t ^ (t >> 31);
			}
			if ((original[0] | original[1] | original[2] | original[3]) == 0)
			{
				original[0] = 1;
			}
		}
		static uint64_t rotl(uint64_t x, int k) noexcept
		{
			return (x << k) | (x >> (64 - k));
		}

		uint64_t next()
		{
			uint64_t* s = original;

			/* mix */
			const uint64_t sum = s[0] + s[3];
			const uint64_t result = rotl(sum, 23) + s[0];
			uint64_t t = s[1] << 17; // Move to 17 digits

			/* Linear stirring */
			s[2] ^= s[0];
			s[3] ^= s[1];
			s[1] ^= s[2];
			s[0] ^= s[3];

			/* mix */
			s[2] ^= t;
			s[3] = (s[3] << 45) | (s[3] >> (64 - 45));
			// return result
			return result;
		}

	public:
		explicit gen_xoshiro256pp(uint64_t n_ = seed())
		{
			init(static_cast<uint64_t>(n_));
		}

		void reseed(uint64_t s) { init(s); }
		uint64_t state() const { return original[0]; }

		void discard(uint64_t n)
		{
			while (n-- > 0) { next(); }
		}

		uint64_t get_number() { return next(); }

		double uniform01()
		{
			return static_cast<double>(next() >> 11) * (1.0 / (1ULL << 53));
		}
	};

	template <lib::is_unsigned T>
	class ran_xoshiro256pp
	{
		gen_xoshiro256pp<T> rng;
	public:
		ran_xoshiro256pp(T seed_ = static_cast<T>(seed())) : rng(seed_) {}

		void reseed(uint64_t s) { rng.reseed(s); }
		uint64_t state() const { return rng.state(); }
		void discard(uint64_t n) { rng.discard(n); }

		gen_xoshiro256pp<T>& rng_engine() { return rng; }

		uint64_t operator()(uint64_t a, uint64_t b)
		{
			if (a > b) { uint64_t c = b; b = a; a = c; }
			const uint64_t range = b - a + 1;
			if (range == 0) { return rng.get_number(); }

			const uint64_t threshold = (uint64_t{ 0 } - range) % range;
			uint64_t lo, hi;
			do {
				const uint64_t x = rng.get_number();
				lo = x * range;
				hi = lib::mulhi64(x, range);
			} while (lo < threshold);
			return a + hi;
		}
	};

	inline uint64_t mix64(uint64_t x) noexcept
	{
		x += 0x9e3779b97f4a7c15ULL;
		x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
		x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
		return x ^ (x >> 31);
	}

	inline uint64_t derive_seed(uint64_t master, uint64_t id) noexcept
	{
		const uint64_t s = master ^ mix64(id + 1);
		return s ? s : 0x9e3779b97f4a7c15ULL;
	}
}