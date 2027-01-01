#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <thread>
#include <type_traits> 
#include <vector>
#include "xoshiro256pp.h" 

/// @note: This implementation helps ensure the reproducibility of par execution results.
//  @note Independent cross-check (NOT a reduction path here):
//  lib::math::welford<T> may be fed the SAME vector element by element
//   as a sanity check on reduce(). For T=double on 20000 returns the
//   two paths differ by a few ULP (measured: mean +2, m2 -9) because
//   Neumaier two-pass != online Welford; standard_error is NOT bit-equal.
//   For T=float reduce() accumulates in common_type_t<T,double> while
//   welford<float> accumulates in float, so the gap is ~1e-6, not ULP.
//   This header deliberately does NOT include welford.h: the check lives
//   in the test/CI layer, which brings both headers itself.
//   W remains scheduling-only, never part of the reproduction key.
// @note Same moment-merge identity as lib::math::welford<T>::set_diff
//   (delta^2 * nA * nB / n), verified bit-identical on identical scalar
//   inputs. Kept inline: welford<T> holds private state with no
//   (n,mean,m2) constructor, its mean_result() may throw while this
//   merge() is noexcept, and reading M2 back through
//   variance_result() * (n-1) adds one rounding (1 ULP at n=8).

namespace lib
{
    // ============================================================
    // summary<T> -- result of one reduction over cache[0..n).
    //   m2 = Σ(x - mean)^2, NOT variance.
    //   variance() = m2 / (n - 1)   sample
    //   m2 / n     = population     (caller divides if needed)
    //
    //   Edge cases match montecarlofp's finish(): n <= 1 -> variance 0,
    //   standard_error infinity. standard_error uses ONE sqrt on the same
    //   expression as finish(), so the two are bit-identical.
    // ============================================================
    template <class T = double>
    struct summary
    {
        std::size_t n = 0;
        T mean = T(0);
        T m2 = T(0);

        T variance() const noexcept
        {
            return n > 1 ? m2 / static_cast<T>(n - 1) : T(0);
        }
        T standard_deviation() const noexcept
        {
            return std::sqrt(variance());
        }
        T standard_error() const noexcept
        {
            if (n <= 1) { return std::numeric_limits<T>::infinity(); }
            // ONE sqrt, same evaluation order as finish(): sqrt((m2/(n-1))/n)
            return std::sqrt(m2 / static_cast<T>(n - 1) / static_cast<T>(n));
        }

        // @warning NOT the main reduction path. This is a plain (uncompensated)
        // Welford merge whose result depends on merge ORDER and part COUNT.
        // Using it to combine chunks of ONE experiment reintroduces the ULP
        // drift that reduce() was designed to remove. Main reduction is always
        // reduce(cache) in strict global-index order. Use merge() only to
        // combine genuinely INDEPENDENT experiments (different seeds/runs).
        summary& merge(const summary& o) noexcept
        {
            if (o.n == 0) { return *this; }
            if (n == 0) { *this = o; return *this; }
            const T wA = static_cast<T>(n);
            const T wB = static_cast<T>(o.n);
            const T wN = wA + wB;
            const T d = o.mean - mean;
            m2 = m2 + o.m2 + d * d * wA * wB / wN;
            mean = mean + d * wB / wN;
            n += o.n;
            return *this;
        }
    };

    // ============================================================
    // scheduler -- how many samples one task claims.
    //   Pure scheduling: width NEVER reaches a seed or a reduction order.
    //   jobs_per_worker defaults to hardware_concurrency() (fallback 4);
    //   that is a HEURISTIC, not part of the reproducibility contract.
    // ============================================================
    struct scheduler
    {
    private:
        static constexpr std::size_t min_width = 4;

        static std::size_t default_hw() noexcept
        {
            const std::size_t h = std::thread::hardware_concurrency();
            return h == 0 ? 4 : h;
        }
        std::size_t hw = default_hw();
        std::size_t total = 0;
        std::size_t width_ = min_width;

    public:
        scheduler() = default;

        scheduler(std::size_t total_, std::size_t W_) noexcept
            : total(total_)
        {
            const std::size_t jobs = std::max<std::size_t>(1, W_) * hw;
            const std::size_t w = (total + jobs - 1) / jobs;
            width_ = std::max<std::size_t>(min_width, w);
        }

        scheduler(std::size_t total_, std::size_t W_,
            std::size_t jobs_per_worker) noexcept
            : total(total_)
        {
            const std::size_t jobs = std::max<std::size_t>(1, W_)
                * std::max<std::size_t>(1, jobs_per_worker);
            const std::size_t w = (total + jobs - 1) / jobs;
            width_ = std::max<std::size_t>(min_width, w);
        }

        std::size_t width() const noexcept { return width_; }
        std::size_t njob() const noexcept { return (total + width_ - 1) / width_; }
        std::size_t njob(std::size_t w) const noexcept
        {
            const std::size_t u = w == 0 ? 1 : w;
            return (total + u - 1) / u;
        }

        scheduler width_for(std::size_t cost_per_item) const noexcept
        {
            scheduler out = *this;
            if (cost_per_item > 1)
            {
                out.width_ = std::max<std::size_t>(min_width, width_ / cost_per_item);
            }
            return out;
        }
    };

    // ============================================================
    // seed: anchored on GLOBAL index i, independent of scheduler.
    //   No state -> free functions (a struct would hold nothing).
    // ============================================================
    inline std::uint64_t seed_for(std::uint64_t base, std::size_t i) noexcept
    {
        return lib::derive_seed(base, static_cast<std::uint64_t>(i));
    }
    inline lib::gen_xoshiro256pp<std::uint64_t>
        spawn(std::uint64_t base, std::size_t i)
    {
        return lib::gen_xoshiro256pp<std::uint64_t>(seed_for(base, i));
    }

    // ============================================================
    // reduce: Neumaier compensated two-pass, strict i order.
    //   returns summary<T> carrying n/mean/m2.
    //   This is the ONLY reduction path for a single experiment WITHIN the tiled
    //   path; montecarlofp_par::run_until_impl's inline round-moment accumulation
    //   is the declared adaptive-loop exception (see that header).
    // ============================================================
    template <class T>
    inline summary<T> reduce(const std::vector<T>& v)
    {
        summary<T> out;
        const std::size_t n = v.size();
        if (n == 0) { return out; }

        using S = std::common_type_t<T, double>;
        const S inv_n = S(1) / static_cast<S>(n);

        S s = 0, c = 0;
        for (std::size_t i = 0; i < n; ++i)
        {
            const S x = static_cast<S>(v[i]);
            const S t = s + x;
            if (std::fabs(s) >= std::fabs(x)) { c += (s - t) + x; }
            else { c += (x - t) + s; }
            s = t;
        }
        const S mean = (s + c) * inv_n;

        S s2 = 0, c2 = 0;
        for (std::size_t i = 0; i < n; ++i)
        {
            const S d = static_cast<S>(v[i]) - mean;
            const S x = d * d;
            const S t = s2 + x;
            if (std::fabs(s2) >= std::fabs(x)) { c2 += (s2 - t) + x; }
            else { c2 += (x - t) + s2; }
            s2 = t;
        }

        out.n = n;
        out.mean = static_cast<T>(mean);
        out.m2 = static_cast<T>(s2 + c2);
        return out;
    }
}
