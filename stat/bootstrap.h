#pragma once

#include <vector>
#include <cmath>
#include <algorithm>
#include <numeric>
#include <cstdint>
#include <span>
#include <iterator>
#include <stdexcept>
#include <memory>
#include "xoshiro256pp.h"
#include "tools.h"
#include "welford.h"

/// @note
///   Resampling channels (the two incoming() overloads are disjoint):
///     (a) Nonparametric — incoming(IN, range, fn) with is_resampleable<IN>:
///         F̂ₙ, X* ~ i.i.d. F̂ₙ, drawn with pick_dist(0, n-1) (Lemire rejection, unbiased).
///         Used by bootstrap_par::run_pipeline -> fit / fit_process / fit_mean / fit_variance,
///         and by math::bootstrap when called directly with a vector/span.
///     (b) Distribution-driven — incoming(D, B, fn, n) with !is_resampleable<D>:
///         D only needs sample(gen_xoshiro256pp&, n) -> vector<T> (non-empty).
///         There is NO θ̂ fitting in this channel; the caller supplies an already-parameterised D,
///         e.g. via bootstrap_model::fit_with(theta, ...) or a custom D::with(param).
///         Used by bootstrap_model::fit (D = empirical<T>) and by the fit_with* family.
///         The normal / poisson types in this library do NOT yet satisfy this contract.
///         The older "Parametric: X* ~ D(θ̂), D = normal/poisson/..." wording was a roadmap,
///         not current API; only empirical<T> is wired today.
///   θ̂ fitting lives in bootstrap_model::fit: D::fit(...) -> theta, then D(x).with(theta).
///         For the default D = empirical<T>, parameter is empty and with() is identity,
///         so fit() produces the nonparametric bootstrap THROUGH CHANNEL (b).
///   Index note: (a) uses Lemire rejection in ran_xoshiro256pp::operator();
///         empirical<T>::sample in (b) uses plain mulhi64(r, m) without rejection.
///         They agree bit-for-bit when n is a power of two; otherwise they differ only
///         on the ~2^-64 rejection tail (negligible, but the two paths are not identical code).
///   Statistic θ̂* = s(X*)
///   Quantile: R-7 / type-7, idx = p*(n-1) linear interpolation
///   Interval: percentile / basic / bias_shift(SHIFT approximation, NOT Efron
///         BCa: no z0, no acceleration a), and bca_interval(theta_hat, a, alpha)
///         = real Efron BCa where a is the caller's JACKKNIFE estimate on the
///         ORIGINAL sample. The 2-argument bca_interval(theta_hat, alpha) is
///         deleted so alpha can never bind to the acceleration slot.
///   seed: 0 = fresh lib::seed() stream (library-wide convention). The serial
///         path reseeds from the seed verbatim; the tiled _par path
///         (bootstrap_par.h) uses lib::seed_for(base, i) per GLOBAL resample
///         index, so the two are DIFFERENT deterministic streams for EVERY
///         range, and (seed, range) alone reproduces the par result bit-for-bit
///         for any W / CHUNK.
///   Reuse: reset() reuses capacity, release() truly frees memory; sorted in process() is a snapshot,
///         merge() reorders it and clears get_all (only sorted carries forward)


namespace lib
{
    namespace math
    {
        template <lib::is_float_point T = double>
        struct bootstrap
        {
            explicit bootstrap(size_t max_ = 65536, uint64_t seed_ = 0)
                : max_storage(max_)
            {
                storage.reserve(max_storage);
                pick_dist.reseed(seed_ != 0 ? seed_ : lib::seed());
            }

            void rng_reseed(uint64_t s) { pick_dist.reseed(s != 0 ? s : lib::seed()); }
            uint64_t rng_state() const { return pick_dist.state(); }
            void rng_discard(uint64_t n) { pick_dist.discard(n); }
            lib::gen_xoshiro256pp<uint64_t>& rng_engine() { return pick_dist.rng_engine(); }

            template <lib::is_resampleable IN, typename Stat>
                requires std::same_as<lib::element_type_t<IN>, T>
            void incoming(const IN& data, size_t range, Stat&& fn)
            {
                require_contiguous<IN>();
                const size_t n = std::size(data);
                if (n == 0 || range == 0) { return; }
                std::span<const T> src(std::data(data), n);
                std::vector<T> get(n);
                if (range > max_storage - storage.size())
                {
                    throw std::invalid_argument("bootstrap: storage capacity exceeded; reset() or construct with a larger max_");
                }
                const size_t rounds = range;
                for (size_t i = 0; i < rounds; ++i)
                {
                    for (size_t j = 0; j < n; ++j)
                    {
                        get[j] = src[static_cast<size_t>(pick_dist(0, n - 1))];
                    }
                    T value = invoke_stat(fn, std::span<const T>(get.data(), get.size()));
                    lib::check_isinf_or_isnan(value);
                    storage.emplace_back(value);
                }
            }

            template <class D, typename Stat>
                requires (!lib::is_resampleable<D>)
            void incoming(D dist, size_t B, Stat&& fn, size_t n = 0)
            {
                if (B == 0) { return; }
                if (B > max_storage - storage.size())
                {
                    throw std::invalid_argument("bootstrap: storage capacity exceeded; reset() or construct with a larger max_");
                }
                const size_t rounds = B;
                for (size_t i = 0; i < rounds; ++i)
                {
                    auto get = dist.sample(pick_dist.rng_engine(), n);
                    if (get.empty()) { throw std::runtime_error("bootstrap: distribution produced an empty sample"); }
                    T value = invoke_stat(fn, std::span<const T>(get.data(), get.size()));
                    lib::check_isinf_or_isnan(value);
                    storage.emplace_back(value);
                }
            }

            void incoming_raw(std::vector<T> v)
            {
                if (v.size() > max_storage) { v.resize(max_storage); }
                storage = std::move(v);
            }

            size_t size() const { return storage.size(); }
            bool empty() const { return storage.empty(); }
            size_t max_size() const { return max_storage; }

            T sum() const
            {
                if (storage.empty()) { return NAN; }
                T r = 0;
                for (const auto& x : storage) { lib::check_isinf_or_isnan(x); r += x; }
                lib::check_isinf_or_isnan(r);
                return r;
            }
            T average() const
            {
                if (storage.empty()) { return NAN; }
                return sum() / T(storage.size());
            }
            T variance() const
            {
                if (storage.size() < 2) { return NAN; }
                lib::math::welford<T> w;
                for (const auto& x : storage) { w.incoming(x); }
                return w.variance_result();
            }

            std::vector<T> sorted() const
            {
                if (storage.empty()) { return {}; }
                std::vector<T> copy(storage.begin(), storage.end());
                std::sort(copy.begin(), copy.end());
                return copy;
            }
            template <class Out>
                requires lib::is_output_container<Out, std::vector<T>>
            Out sorted_as() const
            {
                if (storage.empty()) { return {}; }
                Out copy(storage.begin(), storage.end());
                std::sort(copy.begin(), copy.end());
                return copy;
            }

            T quantile(T location) const { return quantile_sorted(sorted(), location); }
            template <class S = std::vector<T>> 
            static T quantile_sorted(const S& s, T location)
            {
                if (s.empty()) { return NAN; }
                if (std::isnan(location)) { return NAN; }
                location = std::clamp(location, T(0), T(1));
                const size_t n = s.size();
                const T idx = location * T(n - 1);
                const size_t i = static_cast<size_t>(idx);
                if(i >= n - 1) { return s[s.size() - 1]; }
                const T frac = idx - T(i);
                return s[i] * (T(1) - frac) + s[i + 1] * frac;
            }
            std::pair<T, T> confidence_interval(T alpha = 0.05) const
            {
                auto s = sorted();
                return { quantile_sorted(s, alpha / 2), quantile_sorted(s, T(1) - alpha / 2) };
            }

            void reset() { storage.clear(); }
            void release()
            {
                std::vector<T>().swap(storage);
            }
            void shrink_to_fit() { storage.shrink_to_fit(); }

            const std::vector<T>& get_all() const { return storage; }
            template <class Out>
                requires lib::is_output_container<Out, std::vector<T>>
            Out get_all_as() const { return Out(storage.begin(), storage.end()); }

            // =====================================================================
        // get_all_process_impl: Interface surface同源 with bootstrap / bootstrap_model
        //   After merging single-threaded process() and _par, the same type is obtained,
        //     so the caller does not need two sets of code.
        //   All ranges are based on a sorted snapshot (ascending); merge() reorders it
        //   and clears get_all (only sorted carries forward).
            // =====================================================================
            template <class Out = std::vector<T>>
                requires lib::is_output_container<Out, std::vector<T>>
            struct get_all_process_impl
            {
                using value_type = T;

                T average = NAN, max = NAN, min = NAN, sum = NAN, variance = NAN;
                T median = NAN, iqr = NAN, standard_deviation = NAN, standard_error = NAN;
                Out sorted{};
                Out get_all{};

                get_all_process_impl() = default;
                explicit get_all_process_impl(const lib::math::bootstrap<T>& t)
                    : average(t.average())
                    , max(t.empty() ? NAN : *std::max_element(t.get_all().begin(), t.get_all().end()))
                    , min(t.empty() ? NAN : *std::min_element(t.get_all().begin(), t.get_all().end()))
                    , sum(t.sum())
                    , variance(t.variance())
                    , sorted(sorted_view(t))
                    , get_all(raw_view(t))
                {
                    recompute_from_sorted();
                }

                size_t size() const { return sorted.size(); }
                bool empty() const { return sorted.empty(); }

                T mean() const { return average; }
                T stddev() const { return standard_deviation; }
                T se() const { return standard_error; }
                T percentile(T p) const { return quantile(p); }

                T quantile(T location) const
                {
                    return bootstrap<T>::quantile_sorted(sorted, location);
                }
                std::pair<T, T> confidence_interval(T alpha = 0.05) const
                {
                    return { quantile(alpha / 2), quantile(T(1) - alpha / 2) };
                }
                std::pair<T, T> basic_interval(T theta_hat, T alpha = 0.05) const
                {
                    const T qlo = quantile(alpha / 2);
                    const T qhi = quantile(T(1) - alpha / 2);
                    return { T(2) * theta_hat - qhi, T(2) * theta_hat - qlo };
                }
                T bias(T theta_hat) const { return average - theta_hat; }

                std::pair<T, T> bias_corrected_interval(T theta_hat, T alpha = 0.05) const
                {
                    const T b = bias(theta_hat);
                    auto ci = confidence_interval(alpha);
                    return { ci.first - b, ci.second - b };
                }
                // NOT Efron BCa: bias_corrected_interval() subtracts the mean
                // bias from BOTH percentile endpoints; no z0, no acceleration a.
                // Named for what it does so callers cannot mistake it for BCa.
                std::pair<T, T> bias_shift_interval(T theta_hat, T alpha = 0.05) const
                {
                    return bias_corrected_interval(theta_hat, alpha);
                }

                // Real Efron BCa. acceleration a is the caller's JACKKNIFE estimate
                // on the original sample (not available in this report object).
                // z0 and the alpha-adjustment are computed here; Phi/Phi^-1 use
                // erfc + 200-step bisection on an adaptively expanded bracket
                // (no fixed [-12,12] saturation -- z0 = +/-inf is an OBSERVABLE
                // domain error, not a silently saturated -12).
                std::pair<T, T> bca_interval(T theta_hat, T acceleration, T alpha) const
                {
                    if (sorted.empty()) { return { NAN, NAN }; }
                    const auto phi = [](T z) { return T(0.5) * std::erfc(-z / std::sqrt(T(2))); };
                    const auto phi_inv = [&phi](T p)
                        {
                            if (!(p > T(0)) || !(p < T(1)))
                            {
                                throw std::domain_error("bca_interval: phi_inv argument must be in (0,1)");
                            }
                            T lo = T(-1), hi = T(1);
                            for (int g = 0; g < 64 && phi(lo) > p; ++g) { lo *= T(2); }
                            for (int g = 0; g < 64 && phi(hi) < p; ++g) { hi *= T(2); }
                            for (int i = 0; i < 200; ++i)
                            {
                                const T m = (lo + hi) * T(0.5);
                                if (phi(m) < p) { lo = m; }
                                else { hi = m; }
                            }
                            return (lo + hi) * T(0.5);
                        };
                    const size_t less = static_cast<size_t>(
                        std::lower_bound(sorted.begin(), sorted.end(), theta_hat) - sorted.begin());
                    const T z0 = phi_inv(T(less) / T(sorted.size()));
                    const auto endpoint = [&](T za)
                    {
                        const T den = T(1) - acceleration * (z0 + za);
                        if (!(std::fabs(den) > std::numeric_limits<T>::epsilon()))
                           { throw std::domain_error("bca_interval: singular acceleration transform"); }
                       return quantile(phi(z0 + (z0 + za) / den));
                    };
                    return { endpoint(phi_inv(alpha / T(2))),
                    endpoint(phi_inv(T(1) - alpha / T(2))) };
                }
              // Guard: the old 2-argument bca_interval(theta_hat, alpha) must not
             // silently bind alpha to the acceleration slot.
                std::pair<T, T> bca_interval(T, T) const = delete;

                void merge(const get_all_process_impl& o)
                {
                    if (o.empty()) { return; }
                    sorted.insert(sorted.end(), o.sorted.begin(), o.sorted.end());
                    std::sort(sorted.begin(), sorted.end());

                    Out().swap(get_all);
                    recompute_from_sorted();
                }
                void merge(const bootstrap<T>& b)
                {
                    if (b.empty()) { return; }
                    auto s = b.sorted();
                    sorted.insert(sorted.end(), s.begin(), s.end());
                    std::sort(sorted.begin(), sorted.end());
                    Out().swap(get_all);
                    recompute_from_sorted();
                }
                void sort_sorted() { std::sort(sorted.begin(), sorted.end()); recompute_from_sorted(); }

            private:
                // Out is any sortable container constructible from (first,last);
                // never assume vector-specific construction or vector::back().
                static Out sorted_view(const lib::math::bootstrap<T>&t)
                {
                    Out o(t.get_all().begin(), t.get_all().end());
                    std::sort(o.begin(), o.end());
                    return o;
                }
                static Out raw_view(const lib::math::bootstrap<T>&t)
                {
                    return Out(t.get_all().begin(), t.get_all().end());
                }
                void recompute_from_sorted()
                {
                    if (sorted.empty()) { return; }
                    const size_t B = sorted.size();
                    min = sorted.front();
                    max = sorted.back();
                    sum = std::accumulate(sorted.begin(), sorted.end(), T(0));
                    average = sum / T(B);

                    T m = T(0), m2 = T(0);
                    for (size_t i = 0; i < B; ++i)
                    {
                        const T delta = sorted[i] - m;
                        m += delta / T(i + 1);
                        m2 += delta * (sorted[i] - m);
                    }
                    variance = (B > 1) ? m2 / T(B - 1) : NAN;
                    median = bootstrap<T>::quantile_sorted(sorted, T(0.5));
                    iqr = bootstrap<T>::quantile_sorted(sorted, T(0.75))
                        - bootstrap<T>::quantile_sorted(sorted, T(0.25));
                    if (!std::isnan(variance))
                    {
                        standard_deviation = std::sqrt(variance);
                        standard_error = standard_deviation / std::sqrt(T(B));   // s/√B
                    }
                }
            };
            using get_all_process = get_all_process_impl<>;

            get_all_process process() const { return get_all_process(*this); }
        private:
            lib::ran_xoshiro256pp<uint64_t> pick_dist;

            template <class Fn>
            static T invoke_stat(Fn& fn, std::span<const T> s)
            {
                if constexpr (std::is_invocable_v<Fn&, std::span<const T>>) { return fn(s); }
                else if constexpr (std::is_invocable_v<Fn&, const T*, size_t>) { return fn(s.data(), s.size()); }
                else { const std::vector<T> tmp(s.begin(), s.end()); return fn(tmp); }
            }
            template <class IN>
            static void require_contiguous()
            {
                static_assert(std::contiguous_iterator<lib::iterator_t<IN>>,
                    "bootstrap requires contiguous storage; use vector/array/C-array/span");
            }

            size_t max_storage;
            std::vector<T> storage;
        };
    }
}