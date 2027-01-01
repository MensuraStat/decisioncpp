#pragma once

#include <vector>
#include <thread>
#include <mutex>
#include <atomic>
#include <cmath>
#include <exception>
#include <cstdint>
#include <span>
#include <limits>
#include <algorithm>
#include <memory>
#include <cstddef>
#include "linear_regression.h"
#include "regression_bootstrap.h"
#include "thread_runner.h"
#include "tools.h"
#include "xoshiro256pp.h"
#include "tile.h"

/// linear_regression_par.h -- parallel row-bootstrap OLS / WLS / Ridge
///
/// @note Contract (aligned with bootstrap_par.h):
///     seed_for(base, r) = derive_seed(base, r). Given the SAME (X, y, w,
///     lambda, has_intercept, alpha), (seed, B) reproduces bit-for-bit for
///     every W, nblk and chunk; chunk only decides claim width.
///   - 0 = fresh lib::seed() stream (library-wide convention); explicit non-zero
///     seed for reproducibility. generate/fit_bootstrap forward to run(), so the
///     guard lives once at base.
///   - Blocks claimed by atomic fetch_add, no static B/W split.
///   - Failed / non-finite replicates are NaN in flat_; result::failed() counts
///     the NaN entries (= failed rows * p), not the number of failed rows.
///   - result fields mirror math::regression_bootstrap::coeff_result:
///       beta_hat / sd / mcse / bias / ci / basic_ci / replicates / failed
///     `se` is only a compatibility alias of sd (never sd/sqrt(B)).
///
/// @note Ownership: get_all_ref() borrows flat_ (valid until next run()).
///   get_result() returns a SELF-OWNING snapshot: it copies flat_ and holds shared
///   ownership of X/y/w, so a result may safely outlive the executor, and the
///   w = {} default argument cannot dangle. score/log_likelihood/aic/bic
///   dereference *w_. get_result() throws before the first run()./

namespace lib
{
    namespace threadpool
    {
        template <lib::is_float_point T = double>
        class ols_regression
        {
            using math_model = lib::math::ols_regression<T>;

            lib::thread_runner work;
            std::mutex submit_mtx_;
            std::vector<T> flat_;                 // B x p, row-major
            std::shared_ptr<const lib::math::matrix<T>> X_;
            std::shared_ptr<const std::vector<T>> y_;
            std::shared_ptr<const std::vector<T>> w_;
            T lambda_{ T(0) };
            T alpha_{ T(0.05) };
            bool has_intercept_{ true };
            typename math_model::parameter full_; // complete fit
            size_t B_{ 0 }, p_{ 0 };
            uint64_t seed_{ 0 };

            static void check_args(const lib::math::matrix<T>& X, const std::vector<T>& y,
                const std::vector<T>& w, size_t B)
            {
                if (X.rows() == 0 || X.cols() == 0 || B == 0)
                    throw std::invalid_argument("ols_regression: empty input");
                if (y.size() != X.rows())
                    throw std::invalid_argument("ols_regression: y size mismatch");
                if (!w.empty() && w.size() != X.rows())
                    throw std::invalid_argument("ols_regression: w size mismatch");
            }

            static size_t chunk_for(size_t n, size_t p)
            {
                size_t c = 65536 / (n > 0 ? n : 1);
                if (c < 1) c = 1;
                if (c > 4096) c = 4096;
                (void)p;
                return c;
            }

        public:
            using parameter = typename math_model::parameter;

            explicit ols_regression(size_t n = std::thread::hardware_concurrency())
                : work(n == 0 ? 1 : n)
            {
                work.start();
            }
            ~ols_regression() = default;

            ols_regression(const ols_regression&) = delete;
            ols_regression& operator=(const ols_regression&) = delete;

            parameter fit(const lib::math::matrix<T>& X, const std::vector<T>& y,
                const std::vector<T>& w = {}, T lambda = T(0), bool has_intercept = true) const
            {
                return math_model::fit(X, y, w, lambda, has_intercept);
            }

            std::vector<T> run(const lib::math::matrix<T>& X, const std::vector<T>& y, size_t B,
                uint64_t seed = lib::seed(), const std::vector<T>& w = {}, T lambda = T(0),
                T alpha = T(0.05), bool has_intercept = true)
            {
                check_args(X, y, w, B);
                const size_t n = X.rows(), p = X.cols();

                std::lock_guard<std::mutex> sl(submit_mtx_);
                const size_t pool = work.pool_size();
                if (pool == 0) throw std::runtime_error("thread pool is stopped");

                const size_t chunk = chunk_for(n, p);
                const size_t nblk = (B + chunk - 1) / chunk;
                const size_t W = std::max<size_t>(1, std::min(pool, nblk)); 

                full_ = math_model::fit(X, y, w, lambda, has_intercept);
                auto Xc = std::make_shared<const lib::math::matrix<T>>(X);
                auto yc = std::make_shared<const std::vector<T>>(y);
                auto wc = std::make_shared<const std::vector<T>>(w);
                X_ = Xc; y_ = yc; w_ = wc;
                lambda_ = lambda; alpha_ = alpha; has_intercept_ = has_intercept;
                B_ = B; p_ = p; seed_ = seed;

                const uint64_t base = seed == 0 ? lib::seed() : seed;
                auto next = std::make_shared<std::atomic<size_t>>(0);
                auto out_buf = std::make_shared<std::vector<T>>(
                    B * p, std::numeric_limits<T>::quiet_NaN()); 
                const size_t nrows = n, ncols = p, Bv = B, ck = chunk, nb = nblk;
                const T lam = lambda;
                const bool hi = has_intercept;

                for (size_t i = 0; i < W; ++i)
                {
                    work.submit([Xc, yc, wc, next, out_buf,
                        nrows, ncols, Bv, ck, nb, base, lam, hi]
                        {
                            T* const out = out_buf->data();
                            std::vector<size_t> idx(nrows);
                            for (;;)
                            {
                                const size_t blk = next->fetch_add(1, std::memory_order_relaxed);
                                if (blk >= nb) break;

                                const size_t begin = blk * ck;
                                const size_t cnt = std::min(ck, Bv - begin);
                                for (size_t b = 0; b < cnt; ++b)
                                {
                                    auto rng = lib::spawn(base, begin + b);
                                    T* const dst = out + (begin + b) * ncols;
                                    try
                                    {
                                        for (size_t k = 0; k < nrows; ++k)
                                            idx[k] = static_cast<size_t>(
                                                lib::mulhi64(rng.get_number(), static_cast<uint64_t>(nrows)));
                                        lib::math::matrix<T> Xb(nrows, ncols);
                                        std::vector<T> yb(nrows), wb;
                                        if (!wc->empty()) wb.resize(nrows);
                                        for (size_t k = 0; k < nrows; ++k)
                                        {
                                            yb[k] = (*yc)[idx[k]];
                                            if (!wc->empty()) wb[k] = (*wc)[idx[k]];
                                            for (size_t j = 0; j < ncols; ++j)
                                                Xb(k, j) = (*Xc)(idx[k], j);
                                        }
                                        const auto bb = math_model::fit(Xb, yb, wb, lam, hi).beta;
                                        bool ok = bb.size() == ncols;
                                        for (size_t j = 0; ok && j < ncols; ++j)
                                            ok = std::isfinite(bb[j]);
                                        for (size_t j = 0; j < ncols; ++j)
                                            dst[j] = ok ? bb[j] : std::numeric_limits<T>::quiet_NaN();
                                    }
                                    catch (...)
                                    {
                                        for (size_t j = 0; j < ncols; ++j)
                                            dst[j] = std::numeric_limits<T>::quiet_NaN();
                                    }
                                }
                            }
                        }
                    );
                }
                work.wait_all();
                flat_ = std::move(*out_buf); 
                return flat_;
            }

            std::vector<T> generate(const lib::math::matrix<T>& X, const std::vector<T>& y, size_t B,
                uint64_t seed = lib::seed(), const std::vector<T>& w = {}, T lambda = T(0),
                T alpha = T(0.05), bool has_intercept = true)
            {
                return run(X, y, B, seed, w, lambda, alpha, has_intercept);
            }

            template <class Span>
                requires requires(Span s)
            {
                    { s.data() } -> std::convertible_to<T*>;
                    { s.size() } -> std::convertible_to<size_t>;
            }
            void fit_bootstrap(const lib::math::matrix<T>& X, const std::vector<T>& y, Span out,
                uint64_t seed = lib::seed(), const std::vector<T>& w = {}, T lambda = T(0),
                T alpha = T(0.05), bool has_intercept = true)
            {
                const size_t p = X.cols();
                if (p == 0 || out.size() % p != 0)
                    throw std::invalid_argument("fit_bootstrap: out.size() must be a multiple of p");
                auto v = run(X, y, out.size() / p, seed, w, lambda, alpha, has_intercept);
                std::copy(v.begin(), v.end(), out.data());
            }

            std::span<const T> get_all_ref() const noexcept
            {
                return std::span<const T>(flat_.data(), flat_.size());
            }

            // ---------------- result: mirrors coeff_result ----------------
            class result
            {
                std::shared_ptr<const std::vector<T>> flat_own_;  // owns the B x p snapshot
                std::span<const T> s_;                // view into *flat_own_
                std::shared_ptr<const lib::math::matrix<T>> X_;
                std::shared_ptr<const std::vector<T>> y_;
                std::shared_ptr<const std::vector<T>> w_;
                math_model model_;                    // built from COMPLETE fit
                parameter full_;
                T lambda_, alpha_;
                size_t B_, p_;

                static T quantile(const std::vector<T>& s, T q)
                {
                    if (s.empty()) return std::numeric_limits<T>::quiet_NaN();
                    if (std::isnan(q)) return std::numeric_limits<T>::quiet_NaN();
                    q = std::clamp(q, T(0), T(1));
                    const T idx = q * T(s.size() - 1);
                    const size_t i = static_cast<size_t>(idx);
                    if (i >= s.size() - 1) return s.back();
                    const T f = idx - T(i);
                    return s[i] * (T(1) - f) + s[i + 1] * f;
                }

                std::vector<T> clean(size_t j) const
                {
                    std::vector<T> v(B_);
                    for (size_t b = 0; b < B_; ++b) v[b] = s_[b * p_ + j];
                    v.erase(std::remove_if(v.begin(), v.end(),
                        [](T x) { return !std::isfinite(x); }), v.end());
                    return v;
                }
                size_t valid_count(size_t j) const
                {
                    size_t k = 0;
                    for (size_t b = 0; b < B_; ++b)
                        if (std::isfinite(s_[b * p_ + j])) ++k;
                    return k;
                }

            public:
                // Preferred: result owns everything it reads.
                result(std::shared_ptr<const std::vector<T>> snap,
                    std::shared_ptr<const lib::math::matrix<T>> X,
                    std::shared_ptr<const std::vector<T>> y,
                    std::shared_ptr<const std::vector<T>> w,
                    parameter full, T lambda, T alpha, size_t B, size_t p)
                    : flat_own_(std::move(snap))
                    , s_(flat_own_->data(), flat_own_->size())
                    , X_(std::move(X)), y_(std::move(y)), w_(std::move(w))
                    , model_(full)
                    , full_(std::move(full))
                    , lambda_(lambda), alpha_(alpha), B_(B), p_(p) {
                }

                // Compatibility overloads: deep-copy borrowed inputs, never retain them.
                result(std::span<const T> s, const lib::math::matrix<T>* X, const std::vector<T>* y,
                    const std::vector<T>* w, parameter full, T lambda, T alpha, size_t B, size_t p)
                    : result(std::make_shared<const std::vector<T>>(s.begin(), s.end()),
                        X ? std::make_shared<const lib::math::matrix<T>>(*X) : nullptr,
                        y ? std::make_shared<const std::vector<T>>(*y) : nullptr,
                        w ? std::make_shared<const std::vector<T>>(*w) : std::make_shared<const std::vector<T>>(),
                        std::move(full), lambda, alpha, B, p) {
                }

                result(std::span<const T> s, const lib::math::matrix<T>* X, const std::vector<T>* y,
                    const std::vector<T>* w, const std::vector<T>&, parameter full,
                    T lambda, T alpha, size_t B, size_t p)
                    : result(s, X, y, w, std::move(full), lambda, alpha, B, p) {
                }

                // ---- beta ----
                const std::vector<T>& beta()     const noexcept { return full_.beta; }
                const std::vector<T>& beta_hat() const noexcept { return full_.beta; }
                T beta(size_t j) const { return full_.beta.at(j); }
                size_t B() const noexcept { return B_; }
                size_t p() const noexcept { return p_; }
                T alpha() const noexcept { return alpha_; }

                // ---- replicates ----
                std::vector<T> replicates(size_t j) const
                {
                    std::vector<T> v(B_);
                    for (size_t b = 0; b < B_; ++b) v[b] = s_[b * p_ + j];
                    return v;
                }
                std::vector<std::vector<T>> replicates() const
                {
                    std::vector<std::vector<T>> out(p_);
                    for (size_t j = 0; j < p_; ++j) out[j] = replicates(j);
                    return out;
                }
                size_t failed() const noexcept
                {
                    size_t k = 0;
                    for (size_t b = 0; b < s_.size(); ++b)
                    {
                        if (!std::isfinite(s_[b])) { ++k; }
                    }
                    return k;
                }

                // ---- uncertainty ----
                std::vector<T> sd() const                      // sd(beta*)
                {
                    std::vector<T> out(p_, std::numeric_limits<T>::quiet_NaN());
                    for (size_t j = 0; j < p_; ++j)
                    {
                        const auto v = clean(j);
                        if (v.size() < 2) continue;
                        T m = T(0), m2 = T(0);
                        for (size_t i = 0; i < v.size(); ++i)
                        {
                            const T d = v[i] - m;
                            m += d / T(i + 1);
                            m2 += d * (v[i] - m);
                        }
                        out[j] = std::sqrt(m2 / T(v.size() - 1));
                    }
                    return out;
                }
                std::vector<T> se() const { return sd(); }
                std::vector<T> mcse() const                    // sd/sqrt(B_valid)
                {
                    std::vector<T> out = sd();
                    for (size_t j = 0; j < p_; ++j)
                    {
                        if (std::isfinite(out[j]))
                        {
                            out[j] /= std::sqrt(T(valid_count(j)));
                        }
                    }
                    return out;
                }
                std::vector<T> bias() const
                {
                    std::vector<T> out(p_, std::numeric_limits<T>::quiet_NaN());
                    for (size_t j = 0; j < p_; ++j)
                    {
                        const auto v = clean(j);
                        if (v.empty()) continue;
                        T sum = T(0);
                        for (T x : v) sum += x;
                        out[j] = sum / T(v.size()) - full_.beta[j];
                    }
                    return out;
                }
                std::vector<std::pair<T, T>> ci() const
                {
                    std::vector<std::pair<T, T>> out(p_);
                    for (size_t j = 0; j < p_; ++j)
                    {
                        auto v = clean(j);
                        if (v.size() < 2)
                        {
                            const T nan = std::numeric_limits<T>::quiet_NaN();
                            out[j] = { nan, nan };
                            continue;
                        }
                        std::sort(v.begin(), v.end());
                        out[j] = { quantile(v, alpha_ / T(2)), quantile(v, T(1) - alpha_ / T(2)) };
                    }
                    return out;
                }
                std::vector<std::pair<T, T>> basic_ci() const
                {
                    auto c = ci();
                    for (size_t j = 0; j < p_; ++j)
                    {
                        if (std::isfinite(c[j].first))
                        {
                            c[j] = { T(2) * full_.beta[j] - c[j].second,
                                      T(2) * full_.beta[j] - c[j].first };
                        }
                    }
                    return c;
                }

                const math_model& model() const noexcept { return model_; }
                parameter fit() const { return full_; }
                std::vector<T> predict(const lib::math::matrix<T>& X) const { return model_.predict(X); }
                std::vector<T> score(const lib::math::matrix<T>& X, const std::vector<T>& y) const
                {
                    return model_.score(X, y, *w_, lambda_);
                }
                T log_likelihood(const std::vector<T>& y) const { return model_.log_likelihood(y, *w_); }
                T aic(const std::vector<T>& y) const { return model_.aic(y, *w_); }
                T bic(const std::vector<T>& y)  const { return model_.bic(y, *w_); }

                std::span<const T> get_all() const noexcept { return s_; }
                size_t size() const noexcept { return s_.size(); }
                bool empty() const noexcept { return s_.empty(); }
                const T* begin() const noexcept { return s_.data(); }
                const T* end()   const noexcept { return s_.data() + s_.size(); }
            };

            result get_result() const
            {
                if (B_ == 0 || !X_ || !y_ || !w_)
                {
                    throw std::logic_error("ols_regression: get_result() before run()");
                }
                auto snap = std::make_shared<const std::vector<T>>(flat_);
                return result(snap, X_, y_, w_, full_, lambda_, alpha_, B_, p_);
            }
        };
    }
}