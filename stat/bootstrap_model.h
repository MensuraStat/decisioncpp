#pragma once

/* model */

#include <algorithm>
#include <cmath>
#include "xoshiro256pp.h"
#include "bootstrap.h"
#include "tools.h"

namespace lib
{
    namespace math
    {
        template <lib::is_float_point T = long double>
        struct empirical
        {
            using value_type = T;
            struct parameter { using value_type = T; };
            empirical() = default;
            explicit empirical(std::span<const T> x)
                : x_(std::make_shared<const std::vector<T>>(x.begin(), x.end())) {
            }
            explicit empirical(std::vector<T> x)
                : x_(std::make_shared<const std::vector<T>>(std::move(x))) {
            }
            static parameter fit(std::span<const T>) { return parameter{}; }
            empirical with(parameter) const { return *this; }

            template <class URBG>
            std::vector<T> sample(lib::gen_xoshiro256pp<URBG>& rng, size_t n) const
            {
                if (!x_ || x_->empty()) { return {}; }
                const size_t m = x_->size();
                const size_t k = (n == 0) ? m : n;
                std::vector<T> out(k);
                for (auto& v : out)
                {
                    using U = decltype(rng.get_number());
                    const U  r = rng.get_number();
                    const uint64_t idx = lib::mulhi64(r, static_cast<uint64_t>(m));
                    v = (*x_)[static_cast<size_t>(idx)];
                }
                return out;
            }
            size_t size() const { return x_ ? x_->size() : 0; }
        private:
            std::shared_ptr<const std::vector<T>> x_;
        };

        template <lib::is_float_point T = long double, class D = empirical<T>>
        struct bootstrap_model
        {
            using distribution_type = D;
            bootstrap_model() = default;
            explicit bootstrap_model(D d) : dist(std::move(d)) {}

            template <class Stat>
            auto fit(std::span<const T> x, size_t B, Stat&& stat, uint64_t seed = 0) const
            {
                if (x.empty()) { throw std::invalid_argument("bootstrap_model::fit: empty data"); }
                auto theta = D::fit(std::vector<T>(x.begin(), x.end()));
                D fitted(x);
                lib::math::bootstrap<T> b(B, seed);
                b.incoming(fitted.with(theta), B, std::forward<Stat>(stat), x.size());
                return b;
            }
            template <class Param, class Stat>
            auto fit_with(const Param& theta, size_t n, size_t B, Stat&& stat, uint64_t seed = 0) const
            {
                if (n == 0) { throw std::runtime_error("error : n must > 0"); }
                lib::math::bootstrap<T> b(B, seed);
                b.incoming(dist.with(theta), B, std::forward<Stat>(stat), n);
                return b;
            }
        private:
            D dist{};
        };
    }
}