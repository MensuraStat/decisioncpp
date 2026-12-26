#pragma once

#include <cstddef>
#include <cmath>
#include <vector>
#include <span>
#include <stdexcept>
#include <limits>
#include "tools.h"
#include "mcmc.h"

/// @note  Gamma-Poisson conjugate, rate parameterisation (NOT shape-scale).
///        prior lambda ~ Gamma(alpha, beta); beta has the SAME unit as t (time_window).
///        log_pi is the unnormalized log kernel; the normalising constant a·log b − lgamma(a) is omitted (irrelevant for MCMC ratios)
///        likelihood k_i ~ Poisson(lambda * t_i), t_i > 0, k_i >= 0 (k=0 legal).
///        posterior lambda | k_1..k_n ~ Gamma(alpha + sum_k, beta + sum_t).
///        beta + sum_t is NOT beta + n; t carries the dimension.
///        -Inf from log_pi on lambda<=0 is a valid REJECT, not an error.
///        theta = log(lambda): +theta is the Jacobian, keep it or you sample another density.
///        Degenerate: bad hyper/t/overflow -> throw; reports never fake 0.
///        ------------------------------------------------------------------
///        Added density family (SIX functions), all full / normalised:
///          log_pdf = (a-1)ln(lambda) - b*lambda + a*ln(b) - lgamma(a)
///          pdf = exp(log_pdf); log_cdf = log P(a, b*lambda); cdf = exp(log_cdf)
///          log_sf = log Q(a, b*lambda); quantile = inverse of P, EXACT equal-tail.
///        log_pdf - log_pi == a*ln(b) - lgamma(a) (exact identity, golden-checkable).
///          NEVER use log_pi for pdf/cdf/quantile; the constant is only omitted there
///          because mcmc::run cancels it inside log_alpha.
///        log_cdf/log_sf: regularized incomplete gamma P(a,x) / Q(a,x), x = b*lambda.
///          series for x < a+1, Lentz continued fraction for x >= a+1,
///          max_iter = 1000, eps = 4*numeric_limits<T>::epsilon().
///          <cmath> has lgamma/tgamma but NO gammainc -> implemented privately here.
///          log_sf goes through Q directly, never 1-P cancellation (same habit as erfc).
///        quantile: bracket doubled from a/b, 200 bisection steps on P; p must be in (0,1).
///        off-support / underflow: log_pdf, log_cdf, log_sf(lambda=+Inf) -> -Inf (honest);
///          pdf/cdf = exp(log layer), NO clamp, so both layers agree on underflow.
///          log_sf(lambda <= 0) = 0 is a TRUE VALUE (Q(a,0)=1), not a degenerate fallback.
///        ------------------------------------------------------------------
///        MCMC PARTICIPATION (real symbol dependency, not just an include):
///          run_posterior(cfg, x0) constructs mcmc<T> on the stack and feeds
///            log_pi_theta_callable() to mcmc::run(log_pi, x0); returns mcmc_result<T>.
///            cfg.sigma = RW step in THETA space (NOT lambda space); cfg.seed == 0
///            is rejected here, because mcmc's ctor would fall back to lib::seed()
///            (clock ns + thread id + stack addr) and break reproducibility.
///            x0 must give a FINITE lp_x: mcmc::run calls check_isinf_or_isnan(lp_x)
///            at start; -Inf is a valid REJECT only for candidate lp_y inside the loop.
///            {0} means lambda=1. Kernel is stack-local, no chain state in this object.
///          posterior_summary / summarize_posterior consume mcmc_result via
///            axis(0) + ess_all + mean/variance free functions from mcmc.h:
///            mean_mc = mean(exp(theta_i)) pointwise, NEVER exp(mean(theta)) (Jensen);
///            mcse = sqrt(variance(theta)/ess); variance() uses n-1 while ess()
///            internally uses n, so MCSE follows the REPORT-layer n-1 convention.
///            ess<=0 or empty chain -> infinity, never 0/false.
///            Closed-form mean()/sd()/quantile() are reported ALONGSIDE, not replaced.
///            axis(0) is the theta chain; rhat belongs to bayesian_par (m>=2 chains),
///            a single chain would get the fake T(1) from rhat and is NOT produced here.

namespace lib
{
	namespace math
	{
		template <lib::is_float_point T = double>
		class bayesian
		{
			T alpha_, beta_;
			T sum_k_, sum_t_;

			static T checked(T v, const char* what)
			{
				if (!std::isfinite(v) || v <= T(0)) { throw std::invalid_argument(what); }
				return v;
			}
			static T ninf() { return -std::numeric_limits<T>::infinity(); }
			static T eps4() { return std::numeric_limits<T>::epsilon() * T(4); }

			// ---- regularized incomplete gamma, private machinery for the six ----
			static T gamma_p_series(T a, T x)
			{
				T sum = T(1) / a, del = sum, ap = a;
				for (int n = 0; n < 1000; ++n)
				{
					++ap;
					del *= x / ap;
					sum += del;
					if (std::fabs(del) < std::fabs(sum) * eps4()) { break; }
				}
				return sum * std::exp(-x + a * std::log(x) - std::lgamma(a));
			}
			static T gamma_q_cf(T a, T x)
			{
				const T tiny = std::numeric_limits<T>::min();
				T b = x + T(1) - a;
				if (std::fabs(b) < tiny) { b = tiny; }
				T c = T(1) / tiny;
				T d = T(1) / b;
				T h = d;
				for (int i = 1; i <= 1000; ++i)
				{
					const T an = -static_cast<T>(i) * (static_cast<T>(i) - a);
					b += T(2);
					d = an * d + b;  if (std::fabs(d) < tiny) { d = tiny; }
					c = b + an / c;  if (std::fabs(c) < tiny) { c = tiny; }
					d = T(1) / d;
					const T del = d * c;
					h *= del;
					if (std::fabs(del - T(1)) < eps4()) { break; }
				}
				return std::exp(-x + a * std::log(x) - std::lgamma(a)) * h;
			}
			static T gamma_p(T a, T x)
			{
				if (!(x > T(0))) { return T(0); }
				return x < a + T(1) ? gamma_p_series(a, x) : T(1) - gamma_q_cf(a, x);
			}
			static T gamma_q(T a, T x)
			{
				if (!(x > T(0))) { return T(1); }
				return x < a + T(1) ? T(1) - gamma_p_series(a, x) : gamma_q_cf(a, x);
			}

		public:
			bayesian(T alpha, T beta) : alpha_(alpha),
				beta_(beta), sum_k_(T(0)), sum_t_(T(0))
			{
				checked(alpha_, " Bayesian : alpha must be finite and > 0 ");
				checked(beta_, " Bayesian : beta must be finite and > 0 ");
			}

			T alpha() const noexcept { return alpha_; }
			T beta()  const noexcept { return beta_; }
			T sum_k() const noexcept { return sum_k_; }
			T sum_t() const noexcept { return sum_t_; }

			void update(std::size_t k, T t)
			{
				if (!(t > T(0)) || !std::isfinite(t))
				{
					throw std::invalid_argument("bayesian::update: t must be finite and > 0");
				}
				const T dk = static_cast<T>(k);
				const T next_k = sum_k_ + dk;
				const T next_t = sum_t_ + t;
				if (!std::isfinite(dk) || !std::isfinite(next_k) || !std::isfinite(next_t))
				{
					throw std::overflow_error("bayesian::update: sufficient statistic overflow");
				}
				sum_k_ = next_k;
				sum_t_ = next_t;
			}


			T shape() const noexcept { return alpha_ + sum_k_; }
			T rate()  const noexcept { return beta_ + sum_t_; }
			T mean()  const { return shape() / rate(); }
			T var()   const { return shape() / (rate() * rate()); }
			T sd()    const { return std::sqrt(shape()) / rate(); }
			T mode()  const { const T a = shape(); return a > T(1) ? (a - T(1)) / rate() : T(0); }

			T log_pi(T lambda) const
			{
				if (!(lambda > T(0)) || !std::isfinite(lambda))
				{
					return -std::numeric_limits<T>::infinity();
				}
				return (shape() - T(1)) * std::log(lambda) - rate() * lambda;
			}

			T log_pi_theta(T theta) const
			{
				const T lambda = std::exp(theta);
				if (!std::isfinite(lambda) || !(lambda > T(0)))
				{
					return -std::numeric_limits<T>::infinity();
				}
				return log_pi(lambda) + theta;
			}

			auto log_pi_theta_callable() const
			{
				return [p = *this](const std::vector<T>& x) -> T
					{
						if (x.empty()) { return -std::numeric_limits<T>::infinity(); }
						return p.log_pi_theta(x[0]);
					};
			}

			// ---- mcmc participation: result-returning functions ----
			mcmc_result<T> run_posterior(const mcmcconfig<T>& cfg,
				const std::vector<T>& x0) const
			{
				if (cfg.seed == 0)
				{
					throw std::invalid_argument("bayesian::run_posterior: cfg.seed must be explicit and non-zero");
				}
				if (x0.empty())
				{
					throw std::invalid_argument("bayesian::run_posterior: x0 must be non-empty");
				}
				mcmc<T> kernel(cfg);  
				return kernel.run(log_pi_theta_callable(), x0);
			}

			struct posterior_summary
			{
				mcmc_result<T> chain;
				T mean_closed;
				T sd_closed;   
				T mean_mc;  
				T ess_, mcse_theta , accept_rate;
				std::size_t n_rows;
			};

			posterior_summary summarize_posterior(const mcmcconfig<T>& cfg,
				const std::vector<T>& x0) const
			{
				const auto r = run_posterior(cfg, x0);
				const std::vector<T> th = r.axis(0);
				std::vector<T> lam; lam.reserve(th.size());
				for (T v : th) { lam.push_back(std::exp(v)); }
				const std::span<const T> sth(th.data(), th.size());
				const std::span<const T> slam(lam.data(), lam.size());
				const std::vector<T> e_all = lib::math::ess_all<T>(r);
				const T e = e_all.empty() ? T(0) : e_all[0];
				const T inf = std::numeric_limits<T>::infinity();

				posterior_summary s{};
				s.chain = r;
				s.mean_closed = mean();
				s.sd_closed = sd();
				s.mean_mc = th.empty() ? inf : lib::math::mean<T>(slam);
				s.ess_ = e;
				s.mcse_theta = (e > T(0) && !th.empty())
					? std::sqrt(lib::math::variance<T>(sth) / e) : inf;
				s.accept_rate = r.accept_rate;
				s.n_rows = r.n_rows;
				return s;
			}

			// ---- added six: full density family ----
			T log_pdf(T lambda) const
			{
				if (!(lambda > T(0)) || !std::isfinite(lambda)) { return ninf(); }
				const T a = shape(), b = rate();
				return (a - T(1)) * std::log(lambda) - b * lambda
					+ a * std::log(b) - std::lgamma(a);
			}
			T pdf(T lambda) const { return std::exp(log_pdf(lambda)); }

			T log_cdf(T lambda) const
			{
				if (!(lambda > T(0)) || !std::isfinite(lambda)) { return ninf(); }
				return std::log(gamma_p(shape(), rate() * lambda));
			}
			T cdf(T lambda) const { return std::exp(log_cdf(lambda)); }

			T log_sf(T lambda) const
			{
				if (!(lambda > T(0))) { return T(0); }         // Q(a,0)=1, true value
				if (!std::isfinite(lambda)) { return ninf(); }
				return std::log(gamma_q(shape(), rate() * lambda));
			}

			T quantile(T p) const
			{
				if (!(p > T(0)) || !(p < T(1)) || std::isnan(p))
				{
					throw std::invalid_argument("bayesian::quantile: p must be in (0,1)");
				}
				const T a = shape(), b = rate();
				T lo = T(0), hi = a / b;
				while (gamma_p(a, b * hi) < p)
				{
					hi *= T(2);
					if (!std::isfinite(hi)) { throw std::overflow_error("bayesian::quantile: bracket overflow"); }
				}
				for (int i = 0; i < 200; ++i)
				{
					const T mid = (lo + hi) * T(0.5);
					if (gamma_p(a, b * mid) < p) { lo = mid; }
					else { hi = mid; }
				}
				return (lo + hi) * T(0.5);
			}
		};
	}
}
