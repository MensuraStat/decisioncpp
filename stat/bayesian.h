#pragma once

#include <cstddef>
#include <cmath>
#include <vector>
#include <span>
#include <utility>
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
///          log_sf = log Q(a, b*lambda); quantile = inverse of P,
///            numerically exact to bisection tolerance (NOT algebraically exact).
///        log_pdf - log_pi == a*ln(b) - lgamma(a) (exact identity, golden-checkable).
///          NEVER use log_pi for pdf/cdf/quantile; the constant is only omitted there
///          because mcmc::run cancels it inside log_alpha.
///        log_cdf/log_sf: regularized incomplete gamma P(a,x) / Q(a,x), x = b*lambda.
///          <cmath> has lgamma/tgamma but NO gammainc -> implemented privately here.
///          gamma_pq(a,x) returns (P,Q) from ONE of THREE paths, in this order:
///             (1) a >= 100 && |x-a| <= 4*sqrt(a) -> Temme eta transform + fixed
///                48-point Gauss-Legendre quadrature (see below). Q is computed
///                DIRECTLY from the complementary integral, NEVER as 1 - P.
///                Cost is O(1) in a; no front cancellation, no O(sqrt(a)) series.
///                NOTE this path may cover x >= a+1 (near the central region).
///            (2) x < a+1 -> positive-term series for P, then Q = 1 - P.
///                P is far from 1 here only for small a; for the FAR LEFT TAIL of
///                large a the front (-x + a*log(x) - lgamma(a)) still suffers O(a)
///                cancellation, so log_cdf there is NOT full precision (log_sf is
///                exact there, since P << 1 => Q ~ 1). Declared, not implied.
///            (3) x >= a+1 -> Lentz continued fraction for Q, then P = 1 - Q.
///          Convergence: eps = 4*numeric_limits<T>::epsilon() everywhere;
///            series limit = 20*sqrt(a) + 1000 (measured need ~7.3*sqrt(a)),
///            CF limit = 1000. BOTH throw std::domain_error when exhausted:
///            no silent truncation, no fake 0 -- degenerate must be observable.
///          Central-branch thresholds (declared, not implied):
///           a >= 100          : series / CF front = -x + a * log(x) - lgamma(a)
///                              already loses ~4 digits by a = 1000 (measured
///                              rel.err ~1.7e-12 at a = 999, x ~ a); the
///                              Stirling series in R(a) is accurate to <1e-20
///                              at a = 100, so the asymptotics win here.
///                              Measured: a=999,x~a goes 1.7e-12 -> 7e-15.
///            |x-a| <= 4*sqrt(a): keeps |t| = |eta|*sqrt(a/2) <= ~2.83, so the
///                              quadrature intervals stay well inside [-10,10].
///            L = 10            : exp(-100) truncation of exp(-v^2), far below eps4.
///            GLN = 48          : Gauss-Legendre nodes/weights on [-1,1], inlined
///                              as static constexpr T tables to preserve
///                              single-file copyability / zero third-party deps.
///                              32 points already reach ~1e-11; 48 is conservative.
///        quantile: bracket doubled from a / b, 200 bisection steps; p must be in(0, 1).
///          Bisection uses the SMALL tail: P for p<=0.5, log Q for p>0.5, so
///          p->1 no longer saturates 1-p inside P (was ~2.6e-8 relative error).
///        off-support / underflow (honest, NO clamp):
///          log_pdf(+Inf) -> -Inf; log_cdf(+Inf) -> 0 (P=1, TRUE VALUE);
///          log_sf(+Inf)  -> -Inf (Q=0);
///          log_cdf(lambda <= 0) -> -Inf; log_sf(lambda <= 0) = 0
///            (Q(a,0)=1, TRUE VALUE, not a degenerate fallback);
///          NaN: log_cdf(NaN) -> -Inf, log_sf(NaN) -> 0 (falls through the
///            lambda>0 guard). ASYMMETRICAL -- declared so the two log layers
///            are not mistaken for a matched pair at NaN.
///          pdf/cdf = exp(log layer), so both layers agree on underflow.
///        ------------------------------------------------------------------
///        MCMC PARTICIPATION (real symbol dependency, not just an include):
///          run_posterior(cfg, x0) constructs mcmc<T> on the stack and feeds
///            log_pi_theta_callable() to mcmc::run(log_pi, x0); returns mcmc_result<T>.
///            cfg.sigma = RW step in THETA space (NOT lambda space); cfg.seed == 0
///            draws a fresh lib::seed() stream (clock ns + thread id + stack addr)
///            via mcmc's ctor -- 0 = fresh lib::seed() stream (library-wide
///            convention), not a rejection. Explicit non-zero seed to reproduce.
///            x0 must give a FINITE lp_x: mcmc::run calls check_isinf_or_isnan(lp_x)
///            at start; -Inf is a valid REJECT only for candidate lp_y inside the loop.
///            {0} means lambda=1. Kernel is stack-local, no chain state in this object.
///          posterior_summary / summarize_posterior consume mcmc_result via
///            axis(0) + ess_all + mean/variance free functions from mcmc.h:
///            mean_mc = mean(exp(theta_i)) pointwise, NEVER exp(mean(theta)) (Jensen);
///            posterior_summary reports TWO MCSE fields on DIFFERENT scales:
///            mcse_theta = sqrt(variance(theta)/ess), theta space, diagnostic only;
///            mcse_lambda = sqrt(variance(exp theta)/ess), lambda space, aligned
///            with the parallel mcse() in mcmc_par/bayesian_par -- pair it with mean_mc.
///            variance() uses n-1 while ess() internally uses n, so both follow the
///            REPORT-layer n-1 convention (heuristic: ESS is taken from the theta chain).
///            ess<=0 or empty chain -> infinity, never 0/false.
///            Closed-form mean()/sd()/quantile() are reported ALONGSIDE, not replaced.
///              axis(0) is the theta chain; rhat belongs to bayesian_par
///            (m >= 2 chains). lib::math::rhat now rejects m < 2 / chain
///            length < 2 instead of faking T(1); a single chain is still NOT
///            produced here.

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

			static T gamma_p_series_log(T a, T x)
			{
				T sum = T(1) / a, del = sum, ap = a;
				const int limit = static_cast<int>(T(20) * std::sqrt(a)) + 1000;
				bool converged = false;
				for (int n = 0; n < limit; ++n)
				{
					++ap;
					del *= x / ap;
					sum += del;
					if (std::fabs(del) < std::fabs(sum) * eps4()) { converged = true; break; }
				}
				if (!converged)
				{
					throw std::domain_error("bayesian: gamma_p_series did not converge");
				}
				const T front = -x + a * std::log(x) - std::lgamma(a);
				return front + std::log(sum);
			}

			static T gamma_p_series(T a, T x)
			{
				return std::exp(gamma_p_series_log(a, x));
			}
			static T gamma_q_cf_log(T a, T x)
			{
				const T tiny = std::numeric_limits<T>::min();
				T b = x + T(1) - a;
				if (std::fabs(b) < tiny) { b = tiny; }
				T c = T(1) / tiny;
				T d = T(1) / b;
				T h = d;
				bool cf_converged = false;
				for (int i = 1; i <= 1000; ++i)
				{
					const T an = -static_cast<T>(i) * (static_cast<T>(i) - a);
					b += T(2);
					d = an * d + b;  if (std::fabs(d) < tiny) { d = tiny; }
					c = b + an / c;  if (std::fabs(c) < tiny) { c = tiny; }
					d = T(1) / d;
					const T del = d * c;
					h *= del;
					if (std::fabs(del - T(1)) < eps4()) { cf_converged = true; break; }
				}
				if (!cf_converged)
				{
					throw std::domain_error("bayesian: gamma_q_cf did not converge");
				}
				if (!(h > T(0)))
				{
					throw std::domain_error("bayesian: gamma_q_cf produced a non-positive h");
				}
				return -x + a * std::log(x) - std::lgamma(a) + std::log(h);
			}
			static T gamma_q_cf(T a, T x)
			{
				return std::exp(gamma_q_cf_log(a, x));
			}
			static constexpr int GLN = 48;
			static constexpr T GLX[GLN] = {
				static_cast<T>(-9.98771007252426068e-01), static_cast<T>(-9.93530172266350764e-01), static_cast<T>(-9.84124583722826851e-01), static_cast<T>(-9.70591592546247384e-01),
				static_cast<T>(-9.52987703160430799e-01), static_cast<T>(-9.31386690706554221e-01), static_cast<T>(-9.05879136715569633e-01), static_cast<T>(-8.76572020274247854e-01),
				static_cast<T>(-8.43588261624393487e-01), static_cast<T>(-8.07066204029442624e-01), static_cast<T>(-7.67159032515740358e-01), static_cast<T>(-7.24034130923814745e-01),
				static_cast<T>(-6.77872379632663891e-01), static_cast<T>(-6.28867396776513710e-01), static_cast<T>(-5.77224726083972683e-01), static_cast<T>(-5.23160974722232996e-01),
				static_cast<T>(-4.66902904750958414e-01), static_cast<T>(-4.08686481990716721e-01), static_cast<T>(-3.48755886292160810e-01), static_cast<T>(-2.87362487355455554e-01),
				static_cast<T>(-2.24763790394689023e-01), static_cast<T>(-1.61222356068891737e-01), static_cast<T>(-9.70046992094626970e-02), static_cast<T>(-3.23801709628694090e-02),
				static_cast<T>(3.23801709628694090e-02), static_cast<T>(9.70046992094626970e-02), static_cast<T>(1.61222356068891737e-01), static_cast<T>(2.24763790394689023e-01),
				static_cast<T>(2.87362487355455554e-01), static_cast<T>(3.48755886292160810e-01), static_cast<T>(4.08686481990716721e-01), static_cast<T>(4.66902904750958414e-01),
				static_cast<T>(5.23160974722232996e-01), static_cast<T>(5.77224726083972683e-01), static_cast<T>(6.28867396776513710e-01), static_cast<T>(6.77872379632663891e-01),
				static_cast<T>(7.24034130923814745e-01), static_cast<T>(7.67159032515740358e-01), static_cast<T>(8.07066204029442624e-01), static_cast<T>(8.43588261624393487e-01),
				static_cast<T>(8.76572020274247854e-01), static_cast<T>(9.05879136715569633e-01), static_cast<T>(9.31386690706554221e-01), static_cast<T>(9.52987703160430799e-01),
				static_cast<T>(9.70591592546247384e-01), static_cast<T>(9.84124583722826851e-01), static_cast<T>(9.93530172266350764e-01), static_cast<T>(9.98771007252426068e-01),
			};
			static constexpr T GLW[GLN] = {
				static_cast<T>(3.15334605230927975e-03), static_cast<T>(7.32755390127575335e-03), static_cast<T>(1.14772345792341322e-02), static_cast<T>(1.55793157229427524e-02),
				static_cast<T>(1.96161604573553104e-02), static_cast<T>(2.35707608393246615e-02), static_cast<T>(2.74265097083571455e-02), static_cast<T>(3.11672278327978503e-02),
				static_cast<T>(3.47772225647705394e-02), static_cast<T>(3.82413510658308545e-02), static_cast<T>(4.15450829434648450e-02), static_cast<T>(4.46745608566941690e-02),
				static_cast<T>(4.76166584924905337e-02), static_cast<T>(5.03590355538542089e-02), static_cast<T>(5.28901894851937088e-02), static_cast<T>(5.51995036999841787e-02),
				static_cast<T>(5.72772921004029156e-02), static_cast<T>(5.91148396983953717e-02), static_cast<T>(6.07044391658937005e-02), static_cast<T>(6.20394231598924983e-02),
				static_cast<T>(6.31141922862538535e-02), static_cast<T>(6.39242385846480327e-02), static_cast<T>(6.44661644359499769e-02), static_cast<T>(6.47376968126837649e-02),
				static_cast<T>(6.47376968126837649e-02), static_cast<T>(6.44661644359499769e-02), static_cast<T>(6.39242385846480327e-02), static_cast<T>(6.31141922862538535e-02),
				static_cast<T>(6.20394231598924983e-02), static_cast<T>(6.07044391658937005e-02), static_cast<T>(5.91148396983953717e-02), static_cast<T>(5.72772921004029156e-02),
				static_cast<T>(5.51995036999841787e-02), static_cast<T>(5.28901894851937088e-02), static_cast<T>(5.03590355538542089e-02), static_cast<T>(4.76166584924905337e-02),
				static_cast<T>(4.46745608566941690e-02), static_cast<T>(4.15450829434648450e-02), static_cast<T>(3.82413510658308545e-02), static_cast<T>(3.47772225647705394e-02),
				static_cast<T>(3.11672278327978503e-02), static_cast<T>(2.74265097083571455e-02), static_cast<T>(2.35707608393246615e-02), static_cast<T>(1.96161604573553104e-02),
				static_cast<T>(1.55793157229427524e-02), static_cast<T>(1.14772345792341322e-02), static_cast<T>(7.32755390127575335e-03), static_cast<T>(3.15334605230927975e-03),
			};

			// ---- large-shape central branch (Temme's eta transform) ----
			// Dimensionless formulation: NO front cancellation, NO O(sqrt(a)) iteration.
			// Everything is an O(1) ratio, so a never enters as a large absolute term.
			//   P(a,x) = R(a)/sqrt(pi) * int_{-10}^{t} exp(-v^2) g(v) dv   (truncated)
			//   Q(a,x) = R(a)/sqrt(pi) * int_{t}^{10} exp(-v^2) g(v) dv   (DIRECT, not 1-P)
			//   t = eta*sqrt(a/2), eta = sign(y-1)*sqrt(2(y-1-log1p(y-1))), y=x/a
			//   g(v) = eta/delta, delta-log1p(delta)=eta^2/2, eta=v*sqrt(2/a)
			//   R(a) = a^a e^-a sqrt(2pi/a)/Gamma(a), Stirling series (no lgamma cancellation)
			// Fixed 48-point Gauss-Legendre on [-10,t] and [t,10]; cost independent of a.
			// L=10 truncates exp(-v^2) at exp(-100) (<< eps4); GLN=48 is a
			// conservative order (32 already reaches ~1e-11). Nodes/weights are
			// inlined above as static constexpr T to keep this header standalone.
			// g_of uses the small-eta expansion 1 - eta/3 + eta^2/12 near eta=0,
			// where Newton on delta would suffer front cancellation / division by delta.
			static T stirling_R(T a)
			{
				const T ia = T(1) / a, ia2 = ia * ia;
				return std::exp(-ia * (T(1) / 12 - ia2 * (T(1) / 360
					- ia2 * (T(1) / 1260 - ia2 / 1680))));
			}
			static T solve_delta(T eta)
			{
				const T target = eta * eta / 2;
				T d = eta + eta * eta / 3;
				for (int i = 0; i < 4; ++i)
				{
					const T f = d - std::log1p(d) - target;
					d -= f * (T(1) + d) / d;
				}
				return d;
			}
			static T g_of(T v, T a)
			{
				const T eta = v * std::sqrt(T(2) / a);
				// Newton on delta-log1p(delta)=eta^2/2 loses all precision as eta->0
				// (front cancellation + division by delta). Use Temme's small-eta
				// expansion: delta = eta(1 + eta/3 + eta^2/36 + ...), g = eta/delta.
				if (std::fabs(eta) < std::sqrt(std::numeric_limits<T>::epsilon()))
				{
					return T(1) - eta / T(3) + eta * eta / T(12);
				}
				return eta / solve_delta(eta);
			}
			static std::pair<T, T> pq_asympt(T a, T x)
			{
				const T d0 = (x - a) / a;
				const T eta = (d0 >= T(0) ? T(1) : T(-1))
					* std::sqrt(T(2) * std::fabs(d0 - std::log1p(d0)));
				const T t = eta * std::sqrt(a / 2);
				const T L = T(10);
				const T R = stirling_R(a);
				T ip = T(0), iq = T(0);
				for (int k = 0; k < GLN; ++k)
				{
					const T vp = T(0.5) * (t + L) * GLX[k] + T(0.5) * (t - L);
					ip += T(0.5) * (t + L) * GLW[k] * std::exp(-vp * vp) * g_of(vp, a);
					const T vq = T(0.5) * (L - t) * GLX[k] + T(0.5) * (L + t);
					iq += T(0.5) * (L - t) * GLW[k] * std::exp(-vq * vq) * g_of(vq, a);
				}
				const T c = R / std::sqrt(T(3.14159265358979323846));
				return { c * ip, c * iq };
			}
			static std::pair<T, T> gamma_pq(T a, T x)
			{
				if (!(x > T(0))) { return { T(0), T(1) }; }
				// a>=100 gates the asymptotics; 4*sqrt(a) keeps |t| <= ~2.83 << L=10.
				if (a >= T(100) && std::fabs(x - a) <= T(4) * std::sqrt(a))
				{
					return pq_asympt(a, x);
				}
				if (x < a + T(1))
				{
					const T p = gamma_p_series(a, x);
					return { p, T(1) - p };
				}
				const T q = gamma_q_cf(a, x);
				return { T(1) - q, q };
			}

			static T gamma_p(T a, T x) { return gamma_pq(a, x).first; }
			static T gamma_q(T a, T x) { return gamma_pq(a, x).second; }
			// Log-domain counterpart of gamma_pq. Same three dispatch paths,
            // but the two non-central branches return front + log(series/CF)
            // instead of exp(front) * (series/CF); the complementary tail is
            // recovered with log1p(-exp(...)) so no P/Q is ever formed before
           // its logarithm is taken. Q in the central branch is still computed
           // DIRECTLY from the complementary integral, never as 1 - P.
			static std::pair<T, T> gamma_log_pq(T a, T x)
			{
				if (!(x > T(0))) { return { ninf(), T(0) }; }
				if (!std::isfinite(x)) { return { T(0), ninf() }; }
				if (a >= T(100) && std::fabs(x - a) <= T(4) * std::sqrt(a))
				{
					const auto pq = pq_asympt(a, x);
					return { std::log(pq.first), std::log(pq.second) };
				}
				if (x < a + T(1))
				{
					const T lp = gamma_p_series_log(a, x);
					const T pp = std::exp(lp);
					return { lp, pp > T(0) ? (pp < T(1) ? std::log1p(-pp) : ninf()) : T(0) };
				}
				const T lq = gamma_q_cf_log(a, x);
				const T qq = std::exp(lq);
				return { qq > T(0) ? (qq < T(1) ? std::log1p(-qq) : ninf()) : T(0), lq };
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
				T ess_, mcse_theta, accept_rate;
				T mcse_lambda;                    // lambda-space, comparable with parallel mcse()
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
				s.mcse_lambda = (e > T(0) && !lam.empty())
					? std::sqrt(lib::math::variance<T>(slam) / e) : inf;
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
				if (!std::isfinite(lambda)) return lambda > T(0) ? T(0) : ninf();
				if (!(lambda > T(0))) return ninf();
				return gamma_log_pq(shape(), rate() * lambda).first;
			}
			T cdf(T lambda) const { return std::exp(log_cdf(lambda)); }

			T log_sf(T lambda) const
			{
				if (!(lambda > T(0))) { return T(0); }         // Q(a,0)=1, true value
				if (!std::isfinite(lambda)) { return ninf(); }
				return gamma_log_pq(shape(), rate() * lambda).second;
			}

			T quantile(T p) const
			{
				if (!(p > T(0)) || !(p < T(1)) || std::isnan(p))
				{
					throw std::invalid_argument("bayesian::quantile: p must be in (0,1)");
				}
				const T a = shape(), b = rate();
			    // Bisection (and bracketing) always compares the SMALL tail:
				// P for p <= 0.5, log Q for p > 0.5. gamma_p -> 1 saturate
			    // 1-p in double, which cost ~2.6e-8 relative error near p = 1-1e-10.
			    const bool upper = (p > T(0.5));
				const T tail = upper ? (T(1) - p) : p;
				const T ltail = upper ? std::log(tail) : T(0);
				const auto below = [&](T lambda) -> bool
			    {
					return upper
						? (gamma_log_pq(a, b * lambda).second > ltail)
					 : (gamma_p(a, b * lambda) < tail);
			    };
				T lo = T(0), hi = a / b;
				while (below(hi))
				{
					hi *= T(2);
					if (!std::isfinite(hi)) { throw std::overflow_error("bayesian::quantile: bracket overflow"); }
				}
				for (int i = 0; i < 200; ++i)
				{
					const T mid = (lo + hi) * T(0.5);
					if (below(mid)) { lo = mid; }
					else { hi = mid; }
				}
				return (lo + hi) * T(0.5);
			}
		};
	}
}