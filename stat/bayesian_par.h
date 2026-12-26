#pragma once

#include <stdexcept>
#include <vector>
#include <cstdint>
#include "xoshiro256pp.h"
#include "tools.h"
#include "bayesian.h"
#include "mcmc_par.h"

/// This header file depends on mcmc_par.h
/// For more information, please refer to mcmc_par.h
namespace lib
{
	namespace threadpool
	{
		template <lib::is_float_point T = double>
		class bayesian
		{
			size_t W_;
			size_t m_;
			std::uint64_t seed_;

			lib::math::bayesian<T> model_;
			lib::threadpool::mcmc<T> run_mcmc;
		public:
			explicit bayesian(const lib::math::bayesian<T>& model,
				const lib::math::mcmcconfig<T>& cfg, size_t m,
				size_t W, std::uint64_t base_seed) :
				model_(model), run_mcmc(cfg, m, W, base_seed)
			{
				if (m < 2) { throw std::invalid_argument("bayesian_par: m must be >= 2"); }
			}
			void run_chains(const std::vector<T>& x0)
			{
				if (x0.empty()) { throw std::invalid_argument("error : x0 empty."); }
				run_mcmc.run_chains(model_.log_pi_theta_callable(), x0);
			}

			T shape() const noexcept { return model_.shape(); }
			T rate()  const noexcept { return model_.rate(); }
			T mean()  const { return model_.mean(); }
			T var()   const { return model_.var(); }
			T sd()    const { return model_.sd(); }
			T mode()  const { return model_.mode(); }
			T log_pdf(T lambda)  const { return model_.log_pdf(lambda); }
			T pdf(T lambda)      const { return model_.pdf(lambda); }
			T log_cdf(T lambda)  const { return model_.log_cdf(lambda); }
			T cdf(T lambda)      const { return model_.cdf(lambda); }
			T log_sf(T lambda)   const { return model_.log_sf(lambda); }
			T quantile(T p)      const { return model_.quantile(p); }
			T log_pi(T lambda)   const { return model_.log_pi(lambda); }

			// ---- chain diagnostics: forwarded from the owned executor ----
			T rhat() const { return run_mcmc.rhat(); }
			T ess(size_t j) const { return run_mcmc.ess(j); }
			T accept_rate(size_t j) const { return run_mcmc.accept_rate(j); }
			T mean_mc() const { return run_mcmc.mean_mc(); }
			T mcse()    const { return run_mcmc.mcse(); }
			size_t n_chains() const noexcept { return run_mcmc.n_chains(); }
			size_t n_rows()   const noexcept { return run_mcmc.n_rows(); }
			std::vector<T> axis(size_t d) const { return run_mcmc.axis(d); }
			~bayesian() = default;

			bayesian(const bayesian&) = delete;
			bayesian& operator=(const bayesian&) = delete;
		};
	}
}