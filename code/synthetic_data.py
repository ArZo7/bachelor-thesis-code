# ==========================================================
# synthetic_data.py
# Bachelor Thesis: VAR Causal Discovery Data Generation
# ==========================================================
#
# [THESIS NOTE: DATA GENERATING PROCESS (DGP)]
# Structural VAR-LiNGAM with latent confounders (Hyvärinen et al., 2010, extended
# with hidden common causes as in Hoyer et al., 2008):
#
#   observed  : x_t = B_0 x_t + sum_{tau=1..p} A_tau x_{t-tau}
#                     + Lambda_0 f_t + Lambda_1 f_{t-1} + D eps_t
#   latent    : f_t = rho * f_{t-1} + eta_t
#
#   x_t      (N)  observed series                 f_t   (L)  latent confounders
#   B_0      (NxN) instantaneous DAG (strictly lower-triangular after a random
#                  permutation of the variables -> acyclic by construction)
#   A_tau    (NxN) structural lag matrices (this is the "true lagged graph")
#   Lambda_0 (NxL) contemporaneous loadings: every latent hits >= 2 observed
#                  variables, so it is a genuine COMMON CAUSE (confounder)
#   Lambda_1 (NxL) optional lagged loadings f_{t-1} -> x_t
#   eps_t, eta_t   mutually independent NON-GAUSSIAN shocks
#
# The reduced form that the data actually follow is
#   x_t = sum_tau M_tau x_{t-tau} + u_t,   M_tau = (I - B_0)^{-1} A_tau,
#   u_t = (I - B_0)^{-1} (Lambda_0 f_t + Lambda_1 f_{t-1} + D eps_t).
#
# CONVENTION: every matrix uses ROW = effect, COLUMN = cause, i.e.
#   A_tau[i, j] != 0  <=>  x_j(t - tau) -> x_i(t),   B_0[i, j] != 0  <=>  x_j(t) -> x_i(t).
# This matches the `lingam` package and the benchmark scripts.
#
# WHAT CHANGED COMPARED TO THE PREVIOUS GENERATOR (and why):
# 1. Instantaneous effects B_0 were missing. Without them the DGP is a plain VAR,
#    the ICA step of (Latent) VAR-LiNGAM has nothing to discover, and VAR-Lasso is
#    trivially well specified. Now B_0 is a random sparse DAG.
# 2. "Latent" variables were just extra nodes in the same random graph. A latent
#    node could have zero or one observed child (then it confounds nothing), and
#    observed variables could cause it (making it a hidden MEDIATOR, not a
#    confounder). Now every latent is exogenous and has `latent_children` >= 2
#    observed children, so L really measures the amount of confounding.
# 3. Self-lags were set to 0, which is unrealistic for economic/financial series
#    (they are persistent). Lag 1 now has autoregressive diagonal terms.
# 4. Latent persistence (rho) is an explicit parameter. This separates the two
#    failure mechanisms studied in the thesis:
#       rho = 0 -> confounding is purely contemporaneous: the VAR stage stays
#                  unbiased, only the instantaneous (ICA) step is corrupted.
#       rho > 0 -> f_{t-1} is predictable from x_{t-1}, so lagged coefficients
#                  are biased too (omitted-variable bias in the lag matrices).
# 5. Stationarity is enforced on the REDUCED FORM (I - B_0)^{-1} A_tau, which is
#    what governs the dynamics once instantaneous effects exist, primarily by
#    resampling (keeps edge weights in their intended range) and only as a
#    fallback by rescaling.
# 6. Noise: unit-variance non-Gaussian shocks with heterogeneous scales; optional
#    "mixed" (super- and sub-Gaussian, as in Shimizu et al., 2006) and "gaussian"
#    (negative control where LiNGAM is NOT identifiable).
# 7. The full ground truth (B_0, A_tau, Lambda, M_tau, causal order, ...) is stored
#    in `generator.ground_truth` so that the instantaneous graph can be evaluated.
# ==========================================================

import numpy as np
import pandas as pd


class SyntheticVARGenerator:
    """
    Generates observed + latent time series from a structural VAR-LiNGAM process
    with instantaneous effects and latent confounders (see module header).

    Returns from generate_data():
        df_full : DataFrame with columns OBS_0..OBS_{N-1}, LATENT_0..LATENT_{L-1}
        true_A  : list [A_1, ..., A_p] of N x N structural lag matrices (observed only)
                  -> true_A[0] is the lag-1 graph used by the benchmark.
    Additional ground truth is available in `self.ground_truth` after generation.
    """

    NOISE_TYPES = ("laplace", "uniform", "mixed", "gaussian")

    def __init__(self, n_observed=10, n_latent=0, lags=2, T=1000, density=0.10,
                 inst_density=None,
                 latent_children=3,
                 latent_persistence=0.5,
                 latent_lagged_effects=False,
                 noise_type="laplace",
                 self_ar_range=(0.2, 0.5),
                 lag_weight_range=(0.3, 0.6),
                 inst_weight_range=(0.3, 0.8),
                 latent_weight_range=(0.5, 1.0),
                 noise_scale_range=(0.5, 1.5),
                 max_spectral_radius=0.90,
                 max_resample_attempts=200,
                 burn_in=500,
                 random_seed=42):
        """
        Parameters (thesis-relevant ones)
        ----------
        n_observed, n_latent : N and L.
        lags                 : true lag order p of the DGP.
        density              : edge probability for each off-diagonal entry of A_tau.
        inst_density         : edge probability for each admissible entry of the
                               instantaneous DAG B_0 (defaults to `density`).
        latent_children      : number of observed variables each latent affects (>= 2).
        latent_persistence   : rho of the latent AR(1) process, |rho| < 1.
        latent_lagged_effects: if True, f_{t-1} also affects the same children.
        noise_type           : "laplace" | "uniform" | "mixed" | "gaussian".
        *_weight_range       : magnitude ranges |w| ~ U[low, high], random sign.
                               Magnitudes are kept well above the benchmark's 0.10
                               threshold so that failures are not caused by edges
                               that are simply too weak to detect.
        max_spectral_radius  : stationarity margin of the reduced-form companion matrix.
        """
        if noise_type not in self.NOISE_TYPES:
            raise ValueError(f"noise_type must be one of {self.NOISE_TYPES}")
        if not -1.0 < latent_persistence < 1.0:
            raise ValueError("latent_persistence must satisfy |rho| < 1 (stationary latents)")
        if n_latent > 0 and latent_children < 2:
            raise ValueError("A confounder needs at least 2 observed children")
        if lags < 1:
            raise ValueError("lags must be >= 1")

        self.n_obs = n_observed
        self.n_lat = n_latent
        self.lags = lags
        self.T = T
        self.density = density
        self.inst_density = density if inst_density is None else inst_density
        self.latent_children = min(latent_children, n_observed)
        self.rho = latent_persistence
        self.latent_lagged_effects = latent_lagged_effects
        self.noise_type = noise_type
        self.self_ar_range = self_ar_range
        self.lag_weight_range = lag_weight_range
        self.inst_weight_range = inst_weight_range
        self.latent_weight_range = latent_weight_range
        self.noise_scale_range = noise_scale_range
        self.max_spectral_radius = max_spectral_radius
        self.max_resample_attempts = max_resample_attempts
        self.burn_in = burn_in
        self.random_seed = random_seed
        self.rng = np.random.default_rng(random_seed)
        self.ground_truth = None

    # ------------------------------------------------------
    # Helpers
    # ------------------------------------------------------
    def _signed_weights(self, shape, weight_range):
        """Random weights with |w| ~ U[low, high] and random sign."""
        low, high = weight_range
        mags = self.rng.uniform(low, high, size=shape)
        signs = self.rng.choice([-1.0, 1.0], size=shape)
        return signs * mags

    def _generate_instantaneous_dag(self):
        """
        Random sparse DAG B_0. A random causal order is drawn; variable at position
        k in the order may only be caused by variables at positions < k. Permuting
        rows/columns by this order makes B_0 strictly lower-triangular, which is
        exactly the acyclicity assumption of LiNGAM. det(I - B_0) = 1, so the
        instantaneous system is always solvable.
        """
        n = self.n_obs
        order = self.rng.permutation(n)
        B0 = np.zeros((n, n))
        weights = self._signed_weights((n, n), self.inst_weight_range)
        for pos_i in range(1, n):
            for pos_j in range(pos_i):
                if self.rng.random() < self.inst_density:
                    effect, cause = order[pos_i], order[pos_j]
                    B0[effect, cause] = weights[effect, cause]
        return B0, order

    def _draw_lag_matrices(self):
        n = self.n_obs
        A = []
        for tau in range(self.lags):
            mask = self.rng.random((n, n)) < self.density
            mat = self._signed_weights((n, n), self.lag_weight_range) * mask
            np.fill_diagonal(mat, 0.0)
            if tau == 0:
                # Autoregressive persistence (own lag-1 effect), always positive
                np.fill_diagonal(mat, self.rng.uniform(*self.self_ar_range, size=n))
            A.append(mat)
        return A

    def _reduced_form(self, B0, A):
        inv = np.linalg.inv(np.eye(self.n_obs) - B0)
        return [inv @ a for a in A]

    def _spectral_radius(self, M):
        """Largest |eigenvalue| of the VAR(p) companion matrix of the reduced form."""
        n, p = self.n_obs, self.lags
        comp = np.zeros((n * p, n * p))
        for tau, m in enumerate(M):
            comp[:n, tau * n:(tau + 1) * n] = m
        if p > 1:
            comp[n:, :-n] = np.eye(n * (p - 1))
        return float(np.max(np.abs(np.linalg.eigvals(comp))))

    def _generate_stable_lag_matrices(self, B0):
        """
        [THESIS NOTE: STATIONARITY]
        With instantaneous effects the dynamics are governed by the reduced form
        M_tau = (I - B_0)^{-1} A_tau, so stationarity is checked on its companion
        matrix. Matrices are RESAMPLED until the spectral radius is below the margin;
        this keeps every true edge inside its intended magnitude range. Only if that
        fails, the classic rescaling A_tau <- c^tau A_tau is applied, which scales
        every companion eigenvalue by exactly c (the roots of the characteristic
        polynomial scale by c).
        """
        for attempt in range(1, self.max_resample_attempts + 1):
            A = self._draw_lag_matrices()
            radius = self._spectral_radius(self._reduced_form(B0, A))
            if radius < self.max_spectral_radius:
                return A, radius, attempt, 1.0

        c = 0.95 * self.max_spectral_radius / radius
        A = [a * (c ** (tau + 1)) for tau, a in enumerate(A)]
        radius = self._spectral_radius(self._reduced_form(B0, A))
        return A, radius, self.max_resample_attempts, c

    def _generate_latent_loadings(self):
        """Each latent confounder gets `latent_children` distinct observed children."""
        n, L = self.n_obs, self.n_lat
        Lambda0 = np.zeros((n, L))
        Lambda1 = np.zeros((n, L))
        for k in range(L):
            children = self.rng.choice(n, size=self.latent_children, replace=False)
            Lambda0[children, k] = self._signed_weights(len(children), self.latent_weight_range)
            if self.latent_lagged_effects:
                Lambda1[children, k] = 0.5 * self._signed_weights(len(children), self.latent_weight_range)
        return Lambda0, Lambda1

    def _unit_variance_noise(self, size):
        """
        Independent, zero-mean, unit-variance shocks of shape (T_total, k).

        laplace : super-Gaussian (heavy tails), matches the Laplace likelihood of the
                  sparse-ICA estimator.
        uniform : sub-Gaussian (light tails).
        mixed   : each series gets its own distribution: Laplace, uniform, or a
                  power-transformed Gaussian sign(z)|z|^q with q in [0.5, 0.8] or
                  [1.2, 2.0] (Shimizu et al., 2006 simulation design). A tougher and
                  more realistic test of the ICA step.
        gaussian: NEGATIVE CONTROL. LiNGAM is not identifiable, so the instantaneous
                  directions should NOT be recovered.
        """
        T_total, k = size
        if k == 0:
            return np.zeros((T_total, 0))
        if self.noise_type == "laplace":
            return self.rng.laplace(0.0, 1.0 / np.sqrt(2.0), size)
        if self.noise_type == "uniform":
            return self.rng.uniform(-np.sqrt(3.0), np.sqrt(3.0), size)
        if self.noise_type == "gaussian":
            return self.rng.standard_normal(size)

        out = np.empty(size)
        for j in range(k):
            kind = self.rng.integers(3)
            if kind == 0:
                col = self.rng.laplace(0.0, 1.0 / np.sqrt(2.0), T_total)
            elif kind == 1:
                col = self.rng.uniform(-np.sqrt(3.0), np.sqrt(3.0), T_total)
            else:
                q = self.rng.uniform(0.5, 0.8) if self.rng.random() < 0.5 else self.rng.uniform(1.2, 2.0)
                z = self.rng.standard_normal(T_total)
                col = np.sign(z) * np.abs(z) ** q
            out[:, j] = (col - col.mean()) / col.std()
        return out

    # ------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------
    def generate_data(self):
        # Re-seed so that repeated calls on the same object give identical data
        self.rng = np.random.default_rng(self.random_seed)
        n, L, p = self.n_obs, self.n_lat, self.lags

        # 1. Structure and parameters
        B0, causal_order = self._generate_instantaneous_dag()
        A, radius, attempts, scale = self._generate_stable_lag_matrices(B0)
        Lambda0, Lambda1 = self._generate_latent_loadings()
        noise_scales = self.rng.uniform(*self.noise_scale_range, size=n)  # heteroscedastic D

        # 2. Shocks
        total_T = self.T + self.burn_in
        eps = self._unit_variance_noise((total_T, n)) * noise_scales
        # Latent innovations scaled so that every f_t has unit stationary variance
        eta = self._unit_variance_noise((total_T, L)) * np.sqrt(1.0 - self.rho ** 2)

        # 3. Latent confounders: stationary AR(1)
        F = np.zeros((total_T, L))
        for t in range(1, total_T):
            F[t] = self.rho * F[t - 1] + eta[t]

        # 4. Observed system: solve the instantaneous equations at every t
        #    x_t = (I - B_0)^{-1} [ sum_tau A_tau x_{t-tau} + Lambda_0 f_t + Lambda_1 f_{t-1} + D eps_t ]
        inv_I_B0 = np.linalg.inv(np.eye(n) - B0)
        X = np.zeros((total_T, n))
        for t in range(p, total_T):
            rhs = eps[t] + Lambda0 @ F[t] + Lambda1 @ F[t - 1]
            for tau in range(p):
                rhs = rhs + A[tau] @ X[t - tau - 1]
            X[t] = inv_I_B0 @ rhs

        if not np.all(np.isfinite(X)):
            raise FloatingPointError("Generated series diverged; check stationarity settings.")

        # 5. Drop burn-in so the series start from the stationary distribution
        X, F = X[self.burn_in:], F[self.burn_in:]

        # 6. Format into DataFrame ('ME' = month-end frequency, as for FRED-MD style data)
        columns = [f"OBS_{i}" for i in range(n)] + [f"LATENT_{k}" for k in range(L)]
        df_full = pd.DataFrame(np.hstack([X, F]),
                               index=pd.date_range(end="2025-12-31", periods=self.T, freq="ME"),
                               columns=columns)

        # 7. Full ground truth for evaluation and for the thesis appendix
        self.ground_truth = {
            "B0": B0,                                   # instantaneous DAG (N x N)
            "A": A,                                     # structural lag matrices [A_1..A_p]
            "M": self._reduced_form(B0, A),             # reduced-form lag matrices
            "Lambda0": Lambda0, "Lambda1": Lambda1,     # latent loadings (N x L)
            "latent_persistence": self.rho,
            "causal_order": causal_order,               # instantaneous causal order
            "noise_scales": noise_scales,
            "spectral_radius": radius,
            "resample_attempts": attempts,
            "fallback_scale": scale,                    # 1.0 = no rescaling was needed
            "noise_type": self.noise_type,
        }
        return df_full, A
