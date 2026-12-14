"""
CauseMe method module: Latent VAR-LiNGAM (overcomplete-ICA VAR-LiNGAM with hidden confounders).
my_method(data, ...) -> (val_matrix, p_matrix, lag_matrix), see thesis_causeme_core.py.
Uploaded results used seed = 42 + (position of the dataset in the experiment zip, 0-based).
"""
from thesis_causeme_core import standardise, set_seed, fit_latent_varlingam, causeme_matrices


def my_method(data, maxlags=5, seed=42, n_hidden=4, l1_B=0.05, l1_Lam=0.05,
              mc_samples=32, n_iter=250, lr=0.01, ridge=1e-3):
    set_seed(seed)
    X = standardise(data)
    lags_full, B0 = fit_latent_varlingam(X, maxlags, seed=seed, n_hidden=n_hidden, l1_B=l1_B,
                                         l1_Lam=l1_Lam, mc_samples=mc_samples, n_iter=n_iter,
                                         lr=lr, ridge=ridge)
    return causeme_matrices(X, maxlags, lags_full, B0)
