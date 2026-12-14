"""
CauseMe method module: VAR-Lasso (lasso-penalised vector autoregression).
my_method(data, ...) -> (val_matrix, p_matrix, lag_matrix), see thesis_causeme_core.py.
"""
from thesis_causeme_core import standardise, set_seed, fit_var_lasso, causeme_matrices


def my_method(data, maxlags=5, alpha=0.025, seed=42):
    # data: (T, N). Standardise each series, fit, and return CauseMe matrices.
    set_seed(seed)
    X = standardise(data)
    lags_full, B0 = fit_var_lasso(X, maxlags, alpha=alpha)
    return causeme_matrices(X, maxlags, lags_full, B0)
