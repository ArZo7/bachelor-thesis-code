"""
CauseMe method module: VAR-LiNGAM (Hyvarinen et al., 2010) via the lingam package.
my_method(data, ...) -> (val_matrix, p_matrix, lag_matrix), see thesis_causeme_core.py.
Uploaded results used seed = 42 + (position of the dataset in the experiment zip, 0-based).
"""
from thesis_causeme_core import standardise, set_seed, fit_varlingam, causeme_matrices


def my_method(data, maxlags=5, seed=42):
    set_seed(seed)
    X = standardise(data)
    lags_full, B0 = fit_varlingam(X, maxlags, seed=seed)
    return causeme_matrices(X, maxlags, lags_full, B0)
