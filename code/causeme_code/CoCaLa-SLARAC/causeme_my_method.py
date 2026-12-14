"""
CauseMe method module: CoCaLa (SLARAC), Weichwald et al. (2020), PMLR 123:27-36.
my_method(data, ...) -> (val_matrix, p_matrix, lag_matrix), CauseMe convention: row = cause, column = effect.
Uploaded results used seed = 42 + (position of the dataset in the experiment zip, 0-based).

val_matrix : SLARAC score of the paper = max over lags of the zero-padded mean |OLS coefficient|
             over 201 fits (1 full-data + 200 bootstrap fits, random lag order 1..maxlags per fit).
lag_matrix : lag with the largest zero-padded score.
p_matrix   : not part of the paper. Bootstrap sign test per lag, p_tau = 2 * (1 - sign stability),
             Bonferroni over the lags: p = min(1, maxlags * min_tau p_tau).
"""
import numpy as np

from cocala import CoCaLa


def standardise(X):
    X = np.nan_to_num(np.asarray(X, dtype=np.float64), nan=0.0, posinf=1e4, neginf=-1e4)
    sd = X.std(axis=0)
    sd[sd < 1e-8] = 1.0
    return (X - X.mean(axis=0)) / sd


def my_method(data, maxlags=5, seed=42, n_subsamples=200, stability=0.975):
    X = standardise(data)
    model = CoCaLa(method="slarac", lags=maxlags, standardize=False, random_state=seed,
                   n_subsamples=n_subsamples, select="stability", stability=stability).fit(X)
    padded = np.stack(model.lag_scores_padded_)          # (lag, effect, cause)
    stab = np.stack(model.lag_stability_)
    val = model.scores_
    lag = padded.argmax(axis=0) + 1
    p_tau = np.clip(2.0 * (1.0 - stab), 0.0, 1.0)
    pval = np.minimum(1.0, maxlags * p_tau.min(axis=0))
    return val.T, pval.T, lag.T
