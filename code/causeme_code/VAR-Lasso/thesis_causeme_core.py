"""
Standalone implementation of the three thesis methods for CauseMe
(VAR-Lasso, VAR-LiNGAM, Latent VAR-LiNGAM).

Bachelor thesis "Empirical Evaluation of VAR Causal Discovery in Time Series",
Leiden University (LIACS), Data Science and Artificial Intelligence.

This file reproduces exactly what run_causeme_linear_var.py does with the algorithm code of
causal_benchmark_var2_*_cocala.py, without the benchmark/plotting code around it.

Conventions
-----------
Internally all matrices are row = effect, column = cause. The returned CauseMe matrices are
transposed: val_matrix[i, j] is the score of the link x_i(t - tau) -> x_j(t).

  val_matrix : VAR-Lasso: max over tau = 1..k of |Phi_tau[j, i]|;
               LiNGAM methods: -log10 of the smallest lag p-value (see p_matrix)
  lag_matrix : the tau of that maximum (VAR-Lasso) or of that smallest p-value (LiNGAM methods)
  p_matrix   : min(1, k * min_tau p(i -> j, tau)) from OLS t-tests (Bonferroni over the k lags):
               - VAR-Lasso: post-Lasso OLS refit on the lags kept by the Lasso (dropped links: p = 1)
               - LiNGAM methods: OLS refit of x_j(t) on its instantaneous parents in B_0
                 (threshold max(0.10, 0.15 * max|B_0|)) plus all k lags of all series
"""

import numpy as np
from scipy.stats import t as student_t

THR_MIN = 0.10   # absolute minimum of the thesis threshold rule
THR_REL = 0.15   # relative part of the thesis threshold rule (fraction of the largest |coefficient|)


# ---------------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------------
def standardise(X):
    """Zero mean, unit variance per series (same preprocessing as the thesis benchmark)."""
    X = np.nan_to_num(np.asarray(X, dtype=np.float64), nan=0.0, posinf=1e4, neginf=-1e4)
    sd = X.std(axis=0)
    sd[sd < 1e-8] = 1.0
    return (X - X.mean(axis=0)) / sd


def set_seed(seed):
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


def build_lagged_design(X, p):
    """X_t (T-p, N) targets and Z (T-p, N*p) = [x_{t-1}, ..., x_{t-p}]; columns k*N..(k+1)*N-1 = lag k+1."""
    T = X.shape[0]
    return X[p:], np.hstack([X[p - k: T - k] for k in range(1, p + 1)])


def lag_block(coef, k, n):
    """Columns of lag k+1 in a stacked (N, N*p) coefficient matrix."""
    coef = np.asarray(coef, dtype=float)
    if coef.shape[1] < (k + 1) * n:
        return np.zeros((coef.shape[0], n))
    return np.array(coef[:, k * n:(k + 1) * n], dtype=float, copy=True)


def adaptive_threshold_graph(matrix, min_threshold=THR_MIN, relative_ratio=THR_REL):
    """Thesis edge rule: |A_ij| >= max(min_threshold, relative_ratio * max|A|), diagonal ignored."""
    mat = np.abs(np.asarray(matrix, dtype=float))
    np.fill_diagonal(mat, 0.0)
    max_edge = np.max(mat) if mat.size > 0 else 0.0
    return (mat >= max(min_threshold, max_edge * relative_ratio)).astype(int)


# ---------------------------------------------------------------------------------------------
# The three methods: each returns the structural lag matrices B_1..B_k and (LiNGAM) B_0,
# all with row = effect, column = cause.
# ---------------------------------------------------------------------------------------------
def fit_var_lasso(X, lags, alpha=0.025):
    """Equation-by-equation Lasso on all lags (scikit-learn, with intercept)."""
    from sklearn.linear_model import Lasso
    n = X.shape[1]
    X_t, Z = build_lagged_design(X, lags)
    model = Lasso(alpha=alpha, fit_intercept=True, max_iter=10000)
    model.fit(Z, X_t)
    coef = np.atleast_2d(model.coef_)
    return [lag_block(coef, k, n) for k in range(lags)], None


def fit_varlingam(X, lags, seed=42):
    """VAR-LiNGAM (lingam package), fixed lag order, no pruning: B_tau = (I - B_0) Phi_tau."""
    import lingam
    model = lingam.VARLiNGAM(lags=lags, criterion=None, prune=False,
                             lingam_model=lingam.ICALiNGAM(random_state=seed, max_iter=1000),
                             random_state=seed)
    model.fit(np.asarray(X, dtype=np.float64))
    mats = model.adjacency_matrices_            # [B_0, B_1, ..., B_k], B[i, j]: x_j -> x_i
    B0 = np.array(mats[0], dtype=float, copy=True)
    np.fill_diagonal(B0, 0.0)
    return [np.array(m, dtype=float, copy=True) for m in mats[1:]], B0


def fit_latent_varlingam(X, lags, seed=42, n_hidden=4, l1_B=0.05, l1_Lam=0.05,
                         mc_samples=32, n_iter=250, lr=0.01, ridge=1e-3):
    """
    Latent VAR-LiNGAM: ridge VAR(k), then overcomplete ICA of the residuals
    e_t = B_0 e_t + Lambda f_t + eps_t (Laplace noise, Laplace hidden sources) by Monte Carlo
    penalised maximum likelihood with Adam (PyTorch); B_tau = (I - B_0) Phi_tau.
    """
    import torch
    import torch.nn as nn
    import torch.optim as optim

    class LatentLiNGAMModel(nn.Module):
        def __init__(self, n_features, n_hid):
            super().__init__()
            self.W_off = nn.Parameter(0.01 * torch.randn(n_features, n_features))
            self.Lam = nn.Parameter(0.1 * torch.randn(n_features, n_hid))
            self.log_b = nn.Parameter(torch.full((n_features,), float(np.log(0.7))))
            self.register_buffer("eye", torch.eye(n_features))
            self.register_buffer("off_mask", 1.0 - torch.eye(n_features))

        @property
        def W(self):
            return self.W_off * self.off_mask + self.eye

        def neg_log_likelihood(self, E, F):
            W = self.W
            b = torch.exp(self.log_b)
            H = E @ W.T
            eps = H.unsqueeze(1) - (F @ self.Lam.T).unsqueeze(0)
            log_p = (-torch.log(2.0 * b) - torch.abs(eps) / b).sum(dim=-1)
            log_lik = torch.logsumexp(log_p, dim=1) - np.log(F.shape[0])
            return -log_lik.mean() - torch.linalg.slogdet(W)[1]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_features = X.shape[1]

    X_t, X_past = build_lagged_design(X, lags)
    X_t = X_t - X_t.mean(axis=0)
    X_past = X_past - X_past.mean(axis=0)
    M_full = np.linalg.solve(X_past.T @ X_past + ridge * np.eye(X_past.shape[1]), X_past.T @ X_t).T
    residuals = X_t - X_past @ M_full.T
    res_std = residuals.std(axis=0)
    res_std[res_std < 1e-8] = 1.0
    res_tensor = torch.tensor(residuals / res_std, dtype=torch.float32, device=device)

    model = LatentLiNGAMModel(n_features, n_hidden).to(device)
    mc_rng = np.random.default_rng(seed)
    n_mc = mc_samples if n_hidden > 0 else 1
    F_mc = torch.tensor(mc_rng.laplace(size=(n_mc, n_hidden)) / np.sqrt(2.0),
                        dtype=torch.float32, device=device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    for _ in range(n_iter):
        optimizer.zero_grad()
        loss = (model.neg_log_likelihood(res_tensor, F_mc)
                + l1_B * torch.sum(torch.abs(model.W_off * model.off_mask))
                + l1_Lam * torch.sum(torch.abs(model.Lam)))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    W_std = model.W.detach().cpu().numpy()
    W_orig = W_std * res_std[:, None] / res_std[None, :]          # D W_std D^-1
    lags_full = [W_orig @ lag_block(M_full, k, n_features) for k in range(lags)]
    B0 = np.eye(n_features) - W_orig
    np.fill_diagonal(B0, 0.0)
    return lags_full, B0


# ---------------------------------------------------------------------------------------------
# P-values and CauseMe output
# ---------------------------------------------------------------------------------------------
def ols_pvalues(y, R):
    """Two-sided t-test p-values of an OLS regression of y on R (R includes an intercept column)."""
    n, p = R.shape
    df = n - p
    if df < 1:
        return np.ones(p)
    G = R.T @ R
    try:
        G_inv = np.linalg.inv(G)
    except np.linalg.LinAlgError:
        G_inv = np.linalg.pinv(G, hermitian=True)
    beta = G_inv @ (R.T @ y)
    resid = y - R @ beta
    s2 = resid @ resid / df
    se = np.sqrt(np.maximum(np.diag(G_inv) * s2, 1e-300))
    return 2.0 * student_t.sf(np.abs(beta / se), df)


def lag_pvalues(X, lags, lags_full, B0):
    """p-values per lagged link, shape (k, N, N) = [tau, effect, cause]. B0 None -> post-Lasso refit."""
    X_t, Z = build_lagged_design(X, lags)
    n_t, n = X_t.shape
    ones = np.ones((n_t, 1))
    P = np.ones((lags, n, n))
    if B0 is None:
        support = np.stack([np.asarray(m)[:n, :n] for m in lags_full]) != 0
        for i in range(n):
            taus, js = np.nonzero(support[:, i, :])
            if taus.size == 0:
                continue
            p = ols_pvalues(X_t[:, i], np.hstack([Z[:, taus * n + js], ones]))
            P[taus, i, js] = p[:taus.size]
    else:
        parents = adaptive_threshold_graph(B0).astype(bool)
        for i in range(n):
            par = np.flatnonzero(parents[i])
            p = ols_pvalues(X_t[:, i], np.hstack([X_t[:, par], Z, ones]))
            P[:, i, :] = p[par.size:par.size + n * lags].reshape(lags, n)
    return P


def causeme_matrices(X, lags, lags_full, B0):
    """(val_matrix, p_matrix, lag_matrix) in CauseMe convention (row = cause, column = effect)."""
    n = X.shape[1]
    P = lag_pvalues(X, lags, lags_full, B0)
    if B0 is None:
        # VAR-Lasso: score = max |coefficient| over the lags (absent links are exactly 0)
        stack = np.abs(np.stack([np.asarray(m, dtype=float)[:n, :n] for m in lags_full]))
        val = stack.max(axis=0)
        best = stack.argmax(axis=0) + 1
    else:
        # LiNGAM methods: score = -log10 of the smallest lag p-value, lag = its argmin
        val = -np.log10(np.clip(P.min(axis=0), 1e-300, 1.0))
        best = P.argmin(axis=0) + 1
    pval = np.minimum(1.0, lags * P.min(axis=0))
    return val.T, pval.T, best.T
