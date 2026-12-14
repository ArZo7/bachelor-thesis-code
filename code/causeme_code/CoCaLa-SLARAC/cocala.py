# ============================================================
# cocala.py
# The four time-series structure-learning algorithms of the Copenhagen Causality Lab (CoCaLa)
# team, winners of the NeurIPS 2019 Causality 4 Climate (C4C) competition:
#
#   Weichwald, Jakobsen, Mogensen, Petersen, Thams & Varando (2020). Causal structure learning
#   from time series: Large regression coefficients may predict causal links better in practice
#   than small p-values. PMLR 123:27-36.  https://proceedings.mlr.press/v123/weichwald20a.html
#   Reference code (AGPL-3.0): https://github.com/sweichwald/tidybench
#
#   "slarac" : Subsampled Linear Auto-Regression Absolute Coefficients (Alg. 1 of the paper)
#   "qrbs"   : Quantiles of Ridge regressed Bootstrap Samples          (Alg. 2 of the paper)
#   "lasar"  : LASso Auto-Regression
#   "selvar" : Selective auto-regressive model (Python port of the reference Fortran routine;
#              prss_mode "exact" = paper, "reference" = identical to the compiled Fortran)
#
# [THESIS NOTE: WHAT IS THE PAPER, AND WHAT IS ADDED HERE]
# PAPER (unchanged): every method regresses the present on the past and scores the link
#   x_j -> x_i by the size of the regression coefficients. The output is a matrix of SCORES
#   (a ranking of candidate links). The competition ranked methods by ROC-AUC of these scores;
#   the paper contains NO rule that turns the scores into a graph (edge / no edge).
#   With the same random numbers, `tidybench_scores_` of this file equals the output of tidybench
#   (slarac, qrbs, lasar with lasar_positive_only=True) exactly, and selvar with
#   selvar_prss="reference" equals the compiled Fortran routine (checked with verify_against_reference.py).
# ADDED (needed by the benchmark, clearly separated from the paper):
#   1. Lag-resolved scores. The paper takes the maximum over the lags; the benchmark scores
#      the lag-1 and lag-2 graphs separately, so the scores are also returned per lag.
#   2. An edge-selection rule for the bootstrap methods (`select="stability"`), because a mean of
#      ABSOLUTE coefficients is never zero: for a non-edge it settles at the noise level of the
#      regression (about 1.2 / sqrt(T) on standardised data, i.e. 0.13 for T = 100), so a fixed
#      coefficient threshold of 0.10 would accept almost every non-edge. See `_bootstrap_summary`.
#
# CONVENTION (same as the benchmark and the `lingam` package):
#   M[i, j] != 0  <=>  x_j(t - tau) --> x_i(t)      (ROW = effect, COLUMN = cause)
# tidybench uses the transpose (entry (i, j) = link i -> j); see `tidybench_scores_`.
# ============================================================

import numpy as np

INV_GOLDEN_RATIO = 2.0 / (1.0 + np.sqrt(5.0))
# Bootstrap sample sizes as fractions of T (paper / tidybench default): 0.62, 0.79, 0.85, 0.92
DEFAULT_SUBSAMPLE_SIZES = tuple(INV_GOLDEN_RATIO ** (1.0 / k) for k in (1, 2, 3, 6))

METHODS = ("slarac", "qrbs", "lasar", "selvar")


# ------------------------------------------------------------
# SLARAC (Algorithm 1)
# ------------------------------------------------------------
def slarac_fits(data, maxlags=1, n_subsamples=200, subsample_sizes=DEFAULT_SUBSAMPLE_SIZES, rng=None):
    """
    All OLS fits of SLARAC: one on the full data and `n_subsamples` on bootstrap samples.

    Each fit:
      1. draws an effective lag order `efflag` uniformly from 1..maxlags,
      2. regresses x_t on [1, x_{t-1}, ..., x_{t-efflag}] by ordinary least squares
         (bootstrap fits: on n = round(fraction * T) time points drawn WITH replacement),
      3. counts the coefficients of the lags above `efflag` as 0 (zero-padding).

    Returns
    -------
    coefs   : (n_subsamples + 1, N, N * maxlags) coefficients, intercept dropped.
              Row = effect; columns k*N .. (k+1)*N - 1 = lag k + 1. NaN where the lag was not fitted.
    efflags : (n_subsamples + 1,) effective lag order of each fit.

    The random numbers are drawn in the same order as in tidybench.slarac, so with the same seed
    the fits are identical to the reference implementation.
    """
    rng = np.random.RandomState() if rng is None else rng
    data = np.asarray(data, dtype=float)
    T, d = data.shape
    Y = data.T[:, maxlags:]                                                   # (d, T - maxlags)
    Z = np.vstack([np.ones((1, Y.shape[1]))] +
                  [data.T[:, maxlags - k:-k] for k in range(1, maxlags + 1)])  # (1 + d*maxlags, T - maxlags)
    n_fits = n_subsamples + 1
    coefs = np.full((n_fits, d, d * maxlags), np.nan)
    efflags = np.zeros(n_fits, dtype=int)

    def fit(b, Yb, Zb):
        # The reference code also computes a "feasible lag" for very short series, but its result
        # never changes the range below, so the effective lag is uniform on 1..maxlags (as in Alg. 1).
        efflag = int(rng.choice(np.arange(1, maxlags + 1)))
        cut = efflag * d + 1
        beta = np.linalg.lstsq(Zb[:cut] @ Zb[:cut].T, Zb[:cut] @ Yb.T, rcond=None)[0].T  # (d, cut)
        coefs[b, :, :cut - 1] = beta[:, 1:]                                   # drop the intercept
        efflags[b] = efflag

    fit(0, Y, Z)                                                              # full data
    n_avail = Y.shape[1]
    for b, frac in enumerate(rng.choice(np.asarray(subsample_sizes, dtype=float), n_subsamples), start=1):
        idx = rng.randint(0, n_avail, size=int(np.round(frac * T)))           # bootstrap (with replacement)
        fit(b, Y[:, idx], Z[:, idx])
    return coefs, efflags


# ------------------------------------------------------------
# QRBS (Algorithm 2)
# ------------------------------------------------------------
def qrbs_fits(data, lags=1, alpha=0.005, n_resamples=600, rng=None):
    """
    All Ridge fits of QRBS. Each fit regresses the time-DIFFERENCE x_t - x_{t-1} on
    [x_{t-1}, ..., x_{t-lags}] (Ridge penalty `alpha`, intercept fitted) on a bootstrap sample of
    floor(0.7 * T) time points. Returns coefs of shape (n_resamples, N, N * lags), row = effect.
    Because the target is a difference, only the lag-1 SELF coefficient changes (a_ii - 1).
    """
    from sklearn.linear_model import Ridge
    rng = np.random.RandomState() if rng is None else rng
    data = np.asarray(data, dtype=float)
    y = np.diff(data, axis=0)[lags - 1:]
    X = np.concatenate([data[lag:-(lags - lag)] for lag in np.flip(np.arange(lags))], axis=1)
    k = int(np.floor(data.shape[0] * 0.7))
    ridge = Ridge(alpha)
    coefs = np.empty((n_resamples, data.shape[1], data.shape[1] * lags))
    for b in range(n_resamples):
        idx = rng.randint(0, X.shape[0], size=k)
        coefs[b] = ridge.fit(X[idx], y[idx]).coef_
    return coefs


# ------------------------------------------------------------
# LASAR
# ------------------------------------------------------------
def _lassovar(Y, Z, d, maxlags, cv, positive_only):
    from sklearn.linear_model import LassoLarsCV
    ls = LassoLarsCV(cv=cv, n_jobs=1)
    coefs = np.zeros((d, d * maxlags))
    for j in range(d):                                    # one target after the other
        target = np.copy(Y[:, j])
        selected = np.full(d * maxlags, False)
        for lag in range(1, maxlags + 1):                 # one lag after the other, on the residual
            a, b = d * (lag - 1), d * lag
            ls.fit(Z[:, a:b], target)
            selected[a:b] = (ls.coef_ > 0) if positive_only else (ls.coef_ != 0)
            target -= ls.predict(Z[:, a:b])
        if selected.any():                                # OLS refit on the selected variables (removes the Lasso bias)
            ZZ = Z[:, selected]
            coefs[j, selected] = np.linalg.lstsq(ZZ.T @ ZZ, ZZ.T @ Y[:, j], rcond=None)[0]
    return coefs


def lasar_fits(data, maxlags=1, n_subsamples=100, subsample_sizes=DEFAULT_SUBSAMPLE_SIZES, cv=5,
               positive_only=False, rng=None):
    """
    All fits of LASAR: cross-validated Lasso selection lag by lag, then an OLS refit on the selected
    variables; on the full data and on `n_subsamples` bootstrap samples. Unselected coefficients are 0.

    positive_only=False follows the paper's description (keep every variable the Lasso selects).
    positive_only=True reproduces the reference code literally (`ls.coef_ > 0`), which keeps only
    POSITIVE Lasso coefficients and therefore can never find a negative effect.
    """
    rng = np.random.RandomState() if rng is None else rng
    data = np.asarray(data, dtype=float)
    T, d = data.shape
    Y = data[maxlags:]
    Z = np.hstack([data[maxlags - k:T - k] for k in range(1, maxlags + 1)])
    coefs = np.empty((n_subsamples + 1, d, d * maxlags))
    coefs[0] = _lassovar(Y, Z, d, maxlags, cv, positive_only)
    for b, frac in enumerate(rng.choice(np.asarray(subsample_sizes, dtype=float), n_subsamples), start=1):
        idx = rng.randint(0, Y.shape[0], size=int(np.round(frac * T)))
        coefs[b] = _lassovar(Y[idx], Z[idx], d, maxlags, cv, positive_only)
    return coefs


# ------------------------------------------------------------
# SELVAR
# ------------------------------------------------------------
def selvar_fit(data, maxlags=1, batchsize=-1, mxitr=-1, prss_mode="exact", lapack_nb=32):
    """
    SELVAR: for every target x_j, hill-climbing search over the parent set. Each candidate cause
    x_i gets ONE lag in 0..maxlags (0 = not a parent). In every step the single change (add a
    parent, remove one, or move its lag) that lowers the leave-one-out prediction error (PRSS)
    the most is applied; the search stops when no change lowers it. The selected edges are
    scored with the absolute OLS coefficients (intercept included); all other entries are exactly 0.

    Python port of SLVAR / GTPRSS / GTCOEF in tidybench's selvarF.f, for maxlags >= 1.

    prss_mode = "exact" (default): the PRSS is the exact leave-one-out residual sum of squares,
        sum_t (r_t / (1 - h_tt))^2 with the true leverages h_tt, as described in the paper.
    prss_mode = "reference": reproduces the compiled Fortran routine literally. Its GTPRSS does NOT
        compute the true leverages, for two reasons in the LAPACK calls:
          (a) DORGQR is called with M = NV (number of regressors), so only the top NV x NV block
              of Q is formed; for the other rows the Householder vectors left by DGELS are used;
          (b) DGELS writes its optimal workspace size into WORK(1), which is also TAU(1), the
              scalar of the first Householder reflector that DORGQR then uses.
        The workspace size depends on the LAPACK block size (`lapack_nb`; 32 in reference LAPACK
        and OpenBLAS). Checked against the compiled selvarF.f (reference LAPACK): identical lags
        and scores. The search, the batches and the coefficient scores (GTCOEF) are the same in
        both modes; only the criterion that decides which edges are added differs.

    Returns
    -------
    scores: (N, N * maxlags) mean |OLS coefficient| over the batches, row = effect (0 where not selected)
    coefs : (N, N * maxlags) mean signed OLS coefficient (equal to the scores up to sign for one batch)
    lagsel: (N, N) selected lag of cause j for effect i (0 = no edge)
    """
    data = np.asarray(data, dtype=float)
    T, N = data.shape
    ML = int(maxlags)
    if ML < 1 or ML >= T:
        raise ValueError("selvar needs 1 <= maxlags < T")
    BS = int(batchsize)
    if BS < 0:
        BS = (T - ML) // (-BS)
    if BS > T - ML or BS == 0:
        BS = T - ML
    NF = (T - ML) // BS
    limit = np.inf if mxitr < 0 else mxitr

    def design(a_col, k):
        rows = ML + k * BS + np.arange(BS)
        cols = [np.ones(BS)] + [data[rows - a_col[i], i] for i in range(N) if a_col[i] > 0]
        return np.column_stack(cols), rows

    if prss_mode not in ("exact", "reference"):
        raise ValueError("prss_mode must be 'exact' or 'reference'")
    if prss_mode == "reference":
        from scipy.linalg import qr as _qr_raw
        from scipy.linalg.lapack import dorgqr as _dorgqr

    def prss(a_col, j):
        if 1 + int(np.count_nonzero(a_col)) > BS:
            return -1.0
        total = 0.0
        for k in range(NF):
            XX, rows = design(a_col, k)
            y = data[rows, j]
            if prss_mode == "exact":
                Q, R = np.linalg.qr(XX)
                resid = y - Q @ (Q.T @ y)
                lev = np.sum(Q ** 2, axis=1)
                if np.any(lev >= 1.0 - 1e-12):
                    return -1.0
            else:
                # Literal reproduction of GTPRSS in tidybench's selvarF.f (see docstring).
                nv = XX.shape[1]
                resid = y - XX @ np.linalg.lstsq(XX, y, rcond=None)[0]
                (H, tau), _ = _qr_raw(XX, mode="raw")         # what DGELS leaves in XX (DGEQRF)
                tau = np.array(tau, copy=True)
                tau[0] = max(1.0, nv + max(nv, 1) * lapack_nb)  # DGELS writes WORK(1) = workspace size
                Qs, _, _ = _dorgqr(np.asfortranarray(H[:nv, :nv]), tau)  # DORGQR with M = NV only
                H = np.array(H, copy=True)
                H[:nv, :nv] = Qs
                lev = np.sum(H ** 2, axis=1)
            total += float(np.sum((resid / (1.0 - lev)) ** 2))
        return total

    A = np.zeros((N, N), dtype=int)                       # A[i, j] = lag of cause i for target j
    for j in range(N):
        score = prss(A[:, j], j)
        itr = 0
        while itr < limit:
            itr += 1
            best, best_score = None, score
            for k in range(ML + 1):
                for i in range(N):
                    old = A[i, j]
                    if k == old:
                        continue
                    A[i, j] = k
                    new = prss(A[:, j], j)
                    A[i, j] = old
                    if 0.0 <= new < best_score:
                        best, best_score = (i, k), new
            if best is None:
                break
            A[best[0], j] = best[1]
            score = best_score

    coefs = np.zeros((N, N * ML))
    scores = np.zeros((N, N * ML))
    for j in range(N):
        parents = [i for i in range(N) if A[i, j] > 0]
        for k in range(NF):
            XX, rows = design(A[:, j], k)
            beta = np.linalg.lstsq(XX, data[rows, j], rcond=None)[0]
            for pos, i in enumerate(parents, start=1):
                coefs[j, (A[i, j] - 1) * N + i] += beta[pos] / NF
                scores[j, (A[i, j] - 1) * N + i] += abs(beta[pos]) / NF
    return scores, coefs, A.T.copy()


# ------------------------------------------------------------
# From the bootstrap fits to scores and to a graph
# ------------------------------------------------------------
def _bootstrap_summary(coefs, stability):
    """
    coefs: (n_fits, N, K) coefficients of the same links in many bootstrap fits
           (NaN = this lag was not part of that fit; 0 = fitted but not selected).

    mean_abs  : mean |coefficient| over the fits that contain the link (ranking score).
    sign_stab : share of those fits in which the coefficient has its majority sign.
                A real effect keeps its sign in (almost) every bootstrap fit; for a non-edge the
                coefficient scatters around 0 and is positive in about half of the fits.
    selected  : sign_stab >= `stability`. This is a percentile-bootstrap test of "coefficient = 0"
                at two-sided level 2 * (1 - stability): the link is kept if 0 lies outside the
                central bootstrap interval. It adapts to T by itself (the bootstrap spread shrinks
                like 1 / sqrt(T)), needs no tuning to the coefficient scale, and uses only the
                fits the algorithm has made anyway.
    """
    fitted = ~np.isnan(coefs)
    n = np.maximum(fitted.sum(axis=0), 1)
    c = np.where(fitted, coefs, 0.0)
    mean_abs = np.abs(c).sum(axis=0) / n
    sign_stab = np.maximum((c > 0).sum(axis=0), (c < 0).sum(axis=0)) / n
    return mean_abs, sign_stab, sign_stab >= stability


def _split_lags(M, lags):
    n = M.shape[0]
    return [np.array(M[:, k * n:(k + 1) * n], copy=True) for k in range(lags)]


class CoCaLa:
    """
    CoCaLa time-series structure learning (Weichwald et al., 2020).

    Parameters
    ----------
    method       : "slarac" (default, Alg. 1) | "qrbs" (Alg. 2) | "lasar" | "selvar"
    lags         : maximum lag order p
    standardize  : standardise every series first (tidybench: pre_normalise). The paper advises
                   AGAINST it when the data have a natural common scale.
    random_state : seed (the bootstrap is then reproducible)
    n_subsamples : number of bootstrap fits (default: slarac 200, lasar 100, qrbs 600 = paper defaults)
    select       : how `lag_graph_scores_` (the matrices meant for thresholding) are built
                   "stability" : keep a link only if its coefficient has the same sign in at least
                                 `stability` of the bootstrap fits (see _bootstrap_summary);
                                 the other entries are set to exactly 0. (Addition, not in the paper.)
                   None        : no selection; lag_graph_scores_ = lag_scores_ (paper only).
                   Ignored for "selvar", which selects its edges itself.
    stability    : required sign stability (default 0.975 = two-sided 5% level)
    selvar_prss  : "exact" (leave-one-out PRSS as in the paper) | "reference" (literal copy of the
                   compiled tidybench Fortran, see selvar_fit)

    Attributes after fit (ROW = effect, COLUMN = cause)
    ---------------------------------------------------
    lag_scores_        : list of p (N, N) arrays, continuous ranking scores per lag (use for ROC-AUC)
                           slarac / lasar: mean |coefficient| over the fits that contain the lag
                           qrbs          : q-quantile of |coefficient| over the fits
                           selvar        : |coefficient| of the selected edges, 0 elsewhere
    lag_graph_scores_  : list of p (N, N) arrays = lag_scores_ with unselected links set to 0
                         (use for thresholding into a graph)
    lag_selected_      : list of p boolean (N, N) arrays
    lag_stability_     : list of p (N, N) arrays, sign stability in [0.5, 1] (None for selvar)
    lag_scores_padded_ : list of p (N, N) arrays, lag-resolved scores exactly as in the paper
                         (slarac: lags above the random effective lag count as 0, so lag tau is
                         scaled by about (p - tau + 1) / p compared with lag_scores_)
    scores_            : (N, N) lag-aggregated score of the paper
    tidybench_scores_  : scores_.T, i.e. entry (i, j) = link x_i -> x_j as returned by tidybench
    coefs_             : the raw coefficients of all fits
    """

    def __init__(self, method="slarac", lags=1, standardize=False, random_state=None, n_subsamples=None,
                 subsample_sizes=DEFAULT_SUBSAMPLE_SIZES, select="stability", stability=0.975,
                 qrbs_alpha=0.005, qrbs_q=0.75, lasar_cv=5, lasar_positive_only=False,
                 selvar_batchsize=-1, selvar_mxitr=-1, selvar_prss="exact", selvar_lapack_nb=32):
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}, got {method!r}")
        if select not in ("stability", None, "none"):
            raise ValueError("select must be 'stability' or None")
        self.method, self.lags, self.standardize = method, int(lags), bool(standardize)
        self.random_state, self.n_subsamples = random_state, n_subsamples
        self.subsample_sizes = tuple(subsample_sizes)
        self.select = None if select == "none" else select
        self.stability = float(stability)
        self.qrbs_alpha, self.qrbs_q = qrbs_alpha, qrbs_q
        self.lasar_cv, self.lasar_positive_only = lasar_cv, lasar_positive_only
        self.selvar_batchsize, self.selvar_mxitr = selvar_batchsize, selvar_mxitr
        self.selvar_prss, self.selvar_lapack_nb = selvar_prss, int(selvar_lapack_nb)

    def fit(self, X):
        X = np.array(X, dtype=float, copy=True)
        if X.ndim != 2 or X.shape[0] <= self.lags + 1:
            raise ValueError("X must be a (T, N) array with T > lags + 1")
        if self.standardize:
            sd = X.std(axis=0)
            sd[sd < 1e-12] = 1.0
            X = (X - X.mean(axis=0)) / sd
        N, p = X.shape[1], self.lags
        rng = np.random.RandomState(self.random_state)
        stab = None

        if self.method == "slarac":
            B = 200 if self.n_subsamples is None else int(self.n_subsamples)
            coefs, self.efflags_ = slarac_fits(X, p, B, self.subsample_sizes, rng)
            score, stab, sel = _bootstrap_summary(coefs, self.stability)
            padded = np.nansum(np.abs(coefs), axis=0) / coefs.shape[0]       # Alg. 1: zero-padded mean
            agg = padded.reshape(N, p, N).max(axis=1)                          # Alg. 1: max over the lags
        elif self.method == "lasar":
            B = 100 if self.n_subsamples is None else int(self.n_subsamples)
            coefs = lasar_fits(X, p, B, self.subsample_sizes, self.lasar_cv, self.lasar_positive_only, rng)
            score, stab, sel = _bootstrap_summary(coefs, self.stability)
            padded = score
            agg = padded.reshape(N, p, N).max(axis=1)
        elif self.method == "qrbs":
            B = 600 if self.n_subsamples is None else int(self.n_subsamples)
            coefs = qrbs_fits(X, p, self.qrbs_alpha, B, rng)
            _, stab, sel = _bootstrap_summary(coefs, self.stability)
            score = np.quantile(np.abs(coefs), self.qrbs_q, axis=0)            # lag-resolved quantile
            padded = score
            # Alg. 2: sum |coefficient| over the lags first, then the quantile over the fits
            agg = np.quantile(np.abs(coefs).reshape(B, N, p, N).sum(axis=2), self.qrbs_q, axis=0)
        else:  # selvar
            score, coefs, self.selvar_lags_ = selvar_fit(X, p, self.selvar_batchsize, self.selvar_mxitr,
                                                         self.selvar_prss, self.selvar_lapack_nb)
            sel = self.selvar_lags_[:, None, :] == np.arange(1, p + 1)[None, :, None]   # (N, p, N)
            sel = sel.reshape(N, p * N)
            padded = score
            agg = score.reshape(N, p, N).sum(axis=1)                           # one lag per pair

        if self.method != "selvar" and self.select is None:
            sel = np.ones_like(sel, dtype=bool)

        self.coefs_ = coefs
        self.lag_scores_ = _split_lags(score, p)
        self.lag_scores_padded_ = _split_lags(padded, p)
        self.lag_selected_ = _split_lags(sel, p)
        self.lag_stability_ = None if stab is None else _split_lags(stab, p)
        self.lag_graph_scores_ = _split_lags(np.where(sel, score, 0.0), p)
        self.scores_ = agg
        self.tidybench_scores_ = agg.T.copy()
        return self
