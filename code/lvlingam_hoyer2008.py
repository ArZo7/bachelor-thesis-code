# ============================================================
# lvlingam_hoyer2008.py
# Latent VAR-LiNGAM exactly as in the original lvLiNGAM paper and code
# Bachelor Thesis: Empirical Evaluation of VAR Causal Discovery
# ============================================================
#
# [THESIS NOTE: WHAT THIS FILE IS]
# A line-by-line Python port of the reference implementation of
#
#   P. O. Hoyer, S. Shimizu, A. J. Kerminen and M. Palviainen (2008).
#   Estimation of causal effects using linear non-Gaussian causal models with
#   hidden variables. International Journal of Approximate Reasoning 49, 362-378.
#
# Reference code: lvlingampack (21 March 2007), sub-package `paper-exp`
# (estimateNetwork.m and everything it calls, with the EM algorithm in the C/MEX file
# learnIFModelMEX.c). Each function below names the file it ports. The original
# address (cs.helsinki.fi/group/neuroinf/lingam/lvlingam.tar.gz) is offline; the copy
# archived by the Internet Archive on 12 May 2024 was used.
#
# The paper estimates lvLiNGAM on i.i.d. data. As in VAR-LiNGAM (Hyvarinen et al., 2010),
# it is applied here to the residuals of a reduced-form VAR estimated by ordinary least
# squares, and the structural lag matrices are B_tau = (I - B_0) Phi_tau. That VAR step is
# the only addition to the original procedure (class LatentVARLiNGAMHoyer2008).
#
# [THESIS NOTE: THE PROCEDURE (estimate_network = estimateNetwork.m)]
#   1. Centre the data. The first round(T/4) samples are used for training, the rest for
#      choosing the number of hidden variables (the Matlab variable is called `half`).
#   2. For every number of hidden variables Nh = 0..max_hidden: n_estimate random restarts
#      of an independent factor analysis (IFA) model x = A s + n with
#        A  : No x (No+Nh) mixing matrix, no structure imposed,
#        s_j: mixture of K Gaussians per source (weights, means, variances learned),
#        n  : isotropic Gaussian noise with fixed variance noise_level (0.01).
#      Fitted by EM with the EXACT likelihood, which sums over all K^(No+Nh) combinations
#      of mixture components (Attias, 1999). The restart with the best training
#      likelihood is kept.
#   3. The number of hidden variables is chosen by the likelihood of the held-out data.
#   4. n_bootstrap resamples of the full data; EM is run again for A only (densities fixed).
#   5. The columns of the bootstrap matrices are matched (matchbases), every entry gets a
#      probability of being zero, P0 = exp(-0.5 (mean/std)^2 / sigma^2) with sigma = 4.3,
#      and the most probable zero pattern that gives a valid model is chosen.
#   6. Every valid assignment of columns to hidden variables gives a model; B is obtained by
#      permuting the mixing matrix to lower-triangular form (basis2model).
#   7. B is averaged over the bootstrap samples, |B| < 1 std is set to zero, and the model
#      is put into canonical form (canonical).
#
# [THESIS NOTE: DEFAULTS = THE SETTINGS OF THE PAPER (tests.m, testlvlingam.m, estimateNetwork.m)]
#   K = 2 Gaussians, noise_level = 0.01, 5000 EM iterations, max_hidden = 1, 5 restarts,
#   10 bootstrap samples, sigma = 4.3, final threshold 1 std.
#
# [THESIS NOTE: WHAT IS NOT IDENTICAL, AND WHY]
#   - Random numbers: Matlab's legacy rand('seed')/randn('seed') generator cannot be
#     reproduced in numpy, so the random initial values and bootstrap samples differ from
#     a Matlab run with the same seed. Given the SAME initial values and bootstrap samples,
#     this port gives the same result as the original code (verified against the original
#     Matlab/C code under GNU Octave, see hoyer2008_verification/README.md).
#   - dmperm (Matlab) is replaced by an equivalent test: a square matrix can be permuted
#     to lower-triangular form exactly when rows with a single remaining non-zero can be
#     peeled off one by one; for such a matrix the assignment of columns to variables is
#     unique, so B is identical. (Only for structurally singular matrices, which
#     consolidatebasis practically excludes, could the two differ.)
#   - The search over zero patterns (inferenceModel.m) enumerates all 2^n patterns. Here
#     the same pattern is found by testing the patterns in decreasing probability: exactly
#     the same result for n <= 22 entries (all patterns are scored); for larger matrices a
#     best-first search is used, which can differ only for patterns with exactly equal
#     probability. The original loop is infeasible there (2^30 iterations for 5 x 6).
#   - The original stops with an error in two places, kept here: matchbases cannot handle
#     more than 6 columns (No + Nh > 6), and the final averaging fails if bootstrap
#     samples give different numbers of models. allow_large_match=True replaces the
#     brute-force matching by optimal (Hungarian) matching for No + Nh > 6; this is an
#     extension, NOT part of the paper.
#   - Two quirks of the original are reproduced on purpose: the NaN check in the EM loop
#     never triggers (it compares with NAN), and canonical() skips the first latent
#     variable after merging two proportional latents.
# ============================================================

import heapq
import itertools
import math

import numpy as np

# ------------------------------------------------------------------------------------------
# Paper settings
# ------------------------------------------------------------------------------------------
PAPER_DEFAULTS = dict(
    n_gaussians=2,        # tests.m: numberOfGaussians = 2
    noise_level=0.01,     # testlvlingam.m: noiseLevel = 0.01
    n_iterations=5000,    # tests.m: numberOfIterations = 5000
    max_hidden=1,         # tests.m: maxLatentVars = 1
    n_estimate=5,         # tests.m: Nestimate = 5
    n_bootstrap=10,       # tests.m: Nbootstrap = 10
    sigma=4.3,            # estimateNetwork.m: sigma = 4.3
    edge_threshold=1.0,   # inferenceModel.m: threshold = 1 (|B| < 1 std -> 0)
)


# ==========================================================================================
# 1. IFA model and exact EM  (learnIFModelMEX.c, createDistribution.m, density.m)
# ==========================================================================================
class IFModel:
    """IFModel structure of estimateNetwork.m: A, means, variances, weights (K x D each)."""

    def __init__(self, A, means, variances, weights, noise_level):
        self.A = np.array(A, dtype=float)
        self.means = np.array(means, dtype=float)
        self.variances = np.array(variances, dtype=float)
        self.weights = np.array(weights, dtype=float)
        self.noise_level = float(noise_level)

    @property
    def n_observed(self):
        return self.A.shape[0]

    @property
    def n_latent(self):
        return self.A.shape[1] - self.A.shape[0]

    def copy(self):
        return IFModel(self.A, self.means, self.variances, self.weights, self.noise_level)


def statelist(D, K):
    """statelist.m / statelist() in the C file: all K^D states, 0-based, last index fastest."""
    return np.array(list(itertools.product(range(K), repeat=D)), dtype=int)


def rescale_model(A, means, variances, weights):
    """rescaleModel() in learnIFModelMEX.c: unit-variance sources, A columns rescaled."""
    sigma_sq = np.sum(weights * (variances + means ** 2), axis=0) - np.sum(weights * means, axis=0) ** 2
    means = means / np.sqrt(sigma_sq)
    variances = variances / sigma_sq
    if A is not None:
        A = A * np.sqrt(sigma_sq)[None, :]
    return A, means, variances


def create_distribution_peak(rng, K):
    """createDistribution.m, shape 'peak' (a Laplace-like mixture). Same order of random draws."""
    w = np.zeros(K)
    m = np.zeros(K)
    v = np.zeros(K)
    noise = rng.standard_normal() * 0.005
    w[0] = 0.95 + noise
    w[1:] = (1 - 0.95 - noise) / (K - 1)
    v[0] = 0.1 + rng.standard_normal() * 0.01
    v[1:] = 5 + rng.standard_normal(K - 1) * 0.1
    return m, v, w


class _EMWorkspace:
    """Precomputed state tables for one (D, K)."""

    def __init__(self, D, K):
        self.D, self.K = D, K
        self.states = statelist(D, K)                      # (S, D)
        self.S = self.states.shape[0]
        self.cols = np.arange(D)

    def state_params(self, means, variances, weights):
        mq = means[self.states, self.cols]                 # (S, D)
        vq = variances[self.states, self.cols]
        log_pq = np.log(weights[self.states, self.cols]).sum(axis=1)
        return mq, vq, log_pq


def _pstate_given_x(ws, X, A, means, variances, weights, lam):
    """pstategivenx(): posterior P(q | x_t), shape (S, T), via log and max-subtraction."""
    M, T = X.shape
    mq, vq, log_pq = ws.state_params(means, variances, weights)
    logp = np.empty((ws.S, T))
    eye = np.eye(M)
    for i in range(ws.S):
        meanq = A @ mq[i]
        sigmaq = (A * vq[i]) @ A.T + lam * eye
        a = math.log(1.0 / math.sqrt(abs(np.linalg.det(2 * np.pi * sigmaq))))
        Xm = X - meanq[:, None]
        quad = np.sum(Xm * np.linalg.solve(sigmaq, Xm), axis=0)
        logp[i] = log_pq[i] + a - 0.5 * quad
    logp -= logp.max(axis=0, keepdims=True)
    p = np.exp(logp)
    return p / p.sum(axis=0, keepdims=True)


def _s_given_qx(X, A, mq_i, vq_i, lam):
    """meanssgivenqx(): posterior mean (D x T) and covariance (D x D) of s given x and state q."""
    AtiL = A.T / lam
    sigmaq2 = np.linalg.inv(AtiL @ A + np.diag(1.0 / vq_i))
    s = sigmaq2 @ ((mq_i / vq_i)[:, None] + AtiL @ X)
    return s, sigmaq2


def _mean_marginal(ws, X, A, means, variances, weights, lam):
    """meanMarginalpstategivenx(): mean over t of P(q_j = k | x_t), shape (K, D)."""
    p = _pstate_given_x(ws, X, A, means, variances, weights, lam)
    out = np.zeros((ws.K, ws.D))
    pbar = p.mean(axis=1)
    for j in range(ws.D):
        for k in range(ws.K):
            out[k, j] = pbar[ws.states[:, j] == k].sum()
    return out


def learn_if_model(X, model, n_iterations, update_distributions):
    """
    learnIFModel.m + learnIFModelMEX.c: EM for the IFA model, in exactly the order of the C
    main loop (weights -> A -> means/variances -> rescale). X has shape (No, T).
    """
    m = model.copy()
    A, means, variances, weights, lam = m.A, m.means, m.variances, m.weights, m.noise_level
    D = A.shape[1]
    K = means.shape[0]
    T = X.shape[1]
    ws = _EMWorkspace(D, K)

    # "skaalaus": the initial distributions are rescaled (with a dummy A)
    _, means, variances = rescale_model(None, means, variances, weights)

    for _ in range(n_iterations):
        # weights
        if update_distributions:
            weights = _mean_marginal(ws, X, A, means, variances, weights, lam)

        # A = (1/T sum x E[s|x]^T) (1/T sum E[s s^T|x])^{-1}
        p = _pstate_given_x(ws, X, A, means, variances, weights, lam)
        mq, vq, _ = ws.state_params(means, variances, weights)
        Es = np.zeros((D, T))
        Ess = np.zeros((D, D))
        for i in range(ws.S):
            s, sig = _s_given_qx(X, A, mq[i], vq[i], lam)
            ps = s * p[i]
            Es += ps
            Ess += (ps @ s.T) / T + sig * p[i].mean()
        A = (X @ Es.T / T) @ np.linalg.inv(Ess)

        # means and variances (with the new A and the new weights)
        if update_distributions:
            mmpgx = _mean_marginal(ws, X, A, means, variances, weights, lam)
            p = _pstate_given_x(ws, X, A, means, variances, weights, lam)
            ax = np.zeros((K, D))
            ax2 = np.zeros((K, D))
            for i in range(ws.S):
                s, sig = _s_given_qx(X, A, mq[i], vq[i], lam)
                for j in range(D):
                    k = ws.states[i, j]
                    ax[k, j] += np.mean(p[i] * s[j])
                    ax2[k, j] += np.mean(p[i] * (s[j] ** 2 + sig[j, j]))
            means = ax / mmpgx
            variances = ax2 / mmpgx - means ** 2

        A, means, variances = rescale_model(A, means, variances, weights)
        # (The original's NaN check, `if (IND(A,0,0) - NAN < EPSILON)`, is never true.)

    return IFModel(A, means, variances, weights, lam)


def density(X, A, means, variances, weights, noise_level):
    """density.m: p(x_t) of the IFA model, computed exactly as in Matlab (no log-sum-exp)."""
    M, T = X.shape
    D = A.shape[1]
    K = means.shape[0]
    ws = _EMWorkspace(D, K)
    mq, vq, _ = ws.state_params(means, variances, weights)
    pq_all = np.prod(weights[ws.states, ws.cols], axis=1)
    f = np.zeros(T)
    lam = np.eye(M) * noise_level
    for i in range(ws.S):
        meanq = A @ mq[i]
        sigmaq = (A * vq[i]) @ A.T + lam
        Xm = X - meanq[:, None]
        f += pq_all[i] * (abs(np.linalg.det(2 * np.pi * sigmaq)) ** (-0.5)) * \
            np.exp(-0.5 * np.sum(Xm * (np.linalg.inv(sigmaq) @ Xm), axis=0))
    return f


def evaluate_obj(model, X):
    """evaluateObj.m: -mean log p(x) (Inf if a density is not positive or A is all zeros)."""
    if np.sum(np.abs(model.A)) > 0:
        f = density(X, model.A, model.means, model.variances, model.weights, model.noise_level)
    else:
        f = np.zeros(1)
    if np.all(f > 0):
        return -np.sum(np.log(f)) / f.size
    return np.inf


# ==========================================================================================
# 2. Model set, model selection, bootstrap  (learnIFModelSet.m, chooseBestIFModel.m, bootstrap.m)
# ==========================================================================================
def init_candidate(rng, n_observed, n_latent, K, noise_level):
    """Random start of learnIFModelSet.m: A = randn(No, No+i), 'peak' distributions per source."""
    D = n_observed + n_latent
    A = rng.standard_normal((n_observed, D))
    means, variances, weights = np.zeros((K, D)), np.zeros((K, D)), np.zeros((K, D))
    for k in range(D):
        means[:, k], variances[:, k], weights[:, k] = create_distribution_peak(rng, K)
    return IFModel(A, means, variances, weights, noise_level)


def bootstrap_indices(rng, T):
    """bootstrap.m: inds = ceil(rand(1,rows)*rows) (0-based here)."""
    return np.ceil(rng.random(T) * T).astype(int) - 1


def learn_if_model_set(train, max_hidden, K, noise_level, n_iterations, n_estimate, rng, log=None):
    """learnIFModelSet.m: best of n_estimate restarts (training likelihood) for every Nh."""
    No = train.shape[0]
    model_set = []
    for i in range(max_hidden + 1):
        best_obj, best = np.inf, None
        for _ in range(n_estimate):
            cand = init_candidate(rng, No, i, K, noise_level)
            cand = learn_if_model(train, cand, n_iterations, True)
            obj = evaluate_obj(cand, train)
            if log is not None:
                log.append(("train", i, obj))
            if obj < best_obj:
                best, best_obj = cand, obj
        if best is None:
            raise RuntimeError(f"learnIFModelSet: no valid model with {i} hidden variables")
        model_set.append(best)
    return model_set


def choose_best_if_model(model_set, test, log=None):
    """chooseBestIFModel.m: number of hidden variables by held-out likelihood."""
    best_obj, best = np.inf, None
    for model in model_set:
        obj = evaluate_obj(model, test)
        if log is not None:
            log.append(("test", model.n_latent, obj))
        if obj < best_obj:
            best, best_obj = model, obj
    if best is None:
        raise RuntimeError("chooseBestIFModel: every model has an infinite objective")
    return best


def bootstrap(model, data, n_iterations, n_bootstrap, rng):
    """bootstrap.m: EM for A only (distributions fixed) on n_bootstrap resampled data sets."""
    T = data.shape[1]
    A_set, mean_set = [], []
    for _ in range(n_bootstrap):
        inds = bootstrap_indices(rng, T)
        sampled = data[:, inds]
        mean_set.append(sampled.mean(axis=1))
        A_set.append(learn_if_model(sampled, model, n_iterations, False).A)
    return A_set, mean_set


# ==========================================================================================
# 3. From mixing matrices to causal models  (matchbases.m, consolidatebasis.m,
#    basis2model.m, canonical.m, inferenceModel.m)
# ==========================================================================================
def matchbases(A_est, allow_large=False):
    """matchbases.m: align columns (permutation + sign) of every matrix with the first one."""
    N = A_est[0].shape[1]
    A1 = A_est[0]
    out = [A1.copy()]
    if N > 6 and not allow_large:
        raise ValueError("matchbases: 'Cannot yet handle this large matrices' (No + Nh > 6)")
    if N > 6:   # extension, not in the paper: optimal assignment on the same cost
        from scipy.optimize import linear_sum_assignment
        for A2 in A_est[1:]:
            cost = np.zeros((N, N))
            for a in range(N):
                for b in range(N):
                    s = np.sign(A2[:, b] @ A1[:, a])
                    cost[a, b] = np.sum(np.abs(A2[:, b] * s - A1[:, a]))
            r, c = linear_sum_assignment(cost)
            A2p = A2[:, c]
            out.append(A2p * np.sign(np.diag(A2p.T @ A1))[None, :])
        return out
    allperms = list(itertools.permutations(range(N)))[::-1]   # Matlab perms(): reverse lexicographic
    for A2 in A_est[1:]:
        best, Am = np.inf, None
        for perm in allperms:
            A2p = A2[:, perm]
            s = np.sign(np.diag(A2p.T @ A1))
            A2p = A2p * s[None, :]
            c = np.sum(np.abs(A2p - A1))
            if c < best:
                best, Am = c, A2p
        out.append(Am)
    return out


def consolidatebasis(A):
    """consolidatebasis.m: drop zero columns and merge exactly proportional columns."""
    A = A[:, np.sum(np.abs(A), axis=0) > 1e-12].copy()
    while True:
        changed = False
        N = A.shape[1]
        nA = A / np.sqrt(np.sum(A ** 2, axis=0))[None, :]
        for i in range(N):
            for j in range(i + 1, N):
                if not changed:
                    ip = abs(nA[:, i] @ nA[:, j])
                    if ip >= 1 - 1e-12:
                        nind = [k for k in range(N) if k not in (i, j)]
                        oldnorms = np.sqrt(np.sum(A[:, [i, j]] ** 2, axis=0))
                        newnorm = np.sqrt(np.sum(oldnorms ** 2))
                        cvec = A[:, i] / np.linalg.norm(A[:, i]) * newnorm
                        A = np.column_stack([A[:, nind], cvec])
                        changed = True
        if not changed:
            break
    A[np.abs(A) < 1e-9] = 0
    return A


def _triangular_matching(M):
    """
    Replaces [p,q] = dmperm(M) + the triu() test of basis2model.m: returns, for every row
    (variable), the column assigned to it if M can be permuted to lower-triangular form
    with a non-zero diagonal, otherwise None. The assignment is then unique.
    """
    n = M.shape[0]
    nz = M != 0
    rows, cols = set(range(n)), set(range(n))
    col_of_row = [None] * n
    while rows:
        found = False
        for r in sorted(rows):
            cs = [c for c in cols if nz[r, c]]
            if len(cs) == 1:
                col_of_row[r] = cs[0]
                rows.remove(r)
                cols.remove(cs[0])
                found = True
                break
        if not found:
            return None
    return np.array(col_of_row)


def basis2model(Aobs, means=None):
    """basis2model.m: all possible canonical lvLiNGAM models for an overcomplete basis."""
    if Aobs.shape[1] < Aobs.shape[0]:
        return []
    Aobs = consolidatebasis(Aobs)
    N = Aobs.shape[1]
    No = Aobs.shape[0]
    Nh = N - No
    if means is None:
        means = np.zeros(No)
    means = np.asarray(means, dtype=float)

    if Nh == 0:
        Aobs = Aobs.copy()
        Aobs[np.abs(Aobs) < 1e-9] = 0
        sigma = _triangular_matching(Aobs)
        if sigma is None:
            return []
        W = np.linalg.inv(Aobs[:, sigma])
        e = 1.0 / np.diag(W)
        W = W / np.diag(W)[:, None]
        B = np.eye(N) - W
        B[np.abs(B) < 1e-9] = 0
        return [dict(B=B, e=e, ci=(np.eye(N) - B) @ means, No=N)]

    models = []
    for hidd in itertools.combinations(range(N), Nh):        # same order as the Matlab loop
        hidd = list(hidd)
        obs = [k for k in range(N) if k not in hidd]
        Aaug = np.vstack([np.hstack([Aobs[:, hidd], Aobs[:, obs]]),
                          np.hstack([np.eye(Nh), np.zeros((Nh, No))])])
        Aaug[np.abs(Aaug) < 1e-12] = 0
        sigma = _triangular_matching(Aaug)
        if sigma is None:
            continue
        Am = Aaug[:, sigma]
        if np.linalg.cond(Am) > 1e12:
            continue
        Waug = np.linalg.inv(Am)
        e = 1.0 / np.diag(Waug)
        Waug = Waug / np.diag(Waug)[:, None]
        Bnew = np.eye(N) - Waug
        Bnew[np.abs(Bnew) < 1e-12] = 0

        # pairwise check that the result is stable/faithful
        failed = False
        for i in range(No):
            for j in range(i + 1, No):
                Ap = Aobs[[i, j], :]
                Ap = Ap[:, np.sum(np.abs(Ap), axis=0) > 1e-12]
                z1 = np.any(np.abs(Ap[0]) < 1e-12)
                z2 = np.any(np.abs(Ap[1]) < 1e-12)
                if z1 and z2:
                    if Bnew[i, j] != 0 or Bnew[j, i] != 0:
                        failed = True
                elif z1:
                    if Bnew[i, j] != 0:
                        failed = True
                elif z2:
                    if Bnew[j, i] != 0:
                        failed = True
        if failed:
            continue
        ci = np.zeros(N)
        ci[:No] = (np.eye(No) - Bnew[:No, :No]) @ means
        models.append(dict(B=Bnew, e=e, ci=ci, No=No))
    return models


def canonical(model):
    """canonical.m: the equivalent canonical lvLiNGAM model (quirks of the original kept)."""
    B, e, ci, No = model["B"].copy(), model["e"].copy(), model["ci"].copy(), model["No"]

    def drop(k):
        nonlocal B, e, ci
        ind = [x for x in range(B.shape[0]) if x != k]
        B, e, ci = B[np.ix_(ind, ind)], e[ind], ci[ind]

    # latent variables without children
    i = No
    while i < B.shape[0]:
        if not np.any(B[:, i]):
            drop(i)
            i = No - 1
        i += 1
    N = B.shape[0]

    # x -> latent -> y  becomes  x -> y
    while True:
        changemade = False
        Bnew = np.zeros_like(B)
        Bnew[:No, :] = B[:No, :]
        for i in range(No, N):
            for j in range(N):
                if B[i, j] != 0:
                    for k in range(N):
                        Bnew[k, j] += B[i, j] * B[k, i]
                    changemade = True
        B = Bnew
        if not changemade:
            break

    # latent variables with a single child
    i = No
    while i < B.shape[0]:
        if np.sum(B[:, i] != 0) == 1:
            j = int(np.flatnonzero(B[:, i] != 0)[0])
            e[j] = math.sqrt(e[j] ** 2 + (B[j, i] ** 2) * (e[i] ** 2))
            ci[j] = ci[j] + B[j, i] * ci[i]
            drop(i)
            i = No - 1
        i += 1

    # latent variables with exactly proportional loadings
    i = No
    while i < B.shape[0]:
        for j in range(i + 1, B.shape[0]):
            prop = False
            ind1 = np.flatnonzero(B[:, i])
            ind2 = np.flatnonzero(B[:, j])
            if len(ind1) == len(ind2) and np.all(ind1 == ind2):
                relvals = B[ind1, j] / B[ind2, i]
                if np.all(relvals / relvals[0] == 1):
                    prop, rv = True, relvals[0]
            if prop:
                e[i] = math.sqrt((rv ** 2) * e[j] ** 2 + e[i] ** 2)
                ci[i] = rv * ci[j] + ci[i]
                drop(j)
                i = No          # the original sets i = No+1 and then steps on (skips one)
                break
        i += 1

    # unit variance and zero mean for the latent variables
    for i in range(No, B.shape[0]):
        B[:, i] = B[:, i] * e[i]
        ci[i] = ci[i] / e[i]
        e[i] = 1.0
    N = B.shape[0]
    mvec = np.linalg.inv(np.eye(N) - B) @ ci
    mvec = mvec[:No]
    ci[:No] = (np.eye(No) - B[:No, :No]) @ mvec
    ci[No:] = 0
    return dict(B=B, e=e, ci=ci, No=No)


def _pattern_order(Psorted, n_exact=22, max_patterns=2_000_000):
    """
    Zero patterns in the order in which inferenceModel.m would accept them: decreasing
    probability, ties broken by the loop counter (addBit counts in binary, last entry
    fastest). Yields (flip vector, probability). The all-ones pattern is never evaluated
    by the original loop and is excluded here as well.
    """
    n = len(Psorted)
    if n <= n_exact:
        idx = np.arange(2 ** n - 1, dtype=np.int64)
        prob = np.ones(idx.size)
        for i in range(n):                      # same multiplication order as prod() in Matlab
            bit = (idx >> (n - 1 - i)) & 1
            prob *= np.where(bit == 1, Psorted[i], 1 - Psorted[i])
        order = np.lexsort((idx, -prob))
        for c in order:
            if not prob[c] > 0:
                return
            flips = ((int(idx[c]) >> (n - 1 - np.arange(n))) & 1).astype(bool)
            yield flips, prob[c]
        return
    # best-first search over sets of flipped entries (identical except for exact ties)
    with np.errstate(divide="ignore"):
        cost = np.log1p(-Psorted) - np.log(Psorted)          # >= 0, as Psorted <= 0.5
    order = np.argsort(cost, kind="stable")
    base = np.sum(np.log1p(-Psorted))
    heap = [(0.0, ())]
    count = 0
    while heap and count < max_patterns:
        c, subset = heapq.heappop(heap)
        flips = np.zeros(n, dtype=bool)
        flips[list(order[list(subset)])] = True
        if not flips.all():
            yield flips, math.exp(base - c)
            count += 1
        last = subset[-1] if subset else -1
        if last + 1 < n:
            heapq.heappush(heap, (c + cost[order[last + 1]], subset + (last + 1,)))
            if subset:
                heapq.heappush(heap, (c - cost[order[last]] + cost[order[last + 1]],
                                      subset[:-1] + (last + 1,)))


def inference_model(A_set, mean_set, sigma=4.3, edge_threshold=1.0, allow_large_match=False):
    """inferenceModel.m: zero pattern, lvLiNGAM models, bootstrap means, final threshold."""
    A_matched = matchbases(A_set, allow_large=allow_large_match)
    n_boot = len(A_set)
    A_stack = np.stack(A_matched)
    A_mean = A_stack.mean(axis=0)
    A_std = np.sqrt(((A_stack - A_mean) ** 2).mean(axis=0))
    with np.errstate(divide="ignore", invalid="ignore"):
        P_zero = np.exp(-0.5 * ((A_mean / A_std) ** 2) / sigma ** 2)
    P_zero = P_zero.reshape(-1, order="F")                       # column-major as in Matlab
    zero_elements = ~(P_zero < 0.5)
    P_zero[zero_elements] = 1 - P_zero[zero_elements]
    inds = np.argsort(P_zero, kind="stable")
    P_sorted = P_zero[inds]
    zero_elements = zero_elements[inds]
    total_probability = 1.0 - float(np.prod(P_sorted))          # all patterns except all-ones

    best_model, best_probability = [], 0.0
    full_size = A_matched[0].size
    for flips, prob in _pattern_order(P_sorted):
        flipped = zero_elements ^ flips
        A_result = []
        for A in A_matched:
            Ar = A.reshape(-1, order="F").copy()
            Ar[inds[flipped]] = 0
            A_result.append(Ar.reshape(A.shape, order="F"))
        if consolidatebasis(A_result[0]).size != full_size:
            continue
        candidate = [basis2model(A_result[i], mean_set[i]) for i in range(n_boot)]
        if len(candidate[0]) > 0:
            best_model, best_probability = candidate, prob
            break

    models = []
    n_models = len(best_model[0]) if best_model else 0
    for j in range(n_models):
        Bs = np.stack([best_model[i][j]["B"] for i in range(n_boot)])   # IndexError as in Matlab
        es = np.stack([best_model[i][j]["e"] for i in range(n_boot)])
        cis = np.stack([best_model[i][j]["ci"] for i in range(n_boot)])
        B_mean, e_mean, ci_mean = Bs.mean(axis=0), es.mean(axis=0), cis.mean(axis=0)
        B_var = ((Bs - B_mean) ** 2).mean(axis=0)
        B_mean[np.abs(B_mean) < edge_threshold * np.sqrt(B_var)] = 0
        models.append(canonical(dict(B=B_mean, e=e_mean, ci=ci_mean, No=best_model[0][j]["No"])))
    probability = best_probability / total_probability if total_probability > 0 else 0.0
    return models, probability


# ==========================================================================================
# 4. Full procedure  (estimateNetwork.m)
# ==========================================================================================
def estimate_network(data, n_gaussians=2, max_hidden=1, noise_level=0.01, n_iterations=5000,
                     seed=0, n_estimate=5, n_bootstrap=10, sigma=4.3, edge_threshold=1.0,
                     allow_large_match=False, rng=None):
    """
    estimateNetwork.m. data has shape (No, T) as in Matlab. Returns (models, probability,
    info); models is a list of canonical lvLiNGAM models (dict with B, e, ci, No), where B
    covers the observed variables first and then the remaining hidden variables.
    """
    rng = np.random.default_rng(seed) if rng is None else rng
    data = np.asarray(data, dtype=float)
    data = data - data.mean(axis=1, keepdims=True)
    rows = data.shape[1]
    half = int(math.floor(rows / 4 + 0.5))                      # Matlab round(rows/4)
    train, test = data[:, :half], data[:, half:]
    log = []
    model_set = learn_if_model_set(train, max_hidden, n_gaussians, noise_level, n_iterations,
                                   n_estimate, rng, log)
    best = choose_best_if_model(model_set, test, log)
    A_set, mean_set = bootstrap(best, data, n_iterations, n_bootstrap, rng)
    models, probability = inference_model(A_set, mean_set, sigma, edge_threshold, allow_large_match)
    info = dict(n_hidden_selected=best.n_latent, log=log, A_set=A_set, best_if_model=best)
    return models, probability, info


# ==========================================================================================
# 5. Latent VAR-LiNGAM: VAR stage + Hoyer et al. (2008) on the residuals
# ==========================================================================================
def var_ols_residuals(X, lags):
    """Reduced-form VAR(lags) with intercept by OLS. X: (T, N). Returns Phi (N, N*lags), residuals (T-lags, N)."""
    T, N = X.shape
    Y = X[lags:]
    Z = np.hstack([X[lags - k:T - k] for k in range(1, lags + 1)] + [np.ones((T - lags, 1))])
    coef, *_ = np.linalg.lstsq(Z, Y, rcond=None)
    resid = Y - Z @ coef
    Phi = coef[:-1].T                                           # row = effect, column = cause
    return Phi, resid


class LatentVARLiNGAMHoyer2008:
    """
    Latent VAR-LiNGAM with the original lvLiNGAM estimator of Hoyer et al. (2008).

        1. OLS VAR(lags) -> residuals e_t                              (VAR-LiNGAM step 1)
        2. estimate_network(e_t) with the settings of the paper        (Hoyer et al., 2008)
        3. B_0 = observed block of B of the first returned model; B_tau = (I - B_0) Phi_tau

    The paper returns all observationally equivalent models. A graph benchmark needs one,
    so the FIRST model is used and the number of models is reported (n_models). If no
    model is found, all matrices are zero and n_models = 0.
    Output keys match the benchmark wrappers: lag1, lag2, inst, lags_full (row = effect).
    """
    graphs = ("Lag-1", "Lag-2", "Instantaneous")

    def __init__(self, lags=2, seed=0, **params):
        self.lags = lags
        self.seed = seed
        self.params = dict(PAPER_DEFAULTS)
        self.params.update(params)

    def fit_predict(self, X):
        X = np.asarray(X, dtype=float)
        N = X.shape[1]
        Phi, resid = var_ols_residuals(X, self.lags)
        p = self.params
        models, probability, info = estimate_network(
            resid.T, n_gaussians=p["n_gaussians"], max_hidden=p["max_hidden"],
            noise_level=p["noise_level"], n_iterations=p["n_iterations"], seed=self.seed,
            n_estimate=p["n_estimate"], n_bootstrap=p["n_bootstrap"], sigma=p["sigma"],
            edge_threshold=p["edge_threshold"], allow_large_match=p.get("allow_large_match", False))
        if models:
            B_full = models[0]["B"]
            B0 = B_full[:N, :N].copy()
            loadings = B_full[:N, N:].copy()
        else:
            B0 = np.zeros((N, N))
            loadings = np.zeros((N, 0))
        W = np.eye(N) - B0
        lags_full = [W @ Phi[:, k * N:(k + 1) * N] for k in range(self.lags)]
        out = {"lags_full": lags_full, "inst": B0.copy(), "latent_loadings": loadings,
               "n_models": len(models), "probability": probability,
               "n_hidden_selected": info["n_hidden_selected"],
               "all_models_inst": [m["B"][:N, :N].copy() for m in models]}
        for k, key in enumerate(["lag1", "lag2"]):
            m = lags_full[k].copy() if k < self.lags else np.zeros((N, N))
            np.fill_diagonal(m, 0.0)
            out[key] = m
        np.fill_diagonal(out["inst"], 0.0)
        return out
