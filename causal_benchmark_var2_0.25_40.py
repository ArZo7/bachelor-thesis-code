# ============================================================
# causal_benchmark_var2_0.25_40.py
# Monte Carlo benchmark of causal discovery methods for VAR(2) time series with
# hidden confounders, for one network configuration (N = 40, edge probability 0.25).
# ============================================================
#
# Matrix convention (as in Hyvärinen et al., 2010, and the `lingam` package):
#
#       x_t = B_0 x_t + B_1 x_{t-1} + B_2 x_{t-2} + e_t
#       B_tau[i, j] != 0   <=>   x_j(t-tau) -> x_i(t)      (row = effect, column = cause)
#
# SyntheticVARGenerator uses the same convention for A_tau and for the
# instantaneous DAG B_0.
#
# Evaluated graphs:
#   Lag-1          lag-1 graph (structural B_1 for the LiNGAM methods,
#                  reduced-form Phi_1 for VAR-Lasso and CoCaLa)
#   Lag-2          lag-2 graph (B_2 or Phi_2)
#   Instantaneous  contemporaneous DAG B_0, for the two LiNGAM methods only;
#                  VAR-Lasso and CoCaLa have no instantaneous model.
#
# One Monte Carlo run (run_single_experiment):
#   1. Generate a VAR(2) dataset with instantaneous DAG B_0, L hidden confounders and Laplace noise.
#   2. Drop the confounders, so the methods only see the N observed series (OBS_*).
#   3. Standardise every series.
#   4. Take the true graphs from the generator: Lag-1 (A_1), Lag-2 (A_2), Instantaneous (B_0).
#   5. Fit each method once. It returns a lag-1 and a lag-2 matrix and, for the LiNGAM
#      methods, an instantaneous matrix.
#   6. Threshold each matrix to a binary graph (adaptive_threshold_graph, diagonal ignored).
#   7. Score each graph against its true graph: SHD, precision, recall (= TPR), FPR and F1 on
#      the binary graph, and ROC-AUC on the unthresholded scores (link_auc).
#
# Methods:
#   VAR-Lasso          least squares with an L1 penalty on the lags, equation by equation -> Phi_1, Phi_2.
#   VAR-LiNGAM         OLS VAR -> residuals -> ICA-LiNGAM (FastICA; square model, no hidden
#                      confounders) -> B_0, then B_tau = (I - B_0) Phi_tau (Hyvärinen et al., 2010).
#   Latent VAR-LiNGAM  least-squares VAR (small ridge penalty) -> residuals -> overcomplete ICA model
#                      e_t = B_0 e_t + Lambda f_t + eps_t (N x (N + L_h) mixing matrix), fitted by
#                      maximum likelihood with the hidden sources integrated out by Monte Carlo
#                      (PyTorch, Adam) -> B_0, then B_tau = (I - B_0) Phi_tau
#                      (lvLiNGAM model of Hoyer et al., 2008; Geiger et al., 2015).
#   CoCaLa (SLARAC)    bootstrap OLS VARs with a random lag order, score = mean |coefficient|
#                      (Weichwald et al., 2020). Reduced form, no instantaneous model.
# None of the methods removes the lagged bias caused by autocorrelated confounders;
# Latent VAR-LiNGAM models the confounders at time t only.
# ============================================================

import os
import time
import warnings
import traceback

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.linear_model import Lasso
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

import networkx as nx
import matplotlib
matplotlib.use('Agg')  # no display needed
import matplotlib.pyplot as plt
import seaborn as sns

# If `lingam` is not installed, VAR-LiNGAM is reported as "Missing Library".
try:
    import lingam
    LINGAM_AVAILABLE = True
except ImportError:
    lingam = None
    LINGAM_AVAILABLE = False

# cocala.py (same folder): the CoCaLa algorithms (Weichwald et al., 2020).
# If it is missing, CoCaLa is reported as "Missing Library".
try:
    from cocala import CoCaLa
    COCALA_AVAILABLE = True
except ImportError:
    CoCaLa = None
    COCALA_AVAILABLE = False

# Also hides sklearn ConvergenceWarnings; comment out when debugging.
warnings.filterwarnings("ignore")

# ============================================================
# CONFIGURATION
# ============================================================

# One network configuration (N, edge probability); the sample size T and the number
# of latent confounders L are varied within this script.

N_OBSERVED = 40                  # number of observed variables
LATENT_VALUES = [0, 1, 2, 3, 4]  # number of latent confounders (L = 0: causal sufficiency)
T_VALUES = [100, 250, 5000]      # short (e.g. quarterly macro data), medium and long (e.g. daily
                                 # financial data) samples

TRUE_LAGS = 2                    # lag order of the data-generating process; every method is
                                 # fitted with this lag order
DENSITY = 0.25                   # edge probability of A_1 and A_2: on average 390.0 of the
                                 # 1560 possible edges per lag
INST_DENSITY = 0.25              # edge probability of the instantaneous DAG B_0 (on average 195.0 of 780 pairs)
LATENT_CHILDREN = 3              # observed variables affected by each latent confounder at time t
LATENT_PERSISTENCE = 0.5         # rho of the latent AR(1). With rho = 0 the confounding is purely
                                 # contemporaneous (only the ICA step is affected); with rho > 0,
                                 # f_{t-1} is predictable from x_{t-1}, so the lag matrices are biased too.
LATENT_LAGGED_EFFECTS = False    # if True, f_{t-1} also affects the latent's children directly
NOISE_TYPE = "laplace"           # "laplace" | "uniform" | "mixed" | "gaussian"

MC_RUNS = 20                     # Monte Carlo runs per (T, L) cell
BASE_SEED = 42                   # base of the per-run seeds (see main)

# VAR-Lasso penalty. sklearn minimises
#   (1 / (2 n)) * ||y - Z w||_2^2 + alpha * ||w||_1
# Hsu, Hung & Chang (2008) choose the penalty by an information criterion or
# cross-validation; here it is fixed, so it is the same in every (T, L) cell.
LASSO_ALPHA = 0.025

# Latent VAR-LiNGAM
LATENT_L1_LAMBDA = 0.05          # L1 penalty on the off-diagonal entries of W (= -B_0)
LATENT_LAMBDA_L1 = 0.05          # L1 penalty on the loadings Lambda (switches off unused hidden sources)
LATENT_N_HIDDEN = 4              # number of hidden sources in the model (columns of Lambda). An integer is
                                 # a fixed upper bound, the same in every (T, L) cell, so the true L is not
                                 # used; "oracle" uses the true number of confounders instead.
LATENT_MC_SAMPLES = 32           # Monte Carlo samples for integrating out the hidden sources; 64, 128 and
                                 # 256 samples gave the same F1 within run-to-run variation
LATENT_N_ITER = 1000             # full-batch Adam iterations. N = 40 has the most parameters; 250, 500
                                 # and 1000 iterations gave identical graphs at T = 5000.
LATENT_LR = 0.01                 # Adam learning rate
RIDGE_PENALTY = 1e-3             # small ridge penalty for the first-stage VAR

# Lag order of VAR-LiNGAM. With the true lag order, any loss of accuracy at L > 0 is
# caused by the confounders. Setting it to 1 gives a misspecified VAR(1): the lag-2
# dynamics then stay in the residuals and violate the independence assumption of ICA
# (and the lag-2 graph is empty). Use a separate RESULTS_DIR for each setting.
VARLINGAM_FIT_LAGS = TRUE_LAGS

# CoCaLa (Weichwald et al., 2020, PMLR 123:27-36): the methods of the Copenhagen Causality
# Lab team that won the NeurIPS 2019 Causality 4 Climate competition
# (reference code: github.com/sweichwald/tidybench).
# SLARAC (Alg. 1 of the paper) with the paper's defaults: 200 bootstrap VAR fits plus one fit on
# the full data, bootstrap sizes T * {0.62, 0.79, 0.85, 0.92}, a random lag order 1..p per fit,
# score = mean |OLS coefficient|. The paper only ranks the links (by ROC-AUC), aggregated over
# the lags. For lag-resolved graphs, cocala.py also returns
#   (a) lag-resolved scores (mean |coefficient| per lag), used for the ROC-AUC, and
#   (b) a sign-stability selection (bootstrap test at the 5% level); links that fail it are 0,
# after which the common threshold rule (thr_min, thr_rel) is applied as for the other methods.
# Like VAR-Lasso, it estimates the reduced form and is scored on Lag-1 and Lag-2 only.
COCALA_METHOD = "slarac"        # "slarac" (Alg. 1) | "qrbs" (Alg. 2) | "lasar" | "selvar"
COCALA_STABILITY = 0.975        # required bootstrap sign stability (two-sided 5% level)
COCALA_NAME = "CoCaLa (SLARAC)" if COCALA_METHOD == "slarac" else f"CoCaLa ({COCALA_METHOD.upper()})"

# Fixed settings of each method, including its edge threshold (thr_min = absolute minimum
# |coefficient|, thr_rel = fraction of the largest |coefficient|; see adaptive_threshold_graph).
# They are the same in every (T, L) cell.
ALGO_PARAMS = {
    "Latent VAR-LiNGAM": {"l1_B": LATENT_L1_LAMBDA, "l1_Lam": LATENT_LAMBDA_L1, "thr_min": 0.10, "thr_rel": 0.15},
    "VAR-LiNGAM":        {"prune": False, "thr_min": 0.10, "thr_rel": 0.15},
    "VAR-Lasso":         {"alpha": LASSO_ALPHA, "thr_min": 0.10, "thr_rel": 0.15},
    COCALA_NAME:         {"method": COCALA_METHOD, "stability": COCALA_STABILITY,
                          "thr_min": 0.10, "thr_rel": 0.15},
}


def get_params(algo_name, T=None):
    """Settings of one algorithm (a copy, so they cannot be changed by accident)."""
    return dict(ALGO_PARAMS[algo_name])


# Numerical tolerance for deciding whether a true coefficient is an edge.
TRUE_EDGE_TOL = 1e-8

# Graphs that are evaluated, in reporting order, and the output key each one maps to.
GRAPH_ORDER = ["Lag-1", "Lag-2", "Instantaneous"]
OUTPUT_KEY = {"Lag-1": "lag1", "Lag-2": "lag2", "Instantaneous": "inst"}
GRAPH_TAG = {"Lag-1": "lag1", "Lag-2": "lag2", "Instantaneous": "inst"}

RESULTS_DIR = "causal_benchmark_results_var2_0.25_40"   # output folder of this configuration
PLOTS_DIR = os.path.join(RESULTS_DIR, "plots")
DETAILS_FILE = os.path.join(RESULTS_DIR, "results_causal_benchmark_results_var2_0.25_40.csv")
SUMMARY_FILE = os.path.join(RESULTS_DIR, "summary_causal_benchmark_results_var2_0.25_40.csv")

HIST_DIR = os.path.join(PLOTS_DIR, "histograms")  # data sanity-check histograms

os.makedirs(PLOTS_DIR, exist_ok=True)

try:
    from synthetic_data import SyntheticVARGenerator
except ImportError as exc:
    raise ImportError("Could not import SyntheticVARGenerator. Ensure it is in the same directory.") from exc

# ============================================================
# UTILITIES & ADAPTIVE THRESHOLDING
# ============================================================
def set_seed(seed):
    """Seeds NumPy and PyTorch."""
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_torch_device():
    """NVIDIA GPU (CUDA) if PyTorch finds one, otherwise the CPU. Apple-silicon GPUs (MPS)
    are not used. Setting CUDA_VISIBLE_DEVICES="" forces a CPU run."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_lagged_design(X, p):
    """
    Builds the VAR regression design for lag order p.

    Returns
    -------
    X_t   : (T - p, N)       current values x_t (targets)
    Z     : (T - p, N * p)   stacked history [x_{t-1}, x_{t-2}, ..., x_{t-p}]
                             Columns k*N .. (k+1)*N - 1 belong to lag k+1.
    """
    T = X.shape[0]
    X_t = X[p:]
    Z = np.hstack([X[p - k: T - k] for k in range(1, p + 1)])
    return X_t, Z


def lag_block(coef, k, n):
    """Columns of lag (k+1) in a stacked (N, N*p) coefficient matrix; zeros if that lag is not fitted."""
    coef = np.asarray(coef, dtype=float)
    if coef.shape[1] < (k + 1) * n:
        return np.zeros((coef.shape[0], n))
    return np.array(coef[:, k * n:(k + 1) * n], dtype=float, copy=True)


def adaptive_threshold_graph(matrix, min_threshold=0.10, relative_ratio=0.15):
    """
    Converts an estimated coefficient matrix into a binary graph.

    Continuous optimisation (Adam, FastICA) gives small non-zero values rather than
    exact zeros, so the same rule is applied to every method (for VAR-Lasso it can
    also remove small coefficients that the penalty kept):
      1. an absolute minimum (min_threshold) removes numerical noise, and
      2. a relative minimum (relative_ratio times the largest |coefficient|) adapts
         the cut-off to the scale of the matrix.
    An edge is kept if |A[i, j]| >= max(min_threshold, relative_ratio * max|A|),
    separately for every graph. The absolute precision and recall depend on the
    two constants.

    Only used for estimated graphs; the true graphs are exact supports (true_lag_graph).
    """
    mat = np.abs(np.asarray(matrix, dtype=float))
    np.fill_diagonal(mat, 0.0)  # Self-loops (autoregressive terms) are excluded from evaluation

    max_edge = np.max(mat) if mat.size > 0 else 0.0
    dynamic_thresh = max(min_threshold, max_edge * relative_ratio)
    return (mat >= dynamic_thresh).astype(int)


def true_lag_graph(A_true, n_observed):
    """
    True binary graph: the exact support (non-zero pattern) of the true lag-tau matrix,
    restricted to the N observed variables. No relative threshold is used here, so weak
    true edges stay in the ground truth.
    """
    A = np.asarray(A_true, dtype=float)[:n_observed, :n_observed]
    G = (np.abs(A) > TRUE_EDGE_TOL).astype(int)
    np.fill_diagonal(G, 0)
    return G


def true_instantaneous_graph(B0):
    """Exact support of the true instantaneous DAG B_0 (diagonal is always 0)."""
    G = (np.abs(np.asarray(B0, dtype=float)) > TRUE_EDGE_TOL).astype(int)
    np.fill_diagonal(G, 0)
    return G


# ============================================================
# DATA SANITY-CHECK HISTOGRAMS
# ============================================================
def _excess_kurtosis_and_skew(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size < 4 or x.std() < 1e-12:
        return np.nan, np.nan
    z = (x - x.mean()) / x.std()
    return float(np.mean(z ** 4) - 3.0), float(np.mean(z ** 3))


def var_residuals(X, p):
    """OLS residuals of a VAR(p) on X (used only for the histograms)."""
    X_t, Z = build_lagged_design(np.asarray(X, dtype=float), p)
    Z = np.hstack([Z, np.ones((Z.shape[0], 1))])  # intercept
    coef = np.linalg.lstsq(Z, X_t, rcond=None)[0]
    return X_t - Z @ coef


def plot_data_histograms(data, title, path, names=None, max_vars=20, n_cols=5):
    """
    One histogram per series (first `max_vars` series), each with a Gaussian density of
    the same mean and standard deviation (dashed) and the excess kurtosis k and skewness s
    in the title. Reference values of k: Gaussian 0, Laplace +3, uniform -1.2.
    The VAR residual histograms are the most informative ones, because they are the input
    of ICA: residuals with k close to 0 make the instantaneous directions hard to identify.
    Raw series are usually closer to Gaussian than their shocks, as they sum many past shocks.
    """
    data = np.asarray(data, dtype=float)
    if data.ndim != 2 or data.shape[1] == 0:
        return
    k_total = data.shape[1]
    k = min(k_total, max_vars)
    names = list(names) if names is not None else [f"X{i}" for i in range(k_total)]
    n_cols = min(n_cols, k)
    n_rows = int(np.ceil(k / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.0 * n_cols, 2.4 * n_rows), squeeze=False)
    for idx in range(n_rows * n_cols):
        ax = axes[idx // n_cols][idx % n_cols]
        if idx >= k:
            ax.axis("off")
            continue
        x = data[:, idx]
        x = x[np.isfinite(x)]
        kurt, skew = _excess_kurtosis_and_skew(x)
        ax.hist(x, bins=40, density=True, color="steelblue", alpha=0.75, edgecolor="white", linewidth=0.3)
        if x.size > 1 and x.std() > 1e-12:
            grid = np.linspace(x.min(), x.max(), 200)
            mu, sd = x.mean(), x.std()
            ax.plot(grid, np.exp(-0.5 * ((grid - mu) / sd) ** 2) / (sd * np.sqrt(2 * np.pi)),
                    "k--", linewidth=1.0)
        ax.set_title(f"{names[idx]}  k={kurt:+.2f}  s={skew:+.2f}", fontsize=8)
        ax.tick_params(labelsize=7)

    note = f" (first {k} of {k_total} series)" if k < k_total else ""
    fig.suptitle(f"{title}{note}\nk = excess kurtosis (Gaussian 0, Laplace +3, uniform -1.2); "
                 f"dashed = Gaussian with same mean/sd", fontsize=10)
    plt.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    plt.savefig(path, dpi=150)
    plt.close(fig)


def save_dataset_histograms(X_raw, X_std, df_full, p, T, n_latent):
    """Raw observed series, VAR(p) residuals and (if any) the hidden latent series."""
    tag = f"T{T}_L{n_latent}"
    obs_names = [f"X{i}" for i in range(X_raw.shape[1])]
    plot_data_histograms(X_raw, f"Observed series (raw scale) | T={T} | L={n_latent}",
                         os.path.join(HIST_DIR, f"hist_observed_{tag}.png"), names=obs_names)
    plot_data_histograms(var_residuals(X_std, p), f"VAR({p}) residuals (what ICA sees) | T={T} | L={n_latent}",
                         os.path.join(HIST_DIR, f"hist_residuals_{tag}.png"), names=[f"e{i}" for i in range(X_raw.shape[1])])
    latent_cols = [c for c in df_full.columns if c.startswith("LATENT_")]
    if latent_cols:
        plot_data_histograms(df_full[latent_cols].to_numpy(dtype=float),
                             f"Hidden latent confounders (never shown to the algorithms) | T={T} | L={n_latent}",
                             os.path.join(HIST_DIR, f"hist_latent_{tag}.png"),
                             names=[c.replace("LATENT_", "f") for c in latent_cols])


# ============================================================
# EVALUATION METRICS
# ============================================================
def link_auc(true_graph, scores):
    """
    ROC-AUC of one dataset, computed from the continuous link scores (|estimated
    coefficient|) before any threshold is applied, as on CauseMe (Runge et al., 2019):
    every candidate link i <- j is a sample, labelled edge / no edge by the true graph.

    Equivalently, AUC = P(score of a random true edge > score of a random non-edge),
    with ties counted as 1/2, so exact zeros (e.g. coefficients removed by the Lasso)
    are handled correctly. 0.5 is chance level.

    The diagonal is excluded. Returns NaN if the true graph has no edges or no
    non-edges; such runs are skipped when averaging.
    """
    truth = np.asarray(true_graph, dtype=int)
    s = np.nan_to_num(np.abs(np.asarray(scores, dtype=float)), nan=0.0, posinf=1e12)
    off = ~np.eye(truth.shape[0], dtype=bool)
    y, s = truth[off], s[off]
    if y.min() == y.max():
        return np.nan
    return float(roc_auc_score(y, s))


def calculate_metrics(true_graph, predicted_graph, scores=None):
    """
    'true_graph' is the N x N graph (lag-1, lag-2 or instantaneous) of the observed
    variables. Any estimated edge x_j(t-tau) -> x_i(t) that does not exist between the
    observed variables is a false positive, even if a hidden variable explains it.

    How confounding enters:
    - A latent confounder f that affects x_i and x_j at the same time t only makes
      the VAR residuals e_i(t), e_j(t) correlated. This does not create lagged edges
      by itself, but it affects the instantaneous (ICA) step of the LiNGAM methods.
    - If the latent confounder is autocorrelated (f_t depends on f_{t-1}),
      then x_j(t-1), x_j(t-2) carry information about f_{t-1} and hence about x_i(t).
      Predictive models (VAR-Lasso, and the VAR stage of both LiNGAM variants)
      then pick up spurious lagged edges: omitted-variable bias in the
      lag matrices. In SyntheticVARGenerator this is controlled by
      LATENT_PERSISTENCE (rho) and LATENT_LAGGED_EFFECTS.

    The same function scores the instantaneous graph B_0. For B_0, a reversed edge
    (j -> i predicted, i -> j true) counts as 1 FP + 1 FN, i.e. 2 in this SHD.

    SHD here is the Hamming distance between the two adjacency matrices.
    For lagged graphs this is the correct definition: x_j(t-tau) -> x_i(t) and
    x_i(t-tau) -> x_j(t) are two distinct edges, so there is no notion of a
    "reversed" edge counted once (unlike SHD for contemporaneous DAGs).

    Edge cases: if an algorithm predicts no edges, Precision = 0 (conservative);
    if a graph has no true edges, Recall = 0.

    True positive rate TPR = TP / (TP + FN) (identical to Recall) and false positive rate
    FPR = FP / (FP + TN), where TN counts the true non-edges that are correctly absent.
    Both are computed over the N(N-1) off-diagonal candidate links (self-loops excluded),
    the convention of the time-series causal-discovery literature (e.g. Runge et al., 2019).
    TPR and FPR are the coordinates of the method's operating point on the ROC curve whose
    area is the AUC. FPR is NaN if the true graph has no non-edges.

    If the continuous `scores` are given, the threshold-free ROC-AUC is added (link_auc).
    """
    true_g, pred_g = np.asarray(true_graph, dtype=int), np.asarray(predicted_graph, dtype=int)
    off = ~np.eye(true_g.shape[0], dtype=bool)        # candidate links: all pairs except self-loops

    tp = int(np.sum((true_g == 1) & (pred_g == 1) & off))  # true edge found
    fp = int(np.sum((true_g == 0) & (pred_g == 1) & off))  # spurious edge
    fn = int(np.sum((true_g == 1) & (pred_g == 0) & off))  # true edge missed
    tn = int(np.sum((true_g == 0) & (pred_g == 0) & off))  # absent edge correctly absent

    # SHD: number of edge additions and deletions needed
    shd = int(np.sum(true_g != pred_g))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    tpr = recall                                                  # true positive rate (= recall)
    fpr = fp / (fp + tn) if (fp + tn) > 0 else np.nan             # false positive rate

    auc = link_auc(true_g, scores) if scores is not None else np.nan
    return {"SHD": shd, "Precision": float(precision), "Recall": float(recall), "F1": float(f1),
            "TPR": float(tpr), "FPR": float(fpr), "AUC": auc, "TP": tp, "FP": fp, "FN": fn, "TN": tn}


# ============================================================
# CAUSAL DISCOVERY ALGORITHMS
# ============================================================

class LatentLiNGAMModel(nn.Module):
    """
    Overcomplete ICA model of the VAR residuals with L_h hidden sources f_t:

        e_t = B_0 e_t + Lambda f_t + eps_t
        <=>  e_t = (I - B_0)^{-1} [ I | Lambda ] (eps_t, f_t)

    The mixing matrix (I - B_0)^{-1} [I | Lambda] is N x (N + L_h): there are more
    independent sources (N noise terms + L_h hidden sources) than observed series,
    i.e. an overcomplete ICA model (lvLiNGAM, Hoyer et al., 2008; for VAR processes
    with hidden components, Geiger et al., 2015). With L_h = 0 it reduces to the
    square LiNGAM model W e_t = eps_t.

    Parameters:
      W = I - B_0   (N x N, unit diagonal)
      Lambda        (N x L_h) loadings of the hidden sources
      log_b         (N)       log scales of the Laplace noise terms eps_t
    The hidden sources are standardised Laplace variables (unit variance); their scale
    is absorbed by Lambda.
    """
    def __init__(self, n_features, n_hidden):
        super().__init__()
        # Small random initialisation of the off-diagonal entries (= -B_0)
        self.W_off = nn.Parameter(0.01 * torch.randn(n_features, n_features))
        self.Lam = nn.Parameter(0.1 * torch.randn(n_features, n_hidden))
        self.log_b = nn.Parameter(torch.full((n_features,), float(np.log(0.7))))
        self.register_buffer('eye', torch.eye(n_features))
        self.register_buffer('off_mask', 1.0 - torch.eye(n_features))

    @property
    def W(self):
        # ICA identifies the noise sources only up to scaling and permutation. The unit
        # diagonal of W (W = I - B_0) fixes the scale, and starting near the identity selects
        # the permutation in which each noise term belongs to its own observed variable
        # (the LiNGAM normalisation). The sign and order of the hidden sources do not matter for B_0.
        return self.W_off * self.off_mask + self.eye

    def neg_log_likelihood(self, E, F):
        """
        Monte Carlo estimate of the exact negative log-likelihood per sample.
        Given f_t, the noise is eps_t = W e_t - Lambda f_t, so
            p(e_t) = |det W| * E_f [ prod_i Laplace(eps_ti ; b_i) ].
        The expectation over the hidden sources is approximated with K fixed samples
        F (K x L_h) drawn from their Laplace prior:
            log p(e_t) ≈ logsumexp_k sum_i log Laplace((W e_t - Lambda f_k)_i ; b_i) - log K + log|det W|.
        Integrating the hidden sources out, instead of estimating a value of f_t for every
        time step, avoids the collapse of joint MAP estimates, which shrink sparse hidden
        sources to zero.
        """
        W = self.W
        b = torch.exp(self.log_b)
        H = E @ W.T                                         # (T, N)
        eps = H.unsqueeze(1) - (F @ self.Lam.T).unsqueeze(0)  # (T, K, N)
        log_p = (-torch.log(2.0 * b) - torch.abs(eps) / b).sum(dim=-1)  # (T, K)
        log_lik = torch.logsumexp(log_p, dim=1) - np.log(F.shape[0])
        return -log_lik.mean() - torch.linalg.slogdet(W)[1]


class LatentVARLiNGAMWrapper:
    """
    1. Latent VAR-LiNGAM (overcomplete ICA by maximum likelihood on the VAR residuals)

    Replaces the square FastICA step of VAR-LiNGAM by an overcomplete ICA model of the
    residuals, e_t = B_0 e_t + Lambda f_t + eps_t (lvLiNGAM, Hoyer et al., 2008; VAR with
    hidden components, Geiger et al., 2015), estimated by penalised maximum likelihood
    with gradient descent, and then applies the VAR-LiNGAM relation
    B_tau = (I - B_0) Phi_tau (Hyvärinen et al., 2010) for every lag tau = 1..k.

    Steps:
    1. Mean-centre the data: targets x_t and predictors x_{t-1}, ..., x_{t-k}.
    2. Reduced-form VAR x_t = sum_tau Phi_tau x_{t-tau} + e_t, with a small ridge penalty
       for numerical stability.
    3. Residuals e_t, standardised (undone in step 7).
    4. Parameterise W = I - B_0 (unit diagonal), Lambda (N x L_h) and the noise scales (PyTorch).
    5. Marginal likelihood with Laplace noise and Laplace hidden sources; the hidden
       sources are integrated out by Monte Carlo (LatentLiNGAMModel.neg_log_likelihood).
       The -log|det W| term is needed for a valid likelihood; without it the loss cannot
       identify the causal direction.
    6. L1 penalties: lambda_B * ||W ⊙ (1 - I)||_1 prunes weak instantaneous edges and
       lambda_L * ||Lambda||_1 switches off hidden sources that are not needed (so L_h is
       only an upper bound). No acyclicity constraint is imposed.
    7. Undo the residual standardisation and recover the structural lag matrices
       B_tau = W Phi_tau. W was estimated on standardised residuals D^{-1} e_t, so in the
       original residual scale W_orig = D W_std D^{-1}.

    The hidden sources are modelled at time t only. If a confounder is autocorrelated,
    its predictable part still biases the VAR stage (lagged omitted-variable bias), and
    this model does not remove that bias.
    """
    graphs = ("Lag-1", "Lag-2", "Instantaneous")

    def __init__(self, n_latent_true=None, seed=0, params=None):
        self.n_latent_true = n_latent_true
        self.seed = seed
        self.params = params or get_params("Latent VAR-LiNGAM")

    def n_hidden(self):
        if LATENT_N_HIDDEN == "oracle":
            return int(self.n_latent_true or 0)
        return int(LATENT_N_HIDDEN)

    def fit_predict(self, X):
        device = get_torch_device()
        n_features = X.shape[1]
        n_hidden = self.n_hidden()

        # Step 1: mean-centred targets x_t and predictors [x_{t-1}, x_{t-2}]
        X_t, X_past = build_lagged_design(X, TRUE_LAGS)
        X_t = X_t - X_t.mean(axis=0)
        X_past = X_past - X_past.mean(axis=0)

        # Step 2: reduced-form ridge VAR, M = [Phi_1, Phi_2]:  X_t ≈ X_past @ M^T  =>  M = [(Z'Z + rI)^{-1} Z'X_t]^T
        # M[i, j] = effect of x_j(t-tau) on x_i(t)  (row = effect, column = cause)
        ridge = RIDGE_PENALTY * np.eye(X_past.shape[1])
        M_full = np.linalg.solve(X_past.T @ X_past + ridge, X_past.T @ X_t).T

        # Step 3: residuals e_t and their standardisation (D = diag(res_std))
        residuals = X_t - X_past @ M_full.T
        res_std = residuals.std(axis=0)
        res_std[res_std < 1e-8] = 1.0
        residuals_std = residuals / res_std

        # Step 4: model and the fixed Monte Carlo samples of the hidden sources
        # (Laplace with unit variance, seeded)
        res_tensor = torch.tensor(residuals_std, dtype=torch.float32, device=device)
        model = LatentLiNGAMModel(n_features, n_hidden).to(device)
        mc_rng = np.random.default_rng(self.seed)
        n_mc = LATENT_MC_SAMPLES if n_hidden > 0 else 1   # no hidden sources: nothing to integrate
        F_mc = torch.tensor(mc_rng.laplace(size=(n_mc, n_hidden)) / np.sqrt(2.0),
                            dtype=torch.float32, device=device)
        optimizer = optim.Adam(model.parameters(), lr=LATENT_LR)

        for _ in range(LATENT_N_ITER):
            optimizer.zero_grad()

            # Step 5: Monte Carlo negative log-likelihood (per sample)
            nll = model.neg_log_likelihood(res_tensor, F_mc)

            # Step 6: L1 penalties on the instantaneous edges and the hidden-source loadings
            sparse_loss = torch.sum(torch.abs(model.W_off * model.off_mask))
            latent_loss = torch.sum(torch.abs(model.Lam))

            loss = nll + self.params["l1_B"] * sparse_loss + self.params["l1_Lam"] * latent_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        # Step 7: back to the original residual scale, then B_tau = (I - B_0) Phi_tau = W Phi_tau
        W_std = model.W.detach().cpu().numpy()
        W_orig = W_std * res_std[:, None] / res_std[None, :]   # D W_std D^{-1} (diagonal stays 1)

        # All structural lag matrices B_tau = W Phi_tau with the diagonal kept
        # (for evaluations that also score auto-links, such as CauseMe)
        lags_full = [W_orig @ lag_block(M_full, k, n_features) for k in range(TRUE_LAGS)]

        A1_hat = lags_full[0].copy()
        np.fill_diagonal(A1_hat, 0.0)  # the diagonal is not evaluated
        A2_hat = lags_full[1].copy() if TRUE_LAGS >= 2 else np.zeros((n_features, n_features))
        np.fill_diagonal(A2_hat, 0.0)

        # Instantaneous graph: W = I - B_0  =>  B_0 = I - W (off-diagonal part)
        B0_hat = np.eye(n_features) - W_orig
        np.fill_diagonal(B0_hat, 0.0)

        # Estimated hidden-source loadings in the original residual scale (D Lambda); not evaluated
        Lam_hat = model.Lam.detach().cpu().numpy() * res_std[:, None]

        return {"lag1": A1_hat, "lag2": A2_hat, "inst": B0_hat, "lags_full": lags_full,
                "latent_loadings": Lam_hat}


class VARLiNGAMWrapper:
    """
    2. VAR-LiNGAM (Hyvärinen, Zhang, Shimizu & Hoyer, 2010, JMLR)

    Algorithm:
    1. Estimate the reduced-form VAR x_t = Phi_1 x_{t-1} + Phi_2 x_{t-2} + e_t by ordinary least squares.
    2. Compute the residuals e_t.
    3. Apply ICA-LiNGAM (Shimizu et al., 2006) to e_t: FastICA estimates the unmixing
       matrix, which is permuted (no zeros on the diagonal), row-normalised, and
       permuted into a strictly lower-triangular B_0 (instantaneous DAG).
       FastICA assumes a square mixing matrix, i.e. no hidden common causes.
    4. Structural lag matrices: B_tau = (I - B_0) Phi_tau, tau = 1, 2.

    Three `lingam` defaults differ from the 2010 paper and are set explicitly:
    - lingam_model defaults to DirectLiNGAM (Shimizu et al., 2011); ICALiNGAM is used,
      as in the paper.
    - criterion defaults to 'bic', which selects the lag order up to `lags` and could
      choose p = 1 here; criterion=None fixes p = TRUE_LAGS.
    - prune defaults to True (adaptive-Lasso pruning of B_tau); prune=False keeps
      B_tau = (I - B_0) Phi_tau as in the paper, and sparsity comes from the common
      threshold rule.
    random_state makes the FastICA run reproducible. ICALiNGAM itself still uses the
    adaptive Lasso to estimate the instantaneous coefficients.
    """
    graphs = ("Lag-1", "Lag-2", "Instantaneous")

    def __init__(self, seed, params=None):
        self.seed = seed
        self.params = params or get_params("VAR-LiNGAM")

    def fit_predict(self, X):
        if not LINGAM_AVAILABLE:
            raise ImportError("lingam is not installed")

        # Steps 1-4: OLS VAR(k) with fixed k, ICA-LiNGAM on the residuals, B_tau = (I - B_0) Phi_tau
        model = lingam.VARLiNGAM(
            lags=VARLINGAM_FIT_LAGS,
            criterion=None,
            prune=bool(self.params["prune"]),
            lingam_model=lingam.ICALiNGAM(random_state=self.seed, max_iter=1000),
            random_state=self.seed,
        )
        model.fit(np.asarray(X, dtype=np.float64))

        # adjacency_matrices_ = [B_0, B_1, ..., B_p] with B[i, j]: x_j -> x_i
        mats = model.adjacency_matrices_
        if len(mats) < 2:
            raise RuntimeError("VAR-LiNGAM returned no lag-1 matrix")
        n = mats[0].shape[0]
        A1 = np.array(mats[1], dtype=float, copy=True)
        np.fill_diagonal(A1, 0.0)
        # Lag-2: empty if the VAR is fitted with one lag only (VARLINGAM_FIT_LAGS = 1)
        A2 = np.array(mats[2], dtype=float, copy=True) if len(mats) >= 3 else np.zeros((n, n))
        np.fill_diagonal(A2, 0.0)
        B0 = np.array(mats[0], dtype=float, copy=True)  # instantaneous DAG from ICA-LiNGAM
        np.fill_diagonal(B0, 0.0)
        lags_full = [np.array(m, dtype=float, copy=True) for m in mats[1:]]  # B_1..B_k, diagonal kept
        return {"lag1": A1, "lag2": A2, "inst": B0, "lags_full": lags_full}


class VARLassoWrapper:
    """
    3. VAR-LASSO (Hsu, Hung & Chang, 2008; Lasso of Tibshirani, 1996)

    Estimates the reduced-form lag matrices Phi_1, Phi_2 equation by equation with an L1
    penalty. It has no instantaneous matrix B_0.

    Because the data contain instantaneous effects, the reduced-form lag matrices are
    Phi_tau = (I - B_0)^{-1} B_tau, whose support is generally larger than that of the
    structural B_tau (effects propagate along B_0). Against the structural ground truth,
    these extra predictive edges count as errors. With an autocorrelated latent confounder
    there is also lagged omitted-variable bias (see calculate_metrics).

    Steps:
    1. Predictor matrix Z = [x_{t-1}, x_{t-2}]. The variable's own lags stay in the
       regression (otherwise their effect would be attributed to other variables);
       only their coefficients are excluded from the evaluation.
    2. For every target x_i(t), minimise (1/2n)||x_i - Z w_i||^2 + alpha ||w_i||_1 by
       coordinate descent. With a 2-D target, sklearn's Lasso fits each column
       separately, i.e. the equation-by-equation VAR-Lasso (unlike MultiTaskLasso,
       which would couple the equations).
    3. The L1 penalty sets weak coefficients exactly to zero; the non-zero
       coefficients of the first N columns form the predictive lag-1 skeleton (Phi_1)
       and those of the next N columns the lag-2 skeleton (Phi_2). Both are evaluated.
    VAR-Lasso has no instantaneous model and is not scored on the instantaneous graph.
    """
    graphs = ("Lag-1", "Lag-2")

    def __init__(self, params=None):
        self.params = params or get_params("VAR-Lasso")

    def fit_predict(self, X):
        n_features = X.shape[1]
        alpha = float(self.params["alpha"])   # Lasso penalty (lambda), see LASSO_ALPHA

        # Step 1: predictor matrix Z = [x_{t-1}, x_{t-2}]
        X_t, X_past = build_lagged_design(X, TRUE_LAGS)

        # Step 2: equation-by-equation Lasso (with intercept; the data are already standardised)
        model = Lasso(alpha=alpha, fit_intercept=True, max_iter=10000)
        model.fit(X_past, X_t)

        # Step 3: coef_ has shape (N, N*p); row = target, column = lagged predictor
        coef = np.atleast_2d(model.coef_)
        lags_full = [lag_block(coef, k, n_features) for k in range(TRUE_LAGS)]  # Phi_1..Phi_p, diagonal kept
        A_lag1 = lag_block(coef, 0, n_features)
        np.fill_diagonal(A_lag1, 0.0)
        A_lag2 = lag_block(coef, 1, n_features)
        np.fill_diagonal(A_lag2, 0.0)

        # No instantaneous matrix: VAR-Lasso is scored on Lag-1 and Lag-2 only
        return {"lag1": A_lag1, "lag2": A_lag2, "inst": None, "lags_full": lags_full}


class CoCaLaWrapper:
    """
    4. CoCaLa (Weichwald, Jakobsen, Mogensen, Petersen, Thams & Varando, 2020)

    SLARAC regresses x_t on its past in many bootstrap samples, each time with a random number
    of lags (1..p), and scores the link x_j(t-tau) -> x_i(t) by the mean absolute OLS
    coefficient. Like VAR-Lasso it estimates the reduced-form lag matrices and assumes no
    instantaneous effects and no hidden confounders, so it is scored on Lag-1 and Lag-2 only.

    Outputs
      lag1 / lag2             : stability-selected scores (input of the common thresholding rule)
      lag1_score / lag2_score : continuous lag-resolved scores (input of ROC-AUC)
      summary_score           : the paper's own lag-aggregated N x N score (max over the lags)
    """
    graphs = ("Lag-1", "Lag-2")

    def __init__(self, seed, params=None):
        self.seed = seed
        self.params = params or get_params(COCALA_NAME)

    def fit_predict(self, X):
        if not COCALA_AVAILABLE:
            raise ImportError("cocala.py not found")
        model = CoCaLa(method=self.params["method"], lags=TRUE_LAGS, standardize=False,
                       random_state=self.seed, select="stability",
                       stability=float(self.params["stability"]))
        model.fit(np.asarray(X, dtype=np.float64))

        def nodiag(m):
            m = np.array(m, dtype=float, copy=True)
            np.fill_diagonal(m, 0.0)          # the diagonal is not evaluated
            return m

        graph = [nodiag(m) for m in model.lag_graph_scores_]
        score = [nodiag(m) for m in model.lag_scores_]
        zeros = np.zeros_like(graph[0])
        return {"lag1": graph[0], "lag2": graph[1] if TRUE_LAGS >= 2 else zeros,
                "lag1_score": score[0], "lag2_score": score[1] if TRUE_LAGS >= 2 else zeros,
                "inst": None, "lags_full": [np.array(m, copy=True) for m in model.lag_scores_],
                "summary_score": np.array(model.scores_, copy=True)}


# ============================================================
# FACTORY & EXPERIMENT RUNNER
# ============================================================
def create_algorithms(seed, n_latent=None, T=None):
    # Settings come from ALGO_PARAMS. n_latent (the true number of confounders) is only
    # used if LATENT_N_HIDDEN == "oracle".
    return {
        "Latent VAR-LiNGAM": LatentVARLiNGAMWrapper(n_latent_true=n_latent, seed=seed,
                                                    params=get_params("Latent VAR-LiNGAM", T)),
        "VAR-LiNGAM": VARLiNGAMWrapper(seed, params=get_params("VAR-LiNGAM", T)),
        "VAR-Lasso": VARLassoWrapper(params=get_params("VAR-Lasso", T)),
        COCALA_NAME: CoCaLaWrapper(seed, params=get_params(COCALA_NAME, T)),
    }


def generate_dataset(T, n_latent, seed):
    """
    Generates one synthetic dataset and its true graphs.
    Returns X (standardised observed series), X_raw, df_full and the true graphs.
    """
    set_seed(seed)

    # 1. Data and true matrices (structural VAR with instantaneous effects and
    #    latent confounders, see synthetic_data.py)
    generator = SyntheticVARGenerator(
        n_observed=N_OBSERVED, n_latent=n_latent, lags=TRUE_LAGS, T=T,
        density=DENSITY, inst_density=INST_DENSITY,
        latent_children=LATENT_CHILDREN, latent_persistence=LATENT_PERSISTENCE,
        latent_lagged_effects=LATENT_LAGGED_EFFECTS, noise_type=NOISE_TYPE,
        random_seed=seed)
    df_full, true_A = generator.generate_data()  # true_A = [A_1, A_2] (one matrix per lag)

    if len(true_A) < 2:
        raise RuntimeError(f"Generator returned {len(true_A)} lag matrices; expected {TRUE_LAGS} for the lag-2 DGP.")

    # 2. Keep the observed variables only; the latent ones are hidden from the methods
    X = df_full[[col for col in df_full.columns if col.startswith("OBS_")]].to_numpy(dtype=np.float64)
    X = np.nan_to_num(X, nan=0.0, posinf=1e4, neginf=-1e4)
    X_raw = X.copy()  # kept only for the sanity-check histograms

    # Standardise each series. This changes the scale of the coefficients but not the
    # support of any matrix, and removes "varsortability" (Reisach et al., 2021):
    # otherwise the variances grow along the causal order, which some methods can exploit.
    stds = np.std(X, axis=0)
    stds[stds < 1e-8] = 1.0
    X = (X - np.mean(X, axis=0)) / stds

    # True graphs (row = effect, column = cause), observed variables only
    truths = {
        "Lag-1": true_lag_graph(true_A[0], N_OBSERVED),
        "Lag-2": true_lag_graph(true_A[1], N_OBSERVED),
        "Instantaneous": true_instantaneous_graph(generator.ground_truth["B0"]),
    }
    return X, X_raw, df_full, truths


def _failed_row(name, graph, T, n_latent, mc_run, runtime, status):
    return {"Algorithm": name, "Graph": graph, "T": T, "LatentVariables": n_latent, "MonteCarloRun": mc_run,
            "SHD": np.nan, "Precision": np.nan, "Recall": np.nan, "F1": np.nan,
            "TPR": np.nan, "FPR": np.nan, "AUC": np.nan,
            "TP": np.nan, "FP": np.nan, "FN": np.nan, "TN": np.nan,
            "RuntimeSeconds": runtime, "Status": status}


def graphs_to_score(algo):
    """The graphs the algorithm is scored on, in GRAPH_ORDER order."""
    return [g for g in GRAPH_ORDER if g in set(algo.graphs)]


def run_single_experiment(T, n_latent, mc_run, seed, pbar):
    # 1-2. Data (observed series only, standardised) and the true graphs
    X, X_raw, df_full, truths = generate_dataset(T, n_latent, seed)

    # Sanity-check histograms of the data (first Monte Carlo run of every (T, L) cell)
    if mc_run == 1:
        save_dataset_histograms(X_raw, X, df_full, TRUE_LAGS, T, n_latent)

    algorithms = create_algorithms(seed, n_latent, T)
    experiment_results = []

    for name, algo in algorithms.items():
        pbar.set_postfix_str(f"Running: {name} (T={T}, Lat={n_latent})")
        start_time = time.perf_counter()

        try:
            # 3. One fit returns the lag-1, lag-2 and (if modelled) instantaneous matrices
            outputs = algo.fit_predict(X)
            runtime = time.perf_counter() - start_time

            for graph in graphs_to_score(algo):
                # 4. Threshold to a binary graph and compare with the true graph
                pred_graph = adaptive_threshold_graph(outputs[OUTPUT_KEY[graph]],
                                                      min_threshold=algo.params["thr_min"],
                                                      relative_ratio=algo.params["thr_rel"])
                # ROC-AUC uses separate continuous scores if a method provides them (CoCaLa),
                # otherwise the unthresholded coefficient matrix
                auc_scores = outputs.get(OUTPUT_KEY[graph] + "_score", outputs[OUTPUT_KEY[graph]])
                metrics = calculate_metrics(truths[graph], pred_graph, scores=auc_scores)

                # Network plots for the first Monte Carlo run only
                if mc_run == 1:
                    plot_network_comparison(truths[graph], pred_graph, name, graph, T, n_latent)

                experiment_results.append({
                    "Algorithm": name, "Graph": graph, "T": T, "LatentVariables": n_latent,
                    "MonteCarloRun": mc_run, **metrics, "RuntimeSeconds": runtime, "Status": "SUCCESS"
                })

        except ImportError:
            for graph in graphs_to_score(algo):
                experiment_results.append(_failed_row(name, graph, T, n_latent, mc_run,
                                                      time.perf_counter() - start_time, "Missing Library"))
        except Exception as exc:
            # Print the traceback so that failed runs are noticed
            tqdm.write(f"[ERROR] {name} T={T} L={n_latent} run={mc_run}: {type(exc).__name__}: {exc}")
            tqdm.write(traceback.format_exc())
            for graph in graphs_to_score(algo):
                experiment_results.append(_failed_row(name, graph, T, n_latent, mc_run,
                                                      time.perf_counter() - start_time,
                                                      f"ERROR: {type(exc).__name__}"))

    return experiment_results


def _adjacency_to_digraph(mat):
    """
    Converts an adjacency matrix in the row = effect / column = cause convention into
    a NetworkX DiGraph with arrows cause -> effect (nx.DiGraph(mat) would read
    mat[u, v] as u -> v, i.e. the other way round).
    """
    n = mat.shape[0]
    G = nx.DiGraph()
    G.add_nodes_from(range(n))
    effects, causes = np.nonzero(mat)
    G.add_edges_from(zip(causes.tolist(), effects.tolist()))
    return G


def plot_network_comparison(true_graph, pred_graph, algo_name, graph, T, n_latent):
    """
    Plot of the true and the predicted graph.
    Lag-1 graph: an arrow j -> i means x_j(t-1) -> x_i(t).
    Lag-2 graph: an arrow j -> i means x_j(t-2) -> x_i(t).
    Instantaneous graph: an arrow j -> i means x_j(t) -> x_i(t).
    Predicted graph colours: green = true positive, red = false positive,
    grey dashed = missed true edge (false negative).
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    meaning = {"Lag-1": "x_j(t-1) → x_i(t)", "Lag-2": "x_j(t-2) → x_i(t)"}.get(graph, "x_j(t) → x_i(t)")
    fig.suptitle(f"{algo_name} | {graph} | T={T} | Latent={n_latent}  (edge j→i: {meaning})", fontsize=13)

    G_true = _adjacency_to_digraph(true_graph)
    G_pred = _adjacency_to_digraph(pred_graph)
    pos = nx.circular_layout(G_true)
    labels = {k: f"X{k}" for k in G_true.nodes()}
    arc = "arc3,rad=0.12"  # curved edges, so that j->i and i->j are both visible

    for ax, G, title in [(axes[0], G_true, "True Graph"), (axes[1], G_pred, "Predicted Graph")]:
        ax.set_title(title)
        ax.axis("off")
        nx.draw_networkx_nodes(G, pos, ax=ax, node_color='lightblue', node_size=500)
        nx.draw_networkx_labels(G, pos, labels=labels, ax=ax, font_size=10, font_weight="bold")

        if title == "True Graph":
            nx.draw_networkx_edges(G, pos, ax=ax, edge_color='black', arrowsize=15,
                                   connectionstyle=arc)
        else:
            edges = list(G.edges())
            colors = ['green' if G_true.has_edge(u, v) else 'red' for u, v in edges]
            nx.draw_networkx_edges(G, pos, edgelist=edges, ax=ax, edge_color=colors, arrowsize=15,
                                   connectionstyle=arc)
            missing = [(u, v) for u, v in G_true.edges() if not G.has_edge(u, v)]
            nx.draw_networkx_edges(G, pos, edgelist=missing, ax=ax, edge_color='gray', style='dashed',
                                   alpha=0.5, arrowsize=12, connectionstyle=arc)

    plt.tight_layout()
    safe_name = algo_name.replace(" ", "_").replace("-", "").replace("(", "").replace(")", "")
    plt.savefig(os.path.join(PLOTS_DIR, f"network_{safe_name}_{GRAPH_TAG[graph]}_T{T}_L{n_latent}.png"), dpi=300)
    plt.close()


# ------------------------------------------------------------
# Figure style (shared by all summary plots)
# ------------------------------------------------------------
# One colour, marker and line style per method, so the figures also work in grey scale.
ALGO_ORDER = ["Latent VAR-LiNGAM", "VAR-LiNGAM", "VAR-Lasso", COCALA_NAME]
ALGO_STYLE = {
    "Latent VAR-LiNGAM": dict(color="#0072B2", marker="o", linestyle="-"),    # dark blue
    "VAR-LiNGAM":        dict(color="#009E73", marker="s", linestyle="--"),   # green
    "VAR-Lasso":         dict(color="#E6AB02", marker="^", linestyle="-."),   # yellow (dark enough for white paper)
    COCALA_NAME:         dict(color="#CC79A7", marker="D", linestyle=":"),    # purple
}

THESIS_RC = {
    "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
    "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8,
    "axes.grid": True, "grid.alpha": 0.3, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "savefig.dpi": 300, "figure.dpi": 100, "pdf.fonttype": 42,
}


def _mean_ci(values):
    """Mean and half-width of the 95% t-confidence interval over Monte Carlo runs."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return np.nan, np.nan
    if v.size < 2:
        return float(v.mean()), 0.0
    from scipy import stats
    half = stats.t.ppf(0.975, v.size - 1) * v.std(ddof=1) / np.sqrt(v.size)
    return float(v.mean()), float(half)


def _aggregate(df, value, x):
    rows = []
    for (algo, T, xv), d in df.groupby(["Algorithm", "T", x]):
        m, h = _mean_ci(d[value])
        rows.append({"Algorithm": algo, "T": T, "x": xv, "mean": m, "ci": h, "n": int(d[value].notna().sum())})
    return pd.DataFrame(rows)


def _shared_limits(agg, bounded=False, log=False):
    """One y-range for all panels of a figure, fitted tightly to the data (incl. CIs)."""
    lo = (agg["mean"] - agg["ci"]).min()
    hi = (agg["mean"] + agg["ci"]).max()
    if log:
        lo = max(lo, agg["mean"][agg["mean"] > 0].min() / 3 if (agg["mean"] > 0).any() else 1e-4)
        return lo / 1.5, hi * 1.5
    pad = 0.08 * (hi - lo) if hi > lo else 0.05
    lo, hi = lo - pad, hi + pad
    if bounded:
        lo, hi = max(0.0, lo), min(1.0, hi)
        if hi - lo < 0.15:  # avoid exaggerating tiny differences
            mid = (hi + lo) / 2
            lo, hi = max(0.0, mid - 0.075), min(1.0, mid + 0.075)
    else:
        lo = max(0.0, lo)
    return lo, hi


def _finish_figure(fig, handles, labels, title, footnote, path_base):
    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.985)
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False,
               bbox_to_anchor=(0.5, 0.925), handlelength=2.6, columnspacing=2.0)
    if footnote:
        fig.text(0.995, 0.005, footnote, ha="right", va="bottom", fontsize=8, color="0.35")
    fig.savefig(path_base + ".png", bbox_inches="tight")
    plt.close(fig)


def _panels_by_T(agg, ylabel, title, path_base, xlabel, xticks, labels_map=None,
                 bounded=False, log=False, footnote=None, ref_line=None, ref_label=None):
    """One panel per sample size T, side by side, all algorithms per panel."""
    T_list = sorted(agg["T"].unique())
    present = [a for a in ALGO_ORDER if a in set(agg["Algorithm"])]
    labels_map = labels_map or {}
    fig, axes = plt.subplots(1, len(T_list), figsize=(3.5 * len(T_list) + 0.6, 3.6),
                             sharey=True, squeeze=False)
    axes = axes[0]
    for ax, T in zip(axes, T_list):
        for a in present:
            d = agg[(agg["Algorithm"] == a) & (agg["T"] == T)].sort_values("x")
            if d.empty:
                continue
            # mean as line with markers, 95% CI as shaded band
            ax.fill_between(d["x"], d["mean"] - d["ci"], d["mean"] + d["ci"],
                            color=ALGO_STYLE[a]["color"], alpha=0.15, linewidth=0)
            ax.plot(d["x"], d["mean"], linewidth=2.0, markersize=5.5, markeredgecolor="white",
                    markeredgewidth=0.6, **ALGO_STYLE[a])
        ax.set_title(f"T = {T:,}", fontweight="bold")
        ax.set_xticks(xticks)
        ax.set_xlim(min(xticks) - 0.4, max(xticks) + 0.4)
        ax.set_xlabel(xlabel)
        ax.tick_params(labelleft=True)  # y-axis labels on every panel
        ax.grid(axis="x", visible=False)
        if log:
            ax.set_yscale("log")
        if ref_line is not None:  # e.g. AUC = 0.5 (chance level)
            ax.axhline(ref_line, color="0.45", linestyle=(0, (4, 3)), linewidth=1.0, zorder=1)
    axes[0].set_ylabel(ylabel)
    lo, hi = _shared_limits(agg, bounded=bounded, log=log)
    if ref_line is not None:
        lo = min(lo, ref_line - 0.03)
        axes[-1].annotate(ref_label or "", xy=(1.0, ref_line), xycoords=("axes fraction", "data"),
                          xytext=(-3, 3), textcoords="offset points", ha="right", va="bottom",
                          fontsize=8, color="0.4")
    axes[0].set_ylim(lo, hi)
    handles = [plt.Line2D([0], [0], linewidth=1.8, markersize=6, markeredgecolor="white", **ALGO_STYLE[a])
               for a in present]
    fig.tight_layout(rect=(0, 0.03, 1, 0.86))
    _finish_figure(fig, handles, [labels_map.get(a, a) for a in present], title, footnote, path_base)


def generate_thesis_plots(df):
    """
    Thesis figures (PNG at 300 dpi), saved in PLOTS_DIR:
      thesis_plot_<metric>_<lag1|lag2|inst> : F1, precision, recall, FPR, SHD and ROC-AUC vs L,
                                              one panel per T, all algorithms per panel
      thesis_runtime_vs_latent              : runtime per fit vs L, one panel per T (log scale)
      thesis_runtime_vs_T                   : runtime per fit vs sample size T (log-log)
    Lines are means over the Monte Carlo runs, shaded bands are 95% t-confidence intervals.
    All panels of a figure share one y-range (fitted to the data) so they can be compared.
    """
    print("\nGenerating thesis figures...")
    df_plot = df[df["Status"] == "SUCCESS"].copy()
    df_plot["Algorithm"] = df_plot["Algorithm"].astype(str)
    if df_plot.empty:
        print("No successful runs to plot.")
        return
    L_ticks = sorted(df_plot["LatentVariables"].unique())
    n_runs = int(df_plot.groupby(["Algorithm", "Graph", "T", "LatentVariables"]).size().max())
    foot = f"Lines: mean over {n_runs} Monte Carlo runs; shaded: 95% CI"

    metric_labels = {"F1": "F1 score", "Precision": "Precision", "Recall": "Recall (TPR)",
                     "FPR": "FPR (lower is better)", "SHD": "SHD (lower is better)", "AUC": "ROC-AUC"}
    metric_titles = {"F1": "F1 Score", "Precision": "Precision",
                     "Recall": "Recall / True Positive Rate (TPR)", "FPR": "False Positive Rate (FPR)",
                     "SHD": "Structural Hamming Distance (SHD)", "AUC": "ROC-AUC"}

    with plt.rc_context(THESIS_RC):
        # ---------------- accuracy metrics ----------------
        for graph in GRAPH_ORDER:
            tag = GRAPH_TAG[graph]
            df_graph = df_plot[df_plot["Graph"] == graph]
            if df_graph.empty:
                continue
            labels_map = None   # legend uses the method names as they are
            # TPR is identical to Recall, so it is shown in the Recall figure (title says so)
            for metric in ["F1", "Precision", "Recall", "FPR", "SHD", "AUC"]:
                if metric not in df_graph or df_graph[metric].notna().sum() == 0:
                    continue
                agg = _aggregate(df_graph, metric, "LatentVariables")
                is_auc = metric == "AUC"
                _panels_by_T(agg, metric_labels[metric],
                             f"{metric_titles[metric]} vs. Latent Confounders (L): {graph} Graph",
                             os.path.join(PLOTS_DIR, f"thesis_plot_{metric}_{tag}"),
                             xlabel="Latent confounders (L)", xticks=L_ticks, labels_map=labels_map,
                             bounded=metric != "SHD",
                             footnote=foot + ("; AUC from unthresholded |coefficients|" if is_auc else ""),
                             ref_line=0.5 if is_auc else None, ref_label="chance" if is_auc else None)

        # ---------------- runtime ----------------
        # One fit gives all graphs, so the runtime is taken from the rows of one graph only.
        df_rt = df_plot[df_plot["Graph"] == GRAPH_ORDER[0]]
        if not df_rt.empty:
            try:
                device = str(get_torch_device())
            except Exception:
                device = "cpu"
            import platform
            hw = f"Latent VAR-LiNGAM on PyTorch device '{device}' | {platform.system()} {platform.machine()}"
            rt_foot = f"{foot}. {hw}. Log scale."

            agg = _aggregate(df_rt, "RuntimeSeconds", "LatentVariables")
            _panels_by_T(agg, "Runtime per fit (s)", "Runtime per Fit vs. Latent Confounders (L)",
                         os.path.join(PLOTS_DIR, "thesis_runtime_vs_latent"),
                         xlabel="Latent confounders (L)", xticks=L_ticks, log=True, footnote=rt_foot)

            # Runtime vs T (averaged over L)
            agg_T = _aggregate(df_rt.assign(_all=0), "RuntimeSeconds", "T")
            fig, ax = plt.subplots(figsize=(6.2, 4.2))
            present = [a for a in ALGO_ORDER if a in set(agg_T["Algorithm"])]
            for a in present:
                d = agg_T[agg_T["Algorithm"] == a].sort_values("x")
                ax.fill_between(d["x"], (d["mean"] - d["ci"]).clip(lower=1e-6), d["mean"] + d["ci"],
                                color=ALGO_STYLE[a]["color"], alpha=0.15, linewidth=0)
                ax.plot(d["x"], d["mean"], linewidth=2.0, markersize=6, markeredgecolor="white",
                        markeredgewidth=0.6, **ALGO_STYLE[a])
            ax.set_xscale("log")
            ax.set_yscale("log")
            T_list = sorted(df_rt["T"].unique())
            ax.set_xticks(T_list)
            ax.set_xticklabels([f"{t:,}" for t in T_list])
            ax.minorticks_off()
            ax.set_xlabel("Sample size T")
            ax.set_ylabel("Runtime per fit (s)")
            ax.set_ylim(*_shared_limits(agg_T, log=True))
            handles = [plt.Line2D([0], [0], linewidth=1.8, markersize=6, markeredgecolor="white",
                                  **ALGO_STYLE[a]) for a in present]
            fig.tight_layout(rect=(0, 0.04, 1, 0.84))
            _finish_figure(fig, handles, present, "Runtime per Fit vs. Sample Size (T)",
                           f"Lines: mean over all L and runs; shaded: 95% CI. {hw}.",
                           os.path.join(PLOTS_DIR, "thesis_runtime_vs_T"))

    print(f"Figures saved to: {os.path.abspath(PLOTS_DIR)}")


# ============================================================
# MAIN
# ============================================================
def main():
    print("\n" + "=" * 100)
    print(f"CAUSAL DISCOVERY BENCHMARK: Final Ablation Study ({TRUE_LAGS}-lag DGP)")
    print("=" * 100)
    if not LINGAM_AVAILABLE:
        print("WARNING: `lingam` not installed -> VAR-LiNGAM will be reported as 'Missing Library'.")

    all_results = []
    total_iters = len(T_VALUES) * len(LATENT_VALUES) * MC_RUNS

    with tqdm(total=total_iters, desc="Benchmark Progress") as pbar:
        for T in T_VALUES:
            for n_latent in LATENT_VALUES:
                for mc_run in range(1, MC_RUNS + 1):
                    # Unique, reproducible seed per (T, L, run); no collisions for these grids
                    seed = BASE_SEED + T + (n_latent * 100) + mc_run
                    exp_results = run_single_experiment(T, n_latent, mc_run, seed, pbar)
                    all_results.extend(exp_results)
                    pbar.update(1)

    df_res = pd.DataFrame(all_results)

    # Plots first, while 'Algorithm' is still a plain string column
    generate_thesis_plots(df_res)

    # Fixed order of the methods and graphs in the CSV files and the printed summary
    df_res['Algorithm'] = pd.Categorical(df_res['Algorithm'], categories=ALGO_ORDER, ordered=True)
    df_res['Graph'] = pd.Categorical(df_res['Graph'], categories=GRAPH_ORDER, ordered=True)

    df_res.to_csv(DETAILS_FILE, index=False)

    numeric_cols = ["SHD", "Precision", "Recall", "TPR", "FPR", "F1", "AUC", "RuntimeSeconds"]
    df_res[numeric_cols] = df_res[numeric_cols].apply(pd.to_numeric, errors='coerce')

    # Means ignore failed runs (NaN); N_success is the number of runs behind each mean.
    # observed=True skips combinations that do not occur.
    summary = df_res.groupby(["Algorithm", "Graph", "T", "LatentVariables"], observed=True).agg(
        F1_mean=("F1", "mean"), F1_std=("F1", "std"),
        AUC_mean=("AUC", "mean"), AUC_std=("AUC", "std"),
        Precision_mean=("Precision", "mean"), Recall_mean=("Recall", "mean"),
        TPR_mean=("TPR", "mean"), FPR_mean=("FPR", "mean"),
        SHD_mean=("SHD", "mean"), Runtime_mean=("RuntimeSeconds", "mean"),
        N_success=("F1", "count"),
    ).reset_index().round(4)

    summary.to_csv(SUMMARY_FILE, index=False)

    # Print the whole table
    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', 1000)

    print("\n" + "=" * 100 + "\nFINAL BENCHMARK SUMMARY\n" + "=" * 100)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
