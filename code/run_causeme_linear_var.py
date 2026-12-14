# ============================================================
# run_causeme_linear_var.py
# Runs the three thesis algorithms on Runge's CauseMe VAR experiments (the five linear-VAR
# models by default; also used for nongauss-VAR, nonlinear-VAR and the Test/Final C4C models)
# and writes one CauseMe results file per (algorithm, experiment).
#
# The algorithms are loaded from one of the final *_cocala benchmark scripts (all 20 contain
# identical algorithm code; see BENCH_FILE). Each --data-dirs folder holds the downloaded zips
# of one CauseMe model (linear-VAR, linear-VAR_dense, ...). Every zip whose N and T are in
# --n-values / --t-values is run, including every variant (_agg-2/_agg-3/_agg-5, _one/_two, ...):
#
#   python run_causeme_linear_var.py --skip-existing                    # N = 5, 10, 20, 40, every T and variant
#   python run_causeme_linear_var.py --data-dirs linear-VAR --n-values 5 --max-datasets 20   # quick test
#   python run_causeme_linear_var.py --data-dirs nonlinear-VAR --n-values 3 5 10 20 --t-values 300 600
#
# [THESIS NOTE: WHAT CAUSEME SCORES]
# Each zip (e.g. linear-VAR_N-3_T-150.zip) holds many datasets, one .txt file of shape
# (T, N) each. For every dataset CauseMe expects ONE N x N score matrix:
#
#       val_matrix[i, j] = score of the LAGGED link  x_i(t - tau) --> x_j(t)  (any tau > 0)
#
# i.e. ROW = cause, COLUMN = effect. This is the TRANSPOSE of the convention in
# the benchmark scripts (row = effect, column = cause), so the matrices are transposed
# below. Auto-links (the diagonal, x_i(t-tau) -> x_i(t)) are also scored by CauseMe, so
# the diagonal is KEPT here (unlike in the synthetic benchmark). Instantaneous links are
# not part of the linear-VAR ground truth, so B_0 is not used.
#
# Score (AUC) for VAR-Lasso = max over lags tau of |Phi_tau[effect, cause]|. For the LiNGAM methods
# (B_tau = (I - B_0) Phi_tau) the score is -log10 of the smallest lag p-value (SCORE_MODE): their
# unpenalised coefficients are not comparable across the 200 datasets that CauseMe pools into one
# AUC (on linear-VAR_N-20_T-150 the coefficient score gave AUC < 0.5). No thresholding is applied.
#
# [THESIS NOTE: P-VALUES FROM OLS t-TESTS IN EACH METHOD'S OWN MODEL]
# CauseMe's FPR / TPR / F-measure / TLR threshold the uploaded p-values at 0.05. The thesis'
# adaptive threshold (absolute floor 0.10) is not used for this: it does not adapt to T or to the
# number of lags, and with k = 5 it marks about half of all links as present. Instead:
#   VAR-LiNGAM / Latent VAR-LiNGAM: the instantaneous parents of x_i are taken from the method's
#       own B_0 (thesis threshold rule applied to B_0). x_i(t) is then regressed by OLS on these
#       parents and on all k lags of all series; the lag coefficients of this regression are the
#       structural B_tau, and their t-tests give p(i <- j, tau).
#   VAR-Lasso: post-Lasso OLS, i.e. x_i(t) is regressed by OLS on only the lags the Lasso kept;
#       links the Lasso dropped get p = 1.
# For both: p(j -> i) = min(1, k * min_tau p(j -> i, tau))  (Bonferroni over the k lags, as in
# CauseMe's own example method). The continuous scores (AUC) are unchanged.
# Where the regression has fewer than MIN_RESID_DF residual degrees of freedom the LiNGAM methods
# are not identified (5 lags x N series ~ T); no result file is written for them there.
#
# [THESIS NOTE: GROUND TRUTH IS NOT PUBLIC]
# CauseMe keeps the true graphs secret. The .json.bz2 files written here must be uploaded
# on causeme.uv.es ("My Results"), where every method needs its own registered method
# hash (method_sha). Fill these in METHOD_SHA below or pass --sha "VAR-Lasso=abc123".
# ============================================================

import argparse
import bz2
import json
import os
import re
import time
import zipfile

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

import importlib.util
import sys

# All *_cocala benchmark scripts share the same algorithm code; their file names contain dots,
# so the module is loaded from its path instead of a normal import.
BENCH_FILE = "causal_benchmark_var2_0.10_10_cocala.py"


def load_bench(path):
    spec = importlib.util.spec_from_file_location("thesis_bench", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["thesis_bench"] = module
    spec.loader.exec_module(module)
    return module


bench = load_bench(os.path.join(os.path.dirname(os.path.abspath(__file__)), BENCH_FILE))

# Method hashes from causeme.uv.es (register each method once, then paste its hash here).
METHOD_SHA = {
    "Latent VAR-LiNGAM": "",
    "VAR-LiNGAM": "",
    "VAR-Lasso": "",
}

# Default: the five models of the linear-VAR family (every N in --n-values, every T and variant).
# linear-VAR_multirealizations is listed on CauseMe but has no experiment data, so it is not included.
DEFAULT_DATA_DIRS = ["linear-VAR", "linear-VAR_aggregated", "linear-VAR_dense",
                     "linear-VAR_noisy", "linear-VAR_subsampled"]

# Variant used per model with --one-variant (by default every variant is run):
#   aggregated  agg-3        : middle of 2/3/5. Max delay 5 of the original process shrinks to ~2 after
#                              aggregating by 3, i.e. close to the thesis' VAR(2) setting.
#   dense       two          : the denser of the two density classes (more significant VAR links in a
#                              check on N=10), i.e. the one that actually tests non-sparse graphs.
#   noisy       noise-medium : middle of small/medium/strong.
#   subsampled  subsam-3     : middle of 2/3/5, same level as the aggregation choice.
DEFAULT_VARIANT = {
    "linear-VAR_aggregated": "agg-3",
    "linear-VAR_dense": "two",
    "linear-VAR_noisy": "noise-medium",
    "linear-VAR_subsampled": "subsam-3",
}

# <model>_N-<N>_T-<T>[_<variant>].zip, e.g. linear-VAR_aggregated_N-5_T-300_agg-2.zip
EXPERIMENT_RE = re.compile(r"^(?P<model>.+?)_N-(?P<n>\d+)_T-(?P<t>\d+)(?:_(?P<variant>.+))?$")


def discover_experiments(data_dirs, n_values, t_values, names=None, all_variants=False):
    """(model, experiment, zip_path) for every matching zip, sorted by model, N, T, variant."""
    found = []
    for d in data_dirs:
        if not os.path.isdir(d):
            print(f"[skip] data folder {d} not found (download it from causeme.uv.es/models/)")
            continue
        for f in os.listdir(d):
            if not f.endswith(".zip"):
                continue
            exp = f[:-4]
            m = EXPERIMENT_RE.match(exp)
            if not m:
                continue
            n, t = int(m["n"]), int(m["t"])
            if names is not None:
                if exp not in names:
                    continue
            elif n not in n_values or t not in t_values:
                continue
            elif not all_variants and m["model"] in DEFAULT_VARIANT and m["variant"] != DEFAULT_VARIANT[m["model"]]:
                continue
            found.append((m["model"], n, t, exp, os.path.join(d, f)))
    found.sort()
    return [(model, exp, path) for model, _, _, exp, path in found]

ALGO_SLUG = {"Latent VAR-LiNGAM": "latent_varlingam", "VAR-LiNGAM": "varlingam", "VAR-Lasso": "varlasso"}


def parse_args():
    p = argparse.ArgumentParser(description="Run the thesis algorithms on CauseMe VAR data.")
    p.add_argument("--data-dirs", nargs="+", default=DEFAULT_DATA_DIRS,
                   help="Folders with the downloaded zips, one per CauseMe model.")
    p.add_argument("--n-values", nargs="+", type=int, default=[5, 10, 20, 40], help="Numbers of series N to run.")
    p.add_argument("--t-values", nargs="+", type=int, default=[150, 200, 300], help="Sample sizes T to run (linear-VAR and nongauss-VAR have 150/200/300, the other linear-VAR models 150/300, nonlinear-VAR 300/600).")
    p.add_argument("--out-dir", default="causeme_results",
                   help="Where the .json.bz2 files are written (<out-dir>/<model>/<algorithm>/<experiment>.json.bz2).")
    p.add_argument("--one-variant", action="store_true",
                   help="Run only the variant in DEFAULT_VARIANT per model instead of every variant.")
    p.add_argument("--skip-existing", action="store_true",
                   help="Skip experiments whose result files already exist for every algorithm (resume a run).")
    p.add_argument("--experiments", nargs="+", default=None,
                   help="Only these experiment names (zip names without .zip); overrides --n-values/--t-values.")
    p.add_argument("--algorithms", nargs="+", default=list(ALGO_SLUG),
                   help='Subset of: "Latent VAR-LiNGAM" "VAR-LiNGAM" "VAR-Lasso".')
    p.add_argument("--lags", type=int, default=5,
                   help="VAR lag order given to every algorithm (the true lag order of the "
                        "CauseMe data is not published; 5 is the maximum lag used in CauseMe's own examples).")
    p.add_argument("--max-datasets", type=int, default=None,
                   help="Only use the first K datasets of each zip (quick test; NOT uploadable, "
                        "CauseMe expects one matrix per dataset in the zip).")
    p.add_argument("--sha", nargs="*", default=[], help='Method hashes as "Algorithm=hash".')
    return p.parse_args()


def configure_lags(lags):
    """The wrappers in the benchmark script (BENCH_FILE) read these module globals at fit time."""
    bench.TRUE_LAGS = lags
    bench.VARLINGAM_FIT_LAGS = lags


def load_datasets(zip_path, max_datasets=None):
    """All datasets in one CauseMe zip, in the (sorted) order CauseMe expects."""
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = sorted(n for n in zf.namelist() if n.endswith(".txt") and not n.startswith("__MACOSX"))
        if max_datasets is not None:
            names = names[:max_datasets]
        for name in names:
            with zf.open(name) as fh:
                yield name, np.loadtxt(fh)


def standardise(X):
    """Same preprocessing as the synthetic benchmark: zero mean, unit variance per series."""
    X = np.nan_to_num(np.asarray(X, dtype=np.float64), nan=0.0, posinf=1e4, neginf=-1e4)
    sd = X.std(axis=0)
    sd[sd < 1e-8] = 1.0
    return (X - X.mean(axis=0)) / sd


MIN_RESID_DF = 10   # minimum residual degrees of freedom for the OLS t-tests of the LiNGAM methods


def lingam_identified(n, t, k):
    """Worst case of the LiNGAM refit: N-1 instantaneous parents + N*k lags + intercept."""
    return (t - k) - ((n - 1) + n * k + 1) >= MIN_RESID_DF


def ols_pvalues(y, R):
    """Two-sided t-test p-values of an OLS regression of y on R (R includes an intercept column)."""
    n, p = R.shape
    df = n - p
    if df < 1:
        return np.ones(p)
    G = R.T @ R
    try:
        G_inv = np.linalg.inv(G)                      # (R'R)^-1; same result as lstsq/pinv, ~8x faster
    except np.linalg.LinAlgError:
        G_inv = np.linalg.pinv(G, hermitian=True)
    beta = G_inv @ (R.T @ y)
    resid = y - R @ beta
    s2 = resid @ resid / df
    se = np.sqrt(np.maximum(np.diag(G_inv) * s2, 1e-300))
    return 2.0 * student_t.sf(np.abs(beta / se), df)


def lag_pvalues(X, k, out, name, params):
    """
    p-values per lagged link, shape (k, N, N) with [tau, effect, cause], see the note at the top.
    """
    X_t, Z = bench.build_lagged_design(X, k)   # Z columns tau*N .. (tau+1)*N-1 belong to lag tau+1
    n_t, n = X_t.shape
    ones = np.ones((n_t, 1))
    P = np.ones((k, n, n))
    if name == "VAR-Lasso":
        support = np.stack([np.asarray(m)[:n, :n] for m in out["lags_full"]]) != 0   # (k, effect, cause)
        for i in range(n):
            taus, js = np.nonzero(support[:, i, :])
            if taus.size == 0:
                continue
            p = ols_pvalues(X_t[:, i], np.hstack([Z[:, taus * n + js], ones]))
            P[taus, i, js] = p[:taus.size]
    else:
        parents = bench.adaptive_threshold_graph(out["inst"], min_threshold=params["thr_min"],
                                                 relative_ratio=params["thr_rel"]).astype(bool)
        for i in range(n):
            par = np.flatnonzero(parents[i])
            p = ols_pvalues(X_t[:, i], np.hstack([X_t[:, par], Z, ones]))
            P[:, i, :] = p[par.size:par.size + n * k].reshape(k, n)
    return P


# Score submitted for the AUC, per method (see the note at the top):
#   "coef"   : max over lags of |B_tau|  (VAR-Lasso: the Lasso sets absent links to exactly 0)
#   "pvalue" : -log10 of the smallest lag p-value; the lag is the one with that p-value. Used for
#              the LiNGAM methods, whose unpenalised coefficients are not comparable across datasets
#              (CauseMe pools all 200 datasets of an experiment into one AUC).
SCORE_MODE = {"VAR-Lasso": "coef", "VAR-LiNGAM": "pvalue", "Latent VAR-LiNGAM": "pvalue"}


def causeme_scores(lags_full, n, P, mode="coef"):
    """
    lags_full: structural lag matrices B_1..B_k (row = effect, column = cause, diagonal kept).
    P: lag p-values (k, effect, cause) from lag_pvalues.
    Returns (val_matrix, p_matrix, lag_matrix) in CauseMe convention (row = cause, column = effect).
    """
    if mode == "pvalue":
        best = P.argmin(axis=0)                     # lag with the smallest p-value
        val = -np.log10(np.clip(P.min(axis=0), 1e-300, 1.0))
    else:
        stack = np.abs(np.stack([np.asarray(m, dtype=float)[:n, :n] for m in lags_full]))  # (k, N, N)
        best = stack.argmax(axis=0)                 # lag index with the largest |coefficient|
        val = stack.max(axis=0)
    pval = np.minimum(1.0, P.shape[0] * P.min(axis=0))   # Bonferroni over the k lags
    # transpose: effect x cause -> cause x effect
    return val.T, pval.T, (best + 1).T


def main():
    args = parse_args()
    configure_lags(args.lags)

    shas = dict(METHOD_SHA)
    for item in args.sha:
        name, _, value = item.partition("=")
        shas[name.strip()] = value.strip()

    unknown = [a for a in args.algorithms if a not in ALGO_SLUG]
    if unknown:
        raise SystemExit(f"Unknown algorithm(s): {unknown}. Choose from {list(ALGO_SLUG)}.")

    os.makedirs(args.out_dir, exist_ok=True)
    log_rows = []

    experiments = discover_experiments(args.data_dirs, set(args.n_values), set(args.t_values),
                                       set(args.experiments) if args.experiments else None, not args.one_variant)
    print(f"{len(experiments)} experiments: " + ", ".join(e for _, e, _ in experiments))

    for model_name, experiment, zip_path in experiments:
        n_obs = int(re.search(r"_N-(\d+)_", experiment).group(1))
        t_obs = int(re.search(r"_T-(\d+)", experiment).group(1))
        run_algos = [a for a in args.algorithms
                     if a == "VAR-Lasso" or lingam_identified(n_obs, t_obs, args.lags)]
        if args.skip_existing and all(
                os.path.exists(os.path.join(args.out_dir, model_name, ALGO_SLUG[a], f"{experiment}.json.bz2"))
                for a in run_algos):
            print(f"[skip] {experiment}: results already exist")
            continue
        for a in sorted(set(args.algorithms) - set(run_algos)):
            print(f"[skip] {a} on {experiment}: {args.lags} lags x {n_obs} series is too many for "
                  f"{t_obs - args.lags} samples (unpenalised VAR not identified); no result file written")
            log_rows.append({"Experiment": experiment, "Dataset": "", "Algorithm": a,
                             "RuntimeSeconds": 0.0, "Status": "SKIPPED: not identified"})
        if not run_algos:
            continue

        scores = {a: [] for a in args.algorithms}
        pvals = {a: [] for a in args.algorithms}
        lag_mats = {a: [] for a in args.algorithms}
        datasets = list(load_datasets(zip_path, args.max_datasets))
        print(f"\n{experiment}: {len(datasets)} datasets, fitting {len(run_algos)} algorithms with {args.lags} lags")

        for idx, (fname, data) in enumerate(bench.tqdm(datasets, desc=experiment)):
            if data.ndim != 2 or data.shape[1] != n_obs:
                raise ValueError(f"{fname}: expected shape (T, {n_obs}), got {data.shape}")
            X = standardise(data)
            seed = bench.BASE_SEED + idx
            algos = bench.create_algorithms(seed)

            for name in run_algos:
                bench.set_seed(seed)
                start = time.perf_counter()
                status = "SUCCESS"
                params = bench.get_params(name)
                try:
                    out = algos[name].fit_predict(X)
                    P = lag_pvalues(X, args.lags, out, name, params)
                    val, pv, lag = causeme_scores(out["lags_full"], n_obs, P, SCORE_MODE[name])
                except Exception as exc:  # keep the dataset order intact: CauseMe matches by position
                    status = f"ERROR: {type(exc).__name__}: {exc}"
                    bench.tqdm.write(f"[ERROR] {name} on {fname}: {status}")
                    val, pv, lag = np.zeros((n_obs, n_obs)), np.ones((n_obs, n_obs)), np.ones((n_obs, n_obs), dtype=int)
                scores[name].append(val.flatten())
                pvals[name].append(pv.flatten())
                lag_mats[name].append(lag.flatten())
                log_rows.append({"Experiment": experiment, "Dataset": fname, "Algorithm": name,
                                 "RuntimeSeconds": time.perf_counter() - start, "Status": status})

        for name in run_algos:
            results = {
                "method_sha": shas.get(name, ""),
                "parameter_values": f"lags={args.lags}; " + "; ".join(
                    f"{k}={v}" for k, v in bench.get_params(name).items())
                    + ("; pvalues=post-Lasso OLS t-test, Bonferroni x lags" if name == "VAR-Lasso"
                       else "; pvalues=OLS t-test on B_0 parents + lags, Bonferroni x lags")
                    + ("; score=max|B_tau|" if SCORE_MODE[name] == "coef" else "; score=-log10(min_tau p), lag=argmin_tau p"),
                "model": model_name,
                "experiment": experiment,
                "scores": np.array(scores[name]).tolist(),
                "pvalues": np.array(pvals[name]).tolist(),
                "lags": np.array(lag_mats[name]).tolist(),
            }
            folder = os.path.join(args.out_dir, model_name, ALGO_SLUG[name])
            os.makedirs(folder, exist_ok=True)
            path = os.path.join(folder, f"{experiment}.json.bz2")
            with bz2.BZ2File(path, "w") as fh:
                fh.write(json.dumps(results).encode("latin1"))
            print(f"  wrote {path}")

    log = pd.DataFrame(log_rows)
    log_path = os.path.join(args.out_dir, "run_log.csv")
    if args.skip_existing and os.path.exists(log_path):   # resumed run: keep the earlier rows
        old = pd.read_csv(log_path)
        old = old[~old["Experiment"].isin(log["Experiment"].unique())] if not log.empty else old
        log = pd.concat([old, log], ignore_index=True)
    log.to_csv(log_path, index=False)
    if not log.empty:
        summary = log.groupby(["Experiment", "Algorithm"]).agg(
            datasets=("Dataset", "count"),
            failed=("Status", lambda s: int((s != "SUCCESS").sum())),
            mean_runtime_s=("RuntimeSeconds", "mean"),
        ).round(3)
        print("\n" + summary.to_string())

    missing = [a for a in args.algorithms if not shas.get(a)]
    if missing:
        print(f"\nNOTE: no method_sha for {missing}. Register these methods on causeme.uv.es and "
              f"pass --sha \"Name=hash\" before uploading.")
    if args.max_datasets is not None:
        print("NOTE: --max-datasets was used, so these files are for testing only (not uploadable).")


if __name__ == "__main__":
    main()
