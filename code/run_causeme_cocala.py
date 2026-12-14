# ============================================================
# run_causeme_cocala.py
# Runs CoCaLa (SLARAC, Weichwald et al., 2020) on the CauseMe experiments and writes one
# CauseMe results file per experiment, in the same format and folder layout as
# run_causeme_linear_var.py does for the other three algorithms:
#
#     causeme_results/<model>/cocala_slarac/<experiment>.json.bz2
#
# Only needs cocala.py (same folder), numpy and pandas; it does NOT load the benchmark scripts.
#
#   python run_causeme_cocala.py --sha <hash>                 # every experiment VAR-Lasso was run on
#   python run_causeme_cocala.py --sha <hash> --skip-existing  # resume
#   python run_causeme_cocala.py --experiments nongauss-VAR_N-3_T-150 --max-datasets 5   # quick test
#
# Which experiments: by default exactly those that already have a VAR-Lasso file in
# causeme_results/<model>/varlasso/ (VAR-Lasso was run on a superset of the LiNGAM experiments),
# so CoCaLa covers the same CauseMe experiments as the other algorithms.
# Each zip is looked up as <model>/<experiment>.zip, or inside <model>.zip in this folder
# (Testnonlinear-VAR.zip / Finalnonlinear-VAR.zip hold the experiment zip one level deeper).
#
# [THESIS NOTE: WHAT IS SUBMITTED]
# Same preprocessing, lag order (5) and seeds (42 + dataset index) as the other three algorithms.
#   scores : the paper's own SLARAC score = max over the lags of the zero-padded mean |OLS coefficient|
#            over 201 fits (1 full-data + 200 bootstrap fits); this is the score CoCaLa submitted in C4C.
#   lags   : the lag with the largest zero-padded score.
#   pvalues: the paper has none. Bootstrap sign test per lag: p_tau = 2 * (1 - sign stability), i.e.
#            the same test as COCALA_STABILITY = 0.975 in the benchmark (p < 0.05 <=> stability > 0.975),
#            then Bonferroni over the k lags: p = min(1, k * min_tau p_tau), as for the other methods.
#            Only CauseMe's binary metrics (FPR/TPR/F-measure) use these; the AUC uses the scores.
# CauseMe convention: row = cause, column = effect (cocala.py uses row = effect, so transposed);
# the diagonal (auto-links) is kept.
# ============================================================

import argparse
import bz2
import io
import json
import os
import re
import time
import zipfile

import numpy as np
import pandas as pd

from cocala import CoCaLa

HERE = os.path.dirname(os.path.abspath(__file__))
BASE_SEED = 42            # same as BASE_SEED in the benchmark scripts (seed = 42 + dataset index)
STABILITY = 0.975         # same as COCALA_STABILITY in the benchmark scripts
SLUG = "cocala_slarac"
METHOD_SHA = ""           # register "CoCaLa (SLARAC)" on causeme.uv.es and paste its hash here (or use --sha)

EXPERIMENT_RE = re.compile(r"^(?P<model>.+?)_N-(?P<n>\d+)_T-(?P<t>\d+)(?:_(?P<variant>.+))?$")


def parse_args():
    p = argparse.ArgumentParser(description="Run CoCaLa (SLARAC) on CauseMe data.")
    p.add_argument("--experiments", nargs="+", default=None,
                   help="Experiment names (zip names without .zip). Default: every experiment with a "
                        "VAR-Lasso file in <out-dir>/<model>/varlasso/.")
    p.add_argument("--out-dir", default="causeme_results")
    p.add_argument("--lags", type=int, default=5, help="Maximum lag order (5, as for the other algorithms).")
    p.add_argument("--skip-existing", action="store_true", help="Skip experiments that already have a CoCaLa file.")
    p.add_argument("--max-datasets", type=int, default=None,
                   help="Only the first K datasets of each zip (test only; NOT uploadable).")
    p.add_argument("--sha", default=METHOD_SHA, help="CauseMe method hash of CoCaLa (SLARAC).")
    return p.parse_args()


def default_experiments(out_dir):
    found = []
    if not os.path.isdir(out_dir):
        return found
    for model in sorted(os.listdir(out_dir)):
        folder = os.path.join(out_dir, model, "varlasso")
        if os.path.isdir(folder):
            found += sorted(f[:-len(".json.bz2")] for f in os.listdir(folder) if f.endswith(".json.bz2"))
    return found


def open_experiment_zip(experiment):
    """ZipFile of one experiment: <model>/<experiment>.zip, or nested inside <model>.zip."""
    model = EXPERIMENT_RE.match(experiment)["model"]
    direct = os.path.join(HERE, model, experiment + ".zip")
    if os.path.isfile(direct):
        return zipfile.ZipFile(direct), direct
    outer = os.path.join(HERE, model + ".zip")
    if os.path.isfile(outer):
        with zipfile.ZipFile(outer) as oz:
            inner = [n for n in oz.namelist() if os.path.basename(n) == experiment + ".zip"]
            if inner:
                return zipfile.ZipFile(io.BytesIO(oz.read(inner[0]))), f"{outer}!{inner[0]}"
    raise FileNotFoundError(f"no zip for {experiment} (looked for {direct} and inside {outer})")


def load_datasets(zf, max_datasets=None):
    """All datasets of one zip in the (sorted) order CauseMe expects; same as run_causeme_linear_var.py."""
    names = sorted(n for n in zf.namelist() if n.endswith(".txt") and not n.startswith("__MACOSX"))
    if max_datasets is not None:
        names = names[:max_datasets]
    for name in names:
        with zf.open(name) as fh:
            yield name, np.loadtxt(fh)


def standardise(X):
    """Same preprocessing as the other algorithms: zero mean, unit variance per series."""
    X = np.nan_to_num(np.asarray(X, dtype=np.float64), nan=0.0, posinf=1e4, neginf=-1e4)
    sd = X.std(axis=0)
    sd[sd < 1e-8] = 1.0
    return (X - X.mean(axis=0)) / sd


def cocala_causeme(X, lags, seed):
    """(val_matrix, p_matrix, lag_matrix), each N x N with row = cause, column = effect."""
    model = CoCaLa(method="slarac", lags=lags, standardize=False, random_state=seed,
                   select="stability", stability=STABILITY).fit(X)
    padded = np.stack(model.lag_scores_padded_)                    # (k, effect, cause)
    stab = np.stack(model.lag_stability_)                          # (k, effect, cause), in [0.5, 1]
    val = model.scores_                                            # = padded.max(axis=0) (paper score)
    lag = padded.argmax(axis=0) + 1
    p_tau = np.clip(2.0 * (1.0 - stab), 0.0, 1.0)
    pval = np.minimum(1.0, lags * p_tau.min(axis=0))
    return val.T, pval.T, lag.T


def main():
    args = parse_args()
    out_dir = os.path.join(HERE, args.out_dir) if not os.path.isabs(args.out_dir) else args.out_dir
    experiments = args.experiments or default_experiments(out_dir)
    if args.max_datasets is not None:      # test files never overwrite real (uploadable) ones
        out_dir = out_dir.rstrip(os.sep) + "_test"
    if not experiments:
        raise SystemExit(f"No experiments: none given and no VAR-Lasso files found in {out_dir}.")
    print(f"{len(experiments)} experiments")

    log_rows = []
    for experiment in experiments:
        m = EXPERIMENT_RE.match(experiment)
        if not m:
            raise SystemExit(f"Not a CauseMe experiment name: {experiment}")
        model_name, n_obs = m["model"], int(m["n"])
        path = os.path.join(out_dir, model_name, SLUG, f"{experiment}.json.bz2")
        if args.skip_existing and os.path.exists(path):
            print(f"[skip] {experiment}: exists")
            continue

        zf, src = open_experiment_zip(experiment)
        with zf:
            datasets = list(load_datasets(zf, args.max_datasets))
        print(f"{experiment}: {len(datasets)} datasets from {src}")

        scores, pvals, lag_mats = [], [], []
        t0 = time.perf_counter()
        for idx, (fname, data) in enumerate(datasets):
            if data.ndim != 2 or data.shape[1] != n_obs:
                raise ValueError(f"{fname}: expected shape (T, {n_obs}), got {data.shape}")
            start = time.perf_counter()
            status = "SUCCESS"
            try:
                val, pv, lag = cocala_causeme(standardise(data), args.lags, BASE_SEED + idx)
            except Exception as exc:  # keep the dataset order intact: CauseMe matches by position
                status = f"ERROR: {type(exc).__name__}: {exc}"
                print(f"  [ERROR] {fname}: {status}")
                val, pv, lag = np.zeros((n_obs, n_obs)), np.ones((n_obs, n_obs)), np.ones((n_obs, n_obs), dtype=int)
            scores.append(val.flatten())
            pvals.append(pv.flatten())
            lag_mats.append(lag.flatten())
            log_rows.append({"Experiment": experiment, "Dataset": fname, "Algorithm": "CoCaLa (SLARAC)",
                             "RuntimeSeconds": time.perf_counter() - start, "Status": status})

        results = {
            "method_sha": args.sha,
            "parameter_values": f"lags={args.lags}; method=slarac; n_subsamples=200; standardised; "
                                f"score=max_tau zero-padded mean|coef| (paper); lag=argmax_tau; "
                                f"pvalues=bootstrap sign test 2*(1-stability), Bonferroni x lags",
            "model": model_name,
            "experiment": experiment,
            "scores": np.array(scores).tolist(),
            "pvalues": np.array(pvals).tolist(),
            "lags": np.array(lag_mats).tolist(),
        }
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with bz2.BZ2File(path, "w") as fh:
            fh.write(json.dumps(results).encode("latin1"))
        print(f"  wrote {path}  ({time.perf_counter() - t0:.1f} s)")

    log = pd.DataFrame(log_rows)
    log_path = os.path.join(out_dir, "run_log_cocala.csv")
    if os.path.exists(log_path) and not log.empty:      # keep rows of experiments not rerun now
        old = pd.read_csv(log_path)
        log = pd.concat([old[~old["Experiment"].isin(log["Experiment"].unique())], log], ignore_index=True)
    if not log.empty:
        log.to_csv(log_path, index=False)
        print("\n" + log.groupby("Experiment").agg(
            datasets=("Dataset", "count"),
            failed=("Status", lambda s: int((s != "SUCCESS").sum())),
            mean_runtime_s=("RuntimeSeconds", "mean")).round(3).to_string())

    if not args.sha:
        print("\nNOTE: method_sha is empty. Register CoCaLa (SLARAC) on causeme.uv.es and rerun with "
              "--sha <hash> (or set METHOD_SHA) before uploading.")
    if args.max_datasets is not None:
        print("NOTE: --max-datasets was used: test files only, not uploadable.")


if __name__ == "__main__":
    main()
