"""
Appendix figures: F1-score and AUC vs. number of latent confounders L.

One figure per (metric, graph, edge density p, observed variables N):
    2 metrics x 3 graphs x 4 densities x 5 sizes = 120 PDFs.
Each figure has one panel per sample size T (100, 250, 5000).

Reads the raw per-run CSVs in causal_benchmark_results_var2_<p>_<N>_cocala/ and follows
the evaluation protocol of the thesis:
  * runs with an empty true graph (TP + FN = 0) are excluded from the F1/AUC means,
  * shaded bands are 95% t-confidence intervals, mean +- t_{0.975, n-1} * s / sqrt(n).

File names (no dots, so \\includegraphics does not misread the extension):
    <metric>_<graph>_p<density*100, 3 digits>_N<N>.pdf
    e.g. f1_lag1_p010_N5.pdf, auc_inst_p025_N40.pdf

Usage:
    python make_appendix_f1_auc_plots.py              # all four algorithms
    python make_appendix_f1_auc_plots.py --no-cocala  # thesis set (three algorithms)
"""
import argparse
import glob
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR_DEFAULT = os.path.join(HERE, "thesis_tex", "figures_f1_auc")

COCALA = "CoCaLa (SLARAC)"
ALGO_ORDER = ["Latent VAR-LiNGAM", "VAR-LiNGAM", "VAR-Lasso", COCALA]
# Same colours / markers / line styles as the existing appendix figures; CoCaLa added in purple.
ALGO_STYLE = {
    "Latent VAR-LiNGAM": dict(color="#257de0", marker="o", linestyle="-"),
    "VAR-LiNGAM":        dict(color="#f47230", marker="s", linestyle=(0, (3.7, 1.6))),
    "VAR-Lasso":         dict(color="#00b894", marker="^", linestyle=(0, (1, 1.65))),
    COCALA:              dict(color="#8e44ad", marker="D", linestyle=(0, (5, 1.5, 1, 1.5))),
}
GRAPHS = [("Lag-1", "lag1"), ("Lag-2", "lag2"), ("Instantaneous", "inst")]
METRICS = [("F1", "f1", "F1-score"), ("AUC", "auc", "AUC")]

RC = {
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
    "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9,
    "mathtext.fontset": "dejavuserif",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#999999", "axes.linewidth": 0.8,
    "xtick.color": "#666666", "ytick.color": "#666666",
    "xtick.labelcolor": "black", "ytick.labelcolor": "black",
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True,
    "pdf.fonttype": 42, "savefig.dpi": 300,
}


def mean_ci(v):
    """(mean, 95% t-CI half-width, n) over the finite values; half-width 0 for a single run."""
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return np.nan, np.nan, 0
    if v.size == 1:
        return float(v[0]), 0.0, 1
    half = stats.t.ppf(0.975, v.size - 1) * v.std(ddof=1) / np.sqrt(v.size)
    return float(v.mean()), float(half), int(v.size)


def aggregate(df, metric):
    """Mean and CI of one metric per (algorithm, T, L), one row each."""
    rows = []
    for (algo, T, L), d in df.groupby(["Algorithm", "T", "LatentVariables"]):
        m, h, n = mean_ci(d[metric])
        rows.append(dict(Algorithm=algo, T=T, L=L, mean=m, ci=h, n=n))
    return pd.DataFrame(rows)


def plot_one(agg, ylabel, ylim, path, ref_line=None):
    """One figure: a panel per T, metric vs. L with CI bands; ref_line draws a dashed horizontal line."""
    T_list = sorted(agg["T"].unique())
    L_ticks = sorted(agg["L"].unique())
    present = [a for a in ALGO_ORDER if a in set(agg["Algorithm"])]
    fig, axes = plt.subplots(1, len(T_list), figsize=(7.2, 2.55), sharey=True)
    for ax, T in zip(np.atleast_1d(axes), T_list):
        for a in present:
            d = agg[(agg.Algorithm == a) & (agg["T"] == T)].sort_values("L")
            d = d[np.isfinite(d["mean"])]
            if d.empty:
                continue
            st = ALGO_STYLE[a]
            ax.fill_between(d["L"], d["mean"] - d["ci"], d["mean"] + d["ci"],
                            color=st["color"], alpha=0.15, linewidth=0)
            ax.plot(d["L"], d["mean"], linewidth=2.0, markersize=4.5,
                    markeredgecolor=st["color"], **st)
        if ref_line is not None:
            ax.axhline(ref_line, color="#999999", linewidth=0.8, linestyle=(0, (4, 3)), zorder=1)
        ax.set_title(f"$T = {T:,}$".replace(",", "{,}"))
        ax.set_xticks(L_ticks)
        ax.set_xlim(min(L_ticks) - 0.25, max(L_ticks) + 0.25)
        ax.set_ylim(*ylim)
        ax.set_xlabel("latent confounders $L$")
        ax.tick_params(labelleft=True)
    np.atleast_1d(axes)[0].set_ylabel(ylabel)
    handles = [plt.Line2D([0], [0], linewidth=2.0, markersize=4.5,
                          markeredgecolor=ALGO_STYLE[a]["color"], **ALGO_STYLE[a]) for a in present]
    fig.legend(handles, present, loc="upper center", ncol=len(present), frameon=False,
               bbox_to_anchor=(0.5, 1.0), handlelength=2.8, columnspacing=1.6)
    fig.tight_layout(rect=(0, 0, 1, 0.88), w_pad=1.0)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT_DIR_DEFAULT)
    ap.add_argument("--no-cocala", action="store_true", help="leave CoCaLa (SLARAC) out")
    ap.add_argument("--png", action="store_true", help="also save PNG previews")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    folders = sorted(glob.glob(os.path.join(HERE, "causal_benchmark_results_var2_*_cocala")))
    pat = re.compile(r"causal_benchmark_results_var2_(\d\.\d+)_(\d+)_cocala$")
    configs = []
    for f in folders:
        m = pat.search(f)
        if m:
            configs.append((float(m.group(1)), int(m.group(2)), f))
    if not configs:  # repository layout: ../results/tables/synthetic_benchmark/p<p>_N<N>/results_per_run.csv
        repo_pat = re.compile(r"p(\d\.\d+)_N(\d+)$")
        for f in sorted(glob.glob(os.path.join(HERE, "..", "results", "tables", "synthetic_benchmark", "p*_N*"))):
            m = repo_pat.search(f)
            if m:
                configs.append((float(m.group(1)), int(m.group(2)), f))
    configs.sort()
    print(f"{len(configs)} result folders")

    # First pass: aggregate everything, so the AUC y-range can be shared by all 60 AUC figures.
    # Only runs with Status == SUCCESS are used.
    data = {}
    for p, N, folder in configs:
        csv = glob.glob(os.path.join(folder, "results_*.csv")) or glob.glob(os.path.join(folder, "results_per_run.csv"))
        assert len(csv) == 1, folder
        df = pd.read_csv(csv[0])
        df = df[df["Status"] == "SUCCESS"]
        if args.no_cocala:
            df = df[df["Algorithm"] != COCALA]
        nonempty = (df["TP"] + df["FN"]) > 0
        for graph, gtag in GRAPHS:
            dg = df[(df["Graph"] == graph) & nonempty]
            for metric, mtag, _ in METRICS:
                data[(mtag, gtag, p, N)] = aggregate(dg, metric)

    auc_all = pd.concat([v for k, v in data.items() if k[0] == "auc"])
    auc_lo = np.nanmin(auc_all["mean"] - auc_all["ci"])
    auc_ylim = (min(0.5, np.floor(auc_lo * 20) / 20) - 0.02, 1.02)
    print(f"AUC y-range: {auc_ylim} (lowest mean - CI = {auc_lo:.3f})")

    n = 0
    with plt.rc_context(RC):
        for (mtag, gtag, p, N), agg in data.items():
            ylabel = dict((t, lab) for _, t, lab in METRICS)[mtag]
            ylim = (-0.02, 1.02) if mtag == "f1" else auc_ylim
            name = f"{mtag}_{gtag}_p{round(p * 100):03d}_N{N}"
            plot_one(agg, ylabel, ylim, os.path.join(args.out, name + ".pdf"),
                     ref_line=0.5 if mtag == "auc" else None)
            if args.png:
                with plt.rc_context(RC):
                    plot_one(agg, ylabel, ylim, os.path.join(args.out, name + ".png"),
                             ref_line=0.5 if mtag == "auc" else None)
            n += 1
    print(f"wrote {n} figures to {args.out}")


if __name__ == "__main__":
    main()
