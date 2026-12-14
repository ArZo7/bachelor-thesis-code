"""Main-body summary figures (synthetic benchmark + CauseMe non-Gaussian/nonlinear).
Reads the raw per-run CSVs in causal_benchmark_results_var2_<p>_<N>_cocala/ and the CauseMe
score files in causeme_scores/. Aggregation as in the thesis tables: runs with an empty true graph are
excluded from F1/AUC; per configuration (p, N) the mean over the R = 20 runs, then the unweighted
mean over configurations. Bands: 95% t-interval over the configuration means."""
import sys, os, glob, re
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

# Run from the "Thesis var code" folder:  python make_main_plots.py
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "thesis plots for latex", "main_body")
CM = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "causeme_scores")

def load(base):
    out = []
    for f in sorted(glob.glob(os.path.join(base, "causal_benchmark_results_var2_*_cocala", "results_*.csv"))):
        m = re.search(r"var2_(\d\.\d+)_(\d+)_cocala", f)
        d = pd.read_csv(f); d["p"] = float(m[1]); d["N"] = int(m[2]); out.append(d)
    if not out:  # repository layout: ../results/tables/synthetic_benchmark/p<p>_N<N>/results_per_run.csv
        for f in sorted(glob.glob(os.path.join(base, "..", "results", "tables", "synthetic_benchmark", "p*_N*", "results_per_run.csv"))):
            m = re.search(r"p(\d\.\d+)_N(\d+)", f)
            d = pd.read_csv(f); d["p"] = float(m[1]); d["N"] = int(m[2]); out.append(d)
    if not out:
        sys.exit("No benchmark results found: run the benchmark scripts first, or keep ../results/ next to code/.")
    return pd.concat(out, ignore_index=True)

D = load(os.environ.get("THESIS_CODE_DIR", HERE))
NE = D[(D.TP + D.FN) > 0]          # runs with a non-empty true graph (for F1 / AUC)
os.makedirs(OUT, exist_ok=True)
COC = "CoCaLa (SLARAC)"
ORDER = ["Latent VAR-LiNGAM", "VAR-LiNGAM", "VAR-Lasso", COC]
STY = {  # same colours, markers and line styles as the appendix figures
    "Latent VAR-LiNGAM": dict(color="#0072B2", marker="o", linestyle="-"),
    "VAR-LiNGAM":        dict(color="#009E73", marker="s", linestyle="--"),
    "VAR-Lasso":         dict(color="#E6AB02", marker="^", linestyle="-."),
    COC:                 dict(color="#CC79A7", marker="D", linestyle=":"),
}
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 9.5, "axes.titleweight": "bold",
    "axes.labelsize": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#888888",
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True,
    "pdf.fonttype": 42, "savefig.dpi": 300,
})

def ci(v):
    v = np.asarray(v, float); n = len(v)
    return v.mean(), (stats.t.ppf(0.975, n - 1) * v.std(ddof=1) / np.sqrt(n) if n > 1 else 0.0)

def line(ax, x, m, h, a, band=True):
    st = STY[a]
    if band:
        ax.fill_between(x, np.array(m) - h, np.array(m) + h, color=st["color"], alpha=0.14, linewidth=0)
    ax.plot(x, m, linewidth=2.0, markersize=5, markeredgecolor="white", markeredgewidth=0.6, label=a, **st)

def legend(fig, algos, y=1.0):
    hs = [plt.Line2D([0], [0], linewidth=2.0, markersize=5, markeredgecolor="white", **STY[a]) for a in algos]
    fig.legend(hs, algos, loc="upper center", ncol=len(algos), frameon=False, bbox_to_anchor=(0.5, y),
               handlelength=2.6, columnspacing=1.6)

def cfg(df, metric, keys):
    return df.groupby(keys + ["p", "N"])[metric].mean().reset_index()

# ---------- Figure 1: F1 vs L at T = 5000, per graph ----------
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=True)
x = NE[NE["T"] == 5000]
for ax, g, ttl in zip(axes, ["Lag-1", "Lag-2", "Instantaneous"], ["Lag-1 graph", "Lag-2 graph", "Instantaneous graph"]):
    c = cfg(x[x.Graph == g], "F1", ["Algorithm", "LatentVariables"])
    for a in ORDER:
        d = c[c.Algorithm == a]
        if d.empty: continue
        r = [ci(d[d.LatentVariables == L].F1) for L in range(5)]
        line(ax, range(5), [m for m, _ in r], np.array([h for _, h in r]), a)
    ax.set_title(ttl); ax.set_xlabel("Latent confounders $L$"); ax.set_xticks(range(5))
axes[0].set_ylabel("F1-score"); axes[0].set_ylim(0.3, 1.02)
legend(fig, ORDER, 1.04); fig.tight_layout(rect=(0, 0, 1, 0.9))
fig.savefig(f"{OUT}/main_f1_vs_L.pdf", bbox_inches="tight"); plt.close(fig)

# ---------- Figure 2: F1 vs T at L = 0 and L = 4 ----------
fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.6), sharex=True, sharey=True)
Ts = [100, 250, 5000]
for i, g in enumerate(["Lag-1", "Instantaneous"]):
    for j, L in enumerate([0, 4]):
        ax = axes[i, j]
        c = cfg(NE[(NE.Graph == g) & (NE.LatentVariables == L)], "F1", ["Algorithm", "T"])
        for a in ORDER:
            d = c[c.Algorithm == a]
            if d.empty: continue
            r = [ci(d[d["T"] == T].F1) for T in Ts]
            line(ax, range(3), [m for m, _ in r], np.array([h for _, h in r]), a)
        ax.set_title(f"{g} graph, $L = {L}$")
        ax.set_xticks(range(3)); ax.set_xticklabels(["100", "250", "5,000"])
    axes[i, 0].set_ylabel("F1-score")
for ax in axes[1]: ax.set_xlabel("Sample size $T$")
axes[0, 0].set_ylim(0.15, 1.02)
legend(fig, ORDER, 1.02); fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig(f"{OUT}/main_f1_vs_T.pdf", bbox_inches="tight"); plt.close(fig)

# ---------- Figure 3: dimensionality at T = 5000 ----------
Ns = [5, 10, 15, 20, 40]
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7))
z = D[(D["T"] == 5000) & D.LatentVariables.isin([0, 4]) & (D.Graph == "Instantaneous")]
s = z.groupby(["Algorithm", "LatentVariables", "N", "p"]).SHD.mean().reset_index()
w = s.pivot_table(index=["Algorithm", "N", "p"], columns="LatentVariables", values="SHD").reset_index()
w["d"] = w[4] - w[0]
ax = axes[0]
for a in ["Latent VAR-LiNGAM", "VAR-LiNGAM"]:
    d = w[w.Algorithm == a]
    r = [ci(d[d.N == n].d) for n in Ns]
    line(ax, range(5), [m for m, _ in r], np.array([h for _, h in r]), a)
ax.set_title("Instantaneous graph: added errors")
ax.set_ylabel("SHD($L{=}4$) $-$ SHD($L{=}0$)"); ax.set_xlabel("Observed variables $N$")
ax.set_xticks(range(5)); ax.set_xticklabels(Ns); ax.set_ylim(bottom=0)
ax = axes[1]
c = cfg(NE[(NE["T"] == 5000) & (NE.Graph == "Lag-1") & (NE.LatentVariables == 4)], "F1", ["Algorithm"])
for a in ORDER:
    d = c[c.Algorithm == a]
    r = [ci(d[d.N == n].F1) for n in Ns]
    line(ax, range(5), [m for m, _ in r], np.array([h for _, h in r]), a)
ax.set_title("Lag-1 graph: F1-score at $L = 4$")
ax.set_ylabel("F1-score"); ax.set_xlabel("Observed variables $N$")
ax.set_xticks(range(5)); ax.set_xticklabels(Ns); ax.set_ylim(0.2, 1.0)
legend(fig, ORDER, 1.05); fig.tight_layout(rect=(0, 0, 1, 0.9))
fig.savefig(f"{OUT}/main_dimension.pdf", bbox_inches="tight"); plt.close(fig)

# ---------- Figure 4: CauseMe non-Gaussian and nonlinear ----------
if CM:
    MAP = {"Latent-VAR-LiNGAM": "Latent VAR-LiNGAM", "VAR-LiNGAM": "VAR-LiNGAM", "VAR-Lasso": "VAR-Lasso"}
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True, gridspec_kw=dict(width_ratios=[12, 8]))
    for ax, fam, ttl in zip(axes, ["nongauss-VAR", "nonlinear-VAR"], ["nongauss-VAR", "nonlinear-VAR"]):
        df = pd.read_csv(f"{CM}/{fam}.csv").sort_values(["N", "T"])
        exps = df[["N", "T"]].drop_duplicates().values.tolist()
        for off, (a_raw, a) in zip([-0.22, 0.0, 0.22], MAP.items()):
            d = df[df.method == a_raw].set_index(["N", "T"]).loc[[tuple(e) for e in exps]]
            st = STY[a]
            ax.plot(np.arange(len(exps)) + off, d.AUC.values, linewidth=0, markersize=5.5, marker=st["marker"],
                    color=st["color"], markeredgecolor="white", markeredgewidth=0.6, label=a)
        ax.set_xticks(range(len(exps)))
        ax.set_xticklabels([f"{n}\n{t}" for n, t in exps], fontsize=7.5)
        for k in range(1, len(exps)):
            if exps[k][0] != exps[k - 1][0]: ax.axvline(k - 0.5, color="#cccccc", linewidth=0.8)
        ax.set_title(ttl); ax.set_xlabel("$N$ (top) and $T$ (bottom)")
        ax.set_xlim(-0.6, len(exps) - 0.4)
    axes[0].set_ylabel("AUC (CauseMe)"); axes[0].set_ylim(0.6, 1.0)
    hs = [plt.Line2D([0], [0], linewidth=0, markersize=6, marker=STY[a]["marker"], color=STY[a]["color"],
                     markeredgecolor="white") for a in MAP.values()]
    fig.legend(hs, list(MAP.values()), loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.05))
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(f"{OUT}/main_causeme_nongauss_nonlinear.pdf", bbox_inches="tight"); plt.close(fig)
print("done")
