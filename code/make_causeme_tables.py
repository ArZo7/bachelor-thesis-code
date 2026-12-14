# ============================================================
# make_causeme_tables.py
# Builds LaTeX and Markdown tables from the CauseMe scores in causeme_scores/.
#
#   python make_causeme_tables.py
#
# Input: one CSV per CauseMe model, copied from the CauseMe "My Results" page:
#   causeme_scores/linear-VAR.csv                        (standard model, no variant column)
#   causeme_scores/linear-VAR_<model>.csv                (dense, aggregated, noisy, subsampled; with
#                                                         a 'variant' column)
#   columns: experiment, N, T, [variant,] method, AUC, AUC_PR, F_measure, FPR, TPR
#   causeme_scores/linear-VAR_old_coefscore.csv is the earlier LiNGAM coefficient-score run and is
#   only used for the old-vs-new score table.
# A new model CSV is picked up automatically on the next run.
#
# Output (causeme_scores/tables/):
#   causeme_full_<model>.tex       every scored experiment, all five metrics, all methods (appendix)
#   causeme_auc_T300.tex           AUC and AUC-PR at T = 300 per model and N (mean over variants)
#   causeme_binary_T300.tex        FPR, TPR, F-measure at T = 300 per model (mean over experiments)
#   causeme_score_change.tex       LiNGAM AUC / AUC-PR before and after the p-value score
#   causeme_tables.md              all of the above as Markdown
#
# Missing entries:
#   --   not submitted: the LiNGAM VAR is not identified (fewer than 10 residual degrees of
#        freedom with k = 5 lags, see run_causeme_linear_var.py)
#   n/a  submitted but no CauseMe score recorded yet
# ============================================================

import glob
import os

import pandas as pd

SCORES = "causeme_scores"
OUT = os.path.join(SCORES, "tables")
METHODS = ["Latent-VAR-LiNGAM", "VAR-LiNGAM", "VAR-Lasso"]
SHORT = {"Latent-VAR-LiNGAM": "Latent VAR-LiNGAM", "VAR-LiNGAM": "VAR-LiNGAM", "VAR-Lasso": "VAR-Lasso"}
LINGAM = {"Latent-VAR-LiNGAM", "VAR-LiNGAM"}
METRICS = ["AUC", "AUC_PR", "F_measure", "FPR", "TPR"]
METRIC_TEX = {"AUC": "AUC", "AUC_PR": "AUC-PR", "F_measure": "F", "FPR": "FPR", "TPR": "TPR"}
HIGHER_BETTER = {"AUC": True, "AUC_PR": True, "F_measure": True, "FPR": False, "TPR": True}
MODEL_ORDER = ["linear-VAR", "aggregated", "dense", "noisy", "subsampled"]
K, MIN_RESID_DF = 5, 10


def lingam_identified(n, t, k=K):
    """Same rule as run_causeme_linear_var.py: enough residual degrees of freedom for the OLS refit."""
    return (t - k) - ((n - 1) + n * k + 1) >= MIN_RESID_DF


def load():
    frames = []
    for path in sorted(glob.glob(os.path.join(SCORES, "linear-VAR*.csv"))):
        name = os.path.basename(path)[:-4]
        if name.endswith("_old_coefscore"):
            continue
        df = pd.read_csv(path)
        df["model"] = "linear-VAR" if name == "linear-VAR" else name.split("_", 1)[1]
        if "variant" not in df:
            df["variant"] = ""
        df["variant"] = df["variant"].fillna("").astype(str)
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df["model"] = pd.Categorical(df["model"], [m for m in MODEL_ORDER if m in set(df["model"])] +
                                 sorted(set(df["model"]) - set(MODEL_ORDER)), ordered=True)
    return df


def missing_mark(method, n, t):
    return "--" if method in LINGAM and not lingam_identified(n, t) else "n/a"


def fmt(x, nd=3):
    return f"{x:.{nd}f}"


def tex_escape(s):
    return s.replace("_", r"\_")


# ------------------------------------------------------------------ full per-experiment tables
def full_tables(df):
    tex_out, md_out = {}, []
    for model, g in df.groupby("model", observed=True):
        exps = g[["experiment", "N", "T", "variant"]].drop_duplicates().sort_values(["N", "T", "variant"])
        has_var = (exps["variant"] != "").any()
        cols = "ll" + ("l" if has_var else "") + " " + " ".join(["ccccc"] * len(METHODS))
        lines = [r"\begin{table}[htbp]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
                 rf"\caption{{All CauseMe scores on \texttt{{{model}}}. F: F-measure. "
                 r"--: not submitted (LiNGAM VAR not identified); n/a: no score recorded yet.}",
                 rf"\label{{tab:causeme-full-{model}}}",
                 rf"\begin{{tabular}}{{@{{}}{cols}@{{}}}}", r"\toprule"]
        lead = "$N$ & $T$" + (" & Variant" if has_var else "")
        nlead = 3 if has_var else 2
        lines.append(" & " * (nlead - 1) + " & " +
                     " & ".join(rf"\multicolumn{{5}}{{c}}{{{SHORT[m]}}}" for m in METHODS) + r" \\")
        lines.append("".join(rf"\cmidrule(lr){{{nlead + 1 + 5 * i}-{nlead + 5 + 5 * i}}}" for i in range(len(METHODS))))
        lines.append(lead + " & " + " & ".join(METRIC_TEX[x] for x in METRICS * len(METHODS)) + r" \\")
        lines.append(r"\midrule")
        md = [f"### {model}", "", "| N | T |" + (" Variant |" if has_var else "") +
              "".join(f" {SHORT[m]} {METRIC_TEX[x]} |" for m in METHODS for x in METRICS),
              "|" + "---|" * (nlead + 5 * len(METHODS))]
        prev_n = None
        for _, e in exps.iterrows():
            if prev_n is not None and e["N"] != prev_n:
                lines.append(r"\addlinespace")
            prev_n = e["N"]
            row = g[g["experiment"] == e["experiment"]].set_index("method")
            cells_tex, cells_md = [], []
            for m in METHODS:
                for x in METRICS:
                    if m in row.index:
                        v = fmt(row.loc[m, x])
                        cells_tex.append(v)
                        cells_md.append(v)
                    else:
                        mk = missing_mark(m, e["N"], e["T"])
                        cells_tex.append(mk)
                        cells_md.append(mk)
            head = [str(e["N"]), str(e["T"])] + ([e["variant"]] if has_var else [])
            lines.append(" & ".join(head + cells_tex) + r" \\")
            md.append("| " + " | ".join(head + cells_md) + " |")
        lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
        tex_out[str(model)] = "\n".join(lines) + "\n"
        md_out += md + [""]
    return tex_out, md_out


# ------------------------------------------------------------------ AUC / AUC-PR summary at T = 300
def auc_summary(df):
    d = df[df["T"] == 300]
    lines = [r"\begin{table}[htbp]", r"\centering", r"\small",
             r"\caption{AUC and AUC-PR on the CauseMe linear-VAR models at $T = 300$, as computed by the "
             r"platform. For models with variants, the value is the mean over the variants. Best value per row "
             r"in bold. --: not submitted (Section~\ref{sec:causeme-setup}); n/a: no score recorded yet.}",
             r"\label{tab:res-causeme}",
             r"\begin{tabular}{@{}ll ccc ccc@{}}", r"\toprule",
             r" & & \multicolumn{3}{c}{AUC} & \multicolumn{3}{c}{AUC-PR} \\",
             r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
             "Model & $N$ & " + " & ".join(SHORT[m] for m in METHODS * 2) + r" \\", r"\midrule"]
    md = ["### AUC and AUC-PR at T = 300 (mean over variants)", "",
          "| Model | N |" + "".join(f" {SHORT[m]} AUC |" for m in METHODS) +
          "".join(f" {SHORT[m]} AUC-PR |" for m in METHODS), "|" + "---|" * 8]
    first = True
    for model, g in d.groupby("model", observed=True):
        if not first:
            lines.append(r"\midrule")
        first = False
        for i, n in enumerate(sorted(g["N"].unique())):
            gn = g[g["N"] == n]
            cells_tex, cells_md = [], []
            for x in ["AUC", "AUC_PR"]:
                means = {m: gn.loc[gn["method"] == m, x].mean() for m in METHODS}
                avail = {m: v for m, v in means.items() if pd.notna(v)}
                best = max(avail.values()) if avail else None
                for m in METHODS:
                    v = means[m]
                    if pd.isna(v):
                        mk = missing_mark(m, n, 300)
                        cells_tex.append(mk)
                        cells_md.append(mk)
                    else:
                        s = fmt(v)
                        is_best = len(avail) > 1 and round(v, 3) == round(best, 3)
                        cells_tex.append(rf"\textbf{{{s}}}" if is_best else s)
                        cells_md.append(f"**{s}**" if is_best else s)
            label = rf"\texttt{{{model}}}" if i == 0 else ""
            lines.append(f"{label} & {n} & " + " & ".join(cells_tex) + r" \\")
            md.append(f"| {model if i == 0 else ''} | {n} | " + " | ".join(cells_md) + " |")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n", md + [""]


# ------------------------------------------------------------------ binary metrics at T = 300
def binary_summary(df):
    d = df[df["T"] == 300]
    # paired: only experiments that have a score for every method, so all columns average the same set
    full = d.groupby("experiment")["method"].nunique()
    d = d[d["experiment"].isin(full[full == len(METHODS)].index)]
    xs = ["FPR", "TPR", "F_measure"]
    lines = [r"\begin{table}[htbp]", r"\centering", r"\small",
             r"\caption{FPR, TPR and F-measure on the CauseMe linear-VAR models at $T = 300$, from the "
             r"$p$-values thresholded at $0.05$. Mean over the experiments of a model that are scored for all "
             r"three methods.}",
             r"\label{tab:res-causeme-binary}",
             r"\begin{tabular}{@{}l ccc ccc ccc@{}}", r"\toprule",
             " & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{SHORT[m]}}}" for m in METHODS) + r" \\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}",
             "Model & " + " & ".join(["FPR & TPR & F"] * len(METHODS)) + r" \\", r"\midrule"]
    md = ["### FPR, TPR and F-measure at T = 300 (mean over experiments scored for all three methods)", "",
          "| Model |" + "".join(f" {SHORT[m]} {METRIC_TEX[x]} |" for m in METHODS for x in xs),
          "|" + "---|" * 10]
    for model, g in d.groupby("model", observed=True):
        cells = []
        for m in METHODS:
            gm = g[g["method"] == m]
            cells += [fmt(gm[x].mean()) if len(gm) else "n/a" for x in xs]
        lines.append(rf"\texttt{{{model}}} & " + " & ".join(cells) + r" \\")
        md.append(f"| {model} | " + " | ".join(cells) + " |")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n", md + [""]


# ------------------------------------------------------------------ old vs new LiNGAM score
def score_change(df):
    path = os.path.join(SCORES, "linear-VAR_old_coefscore.csv")
    if not os.path.exists(path):
        return None, []
    old = pd.read_csv(path)
    new = df[df["model"] == "linear-VAR"]
    m = old.merge(new, on=["experiment", "N", "T", "method"], suffixes=("_old", "_new"))
    m = m[m["method"].isin(LINGAM)].sort_values(["N", "T", "method"], ascending=[True, True, False])
    lines = [r"\begin{table}[htbp]", r"\centering", r"\small",
             r"\caption{AUC and AUC-PR of the LiNGAM methods on CauseMe \texttt{linear-VAR} with the "
             r"coefficient score $\max_\tau |\hat{B}_\tau|$ (old) and the $p$-value score "
             r"$-\log_{10} \min_\tau p$ (new). FPR, TPR and F-measure are identical for both scores.}",
             r"\label{tab:causeme-score-change}",
             r"\begin{tabular}{@{}lll cc cc@{}}", r"\toprule",
             r" & & & \multicolumn{2}{c}{AUC} & \multicolumn{2}{c}{AUC-PR} \\",
             r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
             r"$N$ & $T$ & Method & old & new & old & new \\", r"\midrule"]
    md = ["### LiNGAM methods: coefficient score (old) vs p-value score (new), linear-VAR", "",
          "| N | T | Method | AUC old | AUC new | AUC-PR old | AUC-PR new |", "|---|---|---|---|---|---|---|"]
    prev = None
    for _, r in m.iterrows():
        if prev is not None and (r["N"], r["T"]) != prev:
            lines.append(r"\addlinespace")
        prev = (r["N"], r["T"])
        c = [fmt(r["AUC_old"]), fmt(r["AUC_new"]), fmt(r["AUC_PR_old"]), fmt(r["AUC_PR_new"])]
        lines.append(f"{r['N']} & {r['T']} & {SHORT[r['method']]} & " + " & ".join(c) + r" \\")
        md.append(f"| {r['N']} | {r['T']} | {SHORT[r['method']]} | " + " | ".join(c) + " |")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n", md + [""]


def main():
    os.makedirs(OUT, exist_ok=True)
    df = load()
    md = ["# CauseMe results", "",
          "Generated by `make_causeme_tables.py` from `causeme_scores/*.csv`. "
          "`--`: not submitted (LiNGAM VAR not identified at this N, T with k = 5); "
          "`n/a`: no CauseMe score recorded yet. F = F-measure.", ""]
    for name, (tex, part) in {"causeme_auc_T300": auc_summary(df),
                              "causeme_binary_T300": binary_summary(df),
                              "causeme_score_change": score_change(df)}.items():
        if tex:
            open(os.path.join(OUT, name + ".tex"), "w").write(tex)
            md += part
    full_tex, full_md = full_tables(df)
    for model, tex in full_tex.items():
        open(os.path.join(OUT, f"causeme_full_{model}.tex"), "w").write(tex)
    md += ["## All scored experiments", ""] + full_md
    open(os.path.join(OUT, "causeme_tables.md"), "w").write("\n".join(md))
    print(f"models: {', '.join(map(str, df['model'].cat.categories))}; "
          f"{df['experiment'].nunique()} experiments, {len(df)} scores -> {OUT}/")
    for f in sorted(os.listdir(OUT)):
        print("  ", f)


if __name__ == "__main__":
    main()
