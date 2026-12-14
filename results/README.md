# Results: figures and tables

This folder holds every figure and table of the thesis *Empirical Evaluation of VAR Causal Discovery in Time Series* (Arya Zolghadriha, LIACS, Leiden University). That includes the results that were left out of the printed appendix to keep the thesis short.

The thesis appendix shows only the configurations N ∈ {10, 15, 20} × p ∈ {0.10, 0.25}. All 20 network configurations are given here (N ∈ {5, 10, 15, 20, 40} × p ∈ {0.10, 0.15, 0.20, 0.25}). Every configuration covers T ∈ {100, 250, 5000} and L ∈ {0, …, 4} latent confounders, with R = 20 Monte Carlo runs.

Configuration folders are named `p<edge density>_N<observed variables>`, for example `p0.10_N10`.

## Layout

| Path | Contents |
|---|---|
| `figures/main/` | The four summary figures of the main text (PDF): F1 vs. number of confounders L, F1 vs. sample size T, effect of the number of variables N, and the CauseMe non-Gaussian/nonlinear results |
| `figures/appendix_f1_auc/<config>/` | Appendix figures for all 20 configurations: F1-score and AUC vs. L for the lag-1, lag-2 and instantaneous graphs, one panel per T, all four algorithms (120 PNGs) |
| `figures/all_metrics/<config>/` | The same layout for every metric: F1, AUC, precision, recall, FPR and SHD for each graph, plus the runtime vs. T and vs. L (20 PNGs per configuration) |
| `figures/histograms/<config>/` | Histograms of the latent confounders, the observed series and the VAR residuals for each T and L |
| `tables/synthetic_benchmark/<config>/tables.md` | Full numerical results per configuration: F1, AUC, precision, recall, FPR, SHD and runtime for all four algorithms, with the best value per column in bold |
| `tables/synthetic_benchmark/<config>/summary.csv` | Means (and standard deviations for F1 and AUC) over the 20 runs per algorithm, graph, T and L; the tables above are generated from these files |
| `tables/synthetic_benchmark/<config>/results_per_run.csv` | Raw metrics for every single run |
| `tables/causeme/` | CauseMe scores for the linear-VAR, dense linear-VAR, non-Gaussian, nonlinear and C4C experiments (CSV) |
| `tables/causeme/latex/` | The CauseMe tables in LaTeX and Markdown |

## Notes

- **Algorithms:** Latent VAR-LiNGAM, VAR-LiNGAM, VAR-Lasso and CoCaLa (SLARAC). VAR-Lasso and SLARAC estimate only the lagged graphs, so they have no instantaneous rows.
- **Averaging:** F1-score, AUC, precision and recall are averaged over the runs with a non-empty true graph; `–` marks a cell with no such run.
- **Runtime:** in the tables it is given per fit in milliseconds. In `summary.csv` it is given in seconds (`Runtime_mean`).
- **Network graphs:** the per-run network plots of the estimated graphs (about 2.7 GB) are not included because of their size. They can be regenerated with the benchmark scripts `causal_benchmark_var2_<density>_<N>.py`.
