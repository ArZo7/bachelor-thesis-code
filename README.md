# Empirical Evaluation of VAR Causal Discovery in Time Series

Code and results of the BSc thesis *Empirical Evaluation of VAR Causal Discovery in Time Series* (Arya Zolghadriha, BSc Data Science and Artificial Intelligence, Leiden Institute of Advanced Computer Science (LIACS), Leiden University, 2026). Supervisors: Dr. Saber Salehkaleybar and Gijs van Seeventer.

The thesis compares four linear methods for recovering the causal graph of a vector autoregression (VAR) when some common causes are unobserved:

| Method | Type | Graphs estimated |
|---|---|---|
| VAR-LiNGAM | structural, assumes no hidden confounders (FastICA) | lag-1, lag-2, instantaneous |
| Latent VAR-LiNGAM | structural, overcomplete ICA by Monte Carlo maximum likelihood in PyTorch | lag-1, lag-2, instantaneous |
| VAR-Lasso | predictive, L1-penalized VAR | lag-1, lag-2 |
| CoCaLa (SLARAC) | predictive, bootstrapped least squares VARs (Weichwald et al., 2020) | lag-1, lag-2 |

The evaluation has three parts: a Monte Carlo benchmark on 6,000 synthetic datasets with up to four latent confounders, an external check on the CauseMe platform (linear, non-Gaussian and nonlinear VAR models), and runtime measurements.

## Repository layout

| Path | Contents |
|---|---|
| `code/` | All code used for the thesis (see the table below) |
| `results/` | Every figure and table of the thesis for all 20 network configurations, the per-run results and the CauseMe scores; see [`results/README.md`](results/README.md) |
| `archive/three_algorithm_benchmark/` | An earlier version of the benchmark without SLARAC, kept for reference; not used for the reported results |
| `requirements.txt` | Python dependencies |

### Code and where it is used in the thesis

| File | Purpose | Thesis |
|---|---|---|
| `code/causal_benchmark_var2_<p>_<N>_cocala.py` | Synthetic benchmark for one network configuration (edge density `p`, `N` observed variables): data generation, the four algorithms, thresholding and scoring. The 20 files differ only in `N`, the edge density and, for N = 40, the number of Adam iterations. | Sections 3, 4.1–4.3, 5.2, 5.4 |
| `code/synthetic_data.py` | Data-generating process: structural VAR(2) with an instantaneous DAG, Laplace noise and AR(1) latent confounders | Section 4.1.2 |
| `code/cocala.py` | Python implementation of the CoCaLa methods (SLARAC, QRBS, LASAR, SELVAR) | Section 3.2.2 |
| `code/verify_against_reference.py` | Checks `cocala.py` against the reference code [tidybench](https://github.com/sweichwald/tidybench) | Section 3.2.2 |
| `code/lvlingam_hoyer2008.py` | Python port of the original lvLiNGAM estimator of Hoyer et al. (2008), exact EM algorithm | Section 4.2.2 |
| `code/demo_hoyer2008_var.py` | Single-dataset comparison of the original lvLiNGAM procedure, Latent VAR-LiNGAM and VAR-LiNGAM | Section 4.2.2 |
| `code/hoyer2008_verification/` | Comparison of the Python port with the original Matlab/C code (run in GNU Octave), with logs | Section 4.2.2 |
| `code/run_causeme_linear_var.py` | Runs VAR-LiNGAM, Latent VAR-LiNGAM and VAR-Lasso on CauseMe data and writes the result files for upload | Section 5.3 |
| `code/run_causeme_cocala.py` | Same for CoCaLa (SLARAC) | Section 5.3 |
| `code/prepare_causeme_upload.py` | Packs result files into the format CauseMe accepts | Section 5.3 |
| `code/causeme_code/` | The method code submitted to CauseMe with every result, one folder per method | Section 5.3 |
| `code/make_causeme_tables.py` | CauseMe tables (LaTeX and Markdown) from the scores downloaded from the platform | Tables 13–14 |
| `code/make_main_plots.py` | The four summary figures of the main text | Figures 2–5 |
| `code/make_appendix_f1_auc_plots.py` | F1-score and AUC figures for every configuration | Appendices A–B |

## Installation

The experiments were run with Python 3.11 on the CPU of an Apple-silicon MacBook Pro (M3 Pro, 36 GB RAM).

```bash
git clone https://github.com/ArZo7/bachelor-thesis-code.git
cd bachelor-thesis-code
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Latent VAR-LiNGAM runs on an NVIDIA GPU through CUDA when PyTorch finds one and on the CPU otherwise. All reported runtimes were measured on the CPU.

## Reproducing the results

All scripts are run from the `code/` folder.

### Synthetic benchmark (Section 5.2)

```bash
cd code
python causal_benchmark_var2_0.10_10_cocala.py
```

Each script runs its configuration for T ∈ {100, 250, 5000}, L ∈ {0, …, 4} and R = 20 Monte Carlo runs, and writes `causal_benchmark_results_var2_<p>_<N>_cocala/` with a per-run results CSV, a summary CSV and plots. The seed of every run is `42 + T + 100·L + r`, so each dataset and fit can be reproduced exactly. Fitting all 20 configurations took 3.4 hours on the machine above; N = 40 accounts for most of it.

The results of all 20 configurations are already included in `results/tables/synthetic_benchmark/`.

A rerun reproduces the stored results of VAR-Lasso and SLARAC exactly, because the data generator and both estimators are deterministic given the seed. The results of the two LiNGAM methods can differ slightly with other versions of `lingam` or PyTorch, or on another platform, because FastICA and the Adam optimization are sensitive to floating-point details; use the versions in `requirements.txt` for the closest match.

### Figures

The figure scripts read the benchmark results from `code/causal_benchmark_results_var2_*_cocala/` if you have run the benchmark, and otherwise from the stored results in `results/tables/synthetic_benchmark/`, so they work directly after cloning:

```bash
python make_main_plots.py main_figures ../results/tables/causeme      # Figures 2-5
python make_appendix_f1_auc_plots.py --out figures_f1_auc --png        # Appendices A-B
```

### CauseMe (Section 5.3)

The CauseMe data and ground truth are not included: the data are downloaded from [causeme.uv.es](https://causeme.uv.es) after registration, and the ground truth stays on the platform. To run the methods, register each method on CauseMe, download the experiment zips into folders named after the model (for example `linear-VAR/`, `linear-VAR_dense/`, `nongauss-VAR/`), and run:

```bash
python run_causeme_linear_var.py --skip-existing --sha "Latent VAR-LiNGAM=<hash>" "VAR-LiNGAM=<hash>" "VAR-Lasso=<hash>"
python run_causeme_linear_var.py --data-dirs nonlinear-VAR --n-values 3 5 10 20 --t-values 300 600
python run_causeme_cocala.py --sha <hash>
```

`<hash>` is the method hash that CauseMe assigns at registration; the hashes used for the thesis are not published here. Upload the result files on the CauseMe website, then copy the scores from "My Results" into CSV files to build the tables:

```bash
mkdir -p causeme_scores && cp ../results/tables/causeme/*.csv causeme_scores/
python make_causeme_tables.py
```

### Comparison with the original lvLiNGAM code (Section 4.2.2)

```bash
python demo_hoyer2008_var.py --n 3 --T 2000 --latent 1 --seed 42
```

The original Matlab/C code of Hoyer et al. is not redistributed here. An archived copy is available from the [Internet Archive](https://web.archive.org/web/20240512160958/https://www.cs.helsinki.fi/group/neuroinf/lingam/lvlingam.tar.gz); `code/hoyer2008_verification/README.md` describes how it was run in GNU Octave and compared with the Python port.

## Not included

- CauseMe datasets and ground truth (available only from the platform).
- The per-run network plots of the estimated graphs (about 2.7 GB); they are regenerated by the benchmark scripts.
- The original lvLiNGAM code of Hoyer et al. (see above).

## Use of AI assistance

The estimator of Latent VAR-LiNGAM and parts of the code were developed with the help of the AI assistant Claude (Anthropic). All code was tested, and all reported numbers were computed by these scripts from the stored results. Section 4.2.2 of the thesis states which parts of the method come from the literature, and Section 9 declares the use of AI tools.

## Citation

```
Zolghadriha, A. (2026). Empirical Evaluation of VAR Causal Discovery in Time Series.
BSc thesis, Leiden Institute of Advanced Computer Science (LIACS), Leiden University.
```
