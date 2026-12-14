# ============================================================
# demo_hoyer2008_var.py
# Small end-to-end test of LatentVARLiNGAMHoyer2008 (lvlingam_hoyer2008.py) on the thesis DGP.
#
#   python demo_hoyer2008_var.py --n 3 --T 2000 --latent 1 --seed 42
#
# Fits the original lvLiNGAM estimator (paper settings) on VAR(2) data from
# synthetic_data.py, together with the PyTorch Latent VAR-LiNGAM and VAR-LiNGAM of the
# benchmark, and scores all three with the benchmark's own threshold and metrics.
# ============================================================
import argparse
import importlib.util
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lvlingam_hoyer2008 as H  # noqa: E402

BENCH_FILE = "causal_benchmark_var2_0.10_10_cocala.py"


def load_bench():
    spec = importlib.util.spec_from_file_location("thesis_bench", os.path.join(HERE, BENCH_FILE))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["thesis_bench"] = mod
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--T", type=int, default=2000)
    ap.add_argument("--latent", type=int, default=1)
    ap.add_argument("--density", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-hidden", type=int, default=1)
    ap.add_argument("--iterations", type=int, default=5000)
    args = ap.parse_args()

    bench = load_bench()
    bench.N_OBSERVED = args.n
    bench.DENSITY = args.density
    bench.INST_DENSITY = args.density
    bench.LATENT_N_HIDDEN = max(args.max_hidden, 1)

    X, _, _, truths = bench.generate_dataset(args.T, args.latent, args.seed)
    algos = {
        "Hoyer et al. (2008), exact": H.LatentVARLiNGAMHoyer2008(
            lags=bench.TRUE_LAGS, seed=args.seed, max_hidden=args.max_hidden, n_iterations=args.iterations),
        "Latent VAR-LiNGAM (PyTorch)": bench.LatentVARLiNGAMWrapper(seed=args.seed),
        "VAR-LiNGAM": bench.VARLiNGAMWrapper(args.seed),
    }
    keys = {"Lag-1": "lag1", "Lag-2": "lag2", "Instantaneous": "inst"}
    print(f"N={args.n} T={args.T} L={args.latent} seed={args.seed}")
    for g, tg in truths.items():
        print(f"  true {g:13s} edges: {int(tg.sum())}")
    for name, algo in algos.items():
        bench.set_seed(args.seed)
        t = time.perf_counter()
        out = algo.fit_predict(X)
        rt = time.perf_counter() - t
        extra = ""
        if "n_models" in out:
            extra = f"  [models={out['n_models']}, hidden chosen={out['n_hidden_selected']}, P(zeros)={out['probability']:.3f}]"
        print(f"{name}: {rt:.1f} s{extra}")
        for g, tg in truths.items():
            pg = bench.adaptive_threshold_graph(out[keys[g]], 0.10, 0.15)
            m = bench.calculate_metrics(tg, pg, scores=np.abs(out[keys[g]]))
            print(f"    {g:13s} SHD={m['SHD']:3d}  P={m['Precision']:.2f}  R={m['Recall']:.2f}  F1={m['F1']:.2f}")
        if "n_models" in out:
            print("    B_0 (Hoyer):\n", np.round(out["inst"], 2))
    print("    true B_0 support:\n", truths["Instantaneous"].astype(int))


if __name__ == "__main__":
    main()
