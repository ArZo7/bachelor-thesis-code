"""Check that cocala.py reproduces the CoCaLa reference code (tidybench).

Run:  python verify_against_reference.py /path/to/tidybench      (default: ../tidybench)

tidybench: https://github.com/sweichwald/tidybench. The SELVAR check also needs its compiled
Fortran extension (tidybench/selvarF); it is skipped with a message if that is not built.

Both sides draw their random numbers from the same seed: tidybench uses the global
np.random state, cocala.CoCaLa a np.random.RandomState(random_state) with the same stream.
"""
import sys

import numpy as np

sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else "../tidybench")
import tidybench as ref  # noqa: E402

from cocala import CoCaLa  # noqa: E402

SEED = 7


def simulate(T=400, d=5, seed=0):
    """Small VAR(2) with Laplace noise."""
    rs = np.random.RandomState(seed)
    A1 = (rs.rand(d, d) < 0.3) * rs.uniform(0.2, 0.5, (d, d)) * rs.choice([-1, 1], (d, d))
    A2 = (rs.rand(d, d) < 0.2) * rs.uniform(0.1, 0.3, (d, d)) * rs.choice([-1, 1], (d, d))
    X = np.zeros((T, d))
    for t in range(2, T):
        X[t] = A1 @ X[t - 1] + A2 @ X[t - 2] + rs.laplace(size=d)
    return X


def check(name, a, b, tol=1e-8):
    err = np.max(np.abs(np.asarray(a, dtype=float) - np.asarray(b, dtype=float)))
    print(f"{name:<38s} max|diff| = {err:.2e}  {'OK' if err < tol else 'MISMATCH'}")
    return err < tol


def ours(method, X, lags, **kw):
    """tidybench-oriented score matrix of our implementation: entry (i, j) = link x_i -> x_j."""
    return CoCaLa(method=method, lags=lags, random_state=SEED, **kw).fit(X).tidybench_scores_


X = simulate()
ok = True
for lags in (1, 2):
    # SLARAC (Alg. 1)
    np.random.seed(SEED)
    r = ref.slarac(X.copy(), maxlags=lags, n_subsamples=50)
    ok &= check(f"SLARAC lags={lags}", r, ours("slarac", X, lags, n_subsamples=50))

    # QRBS (Alg. 2). sklearn >= 1.x needs Ridge's alpha as a keyword; patch the reference call.
    from sklearn.linear_model import Ridge
    ref.qrbs.__globals__["Ridge"] = lambda a: Ridge(alpha=a)
    np.random.seed(SEED)
    r = ref.qrbs(X.copy(), lags=lags, n_resamples=60)
    ok &= check(f"QRBS  lags={lags}", r, ours("qrbs", X, lags, n_subsamples=60))

    # LASAR with the reference's literal (coef > 0) selection rule
    np.random.seed(SEED)
    r = ref.lasar(X.copy(), maxlags=lags, n_subsamples=5)
    ok &= check(f"LASAR lags={lags} (positive_only)", r,
                ours("lasar", X, lags, n_subsamples=5, lasar_positive_only=True))

    # SELVAR: compiled Fortran vs the NumPy port in "reference" PRSS mode (deterministic, no seed)
    try:
        from tidybench.selvarF import slvar
    except ImportError:
        print(f"SELVAR lags={lags}: skipped (tidybench's Fortran extension selvarF is not built)")
        continue
    r_scores, r_lags, _info = slvar(X.copy(order="F"), bs=-1, ml=lags, mxitr=-1, trc=0)
    m = CoCaLa(method="selvar", lags=lags, selvar_prss="reference").fit(X)
    ok &= check(f"SELVAR lags={lags} (reference) scores", r_scores, m.tidybench_scores_, 1e-6)
    ok &= check(f"SELVAR lags={lags} (reference) lags", r_lags, m.selvar_lags_.T, 0.5)

print("\nALL MATCH" if ok else "\nSOME MISMATCHES")
sys.exit(0 if ok else 1)
