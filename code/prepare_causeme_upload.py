# ============================================================
# prepare_causeme_upload.py
# Copies the CauseMe result files from <src>/<model>/<algorithm>/ (src = causeme_results for VAR-Lasso,
# causeme_results_pscore for the LiNGAM methods) into one upload
# folder per method (causeme_upload/<method>/) and writes the registered method hash into
# every file. The scores, p-values and lags are not changed.
#
#   python prepare_causeme_upload.py
# ============================================================

import bz2
import glob
import json
import os

from run_causeme_linear_var import ALGO_SLUG, METHOD_SHA

# VAR-Lasso keeps its coefficient scores from the first run; the LiNGAM methods use the
# rerun with p-value scores.
SRC = {"VAR-Lasso": "causeme_results", "VAR-LiNGAM": "causeme_results_pscore",
       "Latent VAR-LiNGAM": "causeme_results_pscore"}
DST = "causeme_upload"
FOLDER = {"VAR-Lasso": "VAR-Lasso", "VAR-LiNGAM": "VAR-LiNGAM", "Latent VAR-LiNGAM": "Latent-VAR-LiNGAM"}


def main():
    for algo, slug in ALGO_SLUG.items():
        sha = METHOD_SHA[algo]
        if not sha:
            raise SystemExit(f"No method hash for {algo} in METHOD_SHA (run_causeme_linear_var.py).")
        out_dir = os.path.join(DST, FOLDER[algo])
        os.makedirs(out_dir, exist_ok=True)
        files = sorted(glob.glob(os.path.join(SRC[algo], "*", slug, "*.json.bz2")))
        for path in files:
            with bz2.open(path, "rb") as fh:
                result = json.loads(fh.read())
            result["method_sha"] = sha
            with bz2.BZ2File(os.path.join(out_dir, os.path.basename(path)), "w") as fh:
                fh.write(json.dumps(result).encode("latin1"))
        print(f"{FOLDER[algo]:18s} {len(files):3d} files -> {out_dir}  (sha {sha})")


if __name__ == "__main__":
    main()
