# Random starts and bootstrap samples shared by full_test.m (Octave) and full_py.py (Python)
import sys, numpy as np, scipy.io as sio
sys.path.insert(0, ".."); import lvlingam_hoyer2008 as H
rng = np.random.default_rng(2026); inits = {}
for i in range(2):
    for j in range(5):
        c = H.init_candidate(rng, 3, i, 2, 0.01)
        inits.update({f"A_{i}_{j}": c.A, f"M_{i}_{j}": c.means, f"V_{i}_{j}": c.variances, f"W_{i}_{j}": c.weights})
for b in range(10):
    inits[f"I_{b}"] = (H.bootstrap_indices(rng, 4000) + 1).astype(float)
sio.savemat("inj.mat", inits)
