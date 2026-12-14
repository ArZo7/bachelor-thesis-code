# Python side of em_test.m: same data and initial values, EM of lvlingam_hoyer2008.py
import sys, numpy as np, scipy.io as sio
sys.path.insert(0, ".."); import lvlingam_hoyer2008 as H
d = sio.loadmat("gen.mat"); X = d["data"]; X = X - X.mean(axis=1, keepdims=True); Xtr = X[:, :1000]
m0 = H.init_candidate(np.random.default_rng(1), 3, 1, 2, 0.01)
sio.savemat("em_in.mat", dict(X=Xtr, A0=m0.A, M0=m0.means, V0=m0.variances, W0=m0.weights))
out = {}
for it in (10, 50, 5000):
    r = H.learn_if_model(Xtr, m0, it, True)
    out.update({f"A{it}": r.A, f"M{it}": r.means, f"V{it}": r.variances, f"W{it}": r.weights})
out["Aboot"] = H.learn_if_model(X, r, 500, False).A
np.savez("em_py.npz", **out)
# then run em_test.m in Octave and compare em_py.npz with em_oct.mat
