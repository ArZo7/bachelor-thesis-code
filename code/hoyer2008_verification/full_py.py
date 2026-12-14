import sys, numpy as np, scipy.io as sio, time
sys.path.insert(0, ".."); import lvlingam_hoyer2008 as H
inj = sio.loadmat("./inj.mat"); d = sio.loadmat("./gen.mat")
queue = [H.IFModel(inj[f"A_{i}_{j}"], inj[f"M_{i}_{j}"], inj[f"V_{i}_{j}"], inj[f"W_{i}_{j}"], 0.01) for i in range(2) for j in range(5)]
boots = [inj[f"I_{b}"].ravel().astype(int) - 1 for b in range(10)]
H.init_candidate = lambda rng, No, Nh, K, lam: queue.pop(0)
H.bootstrap_indices = lambda rng, T: boots.pop(0)
t = time.time()
models, prob, info = H.estimate_network(d["data"], max_hidden=1, n_iterations=5000)
print("time", round(time.time() - t), "s")
np.savez("./full_py.npz", nh=info["n_hidden_selected"], nmodels=len(models), probability=prob,
         A1=info["A_set"][0], A10=info["A_set"][9], B1=models[0]["B"] if models else np.zeros(0), e1=models[0]["e"] if models else np.zeros(0))
