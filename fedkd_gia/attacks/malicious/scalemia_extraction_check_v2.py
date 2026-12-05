"""Scale-MIA stage-1 check v2: sign-agnostic / sign-fixed / numerator-only cosine, chance level, per-sample SNR.
Usage: python scalemia_extraction_check_v2.py <this dir> <cifar-100-python dir>
"""
import os, sys, pickle
import numpy as np, torch, torch.nn.functional as F
REPO_MAL, CIFAR = sys.argv[1], sys.argv[2]
sys.path.insert(0, REPO_MAL); sys.path.insert(0, os.path.dirname(os.path.dirname(REPO_MAL)))
import scalemia_run as sr
from scalemia_vit import LeakageHead, fit_thresholds
from dp import clip_and_noise, flat_norm
torch.manual_seed(0); rng = np.random.default_rng(0)
def load(s):
    d = pickle.load(open(os.path.join(CIFAR, s), "rb"), encoding="latin1"); return d["data"].reshape(-1,3,32,32), np.array(d["fine_labels"])
trx,_ = load("train"); tex, tey = load("test"); tox = lambda a: torch.from_numpy(a).float()/255
enc = sr.build_encoder(100, "cpu")
aux = torch.cat([sr.encode(enc, tox(trx[s:s+100])) for s in range(0,1000,100)])
thr = fit_thresholds(aux.mean(1).numpy(), 512); zbar = aux.mean(0)
# chance level: cosine between latents of DIFFERENT images
A = F.normalize(aux[:300], dim=1); C = A @ A.t(); off = C[~torch.eye(300, dtype=bool)]
print(f"CHANCE: cos between different images' latents = {off.mean():.3f} (sd {off.std():.3f}); cos(z, aux mean) = {F.cosine_similarity(aux, zbar[None]).mean():.3f}")
B, K, clip = 16, 512, 2.0
print("sigma   | cos(z_rec,z)  |cos|   sign-fixed | numerator-only cos | signal/noise (bias, weight-row) | pre-clip norm")
for sigma in [0.0, 1e-5, 3e-5, 1e-4, 1e-3, 1e-2]:
    R = {k: [] for k in ["cos","abs","fix","num","snrb","snrw","norm"]}
    for t in range(3):
        idx = rng.choice(len(tey), B, replace=False); x, y = tox(tex[idx]), torch.as_tensor(tey[idx])
        head = LeakageHead(384, 100, K).craft(thr); zt = sr.encode(enc, x)
        params = list(enc.parameters()) + list(head.parameters()); iw = len(list(enc.parameters()))
        g = torch.autograd.grad(F.cross_entropy(head(sr._features(enc, x)), y), params, allow_unused=True)
        upd = {j: (a.detach() if a is not None else torch.zeros_like(params[j])) for j, a in enumerate(g)}
        R["norm"].append(flat_norm(upd))
        clean, _ = clip_and_noise(upd, clip, 0.0)
        priv, _ = clip_and_noise(upd, clip, sigma, torch.Generator().manual_seed(t))
        rank = np.array([K - 1 - int((head.fc1(zt)[i] < 0).sum()) for i in range(B)])
        for i in range(B):
            k = int(rank[i])
            def rows(u):
                W, b = u[iw], u[iw+1]
                return (W[k]-W[k+1], b[k]-b[k+1]) if k < K-1 else (W[k], b[k])
            (dWc, dbc), (dW, db) = rows(clean), rows(priv)
            zr = dW / (db + 1e-12)
            c = F.cosine_similarity(zr, zt[i], dim=0).item()
            R["cos"].append(c); R["abs"].append(abs(c))
            s = 1.0 if F.cosine_similarity(zr, zbar, dim=0) >= 0 else -1.0   # attacker fixes sign w/o z_true
            R["fix"].append(F.cosine_similarity(s*zr, zt[i], dim=0).item())
            R["num"].append(abs(F.cosine_similarity(dW, zt[i], dim=0).item()))
            R["snrb"].append(abs(dbc.item()) / (sigma*clip*np.sqrt(2) + 1e-30))
            R["snrw"].append(dWc.norm().item() / (sigma*clip*np.sqrt(2*384) + 1e-30))
    m = {k: np.mean(v) for k, v in R.items()}
    print(f"{sigma:<7g} | {m['cos']:9.3f}  {m['abs']:6.3f}  {m['fix']:8.3f}  | {m['num']:12.3f}       | {m['snrb']:9.3g}  {m['snrw']:9.3g}        | {m['norm']:.3f}", flush=True)
