"""Scale-MIA stage-1 check: quality of latent extraction (cos(z_rec, z_true)) vs DP noise, no decoder.
Usage: python scalemia_extraction_check.py <this dir> <cifar-100-python dir>
"""
import os, sys, pickle, time
import numpy as np, torch, torch.nn.functional as F
REPO_MAL = sys.argv[1]; CIFAR = sys.argv[2]
sys.path.insert(0, REPO_MAL)
import scalemia_run as sr
from scalemia_vit import LeakageHead, fit_thresholds, recover_latents
torch.manual_seed(0); rng = np.random.default_rng(0)
def load(split):
    d = pickle.load(open(os.path.join(CIFAR, split), "rb"), encoding="latin1")
    return d["data"].reshape(-1, 3, 32, 32), np.array(d["fine_labels"])
tr_x, _ = load("train"); te_x, te_y = load("test")
tox = lambda a: torch.from_numpy(a).float() / 255
enc = sr.build_encoder(100, "cpu")
t0 = time.time()
zs = [sr.encode(enc, tox(tr_x[s:s+100])).mean(1) for s in range(0, 1000, 100)]
thr = fit_thresholds(torch.cat(zs).numpy(), 512)
print(f"thresholds from 1000 aux images ({time.time()-t0:.0f}s)", flush=True)
B, K, clip = 16, 512, 2.0
print("sigma    | oracle bins: mean cos  frac cos>0.9 | realistic bins: mean cos  frac>0.9 | fc1 share of update norm")
for sigma in [0.0, 1e-4, 1e-3, 1e-2]:
    oc, rc, share = [], [], []
    for t in range(3):
        idx = rng.choice(len(te_y), B, replace=False)
        x, y = tox(te_x[idx]), torch.as_tensor(te_y[idx])
        head = LeakageHead(384, 100, K).craft(thr)
        zt = sr.encode(enc, x)
        # fc1's share of the clean update norm (what the clip budget gives the attacker)
        params = list(enc.parameters()) + list(head.parameters()); iw = len(list(enc.parameters()))
        g = torch.autograd.grad(F.cross_entropy(head(sr._features(enc, x)), y), params, allow_unused=True)
        tot = sum(float((a**2).sum()) for a in g if a is not None)
        share.append((float((g[iw]**2).sum()) + float((g[iw+1]**2).sum())) / tot)
        gW, gB = sr.leak_update(enc, head, x, y, "fedsgd", 1, 0.01, clip, sigma, torch.Generator().manual_seed(t))
        # oracle (as in scalemia_run): bins from true latents, outputs ordered by descending rank
        rank = np.array([K - 1 - int((head.fc1(zt)[i] < 0).sum()) for i in range(B)])
        zr = recover_latents(gW, gB, rank, B); order = np.argsort(rank)
        for i in range(B):
            oc.append(F.cosine_similarity(zr[i], zt[order[B-1-i]], dim=0).item())
        # realistic: attacker locates fired bins from the (noisy) bias gradient alone
        diff = torch.cat([gB[:-1] - gB[1:], gB[-1:]]).abs()
        bins = torch.topk(diff, B).indices.numpy()
        zr2 = recover_latents(gW, gB, bins, B)
        for i in range(B):
            rc.append(max(F.cosine_similarity(zr2[i], zt[j], dim=0).item() for j in range(B)))
    oc, rc = np.array(oc), np.array(rc)
    print(f"{sigma:<8g} | {oc.mean():8.3f}        {np.mean(oc>0.9):5.2f}      | {rc.mean():8.3f}        {np.mean(rc>0.9):5.2f}   | {np.mean(share):.2e}", flush=True)
