"""Geminio (Shan et al., ICCV 2025) adapted to our FedKD ViT-S student -- self-contained runner.

Threat model: a MALICIOUS server that crafts the classifier head it distributes so the uploaded gradient
is dominated by samples matching a natural-language query (e.g. "a person using a phone while driving"),
then reconstructs that targeted sample by gradient inversion. Unlike Scale-MIA's analytic linear leakage,
Geminio's novelty is the VLM-guided *targeting*: a pretrained CLIP scores each sample against the query,
and the head is trained so query-matching samples keep large gradients while the rest are suppressed.

This runner keeps Geminio's contribution faithfully (the CLIP-weighted head-crafting loss, Eq. in the
paper: minimise mean( normalised_CE * (1 - prob_match) )) and pairs it with a self-written gradient-
matching inversion (Geiping et al. "Inverting Gradients": cosine-similarity on the gradient + total-
variation prior), rather than the paper's heavy HFGradInv/breaching stack. That makes the whole thing run
on one Kaggle GPU and lets us sweep the same client-side DP defence used everywhere else in this repo.

Student under attack: timm vit_small_patch16_224 backbone (the real model the server owns) + a crafted
3-layer clf head (384 -> 256 -> 64 -> num_classes), matching Geminio's GeminioViT* head. DP (clip+noise)
is applied over the WHOLE student update, exactly as in scalemia_run.py / fedkd.py, so sigma is comparable
across both attacks and the GradInversion baseline.

Pipeline: craft head on a PUBLIC aux split (CLIP guidance) -> victim client computes its update on a
private batch (optionally clipped+noised) -> server inverts to reconstruct the targeted sample -> score
PSNR of the targeted sample vs the batch, across sigma.
"""
import argparse
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))  # repo root for data/, dp.py


# --------------------------------------------------------------------------------------------------
# Student: real ViT-S backbone (server-owned) + crafted 3-layer clf head (the malicious part).
# --------------------------------------------------------------------------------------------------
class Student(nn.Module):
    def __init__(self, num_classes, device):
        super().__init__()
        import timm
        from timm.layers import set_fused_attn
        set_fused_attn(False)  # eager attention: gradient inversion needs double-backward through attn
        self.backbone = timm.create_model("vit_small_patch16_224", pretrained=True, num_classes=0)
        self.clf = nn.Sequential(nn.Linear(384, 256), nn.ReLU(), nn.Linear(256, 64), nn.ReLU(),
                                 nn.Linear(64, num_classes))
        self.to(device)

    def features(self, x):
        if x.shape[-1] != 224:  # CIFAR 32px -> ViT needs 224
            x = F.interpolate(x, 224, mode="bilinear", align_corners=False)
        return self.backbone.forward_head(self.backbone.forward_features(x), pre_logits=True)

    def forward(self, x):
        return self.clf(self.features(x))


# --------------------------------------------------------------------------------------------------
# CLIP guidance (Geminio's VLM). Text query embedding + image embeddings, both L2-normalised.
# --------------------------------------------------------------------------------------------------
_CLIP = {}


def _clip(device, name="openai/clip-vit-base-patch32"):
    if "m" not in _CLIP:
        from transformers import CLIPModel, CLIPProcessor
        _CLIP["m"] = CLIPModel.from_pretrained(name).to(device).eval()
        _CLIP["p"] = CLIPProcessor.from_pretrained(name)
    return _CLIP["m"], _CLIP["p"]


@torch.no_grad()
def clip_text(query, device):
    # Use the text_model + text_projection directly: get_text_features() returns a ModelOutput (not a
    # tensor) on newer transformers, so the explicit path is version-stable and matches the image path.
    m, p = _clip(device)
    ids = p(text=query, return_tensors="pt").input_ids.to(device)
    t = m.text_projection(m.text_model(input_ids=ids).pooler_output)
    return (t / t.norm(dim=-1, keepdim=True)).detach()


@torch.no_grad()
def clip_images(x, device):
    """x: (B,3,H,W) in [0,1]. CLIP expects its own 224 + normalisation."""
    m, _ = _clip(device)
    mean = torch.tensor([0.4815, 0.4578, 0.4082], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.2686, 0.2613, 0.2758], device=device).view(1, 3, 1, 1)
    xr = F.interpolate(x, 224, mode="bilinear", align_corners=False) if x.shape[-1] != 224 else x
    e = m.visual_projection(m.vision_model(pixel_values=(xr - mean) / std).pooler_output)
    return (e / e.norm(dim=-1, keepdim=True)).detach()


# --------------------------------------------------------------------------------------------------
# Phase A: craft the clf head so the query-matching samples dominate the gradient (Geminio Eq.).
# --------------------------------------------------------------------------------------------------
def craft_head(student, imgs_of, idx_pool, img_embeds, query_embed, nc, labels, epochs, batch, lr, device, rng):
    opt = torch.optim.Adam(student.clf.parameters(), lr=lr)
    eps = 1e-8
    for ep in range(epochs):
        order = rng.permutation(idx_pool)
        losses = []
        for s in range(0, len(order) - batch, batch):
            sel = order[s:s + batch]
            x = imgs_of(sel)
            y = torch.as_tensor(labels[sel], device=device)
            # prob a sample matches the query (softmax over the batch, temperature 100 as in Geminio)
            probs = torch.softmax((img_embeds[sel].to(device) @ query_embed.t()).squeeze(-1) * 100, dim=0)
            per = F.cross_entropy(student(x), y, reduction="none") + eps
            per = per / per.sum()
            loss = torch.mean(per * (1 - probs))  # keep matching samples' loss high -> their grad survives
            opt.zero_grad(); loss.backward(); opt.step()
            losses.append(loss.item())
        print(f"  craft epoch {ep} loss {np.mean(losses):.5f}", flush=True)
    student.clf.eval()
    return student


# --------------------------------------------------------------------------------------------------
# Victim update (full student grad) + client-side DP over the whole flat update (as in fedkd.py).
# --------------------------------------------------------------------------------------------------
def victim_update(student, x, y, clip, sigma, generator):
    from dp import clip_and_noise
    params = [p for p in student.parameters() if p.requires_grad]
    loss = F.cross_entropy(student(x), y)
    grads = torch.autograd.grad(loss, params, allow_unused=True)
    upd = {j: (g.detach() if g is not None else torch.zeros_like(params[j])) for j, g in enumerate(grads)}
    priv, _ = clip_and_noise(upd, clip, sigma, generator)
    return [priv[j].to(x.device) for j in range(len(params))], params


# --------------------------------------------------------------------------------------------------
# Phase B: gradient-matching inversion (Geiping et al.). Reconstruct the batch that produced `target`.
# --------------------------------------------------------------------------------------------------
def total_variation(x):
    return (x[:, :, 1:, :] - x[:, :, :-1, :]).abs().mean() + (x[:, :, :, 1:] - x[:, :, :, :-1]).abs().mean()


def invert(student, target_grads, match_params, y, out_hw, iters, tv, lr, device, seed):
    """Reconstruct the victim batch by matching the gradient w.r.t. `match_params` (the crafted clf head,
    where Geminio concentrates the targeted sample's signal) via cosine similarity + a TV image prior."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.rand(len(y), 3, out_hw, out_hw, generator=g).to(device).requires_grad_(True)
    opt = torch.optim.Adam([x], lr=lr)
    flat_t = torch.cat([t.reshape(-1) for t in target_grads])
    for it in range(iters):
        opt.zero_grad()
        loss = F.cross_entropy(student(x), y)
        gr = torch.autograd.grad(loss, match_params, create_graph=True, allow_unused=True)
        gr = [h if h is not None else torch.zeros_like(p) for h, p in zip(gr, match_params)]
        flat_r = torch.cat([h.reshape(-1) for h in gr])
        rec = 1 - F.cosine_similarity(flat_r, flat_t, dim=0) + tv * total_variation(x)
        rec.backward()
        opt.step()
        with torch.no_grad():
            x.clamp_(0, 1)
        if it % max(iters // 8, 1) == 0:
            print(f"    invert {it}/{iters} match {1 - (rec.item() - tv * total_variation(x).item()):.4f}", flush=True)
    return x.detach()


def psnr(a, b):
    mse = F.mse_loss(a, b).item()
    return 10 * np.log10(1.0 / mse) if mse > 0 else 99.0


def main(a):
    from data import load_cache, num_classes, prepare_cache
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    prepare_cache(a.data_root, a.cache_dir)
    images, meta = load_cache(a.cache_dir)
    nc = num_classes(a.cache_dir)
    labels = meta.label.values
    out_hw = 32 if a.dataset == "cifar100" else 224
    rng = np.random.default_rng(a.seed)

    def imgs_of(idx):
        x = torch.from_numpy(np.stack([np.array(images[i]) for i in idx])).permute(0, 3, 1, 2).float() / 255
        return x.to(device)

    student = Student(nc, device)
    for p in student.backbone.parameters():
        p.requires_grad_(True)  # whole student is trainable/uploaded (DP covers it)

    # public aux split for head-crafting; victims are disjoint
    perm = rng.permutation(len(labels))
    pool, victims = perm[: a.aux_size], perm[a.aux_size:]

    print(f"CLIP embeds for {len(pool)} aux images; query = {a.query!r}", flush=True)
    query_embed = clip_text(a.query, device)
    img_embeds = torch.zeros(len(labels), query_embed.shape[-1])
    for s in range(0, len(pool), 256):
        sel = pool[s:s + 256]
        img_embeds[sel] = clip_images(imgs_of(sel), device).cpu()

    print(f"crafting head: {a.craft_epochs} epochs on {len(pool)} aux imgs", flush=True)
    craft_head(student, imgs_of, pool, img_embeds, query_embed, nc, labels,
               a.craft_epochs, a.craft_batch, a.craft_lr, device, rng)

    sigmas = [float(s) for s in a.sigmas.split(",")]
    import json
    results = {"dataset": a.dataset, "query": a.query, "batch": a.batch, "clip": a.clip, "by_sigma": {}}
    grids = {}
    for sigma in sigmas:
        tgt_psnr, oth_psnr = [], []
        for t in range(a.trials):
            vidx = rng.choice(victims, size=a.batch, replace=False)
            # the targeted sample = the victim image most similar to the query
            sims = (img_embeds[vidx].to(device) @ query_embed.t()).squeeze(-1)
            if img_embeds[vidx].abs().sum() == 0:  # victim embeds not precomputed -> compute now
                sims = (clip_images(imgs_of(vidx), device) @ query_embed.t()).squeeze(-1)
            tgt_local = int(sims.argmax())
            xb = imgs_of(vidx)
            y = torch.as_tensor(labels[vidx], device=device)
            grads, params = victim_update(student, xb, y, a.clip, sigma,
                                          torch.Generator().manual_seed(a.seed + t))
            n_clf = len(list(student.clf.parameters()))  # invert on the crafted head gradients only
            xrec = invert(student, grads[-n_clf:], params[-n_clf:], y, out_hw, a.iters, a.tv, a.inv_lr,
                          device, a.seed + t)
            # recovery is unordered; best-match each recon to the true batch
            for i in range(a.batch):
                best = max(psnr(xrec[i], xb[j]) for j in range(a.batch))
                (tgt_psnr if i == tgt_local else oth_psnr).append(best)
            if t == 0:
                grids[sigma] = (xb.cpu(), xrec.cpu(), tgt_local)
        results["by_sigma"][str(sigma)] = {"target_psnr": float(np.mean(tgt_psnr)),
                                            "other_psnr": float(np.mean(oth_psnr))}
        print(f"  sigma={sigma:<7} target PSNR {np.mean(tgt_psnr):5.2f} dB  others {np.mean(oth_psnr):5.2f} dB",
              flush=True)

    if a.out_dir:
        os.makedirs(a.out_dir, exist_ok=True)
        with open(os.path.join(a.out_dir, f"geminio_{a.dataset}.json"), "w") as f:
            json.dump(results, f, indent=2)
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            keys = sorted(grids)
            n = min(a.batch, 8)
            fig, axes = plt.subplots(1 + len(keys), n, figsize=(n * 1.2, (1 + len(keys)) * 1.3))
            xb0, _, tgt0 = grids[keys[0]]
            for i in range(n):
                axes[0][i].imshow(xb0[i].permute(1, 2, 0).numpy()); axes[0][i].axis("off")
                if i == tgt0:
                    axes[0][i].set_title("target", fontsize=8, color="red")
            for r, k in enumerate(keys, 1):
                _, xr, _ = grids[k]
                for i in range(n):
                    axes[r][i].imshow(xr[i].permute(1, 2, 0).numpy().clip(0, 1)); axes[r][i].axis("off")
                axes[r][0].set_ylabel(f"σ={k}", rotation=0, ha="right", fontsize=8)
            fig.suptitle(f"Geminio (malicious server) vs our ViT-S — {a.dataset} — {a.query!r}")
            fig.tight_layout()
            fig.savefig(os.path.join(a.out_dir, f"geminio_{a.dataset}.png"), dpi=110)
            print("saved grid + json to", a.out_dir, flush=True)
        except Exception as e:
            print("grid save skipped:", e, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", required=True)
    p.add_argument("--cache_dir", default="cache")
    p.add_argument("--dataset", choices=["cifar100", "statefarm"], default="cifar100")
    p.add_argument("--query", default="a person using a phone")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--trials", type=int, default=5)
    p.add_argument("--sigmas", default="0,1e-4,1e-3,1e-2")
    p.add_argument("--clip", type=float, default=4.0)
    p.add_argument("--aux_size", type=int, default=4000)
    p.add_argument("--craft_epochs", type=int, default=5)
    p.add_argument("--craft_batch", type=int, default=32)
    p.add_argument("--craft_lr", type=float, default=1e-3)
    p.add_argument("--iters", type=int, default=3000)
    p.add_argument("--tv", type=float, default=1e-2)
    p.add_argument("--inv_lr", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out_dir", default="")
    main(p.parse_args())
