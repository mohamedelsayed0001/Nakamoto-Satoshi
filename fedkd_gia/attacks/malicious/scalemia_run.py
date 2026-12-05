"""End-to-end Scale-MIA (malicious server) against our FedKD ViT-S student.

Pipeline (server is malicious; it owns the ViT-S backbone and crafts the head it distributes):
  1. encoder = frozen pretrained timm ViT-S; latent = CLS token (pre_logits, 384-d).
  2. decoder: latent -> image, trained offline on PUBLIC data (CIFAR-100 train / State Farm train drivers).
  3. victim client receives the crafted student (real backbone + leakage head) and runs its normal local
     training on a private batch; it uploads the student weight delta (optionally clipped + noised).
  4. server estimates the leakage-head gradient from the delta ( -delta/(local_epochs*lr) ), recovers each
     sample's CLS latent analytically (scalemia_vit.recover_latents), decodes to an image, scores PSNR/SSIM.

Defenses reuse the repo's own dp.clip_and_noise, so results sit directly beside the honest-but-curious
GradInversion numbers. --mode fedsgd uses one exact gradient (Scale-MIA's native setting); --mode fedkd
runs multi-epoch local training with the private teacher (the real deployment), which is the harder case.
"""
import argparse
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))  # repo root for data/, dp.py, models.py, fedkd.py
from scalemia_vit import LeakageHead, fit_thresholds, recover_latents  # noqa: E402


class Decoder(nn.Module):
    """CLS latent (d) -> image (3 x out x out). Deconv stack sized to the native resolution."""

    def __init__(self, d, out_size):
        super().__init__()
        self.out_size = out_size
        self.base = 4
        chans = {32: [256, 128, 64, 32], 224: [512, 256, 128, 64, 32, 16, 8]}[out_size]
        self.proj = nn.Linear(d, chans[0] * self.base * self.base)
        self.c0 = chans[0]
        layers = []
        for i in range(len(chans) - 1):
            layers += [nn.ConvTranspose2d(chans[i], chans[i + 1], 4, stride=2, padding=1), nn.ReLU(inplace=True)]
        layers += [nn.Conv2d(chans[-1], 3, 3, padding=1)]
        self.net = nn.Sequential(*layers)

    def forward(self, z):
        x = self.proj(z).view(-1, self.c0, self.base, self.base)
        return self.net(x)  # 4 * 2^(len-1) == out_size


class DeepDecoder(nn.Module):
    """Stronger decoder in the style of Scale-MIA's Resnetdecoder: two conv-transpose blocks per
    upsampling step with BatchNorm. Same latent->image contract as Decoder (CLS d -> 3 x out x out)."""

    def __init__(self, d, out_size):
        super().__init__()
        self.base = 4
        chans = {32: [256, 128, 64, 32], 224: [512, 256, 128, 64, 32, 16, 8]}[out_size]
        self.c0 = chans[0]
        self.proj = nn.Linear(d, chans[0] * self.base * self.base)
        blocks = []
        for i in range(len(chans) - 1):
            ci, co = chans[i], chans[i + 1]
            blocks += [
                nn.ConvTranspose2d(ci, ci, 3, padding=1), nn.ReLU(inplace=True),      # refine at this res
                nn.Upsample(scale_factor=2, mode="nearest"),
                nn.ConvTranspose2d(ci, co, 3, padding=1), nn.ReLU(inplace=True),
                nn.ConvTranspose2d(co, co, 3, padding=1), nn.ReLU(inplace=True),
                nn.BatchNorm2d(co),
            ]
        blocks += [nn.Conv2d(chans[-1], 3, 3, padding=1)]
        self.net = nn.Sequential(*blocks)

    def forward(self, z):
        x = self.proj(z).view(-1, self.c0, self.base, self.base)
        return self.net(x)


def make_decoder(kind, d, out_size):
    return (DeepDecoder if kind == "deep" else Decoder)(d, out_size)


def build_encoder(num_classes, device):
    import timm
    # Backbone params stay trainable: the real FedKD client trains the whole student, so the uploaded
    # update (and the DP clip+noise over it) covers backbone + head, not the head alone. Decoder training
    # and threshold fitting call encode() under no_grad, so there is no graph/overhead there.
    # num_classes=0 -> no built-in classifier: the crafted student is backbone + our LeakageHead, so
    # timm's own head must not be part of the uploaded update. pre_logits CLS features are unaffected.
    enc = timm.create_model("vit_small_patch16_224", pretrained=True, num_classes=0).to(device).eval()
    return enc


def _features(enc, x):
    if x.shape[-1] != 224:  # ViT patch-embed needs 224px; CIFAR (32px) is upsampled here
        x = F.interpolate(x, 224, mode="bilinear", align_corners=False)
    return enc.forward_head(enc.forward_features(x), pre_logits=True)  # (B, 384) CLS


@torch.no_grad()
def encode(enc, x):
    return _features(enc, x)


def train_decoder(enc, dec, images_iter, steps, lr, device):
    opt = torch.optim.Adam(dec.parameters(), lr=lr)
    dec.train()
    for i, x in zip(range(steps), images_iter):
        x = x.to(device)
        z = encode(enc, x)  # encode upsamples to 224 internally
        out = dec(z)
        out = F.interpolate(out, x.shape[-1], mode="bilinear", align_corners=False) if out.shape[-1] != x.shape[-1] else out
        loss = F.mse_loss(out, x)
        opt.zero_grad(); loss.backward(); opt.step()
        if i % max(steps // 10, 1) == 0:
            print(f"  decoder step {i}/{steps} mse {loss.item():.4f}", flush=True)
    dec.eval()
    return dec


def train_decoder_epochs(enc, dec, to_x, pool, epochs, batch, lr, device):
    """Encode the aux pool once (frozen ViT-S), then train the decoder for `epochs` passes on the cached
    (latent, image) pairs. Caching makes many-epoch training cheap, so we can match Scale-MIA's ~350-epoch
    budget instead of the few-thousand-step budget of train_decoder."""
    lat, imgs = [], []
    for s in range(0, len(pool), 256):
        xb = to_x(pool[s:s + 256])
        lat.append(encode(enc, xb).cpu()); imgs.append(xb.cpu())
    lat = torch.cat(lat); imgs = torch.cat(imgs)
    print(f"  cached {len(pool)} latents {tuple(lat.shape)} for {epochs}-epoch decoder training", flush=True)
    opt = torch.optim.Adam(dec.parameters(), lr=lr, weight_decay=1e-5)
    g = torch.Generator().manual_seed(0)
    dec.train()
    for ep in range(epochs):
        order = torch.randperm(len(pool), generator=g)
        tot = 0.0
        for s in range(0, len(pool) - batch + 1, batch):
            sel = order[s:s + batch]
            z, x = lat[sel].to(device), imgs[sel].to(device)
            out = dec(z)
            out = F.interpolate(out, x.shape[-1], mode="bilinear", align_corners=False) if out.shape[-1] != x.shape[-1] else out
            loss = F.mse_loss(out, x)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item()
        if ep % max(epochs // 10, 1) == 0 or ep == epochs - 1:
            print(f"  decoder epoch {ep}/{epochs} mse {tot / max(1, len(pool) // batch):.4f}", flush=True)
    dec.eval()
    return dec


def leak_update(enc, head, x, y, mode, local_epochs, lr, clip, sigma, generator):
    """Estimate the fc1 weight/bias gradient the malicious server reads, AFTER the client applies DP.

    Faithful to the real pipeline (fedkd.py): the client's whole student update (backbone + head) is one
    flat vector, clipped to L2 <= clip and given N(0,(sigma*clip)^2) noise per coordinate; the server then
    reads fc1 out of that privatized update. Clipping is scale-invariant for Scale-MIA recovery (ratios
    cancel), so it is the noise *relative to fc1's share of the clip budget* that degrades reconstruction --
    which is why privatizing the full ~22M-param update, not fc1 alone, is what makes sigma comparable to
    the GradInversion sweep. Returns (gW, gB) as CPU tensors."""
    from dp import clip_and_noise
    params = list(enc.parameters()) + list(head.parameters())
    iw = len(list(enc.parameters()))  # head order: fc1.weight, fc1.bias, fc2.*, fc3.*
    if mode == "fedsgd":
        loss = F.cross_entropy(head(_features(enc, x)), y)
        grads = torch.autograd.grad(loss, params, allow_unused=True)
        upd = {j: (g.detach() if g is not None else torch.zeros_like(params[j])) for j, g in enumerate(grads)}
        priv, _ = clip_and_noise(upd, clip, sigma, generator)
        return priv[iw].cpu(), priv[iw + 1].cpu()
    # fedkd/fedavg multi-step: client trains the whole student; server estimates grad from the delta.
    before = [p.detach().clone() for p in params]
    opt = torch.optim.SGD(params, lr=lr)
    head.train()
    for _ in range(local_epochs):
        opt.zero_grad()
        F.cross_entropy(head(_features(enc, x)), y).backward()
        opt.step()
    head.eval()
    delta = {j: (params[j].detach() - before[j]) for j in range(len(params))}
    with torch.no_grad():  # restore the student so the next trial starts from the clean backbone
        for p, b in zip(params, before):
            p.copy_(b)
    priv, _ = clip_and_noise(delta, clip, sigma, generator)
    return (-priv[iw] / (local_epochs * lr)).cpu(), (-priv[iw + 1] / (local_epochs * lr)).cpu()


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
    out_size = 32 if a.dataset == "cifar100" else 224
    rng = np.random.default_rng(a.seed)

    def to_x(idx):
        x = torch.from_numpy(np.stack([np.array(images[i]) for i in idx])).permute(0, 3, 1, 2).float() / 255
        return x.to(device)

    enc = build_encoder(nc, device)
    dec = make_decoder(a.decoder, 384, out_size).to(device)
    nparam = sum(p.numel() for p in dec.parameters())

    # Decoder training on public auxiliary images (disjoint pool).
    perm = rng.permutation(len(labels))
    pool, victims = perm[: a.aux_size], perm[a.aux_size:]  # victims never seen by the decoder

    if a.dec_epochs > 0:
        print(f"training {a.decoder} decoder ({nparam/1e6:.2f}M params): {a.dec_epochs} epochs on "
              f"{len(pool)} aux images ({a.dataset}, {out_size}px)", flush=True)
        train_decoder_epochs(enc, dec, to_x, pool, a.dec_epochs, a.dec_batch, a.dec_lr, device)
    else:
        def batches():
            while True:
                sel = rng.choice(pool, a.dec_batch, replace=False)
                yield to_x(sel)
        print(f"training {a.decoder} decoder ({nparam/1e6:.2f}M params): {a.dec_steps} steps on "
              f"{len(pool)} aux images ({a.dataset}, {out_size}px)", flush=True)
        train_decoder(enc, dec, batches(), a.dec_steps, a.dec_lr, device)

    # Thresholds from the aux pool's activation distribution.
    zs = []
    for s in range(0, min(len(pool), 2000), a.dec_batch):
        zs.append(encode(enc, to_x(pool[s:s + a.dec_batch])).mean(1).cpu())
    thr = fit_thresholds(torch.cat(zs).numpy(), a.n_bins)

    sigmas = [float(s) for s in a.sigmas.split(",")]
    print(f"\nattack: mode={a.mode} batch={a.batch} bins={a.n_bins} sigmas={sigmas}", flush=True)
    import json
    results = {"dataset": a.dataset, "mode": a.mode, "batch": a.batch, "n_bins": a.n_bins,
               "local_epochs": a.local_epochs, "clip": a.clip,
               "decoder": a.decoder, "dec_epochs": a.dec_epochs, "dec_steps": a.dec_steps,
               "aux_size": a.aux_size, "decoder_params_m": round(nparam / 1e6, 3), "by_sigma": {}}
    grids = {}
    for sigma in sigmas:
        rec_psnrs, n_hit = [], 0
        for t in range(a.trials):
            # Pick `batch` distinct samples outside the aux pool (any classes). Scale-MIA needs
            # distinct latent activations, not distinct labels; same-class samples are fine and the
            # distinct-bin-rate metric already captures any activation collisions.
            vidx = rng.choice(victims, size=a.batch, replace=False).tolist()
            xb = to_x(vidx)
            head = LeakageHead(384, nc, a.n_bins).craft(thr).to(device)
            y = torch.as_tensor(labels[vidx], device=device)
            ztrue = encode(enc, xb)  # clean CLS latents (for bin ranking; decoder was trained on these)
            # DP (clip + optional noise) is applied inside leak_update over the WHOLE student update,
            # matching the real client; clipping always runs (scale-invariant for recovery), noise only sigma>0.
            gW, gB = leak_update(enc, head, xb, y, a.mode, a.local_epochs, a.lr, a.clip, sigma,
                                 torch.Generator().manual_seed(a.seed + t))
            rank = np.array([a.n_bins - 1 - int((head.fc1(ztrue)[i] < 0).sum()) for i in range(a.batch)])
            n_hit += len(set(rank.tolist()))
            zrec = recover_latents(gW, gB, rank, a.batch).to(device)
            with torch.no_grad():
                imgs = dec(zrec)
                imgs = F.interpolate(imgs, out_size, mode="bilinear", align_corners=False) if imgs.shape[-1] != out_size else imgs
                imgs = imgs.clamp(0, 1)
            # best-match each recovered image to a true image (recovery is unordered)
            for i in range(a.batch):
                rec_psnrs.append(max(psnr(imgs[i], xb[j]) for j in range(a.batch)))
            if t == 0:
                grids[sigma] = (xb.cpu(), imgs.cpu())
        results["by_sigma"][str(sigma)] = {"mean_psnr": float(np.mean(rec_psnrs)),
                                            "distinct_bin_rate": n_hit / (a.trials * a.batch)}
        print(f"  sigma={sigma:<7} mean PSNR {np.mean(rec_psnrs):5.2f} dB  "
              f"distinct-bin rate {n_hit/(a.trials*a.batch):.2f}", flush=True)
    if a.out_dir:
        os.makedirs(a.out_dir, exist_ok=True)
        with open(os.path.join(a.out_dir, f"scalemia_{a.dataset}_{a.mode}.json"), "w") as f:
            json.dump(results, f, indent=2)
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            keys = sorted(grids)
            n = min(a.batch, 8)
            fig, axes = plt.subplots(1 + len(keys), n, figsize=(n * 1.2, (1 + len(keys)) * 1.3))
            for i in range(n):
                axes[0][i].imshow(grids[keys[0]][0][i].permute(1, 2, 0).numpy()); axes[0][i].axis("off")
            axes[0][0].set_ylabel("true", rotation=0, ha="right")
            for r, k in enumerate(keys, 1):
                for i in range(n):
                    axes[r][i].imshow(grids[k][1][i].permute(1, 2, 0).numpy().clip(0, 1)); axes[r][i].axis("off")
                axes[r][0].set_title(f"σ={k}", loc="left", fontsize=8)
            fig.suptitle(f"Scale-MIA (malicious server) vs our ViT-S — {a.dataset}, {a.mode}")
            fig.tight_layout()
            fig.savefig(os.path.join(a.out_dir, f"scalemia_{a.dataset}_{a.mode}.png"), dpi=110)
            print("saved grid + json to", a.out_dir, flush=True)
        except Exception as e:
            print("grid save skipped:", e, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", required=True)
    p.add_argument("--cache_dir", default="cache")
    p.add_argument("--dataset", choices=["cifar100", "statefarm"], default="cifar100")
    p.add_argument("--mode", choices=["fedsgd", "fedkd"], default="fedsgd")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--n_bins", type=int, default=512)
    p.add_argument("--local_epochs", type=int, default=5)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--trials", type=int, default=5)
    p.add_argument("--sigmas", default="0,1e-4,1e-3,1e-2")
    p.add_argument("--clip", type=float, default=4.0)
    p.add_argument("--aux_size", type=int, default=10000)
    p.add_argument("--dec_steps", type=int, default=2000)
    p.add_argument("--dec_epochs", type=int, default=0, help=">0: train the decoder for this many epochs over the aux pool (cached latents) instead of dec_steps")
    p.add_argument("--decoder", choices=["small", "deep"], default="small")
    p.add_argument("--dec_batch", type=int, default=64)
    p.add_argument("--dec_lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out_dir", default="")
    main(p.parse_args())
