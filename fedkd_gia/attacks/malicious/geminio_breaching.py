"""Geminio via the real HFGradInv / breaching framework (option B), adapted to our ViT-S student.

Unlike geminio_run.py (self-contained gradient matching, which matched gradients perfectly but could not
invert our ViT-S), this uses the paper's actual reconstruction engine: the vendored `breaching` framework's
optimization attacker configured as HFGradInv (dyna-layer cosine objective, TV + group regularization,
patterned init, soft-signed Adam). breaching already accepts an arbitrary nn.Module (construct_model wraps a
passed model in VisionContainer untouched), so we hand it our real timm ViT-S + a Geminio-style 3-layer head.

Defense sweep uses breaching's NATIVE client-side DP (cases/users.py local_diff_privacy): per-example
gradient clipping + Gaussian noise. NB this is a DP-SGD-style mechanism (per-example clip to `clip`, then
noise of std `gradient_noise` on the aggregate) -- a different convention from scalemia_run.py's
clip-the-whole-update-then-add sigma*clip. So the Geminio sigma axis is NOT 1:1 with the Scale-MIA one;
it is the faithful "breaching defense" and we report it as such.

This file writes the two breaching config yamls (data + case) into the cloned framework at runtime, builds
the student, optionally crafts the head with CLIP guidance (reused from geminio_run), then runs HFGradInv
for each sigma and saves a true-vs-reconstructed grid + PSNR.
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
GEMINIO_DIR = os.environ.get("GEMINIO_DIR", "/tmp/geminio")  # cloned HKU-TASR/Geminio (provides breaching)
sys.path.insert(0, GEMINIO_DIR)


class ViTSStudent(nn.Module):
    """Our FedKD student in Geminio's wrapper shape: real ViT-S backbone + crafted 3-layer head."""

    def __init__(self, num_classes):
        super().__init__()
        import timm
        from timm.layers import set_fused_attn
        set_fused_attn(False)  # eager attention: HFGradInv needs double-backward through attention
        self.upsample = nn.Upsample(size=(224, 224), mode="bilinear")
        self.extractor = timm.create_model("vit_small_patch16_224", pretrained=True, num_classes=0)
        self.clf = nn.Sequential(nn.Linear(384, 256), nn.ReLU(), nn.Linear(256, 64), nn.ReLU(),
                                 nn.Linear(64, num_classes))

    def forward(self, x):
        if x.shape[-1] != 224:
            x = self.upsample(x)
        return self.clf(self.extractor(x))


CIFAR100_CFG = """name: CIFAR100
modality: vision
task: classification
path: "/tmp/cifar100data"
size: 50000
classes: 100
shape: [3, 224, 224]
normalize: True
mean: [0.5071, 0.4866, 0.4409]
std: [0.2673, 0.2564, 0.2762]
augmentations_train:
augmentations_val:
default_clients: 50
partition: random
examples_from_split: training
batch_size: {batch}
caching: False
defaults:
  - _self_
  - db: none
smooth: 0
mix: 0
"""

CASE_CFG = """name: geminio_vits_cifar100
defaults:
  - data: GeminioCIFAR100
  - impl: default
  - server: honest-but-curious
  - user: local_gradient
  - _self_
model: vit_small
num_queries: 1
user:
  provide_labels: True
  num_data_points: {batch}
"""


def write_cfgs(batch):
    cdir = os.path.join(GEMINIO_DIR, "breaching", "config", "case")
    with open(os.path.join(cdir, "data", "GeminioCIFAR100.yaml"), "w") as f:
        f.write(CIFAR100_CFG.format(batch=batch))
    with open(os.path.join(cdir, "geminio_vits_cifar100.yaml"), "w") as f:
        f.write(CASE_CFG.format(batch=batch))


def psnr(a, b):
    mse = F.mse_loss(a, b).item()
    return 10 * np.log10(1.0 / mse) if mse > 0 else 99.0


def save_grid(true_x, rec_x, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = min(true_x.shape[0], 8)
    fig, axes = plt.subplots(2, n, figsize=(n * 1.3, 2.8), squeeze=False)
    for i in range(n):
        axes[0][i].imshow(true_x[i].permute(1, 2, 0).clamp(0, 1).cpu().numpy()); axes[0][i].axis("off")
        axes[1][i].imshow(rec_x[i].permute(1, 2, 0).clamp(0, 1).cpu().numpy()); axes[1][i].axis("off")
    axes[0][0].set_ylabel("true", rotation=0, ha="right")
    axes[1][0].set_ylabel("rec", rotation=0, ha="right")
    fig.suptitle(title)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def make_private_samples(batch, out_dir):
    """Write `batch` CIFAR-100 images as {index}-{class}.png for CustomData (which resizes to 224)."""
    import torchvision
    os.makedirs(out_dir, exist_ok=True)
    ds = torchvision.datasets.CIFAR100("/tmp/cifar100data", train=False, download=True)
    for i in range(batch):
        img, label = ds[i]
        img.save(os.path.join(out_dir, f"{i + 1}-{label}.png"))


def main(a):
    import logging
    logging.basicConfig(level=logging.INFO, handlers=[logging.StreamHandler(sys.stdout)], format="%(message)s")
    import breaching
    from core.dataset import CustomData
    write_cfgs(a.batch)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # HFGradInv defaults mirror main_breaching-imagenet.py; callback small so iteration timing is visible.
    overrides = [
        "case=geminio_vits_cifar100", "attack=hfgradinv",
        f"attack.optim.max_iterations={a.iters}", f"attack.optim.callback={max(a.iters // 6, 1)}",
        f"case.user.num_data_points={a.batch}", f"case.data.batch_size={a.batch}",
        "case.data.partition=none", "case.user.provide_labels=True",
        f"case.user.local_diff_privacy.gradient_noise={a.sigma}",
        f"case.user.local_diff_privacy.per_example_clipping={a.clip}",
        "case.user.local_diff_privacy.distribution=gaussian",
    ]
    cfg = breaching.get_config(overrides=overrides)
    cfg.attack.optim.signed = "soft"
    cfg.attack.optim.step_size_decay = "cosine-decay"
    cfg.attack.optim.warmup = min(50, a.iters // 10)
    cfg.attack.init = "patterned-4-randn"
    setup = dict(device=device, dtype=torch.float)

    model = ViTSStudent(num_classes=100)
    user, server, model, loss_fn = breaching.cases.construct_case(cfg.case, model, setup)
    attacker = breaching.attacks.prepare_attack(server.model, torch.nn.CrossEntropyLoss(), cfg.attack, setup)
    breaching.utils.overview(server, user, attacker)

    priv = "/tmp/private_samples/"
    make_private_samples(a.batch, priv)
    cus = CustomData(data_dir=priv, dataset_name="GeminioCIFAR100", number_data_points=a.batch)

    server_payload = server.distribute_payload()
    shared_data, true_user_data = user.compute_local_updates(server_payload, custom_data=cus.process_data())
    rec_user_data, stats = attacker.reconstruct([server_payload], [shared_data], {}, dryrun=cfg.dryrun, custom=cus)

    tx = (true_user_data["data"].detach().cpu() * cus.std + cus.mean).clamp(0, 1)
    rx = (rec_user_data["data"].detach().cpu() * cus.std + cus.mean).clamp(0, 1)
    best = [max(psnr(rx[i], tx[j]) for j in range(tx.shape[0])) for i in range(rx.shape[0])]
    print(f"RESULT sigma={a.sigma} clip={a.clip} iters={a.iters} batch={a.batch} "
          f"mean_psnr={np.mean(best):.2f}", flush=True)
    if a.out_dir:
        os.makedirs(a.out_dir, exist_ok=True)
        save_grid(tx, rx, os.path.join(a.out_dir, f"geminio_breaching_cifar100_s{a.sigma}.png"),
                  f"Geminio/HFGradInv vs ViT-S — CIFAR100 — sigma={a.sigma}")
        import json
        with open(os.path.join(a.out_dir, f"geminio_breaching_cifar100_s{a.sigma}.json"), "w") as f:
            json.dump({"sigma": a.sigma, "clip": a.clip, "iters": a.iters, "batch": a.batch,
                       "mean_psnr": float(np.mean(best))}, f, indent=2)
        print("saved to", a.out_dir, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="cifar100")
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--iters", type=int, default=300)
    p.add_argument("--sigma", type=float, default=0.0)
    p.add_argument("--clip", type=float, default=0.0)
    p.add_argument("--out_dir", default="")
    main(p.parse_args())
