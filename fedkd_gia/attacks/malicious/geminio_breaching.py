"""Geminio (ICCV 2025) via the paper's own pipeline -- breaching/HFGradInv -- adapted to our ViT-S student.

Two modes, run on the SAME victim batch so they are directly comparable:
  --query "Any human faces?"   Geminio: the server first crafts the classifier head with CLIP guidance
                               (exactly main_geminio-imagenet.py: CLIP ViT-L/14 image/text embeddings,
                               loss = mean(normalised_CE * (1 - softmax(sim*100))), Adam default lr,
                               batch 16, 5 epochs over the training set), then sends that model.
  --query ""                   Baseline (the paper's --baseline): random, uncrafted head.
Both then run HFGradInv exactly as main_breaching-imagenet.py configures it (dyna-layer cosine objective,
TV + blur priors, patterned-4-randn init, soft-signed Adam, cosine decay, warmup 50).

Our student: timm vit_small_patch16_224 backbone + Geminio-style 3-layer head (384->256->64->100).
The backbone is frozen during crafting (only `clf` is optimised, as in the paper) and the ViT has no
BatchNorm/dropout in eval mode, so crafting on precomputed backbone features is mathematically the same
as crafting end-to-end -- just much faster.

Victim batch (CIFAR-100 test set, written as {i}-{label}.png for breaching's CustomData):
  slot 1  = the person-class image (baby/boy/girl/man/woman) that best matches the query under CLIP,
  slots 2..B = the first B-1 test images from non-person classes.
Geminio's claim is that the query-matching sample is pulled out of a large batch, so the headline metric
is TARGET PSNR (best reconstruction vs that one image); mean best-match PSNR over the batch is also kept.

Before the (long) inversion we log Geminio's mechanism directly: the target's share of the batch loss and
the cosine between the full-batch gradient and the target-only gradient. If crafting works, both jump vs
the baseline head.

Defense: breaching's native client DP (per-example clip + Gaussian noise; DP-SGD style). NB this is NOT
the same convention as scalemia_run.py's clip-whole-update-then-add-sigma*clip.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
GEMINIO_DIR = os.environ.get("GEMINIO_DIR", "/tmp/geminio")  # cloned HKU-TASR/Geminio (provides breaching)
sys.path.insert(0, GEMINIO_DIR)

CIFAR_ROOT = "/tmp/cifar100data"
CIFAR_MEAN = [0.5071, 0.4866, 0.4409]
CIFAR_STD = [0.2673, 0.2564, 0.2762]
PERSON_CLASSES = ["baby", "boy", "girl", "man", "woman"]
CLIP_NAME = "openai/clip-vit-large-patch14"  # the VLM Geminio uses


class ViTSStudent(nn.Module):
    """Our FedKD student in Geminio's wrapper shape: real ViT-S backbone + 3-layer head."""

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
path: "{root}"
size: 50000
classes: 100
shape: [3, 224, 224]
normalize: True
mean: {mean}
std: {std}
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
# server "honest-but-curious" only means breaching itself does not modify the model; the malicious part
# (the CLIP-crafted head) is applied by us to the model BEFORE construct_case, as Geminio's script does.


def write_cfgs(batch):
    cdir = os.path.join(GEMINIO_DIR, "breaching", "config", "case")
    with open(os.path.join(cdir, "data", "GeminioCIFAR100.yaml"), "w") as f:
        f.write(CIFAR100_CFG.format(root=CIFAR_ROOT, mean=CIFAR_MEAN, std=CIFAR_STD, batch=batch))
    with open(os.path.join(cdir, "geminio_vits_cifar100.yaml"), "w") as f:
        f.write(CASE_CFG.format(batch=batch))


# --------------------------------------------------------------------------------------------------
# CLIP (version-stable: text_model/vision_model + projections; get_*_features returns a ModelOutput on
# recent transformers). Images go through CLIP's own 224 resize + normalisation.
# --------------------------------------------------------------------------------------------------
class Clip:
    def __init__(self, device):
        from transformers import CLIPModel, CLIPProcessor
        self.dev = device
        self.m = CLIPModel.from_pretrained(CLIP_NAME).to(device).eval()
        self.p = CLIPProcessor.from_pretrained(CLIP_NAME)
        self.mean = torch.tensor([0.4815, 0.4578, 0.4082], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.2686, 0.2613, 0.2758], device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def text(self, q):
        ids = self.p(text=q, return_tensors="pt").input_ids.to(self.dev)
        t = self.m.text_projection(self.m.text_model(input_ids=ids).pooler_output).float()
        return t / t.norm(dim=-1, keepdim=True)

    @torch.no_grad()
    def images(self, x01):
        x = F.interpolate(x01, size=(224, 224), mode="bicubic", align_corners=False).clamp(0, 1)
        with torch.autocast("cuda", dtype=torch.float16, enabled=x.is_cuda):
            e = self.m.visual_projection(self.m.vision_model(pixel_values=(x - self.mean) / self.std).pooler_output)
        e = e.float()
        return e / e.norm(dim=-1, keepdim=True)


def to01(arr_uint8):
    return torch.from_numpy(arr_uint8).permute(0, 3, 1, 2).float() / 255.0


def student_input(x01, device):
    """Same preprocessing breaching's CustomData applies: ToTensor -> Resize((224,224)) -> CIFAR norm."""
    import torchvision.transforms as T
    x = T.Resize((224, 224))(x01.to(device))
    m = torch.tensor(CIFAR_MEAN, device=device).view(1, 3, 1, 1)
    s = torch.tensor(CIFAR_STD, device=device).view(1, 3, 1, 1)
    return (x - m) / s


@torch.no_grad()
def embed_train(student, clip, data, device, bs=250):
    feats, embs = [], []
    for s in range(0, len(data), bs):
        x = to01(data[s:s + bs])
        feats.append(student.extractor(student_input(x, device)).float().cpu())
        embs.append(clip.images(x.to(device)).cpu())
        if s % 10000 == 0:
            print(f"  embedded {s}/{len(data)}", flush=True)
    return torch.cat(feats), torch.cat(embs)


def craft_clf(clf, feats, labels, img_embeds, q, device, epochs=5, batch=16, seed=0):
    """Geminio's crafting loop (main_geminio-imagenet.py), on precomputed frozen-backbone features."""
    feats, labels, img_embeds = feats.to(device), labels.to(device), img_embeds.to(device)
    opt = torch.optim.Adam(clf.parameters())
    g = torch.Generator().manual_seed(seed)
    clf.train()
    for ep in range(epochs):
        perm = torch.randperm(len(feats), generator=g)
        hist = []
        for s in range(0, len(perm), batch):
            sel = perm[s:s + batch].to(device)
            probs = torch.softmax((img_embeds[sel] @ q.t()).squeeze(-1) * 100, dim=0)
            losses = F.cross_entropy(clf(feats[sel]), labels[sel], reduction="none") + 1e-8
            losses = losses / losses.sum()
            loss = torch.mean(losses * (1 - probs))
            opt.zero_grad(); loss.backward(); opt.step()
            hist.append(loss.item())
        print(f"  craft epoch {ep} loss {np.mean(hist):.5f}", flush=True)
    clf.eval()


def build_victim_batch(te, clip, query, batch, out_dir, device):
    """Write slot 1 = best CLIP match to the query among person-class test images; then B-1 non-person."""
    from PIL import Image
    os.makedirs(out_dir, exist_ok=True)
    for f in os.listdir(out_dir):
        os.remove(os.path.join(out_dir, f))
    person = {te.classes.index(c) for c in PERSON_CLASSES}
    targets = np.asarray(te.targets)
    p_idx = np.where(np.isin(targets, list(person)))[0]
    q = clip.text(query)
    sims = (clip.images(to01(te.data[p_idx]).to(device)) @ q.t()).squeeze(-1).cpu()
    t_idx = int(p_idx[int(sims.argmax())])
    others = [i for i in range(len(targets)) if targets[i] not in person][: batch - 1]
    chosen = [t_idx] + others
    for k, i in enumerate(chosen):
        Image.fromarray(te.data[i]).save(os.path.join(out_dir, f"{k + 1}-{int(targets[i])}.png"))
    # within-batch CLIP match prob for the target (what Geminio's loss weights by)
    bs = (clip.images(to01(te.data[chosen]).to(device)) @ q.t()).squeeze(-1)
    p_target = torch.softmax(bs * 100, 0)[0].item()
    return chosen, te.classes[int(targets[t_idx])], p_target


def mechanism_check(model, x, y):
    """Target (slot 0) share of batch loss, and cos(full-batch grad, target-only grad) over all params."""
    params = [p for p in model.parameters() if p.requires_grad]
    with torch.no_grad():
        per = F.cross_entropy(model(x), y, reduction="none")
    share = (per[0] / per.sum()).item()
    g_all = torch.autograd.grad(F.cross_entropy(model(x), y), params, allow_unused=True)
    g_t = torch.autograd.grad(F.cross_entropy(model(x[:1]), y[:1]), params, allow_unused=True)
    fa = torch.cat([(a if a is not None else torch.zeros_like(p)).reshape(-1) for a, p in zip(g_all, params)])
    ft = torch.cat([(a if a is not None else torch.zeros_like(p)).reshape(-1) for a, p in zip(g_t, params)])
    return share, F.cosine_similarity(fa, ft, dim=0).item(), per.cpu().tolist()


def psnr(a, b):
    mse = F.mse_loss(a, b).item()
    return 10 * np.log10(1.0 / mse) if mse > 0 else 99.0


def save_grid(true_x, rec_x, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = true_x.shape[0]
    fig, axes = plt.subplots(2, n, figsize=(n * 1.1, 2.6), squeeze=False)
    for i in range(n):
        for r, img in enumerate((true_x[i], rec_x[i])):
            axes[r][i].imshow(img.permute(1, 2, 0).clamp(0, 1).cpu().numpy())
            axes[r][i].set_xticks([]); axes[r][i].set_yticks([])
    for sp in axes[0][0].spines.values():
        sp.set_edgecolor("red"); sp.set_linewidth(3)  # target slot
    axes[0][0].set_ylabel("true"); axes[1][0].set_ylabel("rec")
    fig.suptitle(title, fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def main(a):
    import logging
    logging.basicConfig(level=logging.INFO, handlers=[logging.StreamHandler(sys.stdout)], format="%(message)s")
    import breaching
    import torchvision
    from core.dataset import CustomData
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    write_cfgs(a.batch)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tag = "geminio" if a.query else "baseline"
    query_for_target = a.query or a.target_query  # baseline still uses the same CLIP-chosen victim batch

    tr = torchvision.datasets.CIFAR100(CIFAR_ROOT, train=True, download=True)
    te = torchvision.datasets.CIFAR100(CIFAR_ROOT, train=False, download=True)
    clip = Clip(device)
    priv = "/tmp/private_samples/"
    chosen, target_cls, p_target = build_victim_batch(te, clip, query_for_target, a.batch, priv, device)
    print(f"victim batch: target='{target_cls}' (test idx {chosen[0]}), within-batch CLIP p={p_target:.3f}",
          flush=True)

    model = ViTSStudent(num_classes=100).to(device).eval()  # same seed -> same initial head in both modes
    if a.query:
        print(f"==== crafting Geminio head for query '{a.query}' ====", flush=True)
        feats, embs = embed_train(model, clip, tr.data, device)
        craft_clf(model.clf, feats, torch.as_tensor(tr.targets), embs, clip.text(a.query), device,
                  epochs=a.craft_epochs)
    del clip
    torch.cuda.empty_cache()

    cus = CustomData(data_dir=priv, dataset_name="GeminioCIFAR100", number_data_points=a.batch)
    d = cus.process_data()
    share, gcos, per = mechanism_check(model, d["inputs"].to(device), d["labels"].to(device))
    print(f"MECHANISM [{tag}] target loss share={share:.3f} (uniform={1 / a.batch:.3f}) "
          f"cos(batch grad, target grad)={gcos:.3f}", flush=True)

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

    user, server, model, loss_fn = breaching.cases.construct_case(cfg.case, model, setup)
    attacker = breaching.attacks.prepare_attack(server.model, torch.nn.CrossEntropyLoss(), cfg.attack, setup)
    breaching.utils.overview(server, user, attacker)

    server_payload = server.distribute_payload()
    shared_data, true_user_data = user.compute_local_updates(server_payload, custom_data=d)
    rec_user_data, stats = attacker.reconstruct([server_payload], [shared_data], {}, dryrun=cfg.dryrun, custom=cus)

    tx = (true_user_data["data"].detach().cpu() * cus.std + cus.mean).clamp(0, 1)
    rx = (rec_user_data["data"].detach().cpu() * cus.std + cus.mean).clamp(0, 1)
    target_psnr = max(psnr(rx[i], tx[0]) for i in range(rx.shape[0]))
    best = [max(psnr(rx[i], tx[j]) for j in range(tx.shape[0])) for i in range(rx.shape[0])]
    print(f"RESULT mode={tag} query='{a.query}' target={target_cls} sigma={a.sigma} clip={a.clip} "
          f"iters={a.iters} batch={a.batch} target_psnr={target_psnr:.2f} mean_psnr={np.mean(best):.2f}",
          flush=True)
    if a.out_dir:
        os.makedirs(a.out_dir, exist_ok=True)
        stem = os.path.join(a.out_dir, f"{tag}_cifar100_b{a.batch}_s{a.sigma}")
        save_grid(tx, rx, stem + ".png",
                  f"{tag} ({a.query or 'random head'}) / HFGradInv vs ViT-S, CIFAR-100, B={a.batch}, "
                  f"sigma={a.sigma}; red = target '{target_cls}'")
        with open(stem + ".json", "w") as f:
            json.dump({"mode": tag, "query": a.query, "target_query": query_for_target,
                       "target_class": target_cls, "target_test_index": chosen[0],
                       "within_batch_clip_p_target": p_target, "sigma": a.sigma, "clip": a.clip,
                       "iters": a.iters, "batch": a.batch, "craft_epochs": a.craft_epochs if a.query else 0,
                       "target_loss_share": share, "grad_cos_batch_vs_target": gcos,
                       "per_sample_loss": per, "target_psnr": target_psnr,
                       "mean_psnr": float(np.mean(best))}, f, indent=2)
        print("saved to", a.out_dir, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--query", default="", help="Geminio query; empty = baseline (random head)")
    p.add_argument("--target_query", default="Any human faces?",
                   help="used only to pick the victim batch's target image (same in both modes)")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--iters", type=int, default=24000)
    p.add_argument("--craft_epochs", type=int, default=5)
    p.add_argument("--sigma", type=float, default=0.0)
    p.add_argument("--clip", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out_dir", default="")
    main(p.parse_args())
