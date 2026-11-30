"""Oracle teacher for the "is the gap driven by teacher quality?" experiment.

Trains one ViT-B centrally on the union of every client's training split (same splits and seed as train.py),
so it cannot overfit a single client. Every FedKD client then starts from this teacher and keeps it frozen
(train.py --teacher_init <out> --freeze_teacher 1). Not a realistic FL setting: it is a controlled upper bound
on teacher quality. Accuracy is reported on the same test set as the global student (State Farm: the 5
held-out drivers; CIFAR-100: the official test set) after every epoch; the last epoch is kept (no selection
on the test set).
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data import CachedImages, load_cache, make_driver_splits, make_iid_splits, num_classes, prepare_cache
from fedkd import predict
from models import build_teacher


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", required=True)
    p.add_argument("--cache_dir", default="cache")
    p.add_argument("--out", required=True, help="path of the teacher state_dict to write")
    p.add_argument("--split", choices=["driver", "iid"], default="driver")
    p.add_argument("--holdout_drivers", default="p064,p066,p072,p075,p081")
    p.add_argument("--client_test_frac", type=float, default=0.0)
    p.add_argument("--num_clients", type=int, default=30)
    p.add_argument("--test_frac", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--eval_batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--weight_decay", type=float, default=0.05)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--amp", type=int, default=1)
    p.add_argument("--freeze_embeddings", type=int, default=1)
    return p.parse_args(argv)


def main(args):
    t0 = time.time()
    torch.manual_seed(args.seed)
    prepare_cache(args.data_root, args.cache_dir)
    images, meta = load_cache(args.cache_dir)
    args.num_classes = num_classes(args.cache_dir)
    labels = meta.label.values
    if args.split == "driver":
        splits, test_idx = make_driver_splits(meta, args.holdout_drivers.split(","), args.client_test_frac, args.seed)
    else:
        splits, test_idx = make_iid_splits(meta, args.num_clients, args.test_frac, args.seed)
    train_idx = np.concatenate([s["train"] for s in splits.values()])
    print(f"central teacher: {len(splits)} clients pooled, {len(train_idx)} train images, {len(test_idx)} test images",
          flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_teacher(args.num_classes, True, args.freeze_embeddings, -1).to(device)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr,
                            weight_decay=args.weight_decay)
    g = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(CachedImages(images, labels, train_idx), batch_size=args.batch_size, shuffle=True,
                        generator=g, num_workers=args.num_workers, pin_memory=device.type == "cuda", drop_last=True)
    total = args.epochs * len(loader)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    use_amp = device.type == "cuda" and bool(args.amp)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    log = []
    for ep in range(args.epochs):
        model.train()
        loss_sum, n = 0.0, 0
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                loss = F.cross_entropy(model(x).float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            loss_sum += loss.item() * len(y)
            n += len(y)
        preds, ys, test_loss = predict(model, images, labels, test_idx, args, device)
        rec = {"epoch": ep + 1, "train_loss": loss_sum / n, "test_acc": float((preds == ys).mean()),
               "test_loss": test_loss, "minutes": (time.time() - t0) / 60}
        log.append(rec)
        print(json.dumps(rec), flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, args.out)
    with open(os.path.splitext(args.out)[0] + "_log.json", "w") as f:
        json.dump({"config": vars(args), "epochs": log}, f, indent=2)
    print("saved", args.out, flush=True)


if __name__ == "__main__":
    main(parse_args())
