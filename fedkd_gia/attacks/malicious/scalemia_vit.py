"""Scale-MIA (Shi et al., NDSS 2025) adapted to our FedKD ViT-S student.

Threat model: a MALICIOUS server (unlike the honest-but-curious server assumed by the rest of this
repo). The server replaces the shared student's classifier head with a crafted two-linear "linear
leakage" module and reads private images back from the uploaded student update. The ViT-S backbone
(the "encoder") is the real pretrained one the server already owns; only the head is crafted.

Leakage math (Scale-MIA Eq. 5-6): head = fc1(Linear d->K) -> ReLU -> fc2 -> ReLU -> fc3.
  fc1.weight[i] = 1/d * ones(d)          (every neuron reads the mean of the d-dim CLS latent)
  fc1.bias[i]   = -thresh[i]             (thresh sorted; neuron i fires when mean(latent) > thresh[i])
For a batch with distinct mean-activations, consecutive-threshold neurons bracket one sample each, and
  latent_of_sample_at_i = (gW[i] - gW[i+1]) / (gB[i] - gB[i+1])
recovers that sample's full CLS vector (gW = d(loss)/d fc1.weight, gB = d(loss)/d fc1.bias). A decoder
trained offline on public data then maps CLS latent -> image. FedAvg/FedKD multi-step updates are
handled by estimating the fc1 gradient as -(weight_delta)/(local_epochs*lr) (Scale-MIA multimodel code).

This file provides the crafted head, the analytic latent recovery, and a self-check that the recovered
latents match the true CLS features on a real timm ViT-S. Decoder training + image metrics live in the
Kaggle runner; here we validate the part that must be exact.
"""
import numpy as np
import torch
import torch.nn as nn


class LeakageHead(nn.Module):
    """Two-linear leakage module placed on top of the ViT-S CLS token (dim d)."""

    def __init__(self, d, n_classes, n_bins=512, l2=120):
        super().__init__()
        self.d, self.n_bins = d, n_bins
        self.fc1 = nn.Linear(d, n_bins)
        self.fc2 = nn.Linear(n_bins, l2)
        self.fc3 = nn.Linear(l2, n_classes)
        self.relu = nn.ReLU()

    def craft(self, thresholds):
        """Set fc1 to the uniform-read / sorted-threshold weights; later layers to benign constants."""
        assert len(thresholds) == self.n_bins
        with torch.no_grad():
            self.fc1.weight.copy_(torch.full_like(self.fc1.weight, 1.0 / self.d))
            self.fc1.bias.copy_(-torch.as_tensor(thresholds, dtype=self.fc1.bias.dtype))
            self.fc2.weight.copy_(torch.full_like(self.fc2.weight, 1.0 / self.n_bins))
            self.fc2.bias.copy_(torch.full_like(self.fc2.bias, 1.0 / self.fc2.out_features))
            self.fc3.weight.normal_(0, 0.01)
            self.fc3.bias.zero_()
        return self

    def forward(self, latent):
        x = self.relu(self.fc1(latent))
        x = self.relu(self.fc2(x))
        return self.fc3(x)


def fit_thresholds(latent_means, n_bins=512):
    """Normal-fit the scalar neuron activation mean(latent) and place n_bins quantile thresholds."""
    from scipy.stats import norm
    mu, sigma = norm.fit(latent_means)
    return norm(mu, sigma).ppf(np.linspace(0.001, 0.999, n_bins))


def recover_latents(grad_w, grad_b, activation_rank, batch_size):
    """Invert Scale-MIA Eq. 6. grad_w: (K, d), grad_b: (K,). activation_rank: per-sample bin index."""
    K, d = grad_w.shape
    gB = grad_b.view(K, 1)
    order = np.argsort(activation_rank)  # ascending activation -> ascending bin
    out = torch.zeros(batch_size, d)
    for i in range(batch_size):
        idx = int(activation_rank[order[batch_size - 1 - i]])
        if idx >= K - 1:
            out[i] = grad_w[idx] / (gB[idx] + 1e-12)
        else:
            out[i] = (grad_w[idx] - grad_w[idx + 1]) / (gB[idx] - gB[idx + 1] + 1e-12)
    return out


def _self_check():
    """Verify analytic latent recovery on a real timm ViT-S CLS token (CPU, batch 8)."""
    import timm
    torch.manual_seed(0)
    d, K, B = 384, 512, 8
    backbone = timm.create_model("vit_small_patch16_224", pretrained=False, num_classes=10).eval()
    x = torch.randn(B, 3, 224, 224)
    with torch.no_grad():
        latent = backbone.forward_head(backbone.forward_features(x), pre_logits=True)  # (B, 384) CLS
    means = latent.mean(1).numpy()
    # Thresholds from an auxiliary pool (here reuse the batch stats; real attack uses public data).
    thr = fit_thresholds(np.random.normal(means.mean(), means.std() + 1e-6, 4000), K)
    head = LeakageHead(d, 10, K).craft(thr)
    y = torch.randint(0, 10, (B,))
    latent_leaf = latent.clone().requires_grad_(True)
    loss = nn.functional.cross_entropy(head(latent_leaf), y)
    gW, gB = torch.autograd.grad(loss, [head.fc1.weight, head.fc1.bias])
    rank = np.array([K - 1 - int((head.fc1(latent)[b] < 0).sum()) for b in range(B)])  # bins that fired
    rec = recover_latents(gW.detach(), gB.detach(), rank, B)
    # Match recovered rows to true latents (recovery is up to the activation ordering).
    err = torch.cdist(rec, latent).min(1).values / (latent.norm(dim=1) + 1e-9)
    print(f"distinct bins fired: {len(set(rank))}/{B}")
    print(f"per-sample relative latent error (min-match): {[round(float(e), 3) for e in err]}")
    print(f"median rel err {float(err.median()):.4f}  -> {'RECOVERS LATENT' if err.median() < 0.1 else 'needs work'}")


if __name__ == "__main__":
    _self_check()
