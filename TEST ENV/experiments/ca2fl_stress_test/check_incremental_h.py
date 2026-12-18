"""Check that ca2fl_incremental_h produces the same global steps as ca2fl.

1. Synthetic check: both approaches receive the same random updates (N = 50 clients, buffer K = 5, 4,000 updates,
   clients drawn so that some buffers contain the same client twice). After every global step the two global
   models and the two h are compared, and h is compared with the true average of all caches.
2. Simulator check: both approaches run in the plain simulator (the server's work is not in the clock, so both see
   the same schedule) on the given settings file for a short time; the accuracy curves are compared.

Usage:  python check_incremental_h.py [settings_file] [max_time]      (defaults: S1 settings, 60 simulated seconds)
Writes  incremental_h_check.csv (the simulator check, per evaluation) next to this file and prints a summary.
"""
import os, sys, types
from pathlib import Path

HERE = Path(__file__).absolute().parent
sys.path.insert(0, str(HERE))
from run_stress import load_simulator, settings_path      # noqa: E402

sim = load_simulator()
torch = sim["torch"]


def synthetic(n_clients=50, k=5, updates=4000, d=1000, seed=0):
    g = torch.Generator().manual_seed(seed)
    model = {"w": torch.zeros(d), "steps": torch.zeros((), dtype=torch.long)}
    server = types.SimpleNamespace(clients=[None] * n_clients)
    a, b = sim["load_approach"]("ca2fl")(), sim["load_approach"]("ca2fl_incremental_h")()
    for ap in (a, b):
        ap.cache = [{k_: torch.zeros_like(v) for k_, v in model.items()}] * n_clients
        ap.h = {k_: torch.zeros_like(v) for k_, v in model.items()}
        ap.buffer = []
        ap.model = {k_: v.clone() for k_, v in model.items()}
    for ap in (a, b):
        def set_model(new, buf, ap=ap):
            ap.model = new
        ap._set = set_model
    worst_model = worst_h = worst_true = 0.0
    repeats = steps = 0
    for t in range(updates):
        cid = int(torch.randint(0, 12 if t % 7 == 0 else n_clients, (1,), generator=g))   # a few hot clients
        delta = {"w": torch.randn(d, generator=g) * (1 + cid / n_clients), "steps": torch.zeros((), dtype=torch.long)}
        u = types.SimpleNamespace(client_id=cid, delta=delta)
        for ap in (a, b):
            server.model = ap.model
            server.set_model = ap._set
            full = len(ap.buffer) + 1 == ap.buffer_size
            if ap is a and full:
                ids = [x.client_id for x in ap.buffer] + [cid]
                repeats += len(set(ids)) < len(ids)
                steps += 1
            ap.on_update(server, u)
        worst_model = max(worst_model, (a.model["w"] - b.model["w"]).abs().max().item())
        worst_h = max(worst_h, (a.h["w"] - b.h["w"]).abs().max().item())
        true = sum(c["w"] for c in b.cache) / n_clients
        worst_true = max(worst_true, (true - b.h["w"]).abs().max().item())
    scale = a.model["w"].abs().max().item()
    print(f"synthetic: {steps} global steps ({repeats} with a repeated client), |model| max {scale:.3g}: "
          f"max |model diff| {worst_model:.2e}, max |h diff| {worst_h:.2e}, "
          f"max |h - mean of caches| (incremental) {worst_true:.2e}")
    return worst_model, worst_h


def simulator(settings, max_time):
    import pandas as pd
    out = HERE / "incremental_h_check"
    res = {}
    for name in ("ca2fl", "ca2fl_incremental_h"):
        res[name] = sim["run"](sim["load_approach"](name)(), seeds=[1], settings_file=settings,
                               results_dir=out, overrides={"max_time": max_time})
    a, b = res["ca2fl"].reset_index(drop=True), res["ca2fl_incremental_h"].reset_index(drop=True)
    n = min(len(a), len(b))
    df = pd.DataFrame(dict(time=a.time[:n], updates_ca2fl=a.updates[:n], updates_incremental=b.updates[:n],
                           acc_ca2fl=a.accuracy[:n], acc_incremental=b.accuracy[:n],
                           loss_ca2fl=a.loss[:n], loss_incremental=b.loss[:n]))
    df["acc_diff"] = (df.acc_ca2fl - df.acc_incremental).abs()
    df.to_csv(HERE / "incremental_h_check.csv", index=False)
    print(df.round(4).to_string(index=False))
    print(f"simulator: {n} evaluations, max |accuracy diff| {df.acc_diff.max():.4f}, "
          f"same update counts: {bool((df.updates_ca2fl == df.updates_incremental).all())}")


if __name__ == "__main__":
    synthetic()
    settings = sys.argv[1] if len(sys.argv) > 1 else settings_path("s1_n500_conc100_alpha05")
    max_time = float(sys.argv[2]) if len(sys.argv) > 2 else 60
    if max_time > 0:
        simulator(settings, max_time)
