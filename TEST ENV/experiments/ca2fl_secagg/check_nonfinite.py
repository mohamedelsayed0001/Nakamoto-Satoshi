"""Check the client-side guard against non-finite updates (NaN / inf from diverged local training).

1. Unit check of CachingClient (approaches/ca2fl_client_cache.ipynb): with finite updates it uploads exactly what it
   uploaded before the guard (y_i = Delta_i - h_i, then h_i = Delta_i); with a NaN update it uploads y_i = 0 and
   keeps h_i; the next finite update is calibrated against the kept h_i.
2. Short simulations (MNIST, 20 clients, 6 at once, 80 simulated seconds) in which every 4th client update is made
   NaN on purpose, for ca2fl_client_cache, ca2fl_client_cache_lsa and ca2fl_lsa. Checked: every injected update is
   counted (nonfinite_skipped / sa_nonfinite), every SA recovery is exact (sa_mismatch 0), h stays the average of
   the client caches, and the model stays finite.

Usage: python check_nonfinite.py          (prints PASS / FAIL per check, exits 1 on a failure)
"""
import math, sys, types
from pathlib import Path

HERE = Path(__file__).absolute().parent
sys.path.insert(0, str(HERE))
from run_secagg import load_simulator, make_approach, settings_path      # noqa: E402

sim = load_simulator()
torch = sim["torch"]
failures = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")
    if not ok:
        failures.append(name)


# ---------------------------------------------------------------- 1. unit check of CachingClient
CachingClient = sim["load_approach"]("ca2fl_client_cache").client_mixins[0]


class Stub:
    def __init__(self):
        self.next = None

    def make_update(self, server_version, now):
        return types.SimpleNamespace(delta=self.next)


class C(CachingClient, Stub):
    pass


def reference(cache, delta):          # the client before the guard
    y = {k: d - cache[k] if cache else d.clone() for k, d in delta.items()}
    return y, delta


g = torch.Generator().manual_seed(0)
c, ref_cache = C(), None
same = True
for t in range(6):
    c.next = {"w": torch.randn(50, generator=g), "n": torch.zeros((), dtype=torch.long)}
    u = c.make_update(0, 0.0)
    y_ref, ref_cache = reference(ref_cache, c.next)
    same &= all(torch.equal(u.y[k], y_ref[k]) for k in y_ref) and c.cache is ref_cache and not u.nonfinite
check("finite updates: same uploads and cache as without the guard", same)
kept = c.cache
bad = {"w": torch.randn(50, generator=g), "n": torch.zeros((), dtype=torch.long)}
bad["w"][3] = float("nan")
bad["w"][7] = float("inf")
c.next = bad
u = c.make_update(0, 0.0)
check("NaN update: uploads y = 0", u.nonfinite and all(float(v.abs().sum()) == 0 for v in u.y.values()))
check("NaN update: cache unchanged", c.cache is kept)
c.next = {"w": torch.randn(50, generator=g), "n": torch.zeros((), dtype=torch.long)}
u = c.make_update(0, 0.0)
check("next finite update calibrated against the kept cache", torch.allclose(u.y["w"], c.next["w"] - kept["w"]))


# ---------------------------------------------------------------- 2. short simulations with injected NaN
class NaNInjector:
    """Innermost client mixin: makes every 4th client update NaN (as diverged local training would)."""
    seen = injected = 0

    def make_update(self, server_version, now):
        u = super().make_update(server_version, now)
        NaNInjector.seen += 1
        if NaNInjector.seen % 4 == 0:
            k = next(k for k, v in u.state.items() if torch.is_floating_point(v))
            u.state[k] = u.state[k].clone()
            u.state[k].view(-1)[0] = float("nan")
            NaNInjector.injected += 1
        return u


OVERRIDES = dict(dataset="mnist", model="simple_nn", num_clients=20, concurrency=6, max_time=80,
                 train_samples=10000, validation_samples=1000, test_samples=1000, eval_interval=5)
out = HERE / "smoke_nonfinite"
for name in ("ca2fl_client_cache", "ca2fl_client_cache_lsa", "ca2fl_lsa"):
    base = make_approach(sim, name)
    cls = type(type(base).__name__ + "NaN", (type(base),), {"client_mixins": (*base.client_mixins, NaNInjector)})
    NaNInjector.seen = NaNInjector.injected = 0
    m = sim["run"](cls(), seeds=[1], settings_file=settings_path("s1_n500_conc100_alpha05"), results_dir=out,
                   overrides=OVERRIDES, verbose=False)
    import pandas as pd
    u = pd.read_csv(out / f"{base.run_name()}_seed1_updates.csv")
    last = m.iloc[-1]
    # the run may stop before the last injected update reaches the server; count what was handled
    injected = int(u.delta_nonfinite.sum())
    counted = int(u.sa_nonfinite.sum()) if "sa_nonfinite" in u else int(u.nonfinite_skipped.sum())
    check(f"{name}: every non-finite update replaced and counted", injected > 0 and counted == injected,
          f"({counted} of {injected} handled updates, {len(u)} updates)")
    if "sa_mismatch_total" in m:
        check(f"{name}: all SA recoveries exact", int(last.sa_mismatch_total) == 0,
              f"({int(last.sa_recoveries_total)} recoveries)")
    if name != "ca2fl_lsa":
        check(f"{name}: h equals the average of the client caches", last.h_error < 1e-3, f"(h_error {last.h_error:.2e})")
    check(f"{name}: model stays finite", math.isfinite(last.loss), f"(accuracy {100 * last.accuracy:.1f}%)")

print("ALL PASS" if not failures else f"{len(failures)} FAILED: {failures}")
sys.exit(1 if failures else 0)
