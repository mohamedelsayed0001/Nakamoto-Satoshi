# Session handoff: async FL simulator, CA2FL client-side cache, CIFAR-10 experiments

Written 2026-12-03 at the end of a long Claude Code session, for a fresh session to continue without re-asking.
Facts below were checked against the repository and Git at the time of writing unless marked **(assumption)** or
**(unverified)**.

---

## 1. Project overview

- **Repository:** `/home/john/Downloads/Nakamoto-Satoshi` (GitHub `mohamedelsayed0001/Nakamoto-Satoshi`, remote
  `origin`). Working branch: **`async-de-optimization`** (main branch: `main`).
- **What it is:** an event-driven, virtual-time simulator for **asynchronous federated learning (FL)** research
  (device heterogeneity, stragglers, staleness, non-IID data, fairness, throughput). Everything is a Jupyter notebook.
  The project lives in **`TEST ENV/`** (note the space in the folder name; quote paths).
- **Goal of this session's work:** compare FL approaches on CIFAR-10 under three experimental conditions, and
  evaluate a **new variant of CA2FL in which the per-client update cache lives on the clients instead of the server**
  (the user's own idea, given as pseudocode in an image).
- **Final deliverable the user asked for (done):** three experiment folders, settings unchanged, each with results
  and plots for exactly five approaches:
  1. Sync FedAvg (`sync_fedavg`)
  2. FedAsync, following the paper the user supplied (`fedasync_rho=0.005`)
  3. FedBuff K=5 (`fedbuff`)
  4. CA2FL original, server-side cache (`ca2fl`)
  5. CA2FL with client-side cache (`ca2fl_client_cache`)

---

## 2. Current progress

### Done (confirmed)
- Algorithm review of the client-side CA2FL pseudocode: **correct**, equivalent to CA2FL (details in section 5).
- New approach notebook `TEST ENV/approaches/ca2fl_client_cache.ipynb` (class `CA2FLClientCache`, plus client mixin
  `CachingClient`).
- `TEST ENV/approaches/fedasync.ipynb` gained the paper's local regulariser parameter `rho` (default `0.0`, so old
  results are unchanged).
- All needed runs done on Google Colab (T4 GPU):
  - `ca2fl_client_cache` in exp1, exp2, exp3.
  - `fedasync:rho=0.005` in exp1, exp2, exp3.
  - Sync FedAvg, FedBuff and CA2FL were **not** rerun (existing exp1-3 results reused, as the user instructed).
- Reports rebuilt for all three experiments with the five approaches (tables, plots, `key_metrics.png`, README).
- The former `exp4` folder (first client-side CA2FL run, on exp3 settings) was merged into `exp3_alpha01_conc50` and
  deleted.
- Everything above is **committed** by the user in `98d4d03` ("ca2fl client side approach against the 4 baselines in
  3 experiments"), on top of `08b8880` ("simulated against ca2fl basic experiments").

### Git state at handoff
- Branch `async-de-optimization`, HEAD `98d4d03`. Not checked whether it is pushed **(unverified)**.
- Only uncommitted change: `TEST ENV/run_all.ipynb`, kernel metadata only (`display_name` "base" to "Python 3",
  Python version 3.9.6 to 3.10.12). Not made deliberately in this session; harmless.

### Not done / open (see section 7 for details)
- `exp3_ca2fl_rerun/` was deleted in commit `98d4d03` but is still referenced by four files.
- `TEST ENV/compare.ipynb` does not list the new run names in `ORDER` (CLAUDE.md asks for it).
- Only one seed per approach and experiment; no statistical separation.

---

## 3. Technical architecture

### Stack
- Python, PyTorch, torchvision, numpy, pandas, matplotlib, pyyaml, nbformat, nbclient, Jupyter
  (`TEST ENV/requirements.txt`).
- Experiments are run on **Google Colab (free tier, T4 GPU)**, driven from the user's **Chrome** browser through the
  Claude-in-Chrome extension, with the experiment folder kept on **Google Drive**.
- Local `.venv` (`TEST ENV/.venv`) is **incomplete**: it has torch/torchvision/numpy but **not pandas, matplotlib,
  pyyaml, nbformat, nbclient**. The user told Claude **not to install anything and not to run anything locally**.
  System `python3` has pandas and nbformat (used only for small CSV checks and notebook editing).

### Simulator (`TEST ENV/simulator.ipynb`)
Section numbers refer to the notebook's markdown headings.
- Section 1: settings. `load_settings(file)` reads YAML into `S`; `settings_id(S)` is an md5 fingerprint of all
  settings except `seeds`, `data_dir`, `device`. Every result row carries `settings_id`; `compare.ipynb` only compares
  results with the current fingerprint.
- Section 2: data. `load_data(S, seed)`, Dirichlet split `dirichlet_split(...)`, `label_mix` used for fairness metric
  `worst10_client_acc`.
- Section 3: devices and clock. Real-seconds virtual clock: `seconds_per_batch` (fixed 0.035 in the CIFAR
  experiments) times `device_slowdown / speed`; bandwidth-based latencies.
- Section 5: `Client` and `Update` (dataclass). `Update.delta` = trained weights minus start weights (property,
  cached in `_delta`). `Client.make_update(server_version, now)` builds the `Update`.
- **Section 6: Approach API** (the only part an approach should depend on). Subclass `Approach`, override
  `on_update(server, update)` (required), optionally `start`, `client_free`, `local_loss(client, model)`,
  `local_epochs`. Class attributes are parameters; `MyApproach(param=x)` produces run name `<name>_param=x`.
  `client_mixins` / `server_mixins` add abilities to the client/server classes without changing the simulator.
- Section 7: helpers `fedavg`, `apply_delta`, `blend(model, other, a)`, `state_bytes` (server memory metric).
- Section 8: `Server` event loop (`DOWNLOAD_DONE`, `SLICE`, `UPDATE_ARRIVED`, `START`). Records metrics including
  `server_seconds`, `server_state_mb` (memory held in the approach object, measured with `state_bytes(vars(approach))`).
- Section 9: `run(approach, seeds=None, settings_file=None, results_dir=None, ...)` writes
  `<run>_seed<k>_metrics.csv` and `_updates.csv`; `load_approach(name)` loads the `Approach` class from
  `approaches/<name>.ipynb` (it executes only code cells containing `"Approach)"`).
- The working-tree simulator contains a one-line GPU fix (server model kept on CPU:
  `self.model = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}`), committed.

### Experiment folder: `TEST ENV/experiments/cifar10_four_approaches/`
(Folder name kept although there are now five approaches; renaming would break the Drive mapping.)

| Path | Role |
|---|---|
| `settings_exp1_alpha05_conc20.yaml`, `settings_exp2_alpha01_conc20.yaml`, `settings_exp3_alpha01_conc50.yaml` | the three experiments' settings. **Must not change.** Fingerprints: exp1 `ef530ca3`, exp2 `4cf0a0f1`, exp3 `f9d09d2a` |
| `exp1_alpha05_conc20/`, `exp2_alpha01_conc20/`, `exp3_alpha01_conc50/` | each: `README.md`, `key_metrics.png/.csv`, `comparison_*.csv/.png`, executed `compare.ipynb`, `settings.yaml` (copy), `raw/` (per-run CSVs), `logs/` |
| `run_experiments.py` | runs experiments x approaches x seeds in parallel processes; skips finished jobs (`job_done` checks CSV exists with matching `settings_id`); builds each experiment's report when its jobs finish |
| `make_report.py` | builds one experiment's report: executes the project's `compare.ipynb` on `<exp>/raw/` (`run_compare`), draws `key_metrics.png` (`key_metrics`), writes README (`main`) |
| `colab_run.ipynb` | the Colab runner (see below) |
| `approaches_new/` | copies of `ca2fl_client_cache.ipynb` and `fedasync.ipynb` (identical to `TEST ENV/approaches/` at handoff), because Colab clones the repo at an older commit |
| `ca2fl_client_cache/` | `algorithm.png` (the user's pseudocode image) and `README.md` (validation write-up) |
| `exp3_ca2fl_check/` | earlier diagnosis of CA2FL's collapse in exp3 (variants `ca2fl_server_rate=0.2`, `ca2fl_stale`) |
| `run_ca2fl_check.py`, `make_ca2fl_check_report.py` | scripts for that diagnosis |
| `README.md` | overview, results table for all 5 approaches x 3 experiments, layout, how to run |

Key code facts:
- `run_experiments.py`: `APPROACHES = ["sync_fedavg", "fedasync:rho=0.005", "fedbuff", "ca2fl", "ca2fl_client_cache"]`.
  `make_approach(sim, spec)` parses `"name:k=v,k2=v2"` (values via `yaml.safe_load`). `HERE` = folder of the script
  (`Path(__file__).absolute().parent`), `ROOT` = first parent containing `settings.yaml` (= `TEST ENV`).
  `GPU_FIX` string replacement is applied when loading `simulator.ipynb`. Log file name: spec with `:` and `,`
  replaced by `_`.
- `make_report.py`: `ORDER = ["sync_fedavg", "fedasync_rho=0.005", "fedbuff", "ca2fl", "ca2fl_client_cache"]`,
  `SHORT` labels (`"FedAsync"`, `"CA2FL client K=5"`, ...), `COLORS` (client-side CA2FL is `#9467bd`).
  `run_compare` sets `SETTINGS_FILE`, sets `RUNS = ORDER`, **replaces the whole `ORDER = ...` line** of
  `compare.ipynb` cell 2 with a regex, and points `OUT` at `<exp>/raw`. Bar labels use `fontsize=8, rotation=15`.

### Experiment conditions (shared by all three)
CIFAR-10, `cifar_cnn` (~190k params), 100 clients, 2 local epochs, batch 50, lr 0.03, momentum 0.9,
1000 simulated seconds, `seconds_per_batch: 0.035`, `device_slowdown: 10`, random device speeds and bandwidth,
`eval_interval: 20`, seed 1.

| Experiment | Dirichlet alpha | Clients training at once |
|---|---|---|
| exp1_alpha05_conc20 | 0.5 | 20 |
| exp2_alpha01_conc20 | 0.1 | 20 |
| exp3_alpha01_conc50 | 0.1 | 50 |

### Approaches (configuration used in every experiment)
| Run name | Notebook / class | Rule |
|---|---|---|
| `sync_fedavg` | `sync_fedavg.ipynb` | waits for the whole round |
| `fedasync_rho=0.005` | `fedasync.ipynb` / `FedAsync(rho=0.005)` | `global = (1-a)*global + a*client_model`, `a = alpha / (1+staleness)^power`, `alpha=0.6`, `power=0.5`; client loss adds `rho/2 * ||w - received model||^2` via `local_loss` |
| `fedbuff` | `fedbuff.ipynb` / `FedBuff` | K=5, `server_rate=0.5`, deltas scaled by `1/sqrt(1+staleness)`, sum / K |
| `ca2fl` | `ca2fl.ipynb` / `CA2FL` | K=5, `server_rate=0.5`, server keeps `self.cache[i]` per client and `self.h` |
| `ca2fl_client_cache` | `ca2fl_client_cache.ipynb` / `CA2FLClientCache` + `CachingClient` | see section 5 |

### Colab + Drive workflow (how runs are actually executed)
- Drive folder **`MyDrive/FL experiments CIFAR-10`** (id `1Dz3GBkfUeG5KZ-iXQ98B17ZPGnVD_StH`) = a copy of
  `experiments/cifar10_four_approaches/`. After the last run it contains exp1-3 with all results.
- CIFAR-10 is cached on Drive at **`MyDrive/FL data/cifar-10-batches-py`**. `colab_run.ipynb` copies it into
  `/content/Nakamoto-Satoshi/data/cifar-10-batches-py` (= the settings' `data_dir: ../data`), so torchvision skips the
  download. **Do not redownload** (the Toronto server ran at ~100 kB/s, 31 minutes).
- `colab_run.ipynb` cells: (1) mount Drive, check GPU; (2) if `update_bundle.zip` exists in the Drive folder, unzip it
  over the folder and rename to `update_bundle.applied.zip`; (3) clone the repo at commit
  `697a98848b7c5644d8f6ef1b9cc79b2e8d35e13c`, symlink the Drive folder to
  `/content/Nakamoto-Satoshi/TEST ENV/experiments/cifar10_four_approaches`, copy `approaches_new/*.ipynb` into the
  clone's `approaches/`, `pip install pyyaml nbformat nbclient ipykernel`; (4) copy CIFAR-10 from Drive; (5)
  `!python "{EXPERIMENT}/run_experiments.py" <exps> --approaches <specs> --parallel 2`; (6) if `results_bundle.zip`
  exists in the Drive folder, zip the three experiment folders into it; (7) show key metrics.
- **Moving files between this machine and Drive** uses the Google Drive connector (`mcp__ab830879-...__*` tools):
  - `create_file` (upload with `base64Content` = `sha256:<hash>:<absolute path>` file reference), `trash_file`,
    `get_file_metadata`, `download_file_content`, `search_files`, `update_file` (metadata only, **cannot replace
    content**).
  - **The connector can only see files it created itself.** Files Colab writes are invisible to it. Workaround used:
    create a placeholder file via the connector (e.g. `results_bundle.zip`, id `1BqSmA5TmrxQH3tRBjx7kpa6do82UZkGV`),
    have Colab overwrite its content (`cat /tmp/r.zip > results_bundle.zip` keeps the file id), then download it.
  - To send code/data to Colab: zip locally (scratchpad), upload as `update_bundle.zip`, the notebook unpacks it.
- **Colab specifics:** free tier allows **one session**; a stale runtime must be ended via Runtime > Manage sessions.
  The "Permit this notebook to access your Google Drive files?" prompt must be approved by the user (Claude must not
  grant OAuth). The prompt times out if not answered; then the mount fails and the notebook must be rerun.
  Long `browser_batch` waits (>~90 s) sometimes lose the connection; read outputs with
  `javascript_tool` over `document.querySelectorAll('pre')`, or Colab's Terminal panel.

---

## 4. Changes made in this session (all committed in `08b8880` / `98d4d03` unless noted)

Created:
- `TEST ENV/approaches/ca2fl_client_cache.ipynb`: same cell layout as other approach notebooks (title/idea/how it
  works/callouts; `%run ../simulator.ipynb`; one class cell; `results = run(CA2FLClientCache())`; quick-look table).
- `TEST ENV/experiments/cifar10_four_approaches/ca2fl_client_cache/README.md` and `algorithm.png`.
- `TEST ENV/experiments/cifar10_four_approaches/approaches_new/{ca2fl_client_cache,fedasync}.ipynb`.
- New raw/log files in each experiment: `ca2fl_client_cache_seed1_{metrics,updates}.csv`,
  `fedasync_rho=0.005_seed1_{metrics,updates}.csv`, matching logs.

Modified:
- `TEST ENV/approaches/fedasync.ipynb`: added `rho = 0.0` and `local_loss` (proximal term; anchor tensors cached per
  job on the client as `client.anchor`, keyed by `client.anchor_of is client.start_state`); updated Caution and Tip
  callouts.
- `run_experiments.py`: approach specs with parameters (`make_approach`), new default `APPROACHES`, log naming.
- `make_report.py`: five runs in `ORDER/SHORT/COLORS`; regex replacement of compare's `ORDER` line (fixes duplicated
  lines, see section 6); rotated bar labels; README approach list built from runs; extra README note on FedAsync and
  client-side CA2FL; returns `runs` from `key_metrics`.
- `colab_run.ipynb`: rewritten (bundle, `approaches_new`, Drive data cache, symlinked script path, results bundle).
- `README.md` of the experiment folder: five approaches, results table, Correction callout about FedAsync.
- All three experiment reports regenerated (on Colab).

Deleted:
- `experiments/cifar10_four_approaches/exp4/` (merged into exp3) and `settings_exp4.yaml`.
- `experiments/cifar10_four_approaches/exp3_ca2fl_rerun/` (**deleted in the user's commit `98d4d03`, not by Claude
  as far as the session record shows**; see section 7).

Not in Git but changed on Drive (user's Drive):
- Trashed: Drive `exp4/` folder, superseded `update_bundle.zip` and `colab_run_new.ipynb` copies.
- Still present, safe to delete: `colab_run_new.ipynb` (id `10H2BxFXbKjHINojRL82EPHpaNSEs9YZv`),
  `results_bundle.zip`, `update_bundle.applied.zip`, `make_report_fixed.py` was renamed on Colab to
  `make_report.py` (overwrote the old one).
- The old Drive copies of `run_experiments.py`, `make_report.py`, `colab_run.ipynb` (older `results/<exp>` layout)
  were overwritten by the update bundle with the current versions.

---

## 5. Decisions and reasoning

### Client-side CA2FL: algorithm validation (user's pseudocode, `ca2fl_client_cache/algorithm.png`)
- Client `i` keeps `h_i` (its last update), uploads `y_i = Delta_i - h_i`, sets `h_i = Delta_i`.
- Server accumulates `Delta_t += y_i`, `S_t += {i}`; when `m = M`: `v = h + Delta_t/|S_t|`,
  `x += eta * v`, `h += Delta_t / N`, reset.
- **Equivalent to server-side CA2FL** when no client appears twice in a buffer: `v` equals CA2FL's calibrated step,
  and `h += Delta/N` keeps `h` = mean of all client caches without storing them. With a repeated client, uploads
  telescope to `Delta_new - h_old` and `|S|` counts it once; `h` stays exact (server-side CA2FL calibrates both
  deltas against the old cache instead).
- Pseudocode notes reported to the user: `S_1` not initialised, initial broadcast to `M_c` clients missing, client
  `t` is the trained version not server `t`, `Delta` overloaded; assumes no lost uploads and stateful clients.
- Benefit: server holds 2 model-sized tensors (+ buffer) instead of N+1; needs only the sum of uploads, so it is
  compatible with secure aggregation.
- Implementation choice: the cache lives on the **client object** via `client_mixins = (CachingClient,)`, which
  overrides `make_update` and attaches `u.y`. This keeps the simulator unchanged and makes the server-memory metric
  honest (client caches are not in `vars(approach)`).
- Same hyperparameters as `ca2fl` (`buffer_size=5`, `server_rate=0.5`) so the two are directly comparable.

### FedAsync
- The user first asked for "pure" async (no staleness correction), then supplied the paper (Xie, Koyejo, Gupta,
  *Asynchronous Federated Optimization*, OPT2020, https://opt-ml.org/oldopt/papers/2020/paper_28.pdf) and finally
  said: **"follow what the paper does exactly"**.
- Paper: Algorithm 1 mixes each arriving model immediately (`x_t = (1-a) x_{t-1} + a x_new`), clients solve a
  regularised local problem with `rho/2 ||x - x_t||^2`, optional adaptive `a = alpha * s(t - tau)`. CIFAR-10 setting
  (page 5): `gamma = 0.1`, `rho = 0.005`, `alpha` 0.6 or 0.9, Poly `a = 0.5`; the paper says adaptive alpha always
  helps.
- Chosen: `FedAsync(rho=0.005)` = alpha 0.6, polynomial staleness `power = 0.5` (FedAsync+Poly), rho 0.005.
  The existing `fedasync` lacked only rho. **Departure from the paper:** lr, epochs, batch size are the shared
  experiment settings (lr 0.03, not gamma 0.1), as for every approach.
- Old `fedasync` CSVs kept in `raw/` but excluded from reports via `ORDER`.

### Experiment hygiene
- Settings files are never edited; new runs reuse existing settings so fingerprints match and old results are reused.
- Approach-specific parameters stay in approach notebooks, not in settings (CLAUDE.md rule).
- `rho` defaults to 0 so the existing `fedasync` behaviour and results are identical.
- Raw results are never deleted; superseded runs are excluded from reports instead.

---

## 6. Problems encountered and outcomes

| Problem | Cause | Outcome |
|---|---|---|
| CA2FL collapses in exp3 (29.9% vs FedBuff 63.5%) | known from earlier work: `server_rate=0.5` too large for 50 concurrent clients, cached updates re-applied without staleness discount | unchanged; client-side variant inherits it (32.3%). Diagnosis in `exp3_ca2fl_check/` |
| `StopIteration` finding `ROOT` on Colab | `!python exp4/run_exp4.py` with relative path; Colab's cwd resolves the symlink to the Drive path, which has no `settings.yaml` parent | always call scripts via the absolute symlinked path `"{EXPERIMENT}/..."` |
| CIFAR-10 download took 31 min | slow Toronto server | dataset cached on Drive at `MyDrive/FL data/` and copied in |
| Drive connector cannot see Colab-written files | connector only sees files it created | placeholder-file trick (section 3) |
| Old Drive scripts used an older layout (`results/<exp>`, `report/<exp>`) | Drive copy was stale | update bundle overwrote them |
| Colab "Too many sessions" | free tier = 1 session | ended stale runtimes (only ones Claude started) via Manage sessions |
| Drive mount prompt timed out | prompt unanswered | user approved; rerun |
| Duplicated lines/rows in reports | first fix prepended ORDER to compare's own ORDER list, so sync/fedbuff/ca2fl appeared twice | replaced the whole ORDER line with a regex; reports rebuilt on Colab |
| Overlapping bar labels in `key_metrics.png` | long names | shorter `SHORT` labels, rotated 15 degrees |
| Local `pip install` | started, user aborted ("We won't be running anything locally") | stopped; nothing installed |

---

## 7. Current state, known issues, things needing attention

1. **`exp3_ca2fl_rerun/` is gone** (deleted in `98d4d03`) but still referenced in:
   `experiments/cifar10_four_approaches/README.md` (line ~69, folder table),
   `run_ca2fl_check.py` (`FOLDER["ca2fl"]`), `make_ca2fl_check_report.py` (rerun entry),
   `exp3_ca2fl_check/README.md`. Its result (35.8%) is also cited in `exp3_ca2fl_check/README.md` and
   `ca2fl_client_cache/README.md`.
   Recoverable: `git checkout 08b8880 -- "TEST ENV/experiments/cifar10_four_approaches/exp3_ca2fl_rerun"`.
   **Ask the user** whether the deletion was intended before restoring or editing references.
2. **`TEST ENV/compare.ipynb` `ORDER`** lacks `ca2fl_client_cache` and `fedasync_rho=0.005` (an edit made earlier
   in the session is not in the committed file). CLAUDE.md requires appending new approach names. Reports are
   unaffected because `make_report.py` overrides `ORDER`.
3. `TEST ENV/run_all.ipynb` has an uncommitted kernel-metadata change (harmless).
4. One seed per run: differences of a few points between close approaches are noise (e.g. exp2 CA2FL 57.6% vs client
   61.35% at the last evaluation, but second-half means 55.71% vs 55.59%).
5. Drive leftovers listed in section 4.
6. The Colab runtime from the last run may still be connected (it times out on its own).
7. A forked session exists: "CA2FL client-side cache implementation (fork)" (`local_d450d2a7-ae57-44b2-8edf-f1e25154b115`);
   its state is unknown here **(unverified)**.

### Final results (1000 simulated s, seed 1; worst-10% client accuracy in brackets)

| Approach | exp1 | exp2 | exp3 |
|---|---|---|---|
| Sync FedAvg | 51.00 (35.15) | 31.75 (3.88) | 29.05 (6.34) |
| FedAsync (paper) | 63.90 (55.16) | 48.00 (23.07) | 56.65 (32.31) |
| FedBuff K=5 | 67.90 (60.99) | 52.65 (28.77) | 63.45 (43.26) |
| CA2FL K=5 | 66.95 (60.30) | 57.60 (42.67) | 29.85 (4.76) |
| CA2FL client K=5 | 65.95 (59.99) | 61.35 (51.57) | 32.30 (13.85) |

Client-side vs server-side CA2FL: identical update schedules in all three experiments; buffers with a repeated client:
1/421 (exp1), 1/439 (exp2), 0/1,469 (exp3). Server memory 7 vs 106 models; server time per update 1.07 vs 6.01 ms
(exp1), 1.13 vs 6.17 (exp2), 0.56 vs 3.97 (exp3). Old `fedasync` (no rho): 63.05 / 49.20 / 57.40.

---

## 8. Next steps (prioritised)

1. Ask the user about `exp3_ca2fl_rerun/`; then either restore it from `08b8880` or remove the stale references
   (four files listed in section 7).
2. Append `"fedasync_rho=0.005"` and `"ca2fl_client_cache"` to `ORDER` in `TEST ENV/compare.ipynb` cell 2
   (CLAUDE.md convention); keep the rest of the notebook unchanged.
3. If the user wants stronger conclusions: add seeds (e.g. `seeds: [1, 2, 3]`). **This changes nothing in the
   fingerprint** (`seeds` is excluded from `settings_id`) but **editing settings files needs the user's permission**.
   Run via `colab_run.ipynb`; `run_experiments.py` skips finished jobs.
4. Optional, only if asked: a stable configuration of CA2FL at 50 concurrent clients (e.g. `server_rate=0.2` or
   staleness scaling, as in `exp3_ca2fl_check`) for both CA2FL variants.
5. Optional cleanup of Drive leftovers (ask first; trash, not permanent delete).
6. Commit/push only when the user asks (branch `async-de-optimization`).

### How to run new jobs (procedure that worked)
1. Edit code locally (no local execution). Copy changed approach notebooks to `approaches_new/`.
2. Zip changed files (paths relative to the experiment folder) into the scratchpad as `update_bundle.zip`; upload to
   the Drive folder with the connector; create a placeholder `results_bundle.zip` if needed.
3. In the user's Chrome (Claude in Chrome tools), open `colab_run.ipynb` from Drive, Runtime > Run all; ask the user
   to approve the Drive prompt; set `EXPERIMENTS` / `APPROACHES` in cell 5 as needed.
4. Poll with short waits; read output via JavaScript on `pre` elements or Colab's Terminal.
5. Download `results_bundle.zip` with the connector, unzip into the scratchpad, verify (existing raw files byte-equal,
   `settings.yaml` equal to `settings_<exp>.yaml`), then copy into the local experiment folders.

---

## 9. Important instructions and conventions from the user

- **Do not run anything locally and do not install packages.** Run experiments on **Colab via the user's Chrome**.
  Notify the user when access/approval is needed (Drive OAuth prompt, sign-ins).
- **CIFAR-10 is already on Drive** (`MyDrive/FL data/`); never redownload.
- **Colab allows only one session**; act accordingly (end stale sessions Claude started; ask before ending others).
- **Do not change experiment settings.** Keep exactly three experiment folders with their existing settings, each
  with the five approaches listed in section 1.
- **Do not rerun existing experiments** unless an implementation is wrong (the user only allowed reruns of the async
  approach and the new CA2FL runs).
- **FedAsync must follow the paper exactly** (Xie et al., link above).
- From `TEST ENV/CLAUDE.md`:
  - New approach = `approaches/<short_snake_name>.ipynb` with the fixed cell layout; one `Approach` subclass with
    `name`, `label`, commented class-attribute parameters.
  - Style: professional and plain, **no emojis**; callouts only `> **Note:**`, `> **Important:**`,
    `> **Caution:**`, `> **Tip:**`, `> **Correction:**`.
  - Do not edit `settings.yaml` (or settings presets) unless asked; approach parameters belong in the notebook.
  - Do not change `simulator.ipynb` for one approach; use hooks/mixins; existing approaches must give identical
    results.
  - Never delete files in `results/`.
  - Plots keep the original style (plain matplotlib, `marker="o", markersize=3`, grid alpha 0.3, legend fontsize 8,
    dpi 150). Append new approach names to `ORDER` in `compare.ipynb`.
- General: commit/push only when asked; confirm before destructive actions; treat user data on Drive carefully
  (trash rather than delete).
