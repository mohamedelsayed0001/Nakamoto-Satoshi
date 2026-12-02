# FL lab

Event-driven simulator for comparing asynchronous federated learning methods. Everything is a notebook.

```
TEST ENV/
├── settings.yaml              shared conditions for ALL approaches: the file to edit (dataset, clients, devices, budget, seeds)
├── settings_cifar10.yaml      preset: CIFAR-10, 100 clients, 20 training at once (the papers' common setting)
├── simulator.ipynb            the shared engine; every approach runs it with  %run ../simulator.ipynb
├── hierarchical_simulator.ipynb   adds groups of clients (tiers, coalitions): FedAT, FedCure
├── extended_simulator.ipynb       adds a hook during a client's local training: FedASMU
├── approaches/                one notebook per approach: open it and Run All
│   ├── sync_fedavg.ipynb          synchronous FedAvg (baseline)
│   ├── fedasync.ipynb             FedAsync: model mixing (Xie et al. 2019)
│   ├── async_delta.ipynb          delta update without a buffer (the original notebooks 02 and 03)
│   ├── buffered_fedavg.ipynb      naive buffered averaging (notebook 04)
│   ├── fedbuff.ipynb              FedBuff as in the paper (Nguyen et al. 2022)
│   ├── fedbuff_weighted.ipynb     FedBuff variant with normalised sample weights (notebook 05)
│   ├── ca2fl.ipynb                CA2FL (Wang et al. 2024)
│   ├── fadas.ipynb                FADAS (Wang et al. 2024)
│   ├── fedat.ipynb                FedAT (Chai et al. 2021)
│   ├── fedcure.ipynb              FedCure (Chen et al. 2025)
│   └── fedasmu.ipynb              FedASMU (Liu et al. 2024)
├── run_all.ipynb              runs every approach notebook under the chosen settings file
├── compare.ipynb              reads the results of one settings file: tables (mean ± std over seeds), plots, cost
├── tuning.ipynb               tunes the shared client settings for the baseline; writes them into settings.yaml
├── tuning_approaches.ipynb    tries the same grid of server steps for every approach (validation score)
├── paper_*_vs_fedbuff.ipynb   one paper's own setting, to check that paper's claim
├── CLAUDE.md                  instructions an AI assistant follows to add a new approach
└── results/                   settings.yaml -> results/ ; settings_<name>.yaml -> results/<name>/
```

## Use
1. **Choose the experiment:** edit `settings.yaml`, or pick a preset with `SETTINGS_FILE` at the top of `run_all.ipynb` and `compare.ipynb`.
2. **One approach:** open `approaches/<name>.ipynb` and run all cells.
3. **All approaches:** open `run_all.ipynb` and run it.
4. **Compare:** open `compare.ipynb` and run it.

Install the packages in `requirements.txt` into a `.venv` and select it as the notebook kernel.

## Time is in real seconds
The clock is simulated, but its unit is real: how long one training batch takes is measured once on
this machine (`results/calibration.json`), scaled by `device_slowdown` and each client's speed, and the
network time is the model size divided by each client's link speed. The simulated time is what a
deployment of those devices would take. See `simulator.ipynb`, section 3.

## Comparing fairly
* Every approach gets the same budget of simulated time (`max_time`) and the same client sampling (`concurrency`).
* `compare.ipynb` only compares results made with the **current** contents of the settings file.
* Use 3+ seeds and read the `±`: approaches whose ranges overlap are not separated by the experiment.
* Run `tuning_approaches.ipynb` after changing the settings: the best server step differs per dataset.
