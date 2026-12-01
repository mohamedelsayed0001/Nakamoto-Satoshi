"""Collect the baseline and every attack experiment under results/ into one Excel workbook.

Sheets:
  Baseline_Rounds   per-round FedKD metrics (no attack)
  Baseline_Clients  per-driver accuracy of the final global student and private teacher
  Baseline_Summary  final and best values (formulas over Baseline_Rounds)
  <exp>             one row per attack (client x setting) + per-setting averages (formulas)
  <exp>_Images      ground truth vs. reconstruction grids
Experiments are folders under results/ containing results.jsonl (searched recursively).

usage: python tools/export_excel.py [--results results] [--out results/fedkd_gia_results.xlsx]
"""
import argparse
import glob
import io
import json
import os

from openpyxl import Workbook
from openpyxl.drawing.image import Image as XLImage
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from PIL import Image
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dp import gaussian_epsilon  # noqa: E402

FONT = "Arial"
HEAD_FILL = PatternFill("solid", start_color="DDEBF7")
SETTING_NAMES = {"none": "S1 no teacher (CE only)", "dinov2": "S2 DINOv2 ViT-B/14 surrogate",
                 "vitb": "S3 unused ImageNet ViT-B/16 surrogate",
                 "none_20k": "S1_full no teacher, 20k iterations",
                 "dinov2_20k": "S2_full DINOv2 surrogate, 20k iterations"}


def style_header(ws, row, ncols):
    for c in range(1, ncols + 1):
        cell = ws.cell(row=row, column=c)
        cell.font = Font(name=FONT, bold=True)
        cell.fill = HEAD_FILL
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)


def write_table(ws, start_row, headers, rows, formats=None):
    for j, h in enumerate(headers, 1):
        ws.cell(row=start_row, column=j, value=h)
    style_header(ws, start_row, len(headers))
    for i, r in enumerate(rows, start_row + 1):
        for j, v in enumerate(r, 1):
            cell = ws.cell(row=i, column=j, value=v)
            cell.font = Font(name=FONT)
            if formats and formats.get(j):
                cell.number_format = formats[j]
    for j in range(1, len(headers) + 1):
        ws.column_dimensions[get_column_letter(j)].width = max(12, min(40, len(str(headers[j - 1])) + 4))
    return start_row + len(rows)


def baseline_sheets(wb, run_dir, prefix="Baseline", note=None):
    recs = [json.loads(l) for l in open(os.path.join(run_dir, "metrics.jsonl"))]
    ws = wb.create_sheet(f"{prefix}_Rounds")
    headers = ["Round", "Global student acc", "Global student macro-F1", "Mean per-client student acc (held-out drivers for State Farm)",
               "Mean private teacher acc", "Round time (min)", "Mean private teacher macro-F1"]
    rows = [[r["round"], r["global_student_acc"], r["global_student_macro_f1"], r["mean_client_student_acc"],
             r["mean_client_teacher_acc"], r["round_seconds"] / 60, r.get("mean_client_teacher_macro_f1")]
            for r in recs]
    pct = {2: "0.00%", 3: "0.0000", 4: "0.00%", 5: "0.00%", 6: "0.0", 7: "0.0000"}
    last = write_table(ws, 1, headers, rows, pct)
    ws.freeze_panes = "A2"

    wc = wb.create_sheet(f"{prefix}_Clients")
    final = recs[-1]["per_client"]
    rows = [[cid, v.get("student_acc", v.get("student_local_test_acc")), v["teacher_test_acc"], v["train_acc_s"],
             v["train_acc_t"], f"=E{i}-C{i}"]
            for i, (cid, v) in enumerate(sorted(final.items()), 2)]
    write_table(wc, 1, ["Client", f"Global student acc on this client's local test (round {recs[-1]['round']})",
                        "Private teacher acc on its test data (not trained on)",
                        "Student acc on own training images", "Teacher acc on own training images",
                        "Teacher overfitting gap (train - test)"],
                rows, {2: "0.00%", 3: "0.00%", 4: "0.00%", 5: "0.00%", 6: "0.00%"})
    wc.freeze_panes = "A2"
    held = recs[-1].get("per_heldout_driver")
    if held:
        wh = wb.create_sheet(f"{prefix}_HeldOut")
        write_table(wh, 1, ["Held-out driver (never trained on)", "Global student acc (round 30)", "Images"],
                    [[d, v["student_acc"], v["n"]] for d, v in sorted(held.items())], {2: "0.00%"})

    s = wb.create_sheet(f"{prefix}_Summary")
    n = last  # last data row in Baseline_Rounds
    items = [
        ("Final global student acc", f"={prefix}_Rounds!B{n}", "0.00%"),
        ("Final global student macro-F1", f"={prefix}_Rounds!C{n}", "0.0000"),
        ("Final mean private teacher acc", f"={prefix}_Rounds!E{n}", "0.00%"),
        ("Best global student acc", f"=MAX({prefix}_Rounds!B2:B{n})", "0.00%"),
        ("Best global student macro-F1", f"=MAX({prefix}_Rounds!C2:C{n})", "0.0000"),
        ("Best mean private teacher acc", f"=MAX({prefix}_Rounds!E2:E{n})", "0.00%"),
        ("Final mean private teacher macro-F1", f"={prefix}_Rounds!G{n}", "0.0000"),
        ("Total training time (h)", f"=SUM({prefix}_Rounds!F2:F{n})/60", "0.00"),
    ]
    write_table(s, 1, ["Metric", "Value"], [])
    for i, (k, f, fmt) in enumerate(items, 2):
        s.cell(row=i, column=1, value=k).font = Font(name=FONT)
        c = s.cell(row=i, column=2, value=f)
        c.font = Font(name=FONT)
        c.number_format = fmt
    s.column_dimensions["A"].width = 34
    s.cell(row=len(items) + 3, column=1,
           value=note or "Setting: 21 clients (one per driver; p064, p066, p072, p075, p081 held out as unseen test drivers), 30 rounds x 5 local epochs, batch 8, ViT-B mentor / ViT-S "
                 "mentee, full FedKD loss, no SVD compression. Accuracy and F1 are measured on the held-out drivers.").font = Font(name=FONT, italic=True)


def experiment_sheets(wb, name, files):
    recs = [dict(json.loads(l), run=os.path.basename(os.path.dirname(f))) for f in files for l in open(f)]
    recs.sort(key=lambda r: (r["run"], list(SETTING_NAMES).index(r["setting"]) if r["setting"] in SETTING_NAMES else 9, r["client"]))
    cfgs = {}
    for f in files:
        cp = os.path.join(os.path.dirname(f), "config.json")
        if os.path.exists(cp):
            c = json.load(open(cp))
            cfgs[os.path.basename(os.path.dirname(f))] = {k: c[k] for k in ("iterations", "num_seeds", "lr", "alpha_tv",
                                                                          "alpha_l2", "alpha_group", "alpha_noise") if k in c}

    ws = wb.create_sheet(name[:31])
    headers = ["Setting", "Client", "Run (config folder)", "Label restoration acc", "PSNR consensus (dB)", "PSNR best seed (dB)",
               "PSNR gray floor (dB)", "Consensus - floor (dB)", "Final grad-match loss (best seed)", "Time (min)"]
    rows = []
    for i, r in enumerate(recs, 2):
        rows.append([SETTING_NAMES.get(r["setting"], r["setting"]), r["client"], r["run"], r["label_acc"],
                     r["psnr_consensus"], r["psnr_best_seed"], r.get("psnr_gray_floor"),
                     f"=E{i}-G{i}" if "psnr_gray_floor" in r else None, min(r["final_grad_loss"]), r["seconds"] / 60])
    last = write_table(ws, 1, headers, rows, {4: "0.0%", 5: "0.00", 6: "0.00", 7: "0.00", 8: "0.00", 9: "0.0000",
                                               10: "0.0"})
    ws.column_dimensions["A"].width = 34
    ws.freeze_panes = "A2"

    # Per-setting averages.
    r0 = last + 3
    ws.cell(row=r0 - 1, column=1, value="Averages per setting").font = Font(name=FONT, bold=True)
    sum_headers = ["Setting", "Attacks", "Label restoration acc", "PSNR consensus (dB)", "PSNR best seed (dB)",
                   "PSNR gray floor (dB)", "Consensus - floor (dB)"]
    write_table(ws, r0, sum_headers, [])
    settings = [s for s in SETTING_NAMES if any(r["setting"] == s for r in recs)]
    rng = lambda col: f"{col}$2:{col}${last}"  # noqa: E731
    for k, s in enumerate(settings, r0 + 1):
        label = SETTING_NAMES[s]
        ws.cell(row=k, column=1, value=label).font = Font(name=FONT)
        ws.cell(row=k, column=2, value=f'=COUNTIF({rng("A")},A{k})')
        for col_idx, src in zip(range(3, 8), "DEFGH"):
            c = ws.cell(row=k, column=col_idx, value=f'=AVERAGEIFS({rng(src)},{rng("A")},A{k})')
            c.number_format = "0.0%" if src == "D" else "0.00"
            c.font = Font(name=FONT)

    note_row = r0 + len(settings) + 2
    notes = [
        "Threat model: honest-but-curious server sees one client's student gradient for one local step "
        "(batch 8, distinct labels, round-30 global student). Private teacher and projector are unknown to the attacker.",
        "PSNR: images in [0,1], reconstructions matched one-to-one to ground truth (Hungarian), averaged over the batch. "
        "Consensus = pixel mean over seeds; best seed = lowest gradient-matching loss (attacker-selectable).",
        "Gray floor: PSNR of a uniform gray image; a reconstruction below it carries no recoverable pixel information.",
    ] + [f"Run {k}: {json.dumps(v)}" for k, v in sorted(cfgs.items())]
    for i, t in enumerate(notes):
        ws.cell(row=note_row + i, column=1, value=t).font = Font(name=FONT, italic=True)

    # Images.
    pngs = sorted(p for f in files for p in glob.glob(os.path.join(os.path.dirname(f), "*.png")))
    if pngs:
        wi = wb.create_sheet((name + "_Images")[:31])
        wi.cell(row=1, column=1, value="Each grid: row 1 = actual batch, row 2 = consensus reconstruction, "
                                       "row 3 = best-seed reconstruction").font = Font(name=FONT, bold=True)
        row = 3
        for p in pngs:
            stem = os.path.basename(p)[:-4]
            setting, client = stem.split("_", 1)
            run = os.path.basename(os.path.dirname(p))
            wi.cell(row=row, column=1, value=f"{SETTING_NAMES.get(setting, setting)} - client {client} - run {run}").font = Font(name=FONT, bold=True)
            # Embed a downscaled JPEG copy so the workbook stays small; full-size PNGs stay in results/.
            im = Image.open(p).convert("RGB")
            w, h = im.size
            small = im.resize((1100, int(1100 * h / w)), Image.LANCZOS)
            buf = io.BytesIO()
            small.save(buf, format="JPEG", quality=85)
            buf.seek(0)
            img = XLImage(buf)
            img.width, img.height = small.size
            wi.add_image(img, f"A{row + 1}")
            row += int(img.height / 20) + 4


def comparison_sheet(wb, results_dir, prefix="gi_s"):
    """Client x setting comparison over the full attack runs (folders starting with `prefix`)."""
    res = {}
    for exp in [e for e in sorted(os.listdir(results_dir)) if not e.startswith("old_")]:
        if not (exp.startswith(prefix) or exp in ("S1_full", "S2_full")):
            continue
        for f in glob.glob(os.path.join(results_dir, exp, "**", "results.jsonl"), recursive=True):
            for l in open(f):
                r = json.loads(l)
                key = {"S1_full": "none_20k", "S2_full": "dinov2_20k"}.get(exp, r["setting"])
                res.setdefault(r["client"], {})[key] = r
    if not res:
        return
    settings = [s for s in SETTING_NAMES if any(s in v for v in res.values())]
    ws = wb.create_sheet("GI_Comparison", 0)
    headers = ["Client", "PSNR gray floor (dB)"]
    for s in settings:
        headers += [f"{s}: PSNR consensus (dB)", f"{s}: gain over floor (dB)", f"{s}: PSNR best seed (dB)"]
    clients = sorted(res)
    rows = []
    for i, c in enumerate(clients, 2):
        floor = next(iter(res[c].values()))["psnr_gray_floor"]
        row = [c, floor]
        for j, s in enumerate(settings):
            col = get_column_letter(3 + 3 * j)
            r = res[c].get(s)
            row += [r["psnr_consensus"] if r else None, f"={col}{i}-$B{i}" if r else None,
                    r["psnr_best_seed"] if r else None]
        rows.append(row)
    last = write_table(ws, 1, headers, rows, {k: "0.00" for k in range(2, len(headers) + 1)})
    mean_row, above_row = last + 1, last + 2
    ws.cell(row=mean_row, column=1, value="Mean").font = Font(name=FONT, bold=True)
    ws.cell(row=above_row, column=1, value="Clients above floor").font = Font(name=FONT, bold=True)
    for k in range(2, len(headers) + 1):
        col = get_column_letter(k)
        c = ws.cell(row=mean_row, column=k, value=f"=AVERAGE({col}2:{col}{last})")
        c.number_format, c.font = "0.00", Font(name=FONT, bold=True)
    for j in range(len(settings)):
        col = get_column_letter(4 + 3 * j)
        ws.cell(row=above_row, column=4 + 3 * j, value=f'=COUNTIF({col}2:{col}{last},">0")').font = Font(name=FONT, bold=True)
    notes = ["Settings: " + "; ".join(f"{s} = {SETTING_NAMES[s]}" for s in settings),
             "Gain over floor = consensus PSNR minus PSNR of a uniform gray image (no-information reference).",
             "All attacks: round-30 victim gradient, batch 8, 2 seeds, TV 1, no Langevin noise; 4000 iterations "
             "except the _20k columns (S1_full / S2_full: 20000 iterations, 6 clients)."]
    for i, t in enumerate(notes, above_row + 2):
        ws.cell(row=i, column=1, value=t).font = Font(name=FONT, italic=True)
    ws.freeze_panes = "B2"


DP_RUNS = [("State Farm (frozen teacher)", "statefarm_baseline_frozen", "dp_sf_s1em"),
           ("CIFAR-100 v3 (frozen teacher)", "cifar100_baseline_frozen", "dp_c100_s1em")]


def dp_sheets(wb, results_dir):
    """Client-side Gaussian defense sweep: one row per (dataset, sigma); sigma 0 = undefended baseline."""
    runs = []
    for ds, base, stem in DP_RUNS:
        for sigma_tag, folder in [("0", base)] + [(f"1e-{k}", f"{stem}{k}") for k in (4, 3, 2)]:
            path = os.path.join(results_dir, folder, "run", "metrics.jsonl")
            if os.path.exists(path):
                runs.append((ds, sigma_tag, folder, [json.loads(l) for l in open(path) if l.strip()]))
    if not runs:
        return
    rows = []
    for ds, sigma_tag, folder, recs in runs:
        cfg_p = os.path.join(results_dir, folder, "run", "config.json")
        cfg = json.load(open(cfg_p)) if os.path.exists(cfg_p) else {}
        last = recs[-1]
        # Recomputed with the exact optimum over alpha (runs logged a coarse-grid value that was slightly larger).
        eps = gaussian_epsilon(cfg["sigma"], len(recs), cfg.get("dp_delta", 1e-5))[0] \
            if cfg.get("defense") == "gaussian" else None
        rows.append([ds, float(sigma_tag), cfg.get("clip") if cfg.get("defense") == "gaussian" else None,
                     eps if eps not in (None, float("inf")) else "no DP", last["global_student_acc"],
                     max(r["global_student_acc"] for r in recs), last.get("global_student_macro_f1"),
                     last.get("mean_client_student_acc"), last.get("mean_client_teacher_acc"),
                     last.get("mean_update_norm"), folder])
    ws = wb.create_sheet("DP_Sweep")
    write_table(ws, 1, ["Dataset", "Noise multiplier sigma", "Clip C (training update)",
                        "Client-level epsilon after 30 rounds (delta 1e-5)", "Final global student acc",
                        "Best global student acc", "Final global student macro-F1", "Mean per-client student acc",
                        "Mean private teacher acc", "Mean pre-clip update norm (round 30)", "Results folder"],
                rows, {2: "0.0E+00", 4: "0.00E+00", 5: "0.00%", 6: "0.00%", 7: "0.0000", 8: "0.00%", 9: "0.00%", 10: "0.00"})
    ws.cell(row=len(rows) + 3, column=1,
            value="Defense: each client clips its whole released student update to L2 <= C and adds N(0, (sigma C)^2) "
                  "to every coordinate (Camel / DP-FedAvg style client-side Gaussian mechanism). Epsilon: client-level "
                  "local DP of a client's entire local dataset against the server, RDP composition over 30 releases, "
                  "no subsampling or shuffling amplification. The noise norm is about sigma * C * 4,600 (21.3M student "
                  "parameters), so only very small sigma keeps accuracy, and the formal epsilon there is vacuous; "
                  "the protection is measured empirically by the attack PSNR.").font = Font(name=FONT, italic=True)
    wr = wb.create_sheet("DP_Rounds")
    n = max(len(r[3]) for r in runs)
    headers = ["Round"] + [f"{ds.split(' (')[0]} sigma={s}" for ds, s, _, _ in runs]
    rows = [[i + 1] + [recs[i]["global_student_acc"] if i < len(recs) else None for _, _, _, recs in runs]
            for i in range(n)]
    write_table(wr, 1, headers, rows, {c: "0.00%" for c in range(2, len(headers) + 1)})
    wr.freeze_panes = "B2"


DPSGD_RUNS = [("eps 1, full model", "dpsgd_c100_eps1", None),
              ("eps 8, full model", "dpsgd_c100_eps8", None),
              ("eps 8, last block only", "dpsgd_c100_eps8_small", "DP_C100_dpsgd_eps8")]


def dpsgd_sheet(wb, results_dir):
    """Record-level DP-SGD on CIFAR-100 v3: accuracy, privacy and (where run) attack leakage."""
    def gain(prefix, setting):
        vals = []
        for c in ("c01", "c02"):
            f = os.path.join(results_dir, f"{prefix}_{setting}_full", c, "results.jsonl")
            if not os.path.exists(f):
                return None
            r = [json.loads(l) for l in open(f) if l.strip()][-1]
            vals.append(r["psnr_consensus"] - r["psnr_gray_floor"])
        return sum(vals) / len(vals)

    rows = []
    for name, folder, atk in DPSGD_RUNS:
        path = os.path.join(results_dir, folder, "run", "metrics.jsonl")
        if not os.path.exists(path):
            continue
        recs = [json.loads(l) for l in open(path) if l.strip()]
        cfg = json.load(open(os.path.join(results_dir, folder, "run", "config.json")))
        last = recs[-1]
        rows.append([name, cfg.get("dp_epsilon"), last.get("dp_epsilon"), cfg.get("dp_sigma"), cfg.get("dp_clip"),
                     cfg.get("dp_batch_size"), cfg.get("student_trainable_blocks"), cfg.get("lr"),
                     last["global_student_acc"], max(r["global_student_acc"] for r in recs),
                     last.get("mean_client_teacher_acc"), last.get("dp_frac_clipped"),
                     gain(atk, "S1") if atk else "not attacked", gain(atk, "S2") if atk else "not attacked", folder])
    if not rows:
        return
    ws = wb.create_sheet("DPSGD")
    write_table(ws, 1, ["Run", "Target epsilon", "Accounted epsilon after 30 rounds", "Noise multiplier sigma",
                        "Per-image clip C", "Expected batch", "Student trainable blocks (-1 = all)", "Student lr",
                        "Final global student acc", "Best global student acc", "Mean private teacher acc",
                        "Fraction of per-image grads clipped", "Attack gain S1 (dB, mean c01/c02)",
                        "Attack gain S2 (dB, mean c01/c02)", "Results folder"],
                rows, {3: "0.00", 4: "0.000", 9: "0.00%", 10: "0.00%", 11: "0.00%", 12: "0.00%", 13: "0.00", 14: "0.00"})
    ws.cell(row=len(rows) + 3, column=1,
            value="Record-level DP-SGD (Abadi et al. 2016) inside each client's local FedKD training: Poisson sampling "
                  "q = 64/1333, per-image gradient over teacher + student + projector jointly, clip to C, sum, add "
                  "N(0, (sigma C)^2), divide by 64, AdamW. Epsilon per client, per image, whole 30-round run (630 "
                  "steps), delta 1e-5, subsampled-Gaussian RDP accountant. Attack: round-30 victim gradient = one "
                  "DP-SGD step on a batch of 8 (single-step epsilon 4.91 at eps-8 sigma), GradInversion 20k "
                  "iterations, 2 seeds. Gain = consensus PSNR minus gray-image PSNR.").font = Font(name=FONT, italic=True)


def seeds_and_early_sheets(wb, results_dir):
    """State Farm sigma=1e-2 seed repeats, and round-2 (early) attack leakage vs sigma."""
    def last5(folder):
        f = os.path.join(results_dir, folder, "run", "metrics.jsonl")
        if not os.path.exists(f):
            return None
        recs = [json.loads(l) for l in open(f) if l.strip()]
        return sum(r["global_student_acc"] for r in recs[-5:]) / 5

    rows = []
    for name, base in [("FedAvg (student only)", "fedavg_sf_s1em2"),
                       ("FedKD without hidden-state loss", "fedkd_nohid_sf_s1em2")]:
        vals = [last5(base), last5(base + "_seed43"), last5(base + "_seed44")]
        got = [v for v in vals if v is not None]
        mean = sum(got) / len(got)
        sd = (sum((v - mean) ** 2 for v in got) / (len(got) - 1)) ** 0.5 if len(got) > 1 else None
        rows.append([name, *vals, mean, sd, len(got)])
    ws = wb.create_sheet("SF_sigma1e-2_Seeds")
    write_table(ws, 1, ["Method", "Seed 42 (last-5 mean acc)", "Seed 43", "Seed 44", "Mean", "Std (sample)", "Seeds"],
                rows, {2: "0.00%", 3: "0.00%", 4: "0.00%", 5: "0.00%", 6: "0.00%"})
    ws.cell(row=len(rows) + 3, column=1, value="State Farm, clip 4, sigma 1e-2 on each released student update, 30 "
            "rounds. Accuracy = global student on the 5 unseen drivers, mean of the last 5 rounds. Empty = not run "
            "yet.").font = Font(name=FONT, italic=True)

    rows = []
    for sg, label in [("s0", "no noise"), ("s1em4", "1e-4"), ("s1em3", "1e-3"), ("s1em2", "1e-2")]:
        for m, mname in [("FEDAVG", "FedAvg (student only)"), ("FEDKD_NOHID", "FedKD without hidden-state loss")]:
            for c in ("p002", "p012"):
                f = os.path.join(results_dir, f"EARLY_SF_{sg}_{m}_S1", c, "results.jsonl")
                if not os.path.exists(f):
                    continue
                r = json.loads(open(f).readline())
                rows.append([label, mname, c, r["label_acc"], r["psnr_consensus"], r["psnr_gray_floor"],
                             r["psnr_consensus"] - r["psnr_gray_floor"], min(r["final_grad_loss"])])
    if rows:
        ws = wb.create_sheet("SF_Early_vs_Sigma")
        write_table(ws, 1, ["Sigma", "Method", "Client", "Label restoration acc", "PSNR consensus (dB)",
                            "PSNR gray floor (dB)", "Gain (dB)", "Final grad-match loss (best seed)"],
                    rows, {4: "0.00%", 5: "0.00", 6: "0.00", 7: "0.00", 8: "0.000"})
        ws.cell(row=len(rows) + 3, column=1, value="State Farm, early-round attack: 1 round of training at that "
                "sigma, then attack the round-2 upload (batch 8, same victim batches as round 30). GradInversion "
                "S1, 20k iterations, 2 seeds. Gain = consensus PSNR minus gray-image PSNR.").font = Font(name=FONT,
                                                                                                         italic=True)


def oracle_sheet(wb, results_dir):
    """Oracle-teacher test: one ViT-B trained centrally on all clients' training data, frozen in every client."""
    def last5(folder):
        f = os.path.join(results_dir, folder, "run", "metrics.jsonl")
        if not os.path.exists(f):
            return None, None
        recs = [json.loads(l) for l in open(f) if l.strip()]
        return sum(r["global_student_acc"] for r in recs[-5:]) / 5, recs

    rows = []
    for ds, dname in [("sf", "State Farm"), ("c100", "CIFAR-100")]:
        for tag, sg in [("s0", "no noise"), ("s1em4", "1e-4"), ("s1em3", "1e-3"), ("s1em2", "1e-2")]:
            o, recs = last5(f"oracle_{ds}_{tag}")
            if o is None:
                continue
            fa, _ = last5(f"fedavg_{ds}_{tag}")
            nh, _ = last5(("fedkd_nohid_sf" if ds == "sf" else "fedkd_nohid_c100") + ("" if tag == "s0" else f"_{tag}"))
            teacher = recs[-1]["mean_client_teacher_acc"]
            rows.append([dname, sg, teacher, fa, nh, o, o - fa, teacher - fa, teacher - o])
    if not rows:
        return
    ws = wb.create_sheet("Oracle_Teacher")
    write_table(ws, 1, ["Dataset", "Sigma", "Oracle teacher acc", "FedAvg (last-5)", "FedKD nohid, private teachers (last-5)",
                        "FedKD nohid, oracle teacher (last-5)", "Gap oracle FedKD - FedAvg", "Teacher lead over FedAvg student",
                        "Teacher lead over its own (oracle FedKD) student"],
                rows, {3: "0.00%", 4: "0.00%", 5: "0.00%", 6: "0.00%", 7: "0.00%", 8: "0.00%", 9: "0.00%"})
    ws.cell(row=len(rows) + 3, column=1, value="Oracle teacher: ViT-B fine-tuned centrally (all blocks, lr 2e-5, 3 epochs, "
            "cosine) on the union of all clients' training splits, then frozen in every client; FedKD without "
            "hidden-state loss otherwise unchanged. Accuracy on the same test set as the student (State Farm: 5 unseen "
            "drivers; CIFAR-100: official test set). 1 seed per cell.").font = Font(name=FONT, italic=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default=os.path.join(os.path.dirname(os.path.dirname(__file__)), "results"))
    p.add_argument("--out", default=None)
    args = p.parse_args()
    out = args.out or os.path.join(args.results, "fedkd_gia_results.xlsx")

    wb = Workbook()
    wb.remove(wb.active)
    baseline_sheets(wb, os.path.join(args.results, "baseline", "run"))
    sf_frozen = os.path.join(args.results, "statefarm_baseline_frozen", "run")
    if os.path.exists(os.path.join(sf_frozen, "metrics.jsonl")):
        baseline_sheets(wb, sf_frozen, prefix="Baseline_Frozen",
                        note="Setting: State Farm, 21 driver clients with an 80/20 local split each (5 unseen drivers "
                             "held out), 30 rounds x 5 local epochs, batch 8; teacher: only the last 2 blocks (+ norm, "
                             "head) trained, lr 1e-5, AdamW weight decay 0.05. Global student and teacher acc/F1: "
                             "unseen drivers. _Clients column 2: student on the client's local 20% test (near-duplicate "
                             "video frames, so optimistic).")
    cifar_note = ("CIFAR-100, 30 IID clients (80/20 local train/test, 1,333 / 334 images each), 30 rounds x 1 local "
                  "epoch, batch 8, 32x32 images upsampled to 224, ViT-B mentor / ViT-S mentee, full FedKD loss, no "
                  "SVD. Global student acc/F1: official 10k test set; per-client and teacher numbers: each client's "
                  "local 20% test split. ")
    for folder, prefix, extra in [
            ("old_cifar100_baseline", "C100_v1", "v1: one learning rate 3e-5, Adam, no weight decay."),
            ("cifar100_baseline_lr_wd", "C100_v2_lrwd", "v2: teacher lr 1e-5, AdamW weight decay 0.05."),
            ("cifar100_baseline_frozen", "C100_v3_frozen",
             "v3: as v2, plus only the last 2 teacher blocks (+ norm, head) trained.")]:
        run = os.path.join(args.results, folder, "run")
        if os.path.exists(os.path.join(run, "metrics.jsonl")):
            baseline_sheets(wb, run, prefix=prefix, note="Setting: " + cifar_note + extra)
    for exp in [e for e in sorted(os.listdir(args.results)) if not e.startswith("old_")]:
        files = sorted(glob.glob(os.path.join(args.results, exp, "**", "results.jsonl"), recursive=True))
        if files:
            experiment_sheets(wb, exp, files)
    comparison_sheet(wb, args.results)
    dp_sheets(wb, args.results)
    dpsgd_sheet(wb, args.results)
    seeds_and_early_sheets(wb, args.results)
    oracle_sheet(wb, args.results)
    for exp in [e for e in sorted(os.listdir(args.results)) if not e.startswith("old_")]:
        plots = sorted(glob.glob(os.path.join(args.results, exp, "plots", "*.png")))
        if plots:
            ws = wb.create_sheet((exp + "_Plots")[:31])
            row = 1
            for p in plots:
                ws.cell(row=row, column=1, value=os.path.basename(p)).font = Font(name=FONT, bold=True)
                img = XLImage(p)
                scale = 900 / img.width
                img.width, img.height = 900, int(img.height * scale)
                ws.add_image(img, f"A{row + 1}")
                row += int(img.height / 20) + 4
    wb.save(out)
    print("saved", out, "sheets:", wb.sheetnames)


if __name__ == "__main__":
    main()
