"""2x2 ablation: CNN / CNN+FAG / CNN+SE / CNN+FAG+SE (paper tables 5-6).
All variants share the same backbone and training protocol; the only
difference is the presence of the frequency attention gate (FAG) and/or
the squeeze-and-excitation (SE) modules. FAG is the residual gate of
equation (3), gain = 1 + 0.4*(2*sigmoid - 1) in [0.6, 1.4]. FAG variants
are additionally trained with the gate-separation loss of equations
(9)-(10) (lambda = 0.1, gap = 0.15).
One fixed stratified 70/15/15 split of dataset A (--split-seed) is shared
by all runs (section 3.1 of the paper). Dataset B is the cross-subset test
set: its files come from different subsets than A, but some underlying
rotor recordings are shared, so the results measure generalisation across
subsets rather than across previously unheard rotor recordings.
Usage:
    python train_ablation.py                       # 4 variants x 3 seeds
    python train_ablation.py --seeds 42            # quick single-seed run
    python train_ablation.py --limit 40 --epochs 2 # smoke test
Outputs (under --out):
    ckpt/{variant}_seed{seed}.pth   best checkpoint of each run
    ablation_runs.csv               per-run metrics (A-test and B)
    ablation_summary.txt            mean +- std summary
    training_curves.png             training curves (mean +- std over seeds)
    results_bars.png                test metrics bar charts
    confusion_matrices.png          confusion matrices summed over seeds
    history.json                    full training histories
"""
import sys
import json
import time
import random
import argparse
from collections import OrderedDict
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import librosa
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix,
)
# ================================================================
#  Paths and hyperparameters
# ================================================================
DEFAULT_DATASET      = "data/datasetA"
DEFAULT_TEST_DATASET = "data/datasetB"
DEFAULT_OUT          = "ablation"
SR         = 22050
DURATION   = 4.0
N_MELS     = 128
N_FFT      = 1024
HOP        = 512
SPEC_SIZE  = 128
TARGET_LEN = int(SR * DURATION)
BATCH_SIZE   = 32
MAX_EPOCHS   = 80
LR           = 1e-3
WEIGHT_DECAY = 1e-4
LR_MIN       = 1e-6
DROPOUT      = 0.45
PATIENCE     = 15
VAL_RATIO    = 0.15
TEST_RATIO   = 0.15
GATE_LAM     = 0.4    # residual gate amplitude: gain in [0.6, 1.4]
LAMBDA_GATE  = 0.1    # weight of the gate-separation loss
GATE_GAP     = 0.15   # minimum L2 gap between class gate means
GRAD_CLIP    = 5.0    # gradient clipping max norm
SE_REDUCTION = 8      # SE channel reduction ratio
VARIANTS = ["CNN", "CNN+FAG", "CNN+SE", "CNN+FAG+SE"]
VARIANT_COLORS = {
    "CNN": "#1f77b4",
    "CNN+FAG": "#2ca02c",
    "CNN+SE": "#ff7f0e",
    "CNN+FAG+SE": "#d62728",
}
VARIANT_TAGS = {
    "CNN": "cnn",
    "CNN+FAG": "cnn_fag",
    "CNN+SE": "cnn_se",
    "CNN+FAG+SE": "cnn_fag_se",
}
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
# ================================================================
#  Model components (identical to train_dacnn.py)
# ================================================================
class FrequencyAttentionGate(nn.Module):
    """Residual frequency gate: gain = 1 + lam*(2*sigmoid(z) - 1) in [1-lam, 1+lam]."""
    def __init__(self, n_mels, reduction=4, lam=GATE_LAM):
        super().__init__()
        rd = max(n_mels // reduction, 8)
        self.lam = lam
        self.mlp = nn.Sequential(
            nn.Linear(n_mels, rd, bias=False),
            nn.BatchNorm1d(rd),
            nn.ReLU(inplace=True),
            nn.Linear(rd, n_mels, bias=False),
            nn.BatchNorm1d(n_mels),
        )
        # zero-init the final BN -> sigmoid output 0.5 at start -> gain == 1
        nn.init.constant_(self.mlp[-1].weight, 0.0)
        nn.init.constant_(self.mlp[-1].bias, 0.0)
    def forward(self, x, return_gate=False):
        pooled = x.mean(dim=-1).squeeze(1)              # (B, n_mels)
        g = torch.sigmoid(self.mlp(pooled))             # (B, n_mels)
        gain = 1.0 + self.lam * (2.0 * g - 1.0)         # [1-lam, 1+lam]
        out = x * gain.unsqueeze(1).unsqueeze(-1)
        return (out, gain) if return_gate else out
class SELayer(nn.Module):
    """Squeeze-and-Excitation channel attention."""
    def __init__(self, channels, reduction=SE_REDUCTION):
        super().__init__()
        r = max(channels // reduction, 4)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(channels, r, bias=False), nn.ReLU(inplace=True),
            nn.Linear(r, channels, bias=False), nn.Sigmoid(),
        )
    def forward(self, x):
        return x * self.fc(x).view(x.size(0), x.size(1), 1, 1)
class AblationCNN(nn.Module):
    """Shared backbone with optional FAG / SE, so that the attention module
    is the only variable in the 2x2 comparison."""
    def __init__(self, use_fag, use_se,
                 num_classes=2, n_mels=N_MELS, dropout=DROPOUT,
                 se_reduction=SE_REDUCTION):
        super().__init__()
        self.use_fag = use_fag
        self.freq_attn = FrequencyAttentionGate(n_mels) if use_fag else None
        self.block1 = self._make_block(1, 32, use_se, se_reduction)
        self.block2 = self._make_block(32, 64, use_se, se_reduction)
        self.block3 = self._make_block(64, 128, use_se, se_reduction)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(128, num_classes)
    @staticmethod
    def _make_block(in_ch, out_ch, use_se, se_reduction):
        layers = [
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
        ]
        if use_se:
            layers.append(SELayer(out_ch, reduction=se_reduction))
        layers.append(nn.MaxPool2d(2))
        return nn.Sequential(*layers)
    def forward(self, x, return_gate=False):
        gate = None
        if self.use_fag:
            if return_gate:
                x, gate = self.freq_attn(x, return_gate=True)
            else:
                x = self.freq_attn(x)
        x = self.block3(self.block2(self.block1(x)))
        x = self.dropout(self.gap(x).flatten(1))
        logits = self.fc(x)
        return (logits, gate) if return_gate else logits
def build_model(variant):
    use_fag = "FAG" in variant
    use_se = "SE" in variant
    return AblationCNN(use_fag=use_fag, use_se=use_se)
# ================================================================
#  Dataset (no augmentation)
# ================================================================
class DroneDataset(Dataset):
    def __init__(self, file_list, labels):
        self.file_list = file_list
        self.labels = labels
    def __len__(self):
        return len(self.file_list)
    def __getitem__(self, idx):
        audio, _ = librosa.load(self.file_list[idx], sr=SR, mono=True)
        if len(audio) < TARGET_LEN:
            audio = np.pad(audio, (0, TARGET_LEN - len(audio)), mode="constant")
        else:
            audio = audio[:TARGET_LEN]
        mel = librosa.feature.melspectrogram(
            y=audio, sr=SR, n_mels=N_MELS, n_fft=N_FFT, hop_length=HOP)
        # log-Mel values in decibels relative to the per-window maximum
        mel_db = librosa.power_to_db(mel, ref=np.max)
        tensor = torch.tensor(mel_db, dtype=torch.float32)
        tensor = F.interpolate(
            tensor.unsqueeze(0).unsqueeze(0),
            size=(SPEC_SIZE, SPEC_SIZE), mode="bilinear", align_corners=False,
        ).squeeze(0)
        return tensor, self.labels[idx]
def load_file_list(dataset_path, limit_per_class=0):
    drone_dir = Path(dataset_path) / "drone"
    back_dir = Path(dataset_path) / "background"
    if not drone_dir.is_dir() or not back_dir.is_dir():
        sys.exit("[error] drone/background directories not found under: %s"
                 % dataset_path)
    files, labels = [], []
    for d, lab in [(drone_dir, 1), (back_dir, 0)]:
        fs = sorted(
            str(p) for p in d.iterdir()
            if p.suffix.lower() in (".wav", ".mp3", ".flac", ".ogg"))
        if limit_per_class > 0:
            fs = fs[:limit_per_class]
        files += fs
        labels += [lab] * len(fs)
        print("  [%s] %d files" % (d.name, len(fs)))
    return files, np.array(labels)
def split_dataset(files, labels, split_seed):
    """One fixed stratified 70/15/15 split (train/val/test).
    The partition depends only on ``split_seed`` so that every variant and
    every training seed shares the same split, matching section 3.1.
    """
    rng = np.random.RandomState(split_seed)
    indices = np.arange(len(files))
    rng.shuffle(indices)
    drone_idx = indices[labels[indices] == 1]
    back_idx = indices[labels[indices] == 0]
    def split_idx(idx):
        n = len(idx)
        n_test = max(int(n * TEST_RATIO), 1)
        n_val = max(int(n * VAL_RATIO), 1)
        return idx[n_test + n_val:], idx[n_test:n_test + n_val], idx[:n_test]
    d_tr, d_va, d_te = split_idx(drone_idx)
    b_tr, b_va, b_te = split_idx(back_idx)
    train_idx = rng.permutation(np.concatenate([d_tr, b_tr]))
    val_idx = rng.permutation(np.concatenate([d_va, b_va]))
    test_idx = rng.permutation(np.concatenate([d_te, b_te]))
    return (
        ([files[i] for i in train_idx], labels[train_idx]),
        ([files[i] for i in val_idx], labels[val_idx]),
        ([files[i] for i in test_idx], labels[test_idx]),
    )
# ================================================================
#  Loss / training / evaluation
# ================================================================
def gate_separation_loss(drone_gates, bg_gates, target_gap=GATE_GAP):
    """
    Gate-separation loss (anti-collapse):
      - pushes the mean drone/background gates apart (lower bound target_gap)
      - compresses within-class gate variance
    """
    d_mean = drone_gates.mean(dim=0)
    b_mean = bg_gates.mean(dim=0)
    separation = torch.norm(d_mean - b_mean, p=2)
    d_intra = torch.mean((drone_gates - d_mean.unsqueeze(0)) ** 2)
    b_intra = torch.mean((bg_gates - b_mean.unsqueeze(0)) ** 2)
    gap_loss = F.relu(target_gap - separation)
    return 0.5 * (d_intra + b_intra) + gap_loss
def train_one_epoch(model, loader, criterion, optimizer, device,
                    lambda_gate, gate_gap):
    model.train()
    total_loss, n_correct, n_total = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits, gate = model(x, return_gate=True)
        loss = criterion(logits, y)
        if gate is not None:
            dm, bm = (y == 1), (y == 0)
            if dm.sum() > 1 and bm.sum() > 1:
                loss = loss + lambda_gate * gate_separation_loss(
                    gate[dm], gate[bm], target_gap=gate_gap)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        optimizer.step()
        total_loss += loss.item() * x.size(0)
        n_correct += (logits.argmax(1) == y).sum().item()
        n_total += x.size(0)
    return total_loss / n_total, n_correct / n_total
@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, n_total = 0.0, 0
    all_probs, all_labels = [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        total_loss += criterion(logits, y).item() * x.size(0)
        n_total += x.size(0)
        all_probs.append(F.softmax(logits, 1)[:, 1].cpu().numpy())
        all_labels.append(y.cpu().numpy())
    all_probs = np.concatenate(all_probs)
    all_labels = np.concatenate(all_labels)
    all_preds = (all_probs > 0.5).astype(int)
    return {
        "loss": total_loss / n_total,
        "acc": accuracy_score(all_labels, all_preds),
        "prec": precision_score(all_labels, all_preds, zero_division=0),
        "rec": recall_score(all_labels, all_preds, zero_division=0),
        "f1": f1_score(all_labels, all_preds, zero_division=0),
        "auc": roc_auc_score(all_labels, all_probs)
        if len(np.unique(all_labels)) > 1 else 0.0,
        "cm": confusion_matrix(all_labels, all_preds),
    }
# ================================================================
#  Single run (one variant, one seed)
# ================================================================
def train_variant(variant, splits, device, out_dir, seed, args,
                  test_b_files=None, test_b_labels=None):
    """Train one variant; evaluate on A-test (internal) and dataset B (cross-subset)."""
    set_seed(seed)  # identical init/shuffling across variants for a given seed
    (train_files, train_labels), (val_files, val_labels), \
        (test_files, test_labels) = splits
    model = build_model(variant).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    use_fag = "FAG" in variant
    train_loader = DataLoader(
        DroneDataset(train_files, train_labels),
        batch_size=args.batch_size, shuffle=True,
        num_workers=0, drop_last=True)
    val_loader = DataLoader(
        DroneDataset(val_files, val_labels),
        batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(
        DroneDataset(test_files, test_labels),
        batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_b_loader = None
    if test_b_files is not None:
        test_b_loader = DataLoader(
            DroneDataset(test_b_files, test_b_labels),
            batch_size=args.batch_size, shuffle=False, num_workers=0)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=LR_MIN)
    best_val_f1, best_epoch, wait = 0.0, 0, 0
    history = {"train_loss": [], "train_acc": [],
               "val_loss": [], "val_acc": [], "val_f1": [], "lr": []}
    ckpt_path = Path(out_dir) / "ckpt" / ("%s_seed%d.pth"
                                          % (VARIANT_TAGS[variant], seed))
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device,
            args.lambda_gate if use_fag else 0.0, args.gate_gap)
        scheduler.step()
        val_m = evaluate(model, val_loader, criterion, device)
        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["val_loss"].append(val_m["loss"])
        history["val_acc"].append(val_m["acc"])
        history["val_f1"].append(val_m["f1"])
        history["lr"].append(optimizer.param_groups[0]["lr"])
        mark = ""
        if val_m["f1"] > best_val_f1:
            best_val_f1, best_epoch, wait = val_m["f1"], epoch, 0
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "val_f1": best_val_f1,
                "variant": variant,
                "seed": seed,
                "n_params": n_params,
                "hyperparams": {
                    "sr": SR, "n_mels": N_MELS, "duration": DURATION,
                    "gate_lam": GATE_LAM, "lambda_gate": args.lambda_gate,
                    "gate_gap": args.gate_gap, "dropout": DROPOUT,
                    "se_reduction": SE_REDUCTION,
                },
            }, ckpt_path)
            mark = " *"
        else:
            wait += 1
        if epoch == 1 or mark or epoch % 10 == 0:
            print("    [%s|s%d] ep%3d tr_loss=%.4f tr_acc=%.4f "
                  "val_f1=%.4f val_acc=%.4f%s"
                  % (variant, seed, epoch, tr_loss, tr_acc,
                     val_m["f1"], val_m["acc"], mark))
        if wait >= args.patience:
            print("    [%s|s%d] early stop @ ep%d (best ep%d, val_f1=%.4f)"
                  % (variant, seed, epoch, best_epoch, best_val_f1))
            break
    train_time = time.time() - t0
    # evaluate the best checkpoint
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    test_a = evaluate(model, test_loader, criterion, device)
    test_b = evaluate(model, test_b_loader, criterion, device) \
        if test_b_loader is not None else None
    msg = ("    [%s|s%d] A-test: Acc=%.4f F1=%.4f"
           % (variant, seed, test_a["acc"], test_a["f1"]))
    if test_b is not None:
        msg += (" | B: Acc=%.4f F1=%.4f AUC=%.4f"
                % (test_b["acc"], test_b["f1"], test_b["auc"]))
    print("%s  (%.0fs)" % (msg, train_time))
    return {
        "variant": variant,
        "seed": seed,
        "n_params": n_params,
        "best_epoch": best_epoch,
        "best_val_f1": best_val_f1,
        "test_a": test_a,
        "test_b": test_b,
        "train_time": train_time,
        "history": history,
    }
# ================================================================
#  Aggregation / visualisation
# ================================================================
def aggregate(runs):
    """Aggregate metrics over seeds per variant -> {variant: {...}}."""
    def _stats(v_runs, key):
        out = {}
        for m in ["acc", "prec", "rec", "f1", "auc", "loss"]:
            vals = np.array([r[key][m] for r in v_runs], dtype=float)
            out[m] = (float(vals.mean()), float(vals.std(ddof=0)),
                      [float(x) for x in vals])
        out["cm_sum"] = np.sum([r[key]["cm"] for r in v_runs], axis=0)
        return out
    agg = OrderedDict()
    for v in VARIANTS:
        v_runs = [r for r in runs if r["variant"] == v]
        if not v_runs:
            continue
        stats = {"test_a": _stats(v_runs, "test_a")}
        if v_runs[0]["test_b"] is not None:
            stats["test_b"] = _stats(v_runs, "test_b")
        for m in ["best_epoch", "train_time"]:
            vals = np.array([r[m] for r in v_runs], dtype=float)
            stats[m] = (float(vals.mean()), float(vals.std(ddof=0)),
                        [float(x) for x in vals])
        stats["n_params"] = v_runs[0]["n_params"]
        agg[v] = stats
    return agg
def save_csv(runs, out_dir):
    path = Path(out_dir) / "ablation_runs.csv"
    header = ["variant", "seed", "n_params", "best_epoch", "best_val_f1"]
    for tag in ["a", "b"]:
        header += ["test_%s_%s" % (tag, m) for m in
                   ["acc", "prec", "rec", "f1", "auc", "tn", "fp", "fn", "tp"]]
    header += ["train_time_s"]
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        f.write(",".join(header) + "\n")
        for r in runs:
            row = [r["variant"], r["seed"], r["n_params"],
                   r["best_epoch"], "%.6f" % r["best_val_f1"]]
            for tag in ["test_a", "test_b"]:
                m = r[tag]
                if m is None:
                    row += [""] * 9
                    continue
                tn, fp, fn, tp = (m["cm"].ravel()
                                  if m["cm"].shape == (2, 2) else [-1] * 4)
                row += ["%.6f" % m["acc"], "%.6f" % m["prec"],
                        "%.6f" % m["rec"], "%.6f" % m["f1"],
                        "%.6f" % m["auc"], tn, fp, fn, tp]
            row.append("%.1f" % r["train_time"])
            f.write(",".join(str(x) for x in row) + "\n")
    print("  saved -> %s" % path)
def _fmt(mean_std):
    m, s, _ = mean_std
    return "%.4f+-%.4f" % (m, s)
def save_summary(agg, out_dir, args):
    has_b = any("test_b" in s for s in agg.values())
    lines = []
    lines.append("=" * 100)
    lines.append("  2x2 ablation + cross-subset evaluation "
                 "(train on A, test on B)")
    lines.append("=" * 100)
    lines.append("  train data: %s" % args.dataset)
    if has_b:
        lines.append("  cross-subset test: %s" % args.test_dataset)
        lines.append("  (dataset B uses different subsets than A; some "
                     "underlying rotor recordings are shared,")
        lines.append("   so the results measure generalisation across "
                     "subsets - see paper, section 3.1)")
    lines.append("  split: one fixed stratified 70/15/15 partition "
                 "(split-seed=%d)" % args.split_seed)
    lines.append("  seeds: %s  epochs<=%d  batch=%d  patience=%d"
                 % (args.seeds, args.epochs, args.batch_size, args.patience))
    lines.append("  protocol: cross-entropy; FAG variants add the "
                 "gate-separation loss")
    lines.append("            (lambda=%s, gap=%s); AdamW + cosine annealing; "
                 "grad clip %g;"
                 % (args.lambda_gate, args.gate_gap, GRAD_CLIP))
    lines.append("            early stopping on validation F1")
    lines.append("  note: A-test columns are internal development metrics "
                 "and are not reported")
    lines.append("        in the paper; dAcc(A-B) quantifies the "
                 "cross-subset drop.")
    lines.append("")
    head = ("  %-12s %9s %13s %13s %13s %13s %13s %10s"
            % ("variant", "params", "A-test Acc", "A-test F1",
               "B Acc", "B F1", "B AUC", "dAcc(A-B)"))
    lines.append(head)
    lines.append("  " + "-" * (len(head) - 2))
    for v, s in agg.items():
        row = ("  %-12s %9s %13s %13s"
               % (v, "{:,}".format(s["n_params"]),
                  _fmt(s["test_a"]["acc"]), _fmt(s["test_a"]["f1"])))
        if has_b:
            gap = s["test_a"]["acc"][0] - s["test_b"]["acc"][0]
            row += (" %13s %13s %13s %+10.4f"
                    % (_fmt(s["test_b"]["acc"]), _fmt(s["test_b"]["f1"]),
                       _fmt(s["test_b"]["auc"]), gap))
        lines.append(row)
    lines.append("")
    lines.append("  per-seed detail (%s):"
                 % ("B Acc / B F1 / B AUC" if has_b
                    else "A Acc / A F1 / A AUC"))
    for v, s in agg.items():
        src = s["test_b"] if has_b else s["test_a"]
        for i, seed in enumerate(args.seeds):
            lines.append("    %-12s s%-3d %.4f / %.4f / %.4f"
                         % (v, seed, src["acc"][2][i], src["f1"][2][i],
                            src["auc"][2][i]))
    lines.append("")
    lines.append("  confusion matrices summed over seeds:")
    for v, s in agg.items():
        for tag, label in [("test_a", "A-test"), ("test_b", "B")]:
            if tag not in s:
                continue
            cm = s[tag]["cm_sum"]
            if cm.shape == (2, 2):
                tn, fp, fn, tp = cm.ravel()
                lines.append("    %-12s [%-6s] TN=%d FP=%d FN=%d TP=%d"
                             % (v, label, tn, fp, fn, tp))
                lines.append("    %-12s [%-6s] FPR=%.2f%%  FNR=%.2f%%"
                             % ("", label,
                                fp / max(tn + fp, 1) * 100,
                                fn / max(fn + tp, 1) * 100))
    best_key = "test_b" if has_b else "test_a"
    best = max(agg, key=lambda v: agg[v][best_key]["acc"][0])
    lines.append("")
    lines.append("  best (%s): %s (Acc=%.4f+-%.4f)"
                 % ("B cross-subset" if has_b else "A-test", best,
                    agg[best][best_key]["acc"][0],
                    agg[best][best_key]["acc"][1]))
    accs = [agg[v][best_key]["acc"] for v in agg]
    spread = max(a[0] + a[1] for a in accs) - min(a[0] - a[1] for a in accs)
    if len(args.seeds) < 3 or spread < 0.01:
        lines.append("  note: fewer than 3 seeds or between-variant gaps "
                     "under 1%; do not claim")
        lines.append("        statistical superiority from this table alone.")
    lines.append("=" * 100)
    text = "\n".join(lines)
    print("\n" + text)
    path = Path(out_dir) / "ablation_summary.txt"
    with open(path, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print("\n  saved -> %s" % path)
def plot_training_curves(runs, out_dir):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.5))
    fig.suptitle("Ablation training curves (mean +- std over seeds)",
                 fontsize=14, fontweight="bold")
    for v in VARIANTS:
        v_runs = [r for r in runs if r["variant"] == v]
        if not v_runs:
            continue
        max_len = max(len(r["history"]["train_loss"]) for r in v_runs)
        tr_loss = np.full((len(v_runs), max_len), np.nan)
        va_loss = np.full((len(v_runs), max_len), np.nan)
        tr_acc = np.full((len(v_runs), max_len), np.nan)
        va_acc = np.full((len(v_runs), max_len), np.nan)
        for i, r in enumerate(v_runs):
            h = r["history"]
            n = len(h["train_loss"])
            tr_loss[i, :n] = h["train_loss"]
            va_loss[i, :n] = h["val_loss"]
            tr_acc[i, :n] = h["train_acc"]
            va_acc[i, :n] = h["val_acc"]
            # forward-fill after early stopping
            tr_loss[i, n:] = h["train_loss"][-1]
            va_loss[i, n:] = h["val_loss"][-1]
            tr_acc[i, n:] = h["train_acc"][-1]
            va_acc[i, n:] = h["val_acc"][-1]
        xs = np.arange(1, max_len + 1)
        c = VARIANT_COLORS[v]
        ax1.plot(xs, tr_loss.mean(0), "-", color=c, lw=1.2, alpha=0.55)
        ax1.plot(xs, va_loss.mean(0), "--", color=c, lw=2,
                 label="%s (val)" % v)
        if len(v_runs) > 1:
            ax1.fill_between(xs, va_loss.mean(0) - va_loss.std(0),
                             va_loss.mean(0) + va_loss.std(0),
                             color=c, alpha=0.12)
        ax2.plot(xs, tr_acc.mean(0), "-", color=c, lw=1.2, alpha=0.55)
        ax2.plot(xs, va_acc.mean(0), "--", color=c, lw=2,
                 label="%s (val)" % v)
        if len(v_runs) > 1:
            ax2.fill_between(xs, va_acc.mean(0) - va_acc.std(0),
                             va_acc.mean(0) + va_acc.std(0),
                             color=c, alpha=0.12)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Loss (solid=train, dashed=validation)")
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_title("Accuracy (solid=train, dashed=validation)")
    ax2.legend(fontsize=9, loc="lower right")
    ax2.set_ylim([0.7, 1.01])
    ax2.grid(True, alpha=0.3)
    path = Path(out_dir) / "training_curves.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  saved -> %s" % path)
def plot_result_bars(agg, out_dir):
    has_b = any("test_b" in s for s in agg.values())
    metrics = [("acc", "Accuracy"), ("f1", "F1"), ("auc", "AUC")]
    rows = [("test_b", "B cross-subset (dataset B)")] if has_b else []
    rows.append(("test_a", "A-test (dataset A)"))
    fig, axes = plt.subplots(len(rows), 3, figsize=(15, 5 * len(rows)))
    if len(rows) == 1:
        axes = [axes]
    fig.suptitle("Test metrics (error bars = std over seeds)",
                 fontsize=14, fontweight="bold")
    names = list(agg.keys())
    colors = [VARIANT_COLORS[n] for n in names]
    for row_i, (tag, row_title) in enumerate(rows):
        for col_i, (key, title) in enumerate(metrics):
            ax = axes[row_i][col_i]
            means = [agg[n][tag][key][0] for n in names]
            stds = [agg[n][tag][key][1] for n in names]
            bars = ax.bar(names, means, yerr=stds, color=colors, alpha=0.85,
                          width=0.55, capsize=5, edgecolor="white")
            lo = min(m - s for m, s in zip(means, stds))
            hi = max(m + s for m, s in zip(means, stds))
            pad = max((hi - lo) * 0.35, 0.004)
            ax.set_ylim([lo - pad, hi + pad])
            for bar, m, s in zip(bars, means, stds):
                ax.text(bar.get_x() + bar.get_width() / 2, m + s + pad * 0.12,
                        "%.4f" % m, ha="center", fontsize=9.5,
                        fontweight="bold")
            ax.set_title("%s - %s" % (title, row_title), fontweight="bold",
                         fontsize=10.5)
            ax.tick_params(axis="x", labelsize=9)
            ax.grid(True, axis="y", alpha=0.3)
    path = Path(out_dir) / "results_bars.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  saved -> %s" % path)
def plot_confusion_matrices(agg, out_dir):
    has_b = any("test_b" in s for s in agg.values())
    rows = [("test_b", "B cross-subset")] if has_b else []
    rows.append(("test_a", "A-test"))
    fig, axes = plt.subplots(len(rows), len(agg),
                             figsize=(5 * len(agg), 4.6 * len(rows)))
    axes = np.atleast_2d(axes)
    fig.suptitle("Confusion matrices summed over seeds",
                 fontsize=14, fontweight="bold")
    vmax = max(agg[v][tag]["cm_sum"].max()
               for v in agg for tag, _ in rows if tag in agg[v])
    for row_i, (tag, row_title) in enumerate(rows):
        for col_i, v in enumerate(agg):
            if tag not in agg[v]:
                axes[row_i, col_i].axis("off")
                continue
            ax = axes[row_i, col_i]
            cm = agg[v][tag]["cm_sum"]
            im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=vmax)
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, str(int(cm[i, j])), ha="center",
                            va="center", fontsize=17, fontweight="bold",
                            color="white" if cm[i, j] > vmax / 2 else "black")
            ax.set_xticks([0, 1])
            ax.set_xticklabels(["background", "drone"])
            ax.set_yticks([0, 1])
            ax.set_yticklabels(["background", "drone"])
            ax.set_xlabel("predicted")
            ax.set_ylabel("true")
            ax.set_title("%s - %s" % (v, row_title), fontweight="bold")
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    path = Path(out_dir) / "confusion_matrices.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  saved -> %s" % path)
def to_serializable(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, dict):
        return {k: to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_serializable(v) for v in obj]
    return obj
# ================================================================
#  Main
# ================================================================
def main():
    parser = argparse.ArgumentParser(
        description="2x2 ablation: CNN / +FAG / +SE / +FAG+SE")
    parser.add_argument("--dataset", type=str, default=DEFAULT_DATASET,
                        help="train/val dataset (datasetA)")
    parser.add_argument("--test-dataset", type=str,
                        default=DEFAULT_TEST_DATASET,
                        help="cross-subset test dataset (datasetB); "
                             "pass none for A-test only")
    parser.add_argument("--out", type=str, default=DEFAULT_OUT)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--split-seed", type=int, default=42,
                        help="seed of the fixed stratified 70/15/15 split")
    parser.add_argument("--epochs", type=int, default=MAX_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--patience", type=int, default=PATIENCE)
    parser.add_argument("--limit", type=int, default=0,
                        help="max files per class (0 = all; smoke tests)")
    parser.add_argument("--variants", type=str, nargs="+", default=VARIANTS,
                        choices=VARIANTS, help="subset of variants to run")
    parser.add_argument("--lambda-gate", type=float, default=LAMBDA_GATE)
    parser.add_argument("--gate-gap", type=float, default=GATE_GAP)
    args = parser.parse_args()
    out_dir = Path(args.out)
    (out_dir / "ckpt").mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_runs = len(args.seeds) * len(args.variants)
    print("=" * 88)
    print("  2x2 ablation - CNN / +FAG / +SE / +FAG+SE")
    print("=" * 88)
    print("  device: %s   seeds: %s   variants: %s"
          % (device, args.seeds, args.variants))
    print("  train: %s" % args.dataset)
    use_b = args.test_dataset.lower() not in ("", "none")
    if use_b:
        print("  cross-subset test: %s" % args.test_dataset)
    else:
        print("  cross-subset test: off (A-test only)")
    print("  output: %s" % out_dir)
    if n_runs >= 8:
        print("  ! %d training runs; this can take many hours on CPU. "
              "Try --seeds 42 first." % n_runs)
    print()
    print("[1/3] loading data ...")
    files, labels = load_file_list(args.dataset, args.limit)
    n_drone = int(labels.sum())
    print("  datasetA: %d clips (drone=%d, background=%d)"
          % (len(files), n_drone, len(files) - n_drone))
    test_b_files = test_b_labels = None
    if use_b:
        print("  -- dataset B (cross-subset test) --")
        test_b_files, test_b_labels = load_file_list(args.test_dataset,
                                                     args.limit)
    splits = split_dataset(files, labels, args.split_seed)
    (tr_f, _), (va_f, _), (te_f, _) = splits
    print("  fixed split (stratified 70/15/15, split-seed=%d): "
          "train %d  val %d  A-test %d"
          % (args.split_seed, len(tr_f), len(va_f), len(te_f))
          + ("  B-test %d" % len(test_b_files) if use_b else ""))
    all_runs = []
    for seed in args.seeds:
        for v in args.variants:
            print("\n[2/3] training %s (seed=%d) ..." % (v, seed))
            r = train_variant(v, splits, device, out_dir, seed, args,
                              test_b_files, test_b_labels)
            all_runs.append(r)
    print("\n[3/3] aggregating and plotting ...")
    agg = aggregate(all_runs)
    save_csv(all_runs, out_dir)
    save_summary(agg, out_dir, args)
    plot_training_curves(all_runs, out_dir)
    plot_result_bars(agg, out_dir)
    plot_confusion_matrices(agg, out_dir)
    with open(out_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump(to_serializable(all_runs), f, ensure_ascii=False, indent=1)
    print("\n  output files:")
    for p in sorted(out_dir.rglob("*")):
        if p.is_file():
            print("    %s  (%.1f KB)"
                  % (p.relative_to(out_dir), p.stat().st_size / 1024))
    print("\n[OK] ablation finished.")
if __name__ == "__main__":
    main()
