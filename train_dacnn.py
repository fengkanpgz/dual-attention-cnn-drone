"""Train DACNN (FAG + SE) on dataset A.
Usage:
    python train_dacnn.py --dataset data/datasetA --out checkpoints
"""
import sys
import csv
import time
import random
import argparse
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
DEFAULT_DATASET = "data/datasetA"
DEFAULT_OUT     = "checkpoints"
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
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
# ================================================================
#  Model components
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
        # zero-init the final BN -> sigmoid output 0.5 at start -> gain == 1 (identity)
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
class DACNN(nn.Module):
    """
    Dual-attention CNN (FAG + SE):
      input (B,1,128,128) -> FAG frequency gate
        -> [Conv x2 + SE + MaxPool] x3 -> GAP + dropout -> FC -> 2
    """
    def __init__(self, num_classes=2, n_mels=N_MELS, dropout=DROPOUT):
        super().__init__()
        self.freq_attn = FrequencyAttentionGate(n_mels)
        self.block1 = self._make_block(1, 32)
        self.block2 = self._make_block(32, 64)
        self.block3 = self._make_block(64, 128)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(128, num_classes)
    @staticmethod
    def _make_block(in_ch, out_ch):
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            SELayer(out_ch),
            nn.MaxPool2d(2),
        )
    def forward(self, x, return_gate=False):
        if return_gate:
            x, gate = self.freq_attn(x, return_gate=True)
        else:
            gate = None
            x = self.freq_attn(x)
        x = self.block3(self.block2(self.block1(x)))
        x = self.dropout(self.gap(x).flatten(1))
        logits = self.fc(x)
        return (logits, gate) if return_gate else logits
# ================================================================
#  Dataset (dataset A only, no augmentation)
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
    The partition depends only on ``split_seed`` so that every training
    seed shares the same split, matching section 3.1 of the paper.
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
#  Single-seed training
# ================================================================
def train_one_seed(splits, device, out_dir, seed, args):
    set_seed(seed)
    (tr_f, tr_l), (va_f, va_l), (te_f, te_l) = splits
    model = DACNN().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    train_loader = DataLoader(
        DroneDataset(tr_f, tr_l), batch_size=args.batch_size,
        shuffle=True, num_workers=0, drop_last=True)
    val_loader = DataLoader(
        DroneDataset(va_f, va_l), batch_size=args.batch_size,
        shuffle=False, num_workers=0)
    test_loader = DataLoader(
        DroneDataset(te_f, te_l), batch_size=args.batch_size,
        shuffle=False, num_workers=0)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=LR_MIN)
    best_val_f1, best_epoch, wait = 0.0, 0, 0
    history = {"train_loss": [], "train_acc": [],
               "val_loss": [], "val_acc": [], "val_f1": []}
    ckpt_path = Path(out_dir) / ("dacnn_seed%d.pth" % seed)
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device,
            args.lambda_gate, args.gate_gap)
        scheduler.step()
        val_m = evaluate(model, val_loader, criterion, device)
        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["val_loss"].append(val_m["loss"])
        history["val_acc"].append(val_m["acc"])
        history["val_f1"].append(val_m["f1"])
        mark = ""
        if val_m["f1"] > best_val_f1:
            best_val_f1, best_epoch, wait = val_m["f1"], epoch, 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "epoch": epoch,
                "val_f1": best_val_f1,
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
            print("    [s%d] ep%3d tr_loss=%.4f tr_acc=%.4f "
                  "val_f1=%.4f val_acc=%.4f%s"
                  % (seed, epoch, tr_loss, tr_acc,
                     val_m["f1"], val_m["acc"], mark))
        if wait >= args.patience:
            print("    [s%d] early stop @ ep%d (best ep%d, val_f1=%.4f)"
                  % (seed, epoch, best_epoch, best_val_f1))
            break
    train_time = time.time() - t0
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    test_m = evaluate(model, test_loader, criterion, device)
    print("    [s%d] test: Acc=%.4f F1=%.4f AUC=%.4f (%.0fs)"
          % (seed, test_m["acc"], test_m["f1"], test_m["auc"], train_time))
    return {
        "seed": seed, "n_params": n_params,
        "best_epoch": best_epoch, "best_val_f1": best_val_f1,
        "test": test_m, "history": history,
        "train_time": train_time, "ckpt": str(ckpt_path),
    }
# ================================================================
#  Aggregated outputs
# ================================================================
def save_results(runs, out_dir, args):
    # CSV
    csv_path = Path(out_dir) / "results.csv"
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["seed", "n_params", "best_epoch", "best_val_f1",
                    "test_acc", "test_prec", "test_rec", "test_f1",
                    "test_auc", "tn", "fp", "fn", "tp", "train_time_s"])
        for r in runs:
            m = r["test"]
            tn, fp, fn, tp = (m["cm"].ravel()
                              if m["cm"].shape == (2, 2) else [-1] * 4)
            w.writerow([r["seed"], r["n_params"], r["best_epoch"],
                        "%.6f" % r["best_val_f1"],
                        "%.6f" % m["acc"], "%.6f" % m["prec"],
                        "%.6f" % m["rec"], "%.6f" % m["f1"],
                        "%.6f" % m["auc"], tn, fp, fn, tp,
                        "%.1f" % r["train_time"]])
    print("  saved -> %s" % csv_path)
    # summary text
    def ms(key):
        v = np.array([r["test"][key] for r in runs], dtype=float)
        return v.mean(), v.std(ddof=0)
    lines = []
    lines.append("=" * 70)
    lines.append("  DACNN training summary (dataset A, stratified 70/15/15)")
    lines.append("=" * 70)
    lines.append("  seeds: %s   epochs<=%d   batch=%d   patience=%d"
                 % (args.seeds, args.epochs, args.batch_size, args.patience))
    lines.append("  FAG: residual gain in [%.1f,%.1f] + gate-separation loss "
                 "(lambda=%s, gap=%s)"
                 % (1 - GATE_LAM, 1 + GATE_LAM, args.lambda_gate, args.gate_gap))
    lines.append("  optimiser: AdamW lr=%g wd=%g + cosine annealing + "
                 "grad clip %g" % (LR, WEIGHT_DECAY, GRAD_CLIP))
    lines.append("")
    lines.append("  %-10s %-16s %-16s %-16s %s"
                 % ("metric", "Acc", "F1", "AUC", "Epoch"))
    lines.append("  " + "-" * 66)
    row = ["%.4f+-%.4f" % (ms("acc")[0], ms("acc")[1]),
           "%.4f+-%.4f" % (ms("f1")[0], ms("f1")[1]),
           "%.4f+-%.4f" % (ms("auc")[0], ms("auc")[1])]
    be = np.array([r["best_epoch"] for r in runs], dtype=float)
    lines.append("  %-10s %-16s %-16s %-16s %.1f"
                 % ("test", row[0], row[1], row[2], be.mean()))
    lines.append("")
    lines.append("  per-seed detail (Acc / F1 / AUC):")
    for r in runs:
        m = r["test"]
        lines.append("    s%-3d %.4f / %.4f / %.4f   best_ep=%d"
                     % (r["seed"], m["acc"], m["f1"], m["auc"],
                        r["best_epoch"]))
    lines.append("")
    lines.append("  pooled confusion matrix (summed over seeds):")
    cm_sum = np.sum([r["test"]["cm"] for r in runs], axis=0)
    if cm_sum.shape == (2, 2):
        tn, fp, fn, tp = cm_sum.ravel()
        lines.append("    TN=%d FP=%d FN=%d TP=%d" % (tn, fp, fn, tp))
        lines.append("    FPR=%.2f%%  FNR=%.2f%%"
                     % (fp / max(tn + fp, 1) * 100, fn / max(fn + tp, 1) * 100))
    lines.append("=" * 70)
    text = "\n".join(lines)
    print("\n" + text)
    txt_path = Path(out_dir) / "train_summary.txt"
    with open(txt_path, "w", encoding="utf-8-sig") as f:
        f.write(text + "\n")
    print("\n  saved -> %s" % txt_path)
def plot_curves(runs, out_dir):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))
    fig.suptitle("DACNN training curves (dataset A)",
                 fontsize=14, fontweight="bold")
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
    for i, r in enumerate(runs):
        h = r["history"]
        xs = range(1, len(h["train_loss"]) + 1)
        c = colors[i % len(colors)]
        ax1.plot(xs, h["train_loss"], "-", color=c, lw=1.2, alpha=0.6)
        ax1.plot(xs, h["val_loss"], "--", color=c, lw=1.8,
                 label="s%d (val)" % r["seed"])
        ax2.plot(xs, h["train_acc"], "-", color=c, lw=1.2, alpha=0.6)
        ax2.plot(xs, h["val_acc"], "--", color=c, lw=1.8,
                 label="s%d (val)" % r["seed"])
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Loss (solid=train, dashed=validation)")
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_title("Accuracy (solid=train, dashed=validation)")
    ax2.legend(fontsize=9, loc="lower right")
    ax2.grid(True, alpha=0.3)
    p = Path(out_dir) / "training_curves.png"
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  saved -> %s" % p)
# ================================================================
#  Main
# ================================================================
def main():
    parser = argparse.ArgumentParser(
        description="Train DACNN (FAG + SE) on dataset A")
    parser.add_argument("--dataset", type=str, default=DEFAULT_DATASET)
    parser.add_argument("--out", type=str, default=DEFAULT_OUT)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--split-seed", type=int, default=42,
                        help="seed of the fixed stratified 70/15/15 split")
    parser.add_argument("--epochs", type=int, default=MAX_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--patience", type=int, default=PATIENCE)
    parser.add_argument("--limit", type=int, default=0,
                        help="max files per class (0 = all; smoke tests)")
    parser.add_argument("--lambda-gate", type=float, default=LAMBDA_GATE)
    parser.add_argument("--gate-gap", type=float, default=GATE_GAP)
    args = parser.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 70)
    print("  DACNN training (dataset A)")
    print("=" * 70)
    print("  device: %s   seeds: %s" % (device, args.seeds))
    print("  data: %s" % args.dataset)
    print("  output: %s" % out_dir)
    if len(args.seeds) >= 3 and args.limit == 0:
        print("  ! %d training runs; roughly 2-3 h on CPU" % len(args.seeds))
    print()
    print("[1/3] loading data ...")
    files, labels = load_file_list(args.dataset, args.limit)
    n_drone = int(labels.sum())
    print("  total %d clips (drone=%d, background=%d)"
          % (len(files), n_drone, len(files) - n_drone))
    splits = split_dataset(files, labels, args.split_seed)
    (tr_f, _), (va_f, _), (te_f, _) = splits
    print("  fixed split (stratified 70/15/15, split-seed=%d): "
          "train %d  val %d  test %d"
          % (args.split_seed, len(tr_f), len(va_f), len(te_f)))
    runs = []
    for seed in args.seeds:
        print("\n[2/3] seed %d ..." % seed)
        runs.append(train_one_seed(splits, device, out_dir, seed, args))
    print("\n[3/3] saving outputs ...")
    save_results(runs, out_dir, args)
    plot_curves(runs, out_dir)
    print("\n  output files:")
    for p in sorted(Path(out_dir).iterdir()):
        if p.is_file():
            print("    %-24s (%.1f KB)"
                  % (p.name, p.stat().st_size / 1024))
    print("\n[OK] training finished.")
if __name__ == "__main__":
    main()
