import os
import sys
import json
import time
import random
import argparse
import warnings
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

warnings.filterwarnings("ignore")

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# ================================================================
#  路径与超参数
# ================================================================

DEFAULT_DATASET     = r"D:\python\PythonProject3\drone_dataset\ceshi_xunlian\datasetA"
DEFAULT_TEST_DATASET = r"D:\python\PythonProject3\drone_dataset\ceshi_xunlian\datasetB"
DEFAULT_OUT         = r"D:\python\PythonProject3\mimo\ood_datasetB"

SR         = 22050
DURATION   = 4.0
N_MELS     = 128
N_FFT      = 1024
HOP        = 512
SPEC_SIZE  = 128
TARGET_LEN = int(SR * DURATION)

BATCH_SIZE  = 32
MAX_EPOCHS  = 80
LR          = 1e-3
WEIGHT_DECAY = 1e-4
LR_MIN      = 1e-6
DROPOUT     = 0.45
PATIENCE    = 15
VAL_RATIO   = 0.15
TEST_RATIO  = 0.15

VARIANTS = ["CNN", "CNN+FAG", "CNN+SE", "CNN+FAG+SE"]
VARIANT_COLORS = {
    "CNN": "#1f77b4",
    "CNN+FAG": "#2ca02c",
    "CNN+SE": "#ff7f0e",
    "CNN+FAG+SE": "#d62728",
}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ================================================================
#  模型组件（FAG 为原版：末层 BN 置零 → 初始 gate≡0.5）
# ================================================================

class FrequencyAttentionGate(nn.Module):
    def __init__(self, n_mels, reduction=4):
        super().__init__()
        rd = max(n_mels // reduction, 8)
        self.mlp = nn.Sequential(
            nn.Linear(n_mels, rd, bias=False),
            nn.BatchNorm1d(rd),
            nn.ReLU(inplace=True),
            nn.Linear(rd, n_mels, bias=False),
            nn.BatchNorm1d(n_mels),
        )
        nn.init.constant_(self.mlp[-1].weight, 0.0)
        nn.init.constant_(self.mlp[-1].bias, 0.0)

    def forward(self, x):
        pooled = x.mean(dim=-1).squeeze(1)          # (B, n_mels)
        gate = torch.sigmoid(self.mlp(pooled))      # (B, n_mels) ∈ (0,1)
        return x * gate.unsqueeze(1).unsqueeze(-1)


class SELayer(nn.Module):
    def __init__(self, channels, reduction=16):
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
    """统一骨干 + 可选 FAG / SE，保证 2×2 对照中唯一变量是注意力模块。"""

    def __init__(self, use_fag, use_se,
                 num_classes=2, n_mels=128, dropout=0.45, se_reduction=8):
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

    def forward(self, x):
        if self.use_fag:
            x = self.freq_attn(x)
        x = self.block3(self.block2(self.block1(x)))
        x = self.dropout(self.gap(x).flatten(1))
        return self.fc(x)


def build_model(variant):
    use_fag = "FAG" in variant
    use_se = "SE" in variant
    return AblationCNN(use_fag=use_fag, use_se=use_se,
                       num_classes=2, n_mels=N_MELS,
                       dropout=DROPOUT, se_reduction=8)


# ================================================================
#  数据集（无增强）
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
        sys.exit(f"[错误] 未找到 drone/background 目录: {dataset_path}")

    files, labels = [], []
    for d, lab in [(drone_dir, 1), (back_dir, 0)]:
        fs = sorted(
            str(p) for p in d.iterdir()
            if p.suffix.lower() in (".wav", ".mp3", ".flac", ".ogg"))
        if limit_per_class > 0:
            fs = fs[:limit_per_class]
        files += fs
        labels += [lab] * len(fs)
        print(f"  [{d.name}] {len(fs)} 个文件")
    return files, np.array(labels)


def split_dataset(files, labels, seed):
    rng = np.random.RandomState(seed)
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
#  训练与评估
# ================================================================

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, n_correct, n_total = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = criterion(logits, y)
        optimizer.zero_grad()
        loss.backward()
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


def train_variant(variant, train_files, train_labels,
                  val_files, val_labels, test_files, test_labels,
                  device, out_dir, seed, args,
                  test_b_files=None, test_b_labels=None):
    """训练单个变体；在 A-test（域内）与 datasetB（跨域）上分别评估。"""
    set_seed(seed)  # 各变体同种子初始化/打乱，保证公平

    model = build_model(variant).to(device)
    n_params = sum(p.numel() for p in model.parameters())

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
    ckpt_path = Path(out_dir) / "ckpt" / f"{variant}_seed{seed}.pth"
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device)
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
            }, ckpt_path)
            mark = " ★"
        else:
            wait += 1

        if epoch == 1 or mark or epoch % 10 == 0:
            print(f"    [{variant}|s{seed}] ep{epoch:3d} "
                  f"tr_loss={tr_loss:.4f} tr_acc={tr_acc:.4f} "
                  f"val_f1={val_m['f1']:.4f} val_acc={val_m['acc']:.4f}{mark}")

        if wait >= args.patience:
            print(f"    [{variant}|s{seed}] 早停 @ ep{epoch} "
                  f"(best ep{best_epoch}, val_f1={best_val_f1:.4f})")
            break

    train_time = time.time() - t0

    # 载入最佳权重做测试
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    test_a = evaluate(model, test_loader, criterion, device)
    test_b = evaluate(model, test_b_loader, criterion, device) \
        if test_b_loader is not None else None

    msg = (f"    [{variant}|s{seed}] A-test(域内): "
           f"Acc={test_a['acc']:.4f} F1={test_a['f1']:.4f}")
    if test_b is not None:
        msg += (f" | B(跨域): Acc={test_b['acc']:.4f} "
                f"F1={test_b['f1']:.4f} AUC={test_b['auc']:.4f}")
    print(f"{msg}  ({train_time:.0f}s)")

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
#  汇总 / 可视化
# ================================================================

def aggregate(runs):
    """按变体聚合跨种子指标 → {variant: {...}}，test_a/test_b 各一套。"""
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
        header += [f"test_{tag}_{m}" for m in
                   ["acc", "prec", "rec", "f1", "auc", "tn", "fp", "fn", "tp"]]
    header += ["train_time_s"]

    with open(path, "w", encoding="utf-8-sig") as f:
        f.write(",".join(header) + "\n")
        for r in runs:
            row = [r["variant"], r["seed"], r["n_params"],
                   r["best_epoch"], f"{r['best_val_f1']:.6f}"]
            for tag in ["test_a", "test_b"]:
                m = r[tag]
                if m is None:
                    row += [""] * 9
                    continue
                tn, fp, fn, tp = (m["cm"].ravel()
                                  if m["cm"].shape == (2, 2) else [-1] * 4)
                row += [f"{m['acc']:.6f}", f"{m['prec']:.6f}",
                        f"{m['rec']:.6f}", f"{m['f1']:.6f}",
                        f"{m['auc']:.6f}", tn, fp, fn, tp]
            row.append(f"{r['train_time']:.1f}")
            f.write(",".join(str(x) for x in row) + "\n")
    print(f"  已保存 → {path}")


def _fmt(mean_std):
    m, s, _ = mean_std
    return f"{m:.4f}±{s:.4f}"


def save_summary(agg, runs, out_dir, args):
    has_b = any("test_b" in s for s in agg.values())
    lines = []
    lines.append("=" * 100)
    lines.append("  2×2 消融 + 跨数据集泛化 — 训练 datasetA / 测试 datasetB")
    lines.append("=" * 100)
    lines.append(f"  训练数据: {args.dataset}")
    if has_b:
        lines.append(f"  跨域测试: {args.test_dataset} （BeBop 机型，训练全程未见）")
    lines.append(f"  种子: {args.seeds}  epochs≤{args.epochs}  "
                 f"batch={args.batch_size}  patience={args.patience}")
    lines.append(f"  协议: 无 SpecAugment / 无辅助损失 / 交叉熵 / "
                 f"AdamW+CosineAnnealing / 按 A-val F1 早停")
    lines.append("")

    head = (f"  {'变体':<12} {'参数量':>9} "
            f"{'A-test Acc':>13} {'A-test F1':>13} "
            f"{'B Acc':>13} {'B F1':>13} {'B AUC':>13} {'ΔAcc(A-B)':>10}")
    lines.append(head)
    lines.append("  " + "-" * (len(head) - 2))
    for v, s in agg.items():
        row = f"  {v:<12} {s['n_params']:>9,} " \
              f"{_fmt(s['test_a']['acc']):>13} {_fmt(s['test_a']['f1']):>13} "
        if has_b:
            gap = s["test_a"]["acc"][0] - s["test_b"]["acc"][0]
            row += (f"{_fmt(s['test_b']['acc']):>13} "
                    f"{_fmt(s['test_b']['f1']):>13} "
                    f"{_fmt(s['test_b']['auc']):>13} {gap:>+10.4f}")
        lines.append(row)

    lines.append("")
    lines.append("  逐种子明细 (B Acc / B F1 / B AUC):" if has_b
                 else "  逐种子明细 (A Acc / A F1 / A AUC):")
    for v, s in agg.items():
        src = s["test_b"] if has_b else s["test_a"]
        for i, seed in enumerate(args.seeds):
            lines.append(f"    {v:<12} s{seed}: "
                         f"{src['acc'][2][i]:.4f} / {src['f1'][2][i]:.4f} "
                         f"/ {src['auc'][2][i]:.4f}")

    lines.append("")
    lines.append("  累计混淆矩阵 (跨种子求和):")
    for v, s in agg.items():
        for tag, label in [("test_a", "A-test"), ("test_b", "B")]:
            if tag not in s:
                continue
            cm = s[tag]["cm_sum"]
            if cm.shape == (2, 2):
                tn, fp, fn, tp = cm.ravel()
                lines.append(f"    {v:<12} [{label:<6}] "
                             f"TN={tn} FP={fp} FN={fn} TP={tp}")

    best_key = "test_b" if has_b else "test_a"
    best = max(agg, key=lambda v: agg[v][best_key]["acc"][0])
    lines.append("")
    lines.append(f"  数值最优 ({'B 跨域' if has_b else 'A-test'}): {best} "
                 f"(Acc={agg[best][best_key]['acc'][0]:.4f}±"
                 f"{agg[best][best_key]['acc'][1]:.4f})")
    accs = [agg[v][best_key]["acc"] for v in agg]
    spread = max(a[0] + a[1] for a in accs) - min(a[0] - a[1] for a in accs)
    if len(args.seeds) < 3 or spread < 0.01:
        lines.append("  ⚠ 种子数<3 或各变体差异小于 1%，请勿据此声称"
                     "「显著优于」；建议多种子后再下结论。")
    lines.append("=" * 100)

    text = "\n".join(lines)
    print("\n" + text)
    path = Path(out_dir) / "ablation_summary.txt"
    with open(path, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(f"\n  已保存 → {path}")


def plot_training_curves(runs, out_dir):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.5))
    fig.suptitle("消融训练曲线（跨种子均值 ± std）",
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
            tr_loss[i, n:] = h["train_loss"][-1]   # 早停后前向填充
            va_loss[i, n:] = h["val_loss"][-1]
            tr_acc[i, n:] = h["train_acc"][-1]
            va_acc[i, n:] = h["val_acc"][-1]
        xs = np.arange(1, max_len + 1)
        c = VARIANT_COLORS[v]

        ax1.plot(xs, tr_loss.mean(0), "-", color=c, lw=1.2, alpha=0.55)
        ax1.plot(xs, va_loss.mean(0), "--", color=c, lw=2,
                 label=f"{v} (val)")
        if len(v_runs) > 1:
            ax1.fill_between(xs, va_loss.mean(0) - va_loss.std(0),
                             va_loss.mean(0) + va_loss.std(0),
                             color=c, alpha=0.12)

        ax2.plot(xs, tr_acc.mean(0), "-", color=c, lw=1.2, alpha=0.55)
        ax2.plot(xs, va_acc.mean(0), "--", color=c, lw=2,
                 label=f"{v} (val)")
        if len(v_runs) > 1:
            ax2.fill_between(xs, va_acc.mean(0) - va_acc.std(0),
                             va_acc.mean(0) + va_acc.std(0),
                             color=c, alpha=0.12)

    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Loss（实线=训练，虚线=验证）")
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3)

    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_title("Accuracy（实线=训练，虚线=验证）")
    ax2.legend(fontsize=9, loc="lower right")
    ax2.set_ylim([0.7, 1.01])
    ax2.grid(True, alpha=0.3)

    path = Path(out_dir) / "training_curves.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  已保存 → {path}")


def plot_result_bars(agg, out_dir):
    has_b = any("test_b" in s for s in agg.values())
    metrics = [("acc", "准确率 Acc"), ("f1", "F1"), ("auc", "AUC")]
    rows = [("test_b", "B 跨域测试（datasetB）")] if has_b else []
    rows.append(("test_a", "A 域内测试（datasetA）"))

    fig, axes = plt.subplots(len(rows), 3, figsize=(15, 5 * len(rows)))
    if len(rows) == 1:
        axes = [axes]
    fig.suptitle("测试指标对比（误差棒 = 跨种子 std）",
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
                        f"{m:.4f}", ha="center", fontsize=9.5,
                        fontweight="bold")
            ax.set_title(f"{title} — {row_title}", fontweight="bold",
                         fontsize=10.5)
            ax.tick_params(axis="x", labelsize=9)
            ax.grid(True, axis="y", alpha=0.3)

    path = Path(out_dir) / "results_bars.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  已保存 → {path}")


def plot_confusion_matrices(agg, out_dir):
    has_b = any("test_b" in s for s in agg.values())
    rows = [("test_b", "B 跨域")] if has_b else []
    rows.append(("test_a", "A 域内"))

    fig, axes = plt.subplots(len(rows), len(agg),
                             figsize=(5 * len(agg), 4.6 * len(rows)))
    axes = np.atleast_2d(axes)
    fig.suptitle("累计混淆矩阵（跨种子求和）", fontsize=14, fontweight="bold")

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
            ax.set_xticklabels(["背景", "无人机"])
            ax.set_yticks([0, 1])
            ax.set_yticklabels(["背景", "无人机"])
            ax.set_xlabel("预测")
            ax.set_ylabel("真实")
            ax.set_title(f"{v} — {row_title}", fontweight="bold")
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    path = Path(out_dir) / "confusion_matrices.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  已保存 → {path}")


# ================================================================
#  主程序
# ================================================================

def main():
    parser = argparse.ArgumentParser(
        description="2×2 消融: CNN / +FAG / +SE / +FAG+SE")
    parser.add_argument("--dataset", type=str, default=DEFAULT_DATASET,
                        help="训练/验证数据集 (datasetA)")
    parser.add_argument("--test-dataset", type=str, default=DEFAULT_TEST_DATASET,
                        help="跨域测试数据集 (datasetB)；传 none 则只用 A-test")
    parser.add_argument("--out", type=str, default=DEFAULT_OUT)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--epochs", type=int, default=MAX_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--patience", type=int, default=PATIENCE)
    parser.add_argument("--limit", type=int, default=0,
                        help="每类最多取多少文件（0=全部，冒烟测试用）")
    parser.add_argument("--variants", type=str, nargs="+", default=VARIANTS,
                        choices=VARIANTS, help="要跑的变体子集")
    args = parser.parse_args()

    out_dir = Path(args.out)
    (out_dir / "ckpt").mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    n_runs = len(args.seeds) * len(args.variants)
    print("=" * 88)
    print("  2×2 消融实验 — CNN / +FAG / +SE / +FAG+SE")
    print("=" * 88)
    print(f"  设备: {device}   种子: {args.seeds}   变体: {args.variants}")
    print(f"  训练: {args.dataset}")
    use_b = args.test_dataset.lower() not in ("", "none")
    if use_b:
        print(f"  跨域测试: {args.test_dataset}")
    else:
        print("  跨域测试: 关闭（仅 A-test）")
    print(f"  输出: {out_dir}")
    if n_runs >= 8:
        print(f"  ⚠ 共 {n_runs} 次训练，CPU 上可能需要十几个小时；"
              f"可先用 --seeds 42 验证流程")
    print()

    print("[1/3] 加载数据 ...")
    files, labels = load_file_list(args.dataset, args.limit)
    test_b_files = test_b_labels = None
    if use_b:
        print("  ── 跨域测试集 (datasetB) ──")
        test_b_files, test_b_labels = load_file_list(args.test_dataset,
                                                     args.limit)

    all_runs = []
    for seed in args.seeds:
        print(f"\n[2/3] 种子 {seed} — 划分数据 ...")
        (tr_f, tr_l), (va_f, va_l), (te_f, te_l) = \
            split_dataset(files, labels, seed)
        print(f"  训练 {len(tr_f)}  验证 {len(va_f)}  A-test {len(te_f)}"
              + (f"  B-test {len(test_b_files)}" if use_b else ""))

        for v in args.variants:
            print(f"\n  ── 训练 {v} (seed={seed}) ──")
            r = train_variant(v, tr_f, tr_l, va_f, va_l, te_f, te_l,
                              device, out_dir, seed, args,
                              test_b_files, test_b_labels)
            all_runs.append(r)

    print("\n[3/3] 汇总与绘图 ...")
    agg = aggregate(all_runs)
    save_csv(all_runs, out_dir)
    save_summary(agg, all_runs, out_dir, args)
    plot_training_curves(all_runs, out_dir)
    plot_result_bars(agg, out_dir)
    plot_confusion_matrices(agg, out_dir)

    with open(out_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump(
            [{k: v for k, v in r.items() if k not in ("test_a", "test_b")}
             | {tag: {mk: (mv.tolist() if hasattr(mv, "tolist") else mv)
                      for mk, mv in r[tag].items()}
                for tag in ("test_a", "test_b") if r[tag] is not None}
             for r in all_runs],
            f, ensure_ascii=False, indent=1)

    print("\n  输出文件:")
    for p in sorted(out_dir.rglob("*")):
        if p.is_file():
            print(f"    {p.relative_to(out_dir)}  ({p.stat().st_size/1024:.1f} KB)")
    print("\n✅ 消融实验完成！")


if __name__ == "__main__":
    main()
