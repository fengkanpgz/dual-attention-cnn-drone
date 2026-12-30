import os
import sys
import csv
import time
import random
import argparse
import warnings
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

# 控制台输出跟随系统编码（GBK），不可编码字符替换而非崩溃
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(errors="replace")
    except Exception:
        pass

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


# ================================================================
#  路径与超参数
# ================================================================

DEFAULT_DATASET = r"D:\python\PythonProject3\drone_dataset\ceshi_xunlian\datasetA"
DEFAULT_OUT     = r"D:\python\PythonProject3\mimo\fag_se_final"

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

GATE_LAM     = 0.4    # 残差门控增益幅度：gain ∈ [0.6, 1.4]
LAMBDA_GATE  = 0.1    # 门控分离损失权重
GATE_GAP     = 0.15   # 门控类间最小 L2 间距
GRAD_CLIP    = 5.0    # 梯度裁剪
SE_REDUCTION = 8      # SE 通道压缩比


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ================================================================
#  模型组件
# ================================================================

class FrequencyAttentionGate(nn.Module):
    """残差频率门控：gain = 1 + lam*(2*sigmoid(z) - 1) ∈ [1-lam, 1+lam]。"""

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
        # 末层 BN 置零 -> 初始 sigmoid 输出 0.5 -> gain≡1（恒等）
        nn.init.constant_(self.mlp[-1].weight, 0.0)
        nn.init.constant_(self.mlp[-1].bias, 0.0)

    def forward(self, x, return_gate=False):
        pooled = x.mean(dim=-1).squeeze(1)              # (B, n_mels)
        g = torch.sigmoid(self.mlp(pooled))             # (B, n_mels)
        gain = 1.0 + self.lam * (2.0 * g - 1.0)         # [1-lam, 1+lam]
        out = x * gain.unsqueeze(1).unsqueeze(-1)
        return (out, gain) if return_gate else out


class SELayer(nn.Module):
    """Squeeze-and-Excitation 通道注意力。"""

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


class FAGSENet(nn.Module):
    """
    FAG + SE 双重注意力 CNN：
      输入 (B,1,128,128) -> FAG 频率门控
        -> [Conv x2 + SE + MaxPool] x3 -> GAP + Dropout -> FC -> 2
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
#  数据集（仅 datasetA，无增强）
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
        sys.exit("[错误] 未找到 drone/background 目录: %s" % dataset_path)

    files, labels = [], []
    for d, lab in [(drone_dir, 1), (back_dir, 0)]:
        fs = sorted(
            str(p) for p in d.iterdir()
            if p.suffix.lower() in (".wav", ".mp3", ".flac", ".ogg"))
        if limit_per_class > 0:
            fs = fs[:limit_per_class]
        files += fs
        labels += [lab] * len(fs)
        print("  [%s] %d 个文件" % (d.name, len(fs)))
    return files, np.array(labels)


def split_dataset(files, labels, seed):
    """按类分层 70/15/15：训练 / 验证 / 测试。"""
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
#  损失 / 训练 / 评估
# ================================================================

def gate_separation_loss(drone_gates, bg_gates, target_gap=GATE_GAP):
    """
    门控分离损失（防塌缩）：
      - 拉大无人机/背景的平均门控间距（下限 target_gap）
      - 压缩类内门控方差，形成清晰的类条件频响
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
#  单种子训练
# ================================================================

def train_one_seed(files, labels, device, out_dir, seed, args):
    set_seed(seed)
    (tr_f, tr_l), (va_f, va_l), (te_f, te_l) = split_dataset(files, labels, seed)
    print("  训练 %d  验证 %d  测试 %d" % (len(tr_f), len(va_f), len(te_f)))

    model = FAGSENet().to(device)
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
    ckpt_path = Path(out_dir) / ("fag_se_seed%d.pth" % seed)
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
            print("    [s%d] 早停 @ ep%d (best ep%d, val_f1=%.4f)"
                  % (seed, epoch, best_epoch, best_val_f1))
            break

    train_time = time.time() - t0

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    test_m = evaluate(model, test_loader, criterion, device)

    print("    [s%d] 测试: Acc=%.4f F1=%.4f AUC=%.4f (%.0fs)"
          % (seed, test_m["acc"], test_m["f1"], test_m["auc"], train_time))

    return {
        "seed": seed, "n_params": n_params,
        "best_epoch": best_epoch, "best_val_f1": best_val_f1,
        "test": test_m, "history": history,
        "train_time": train_time, "ckpt": str(ckpt_path),
    }


# ================================================================
#  汇总输出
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
    print("  已保存 -> %s" % csv_path)

    # 汇总文本
    def ms(key):
        v = np.array([r["test"][key] for r in runs], dtype=float)
        return v.mean(), v.std(ddof=0)

    lines = []
    lines.append("=" * 70)
    lines.append("  FAG+SE 训练汇总（datasetA，分层 70/15/15）")
    lines.append("=" * 70)
    lines.append("  种子: %s   epochs<=%d   batch=%d   patience=%d"
                 % (args.seeds, args.epochs, args.batch_size, args.patience))
    lines.append("  FAG: 残差门控 gain in [%.1f,%.1f] + 门控分离损失 lam=%s gap=%s"
                 % (1 - GATE_LAM, 1 + GATE_LAM, args.lambda_gate, args.gate_gap))
    lines.append("  优化: AdamW lr=%g wd=%g + CosineAnnealing + 梯度裁剪 %g"
                 % (LR, WEIGHT_DECAY, GRAD_CLIP))
    lines.append("")
    lines.append("  %-10s %-16s %-16s %-16s %s"
                 % ("指标", "Acc", "F1", "AUC", "Epoch"))
    lines.append("  " + "-" * 66)
    row = ["%.4f+-%.4f" % (ms("acc")[0], ms("acc")[1]),
           "%.4f+-%.4f" % (ms("f1")[0], ms("f1")[1]),
           "%.4f+-%.4f" % (ms("auc")[0], ms("auc")[1])]
    be = np.array([r["best_epoch"] for r in runs], dtype=float)
    lines.append("  %-10s %-16s %-16s %-16s %.1f"
                 % ("测试集", row[0], row[1], row[2], be.mean()))
    lines.append("")
    lines.append("  逐种子明细 (Acc / F1 / AUC):")
    for r in runs:
        m = r["test"]
        lines.append("    s%-3d %.4f / %.4f / %.4f   best_ep=%d"
                     % (r["seed"], m["acc"], m["f1"], m["auc"],
                        r["best_epoch"]))
    lines.append("")
    lines.append("  累计混淆矩阵（跨种子求和）:")
    cm_sum = np.sum([r["test"]["cm"] for r in runs], axis=0)
    if cm_sum.shape == (2, 2):
        tn, fp, fn, tp = cm_sum.ravel()
        lines.append("    TN=%d FP=%d FN=%d TP=%d" % (tn, fp, fn, tp))
        lines.append("    虚警率=%.2f%%  漏检率=%.2f%%"
                     % (fp / max(tn + fp, 1) * 100, fn / max(fn + tp, 1) * 100))
    lines.append("=" * 70)

    text = "\n".join(lines)
    print("\n" + text)
    txt_path = Path(out_dir) / "train_summary.txt"
    with open(txt_path, "w", encoding="utf-8-sig") as f:
        f.write(text + "\n")
    print("\n  已保存 -> %s" % txt_path)


def plot_curves(runs, out_dir):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))
    fig.suptitle("FAG+SE 训练曲线（datasetA）", fontsize=14, fontweight="bold")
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
    ax1.set_title("Loss（实线=训练，虚线=验证）")
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3)

    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_title("Accuracy（实线=训练，虚线=验证）")
    ax2.legend(fontsize=9, loc="lower right")
    ax2.grid(True, alpha=0.3)

    p = Path(out_dir) / "training_curves.png"
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  已保存 -> %s" % p)


# ================================================================
#  主程序
# ================================================================

def main():
    parser = argparse.ArgumentParser(
        description="FAG+SE 双重注意力训练（datasetA）")
    parser.add_argument("--dataset", type=str, default=DEFAULT_DATASET)
    parser.add_argument("--out", type=str, default=DEFAULT_OUT)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--epochs", type=int, default=MAX_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--patience", type=int, default=PATIENCE)
    parser.add_argument("--limit", type=int, default=0,
                        help="每类最多取多少文件（0=全部，冒烟测试用）")
    parser.add_argument("--lambda-gate", type=float, default=LAMBDA_GATE)
    parser.add_argument("--gate-gap", type=float, default=GATE_GAP)
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 70)
    print("  FAG+SE 双重注意力训练（datasetA）")
    print("=" * 70)
    print("  设备: %s   种子: %s" % (device, args.seeds))
    print("  数据: %s" % args.dataset)
    print("  输出: %s" % out_dir)
    if len(args.seeds) >= 3 and args.limit == 0:
        print("  ! 共 %d 次训练，CPU 上约需 2~3 小时"
              % len(args.seeds))
    print()

    print("[1/2] 加载数据 ...")
    files, labels = load_file_list(args.dataset, args.limit)
    n_drone = int(labels.sum())
    print("  总计 %d 样本（drone=%d, background=%d）"
          % (len(files), n_drone, len(files) - n_drone))

    runs = []
    for seed in args.seeds:
        print("\n[2/2] 种子 %d ..." % seed)
        runs.append(train_one_seed(files, labels, device,
                                   out_dir, seed, args))

    print("\n[3/3] 汇总输出 ...")
    save_results(runs, out_dir, args)
    plot_curves(runs, out_dir)

    print("\n  输出文件:")
    for p in sorted(Path(out_dir).iterdir()):
        if p.is_file():
            print("    %-24s (%.1f KB)"
                  % (p.name, p.stat().st_size / 1024))
    print("\n[OK] 训练完成！")


if __name__ == "__main__":
    main()
