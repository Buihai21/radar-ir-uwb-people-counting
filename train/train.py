# -*- coding: utf-8 -*-
"""
Pipeline Huấn Luyện & Tối Ưu Hóa Trọng Số (High-Performance Training Pipeline):
Tích hợp:
  1. Tự động tính trọng số cân bằng lớp (Inverse Class Frequency Weights)
  2. Tăng cường dữ liệu trực tuyến (Online Data Augmentation: Jitter, Scaling, Time Roll)
  3. Mạng RadarResNet kèm Asymmetric Radar-CBAM
  4. Lập lịch học Cosine Annealing + Optimizer AdamW
  5. Đánh giá OOF độc lập từng fold và Đánh giá 5-Fold Soft Ensemble (Bầu cử mềm)
  6. Lưu mô hình tốt nhất vào results/best_model.pth và toàn bộ fold vào results/ensemble/
"""
import os
import sys
import copy
import json
import glob
import argparse
import platform
import numpy as np
import pandas as pd
import sklearn
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import StratifiedGroupKFold, GroupKFold
from sklearn.metrics import classification_report, confusion_matrix

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

if sys.stdout.encoding and sys.stdout.encoding.lower() not in ('utf-8', 'utf8'):
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass
if sys.stderr.encoding and sys.stderr.encoding.lower() not in ('utf-8', 'utf8'):
    try:
        sys.stderr.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

from main import config
from model.cnn_model import RadarCountingCNN
from preprocessing.signal_filters import process_and_cache_dataset

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def augment_radar_batch(x: torch.Tensor) -> torch.Tensor:
    """Tăng cường dữ liệu bảo toàn bản chất vật lý của sóng phản xạ Radar."""
    # 1. Thêm nhiễu Gaussian vi mô
    noise = torch.randn_like(x) * 0.012
    x = x + noise

    # 2. Co giãn biên độ ngẫu nhiên nhẹ (mô phỏng người to/nhỏ hoặc xa/gần nhẹ)
    scale = torch.empty(x.size(0), 1, 1, 1, device=x.device).uniform_(0.92, 1.08)
    x = x * scale

    # 3. Trượt thời gian ngẫu nhiên 1-2 frames
    if torch.rand(1).item() > 0.4:
        shift = torch.randint(-2, 3, (1,)).item()
        x = torch.roll(x, shifts=shift, dims=2)

    return x


def create_ordinal_smooth_labels(targets: torch.Tensor, num_classes: int = config.NUM_CLASSES, center_prob: float = 0.94):
    """
    Tạo phân phối nhãn mềm định hướng thứ tự (Ordinal Neighbor Smoothing):
    Ví dụ nhãn là 2: P(2) = 0.94, P(1) = 0.03, P(3) = 0.03.
    Tập trung tối đa xác suất vào lớp chuẩn (94%), phạt nặng lỗi nhầm lớp lân cận (đặc biệt 4 vs 5 người),
    đồng thời giữ bản chất phạt theo cự ly thứ tự.
    """
    batch_size = targets.size(0)
    smooth_targets = torch.zeros(batch_size, num_classes, device=targets.device)
    side_prob = (1.0 - center_prob) / 2.0

    for i in range(batch_size):
        c = targets[i].item()
        smooth_targets[i, c] = center_prob
        if c - 1 >= 0:
            smooth_targets[i, c - 1] += side_prob
        else:
            smooth_targets[i, c] += side_prob

        if c + 1 < num_classes:
            smooth_targets[i, c + 1] += side_prob
        else:
            smooth_targets[i, c] += side_prob

    return smooth_targets


class OrdinalCrossEntropyLoss(nn.Module):
    def __init__(self, class_weights=None, center_prob=0.94):
        super(OrdinalCrossEntropyLoss, self).__init__()
        self.class_weights = class_weights
        self.center_prob = center_prob

    def forward(self, logits, targets):
        log_probs = F.log_softmax(logits, dim=1)
        soft_targets = create_ordinal_smooth_labels(targets, num_classes=logits.size(1), center_prob=self.center_prob)

        loss_per_sample = -(soft_targets * log_probs).sum(dim=1)
        if self.class_weights is not None:
            sample_weights = self.class_weights[targets]
            loss_per_sample = loss_per_sample * sample_weights

        return loss_per_sample.mean()


def evaluate_batch(model, dataloader, criterion):
    model.eval()
    total_loss = 0.0
    correct_top1 = 0
    correct_tol1 = 0
    total_samples = 0
    all_probs = []
    all_targets = []

    with torch.no_grad():
        for inputs, targets in dataloader:
            inputs = inputs.to(device)
            targets = targets.to(device)

            outputs = model(inputs)
            loss = criterion(outputs, targets)

            total_loss += loss.item() * len(targets)
            probs = F.softmax(outputs, dim=1)
            preds = torch.argmax(probs, dim=1)

            correct_top1 += (preds == targets).sum().item()
            correct_tol1 += (torch.abs(preds - targets) <= 1).sum().item()
            total_samples += len(targets)

            all_probs.append(probs.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())

    avg_loss = total_loss / max(1, total_samples)
    top1_acc = correct_top1 / max(1, total_samples)
    tol1_acc = correct_tol1 / max(1, total_samples)
    all_probs_arr = np.concatenate(all_probs, axis=0) if all_probs else np.array([])
    return avg_loss, top1_acc, tol1_acc, all_probs_arr, np.array(all_targets)


def plot_and_save_confusion_matrix(cm, class_labels, save_path, title="Ma trận Nhầm lẫn Toàn bộ Dữ liệu"):
    fig, ax = plt.subplots(figsize=(8, 7), dpi=300)
    cm_norm = cm.astype('float') / (cm.sum(axis=1)[:, np.newaxis] + 1e-9)

    cax = ax.matshow(cm_norm, cmap=plt.cm.Blues, vmin=0, vmax=1.0)
    fig.colorbar(cax, fraction=0.046, pad=0.04)

    num_classes = len(class_labels)
    ax.set_xticks(range(num_classes))
    ax.set_yticks(range(num_classes))
    ax.set_xticklabels(class_labels, rotation=45, ha="left", fontsize=10)
    ax.set_yticklabels(class_labels, fontsize=10)

    for i in range(num_classes):
        for j in range(num_classes):
            raw_val = cm[i, j]
            pct_val = cm_norm[i, j] * 100
            color = "white" if cm_norm[i, j] > 0.5 else "black"
            ax.text(j, i, f"{raw_val}\n({pct_val:.1f}%)",
                    ha="center", va="center", color=color, fontsize=9, fontweight='bold')

    ax.set_xlabel("Dự đoán của Mô hình (Predicted)", fontsize=12, fontweight='bold', labelpad=10)
    ax.set_ylabel("Thực tế (Ground Truth)", fontsize=12, fontweight='bold', labelpad=10)
    ax.set_title(title, fontsize=13, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"[ĐỒ THỊ] Đã lưu ma trận nhầm lẫn tại: {save_path}")


def plot_and_save_training_curves(all_fold_histories, save_path):
    """
    Vẽ đường cong huấn luyện Trung bình 5 fold ± độ lệch chuẩn (5-Fold Mean ± Std),
    căn theo số epoch ngắn nhất chung của 5 fold.
    Panel trái: Train Loss & Val Loss + đánh dấu Best epoch (Val Loss trung bình thấp nhất).
    Panel phải: Train Top-1 Acc & Val Top-1 Acc (2 đường chính) + Val dung sai ±1 (chỉ số phụ, nét đứt).
    """
    if isinstance(all_fold_histories, dict):
        all_fold_histories = [all_fold_histories]
    all_fold_histories = [h for h in all_fold_histories if h and len(h.get('train_loss', [])) > 0]
    if not all_fold_histories:
        return

    n_folds = len(all_fold_histories)
    min_epochs = min(len(h['train_loss']) for h in all_fold_histories)
    epochs_range = np.arange(1, min_epochs + 1)

    tr_loss = np.array([h['train_loss'][:min_epochs] for h in all_fold_histories], dtype=float)
    va_loss = np.array([h['val_loss'][:min_epochs] for h in all_fold_histories], dtype=float)
    tr_acc = np.array([h['train_acc'][:min_epochs] for h in all_fold_histories], dtype=float) * 100.0
    va_acc = np.array([h['val_acc'][:min_epochs] for h in all_fold_histories], dtype=float) * 100.0
    va_tol = np.array([h['val_tol_acc'][:min_epochs] for h in all_fold_histories], dtype=float) * 100.0

    tr_loss_m, tr_loss_s = tr_loss.mean(axis=0), tr_loss.std(axis=0)
    va_loss_m, va_loss_s = va_loss.mean(axis=0), va_loss.std(axis=0)
    tr_acc_m, tr_acc_s = tr_acc.mean(axis=0), tr_acc.std(axis=0)
    va_acc_m, va_acc_s = va_acc.mean(axis=0), va_acc.std(axis=0)
    va_tol_m, va_tol_s = va_tol.mean(axis=0), va_tol.std(axis=0)

    best_idx = int(np.argmin(va_loss_m))
    best_epoch = int(epochs_range[best_idx])
    best_val_loss_mean = float(va_loss_m[best_idx])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.6), dpi=300)

    # Panel trái: Loss (Hàm mất mát)
    ax1.plot(epochs_range, tr_loss_m, label='Train Loss (Hàm mất mát huấn luyện)', color='#1976D2', linewidth=2.2)
    ax1.fill_between(epochs_range, tr_loss_m - tr_loss_s, tr_loss_m + tr_loss_s, color='#1976D2', alpha=0.15)
    ax1.plot(epochs_range, va_loss_m, label='Val Loss (Hàm mất mát kiểm định)', color='#D32F2F', linewidth=2.2)
    ax1.fill_between(epochs_range, va_loss_m - va_loss_s, va_loss_m + va_loss_s, color='#D32F2F', alpha=0.15)

    ax1.axvline(best_epoch, color='#D97706', linestyle='--', linewidth=1.6)
    ax1.scatter([best_epoch], [best_val_loss_mean], color='#D97706', s=65, zorder=5)
    ax1.annotate(
        f'Best epoch: {best_epoch}\n(Val Loss TB thấp nhất = {best_val_loss_mean:.4f})',
        xy=(best_epoch, best_val_loss_mean),
        xytext=(min(best_epoch + 2, max(1, min_epochs - 14)), best_val_loss_mean + max(0.18, float(va_loss_s[best_idx]))),
        arrowprops=dict(arrowstyle='->', color='#B45309', lw=1.3),
        fontsize=8.8, fontweight='bold', color='#78350F',
        bbox=dict(boxstyle='round,pad=0.3', fc='#FEF3C7', ec='#F59E0B', lw=1.0)
    )
    ax1.set_xlabel('Epoch (Lượt duyệt dữ liệu)', fontsize=10.5, fontweight='bold')
    ax1.set_ylabel('Loss (Hàm mất mát)', fontsize=10.5, fontweight='bold')
    ax1.set_title(f'Hàm Mất Mát (Loss) — Trung bình {n_folds} fold ± độ lệch chuẩn', fontsize=11.2, fontweight='bold')
    ax1.grid(True, linestyle=':', alpha=0.6)
    ax1.legend(fontsize=8.8, loc='upper right')

    # Panel phải: Accuracy (Độ chính xác)
    ax2.plot(epochs_range, tr_acc_m, label='Train Top-1 Acc (Độ chính xác tuyệt đối huấn luyện)', color='#388E3C', linewidth=2.2)
    ax2.fill_between(epochs_range, np.clip(tr_acc_m - tr_acc_s, 0, 100), np.clip(tr_acc_m + tr_acc_s, 0, 100), color='#388E3C', alpha=0.14)
    ax2.plot(epochs_range, va_acc_m, label='Val Top-1 Acc (Độ chính xác tuyệt đối kiểm định)', color='#1976D2', linewidth=2.2)
    ax2.fill_between(epochs_range, np.clip(va_acc_m - va_acc_s, 0, 100), np.clip(va_acc_m + va_acc_s, 0, 100), color='#1976D2', alpha=0.14)
    ax2.plot(epochs_range, va_tol_m, label='Val Dung sai ±1 (chỉ số phụ)', color='#7B1FA2', linewidth=1.8, linestyle='--')
    ax2.fill_between(epochs_range, np.clip(va_tol_m - va_tol_s, 0, 100), np.clip(va_tol_m + va_tol_s, 0, 100), color='#7B1FA2', alpha=0.10)

    ax2.axvline(best_epoch, color='#D97706', linestyle='--', linewidth=1.4, alpha=0.8)
    ax2.set_xlabel('Epoch (Lượt duyệt dữ liệu)', fontsize=10.5, fontweight='bold')
    ax2.set_ylabel('Độ chính xác / Accuracy (%)', fontsize=10.5, fontweight='bold')
    ax2.set_title(f'Độ Chính Xác (Accuracy) — Trung bình {n_folds} fold ± độ lệch chuẩn', fontsize=11.2, fontweight='bold')
    ax2.set_ylim(0, 104)
    ax2.grid(True, linestyle=':', alpha=0.6)
    ax2.legend(fontsize=8.5, loc='lower right')

    fig.suptitle(f'Đường Cong Huấn Luyện — Trung bình {n_folds} fold ± độ lệch chuẩn (căn đến Epoch chung {min_epochs})',
                 fontsize=12.5, fontweight='bold', y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[ĐỒ THỊ] Đã lưu đường cong huấn luyện tại: {save_path}")


def get_file_metadata_lookup():
    """
    Ánh xạ global_file_id sang thông tin tệp (file_id, class, basename, path).
    Đồng bộ chính xác với quy trình tiền xử lý trong preprocessing/signal_filters.py.
    """
    lookup = {}
    gid = 0
    for cls in config.SELECTED_CLASSES:
        cf = os.path.join(config.DATA_DIR, f"class_{cls}")
        if not os.path.isdir(cf):
            continue
        for fp in sorted(glob.glob(os.path.join(cf, "*.csv"))):
            try:
                with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                    line_count = sum(1 for _ in f)
                if line_count >= config.WINDOW_SIZE:
                    rel_p = os.path.relpath(fp, config.PROJECT_ROOT).replace("\\", "/")
                    base = os.path.basename(fp)
                    lookup[gid] = {
                        "file_id": int(gid),
                        "class": int(cls),
                        "basename": base,
                        "path": rel_p
                    }
                    gid += 1
            except Exception:
                continue
    return lookup


def export_run_metadata(run_dir, folds_iter, file_ids):
    """Xuất config.json, env.json, split.json và history.csv vào thư mục run cách ly."""
    os.makedirs(run_dir, exist_ok=True)
    os.makedirs(os.path.join(run_dir, "figures"), exist_ok=True)
    os.makedirs(os.path.join(run_dir, "models"), exist_ok=True)

    # 1. config.json
    cfg_data = {}
    for attr in dir(config):
        if attr.isupper() and not attr.startswith("__"):
            val = getattr(config, attr)
            if isinstance(val, (int, float, str, bool, list, tuple, dict)) or val is None:
                cfg_data[attr] = val
            elif isinstance(val, (os.PathLike, Path)):
                cfg_data[attr] = str(val)
            else:
                cfg_data[attr] = str(val)
    with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg_data, f, indent=2, ensure_ascii=False)

    # 2. env.json
    env_data = {
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda if torch.cuda.is_available() else None,
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "sklearn": sklearn.__version__,
    }
    with open(os.path.join(run_dir, "env.json"), "w", encoding="utf-8") as f:
        json.dump(env_data, f, indent=2, ensure_ascii=False)

    # 3. split.json
    file_map = get_file_metadata_lookup()
    split_data = {}
    for fold_idx, (train_idx, val_idx) in enumerate(folds_iter, 1):
        val_fids = sorted(list(set(int(fid) for fid in file_ids[val_idx])))
        train_fids = sorted(list(set(int(fid) for fid in file_ids[train_idx])))
        split_data[f"fold_{fold_idx}"] = {
            "val_files": [file_map.get(fid, {"file_id": fid, "basename": f"file_{fid}.csv", "path": f"unknown/{fid}"}) for fid in val_fids],
            "train_files": [file_map.get(fid, {"file_id": fid, "basename": f"file_{fid}.csv", "path": f"unknown/{fid}"}) for fid in train_fids],
            "val_file_ids": val_fids,
            "train_file_ids": train_fids,
            "num_val_windows": int(len(val_idx)),
            "num_train_windows": int(len(train_idx))
        }
    with open(os.path.join(run_dir, "split.json"), "w", encoding="utf-8") as f:
        json.dump(split_data, f, indent=2, ensure_ascii=False)

    # 4. history.csv (header with fold column)
    hist_file = os.path.join(run_dir, "history.csv")
    with open(hist_file, "w", encoding="utf-8") as f:
        f.write("fold,epoch,train_loss,val_loss,train_acc,val_acc,val_tol_acc\n")


def run_pipeline(dry_run: bool = False, run_dir: str = None, tag: str = "train"):
    set_seed(42)

    # 1. Nạp cache dữ liệu
    if dry_run and not os.path.exists(config.CACHE_FILE):
        raise RuntimeError(f"Cache file {config.CACHE_FILE} không tồn tại khi chạy dry-run.")
    elif not os.path.exists(config.CACHE_FILE):
        print(f"[THÔNG BÁO] Chưa có file cache: {config.CACHE_FILE}. Đang tự động chạy tiền xử lý...")
        process_and_cache_dataset()

    print(f"\n[NẠP DỮ LIỆU] Đang nạp cache từ: {config.CACHE_FILE}")
    cached = np.load(config.CACHE_FILE)
    X = cached['X']             # [N, 1, 40, 903]
    y = cached['y']             # [N]
    file_ids = cached['file_ids'] # [N]

    num_samples = len(X)
    unique_files = np.unique(file_ids)
    print(f"- Tổng số mẫu cửa sổ: {num_samples}")
    print(f"- Tổng số file đo độc lập: {len(unique_files)} files")
    print(f"- Thiết bị tính toán: {device}")

    # 2. Tính trọng số cân bằng lớp (Inverse Class Frequency)
    class_counts = np.bincount(y, minlength=config.NUM_CLASSES)
    weights = len(y) / (config.NUM_CLASSES * np.maximum(class_counts, 1).astype(np.float32))
    # Làm mịn nhẹ trọng số (căn bậc 2) để tránh phạt quá gắt
    weights = np.sqrt(weights)
    weights = weights / weights.mean()
    class_weights_tensor = torch.from_numpy(weights).float().to(device)
    print("- Trọng số cân bằng lớp:", [f"{w:.2f}" for w in weights])

    # 3. Phân chia GroupKFold theo File
    n_splits = min(config.N_SPLITS, len(unique_files))
    print(f"- Chiến lược kiểm thử: {n_splits}-Fold Cross-Validation theo cấp độ tệp đo (No Leakage).")

    try:
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)
        folds_iter = list(splitter.split(X, y, groups=file_ids))
    except Exception as e:
        print(f"[CẢNH BÁO] StratifiedGroupKFold thất bại ({e}) -> Đang rơi về GroupKFold dự phòng!", flush=True)
        splitter = GroupKFold(n_splits=n_splits)
        folds_iter = list(splitter.split(X, y, groups=file_ids))

    # Xử lý chế độ RUN DIRECTORY hoặc DRY-RUN
    if run_dir is not None:
        target_run_dir = os.path.abspath(run_dir)
    elif dry_run:
        target_run_dir = str(config.make_run_dir(tag))
    else:
        target_run_dir = None

    if target_run_dir is not None:
        export_run_metadata(target_run_dir, folds_iter, file_ids)

    if dry_run:
        print("\n" + "=" * 70)
        print(f"[DRY-RUN] Đã khởi tạo thành công thư mục run cách ly:")
        print(f"  -> Path: {target_run_dir}")
        print(f"  -> Đã ghi metadata: config.json, env.json, split.json, history.csv")
        print(f"[DRY-RUN] Không chạy epoch nào, không ghi checkpoint, không sửa cache.")
        print("=" * 70)
        return target_run_dir

    if target_run_dir is not None:
        models_save_dir = os.path.join(target_run_dir, "models")
        ensemble_save_dir = os.path.join(models_save_dir, "ensemble")
        os.makedirs(ensemble_save_dir, exist_ok=True)
        figure_save_dir = os.path.join(target_run_dir, "figures")
        os.makedirs(figure_save_dir, exist_ok=True)
        model_save_path = os.path.join(models_save_dir, config.MODEL_NAME)
        summary_txt = os.path.join(target_run_dir, "metrics_summary.txt")
        history_csv_path = os.path.join(target_run_dir, "history.csv")
    else:
        models_save_dir = config.RESULTS_DIR
        ensemble_save_dir = config.ENSEMBLE_DIR
        figure_save_dir = config.FIGURE_DIR
        model_save_path = config.MODEL_PATH
        summary_txt = os.path.join(config.RESULTS_DIR, "metrics_summary.txt")
        history_csv_path = os.path.join(config.RESULTS_DIR, "history.csv")
        with open(history_csv_path, "w", encoding="utf-8") as f:
            f.write("fold,epoch,train_loss,val_loss,train_acc,val_acc,val_tol_acc\n")

    oof_probs = np.zeros((num_samples, config.NUM_CLASSES), dtype=np.float32)
    oof_targets = np.zeros(num_samples, dtype=np.int64)
    oof_mask = np.zeros(num_samples, dtype=bool)

    best_global_val_loss = float('inf')
    best_model_state = None
    best_history = None
    all_fold_histories = []

    criterion = OrdinalCrossEntropyLoss(class_weights=class_weights_tensor, center_prob=0.94)

    print("\n" + "=" * 70)
    print(f"BẮT ĐẦU HUẤN LUYỆN TỐI ƯU HÓA {n_splits}-FOLD CROSS-VALIDATION")
    print("=" * 70)

    fold_models = []

    for fold_idx, (train_idx, val_idx) in enumerate(folds_iter, 1):
        print(f"\n>>> [FOLD {fold_idx}/{n_splits}]: Train {len(train_idx)} mẫu ({len(np.unique(file_ids[train_idx]))} files) | Val {len(val_idx)} mẫu ({len(np.unique(file_ids[val_idx]))} files)", flush=True)

        train_ds = TensorDataset(torch.from_numpy(X[train_idx]), torch.from_numpy(y[train_idx]))
        val_ds = TensorDataset(torch.from_numpy(X[val_idx]), torch.from_numpy(y[val_idx]))

        train_loader = DataLoader(train_ds, batch_size=config.BATCH_SIZE, shuffle=True, drop_last=False)
        val_loader = DataLoader(val_ds, batch_size=config.BATCH_SIZE, shuffle=False)

        model = RadarCountingCNN(num_classes=config.NUM_CLASSES).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=config.LR, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.EPOCHS, eta_min=1e-6)

        fold_best_loss = float('inf')
        fold_best_state = None
        patience_counter = 0

        fold_history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'train_tol_acc': [], 'val_acc': [], 'val_tol_acc': []}

        for epoch in range(1, config.EPOCHS + 1):
            model.train()
            train_loss_total = 0.0
            correct_train = 0
            correct_train_tol = 0
            total_train = 0

            for batch_x, batch_y in train_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)

                # Tăng cường dữ liệu thời gian thực
                batch_x = augment_radar_batch(batch_x)

                optimizer.zero_grad()
                logits = model(batch_x)
                loss = criterion(logits, batch_y)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                optimizer.step()

                train_loss_total += loss.item() * len(batch_y)
                preds = torch.argmax(logits, dim=1)
                correct_train += (preds == batch_y).sum().item()
                correct_train_tol += (torch.abs(preds - batch_y) <= 1).sum().item()
                total_train += len(batch_y)

            scheduler.step()

            train_loss = train_loss_total / max(1, total_train)
            train_acc = correct_train / max(1, total_train)
            train_tol = correct_train_tol / max(1, total_train)

            val_loss, val_acc, val_tol, _, _ = evaluate_batch(model, val_loader, criterion)

            fold_history['train_loss'].append(train_loss)
            fold_history['val_loss'].append(val_loss)
            fold_history['train_acc'].append(train_acc)
            fold_history['train_tol_acc'].append(train_tol)
            fold_history['val_acc'].append(val_acc)
            fold_history['val_tol_acc'].append(val_tol)

            if history_csv_path:
                with open(history_csv_path, "a", encoding="utf-8") as hf:
                    hf.write(f"{fold_idx},{epoch},{train_loss:.6f},{val_loss:.6f},{train_acc:.6f},{val_acc:.6f},{val_tol:.6f}\n")

            if val_loss < fold_best_loss:
                fold_best_loss = val_loss
                fold_best_state = copy.deepcopy(model.state_dict())
                patience_counter = 0
            else:
                patience_counter += 1

            # In log chi tiết mỗi epoch kèm flush=True để cập nhật tiến độ ngay lập tức ra terminal
            print(f"  Epoch [{epoch:03d}/{config.EPOCHS:03d}] - Train Loss: {train_loss:.4f} | Train Acc: {train_acc*100:.2f}% | Val Loss: {val_loss:.4f} | Val Acc: {val_acc*100:.2f}% | Val Dung sai ±1: {val_tol*100:.2f}%", flush=True)

            if patience_counter >= config.PATIENCE:
                print(f"  -> Early stopping tại epoch {epoch} (Validation loss tối ưu đạt tại {epoch - config.PATIENCE}).", flush=True)
                break

        # Lưu checkpoint của fold vào ensemble directory
        fold_save_path = os.path.join(ensemble_save_dir, f"fold_{fold_idx}.pth")
        torch.save(fold_best_state, fold_save_path)

        # Nạp lại state tối ưu nhất của fold để dự đoán xác suất OOF
        model.load_state_dict(fold_best_state)
        val_loss, val_acc, val_tol, probs, targets = evaluate_batch(model, val_loader, criterion)
        print(f"  => Kết quả Tối ưu Fold {fold_idx}: Val Loss = {val_loss:.4f} | Top-1 Acc = {val_acc*100:.2f}% | Dung sai ±1 = {val_tol*100:.2f}%", flush=True)

        oof_probs[val_idx] = probs
        oof_targets[val_idx] = targets
        oof_mask[val_idx] = True
        all_fold_histories.append(fold_history)

        if val_loss < best_global_val_loss:
            best_global_val_loss = val_loss
            best_model_state = fold_best_state
            best_history = fold_history

    # 4. Lưu mô hình tốt nhất toàn cục
    torch.save(best_model_state, model_save_path)
    print("\n" + "=" * 70)
    print(f"ĐÃ LƯU MÔ HÌNH TỐI ƯU VÀO: {model_save_path}")
    print(f"ĐÃ LƯU {n_splits} CHECKPOINTS ENSEMBLE VÀO: {ensemble_save_dir}")
    print("=" * 70)

    # 5. Đánh giá OOF tổng thể
    valid_oof_idx = np.where(oof_mask)[0]
    final_probs = oof_probs[valid_oof_idx]
    final_preds = np.argmax(final_probs, axis=1)
    final_targets = oof_targets[valid_oof_idx]

    overall_top1 = (final_preds == final_targets).mean()
    overall_tol1 = (np.abs(final_preds - final_targets) <= 1).mean()
    overall_mae = float(np.abs(final_preds - final_targets).mean())
    overall_severe = (np.abs(final_preds - final_targets) >= 2).mean()
    severe_count = int((np.abs(final_preds - final_targets) >= 2).sum())

    per_class_lines = []
    for cls_id in range(config.NUM_CLASSES):
        mask_c = (final_targets == cls_id)
        if mask_c.any():
            err_c = np.abs(final_preds[mask_c] - final_targets[mask_c])
            mae_c = float(err_c.mean())
            sev_c = float((err_c >= 2).mean()) * 100.0
            per_class_lines.append(
                f"  {config.CLASS_LABELS[cls_id]:<10s} | MAE: {mae_c:.3f} | Severe (>=2): {sev_c:5.2f}% ({int((err_c >= 2).sum())}/{int(mask_c.sum())})"
            )

    print("\n" + "#" * 70)
    print("BÁO CÁO ĐÁNH GIÁ TỔNG THỂ ARGMAX (OUT-OF-FOLD REPORT)")
    print("#" * 70)
    print(f"1. Độ chính xác tuyệt đối (Top-1 Accuracy):  {overall_top1*100:.2f}%")
    print(f"2. Sai số tuyệt đối trung bình (MAE):        {overall_mae:.3f} người")
    print(f"3. Độ chính xác dung sai ±1 (chỉ số phụ):    {overall_tol1*100:.2f}%")
    print(f"4. Lỗi nghiêm trọng (|Sai số| >= 2 người):   {overall_severe*100:.2f}% ({severe_count}/{len(final_targets)})")
    print("-" * 70)

    report_str = classification_report(
        final_targets,
        final_preds,
        target_names=config.CLASS_LABELS[:len(np.unique(final_targets))],
        digits=4
    )
    print(report_str)

    # 6. Vẽ đồ thị
    cm = confusion_matrix(final_targets, final_preds, labels=range(config.NUM_CLASSES))
    cm_path = os.path.join(figure_save_dir, "confusion_matrix.png")
    plot_and_save_confusion_matrix(cm, config.CLASS_LABELS, cm_path)

    if all_fold_histories:
        curves_path = os.path.join(figure_save_dir, "duong_cong_huan_luyen.png")
        plot_and_save_training_curves(all_fold_histories, curves_path)

    # 7. Ghi tóm tắt định lượng (Plain Argmax OOF — không hiệu chuẩn ngưỡng)
    with open(summary_txt, "w", encoding="utf-8") as f:
        f.write("BÁO CÁO KẾT QUẢ MÔ HÌNH ĐẾM NGƯỜI (0-5 NGƯỜI) — PLAIN ARGMAX OOF\n")
        f.write("=" * 60 + "\n")
        f.write(f"Top-1 Accuracy:        {overall_top1*100:.2f}% ({int((final_preds == final_targets).sum())}/{len(final_targets)})\n")
        f.write(f"MAE (people):          {overall_mae:.3f}\n")
        f.write(f"Tolerance ±1 Accuracy: {overall_tol1*100:.2f}% ({int((np.abs(final_preds - final_targets) <= 1).sum())}/{len(final_targets)})\n")
        f.write(f"Severe Error (>=2):    {overall_severe*100:.2f}% ({severe_count}/{len(final_targets)})\n")
        f.write(f"Best Val Loss:         {best_global_val_loss:.4f}\n\n")
        f.write("Per-class MAE & Severe Error (>=2):\n")
        f.write("\n".join(per_class_lines) + "\n\n")
        f.write("Classification Report:\n")
        f.write(report_str + "\n\n")
        f.write("Confusion Matrix:\n")
        f.write(str(cm) + "\n")
    print(f"[BÁO CÁO] Đã lưu tóm tắt định lượng vào: {summary_txt}")

    # 8. Lưu xác suất OOF để phục vụ phân tích tái lập (không hiệu chuẩn ngưỡng)
    oof_npy_path = os.path.join(target_run_dir if target_run_dir else config.RESULTS_DIR, "oof_probs.npy")
    np.save(oof_npy_path, oof_probs)

    if target_run_dir is not None:
        return target_run_dir


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Radar People Counting - Training Pipeline")
    parser.add_argument("--dry-run", action="store_true", help="Perform dry-run metadata export without training")
    parser.add_argument("--run-dir", type=str, default=None, help="Explicit directory for run artifacts")
    parser.add_argument("--tag", type=str, default="train", help="Tag for run directory creation")
    args = parser.parse_args()

    run_pipeline(dry_run=args.dry_run, run_dir=args.run_dir, tag=args.tag)
