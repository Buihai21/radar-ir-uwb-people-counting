# -*- coding: utf-8 -*-
"""
Export verified 300 DPI report figures computed 100% from real data files:
  - results/oof_probs.npy + data/cache/processed_dataset.npz ->
      1. figure/ma_tran_nham_lan_argmax.png    (Plain Argmax OOF Confusion Matrix)
      2. figure/bang_chi_so_danh_gia.png       (Plain Argmax Precision / Recall / F1-Score)
  - results/history.csv ->
      3. figure/duong_cong_huan_luyen.png      (5-Fold Mean ± Std + Per-Fold Val Loss Curves)

Zero hardcoded arrays, zero calibration, bilingual Vietnamese + English labels.
"""

import os
import sys
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

if sys.stdout.encoding and sys.stdout.encoding.lower() not in ('utf-8', 'utf8'):
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

from main import config

plt.rcParams['font.sans-serif'] = ['Segoe UI', 'Arial', 'DejaVu Sans', 'Tahoma']
plt.rcParams['font.family'] = 'sans-serif'

OUTPUT_DIR = config.FIGURE_DIR
os.makedirs(OUTPUT_DIR, exist_ok=True)
CLASS_LABELS = [f'{i} người' for i in range(config.NUM_CLASSES)]


def safe_savefig(fig, save_path):
    tmp_path = save_path + ".tmp.png"
    fig.savefig(tmp_path, bbox_inches='tight', pad_inches=0.22, dpi=300)
    plt.close(fig)
    for _ in range(5):
        try:
            if os.path.exists(save_path):
                os.remove(save_path)
            os.rename(tmp_path, save_path)
            break
        except Exception:
            time.sleep(0.3)
    else:
        if os.path.exists(tmp_path):
            os.replace(tmp_path, save_path)
    print(f"[ĐỒ THỊ] Đã xuất chuẩn: {save_path}")


def export_fig_cm_argmax(y, preds):
    cm = confusion_matrix(y, preds, labels=range(config.NUM_CLASSES))
    n_total = len(y)
    abs_err = np.abs(preds - y)
    top1_pct = float((abs_err == 0).mean()) * 100.0
    mae_val = float(abs_err.mean())
    tol1_pct = float((abs_err <= 1).mean()) * 100.0

    cm_norm = cm.astype('float') / (cm.sum(axis=1)[:, np.newaxis] + 1e-9)

    fig, ax = plt.subplots(figsize=(8.8, 7.6), dpi=300)
    im = ax.matshow(cm_norm, cmap='Blues', vmin=0, vmax=1.0)

    cbar = fig.colorbar(im, fraction=0.046, pad=0.04)
    cbar.set_label('Tỷ lệ theo hàng / Row rate (Recall — Độ nhạy)', fontsize=10.5, fontweight='bold', labelpad=10)

    ax.set_xticks(range(config.NUM_CLASSES))
    ax.set_yticks(range(config.NUM_CLASSES))
    ax.set_xticklabels(CLASS_LABELS, fontsize=10, fontweight='bold')
    ax.set_yticklabels(CLASS_LABELS, fontsize=10, fontweight='bold')

    for i in range(config.NUM_CLASSES):
        for j in range(config.NUM_CLASSES):
            cnt = cm[i, j]
            pct = cm_norm[i, j] * 100.0
            text_color = 'white' if cm_norm[i, j] > 0.5 else 'black'
            ax.text(j, i, f'{cnt}\n({pct:.1f}%)', ha='center', va='center',
                    color=text_color, fontsize=10, fontweight='bold')

    ax.set_xlabel('Dự đoán của Mô hình (Predicted Count — Quy tắc Argmax)', fontsize=11.5, fontweight='bold', labelpad=12)
    ax.set_ylabel('Nhãn thực tế (Ground Truth — Số người thật)', fontsize=11.5, fontweight='bold', labelpad=14)
    ax.set_title(
        f'Ma trận Nhầm lẫn (Confusion Matrix) — OOF (Đánh giá ngoài fold, N = {n_total:,})\n'
        f'Top-1 (Độ chính xác tuyệt đối): {top1_pct:.2f}% | MAE (Sai số TB): {mae_val:.3f} người | Dung sai ±1 (phụ): {tol1_pct:.2f}%',
        fontsize=11.2, fontweight='bold', pad=22
    )

    safe_savefig(fig, os.path.join(OUTPUT_DIR, 'ma_tran_nham_lan_argmax.png'))


def export_fig_classification_bar(y, preds):
    rep = classification_report(y, preds, target_names=CLASS_LABELS, output_dict=True, digits=4)
    categories = CLASS_LABELS + ['Macro Avg\n(TB vĩ mô)', 'Weighted Avg\n(TB trọng số)']
    keys = CLASS_LABELS + ['macro avg', 'weighted avg']

    precision = [rep[k]['precision'] * 100.0 for k in keys]
    recall    = [rep[k]['recall'] * 100.0 for k in keys]
    f1_score  = [rep[k]['f1-score'] * 100.0 for k in keys]

    x = np.arange(len(categories))
    width = 0.26

    fig, ax = plt.subplots(figsize=(13.8, 6.2), dpi=300)

    # Tách trực quan vùng giá trị trung bình bằng nền xám nhạt
    ax.axvspan(5.5, 7.6, color='#F1F5F9', alpha=0.95, zorder=0)
    ax.axvline(x=5.5, color='#64748B', linestyle='--', linewidth=1.6, zorder=2)

    rects1 = ax.bar(x - width, precision, width, label='Precision (Độ chuẩn xác)', color='#1976D2', zorder=3)
    rects2 = ax.bar(x,         recall,    width, label='Recall (Độ nhạy)',         color='#388E3C', zorder=3)
    rects3 = ax.bar(x + width, f1_score,  width, label='F1-Score (Điểm F1)',       color='#F57C00', zorder=3)

    def autolabel(rects):
        for rect in rects:
            h = rect.get_height()
            ax.annotate(f'{h:.1f}%',
                        xy=(rect.get_x() + rect.get_width() / 2, h),
                        xytext=(0, 3),
                        textcoords='offset points',
                        ha='center', va='bottom', fontsize=8.4, fontweight='bold')

    autolabel(rects1)
    autolabel(rects2)
    autolabel(rects3)

    ax.text(6.55, 76, 'Nhóm Tổng Hợp\n(Không phải lớp 6–7)', ha='center', va='top',
            fontsize=9.2, fontweight='bold', color='#475569',
            bbox=dict(boxstyle='round,pad=0.3', fc='white', ec='#CBD5E1'))

    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=9.8, fontweight='bold')
    ax.set_xlim(-0.6, 7.6)
    ax.set_ylabel('Tỷ lệ phần trăm (%)', fontsize=11, fontweight='bold')
    ax.set_title(
        f'Chỉ số Precision (Độ chuẩn xác), Recall (Độ nhạy) và F1-Score (Điểm F1) — Plain Argmax OOF (N = {len(y):,})\n'
        f'Macro F1 (TB vĩ mô): {rep["macro avg"]["f1-score"]*100:.2f}% | Weighted F1 (TB trọng số): {rep["weighted avg"]["f1-score"]*100:.2f}%',
        fontsize=11.5, fontweight='bold', pad=15
    )
    ax.set_ylim(0, 108)
    ax.grid(True, axis='y', linestyle=':', alpha=0.6, zorder=1)
    ax.legend(fontsize=9.5, loc='upper center', bbox_to_anchor=(0.45, 0.99), ncol=3, frameon=True, facecolor='white')

    safe_savefig(fig, os.path.join(OUTPUT_DIR, 'bang_chi_so_danh_gia.png'))


def export_fig_training_curves_from_csv(history_csv_path):
    if not os.path.exists(history_csv_path):
        raise FileNotFoundError(f"Không tìm thấy tệp lịch sử huấn luyện: {history_csv_path}")

    df = pd.read_csv(history_csv_path)
    required_cols = {'fold', 'epoch', 'train_loss', 'val_loss', 'train_acc', 'val_acc', 'val_tol_acc'}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"history.csv thiếu cột: {missing}")

    folds = sorted(df['fold'].unique())
    n_folds = len(folds)
    min_epochs = int(df.groupby('fold')['epoch'].max().min())
    df_c = df[df['epoch'] <= min_epochs].copy()

    epochs_range = np.arange(1, min_epochs + 1)

    def pivot_stats(col, scale=1.0):
        mat = df_c.pivot(index='fold', columns='epoch', values=col).loc[folds, epochs_range].values.astype(float) * scale
        return mat.mean(axis=0), mat.std(axis=0)

    tr_loss_m, tr_loss_s = pivot_stats('train_loss', 1.0)
    va_loss_m, va_loss_s = pivot_stats('val_loss', 1.0)
    tr_acc_m, tr_acc_s = pivot_stats('train_acc', 100.0)
    va_acc_m, va_acc_s = pivot_stats('val_acc', 100.0)
    va_tol_m, va_tol_s = pivot_stats('val_tol_acc', 100.0)

    best_idx = int(np.argmin(va_loss_m))
    best_epoch = int(epochs_range[best_idx])
    best_val_loss_mean = float(va_loss_m[best_idx])

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(20.2, 5.8), dpi=300)

    # Panel 1: Loss trung bình 5 fold (căn đến epoch chung ngắn nhất)
    ax1.plot(epochs_range, tr_loss_m, label='Train Loss (Hàm mất mát huấn luyện)', color='#1976D2', linewidth=2.2)
    ax1.fill_between(epochs_range, tr_loss_m - tr_loss_s, tr_loss_m + tr_loss_s, color='#1976D2', alpha=0.15)
    ax1.plot(epochs_range, va_loss_m, label='Val Loss (Hàm mất mát kiểm định)', color='#D32F2F', linewidth=2.2)
    ax1.fill_between(epochs_range, va_loss_m - va_loss_s, va_loss_m + va_loss_s, color='#D32F2F', alpha=0.15)

    ax1.axvline(best_epoch, color='#D97706', linestyle='--', linewidth=1.6)
    ax1.scatter([best_epoch], [best_val_loss_mean], color='#D97706', s=65, zorder=5)
    ax1.annotate(
        f'Best epoch (trung bình 5 fold): {best_epoch}\n(Val Loss TB = {best_val_loss_mean:.4f})',
        xy=(best_epoch, best_val_loss_mean),
        xytext=(min(best_epoch + 2, max(1, min_epochs - 18)), best_val_loss_mean + max(0.22, float(va_loss_s[best_idx]))),
        arrowprops=dict(arrowstyle='->', color='#B45309', lw=1.3),
        fontsize=8.3, fontweight='bold', color='#78350F',
        bbox=dict(boxstyle='round,pad=0.3', fc='#FEF3C7', ec='#F59E0B', lw=1.0)
    )
    ax1.set_xlabel('Epoch (Lượt duyệt dữ liệu)', fontsize=10.2, fontweight='bold')
    ax1.set_ylabel('Loss (Hàm mất mát)', fontsize=10.2, fontweight='bold')
    ax1.set_title(f'Hàm Mất Mát — TB {n_folds} fold ± ĐLC (đến ep {min_epochs})', fontsize=10.8, fontweight='bold')
    ax1.grid(True, linestyle=':', alpha=0.6)
    ax1.legend(fontsize=8.2, loc='upper right')

    # Panel 2: Accuracy trung bình 5 fold
    ax2.plot(epochs_range, tr_acc_m, label='Train Top-1 Acc (Huấn luyện)', color='#388E3C', linewidth=2.2)
    ax2.fill_between(epochs_range, np.clip(tr_acc_m - tr_acc_s, 0, 100), np.clip(tr_acc_m + tr_acc_s, 0, 100), color='#388E3C', alpha=0.14)
    ax2.plot(epochs_range, va_acc_m, label='Val Top-1 Acc (Kiểm định)', color='#1976D2', linewidth=2.2)
    ax2.fill_between(epochs_range, np.clip(va_acc_m - va_acc_s, 0, 100), np.clip(va_acc_m + va_acc_s, 0, 100), color='#1976D2', alpha=0.14)
    ax2.plot(epochs_range, va_tol_m, label='Val Dung sai ±1 (chỉ số phụ)', color='#7B1FA2', linewidth=1.8, linestyle='--')
    ax2.fill_between(epochs_range, np.clip(va_tol_m - va_tol_s, 0, 100), np.clip(va_tol_m + va_tol_s, 0, 100), color='#7B1FA2', alpha=0.10)

    ax2.axvline(best_epoch, color='#D97706', linestyle='--', linewidth=1.4, alpha=0.8)
    ax2.set_xlabel('Epoch (Lượt duyệt dữ liệu)', fontsize=10.2, fontweight='bold')
    ax2.set_ylabel('Độ chính xác / Accuracy (%)', fontsize=10.2, fontweight='bold')
    ax2.set_title(f'Độ Chính Xác — TB {n_folds} fold ± ĐLC (đến ep {min_epochs})', fontsize=10.8, fontweight='bold')
    ax2.set_ylim(0, 104)
    ax2.grid(True, linestyle=':', alpha=0.6)
    ax2.legend(fontsize=8.2, loc='lower right')

    # Panel 3: Val Loss từng fold riêng (đến đúng epoch dừng của từng fold)
    fold_colors = ['#1D4ED8', '#059669', '#D97706', '#DC2626', '#7C3AED']
    stop_parts = []
    for idx_f, f_id in enumerate(folds):
        df_f = df[df['fold'] == f_id].sort_values('epoch')
        ep_f = df_f['epoch'].values
        vl_f = df_f['val_loss'].values
        col_f = fold_colors[idx_f % len(fold_colors)]

        best_i = int(np.argmin(vl_f))
        best_ep_f = int(ep_f[best_i])
        best_vl_f = float(vl_f[best_i])
        stop_ep_f = int(ep_f[-1])
        stop_vl_f = float(vl_f[-1])
        stop_parts.append((int(f_id), stop_ep_f))

        ax3.plot(ep_f, vl_f, color=col_f, linewidth=1.5, alpha=0.9,
                 label=f'Fold {int(f_id)} (best ep {best_ep_f}, dừng ep {stop_ep_f})')
        ax3.scatter([best_ep_f], [best_vl_f], color=col_f, marker='o', s=45, zorder=5, edgecolors='white', linewidths=0.7)
        ax3.scatter([stop_ep_f], [stop_vl_f], color=col_f, marker='X', s=52, zorder=5, edgecolors='white', linewidths=0.5)

    # Nhóm chú thích các fold dừng cùng epoch (ví dụ Fold 4/5 dừng ep 40)
    by_stop = {}
    for fid, sep in stop_parts:
        by_stop.setdefault(sep, []).append(str(fid))
    ordered_stops = []
    seen_sep = set()
    for fid, sep in stop_parts:
        if sep not in seen_sep:
            seen_sep.add(sep)
            fids_lbl = "/".join(by_stop[sep])
            ordered_stops.append(f"Fold {fids_lbl} dừng ep {sep}")
    stop_note = ", ".join(ordered_stops)

    ax3.axvline(min_epochs, color='#64748B', linestyle=':', linewidth=1.2, alpha=0.8)
    ax3.set_xlabel('Epoch (Lượt duyệt dữ liệu — toàn bộ đến lúc dừng)', fontsize=10.2, fontweight='bold')
    ax3.set_ylabel('Val Loss (Hàm mất mát kiểm định)', fontsize=10.2, fontweight='bold')
    ax3.set_title('Val Loss Từng Fold Riêng (● Best epoch | × Dừng sớm)', fontsize=10.8, fontweight='bold')
    ax3.grid(True, linestyle=':', alpha=0.6)
    ax3.legend(fontsize=7.9, loc='upper right')
    ax3.text(
        0.5, -0.22,
        stop_note,
        transform=ax3.transAxes,
        ha='center', va='top', fontsize=8.3, color='#334155', fontweight='bold'
    )

    fig.suptitle(
        f'Đường Cong Huấn Luyện — Trung bình {n_folds} fold (đến ep {min_epochs}) & Val Loss Từng Fold Đến Lúc Dừng',
        fontsize=12.8, fontweight='bold', y=0.99
    )
    plt.tight_layout(rect=[0, 0.04, 1, 0.94])
    safe_savefig(fig, os.path.join(OUTPUT_DIR, 'duong_cong_huan_luyen.png'))


if __name__ == '__main__':
    print("=" * 72)
    print("XUẤT BỘ BIỂU ĐỒ BÁO CÁO CHUẨN TỪ DỮ LIỆU THẬT (PLAIN ARGMAX OOF — 300 DPI)")
    print("=" * 72)
    cached = np.load(config.CACHE_FILE)
    y_true = cached['y']
    oof_probs = np.load(os.path.join(config.RESULTS_DIR, 'oof_probs.npy'))
    y_pred = np.argmax(oof_probs, axis=1)

    export_fig_cm_argmax(y_true, y_pred)
    export_fig_classification_bar(y_true, y_pred)
    export_fig_training_curves_from_csv(os.path.join(config.RESULTS_DIR, 'history.csv'))
    print("=" * 72)
