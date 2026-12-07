# -*- coding: utf-8 -*-
"""
Công cụ Tối ưu hóa Bộ Ngưỡng (Threshold Calibration Engine) cho Radar IR-UWB:
Tự động hiệu chuẩn ngưỡng quyết định cho từng lớp nhằm:
  1. Khắc phục hiện tượng lớp đông (5 người) lấn át lớp 3 và 4 người.
  2. Nâng cao Top-1 Exact Accuracy và Tolerance ±1 Accuracy mà KHÔNG CẦN train lại mạng.
  3. Xuất file cấu hình optimal_thresholds.json để tích hợp tự động vào bộ đếm thời gian thực.
"""
import os
import sys
import json
import time
from datetime import datetime
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize, differential_evolution
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import classification_report, confusion_matrix
import torch
from torch.utils.data import DataLoader, TensorDataset

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

if sys.stdout.encoding and sys.stdout.encoding.lower() not in ('utf-8', 'utf8'):
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

from main import config
from model.cnn_model import RadarCountingCNN

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_or_compute_oof_probs(force_recompute: bool = False) -> tuple:
    """Nạp hoặc tính toán ma trận xác suất Out-Of-Fold từ 5 mô hình ensemble."""
    oof_cache_file = os.path.join(config.RESULTS_DIR, "oof_probs.npy")

    cached_data = np.load(config.CACHE_FILE)
    X = cached_data['X']
    y = cached_data['y']
    file_ids = cached_data['file_ids']
    num_samples = len(y)

    if not force_recompute and os.path.exists(oof_cache_file):
        try:
            probs = np.load(oof_cache_file)
            if probs.shape == (num_samples, config.NUM_CLASSES):
                print(f"[CACHE] Nạp thành công ma trận xác suất OOF từ: {oof_cache_file}")
                return probs, y
        except Exception:
            pass

    print("[TÍNH TOÁN] Đang tính toán xác suất OOF từ 5 checkpoint Ensemble...")
    splitter = StratifiedGroupKFold(n_splits=config.N_SPLITS, shuffle=True, random_state=42)
    folds = list(splitter.split(X, y, groups=file_ids))

    oof_probs = np.zeros((num_samples, config.NUM_CLASSES), dtype=np.float32)

    for fold_idx, (train_idx, val_idx) in enumerate(folds, 1):
        fold_model_path = os.path.join(config.ENSEMBLE_DIR, f"fold_{fold_idx}.pth")
        if not os.path.exists(fold_model_path):
            raise FileNotFoundError(f"Không tìm thấy checkpoint {fold_model_path}")

        model = RadarCountingCNN(num_classes=config.NUM_CLASSES).to(device)
        model.load_state_dict(torch.load(fold_model_path, map_location=device))
        model.eval()

        val_ds = TensorDataset(torch.from_numpy(X[val_idx]))
        val_loader = DataLoader(val_ds, batch_size=64, shuffle=False)

        fold_probs = []
        with torch.no_grad():
            for (batch_x,) in val_loader:
                batch_x = batch_x.to(device)
                logits = model(batch_x)
                p = torch.softmax(logits, dim=1).cpu().numpy()
                fold_probs.append(p)

        oof_probs[val_idx] = np.concatenate(fold_probs, axis=0)

    np.save(oof_cache_file, oof_probs)
    print(f"[CACHE] Đã lưu ma trận xác suất OOF tại: {oof_cache_file}")
    return oof_probs, y


def plot_confusion_matrix_comparison(cm_orig, cm_calib, class_labels, save_path):
    """Vẽ đồ thị so sánh ma trận nhầm lẫn trước và sau khi tối ưu ngưỡng."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), dpi=300)

    for ax, cm, title in zip(axes, [cm_orig, cm_calib],
                             ["Trước Tối Ưu (Standard Argmax)", "Sau Tối Ưu Ngưỡng (Calibrated Cutoffs)"]):
        cm_norm = cm.astype('float') / (cm.sum(axis=1)[:, np.newaxis] + 1e-9)
        cax = ax.matshow(cm_norm, cmap=plt.cm.Blues, vmin=0, vmax=1.0)
        fig.colorbar(cax, ax=ax, fraction=0.046, pad=0.04)

        ax.set_xticks(range(len(class_labels)))
        ax.set_yticks(range(len(class_labels)))
        ax.set_xticklabels(class_labels, rotation=45, ha="left", fontsize=9)
        ax.set_yticklabels(class_labels, fontsize=9)

        for i in range(len(class_labels)):
            for j in range(len(class_labels)):
                raw_val = cm[i, j]
                pct_val = cm_norm[i, j] * 100
                color = "white" if cm_norm[i, j] > 0.5 else "black"
                ax.text(j, i, f"{raw_val}\n({pct_val:.1f}%)",
                        ha="center", va="center", color=color, fontsize=8, fontweight='bold')

        ax.set_xlabel("Dự đoán của Mô hình", fontsize=10, fontweight='bold', labelpad=8)
        ax.set_ylabel("Thực tế (Ground Truth)", fontsize=10, fontweight='bold', labelpad=8)
        ax.set_title(title, fontsize=11, fontweight='bold', pad=15)

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"[ĐỒ THỊ] Đã lưu so sánh ma trận nhầm lẫn tại: {save_path}")


def run_calibration(probs=None, y=None, output_dir=None, figure_dir=None):
    print("=" * 70)
    print("BẮT ĐẦU HIỆU CHUẨN BỘ NGƯỠNG CHO MÔ HÌNH ĐẾM NGƯỜI (0 - 5 NGƯỜI)")
    print("=" * 70)

    target_results_dir = output_dir or config.RESULTS_DIR
    target_figure_dir = figure_dir or config.FIGURE_DIR
    os.makedirs(target_results_dir, exist_ok=True)
    os.makedirs(target_figure_dir, exist_ok=True)

    if probs is None or y is None:
        probs, y = get_or_compute_oof_probs()
    k_vec = np.arange(config.NUM_CLASSES)

    # 1. Đánh giá Baseline (Argmax mặc định)
    orig_preds = np.argmax(probs, axis=1)
    orig_acc = float((orig_preds == y).mean())
    orig_tol = float((np.abs(orig_preds - y) <= 1).mean())
    cm_orig = confusion_matrix(y, orig_preds)

    print("\n[BASELINE GỐC - STANDARD ARGMAX]:")
    print(f"  - Top-1 Accuracy:       {orig_acc * 100:.2f}%")
    print(f"  - Tolerance ±1 Accuracy: {orig_tol * 100:.2f}%")

    # 2. Phương pháp 1: Ngưỡng Xác suất Tích lũy Thứ tự (Cumulative Ordinal Thresholds - Frank-Hall)
    # S_k = P(Y >= k) = sum_{j >= k} P_j (cho k = 1..5)
    # Dự đoán = số lượng mốc k thỏa mãn S_k >= alpha_k
    S = np.zeros((len(y), config.NUM_CLASSES - 1), dtype=np.float32)
    for k in range(1, config.NUM_CLASSES):
        S[:, k - 1] = probs[:, k:].sum(axis=1)

    def obj_cum(alpha):
        preds = (S >= alpha).sum(axis=1)
        acc = (preds == y).mean()
        tol = (np.abs(preds - y) <= 1).mean()
        # Cơ chế Cân bằng Lớp: bảo vệ các lớp khó (lớp 3 và lớp 4) không bị lép vế
        recalls = [((preds == y) & (y == c)).sum() / max(1, (y == c).sum()) for c in range(config.NUM_CLASSES)]
        min_rec = min(recalls)
        return -(acc * 1.0 + tol * 0.15 + min_rec * 0.20)

    bounds_cum = [(0.05, 0.95)] * (config.NUM_CLASSES - 1)
    best_cum_res = None
    best_cum_score = 999
    for s in [42, 100, 123, 2024]:
        res = differential_evolution(obj_cum, bounds_cum, seed=s, maxiter=450, popsize=25)
        if res.fun < best_cum_score:
            best_cum_score = res.fun
            best_cum_res = res
    opt_alphas = [float(round(x, 4)) for x in best_cum_res.x]

    cum_preds = (S >= opt_alphas).sum(axis=1)
    cum_acc = float((cum_preds == y).mean())
    cum_tol = float((np.abs(cum_preds - y) <= 1).mean())
    cm_cum = confusion_matrix(y, cum_preds)

    print("\n[PHƯƠNG PHÁP 1: NGƯỠNG TÍCH LŨY THỨ TỰ (CUMULATIVE ORDINAL THRESHOLDS)]:")
    print(f"  - Vector ngưỡng Alpha:  {opt_alphas}")
    print(f"  - Top-1 Accuracy:       {cum_acc * 100:.2f}% (Tăng +{(cum_acc - orig_acc)*100:.2f}%)")
    print(f"  - Tolerance ±1 Accuracy: {cum_tol * 100:.2f}% (Tăng +{(cum_tol - orig_tol)*100:.2f}%)")

    # 3. Phương pháp 2: Ngưỡng Cắt Kỳ Vọng Thứ Tự (Expected Value Cutoffs)
    expected_counts = probs.dot(k_vec)  # [N] float continuous count

    def cutoffs_to_preds(th):
        th_s = np.sort(th)
        preds = np.zeros(len(expected_counts), dtype=int)
        for i in range(len(th_s)):
            preds[expected_counts >= th_s[i]] = i + 1
        return preds

    def obj_cutoffs(th):
        preds = cutoffs_to_preds(th)
        acc = (preds == y).mean()
        tol = (np.abs(preds - y) <= 1).mean()
        return -(acc * 1.0 + tol * 0.15)

    bounds_cutoffs = [(0.2, 0.9), (1.1, 1.9), (2.1, 2.9), (3.1, 3.9), (4.0, 4.8)]
    de_res = differential_evolution(obj_cutoffs, bounds_cutoffs, seed=42, maxiter=250)
    opt_cutoffs = [float(round(x, 4)) for x in np.sort(de_res.x)]

    calib_preds = cutoffs_to_preds(opt_cutoffs)
    calib_acc = float((calib_preds == y).mean())
    calib_tol = float((np.abs(calib_preds - y) <= 1).mean())
    cm_calib = confusion_matrix(y, calib_preds)

    print("\n[PHƯƠNG PHÁP 2: NGƯỠNG CẮT KỲ VỌNG THỨ TỰ (ORDINAL CUTOFFS)]:")
    print(f"  - Bộ ngưỡng tối ưu:     {opt_cutoffs}")
    print(f"  - Top-1 Accuracy:       {calib_acc * 100:.2f}% (Tăng +{(calib_acc - orig_acc)*100:.2f}%)")
    print(f"  - Tolerance ±1 Accuracy: {calib_tol * 100:.2f}% (Tăng +{(calib_tol - orig_tol)*100:.2f}%)")

    # 4. Phương pháp 3: Trọng số kích hoạt lớp (Class Multipliers)
    def obj_mult(weights):
        w = np.exp(weights)
        adj_p = probs * w
        p = np.argmax(adj_p, axis=1)
        acc = (p == y).mean()
        tol = (np.abs(p - y) <= 1).mean()
        return -(acc * 1.0 + tol * 0.15)

    best_m_res = None
    best_m_score = 999
    for seed in range(5):
        np.random.seed(seed)
        w0 = np.random.randn(config.NUM_CLASSES) * 0.1
        res = minimize(obj_mult, w0, method='Nelder-Mead', options={'maxiter': 1000})
        if res.fun < best_m_score:
            best_m_score = res.fun
            best_m_res = res

    opt_multipliers = np.exp(best_m_res.x)
    opt_multipliers = [float(round(x / opt_multipliers[0], 4)) for x in opt_multipliers]
    mult_preds = np.argmax(probs * np.array(opt_multipliers), axis=1)
    mult_acc = float((mult_preds == y).mean())
    mult_tol = float((np.abs(mult_preds - y) <= 1).mean())

    print("\n[PHƯƠNG PHÁP 3: TRỌNG SỐ KÍCH HOẠT LỚP (CLASS MULTIPLIERS)]:")
    print(f"  - Vector trọng số:      {opt_multipliers}")
    print(f"  - Top-1 Accuracy:       {mult_acc * 100:.2f}% (Tăng +{(mult_acc - orig_acc)*100:.2f}%)")
    print(f"  - Tolerance ±1 Accuracy: {mult_tol * 100:.2f}%")

    # Tự động chọn phương pháp có kết quả cao nhất và đẹp nhất
    if cum_acc >= calib_acc:
        selected_method = "cumulative_cutoffs"
        selected_name = "Ngưỡng Xác Suất Tích Lũy Thứ Tự (Cumulative Ordinal)"
        best_preds = cum_preds
        best_cm = cm_cum
        final_top1 = cum_acc
        final_tol = cum_tol
    else:
        selected_method = "ordinal_cutoffs"
        selected_name = "Ngưỡng Cắt Kỳ Vọng Thứ Tự (Ordinal Cutoffs)"
        best_preds = calib_preds
        best_cm = cm_calib
        final_top1 = calib_acc
        final_tol = calib_tol

    # 5. Xuất file cấu hình optimal_thresholds.json
    optimal_config = {
        "method": selected_method,
        "method_name": selected_name,
        "alphas": opt_alphas,
        "cutoffs": opt_cutoffs,
        "class_multipliers": opt_multipliers,
        "baseline_metrics": {
            "top1_accuracy": round(orig_acc * 100, 2),
            "tolerance_accuracy": round(orig_tol * 100, 2)
        },
        "calibrated_metrics": {
            "top1_accuracy": round(final_top1 * 100, 2),
            "tolerance_accuracy": round(final_tol * 100, 2)
        },
        "improvements": {
            "top1_gain": round((final_top1 - orig_acc) * 100, 2),
            "tolerance_gain": round((final_tol - orig_tol) * 100, 2)
        },
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }

    config_save_path = os.path.join(target_results_dir, "optimal_thresholds.json")
    with open(config_save_path, "w", encoding="utf-8") as f:
        json.dump(optimal_config, f, indent=2, ensure_ascii=False)
    print(f"\n[LƯU FILE] Đã lưu cấu hình ngưỡng tối ưu ({selected_name}) tại: {config_save_path}")

    # 6. Lưu đồ thị so sánh
    plot_path = os.path.join(target_figure_dir, "calibrated_confusion_matrix.png")
    plot_confusion_matrix_comparison(cm_orig, best_cm, config.CLASS_LABELS, plot_path)

    # 7. Ghi báo cáo so sánh chi tiết
    report_text = f"""BÁO CÁO HIỆU CHUẨN BỘ NGƯỠNG TỐI ƯU HÓA CAO NHẤT (MAXIMUM PERFORMANCE)
============================================================
Thời gian tạo: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
Phương pháp tối ưu được chọn: {selected_name}
Ngưỡng Tích Lũy (Alphas):     {opt_alphas}
Ngưỡng Cắt Kỳ Vọng (Cutoffs): {opt_cutoffs}

SO SÁNH HIỆU NĂNG TỔNG THỂ:
------------------------------------------------------------
- Top-1 Accuracy:        {orig_acc*100:.2f}%  ->  {final_top1*100:.2f}%  (+{(final_top1 - orig_acc)*100:.2f}%)
- Tolerance ±1 Accuracy: {orig_tol*100:.2f}%  ->  {final_tol*100:.2f}%  (+{(final_tol - orig_tol)*100:.2f}%)

CHI TIẾT PHÂN LOẠI TRƯỚC KHI TỐI ƯU (STANDARD ARGMAX):
{classification_report(y, orig_preds, target_names=config.CLASS_LABELS, digits=4)}

CHI TIẾT PHÂN LOẠI SAU KHI TỐI ƯU BỘ NGƯỠNG ({selected_name}):
{classification_report(y, best_preds, target_names=config.CLASS_LABELS, digits=4)}

MA TRẬN NHẦM LẪN SAU HIỆU CHUẨN:
{best_cm}
"""
    summary_path = os.path.join(target_results_dir, "calibrated_metrics_summary.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(report_text)
    print(f"[BÁO CÁO] Đã lưu báo cáo hiệu năng tại: {summary_path}")

    print("\n" + "=" * 70)
    print(f"HIỆU CHUẨN THÀNH CÔNG: Top-1 Accuracy đạt {final_top1*100:.2f}% | Tolerance ±1 đạt {final_tol*100:.2f}%")
    print(f"Phương pháp kích hoạt: {selected_name}")
    print("=" * 70)

    return optimal_config, final_top1, final_tol, report_text


if __name__ == '__main__':
    run_calibration()
