# -*- coding: utf-8 -*-
"""
Export verified plain-Argmax Out-Of-Fold (OOF) report tables and metrics summary
from results/oof_probs.npy, results/history.csv, split.json, and data/cache/processed_dataset.npz.
Zero hardcoded metrics. No post-prediction threshold calibration is used.
"""
import os
import sys
import glob
import json
import argparse
import numpy as np
import pandas as pd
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


def resolve_split_json(cli_path=None):
    """Tìm đường dẫn split.json từ đối số --split-json, biến môi trường SPLIT_JSON_PATH, hoặc run mới nhất."""
    candidate = cli_path or os.environ.get("SPLIT_JSON_PATH")
    if candidate:
        if not os.path.exists(candidate):
            raise FileNotFoundError(f"Không tìm thấy tệp split.json tại: {candidate}")
        return candidate

    run_splits = sorted(glob.glob(os.path.join(config.RUNS_DIR, "*", "split.json")))
    if run_splits:
        return run_splits[-1]

    fallback = os.path.join(config.RESULTS_DIR, "split.json")
    if os.path.exists(fallback):
        return fallback

    raise FileNotFoundError(
        "Không tìm thấy split.json (hãy truyền --split-json <path> hoặc đặt biến môi trường SPLIT_JSON_PATH)."
    )


parser = argparse.ArgumentParser(description="Export verified plain-Argmax OOF tables and metrics summary")
parser.add_argument("--split-json", type=str, default=None, help="Đường dẫn tới split.json của lần huấn luyện")
args, _ = parser.parse_known_args()

split_json_path = resolve_split_json(args.split_json)
with open(split_json_path, "r", encoding="utf-8") as sf:
    split_data = json.load(sf)

cached = np.load(config.CACHE_FILE)
X = cached['X']
y = cached['y']
file_ids = cached['file_ids']
probs = np.load(os.path.join(config.RESULTS_DIR, 'oof_probs.npy'))

# Plain argmax predictions (only decision rule)
preds = np.argmax(probs, axis=1)
abs_err = np.abs(preds - y)

cm = confusion_matrix(y, preds, labels=range(config.NUM_CLASSES))

tables_dir = os.path.join(config.RESULTS_DIR, 'tables')
os.makedirs(tables_dir, exist_ok=True)

labels = [f'{i} người' for i in range(config.NUM_CLASSES)]

# 1. Argmax Confusion Matrix CSV
df_cm = pd.DataFrame(
    cm,
    index=[f'Thực tế: {lbl}' for lbl in labels],
    columns=[f'Dự đoán: {lbl}' for lbl in labels]
)
cm_csv_path = os.path.join(tables_dir, 'confusion_matrix_argmax.csv')
df_cm.to_csv(cm_csv_path, encoding='utf-8-sig')

# 2. Argmax Classification Report CSV (recomputed directly from predictions)
report_dict = classification_report(y, preds, target_names=labels, output_dict=True, digits=4)
report_str = classification_report(y, preds, target_names=labels, digits=4)
df_report = pd.DataFrame(report_dict).T
report_csv_path = os.path.join(tables_dir, 'classification_report_argmax.csv')
df_report.to_csv(report_csv_path, encoding='utf-8-sig')

# 3. Tolerance & Error Analysis CSV (plain argmax)
n_total = len(y)
top1_cnt = int((abs_err == 0).sum())
tol1_cnt = int((abs_err <= 1).sum())
tol2_cnt = int((abs_err <= 2).sum())
sev_cnt = int((abs_err >= 2).sum())
mae_val = float(abs_err.mean())

df_tol = pd.DataFrame({
    'Chỉ số đánh giá (Plain Argmax OOF — Đánh giá ngoài fold)': [
        'Top-1 Accuracy (Độ chính xác tuyệt đối — sai số 0 người)',
        'MAE (Sai số tuyệt đối trung bình — người)',
        'Dung sai ±1 người (chỉ số phụ cho bài toán đếm thứ tự)',
        'Lỗi nghiêm trọng (|Sai số| ≥ 2 người)',
        'Dung sai ±2 người'
    ],
    'Số mẫu / Giá trị': [
        f'{top1_cnt}/{n_total}',
        f'{mae_val:.3f}',
        f'{tol1_cnt}/{n_total}',
        f'{sev_cnt}/{n_total}',
        f'{tol2_cnt}/{n_total}'
    ],
    'Tỷ lệ (%)': [
        round(top1_cnt / n_total * 100, 2),
        None,
        round(tol1_cnt / n_total * 100, 2),
        round(sev_cnt / n_total * 100, 2),
        round(tol2_cnt / n_total * 100, 2)
    ]
})
tol_csv_path = os.path.join(tables_dir, 'tolerance_analysis.csv')
df_tol.to_csv(tol_csv_path, index=False, encoding='utf-8-sig')

# 4. Read history.csv dynamically for Best Val Loss & per-fold best/stop epochs
hist_path = os.path.join(config.RESULTS_DIR, 'history.csv')
df_hist = pd.read_csv(hist_path) if os.path.exists(hist_path) else pd.DataFrame()

# 5. Per-Fold Validation Summary CSV (strictly read from split.json + history.csv)
fold_keys = sorted(split_data.keys(), key=lambda k: int(k.split('_')[-1]))
fold_rows = []
for fk in fold_keys:
    fold_idx = int(fk.split('_')[-1])
    val_fids = split_data[fk]['val_file_ids']
    val_mask = np.isin(file_ids, val_fids)
    val_idx = np.where(val_mask)[0]

    y_f = y[val_idx]
    p_f = preds[val_idx]
    err_f = np.abs(p_f - y_f)
    n_files_f = int(len(val_fids))
    val_classes_str = ", ".join(str(int(c)) for c in sorted(np.unique(y_f)))

    best_ep_f = None
    stop_ep_f = None
    if len(df_hist) > 0 and {'fold', 'epoch', 'val_loss'}.issubset(df_hist.columns):
        df_f = df_hist[df_hist['fold'] == fold_idx]
        if len(df_f) > 0:
            best_ep_f = int(df_f.loc[df_f['val_loss'].idxmin(), 'epoch'])
            stop_ep_f = int(df_f['epoch'].max())

    fold_rows.append({
        'Fold': f'Fold {fold_idx}',
        'Số tệp kiểm định (Val files)': n_files_f,
        'Số mẫu kiểm định (Val windows)': int(len(val_idx)),
        'Lớp trong tập val': val_classes_str,
        'Top-1 Accuracy (%)': round(float((err_f == 0).mean()) * 100.0, 2),
        'MAE (người)': round(float(err_f.mean()), 3),
        'Dung sai ±1 — chỉ số phụ (%)': round(float((err_f <= 1).mean()) * 100.0, 2),
        'Lỗi nghiêm trọng ≥2 (%)': round(float((err_f >= 2).mean()) * 100.0, 2),
        'Epoch tốt nhất': best_ep_f,
        'Dừng ở epoch': stop_ep_f,
    })
df_folds = pd.DataFrame(fold_rows)
folds_csv_path = os.path.join(tables_dir, 'per_fold_summary.csv')
df_folds.to_csv(folds_csv_path, index=False, encoding='utf-8-sig')

# 6. Compute Best Val Loss summary line from history.csv
best_val_loss_line = "Best Val Loss:         N/A (history.csv chưa có)"
if len(df_hist) > 0 and 'val_loss' in df_hist.columns:
    min_single_row = df_hist.loc[df_hist['val_loss'].idxmin()]
    min_ep_common = int(df_hist.groupby('fold')['epoch'].max().min())
    df_common = df_hist[df_hist['epoch'] <= min_ep_common]
    mean_by_ep = df_common.groupby('epoch')['val_loss'].mean()
    best_mean_ep = int(mean_by_ep.idxmin())
    best_mean_val = float(mean_by_ep.min())
    best_val_loss_line = (
        f"Best Val Loss (1 fold):   {float(min_single_row['val_loss']):.4f} "
        f"(Fold {int(min_single_row['fold'])}, Epoch {int(min_single_row['epoch'])})\n"
        f"Best Mean Val Loss (5F):  {best_mean_val:.4f} (Epoch {best_mean_ep})"
    )

# 7. Write results/metrics_summary.txt (plain argmax only)
per_class_lines = []
for cls_id in range(config.NUM_CLASSES):
    mask_c = (y == cls_id)
    err_c = abs_err[mask_c]
    mae_c = float(err_c.mean())
    sev_c = float((err_c >= 2).mean()) * 100.0
    per_class_lines.append(
        f"  {labels[cls_id]:<10s} | MAE: {mae_c:.3f} | Severe (>=2): {sev_c:5.2f}% ({int((err_c >= 2).sum())}/{int(mask_c.sum())})"
    )

summary_path = os.path.join(config.RESULTS_DIR, 'metrics_summary.txt')
with open(summary_path, 'w', encoding='utf-8') as f:
    f.write("BÁO CÁO KẾT QUẢ MÔ HÌNH ĐẾM NGƯỜI (0-5 NGƯỜI) — PLAIN ARGMAX OOF\n")
    f.write("=" * 64 + "\n")
    f.write(f"Top-1 Accuracy (Độ chính xác tuyệt đối): {top1_cnt/n_total*100:.2f}% ({top1_cnt}/{n_total})\n")
    f.write(f"MAE (Sai số tuyệt đối trung bình):       {mae_val:.3f} người\n")
    f.write(f"Dung sai ±1 (chỉ số phụ):                {tol1_cnt/n_total*100:.2f}% ({tol1_cnt}/{n_total})\n")
    f.write(f"Lỗi nghiêm trọng (>=2 người):            {sev_cnt/n_total*100:.2f}% ({sev_cnt}/{n_total})\n")
    f.write(f"Dung sai ±2 người:                       {tol2_cnt/n_total*100:.2f}% ({tol2_cnt}/{n_total})\n")
    f.write(f"{best_val_loss_line}\n\n")
    f.write("Per-class MAE & Severe Error (>=2):\n")
    f.write("\n".join(per_class_lines) + "\n\n")
    f.write("Per-fold Validation Summary:\n")
    f.write(df_folds.to_string(index=False) + "\n\n")
    f.write("Classification Report:\n")
    f.write(report_str + "\n\n")
    f.write("Confusion Matrix:\n")
    f.write(str(cm) + "\n")

print(f"Split source: {split_json_path}")
print("Exported plain-Argmax tables & metrics summary:")
print(f"1. {cm_csv_path}")
print(f"2. {report_csv_path}")
print(f"3. {tol_csv_path}")
print(f"4. {folds_csv_path}")
print(f"5. {summary_path}")
print(f"Verified Argmax OOF: Top-1={top1_cnt/n_total*100:.2f}% | MAE={mae_val:.3f} | ±1={tol1_cnt/n_total*100:.2f}% | Severe>=2={sev_cnt/n_total*100:.2f}%")
print(f"Macro F1={report_dict['macro avg']['f1-score']:.4f} | Weighted F1={report_dict['weighted avg']['f1-score']:.4f}")
