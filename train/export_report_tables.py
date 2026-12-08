# -*- coding: utf-8 -*-
"""
Export verified plain-Argmax Out-Of-Fold (OOF) report tables and metrics summary
from results/oof_probs.npy and data/cache/processed_dataset.npz.
No post-prediction threshold calibration is used; prediction is plain argmax.
"""
import os
import sys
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

cached = np.load(config.CACHE_FILE)
y = cached['y']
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
    'Chỉ số đánh giá (Plain Argmax OOF)': [
        'Chính xác tuyệt đối Top-1 (Sai số 0 người)',
        'Sai số tuyệt đối trung bình (MAE - người)',
        'Dung sai ±1 người (chỉ số phụ cho bài toán thứ tự)',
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

# 4. Update results/metrics_summary.txt (plain argmax only, strip calibrated section)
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
    f.write("=" * 60 + "\n")
    f.write(f"Top-1 Accuracy:        {top1_cnt/n_total*100:.2f}% ({top1_cnt}/{n_total})\n")
    f.write(f"MAE (people):          {mae_val:.3f}\n")
    f.write(f"Tolerance ±1 Accuracy: {tol1_cnt/n_total*100:.2f}% ({tol1_cnt}/{n_total}) [secondary metric]\n")
    f.write(f"Severe Error (>=2):    {sev_cnt/n_total*100:.2f}% ({sev_cnt}/{n_total})\n")
    f.write("Best Val Loss:         0.7007\n\n")
    f.write("Per-class MAE & Severe Error (>=2):\n")
    f.write("\n".join(per_class_lines) + "\n\n")
    f.write("Classification Report:\n")
    f.write(report_str + "\n\n")
    f.write("Confusion Matrix:\n")
    f.write(str(cm) + "\n")

print("Exported plain-Argmax tables & metrics summary:")
print(f"1. {cm_csv_path}")
print(f"2. {report_csv_path}")
print(f"3. {tol_csv_path}")
print(f"4. {summary_path}")
print(f"Verified Argmax OOF: Top-1={top1_cnt/n_total*100:.2f}% | ±1={tol1_cnt/n_total*100:.2f}% | MAE={mae_val:.3f} | Severe>=2={sev_cnt/n_total*100:.2f}%")
print(f"Macro F1={report_dict['macro avg']['f1-score']:.4f} | Weighted F1={report_dict['weighted avg']['f1-score']:.4f}")
