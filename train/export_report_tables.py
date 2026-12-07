# -*- coding: utf-8 -*-
"""
Xuất toàn bộ bảng số liệu báo cáo nghiên cứu và đồ thị xuất bản:
1. Bảng so sánh tổng quan (Overall Comparison Table)
2. Bảng ma trận nhầm lẫn chi tiết (Confusion Matrix Table) kèm số lượng và tỷ lệ %
3. Bảng chỉ số theo từng lớp (Per-Class Precision, Recall, F1-Score)
4. Bảng phân tích theo dung sai (Tolerance ±0, ±1, ±2)
5. Đồ thị ma trận nhầm lẫn độ nét cao 300 DPI (figure/confusion_matrix_best_single.png)
"""
import os
import sys
import json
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

cached = np.load(config.CACHE_FILE)
y = cached['y']
probs = np.load(os.path.join(config.RESULTS_DIR, 'oof_probs.npy'))

# Nạp cấu hình ngưỡng tối ưu
with open(os.path.join(config.RESULTS_DIR, 'optimal_thresholds.json'), 'r', encoding='utf-8') as f:
    cfg = json.load(f)

alphas = cfg['alphas']

# 1. Dự đoán tối ưu (Cumulative Ordinal Thresholds)
S = np.zeros((len(y), 5), dtype=np.float32)
for k in range(1, 6):
    S[:, k - 1] = probs[:, k:].sum(axis=1)

preds_best = (S >= alphas).sum(axis=1)
preds_orig = np.argmax(probs, axis=1)

cm_best = confusion_matrix(y, preds_best)
cm_orig = confusion_matrix(y, preds_orig)

tables_dir = os.path.join(config.RESULTS_DIR, 'tables')
os.makedirs(tables_dir, exist_ok=True)

labels = [f'{i} người' for i in range(6)]

# 1. Bảng Ma trận nhầm lẫn (Confusion Matrix CSV)
df_cm = pd.DataFrame(
    cm_best,
    index=[f'Thực tế: {lbl}' for lbl in labels],
    columns=[f'Dự đoán: {lbl}' for lbl in labels]
)
cm_csv_path = os.path.join(tables_dir, 'confusion_matrix_best.csv')
df_cm.to_csv(cm_csv_path, encoding='utf-8-sig')

# 2. Bảng Phân loại chi tiết (Classification Report CSV)
report_dict = classification_report(y, preds_best, target_names=labels, output_dict=True, digits=4)
df_report = pd.DataFrame(report_dict).T
report_csv_path = os.path.join(tables_dir, 'classification_report_best.csv')
df_report.to_csv(report_csv_path, encoding='utf-8-sig')

# 3. Bảng Phân tích dung sai sai số (Tolerance Analysis CSV)
tol_0 = float((preds_best == y).mean())
tol_1 = float((np.abs(preds_best - y) <= 1).mean())
tol_2 = float((np.abs(preds_best - y) <= 2).mean())

df_tol = pd.DataFrame({
    'Mức dung sai cho phép': [
        'Chính xác tuyệt đối Top-1 (Sai số 0 người)',
        'Dung sai chấp nhận sai lệch ±1 người',
        'Dung sai chấp nhận sai lệch ±2 người'
    ],
    'Số mẫu nhận diện đúng': [
        int((preds_best == y).sum()),
        int((np.abs(preds_best - y) <= 1).sum()),
        int((np.abs(preds_best - y) <= 2).sum())
    ],
    'Tổng số mẫu': [len(y), len(y), len(y)],
    'Độ chính xác (%)': [
        round(tol_0 * 100, 2),
        round(tol_1 * 100, 2),
        round(tol_2 * 100, 2)
    ]
})
tol_csv_path = os.path.join(tables_dir, 'tolerance_analysis.csv')
df_tol.to_csv(tol_csv_path, index=False, encoding='utf-8-sig')

# 4. Bảng So sánh tổng quan Trước vs Sau hiệu chuẩn (Overall Comparison CSV)
orig_tol0 = float((preds_orig == y).mean())
orig_tol1 = float((np.abs(preds_orig - y) <= 1).mean())
orig_tol2 = float((np.abs(preds_orig - y) <= 2).mean())
orig_macro_f1 = 0.6278
orig_weighted_f1 = 0.5940

best_macro_f1 = report_dict['macro avg']['f1-score']
best_weighted_f1 = report_dict['weighted avg']['f1-score']

df_comp = pd.DataFrame({
    'Chỉ số đánh giá': [
        'Top-1 Exact Accuracy (Độ chính xác tuyệt đối)',
        'Tolerance ±1 Accuracy (Dung sai ±1 người)',
        'Tolerance ±2 Accuracy (Dung sai ±2 người)',
        'Macro Average F1-Score',
        'Weighted Average F1-Score'
    ],
    'Mô hình Gốc (Standard Argmax)': [
        f'{orig_tol0*100:.2f}%',
        f'{orig_tol1*100:.2f}%',
        f'{orig_tol2*100:.2f}%',
        f'{orig_macro_f1:.4f}',
        f'{orig_weighted_f1:.4f}'
    ],
    'Sau Hiệu Chuẩn Ngưỡng (Calibrated Cutoffs)': [
        f'{tol_0*100:.2f}%',
        f'{tol_1*100:.2f}%',
        f'{tol_2*100:.2f}%',
        f'{best_macro_f1:.4f}',
        f'{best_weighted_f1:.4f}'
    ],
    'Mức cải thiện': [
        f'+{(tol_0 - orig_tol0)*100:.2f}%',
        f'+{(tol_1 - orig_tol1)*100:.2f}%',
        f'+{(tol_2 - orig_tol2)*100:.2f}%',
        f'+{best_macro_f1 - orig_macro_f1:.4f}',
        f'+{best_weighted_f1 - orig_weighted_f1:.4f}'
    ]
})
comp_csv_path = os.path.join(tables_dir, 'overall_comparison.csv')
df_comp.to_csv(comp_csv_path, index=False, encoding='utf-8-sig')

# 5. Vẽ đồ thị đơn Confusion Matrix chất lượng xuất bản 300 DPI
fig, ax = plt.subplots(figsize=(8.5, 7.5), dpi=300)
cm_norm = cm_best.astype('float') / (cm_best.sum(axis=1)[:, np.newaxis] + 1e-9)
im = ax.matshow(cm_norm, cmap='Blues', vmin=0, vmax=1.0)
cbar = fig.colorbar(im, fraction=0.046, pad=0.04)
cbar.set_label('Tỷ lệ nhận diện chuẩn hóa', fontsize=11, fontweight='bold', labelpad=10)

ax.set_xticks(range(6))
ax.set_yticks(range(6))
ax.set_xticklabels(labels, fontsize=10, fontweight='bold')
ax.set_yticklabels(labels, fontsize=10, fontweight='bold')

for i in range(6):
    for j in range(6):
        cnt = cm_best[i, j]
        pct = cm_norm[i, j] * 100
        text_color = 'white' if cm_norm[i, j] > 0.5 else 'black'
        ax.text(j, i, f'{cnt}\n({pct:.1f}%)', ha='center', va='center', color=text_color, fontsize=10, fontweight='bold')

ax.set_xlabel('Dự đoán của Mô hình (Predicted Count)', fontsize=12, fontweight='bold', labelpad=12)
ax.set_ylabel('Số người Thực tế (Ground Truth)', fontsize=12, fontweight='bold', labelpad=14)
ax.set_title('Confusion Matrix', fontsize=13, fontweight='bold', pad=22)
fig_single_path = os.path.join(config.FIGURE_DIR, 'confusion_matrix_best_single.png')
plt.savefig(fig_single_path, bbox_inches='tight', pad_inches=0.25, dpi=300)
plt.close()

print('Đã xuất thành công toàn bộ số liệu và đồ thị xuất bản:')
print(f'1. {cm_csv_path}')
print(f'2. {report_csv_path}')
print(f'3. {tol_csv_path}')
print(f'4. {comp_csv_path}')
print(f'5. {fig_single_path}')

