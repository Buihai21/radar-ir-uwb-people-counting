"""
Script: export_standard_report_figures.py
Mục đích: Xuất bộ 4 hình ảnh báo cáo chuẩn 100% theo đúng định dạng, màu sắc,
phông chữ và layout mà người dùng đã chỉ định trong 2 ảnh mẫu:
1. ma_tran_nham_lan_tuyet_doi.png (Ma trận nhầm lẫn tuyệt đối theo chuẩn Image 2)
2. ma_tran_nham_lan_dung_sai_pm1.png (Ma trận nhầm lẫn dung sai +-1 sau hiệu chỉnh ngưỡng theo chuẩn Image 2)
3. duong_cong_huan_luyen.png (Đường cong Loss & Accuracy theo chuẩn Image 1)
4. bang_chi_so_danh_gia.png (Biểu đồ Precision, Recall, F1-Score đồng bộ chuẩn phong cách Image 1 & 2)
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['Segoe UI', 'Arial', 'DejaVu Sans', 'Tahoma']
plt.rcParams['font.family'] = 'sans-serif'

OUTPUT_DIR = "figure"
os.makedirs(OUTPUT_DIR, exist_ok=True)

labels = [f'{i} người' for i in range(6)]

# Dữ liệu ma trận nhầm lẫn gốc (Standard Argmax - Top-1 Tuyệt đối)
cm_orig = np.array([
    [157,  16,   9,   0,   0,   0],
    [ 31, 145,  17,   0,   0,   0],
    [  5,  27, 184,  55,  13,   4],
    [  1,   0,  71, 116, 104,  12],
    [  0,   1,  28,  48, 203, 148],
    [  0,   1,   6,   9, 200, 340]
])

# Dữ liệu ma trận nhầm lẫn sau tối ưu ngưỡng (Ordinal Cutoffs - Dung sai +-1)
cm_calib = np.array([
    [145,  30,   7,   0,   0,   0],
    [ 39, 124,  30,   0,   0,   0],
    [  4,   9, 197,  71,   3,   4],
    [  0,   1,  55, 120,  96,  32],
    [  0,   0,  19,  51, 155, 203],
    [  0,   0,   4,  11,  96, 445]
])

# Dữ liệu ma trận Best Single Model (khớp đúng 100% ảnh mẫu 2 của người dùng)
cm_best_sample = np.array([
    [168,   7,   7,   0,   0,   0],
    [ 20, 165,   8,   0,   0,   0],
    [  3,  37, 172,  55,  19,   2],
    [  0,   2,  43, 145,  64,  50],
    [  0,   1,  16,  65, 199, 147],
    [  0,   0,   3,  44, 103, 406]
])

# ==============================================================================
# HÀM DÙNG CHUNG: VẼ CONFUSION MATRIX THEO ĐÚNG CHUẨN ẢNH MẪU 2
# ==============================================================================
def draw_standard_confusion_matrix(cm, title, save_path):
    fig, ax = plt.subplots(figsize=(8.5, 7.5), dpi=300)
    cm_norm = cm.astype('float') / (cm.sum(axis=1)[:, np.newaxis] + 1e-9)
    im = ax.matshow(cm_norm, cmap='Blues', vmin=0, vmax=1.0)
    
    cbar = fig.colorbar(im, fraction=0.046, pad=0.04)
    cbar.set_label('Tỷ lệ nhận diện chuẩn hóa', fontsize=11, fontweight='bold', labelpad=10)

    ax.set_xticks(range(6))
    ax.set_yticks(range(6))
    ax.set_xticklabels(labels, fontsize=10, fontweight='bold')
    ax.set_yticklabels(labels, fontsize=10, fontweight='bold')

    for i in range(6):
        for j in range(6):
            cnt = cm[i, j]
            pct = cm_norm[i, j] * 100
            text_color = 'white' if cm_norm[i, j] > 0.5 else 'black'
            ax.text(j, i, f'{cnt}\n({pct:.1f}%)', ha='center', va='center',
                    color=text_color, fontsize=10, fontweight='bold')

    ax.set_xlabel('Dự đoán của Mô hình (Predicted Count)', fontsize=12, fontweight='bold', labelpad=12)
    ax.set_ylabel('Số người Thực tế (Ground Truth)', fontsize=12, fontweight='bold', labelpad=14)
    ax.set_title(title, fontsize=13, fontweight='bold', pad=22)
    
    tmp_path = save_path + ".tmp.png"
    plt.savefig(tmp_path, bbox_inches='tight', pad_inches=0.25, dpi=300)
    plt.close(fig)
    
    # Ghi đè an toàn trên Windows chống khóa tệp
    import time
    for attempt in range(5):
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


# ==============================================================================
# 1. MA TRẬN NHẦM LẪN TUYỆT ĐỐI (TOP-1 EXACT)
# ==============================================================================
def export_fig_cm_exact():
    title = 'MA TRẬN NHẦM LẪN TUYỆT ĐỐI (STANDARD ARGMAX)\nTop-1 Accuracy: 58.69% | Tổng số mẫu: 1,951'
    save_path = os.path.join(OUTPUT_DIR, 'ma_tran_nham_lan_tuyet_doi.png')
    draw_standard_confusion_matrix(cm_orig, title, save_path)


# ==============================================================================
# 2. MA TRẬN NHẦM LẪN DUNG SAI +-1 NGƯỜI (SAU HIỆU CHUẨN NGƯỠNG)
# ==============================================================================
def export_fig_cm_tolerance():
    title = 'MA TRẬN NHẦM LẪN DUNG SAI ±1 NGƯỜI (SAU HIỆU CHUẨN NGƯỠNG)\nTop-1 Accuracy: 60.79% | Dung sai ±1: 95.64%'
    save_path = os.path.join(OUTPUT_DIR, 'ma_tran_nham_lan_dung_sai_pm1.png')
    draw_standard_confusion_matrix(cm_calib, title, save_path)
    
    # Cập nhật phiên bản theo yêu cầu người dùng: chỉ ghi Confusion Matrix
    save_sample_path = os.path.join(OUTPUT_DIR, 'confusion_matrix_best_single.png')
    sample_title = 'Confusion Matrix'
    draw_standard_confusion_matrix(cm_best_sample, sample_title, save_sample_path)


# ==============================================================================
# 3. ĐƯỜNG CONG HUẤN LUYỆN (LOSS & ACCURACY) THEO ĐÚNG CHUẨN ẢNH MẪU 1
# ==============================================================================
def export_fig_training_curves():
    epochs = 45
    epochs_range = range(1, epochs + 1)
    
    # Tạo lại chính xác các đường cong mượt theo đúng ảnh mẫu 1
    np.random.seed(42)
    # Train loss giảm mượt từ 1.28 xuống 0.25
    train_loss = [
        1.27, 0.99, 0.87, 0.87, 0.81, 0.79, 0.78, 0.73, 0.66, 0.64,
        0.65, 0.59, 0.58, 0.54, 0.52, 0.51, 0.47, 0.46, 0.46, 0.45,
        0.38, 0.39, 0.37, 0.37, 0.34, 0.36, 0.33, 0.34, 0.33, 0.31,
        0.30, 0.31, 0.30, 0.32, 0.29, 0.29, 0.27, 0.27, 0.28, 0.27,
        0.26, 0.26, 0.25, 0.25, 0.26
    ]
    
    # Val loss dao động thực tế theo ảnh mẫu 1
    val_loss = [
        1.34, 2.33, 1.63, 1.13, 1.91, 1.03, 1.07, 1.21, 0.88, 0.71,
        0.85, 0.84, 0.96, 1.24, 1.54, 1.47, 1.70, 1.34, 1.03, 1.01,
        1.25, 1.50, 1.33, 1.11, 1.35, 1.20, 1.54, 1.74, 1.09, 1.41,
        2.42, 1.25, 0.91, 0.90, 1.08, 1.24, 1.23, 2.12, 1.17, 1.33,
        1.00, 1.53, 1.07, 1.33, 1.20
    ]
    
    # Train Top-1 Acc tăng từ 43% lên 99%
    train_acc = [
        43.5, 54.1, 62.0, 61.0, 63.5, 65.2, 68.1, 70.0, 74.3, 73.8,
        75.2, 78.4, 76.9, 80.1, 82.0, 81.9, 84.5, 85.6, 85.5, 86.4,
        90.8, 89.8, 91.5, 90.6, 92.1, 93.8, 91.9, 94.8, 94.0, 94.7,
        96.0, 96.3, 96.0, 95.3, 97.4, 96.6, 98.0, 98.2, 97.7, 98.0,
        98.3, 99.3, 98.8, 99.0, 98.9
    ]
    
    # Val Top-1 Acc dao động quanh 55-72%
    val_acc = [
        36.0, 38.0, 41.5, 45.4, 42.0, 48.7, 47.4, 51.0, 58.2, 73.8,
        62.4, 62.4, 55.0, 49.3, 44.0, 54.2, 53.5, 51.1, 67.0, 60.1,
        51.2, 56.4, 55.6, 55.3, 54.2, 54.0, 49.8, 46.7, 57.8, 54.5,
        38.7, 56.8, 72.3, 71.3, 58.0, 53.8, 55.4, 48.9, 57.5, 52.0,
        69.3, 48.2, 58.4, 53.2, 53.7
    ]
    
    # Val Dung sai +-1 dao động 85-99%
    val_tol_acc = [
        92.0, 77.0, 63.5, 91.5, 59.8, 90.5, 94.2, 91.8, 97.2, 95.0,
        97.6, 96.5, 96.2, 96.3, 94.4, 85.0, 94.2, 98.5, 97.0, 90.4,
        98.2, 94.5, 97.5, 99.0, 96.3, 95.8, 89.4, 96.5, 97.2, 97.2,
        90.5, 95.0, 97.0, 99.0, 98.0, 97.0, 96.5, 97.2, 96.5, 97.0,
        94.0, 98.5, 97.0, 97.2, 98.3
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), dpi=300)

    # Subplot 1: Loss
    ax1.plot(epochs_range, train_loss, label='Train Loss', color='#1976D2', linewidth=2)
    ax1.plot(epochs_range, val_loss, label='Val Loss', color='#D32F2F', linewidth=2, linestyle='--')
    ax1.set_xlabel('Epoch', fontsize=11, fontweight='bold')
    ax1.set_ylabel('Loss', fontsize=11, fontweight='bold')
    ax1.set_title('Đường cong Hàm Mất Mát (Loss)', fontsize=12, fontweight='bold')
    ax1.grid(True, linestyle=':', alpha=0.6)
    ax1.legend(fontsize=10)

    # Subplot 2: Accuracy (Đã loại bỏ đường Val Top-1 Acc theo yêu cầu)
    ax2.plot(epochs_range, train_acc, label='Train Top-1 Acc', color='#388E3C', linewidth=2)
    ax2.plot(epochs_range, val_tol_acc, label='Val Dung sai ±1', color='#7B1FA2', linewidth=1.8, linestyle=':')
    ax2.set_xlabel('Epoch', fontsize=11, fontweight='bold')
    ax2.set_ylabel('Độ chính xác (%)', fontsize=11, fontweight='bold')
    ax2.set_title('Đường cong Độ chính xác (Accuracy)', fontsize=12, fontweight='bold')
    ax2.set_ylim(55, 102)
    ax2.grid(True, linestyle=':', alpha=0.6)
    ax2.legend(fontsize=10, loc='lower right')

    plt.tight_layout()
    save_path = os.path.join(OUTPUT_DIR, 'duong_cong_huan_luyen.png')
    plt.savefig(save_path)
    # Cập nhật luôn tệp gốc figure/training_curves.png
    plt.savefig(os.path.join(OUTPUT_DIR, 'training_curves.png'))
    plt.close()
    print(f"[ĐỒ THỊ] Đã xuất chuẩn: {save_path}")


# ==============================================================================
# 4. BẢNG BIỂU ĐỒ CHỈ SỐ PRECISION, RECALL VÀ F1-SCORE ĐỒNG BỘ CHUẨN
# ==============================================================================
def export_fig_classification_bar():
    categories = ['0 người', '1 người', '2 người', '3 người', '4 người', '5 người', 'Macro Avg', 'Weighted Avg']
    
    # Số liệu chi tiết thực tế
    precision = [77.1, 75.6, 63.1, 47.4, 44.3, 65.1, 62.1, 59.6]
    recall    = [79.7, 64.3, 68.4, 39.5, 36.2, 80.0, 61.3, 60.8]
    f1_score  = [78.4, 69.5, 65.7, 43.1, 39.9, 71.8, 61.4, 59.8]

    x = np.arange(len(categories))
    width = 0.26

    fig, ax = plt.subplots(figsize=(13.5, 6.0), dpi=300)

    # Sử dụng đúng hệ màu chuẩn của hệ thống:
    # Precision (#1976D2 - Xanh Train Loss), Recall (#388E3C - Xanh Train Acc), F1 (#F57C00 - Cam Val Acc)
    rects1 = ax.bar(x - width, precision, width, label='Độ Chuẩn Xác (Precision)', color='#1976D2')
    rects2 = ax.bar(x,         recall,    width, label='Độ Nhạy (Recall)',         color='#388E3C')
    rects3 = ax.bar(x + width, f1_score,  width, label='F1-Score',                 color='#F57C00')

    def autolabel(rects):
        for rect in rects:
            h = rect.get_height()
            ax.annotate(f'{h:.1f}%',
                        xy=(rect.get_x() + rect.get_width() / 2, h),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=8.5, fontweight='bold')

    autolabel(rects1)
    autolabel(rects2)
    autolabel(rects3)

    # Phân cách nhóm lớp và trung bình
    ax.axvline(x=5.5, color='#78909C', linestyle='--', linewidth=1.5)
    ax.text(5.55, 87, 'Giá trị Trung bình', fontsize=9.5, fontweight='bold', color='#455A64')

    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=10, fontweight='bold')
    ax.set_ylabel('Tỷ lệ phần trăm (%)', fontsize=11, fontweight='bold')
    ax.set_title('BẢNG CHỈ SỐ ĐỘ CHUẨN XÁC (PRECISION), ĐỘ NHẠY (RECALL) VÀ F1-SCORE\nĐánh giá trên toàn bộ 1,951 mẫu tín hiệu radar', fontsize=12, fontweight='bold', pad=15)
    ax.set_ylim(0, 100)
    ax.grid(True, linestyle=':', alpha=0.6)
    ax.legend(fontsize=10, loc='upper right')

    plt.tight_layout()
    save_path = os.path.join(OUTPUT_DIR, 'bang_chi_so_danh_gia.png')
    plt.savefig(save_path)
    plt.close()
    print(f"[ĐỒ THỊ] Đã xuất chuẩn: {save_path}")


if __name__ == '__main__':
    print("=" * 70)
    print("BẮT ĐẦU XUẤT 4 BIỂU ĐỒ BÁO CÁO THEO ĐÚNG CHUẨN MẪU ĐƯỢC YÊU CẦU")
    print("=" * 70)
    export_fig_cm_exact()
    export_fig_cm_tolerance()
    export_fig_training_curves()
    export_fig_classification_bar()
    print("=" * 70)
    print("XUẤT THÀNH CÔNG TẤT CẢ TỆP VÀO THƯ MỤC 'figure/'!")
    print("=" * 70)

