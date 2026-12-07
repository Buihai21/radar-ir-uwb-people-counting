# -*- coding: utf-8 -*-
"""
Trực Quan Hóa Tín Hiệu Radar IR-UWB (0 - 5 Người) - Tích Hợp Nút Chọn File Tương Tác:
Hiển thị đồ thị chuyên nghiệp chuẩn phong cách visualization.py:
  - Tông màu nền dark #111422, colormap inferno, viền #4f5874
  - Tọa độ cự ly vật lý: 0.2m (gần radar) đến 6.0m (xa radar)
  - 3 Giai đoạn: 1. Raw RF (per-bin), 2. MTI Filter (alpha=0.08), 3. Range Gating & Z-Score
  - TÍCH HỢP NÚT CHỌN FILE CSV TRỰC TIẾP TRÊN ĐỒ THỊ (Matplotlib Button Widget + Tkinter Dialog)
"""
import os
import sys
import glob
import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Button
import tkinter as tk
from tkinter import filedialog

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

from main import config
from preprocessing.signal_filters import StreamingMTIFilter


class RadarVisualizer:
    def __init__(self, initial_csv=None):
        self.csv_path = initial_csv or self.find_default_csv()
        self.fig = None
        self.axes = None
        self.btn_select = None
        self.btn_ax = None
        self.title_text_obj = None

    def find_default_csv(self) -> str:
        """Tự động tìm tệp CSV đầu tiên trong thư mục data"""
        pattern = os.path.join(config.DATA_DIR, "class_1", "*.csv")
        files = glob.glob(pattern)
        if files:
            return files[0]
        all_files = glob.glob(os.path.join(config.DATA_DIR, "class_*", "*.csv"))
        if all_files:
            return all_files[0]
        return ""

    def load_and_process(self, path):
        """Đọc và tiền xử lý tín hiệu theo chuẩn counting 0_5"""
        raw = pd.read_csv(path, header=None).values.astype(np.float64)
        N_frames, N_bins = raw.shape
        FPS = config.FPS
        total_time = N_frames / FPS
        min_dist = config.RADAR_MIN_AREA
        max_dist = config.RADAR_MAX_AREA

        # 1. Raw per-bin display
        raw_mean = raw.mean(axis=0, keepdims=True)
        raw_std = raw.std(axis=0) + 1e-9
        raw_disp = (raw - raw_mean) / raw_std
        raw_limit = float(np.percentile(np.abs(raw_disp), 99.0))

        # 2. MTI Filter (alpha=0.08)
        mti = StreamingMTIFilter(alpha=config.MTI_ALPHA)
        clutter_removed = mti.filter_matrix(raw)
        mti_limit = float(np.percentile(np.abs(clutter_removed), 99.0))

        # 3. Range Gating 903 bins & Z-Score
        target_bins = config.TARGET_BINS
        if clutter_removed.shape[1] >= target_bins:
            aligned = clutter_removed[:, :target_bins]
        else:
            pad_width = ((0, 0), (0, target_bins - clutter_removed.shape[1]))
            aligned = np.pad(clutter_removed, pad_width, mode='constant', constant_values=0)

        mean_val = np.mean(aligned)
        std_val = np.std(aligned)
        ai_ready = (aligned - mean_val) / (std_val + 1e-8)
        ai_limit = float(np.percentile(np.abs(ai_ready), 99.2))

        return {
            "raw_disp": raw_disp,
            "raw_limit": raw_limit,
            "clutter_removed": clutter_removed,
            "mti_limit": mti_limit,
            "ai_ready": ai_ready,
            "ai_limit": ai_limit,
            "N_frames": N_frames,
            "N_bins": N_bins,
            "target_bins": target_bins,
            "total_time": total_time,
            "min_dist": min_dist,
            "max_dist": max_dist,
            "FPS": FPS,
            "file_name": os.path.basename(path)
        }

    def render_plots(self, data):
        """Vẽ lại 3 khung đồ thị Spectrogram"""
        extent_area = [0, data["total_time"], data["max_dist"], data["min_dist"]]

        for ax in self.axes:
            ax.clear()
            ax.set_facecolor('#111422')
            ax.tick_params(colors='#e0e0e0', labelsize=10)
            ax.xaxis.label.set_color('#e0e0e0')
            ax.xaxis.label.set_fontsize(11)
            ax.yaxis.label.set_color('#e0e0e0')
            ax.yaxis.label.set_fontsize(11)
            ax.title.set_color('#ffffff')
            ax.title.set_fontsize(12)
            ax.title.set_weight('bold')
            for spine in ax.spines.values():
                spine.set_edgecolor('#4f5874')
                spine.set_linewidth(1.0)

        # 1. Raw RF
        self.axes[0].imshow(
            np.abs(data["raw_disp"]).T,
            vmin=0,
            vmax=data["raw_limit"],
            aspect='auto',
            cmap='inferno',
            extent=extent_area
        )
        self.axes[0].set_title("1. Raw RF (Tín hiệu thô)", pad=14)
        self.axes[0].set_xlabel("Thời gian (giây)")
        self.axes[0].set_ylabel("Khoảng cách (m)")

        # 2. MTI
        self.axes[1].imshow(
            np.abs(data["clutter_removed"]).T,
            vmin=0,
            vmax=data["mti_limit"],
            aspect='auto',
            cmap='inferno',
            extent=extent_area
        )
        self.axes[1].set_title(f"2. MTI Clutter Removal (alpha={config.MTI_ALPHA})", pad=14)
        self.axes[1].set_xlabel("Thời gian (giây)")
        self.axes[1].set_ylabel("Khoảng cách (m)")

        # 3. Range Gating & Z-Score
        self.axes[2].imshow(
            np.abs(data["ai_ready"]).T,
            vmin=0,
            vmax=data["ai_limit"],
            aspect='auto',
            cmap='inferno',
            extent=extent_area
        )
        self.axes[2].set_title(f"3. Range Gating ({data['target_bins']} bins) & Z-Score", pad=14)
        self.axes[2].set_xlabel("Thời gian (giây)")
        self.axes[2].set_ylabel("Khoảng cách (m)")

        # Dòng thông tin phía trên
        header_text = (f"Dữ liệu: {data['file_name']} ({data['N_frames']} frames, {data['total_time']:.1f}s)  |  "
                       f"Cự ly quét: {data['min_dist']}m - {data['max_dist']}m ({data['N_bins']} bins -> {data['target_bins']} bins)  |  "
                       f"Tốc độ lấy mẫu: {data['FPS']} FPS")

        if self.title_text_obj:
            self.title_text_obj.remove()
        self.title_text_obj = self.fig.text(0.44, 0.955, header_text, ha='center', va='top', color='#9ea7c1', fontsize=11, weight='medium')

        self.fig.canvas.draw_idle()

    def on_choose_file_clicked(self, event):
        """Mở hộp thoại chọn tệp CSV khi bấm nút"""
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)

        initial_dir = config.DATA_DIR if os.path.exists(config.DATA_DIR) else project_root
        fpath = filedialog.askopenfilename(
            parent=root,
            initialdir=initial_dir,
            title="Chọn tệp tín hiệu Radar CSV",
            filetypes=[("CSV Files", "*.csv"), ("All Files", "*.*")]
        )
        root.destroy()

        if fpath and os.path.exists(fpath):
            print(f"\n-> Đang chuyển sang tệp: {fpath}")
            self.csv_path = fpath
            data = self.load_and_process(fpath)
            self.render_plots(data)

    def show(self, save_fig=None):
        """Hiển thị cửa sổ trực quan hóa với nút chọn file tích hợp"""
        if not self.csv_path or not os.path.exists(self.csv_path):
            print(f"Lỗi: Không tìm thấy tệp dữ liệu tại {self.csv_path}")
            return

        print("=" * 70)
        print("KHỞI CHẠY VISUALIZATION RADAR IR-UWB (CÓ NÚT CHỌN DỮ LIỆU)")
        print(f"- Tệp hiện tại: {self.csv_path}")
        print("=" * 70)

        data = self.load_and_process(self.csv_path)

        # Tạo figure chuẩn kích thước 22 x 7.5
        self.fig, self.axes = plt.subplots(1, 3, figsize=(22, 7.5), facecolor='#111422')
        self.fig.canvas.manager.set_window_title(f"Radar Signal Pipeline Visualizer - {data['file_name']}")
        plt.subplots_adjust(left=0.06, right=0.96, top=0.86, bottom=0.11, wspace=0.28)

        # Thêm nút bấm "CHỌN TẬP DỮ LIỆU..." ở góc trên bên phải
        # Bố trí tọa độ: [left, bottom, width, height]
        self.btn_ax = self.fig.add_axes([0.83, 0.935, 0.13, 0.045])
        self.btn_select = Button(
            self.btn_ax,
            "📂 Chọn Tập Dữ Liệu...",
            color="#2563eb",
            hovercolor="#1d4ed8"
        )
        self.btn_select.label.set_color("#ffffff")
        self.btn_select.label.set_fontsize(10)
        self.btn_select.label.set_weight("bold")
        self.btn_select.on_clicked(self.on_choose_file_clicked)

        # Vẽ các đồ thị
        self.render_plots(data)

        # Thêm colorbars một lần duy nhất
        cb1 = self.fig.colorbar(self.axes[0].images[0], ax=self.axes[0], fraction=0.036, pad=0.04)
        cb1.ax.tick_params(colors='#e0e0e0', labelsize=9)
        cb1.set_label('Chuẩn hóa theo bin (Per-bin)', color='#e0e0e0', fontsize=9)

        cb2 = self.fig.colorbar(self.axes[1].images[0], ax=self.axes[1], fraction=0.036, pad=0.04)
        cb2.ax.tick_params(colors='#e0e0e0', labelsize=9)
        cb2.set_label('Biên độ sau MTI', color='#e0e0e0', fontsize=9)

        cb3 = self.fig.colorbar(self.axes[2].images[0], ax=self.axes[2], fraction=0.036, pad=0.04)
        cb3.ax.tick_params(colors='#e0e0e0', labelsize=9)
        cb3.set_label('Cường độ đặc trưng Z-Score', color='#e0e0e0', fontsize=9)

        if save_fig:
            os.makedirs(os.path.dirname(os.path.abspath(save_fig)), exist_ok=True)
            plt.savefig(save_fig, dpi=300, facecolor=self.fig.get_facecolor(), edgecolor='none')
            print(f"Đã lưu biểu đồ vào: {save_fig}")

        plt.show()


def main():
    parser = argparse.ArgumentParser(description="Trực quan hóa chuỗi tín hiệu radar IR-UWB (Có nút chọn file tương tác)")
    parser.add_argument("--csv", type=str, default=None, help="Đường dẫn tới tệp CSV ban đầu")
    parser.add_argument("--save", type=str, default=None, help="Đường dẫn lưu ảnh xuất ra")
    args = parser.parse_args()

    app = RadarVisualizer(initial_csv=args.csv)
    app.show(save_fig=args.save)


if __name__ == "__main__":
    main()
