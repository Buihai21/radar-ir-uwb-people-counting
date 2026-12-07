# -*- coding: utf-8 -*-
import os
import sys
import time
import json
import glob
import threading
import collections
import numpy as np
import pandas as pd
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib.pyplot as plt
import torch

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from main import config
from model.cnn_model import RadarCountingCNN
from preprocessing.signal_filters import StreamingMTIFilter

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class LiveCountingApp:
    def __init__(self, root):
        self.root = root
        self.root.title("HỆ THỐNG ĐẾM NGƯỜI THỜI GIAN THỰC - NOVELDA X4 (0 - 5 NGƯỜI)")
        self.root.geometry("1280x800")
        self.root.configure(bg="#0F172A")

        self.is_running = False
        self.thread = None
        self.model = None

        # Bộ lọc khử nhiễu liên tục & bộ đệm cửa sổ
        self.filter_engine = StreamingMTIFilter(alpha=config.MTI_ALPHA)
        self.window_buffer = collections.deque(maxlen=config.WINDOW_SIZE)

        self.data_mode = tk.StringVar(value="csv")
        self.selected_csv_path = tk.StringVar(value="")
        self.com_port_var = tk.StringVar(value=config.COM_PORT)

        self.latest_raw_frame = None
        self.latest_clean_frame = None
        self.latest_pred_label = "Chờ khởi động..."
        self.latest_confidences = np.zeros(config.NUM_CLASSES)
        self.frame_counter = 0

        self.models = []
        self.calib_config = None
        self.load_model()
        self.load_calibration_thresholds()
        self.setup_ui()
        self.find_default_csv()

    def load_calibration_thresholds(self):
        """Nạp bộ ngưỡng tối ưu hóa từ results/optimal_thresholds.json (nếu có)."""
        calib_file = os.path.join(config.RESULTS_DIR, "optimal_thresholds.json")
        if os.path.exists(calib_file):
            try:
                with open(calib_file, "r", encoding="utf-8") as f:
                    self.calib_config = json.load(f)
                method_name = self.calib_config.get("method_name", "Ngưỡng tùy biến")
                print(f"[HIỆU CHUẨN] Đã kích hoạt bộ ngưỡng tối ưu: {method_name}")
                if "cutoffs" in self.calib_config:
                    print(f"             Ngưỡng cắt: {self.calib_config['cutoffs']}")
            except Exception as e:
                print(f"[CẢNH BÁO] Không đọc được file ngưỡng {calib_file}: {e}")
                self.calib_config = None

    def load_model(self):
        """Nạp các mô hình ensemble từ results/ensemble/ hoặc mô hình đơn best_model.pth."""
        self.models = []
        ensemble_dir = getattr(config, 'ENSEMBLE_DIR', os.path.join(config.RESULTS_DIR, "ensemble"))
        ensemble_files = sorted(glob.glob(os.path.join(ensemble_dir, "fold_*.pth"))) if os.path.exists(ensemble_dir) else []

        if ensemble_files:
            try:
                for fpath in ensemble_files:
                    m = RadarCountingCNN(num_classes=config.NUM_CLASSES).to(device)
                    m.load_state_dict(torch.load(fpath, map_location=device))
                    m.eval()
                    self.models.append(m)
                print(f"[MÔ HÌNH] Nạp thành công {len(self.models)} mô hình Ensemble từ: {ensemble_dir}")
                return
            except Exception as e:
                print(f"[CẢNH BÁO] Lỗi khi nạp ensemble: {e}")
                self.models = []

        if os.path.exists(config.MODEL_PATH):
            try:
                m = RadarCountingCNN(num_classes=config.NUM_CLASSES).to(device)
                m.load_state_dict(torch.load(config.MODEL_PATH, map_location=device))
                m.eval()
                self.models.append(m)
                print(f"[MÔ HÌNH] Nạp thành công mô hình đơn từ: {config.MODEL_PATH}")
            except Exception as e:
                print(f"[LỖI] Không thể nạp mô hình: {e}")
                self.models = []

    def find_default_csv(self):
        """Tự động tìm 1 file CSV mẫu trong thư mục data/ để tiện kiểm thử nhanh."""
        sample_files = glob.glob(os.path.join(config.DATA_DIR, "class_*", "*.csv"))
        if sample_files:
            self.selected_csv_path.set(sample_files[0])

    def setup_ui(self):
        # 1. Header Banner
        header = tk.Frame(self.root, bg="#1E293B", pady=10, padx=20)
        header.pack(fill=tk.X)

        title_lbl = tk.Label(
            header,
            text="HỆ THỐNG ĐẾM NGƯỜI RADAR IR-UWB NOVELDA X4 (0 - 5 NGƯỜI)",
            font=("Segoe UI", 16, "bold"),
            fg="#38BDF8",
            bg="#1E293B"
        )
        title_lbl.pack(side=tk.LEFT)

        self.status_lbl = tk.Label(
            header,
            text="● SẴN SÀNG",
            font=("Segoe UI", 12, "bold"),
            fg="#10B981",
            bg="#1E293B"
        )
        self.status_lbl.pack(side=tk.RIGHT)

        # 2. Main Content Split (Trái: Điều khiển & Kết quả | Phải: Đồ thị trực quan)
        main_pane = tk.Frame(self.root, bg="#0F172A", padx=15, pady=15)
        main_pane.pack(fill=tk.BOTH, expand=True)

        left_col = tk.Frame(main_pane, bg="#1E293B", width=380, padx=15, pady=15)
        left_col.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 15))
        left_col.pack_propagate(False)

        right_col = tk.Frame(main_pane, bg="#1E293B", padx=10, pady=10)
        right_col.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        # --- BẢNG ĐIỀU KHIỂN & KẾT QUẢ (CỘT TRÁI) ---
        tk.Label(left_col, text="KẾT QUẢ SUY LUẬN TRỰC TIẾP", font=("Segoe UI", 12, "bold"), fg="#94A3B8", bg="#1E293B").pack(anchor="w")

        # Khối hiển thị số người nổi bật
        self.result_box = tk.Frame(left_col, bg="#0F172A", pady=20, relief=tk.RIDGE, bd=2)
        self.result_box.pack(fill=tk.X, pady=10)

        self.count_display = tk.Label(
            self.result_box,
            text="0 người",
            font=("Segoe UI", 28, "bold"),
            fg="#4ADE80",
            bg="#0F172A"
        )
        self.count_display.pack()

        # Thanh phân phối xác suất 6 lớp
        tk.Label(left_col, text="ĐỘ TIN CẬY TỪNG LỚP (CONFIDENCE)", font=("Segoe UI", 10, "bold"), fg="#94A3B8", bg="#1E293B").pack(anchor="w", pady=(15, 5))

        self.conf_bars = []
        self.conf_labels = []
        for i, label_name in enumerate(config.CLASS_LABELS):
            row = tk.Frame(left_col, bg="#1E293B")
            row.pack(fill=tk.X, pady=2)
            lbl = tk.Label(row, text=f"{label_name}:", width=9, anchor="w", font=("Segoe UI", 9), fg="#E2E8F0", bg="#1E293B")
            lbl.pack(side=tk.LEFT)
            bar = ttk.Progressbar(row, orient="horizontal", length=160, mode="determinate")
            bar.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=5)
            val_lbl = tk.Label(row, text="0%", width=5, anchor="e", font=("Segoe UI", 9, "bold"), fg="#38BDF8", bg="#1E293B")
            val_lbl.pack(side=tk.RIGHT)
            self.conf_bars.append(bar)
            self.conf_labels.append(val_lbl)

        # Cấu hình nguồn dữ liệu
        tk.Label(left_col, text="NGUỒN TÍN HIỆU RADAR", font=("Segoe UI", 11, "bold"), fg="#94A3B8", bg="#1E293B").pack(anchor="w", pady=(20, 5))

        mode_frame = tk.Frame(left_col, bg="#1E293B")
        mode_frame.pack(fill=tk.X, pady=5)
        tk.Radiobutton(mode_frame, text="Giả lập CSV", variable=self.data_mode, value="csv", font=("Segoe UI", 10), fg="#E2E8F0", bg="#1E293B", selectcolor="#0F172A").pack(side=tk.LEFT)
        tk.Radiobutton(mode_frame, text="Cảm biến COM", variable=self.data_mode, value="serial", font=("Segoe UI", 10), fg="#E2E8F0", bg="#1E293B", selectcolor="#0F172A").pack(side=tk.RIGHT)

        # Chọn file CSV
        csv_frame = tk.Frame(left_col, bg="#1E293B")
        csv_frame.pack(fill=tk.X, pady=5)
        self.csv_entry = tk.Entry(csv_frame, textvariable=self.selected_csv_path, font=("Segoe UI", 9), bg="#0F172A", fg="#E2E8F0")
        self.csv_entry.pack(side=tk.LEFT, fill=tk.X, expand=True)
        tk.Button(csv_frame, text="Chọn", command=self.browse_csv, font=("Segoe UI", 8), bg="#334155", fg="white").pack(side=tk.RIGHT, padx=(5, 0))

        # Cổng COM
        com_frame = tk.Frame(left_col, bg="#1E293B")
        com_frame.pack(fill=tk.X, pady=5)
        tk.Label(com_frame, text="Cổng COM:", font=("Segoe UI", 9), fg="#E2E8F0", bg="#1E293B").pack(side=tk.LEFT)
        self.com_entry = tk.Entry(com_frame, textvariable=self.com_port_var, width=10, font=("Segoe UI", 9), bg="#0F172A", fg="#E2E8F0")
        self.com_entry.pack(side=tk.LEFT, padx=5)

        # Nút START / STOP
        btn_frame = tk.Frame(left_col, bg="#1E293B")
        btn_frame.pack(fill=tk.X, pady=(20, 0))

        self.btn_start = tk.Button(
            btn_frame,
            text="START (BẮT ĐẦU)",
            command=self.start_stream,
            font=("Segoe UI", 11, "bold"),
            bg="#16A34A",
            fg="white",
            pady=8
        )
        self.btn_start.pack(fill=tk.X, pady=4)

        self.btn_stop = tk.Button(
            btn_frame,
            text="STOP (DỪNG LẠI)",
            command=self.stop_stream,
            font=("Segoe UI", 11, "bold"),
            bg="#DC2626",
            fg="white",
            pady=8,
            state=tk.DISABLED
        )
        self.btn_stop.pack(fill=tk.X, pady=4)

        # --- ĐỒ THỊ SÓNG RADAR (CỘT PHẢI) ---
        self.fig, (self.ax_raw, self.ax_clean) = plt.subplots(2, 1, figsize=(8, 7), dpi=100)
        self.fig.patch.set_facecolor('#1E293B')

        self.ax_raw.set_facecolor('#0F172A')
        self.ax_raw.set_title("Tín hiệu Radar Thô (Raw RF Signal)", color="#94A3B8", fontsize=11, fontweight="bold")
        self.ax_raw.tick_params(colors="#94A3B8")
        self.ax_raw.grid(True, linestyle=":", color="#334155")
        self.line_raw, = self.ax_raw.plot([], [], color="#38BDF8", linewidth=1.2)

        self.ax_clean.set_facecolor('#0F172A')
        self.ax_clean.set_title("Tín hiệu Sau Khử Nhiễu Nền Tĩnh (Denoised Streaming Signal)", color="#94A3B8", fontsize=11, fontweight="bold")
        self.ax_clean.tick_params(colors="#94A3B8")
        self.ax_clean.set_xlabel("Range Bins (Cự ly 0.2m - 6.0m)", color="#94A3B8", fontsize=10, fontweight="bold")
        self.ax_clean.grid(True, linestyle=":", color="#334155")
        self.line_clean, = self.ax_clean.plot([], [], color="#4ADE80", linewidth=1.2)

        plt.tight_layout()

        self.canvas = FigureCanvasTkAgg(self.fig, master=right_col)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        # Lên lịch cập nhật đồ thị và kết quả lên UI
        self.root.after(50, self.update_gui_loop)

    def browse_csv(self):
        f = filedialog.askopenfilename(
            initialdir=config.DATA_DIR,
            title="Chọn file CSV Radar giả lập",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
        )
        if f:
            self.selected_csv_path.set(f)

    def start_stream(self):
        if self.is_running:
            return

        if self.data_mode.get() == "csv":
            path = self.selected_csv_path.get()
            if not os.path.exists(path):
                messagebox.showerror("Lỗi", f"Không tìm thấy file CSV: {path}")
                return

        self.is_running = True
        self.filter_engine.reset()
        self.window_buffer.clear()
        self.frame_counter = 0

        self.btn_start.config(state=tk.DISABLED)
        self.btn_stop.config(state=tk.NORMAL)
        self.status_lbl.config(text="● ĐANG CHẠY", fg="#4ADE80")

        self.thread = threading.Thread(target=self.stream_worker, daemon=True)
        self.thread.start()

    def stop_stream(self):
        self.is_running = False
        self.btn_start.config(state=tk.NORMAL)
        self.btn_stop.config(state=tk.DISABLED)
        self.status_lbl.config(text="● ĐÃ DỪNG", fg="#F87171")

    def stream_worker(self):
        """Luồng đọc dữ liệu nền từ CSV hoặc cổng COM."""
        mode = self.data_mode.get()

        if mode == "csv":
            csv_path = self.selected_csv_path.get()
            try:
                df = pd.read_csv(csv_path, header=None).fillna(0)
                matrix = df.values.astype(np.float32)
            except Exception as e:
                print(f"[LỖI] Không thể đọc file CSV: {e}")
                self.is_running = False
                return

            frame_delay = 1.0 / config.FPS
            for frame in matrix:
                if not self.is_running:
                    break
                t0 = time.time()
                self.process_incoming_frame(frame)
                elapsed = time.time() - t0
                time.sleep(max(0.001, frame_delay - elapsed))

        elif mode == "serial":
            try:
                from moitruong import NOVELDA_backend
                com_port = self.com_port_var.get()
                radar = NOVELDA_backend.RADAR_CFG(
                    com_port,
                    min_area=config.RADAR_MIN_AREA,
                    max_area=config.RADAR_MAX_AREA,
                    fps=config.FPS
                )
                ser = radar.ser
                byte_size = radar.byte_raw_data
            except Exception as e:
                print(f"[LỖI] Kết nối Radar trên cổng {self.com_port_var.get()} thất bại: {e}")
                self.is_running = False
                return

            while self.is_running and ser and ser.isOpen():
                try:
                    raw_b = ser.read(byte_size)
                    if not raw_b or len(raw_b) < byte_size:
                        continue
                    frame = radar.read_raw(raw_b)
                    if len(frame) > 0:
                        self.process_incoming_frame(frame)
                except Exception as e:
                    print(f"[LỖI] Ngắt quãng luồng COM: {e}")
                    break

            try:
                radar.ser_stop()
                ser.close()
            except Exception:
                pass

        self.is_running = False

    def process_incoming_frame(self, raw_frame):
        """Khử nhiễu đệ quy liên tục trước -> đẩy vào hàng đợi -> cắt cửa sổ sau."""
        # 1. Khử nhiễu liên tục từng frame
        clean_frame = self.filter_engine.filter_frame(raw_frame)

        self.latest_raw_frame = raw_frame
        self.latest_clean_frame = clean_frame

        # Cắt hoặc đệm về đúng TARGET_BINS chuẩn
        if len(clean_frame) >= config.TARGET_BINS:
            clean_aligned = clean_frame[:config.TARGET_BINS]
        else:
            clean_aligned = np.pad(clean_frame, (0, config.TARGET_BINS - len(clean_frame)), mode='constant')

        self.window_buffer.append(clean_aligned)
        self.frame_counter += 1

        # 2. Suy luận định kỳ khi đủ cửa sổ (40 frames)
        if self.frame_counter % config.INFERENCE_STEP == 0:
            if len(self.window_buffer) == config.WINDOW_SIZE and getattr(self, 'models', None):
                win_matrix = np.array(self.window_buffer, dtype=np.float32)  # [40, 903]

                # Chuẩn hóa Z-score trên cửa sổ
                std = float(win_matrix.std())
                if std > 1e-6:
                    win_norm = (win_matrix - win_matrix.mean()) / std
                else:
                    win_norm = win_matrix - win_matrix.mean()

                input_tensor = torch.from_numpy(win_norm).unsqueeze(0).unsqueeze(0).to(device)  # [1, 1, 40, 903]

                with torch.no_grad():
                    all_probs = []
                    for m in self.models:
                        logits = m(input_tensor)
                        p = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()
                        all_probs.append(p)
                    probs = np.mean(all_probs, axis=0)

                    # Áp dụng bộ ngưỡng tối ưu hóa (Threshold Calibration) nếu có
                    if getattr(self, 'calib_config', None) and self.calib_config.get("method") == "cumulative_cutoffs":
                        alphas = self.calib_config.get("alphas", [])
                        pred_idx = 0
                        for k, a in enumerate(alphas, 1):
                            s_k = float(np.sum(probs[k:]))
                            if s_k >= a:
                                pred_idx += 1
                    elif getattr(self, 'calib_config', None) and self.calib_config.get("method") == "ordinal_cutoffs":
                        cutoffs = self.calib_config.get("cutoffs", [])
                        exp_count = float(np.sum(probs * np.arange(len(probs))))
                        pred_idx = 0
                        for i, th in enumerate(cutoffs):
                            if exp_count >= th:
                                pred_idx = i + 1
                    elif getattr(self, 'calib_config', None) and self.calib_config.get("method") == "class_multipliers":
                        mults = np.array(self.calib_config.get("class_multipliers", [1.0] * config.NUM_CLASSES))
                        pred_idx = int(np.argmax(probs * mults))
                    else:
                        pred_idx = int(np.argmax(probs))

                self.latest_pred_label = config.CLASS_LABELS[pred_idx]
                self.latest_confidences = probs

    def update_gui_loop(self):
        """Cập nhật giao diện Tkinter và biểu đồ mượt mà."""
        if self.latest_raw_frame is not None and self.latest_clean_frame is not None:
            # Cập nhật số người
            self.count_display.config(text=self.latest_pred_label)

            # Cập nhật thanh xác suất
            for i in range(config.NUM_CLASSES):
                conf_pct = self.latest_confidences[i] * 100
                self.conf_bars[i]['value'] = conf_pct
                self.conf_labels[i].config(text=f"{conf_pct:.0f}%")

            # Cập nhật đồ thị
            bins = np.arange(len(self.latest_raw_frame))
            self.line_raw.set_data(bins, self.latest_raw_frame)
            self.ax_raw.set_xlim(0, len(self.latest_raw_frame))
            self.ax_raw.set_ylim(np.min(self.latest_raw_frame) - 0.01, np.max(self.latest_raw_frame) + 0.01)

            bins_clean = np.arange(len(self.latest_clean_frame))
            self.line_clean.set_data(bins_clean, self.latest_clean_frame)
            self.ax_clean.set_xlim(0, len(self.latest_clean_frame))
            self.ax_clean.set_ylim(np.min(self.latest_clean_frame) - 0.005, np.max(self.latest_clean_frame) + 0.005)

            self.canvas.draw_idle()

        self.root.after(60, self.update_gui_loop)


def main():
    root = tk.Tk()
    app = LiveCountingApp(root)
    root.mainloop()


if __name__ == '__main__':
    main()
