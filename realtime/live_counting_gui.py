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
        # Bộ đệm làm mượt 3 dự đoán gần nhất (majority vote 2/3)
        self.pred_history = collections.deque(maxlen=3)
        self.displayed_pred_idx = None
        # Theo dõi độ trễ suy luận (ms) & tốc độ khung hình
        self.inference_latencies_ms = []
        self.latest_latency_ms = None
        self.latest_fps = 0.0
        self._last_frame_ts = None

        self.data_mode = tk.StringVar(value="csv")
        self.selected_csv_path = tk.StringVar(value="")
        self.com_port_var = tk.StringVar(value=config.COM_PORT)

        self.latest_raw_frame = None
        self.latest_clean_frame = None
        self.latest_pred_label = "Chờ khởi động..."
        self.latest_confidences = np.zeros(config.NUM_CLASSES)
        self.frame_counter = 0

        self.models = []
        self.model_load_error = None
        self.load_model()
        self.setup_ui()
        self.find_default_csv()
        if self.model_load_error:
            self.btn_start.config(state=tk.DISABLED)
            self.status_lbl.config(text="● THIẾU ENSEMBLE", fg="#F87171")
            self.root.after(100, lambda: messagebox.showerror("Lỗi nạp mô hình Ensemble", self.model_load_error))

    def load_model(self):
        """Nạp bắt buộc đủ 5 mô hình ensemble (fold_1..5.pth) từ results/ensemble/. Không rơi về model đơn."""
        self.models = []
        self.model_load_error = None
        ensemble_dir = getattr(config, 'ENSEMBLE_DIR', os.path.join(config.RESULTS_DIR, "ensemble"))
        expected_files = [os.path.join(ensemble_dir, f"fold_{i}.pth") for i in range(1, config.N_SPLITS + 1)]
        missing_files = [os.path.basename(p) for p in expected_files if not os.path.exists(p)]

        if missing_files:
            msg = (
                f"Không đủ {config.N_SPLITS} checkpoint ensemble trong {ensemble_dir}. "
                f"Thiếu: {', '.join(missing_files)}. Hệ thống dừng để tránh rơi ngầm về 1 model đơn."
            )
            print(f"[LỖI] {msg}")
            self.model_load_error = msg
            return

        try:
            for fpath in expected_files:
                m = RadarCountingCNN(num_classes=config.NUM_CLASSES).to(device)
                m.load_state_dict(torch.load(fpath, map_location=device, weights_only=True))
                m.eval()
                self.models.append(m)
            print(f"[MÔ HÌNH] Nạp thành công đủ {len(self.models)}/{config.N_SPLITS} mô hình Ensemble từ: {ensemble_dir} ({device})")
        except Exception as e:
            msg = f"Lỗi khi nạp ensemble 5-fold từ {ensemble_dir}: {e}"
            print(f"[LỖI] {msg}")
            self.models = []
            self.model_load_error = msg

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

        self.perf_display = tk.Label(
            self.result_box,
            text="FPS: -- | Độ trễ: -- ms",
            font=("Segoe UI", 9, "bold"),
            fg="#94A3B8",
            bg="#0F172A"
        )
        self.perf_display.pack(pady=(6, 0))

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

        if len(self.models) != config.N_SPLITS:
            err = self.model_load_error or f"Chưa nạp đủ {config.N_SPLITS} mô hình ensemble."
            messagebox.showerror("Lỗi mô hình", err)
            return

        if self.data_mode.get() == "csv":
            path = self.selected_csv_path.get()
            if not os.path.exists(path):
                messagebox.showerror("Lỗi", f"Không tìm thấy file CSV: {path}")
                return

        self.is_running = True
        self.filter_engine.reset()
        self.window_buffer.clear()
        self.pred_history.clear()
        self.displayed_pred_idx = None
        self.inference_latencies_ms = []
        self.latest_latency_ms = None
        self.latest_fps = 0.0
        self._last_frame_ts = None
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

            frame_delay = 1.0 / config.FPS
            while self.is_running and ser and ser.isOpen():
                try:
                    t0 = time.perf_counter()
                    raw_b = ser.read(byte_size)
                    if not raw_b or len(raw_b) < byte_size:
                        continue
                    frame = radar.read_raw(raw_b)
                    if len(frame) > 0:
                        self.process_incoming_frame(frame)
                    elapsed = time.perf_counter() - t0
                    if elapsed < frame_delay:
                        time.sleep(frame_delay - elapsed)
                except Exception as e:
                    print(f"[LỖI] Ngắt quãng luồng COM: {e}")
                    break

            try:
                radar.ser_stop()
                ser.close()
            except Exception:
                pass

        self.save_latency_report()
        self.is_running = False

    def save_latency_report(self):
        """Lưu thống kê độ trễ suy luận (mean / p95) ra results/realtime_latency.txt."""
        if not self.inference_latencies_ms:
            return
        arr = np.array(self.inference_latencies_ms, dtype=np.float64)
        mean_ms = float(np.mean(arr))
        p95_ms = float(np.percentile(arr, 95))
        dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
        out_path = os.path.join(config.RESULTS_DIR, "realtime_latency.txt")
        with open(out_path, "w", encoding="utf-8") as f:
            f.write("BÁO CÁO ĐỘ TRỄ SUY LUẬN REALTIME (5-FOLD ENSEMBLE, PLAIN ARGMAX)\n")
            f.write("=" * 64 + "\n")
            f.write(f"Device:             {dev_name} ({device.type})\n")
            f.write(f"Ensemble models:    {len(self.models)} checkpoints\n")
            f.write(f"Inference step:     {config.INFERENCE_STEP} frames ({config.INFERENCE_STEP / config.FPS:.2f} s @ {config.FPS} FPS)\n")
            f.write(f"Measured windows:   {len(arr)}\n")
            f.write(f"Mean latency (ms):  {mean_ms:.2f}\n")
            f.write(f"P95 latency (ms):   {p95_ms:.2f}\n")
        print(f"[ĐỘ TRỄ] Đã lưu thống kê độ trễ ({len(arr)} cửa sổ): mean={mean_ms:.2f} ms, p95={p95_ms:.2f} ms trên {dev_name} -> {out_path}")

    def process_incoming_frame(self, raw_frame):
        """Khử nhiễu đệ quy liên tục trước -> đẩy vào hàng đợi -> cắt cửa sổ sau."""
        now_ts = time.perf_counter()
        if self._last_frame_ts is not None and (now_ts - self._last_frame_ts) > 0:
            self.latest_fps = 1.0 / (now_ts - self._last_frame_ts)
        self._last_frame_ts = now_ts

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
            if len(self.window_buffer) == config.WINDOW_SIZE and len(self.models) == config.N_SPLITS:
                win_matrix = np.array(self.window_buffer, dtype=np.float32)  # [40, 903]

                # Chuẩn hóa Z-score trên cửa sổ
                std = float(win_matrix.std())
                if std > 1e-6:
                    win_norm = (win_matrix - win_matrix.mean()) / std
                else:
                    win_norm = win_matrix - win_matrix.mean()

                input_tensor = torch.from_numpy(win_norm).unsqueeze(0).unsqueeze(0).to(device)  # [1, 1, 40, 903]

                if device.type == "cuda":
                    torch.cuda.synchronize()
                t_inf0 = time.perf_counter()
                with torch.no_grad():
                    all_probs = []
                    for m in self.models:
                        logits = m(input_tensor)
                        p = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()
                        all_probs.append(p)
                    probs = np.mean(all_probs, axis=0)
                    pred_idx = int(np.argmax(probs))
                if device.type == "cuda":
                    torch.cuda.synchronize()
                inf_ms = (time.perf_counter() - t_inf0) * 1000.0
                self.inference_latencies_ms.append(inf_ms)
                self.latest_latency_ms = inf_ms

                # Làm mượt majority vote cửa sổ 3: chỉ đổi số hiển thị khi >= 2/3 dự đoán gần nhất giống nhau
                self.pred_history.append(pred_idx)
                top_cls, top_cnt = collections.Counter(self.pred_history).most_common(1)[0]
                if self.displayed_pred_idx is None:
                    self.displayed_pred_idx = pred_idx
                elif top_cnt >= 2:
                    self.displayed_pred_idx = top_cls

                self.latest_pred_label = config.CLASS_LABELS[self.displayed_pred_idx]
                self.latest_confidences = probs

    def update_gui_loop(self):
        """Cập nhật giao diện Tkinter và biểu đồ mượt mà."""
        if self.latest_raw_frame is not None and self.latest_clean_frame is not None:
            # Cập nhật số người
            self.count_display.config(text=self.latest_pred_label)
            if self.latest_latency_ms is not None:
                self.perf_display.config(text=f"FPS: {self.latest_fps:.1f} | Độ trễ: {self.latest_latency_ms:.1f} ms")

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
