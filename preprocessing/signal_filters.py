# -*- coding: utf-8 -*-
"""
Module Tiền Xử Lý Tín Hiệu Radar IR-UWB:
Tuân thủ nguyên tắc cốt lõi: KHỬ NHIỄU TRƯỚC, CẮT CỬA SỔ SAU.
Khi chạy trực tiếp file này, toàn bộ dữ liệu CSV thô từ data/class_0..5 sẽ được
khử nhiễu nền tĩnh liên tục -> cắt cửa sổ -> chuẩn hóa -> lưu ra cache sẵn sàng huấn luyện.
"""
import os
import sys
import glob
import json
import numpy as np
import pandas as pd

# Thêm thư mục gốc vào sys.path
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


class StreamingMTIFilter:
    """
    Bộ lọc khử nền tĩnh thích nghi liên tục theo thời gian thực (MTI / Background Subtraction).
    Đồng bộ toán học 1:1 giữa xử lý offline cả file và stream frame-by-frame realtime:
      Background[t] = (1 - alpha) * Background[t-1] + alpha * Frame[t]
      Denoised[t]   = Frame[t] - Background[t]
    """
    def __init__(self, alpha: float = config.MTI_ALPHA):
        self.alpha = float(alpha)
        self.background = None

    def reset(self):
        self.background = None

    def filter_frame(self, frame: np.ndarray) -> np.ndarray:
        """Khử nhiễu cho 1 frame thời gian thực [Range_Bins]."""
        frame = np.asarray(frame, dtype=np.float32)
        if self.background is None:
            self.background = frame.copy()
            return np.zeros_like(frame, dtype=np.float32)

        self.background = (1.0 - self.alpha) * self.background + self.alpha * frame
        return (frame - self.background).astype(np.float32)

    def filter_matrix(self, matrix: np.ndarray) -> np.ndarray:
        """
        Khử nhiễu toàn bộ chuỗi xung liên tục của 1 file CSV [Total_Frames, Range_Bins]
        trước khi thực hiện cắt cửa sổ trượt.
        """
        matrix = np.asarray(matrix, dtype=np.float32)
        num_frames, num_bins = matrix.shape
        denoised = np.zeros_like(matrix, dtype=np.float32)

        bg = matrix[0].copy()
        denoised[0] = 0.0

        for t in range(1, num_frames):
            bg = (1.0 - self.alpha) * bg + self.alpha * matrix[t]
            denoised[t] = matrix[t] - bg

        return denoised


def slice_sliding_windows(
    denoised_matrix: np.ndarray,
    window_size: int = config.WINDOW_SIZE,
    step_size: int = config.STEP_SIZE,
    target_bins: int = config.TARGET_BINS
) -> list:
    """
    Cắt các cửa sổ trượt sau khi tín hiệu đã được khử nhiễu hoàn chỉnh.
    Đầu ra mỗi cửa sổ là mảng [1, window_size, target_bins] được chuẩn hóa Z-score.
    """
    num_frames, num_bins = denoised_matrix.shape
    windows = []

    # Kiểm tra miền hợp lệ và cảnh báo khi số bins khác chuẩn (903)
    assert 800 <= num_bins <= 1000, f"Số range bins bất thường: {num_bins} (ngoài khoảng hợp lệ [800, 1000])"
    if num_bins != target_bins:
        print(f"  [CẢNH BÁO] Số range bins ({num_bins}) khác chuẩn target_bins ({target_bins}); đang cắt/đệm tự động.")

    # Cắt hoặc đệm số range bins về đúng target_bins chuẩn
    if num_bins >= target_bins:
        mat_aligned = denoised_matrix[:, :target_bins]
    else:
        pad_width = ((0, 0), (0, target_bins - num_bins))
        mat_aligned = np.pad(denoised_matrix, pad_width, mode='constant', constant_values=0)

    for start in range(0, num_frames - window_size + 1, step_size):
        end = start + window_size
        win = mat_aligned[start:end, :].copy()

        # Chuẩn hóa Z-score trên từng cửa sổ ma trận
        std = float(win.std())
        if std > 1e-6:
            win_norm = (win - win.mean()) / std
        else:
            win_norm = win - win.mean()

        # Định dạng kênh: [1, Window_Size, Target_Bins]
        win_tensor = win_norm[np.newaxis, :, :].astype(np.float32)
        windows.append(win_tensor)

    return windows


def process_and_cache_dataset(
    data_dir: str = config.DATA_DIR,
    cache_file: str = config.CACHE_FILE,
    window_size: int = config.WINDOW_SIZE,
    step_size: int = config.STEP_SIZE,
    target_bins: int = config.TARGET_BINS,
    selected_classes: list = config.SELECTED_CLASSES
) -> str:
    """
    Pipeline toàn diện:
    1. Quét dữ liệu thô data/class_0..5
    2. Khử nhiễu nền tĩnh toàn bộ file trước
    3. Cắt cửa sổ trượt sau
    4. Đóng gói ra file cache .npz sẵn sàng cho training.
    """
    print("=" * 70)
    print("BẮT ĐẦU TIỀN XỬ LÝ DỮ LIỆU: KHỬ NHIỄU TRƯỚC -> CẮT CỬA SỔ SAU")
    print(f"- Thư mục dữ liệu: {data_dir}")
    print(f"- Lớp nhãn xử lý: {selected_classes} (Tổng cộng {len(selected_classes)} lớp)")
    print(f"- Kích thước cửa sổ: {window_size} frames ({(window_size/config.FPS):.1f}s), Bước trượt: {step_size} frames")
    print(f"- Range bins chuẩn hóa: {target_bins} bins")
    print("=" * 70)

    filter_engine = StreamingMTIFilter(alpha=config.MTI_ALPHA)

    X_list = []
    y_list = []
    file_id_list = []
    file_metadata = []

    global_file_id = 0

    for cls in selected_classes:
        class_folder = os.path.join(data_dir, f"class_{cls}")
        if not os.path.isdir(class_folder):
            print(f"[CẢNH BÁO] Không tìm thấy thư mục: {class_folder}")
            continue

        csv_files = sorted(glob.glob(os.path.join(class_folder, "*.csv")))
        if not csv_files:
            print(f"[CẢNH BÁO] Thư mục {class_folder} không có file .csv nào!")
            continue

        class_windows_count = 0
        print(f"\n[LỚP {cls} - {config.CLASS_LABELS[cls]}]: Tìm thấy {len(csv_files)} file đo.")

        for fpath in csv_files:
            fname = os.path.basename(fpath)
            try:
                # Đọc chuỗi thời gian liên tục của file đo
                df = pd.read_csv(fpath, header=None).fillna(0)
                raw_matrix = df.values.astype(np.float32)
            except Exception as e:
                print(f"  [BỎ QUA] Lỗi đọc file {fname}: {e}")
                continue

            num_frames = len(raw_matrix)
            if num_frames < window_size:
                print(f"  [BỎ QUA] File {fname} quá ngắn ({num_frames} frames < {window_size} frames cửa sổ).")
                continue

            # BƯỚC 1: KHỬ NHIỄU NỀN TĨNH TRƯỚC TRÊN TOÀN BỘ FILE LIÊN TỤC
            denoised_matrix = filter_engine.filter_matrix(raw_matrix)

            # BƯỚC 2: CẮT CỬA SỔ TRƯỢT SAU TRÊN MA TRẬN ĐÃ SẠCH
            windows = slice_sliding_windows(
                denoised_matrix,
                window_size=window_size,
                step_size=step_size,
                target_bins=target_bins
            )

            for win in windows:
                X_list.append(win)
                y_list.append(cls)
                file_id_list.append(global_file_id)

            class_windows_count += len(windows)
            file_metadata.append({
                "file_id": global_file_id,
                "file_name": fname,
                "class": cls,
                "num_frames": num_frames,
                "num_windows": len(windows)
            })
            print(f"  + File [{global_file_id:02d}] {fname}: {num_frames} frames -> {len(windows)} cửa sổ sạch.")
            global_file_id += 1

        print(f"  => Tổng số cửa sổ trích xuất cho Lớp {cls}: {class_windows_count} mẫu.")

    if not X_list:
        raise RuntimeError("Không trích xuất được bất kỳ cửa sổ dữ liệu nào từ data_dir!")

    X_arr = np.array(X_list, dtype=np.float32)       # [N, 1, 40, 903]
    y_arr = np.array(y_list, dtype=np.int64)         # [N]
    file_ids_arr = np.array(file_id_list, dtype=np.int32) # [N]

    os.makedirs(os.path.dirname(cache_file), exist_ok=True)
    file_meta_json = json.dumps(file_metadata, ensure_ascii=False)
    np.savez_compressed(
        cache_file,
        X=X_arr,
        y=y_arr,
        file_ids=file_ids_arr,
        classes=np.array(selected_classes),
        class_labels=np.array(config.CLASS_LABELS),
        file_meta=np.array(file_meta_json)
    )
    meta_json_path = os.path.join(data_dir, "metadata.json")
    with open(meta_json_path, "w", encoding="utf-8") as mf:
        json.dump(file_metadata, mf, indent=2, ensure_ascii=False)

    print("\n" + "=" * 70)
    print("HOÀN THÀNH TIỀN XỬ LÝ & ĐÓNG GÓI CACHE SẴN SÀNG HUẤN LUYỆN")
    print(f"- Kích thước tập dữ liệu Tensor X: {X_arr.shape}")
    print(f"- Kích thước mảng nhãn y:         {y_arr.shape}")
    print(f"- Tổng số file đo độc lập:        {global_file_id} files")
    print(f"- File cache lưu tại:              {cache_file} ({os.path.getsize(cache_file)/1024/1024:.2f} MB)")
    print("=" * 70)

    # In phân phối mẫu
    unique, counts = np.unique(y_arr, return_counts=True)
    for u, c in zip(unique, counts):
        print(f"  * Lớp {u} ({config.CLASS_LABELS[u]}): {c} mẫu ({(c/len(y_arr)*100):.1f}%)")

    return cache_file


if __name__ == '__main__':
    process_and_cache_dataset()
