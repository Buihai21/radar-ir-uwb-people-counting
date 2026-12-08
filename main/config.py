# -*- coding: utf-8 -*-
import os
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ==============================================================================
# 1. CẤU HÌNH PHÂN LOẠI & LỚP NHÃN (6 LỚP: 0 - 5 NGƯỜI)
# ==============================================================================
SELECTED_CLASSES = [0, 1, 2, 3, 4, 5]
NUM_CLASSES = len(SELECTED_CLASSES)
CLASS_LABELS = [f"{c} người" for c in SELECTED_CLASSES]

# ==============================================================================
# 2. CẤU HÌNH TÍN HIỆU RADAR NOVELDA X4 & CỬA SỔ TRƯỢT
# ==============================================================================
FPS = 20
RADAR_MIN_AREA = 0.2
RADAR_MAX_AREA = 6.0
BINS_PER_METER = 155.52  # Hằng số thực nghiệm, cần trích dẫn datasheet X4
TARGET_BINS = int((RADAR_MAX_AREA - RADAR_MIN_AREA) * BINS_PER_METER + 0.5638 + 1)  # 903 bins (0.2m - 6.0m)

WINDOW_SEC = 2.0
WINDOW_SIZE = int(WINDOW_SEC * FPS)  # 40 frames (2.0s)
STEP_SIZE = 20                       # 20 frames (50% chồng lấn)

# Hệ số bộ lọc nền tĩnh MTI thích nghi (0.08 tối ưu bắt chuyển động vi mô)
MTI_ALPHA = 0.08

# ==============================================================================
# 3. CẤU HÌNH HUẤN LUYỆN MÔ HÌNH (TRAINING & K-FOLD)
# ==============================================================================
N_SPLITS = 5
BATCH_SIZE = 32
LR = 0.0007
EPOCHS = 100
PATIENCE = 35
MODEL_NAME = "best_model.pth"

# ==============================================================================
# 4. ĐƯỜNG DẪN THƯ MỤC HỆ THỐNG
# ==============================================================================
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
CACHE_DIR = os.path.join(DATA_DIR, "cache")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
FIGURE_DIR = os.path.join(PROJECT_ROOT, "figure")
ENSEMBLE_DIR = os.path.join(RESULTS_DIR, "ensemble")
RUNS_DIR = os.path.join(RESULTS_DIR, "runs")

MODEL_PATH = os.path.join(RESULTS_DIR, MODEL_NAME)
CACHE_FILE = os.path.join(CACHE_DIR, "processed_dataset.npz")

os.makedirs(CACHE_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(FIGURE_DIR, exist_ok=True)
os.makedirs(ENSEMBLE_DIR, exist_ok=True)


def make_run_dir(tag: str = "run") -> Path:
    """
    Tạo thư mục run cách ly: results/runs/<YYYYMMDD-HHMMSS>_<tag>/
    kèm các thư mục con figures/ và models/.
    Tránh va chạm nếu gọi liên tiếp trong cùng một giây bằng cách thêm hậu tố phân biệt (_2, _3,...).
    Trả về đường dẫn tuyệt đối dạng Path.
    """
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    clean_tag = str(tag).strip().replace(" ", "_")
    base_name = f"{timestamp}_{clean_tag}" if clean_tag else timestamp
    run_dir = Path(RUNS_DIR) / base_name

    counter = 1
    while run_dir.exists():
        counter += 1
        run_dir = Path(RUNS_DIR) / f"{base_name}_{counter}"

    (run_dir / "figures").mkdir(parents=True, exist_ok=True)
    (run_dir / "models").mkdir(parents=True, exist_ok=True)

    return run_dir.resolve()

# ==============================================================================
# 5. CẤU HÌNH SUY LUẬN THỜI GIAN THỰC (REAL-TIME & SIMULATION)
# ==============================================================================
INFERENCE_STEP = 20  # Bằng STEP_SIZE offline (20 frame, 50% chồng lấp) để pipeline realtime khớp 1:1 với train
DATA_MODE = "csv"    # "csv" (giả lập) hoặc "serial" (kết nối radar thực tế)
COM_PORT = "COM10"
BAUD_RATE = 9600
CSV_SAMPLE_PATH = None
