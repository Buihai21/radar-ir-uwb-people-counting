# -*- coding: utf-8 -*-
"""
Menu Điều Phối Trung Tâm Hệ Thống Đếm Người Radar Novelda X4 (0 - 5 Người):
Cho phép khởi chạy nhanh mọi module từ giao diện dòng lệnh.
"""
import os
import sys
import glob
import shutil
import subprocess
from datetime import datetime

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


def print_banner():
    print("\n" + "=" * 70)
    print("   HỆ THỐNG ĐẾM NGƯỜI RADAR IR-UWB NOVELDA X4 (0 - 5 NGƯỜI)")
    print("   Nguyên lý Pipeline: KHỬ NHIỄU TRƯỚC, CẮT CỬA SỔ SAU")
    print("=" * 70)
    print(" [1] Thu thập Dữ liệu Radar Novelda X4        (moitruong/collect_data_gui.py)")
    print(" [2] Tiền xử lý & Cắt Cửa sổ Đóng gói Cache (preprocessing/signal_filters.py)")
    print(" [3] Huấn luyện 5-Fold (--run-dir) + Xuất bảng/hình & Promote")
    print(" [4] Giao diện Giám sát Suy luận Realtime   (realtime/live_counting_gui.py)")
    print(" [5] Xuất bảng & hình từ kết quả mới nhất   (export_report_tables + figures)")
    print(" [0] Thoát chương trình")
    print("=" * 70)


def run_module(script_rel_path, extra_args=None):
    script_path = os.path.join(project_root, script_rel_path)
    if not os.path.exists(script_path):
        print(f"[LỖI] Không tìm thấy file: {script_path}")
        return 1
    cmd = [sys.executable, script_path] + (extra_args or [])
    print(f"\n[KHỞI CHẠY] Đang chạy: {' '.join(cmd)} ...\n")
    try:
        res = subprocess.run(cmd, cwd=project_root)
        return res.returncode
    except KeyboardInterrupt:
        print("\n[DỪNG] Đã ngắt bởi người dùng.")
        return 130
    except Exception as e:
        print(f"\n[LỖI THỰC THI] {e}")
        return 1


def promote_run_artifacts(run_dir):
    """Đưa kết quả từ thư mục run cách ly ra results/ và results/ensemble/."""
    for fname in ("oof_probs.npy", "history.csv"):
        src = os.path.join(run_dir, fname)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(config.RESULTS_DIR, fname))

    ens_src_dir = os.path.join(run_dir, "models", "ensemble")
    if os.path.isdir(ens_src_dir):
        os.makedirs(config.ENSEMBLE_DIR, exist_ok=True)
        for pth in sorted(glob.glob(os.path.join(ens_src_dir, "fold_*.pth"))):
            shutil.copy2(pth, os.path.join(config.ENSEMBLE_DIR, os.path.basename(pth)))
    print(f"[PROMOTE] Đã đồng bộ kết quả từ {run_dir} sang {config.RESULTS_DIR}")


def export_tables_and_figures(split_json_path=None):
    """Chạy tuần tự 2 script xuất bảng và hình chuẩn 300 DPI."""
    extra = ["--split-json", split_json_path] if split_json_path else []
    rc1 = run_module(os.path.join("train", "export_report_tables.py"), extra_args=extra)
    if rc1 != 0:
        print("[LỖI] Xuất bảng thất bại, dừng bước xuất hình.")
        return rc1
    return run_module(os.path.join("train", "export_standard_report_figures.py"))


def run_train_and_export():
    """Option 3: train vào results/runs/<YYYYMMDD_HHMMSS>_train -> promote -> xuất bảng & hình."""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(config.RUNS_DIR, f"{ts}_train")
    rc = run_module(os.path.join("train", "train.py"), extra_args=["--run-dir", run_dir])
    if rc != 0:
        print(f"[LỖI] Huấn luyện kết thúc với mã lỗi {rc}, không promote kết quả.")
        return
    promote_run_artifacts(run_dir)
    split_json = os.path.join(run_dir, "split.json")
    export_tables_and_figures(split_json_path=split_json)


def main():
    while True:
        print_banner()
        choice = input("Vui lòng chọn chức năng [0-5]: ").strip()

        if choice == "1":
            run_module(os.path.join("moitruong", "collect_data_gui.py"))
        elif choice == "2":
            run_module(os.path.join("preprocessing", "signal_filters.py"))
        elif choice == "3":
            run_train_and_export()
        elif choice == "4":
            run_module(os.path.join("realtime", "live_counting_gui.py"))
        elif choice == "5":
            export_tables_and_figures()
        elif choice == "0":
            print("\nTạm biệt!")
            break
        else:
            print("\n[CẢNH BÁO] Lựa chọn không hợp lệ, vui lòng nhập từ 0 đến 5.")


if __name__ == '__main__':
    main()
