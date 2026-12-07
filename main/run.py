# -*- coding: utf-8 -*-
"""
Menu Điều Phối Trung Tâm Hệ Thống Đếm Người Radar Novelda X4 (0 - 5 Người):
Cho phép khởi chạy nhanh mọi module từ giao diện dòng lệnh.
"""
import os
import sys
import subprocess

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
    print(" [3] Huấn luyện Mô hình RadarResNet & Đánh giá (train/train.py)")
    print(" [4] Giao diện Giám sát Suy luận Realtime   (realtime/live_counting_gui.py)")
    print(" [5] Tối ưu hóa Bộ Ngưỡng Nhận diện         (train/calibrate_thresholds.py)")
    print(" [0] Thoát chương trình")
    print("=" * 70)


def run_module(script_rel_path):
    script_path = os.path.join(project_root, script_rel_path)
    if not os.path.exists(script_path):
        print(f"[LỖI] Không tìm thấy file: {script_path}")
        return
    print(f"\n[KHỞI CHẠY] Đang chạy: {script_rel_path} ...\n")
    try:
        subprocess.run([sys.executable, script_path], cwd=project_root)
    except KeyboardInterrupt:
        print("\n[DỪNG] Đã ngắt bởi người dùng.")
    except Exception as e:
        print(f"\n[LỖI THỰC THI] {e}")


def main():
    while True:
        print_banner()
        choice = input("Vui lòng chọn chức năng [0-5]: ").strip()

        if choice == "1":
            run_module(os.path.join("moitruong", "collect_data_gui.py"))
        elif choice == "2":
            run_module(os.path.join("preprocessing", "signal_filters.py"))
        elif choice == "3":
            run_module(os.path.join("train", "train.py"))
        elif choice == "4":
            run_module(os.path.join("realtime", "live_counting_gui.py"))
        elif choice == "5":
            run_module(os.path.join("train", "calibrate_thresholds.py"))
        elif choice == "0":
            print("\nTạm biệt!")
            break
        else:
            print("\n[CẢNH BÁO] Lựa chọn không hợp lệ, vui lòng nhập từ 0 đến 5.")


if __name__ == '__main__':
    main()
