# -*- coding: utf-8 -*-
"""
Công cụ thu thập dữ liệu Radar Novelda X4 cho 6 lớp (0 - 5 người)
Lưu tự động vào: data/class_X/data_YYYYMMDD_HHMMSS.csv
"""
import os
import sys

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from main import config
from moitruong import NOVELDA_backend
from moitruong import UISafety

from PyQt5.QtWidgets import QMessageBox
from PyQt5.QtCore import QObject, pyqtSignal, QRunnable, pyqtSlot, QThreadPool
from PyQt5 import QtCore, QtGui, QtWidgets
from datetime import datetime
import pyqtgraph as pg
import numpy as np
import csv
import json
import serial
import serial.tools.list_ports


class WorkerSignals(QObject):
    bin_data_signal = pyqtSignal(object)


class NOVELDAWorker(QRunnable):
    def __init__(self, port, *args, **kwargs):
        super(NOVELDAWorker, self).__init__(*args, **kwargs)
        self.port = port
        self.radar = None
        self.ser = None
        self.signals = WorkerSignals()
        self.is_running = True

    @pyqtSlot()
    def run(self):
        try:
            self.radar = NOVELDA_backend.RADAR_CFG(
                self.port,
                min_area=config.RADAR_MIN_AREA,
                max_area=config.RADAR_MAX_AREA,
                fps=config.FPS
            )
            self.ser = self.radar.ser
            self.byte_raw_data = self.radar.byte_raw_data
        except Exception as e:
            print(f"Lỗi khởi tạo cảm biến trên cổng {self.port}: {e}")
            return

        if self.ser and self.ser.isOpen():
            self.ser.reset_input_buffer()

        while self.is_running and self.ser and self.ser.isOpen():
            try:
                raw_bytes = self.ser.read(self.byte_raw_data)
                if not raw_bytes or len(raw_bytes) < self.byte_raw_data:
                    continue
                raw_data = self.radar.read_raw(raw_bytes)
                if len(raw_data) > 0:
                    self.signals.bin_data_signal.emit(raw_data)
            except Exception as e:
                print(f"Lỗi đọc dữ liệu thô: {e}")
                break

        self.close_port()

    def stop(self):
        self.is_running = False
        if self.radar and self.ser and self.ser.isOpen():
            try:
                self.radar.ser_stop()
            except Exception:
                pass
        self.close_port()

    def close_port(self):
        if self.ser and self.ser.isOpen():
            try:
                self.ser.close()
            except Exception:
                pass


class CollectionMainWindow(QtWidgets.QMainWindow, UISafety.Ui_MainWindow):
    def __init__(self, *args, **kwargs):
        super(CollectionMainWindow, self).__init__(*args, **kwargs)
        self.setupUi(self)

        # Dropdown chọn cổng COM
        self.combo_port = QtWidgets.QComboBox(self.groupBox_2)
        self.combo_port.setGeometry(QtCore.QRect(115, 30, 130, 41))
        combo_font = QtGui.QFont()
        combo_font.setFamily("System")
        combo_font.setPointSize(12)
        self.combo_port.setFont(combo_font)

        # Nhãn và Dropdown chọn lớp (class_0 đến class_5)
        self.lbl_class = QtWidgets.QLabel("Lớp:", self.groupBox)
        self.lbl_class.setGeometry(QtCore.QRect(30, 135, 50, 20))
        lbl_font = QtGui.QFont()
        lbl_font.setPointSize(12)
        self.lbl_class.setFont(lbl_font)

        self.combo_class = QtWidgets.QComboBox(self.groupBox)
        self.combo_class.setGeometry(QtCore.QRect(85, 125, 150, 41))
        self.combo_class.setFont(combo_font)
        # 6 lớp theo cấu hình config.SELECTED_CLASSES: [0, 1, 2, 3, 4, 5]
        class_items = [f"class_{c}" for c in config.SELECTED_CLASSES]
        self.combo_class.addItems(class_items)

        self.scan_ports()
        self.combo_port.currentTextChanged.connect(self.on_port_changed)

        self.btn_start.clicked.connect(self._start)
        self.btn_stop.clicked.connect(self._stop)
        self.btn_stop.setEnabled(False)

        # Đồng hồ đếm thời gian
        self.lbl_timer = QtWidgets.QLabel("Time: 00:00", self.groupBox_2)
        self.lbl_timer.setGeometry(QtCore.QRect(50, 195, 161, 20))
        self.lbl_timer.setAlignment(QtCore.Qt.AlignCenter)
        self.lbl_timer.setFont(lbl_font)
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.update_timer)
        self.elapsed_seconds = 0

        self.sensor = None
        self.is_running = False
        self.threadpool = QThreadPool.globalInstance()

        self.pen = pg.mkPen(color="#1976D2", width=2)
        self.folder = config.DATA_DIR
        os.makedirs(self.folder, exist_ok=True)
        self.current_csv_file = None
        self.current_meta_file = None
        self.session_timestamp = None
        self.session_class = None
        self.session_frame_count = 0
        self.csv_file_handle = None
        self.csv_writer = None
        self.save_data_chk.setChecked(True)

    def update_timer(self):
        self.elapsed_seconds += 1
        mins, secs = divmod(self.elapsed_seconds, 60)
        self.lbl_timer.setText(f"Time: {mins:02d}:{secs:02d}")

    def _start(self):
        if self.is_running:
            return

        if not getattr(self, 'port_name', None):
            self.scan_ports()
            if not getattr(self, 'port_name', None):
                QMessageBox.critical(self, "Lỗi kết nối", "Không tìm thấy cổng COM nào! Vui lòng kết nối cảm biến Novelda X4.")
                return

        if self.save_data_chk.isChecked():
            selected_class = self.combo_class.currentText()
            class_folder = os.path.join(self.folder, selected_class)
            os.makedirs(class_folder, exist_ok=True)

            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            self.session_timestamp = timestamp
            self.session_class = selected_class
            self.session_frame_count = 0
            self.current_csv_file = os.path.join(class_folder, f"data_{timestamp}.csv")
            self.current_meta_file = os.path.join(class_folder, f"data_{timestamp}.meta.json")
            try:
                self.csv_file_handle = open(self.current_csv_file, mode='a', newline='')
                self.csv_writer = csv.writer(self.csv_file_handle)
                print(f"[THU DATA] Đang ghi dữ liệu vào: {self.current_csv_file}")
            except Exception as e:
                print(f"Lỗi khi mở file CSV: {e}")
                self.csv_file_handle = None
                self.csv_writer = None
        else:
            self.current_csv_file = None
            self.csv_file_handle = None
            self.csv_writer = None

        self.sensor = NOVELDAWorker(self.port_name)
        self.sensor.signals.bin_data_signal.connect(self._run)

        self.is_running = True
        self.btn_start.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.combo_class.setEnabled(False)

        self.elapsed_seconds = 0
        self.lbl_timer.setText("Time: 00:00")
        self.timer.start(1000)

        self.threadpool.start(self.sensor)

    def _stop(self):
        if not self.is_running:
            return

        if self.sensor:
            self.sensor.stop()
            self.sensor = None

        if hasattr(self, 'csv_file_handle') and self.csv_file_handle:
            try:
                self.csv_file_handle.close()
                print(f"[THU DATA] Đã lưu thành công file: {self.current_csv_file}")
                if self.current_meta_file:
                    meta_payload = {
                        "class": self.session_class,
                        "timestamp": self.session_timestamp,
                        "csv_file": os.path.basename(self.current_csv_file) if self.current_csv_file else None,
                        "radar_settings": {
                            "port": self.port_name,
                            "baud_rate": config.BAUD_RATE,
                            "fps": config.FPS,
                            "min_area_m": config.RADAR_MIN_AREA,
                            "max_area_m": config.RADAR_MAX_AREA,
                            "target_bins": config.TARGET_BINS,
                        },
                        "room": "unrecorded",
                        "height_m": None,
                        "tilt_deg": None,
                        "posture": "unrecorded",
                        "operator": "unrecorded",
                        "num_frames": self.session_frame_count,
                    }
                    with open(self.current_meta_file, "w", encoding="utf-8") as mf:
                        json.dump(meta_payload, mf, indent=2, ensure_ascii=False)
                    print(f"[THU DATA] Đã lưu sidecar metadata: {self.current_meta_file}")
            except Exception as e:
                print(f"Lỗi khi đóng file CSV/metadata: {e}")
            finally:
                self.csv_file_handle = None
                self.csv_writer = None

        self.is_running = False
        self.btn_start.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.combo_class.setEnabled(True)
        self.timer.stop()

    def _run(self, raw_data):
        self.graph.plot(raw_data, pen=self.pen, clear=True)
        if self.save_data_chk.isChecked() and self.current_csv_file and self.csv_writer:
            try:
                self.csv_writer.writerow(raw_data)
                self.csv_file_handle.flush()
                self.session_frame_count += 1
            except Exception as e:
                print(f"Lỗi khi ghi dòng CSV: {e}")

    def serial_ports(self) -> list:
        return [p.device for p in serial.tools.list_ports.comports()]

    def scan_ports(self):
        self.combo_port.clear()
        ports = self.serial_ports()
        if ports:
            self.combo_port.addItems(ports)
            self.port_name = self.combo_port.currentText()
            self.label.setText("COM PORT:")
        else:
            self.port_name = None
            self.label.setText("COM: None")

    def on_port_changed(self, text):
        if text:
            self.port_name = text

    def closeEvent(self, event):
        self._stop()
        event.accept()


def main():
    app = QtWidgets.QApplication(sys.argv)
    window = CollectionMainWindow()
    window.show()
    sys.exit(app.exec_())


if __name__ == '__main__':
    main()
