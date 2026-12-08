# -*- coding: utf-8 -*-
import serial
import struct
import operator
import logging
import numpy as np
from typing import Any, Union
import numpy.typing as npt
import os
import sys

try:
    from main import config
    DEFAULT_FPS = getattr(config, 'FPS', 20.0)
    DEFAULT_MIN_AREA = getattr(config, 'RADAR_MIN_AREA', 0.2)
    DEFAULT_MAX_AREA = getattr(config, 'RADAR_MAX_AREA', 6.0)
    DEFAULT_BAUD_RATE = getattr(config, 'BAUD_RATE', 9600)
    BINS_PER_METER = getattr(config, 'BINS_PER_METER', 155.52)
    TARGET_BINS = getattr(config, 'TARGET_BINS', 903)
except Exception:
    DEFAULT_FPS = 20.0
    DEFAULT_MIN_AREA = 0.2
    DEFAULT_MAX_AREA = 6.0
    DEFAULT_BAUD_RATE = 9600
    BINS_PER_METER = 155.52
    TARGET_BINS = 903

logging.basicConfig(format="%(asctime)s-%(levelname)s-%(message)s", level=logging.INFO)


class RADAR_CFG(object):
    def __init__(self, port, min_area: float = None, max_area: float = None, fps: float = None) -> None:
        self.port = port
        self.fps = float(fps if fps is not None else DEFAULT_FPS)
        self.min_area = float(min_area if min_area is not None else DEFAULT_MIN_AREA)
        self.max_area = float(max_area if max_area is not None else DEFAULT_MAX_AREA)
        self.name_process = [
            "Set Down convers", "Set Iter", "Set Pulse", "Set min DAC",
            "Set max DAC", "Set Frame Offset", "Set Area", "Set FPS",
            "Stop Serial", "Reset Serial"
        ]
        self.idx_process = 0
        self.set_ser = self._Open_com()
        self._Novelda_init()
        self._Novelda_setting()
        self._Novelda_set_FPS()
        self.byte_raw_data = self._Get_No_data()

    def _Open_com(self):
        try:
            self.ser = serial.Serial(
                port=self.port,
                baudrate=DEFAULT_BAUD_RATE,
                timeout=1.0,
                parity=serial.PARITY_NONE,
                stopbits=serial.STOPBITS_ONE,
                bytesize=serial.EIGHTBITS,
                xonxoff=False,
                rtscts=False,
                write_timeout=None,
                dsrdtr=False,
                inter_byte_timeout=None,
                exclusive=None
            )
            logging.info(f"Port {self.port} is opened!")
        except Exception as error:
            logging.error(f"Failed to open port {self.port}: {error}")
            raise error
        return self.ser

    def _Novelda_init(self) -> None:
        tx = bytes.fromhex('7D20134E7E')
        self.set_ser.write(tx)
        _ = self.set_ser.read(8)

        tx = bytes.fromhex('7D20124F7E')
        self.set_ser.write(tx)
        _ = self.set_ser.read(8)

    def _Novelda_setting(self) -> None:
        pulse_per_step = 300
        down_conver = False
        it = 16
        dac_max = 1100
        dac_min = 949
        frame_offset = 0.18

        self._Set_down_conversion(down_conver)
        self._Set_Para(it, hex_start='7D501012000000')
        self._Set_Para(pulse_per_step, hex_start='7D501011000000')
        self._Set_dac(dac_min, dac_max)
        self._Set_Para(frame_offset, hex_start='7D501018000000')
        self._Set_area()

    def _Novelda_set_FPS(self) -> None:
        hex_fps = self._Concat_str(self.fps, '7D501010000000')
        tx = bytes.fromhex(hex_fps)
        self.set_ser.write(tx)
        a = self.set_ser.read(4)
        self._dis_done(a.hex())

    def _Concat_str(self, input_string: Union[float, int], str_data: Any) -> Any:
        if isinstance(input_string, float):
            flatten_str = struct.pack('<f', input_string)
        elif isinstance(input_string, int):
            flatten_str = struct.pack('<i', input_string)
        else:
            flatten_str = struct.pack('<f', float(input_string))

        flatten_str = flatten_str.hex()
        concat_str = str_data + flatten_str
        hex_end = self._Check_sum_crc(concat_str)
        return concat_str + hex_end

    def _Get_No_data(self) -> int:
        if np.isclose(self.min_area, DEFAULT_MIN_AREA) and np.isclose(self.max_area, DEFAULT_MAX_AREA):
            num_bins = TARGET_BINS
        else:
            num_bins = int((self.max_area - self.min_area) * BINS_PER_METER + 0.5638) + 1
        return num_bins * 4 + 23

    def _Set_down_conversion(self, down_conver: bool) -> None:
        val_str = '7D50101300000001' if down_conver else '7D50101300000000'
        hex_data = val_str + self._Check_sum_crc(val_str)
        tx = bytes.fromhex(hex_data)
        self.set_ser.write(tx)
        a = self.set_ser.read(4)
        self._dis_done(a.hex())

    def _Set_dac(self, dac_min: int, dac_max: int) -> None:
        self._Set_Para(dac_min, '7D501016000000')
        self._Set_Para(dac_max, '7D501017000000')

    def _Set_area(self) -> None:
        flatten_min = struct.pack('<f', self.min_area).hex()
        flatten_max = struct.pack('<f', self.max_area).hex()
        concat_str = '7D501014000000' + flatten_min + flatten_max
        hex_end = self._Check_sum_crc(concat_str)
        concat_str = concat_str + hex_end

        tx = bytes.fromhex(concat_str)
        self.set_ser.write(tx)
        a = self.set_ser.read(4)
        self._dis_done(a.hex())

    def _Set_Para(self, input_string: Any, hex_start: Any) -> None:
        concat_str = self._Concat_str(input_string, hex_start)
        tx = bytes.fromhex(concat_str)
        self.set_ser.write(tx)
        a = self.set_ser.read(4)
        self._dis_done(a.hex())

    def _Check_sum_crc(self, data: Any) -> Any:
        byte_array = bytes.fromhex(data)
        crc = 0
        for i in range(len(byte_array)):
            crc = operator.xor(crc, byte_array[i])
        hex_crc = crc.to_bytes(max(1, (crc.bit_length() + 7) // 8), 'little').hex()
        return hex_crc + '7E'

    def _to_little(self, val: Any) -> Any:
        little_hex = bytearray.fromhex(val)
        little_hex.reverse()
        return ''.join(format(x, '02x') for x in little_hex)

    def _dis_done(self, hex_str: Any) -> None:
        cmd_name = self.name_process[self.idx_process] if self.idx_process < len(self.name_process) else f"cmd_{self.idx_process}"
        self.idx_process += 1
        if hex_str == '7d106d7e':
            logging.info(f"Command {cmd_name} is done!")
        else:
            raise RuntimeError(f"Radar command '{cmd_name}' failed: expected '7d106d7e', got '{hex_str}'")

    def ser_stop(self) -> None:
        tx = bytes.fromhex("7D501010000000000000002D7E")
        self.set_ser.write(tx)
        a = self.set_ser.read(4)
        self._dis_done(a.hex())

    def ser_reset(self) -> None:
        tx = bytes.fromhex("7D225F7E")
        self.set_ser.write(tx)
        a = self.set_ser.read(4)
        self._dis_done(a.hex())

    def read_raw(self, read_b: Any) -> npt.NDArray[np.float32]:
        if not read_b or len(read_b) < 23:
            return np.array([], dtype=np.float32)
        # Kiểm tra byte đồng bộ đầu header (0x7D); nếu lệch thì quét tìm byte đồng bộ
        start_idx = 0
        if read_b[0] != 0x7D:
            sync_pos = read_b.find(b'\x7d')
            if sync_pos == -1 or len(read_b) - sync_pos < 23:
                logging.warning("Không tìm thấy byte đồng bộ 0x7D trong gói dữ liệu radar.")
                return np.array([], dtype=np.float32)
            start_idx = sync_pos
        input_string = read_b[start_idx + 23:]
        output = []
        for i in range(int(len(input_string) / 4)):
            byte_array = input_string[i * 4:i * 4 + 4]
            hex_str = "".join([b.to_bytes(1, 'little').hex() for b in byte_array])
            invert_hex = self._to_little(hex_str)
            float_data = struct.unpack('!f', bytes.fromhex(invert_hex))[0]
            output.append(float_data)
        return np.array(output, dtype=np.float32)
