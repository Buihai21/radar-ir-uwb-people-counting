# -*- coding: utf-8 -*-
"""
build_deck_v3.py — Reproducible Defense Slide Deck (20 slides: 18 main + 2 backup)
and Synchronized Speaking Script (.docx) for the Phenikaa Capstone Project:
Indoor People Counting (0-5 people) with Novelda X4-XM03 IR-UWB Radar + MediumRadarResNet + CBAM.

Decision rule: Plain argmax ONLY. No post-prediction threshold calibration anywhere.
Headline OOF results (1,951 windows, 5-fold StratifiedGroupKFold by 25 files):
  Top-1 Exact: 58.69% (1,145/1,951) | MAE: 0.466 people |
  ±1 Tolerance (secondary): 95.44% (1,862/1,951) | Severe error (>=2): 4.56% (89/1,951).
"""

import os
from PIL import Image
import docx
from docx.shared import Inches as DocxInches, Pt as DocxPt, RGBColor as DocxRGB
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

WORKSPACE = os.path.dirname(os.path.abspath(__file__))
ASSETS_DIR = r"C:\Users\buiha\.gemini\antigravity\brain\a54827bf-0004-45d5-a404-897cc4ec10c5\scratch\slide_assets"
FIG_DIR = os.path.join(WORKSPACE, "figure")
OUT_DIR = os.path.join(WORKSPACE, "slide_bao_ve")
os.makedirs(OUT_DIR, exist_ok=True)

PPTX_PATH = os.path.join(OUT_DIR, "Slide_Bao_Ve_Do_An_Radar_IR_UWB.pptx")
SCRIPT_DOCX_PATH = os.path.join(OUT_DIR, "Kich_Ban_Thuyet_Trinh_Chi_Tiet.docx")

# Academic color palette
NAVY = RGBColor(15, 42, 74)
BLUE = RGBColor(29, 78, 216)
TEAL = RGBColor(13, 148, 136)
AMBER = RGBColor(217, 119, 6)
RED = RGBColor(220, 38, 38)
DARK = RGBColor(15, 23, 42)
MUTED = RGBColor(71, 85, 105)
WHITE = RGBColor(255, 255, 255)
CARD_BG = RGBColor(248, 250, 252)
LIGHT_BLUE = RGBColor(239, 246, 255)
LIGHT_TEAL = RGBColor(240, 253, 250)
LIGHT_AMBER = RGBColor(255, 251, 235)
BORDER = RGBColor(203, 213, 225)
FONT_MAIN = "Segoe UI"

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
blank_layout = prs.slide_layouts[6]

script_records = []


def add_rect(slide, left, top, width, height, fill_color, border_color=None, border_pt=1.0, rounded=False):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shape = slide.shapes.add_shape(shape_type, Inches(left), Inches(top), Inches(width), Inches(height))
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill_color
    if border_color:
        shape.line.color.rgb = border_color
        shape.line.width = Pt(border_pt)
    else:
        shape.line.fill.background()
    if rounded:
        shape.adjustments[0] = 0.04
    return shape


def add_textbox(slide, left, top, width, height, text="", font_size=14, bold=False, italic=False,
                color=DARK, align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.05)
    tf.margin_right = Inches(0.05)
    tf.margin_top = Inches(0.04)
    tf.margin_bottom = Inches(0.04)
    if text:
        p = tf.paragraphs[0]
        p.alignment = align
        run = p.add_run()
        run.text = text
        run.font.name = FONT_MAIN
        run.font.size = Pt(font_size)
        run.font.bold = bold
        run.font.italic = italic
        run.font.color.rgb = color
    return tb


def add_bullets(slide, left, top, width, height, items, font_size=14, color=DARK, space_after=8):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.06)
    tf.margin_right = Inches(0.06)
    tf.margin_top = Inches(0.04)
    tf.margin_bottom = Inches(0.04)
    for idx, item in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = 1.18
        if isinstance(item, tuple):
            prefix, body = item
            r0 = p.add_run()
            r0.text = "▪  " + prefix
            r0.font.name = FONT_MAIN
            r0.font.size = Pt(font_size)
            r0.font.bold = True
            r0.font.color.rgb = NAVY
            r1 = p.add_run()
            r1.text = body
            r1.font.name = FONT_MAIN
            r1.font.size = Pt(font_size)
            r1.font.color.rgb = color
        else:
            r = p.add_run()
            r.text = "▪  " + item
            r.font.name = FONT_MAIN
            r.font.size = Pt(font_size)
            r.font.color.rgb = color
    return tb


def add_picture_fit(slide, img_path, left, top, max_w, max_h, add_frame=False):
    if not os.path.exists(img_path):
        add_rect(slide, left, top, max_w, max_h, CARD_BG, BORDER, 1.0)
        add_textbox(slide, left, top, max_w, max_h, f"[Thiếu ảnh: {os.path.basename(img_path)}]",
                    font_size=12, color=RED, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        return
    with Image.open(img_path) as im:
        iw, ih = im.size
    ratio = iw / ih
    box_ratio = max_w / max_h
    if ratio > box_ratio:
        w = max_w
        h = w / ratio
    else:
        h = max_h
        w = h * ratio
    x = left + (max_w - w) / 2.0
    y = top + (max_h - h) / 2.0
    if add_frame:
        add_rect(slide, x - 0.04, y - 0.04, w + 0.08, h + 0.08, WHITE, BORDER, 1.0)
    slide.shapes.add_picture(img_path, Inches(x), Inches(y), width=Inches(w), height=Inches(h))


def add_table_styled(slide, left, top, width, height, headers, rows, col_widths=None, font_size=12):
    n_rows = len(rows) + 1
    n_cols = len(headers)
    tbl_shape = slide.shapes.add_table(n_rows, n_cols, Inches(left), Inches(top), Inches(width), Inches(height))
    tbl = tbl_shape.table
    if col_widths:
        for i, cw in enumerate(col_widths):
            tbl.columns[i].width = Inches(cw)
    for j, h_text in enumerate(headers):
        cell = tbl.cell(0, j)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = h_text
        r.font.name = FONT_MAIN
        r.font.size = Pt(font_size)
        r.font.bold = True
        r.font.color.rgb = WHITE
    for i, row in enumerate(rows):
        bg = WHITE if i % 2 == 0 else CARD_BG
        for j, val in enumerate(row):
            cell = tbl.cell(i + 1, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = str(val)
            r.font.name = FONT_MAIN
            r.font.size = Pt(font_size - 0.5)
            r.font.bold = (j == 0 or (isinstance(val, str) and ("58.69%" in val or "0.466" in val or "Radar IR-UWB" in val)))
            r.font.color.rgb = NAVY if r.font.bold else DARK
    return tbl_shape


def setup_content_slide(section_tag, title, slide_label, notes_text, duration_str):
    slide = prs.slides.add_slide(blank_layout)
    add_rect(slide, 0, 0, 13.333, 0.12, NAVY)
    add_rect(slide, 0, 0.12, 3.6, 0.05, TEAL)
    add_textbox(slide, 0.55, 0.25, 7.5, 0.3, section_tag.upper(), font_size=10.5, bold=True, color=TEAL)
    add_textbox(slide, 0.55, 0.52, 12.2, 0.55, title, font_size=23, bold=True, color=NAVY)
    add_rect(slide, 0.55, 1.12, 12.23, 0.02, BORDER)
    add_rect(slide, 0.55, 7.05, 12.23, 0.015, BORDER)
    add_textbox(slide, 0.55, 7.10, 9.5, 0.3,
                "Đồ án Tích hợp Liên ngành | Hệ thống Đếm người bằng Radar IR-UWB & Học sâu — ĐH Phenikaa",
                font_size=9.5, color=MUTED)
    add_textbox(slide, 10.5, 7.10, 2.28, 0.3, slide_label, font_size=9.5, bold=True, color=NAVY, align=PP_ALIGN.RIGHT)
    slide.notes_slide.notes_text_frame.text = f"[{slide_label} | {duration_str}]\n\n{notes_text}"
    script_records.append((slide_label, title, duration_str, notes_text))
    return slide


# ==============================================================================
# SLIDE 1: TRANG BÌA
# ==============================================================================
s1 = prs.slides.add_slide(blank_layout)
add_rect(s1, 0, 0, 13.333, 7.5, NAVY)
add_rect(s1, 0, 0, 0.35, 7.5, TEAL)
add_rect(s1, 0.35, 6.4, 12.983, 1.1, RGBColor(10, 29, 52))

logo_path = os.path.join(ASSETS_DIR, "image1.png")
if os.path.exists(logo_path):
    add_rect(s1, 0.85, 0.55, 1.05, 1.05, WHITE, rounded=True)
    add_picture_fit(s1, logo_path, 0.90, 0.60, 0.95, 0.95)

add_textbox(s1, 2.15, 0.62, 10.0, 0.4, "TRƯỜNG ĐẠI HỌC PHENIKAA  •  KHOA ĐIỆN – ĐIỆN TỬ",
            font_size=14, bold=True, color=RGBColor(148, 163, 184))
add_textbox(s1, 2.15, 1.02, 10.0, 0.4, "BẢO VỆ ĐỒ ÁN TÍCH HỢP LIÊN NGÀNH",
            font_size=16, bold=True, color=RGBColor(45, 212, 191))
add_textbox(s1, 0.85, 2.15, 11.6, 1.85,
            "NGHIÊN CỨU VÀ PHÁT TRIỂN HỆ THỐNG ĐẾM NGƯỜI\nTRONG MÔI TRƯỜNG KÍN CÓ TÍN HIỆU NHIỄU\nSỬ DỤNG RADAR XUNG SIÊU BĂNG RỘNG VÀ HỌC SÂU",
            font_size=29, bold=True, color=WHITE)
add_rect(s1, 0.85, 4.35, 3.2, 0.06, AMBER)
add_textbox(s1, 0.85, 4.65, 11.5, 1.3,
            "Sinh viên thực hiện:   Bùi Trọng Trí Hải  —  MSV: 22014458  —  Lớp: K16AIR\n"
            "Giảng viên hướng dẫn: TS. Lê Minh Huy",
            font_size=16, color=RGBColor(226, 232, 240))
add_textbox(s1, 0.85, 6.72, 11.5, 0.4,
            "Hà Nội, tháng 12 năm 2026   |   Novelda X4-XM03 IR-UWB  •  MediumRadarResNet  •  Asymmetric Radar-CBAM",
            font_size=11.5, color=RGBColor(148, 163, 184))

s1_notes = (
    "Kính chào các thầy cô trong Hội đồng chấm Đồ án Tích hợp Liên ngành Khoa Điện – Điện tử, Trường Đại học Phenikaa. "
    "Em tên là Bùi Trọng Trí Hải, sinh viên lớp K16AIR. Hôm nay em xin trình bày đề tài: "
    "'Nghiên cứu và phát triển hệ thống đếm người trong môi trường kín có tín hiệu nhiễu sử dụng Radar xung siêu băng rộng IR-UWB và Học sâu', "
    "dưới sự hướng dẫn của thầy TS. Lê Minh Huy.\n"
    "Bài trình bày của em kéo dài khoảng 15 phút, tập trung vào quy trình thiết kế minh bạch, dễ tái lập: từ thách thức vật lý của radar, "
    "xử lý tín hiệu ERA, kiến trúc MediumRadarResNet + CBAM, đến đánh giá trung thực bằng plain argmax và phân tích rõ các hạn chế còn tồn tại."
)
s1.notes_slide.notes_text_frame.text = f"[Slide 1 / 18 | ~40 giây]\n\n{s1_notes}"
script_records.append(("Slide 1 / 18", "Trang bìa — Giới thiệu đề tài", "~40 giây", s1_notes))


# ==============================================================================
# SLIDE 2: BÀI TOÁN & SO SÁNH CÔNG NGHỆ
# ==============================================================================
s2 = setup_content_slide(
    "Phần 1  •  Đặt vấn đề & Thách thức vật lý",
    "Bài toán Đếm người Trong nhà & Ưu thế của Radar IR-UWB",
    "Slide 2 / 18",
    "Đếm số người từ 0 đến 5 người trong không gian kín là bài toán cốt lõi của hệ thống điều hòa không khí (HVAC) và quản lý năng lượng tòa nhà.\n"
    "Các giải pháp truyền thống đều gặp hạn chế: Camera RGB thu hình ảnh và danh tính gây lo ngại quyền riêng tư, lại giảm hiệu năng trong bóng tối hay khói bụi; "
    "cảm biến PIR chỉ phát hiện chuyển động lớn; Wi-Fi/BLE yêu cầu người dùng mang thiết bị.\n"
    "Radar IR-UWB không thu hình ảnh hay danh tính, không cần mang thiết bị, xuyên vật cản phi kim loại và bắt được vi chuyển động nhịp thở ngay cả khi người ngồi yên.",
    "~50 giây"
)

add_table_styled(
    s2, 0.55, 1.45, 12.23, 3.6,
    ["Công nghệ cảm biến", "Quyền riêng tư", "Bóng tối / Khói bụi", "Không cần mang thiết bị", "Phát hiện người ngồi yên"],
    [
        ["Camera quang học RGB", "Kém (thu hình ảnh & danh tính)", "Suy giảm mạnh", "Có", "Có (nếu không che khuất)"],
        ["Hồng ngoại thụ động (PIR)", "Không thu hình ảnh", "Tốt", "Có", "Không (chỉ bắt chuyển động lớn)"],
        ["Định vị Wi-Fi / BLE", "Lộ địa chỉ thiết bị", "Tốt", "Không (cần smartphone)", "Phụ thuộc thiết bị"],
        ["Radar IR-UWB (Đề tài)", "Không thu hình ảnh hay danh tính", "Hoạt động bền bỉ", "Có (Device-free)", "Có (bắt vi chuyển động thở)"]
    ],
    col_widths=[2.7, 2.75, 2.05, 2.33, 2.4], font_size=12.2
)

add_rect(s2, 0.55, 5.35, 12.23, 1.35, LIGHT_BLUE, BLUE, 1.2, rounded=True)
add_textbox(s2, 0.8, 5.48, 11.7, 0.35, "MỤC TIÊU CỐT LÕI CỦA ĐỀ TÀI", font_size=12, bold=True, color=BLUE)
add_textbox(s2, 0.8, 5.83, 11.7, 0.75,
            "Xây dựng hệ thống khép kín đáng tin cậy, dễ tái lập sử dụng Radar Novelda X4-XM03 (3.1 – 10.6 GHz) và mạng học sâu gọn nhẹ (< 1 triệu tham số) "
            "để ước lượng 0 – 5 người trong phòng kín, đánh giá minh bạch bằng plain argmax trên 5-fold theo tệp đo.",
            font_size=13.8, color=DARK)


# ==============================================================================
# SLIDE 3: 3 THÁCH THỨC VẬT LÝ CỐT LÕI
# ==============================================================================
s3 = setup_content_slide(
    "Phần 1  •  Đặt vấn đề & Thách thức vật lý",
    "Ba Thách Thức Vật Lý Cốt Lõi & Định Hướng Giải Pháp",
    "Slide 3 / 18",
    "Việc đếm 0 đến 5 người bằng radar trong phòng kín đối mặt với 3 thách thức vật lý cốt lõi:\n"
    "Thứ nhất, nhiễu phản xạ tĩnh từ tường, sàn, bàn ghế mạnh hơn tín hiệu nhịp thở 20 đến 40 dB — đòi hỏi lọc nền thích nghi ERA (α = 0.08).\n"
    "Thứ hai, năng lượng sóng suy hao theo bậc bốn khoảng cách 1/r^4 và ma trận dữ liệu có kích thước dẹt bất đối xứng (40 frames × 903 bins) — cần chuẩn hóa Z-Score độc lập từng cửa sổ và kernel bất đối xứng 3×7.\n"
    "Thứ ba, khi mật độ tăng (3–5 người), hiện tượng che khuất thân thể và đa đường gây giao thoa phi tuyến trong khi số người là biến thứ tự — đòi hỏi cơ chế chú ý Asymmetric Radar-CBAM kết hợp hàm mất mát thứ tự OrdinalCrossEntropyLoss.",
    "~55 giây"
)

cards_s3 = [
    ("THÁCH THỨC 1", "Nhiễu nền tĩnh (Static Clutter)",
     "Phản xạ từ tường, trần, nội thất mạnh hơn tín hiệu thở 20 – 40 dB, lấn át hoàn toàn mục tiêu người.",
     "Giải pháp: Bộ lọc ERA thích nghi (α = 0.08) khử nền TRƯỚC khi cắt cửa sổ.", BLUE, LIGHT_BLUE),
    ("THÁCH THỨC 2", "Suy hao 1/r⁴ & Dị hướng trục",
     "Năng lượng suy hao mạnh theo khoảng cách (1/r⁴); ma trận Range-Time rất dẹt (40 frames × 903 bins).",
     "Giải pháp: Chuẩn hóa Z-Score từng cửa sổ + Kernel bất đối xứng 3×7.", TEAL, LIGHT_TEAL),
    ("THÁCH THỨC 3", "Che khuất & Bản chất thứ tự",
     "Ở mật độ 3–5 người xảy ra body shadowing và đa đường phi tuyến; nhãn 0 < 1 < ... < 5 có thứ tự tự nhiên.",
     "Giải pháp: Asymmetric Radar-CBAM + OrdinalCrossEntropyLoss (không dùng ngưỡng hậu xử lý).", AMBER, LIGHT_AMBER),
]

for idx, (tag, head, desc, sol, accent, bg) in enumerate(cards_s3):
    x = 0.55 + idx * 4.18
    add_rect(s3, x, 1.45, 3.88, 5.25, bg, accent, 1.5, rounded=True)
    add_rect(s3, x, 1.45, 3.88, 0.52, accent)
    add_textbox(s3, x + 0.15, 1.52, 3.58, 0.38, tag, font_size=13, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
    add_textbox(s3, x + 0.2, 2.15, 3.48, 0.65, head, font_size=16, bold=True, color=NAVY)
    add_textbox(s3, x + 0.2, 2.90, 3.48, 1.8, desc, font_size=13.5, color=DARK)
    add_rect(s3, x + 0.2, 4.85, 3.48, 0.02, accent)
    add_textbox(s3, x + 0.2, 5.00, 3.48, 1.5, sol, font_size=12.8, bold=True, color=accent)


# ==============================================================================
# SLIDE 4: PHẦN CỨNG & MÔI TRƯỜNG THU DỮ LIỆU
# ==============================================================================
s4 = setup_content_slide(
    "Phần 1  •  Bộ dữ liệu thực nghiệm",
    "Phần Cứng Novelda X4-XM03 & Thiết Lập Môi Trường Đo",
    "Slide 4 / 18",
    "Về phần cứng, em dùng module Radar IR-UWB Novelda X4-XM03 thu dữ liệu ở tốc độ 20 khung hình/giây, mỗi khung gồm 903 bins khoảng cách trong phạm vi 0.2 m đến 6.0 m (độ phân giải khoảng 6.43 mm/bin).\n"
    "Cảm biến đặt cao 1.8 m, nghiêng xuống 15 độ với góc phủ 120 độ trong một phòng kín có nhiễu tĩnh (tường, bàn ghế) và nhiễu động môi trường.",
    "~45 giây"
)

add_picture_fit(s4, os.path.join(ASSETS_DIR, "image2.jpeg"), 0.55, 1.40, 3.85, 2.85, add_frame=True)
add_textbox(s4, 0.55, 4.30, 3.85, 0.3, "Môi trường phòng kín thực nghiệm", font_size=10.5, italic=True, color=MUTED, align=PP_ALIGN.CENTER)

add_picture_fit(s4, os.path.join(ASSETS_DIR, "image4.png"), 4.65, 1.40, 4.0, 2.85, add_frame=True)
add_textbox(s4, 4.65, 4.30, 4.0, 0.3, "Sơ đồ hình học lắp đặt Radar", font_size=10.5, italic=True, color=MUTED, align=PP_ALIGN.CENTER)

add_rect(s4, 8.95, 1.40, 3.83, 5.30, CARD_BG, BORDER, 1.2, rounded=True)
add_textbox(s4, 9.15, 1.58, 3.45, 0.4, "THÔNG SỐ THU THẬP", font_size=13, bold=True, color=TEAL)
add_bullets(s4, 9.10, 2.05, 3.55, 4.5, [
    ("Cảm biến: ", "Novelda X4-XM03 (IR-UWB)"),
    ("Tốc độ lấy mẫu: ", "20 khung hình/giây (20 fps)"),
    ("Độ phân giải cự ly: ", "903 range bins (~6.43 mm/bin)"),
    ("Phạm vi khảo sát: ", "0.2 m – 6.0 m"),
    ("Vị trí lắp đặt: ", "Cao 1.8 m, nghiêng xuống 15°"),
    ("Góc bao phủ: ", "120° trong 1 phòng kín cố định")
], font_size=13, space_after=10)

add_rect(s4, 0.55, 4.80, 8.10, 1.90, LIGHT_BLUE, BLUE, 1.0, rounded=True)
add_textbox(s4, 0.78, 4.95, 7.65, 0.35, "LƯU Ý PHẠM VI THỰC NGHIỆM", font_size=12, bold=True, color=BLUE)
add_textbox(s4, 0.78, 5.32, 7.65, 1.25,
            "Lắp cao 1.8 m, nghiêng 15° giúp chùm sóng hướng vào vùng thân trên/lồng ngực và giảm che khuất hoàn toàn. "
            "Dữ liệu hiện thu trong một phòng duy nhất; không khẳng định tổng quát hóa sang phòng mới khi chưa có tập test độc lập.",
            font_size=13, color=DARK)


# ==============================================================================
# SLIDE 5: BỘ DỮ LIỆU THỰC NGHIỆM
# ==============================================================================
s5 = setup_content_slide(
    "Phần 1  •  Bộ dữ liệu thực nghiệm",
    "Bộ Dữ Liệu Thực Nghiệm: 25 Tệp Đo Độc Lập / 1.951 Mẫu Cửa Sổ",
    "Slide 5 / 18",
    "Tổng cộng em thu thập 25 tệp đo CSV độc lập cho 6 lớp từ 0 đến 5 người, sau cắt cửa sổ trượt thu được chính xác 1.951 mẫu cửa sổ.\n"
    "Bộ dữ liệu mất cân bằng rõ rệt: Lớp 0 có 182 mẫu trong khi Lớp 5 có 556 mẫu (gấp khoảng 3 lần). "
    "Do đó em dùng trọng số cân bằng lớp (căn bậc hai nghịch đảo tần suất) trong hàm mất mát và báo cáo song song cả Macro F1 và Weighted F1.",
    "~50 giây"
)

add_table_styled(
    s5, 0.55, 1.40, 12.23, 3.85,
    ["Lớp nhãn", "Số file đo", "Số mẫu cửa sổ", "Tỷ lệ (%)", "Kịch bản thu thập thực nghiệm"],
    [
        ["Lớp 0 (0 người)", "3", "182", "9.3%", "Phòng trống — đo nền tĩnh tường, bàn ghế (chống báo giả)"],
        ["Lớp 1 (1 người)", "3", "193", "9.9%", "1 người đứng yên hoặc di chuyển nhẹ ở cự ly 1.5 m – 4.5 m"],
        ["Lớp 2 (2 người)", "4", "288", "14.8%", "2 người đứng cạnh nhau / đan xen, bắt đầu tán xạ chéo nhẹ"],
        ["Lớp 3 (3 người)", "4", "304", "15.6%", "3 người phân bố tự do / đứng cụm, xuất hiện che khuất một phần"],
        ["Lớp 4 (4 người)", "5", "428", "21.9%", "4 người đứng cụm hoặc di chuyển tự do, che chắn mục tiêu rõ rệt"],
        ["Lớp 5 (5 người)", "6", "556", "28.5%", "5 người phân bố tự do, mật độ dày, che khuất & giao thoa mạnh"],
        ["TỔNG CỘNG", "25 files", "1.951 mẫu", "100%", "Đánh giá 5-Fold StratifiedGroupKFold theo 25 file đo (seed 42)"]
    ],
    col_widths=[2.0, 1.2, 1.5, 1.2, 6.33], font_size=12
)

add_rect(s5, 0.55, 5.50, 12.23, 1.25, LIGHT_AMBER, AMBER, 1.2, rounded=True)
add_textbox(s5, 0.80, 5.62, 11.7, 0.35, "XỬ LÝ MẤT CÂN BẰNG LỚP & HẠN CHẾ GHI NHẬN", font_size=12, bold=True, color=AMBER)
add_textbox(s5, 0.80, 5.96, 11.7, 0.65,
            "Lớp 5 (556 mẫu) nhiều gấp ~3.05 lần Lớp 0 (182 mẫu) → dùng trọng số √(Inverse Frequency). "
            "Lưu ý: không ghi nhận danh tính người trùng lặp giữa 25 file đo nên chưa chứng minh được tổng quát hóa theo người mới.",
            font_size=13, color=DARK)


# ==============================================================================
# SLIDE 6: KIẾN TRÚC TỔNG THỂ HỆ THỐNG
# ==============================================================================
s6 = setup_content_slide(
    "Phần 1  •  Tổng quan hệ thống",
    "Sơ Đồ Luồng Xử Lý Tổng Thể Hệ Thống (Plain Argmax)",
    "Slide 6 / 18",
    "Hệ thống đi qua 5 bước khép kín: Thu tín hiệu Novelda X4-XM03, Lọc nhiễu nền ERA (α = 0.08), Cắt cửa sổ trượt & chuẩn hóa Z-Score thành tensor [B, 1, 40, 903], "
    "Trích xuất đặc trưng bằng MediumRadarResNet tích hợp Asymmetric Radar-CBAM, và quyết định nhãn cuối cùng trực tiếp bằng plain argmax trên phân phối Softmax.\n"
    "Cả quá trình huấn luyện ngoại tuyến và phần mềm suy luận đều dùng chung một công thức StreamingMTIFilter (α = 0.08), không thêm hậu xử lý ngưỡng.",
    "~50 giây"
)

add_picture_fit(s6, os.path.join(ASSETS_DIR, "image6.png"), 0.55, 1.38, 12.23, 3.85, add_frame=True)

steps_s6 = [
    ("1. Thu dữ liệu", "20 fps | 903 bins"),
    ("2. Lọc ERA", "α = 0.08 (1:1)"),
    ("3. Cửa sổ & Z-Score", "[B, 1, 40, 903]"),
    ("4. RadarResNet", "914.894 params"),
    ("5. Quyết định", "Plain Argmax")
]
for i, (t1, t2) in enumerate(steps_s6):
    x = 0.55 + i * 2.50
    add_rect(s6, x, 5.45, 2.25, 1.25, CARD_BG, TEAL if i in (1, 3, 4) else NAVY, 1.5, rounded=True)
    add_textbox(s6, x + 0.08, 5.58, 2.09, 0.45, t1, font_size=12.5, bold=True, color=NAVY, align=PP_ALIGN.CENTER)
    add_textbox(s6, x + 0.08, 6.08, 2.09, 0.45, t2, font_size=11.5, color=TEAL, bold=True, align=PP_ALIGN.CENTER)
    if i < 4:
        add_textbox(s6, x + 2.25, 5.82, 0.25, 0.4, "→", font_size=16, bold=True, color=MUTED, align=PP_ALIGN.CENTER)


# ==============================================================================
# SLIDE 7: LỌC NHIỄU NỀN ERA
# ==============================================================================
s7 = setup_content_slide(
    "Phần 2  •  Xử lý tín hiệu & Tiền xử lý",
    "Giải Pháp 1: Khử Nhiễu Nền Tĩnh Thích Nghi ERA (MTI Filter)",
    "Slide 7 / 18",
    "Để loại bỏ nhiễu phản xạ tĩnh từ tường và nội thất, em dùng bộ lọc trung bình trượt hàm mũ ERA theo nguyên tắc: KHỬ NHIỄU TRƯỚC trên toàn tệp liên tục, CẮT CỬA SỔ SAU.\n"
    "Với α = 0.08, nền tĩnh B_k giữ 92% nền cũ và cập nhật 8% khung mới. Khi lấy R_k trừ B_k, các dải phản xạ đứng yên bị triệt tiêu, làm nổi bật vệt dao động của người như trên hình bên phải.",
    "~50 giây"
)

add_rect(s7, 0.55, 1.40, 5.55, 2.35, LIGHT_BLUE, BLUE, 1.3, rounded=True)
add_textbox(s7, 0.78, 1.52, 5.1, 0.35, "CÔNG THỨC BỘ LỌC ERA (ĐỒNG BỘ 1:1 TRONG CODE)", font_size=11.5, bold=True, color=BLUE)
add_textbox(s7, 0.78, 1.95, 5.1, 0.95,
            "Bₖ(t) = (1 − α) · Bₖ₋₁(t) + α · Rₖ(t)\n"
            "Yₖ(t) = Rₖ(t) − Bₖ(t)      với  α = 0.08",
            font_size=17, bold=True, color=NAVY)
add_textbox(s7, 0.78, 3.05, 5.1, 0.6,
            "Rₖ(t): Phản xạ thô tại khung k  |  Bₖ(t): Nền tĩnh ước lượng\n"
            "Giữ 92% nền tĩnh cũ, cập nhật 8% khung mới → bảo toàn nhịp thở.",
            font_size=11.5, color=MUTED)

add_rect(s7, 0.55, 3.98, 5.55, 2.75, CARD_BG, BORDER, 1.2, rounded=True)
add_textbox(s7, 0.78, 4.10, 5.1, 0.35, "NGUYÊN TẮC VÀNG TRONG PIPELINE", font_size=12, bold=True, color=TEAL)
add_bullets(s7, 0.72, 4.50, 5.2, 2.1, [
    ("Khử nhiễu TRƯỚC, cắt cửa sổ SAU: ", "Tránh quá độ khởi tạo nền lặp lại ở đầu mỗi cửa sổ."),
    ("Triệt tiêu clutter tĩnh: ", "Loại phản xạ tường gạch, bàn ghế, giữ trọn dao động vi Doppler."),
    ("Độc lập theo từng tệp CSV: ", "Không rò rỉ trạng thái nền tĩnh giữa các phiên đo.")
], font_size=12.5, space_after=8)

add_picture_fit(s7, os.path.join(ASSETS_DIR, "image11.png"), 6.35, 1.40, 6.43, 4.95, add_frame=True)
add_textbox(s7, 6.35, 6.42, 6.43, 0.35, "Tín hiệu Radar IR-UWB trước và sau khi lọc nhiễu nền tĩnh ERA (α = 0.08)",
            font_size=10.5, italic=True, color=MUTED, align=PP_ALIGN.CENTER)


# ==============================================================================
# SLIDE 8: CẮT CỬA SỔ TRƯỢT & Z-SCORE
# ==============================================================================
s8 = setup_content_slide(
    "Phần 2  •  Xử lý tín hiệu & Tiền xử lý",
    "Giải Pháp 2: Cắt Cửa Sổ Trượt & Chuẩn Hóa Z-Score Độc Lập",
    "Slide 8 / 18",
    "Sau khử nhiễu, chuỗi tín hiệu được cắt thành các cửa sổ trượt dài 40 khung hình (2.0 giây ở 20 fps), bước trượt 20 khung hình (chồng lấp 50%), thu được 1.951 mẫu.\n"
    "Mỗi ma trận cửa sổ 40×903 được chuẩn hóa Z-Score độc lập về kỳ vọng 0 và độ lệch chuẩn 1 để giảm sự phụ thuộc biên độ do suy hao 1/r^4, tạo tensor đầu vào [Batch, 1, 40, 903].",
    "~45 giây"
)

add_rect(s8, 0.55, 1.40, 5.55, 2.40, LIGHT_TEAL, TEAL, 1.3, rounded=True)
add_textbox(s8, 0.78, 1.52, 5.1, 0.35, "CHUẨN HÓA Z-SCORE ĐỘC LẬP TỪNG CỬA SỔ", font_size=11.5, bold=True, color=TEAL)
add_textbox(s8, 0.78, 1.98, 5.1, 0.75, "X_norm  =  (X − μ) / (σ + 10⁻⁶)", font_size=19, bold=True, color=NAVY)
add_textbox(s8, 0.78, 2.85, 5.1, 0.85,
            "Đưa phân phối mỗi cửa sổ 40×903 về μ = 0, σ = 1.\n"
            "Giảm phụ thuộc biên độ phát & suy hao 1/r⁴, ổn định gradient khi huấn luyện.",
            font_size=12, color=DARK)

add_rect(s8, 0.55, 4.02, 5.55, 2.70, CARD_BG, BORDER, 1.2, rounded=True)
add_textbox(s8, 0.78, 4.14, 5.1, 0.35, "THÔNG SỐ CỬA SỔ & TENSOR ĐẦU VÀO", font_size=12, bold=True, color=NAVY)
add_bullets(s8, 0.72, 4.55, 5.2, 2.1, [
    ("Độ dài cửa sổ: ", "N = 40 frames (2.0 giây ở 20 fps)."),
    ("Bước trượt (Stride): ", "20 frames (chồng lấp 50%) → 1.951 mẫu sạch."),
    ("Tensor 4 chiều: ", "[Batch_size, 1, 40, 903] (Range-SlowTime Matrix).")
], font_size=12.5, space_after=8)

add_picture_fit(s8, os.path.join(ASSETS_DIR, "image12.png"), 6.35, 1.40, 6.43, 4.95, add_frame=True)
add_textbox(s8, 6.35, 6.42, 6.43, 0.35, "Ma trận Range-Time trước và sau khi chuẩn hóa Z-Score độc lập",
            font_size=10.5, italic=True, color=MUTED, align=PP_ALIGN.CENTER)


# ==============================================================================
# SLIDE 9: KIẾN TRÚC MẠNG MEDIUMRADARRESNET
# ==============================================================================
s9 = setup_content_slide(
    "Phần 2  •  Kiến trúc mô hình học sâu",
    "Kiến Trúc Mạng MediumRadarResNet (914.894 Tham Số)",
    "Slide 9 / 18",
    "Kiến trúc MediumRadarResNet được thiết kế chuyên biệt cho đầu vào dẹt 40×903.\n"
    "Tầng Stem dùng kernel chữ nhật bất đối xứng 3×7 (padding 1,3) kèm MaxPool 2×2 đưa kích thước về 20×451×32.\n"
    "Tiếp theo là 4 khối ResBlock mở rộng kênh 32 → 64 → 128 → 128; hai khối đầu nén MaxPool 2×2 về 5×112×128, còn hai khối sau dùng Identity shortcut giữ nguyên kích thước không gian để không mất độ phân giải thời gian.\n"
    "Đầu phân loại nén bằng AdaptiveAvgPool2d(1×1) qua Linear 128→64→6 kèm Dropout 0.3. Tổng số tham số đúng 914.894.",
    "~60 giây"
)

add_picture_fit(s9, os.path.join(ASSETS_DIR, "image13.jpeg"), 0.55, 1.32, 12.23, 3.85, add_frame=True)

highlights_s9 = [
    ("Stem Bất đối xứng 3×7", "Tương thích ma trận dẹt 40×903, bao quát tốt trục cự ly dài.", BLUE),
    ("4 ResBlocks (9 lớp Conv)", "Kênh 32 → 64 → 128 → 128; giữ nguyên 5×112 ở Stage 3–4.", TEAL),
    ("Gọn nhẹ: 914.894 params", "Dưới 1 triệu tham số (~3.6 MB), hạn chế bùng nổ tham số.", AMBER)
]
for i, (h, d, c) in enumerate(highlights_s9):
    x = 0.55 + i * 4.18
    add_rect(s9, x, 5.38, 3.88, 1.38, CARD_BG, c, 1.4, rounded=True)
    add_textbox(s9, x + 0.16, 5.48, 3.56, 0.38, h, font_size=13.5, bold=True, color=c)
    add_textbox(s9, x + 0.16, 5.88, 3.56, 0.80, d, font_size=12.5, color=DARK)


# ==============================================================================
# SLIDE 10: ASYMMETRIC RADAR-CBAM
# ==============================================================================
s10 = setup_content_slide(
    "Phần 2  •  Kiến trúc mô hình học sâu",
    "Cơ Chế Chú Ý Asymmetric Radar-CBAM Tích Hợp Trong 4 ResBlock",
    "Slide 10 / 18",
    "Trong mã nguồn model/cnn_model.py, khối Asymmetric Radar-CBAM được nhúng trực tiếp vào bên trong cả 4 khối ResBlock (sau Conv2+BN2, trước phép cộng shortcut).\n"
    "Khối gồm Channel Attention (kết hợp AvgPool và MaxPool qua Shared MLP với reduction = 4) nối tiếp với Spatial Attention dùng kernel bất đối xứng 3×7 (thay vì 7×7 chuẩn) để phù hợp chiều thời gian ngắn và chiều cự ly dài của ma trận radar.",
    "~50 giây"
)

add_rect(s10, 0.55, 1.45, 5.90, 3.65, LIGHT_BLUE, BLUE, 1.4, rounded=True)
add_textbox(s10, 0.80, 1.62, 5.4, 0.4, "1. CHANNEL ATTENTION MODULE (CAM)", font_size=14, bold=True, color=BLUE)
add_bullets(s10, 0.75, 2.12, 5.45, 2.8, [
    ("Trích xuất kép: ", "Kết hợp song song AdaptiveAvgPool2d(1) và AdaptiveMaxPool2d(1)."),
    ("Shared MLP: ", "Nén kênh theo tỷ lệ reduction = 4 → ReLU → khôi phục số kênh → Sigmoid."),
    ("Vai trò: ", "Tăng trọng số cho các kênh đặc trưng nhạy với năng lượng vi Doppler.")
], font_size=13, space_after=10)

add_rect(s10, 6.88, 1.45, 5.90, 3.65, LIGHT_TEAL, TEAL, 1.4, rounded=True)
add_textbox(s10, 7.13, 1.62, 5.4, 0.4, "2. ASYMMETRIC SPATIAL ATTENTION (SAM 3×7)", font_size=14, bold=True, color=TEAL)
add_bullets(s10, 7.08, 2.12, 5.45, 2.8, [
    ("Gộp trục kênh: ", "Nối bản đồ Mean và Max dọc chiều kênh → [B, 2, H, W]."),
    ("Cải tiến kernel 3×7: ", "Conv2d(2→1, kernel=(3,7), pad=(1,3)) tương thích tỷ lệ Range-Time."),
    ("Vai trò: ", "Tập trung vào vùng phản xạ người, giảm nhiễu biên ở feature map sâu.")
], font_size=13, space_after=10)

add_rect(s10, 0.55, 5.38, 12.23, 1.35, CARD_BG, NAVY, 1.4, rounded=True)
add_textbox(s10, 0.80, 5.50, 11.7, 0.35, "LUỒNG DỮ LIỆU BÊN TRONG MỖI RESBLOCK (TÍCH HỢP XUYÊN SUỐT CẢ 4 STAGE)", font_size=12, bold=True, color=NAVY)
add_textbox(s10, 0.80, 5.92, 11.7, 0.65,
            "x  →  Conv 3×3 + BN + ReLU  →  Conv 3×3 + BN  →  [Asymmetric Radar-CBAM]  →  (+) Shortcut(x)  →  ReLU  →  (MaxPool)",
            font_size=15, bold=True, color=BLUE, align=PP_ALIGN.CENTER)


# ==============================================================================
# SLIDE 11: CHIẾN LƯỢC HUẤN LUYỆN & CHỐNG DATA LEAKAGE
# ==============================================================================
s11 = setup_content_slide(
    "Phần 2  •  Chiến lược huấn luyện & Đánh giá",
    "Chống Rò Rỉ Dữ Liệu (5-Fold GroupKFold) & Siêu Tham Số",
    "Slide 11 / 18",
    "Vì cửa sổ trượt chồng lấp 50% (bước trượt 20/40 khung), nếu chia Train/Val ngẫu nhiên theo mẫu cửa sổ sẽ gây rò rỉ dữ liệu nghiêm trọng.\n"
    "Em áp dụng 5-Fold StratifiedGroupKFold (seed 42) nhóm chặt theo 25 tệp đo độc lập, đảm bảo mọi cửa sổ của cùng một tệp chỉ nằm ở Train hoặc Val.\n"
    "Mô hình được huấn luyện với OrdinalCrossEntropyLoss (làm mịn nhãn thứ tự center = 0.94, lân cận 0.03), trọng số cân bằng lớp căn bậc hai, AdamW (lr = 7e-4), CosineAnnealingLR, Batch = 32, Early Stopping patience = 35.",
    "~60 giây"
)

add_rect(s11, 0.55, 1.40, 6.0, 5.32, LIGHT_BLUE, BLUE, 1.4, rounded=True)
add_textbox(s11, 0.80, 1.56, 5.5, 0.4, "1. CHỐNG RÒ RỈ DỮ LIỆU THEO TỆP ĐO", font_size=13.5, bold=True, color=BLUE)
add_bullets(s11, 0.75, 2.08, 5.6, 4.4, [
    ("Vấn đề: ", "Cửa sổ trượt chồng lấp 50% → chia ngẫu nhiên theo mẫu sẽ gây trùng khung hình giữa Train & Val."),
    ("Giải pháp: ", "StratifiedGroupKFold (5-Fold, seed 42) nhóm theo 25 tệp đo độc lập (file_ids)."),
    ("Đánh giá Out-Of-Fold (OOF): ", "Mỗi mẫu trong 1.951 mẫu chỉ được dự đoán bởi mô hình chưa thấy tệp đo đó."),
    ("Minh bạch giới hạn: ", "Chưa có tập test độc lập ngoài 5-fold OOF; không chứng minh tổng quát hóa phòng mới.")
], font_size=12.8, space_after=10)

add_rect(s11, 6.78, 1.40, 6.0, 5.32, CARD_BG, TEAL, 1.4, rounded=True)
add_textbox(s11, 7.03, 1.56, 5.5, 0.4, "2. HÀM MẤT MÁT & SIÊU THAM SỐ HUẤN LUYỆN", font_size=13.5, bold=True, color=TEAL)
add_table_styled(
    s11, 7.00, 2.10, 5.55, 4.35,
    ["Thành phần", "Thiết lập trong mã nguồn"],
    [
        ["Hàm mất mát", "OrdinalCrossEntropyLoss (center = 0.94, lân cận = 0.03)"],
        ["Cân bằng lớp", "Trọng số √(Inverse Class Frequency)"],
        ["Bộ tối ưu", "AdamW (lr = 7×10⁻⁴, weight_decay = 10⁻⁴)"],
        ["Lịch học LR", "CosineAnnealingLR (η_min = 10⁻⁶)"],
        ["Batch / Early Stop", "Batch = 32  |  Max 100 epochs  |  Patience = 35"]
    ],
    col_widths=[1.95, 3.60], font_size=11.5
)


# ==============================================================================
# SLIDE 12: QUYẾT ĐỊNH DỰ ĐOÁN: PLAIN ARGMAX, KHÔNG DÙNG NGƯỠNG
# ==============================================================================
s12 = setup_content_slide(
    "Phần 2  •  Quy tắc quyết định minh bạch",
    "Quyết Định Dự Đoán: Argmax, Không Dùng Ngưỡng",
    "Slide 12 / 18",
    "Tại đầu ra của mô hình, quy tắc quyết định duy nhất trong toàn bộ hệ thống là plain argmax trực tiếp trên phân phối xác suất Softmax.\n"
    "Hệ thống không sử dụng bất kỳ ngưỡng hậu xử lý nào, không dùng ngưỡng tích lũy, không dùng ngưỡng cắt thứ tự và không dùng hệ số nhân lớp.\n"
    "Lý do thiết kế này là để đảm bảo tính minh bạch, dễ tái lập và tránh nguy cơ quá khớp trên tập kiểm định khi không có một tập test độc lập tách rời.",
    "~50 giây"
)

add_rect(s12, 0.55, 1.45, 12.23, 1.65, LIGHT_BLUE, BLUE, 1.5, rounded=True)
add_textbox(s12, 0.80, 1.62, 11.7, 0.38, "QUY TẮC QUYẾT ĐỊNH DUY NHẤT TRONG TOÀN HỆ THỐNG", font_size=13, bold=True, color=BLUE)
add_textbox(s12, 0.80, 2.08, 11.7, 0.85,
            "ŷ  =  argmax_{c ∈ {0, 1, 2, 3, 4, 5}}  P(y = c | X)       (từ đầu ra Softmax)",
            font_size=22, bold=True, color=NAVY, align=PP_ALIGN.CENTER)

add_rect(s12, 0.55, 3.40, 5.95, 3.30, CARD_BG, TEAL, 1.4, rounded=True)
add_textbox(s12, 0.80, 3.58, 5.45, 0.38, "NHỮNG GÌ KHÔNG ĐƯỢC SỬ DỤNG", font_size=13, bold=True, color=TEAL)
add_bullets(s12, 0.75, 4.08, 5.55, 2.45, [
    ("Không hiệu chuẩn ngưỡng hậu xử lý: ", "Không tinh chỉnh bất kỳ bộ ngưỡng nào sau Softmax."),
    ("Không dùng ngưỡng cắt hay tích lũy: ", "Không áp dụng tham số cắt rời rạc cho từng lớp."),
    ("Không dùng trọng số nhân lớp: ", "Giữ nguyên xác suất gốc từ mạng (và trung bình 5-fold khi chạy GUI).")
], font_size=13, space_after=10)

add_rect(s12, 6.83, 3.40, 5.95, 3.30, LIGHT_AMBER, AMBER, 1.4, rounded=True)
add_textbox(s12, 7.08, 3.58, 5.45, 0.38, "VÌ SAO CHỌN PLAIN ARGMAX?", font_size=13, bold=True, color=AMBER)
add_bullets(s12, 7.03, 4.08, 5.55, 2.45, [
    ("Tránh quá khớp tập kiểm định: ", "Vì không có tập test độc lập ngoài 5-fold OOF, việc tối ưu ngưỡng trên OOF dễ làm tăng ảo chỉ số."),
    ("Dễ tái lập & dễ bảo vệ: ", "Mọi con số đều truy xuất trực tiếp từ đầu ra mạng, không che giấu hạn chế."),
    ("Đơn giản khi triển khai: ", "Không phụ thuộc tệp cấu hình ngưỡng riêng theo từng phòng.")
], font_size=13, space_after=10)


# ==============================================================================
# SLIDE 13: KẾT QUẢ HUẤN LUYỆN
# ==============================================================================
s13 = setup_content_slide(
    "Phần 3  •  Kết quả thực nghiệm & Đánh giá",
    "Động Học Quá Trình Huấn Luyện & Khả Năng Hội Tụ",
    "Slide 13 / 18",
    "Trên đồ thị quá trình huấn luyện qua 45 epochs: bên trái, Train Loss giảm mượt từ 1.27 xuống 0.26, còn Val Loss đạt cực tiểu 0.7007 tại Epoch 10 rồi dao động mạnh về sau do overfitting trên 25 tệp đo — cơ chế lưu checkpoint tại Best Val Loss giữ lại trọng số tổng quát hóa tốt nhất ở Epoch 10.\n"
    "Bên phải, đường Val ±1 vượt 90% từ epoch 7 nhưng dao động 85–99% sau đó, thấp nhất khoảng 85% ở epoch 16.",
    "~50 giây"
)

add_picture_fit(s13, os.path.join(FIG_DIR, "duong_cong_huan_luyen.png"), 0.55, 1.32, 12.23, 3.95, add_frame=True)

add_rect(s13, 0.55, 5.45, 5.95, 1.30, LIGHT_BLUE, BLUE, 1.2, rounded=True)
add_textbox(s13, 0.78, 5.55, 5.5, 0.35, "HỘI TỤ LOSS & LƯU CHECKPOINT TỐI ƯU", font_size=12, bold=True, color=BLUE)
add_textbox(s13, 0.78, 5.90, 5.5, 0.78,
            "Best Val Loss = 0.7007 tại Epoch 10. Sau Epoch 10, Val Loss dao động mạnh do overfitting → giữ đúng trọng số tại Epoch 10.",
            font_size=12.5, color=DARK)

add_rect(s13, 6.83, 5.45, 5.95, 1.30, LIGHT_AMBER, AMBER, 1.2, rounded=True)
add_textbox(s13, 7.06, 5.55, 5.5, 0.35, "DIỄN BIẾN VAL DUNG SAI ±1 (CHỈ SỐ PHỤ)", font_size=12, bold=True, color=AMBER)
add_textbox(s13, 7.06, 5.90, 5.5, 0.78,
            "Val ±1 vượt 90% từ epoch 7 nhưng dao động 85–99% sau đó, thấp nhất khoảng 85% ở epoch 16.",
            font_size=12.5, color=DARK)


# ==============================================================================
# SLIDE 14: KẾT QUẢ TỔNG THỂ PLAIN ARGMAX OOF
# ==============================================================================
s14 = setup_content_slide(
    "Phần 3  •  Kết quả thực nghiệm & Đánh giá",
    "Kết Quả Tổng Thể Out-Of-Fold (1.951 Mẫu — Plain Argmax)",
    "Slide 14 / 18",
    "Đây là bảng kết quả chính thức duy nhất của hệ thống trên toàn bộ 1.951 mẫu OOF sử dụng plain argmax:\n"
    "Độ chính xác tuyệt đối Top-1 đạt 58.69% (1.145/1.951 mẫu) và sai số tuyệt đối trung bình MAE là 0.466 người.\n"
    "Độ chính xác dung sai ±1 đạt 95.44% (1.862/1.951 mẫu) — đây chỉ là chỉ số phụ đặc thù cho bài toán đếm có thứ tự, luôn phải đọc song song với Top-1 và MAE; lỗi nghiêm trọng từ 2 người trở lên chiếm 4.56% (89 mẫu). Macro F1 đạt 0.6181 và Weighted F1 đạt 0.5876.",
    "~55 giây"
)

add_table_styled(
    s14, 0.55, 1.38, 12.23, 1.55,
    ["Phương pháp dự đoán", "Top-1 Exact", "MAE (người)", "Dung sai ±1 (chỉ số phụ)", "Lỗi nghiêm trọng (≥ 2)", "Macro F1 / Weighted F1"],
    [
        ["Plain Argmax OOF (1.951 mẫu)", "58.69% (1.145/1.951)", "0.466", "95.44% (1.862/1.951)", "4.56% (89)", "0.6181 / 0.5876"]
    ],
    col_widths=[2.75, 2.05, 1.35, 2.15, 1.95, 1.98], font_size=11.5
)

add_table_styled(
    s14, 0.55, 3.15, 12.23, 2.45,
    ["Lớp (Số mẫu)", "0 người (182)", "1 người (193)", "2 người (288)", "3 người (304)", "4 người (428)", "5 người (556)"],
    [
        ["Precision", "0.8093", "0.7632", "0.5841", "0.5088", "0.3904", "0.6746"],
        ["Recall",    "0.8626", "0.7513", "0.6389", "0.3816", "0.4743", "0.6115"],
        ["F1-Score",  "0.8351", "0.7572", "0.6103", "0.4361", "0.4283", "0.6415"]
    ],
    col_widths=[1.83, 1.73, 1.73, 1.73, 1.73, 1.73, 1.75], font_size=11.5
)

add_rect(s14, 0.55, 5.82, 12.23, 1.00, LIGHT_AMBER, AMBER, 1.2, rounded=True)
add_textbox(s14, 0.78, 5.92, 11.8, 0.82,
            "Lưu ý diễn giải chỉ số: Dung sai ±1 (95.44%) là chỉ số phụ cho bài toán đếm thứ tự — KHÔNG phải chuẩn phân loại và không bao giờ báo cáo tách rời Top-1 (58.69%) và MAE (0.466). Sai số ±1 chấp nhận được cho HVAC/năng lượng, KHÔNG phù hợp cho an toàn hay sơ tán.",
            font_size=12, bold=True, color=DARK)


# ==============================================================================
# SLIDE 15: MA TRẬN NHẦM LẪN PLAIN ARGMAX OOF
# ==============================================================================
s15 = setup_content_slide(
    "Phần 3  •  Kết quả thực nghiệm & Đánh giá",
    "Ma Trận Nhầm Lẫn Out-Of-Fold (Plain Argmax — 1.951 Mẫu)",
    "Slide 15 / 18",
    "Trên slide là ma trận nhầm lẫn chính thức của plain argmax trên toàn bộ 1.951 mẫu OOF với đường chéo chính lần lượt là 157, 145, 184, 116, 203 và 340.\n"
    "Phòng trống đạt Recall 86.3% và 1 người đạt 75.1%. Phần lớn sai số tập trung ở các lớp lân cận ±1 người: ví dụ lớp 4 người thường nhầm sang 5 người (34.6%) hoặc 3 người (11.2%), còn lớp 5 người hay nhầm sang 4 người (36.0%).\n"
    "Các lỗi nghiêm trọng lệch từ 2 người trở lên chiếm 4.56% (89/1.951 mẫu), trong đó phòng trống không bị dự đoán thành 3–5 người (0/182 mẫu).",
    "~60 giây"
)

add_picture_fit(s15, os.path.join(FIG_DIR, "ma_tran_nham_lan_tuyet_doi.png"), 0.55, 1.32, 6.45, 5.45, add_frame=True)

add_rect(s15, 7.25, 1.35, 5.53, 5.40, CARD_BG, BORDER, 1.2, rounded=True)
add_textbox(s15, 7.48, 1.52, 5.1, 0.4, "PHÂN TÍCH MA TRẬN ARGMAX OOF", font_size=13.5, bold=True, color=NAVY)
add_bullets(s15, 7.42, 2.02, 5.2, 3.65, [
    ("Đường chéo chính (Top-1 = 58.69%): ", "0 người 86.3% (157), 1 người 75.1% (145), 2 người 63.9% (184), 3 người 38.2% (116), 4 người 47.4% (203), 5 người 61.2% (340)."),
    ("Nhầm lẫn chủ yếu ở lớp kề ±1: ", "Lớp 3 nhầm sang 2 (23.4%) & 4 (34.2%); Lớp 4 nhầm sang 5 (34.6%); Lớp 5 nhầm sang 4 (36.0%)."),
    ("Lỗi nghiêm trọng ≥ 2 người: ", "89/1.951 mẫu (4.56%). Lớp 0 không bị nhầm thành 3–5 người (0/182); Lớp 5 có 1 mẫu nhầm sang 1 người (0.2%).")
], font_size=12.5, space_after=10)

add_rect(s15, 7.45, 5.75, 5.13, 0.82, LIGHT_BLUE, BLUE, 1.0, rounded=True)
add_textbox(s15, 7.60, 5.86, 4.85, 0.62,
            "→ Phân bố sai số phản ánh đúng bản chất vật lý: khó tách ranh giới khi mật độ tăng (3–5 người).",
            font_size=12, bold=True, color=BLUE)


# ==============================================================================
# SLIDE 16: PHÂN TÍCH PRECISION, RECALL & F1-SCORE (PLAIN ARGMAX)
# ==============================================================================
s16 = setup_content_slide(
    "Phần 3  •  Kết quả thực nghiệm & Đánh giá",
    "Phân Tích Precision, Recall & F1-Score Theo Lớp (Plain Argmax)",
    "Slide 16 / 18",
    "Đồ thị Precision, Recall và F1-Score của plain argmax bộc lộ rõ điểm mạnh và điểm yếu của cảm biến radar đơn kênh:\n"
    "Lớp 0 và Lớp 1 đạt hiệu năng tốt nhất (F1 lần lượt 83.5% và 75.7%) nhờ bộ lọc ERA khử sạch nền tĩnh và ít bị che khuất.\n"
    "Ngược lại, Lớp 3 và Lớp 4 yếu rõ rệt (F1 chỉ 43.6% và 42.8%). Nguyên nhân vật lý là radar chỉ đo được chiều cự ly mà không có góc tới AoA, dẫn đến che khuất thân thể (body shadowing) và giao thoa đa đường khi 3–4 người đứng gần nhau.",
    "~55 giây"
)

add_picture_fit(s16, os.path.join(FIG_DIR, "bang_chi_so_danh_gia.png"), 0.55, 1.32, 12.23, 3.85, add_frame=True)

add_rect(s16, 0.55, 5.35, 3.88, 1.40, LIGHT_TEAL, TEAL, 1.2, rounded=True)
add_textbox(s16, 0.72, 5.45, 3.54, 0.35, "NHÓM ÍT NGƯỜI MẠNH (LỚP 0–1)", font_size=12, bold=True, color=TEAL)
add_textbox(s16, 0.72, 5.82, 3.54, 0.85,
            "Lớp 0: F1 83.5% (P 80.9%, R 86.3%).\nLớp 1: F1 75.7% (P 76.3%, R 75.1%).\nÍt che khuất, nền tĩnh sạch nhờ ERA.",
            font_size=11.8, color=DARK)

add_rect(s16, 4.73, 5.35, 4.25, 1.40, LIGHT_AMBER, AMBER, 1.2, rounded=True)
add_textbox(s16, 4.90, 5.45, 3.90, 0.35, "ĐIỂM YẾU LỚP 3–4 (F1 ~43%)", font_size=12, bold=True, color=AMBER)
add_textbox(s16, 4.90, 5.82, 3.90, 0.85,
            "Lớp 3 (F1 43.6%, R 38.2%) & Lớp 4 (F1 42.8%, P 39.0%) yếu do không có góc tới AoA + body shadowing & multipath.",
            font_size=11.8, color=DARK)

add_rect(s16, 9.28, 5.35, 3.50, 1.40, LIGHT_BLUE, BLUE, 1.2, rounded=True)
add_textbox(s16, 9.45, 5.45, 3.16, 0.35, "LỚP 5 & TRUNG BÌNH", font_size=12, bold=True, color=BLUE)
add_textbox(s16, 9.45, 5.82, 3.16, 0.85,
            "Lớp 5: F1 64.2% (P 67.5%, R 61.2%).\nMacro F1: 61.8% | Weighted F1: 58.8%.",
            font_size=11.8, color=DARK)


# ==============================================================================
# SLIDE 17: ĐÁNH GIÁ TỔNG THỂ & PHẠM VI ỨNG DỤNG
# ==============================================================================
s17 = setup_content_slide(
    "Phần 3  •  Tổng kết & Phạm vi ứng dụng",
    "Đánh Giá Tổng Thể & Phạm Vi Ứng Dụng Phù Hợp",
    "Slide 17 / 18",
    "Tổng kết lại, hệ thống hoàn thiện chuỗi xử lý khép kín đáng tin cậy, dễ tái lập với plain argmax: Top-1 đạt 58.69%, MAE 0.466 người và dung sai ±1 (chỉ số phụ) đạt 95.44% với 914.894 tham số, được thiết kế cho thời gian thực (lấy mẫu radar 20 fps) và không thu hình ảnh hay danh tính.\n"
    "Về phạm vi ứng dụng: sai số ±1 người chấp nhận được cho bài toán tiết kiệm năng lượng như điều khiển HVAC và chiếu sáng thông minh, nhưng KHÔNG phù hợp cho các hệ thống đòi hỏi độ chính xác tuyệt đối như an toàn hay sơ tán khẩn cấp.",
    "~50 giây"
)

pillars = [
    ("58.69% / 0.466", "TOP-1 & MAE (ARGMAX)", "Kết quả OOF minh bạch trên 1.951 mẫu; ±1 (95.44%) là chỉ số phụ, lỗi ≥ 2 chiếm 4.56%.", TEAL),
    ("914.894", "THIẾT KẾ CHO THỜI GIAN THỰC", "Mô hình gọn (< 1M params), thiết kế cho luồng lấy mẫu 20 fps (chưa đo độ trễ phần cứng).", BLUE),
    ("KHÔNG CAMERA", "KHÔNG THU HÌNH ẢNH / DANH TÍNH", "Hoạt động trong bóng tối, xuyên vật cản mỏng, không cần mang thiết bị phát sóng.", NAVY)
]
for i, (num, head, desc, c) in enumerate(pillars):
    x = 0.55 + i * 4.18
    add_rect(s17, x, 1.45, 3.88, 2.75, CARD_BG, c, 1.5, rounded=True)
    add_textbox(s17, x + 0.12, 1.62, 3.64, 0.72, num, font_size=26 if len(num) > 8 else 32, bold=True, color=c, align=PP_ALIGN.CENTER)
    add_textbox(s17, x + 0.12, 2.42, 3.64, 0.42, head, font_size=12.2, bold=True, color=NAVY, align=PP_ALIGN.CENTER)
    add_textbox(s17, x + 0.18, 2.90, 3.52, 1.15, desc, font_size=12.2, color=DARK, align=PP_ALIGN.CENTER)

add_rect(s17, 0.55, 4.50, 12.23, 2.25, LIGHT_BLUE, BLUE, 1.2, rounded=True)
add_textbox(s17, 0.80, 4.65, 11.7, 0.38, "PHẠM VI ỨNG DỤNG PHÙ HỢP & GIỚI HẠN AN TOÀN", font_size=13, bold=True, color=BLUE)
add_bullets(s17, 0.75, 5.10, 11.8, 1.55, [
    ("Phù hợp — Điều hòa HVAC & Chiếu sáng thông minh: ", "Công suất lạnh cho 3 và 4 người tương đương nhau nên sai số ±1 chấp nhận được cho bài toán tối ưu năng lượng."),
    ("Phù hợp — Không gian cần kín đáo: ", "Không thu hình ảnh hay danh tính nên thích hợp cho phòng nghỉ, văn phòng, buồng bệnh."),
    ("CHƯA phù hợp — An toàn / Sơ tán khẩn cấp: ", "Top-1 mới đạt 58.69% và còn 4.56% lỗi ≥ 2 người; không dùng làm căn cứ duy nhất cho bài toán an toàn sinh mạng.")
], font_size=12.8, space_after=8)


# ==============================================================================
# SLIDE 18: HƯỚNG PHÁT TRIỂN TIẾP THEO & LỜI CẢM ƠN
# ==============================================================================
s18 = setup_content_slide(
    "Phần 3  •  Hướng phát triển & Kết thúc",
    "Hướng Phát Triển Tiếp Theo (Khắc Phục Các Hạn Chế Hiện Tại)",
    "Slide 18 / 18",
    "Các hướng phát triển tiếp theo tập trung giải quyết trực tiếp 4 hạn chế đã chỉ ra:\n"
    "Thứ nhất, nâng cấp sang radar mảng MIMO (3Tx×4Rx) để bổ sung góc tới AoA, khắc phục điểm yếu lớp 3–4 người do che khuất.\n"
    "Thứ hai, thu thập tập kiểm thử độc lập ở nhiều phòng khác nhau và ghi nhận rõ danh tính tình nguyện viên để kiểm chứng tổng quát hóa theo phòng và theo người.\n"
    "Thứ ba, đo đạc thực tế độ trễ suy luận (ms/frame) trên CPU/biên và lượng tử hóa INT8/ONNX.\n"
    "Thứ tư, thử nghiệm bộ lọc theo dõi chuỗi thời gian (Kalman/HMM) trên dữ liệu luồng dài.\n"
    "Em xin chân thành cảm ơn các thầy cô trong Hội đồng đã lắng nghe và rất mong nhận được góp ý ạ!",
    "~50 giây"
)

future_items = [
    ("01  •  Bổ sung góc tới với ăng-ten MIMO (AoA)",
     "Nâng cấp mảng 3Tx×4Rx → không gian 3D (Cự ly – Góc – Thời gian) để giải quyết điểm yếu F1 ~43% ở lớp 3–4 người.", BLUE),
    ("02  •  Tập test độc lập & Ghi nhận danh tính mẫu",
     "Thu dữ liệu tại nhiều phòng mới với người mới (có log mã người) để kiểm chứng khách quan khả năng tổng quát hóa.", TEAL),
    ("03  •  Đo độ trễ suy luận & Tối ưu Edge AI",
     "Benchmark thời gian suy luận thực tế (ms/frame), sau đó nén INT8 / ONNX để triển khai trên phần cứng biên.", AMBER),
    ("04  •  Mô hình chuỗi thời gian dài hơn",
     "Kết hợp theo dõi chuỗi liên tục (Kalman / HMM hoặc Transformer) để làm mượt dao động giữa các cửa sổ kế tiếp.", NAVY)
]

for idx, (head, desc, c) in enumerate(future_items):
    row = idx // 2
    col = idx % 2
    x = 0.55 + col * 6.26
    y = 1.40 + row * 2.15
    add_rect(s18, x, y, 5.96, 1.90, CARD_BG, c, 1.4, rounded=True)
    add_textbox(s18, x + 0.22, y + 0.18, 5.52, 0.42, head, font_size=14, bold=True, color=c)
    add_textbox(s18, x + 0.22, y + 0.68, 5.52, 1.05, desc, font_size=13, color=DARK)

add_rect(s18, 0.55, 5.82, 12.23, 0.95, NAVY, rounded=True)
add_textbox(s18, 0.80, 5.94, 11.7, 0.72,
            "TRÂN TRỌNG CẢM ƠN HỘI ĐỒNG ĐÃ LẮNG NGHE!   •   Q & A",
            font_size=20, bold=True, color=WHITE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)


# ==============================================================================
# BACKUP SLIDE 1 (SLIDE 19): HẠN CHẾ & HƯỚNG KHẮC PHỤC
# ==============================================================================
sb1 = setup_content_slide(
    "Phụ lục Q&A  •  Backup Slide 1",
    "Hạn Chế Hiện Tại & Hướng Khắc Phục Minh Bạch",
    "BACKUP 1",
    "[Mở khi Hội đồng hỏi về điểm yếu, độ tin cậy hoặc tính tổng quát hóa của đồ án]\n"
    "Thưa thầy/cô, em xin trình bày thẳng thắn 4 hạn chế hiện tại: thứ nhất, lớp 3–4 người yếu (F1 0.44 / 0.43) do radar chỉ có cự ly mà không có góc tới AoA; "
    "thứ hai, chưa có tập test độc lập ngoài 5-fold OOF nên chưa kết luận cho phòng mới; "
    "thứ ba, chưa ghi nhận trùng lặp người giữa 25 file đo nên chưa chứng minh được tổng quát hóa theo người; "
    "và thứ tư, chưa đo độ trễ suy luận thực tế trên phần cứng.",
    "Q&A Dự phòng"
)

add_rect(sb1, 0.55, 1.40, 12.23, 5.35, CARD_BG, AMBER, 1.5, rounded=True)
add_textbox(sb1, 0.80, 1.58, 11.7, 0.42, "4 HẠN CHẾ CỐT LÕI CẦN GHI NHẬN THẲNG THẮN", font_size=14, bold=True, color=AMBER)
add_bullets(sb1, 0.78, 2.12, 11.75, 4.45, [
    ("1. Lớp 3–4 người yếu (Argmax F1 = 0.4361 / 0.4283): ",
     "Radar đơn kênh chỉ thu cự ly (không có góc tới AoA), nên khi 3–4 người đứng cụm dễ bị che khuất thân thể (body shadowing) và tán xạ đa đường → Hướng khắc phục: nâng cấp mảng MIMO."),
    ("2. Không có tập kiểm thử (held-out test set) độc lập: ",
     "Toàn bộ 1.951 cửa sổ nằm trong đánh giá 5-fold OOF trên cùng một phòng kín → Không khẳng định hiệu năng cho phòng mới hay môi trường mới."),
    ("3. Chưa ghi nhận trùng lặp người giữa 25 tệp đo: ",
     "Trong quá trình thu thập không gắn mã định danh người tham gia theo từng tệp → Chưa thể chứng minh khả năng tổng quát hóa theo người (person-level generalisation)."),
    ("4. Chưa đo đạc thực nghiệm độ trễ suy luận (inference latency): ",
     "Pipeline được thiết kế cho thời gian thực (tốc độ lấy mẫu radar 20 fps), nhưng chưa có số liệu đo thời gian suy luận thực tế (ms/frame) trên CPU hay thiết bị biên.")
], font_size=13.5, space_after=14)


# ==============================================================================
# BACKUP SLIDE 2 (SLIDE 20): BEST SINGLE FOLD MODEL (KHÔNG PHẢI KẾT QUẢ CHÍNH)
# ==============================================================================
sb2 = setup_content_slide(
    "Phụ lục Q&A  •  Backup Slide 2",
    "Best Single Fold Model — KHÔNG PHẢI KẾT QUẢ CHÍNH",
    "BACKUP 2",
    "[Chỉ mở khi Hội đồng hỏi về ma trận của mô hình đơn lẻ tốt nhất hoặc so sánh với OOF Argmax]\n"
    "Thưa thầy/cô, ma trận này là kết quả của mô hình đơn lẻ tốt nhất (Best single fold model: Top-1 64.33%, dung sai ±1 là 92.47%), "
    "KHÔNG phải kết quả chính thức của đề tài vì chỉ phản ánh một mô hình đơn lẻ. Kết quả chính thức đáng tin cậy nhất luôn là 5-Fold OOF Plain Argmax (Top-1 58.69%, MAE 0.466, ±1 95.44%).",
    "Q&A Dự phòng"
)

add_picture_fit(sb2, os.path.join(FIG_DIR, "confusion_matrix_best_single.png"), 0.55, 1.35, 6.20, 5.35, add_frame=True)

add_rect(sb2, 7.00, 1.35, 5.78, 2.55, LIGHT_AMBER, AMBER, 1.3, rounded=True)
add_textbox(sb2, 7.22, 1.48, 5.35, 0.35, "SO SÁNH MINH BẠCH (CHỈ DÙNG ARGMAX)", font_size=12.5, bold=True, color=AMBER)
add_table_styled(
    sb2, 7.20, 1.92, 5.38, 1.80,
    ["Ngữ cảnh đánh giá", "Top-1", "±1 (phụ)"],
    [
        ["OOF Plain Argmax (KẾT QUẢ CHÍNH)", "58.69%", "95.44%"],
        ["Best single fold model (KHÔNG PHẢI CHÍNH)", "64.33%", "92.47%"]
    ],
    col_widths=[3.28, 1.05, 1.05], font_size=11
)

add_rect(sb2, 7.00, 4.15, 5.78, 2.55, CARD_BG, TEAL, 1.3, rounded=True)
add_textbox(sb2, 7.22, 4.28, 5.35, 0.35, "SUY LUẬN PHẦN MỀM REALTIME (LIVE GUI)", font_size=12.5, bold=True, color=TEAL)
add_bullets(sb2, 7.18, 4.72, 5.45, 1.9, [
    ("Ensemble 5-Fold: ", "live_counting_gui.py nạp 5 trọng số fold_1..5.pth và tính trung bình xác suất Softmax."),
    ("Plain Argmax: ", "Chọn trực tiếp argmax trên xác suất trung bình, không dùng bất kỳ bộ ngưỡng hậu xử lý nào.")
], font_size=12.5, space_after=8)


# Save PowerPoint (fallback to _v3.pptx if target is currently open in PowerPoint)
saved_pptx = PPTX_PATH
try:
    prs.save(PPTX_PATH)
except PermissionError:
    saved_pptx = os.path.join(OUT_DIR, "Slide_Bao_Ve_Do_An_Radar_IR_UWB_v3.pptx")
    prs.save(saved_pptx)
    print(f"[WARN] {os.path.basename(PPTX_PATH)} đang mở trong PowerPoint -> đã xuất bản mới tại: {saved_pptx}")
print(f"[OK] Saved PowerPoint: {saved_pptx} ({len(prs.slides)} slides)")


# ==============================================================================
# BUILD SYNCHRONIZED SPEAKING SCRIPT (.docx)
# ==============================================================================
def build_script_docx():
    doc = docx.Document()
    for sec in doc.sections:
        sec.page_width = DocxInches(8.27)
        sec.page_height = DocxInches(11.69)
        sec.top_margin = DocxInches(0.75)
        sec.bottom_margin = DocxInches(0.75)
        sec.left_margin = DocxInches(0.8)
        sec.right_margin = DocxInches(0.8)

    normal = doc.styles["Normal"]
    normal.font.name = "Segoe UI"
    normal.font.size = DocxPt(10.5)
    normal.font.color.rgb = DocxRGB(15, 23, 42)

    p_title = doc.add_paragraph()
    r = p_title.add_run("KỊCH BẢN THUYẾT TRÌNH BẢO VỆ ĐỒ ÁN TÍCH HỢP LIÊN NGÀNH")
    r.font.name = "Segoe UI"
    r.font.size = DocxPt(16)
    r.font.bold = True
    r.font.color.rgb = DocxRGB(15, 42, 74)

    meta_lines = [
        "Đề tài: Nghiên cứu và phát triển hệ thống đếm người trong môi trường kín có tín hiệu nhiễu sử dụng Radar xung siêu băng rộng và Học sâu",
        "Sinh viên thực hiện: Bùi Trọng Trí Hải (MSV: 22014458 – Lớp: K16AIR) | GVHD: TS. Lê Minh Huy",
        "Cấu trúc: 18 Slides chính (~15 phút) + 2 Backup Slides Q&A | Quy tắc dự đoán: Plain Argmax (không dùng ngưỡng hậu xử lý)",
        "Kết quả chính thức (1.951 mẫu OOF): Top-1 = 58.69% (1.145/1.951) | MAE = 0.466 người | Dung sai ±1 (phụ) = 95.44% (1.862/1.951) | Lỗi ≥ 2 = 4.56% (89 mẫu)"
    ]
    for ml in meta_lines:
        pm = doc.add_paragraph()
        pm.paragraph_format.space_after = DocxPt(3)
        rm = pm.add_run("▪  " + ml)
        rm.font.name = "Segoe UI"
        rm.font.size = DocxPt(10)
        rm.font.color.rgb = DocxRGB(71, 85, 105)

    for label, title, dur, notes in script_records:
        ph = doc.add_paragraph()
        ph.paragraph_format.space_before = DocxPt(10)
        ph.paragraph_format.space_after = DocxPt(4)
        pBdr = parse_xml(f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="6" w:space="2" w:color="0D9488"/></w:pBdr>')
        ph._p.get_or_add_pPr().append(pBdr)
        rh = ph.add_run(f"{label}: {title}  ({dur})")
        rh.font.name = "Segoe UI"
        rh.font.size = DocxPt(12)
        rh.font.bold = True
        rh.font.color.rgb = DocxRGB(15, 42, 74)

        for para in notes.split("\n"):
            if para.strip():
                pb = doc.add_paragraph()
                pb.paragraph_format.space_after = DocxPt(4)
                pb.paragraph_format.line_spacing = 1.15
                rb = pb.add_run(para.strip())
                rb.font.name = "Segoe UI"
                rb.font.size = DocxPt(10.3)

    doc.save(SCRIPT_DOCX_PATH)
    print(f"[OK] Saved Speaking Script: {SCRIPT_DOCX_PATH} ({os.path.getsize(SCRIPT_DOCX_PATH):,} bytes)")


if __name__ == "__main__":
    build_script_docx()
