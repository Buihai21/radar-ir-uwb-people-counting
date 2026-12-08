# -*- coding: utf-8 -*-
"""
build_deck_v3.py — Reproducible Defense Slide Deck (20 slides: 18 main + 2 backup)
and Synchronized Speaking Script (.docx) for the Phenikaa Capstone Project:
Indoor People Counting (0-5 people) with Novelda X4-XM03 IR-UWB Radar + MediumRadarResNet + CBAM.

All numbers strictly match retrain run: results/runs/20261209_004000_retrain
Decision rule: Plain argmax ONLY. No post-prediction threshold calibration anywhere.
Verified OOF results (1,951 windows, 5-fold StratifiedGroupKFold by 25 files):
  Top-1 Exact: 58.07% (1,133/1,951) | MAE: 0.477 people |
  ±1 Tolerance (secondary): 95.18% (1,857/1,951) | Severe error (>=2): 4.82% (94/1,951).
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
            r.font.bold = (j == 0 or (isinstance(val, str) and ("58.07%" in val or "0.477" in val or "Radar IR-UWB" in val)))
            r.font.color.rgb = NAVY if r.font.bold else DARK
    return tbl_shape


def setup_content_slide(section_tag, title, slide_label, notes_text, duration_str):
    slide = prs.slides.add_slide(blank_layout)
    add_rect(slide, 0, 0, 13.333, 0.12, NAVY)
    add_rect(slide, 0, 0.12, 3.6, 0.05, TEAL)
    add_textbox(slide, 0.55, 0.25, 8.2, 0.3, section_tag.upper(), font_size=10.5, bold=True, color=TEAL)
    add_textbox(slide, 0.55, 0.52, 12.2, 0.55, title, font_size=22.5, bold=True, color=NAVY)
    add_rect(slide, 0.55, 1.12, 12.23, 0.02, BORDER)
    add_rect(slide, 0.55, 7.05, 12.23, 0.015, BORDER)
    add_textbox(slide, 0.55, 7.10, 9.5, 0.3,
                "Đồ án Tích hợp Liên ngành | Đếm người bằng Radar xung siêu băng rộng (IR-UWB) & Học sâu — ĐH Phenikaa",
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
            "Hà Nội, tháng 12 năm 2026   |   Radar Novelda X4-XM03 (IR-UWB)  •  Mạng thặng dư MediumRadarResNet  •  Cơ chế chú ý CBAM",
            font_size=11.0, color=RGBColor(148, 163, 184))

s1_notes = (
    "Kính chào các thầy cô trong Hội đồng chấm Đồ án Tích hợp Liên ngành Khoa Điện – Điện tử, Đại học Phenikaa. "
    "Em là Bùi Trọng Trí Hải, lớp K16AIR. Hôm nay em trình bày đề tài: 'Nghiên cứu và phát triển hệ thống đếm người trong môi trường kín có tín hiệu nhiễu sử dụng Radar xung siêu băng rộng IR-UWB và Học sâu', dưới sự hướng dẫn của TS. Lê Minh Huy.\n"
    "Bài trình bày kéo dài khoảng 15 phút theo mạch minh bạch và dễ tái lập: từ 3 thách thức vật lý của radar, lọc nền tĩnh ERA, mạng thặng dư MediumRadarResNet + cơ chế chú ý CBAM, đến đánh giá ngoài fold OOF bằng quy tắc argmax thuần và các hạn chế còn tồn tại."
)
s1.notes_slide.notes_text_frame.text = f"[Slide 1 / 18 | ~45 giây]\n\n{s1_notes}"
script_records.append(("Slide 1 / 18", "Trang bìa — Giới thiệu đề tài", "~45 giây", s1_notes))


# ==============================================================================
# SLIDE 2: BÀI TOÁN & SO SÁNH CÔNG NGHỆ
# ==============================================================================
s2 = setup_content_slide(
    "Phần 1  •  Đặt vấn đề & Thách thức vật lý",
    "Bài toán Đếm người Trong nhà & Ưu thế của Radar IR-UWB (Radar xung siêu băng rộng)",
    "Slide 2 / 18",
    "Đếm 0–5 người trong không gian kín là bài toán nền tảng cho hệ thống điều hòa không khí (HVAC) và quản lý năng lượng tòa nhà.\n"
    "Camera RGB thu hình ảnh và danh tính gây lo ngại quyền riêng tư, lại yếu trong bóng tối hoặc khói bụi; cảm biến PIR chỉ bắt chuyển động lớn; Wi-Fi hay BLE bắt buộc mang thiết bị.\n"
    "Radar xung siêu băng rộng IR-UWB không thu hình ảnh hay danh tính, không cần mang thiết bị, xuyên vật cản phi kim loại mỏng và bắt được nhịp thở ngay cả khi người ngồi yên.",
    "~50 giây"
)

add_table_styled(
    s2, 0.55, 1.45, 12.23, 3.6,
    ["Công nghệ cảm biến", "Quyền riêng tư", "Bóng tối / Khói bụi", "Không cần mang thiết bị", "Phát hiện người ngồi yên"],
    [
        ["Camera quang học RGB", "Kém (thu hình ảnh & danh tính)", "Suy giảm mạnh", "Có", "Có (nếu không che khuất)"],
        ["Hồng ngoại thụ động (PIR)", "Không thu hình ảnh", "Tốt", "Có", "Không (chỉ bắt chuyển động lớn)"],
        ["Định vị Wi-Fi / BLE", "Lộ địa chỉ thiết bị", "Tốt", "Không (cần smartphone)", "Phụ thuộc thiết bị"],
        ["Radar IR-UWB (Đề tài)", "Không thu hình ảnh hay danh tính", "Hoạt động bền bỉ", "Có (không tiếp xúc)", "Có (bắt vi chuyển động thở)"]
    ],
    col_widths=[2.7, 2.75, 2.05, 2.33, 2.4], font_size=12.2
)

add_rect(s2, 0.55, 5.35, 12.23, 1.35, LIGHT_BLUE, BLUE, 1.2, rounded=True)
add_textbox(s2, 0.8, 5.48, 11.7, 0.35, "MỤC TIÊU CỐT LÕI CỦA ĐỀ TÀI", font_size=12, bold=True, color=BLUE)
add_textbox(s2, 0.8, 5.83, 11.7, 0.75,
            "Xây dựng hệ thống khép kín đáng tin cậy, dễ tái lập sử dụng Radar Novelda X4-XM03 (3.1 – 10.6 GHz) và mạng học sâu gọn nhẹ (< 1 triệu tham số) "
            "để đếm 0 – 5 người trong phòng kín, đánh giá minh bạch bằng quy tắc argmax trên 5 fold (phần chia dữ liệu) theo tệp đo.",
            font_size=13.5, color=DARK)


# ==============================================================================
# SLIDE 3: 3 THÁCH THỨC VẬT LÝ CỐT LÕI
# ==============================================================================
s3 = setup_content_slide(
    "Phần 1  •  Đặt vấn đề & Thách thức vật lý",
    "Ba Thách Thức Vật Lý Cốt Lõi & Định Hướng Giải Pháp",
    "Slide 3 / 18",
    "Bài toán đếm 0–5 người bằng radar trong phòng kín gặp 3 thách thức vật lý chính:\n"
    "Thứ nhất, nhiễu nền tĩnh (Static Clutter) từ tường và bàn ghế mạnh hơn tín hiệu thở 20–40 dB → cần lọc nền tĩnh ERA (α = 0.08).\n"
    "Thứ hai, sóng suy hao theo 1/r^4 và ma trận dữ liệu rất dẹt (40 khung × 903 ô cự ly) → cần chuẩn hóa Z-Score từng cửa sổ và nhân tích chập 3×7.\n"
    "Thứ ba, khi có 3–5 người xảy ra che khuất thân thể (Body Shadowing) và đa đường phi tuyến, trong khi số người có thứ tự → cần cơ chế chú ý CBAM và hàm mất mát thứ tự OrdinalCrossEntropyLoss.",
    "~55 giây"
)

cards_s3 = [
    ("THÁCH THỨC 1", "Nhiễu nền tĩnh (Static Clutter)",
     "Phản xạ từ tường, trần, nội thất mạnh hơn tín hiệu thở 20 – 40 dB, lấn át hoàn toàn mục tiêu người.",
     "Giải pháp: Lọc nền tĩnh ERA (α = 0.08) khử nền TRƯỚC khi cắt cửa sổ.", BLUE, LIGHT_BLUE),
    ("THÁCH THỨC 2", "Suy hao 1/r⁴ & Dị hướng trục",
     "Năng lượng suy hao mạnh theo khoảng cách (1/r⁴); ma trận rất dẹt (40 khung × 903 ô cự ly).",
     "Giải pháp: Chuẩn hóa Z-Score từng cửa sổ + nhân tích chập 3×7.", TEAL, LIGHT_TEAL),
    ("THÁCH THỨC 3", "Che khuất & Bản chất thứ tự",
     "Ở mật độ 3–5 người xảy ra che khuất thân thể và đa đường phi tuyến; nhãn 0 < 1 < ... < 5 có thứ tự tự nhiên.",
     "Giải pháp: Cơ chế chú ý CBAM + hàm mất mát thứ tự (chỉ dùng argmax).", AMBER, LIGHT_AMBER),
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
    "Phần Cứng Radar Novelda X4-XM03 & Thiết Lập Môi Trường Đo",
    "Slide 4 / 18",
    "Về phần cứng, em dùng Radar Novelda X4-XM03 chạy ở 20 FPS (khung hình/giây), 903 range bins (ô cự ly) trong phạm vi 0.2 m đến 6.0 m (~6.43 mm/ô), đủ nhạy với dao động lồng ngực.\n"
    "Radar lắp cao 1.8 m, nghiêng xuống 15 độ, góc phủ 120 độ trong một phòng kín cố định nhằm quét trực tiếp vùng thân trên và giảm che khuất hoàn toàn.",
    "~50 giây"
)

add_picture_fit(s4, os.path.join(ASSETS_DIR, "image2.jpeg"), 0.55, 1.40, 3.85, 2.85, add_frame=True)
add_textbox(s4, 0.55, 4.30, 3.85, 0.3, "Môi trường phòng kín thực nghiệm", font_size=10.5, italic=True, color=MUTED, align=PP_ALIGN.CENTER)

add_picture_fit(s4, os.path.join(ASSETS_DIR, "image4.png"), 4.65, 1.40, 4.0, 2.85, add_frame=True)
add_textbox(s4, 4.65, 4.30, 4.0, 0.3, "Sơ đồ hình học lắp đặt Radar", font_size=10.5, italic=True, color=MUTED, align=PP_ALIGN.CENTER)

add_rect(s4, 8.95, 1.40, 3.83, 5.30, CARD_BG, BORDER, 1.2, rounded=True)
add_textbox(s4, 9.15, 1.58, 3.45, 0.4, "THÔNG SỐ THU THẬP", font_size=13, bold=True, color=TEAL)
add_bullets(s4, 9.10, 2.05, 3.55, 4.5, [
    ("Cảm biến: ", "Radar Novelda X4-XM03 (IR-UWB)"),
    ("Tốc độ lấy mẫu: ", "20 FPS (khung hình/giây)"),
    ("Độ phân giải: ", "903 range bins / ô cự ly (~6.43 mm)"),
    ("Phạm vi khảo sát: ", "0.2 m – 6.0 m"),
    ("Vị trí lắp đặt: ", "Cao 1.8 m, nghiêng xuống 15°"),
    ("Góc bao phủ: ", "120° trong 1 phòng kín cố định")
], font_size=12.8, space_after=10)

add_rect(s4, 0.55, 4.80, 8.10, 1.90, LIGHT_BLUE, BLUE, 1.0, rounded=True)
add_textbox(s4, 0.78, 4.95, 7.65, 0.35, "PHẠM VI THỰC NGHIỆM MINH BẠCH", font_size=12, bold=True, color=BLUE)
add_textbox(s4, 0.78, 5.32, 7.65, 1.25,
            "Lắp cao 1.8 m, nghiêng 15° giúp chùm sóng hướng vào vùng lồng ngực và giảm che khuất hoàn toàn. "
            "Dữ liệu hiện chỉ thu trong một phòng kín cố định; chưa khẳng định hiệu năng cho phòng mới khi chưa có tập kiểm thử độc lập.",
            font_size=13, color=DARK)


# ==============================================================================
# SLIDE 5: BỘ DỮ LIỆU THỰC NGHIỆM
# ==============================================================================
s5 = setup_content_slide(
    "Phần 1  •  Bộ dữ liệu thực nghiệm",
    "Bộ Dữ Liệu Thực Nghiệm: 25 Tệp Đo Độc Lập / 1.951 Mẫu Cửa Sổ",
    "Slide 5 / 18",
    "Em thu 25 tệp CSV độc lập cho 6 lớp nhãn thực tế (Ground Truth) từ 0 đến 5 người, cắt cửa sổ trượt thu được 1.951 mẫu.\n"
    "Dữ liệu lệch lớp rõ rệt: Lớp 0 có 182 mẫu còn Lớp 5 có 556 mẫu (gấp ~3.05 lần), nên em dùng trọng số cân bằng lớp căn bậc hai nghịch đảo tần suất và báo cáo song song Macro F1 lẫn Weighted F1.",
    "~50 giây"
)

add_table_styled(
    s5, 0.55, 1.40, 12.23, 3.85,
    ["Nhãn thực tế (Ground Truth)", "Số tệp đo", "Số mẫu cửa sổ", "Tỷ lệ (%)", "Kịch bản thu thập thực nghiệm"],
    [
        ["Lớp 0 (0 người)", "3", "182", "9.3%", "Phòng trống — đo nền tĩnh tường, bàn ghế (chống báo giả)"],
        ["Lớp 1 (1 người)", "3", "193", "9.9%", "1 người đứng yên hoặc di chuyển nhẹ ở cự ly 1.5 m – 4.5 m"],
        ["Lớp 2 (2 người)", "4", "288", "14.8%", "2 người đứng cạnh nhau / đan xen, bắt đầu tán xạ chéo nhẹ"],
        ["Lớp 3 (3 người)", "4", "304", "15.6%", "3 người phân bố tự do / đứng cụm, xuất hiện che khuất một phần"],
        ["Lớp 4 (4 người)", "5", "428", "21.9%", "4 người đứng cụm hoặc di chuyển tự do, che chắn mục tiêu rõ rệt"],
        ["Lớp 5 (5 người)", "6", "556", "28.5%", "5 người phân bố tự do, mật độ dày, che khuất & giao thoa mạnh"],
        ["TỔNG CỘNG", "25 tệp", "1.951 mẫu", "100%", "Chia 5 fold phân tầng theo nhóm tệp đo (StratifiedGroupKFold, seed 42)"]
    ],
    col_widths=[2.3, 1.1, 1.4, 1.1, 6.33], font_size=11.8
)

add_rect(s5, 0.55, 5.50, 12.23, 1.25, LIGHT_AMBER, AMBER, 1.2, rounded=True)
add_textbox(s5, 0.80, 5.62, 11.7, 0.35, "XỬ LÝ LỆCH LỚP & HẠN CHẾ GHI NHẬN NGƯỜI THAM GIA", font_size=12, bold=True, color=AMBER)
add_textbox(s5, 0.80, 5.96, 11.7, 0.65,
            "Lớp 5 nhiều gấp ~3.05 lần Lớp 0 → dùng trọng số √(nghịch đảo tần suất). "
            "Ghi chú hạn chế: chưa ghi nhận mã người tham gia giữa 25 tệp đo nên chưa chứng minh được tổng quát hóa theo người mới.",
            font_size=12.8, color=DARK)


# ==============================================================================
# SLIDE 6: KIẾN TRÚC TỔNG THỂ HỆ THỐNG
# ==============================================================================
s6 = setup_content_slide(
    "Phần 1  •  Tổng quan hệ thống",
    "Sơ Đồ Luồng Xử Lý Tổng Thể Hệ Thống (Quy Tắc Argmax Thuần)",
    "Slide 6 / 18",
    "Hệ thống gồm 5 bước: thu tín hiệu Novelda X4-XM03 ở 20 FPS; lọc nền tĩnh ERA (α = 0.08); cắt cửa sổ 40 khung hình và chuẩn hóa Z-Score thành [Batch, 1, 40, 903]; "
    "trích xuất đặc trưng bằng mạng thặng dư MediumRadarResNet + CBAM; và quyết định trực tiếp bằng quy tắc argmax trên xác suất Softmax. Cả huấn luyện và chạy trực tiếp dùng chung 1 bộ lọc ERA.",
    "~50 giây"
)

add_picture_fit(s6, os.path.join(ASSETS_DIR, "image6.png"), 0.55, 1.38, 12.23, 3.85, add_frame=True)

steps_s6 = [
    ("1. Thu dữ liệu", "20 FPS | 903 ô cự ly"),
    ("2. Lọc nền ERA", "α = 0.08 (đồng bộ 1:1)"),
    ("3. Cửa sổ & Z-Score", "[Batch, 1, 40, 903]"),
    ("4. Mạng ResNet+CBAM", "914.894 tham số"),
    ("5. Quy tắc Argmax", "Không dùng ngưỡng")
]
for i, (t1, t2) in enumerate(steps_s6):
    x = 0.55 + i * 2.50
    add_rect(s6, x, 5.45, 2.25, 1.25, CARD_BG, TEAL if i in (1, 3, 4) else NAVY, 1.5, rounded=True)
    add_textbox(s6, x + 0.08, 5.58, 2.09, 0.45, t1, font_size=12.0, bold=True, color=NAVY, align=PP_ALIGN.CENTER)
    add_textbox(s6, x + 0.08, 6.08, 2.09, 0.45, t2, font_size=11.0, color=TEAL, bold=True, align=PP_ALIGN.CENTER)
    if i < 4:
        add_textbox(s6, x + 2.25, 5.82, 0.25, 0.4, "→", font_size=16, bold=True, color=MUTED, align=PP_ALIGN.CENTER)


# ==============================================================================
# SLIDE 7: LỌC NHIỄU NỀN ERA
# ==============================================================================
s7 = setup_content_slide(
    "Phần 2  •  Xử lý tín hiệu & Tiền xử lý",
    "Giải Pháp 1: Lọc Nền Tĩnh ERA / MTI (Trung Bình Chạy Theo Hàm Mũ)",
    "Slide 7 / 18",
    "Để khử nhiễu nền tĩnh 20–40 dB, em dùng bộ lọc ERA (lọc nền tĩnh trung bình chạy theo hàm mũ) theo nguyên tắc KHỬ NHIỄU TRƯỚC trên toàn tệp, CẮT CỬA SỔ SAU để tránh quá độ khởi tạo nền lặp lại.\n"
    "Với α = 0.08, nền tĩnh giữ 92% nền cũ và cập nhật 8% khung mới, loại bỏ phản xạ tường và bàn ghế nhưng giữ trọn nhịp thở chậm của người.",
    "~55 giây"
)

add_rect(s7, 0.55, 1.40, 5.55, 2.35, LIGHT_BLUE, BLUE, 1.3, rounded=True)
add_textbox(s7, 0.78, 1.52, 5.1, 0.35, "CÔNG THỨC LỌC NỀN TĨNH ERA (ĐỒNG BỘ 1:1 TRONG CODE)", font_size=11.2, bold=True, color=BLUE)
add_textbox(s7, 0.78, 1.95, 5.1, 0.95,
            "Bₖ(t) = (1 − α) · Bₖ₋₁(t) + α · Rₖ(t)\n"
            "Yₖ(t) = Rₖ(t) − Bₖ(t)      với  α = 0.08",
            font_size=17, bold=True, color=NAVY)
add_textbox(s7, 0.78, 3.05, 5.1, 0.6,
            "Rₖ(t): Phản xạ thô tại khung k  |  Bₖ(t): Nền tĩnh ước lượng\n"
            "Giữ 92% nền tĩnh cũ, cập nhật 8% khung mới → bảo toàn nhịp thở.",
            font_size=11.5, color=MUTED)

add_rect(s7, 0.55, 3.98, 5.55, 2.75, CARD_BG, BORDER, 1.2, rounded=True)
add_textbox(s7, 0.78, 4.10, 5.1, 0.35, "NGUYÊN TẮC XỬ LÝ TÍN HIỆU", font_size=12, bold=True, color=TEAL)
add_bullets(s7, 0.72, 4.50, 5.2, 2.1, [
    ("Khử nhiễu TRƯỚC, cắt cửa sổ SAU: ", "Tránh quá độ khởi tạo nền lặp lại ở đầu mỗi cửa sổ."),
    ("Triệt tiêu nhiễu nền tĩnh (Static Clutter): ", "Loại phản xạ tường gạch, bàn ghế, giữ trọn vi chuyển động."),
    ("Chạy độc lập từng tệp CSV: ", "Không để trạng thái nền tĩnh rò rỉ sang tệp đo khác.")
], font_size=12.5, space_after=8)

add_picture_fit(s7, os.path.join(ASSETS_DIR, "image11.png"), 6.35, 1.40, 6.43, 4.95, add_frame=True)
add_textbox(s7, 6.35, 6.42, 6.43, 0.35, "Tín hiệu Radar IR-UWB trước và sau khi lọc nền tĩnh ERA (α = 0.08)",
            font_size=10.5, italic=True, color=MUTED, align=PP_ALIGN.CENTER)


# ==============================================================================
# SLIDE 8: CẮT CỬA SỔ TRƯỢT & Z-SCORE
# ==============================================================================
s8 = setup_content_slide(
    "Phần 2  •  Xử lý tín hiệu & Tiền xử lý",
    "Giải Pháp 2: Cắt Cửa Sổ Trượt (Sliding Window) & Chuẩn Hóa Z-Score",
    "Slide 8 / 18",
    "Chuỗi tín hiệu sau lọc được cắt thành cửa sổ trượt (Sliding Window) 40 khung hình (2.0 giây ở 20 FPS), bước trượt 20 khung (chồng lấp 50%), thu được 1.951 mẫu.\n"
    "Mỗi ma trận 40×903 được chuẩn hóa Z-Score độc lập về kỳ vọng 0 và độ lệch chuẩn 1 để giảm ảnh hưởng suy hao 1/r^4, tạo tensor [Batch Size, 1, 40, 903].",
    "~50 giây"
)

add_rect(s8, 0.55, 1.40, 5.55, 2.40, LIGHT_TEAL, TEAL, 1.3, rounded=True)
add_textbox(s8, 0.78, 1.52, 5.1, 0.35, "CHUẨN HÓA Z-SCORE ĐỘC LẬP TỪNG CỬA SỔ", font_size=11.5, bold=True, color=TEAL)
add_textbox(s8, 0.78, 1.98, 5.1, 0.75, "X_norm = (X − μ) / σ\n(chỉ chia khi σ > 10⁻⁶, ngược lại chỉ trừ μ)", font_size=14.5, bold=True, color=NAVY)
add_textbox(s8, 0.78, 2.85, 5.1, 0.85,
            "Đưa phân phối mỗi cửa sổ 40×903 về kỳ vọng μ = 0, độ lệch chuẩn σ = 1.\n"
            "Giảm phụ thuộc suy hao cự ly 1/r⁴, giúp hàm mất mát hội tụ ổn định.",
            font_size=12, color=DARK)

add_rect(s8, 0.55, 4.02, 5.55, 2.70, CARD_BG, BORDER, 1.2, rounded=True)
add_textbox(s8, 0.78, 4.14, 5.1, 0.35, "THÔNG SỐ CỬA SỔ & TENSOR ĐẦU VÀO", font_size=12, bold=True, color=NAVY)
add_bullets(s8, 0.72, 4.55, 5.2, 2.1, [
    ("Cửa sổ trượt (Sliding Window): ", "N = 40 khung hình (2.0 giây ở 20 FPS)."),
    ("Bước trượt (Stride): ", "20 khung hình (chồng lấp 50%) → 1.951 mẫu."),
    ("Tensor đầu vào: ", "[Batch Size (kích thước lô), 1, 40, 903].")
], font_size=12.5, space_after=8)

add_picture_fit(s8, os.path.join(ASSETS_DIR, "image12.png"), 6.35, 1.40, 6.43, 4.95, add_frame=True)
add_textbox(s8, 6.35, 6.42, 6.43, 0.35, "Ma trận cự ly – thời gian trước và sau chuẩn hóa Z-Score độc lập",
            font_size=10.5, italic=True, color=MUTED, align=PP_ALIGN.CENTER)


# ==============================================================================
# SLIDE 9: KIẾN TRÚC MẠNG MEDIUMRADARRESNET
# ==============================================================================
s9 = setup_content_slide(
    "Phần 2  •  Kiến trúc mô hình học sâu",
    "Kiến Trúc Mạng Thặng Dư MediumRadarResNet (914.894 Tham Số)",
    "Slide 9 / 18",
    "Kiến trúc MediumRadarResNet dùng tầng Stem với nhân chữ nhật 3×7 kèm BatchNorm2d, ReLU và MaxPool2d 2×2 đưa kích thước về 20×451×32.\n"
    "Tiếp theo là 4 khối thặng dư ResBlock (kênh 32 → 64 → 128 → 128); hai khối cuối giữ nguyên kích thước 5×112 để bảo toàn trục thời gian. Đầu phân loại dùng AdaptiveAvgPool2d qua 2 lớp Linear 128→64→6 kèm Dropout 0.3, tổng 914.894 tham số.",
    "~60 giây"
)

add_picture_fit(s9, os.path.join(ASSETS_DIR, "image13.jpeg"), 0.55, 1.32, 12.23, 3.85, add_frame=True)

highlights_s9 = [
    ("Stem bất đối xứng 3×7", "Phù hợp ma trận dẹt 40×903, bao quát tốt trục cự ly 903 ô.", BLUE),
    ("4 khối thặng dư ResBlock", "Kênh 32 → 64 → 128 → 128; hai khối cuối không pool thêm, giữ nguyên 5×112 (Block 3–4).", TEAL),
    ("Gọn nhẹ: 914.894 tham số", "Dưới 1 triệu tham số (~3.6 MB), hạn chế quá khớp trên 1.951 mẫu.", AMBER)
]
for i, (h, d, c) in enumerate(highlights_s9):
    x = 0.55 + i * 4.18
    add_rect(s9, x, 5.38, 3.88, 1.38, CARD_BG, c, 1.4, rounded=True)
    add_textbox(s9, x + 0.16, 5.48, 3.56, 0.38, h, font_size=13.2, bold=True, color=c)
    add_textbox(s9, x + 0.16, 5.88, 3.56, 0.80, d, font_size=12.2, color=DARK)


# ==============================================================================
# SLIDE 10: ASYMMETRIC RADAR-CBAM
# ==============================================================================
s10 = setup_content_slide(
    "Phần 2  •  Kiến trúc mô hình học sâu",
    "Cơ Chế Chú Ý Asymmetric Radar-CBAM Tích Hợp Trong 4 Khối Thặng Dư",
    "Slide 10 / 18",
    "Trong model/cnn_model.py, cơ chế chú ý CBAM được nhúng trực tiếp vào cả 4 khối thặng dư ResBlock, ngay trước phép cộng kết nối tắt.\n"
    "Nhánh Channel Attention chọn kênh nhạy với dao động vi Doppler, còn nhánh Spatial Attention dùng nhân chữ nhật 3×7 để tập trung vào vùng phản xạ người dọc trục cự ly dài mà không làm mờ trục thời gian ngắn.",
    "~55 giây"
)

add_rect(s10, 0.55, 1.45, 5.90, 3.65, LIGHT_BLUE, BLUE, 1.4, rounded=True)
add_textbox(s10, 0.80, 1.62, 5.4, 0.4, "1. CHANNEL ATTENTION (CHÚ Ý THEO KÊNH)", font_size=13.5, bold=True, color=BLUE)
add_bullets(s10, 0.75, 2.12, 5.45, 2.8, [
    ("Trích xuất kép: ", "Kết hợp AdaptiveAvgPool2d và AdaptiveMaxPool2d trên từng kênh."),
    ("Shared MLP (tỷ lệ nén 4): ", "Học trọng số quan trọng cho từng bản đồ đặc trưng qua hàm Sigmoid."),
    ("Vai trò: ", "Nhấn mạnh các kênh đặc trưng mang tín hiệu dao động nhịp thở của người.")
], font_size=12.8, space_after=10)

add_rect(s10, 6.88, 1.45, 5.90, 3.65, LIGHT_TEAL, TEAL, 1.4, rounded=True)
add_textbox(s10, 7.13, 1.62, 5.4, 0.4, "2. SPATIAL ATTENTION 3×7 (CHÚ Ý KHÔNG GIAN)", font_size=13.5, bold=True, color=TEAL)
add_bullets(s10, 7.08, 2.12, 5.45, 2.8, [
    ("Gộp trục kênh: ", "Nối bản đồ trung bình và cực đại dọc kênh → kích thước [B, 2, H, W]."),
    ("Nhân bất đối xứng 3×7: ", "Conv2d(2→1, kernel=(3,7), pad=(1,3)) tương thích tỷ lệ cự ly – thời gian."),
    ("Vai trò: ", "Khoanh vùng phản xạ người và giảm ảnh hưởng nhiễu biên ở tầng sâu.")
], font_size=12.8, space_after=10)

add_rect(s10, 0.55, 5.38, 12.23, 1.35, CARD_BG, NAVY, 1.4, rounded=True)
add_textbox(s10, 0.80, 5.50, 11.7, 0.35, "LUỒNG DỮ LIỆU BÊN TRONG MỖI KHỐI THẶNG DƯ RESBLOCK (TÍCH HỢP CẢ 4 STAGE)", font_size=12, bold=True, color=NAVY)
add_textbox(s10, 0.80, 5.92, 11.7, 0.65,
            "x  →  Conv 3×3 + BN + ReLU  →  Conv 3×3 + BN  →  [Cơ chế chú ý CBAM 3×7]  →  (+) Kết nối tắt  →  ReLU  →  (MaxPool)",
            font_size=14.5, bold=True, color=BLUE, align=PP_ALIGN.CENTER)


# ==============================================================================
# SLIDE 11: CHIẾN LƯỢC HUẤN LUYỆN & CHỐNG RÒ RỈ DỮ LIỆU
# ==============================================================================
s11 = setup_content_slide(
    "Phần 2  •  Chiến lược huấn luyện & Đánh giá",
    "Chia Fold Theo Nhóm Tệp Đo (StratifiedGroupKFold) & Siêu Tham Số",
    "Slide 11 / 18",
    "Để tránh rò rỉ dữ liệu (Data Leakage) do chồng lấp 50%, em dùng StratifiedGroupKFold (5 fold, seed 42) nhóm chặt theo 25 tệp đo độc lập.\n"
    "Mô hình được huấn luyện trên GPU RTX 3050 với hàm mất mát thứ tự OrdinalCrossEntropyLoss (center 0.94; lớp biên 0 và 5 nhận 0,97 do không có lân cận một phía 0,94 + 0,03), trọng số lớp căn bậc hai, bộ tối ưu AdamW (lr 7e-4, weight_decay 1e-4), lịch học CosineAnnealingLR, Batch Size 32 và dừng sớm Early Stopping (patience 35). "
    "Tăng cường dữ liệu (augmentation) trên từng batch: nhiễu Gaussian σ=0,012, co giãn biên độ 0,92–1,08, trượt thời gian ±2 frame; gradient clip ở 2,0; AdamW weight_decay=10⁻⁴. Do dừng sớm ở epoch 40–71, LR thực tế khi dừng còn ~3–5×10⁻⁴, chưa anneal tới η_min = 10⁻⁶.",
    "~60 giây"
)

add_rect(s11, 0.55, 1.40, 6.0, 5.32, LIGHT_BLUE, BLUE, 1.4, rounded=True)
add_textbox(s11, 0.80, 1.56, 5.5, 0.4, "1. CHỐNG RÒ RỈ DỮ LIỆU (DATA LEAKAGE)", font_size=13.5, bold=True, color=BLUE)
add_bullets(s11, 0.75, 2.08, 5.6, 4.4, [
    ("Vấn đề: ", "Cửa sổ trượt chồng lấp 50% → chia ngẫu nhiên theo mẫu sẽ làm trùng khung hình giữa tập train và tập kiểm định."),
    ("Giải pháp: ", "StratifiedGroupKFold (5 fold, seed 42) nhóm chặt theo 25 tệp đo độc lập."),
    ("Đánh giá ngoài fold (OOF): ", "Mỗi mẫu trong 1.951 mẫu chỉ do mô hình không train trên tệp đó dự đoán."),
    ("Giới hạn minh bạch: ", "Toàn bộ 1.951 mẫu nằm trong 5-fold OOF; chưa có tập kiểm thử độc lập ở phòng mới.")
], font_size=12.6, space_after=10)

add_rect(s11, 6.78, 1.40, 6.0, 5.32, CARD_BG, TEAL, 1.4, rounded=True)
add_textbox(s11, 7.03, 1.56, 5.5, 0.4, "2. HÀM MẤT MÁT & SIÊU THAM SỐ HUẤN LUYỆN", font_size=13.5, bold=True, color=TEAL)
add_table_styled(
    s11, 7.00, 2.10, 5.55, 4.35,
    ["Thành phần", "Cấu hình trong mã nguồn"],
    [
        ["Hàm mất mát (Loss)", "OrdinalCrossEntropyLoss (center = 0.94, lân cận = 0.03)"],
        ["Cân bằng lớp", "Trọng số √(nghịch đảo tần suất lớp)"],
        ["Bộ tối ưu (Optimizer)", "AdamW (lr = 7×10⁻⁴, weight_decay = 10⁻⁴)"],
        ["Lịch học (Scheduler)", "CosineAnnealingLR (T_max=100; dừng sớm ep 40–71 nên LR còn ~3–5×10⁻⁴, chưa tới η_min = 10⁻⁶)"],
        ["Lô & Dừng sớm", "Batch Size = 32 | Tối đa 100 Epoch | Patience = 35"]
    ],
    col_widths=[2.05, 3.50], font_size=11.3
)


# ==============================================================================
# SLIDE 12: QUYẾT ĐỊNH DỰ ĐOÁN: ARGMAX, KHÔNG DÙNG NGƯỠNG
# ==============================================================================
s12 = setup_content_slide(
    "Phần 2  •  Quy tắc quyết định minh bạch",
    "Quyết Định Dự Đoán: Quy Tắc Argmax, Không Dùng Ngưỡng",
    "Slide 12 / 18",
    "Tại đầu ra của mô hình, quy tắc dự đoán duy nhất trong toàn bộ hệ thống là argmax (chọn lớp có xác suất cao nhất) trực tiếp trên đầu ra của hàm Softmax (chuẩn hóa thành xác suất).\n"
    "Hệ thống hoàn toàn không dùng bất kỳ bộ ngưỡng hậu xử lý nào, không dùng ngưỡng tích lũy, không dùng ngưỡng cắt thứ tự và không dùng hệ số nhân lớp.\n"
    "Lý do lựa chọn thiết kế này rất rõ ràng: vì toàn bộ 1.951 mẫu đều nằm trong đánh giá ngoài fold OOF và chưa có một tập kiểm thử độc lập tách rời, việc tối ưu thêm ngưỡng hậu xử lý trên OOF dễ gây quá khớp tập kiểm định và làm tăng ảo chỉ số. Giữ nguyên quy tắc argmax thuần giúp kết quả hoàn toàn minh bạch, dễ tái lập từ trọng số mạng và đơn giản khi triển khai thực tế. Chạy lại với cùng seed 42 cho kết quả dao động khoảng ±0,6 điểm % Top-1 do tính không xác định của GPU (lần train trước 58,69%, lần này 58,07%).",
    "~50 giây"
)

add_rect(s12, 0.55, 1.45, 12.23, 1.65, LIGHT_BLUE, BLUE, 1.5, rounded=True)
add_textbox(s12, 0.80, 1.62, 11.7, 0.38, "QUY TẮC QUYẾT ĐỊNH DUY NHẤT (PLAIN ARGMAX TRÊN HÀM SOFTMAX)", font_size=13, bold=True, color=BLUE)
add_textbox(s12, 0.80, 2.08, 11.7, 0.85,
            "ŷ  =  argmax_{c ∈ {0, 1, 2, 3, 4, 5}}  P(y = c | X)       (chọn lớp có xác suất lớn nhất)",
            font_size=21, bold=True, color=NAVY, align=PP_ALIGN.CENTER)

add_rect(s12, 0.55, 3.40, 5.95, 3.30, CARD_BG, TEAL, 1.4, rounded=True)
add_textbox(s12, 0.80, 3.58, 5.45, 0.38, "KHÔNG DÙNG BẤT KỲ HẬU XỬ LÝ NGƯỠNG NÀO", font_size=12.8, bold=True, color=TEAL)
add_bullets(s12, 0.75, 4.08, 5.55, 2.45, [
    ("Không hiệu chuẩn ngưỡng: ", "Không tinh chỉnh thêm tham số nào sau đầu ra Softmax."),
    ("Không dùng ngưỡng cắt hay tích lũy: ", "Không áp ngưỡng rời rạc cho từng mốc số người."),
    ("Không nhân trọng số lớp: ", "Giữ nguyên xác suất gốc (và trung bình 5 mô hình fold khi chạy Ensemble).")
], font_size=12.8, space_after=10)

add_rect(s12, 6.83, 3.40, 5.95, 3.30, LIGHT_AMBER, AMBER, 1.4, rounded=True)
add_textbox(s12, 7.08, 3.58, 5.45, 0.38, "VÌ SAO CHỌN QUY TẮC ARGMAX THUẦN?", font_size=12.8, bold=True, color=AMBER)
add_bullets(s12, 7.03, 4.08, 5.55, 2.45, [
    ("Tránh quá khớp tập kiểm định: ", "Vì không có tập test độc lập ngoài 5-fold OOF, tối ưu ngưỡng trên OOF dễ làm tăng ảo chỉ số."),
    ("Minh bạch & dễ tái lập: ", "Mọi con số truy xuất thẳng từ mã nguồn, không che giấu điểm yếu."),
    ("Đơn giản khi triển khai: ", "Không phụ thuộc tệp cấu hình ngưỡng riêng cho từng phòng.")
], font_size=12.8, space_after=10)


# ==============================================================================
# SLIDE 13: ĐƯỜNG CONG HUẤN LUYỆN (TRUNG BÌNH 5 FOLD ± ĐỘ LỆCH CHUẨN)
# ==============================================================================
s13 = setup_content_slide(
    "Phần 3  •  Kết quả thực nghiệm & Đánh giá",
    "Đường Cong Huấn Luyện: Trung Bình 5 Fold ± Độ Lệch Chuẩn",
    "Slide 13 / 18",
    "Bước sang Phần 3 về kết quả thực nghiệm từ lần huấn luyện 5 fold mới nhất trên GPU RTX 3050 (tổng thời gian 47.4 phút). "
    "Hình này gồm 3 panel vẽ trực tiếp từ lịch sử thật của cả 5 fold: 2 panel đầu lấy trung bình ± độ lệch chuẩn trong 40 epoch chung, panel thứ 3 vẽ riêng Val Loss từng fold đến đúng epoch dừng (50/71/43/40/40).\n"
    "Bên trái, hàm mất mát huấn luyện (Train Loss) giảm đều từ 1.33 xuống 0.32; Val Loss trung bình 5 fold đạt thấp nhất 1.0685 tại Epoch 9 (Val loss thấp nhất trong 5 fold: 0.7826 ở Fold 1, Ep 15 — các fold có tập val khác nhau nên con số này chỉ mang tính tham khảo, không dùng để xếp hạng model). "
    "Train Top-1 trung bình tăng 40,5% → 95,0% trong 40 epoch chung (Fold 1 đạt 98,36% ở epoch 50); lưu ý Train Top-1 đo trên batch đã augment nên thấp hơn một chút so với train sạch. "
    "Độ chính xác tuyệt đối tập kiểm định Val Top-1 (đường xanh dương chính) dao động khoảng 39.3% đến 56.7% sau epoch 5, trong khi đường nét đứt tím Val dung sai ±1 (chỉ số phụ) nằm trong khoảng 77.5% đến 96.9%.",
    "~65 giây"
)

add_picture_fit(s13, os.path.join(FIG_DIR, "duong_cong_huan_luyen.png"), 0.55, 1.32, 12.23, 3.95, add_frame=True)

add_rect(s13, 0.55, 5.45, 5.95, 1.30, LIGHT_BLUE, BLUE, 1.2, rounded=True)
add_textbox(s13, 0.78, 5.55, 5.5, 0.35, "HÀM MẤT MÁT (LOSS) & CHECKPOINT (LƯU TRỌNG SỐ)", font_size=11.8, bold=True, color=BLUE)
add_textbox(s13, 0.78, 5.90, 5.5, 0.78,
            "Val Loss TB 5 fold thấp nhất = 1.0685 (Ep 9). Val loss thấp nhất trong 5 fold: 0.7826 (Fold 1, Ep 15) — chỉ tham khảo do các fold có tập val khác nhau.",
            font_size=11.6, color=DARK)

add_rect(s13, 6.83, 5.45, 5.95, 1.30, LIGHT_AMBER, AMBER, 1.2, rounded=True)
add_textbox(s13, 7.06, 5.55, 5.5, 0.35, "ĐỘ CHÍNH XÁC VAL TOP-1 (CHÍNH) & ±1 (PHỤ)", font_size=11.8, bold=True, color=AMBER)
add_textbox(s13, 7.06, 5.90, 5.5, 0.78,
            "Train Top-1 trung bình tăng 40,5% → 95,0% trong 40 epoch chung (Fold 1 đạt 98,36% ở epoch 50). Val Top-1: 39.3%–56.7%; Val ±1 (phụ): 77.5%–96.9%.",
            font_size=11.6, color=DARK)


# ==============================================================================
# SLIDE 14: KẾT QUẢ TỔNG THỂ PLAIN ARGMAX OOF
# ==============================================================================
s14 = setup_content_slide(
    "Phần 3  •  Kết quả thực nghiệm & Đánh giá",
    "Kết Quả Tổng Thể OOF (Đánh Giá Ngoài Fold, 1.951 Mẫu — Argmax)",
    "Slide 14 / 18",
    "Đây là bảng kết quả chính thức duy nhất trên toàn bộ 1.951 mẫu đánh giá ngoài fold OOF với quy tắc argmax thuần:\n"
    "Độ chính xác tuyệt đối Top-1 đạt 58.07% (1.133/1.951 mẫu) và sai số tuyệt đối trung bình MAE là 0.477 người.\n"
    "Chỉ số phụ dung sai ±1 người đạt 95.18% (1.857/1.951 mẫu), lỗi nghiêm trọng từ 2 người trở lên chiếm 4.82% (94 mẫu), và dung sai ±2 đạt 99.13%. "
    "Điểm F1 trung bình vĩ mô (Macro F1) đạt 0.6092 và trung bình trọng số (Weighted F1) đạt 0.5729. Như ghi chú cuối slide, dung sai ±1 chỉ là chỉ số phụ cho bài toán đếm có thứ tự, không bao giờ báo cáo tách rời khỏi Top-1 và MAE.",
    "~55 giây"
)

add_table_styled(
    s14, 0.55, 1.38, 12.23, 1.55,
    ["Phương pháp dự đoán", "Top-1 (Độ CX tuyệt đối)", "MAE (Sai số TB)", "Dung sai ±1 (chỉ số phụ)", "Lỗi nghiêm trọng (≥ 2)", "Macro F1 / Weighted F1"],
    [
        ["Plain Argmax OOF (1.951 mẫu)", "58.07% (1.133/1.951)", "0.477 người", "95.18% (1.857/1.951)", "4.82% (94)", "0.6092 / 0.5729"]
    ],
    col_widths=[2.65, 2.15, 1.45, 2.15, 1.85, 1.98], font_size=11.3
)

add_table_styled(
    s14, 0.55, 3.15, 12.23, 2.45,
    ["Lớp (Số mẫu)", "0 người (182)", "1 người (193)", "2 người (288)", "3 người (304)", "4 người (428)", "5 người (556)"],
    [
        ["Precision (Độ chuẩn xác)", "0.8964", "0.7281", "0.5366", "0.4215", "0.3641", "0.6587"],
        ["Recall (Độ nhạy)",         "0.9505", "0.8601", "0.5347", "0.3355", "0.3505", "0.6978"],
        ["F1-Score (Điểm F1)",       "0.9227", "0.7886", "0.5357", "0.3736", "0.3571", "0.6777"]
    ],
    col_widths=[2.13, 1.68, 1.68, 1.68, 1.68, 1.68, 1.70], font_size=11.2
)

add_rect(s14, 0.55, 5.82, 12.23, 1.00, LIGHT_AMBER, AMBER, 1.2, rounded=True)
add_textbox(s14, 0.78, 5.92, 11.8, 0.82,
            "Lưu ý diễn giải: Dung sai ±1 (95.18%) là chỉ số phụ đặc thù cho bài toán đếm thứ tự — KHÔNG phải chuẩn phân loại và luôn phải báo cáo kèm Top-1 (58.07%) và MAE (0.477). Sai số ±1 chấp nhận được cho HVAC/năng lượng, KHÔNG dùng cho an toàn hay sơ tán.",
            font_size=11.8, bold=True, color=DARK)


# ==============================================================================
# SLIDE 15: MA TRẬN NHẦM LẪN PLAIN ARGMAX OOF
# ==============================================================================
s15 = setup_content_slide(
    "Phần 3  •  Kết quả thực nghiệm & Đánh giá",
    "Ma Trận Nhầm Lẫn (Confusion Matrix) — Plain Argmax OOF (1.951 Mẫu)",
    "Slide 15 / 18",
    "Ma trận nhầm lẫn trên toàn bộ 1.951 mẫu đánh giá ngoài fold OOF có đường chéo chính là 173, 166, 154, 102, 150 và 388.\n"
    "Phòng trống đạt độ nhạy Recall 95.1% và 1 người đạt 86.0%; lớp 5 người đạt 69.8%. Phần lớn nhầm lẫn tập trung ở hai đường chéo phụ kề cận ±1 người: "
    "lớp 3 người chủ yếu nhầm sang 2 người (26.6%) và 4 người (31.9%); lớp 4 người nhầm nhiều sang 5 người (41.1%) và 3 người (16.8%); lớp 5 người nhầm sang 4 người (27.7%).\n"
    "Tổng lỗi nghiêm trọng lệch từ 2 người trở lên là 4.82% (94/1.951 mẫu); phòng trống không có mẫu nào bị nhầm sang 3–5 người.",
    "~60 giây"
)

add_picture_fit(s15, os.path.join(FIG_DIR, "ma_tran_nham_lan_argmax.png"), 0.55, 1.32, 6.45, 5.45, add_frame=True)

add_rect(s15, 7.25, 1.35, 5.53, 5.40, CARD_BG, BORDER, 1.2, rounded=True)
add_textbox(s15, 7.48, 1.52, 5.1, 0.4, "PHÂN TÍCH MA TRẬN ARGMAX OOF", font_size=13.5, bold=True, color=NAVY)
add_bullets(s15, 7.42, 2.02, 5.2, 3.65, [
    ("Đường chéo chính (Top-1 = 58.07%): ", "0 người 95.1% (173), 1 người 86.0% (166), 2 người 53.5% (154), 3 người 33.6% (102), 4 người 35.1% (150), 5 người 69.8% (388)."),
    ("Nhầm lẫn chủ yếu ở lớp kề ±1: ", "Lớp 3 nhầm sang 2 (26.6%) & 4 (31.9%); Lớp 4 nhầm sang 5 (41.1%) & 3 (16.8%); Lớp 5 nhầm sang 4 (27.7%)."),
    ("Lỗi nghiêm trọng ≥ 2 người: ", "94/1.951 mẫu (4.82%). Lớp 0 không bị nhầm thành 3–5 người (0/182); Lớp 5 có 0 mẫu nhầm 0 người và 1 mẫu (0.2%) nhầm 1 người.")
], font_size=12.4, space_after=10)

add_rect(s15, 7.45, 5.75, 5.13, 0.82, LIGHT_BLUE, BLUE, 1.0, rounded=True)
add_textbox(s15, 7.60, 5.86, 4.85, 0.62,
            "→ Phân bố lỗi phản ánh đúng vật lý radar: nhận diện rất tốt 0–1 người, khó tách ranh giới khi mật độ tăng (3–4 người).",
            font_size=11.8, bold=True, color=BLUE)


# ==============================================================================
# SLIDE 16: PHÂN TÍCH PRECISION, RECALL & F1-SCORE
# ==============================================================================
s16 = setup_content_slide(
    "Phần 3  •  Kết quả thực nghiệm & Đánh giá",
    "Phân Tích Precision (Độ Chuẩn Xác), Recall (Độ Nhạy) & F1-Score",
    "Slide 16 / 18",
    "Biểu đồ cột này tách rõ 6 lớp thực tế ở bên trái và nhóm tổng hợp Macro Avg (trung bình vĩ mô) / Weighted Avg (trung bình trọng số) trên nền xám bên phải để tránh nhầm lẫn.\n"
    "Hiệu năng thể hiện rõ quy luật hình chữ U: Lớp 0 và Lớp 1 rất mạnh với điểm F1 đạt 92.3% và 78.9% nhờ bộ lọc ERA khử sạch nền tĩnh; Lớp 5 tăng trở lại mức 67.8% do tổng năng lượng vi Doppler lớn.\n"
    "Điểm yếu nhất nằm ở Lớp 3 (F1 37.4%, MAE 0.753) và Lớp 4 (F1 35.7%, MAE 0.720) do radar đơn kênh chỉ có cự ly mà không có góc tới AoA (Angle of Arrival), dẫn đến che khuất thân thể và tán xạ đa đường.",
    "~55 giây"
)

add_picture_fit(s16, os.path.join(FIG_DIR, "bang_chi_so_danh_gia.png"), 0.55, 1.32, 12.23, 3.85, add_frame=True)

add_rect(s16, 0.55, 5.35, 3.88, 1.40, LIGHT_TEAL, TEAL, 1.2, rounded=True)
add_textbox(s16, 0.72, 5.45, 3.54, 0.35, "NHÓM ÍT NGƯỜI RẤT MẠNH (LỚP 0–1)", font_size=11.8, bold=True, color=TEAL)
add_textbox(s16, 0.72, 5.82, 3.54, 0.85,
            "Lớp 0: F1 92.3% (P 89.6%, R 95.1%).\nLớp 1: F1 78.9% (P 72.8%, R 86.0%).\nNền tĩnh sạch nhờ lọc ERA.",
            font_size=11.8, color=DARK)

add_rect(s16, 4.73, 5.35, 4.25, 1.40, LIGHT_AMBER, AMBER, 1.2, rounded=True)
add_textbox(s16, 4.90, 5.45, 3.90, 0.35, "ĐIỂM YẾU LỚP 3–4 (F1 ~36–37%)", font_size=11.8, bold=True, color=AMBER)
add_textbox(s16, 4.90, 5.82, 3.90, 0.85,
            "Lớp 3 (F1 37.4%, R 33.6%) & Lớp 4 (F1 35.7%, R 35.1%) yếu do không có góc tới AoA + che khuất thân thể & đa đường.",
            font_size=11.8, color=DARK)

add_rect(s16, 9.28, 5.35, 3.50, 1.40, LIGHT_BLUE, BLUE, 1.2, rounded=True)
add_textbox(s16, 9.45, 5.45, 3.16, 0.35, "LỚP 5 & TRUNG BÌNH", font_size=11.8, bold=True, color=BLUE)
add_textbox(s16, 9.45, 5.82, 3.16, 0.85,
            "Lớp 5: F1 67.8% (P 65.9%, R 69.8%).\nMacro F1: 60.9% | Weighted F1: 57.3%.",
            font_size=11.8, color=DARK)


# ==============================================================================
# SLIDE 17: ĐÁNH GIÁ TỔNG THỂ & PHẠM VI ỨNG DỤNG
# ==============================================================================
s17 = setup_content_slide(
    "Phần 3  •  Tổng kết & Phạm vi ứng dụng",
    "Đánh Giá Tổng Thể & Phạm Vi Ứng Dụng Phù Hợp",
    "Slide 17 / 18",
    "Tổng kết lại, đề tài hoàn thiện chuỗi xử lý khép kín đáng tin cậy, dễ tái lập hoàn toàn bằng quy tắc argmax: trên 1.951 mẫu đánh giá ngoài fold OOF đạt độ chính xác tuyệt đối Top-1 58.07%, sai số tuyệt đối trung bình MAE 0.477 người và dung sai ±1 (chỉ số phụ) đạt 95.18% với đúng 914.894 tham số, "
    "được thiết kế cho thời gian thực ở tốc độ lấy mẫu radar 20 khung hình mỗi giây (20 FPS) và hoàn toàn không thu hình ảnh hay danh tính cá nhân.\n"
    "Về phạm vi ứng dụng thực tế: sai số ±1 người là chấp nhận được cho các bài toán tối ưu năng lượng như điều khiển hệ thống sưởi – thông gió – điều hòa không khí (HVAC) và chiếu sáng thông minh trong văn phòng hay phòng nghỉ, "
    "nhưng KHÔNG phù hợp để làm căn cứ duy nhất cho các hệ thống đòi hỏi độ chính xác tuyệt đối như an toàn sinh mạng hay sơ tán khẩn cấp vì lỗi từ 2 người trở lên vẫn chiếm 4.82%.",
    "~50 giây"
)

pillars = [
    ("58.07% / 0.477", "TOP-1 & MAE (ARGMAX)", "Kết quả OOF minh bạch trên 1.951 mẫu; ±1 (95.18%) là chỉ số phụ, lỗi ≥ 2 chiếm 4.82%.", TEAL),
    ("914.894", "THIẾT KẾ CHO THỜI GIAN THỰC", "Mô hình gọn (< 1 triệu tham số), thiết kế cho luồng radar 20 FPS (chưa đo độ trễ phần cứng).", BLUE),
    ("KHÔNG CAMERA", "KHÔNG THU HÌNH ẢNH / DANH TÍNH", "Hoạt động trong bóng tối, xuyên vật cản mỏng, không cần người dùng mang thiết bị.", NAVY)
]
for i, (num, head, desc, c) in enumerate(pillars):
    x = 0.55 + i * 4.18
    add_rect(s17, x, 1.45, 3.88, 2.75, CARD_BG, c, 1.5, rounded=True)
    add_textbox(s17, x + 0.12, 1.62, 3.64, 0.72, num, font_size=26 if len(num) > 8 else 32, bold=True, color=c, align=PP_ALIGN.CENTER)
    add_textbox(s17, x + 0.12, 2.42, 3.64, 0.42, head, font_size=12.0, bold=True, color=NAVY, align=PP_ALIGN.CENTER)
    add_textbox(s17, x + 0.18, 2.90, 3.52, 1.15, desc, font_size=12.2, color=DARK, align=PP_ALIGN.CENTER)

add_rect(s17, 0.55, 4.50, 12.23, 2.25, LIGHT_BLUE, BLUE, 1.2, rounded=True)
add_textbox(s17, 0.80, 4.65, 11.7, 0.38, "PHẠM VI ỨNG DỤNG PHÙ HỢP & GIỚI HẠN AN TOÀN", font_size=13, bold=True, color=BLUE)
add_bullets(s17, 0.75, 5.10, 11.8, 1.55, [
    ("Phù hợp — Hệ thống HVAC & Chiếu sáng thông minh: ", "Công suất làm lạnh cho 3 và 4 người tương đương nhau nên sai số ±1 chấp nhận được cho tối ưu năng lượng."),
    ("Phù hợp — Không gian cần kín đáo: ", "Không thu hình ảnh hay danh tính nên thích hợp cho phòng nghỉ, văn phòng, buồng bệnh."),
    ("CHƯA phù hợp — An toàn / Sơ tán khẩn cấp: ", "Top-1 đạt 58.07% và còn 4.82% lỗi ≥ 2 người; không dùng làm căn cứ duy nhất cho an toàn sinh mạng.")
], font_size=12.6, space_after=8)


# ==============================================================================
# SLIDE 18: HƯỚNG PHÁT TRIỂN TIẾP THEO & LỜI CẢM ƠN
# ==============================================================================
s18 = setup_content_slide(
    "Phần 3  •  Hướng phát triển & Kết thúc",
    "Hướng Phát Triển Tiếp Theo (Khắc Phục Các Hạn Chế Hiện Tại)",
    "Slide 18 / 18",
    "Để giải quyết trực tiếp 4 hạn chế đã nêu, em đề xuất 4 hướng phát triển tiếp theo:\n"
    "Thứ nhất, nâng cấp lên radar mảng MIMO (3Tx×4Rx) để bổ sung góc tới AoA (Angle of Arrival), chuyển dữ liệu sang không gian 3D giúp giải quyết điểm yếu lớp 3–4 người.\n"
    "Thứ hai, thu thập tập kiểm thử độc lập ở nhiều phòng khác nhau và ghi nhận rõ mã tình nguyện viên để kiểm chứng tổng quát hóa theo phòng và theo người.\n"
    "Thứ ba, đo đạc thực nghiệm độ trễ suy luận trên CPU/GPU biên và tối ưu nén INT8/ONNX.\n"
    "Thứ tư, thử nghiệm lọc theo dõi chuỗi thời gian (Kalman/HMM) trên luồng dài.\n"
    "Bài trình bày của em đến đây là kết thúc. Em xin chân thành cảm ơn các thầy cô trong Hội đồng đã lắng nghe và rất mong nhận được ý kiến đóng góp ạ!",
    "~50 giây"
)

future_items = [
    ("01  •  Bổ sung góc tới AoA với ăng-ten MIMO",
     "Nâng cấp mảng 3Tx×4Rx → không gian 3D (Cự ly – Góc – Thời gian) để khắc phục điểm yếu F1 ~36–37% ở lớp 3–4 người.", BLUE),
    ("02  •  Tập kiểm thử độc lập & Ghi nhận danh tính mẫu",
     "Thu dữ liệu tại nhiều phòng mới với người mới (có mã người) để kiểm chứng khách quan khả năng tổng quát hóa.", TEAL),
    ("03  •  Đo độ trễ suy luận trên CPU/GPU biên",
     "Đo đạc thực nghiệm thời gian suy luận (ms/khung hình), sau đó lượng tử hóa INT8 / ONNX để triển khai phần cứng biên.", AMBER),
    ("04  •  Làm mượt chuỗi thời gian liên tục",
     "Kết hợp bộ lọc theo dõi (Kalman / HMM hoặc Transformer) trên luồng dữ liệu dài để giảm dao động tức thời.", NAVY)
]

for idx, (head, desc, c) in enumerate(future_items):
    row = idx // 2
    col = idx % 2
    x = 0.55 + col * 6.26
    y = 1.40 + row * 2.15
    add_rect(s18, x, y, 5.96, 1.90, CARD_BG, c, 1.4, rounded=True)
    add_textbox(s18, x + 0.22, y + 0.18, 5.52, 0.42, head, font_size=13.8, bold=True, color=c)
    add_textbox(s18, x + 0.22, y + 0.68, 5.52, 1.05, desc, font_size=12.8, color=DARK)

add_rect(s18, 0.55, 5.82, 12.23, 0.95, NAVY, rounded=True)
add_textbox(s18, 0.80, 5.94, 11.7, 0.72,
            "TRÂN TRỌNG CẢM ƠN HỘI ĐỒNG ĐÃ LẮNG NGHE!   •   HỎI ĐÁP (Q & A)",
            font_size=20, bold=True, color=WHITE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)


# ==============================================================================
# BACKUP SLIDE 1 (SLIDE 19): HẠN CHẾ & HƯỚNG KHẮC PHỤC
# ==============================================================================
sb1 = setup_content_slide(
    "Phụ lục Hỏi Đáp (Q&A)  •  Backup Slide 1",
    "Hạn Chế Hiện Tại & Hướng Khắc Phục Minh Bạch",
    "BACKUP 1",
    "[Mở khi Hội đồng hỏi về điểm yếu, độ tin cậy hoặc khả năng tổng quát hóa của đồ án]\n"
    "Thưa thầy/cô, em xin trình bày thẳng thắn 4 hạn chế hiện tại: thứ nhất, lớp 3–4 người yếu (F1 0.3736 / 0.3571) do radar chỉ đo cự ly mà không có góc tới AoA; "
    "thứ hai, chưa có tập kiểm thử độc lập ngoài 5-fold OOF nên chưa khẳng định cho phòng mới; "
    "thứ ba, chưa ghi nhận trùng lặp người giữa 25 tệp đo nên chưa chứng minh tổng quát hóa theo người; "
    "và thứ tư, chưa đo thực nghiệm độ trễ suy luận trên CPU hay GPU biên.",
    "Q&A Dự phòng"
)

add_rect(sb1, 0.55, 1.40, 12.23, 5.35, CARD_BG, AMBER, 1.5, rounded=True)
add_textbox(sb1, 0.80, 1.58, 11.7, 0.42, "4 HẠN CHẾ CỐT LÕI CẦN GHI NHẬN THẲNG THẮN", font_size=14, bold=True, color=AMBER)
add_bullets(sb1, 0.78, 2.12, 11.75, 4.45, [
    ("1. Lớp 3–4 người yếu (F1 = 0.3736 / 0.3571): ",
     "Radar đơn kênh chỉ thu cự ly — không có góc tới AoA (Angle of Arrival), nên khi 3–4 người đứng cụm dễ bị che khuất thân thể (Body Shadowing) và tán xạ đa đường → Hướng khắc phục: nâng cấp mảng MIMO."),
    ("2. Không có tập kiểm thử độc lập (Held-out Test Set): ",
     "Toàn bộ 1.951 cửa sổ nằm trong đánh giá ngoài fold 5-fold OOF trên cùng một phòng kín → Không khẳng định hiệu năng cho phòng mới hay môi trường mới."),
    ("3. Chưa ghi nhận trùng lặp người giữa 25 tệp đo: ",
     "Quá trình thu thập không gắn mã định danh người tham gia theo từng tệp → Chưa thể chứng minh khả năng tổng quát hóa theo người mới."),
    ("4. Chưa đo thực nghiệm độ trễ suy luận (Inference Latency): ",
     "Hệ thống được thiết kế cho thời gian thực (tốc độ lấy mẫu radar 20 FPS), nhưng chưa có số liệu đo thời gian suy luận thực tế trên CPU hay thiết bị biên.")
], font_size=13.2, space_after=14)


# ==============================================================================
# BACKUP SLIDE 2 (SLIDE 20): BẢNG KẾT QUẢ CHI TIẾT TỪNG FOLD (THAY CHO BEST SINGLE)
# ==============================================================================
sb2 = setup_content_slide(
    "Phụ lục Hỏi Đáp (Q&A)  •  Backup Slide 2",
    "Bảng Kết Quả Chi Tiết Từng Fold (Kiểm Định Độc Lập Theo Tệp Đo)",
    "BACKUP 2",
    "[Mở khi Hội đồng hỏi về độ ổn định giữa các fold hoặc cách suy luận Ensemble 5 fold]\n"
    "Thưa thầy/cô, thay vì trích một ma trận mô hình đơn không thể tái lập trung thực, bảng này trình bày đầy đủ kết quả kiểm định độc lập trên từng fold (từ 4 đến 6 tệp đo mới mỗi fold) kèm thành phần lớp, epoch tốt nhất và epoch dừng. "
    "Top-1 giữa các fold dao động từ 51.19% (Fold 3) đến 69.71% (Fold 2), trung bình tổng hợp OOF đạt 58.07% và MAE 0.477 người. "
    "Fold 5 thấp một phần vì tập val của nó không có lớp 0–1 dễ nhất; Fold 2 cao một phần vì thiếu lớp 3 khó nhất. "
    "Hệ thống demo dùng ensemble 5 fold: trung bình xác suất Softmax của 5 checkpoint rồi argmax, nhằm giảm phương sai khi chạy trên dữ liệu mới. "
    "Độ chính xác của ensemble chưa được đo độc lập trên tập này, vì mỗi cửa sổ nằm trong tập train của 4/5 mô hình. Mốc đánh giá trung thực là OOF từng fold: Top-1 58,07%, MAE 0,477 người, ±1 95,18% (phụ).",
    "Q&A Dự phòng"
)

add_table_styled(
    sb2, 0.55, 1.38, 12.23, 3.40,
    ["Fold", "Val files", "Val win", "Lớp trong tập val", "Top-1 (%)", "MAE", "±1 phụ (%)", "Lỗi ≥2 (%)", "Best ep", "Dừng ep"],
    [
        ["Fold 1", "6", "428", "0, 1, 2, 3, 4, 5", "61.45%", "0.414", "97.43%", "2.57%", "15", "50"],
        ["Fold 2", "5", "373", "0, 1, 2, 4, 5", "69.71%", "0.314", "98.93%", "1.07%", "36", "71"],
        ["Fold 3", "5", "377", "0, 3, 4, 5", "51.19%", "0.546", "94.96%", "5.04%", "8", "43"],
        ["Fold 4", "5", "415", "1, 2, 3, 4, 5", "55.18%", "0.487", "96.14%", "3.86%", "5", "40"],
        ["Fold 5", "4", "358", "2, 3, 4, 5", "52.51%", "0.637", "87.71%", "12.29%", "5", "40"],
        ["Tổng OOF", "25", "1.951", "0–5 (đủ 6 lớp)", "58.07%", "0.477", "95.18%", "4.82%", "9 (TB)", "40–71"]
    ],
    col_widths=[1.10, 0.85, 0.90, 1.95, 1.15, 0.90, 1.25, 1.18, 0.95, 1.00], font_size=10.5
)

add_rect(sb2, 0.55, 5.02, 12.23, 1.75, LIGHT_BLUE, BLUE, 1.3, rounded=True)
add_textbox(sb2, 0.80, 5.14, 11.7, 0.35, "SUY LUẬN ENSEMBLE (TRUNG BÌNH 5 FOLD) TRONG LIVE_COUNTING_GUI.PY", font_size=12.2, bold=True, color=BLUE)
add_bullets(sb2, 0.75, 5.52, 11.8, 1.18, [
    ("Ensemble 5 fold: ", "Hệ thống demo dùng ensemble 5 fold: trung bình xác suất Softmax của 5 checkpoint rồi argmax, nhằm giảm phương sai khi chạy trên dữ liệu mới."),
    ("Minh bạch đánh giá: ", "Độ chính xác của ensemble chưa được đo độc lập trên tập này, vì mỗi cửa sổ nằm trong tập train của 4/5 mô hình. Mốc đánh giá trung thực là OOF từng fold: Top-1 58,07%, MAE 0,477 người, ±1 95,18% (phụ).")
], font_size=11.6, space_after=5)


# Save PowerPoint (fallback to _v3.pptx if target is locked in PowerPoint)
saved_pptx = PPTX_PATH
try:
    prs.save(PPTX_PATH)
except PermissionError:
    saved_pptx = os.path.join(OUT_DIR, "Slide_Bao_Ve_Do_An_Radar_IR_UWB_v3.pptx")
    prs.save(saved_pptx)
    print(f"[WARN] {os.path.basename(PPTX_PATH)} đang mở trong PowerPoint -> đã xuất bản mới tại: {saved_pptx}")
print(f"[OK] Saved PowerPoint: {saved_pptx} ({len(prs.slides)} slides)")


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
        "Đề tài: Nghiên cứu và phát triển hệ thống đếm người trong môi trường kín có tín hiệu nhiễu sử dụng Radar xung siêu băng rộng (IR-UWB) và Học sâu",
        "Sinh viên thực hiện: Bùi Trọng Trí Hải (MSV: 22014458 – Lớp: K16AIR) | GVHD: TS. Lê Minh Huy",
        "Cấu trúc: 18 Slides chính (~15 phút) + 2 Backup Slides Hỏi Đáp | Quy tắc dự đoán: Plain Argmax (chọn lớp có xác suất cao nhất, không dùng ngưỡng)",
        "Kết quả chính thức (1.951 mẫu OOF — đánh giá ngoài fold, run 20261209_004000_retrain): Top-1 = 58.07% (1.133/1.951) | MAE = 0.477 người | Dung sai ±1 (chỉ số phụ) = 95.18% (1.857/1.951) | Lỗi ≥ 2 = 4.82% (94 mẫu)"
    ]
    for ml in meta_lines:
        pm = doc.add_paragraph()
        pm.paragraph_format.space_after = DocxPt(3)
        rm = pm.add_run("▪  " + ml)
        rm.font.name = "Segoe UI"
        rm.font.size = DocxPt(10)
        rm.font.color.rgb = DocxRGB(71, 85, 105)

    main_words = 0
    for idx, (label, title, dur, notes) in enumerate(script_records, 1):
        if idx <= 18:
            main_words += len(notes.split())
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
    print(f"[OK] Saved Speaking Script: {SCRIPT_DOCX_PATH} ({os.path.getsize(SCRIPT_DOCX_PATH):,} bytes) | 18 main slides word count = {main_words}")


if __name__ == "__main__":
    build_script_docx()
