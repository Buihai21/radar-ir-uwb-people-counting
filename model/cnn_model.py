# -*- coding: utf-8 -*-
"""
Kiến trúc MediumRadarResNet + Asymmetric Radar-CBAM cho Radar IR-UWB (đếm 0–5 người, 6 lớp).
Stem Conv 3×7 + MaxPool (2,2): 40×903 → 20×451. 4 ResBlock (32→64→128→128, 9 lớp Conv2D),
CBAM trong từng block, GlobalAvgPool → Linear 128→64→6. Tổng 914.894 tham số.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import sys

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from main import config


# ==============================================================================
# CƠ CHẾ CHÚ Ý KÉP BẤT ĐỐI XỨNG (ASYMMETRIC RADAR-CBAM)
# ==============================================================================
class ChannelAttention(nn.Module):
    """
    Channel Attention Module (CAM):
    Kết hợp cả AdaptiveAvgPool và AdaptiveMaxPool để trích xuất đặc trưng kênh toàn diện,
    sau đó nạp qua shared MLP với tỷ lệ nén reduction.
    """
    def __init__(self, channels, reduction=4):
        super(ChannelAttention, self).__init__()
        reduced_ch = max(4, channels // reduction)
        self.mlp = nn.Sequential(
            nn.Flatten(),
            nn.Linear(channels, reduced_ch, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(reduced_ch, channels, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        b, c, _, _ = x.shape
        avg_feat = self.mlp(F.adaptive_avg_pool2d(x, 1))
        max_feat = self.mlp(F.adaptive_max_pool2d(x, 1))
        scale = self.sigmoid(avg_feat + max_feat).view(b, c, 1, 1)
        return x * scale


class SpatialAttention(nn.Module):
    """
    Spatial Attention Module (SAM) Bất Đối Xứng:
    Trích xuất bản đồ phân bố năng lượng theo không gian - thời gian (Range-Time)
    sử dụng kernel bất đối xứng (3x7) và padding (1, 3) tương thích hoàn hảo
    với đặc thù radar IR-UWB (chiều thời gian ngắn, chiều cự ly dài),
    ngăn ngừa biến dạng biên ở các feature map sâu.
    """
    def __init__(self, kernel_size=(3, 7), padding=None):
        super(SpatialAttention, self).__init__()
        if isinstance(kernel_size, int):
            kernel_size = (kernel_size, kernel_size)
        if padding is None:
            padding = (kernel_size[0] // 2, kernel_size[1] // 2)
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        scale = self.sigmoid(self.conv(torch.cat([avg_out, max_out], dim=1)))
        return x * scale


class CBAM(nn.Module):
    """
    Khối Chú ý Hai Tầng CBAM:
    1. Lọc kênh quan trọng qua Channel Attention.
    2. Định vị vùng phản xạ qua Spatial Attention bất đối xứng (3x7).
    """
    def __init__(self, channels, reduction=4, kernel_size=(3, 7)):
        super(CBAM, self).__init__()
        self.ca = ChannelAttention(channels, reduction=reduction)
        self.sa = SpatialAttention(kernel_size=kernel_size)

    def forward(self, x):
        x = self.ca(x)
        x = self.sa(x)
        return x


class ResBlock(nn.Module):
    """Khối Residual tích chập 2 tầng kèm Asymmetric Radar-CBAM."""
    def __init__(self, in_channels, out_channels, pool=False, pool_kernel=(2, 2)):
        super(ResBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=(3, 3), padding=(1, 1), bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=(3, 3), padding=(1, 1), bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.cbam = CBAM(out_channels)
        self.se = self.cbam  # TODO: giữ tạm để tương thích state_dict của checkpoint fold_1..5.pth đã train (chứa khóa block*.se.*); xóa khi train lại từ đầu

        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=(1, 1), bias=False),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.shortcut = nn.Identity()

        self.pool = nn.MaxPool2d(kernel_size=pool_kernel) if pool else nn.Identity()

    def forward(self, x):
        res = self.shortcut(x)
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.cbam(out)
        out = self.act(out + res)
        return self.pool(out)


class RadarCountingCNN(nn.Module):
    """
    Mô hình Medium RadarResNet (Cân bằng tốc độ & Độ chính xác cao):
    - 4 Khối Residual Blocks (9 lớp Conv2D, 914k tham số).
    - Tích hợp Cơ chế Chú ý Kép Bất Đối Xứng (Asymmetric Radar-CBAM: kernel 3x7).
    - Stem nén MaxPool((2, 2)) giúp tăng tốc độ huấn luyện gấp 4 lần trên CPU (~2.3s/batch).
    - Classifier 2 tầng kèm Dropout 0.3 chống học vẹt và hội tụ ổn định.
    """
    def __init__(self, num_classes: int = config.NUM_CLASSES, in_channels: int = 1):
        super(RadarCountingCNN, self).__init__()
        self.num_classes = num_classes

        # Stem: Tích chập mở rộng cự ly (3x7) + MaxPool((2, 2)) nén hiệu năng cao
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=(3, 7), padding=(1, 3), bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 2))  # [B, 32, 20, 451]
        )

        # 4 Khối Residual Blocks với Asymmetric Radar-CBAM
        self.block1 = ResBlock(32, 64, pool=True)     # [B, 64, 10, 225]
        self.block2 = ResBlock(64, 128, pool=True)    # [B, 128, 5, 112]
        self.block3 = ResBlock(128, 128, pool=False)  # [B, 128, 5, 112]
        self.block4 = ResBlock(128, 128, pool=False)  # [B, 128, 5, 112]

        self.global_pool = nn.AdaptiveAvgPool2d((1, 1)) # [B, 128, 1, 1]

        # Classifier 2 tầng gọn gàng, tổng quát hóa cao
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        f = self.stem(x)
        f = self.block1(f)
        f = self.block2(f)
        f = self.block3(f)
        f = self.block4(f)
        f = self.global_pool(f)
        return self.classifier(f)


# Tên chính tắc duy nhất
MediumRadarResNet = RadarCountingCNN


if __name__ == '__main__':
    model = RadarCountingCNN(num_classes=6)
    x = torch.randn(4, 1, 40, 903)
    y = model(x)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("Kiểm thử mạng Medium RadarResNet (CBAM 3x7, 4 Blocks) thành công:")
    print(f"- Input shape:  {x.shape}")
    print(f"- Output shape: {y.shape}")
    print(f"- Tham số:      {total_params:,}")
