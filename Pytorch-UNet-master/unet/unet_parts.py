""" Parts of the U-Net model """

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class GaborConv2d(nn.Module):
    """可学习的 Gabor 卷积层 — 论文第一层纹理增强模块。

    生成 Gabor 滤波器核，其中 θ（方向）、λ（波长）、φ（相位）、σ（尺度）
    均为可训练参数，在训练中自动学习最适合脑肿瘤纹理的特征。

    Args:
        in_channels: 输入通道数（BraTS: 4）
        out_channels: 输出 Gabor 滤波器数（默认 32）
        kernel_size: 卷积核大小（默认 7）
        padding: 'same' 或 'valid'
    """

    def __init__(self, in_channels, out_channels=32, kernel_size=7, padding='same'):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size

        # 可训练 Gabor 参数
        self.freq = nn.Parameter(torch.empty(out_channels, in_channels).uniform_(0.05, 0.25))   # λ
        self.theta = nn.Parameter(torch.empty(out_channels, in_channels).uniform_(0, math.pi))   # θ
        self.psi = nn.Parameter(torch.empty(out_channels, in_channels).uniform_(0, math.pi))     # φ
        self.sigma = nn.Parameter(torch.empty(out_channels, in_channels).uniform_(1.5, 5.0))     # σ

        # 预计算空间网格
        ks = kernel_size
        y, x = torch.meshgrid(
            torch.linspace(-ks // 2, ks // 2, ks),
            torch.linspace(-ks // 2, ks // 2, ks),
            indexing='ij'
        )
        self.register_buffer('grid_x', x.float().clone())
        self.register_buffer('grid_y', y.float().clone())
        self._padding = padding

    def forward(self, x):
        B, C, H, W = x.shape
        device = x.device
        ks = self.kernel_size
        Cout, Cin = self.out_channels, self.in_channels

        # 向量化构建 Gabor 核: (Cout, Cin, ks, ks)
        # 参数 reshape 为 (Cout, Cin, 1, 1) 以便广播
        s = self.sigma.view(Cout, Cin, 1, 1)
        f = self.freq.view(Cout, Cin, 1, 1)
        th = self.theta.view(Cout, Cin, 1, 1)
        p = self.psi.view(Cout, Cin, 1, 1)

        cos_th = torch.cos(th)
        sin_th = torch.sin(th)
        rotx = self.grid_x * cos_th + self.grid_y * sin_th
        roty = -self.grid_x * sin_th + self.grid_y * cos_th

        weights = torch.exp(-0.5 * (rotx ** 2 + roty ** 2) / (s ** 2))
        weights = weights * torch.cos(f * rotx + p)
        weights = weights / (2 * math.pi * s ** 2)

        if self._padding == 'same':
            pad = ks // 2
            x = F.pad(x, [pad, pad, pad, pad])

        return F.conv2d(x, weights, stride=1)


class GaborDualFusion(nn.Module):
    """Gabor 双特征融合输入层 — 论文的完整输入结构。

    双路径并行:
        Gabor 分支: GaborConv2d(4→32, 7×7) → ReLU         → 纹理特征 (32ch)
        Conv  分支: Conv2d(4→32, 3×3) → BN → ReLU → Conv2d(32→32, 3×3) → BN → ReLU (32ch)
                              ↓
                         Concat = 64ch → 入 U-Net 编码器

    Args:
        in_channels: 输入模态数 (BraTS: 4)
        gabor_out: Gabor 输出通道数 (默认 32)
    """

    def __init__(self, in_channels=4, gabor_out=32):
        super().__init__()
        conv_out = gabor_out  # 卷积分支也输出相同通道数
        # Gabor 纹理分支
        self.gabor = GaborConv2d(in_channels, gabor_out, kernel_size=7, padding='same')
        self.gabor_act = nn.ReLU(inplace=True)
        # 标准卷积分支
        self.conv_branch = nn.Sequential(
            nn.Conv2d(in_channels, conv_out, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(conv_out),
            nn.ReLU(inplace=True),
            nn.Conv2d(conv_out, conv_out, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(conv_out),
            nn.ReLU(inplace=True),
        )
        self.out_channels = gabor_out + conv_out  # 64

    def forward(self, x):
        g = self.gabor_act(self.gabor(x))    # (B, 32, H, W)
        c = self.conv_branch(x)              # (B, 32, H, W)
        return torch.cat([g, c], dim=1)      # (B, 64, H, W)


class SEBlock(nn.Module):
    """Squeeze-and-Excitation Channel Attention Block

    挤压-激发通道注意力模块，通过三个步骤重新校准通道特征响应：
    1. Squeeze: 全局平均池化 (GAP) → 汇总每个通道的全局空间信息
    2. Excitation: FC → ReLU → FC → Sigmoid，学习通道依赖关系
    3. Scale: 学习到的权重与原始输入逐通道相乘

    Args:
        channels: 输入/输出通道数
        reduction: 缩减比 r，控制中间层维度 (默认 16)
    """

    def __init__(self, channels, reduction=16):
        super().__init__()
        self.squeeze = nn.AdaptiveAvgPool2d(1)          # GAP: (B,C,H,W) → (B,C,1,1)
        self.excitation = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),  # 降维
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),  # 恢复维度
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        # Squeeze: (B, C, H, W) → (B, C, 1, 1) → (B, C)
        y = self.squeeze(x).view(b, c)
        # Excitation: (B, C) → (B, C, 1, 1)
        y = self.excitation(y).view(b, c, 1, 1)
        # Scale: 逐通道加权
        return x * y


class DoubleConv(nn.Module):
    """(convolution => [BN] => ReLU) * 2, optionally followed by SE"""

    def __init__(self, in_channels, out_channels, mid_channels=None, use_se=False):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        self.se = SEBlock(out_channels) if use_se else None

    def forward(self, x):
        x = self.double_conv(x)
        if self.se is not None:
            x = self.se(x)
        return x


class Down(nn.Module):
    """Downscaling with maxpool then double conv"""

    def __init__(self, in_channels, out_channels, use_se=False):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels, use_se=use_se)
        )

    def forward(self, x):
        return self.maxpool_conv(x)


class Up(nn.Module):
    """Upscaling then double conv, with optional attention gate on skip connection"""

    def __init__(self, in_channels, out_channels, bilinear=True, attn_gate=None, use_se=False):
        super().__init__()

        # if bilinear, use the normal convolutions to reduce the number of channels
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels, in_channels // 2, use_se=use_se)
        else:
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels, use_se=use_se)

        self.attn_gate = attn_gate

    def forward(self, x1, x2):
        # 先对 skip (x2) 施加注意力门控，此时 x1 是粗分辨率（上采样前）
        # gating signal 来自 coarser level，x 是 encoder skip，两者空间尺寸差 2x
        if self.attn_gate is not None:
            x2 = self.attn_gate(g=x1, x=x2)

        x1 = self.up(x1)

        # input is CHW
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]

        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])
        # if you have padding issues, see
        # https://github.com/HaiyongJiang/U-Net-Pytorch-Unstructured-Buggy/commit/0e854509c2cea854e247a9c615f175f76fbb2e3a
        # https://github.com/xiaopeng-liao/Pytorch-UNet/commit/8ebac70e633bac59fc22bb5195e513d5832fb3bd
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class AttentionGate(nn.Module):
    """Attention Gate for skip connections (Attention U-Net).
    对 skip connection 应用空间注意力，让 decoder 学会聚焦于相关区域。

    Args:
        F_g: gating signal (decoder) 的通道数
        F_l: skip connection (encoder) 的通道数
        F_int: 中间特征通道数（缩减计算量）
    """

    def __init__(self, F_g, F_l, F_int):
        super().__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1, stride=1, bias=True),
            nn.BatchNorm2d(F_int),
        )
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1, stride=2, bias=True),
            nn.BatchNorm2d(F_int),
        )
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1, stride=1, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid(),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g, x):
        """
        Args:
            g: decoder 特征 (较小的空间尺寸)
            x: encoder skip 特征 (较大的空间尺寸)
        Returns:
            x * alpha: 注意力加权的 skip 特征
        """
        g1 = self.W_g(g)                             # (B, F_int, Hg, Wg)
        x1 = self.W_x(x)                             # (B, F_int, Hg, Wg)  下采样对齐
        psi = self.relu(g1 + x1)                     # (B, F_int, Hg, Wg)
        alpha = self.psi(psi)                        # (B, 1, Hg, Wg)
        alpha = F.interpolate(alpha, size=x.shape[2:], mode='bilinear', align_corners=True)
        return x * alpha


class OutConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(OutConv, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.conv(x)
