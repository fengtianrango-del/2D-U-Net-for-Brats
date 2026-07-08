""" Full assembly of the parts to form the complete network """

from .unet_parts import *


class UNet(nn.Module):
    def __init__(self, n_channels, n_classes, bilinear=False, use_attention=False, use_se=False, use_gabor=False):
        super(UNet, self).__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.bilinear = bilinear
        self.use_attention = use_attention
        self.use_se = use_se
        self.use_gabor = use_gabor

        if use_gabor:
            # Gabor 双特征融合替代 inc 的第一个 DoubleConv
            self.gabor_fusion = GaborDualFusion(in_channels=n_channels, gabor_out=32)
            # 输入已变为 64 通道，但还需要 DoubleConv 做进一步特征提取（不含 SE，SE 在后续层统一控制）
            self.inc = DoubleConv(64, 64, use_se=use_se)
        else:
            self.gabor_fusion = None
            self.inc = DoubleConv(n_channels, 64, use_se=use_se)
        self.down1 = (Down(64, 128, use_se=use_se))
        self.down2 = (Down(128, 256, use_se=use_se))
        self.down3 = (Down(256, 512, use_se=use_se))
        factor = 2 if bilinear else 1
        self.down4 = (Down(512, 1024 // factor, use_se=use_se))

        if use_attention:
            # Gating signal 来自上采样前的 coarser level，通道数取决于 bilinear
            if bilinear:
                self.attn1 = AttentionGate(F_g=512, F_l=512, F_int=256)
                self.attn2 = AttentionGate(F_g=256, F_l=256, F_int=128)
                self.attn3 = AttentionGate(F_g=128, F_l=128, F_int=64)
                self.attn4 = AttentionGate(F_g=64,  F_l=64,  F_int=32)
            else:
                self.attn1 = AttentionGate(F_g=1024, F_l=512, F_int=256)
                self.attn2 = AttentionGate(F_g=512,  F_l=256, F_int=128)
                self.attn3 = AttentionGate(F_g=256,  F_l=128, F_int=64)
                self.attn4 = AttentionGate(F_g=128,  F_l=64,  F_int=32)
        else:
            self.attn1 = self.attn2 = self.attn3 = self.attn4 = None

        self.up1 = (Up(1024, 512 // factor, bilinear, attn_gate=self.attn1, use_se=use_se))
        self.up2 = (Up(512, 256 // factor, bilinear, attn_gate=self.attn2, use_se=use_se))
        self.up3 = (Up(256, 128 // factor, bilinear, attn_gate=self.attn3, use_se=use_se))
        self.up4 = (Up(128, 64, bilinear, attn_gate=self.attn4, use_se=use_se))
        self.outc = (OutConv(64, n_classes))

    def forward(self, x):
        if self.gabor_fusion is not None:
            x = self.gabor_fusion(x)
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        logits = self.outc(x)
        return logits

    def use_checkpointing(self):
        self.inc = torch.utils.checkpoint.checkpoint(self.inc)
        self.down1 = torch.utils.checkpoint.checkpoint(self.down1)
        self.down2 = torch.utils.checkpoint.checkpoint(self.down2)
        self.down3 = torch.utils.checkpoint.checkpoint(self.down3)
        self.down4 = torch.utils.checkpoint.checkpoint(self.down4)
        self.up1 = torch.utils.checkpoint.checkpoint(self.up1)
        self.up2 = torch.utils.checkpoint.checkpoint(self.up2)
        self.up3 = torch.utils.checkpoint.checkpoint(self.up3)
        self.up4 = torch.utils.checkpoint.checkpoint(self.up4)
        self.outc = torch.utils.checkpoint.checkpoint(self.outc)