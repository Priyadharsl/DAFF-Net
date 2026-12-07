import torch
import torch.nn as nn
import torch.nn.functional as F

# ============================================================
# HF Enhancement + LF Suppression
# ============================================================

class HFLFEnhancement(nn.Module):

    def __init__(self, channels):
        super().__init__()

        self.hf_enhance = nn.Sequential(
            nn.Conv2d(
                channels,
                channels,
                3,
                padding=1,
                groups=channels,
                bias=False
            ),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                channels,
                channels,
                1,
                bias=False
            )
        )

        self.lf_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),

            nn.Conv2d(
                channels,
                channels,
                1
            ),

            nn.Sigmoid()
        )

        self.alpha = nn.Parameter(
            torch.tensor(0.5)
        )

        self.beta = nn.Parameter(
            torch.tensor(0.5)
        )


    def forward(self, x):

        # Low-frequency approximation
        low = F.avg_pool2d(
            x,
            kernel_size=3,
            stride=1,
            padding=1
        )

        # High-frequency residual
        high = x - low

        # HF enhancement
        high_enhanced = (
            high +
            self.hf_enhance(high)
        )

        # LF suppression
        gate = self.lf_gate(low)

        low_suppressed = (
            low * (1.0 - gate)
        )

        # HF/LF fusion
        refined = (
            self.alpha * high_enhanced +
            self.beta * low_suppressed
        )

        return x + refined


# ============================================================
# Context-Aware Self Attention
# ============================================================

class ContextAwareSelfAttention(nn.Module):

    def __init__(self, channels):
        super().__init__()

        hidden = max(
            channels // 8,
            1
        )

        self.query = nn.Conv2d(
            channels,
            hidden,
            1,
            bias=False
        )

        self.key = nn.Conv2d(
            channels,
            hidden,
            1,
            bias=False
        )

        self.value = nn.Conv2d(
            channels,
            channels,
            1,
            bias=False
        )

        self.gamma = nn.Parameter(
            torch.zeros(1)
        )


    def forward(self, x):

        B, C, H, W = x.shape

        q = self.query(x)
        q = q.flatten(2).transpose(1, 2)

        k = self.key(x)
        k = k.flatten(2)

        v = self.value(x)
        v = v.flatten(2)

        scale = q.shape[-1] ** -0.5

        attention = torch.bmm(q, k) * scale

        attention = F.softmax(
            attention,
            dim=-1
        )

        out = torch.bmm(
            v,
            attention.transpose(1, 2)
        )

        out = out.reshape(
            B,
            C,
            H,
            W
        )

        return x + self.gamma * out


# ============================================================
# SE
# ============================================================

class SEBlock(nn.Module):

    def __init__(self, channels, reduction=16):
        super().__init__()

        hidden = max(
            channels // reduction,
            1
        )

        self.attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),

            nn.Conv2d(
                channels,
                hidden,
                1,
                bias=False
            ),

            nn.ReLU(inplace=True),

            nn.Conv2d(
                hidden,
                channels,
                1,
                bias=False
            ),

            nn.Sigmoid()
        )


    def forward(self, x):

        return x * self.attention(x)


# ============================================================
# Transformer Residual Block
# ============================================================

class TRBlock(nn.Module):

    def __init__(self, channels, num_heads=4):
        super().__init__()
        self.norm = nn.LayerNorm(channels)
        self.attn = nn.MultiheadAttention(channels, num_heads=num_heads, batch_first=False)
        self.mlp = nn.Sequential(
            nn.Linear(channels, channels),
            nn.ReLU(inplace=True),
            nn.Linear(channels, channels),
        )

    def forward(self, x):
        b, c, h, w = x.shape
        x_flat = x.flatten(2).permute(2, 0, 1)
        x_norm = self.norm(x_flat)
        attn_out, _ = self.attn(x_norm, x_norm, x_norm)
        out = x_flat + self.mlp(attn_out)
        return out.permute(1, 2, 0).reshape(b, c, h, w)


# ============================================================
# Custom Neck
# ============================================================

class CustomNeckBlock(nn.Module):

    def __init__(
        self,
        in_channels,
        mid_channels,
        out_channels
    ):
        super().__init__()

        self.reduce = nn.Sequential(
            nn.Conv2d(
                in_channels,
                mid_channels,
                1,
                bias=False
            ),

            nn.BatchNorm2d(
                mid_channels
            ),

            nn.ReLU(
                inplace=True
            )
        )

        self.frequency = HFLFEnhancement(
            mid_channels
        )

        self.context_attention = (
            ContextAwareSelfAttention(
                mid_channels
            )
        )

        self.channel_attention = (
            SEBlock(
                mid_channels
            )
        )

        self.fusion = nn.Sequential(
            nn.Conv2d(
                mid_channels,
                out_channels,
                3,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(
                out_channels
            ),

            nn.ReLU(
                inplace=True
            )
        )


    def forward(self, x):

        if isinstance(x, (list, tuple)):
            x = torch.cat(
                x,
                dim=1
            )

        x = self.reduce(x)

        x = self.frequency(x)

        x = self.context_attention(x)

        x = self.channel_attention(x)

        x = self.fusion(x)

        return x