"""VCD-UNet for four-channel MRI slices, G2 reference reimplementation.

G2 uses a two-group convolution after each skip fusion. This design choice
has not been verified against the original training code or checkpoints.
"""

import torch
from torch import nn
from torch.nn import functional as F


def conv_block(in_channels, out_channels, depth, first_groups=1):
    """Only the first convolution in a block may use groups."""
    layers = []
    for i in range(depth):
        layers.append(
            nn.Conv2d(
                in_channels if i == 0 else out_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                groups=first_groups if i == 0 else 1,
            )
        )
        layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


class Encoder(nn.Module):
    """VGG16-style encoder with a learned input projection and four pooling steps."""

    widths = (64, 128, 256, 512, 512)

    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(4, 3, kernel_size=1)
        depths = (2, 2, 3, 3, 3)
        inputs = (3,) + self.widths[:-1]
        self.blocks = nn.ModuleList(
            conv_block(i, o, d) for i, o, d in zip(inputs, self.widths, depths)
        )
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x):
        features = []
        x = self.stem(x)
        for i, block in enumerate(self.blocks):
            x = block(self.pool(x) if i else x)
            features.append(x)
        return features


class CCSAM(nn.Module):
    """Use decoder features to guide channel attention, then apply spatial attention."""

    def __init__(self, channels, reduction=16):
        super().__init__()
        hidden = max(channels // reduction, 1)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1),
        )
        self.spatial = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)

    def forward(self, skip, high):
        if skip.shape != high.shape:
            raise ValueError("Encoder and decoder features must have matching shapes.")
        # The two pooled descriptors share the same MLP.
        channel_weights = torch.sigmoid(
            self.mlp(F.adaptive_avg_pool2d(high, 1))
            + self.mlp(F.adaptive_max_pool2d(high, 1))
        )
        # Concatenate the weighted encoder features and the decoder features.
        fused = torch.cat((skip * channel_weights, high), dim=1)
        descriptors = torch.cat(
            (fused.mean(dim=1, keepdim=True), fused.max(dim=1, keepdim=True).values),
            dim=1,
        )
        return fused * torch.sigmoid(self.spatial(descriptors))


class DC2(nn.ConvTranspose2d):
    """Dilation-2 upsampling with an optional equivalent inference path."""

    def __init__(self, in_channels, out_channels):
        super().__init__(
            in_channels, out_channels, 3, stride=2, padding=2, output_padding=1, dilation=2
        )
        self.fast_eval = True

    def forward(self, x, output_size=None):
        if self.training or torch.is_grad_enabled() or not self.fast_eval or output_size is not None:
            return super().forward(x, output_size=output_size)

        # A tap at k maps input index i to 2*i - 2 + 2*k on each axis.
        # Only even rows at even columns receive contributions beyond the bias.
        values = F.conv_transpose2d(x, self.weight, stride=1, padding=1)
        n, c, h, w = values.shape
        bias = self.bias.to(dtype=values.dtype).view(1, c, 1, 1)
        out = bias.expand(n, c, 2 * h, 2 * w).clone(memory_format=torch.contiguous_format)
        out[:, :, ::2, ::2] += values
        return out


class DecoderStage(nn.Module):
    """Upsample, fuse aligned features with CCSAM, then refine across groups."""

    def __init__(self, in_channels, out_channels, dilation):
        super().__init__()
        if dilation == 2:
            self.up = DC2(in_channels, out_channels)
        else:
            self.up = nn.ConvTranspose2d(
                in_channels, out_channels, kernel_size=3, stride=2,
                padding=dilation, output_padding=1, dilation=dilation,
            )
        self.attention = CCSAM(out_channels)
        # Each group processes one branch. The second convolution mixes both.
        self.refine = conv_block(2 * out_channels, out_channels, depth=2, first_groups=2)

    def forward(self, deep, skip):
        return self.refine(self.attention(skip, self.up(deep)))


class VCDUNet(nn.Module):
    """Map [B, 4, H, W] MRI slices to [B, 1, H, W] whole-tumor logits."""

    def __init__(self):
        super().__init__()
        self.encoder = Encoder()
        widths = self.encoder.widths[::-1]
        self.decoder = nn.ModuleList(
            DecoderStage(i, o, d) for i, o, d in zip(widths, widths[1:], (4, 3, 2, 1))
        )
        self.head = nn.Conv2d(widths[-1], 1, kernel_size=1)

    def set_fast_eval(self, enabled):
        """Select the optimized or native dilation-2 operator during inference."""
        self.decoder[2].up.fast_eval = bool(enabled)
        return self

    def forward(self, x):
        if x.ndim != 4 or x.shape[1] != 4 or any(n < 16 or n % 16 for n in x.shape[-2:]):
            raise ValueError("Expected [B, 4, H, W] with H and W positive multiples of 16.")
        features = self.encoder(x)
        x = features[-1]
        for stage, skip in zip(self.decoder, reversed(features[:-1])):
            x = stage(x, skip)
        return self.head(x)


def hybrid_loss(logits, target, delta=0.5, smooth=1e-5):
    """Combine mean binary cross-entropy with mean per-slice soft Dice loss."""
    if logits.shape != target.shape or logits.ndim != 4 or logits.shape[1] != 1:
        raise ValueError("Logits and binary targets must both have shape [B, 1, H, W].")
    if not 0 <= delta <= 1 or smooth <= 0:
        raise ValueError("Require 0 <= delta <= 1 and smooth > 0.")
    y = target.float()
    bce = F.binary_cross_entropy_with_logits(logits, y)
    p = logits.sigmoid().flatten(1)
    y = y.flatten(1)
    dice = (2 * (p * y).sum(1) + smooth) / (p.sum(1) + y.sum(1) + smooth)
    return delta * bce + (1 - delta) * (1 - dice.mean())


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = VCDUNet().to(device).eval()
    with torch.no_grad():
        sample = torch.randn(1, 4, 256, 256, device=device)
        logits = net(sample)
    assert logits.shape == (1, 1, 256, 256) and torch.isfinite(logits).all()
    print("Device:", device)
    print("Input:", tuple(sample.shape))
    print("Logits:", tuple(logits.shape))
    print("Trainable parameters:", sum(p.numel() for p in net.parameters() if p.requires_grad))
