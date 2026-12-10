"""Neural network architectures for baseline comparators and QD-HybNet backbones."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class TabularResNetMLP(nn.Module):
    """Residual MLP baseline operating on 64D row-level tabular telemetry descriptors."""

    def __init__(self, in_d, num_classes=12, d_hidden=192):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(in_d, d_hidden), nn.BatchNorm1d(d_hidden), nn.SiLU()
        )
        self.block1 = nn.Sequential(
            nn.Linear(d_hidden, d_hidden),
            nn.BatchNorm1d(d_hidden),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(d_hidden, d_hidden),
            nn.BatchNorm1d(d_hidden),
        )
        self.block2 = nn.Sequential(
            nn.Linear(d_hidden, d_hidden),
            nn.BatchNorm1d(d_hidden),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(d_hidden, d_hidden),
            nn.BatchNorm1d(d_hidden),
        )
        self.head = nn.Linear(d_hidden, num_classes)

    def forward(self, x):
        h = self.in_proj(x)
        h = F.silu(h + self.block1(h))
        h = F.silu(h + self.block2(h))
        return self.head(h)


class RecurrentSeqClassifier(nn.Module):
    """Bidirectional LSTM or GRU sequence classifier."""

    def __init__(
        self, in_c, hidden_dim=96, num_layers=2, num_classes=12, rnn_type="lstm"
    ):
        super().__init__()
        rnn_cls = nn.LSTM if rnn_type == "lstm" else nn.GRU
        self.rnn = rnn_cls(
            in_c,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=0.1,
        )
        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.fc(out)


class DilatedWaveBlock(nn.Module):
    """Residual 1D dilated convolution block."""

    def __init__(self, in_c, out_c, dilation, k=5):
        super().__init__()
        pad = (k - 1) * dilation // 2
        self.conv1 = nn.Conv1d(in_c, out_c, k, padding=pad, dilation=dilation)
        self.bn1 = nn.BatchNorm1d(out_c)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv1d(out_c, out_c, k, padding=pad, dilation=dilation)
        self.bn2 = nn.BatchNorm1d(out_c)
        self.skip = nn.Conv1d(in_c, out_c, 1) if in_c != out_c else nn.Identity()

    def forward(self, x):
        h = self.relu(self.bn1(self.conv1(x)))
        return self.relu(self.bn2(self.conv2(h)) + self.skip(x))


class DeepWaveNetTCN(nn.Module):
    """6-stage dilated WaveNet temporal convolutional network."""

    def __init__(
        self, in_c=18, num_classes=12, channels=(64, 64, 96, 96, 128, 128)
    ):
        super().__init__()
        layers, c_in = [], in_c
        for i, c_out in enumerate(channels):
            layers.append(DilatedWaveBlock(c_in, c_out, dilation=2**i, k=5))
            c_in = c_out
        self.network = nn.Sequential(*layers)
        self.classifier = nn.Conv1d(channels[-1], num_classes, 1)

    def forward(self, x):
        return self.classifier(self.network(x))


class InceptionModule1D(nn.Module):
    """Multi-kernel 1D Inception block with parallel k={3, 7, 15} filters."""

    def __init__(self, in_c, out_c=128):
        super().__init__()
        b_c = out_c // 4
        self.bottleneck = (
            nn.Conv1d(in_c, b_c, kernel_size=1) if in_c > 1 else nn.Identity()
        )
        self.k3 = nn.Conv1d(b_c, b_c, kernel_size=3, padding=1)
        self.k7 = nn.Conv1d(b_c, b_c, kernel_size=7, padding=3)
        self.k15 = nn.Conv1d(b_c, b_c, kernel_size=15, padding=7)
        self.mp = nn.Sequential(
            nn.MaxPool1d(3, stride=1, padding=1), nn.Conv1d(in_c, b_c, kernel_size=1)
        )
        self.bn = nn.BatchNorm1d(out_c)
        self.skip = nn.Conv1d(in_c, out_c, 1) if in_c != out_c else nn.Identity()

    def forward(self, x):
        b = self.bottleneck(x)
        out = torch.cat([self.k3(b), self.k7(b), self.k15(b), self.mp(x)], dim=1)
        return F.silu(self.bn(out) + self.skip(x))


class InceptionTime1D(nn.Module):
    """4-block InceptionTime 1D sequence classifier."""

    def __init__(self, in_c=18, num_classes=12):
        super().__init__()
        self.net = nn.Sequential(
            InceptionModule1D(in_c, 128),
            InceptionModule1D(128, 128),
            InceptionModule1D(128, 160),
            InceptionModule1D(160, 160),
        )
        self.head = nn.Conv1d(160, num_classes, 1)

    def forward(self, x):
        return self.head(self.net(x))


class PatchTST1DSegmenter(nn.Module):
    """Patch-based time-series Transformer adapted for dense sequence labeling."""

    def __init__(
        self, in_c=18, num_classes=12, patch_len=16, d_model=128, n_heads=4, n_layers=3
    ):
        super().__init__()
        self.patch_len = patch_len
        self.patch_embed = nn.Conv1d(
            in_c, d_model, kernel_size=patch_len, stride=patch_len
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 2,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.upsample = nn.ConvTranspose1d(
            d_model, d_model, kernel_size=patch_len, stride=patch_len
        )
        self.head = nn.Conv1d(d_model, num_classes, kernel_size=1)

    def forward(self, x):
        p = self.patch_embed(x).transpose(1, 2)
        z = self.transformer(p).transpose(1, 2)
        u = self.upsample(z)
        return self.head(u)


class ConvNeXtBlock1D(nn.Module):
    """Depthwise-separable 1D ConvNeXt residual block."""

    def __init__(self, in_c, out_c, k=7):
        super().__init__()
        self.proj = nn.Conv1d(in_c, out_c, 1) if in_c != out_c else nn.Identity()
        self.dw = nn.Conv1d(out_c, out_c, kernel_size=k, padding=k // 2, groups=out_c)
        self.norm = nn.BatchNorm1d(out_c)
        self.pw1 = nn.Conv1d(out_c, out_c * 2, kernel_size=1)
        self.act = nn.GELU()
        self.pw2 = nn.Conv1d(out_c * 2, out_c, kernel_size=1)

    def forward(self, x):
        h = self.proj(x)
        return h + self.pw2(self.act(self.pw1(self.norm(self.dw(h)))))


class ConvNeXtUNet1D(nn.Module):
    """4-stage 1D ConvNeXt encoder-decoder segmenter."""

    def __init__(self, in_c=18, num_classes=12, dims=(40, 80, 160, 320)):
        super().__init__()
        self.e1 = ConvNeXtBlock1D(in_c, dims[0])
        self.e2 = ConvNeXtBlock1D(dims[0], dims[1])
        self.e3 = ConvNeXtBlock1D(dims[1], dims[2])
        self.e4 = ConvNeXtBlock1D(dims[2], dims[3])
        self.pool = nn.MaxPool1d(2)
        self.bottle = ConvNeXtBlock1D(dims[3], dims[3], k=7)
        self.u4 = nn.ConvTranspose1d(dims[3], dims[3], 2, stride=2)
        self.d4 = ConvNeXtBlock1D(dims[3] * 2, dims[2])
        self.u3 = nn.ConvTranspose1d(dims[2], dims[2], 2, stride=2)
        self.d3 = ConvNeXtBlock1D(dims[2] * 2, dims[1])
        self.u2 = nn.ConvTranspose1d(dims[1], dims[1], 2, stride=2)
        self.d2 = ConvNeXtBlock1D(dims[1] * 2, dims[0])
        self.u1 = nn.ConvTranspose1d(dims[0], dims[0], 2, stride=2)
        self.d1 = ConvNeXtBlock1D(dims[0] * 2, dims[0])
        self.head = nn.Conv1d(dims[0], num_classes, 1)

    def forward(self, x):
        s1 = self.e1(x)
        s2 = self.e2(self.pool(s1))
        s3 = self.e3(self.pool(s2))
        s4 = self.e4(self.pool(s3))
        b = self.bottle(self.pool(s4))
        x = self.d4(torch.cat([self.u4(b), s4], dim=1))
        x = self.d3(torch.cat([self.u3(x), s3], dim=1))
        x = self.d2(torch.cat([self.u2(x), s2], dim=1))
        x = self.d1(torch.cat([self.u1(x), s1], dim=1))
        return self.head(x)


class DoubleConv1D(nn.Module):
    """Two stacked Conv1d-BatchNorm-ReLU layers."""

    def __init__(self, in_c, out_c, k=5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_c, out_c, k, padding=k // 2),
            nn.BatchNorm1d(out_c),
            nn.ReLU(inplace=True),
            nn.Conv1d(out_c, out_c, k, padding=k // 2),
            nn.BatchNorm1d(out_c),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class VanillaUNet1D(nn.Module):
    """Standard 4-stage 1D U-Net comparator."""

    def __init__(self, in_channels=18, num_classes=12, features=(32, 64, 128, 256)):
        super().__init__()
        self.downs, self.ups = nn.ModuleList(), nn.ModuleList()
        self.pool = nn.MaxPool1d(2)
        c_in = in_channels
        for f in features:
            self.downs.append(DoubleConv1D(c_in, f))
            c_in = f
        self.bottleneck = DoubleConv1D(features[-1], features[-1] * 2)
        for f in reversed(features):
            self.ups.append(nn.ConvTranspose1d(f * 2, f, 2, stride=2))
            self.ups.append(DoubleConv1D(f * 2, f))
        self.head = nn.Conv1d(features[0], num_classes, 1)

    def forward(self, x):
        skips = []
        for down in self.downs:
            x = down(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bottleneck(x)
        skips = skips[::-1]
        for i in range(0, len(self.ups), 2):
            x = self.ups[i](x)
            skip = skips[i // 2]
            if x.shape[-1] != skip.shape[-1]:
                x = F.interpolate(
                    x, size=skip.shape[-1], mode="linear", align_corners=False
                )
            x = self.ups[i + 1](torch.cat([skip, x], dim=1))
        return self.head(x)


class ResidualConvBlock1D(nn.Module):
    """1D residual block used in controlled 18-Ch vs. 24-Ch SHAP ResUNet ablation."""

    def __init__(self, in_c, out_c, k=5, dropout=0.12):
        super().__init__()
        self.conv1 = nn.Conv1d(in_c, out_c, k, padding=k // 2)
        self.bn1 = nn.BatchNorm1d(out_c)
        self.relu = nn.ReLU(inplace=True)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.conv2 = nn.Conv1d(out_c, out_c, k, padding=k // 2)
        self.bn2 = nn.BatchNorm1d(out_c)
        self.skip = nn.Conv1d(in_c, out_c, 1) if in_c != out_c else nn.Identity()

    def forward(self, x):
        h = self.drop(self.relu(self.bn1(self.conv1(x))))
        return self.relu(self.bn2(self.conv2(h)) + self.skip(x))


class ResUNet1D(nn.Module):
    """4-stage 1D Residual U-Net with dilated bottleneck."""

    def __init__(self, in_channels=18, num_classes=12, base_c=48):
        super().__init__()
        c1, c2, c3, c4 = base_c, base_c * 2, base_c * 4, base_c * 8
        c_bottle = base_c * 16
        self.enc1 = ResidualConvBlock1D(in_channels, c1, k=5)
        self.enc2 = ResidualConvBlock1D(c1, c2, k=5)
        self.enc3 = ResidualConvBlock1D(c2, c3, k=5)
        self.enc4 = ResidualConvBlock1D(c3, c4, k=5)
        self.pool = nn.MaxPool1d(2)
        self.bottleneck = nn.Sequential(
            nn.Conv1d(c4, c_bottle, 5, padding=4, dilation=2),
            nn.BatchNorm1d(c_bottle),
            nn.ReLU(inplace=True),
            nn.Dropout(0.15),
            nn.Conv1d(c_bottle, c_bottle, 5, padding=4, dilation=2),
            nn.BatchNorm1d(c_bottle),
            nn.ReLU(inplace=True),
        )
        self.up4 = nn.ConvTranspose1d(c_bottle, c4, 2, stride=2)
        self.dec4 = ResidualConvBlock1D(c_bottle, c4, k=5)
        self.up3 = nn.ConvTranspose1d(c4, c3, 2, stride=2)
        self.dec3 = ResidualConvBlock1D(c4, c3, k=5)
        self.up2 = nn.ConvTranspose1d(c3, c2, 2, stride=2)
        self.dec2 = ResidualConvBlock1D(c3, c2, k=5)
        self.up1 = nn.ConvTranspose1d(c2, c1, 2, stride=2)
        self.dec1 = ResidualConvBlock1D(c2, c1, k=5)
        self.final_head = nn.Conv1d(c1, num_classes, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))
        d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.final_head(d1)


class SEBlock1D(nn.Module):
    """Squeeze-and-Excitation channel attention for 1D feature maps."""

    def __init__(self, channels, reduction=4):
        super().__init__()
        mid = max(8, channels // reduction)
        self.fc = nn.Sequential(
            nn.Linear(channels, mid),
            nn.SiLU(inplace=True),
            nn.Linear(mid, channels),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.fc(x.mean(dim=-1)).unsqueeze(-1)


class MultiScaleSEResBlock1D(nn.Module):
    """Dual-branch multi-scale convolution block with Squeeze-and-Excitation."""

    def __init__(self, in_c, out_c, k_large=5, dilation_large=2, dropout=0.10):
        super().__init__()
        half_c = out_c // 2
        pad_large = (k_large - 1) * dilation_large // 2
        self.b1 = nn.Conv1d(in_c, half_c, 3, padding=1, dilation=1)
        self.b2 = nn.Conv1d(
            in_c, out_c - half_c, k_large, padding=pad_large, dilation=dilation_large
        )
        self.bn1 = nn.BatchNorm1d(out_c)
        self.act = nn.SiLU(inplace=True)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.conv2 = nn.Conv1d(out_c, out_c, k_large, padding=k_large // 2)
        self.bn2 = nn.BatchNorm1d(out_c)
        self.se = SEBlock1D(out_c)
        self.skip = nn.Conv1d(in_c, out_c, 1) if in_c != out_c else nn.Identity()

    def forward(self, x):
        out = torch.cat([self.b1(x), self.b2(x)], dim=1)
        out = self.drop(self.act(self.bn1(out)))
        return self.act(self.se(self.bn2(self.conv2(out))) + self.skip(x))


class DualPool1D(nn.Module):
    """Concatenated average + max downsampling followed by 1x1 projection."""

    def __init__(self, channels, stride):
        super().__init__()
        self.avg = nn.AvgPool1d(stride, stride=stride)
        self.max = nn.MaxPool1d(stride, stride=stride)
        self.proj = nn.Sequential(
            nn.Conv1d(channels * 2, channels, 1),
            nn.BatchNorm1d(channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x):
        return self.proj(torch.cat([self.avg(x), self.max(x)], dim=1))


class MS_SE_WaveUNet_BiGRU(nn.Module):
    """Windowed 24-Ch multi-scale SE-WaveUNet with BiGRU bottleneck."""

    def __init__(self, in_channels=24, num_classes=12, base_c=48):
        super().__init__()
        c1, c2, c3, c4 = base_c, base_c * 2, base_c * 4, base_c * 8
        self.enc1 = MultiScaleSEResBlock1D(in_channels, c1)
        self.enc2 = MultiScaleSEResBlock1D(c1, c2)
        self.enc3 = MultiScaleSEResBlock1D(c2, c3)
        self.enc4 = MultiScaleSEResBlock1D(c3, c4)
        self.pool = nn.MaxPool1d(2)
        self.bottle_conv = MultiScaleSEResBlock1D(c4, c4, dropout=0.15)
        self.bottle_gru = nn.GRU(
            c4, c4 // 2, num_layers=2, batch_first=True, bidirectional=True, dropout=0.15
        )
        self.bottle_norm = nn.BatchNorm1d(c4)
        self.up4 = nn.ConvTranspose1d(c4, c4, 2, stride=2)
        self.dec4 = MultiScaleSEResBlock1D(c4 * 2, c4)
        self.up3 = nn.ConvTranspose1d(c4, c3, 2, stride=2)
        self.dec3 = MultiScaleSEResBlock1D(c3 * 2, c3)
        self.up2 = nn.ConvTranspose1d(c3, c2, 2, stride=2)
        self.dec2 = MultiScaleSEResBlock1D(c2 * 2, c2)
        self.up1 = nn.ConvTranspose1d(c2, c1, 2, stride=2)
        self.dec1 = MultiScaleSEResBlock1D(c1 * 2, c1)
        self.final_head = nn.Sequential(
            nn.Conv1d(c1, c1, 3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv1d(c1, num_classes, 1),
        )

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b_in = self.bottle_conv(self.pool(e4))
        b_gru, _ = self.bottle_gru(b_in.transpose(1, 2))
        b = F.silu(self.bottle_norm(b_in + b_gru.transpose(1, 2)))
        d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.final_head(d1)


class OmniScaleFullTraceWaveUNet(nn.Module):
    """Arch D (OmniScale-256x): 5-stage 4x4x4x2x2 full-trace WaveUNet over 24-Ch waveform."""

    def __init__(self, in_channels=24, num_classes=12):
        super().__init__()
        c1, c2, c3, c4, c5 = 32, 64, 128, 192, 256
        self.enc1 = MultiScaleSEResBlock1D(
            in_channels, c1, k_large=7, dilation_large=1, dropout=0.05
        )
        self.pool1 = nn.MaxPool1d(4, stride=4)
        self.enc2 = MultiScaleSEResBlock1D(
            c1, c2, k_large=7, dilation_large=2, dropout=0.08
        )
        self.pool2 = nn.MaxPool1d(4, stride=4)
        self.enc3 = MultiScaleSEResBlock1D(
            c2, c3, k_large=7, dilation_large=2, dropout=0.10
        )
        self.pool3 = nn.MaxPool1d(4, stride=4)
        self.enc4 = MultiScaleSEResBlock1D(
            c3, c4, k_large=7, dilation_large=2, dropout=0.12
        )
        self.pool4 = nn.MaxPool1d(2, stride=2)
        self.enc5 = MultiScaleSEResBlock1D(
            c4, c5, k_large=7, dilation_large=2, dropout=0.15
        )
        self.pool5 = nn.MaxPool1d(2, stride=2)
        self.bottle_conv = MultiScaleSEResBlock1D(
            c5, c5, k_large=7, dilation_large=2, dropout=0.15
        )
        self.bottle_gru = nn.GRU(
            c5, c5 // 2, num_layers=2, batch_first=True, bidirectional=True, dropout=0.15
        )
        self.bottle_norm = nn.BatchNorm1d(c5)
        self.up5 = nn.ConvTranspose1d(c5, c5, 2, stride=2)
        self.dec5 = MultiScaleSEResBlock1D(
            c5 * 2, c5, k_large=5, dilation_large=1, dropout=0.12
        )
        self.up4 = nn.ConvTranspose1d(c5, c4, 2, stride=2)
        self.dec4 = MultiScaleSEResBlock1D(
            c4 * 2, c4, k_large=5, dilation_large=1, dropout=0.10
        )
        self.up3 = nn.ConvTranspose1d(c4, c3, 4, stride=4)
        self.dec3 = MultiScaleSEResBlock1D(
            c3 * 2, c3, k_large=5, dilation_large=1, dropout=0.08
        )
        self.up2 = nn.ConvTranspose1d(c3, c2, 4, stride=4)
        self.dec2 = MultiScaleSEResBlock1D(
            c2 * 2, c2, k_large=5, dilation_large=1, dropout=0.05
        )
        self.up1 = nn.ConvTranspose1d(c2, c1, 4, stride=4)
        self.dec1 = MultiScaleSEResBlock1D(
            c1 * 2, c1, k_large=5, dilation_large=1, dropout=0.05
        )
        self.head = nn.Sequential(
            nn.Conv1d(c1, c1, 5, padding=2),
            nn.SiLU(inplace=True),
            nn.Conv1d(c1, num_classes, 1),
        )

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        e4 = self.enc4(self.pool3(e3))
        e5 = self.enc5(self.pool4(e4))
        b_in = self.bottle_conv(self.pool5(e5))
        b_gru, _ = self.bottle_gru(b_in.transpose(1, 2))
        b = F.silu(self.bottle_norm(b_in + b_gru.transpose(1, 2)))
        d5 = self.dec5(torch.cat([self.up5(b), e5], dim=1))
        d4 = self.dec4(torch.cat([self.up4(d5), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.head(d1)


class Quantum100ResBiGRUAttUNet(nn.Module):
    """Arch C neural branch: SE-ResUNet + BiGRU + 4-head attention on 116D Q100 frames."""

    def __init__(self, in_c, num_classes=12, d_model=160):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_c, d_model, kernel_size=3, padding=1),
            nn.BatchNorm1d(d_model),
            nn.SiLU(inplace=True),
        )
        self.enc1 = MultiScaleSEResBlock1D(
            d_model, d_model, k_large=5, dilation_large=1, dropout=0.15
        )
        self.pool1 = nn.MaxPool1d(2)
        self.enc2 = MultiScaleSEResBlock1D(
            d_model, d_model * 2, k_large=5, dilation_large=2, dropout=0.15
        )
        self.pool2 = nn.MaxPool1d(2)
        c_b = d_model * 2
        self.gru = nn.GRU(
            c_b, c_b // 2, num_layers=3, batch_first=True, bidirectional=True, dropout=0.20
        )
        self.attn = nn.MultiheadAttention(
            embed_dim=c_b, num_heads=4, dropout=0.15, batch_first=True
        )
        self.norm_b = nn.LayerNorm(c_b)
        self.up2 = nn.ConvTranspose1d(c_b, d_model, kernel_size=2, stride=2)
        self.dec2 = MultiScaleSEResBlock1D(
            c_b + d_model, d_model, k_large=5, dilation_large=1, dropout=0.15
        )
        self.up1 = nn.ConvTranspose1d(d_model, d_model, kernel_size=2, stride=2)
        self.dec1 = MultiScaleSEResBlock1D(
            d_model * 2, d_model, k_large=3, dilation_large=1, dropout=0.10
        )
        self.head_gru = nn.GRU(
            d_model, d_model // 2, num_layers=1, batch_first=True, bidirectional=True
        )
        self.head_fc = nn.Linear(d_model, num_classes)

    def forward(self, x):
        s0 = self.stem(x)
        e1 = self.enc1(s0)
        e2 = self.enc2(self.pool1(e1))
        b_in = self.pool2(e2).transpose(1, 2)
        g_out, _ = self.gru(b_in)
        a_out, _ = self.attn(g_out, g_out, g_out)
        b_out = self.norm_b(b_in + g_out + a_out).transpose(1, 2)
        d2 = self.dec2(torch.cat([self.up2(b_out), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        h_seq, _ = self.head_gru(d1.transpose(1, 2))
        return self.head_fc(d1.transpose(1, 2) + h_seq).transpose(1, 2)


class QuantumAlignedOmniScaleV2(nn.Module):
    """Arch A (Clock-400x-SWA): 5x5x4x2x2=400x encoder-decoder with Q100 auxiliary heads."""

    def __init__(self, in_channels=18, num_classes=12):
        super().__init__()
        c1, c2, c3, c4, c5 = 32, 64, 128, 224, 288
        self.enc1 = MultiScaleSEResBlock1D(
            in_channels, c1, k_large=7, dilation_large=1, dropout=0.05
        )
        self.pool1 = DualPool1D(c1, stride=5)
        self.enc2 = MultiScaleSEResBlock1D(
            c1, c2, k_large=7, dilation_large=2, dropout=0.08
        )
        self.pool2 = DualPool1D(c2, stride=5)
        self.enc3 = MultiScaleSEResBlock1D(
            c2, c3, k_large=7, dilation_large=2, dropout=0.10
        )
        self.pool3 = DualPool1D(c3, stride=4)
        self.enc4 = MultiScaleSEResBlock1D(
            c3, c4, k_large=7, dilation_large=2, dropout=0.12
        )
        self.pool4 = DualPool1D(c4, stride=2)
        self.enc5 = MultiScaleSEResBlock1D(
            c4, c5, k_large=5, dilation_large=2, dropout=0.15
        )
        self.pool5 = DualPool1D(c5, stride=2)

        self.bottle_conv = MultiScaleSEResBlock1D(
            c5, c5, k_large=5, dilation_large=2, dropout=0.15
        )
        self.bottle_gru = nn.GRU(
            c5, c5 // 2, num_layers=2, batch_first=True, bidirectional=True, dropout=0.15
        )
        self.bottle_attn = nn.MultiheadAttention(
            embed_dim=c5, num_heads=4, dropout=0.10, batch_first=True
        )
        self.bottle_norm = nn.LayerNorm(c5)

        self.up5 = nn.ConvTranspose1d(c5, c5, 2, stride=2)
        self.dec5 = MultiScaleSEResBlock1D(
            c5 * 2, c5, k_large=5, dilation_large=1, dropout=0.12
        )
        self.up4 = nn.ConvTranspose1d(c5, c4, 2, stride=2)
        self.dec4 = MultiScaleSEResBlock1D(
            c4 * 2, c4, k_large=5, dilation_large=1, dropout=0.10
        )

        self.aux_q100_gru = nn.GRU(
            c4, c4 // 2, num_layers=1, batch_first=True, bidirectional=True
        )
        self.aux_q100_head = nn.Linear(c4, num_classes)
        self.aux_bnd_head = nn.Linear(c4, 1)

        self.up3 = nn.ConvTranspose1d(c4, c3, 4, stride=4)
        self.dec3 = MultiScaleSEResBlock1D(
            c3 * 2, c3, k_large=5, dilation_large=1, dropout=0.08
        )
        self.up2 = nn.ConvTranspose1d(c3, c2, 5, stride=5)
        self.dec2 = MultiScaleSEResBlock1D(
            c2 * 2, c2, k_large=5, dilation_large=1, dropout=0.05
        )
        self.up1 = nn.ConvTranspose1d(c2, c1, 5, stride=5)
        self.dec1 = MultiScaleSEResBlock1D(
            c1 * 2, c1, k_large=5, dilation_large=1, dropout=0.05
        )
        self.head = nn.Sequential(
            nn.Conv1d(c1, c1, 5, padding=2),
            nn.SiLU(inplace=True),
            nn.Conv1d(c1, num_classes, 1),
        )

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        e4 = self.enc4(self.pool3(e3))
        e5 = self.enc5(self.pool4(e4))
        b_in = self.bottle_conv(self.pool5(e5)).transpose(1, 2)
        b_g, _ = self.bottle_gru(b_in)
        b_a, _ = self.bottle_attn(b_g, b_g, b_g)
        b = self.bottle_norm(b_in + b_g + b_a).transpose(1, 2)
        d5 = self.dec5(torch.cat([self.up5(b), e5], dim=1))
        d4 = self.dec4(torch.cat([self.up4(d5), e4], dim=1))
        q_seq, _ = self.aux_q100_gru(d4.transpose(1, 2))
        q_feat = d4.transpose(1, 2) + q_seq
        aux_q = self.aux_q100_head(q_feat).transpose(1, 2)
        aux_b = self.aux_bnd_head(q_feat).squeeze(-1)
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.head(d1), aux_q, aux_b


class QuantumPyramid100xNet(nn.Module):
    """Arch B (Pyramid-100x-SWA): compact 5x5x4=100x dilated-pyramid backbone."""

    def __init__(self, in_channels=18, num_classes=12):
        super().__init__()
        c1, c2, c3, c4 = 32, 64, 128, 256
        self.enc1 = MultiScaleSEResBlock1D(
            in_channels, c1, k_large=7, dilation_large=1, dropout=0.05
        )
        self.pool1 = DualPool1D(c1, stride=5)
        self.enc2 = MultiScaleSEResBlock1D(
            c1, c2, k_large=7, dilation_large=2, dropout=0.08
        )
        self.pool2 = DualPool1D(c2, stride=5)
        self.enc3 = MultiScaleSEResBlock1D(
            c2, c3, k_large=7, dilation_large=2, dropout=0.10
        )
        self.pool3 = DualPool1D(c3, stride=4)
        self.enc4 = MultiScaleSEResBlock1D(
            c3, c4, k_large=5, dilation_large=1, dropout=0.12
        )
        q_c = c4 // 4
        self.p_d1 = nn.Conv1d(c4, q_c, 3, padding=1, dilation=1)
        self.p_d2 = nn.Conv1d(c4, q_c, 3, padding=2, dilation=2)
        self.p_d4 = nn.Conv1d(c4, q_c, 3, padding=4, dilation=4)
        self.p_d8 = nn.Conv1d(c4, q_c, 3, padding=8, dilation=8)
        self.p_bn = nn.BatchNorm1d(c4)
        self.p_se = SEBlock1D(c4)
        self.gru = nn.GRU(
            c4, c4 // 2, num_layers=3, batch_first=True, bidirectional=True, dropout=0.18
        )
        self.attn = nn.MultiheadAttention(
            embed_dim=c4, num_heads=4, dropout=0.12, batch_first=True
        )
        self.norm = nn.LayerNorm(c4)
        self.aux_q100_head = nn.Linear(c4, num_classes)
        self.aux_bnd_head = nn.Linear(c4, 1)
        self.up3 = nn.ConvTranspose1d(c4, c3, 4, stride=4)
        self.dec3 = MultiScaleSEResBlock1D(
            c3 * 2, c3, k_large=5, dilation_large=1, dropout=0.08
        )
        self.up2 = nn.ConvTranspose1d(c3, c2, 5, stride=5)
        self.dec2 = MultiScaleSEResBlock1D(
            c2 * 2, c2, k_large=5, dilation_large=1, dropout=0.05
        )
        self.up1 = nn.ConvTranspose1d(c2, c1, 5, stride=5)
        self.dec1 = MultiScaleSEResBlock1D(
            c1 * 2, c1, k_large=5, dilation_large=1, dropout=0.05
        )
        self.head = nn.Sequential(
            nn.Conv1d(c1, c1, 5, padding=2),
            nn.SiLU(inplace=True),
            nn.Conv1d(c1, num_classes, 1),
        )

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        e4 = self.enc4(self.pool3(e3))
        pyr = F.silu(
            self.p_se(
                self.p_bn(
                    torch.cat(
                        [self.p_d1(e4), self.p_d2(e4), self.p_d4(e4), self.p_d8(e4)],
                        dim=1,
                    )
                )
            )
            + e4
        )
        b_in = pyr.transpose(1, 2)
        b_g, _ = self.gru(b_in)
        b_a, _ = self.attn(b_g, b_g, b_g)
        b_feat = self.norm(b_in + b_g + b_a)
        aux_q = self.aux_q100_head(b_feat).transpose(1, 2)
        aux_b = self.aux_bnd_head(b_feat).squeeze(-1)
        b = b_feat.transpose(1, 2)
        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.head(d1), aux_q, aux_b
