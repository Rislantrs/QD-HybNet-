"""Strictly causal neural architectures and runtime prefix-invariance verification."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalConv1d(nn.Module):
    """1D convolution with left-only causal padding (output[t] depends only on <= t)."""

    def __init__(self, in_c, out_c, kernel_size, dilation=1, groups=1, bias=True):
        super().__init__()
        self.left_pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(
            in_c,
            out_c,
            kernel_size=kernel_size,
            padding=0,
            dilation=dilation,
            groups=groups,
            bias=bias,
        )

    def forward(self, x):
        if self.left_pad > 0:
            x = F.pad(x, (self.left_pad, 0))
        return self.conv(x)


class CausalSEBlock1D(nn.Module):
    """Causal Squeeze-and-Excitation using cumulative running channel means."""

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
        orig_dtype = x.dtype
        x_f = x.float()
        lengths = torch.arange(
            1, x.shape[-1] + 1, device=x.device, dtype=torch.float32
        ).view(1, 1, -1)
        cum_mean = (torch.cumsum(x_f, dim=-1) / lengths).to(orig_dtype)
        gates = self.fc(cum_mean.transpose(1, 2)).transpose(1, 2)
        return x * gates


class CausalMultiScaleSEResBlock1D(nn.Module):
    """Dual-branch causal multi-scale residual block with causal SE channel attention."""

    def __init__(self, in_c, out_c, k_large=5, dilation_large=2, dropout=0.10):
        super().__init__()
        half_c = out_c // 2
        self.b1 = CausalConv1d(in_c, half_c, kernel_size=3, dilation=1)
        self.b2 = CausalConv1d(
            in_c, out_c - half_c, kernel_size=k_large, dilation=dilation_large
        )
        self.bn1 = nn.BatchNorm1d(out_c)
        self.act = nn.SiLU(inplace=True)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.conv2 = CausalConv1d(out_c, out_c, kernel_size=k_large, dilation=1)
        self.bn2 = nn.BatchNorm1d(out_c)
        self.se = CausalSEBlock1D(out_c)
        self.skip = nn.Conv1d(in_c, out_c, 1) if in_c != out_c else nn.Identity()

    def forward(self, x):
        out = torch.cat([self.b1(x), self.b2(x)], dim=1)
        out = self.drop(self.act(self.bn1(out)))
        return self.act(self.se(self.bn2(self.conv2(out))) + self.skip(x))


class CausalDualPool1D(nn.Module):
    """Non-overlapping causal block downsampling for aligned frame construction."""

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


def _causal_attn_mask(seq_len, device):
    return torch.triu(torch.full((seq_len, seq_len), float("-inf"), device=device), 1)


def run_rnn_contiguous(rnn, x_seq):
    """Execute RNN on a contiguous tensor, falling back cleanly if cuDNN rejects long sequences."""
    x_c = x_seq.contiguous()
    try:
        return rnn(x_c)
    except RuntimeError:
        with torch.backends.cudnn.flags(enabled=False):
            return rnn(x_c)


class CausalRecurrentSeqClassifier(nn.Module):
    """Unidirectional LSTM or GRU sequence classifier."""

    def __init__(
        self, in_c, hidden_dim=128, num_layers=2, num_classes=12, rnn_type="lstm"
    ):
        super().__init__()
        rnn_cls = nn.LSTM if rnn_type == "lstm" else nn.GRU
        self.rnn = rnn_cls(
            in_c,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=False,
            dropout=0.1,
        )
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        out, _ = run_rnn_contiguous(self.rnn, x)
        return self.fc(out)


class CausalDilatedWaveBlock(nn.Module):
    """Strictly causal residual dilated 1D convolution block."""

    def __init__(self, in_c, out_c, dilation, k=5):
        super().__init__()
        self.conv1 = CausalConv1d(in_c, out_c, kernel_size=k, dilation=dilation)
        self.bn1 = nn.BatchNorm1d(out_c)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = CausalConv1d(out_c, out_c, kernel_size=k, dilation=dilation)
        self.bn2 = nn.BatchNorm1d(out_c)
        self.skip = nn.Conv1d(in_c, out_c, 1) if in_c != out_c else nn.Identity()

    def forward(self, x):
        h = self.relu(self.bn1(self.conv1(x)))
        return self.relu(self.bn2(self.conv2(h)) + self.skip(x))


class CausalWaveNetTCN(nn.Module):
    """6-stage strictly causal dilated WaveNet-TCN."""

    def __init__(
        self, in_c=18, num_classes=12, channels=(64, 64, 96, 96, 128, 128)
    ):
        super().__init__()
        layers, c_in = [], in_c
        for i, c_out in enumerate(channels):
            layers.append(CausalDilatedWaveBlock(c_in, c_out, dilation=2**i, k=5))
            c_in = c_out
        self.network = nn.Sequential(*layers)
        self.classifier = nn.Conv1d(channels[-1], num_classes, 1)

    def forward(self, x):
        return self.classifier(self.network(x))


class CausalInceptionModule1D(nn.Module):
    """Strictly causal Inception 1D module with left-padded multi-scale kernels."""

    def __init__(self, in_c, out_c=128):
        super().__init__()
        b_c = out_c // 4
        self.bottleneck = (
            nn.Conv1d(in_c, b_c, kernel_size=1) if in_c > 1 else nn.Identity()
        )
        self.k3 = CausalConv1d(b_c, b_c, kernel_size=3, dilation=1)
        self.k7 = CausalConv1d(b_c, b_c, kernel_size=7, dilation=1)
        self.k15 = CausalConv1d(b_c, b_c, kernel_size=15, dilation=1)
        self.pool = nn.MaxPool1d(3, stride=1, padding=0)
        self.pool_proj = nn.Conv1d(in_c, b_c, kernel_size=1)
        self.bn = nn.BatchNorm1d(out_c)
        self.skip = nn.Conv1d(in_c, out_c, 1) if in_c != out_c else nn.Identity()

    def forward(self, x):
        b = self.bottleneck(x)
        mp = self.pool_proj(self.pool(F.pad(x, (2, 0), mode="replicate")))
        out = torch.cat([self.k3(b), self.k7(b), self.k15(b), mp], dim=1)
        return F.silu(self.bn(out) + self.skip(x))


class CausalInceptionTime1D(nn.Module):
    """4-block causal InceptionTime 1D classifier."""

    def __init__(self, in_c=18, num_classes=12):
        super().__init__()
        self.net = nn.Sequential(
            CausalInceptionModule1D(in_c, 128),
            CausalInceptionModule1D(128, 128),
            CausalInceptionModule1D(128, 160),
            CausalInceptionModule1D(160, 160),
        )
        self.head = nn.Conv1d(160, num_classes, 1)

    def forward(self, x):
        return self.head(self.net(x))


class CausalPatchTST1DSegmenter(nn.Module):
    """Causal patch Transformer using strictly causal self-attention and patch repetition."""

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
        self.head = nn.Conv1d(d_model, num_classes, kernel_size=1)

    def forward(self, x):
        orig_len = x.shape[-1]
        pad_r = (self.patch_len - (orig_len % self.patch_len)) % self.patch_len
        x_in = F.pad(x, (0, pad_r), mode="replicate") if pad_r > 0 else x
        p = self.patch_embed(x_in).transpose(1, 2)
        mask = _causal_attn_mask(p.shape[1], x_in.device)
        z = self.transformer(p, mask=mask).transpose(1, 2)
        u = torch.repeat_interleave(z, self.patch_len, dim=-1)[:, :, :orig_len]
        return self.head(u)


class CausalConvNeXtBlock1D(nn.Module):
    """Depthwise-separable causal 1D ConvNeXt block."""

    def __init__(self, in_c, out_c, k=7, dilation=1):
        super().__init__()
        self.proj = nn.Conv1d(in_c, out_c, 1) if in_c != out_c else nn.Identity()
        self.dw = CausalConv1d(out_c, out_c, kernel_size=k, dilation=dilation, groups=out_c)
        self.norm = nn.BatchNorm1d(out_c)
        self.pw1 = nn.Conv1d(out_c, out_c * 2, kernel_size=1)
        self.act = nn.GELU()
        self.pw2 = nn.Conv1d(out_c * 2, out_c, kernel_size=1)

    def forward(self, x):
        h = self.proj(x)
        return h + self.pw2(self.act(self.pw1(self.norm(self.dw(h)))))


class CausalConvNeXtNet1D(nn.Module):
    """Multi-scale causal dilated ConvNeXt 1D network."""

    def __init__(self, in_c=18, num_classes=12, dims=(40, 80, 160, 160)):
        super().__init__()
        self.e1 = CausalConvNeXtBlock1D(in_c, dims[0], k=7, dilation=1)
        self.e2 = CausalConvNeXtBlock1D(dims[0], dims[1], k=7, dilation=2)
        self.e3 = CausalConvNeXtBlock1D(dims[1], dims[2], k=7, dilation=4)
        self.e4 = CausalConvNeXtBlock1D(dims[2], dims[3], k=7, dilation=8)
        self.d3 = CausalConvNeXtBlock1D(dims[3] + dims[2], dims[2], k=7, dilation=4)
        self.d2 = CausalConvNeXtBlock1D(dims[2] + dims[1], dims[1], k=7, dilation=2)
        self.d1 = CausalConvNeXtBlock1D(dims[1] + dims[0], dims[0], k=7, dilation=1)
        self.head = nn.Conv1d(dims[0], num_classes, 1)

    def forward(self, x):
        s1 = self.e1(x)
        s2 = self.e2(s1)
        s3 = self.e3(s2)
        b = self.e4(s3)
        h = self.d3(torch.cat([b, s3], dim=1))
        h = self.d2(torch.cat([h, s2], dim=1))
        h = self.d1(torch.cat([h, s1], dim=1))
        return self.head(h)


class CausalDoubleConv1D(nn.Module):
    """Two stacked causal Conv1d-BatchNorm-ReLU layers."""

    def __init__(self, in_c, out_c, k=5, dilation=1):
        super().__init__()
        self.net = nn.Sequential(
            CausalConv1d(in_c, out_c, k, dilation=dilation),
            nn.BatchNorm1d(out_c),
            nn.ReLU(inplace=True),
            CausalConv1d(out_c, out_c, k, dilation=dilation),
            nn.BatchNorm1d(out_c),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class CausalVanillaNet1D(nn.Module):
    """Causal skip-connected dilated 1D network (causal counterpart to VanillaUNet1D)."""

    def __init__(self, in_channels=18, num_classes=12, features=(32, 64, 128, 128)):
        super().__init__()
        self.e1 = CausalDoubleConv1D(in_channels, features[0], k=5, dilation=1)
        self.e2 = CausalDoubleConv1D(features[0], features[1], k=5, dilation=2)
        self.e3 = CausalDoubleConv1D(features[1], features[2], k=5, dilation=4)
        self.bottle = CausalDoubleConv1D(features[2], features[3], k=5, dilation=8)
        self.d3 = CausalDoubleConv1D(features[3] + features[2], features[2], k=5, dilation=4)
        self.d2 = CausalDoubleConv1D(features[2] + features[1], features[1], k=5, dilation=2)
        self.d1 = CausalDoubleConv1D(features[1] + features[0], features[0], k=5, dilation=1)
        self.head = nn.Conv1d(features[0], num_classes, 1)

    def forward(self, x):
        s1 = self.e1(x)
        s2 = self.e2(s1)
        s3 = self.e3(s2)
        b = self.bottle(s3)
        h = self.d3(torch.cat([b, s3], dim=1))
        h = self.d2(torch.cat([h, s2], dim=1))
        h = self.d1(torch.cat([h, s1], dim=1))
        return self.head(h)


class CausalResidualConvBlock1D(nn.Module):
    """Strictly causal 1D residual block."""

    def __init__(self, in_c, out_c, k=5, dilation=1, dropout=0.12):
        super().__init__()
        self.conv1 = CausalConv1d(in_c, out_c, k, dilation=dilation)
        self.bn1 = nn.BatchNorm1d(out_c)
        self.relu = nn.ReLU(inplace=True)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.conv2 = CausalConv1d(out_c, out_c, k, dilation=dilation)
        self.bn2 = nn.BatchNorm1d(out_c)
        self.skip = nn.Conv1d(in_c, out_c, 1) if in_c != out_c else nn.Identity()

    def forward(self, x):
        h = self.drop(self.relu(self.bn1(self.conv1(x))))
        return self.relu(self.bn2(self.conv2(h)) + self.skip(x))


class CausalResNet1D(nn.Module):
    """Causal multi-dilation ResNet1D used in causal 18-Ch vs. 24-Ch SHAP ablation."""

    def __init__(self, in_channels=18, num_classes=12, base_c=48):
        super().__init__()
        c1, c2, c3, c4 = base_c, base_c * 2, base_c * 3, base_c * 4
        self.enc1 = CausalResidualConvBlock1D(in_channels, c1, k=5, dilation=1)
        self.enc2 = CausalResidualConvBlock1D(c1, c2, k=5, dilation=2)
        self.enc3 = CausalResidualConvBlock1D(c2, c3, k=5, dilation=4)
        self.bottle = CausalResidualConvBlock1D(c3, c4, k=5, dilation=8)
        self.dec3 = CausalResidualConvBlock1D(c4 + c3, c3, k=5, dilation=4)
        self.dec2 = CausalResidualConvBlock1D(c3 + c2, c2, k=5, dilation=2)
        self.dec1 = CausalResidualConvBlock1D(c2 + c1, c1, k=5, dilation=1)
        self.head = nn.Conv1d(c1, num_classes, 1)

    def forward(self, x):
        s1 = self.enc1(x)
        s2 = self.enc2(s1)
        s3 = self.enc3(s2)
        b = self.bottle(s3)
        h = self.dec3(torch.cat([b, s3], dim=1))
        h = self.dec2(torch.cat([h, s2], dim=1))
        h = self.dec1(torch.cat([h, s1], dim=1))
        return self.head(h)


class CausalMS_SE_WaveNet_GRU(nn.Module):
    """Causal 24-Ch multi-scale SE residual network with unidirectional GRU."""

    def __init__(self, in_channels=24, num_classes=12, base_c=48):
        super().__init__()
        c1, c2, c3 = base_c, base_c * 2, base_c * 3
        self.enc1 = CausalMultiScaleSEResBlock1D(in_channels, c1, dilation_large=1)
        self.enc2 = CausalMultiScaleSEResBlock1D(c1, c2, dilation_large=2)
        self.enc3 = CausalMultiScaleSEResBlock1D(c2, c3, dilation_large=4)
        self.bottle = CausalMultiScaleSEResBlock1D(c3, c3, dilation_large=8, dropout=0.15)
        self.gru = nn.GRU(c3, c3, num_layers=2, batch_first=True, bidirectional=False, dropout=0.15)
        self.norm = nn.BatchNorm1d(c3)
        self.dec2 = CausalMultiScaleSEResBlock1D(c3 + c2, c2, dilation_large=2)
        self.dec1 = CausalMultiScaleSEResBlock1D(c2 + c1, c1, dilation_large=1)
        self.head = nn.Sequential(
            CausalConv1d(c1, c1, kernel_size=3),
            nn.SiLU(inplace=True),
            nn.Conv1d(c1, num_classes, 1),
        )

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        b_in = self.bottle(e3)
        b_g, _ = run_rnn_contiguous(self.gru, b_in.transpose(1, 2))
        b = F.silu(self.norm(b_in + b_g.transpose(1, 2)))
        d2 = self.dec2(torch.cat([b, e2], dim=1))
        d1 = self.dec1(torch.cat([d2, e1], dim=1))
        return self.head(d1)


class CausalArchD_OmniScale24Ch(nn.Module):
    """Causal Arch D: step-causal 24-Ch multi-dilation SE stack + unidirectional GRU."""

    def __init__(self, in_channels=24, num_classes=12):
        super().__init__()
        c1, c2, c3, c4 = 32, 64, 128, 192
        self.enc1 = CausalMultiScaleSEResBlock1D(in_channels, c1, k_large=7, dilation_large=1, dropout=0.05)
        self.enc2 = CausalMultiScaleSEResBlock1D(c1, c2, k_large=7, dilation_large=4, dropout=0.08)
        self.enc3 = CausalMultiScaleSEResBlock1D(c2, c3, k_large=7, dilation_large=16, dropout=0.10)
        self.enc4 = CausalMultiScaleSEResBlock1D(c3, c4, k_large=7, dilation_large=64, dropout=0.12)
        self.bottle = CausalMultiScaleSEResBlock1D(c4, c4, k_large=7, dilation_large=128, dropout=0.15)
        self.gru = nn.GRU(c4, c4, num_layers=2, batch_first=True, bidirectional=False, dropout=0.15)
        self.norm = nn.BatchNorm1d(c4)
        self.dec3 = CausalMultiScaleSEResBlock1D(c4 + c3, c3, k_large=5, dilation_large=4, dropout=0.08)
        self.dec2 = CausalMultiScaleSEResBlock1D(c3 + c2, c2, k_large=5, dilation_large=2, dropout=0.05)
        self.dec1 = CausalMultiScaleSEResBlock1D(c2 + c1, c1, k_large=5, dilation_large=1, dropout=0.05)
        self.head = nn.Sequential(
            CausalConv1d(c1, c1, kernel_size=5),
            nn.SiLU(inplace=True),
            nn.Conv1d(c1, num_classes, 1),
        )

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        b_in = self.bottle(e4)
        b_g, _ = run_rnn_contiguous(self.gru, b_in.transpose(1, 2))
        b = F.silu(self.norm(b_in + b_g.transpose(1, 2)))
        d3 = self.dec3(torch.cat([b, e3], dim=1))
        d2 = self.dec2(torch.cat([d3, e2], dim=1))
        d1 = self.dec1(torch.cat([d2, e1], dim=1))
        return self.head(d1)


class CausalArchC_Quantum100Net(nn.Module):
    """Causal Arch C neural branch: frame-causal SE-ResNet + unidirectional GRU + causal attention."""

    def __init__(self, in_c=116, num_classes=12, d_model=160):
        super().__init__()
        self.stem = nn.Sequential(
            CausalConv1d(in_c, d_model, kernel_size=3),
            nn.BatchNorm1d(d_model),
            nn.SiLU(inplace=True),
        )
        self.enc1 = CausalMultiScaleSEResBlock1D(d_model, d_model, k_large=5, dilation_large=1, dropout=0.15)
        self.enc2 = CausalMultiScaleSEResBlock1D(d_model, d_model * 2, k_large=5, dilation_large=2, dropout=0.15)
        c_b = d_model * 2
        self.gru = nn.GRU(c_b, c_b, num_layers=3, batch_first=True, bidirectional=False, dropout=0.20)
        self.attn = nn.MultiheadAttention(embed_dim=c_b, num_heads=4, dropout=0.15, batch_first=True)
        self.norm_b = nn.LayerNorm(c_b)
        self.dec = CausalMultiScaleSEResBlock1D(c_b + d_model, d_model, k_large=3, dilation_large=1, dropout=0.10)
        self.head_gru = nn.GRU(d_model, d_model, num_layers=1, batch_first=True, bidirectional=False)
        self.head_fc = nn.Linear(d_model, num_classes)

    def forward(self, x):
        s0 = self.stem(x)
        e1 = self.enc1(s0)
        e2 = self.enc2(e1)
        b_in = e2.transpose(1, 2).contiguous()
        g_out, _ = run_rnn_contiguous(self.gru, b_in)
        mask = _causal_attn_mask(g_out.shape[1], x.device)
        a_out, _ = self.attn(g_out, g_out, g_out, attn_mask=mask)
        b_out = self.norm_b(b_in + g_out + a_out).transpose(1, 2)
        d1 = self.dec(torch.cat([b_out, e1], dim=1))
        h_seq, _ = run_rnn_contiguous(self.head_gru, d1.transpose(1, 2))
        return self.head_fc(d1.transpose(1, 2) + h_seq).transpose(1, 2)


class _CausalQ100BackboneBase(nn.Module):
    """Shared frame-causal 5x5x4=100 downsampling trunk with unidirectional GRU + causal attention."""

    def __init__(self, in_channels=18, num_classes=12, use_pyramid=False):
        super().__init__()
        c1, c2, c3, c4 = 32, 64, 128, 256
        self.enc1 = CausalMultiScaleSEResBlock1D(in_channels, c1, k_large=7, dilation_large=1, dropout=0.05)
        self.pool1 = CausalDualPool1D(c1, stride=5)
        self.enc2 = CausalMultiScaleSEResBlock1D(c1, c2, k_large=7, dilation_large=2, dropout=0.08)
        self.pool2 = CausalDualPool1D(c2, stride=5)
        self.enc3 = CausalMultiScaleSEResBlock1D(c2, c3, k_large=7, dilation_large=2, dropout=0.10)
        self.pool3 = CausalDualPool1D(c3, stride=4)  # 5 * 5 * 4 = 100 exact causal frame
        self.enc4 = CausalMultiScaleSEResBlock1D(c3, c4, k_large=5, dilation_large=1, dropout=0.12)
        self.use_pyramid = use_pyramid
        if use_pyramid:
            q_c = c4 // 4
            self.p_d1 = CausalConv1d(c4, q_c, 3, dilation=1)
            self.p_d2 = CausalConv1d(c4, q_c, 3, dilation=2)
            self.p_d4 = CausalConv1d(c4, q_c, 3, dilation=4)
            self.p_d8 = CausalConv1d(c4, q_c, 3, dilation=8)
            self.p_bn = nn.BatchNorm1d(c4)
            self.p_se = CausalSEBlock1D(c4)
            num_gru = 3
        else:
            self.bottle_conv = CausalMultiScaleSEResBlock1D(c4, c4, k_large=5, dilation_large=4, dropout=0.15)
            num_gru = 2
        self.gru = nn.GRU(c4, c4, num_layers=num_gru, batch_first=True, bidirectional=False, dropout=0.15)
        self.attn = nn.MultiheadAttention(embed_dim=c4, num_heads=4, dropout=0.10, batch_first=True)
        self.norm = nn.LayerNorm(c4)
        self.aux_q100_head = nn.Linear(c4, num_classes)
        self.aux_bnd_head = nn.Linear(c4, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        e4 = self.enc4(self.pool3(e3))
        if self.use_pyramid:
            ctx = F.silu(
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
        else:
            ctx = self.bottle_conv(e4)
        b_in = ctx.transpose(1, 2).contiguous()
        b_g, _ = run_rnn_contiguous(self.gru, b_in)
        mask = _causal_attn_mask(b_g.shape[1], x.device)
        b_a, _ = self.attn(b_g, b_g, b_g, attn_mask=mask)
        feat = self.norm(b_in + b_g + b_a)
        logits_q = self.aux_q100_head(feat).transpose(1, 2)
        logits_b = self.aux_bnd_head(feat).squeeze(-1)
        return logits_q, logits_b


class CausalArchA_Clock100x(_CausalQ100BackboneBase):
    """Causal Arch A: frame-causal 100x deep bottleneck with multi-scale causal convolutions."""

    def __init__(self, in_channels=18, num_classes=12):
        super().__init__(in_channels=in_channels, num_classes=num_classes, use_pyramid=False)


class CausalArchB_Pyramid100x(_CausalQ100BackboneBase):
    """Causal Arch B: frame-causal 100x dilated-pyramid edge backbone."""

    def __init__(self, in_channels=18, num_classes=12):
        super().__init__(in_channels=in_channels, num_classes=num_classes, use_pyramid=True)


def verify_model_prefix_causality(
    model, channels, seq_len=400, split_idx=200, is_channels_first=True, device=None, frame_out=False
):
    """Assert empirically that perturbing future steps >= split_idx leaves outputs < split_idx unchanged."""
    model.eval()
    dev = device or next(model.parameters()).device
    torch.manual_seed(0)
    x_a = torch.randn((1, channels, seq_len) if is_channels_first else (1, seq_len, channels), device=dev)
    x_b = x_a.clone()
    if is_channels_first:
        x_b[:, :, split_idx:] += 5.0 * torch.randn_like(x_b[:, :, split_idx:])
    else:
        x_b[:, split_idx:, :] += 5.0 * torch.randn_like(x_b[:, split_idx:, :])

    with torch.no_grad():
        out_a = model(x_a)
        out_b = model(x_b)
        if isinstance(out_a, tuple):
            out_a, out_b = out_a[0], out_b[0]
        check_end = (split_idx // 100) if frame_out else split_idx
        if is_channels_first or frame_out:
            diff = (out_a[:, :, :check_end] - out_b[:, :, :check_end]).abs().max().item()
        else:
            diff = (out_a[:, :check_end, :] - out_b[:, :check_end, :]).abs().max().item()
    assert diff < 1e-5, f"Causality violation on {type(model).__name__}: max diff={diff:.3e}"
    return diff
