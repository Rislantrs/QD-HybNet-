"""Lightweight single-backbone Causal Duration-Aware Segmenter (CDAS) and calibration."""

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .causal_models import (
    CausalConv1d,
    CausalDilatedWaveBlock,
    CausalMultiScaleSEResBlock1D,
    CausalSEBlock1D,
    run_rnn_contiguous,
)


class CDASBackbone(nn.Module):
    """Single lightweight causal dilated-TCN + unidirectional GRU dual-head segmenter.

    Operates strictly on 18 causal core channels at native 1x resolution without SHAP
    pre-selection or hardcoded Q-stride downsampling inside the network weights.
    """

    def __init__(
        self,
        in_channels=18,
        num_scenarios=12,
        num_regimes=3,
        base_c=48,
        n_dilations=4,
        dropout=0.12,
    ):
        super().__init__()
        self.stem = CausalMultiScaleSEResBlock1D(
            in_channels, base_c, k_large=5, dilation_large=1, dropout=dropout * 0.5
        )
        blocks = []
        for idx in range(n_dilations):
            dil = 4**idx
            blocks.append(
                CausalMultiScaleSEResBlock1D(
                    base_c, base_c, k_large=5, dilation_large=dil, dropout=dropout
                )
            )
        self.tcn_stack = nn.ModuleList(blocks)

        q_c = max(8, base_c // 4)
        p_out = q_c * 4
        self.pyr_branches = nn.ModuleList(
            [CausalConv1d(base_c, q_c, kernel_size=3, dilation=d) for d in (1, 2, 4, 8)]
        )
        self.pyr_proj = (
            nn.Conv1d(p_out, base_c, 1) if p_out != base_c else nn.Identity()
        )
        self.pyr_bn = nn.BatchNorm1d(base_c)
        self.pyr_se = CausalSEBlock1D(base_c)

        self.gru = nn.GRU(
            base_c,
            base_c,
            num_layers=2,
            batch_first=True,
            bidirectional=False,
            dropout=dropout,
        )
        self.post_norm = nn.LayerNorm(base_c)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        self.scenario_head = nn.Conv1d(base_c, num_scenarios, kernel_size=1)
        self.regime_head = nn.Conv1d(base_c, num_regimes, kernel_size=1)

    def forward(self, x):
        h = self.stem(x)
        skip_sum = h
        for block in self.tcn_stack:
            h = block(h)
            skip_sum = skip_sum + h

        pyr_cat = torch.cat([br(h) for br in self.pyr_branches], dim=1)
        pyr = self.pyr_se(self.pyr_bn(self.pyr_proj(pyr_cat)))
        ctx = F.silu(skip_sum + pyr)

        ctx_t = ctx.transpose(1, 2).contiguous()
        gru_out, _ = run_rnn_contiguous(self.gru, ctx_t)
        feat = self.post_norm(ctx_t + gru_out).transpose(1, 2)
        feat = self.drop(feat)
        return self.scenario_head(feat), self.regime_head(feat)


class CDAS_TCN_DualHead(nn.Module):
    """Fast pure-convolutional strictly causal WaveNet-TCN + SE dual-head segmenter.

    Replaces serial GRU bottlenecks with skip-aggregated causal dilated convolutions
    (expansive receptive field across dilations 1..2^(n_blocks-1)) for ~1 ms/1k inference.
    """

    def __init__(
        self,
        in_channels=18,
        num_scenarios=12,
        num_regimes=3,
        base_c=96,
        n_blocks=7,
        dropout=0.10,
    ):
        super().__init__()
        self.stem = CausalConv1d(in_channels, base_c, kernel_size=3, dilation=1)
        self.stem_bn = nn.BatchNorm1d(base_c)
        self.blocks = nn.ModuleList(
            [
                CausalDilatedWaveBlock(base_c, base_c, dilation=2**idx, k=5)
                for idx in range(n_blocks)
            ]
        )
        self.post_se = CausalSEBlock1D(base_c)
        self.post_proj = nn.Sequential(
            CausalConv1d(base_c, base_c, kernel_size=3, dilation=1),
            nn.BatchNorm1d(base_c),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
        )
        self.scenario_head = nn.Conv1d(base_c, num_scenarios, kernel_size=1)
        self.regime_head = nn.Conv1d(base_c, num_regimes, kernel_size=1)

    def forward(self, x):
        h = F.silu(self.stem_bn(self.stem(x)))
        skip_sum = h
        for block in self.blocks:
            h = block(h)
            skip_sum = skip_sum + h
        feat = self.post_proj(self.post_se(skip_sum / (len(self.blocks) + 1)))
        return self.scenario_head(feat), self.regime_head(feat)


class CausalInceptionStem1D(nn.Module):
    """Multi-scale causal stem combining parallel kernel sizes {3, 7, 15}."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        b_c = max(16, out_channels // 3)
        rem_c = out_channels - 2 * b_c
        self.b3 = CausalConv1d(in_channels, b_c, kernel_size=3, dilation=1)
        self.b7 = CausalConv1d(in_channels, b_c, kernel_size=7, dilation=1)
        self.b15 = CausalConv1d(in_channels, rem_c, kernel_size=15, dilation=1)
        self.bn = nn.BatchNorm1d(out_channels)

    def forward(self, x):
        out = torch.cat([self.b3(x), self.b7(x), self.b15(x)], dim=1)
        return F.silu(self.bn(out))


class CausalMultiHorizonPool1D(nn.Module):
    """Exact O(N) causal backward sliding-window mean pooling over long horizons."""

    def __init__(self, channels, windows=(150, 600, 1800)):
        super().__init__()
        self.windows = tuple(int(w) for w in windows)
        self.proj = nn.Sequential(
            nn.Conv1d(channels * (1 + len(self.windows)), channels, kernel_size=1),
            nn.BatchNorm1d(channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x):
        orig_dtype = x.dtype
        x_f = x.float()
        t_len = x_f.shape[-1]
        csum = torch.cumsum(x_f, dim=-1)
        zeros_1 = torch.zeros_like(csum[:, :, :1])
        csum_pad = torch.cat([zeros_1, csum], dim=-1)
        feats = [x]
        idx = torch.arange(1, t_len + 1, device=x.device, dtype=torch.float32).view(1, 1, -1)
        for win in self.windows:
            shifted = F.pad(csum_pad[:, :, :-win], (win, 0)) if t_len >= win else torch.zeros_like(csum_pad)
            denom = torch.clamp(idx, max=float(win))
            win_mean = ((csum - shifted[:, :, 1:]) / denom).to(orig_dtype)
            feats.append(win_mean)
        return self.proj(torch.cat(feats, dim=1))


class CDAS_TCN_V3(nn.Module):
    """Unified single-backbone CDAS V3: Multi-scale causal dilated TCN + O(N) long-horizon context.

    Strictly causal at step level (~1.5-2.5 ms/1k GPU) with auxiliary boundary supervision
    for sharper transition localization in both streaming AQM and offline HSMM decoding.
    """

    def __init__(
        self,
        in_channels=30,
        num_scenarios=12,
        num_regimes=3,
        base_c=112,
        n_blocks=9,
        dropout=0.10,
    ):
        super().__init__()
        self.stem = CausalInceptionStem1D(in_channels, base_c)
        self.blocks = nn.ModuleList(
            [
                CausalDilatedWaveBlock(base_c, base_c, dilation=2**idx, k=5)
                for idx in range(n_blocks)
            ]
        )
        self.horizon_pool = CausalMultiHorizonPool1D(base_c, windows=(150, 600, 1800))
        self.post_se = CausalSEBlock1D(base_c)
        self.post_proj = nn.Sequential(
            CausalConv1d(base_c, base_c, kernel_size=3, dilation=1),
            nn.BatchNorm1d(base_c),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
        )
        self.scenario_head = nn.Conv1d(base_c, num_scenarios, kernel_size=1)
        self.regime_head = nn.Conv1d(base_c, num_regimes, kernel_size=1)
        self.boundary_head = nn.Conv1d(base_c, 1, kernel_size=1)

    def forward_all(self, x):
        """Return (scenario_logits, regime_logits, boundary_logits)."""
        h = self.stem(x)
        skip_sum = h
        for block in self.blocks:
            h = block(h)
            skip_sum = skip_sum + h
        fused = self.horizon_pool(skip_sum / (len(self.blocks) + 1))
        feat = self.post_proj(self.post_se(fused))
        return (
            self.scenario_head(feat),
            self.regime_head(feat),
            self.boundary_head(feat).squeeze(1),
        )

    def forward(self, x, return_boundary=False):
        s_log, r_log, b_log = self.forward_all(x)
        if return_boundary:
            return s_log, r_log, b_log
        return s_log, r_log


def verify_cdas_dual_head_causality(model, channels=18, seq_len=400, split_idx=200, device=None):
    """Assert zero future sensitivity for scenario, regime, and optional boundary heads."""
    model.eval()
    dev = device or next(model.parameters()).device
    torch.manual_seed(0)
    x_a = torch.randn(1, channels, seq_len, device=dev)
    x_b = x_a.clone()
    x_b[:, :, split_idx:] += 5.0 * torch.randn_like(x_b[:, :, split_idx:])

    with torch.no_grad():
        if hasattr(model, "forward_all"):
            sa, ra, ba = model.forward_all(x_a)
            sb, rb, bb = model.forward_all(x_b)
            diff_b = (ba[:, :split_idx] - bb[:, :split_idx]).abs().max().item()
        else:
            sa, ra = model(x_a)
            sb, rb = model(x_b)
            diff_b = 0.0
        diff_s = (sa[:, :, :split_idx] - sb[:, :, :split_idx]).abs().max().item()
        diff_r = (ra[:, :, :split_idx] - rb[:, :, :split_idx]).abs().max().item()
    max_diff = max(diff_s, diff_r, diff_b)
    assert max_diff < 1e-5, f"CDAS causality violation: max diff={max_diff:.3e}"
    return max_diff


def compute_ece_and_nll(probs, y_true, n_bins=15):
    """Compute Negative Log-Likelihood and Expected Calibration Error (ECE)."""
    probs_arr = np.asarray(probs, dtype=np.float64)
    y_arr = np.asarray(y_true, dtype=np.int64)
    eps = 1e-12
    true_p = np.clip(probs_arr[np.arange(len(y_arr)), y_arr], eps, 1.0)
    nll = float(-np.mean(np.log(true_p)))

    conf = np.max(probs_arr, axis=1)
    pred = np.argmax(probs_arr, axis=1)
    acc = (pred == y_arr).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (conf >= lo) & (conf <= hi if i == n_bins - 1 else conf < hi)
        if np.any(mask):
            ece += float(np.mean(mask)) * abs(float(np.mean(acc[mask])) - float(np.mean(conf[mask])))
    return {"nll": round(nll, 4), "ece": round(ece, 4)}


class DualHeadTemperatureScaler:
    """Post-hoc temperature scaling fitted exclusively on validation logits."""

    def __init__(self):
        self.t_scen = 1.0
        self.t_reg = 1.0

    @staticmethod
    def _fit_one_temperature(logits_np, y_np):
        t_grid = np.linspace(0.5, 3.0, 51)
        y_idx = np.arange(len(y_np))
        best_t, best_nll = 1.0, float("inf")
        for temp in t_grid:
            scaled = logits_np / temp
            scaled = scaled - np.max(scaled, axis=1, keepdims=True)
            exp_s = np.exp(scaled)
            probs = exp_s / np.sum(exp_s, axis=1, keepdims=True)
            nll = -float(np.mean(np.log(np.clip(probs[y_idx, y_np], 1e-12, 1.0))))
            if nll < best_nll:
                best_nll = nll
                best_t = float(temp)
        return best_t

    def fit(self, logits_scen_val, logits_reg_val, y_scen_val):
        """Fit temperatures T_scen and T_reg by minimizing validation NLL."""
        y_reg_val = np.asarray(y_scen_val, dtype=np.int64) // 4
        # Subsample uniformly if huge so temperature search is instant
        step = max(1, len(y_scen_val) // 100000)
        self.t_scen = self._fit_one_temperature(logits_scen_val[::step], y_scen_val[::step])
        self.t_reg = self._fit_one_temperature(logits_reg_val[::step], y_reg_val[::step])
        return self

    @staticmethod
    def apply_softmax(logits_np, temp):
        """Convert (N, C) logits to calibrated probabilities with temperature scalar."""
        scaled = logits_np / max(0.1, float(temp))
        scaled = scaled - np.max(scaled, axis=1, keepdims=True)
        exp_s = np.exp(scaled)
        return (exp_s / np.sum(exp_s, axis=1, keepdims=True)).astype(np.float32)

    def transform_probs(self, logits_scen, logits_reg):
        """Return calibrated (scenario_probs, regime_probs) pair."""
        return (
            self.apply_softmax(logits_scen, self.t_scen),
            self.apply_softmax(logits_reg, self.t_reg),
        )
