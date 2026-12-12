"""Unified CDAS V3 pipeline: 30-Ch causal features, Arch-A teacher KD, and dual-mode eval."""

import math
import os
import random
import time

import numpy as np
import optuna
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

from .cdas_model import (
    CDAS_TCN_V3,
    DualHeadTemperatureScaler,
    compute_ece_and_nll,
)
from .cdas_pipeline import calibrate_aqm_confidence_gate
from .cdas_v3_eval import decode_cdas_v3_predictions, infer_cdas_v3_full_trace
from .data import seed_everything
from .evaluation import (
    compute_segmentation_metrics,
    measure_gpu_sync,
    pool_row_probs_to_quantum100,
)
from .features import CDAS_30_CHANNELS, extract_telemetry_features
from .hsmm_core import estimate_hsmm_priors_from_labels
from .models import QuantumAlignedOmniScaleV2
from .training import (
    average_state_dicts,
    finalize_swa_weights,
    update_swa_accumulator,
)


def fit_cdas_v3_scaler_and_priors(train_files, loader_fn, channels=CDAS_30_CHANNELS, seed=42):
    """Estimate HSMM priors and StandardScaler strictly from training files (30 causal channels)."""
    del seed
    ch_list = list(channels)
    label_seqs, samples = [], []
    for f in train_files:
        feat_df = extract_telemetry_features(
            loader_fn(f), include_tabular_extras=False, causal=True, include_cdas_extras=True
        )
        label_seqs.append(feat_df["label"].values.astype(np.int64).tolist())
        step = max(1, len(feat_df) // 5000)
        samples.append(feat_df[ch_list].fillna(0).iloc[::step].values)

    scaler = StandardScaler().fit(np.vstack(samples))
    priors = estimate_hsmm_priors_from_labels(label_seqs, num_classes=12)
    print(
        f"Train-Only Priors ({len(ch_list)}-Ch) -> Q_est={priors['Q_est']} ({priors['grid_mode']}), "
        f"D_min_est={priors['D_min_est']}"
    )
    return scaler, priors


def prepare_cdas_v3_partitions(
    train_files, val_files, test_files, loader_fn, scaler, channels=CDAS_30_CHANNELS
):
    """Extract strictly causal 30-Ch full-trace tensors and DataFrames across train/val/test."""
    ch_list = list(channels)
    train_tensors, val_tensors, val_file_dfs, test_file_dfs, y_test_list = [], [], [], [], []
    for f in train_files:
        w_df = extract_telemetry_features(
            loader_fn(f), include_tabular_extras=False, causal=True, include_cdas_extras=True
        )
        x_m = scaler.transform(w_df[ch_list].fillna(0).values).T.astype(np.float32)
        train_tensors.append((x_m, w_df["label"].values.astype(np.int64)))

    for f in val_files:
        w_df = extract_telemetry_features(
            loader_fn(f), include_tabular_extras=False, causal=True, include_cdas_extras=True
        )
        x_m = scaler.transform(w_df[ch_list].fillna(0).values).T.astype(np.float32)
        val_tensors.append((x_m, w_df["label"].values.astype(np.int64)))
        val_file_dfs.append((os.path.basename(f).replace(".csv", ""), w_df))

    for f in test_files:
        df_f = extract_telemetry_features(
            loader_fn(f), include_tabular_extras=False, causal=True, include_cdas_extras=True
        )
        test_file_dfs.append((os.path.basename(f).replace(".csv", ""), df_f))
        y_test_list.append(df_f["label"].values.astype(np.int64))

    return {
        "train_tensors": train_tensors,
        "val_tensors": val_tensors,
        "val_file_dfs": val_file_dfs,
        "test_file_dfs": test_file_dfs,
        "unified_y_test": np.concatenate(y_test_list),
    }


class CachedDistillSegmentDataset(Dataset):
    """Windowed dataset pairing causal traces, ground-truth labels, and cached teacher logits."""

    def __init__(self, trace_list, teacher_logits_list=None, seq_len=8192, stride=2048, n_channels=30):
        self.samples = []
        for t_idx, (x_m, _) in enumerate(trace_list):
            n_t = x_m.shape[1]
            starts = list(range(0, max(1, n_t - seq_len + 1), stride))
            tail = max(0, n_t - seq_len)
            if starts[-1] != tail:
                starts.append(tail)
            for st in starts:
                self.samples.append((t_idx, st))
        self.traces = trace_list
        self.teacher_logits = teacher_logits_list
        self.seq_len = seq_len
        self.n_channels = n_channels

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        t_idx, st = self.samples[idx]
        x_m, y_v = self.traces[t_idx]
        chunk_x = torch.tensor(x_m[: self.n_channels, st : st + self.seq_len], dtype=torch.float32)
        chunk_y = torch.tensor(y_v[st : st + self.seq_len], dtype=torch.long)
        if self.teacher_logits is not None:
            t_log = self.teacher_logits[t_idx][:, st : st + self.seq_len].float()
            return chunk_x, chunk_y, t_log
        return chunk_x, chunk_y


def _amp_autocast(device, enabled):
    """Return compatible CUDA AMP autocast context across PyTorch versions."""
    use_cuda = enabled and device.type == "cuda"
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast("cuda", enabled=use_cuda)
    return torch.cuda.amp.autocast(enabled=use_cuda)


def _make_grad_scaler(device, enabled):
    use_cuda = enabled and device.type == "cuda"
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=use_cuda)
    return torch.cuda.amp.GradScaler(enabled=use_cuda)


def _forward_arch_a_aligned(model, x_np, align_stride, n_channels, device, use_amp=True):
    x_core = x_np[:n_channels]
    n_pts = x_core.shape[1]
    pad_len = (align_stride - (n_pts % align_stride)) % align_stride
    x_pad = np.pad(x_core, ((0, 0), (0, pad_len)), mode="edge") if pad_len > 0 else x_core
    bx = torch.tensor(x_pad, dtype=torch.float32, device=device).unsqueeze(0)
    with _amp_autocast(device, use_amp):
        orow, oq, ob = model(bx)
    m_pts = math.ceil(n_pts / 100)
    return orow[:, :, :n_pts], oq[:, :, :m_pts], ob[:, :m_pts]


def train_strong_arch_a_teacher(
    train_tensors,
    val_file_dfs,
    global_scaler,
    device,
    channels=CDAS_30_CHANNELS,
    seed=42,
    epochs=34,
):
    """Train Arch A (QuantumAlignedOmniScaleV2) strictly on TRAIN_FILES and cache soft train logits."""
    seed_everything(seed)
    ch_list = list(channels)
    n_ch = len(ch_list)
    align_stride = 400
    use_amp = device.type == "cuda"

    teacher = QuantumAlignedOmniScaleV2(in_channels=n_ch, num_classes=12).to(device)
    crit_smooth = nn.CrossEntropyLoss(label_smoothing=0.03)
    crit_bnd = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([10.0], device=device))
    opt = optim.AdamW(teacher.parameters(), lr=2.2e-3, weight_decay=1.5e-4)
    sched = optim.lr_scheduler.SequentialLR(
        opt,
        [
            optim.lr_scheduler.LinearLR(opt, 0.2, 1.0, 4),
            optim.lr_scheduler.CosineAnnealingLR(opt, max(1, epochs - 4), 1e-5),
        ],
        [4],
    )
    grad_scaler = _make_grad_scaler(device, use_amp)

    trace_indices = list(range(len(train_tensors)))
    swa_state, swa_n = None, 0
    measure_gpu_sync()
    t0 = time.perf_counter()

    for epoch in range(1, epochs + 1):
        teacher.train()
        random.shuffle(trace_indices)
        for idx in trace_indices:
            x_m, y_v = train_tensors[idx]
            s_row = random.randint(0, 3) * 100
            x_aug, y_aug = x_m[:n_ch, s_row:], y_v[s_row:]
            if random.random() < 0.5:
                x_aug = np.ascontiguousarray(x_aug[:, ::-1])
                y_aug = np.ascontiguousarray(y_aug[::-1])
            yq_aug = y_aug[: math.ceil(len(y_aug) / 100) * 100 : 100]
            bnd_t = np.zeros(len(yq_aug), dtype=np.float32)
            bnd_t[1:] = (yq_aug[1:] != yq_aug[:-1]).astype(np.float32)

            opt.zero_grad()
            with _amp_autocast(device, use_amp):
                out_r, out_q, out_b = _forward_arch_a_aligned(
                    teacher, x_aug, align_stride, n_ch, device, use_amp=use_amp
                )
                loss = (
                    0.68 * crit_smooth(out_r, torch.tensor(y_aug, dtype=torch.long, device=device).unsqueeze(0))
                    + 0.24 * crit_smooth(out_q, torch.tensor(yq_aug, dtype=torch.long, device=device).unsqueeze(0))
                    + 0.08 * crit_bnd(out_b, torch.tensor(bnd_t, dtype=torch.float32, device=device).unsqueeze(0))
                )
            grad_scaler.scale(loss).backward()
            grad_scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(teacher.parameters(), 1.0)
            grad_scaler.step(opt)
            grad_scaler.update()
        sched.step()
        if epoch > epochs - 8:
            swa_state, swa_n = update_swa_accumulator(teacher, swa_state, swa_n)

    finalize_swa_weights(teacher, swa_state, swa_n, device)
    measure_gpu_sync()
    tr_t = time.perf_counter() - t0
    teacher.eval()

    # Evaluate teacher strictly on VAL_FILES
    val_preds, val_ys = [], []
    with torch.no_grad():
        for _, df_v in val_file_dfs:
            x_v = global_scaler.transform(df_v[ch_list].fillna(0).values).T[:n_ch].astype(np.float32)
            r1, _, _ = _forward_arch_a_aligned(teacher, x_v, align_stride, n_ch, device, use_amp=use_amp)
            r2, _, _ = _forward_arch_a_aligned(
                teacher, np.ascontiguousarray(x_v[:, ::-1]), align_stride, n_ch, device, use_amp=use_amp
            )
            p_row = 0.55 * torch.softmax(r1.float(), dim=1)[0].T.cpu().numpy() + 0.45 * torch.softmax(r2.float(), dim=1)[0].T.cpu().numpy()[::-1]
            val_preds.append(np.argmax(p_row, axis=1))
            val_ys.append(df_v["label"].values.astype(np.int64))
    vp, vy = np.concatenate(val_preds), np.concatenate(val_ys)
    val_acc = accuracy_score(vy, vp) * 100.0
    print(f"Strong Arch-A Teacher Ready (Train-Only) -> Time: {tr_t:.1f}s | Val Step Acc: {val_acc:.2f}%")

    # Cache full-trace forward+reverse TTA teacher logits over TRAIN_FILES (float16 CPU)
    cached_train_logits = []
    with torch.no_grad():
        for x_m, _ in train_tensors:
            x_in = x_m[:n_ch]
            r1, _, _ = _forward_arch_a_aligned(teacher, x_in, align_stride, n_ch, device, use_amp=use_amp)
            r2, _, _ = _forward_arch_a_aligned(
                teacher, np.ascontiguousarray(x_in[:, ::-1]), align_stride, n_ch, device, use_amp=use_amp
            )
            l_blend = 0.55 * r1.float()[0] + 0.45 * torch.flip(r2.float()[0], dims=[-1])
            cached_train_logits.append(l_blend.half().cpu())

    del teacher
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"Cached full-trace soft logits for {len(cached_train_logits)} training files.")
    return cached_train_logits, tr_t, val_acc


def _train_cdas_v3_student_core(
    train_tensors,
    val_tensors,
    params,
    device,
    teacher_logits_list=None,
    seed=42,
    epochs=32,
    seq_len=8192,
    stride=2048,
    n_channels=30,
):
    """Train unified CDAS_TCN_V3 using AMP FP16, cached full-trace teacher KD, and boundary loss."""
    seed_everything(seed)
    use_amp = device.type == "cuda"
    tr_ds = CachedDistillSegmentDataset(
        train_tensors, teacher_logits_list=teacher_logits_list, seq_len=seq_len, stride=stride, n_channels=n_channels
    )
    va_ds = CachedDistillSegmentDataset(
        val_tensors, teacher_logits_list=None, seq_len=seq_len, stride=4096, n_channels=n_channels
    )
    tr_loader = DataLoader(tr_ds, batch_size=16, shuffle=True, pin_memory=use_amp)
    va_loader = DataLoader(va_ds, batch_size=16, shuffle=False, pin_memory=use_amp)

    model = CDAS_TCN_V3(
        in_channels=n_channels,
        num_scenarios=12,
        num_regimes=3,
        base_c=int(params["base_c"]),
        n_blocks=int(params["n_blocks"]),
        dropout=float(params["dropout"]),
    ).to(device)

    crit_s = nn.CrossEntropyLoss(label_smoothing=0.03)
    crit_r = nn.CrossEntropyLoss(label_smoothing=0.02)
    crit_b = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([10.0], device=device))
    crit_val = nn.CrossEntropyLoss()

    opt = optim.AdamW(model.parameters(), lr=float(params["lr"]), weight_decay=1.5e-4)
    warmup_ep = min(3, max(1, epochs // 5))
    sched = optim.lr_scheduler.SequentialLR(
        opt,
        [
            optim.lr_scheduler.LinearLR(opt, 0.2, 1.0, warmup_ep),
            optim.lr_scheduler.CosineAnnealingLR(opt, max(1, epochs - warmup_ep), 1e-5),
        ],
        [warmup_ep],
    )
    grad_scaler = _make_grad_scaler(device, use_amp)

    lam_reg = float(params["lambda_regime"])
    lam_bnd = float(params.get("lambda_bnd", 0.08))
    alpha_kd = float(params.get("alpha_kd", 0.0)) if teacher_logits_list is not None else 0.0
    kd_temp = max(1.0, float(params.get("kd_temp", 2.0)))
    aug_noise = float(params.get("aug_noise", 0.03))
    ch_drop_p = float(params.get("ch_drop", 0.04))

    top3 = []
    measure_gpu_sync()
    t0 = time.perf_counter()

    for _ in range(epochs):
        model.train()
        for batch in tr_loader:
            if teacher_logits_list is not None:
                bx, by, bt = batch
                bt = bt.to(device, non_blocking=True)
            else:
                bx, by = batch
                bt = None
            bx = bx.to(device, non_blocking=True)
            by = by.to(device, non_blocking=True)

            # Mild causal-safe input regularization (pointwise noise + channel mask)
            if aug_noise > 0:
                bx = bx + aug_noise * torch.randn_like(bx)
            if ch_drop_p > 0:
                mask = (torch.rand(bx.shape[0], bx.shape[1], 1, device=device) > ch_drop_p).float()
                bx = bx * mask

            bnd_raw = torch.zeros_like(by, dtype=torch.float32)
            bnd_raw[:, 1:] = (by[:, 1:] != by[:, :-1]).float()
            bnd_tgt = F.max_pool1d(bnd_raw.unsqueeze(1), kernel_size=9, stride=1, padding=4).squeeze(1)

            opt.zero_grad()
            with _amp_autocast(device, use_amp):
                ls, lr_out, lb_out = model.forward_all(bx)
                ls_f, lr_f, lb_f = ls.float(), lr_out.float(), lb_out.float()
                ce_scen = crit_s(ls_f, by)
                ce_reg = crit_r(lr_f, by // 4)
                bce_bnd = crit_b(lb_f, bnd_tgt)
                if alpha_kd > 0.0 and bt is not None:
                    kd_loss = F.kl_div(
                        F.log_softmax(ls_f / kd_temp, dim=1),
                        F.softmax(bt.float() / kd_temp, dim=1),
                        reduction="none",
                    ).sum(dim=1).mean() * (kd_temp ** 2)
                    loss = (1.0 - alpha_kd) * ce_scen + alpha_kd * kd_loss + lam_reg * ce_reg + lam_bnd * bce_bnd
                else:
                    loss = ce_scen + lam_reg * ce_reg + lam_bnd * bce_bnd

            grad_scaler.scale(loss).backward()
            grad_scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            grad_scaler.step(opt)
            grad_scaler.update()
        sched.step()

        model.eval()
        val_losses = []
        with torch.no_grad():
            for bx, by in va_loader:
                bx = bx.to(device, non_blocking=True)
                by = by.to(device, non_blocking=True)
                with _amp_autocast(device, use_amp):
                    ls, lr_out = model(bx)
                    vl = crit_val(ls.float(), by) + lam_reg * crit_val(lr_out.float(), by // 4)
                val_losses.append(vl.item())
        mean_vl = float(np.mean(val_losses))
        if len(top3) < 3 or mean_vl < top3[-1][0]:
            top3.append((mean_vl, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}))
            top3.sort(key=lambda x: x[0])
            top3 = top3[:3]

    if top3:
        avg_sd = average_state_dicts([sd for _, sd in top3])
        model.load_state_dict({k: v.to(device) for k, v in avg_sd.items()})
    measure_gpu_sync()
    return model, time.perf_counter() - t0


def tune_cdas_v3_with_optuna(
    train_tensors,
    val_tensors,
    val_file_dfs,
    global_scaler,
    device,
    teacher_logits_list=None,
    channels=CDAS_30_CHANNELS,
    n_trials=10,
    tune_epochs=10,
    seed=42,
):
    """Optuna TPE tuning for unified CDAS_TCN_V3 strictly on VAL_FILES."""
    ch_list = list(channels)
    n_ch = len(ch_list)
    print(f"=== OPTUNA TPE TUNING: CDAS_TCN_V3 ({n_ch}-Ch, {n_trials} Trials, {tune_epochs} Epochs, Val-Only) ===")

    def objective(trial):
        params = {
            "base_c": trial.suggest_categorical("base_c", [96, 128]),
            "n_blocks": trial.suggest_categorical("n_blocks", [8, 9]),
            "dropout": trial.suggest_float("dropout", 0.06, 0.20),
            "lr": trial.suggest_float("lr", 1.2e-3, 3.2e-3, log=True),
            "lambda_regime": trial.suggest_float("lambda_regime", 0.25, 0.65),
            "lambda_bnd": trial.suggest_float("lambda_bnd", 0.04, 0.14),
            "alpha_kd": trial.suggest_float("alpha_kd", 0.15, 0.70) if teacher_logits_list is not None else 0.0,
            "kd_temp": trial.suggest_float("kd_temp", 1.5, 3.5) if teacher_logits_list is not None else 2.0,
        }
        mdl, _ = _train_cdas_v3_student_core(
            train_tensors, val_tensors, params, device,
            teacher_logits_list=teacher_logits_list, seed=seed, epochs=tune_epochs, n_channels=n_ch
        )
        y_true_v, y_pred_s, y_pred_r = [], [], []
        for _, df_v in val_file_dfs:
            ls, lr_out, _ = infer_cdas_v3_full_trace(mdl, df_v, global_scaler, device, channels=ch_list)
            y_true_v.append(df_v["label"].values.astype(np.int64))
            y_pred_s.append(np.argmax(ls, axis=1))
            y_pred_r.append(np.argmax(lr_out, axis=1))
        yt, ys, yr = np.concatenate(y_true_v), np.concatenate(y_pred_s), np.concatenate(y_pred_r)
        macro_f1 = f1_score(yt, ys, average="macro")
        reg_acc = accuracy_score(yt // 4, yr)
        del mdl
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return float(macro_f1 + 0.30 * reg_acc)

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    print(f"Best Val Score: {study.best_value:.4f} | Best Params: {study.best_params}")
    return study.best_params, study


def calibrate_offline_hsmm_on_val(val_scen_probs, val_y_list, priors):
    """Calibrate Offline HSMM (trans_scale, smooth_sigma, recency_weight) strictly on VAL_FILES."""
    q_est = priors["Q_est"]
    file_lens = [len(y) for y in val_y_list]
    y_all = np.concatenate(val_y_list)
    best_cfg = {"trans_scale": 1.0, "smooth_sigma": 0.0, "recency_weight": 0.0}
    best_obj = -1.0

    for rw in (0.0, 0.6, 1.2):
        for sig in (0.0, 0.35, 0.70):
            for ts in (0.6, 0.9, 1.2, 1.6, 2.0):
                preds = decode_cdas_v3_predictions(
                    val_scen_probs,
                    priors,
                    file_lens,
                    lookahead_lag=None,
                    trans_scale=ts,
                    smooth_sigma=sig,
                    recency_weight=rw,
                )
                pa = np.concatenate(preds)
                acc = accuracy_score(y_all, pa) * 100.0
                mf1 = f1_score(y_all, pa, average="macro") * 100.0
                obj = 0.60 * acc + 0.40 * mf1
                if obj > best_obj:
                    best_obj = obj
                    best_cfg = {"trans_scale": ts, "smooth_sigma": sig, "recency_weight": rw}
    print(f"Val-Calibrated Offline HSMM -> {best_cfg} | Val Score={best_obj:.2f}")
    return best_cfg


def run_cdas_v3_experiment(
    train_tensors,
    val_tensors,
    val_file_dfs,
    test_file_dfs,
    priors,
    best_params,
    global_scaler,
    device,
    teacher_logits_list=None,
    channels=CDAS_30_CHANNELS,
    seeds=(42, 101, 202, 303, 404),
    epochs=32,
    artifacts_dir="./reproducibility_artifacts_cdas_v3",
):
    """Run 5-seed CDAS V3 evaluation covering both causal streaming and calibrated offline HSMM."""
    os.makedirs(artifacts_dir, exist_ok=True)
    ch_list = list(channels)
    n_ch = len(ch_list)
    y_val_list = [df_v["label"].values.astype(np.int64) for _, df_v in val_file_dfs]
    y_test_list = [df_f["label"].values.astype(np.int64) for _, df_f in test_file_dfs]
    file_lens = [len(y) for y in y_test_list]
    unified_y = np.concatenate(y_test_list)
    q_est = priors["Q_est"]

    seed_rows = []
    best_val_score = -1.0
    selected_bundle = None
    selected_off_cfg = {"trans_scale": 1.0, "smooth_sigma": 0.0, "recency_weight": 0.0}

    for s_val in seeds:
        mdl, tr_t = _train_cdas_v3_student_core(
            train_tensors, val_tensors, best_params, device,
            teacher_logits_list=teacher_logits_list, seed=s_val, epochs=epochs, n_channels=n_ch
        )
        val_ls, val_lr = [], []
        for _, df_v in val_file_dfs:
            ls_v, lr_v, _ = infer_cdas_v3_full_trace(mdl, df_v, global_scaler, device, channels=ch_list)
            val_ls.append(ls_v)
            val_lr.append(lr_v)
        t_scaler = DualHeadTemperatureScaler().fit(np.vstack(val_ls), np.vstack(val_lr), np.concatenate(y_val_list))
        val_scen_probs = [t_scaler.apply_softmax(lv, t_scaler.t_scen) for lv in val_ls]
        val_reg_probs = [t_scaler.apply_softmax(lr_v, t_scaler.t_reg) for lr_v in val_lr]
        tau_conf = calibrate_aqm_confidence_gate(val_file_dfs, val_reg_probs)
        off_cfg = calibrate_offline_hsmm_on_val(val_scen_probs, y_val_list, priors)

        val_raw_acc = accuracy_score(
            np.concatenate(y_val_list), np.concatenate([np.argmax(vp, axis=1) for vp in val_scen_probs])
        ) * 100.0

        test_ls, test_lr, inf_t = [], [], 0.0
        for _, df_t in test_file_dfs:
            ls_t, lr_t, dt = infer_cdas_v3_full_trace(mdl, df_t, global_scaler, device, channels=ch_list)
            test_ls.append(ls_t)
            test_lr.append(lr_t)
            inf_t += dt

        scen_probs = [t_scaler.apply_softmax(ls_t, t_scaler.t_scen) for ls_t in test_ls]
        reg_probs = [t_scaler.apply_softmax(lr_t, t_scaler.t_reg) for lr_t in test_lr]
        raw_step_all = np.concatenate([np.argmax(sp, axis=1) for sp in scen_probs])
        preds_l0 = decode_cdas_v3_predictions(
            scen_probs, priors, file_lens, lookahead_lag=0, recency_weight=off_cfg["recency_weight"]
        )
        preds_gf = decode_cdas_v3_predictions(scen_probs, priors, file_lens, grid_stride=20, lookahead_lag=0)
        preds_off = decode_cdas_v3_predictions(
            scen_probs,
            priors,
            file_lens,
            lookahead_lag=None,
            trans_scale=off_cfg["trans_scale"],
            smooth_sigma=off_cfg["smooth_sigma"],
            recency_weight=off_cfg["recency_weight"],
        )

        p_l0_all = np.concatenate(preds_l0)
        p_gf_all = np.concatenate(preds_gf)
        p_off_all = np.concatenate(preds_off)
        r_step_all = np.concatenate([np.argmax(rp, axis=1) for rp in reg_probs])
        cal_scen = compute_ece_and_nll(np.vstack(scen_probs), unified_y)
        cal_reg = compute_ece_and_nll(np.vstack(reg_probs), unified_y // 4)
        seg_l0 = compute_segmentation_metrics(unified_y, p_l0_all, Q=q_est)
        seg_off = compute_segmentation_metrics(unified_y, p_off_all, Q=q_est)

        row = {
            "seed": s_val,
            "val_step_acc": round(val_raw_acc, 2),
            "t_scen": round(t_scaler.t_scen, 3),
            "t_reg": round(t_scaler.t_reg, 3),
            "tau_conf": round(tau_conf, 2),
            "step_raw_acc": round(accuracy_score(unified_y, raw_step_all) * 100, 2),
            "step_raw_f1": round(f1_score(unified_y, raw_step_all, average="macro") * 100, 2),
            "gridfree_q20_acc": round(accuracy_score(unified_y, p_gf_all) * 100, 2),
            "causal_l0_acc": round(accuracy_score(unified_y, p_l0_all) * 100, 2),
            "offline_hsmm_acc": round(accuracy_score(unified_y, p_off_all) * 100, 2),
            "offline_hsmm_f1": round(f1_score(unified_y, p_off_all, average="macro") * 100, 2),
            "offline_seg_f1": seg_off["Segment F1 (%)"],
            "regime3_step_acc": round(accuracy_score(unified_y // 4, r_step_all) * 100, 2),
            "causal_seg_f1": seg_l0["Segment F1 (%)"],
            "ece_scen": cal_scen["ece"],
            "ece_reg": cal_reg["ece"],
            "train_time_s": round(tr_t, 1),
            "infer_ms_1k": round((inf_t * 1000.0) / (len(unified_y) / 1000.0), 3),
        }
        seed_rows.append(row)
        print(
            f"[Seed {s_val}] ValRaw={row['val_step_acc']:.2f}% | TestRaw={row['step_raw_acc']:.2f}% | "
            f"Q20={row['gridfree_q20_acc']:.2f}% | CausalL0={row['causal_l0_acc']:.2f}% | "
            f"OffHSMM={row['offline_hsmm_acc']:.2f}% (SegF1={row['offline_seg_f1']:.2f}%) | "
            f"Lat={row['infer_ms_1k']:.3f} ms/1k"
        )

        # Select final deployed model strictly by validation accuracy (never hold-out test)
        if val_raw_acc >= best_val_score:
            best_val_score = val_raw_acc
            if selected_bundle is not None:
                selected_bundle["model"] = None
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            selected_off_cfg = off_cfg
            selected_bundle = {
                "seed": s_val,
                "model": mdl,
                "temp_scaler": t_scaler,
                "tau_conf": tau_conf,
                "train_time_s": tr_t,
                "infer_time_s": inf_t,
                "val_scen_probs": val_scen_probs,
                "val_reg_probs": val_reg_probs,
                "scen_probs": scen_probs,
                "reg_probs": reg_probs,
                "preds_l0": preds_l0,
                "preds_off": preds_off,
                "preds_gf": preds_gf,
                "offline_hsmm_cfg": off_cfg,
            }
        else:
            del mdl
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    df_seeds = pd.DataFrame(seed_rows)
    df_seeds.to_csv(os.path.join(artifacts_dir, "cdas_v3_5seed_summary.csv"), index=False)
    print(f"\n=== V3 UNIFIED 5-SEED SUMMARY (Selected Val-Best Seed: {selected_bundle['seed']}) ===")
    for col in ["step_raw_acc", "gridfree_q20_acc", "causal_l0_acc", "offline_hsmm_acc", "offline_seg_f1", "regime3_step_acc", "infer_ms_1k"]:
        print(f"  {col:18s}: {df_seeds[col].mean():.2f} +/- {df_seeds[col].std():.2f}")
    return df_seeds, selected_bundle, selected_off_cfg
