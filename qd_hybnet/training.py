"""Training and inference routines for baselines and QD-HybNet core backbones."""

import math
import random
import time

import lightgbm as lgb
import numpy as np
import optuna
import torch
import torch.nn as nn
import torch.optim as optim
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from .data import seed_everything
from .evaluation import measure_gpu_sync, pool_row_probs_to_quantum100, viterbi_quantum100_decode
from .features import CHANNELS_24, extract_telemetry_features
from .models import (
    MS_SE_WaveUNet_BiGRU,
    OmniScaleFullTraceWaveUNet,
    Quantum100ResBiGRUAttUNet,
    QuantumAlignedOmniScaleV2,
    QuantumPyramid100xNet,
    ResUNet1D,
    TabularResNetMLP,
)


def average_state_dicts(state_list):
    """Return unweighted average of a list of CPU state_dicts."""
    avg_sd = {k: v.clone() for k, v in state_list[0].items()}
    for sd in state_list[1:]:
        for k, v in sd.items():
            if v.is_floating_point():
                avg_sd[k] += v
    for k in avg_sd:
        if avg_sd[k].is_floating_point():
            avg_sd[k] /= len(state_list)
    return avg_sd


def update_swa_accumulator(model, swa_state, swa_count):
    """Accumulate model parameters on CPU for Stochastic Weight Averaging."""
    if swa_state is None:
        return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, 1
    for k, v in model.state_dict().items():
        if v.is_floating_point():
            swa_state[k] += v.detach().cpu()
    return swa_state, swa_count + 1


def finalize_swa_weights(model, swa_state, swa_count, device):
    """Normalize accumulated SWA weights and load them onto the target device."""
    if swa_state is not None and swa_count > 0:
        for k in swa_state:
            if swa_state[k].is_floating_point():
                swa_state[k] /= swa_count
        model.load_state_dict({k: v.to(device) for k, v in swa_state.items()})


def evaluate_tabular_on_test(model, test_file_dfs, phys_cols):
    """Evaluate a tabular sklearn/GBDT classifier across test trace DataFrames."""
    _ = model.predict_proba(test_file_dfs[0][1][phys_cols].values[:1000].astype(np.float32))
    preds_all, probs_list = [], []
    t_infer = 0.0
    for _, df_f in test_file_dfs:
        x_f = df_f[phys_cols].values.astype(np.float32)
        t0 = time.perf_counter()
        pr = model.predict_proba(x_f)
        t_infer += time.perf_counter() - t0
        probs_list.append(pr)
        preds_all.append(np.argmax(pr, axis=1))
    return np.concatenate(preds_all), probs_list, t_infer


def train_and_eval_tabular_resnet(
    X_tr_phys, y_tr, test_file_dfs, phys_cols, num_classes, device
):
    """Train and evaluate the 64D deep TabularResNetMLP baseline."""
    tab_scaler = StandardScaler().fit(X_tr_phys)
    x_tr_s = tab_scaler.transform(X_tr_phys)
    loader = DataLoader(
        TensorDataset(torch.tensor(x_tr_s), torch.tensor(y_tr)),
        batch_size=512,
        shuffle=True,
    )
    model = TabularResNetMLP(len(phys_cols), num_classes=num_classes).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    crit_ce = nn.CrossEntropyLoss()

    measure_gpu_sync()
    t0 = time.perf_counter()
    for _ in range(12):
        model.train()
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            loss = crit_ce(model(bx), by)
            loss.backward()
            optimizer.step()
    measure_gpu_sync()
    train_time = time.perf_counter() - t0

    model.eval()
    preds_list, infer_time = [], 0.0
    with torch.no_grad():
        for _, df_f in test_file_dfs:
            x_f = torch.tensor(
                tab_scaler.transform(df_f[phys_cols].values.astype(np.float32)),
                dtype=torch.float32,
            )
            measure_gpu_sync()
            t0 = time.perf_counter()
            f_p = [
                model(x_f[i : i + 4096].to(device)).argmax(dim=1).cpu().numpy()
                for i in range(0, len(x_f), 4096)
            ]
            measure_gpu_sync()
            infer_time += time.perf_counter() - t0
            preds_list.append(np.concatenate(f_p))
    return model, np.concatenate(preds_list), train_time, infer_time


def evaluate_seq_model_full_test(
    model,
    test_file_dfs,
    global_scaler,
    device,
    seq_len=1024,
    n_channels=18,
    num_classes=12,
    is_channels_first=True,
):
    """Run non-overlapping chunked inference over hold-out trace files."""
    model.eval()
    all_preds, probs_list = [], []
    t_infer = 0.0
    with torch.no_grad():
        dummy_shape = (1, n_channels, seq_len) if is_channels_first else (1, seq_len, n_channels)
        _ = model(torch.zeros(dummy_shape, device=device))
        measure_gpu_sync()

        for _, df_f in test_file_dfs:
            x_mat = global_scaler.transform(df_f[CHANNELS_24].fillna(0).values)[
                :, :n_channels
            ]
            n_pts = len(x_mat)
            pad_len = (seq_len - (n_pts % seq_len)) % seq_len
            x_pad = (
                np.pad(x_mat, ((0, pad_len), (0, 0)), mode="edge")
                if pad_len > 0
                else x_mat
            )
            chunks = x_pad.reshape(-1, seq_len, n_channels)
            if is_channels_first:
                chunks = np.transpose(chunks, (0, 2, 1))
            tensor_x = torch.tensor(chunks, dtype=torch.float32)

            file_probs = []
            measure_gpu_sync()
            t0 = time.perf_counter()
            for i in range(0, len(tensor_x), 64):
                out = model(tensor_x[i : i + 64].to(device))
                if is_channels_first:
                    pr = (
                        torch.softmax(out, dim=1)
                        .transpose(1, 2)
                        .cpu()
                        .numpy()
                        .reshape(-1, num_classes)
                    )
                else:
                    pr = torch.softmax(out, dim=-1).cpu().numpy().reshape(-1, num_classes)
                file_probs.append(pr)
            measure_gpu_sync()
            t_infer += time.perf_counter() - t0
            f_prob = np.vstack(file_probs)[:n_pts]
            probs_list.append(f_prob)
            all_preds.append(np.argmax(f_prob, axis=1))
    return np.concatenate(all_preds), probs_list, t_infer


def train_and_eval_seq_baseline(
    model,
    train_loader,
    test_file_dfs,
    global_scaler,
    device,
    epochs=16,
    lr=2e-3,
    seq_len=1024,
    n_channels=18,
    num_classes=12,
    is_channels_first=True,
    transpose_loader_bx=False,
):
    """Train a windowed sequence baseline with cosine annealing and evaluate on test files."""
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=1e-5
    )
    crit_ce = nn.CrossEntropyLoss()

    measure_gpu_sync()
    t0 = time.perf_counter()
    for _ in range(epochs):
        model.train()
        for bx, by in train_loader:
            if transpose_loader_bx:
                bx = bx.transpose(1, 2)
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            logits = model(bx)
            if is_channels_first:
                loss = crit_ce(logits, by)
            else:
                loss = crit_ce(logits.view(-1, num_classes), by.view(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()
    measure_gpu_sync()
    train_time = time.perf_counter() - t0

    preds, probs_list, infer_time = evaluate_seq_model_full_test(
        model,
        test_file_dfs,
        global_scaler,
        device,
        seq_len=seq_len,
        n_channels=n_channels,
        num_classes=num_classes,
        is_channels_first=is_channels_first,
    )
    return model, preds, probs_list, train_time, infer_time


def predict_file_hanning_overlap(
    df_single,
    model,
    global_scaler,
    device,
    n_channels=18,
    seq_len=4096,
    stride=2048,
    num_classes=12,
    use_tta=True,
):
    """Sliding-window inference with Hanning blending and optional reverse-sequence TTA."""
    model.eval()
    x_mat = global_scaler.transform(df_single[CHANNELS_24].fillna(0).values)[
        :, :n_channels
    ]
    n_pts = len(df_single)
    prob_accum = np.zeros((max(n_pts, seq_len), num_classes), dtype=np.float32)
    weight_accum = np.zeros(max(n_pts, seq_len), dtype=np.float32)
    window_weight = np.hanning(seq_len).astype(np.float32) + 1e-4
    if n_pts < seq_len:
        x_mat = np.pad(x_mat, ((0, seq_len - n_pts), (0, 0)), mode="edge")
    eff_pts = len(x_mat)
    windows, starts = [], []
    for start in range(0, eff_pts - seq_len + 1, stride):
        windows.append(x_mat[start : start + seq_len].T)
        starts.append(start)
    if (eff_pts - seq_len) % stride != 0:
        start = eff_pts - seq_len
        windows.append(x_mat[start : start + seq_len].T)
        starts.append(start)
    windows_tensor = torch.tensor(np.array(windows), dtype=torch.float32)

    measure_gpu_sync()
    t0 = time.perf_counter()
    with torch.no_grad():
        for i in range(0, len(windows_tensor), 24):
            bx = windows_tensor[i : i + 24].to(device)
            probs_fwd = torch.softmax(model(bx), dim=1)
            if use_tta:
                bx_rev = torch.flip(bx, dims=[-1])
                probs_rev = torch.flip(torch.softmax(model(bx_rev), dim=1), dims=[-1])
                probs = (0.5 * (probs_fwd + probs_rev)).cpu().numpy()
            else:
                probs = probs_fwd.cpu().numpy()
            for b_idx, st in enumerate(starts[i : i + 24]):
                prob_accum[st : st + seq_len] += probs[b_idx].T * window_weight[:, None]
                weight_accum[st : st + seq_len] += window_weight
    measure_gpu_sync()
    infer_elapsed = time.perf_counter() - t0
    final_probs = prob_accum[:n_pts] / weight_accum[:n_pts, None]
    return final_probs, np.argmax(final_probs, axis=1), infer_elapsed


def train_and_eval_windowed_unet(
    model,
    train_loader,
    test_file_dfs,
    global_scaler,
    device,
    epochs=16,
    lr=1.5e-3,
    n_channels=18,
    seq_len=4096,
    stride=2048,
    num_classes=12,
    use_tta=True,
):
    """Train a 1D U-Net variant and run overlapping Hanning-window evaluation."""
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=1e-5
    )
    crit_ce = nn.CrossEntropyLoss()

    measure_gpu_sync()
    t0 = time.perf_counter()
    for _ in range(epochs):
        model.train()
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            loss = crit_ce(model(bx), by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()
    measure_gpu_sync()
    train_time = time.perf_counter() - t0

    probs_list, preds_list, infer_time = [], [], 0.0
    for _, df_f in test_file_dfs:
        pr, pd_cls, dt = predict_file_hanning_overlap(
            df_f,
            model,
            global_scaler,
            device,
            n_channels=n_channels,
            seq_len=seq_len,
            stride=stride,
            num_classes=num_classes,
            use_tta=use_tta,
        )
        probs_list.append(pr)
        preds_list.append(pd_cls)
        infer_time += dt
    return model, np.concatenate(preds_list), probs_list, train_time, infer_time


def tune_and_eval_optuna_lgbm(
    X_tr_phys, y_tr, X_va_phys, y_va, test_file_dfs, phys_cols, num_classes, seed=42
):
    """Run Optuna TPE hyperparameter search for LightGBM and evaluate on test traces."""

    def objective(trial):
        params = {
            "objective": "multiclass",
            "num_class": num_classes,
            "metric": "multi_logloss",
            "boosting_type": "gbdt",
            "random_state": seed,
            "verbose": -1,
            "n_jobs": 4,
            "n_estimators": 250,
            "learning_rate": trial.suggest_float("learning_rate", 0.04, 0.14, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 31, 127),
            "max_depth": trial.suggest_int("max_depth", 6, 11),
            "subsample": trial.suggest_float("subsample", 0.7, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.7, 1.0),
        }
        sub_idx = np.random.choice(
            len(X_tr_phys), size=min(60000, len(X_tr_phys)), replace=False
        )
        clf = lgb.LGBMClassifier(**params)
        clf.fit(
            X_tr_phys[sub_idx],
            y_tr[sub_idx],
            eval_set=[(X_va_phys, y_va)],
            callbacks=[lgb.early_stopping(15, verbose=False)],
        )
        return accuracy_score(y_va, clf.predict(X_va_phys))

    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed)
    )
    study.optimize(objective, n_trials=10, timeout=60)
    best_params = study.best_params.copy()
    best_params.update(
        {"random_state": seed, "verbose": -1, "n_estimators": 350, "n_jobs": 4}
    )
    t0 = time.perf_counter()
    model = lgb.LGBMClassifier(**best_params).fit(X_tr_phys, y_tr)
    train_time = time.perf_counter() - t0
    preds, _, infer_time = evaluate_tabular_on_test(model, test_file_dfs, phys_cols)
    return model, preds, train_time, infer_time


def train_and_eval_overlap_stacker(
    vanilla_unet,
    tr_time_vanilla,
    val_files,
    val_tensors,
    test_file_dfs,
    loader_fn,
    global_scaler,
    device,
    n_channels=18,
    num_classes=12,
    causal=False,
):
    """Train LogisticRegression meta-aggregator over dual-stride U-Net predictions."""
    t0_mel = time.perf_counter()
    val_p1 = np.vstack(
        [
            predict_file_hanning_overlap(
                extract_telemetry_features(loader_fn(f), False, causal=causal),
                vanilla_unet,
                global_scaler,
                device,
                n_channels=n_channels,
                seq_len=4096,
                stride=4096,
                num_classes=num_classes,
                use_tta=False,
            )[0]
            for f in val_files
        ]
    )
    val_p2 = np.vstack(
        [
            predict_file_hanning_overlap(
                extract_telemetry_features(loader_fn(f), False, causal=causal),
                vanilla_unet,
                global_scaler,
                device,
                n_channels=n_channels,
                seq_len=4096,
                stride=1024,
                num_classes=num_classes,
                use_tta=True,
            )[0]
            for f in val_files
        ]
    )
    val_y_mel = np.concatenate([y for _, y in val_tensors])
    sub_m = np.random.choice(
        len(val_y_mel), size=min(50000, len(val_y_mel)), replace=False
    )
    meta = LogisticRegression(max_iter=200, C=1.0).fit(
        np.hstack([val_p1[sub_m], val_p2[sub_m]]), val_y_mel[sub_m]
    )
    train_time = tr_time_vanilla + (time.perf_counter() - t0_mel)

    probs_list, preds_list, infer_time = [], [], 0.0
    for _, df_f in test_file_dfs:
        p1, _, dt1 = predict_file_hanning_overlap(
            df_f,
            vanilla_unet,
            global_scaler,
            device,
            n_channels=n_channels,
            seq_len=4096,
            stride=4096,
            num_classes=num_classes,
            use_tta=False,
        )
        p2, _, dt2 = predict_file_hanning_overlap(
            df_f,
            vanilla_unet,
            global_scaler,
            device,
            n_channels=n_channels,
            seq_len=4096,
            stride=1024,
            num_classes=num_classes,
            use_tta=True,
        )
        t0 = time.perf_counter()
        pm = meta.predict_proba(np.hstack([p1, p2]))
        infer_time += dt1 + dt2 + (time.perf_counter() - t0)
        probs_list.append(pm)
        preds_list.append(np.argmax(pm, axis=1))
    return meta, np.concatenate(preds_list), probs_list, train_time, infer_time


def train_windowed_resunet_controlled(
    n_channels,
    train_loader,
    val_loader,
    test_file_dfs,
    global_scaler,
    device,
    num_classes=12,
    epochs=18,
    seq_len=4096,
    seed=42,
):
    """Train ResUNet1D with Top-3 validation checkpoint soup for controlled 18-Ch vs. 24-Ch ablation."""
    seed_everything(seed)
    model = ResUNet1D(
        in_channels=n_channels, num_classes=num_classes, base_c=48
    ).to(device)
    opt = optim.AdamW(model.parameters(), lr=1.8e-3, weight_decay=1e-4)
    sched = optim.lr_scheduler.SequentialLR(
        opt,
        [
            optim.lr_scheduler.LinearLR(opt, 0.2, 1.0, 2),
            optim.lr_scheduler.CosineAnnealingLR(opt, epochs - 2, 1e-5),
        ],
        [2],
    )
    crit_ce = nn.CrossEntropyLoss()
    val_losses, top3 = [], []
    measure_gpu_sync()
    t0 = time.perf_counter()
    for _ in range(epochs):
        model.train()
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad()
            loss = crit_ce(model(bx), by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            vl = float(
                np.mean(
                    [
                        crit_ce(model(bx.to(device)), by.to(device)).item()
                        for bx, by in val_loader
                    ]
                )
            )
        val_losses.append(vl)
        if len(top3) < 3 or vl < top3[-1][0]:
            top3.append(
                (vl, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
            )
            top3.sort(key=lambda x: x[0])
            top3 = top3[:3]
    avg_sd = average_state_dicts([sd for _, sd in top3])
    model.load_state_dict({k: v.to(device) for k, v in avg_sd.items()})
    measure_gpu_sync()
    tr_time = time.perf_counter() - t0

    probs_l, preds_l, inf_t = [], [], 0.0
    for _, df_f in test_file_dfs:
        pr, pd_cls, dt = predict_file_hanning_overlap(
            df_f,
            model,
            global_scaler,
            device,
            n_channels=n_channels,
            seq_len=seq_len,
            stride=2048,
            num_classes=num_classes,
            use_tta=True,
        )
        probs_l.append(pr)
        preds_l.append(pd_cls)
        inf_t += dt
    return model, np.concatenate(preds_l), probs_l, val_losses, tr_time, inf_t


def train_ms_se_waveunet(
    train_loader_24,
    val_loader_24,
    test_file_dfs,
    global_scaler,
    device,
    num_classes=12,
    seq_len=4096,
):
    """Train MS-SE-WaveUNet-BiGRU (Model 16) with early stopping and Top-3 validation soup."""
    crit_ce = nn.CrossEntropyLoss()
    crit_smooth = nn.CrossEntropyLoss(label_smoothing=0.03)
    model = MS_SE_WaveUNet_BiGRU(in_channels=24, num_classes=num_classes, base_c=48).to(
        device
    )
    opt = optim.AdamW(model.parameters(), lr=1.8e-3, weight_decay=2.0e-4)
    sched = optim.lr_scheduler.SequentialLR(
        opt,
        [
            optim.lr_scheduler.LinearLR(opt, 0.2, 1.0, 2),
            optim.lr_scheduler.CosineAnnealingLR(opt, 16, 1e-5),
        ],
        [2],
    )
    val_losses, top3 = [], []
    best_vl, patience_cnt, patience = float("inf"), 0, 5

    measure_gpu_sync()
    t0 = time.perf_counter()
    for epoch in range(1, 19):
        model.train()
        for bx, by in train_loader_24:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad()
            loss = crit_smooth(model(bx), by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            vl = float(
                np.mean(
                    [
                        crit_ce(model(bx.to(device)), by.to(device)).item()
                        for bx, by in val_loader_24
                    ]
                )
            )
        val_losses.append(vl)
        if len(top3) < 3 or vl < top3[-1][0]:
            top3.append(
                (vl, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
            )
            top3.sort(key=lambda x: x[0])
            top3 = top3[:3]
        if vl < best_vl - 1e-4:
            best_vl, patience_cnt = vl, 0
        else:
            patience_cnt += 1
            if patience_cnt >= patience:
                print(
                    f"Early stopping triggered on Model 16 at epoch {epoch} (best val_loss={best_vl:.4f})"
                )
                break

    avg_sd = average_state_dicts([sd for _, sd in top3])
    model.load_state_dict({k: v.to(device) for k, v in avg_sd.items()})
    measure_gpu_sync()
    tr_time = time.perf_counter() - t0

    probs_l, preds_l, inf_t = [], [], 0.0
    for _, df_f in test_file_dfs:
        pr, pd_cls, dt = predict_file_hanning_overlap(
            df_f,
            model,
            global_scaler,
            device,
            n_channels=24,
            seq_len=seq_len,
            stride=2048,
            num_classes=num_classes,
            use_tta=True,
        )
        probs_l.append(pr)
        preds_l.append(pd_cls)
        inf_t += dt
    return model, np.concatenate(preds_l), probs_l, val_losses, tr_time, inf_t


def _forward_full_trace_256(model, x_2d, device):
    n_pts = x_2d.shape[1]
    pad_len = (256 - (n_pts % 256)) % 256
    x_pad = np.pad(x_2d, ((0, 0), (0, pad_len)), mode="edge") if pad_len > 0 else x_2d
    bx = torch.tensor(x_pad, dtype=torch.float32, device=device).unsqueeze(0)
    return model(bx)[:, :, :n_pts]


def predict_file_full_trace_super(df_single, model, global_scaler, device, use_tta=True):
    """Run full-trace forward and TTA inference for Arch D (OmniScale-256x)."""
    model.eval()
    x_2d = global_scaler.transform(df_single[CHANNELS_24].fillna(0).values).T.astype(
        np.float32
    )
    n_pts = x_2d.shape[1]
    measure_gpu_sync()
    t0 = time.perf_counter()
    with torch.no_grad():
        probs = (
            torch.softmax(_forward_full_trace_256(model, x_2d, device), dim=1)[0]
            .T.cpu()
            .numpy()
        )
        if use_tta:
            probs_rev = (
                torch.softmax(
                    _forward_full_trace_256(
                        model, np.ascontiguousarray(x_2d[:, ::-1]), device
                    ),
                    dim=1,
                )[0]
                .T.cpu()
                .numpy()[::-1]
            )
            x_sh = np.pad(x_2d, ((0, 0), (128, 0)), mode="edge")
            probs_sh = (
                torch.softmax(
                    _forward_full_trace_256(model, x_sh, device)[:, :, 128 : 128 + n_pts],
                    dim=1,
                )[0]
                .T.cpu()
                .numpy()
            )
            probs = 0.45 * probs + 0.35 * probs_rev + 0.20 * probs_sh
    measure_gpu_sync()
    return probs, np.argmax(probs, axis=1), time.perf_counter() - t0


def train_and_eval_arch_d(
    train_tensors, test_file_dfs, global_scaler, device, config
):
    """Train and evaluate Arch D (OmniScale-256x full-trace 24-Ch backbone)."""
    crit_smooth = nn.CrossEntropyLoss(label_smoothing=0.03)
    model = OmniScaleFullTraceWaveUNet(
        in_channels=24, num_classes=config["num_classes"]
    ).to(device)
    epochs = 42
    opt = optim.AdamW(model.parameters(), lr=2.2e-3, weight_decay=1.5e-4)
    sched = optim.lr_scheduler.SequentialLR(
        opt,
        [
            optim.lr_scheduler.LinearLR(opt, 0.2, 1.0, 4),
            optim.lr_scheduler.CosineAnnealingLR(opt, epochs - 4, 1e-5),
        ],
        [4],
    )
    trace_indices = list(range(len(train_tensors)))

    measure_gpu_sync()
    t0 = time.perf_counter()
    for _ in range(epochs):
        model.train()
        random.shuffle(trace_indices)
        for idx in trace_indices:
            x_m, y_v = train_tensors[idx]
            shift = random.randint(0, 200)
            x_aug, y_aug = x_m[:, shift:], y_v[shift:]
            if random.random() < 0.5:
                x_aug = np.ascontiguousarray(x_aug[:, ::-1])
                y_aug = np.ascontiguousarray(y_aug[::-1])
            opt.zero_grad()
            logits = _forward_full_trace_256(model, x_aug, device)
            loss = crit_smooth(
                logits, torch.tensor(y_aug, dtype=torch.long, device=device).unsqueeze(0)
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
    measure_gpu_sync()
    tr_time = time.perf_counter() - t0

    row_probs_l, q100_probs_l, raw_preds, vit_preds, inf_time = [], [], [], [], 0.0
    for _, df_f in test_file_dfs:
        pr, pd_raw, dt = predict_file_full_trace_super(
            df_f, model, global_scaler, device, use_tta=True
        )
        t_v0 = time.perf_counter()
        pf = pool_row_probs_to_quantum100(pr, Q=config["Q"])
        _, pd_vit = viterbi_quantum100_decode(
            pf,
            min_frames=config["D_min"],
            trans_penalty=1.9,
            smooth_sigma=config["viterbi_smooth_sigma"],
            Q=config["Q"],
            target_len=len(df_f),
        )
        inf_time += dt + (time.perf_counter() - t_v0)
        row_probs_l.append(pr)
        q100_probs_l.append(pf)
        raw_preds.append(pd_raw)
        vit_preds.append(pd_vit)

    return {
        "model": model,
        "row_probs": row_probs_l,
        "q100_probs": q100_probs_l,
        "raw_preds": raw_preds,
        "vit_preds": vit_preds,
        "train_time": tr_time,
        "infer_time": inf_time,
    }


def _forward_q100_trace(model, x_frame_2d, device):
    m_pts = x_frame_2d.shape[1]
    pad_m = (4 - (m_pts % 4)) % 4
    x_pad = (
        np.pad(x_frame_2d, ((0, 0), (0, pad_m)), mode="edge")
        if pad_m > 0
        else x_frame_2d
    )
    bx = torch.tensor(x_pad, dtype=torch.float32, device=device).unsqueeze(0)
    return model(bx)[:, :, :m_pts]


def predict_arch_c_frames(
    q_df, q100_dl_model, q100_scaler, q100_lgb, q100_cat, device, use_gbdt=True
):
    """Predict Q100 frame probabilities using Arch C neural + optional GBDT branches."""
    q100_dl_model.eval()
    xm = q100_scaler.transform(q_df.values).T.astype(np.float32)
    with torch.no_grad():
        p_fwd = (
            torch.softmax(_forward_q100_trace(q100_dl_model, xm, device), dim=1)[0]
            .T.cpu()
            .numpy()
        )
        p_rev = (
            torch.softmax(
                _forward_q100_trace(
                    q100_dl_model, np.ascontiguousarray(xm[:, ::-1]), device
                ),
                dim=1,
            )[0]
            .T.cpu()
            .numpy()[::-1]
        )
        p_dl = 0.5 * (p_fwd + p_rev)
    if not use_gbdt:
        return p_dl
    x_q = q_df.values.astype(np.float32)
    return (
        0.65 * p_dl
        + 0.20 * q100_lgb.predict_proba(x_q)
        + 0.15 * q100_cat.predict_proba(x_q)
    )


def train_and_eval_arch_c(
    q100_train_list,
    q100_val_list,
    q100_test_list,
    test_file_dfs,
    X_q100_tr,
    y_q100_tr,
    q100_scaler,
    n_q100_cols,
    device,
    config,
):
    """Train and evaluate Arch C (Quantum100-Hybrid: SE-UNet + LightGBM + CatBoost)."""
    crit_ce = nn.CrossEntropyLoss()
    crit_smooth = nn.CrossEntropyLoss(label_smoothing=0.03)
    traces_tr = [
        (q100_scaler.transform(x_df.values).T.astype(np.float32), y_f)
        for x_df, y_f in q100_train_list
    ]
    traces_va = [
        (q100_scaler.transform(x_df.values).T.astype(np.float32), y_f)
        for x_df, y_f in q100_val_list
    ]

    measure_gpu_sync()
    t0_neural = time.perf_counter()
    dl_model = Quantum100ResBiGRUAttUNet(
        in_c=n_q100_cols, num_classes=config["num_classes"], d_model=160
    ).to(device)
    epochs = 50
    opt = optim.AdamW(dl_model.parameters(), lr=2.0e-3, weight_decay=2e-4)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    val_losses, idx_list = [], list(range(len(traces_tr)))
    swa_state, swa_n = None, 0

    for ep in range(1, epochs + 1):
        dl_model.train()
        random.shuffle(idx_list)
        for idx in idx_list:
            xm, yf = traces_tr[idx]
            if random.random() < 0.5:
                xm, yf = np.ascontiguousarray(xm[:, ::-1]), np.ascontiguousarray(yf[::-1])
            xm_noisy = xm + np.random.normal(0, 0.03, xm.shape).astype(np.float32)
            opt.zero_grad()
            loss = crit_smooth(
                _forward_q100_trace(dl_model, xm_noisy, device),
                torch.tensor(yf, dtype=torch.long, device=device).unsqueeze(0),
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(dl_model.parameters(), 1.0)
            opt.step()
        sched.step()
        if ep > epochs - 6:
            swa_state, swa_n = update_swa_accumulator(dl_model, swa_state, swa_n)
        dl_model.eval()
        with torch.no_grad():
            vl = float(
                np.mean(
                    [
                        crit_ce(
                            _forward_q100_trace(dl_model, vx, device),
                            torch.tensor(vy, dtype=torch.long, device=device).unsqueeze(0),
                        ).item()
                        for vx, vy in traces_va
                    ]
                )
            )
        val_losses.append(vl)

    finalize_swa_weights(dl_model, swa_state, swa_n, device)
    measure_gpu_sync()
    tr_neural = time.perf_counter() - t0_neural

    t0_gbdt = time.perf_counter()
    q100_lgb = lgb.LGBMClassifier(
        n_estimators=450,
        learning_rate=0.05,
        num_leaves=63,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=config["random_seed"],
        verbose=-1,
        n_jobs=4,
    ).fit(X_q100_tr, y_q100_tr)
    q100_cat = CatBoostClassifier(
        iterations=450,
        learning_rate=0.07,
        depth=6,
        random_state=config["random_seed"],
        verbose=0,
        thread_count=4,
    ).fit(X_q100_tr, y_q100_tr)
    tr_total = tr_neural + (time.perf_counter() - t0_gbdt)

    probs_t, ng_probs_t, preds_t, ng_preds_t, inf_t = [], [], [], [], 0.0
    for idx, (q_df, _) in enumerate(q100_test_list):
        n_orig = len(test_file_dfs[idx][1])
        measure_gpu_sync()
        t0 = time.perf_counter()
        pf = predict_arch_c_frames(
            q_df, dl_model, q100_scaler, q100_lgb, q100_cat, device, use_gbdt=True
        )
        _, rp = viterbi_quantum100_decode(
            pf,
            min_frames=config["D_min"],
            trans_penalty=1.9,
            smooth_sigma=config["viterbi_smooth_sigma"],
            Q=config["Q"],
            target_len=n_orig,
        )
        measure_gpu_sync()
        inf_t += time.perf_counter() - t0

        pf_ng = predict_arch_c_frames(
            q_df, dl_model, q100_scaler, q100_lgb, q100_cat, device, use_gbdt=False
        )
        _, rp_ng = viterbi_quantum100_decode(
            pf_ng,
            min_frames=config["D_min"],
            trans_penalty=1.9,
            smooth_sigma=config["viterbi_smooth_sigma"],
            Q=config["Q"],
            target_len=n_orig,
        )
        probs_t.append(pf)
        preds_t.append(rp)
        ng_probs_t.append(pf_ng)
        ng_preds_t.append(rp_ng)

    return {
        "dl_model": dl_model,
        "q100_lgb": q100_lgb,
        "q100_cat": q100_cat,
        "val_losses": val_losses,
        "probs": probs_t,
        "preds": preds_t,
        "nogbdt_probs": ng_probs_t,
        "nogbdt_preds": ng_preds_t,
        "train_time": tr_total,
        "infer_time": inf_t,
    }


def _forward_clock_aligned(model, x_2d, align_stride, n_core_ch, device):
    x_core = x_2d[:n_core_ch]
    n_pts = x_core.shape[1]
    pad_len = (align_stride - (n_pts % align_stride)) % align_stride
    x_pad = np.pad(x_core, ((0, 0), (0, pad_len)), mode="edge") if pad_len > 0 else x_core
    bx = torch.tensor(x_pad, dtype=torch.float32, device=device).unsqueeze(0)
    orow, oq, ob = model(bx)
    m_pts = math.ceil(n_pts / 100)
    return orow[:, :, :n_pts], oq[:, :, :m_pts], ob[:, :m_pts]


def predict_clock_aligned_q100(
    model,
    df_single,
    global_scaler,
    device,
    align_stride=400,
    head_weights=(0.62, 0.38),
    use_shift_tta=True,
    n_core_ch=18,
):
    """Multi-task row+frame inference with TTA for Clock-aligned backbones (Arch A / B)."""
    model.eval()
    x_2d = (
        global_scaler.transform(df_single[CHANNELS_24].fillna(0).values)
        .T[:n_core_ch]
        .astype(np.float32)
    )
    n_pts, m_pts = x_2d.shape[1], math.ceil(x_2d.shape[1] / 100)
    w_row, w_q = head_weights

    measure_gpu_sync()
    t0 = time.perf_counter()
    with torch.no_grad():
        r1, q1, _ = _forward_clock_aligned(model, x_2d, align_stride, n_core_ch, device)
        p1 = w_row * pool_row_probs_to_quantum100(
            torch.softmax(r1, dim=1)[0].T.cpu().numpy()
        ) + w_q * torch.softmax(q1, dim=1)[0].T.cpu().numpy()

        r2, q2, _ = _forward_clock_aligned(
            model, np.ascontiguousarray(x_2d[:, ::-1]), align_stride, n_core_ch, device
        )
        p2 = w_row * pool_row_probs_to_quantum100(
            torch.softmax(r2, dim=1)[0].T.cpu().numpy()[::-1]
        ) + w_q * torch.softmax(q2, dim=1)[0].T.cpu().numpy()[::-1]

        if use_shift_tta:
            x_sh = np.pad(x_2d, ((0, 0), (200, 0)), mode="edge")
            r3, q3, _ = _forward_clock_aligned(
                model, x_sh, align_stride, n_core_ch, device
            )
            p3 = w_row * pool_row_probs_to_quantum100(
                torch.softmax(r3[:, :, 200 : 200 + n_pts], dim=1)[0].T.cpu().numpy()
            ) + w_q * torch.softmax(q3[:, :, 2 : 2 + m_pts], dim=1)[0].T.cpu().numpy()
            out_p = 0.45 * p1 + 0.35 * p2 + 0.20 * p3
        else:
            out_p = 0.55 * p1 + 0.45 * p2
    measure_gpu_sync()
    return out_p, time.perf_counter() - t0


def train_and_eval_clock_aligned(
    arch_kind,
    train_tensors,
    test_file_dfs,
    global_scaler,
    device,
    config,
    n_core_ch=18,
):
    """Train and evaluate Arch A (Clock-400x-SWA) or Arch B (Pyramid-100x-SWA)."""
    crit_smooth = nn.CrossEntropyLoss(label_smoothing=0.03)
    crit_bnd = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([10.0], device=device))

    if arch_kind == "A":
        model = QuantumAlignedOmniScaleV2(
            in_channels=n_core_ch, num_classes=config["num_classes"]
        ).to(device)
        align_stride, loss_w = 400, (0.68, 0.24, 0.08)
        head_w, shift_tta = (0.62, 0.38), True
    else:
        model = QuantumPyramid100xNet(
            in_channels=n_core_ch, num_classes=config["num_classes"]
        ).to(device)
        align_stride, loss_w = 100, (0.64, 0.28, 0.08)
        head_w, shift_tta = (0.60, 0.40), False

    epochs = 42
    opt = optim.AdamW(model.parameters(), lr=2.2e-3, weight_decay=1.5e-4)
    sched = optim.lr_scheduler.SequentialLR(
        opt,
        [
            optim.lr_scheduler.LinearLR(opt, 0.2, 1.0, 4),
            optim.lr_scheduler.CosineAnnealingLR(opt, epochs - 4, 1e-5),
        ],
        [4],
    )
    trace_indices = list(range(len(train_tensors)))
    swa_state, swa_n = None, 0

    measure_gpu_sync()
    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        random.shuffle(trace_indices)
        for idx in trace_indices:
            x_m, y_v = train_tensors[idx]
            s_row = random.randint(0, 3) * 100
            x_aug, y_aug = x_m[:n_core_ch, s_row:], y_v[s_row:]
            if random.random() < 0.5:
                x_aug = np.ascontiguousarray(x_aug[:, ::-1])
                y_aug = np.ascontiguousarray(y_aug[::-1])
            yq_aug = y_aug[: math.ceil(len(y_aug) / 100) * 100 : 100]
            bnd_t = np.zeros(len(yq_aug), dtype=np.float32)
            bnd_t[1:] = (yq_aug[1:] != yq_aug[:-1]).astype(np.float32)
            opt.zero_grad()
            out_r, out_q, out_b = _forward_clock_aligned(
                model, x_aug, align_stride, n_core_ch, device
            )
            loss = (
                loss_w[0]
                * crit_smooth(
                    out_r,
                    torch.tensor(y_aug, dtype=torch.long, device=device).unsqueeze(0),
                )
                + loss_w[1]
                * crit_smooth(
                    out_q,
                    torch.tensor(yq_aug, dtype=torch.long, device=device).unsqueeze(0),
                )
                + loss_w[2]
                * crit_bnd(
                    out_b,
                    torch.tensor(bnd_t, dtype=torch.float32, device=device).unsqueeze(0),
                )
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        if epoch > epochs - 8:
            swa_state, swa_n = update_swa_accumulator(model, swa_state, swa_n)

    finalize_swa_weights(model, swa_state, swa_n, device)
    measure_gpu_sync()
    tr_time = time.perf_counter() - t0

    probs_t, raw_preds, vit_preds, inf_time = [], [], [], 0.0
    for _, df_f in test_file_dfs:
        pf, dt = predict_clock_aligned_q100(
            model,
            df_f,
            global_scaler,
            device,
            align_stride=align_stride,
            head_weights=head_w,
            use_shift_tta=shift_tta,
            n_core_ch=n_core_ch,
        )
        t_v0 = time.perf_counter()
        rp_raw = np.repeat(np.argmax(pf, axis=1), config["Q"])[: len(df_f)]
        _, rp_vit = viterbi_quantum100_decode(
            pf,
            min_frames=config["D_min"],
            trans_penalty=1.9,
            smooth_sigma=config["viterbi_smooth_sigma"],
            Q=config["Q"],
            target_len=len(df_f),
        )
        inf_time += dt + (time.perf_counter() - t_v0)
        probs_t.append(pf)
        raw_preds.append(rp_raw)
        vit_preds.append(rp_vit)

    return {
        "model": model,
        "probs": probs_t,
        "raw_preds": raw_preds,
        "vit_preds": vit_preds,
        "train_time": tr_time,
        "infer_time": inf_time,
    }
