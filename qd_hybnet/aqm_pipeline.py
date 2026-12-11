"""Causal streaming training, evaluation, and trace-driven AQM closed-loop benchmarks."""

import math
import os
import random
import time

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from catboost import CatBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

from .aqm_core import (
    causal_step_regime_schedule,
    infer_trace_queue_params,
    simulate_aqm_trace,
)
from .causal_models import (
    CausalArchA_Clock100x,
    CausalArchB_Pyramid100x,
    CausalArchC_Quantum100Net,
    CausalArchD_OmniScale24Ch,
    CausalConvNeXtNet1D,
    CausalInceptionTime1D,
    CausalMS_SE_WaveNet_GRU,
    CausalPatchTST1DSegmenter,
    CausalRecurrentSeqClassifier,
    CausalResNet1D,
    CausalVanillaNet1D,
    CausalWaveNetTCN,
    verify_model_prefix_causality,
)
from .data import seed_everything
from .evaluation import (
    compute_segmentation_metrics,
    fuse_4_backbones,
    measure_gpu_sync,
    pool_row_probs_to_quantum100,
    viterbi_fixed_lag_streaming_decode,
)
from .features import CHANNELS_24, extract_telemetry_features
from .training import (
    average_state_dicts,
    evaluate_seq_model_full_test,
    evaluate_tabular_on_test,
    finalize_swa_weights,
    tune_and_eval_optuna_lgbm,
    update_swa_accumulator,
)


def verify_all_causal_architectures(n_core_ch=18, n_q100_cols=116, num_classes=12, device="cpu"):
    """Run empirical prefix-invariance checks on every causal neural architecture."""
    checks = [
        ("CausalLSTM", CausalRecurrentSeqClassifier(n_core_ch, num_classes=num_classes, rnn_type="lstm"), n_core_ch, 400, 200, False, False),
        ("CausalGRU", CausalRecurrentSeqClassifier(n_core_ch, num_classes=num_classes, rnn_type="gru"), n_core_ch, 400, 200, False, False),
        ("CausalWaveNetTCN", CausalWaveNetTCN(in_c=n_core_ch, num_classes=num_classes), n_core_ch, 400, 200, True, False),
        ("CausalInceptionTime", CausalInceptionTime1D(in_c=n_core_ch, num_classes=num_classes), n_core_ch, 400, 200, True, False),
        ("CausalPatchTST", CausalPatchTST1DSegmenter(in_c=n_core_ch, num_classes=num_classes, patch_len=16), n_core_ch, 384, 192, True, False),
        ("CausalConvNeXtNet", CausalConvNeXtNet1D(in_c=n_core_ch, num_classes=num_classes), n_core_ch, 400, 200, True, False),
        ("CausalVanillaNet", CausalVanillaNet1D(in_channels=n_core_ch, num_classes=num_classes), n_core_ch, 400, 200, True, False),
        ("CausalResNet18", CausalResNet1D(in_channels=n_core_ch, num_classes=num_classes), n_core_ch, 400, 200, True, False),
        ("CausalMSSEWaveNet", CausalMS_SE_WaveNet_GRU(in_channels=24, num_classes=num_classes), 24, 400, 200, True, False),
        ("CausalArchD", CausalArchD_OmniScale24Ch(in_channels=24, num_classes=num_classes), 24, 400, 200, True, False),
        ("CausalArchC", CausalArchC_Quantum100Net(in_c=n_q100_cols, num_classes=num_classes), n_q100_cols, 12, 6, True, False),
        ("CausalArchA", CausalArchA_Clock100x(in_channels=n_core_ch, num_classes=num_classes), n_core_ch, 600, 300, True, True),
        ("CausalArchB", CausalArchB_Pyramid100x(in_channels=n_core_ch, num_classes=num_classes), n_core_ch, 600, 300, True, True),
    ]
    results = {}
    for name, mdl, ch, slen, split_i, ch_first, f_out in checks:
        mdl = mdl.to(device)
        diff = verify_model_prefix_causality(
            mdl, channels=ch, seq_len=slen, split_idx=split_i,
            is_channels_first=ch_first, device=device, frame_out=f_out
        )
        results[name] = diff
    print(f"Verified strict zero-future-leakage prefix invariance across {len(checks)} causal models (max diff = {max(results.values()):.2e}).")
    return results


def _predict_full_trace_causal_step(model, df_single, global_scaler, n_channels, device):
    """Run single causal forward pass on full trace tensor (1, n_channels, N)."""
    model.eval()
    x_2d = global_scaler.transform(df_single[CHANNELS_24].fillna(0).values).T[:n_channels].astype(np.float32)
    measure_gpu_sync()
    t0 = time.perf_counter()
    with torch.no_grad():
        bx = torch.tensor(x_2d, dtype=torch.float32, device=device).unsqueeze(0)
        probs = torch.softmax(model(bx), dim=1)[0].T.cpu().numpy()
    measure_gpu_sync()
    return probs, np.argmax(probs, axis=1), time.perf_counter() - t0


def train_and_eval_causal_step_net(
    model,
    train_loader,
    val_loader,
    test_file_dfs,
    global_scaler,
    device,
    n_channels=18,
    epochs=16,
    lr=1.8e-3,
    use_soup=False,
    early_stop=False,
    label_smoothing=0.0,
):
    """Train a strictly causal step-level Conv/RNN network and run full-trace causal inference."""
    crit_train = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    crit_val = nn.CrossEntropyLoss()
    opt = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    top3, best_vl, patience_cnt = [], float("inf"), 0
    measure_gpu_sync()
    t0 = time.perf_counter()
    for _ in range(epochs):
        model.train()
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad()
            loss = crit_train(model(bx), by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        if (use_soup or early_stop) and val_loader is not None:
            model.eval()
            with torch.no_grad():
                vl = float(np.mean([crit_val(model(bx.to(device)), by.to(device)).item() for bx, by in val_loader]))
            if use_soup and (len(top3) < 3 or vl < top3[-1][0]):
                top3.append((vl, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}))
                top3.sort(key=lambda x: x[0])
                top3 = top3[:3]
            if early_stop:
                if vl < best_vl - 1e-4:
                    best_vl, patience_cnt = vl, 0
                else:
                    patience_cnt += 1
                    if patience_cnt >= 5:
                        break
    if use_soup and top3:
        avg_sd = average_state_dicts([sd for _, sd in top3])
        model.load_state_dict({k: v.to(device) for k, v in avg_sd.items()})
    measure_gpu_sync()
    tr_time = time.perf_counter() - t0

    probs_list, preds_list, inf_time = [], [], 0.0
    for _, df_f in test_file_dfs:
        pr, pd_cls, dt = _predict_full_trace_causal_step(model, df_f, global_scaler, n_channels, device)
        probs_list.append(pr)
        preds_list.append(pd_cls)
        inf_time += dt
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return model, np.concatenate(preds_list), probs_list, tr_time, inf_time


def _forward_causal_q100(model, x_2d, n_core_ch, device):
    x_core = x_2d[:n_core_ch]
    n_pts = x_core.shape[1]
    pad_len = (100 - (n_pts % 100)) % 100
    x_pad = np.pad(x_core, ((0, 0), (0, pad_len)), mode="edge") if pad_len > 0 else x_core
    bx = torch.tensor(x_pad, dtype=torch.float32, device=device).unsqueeze(0)
    oq, ob = model(bx)
    m_pts = math.ceil(n_pts / 100)
    return oq[:, :, :m_pts], ob[:, :m_pts]


def predict_causal_q100_backbone(model, df_single, global_scaler, device, n_core_ch=18):
    """Single forward causal pass emitting frame-level probabilities for Q=100."""
    model.eval()
    x_2d = global_scaler.transform(df_single[CHANNELS_24].fillna(0).values).T[:n_core_ch].astype(np.float32)
    measure_gpu_sync()
    t0 = time.perf_counter()
    with torch.no_grad():
        oq, _ = _forward_causal_q100(model, x_2d, n_core_ch, device)
        frame_probs = torch.softmax(oq, dim=1)[0].T.cpu().numpy()
    measure_gpu_sync()
    return frame_probs, time.perf_counter() - t0


def train_causal_q100_backbone(arch_kind, train_tensors, test_file_dfs, global_scaler, device, config, n_core_ch=18):
    """Train CausalArchA_Clock100x or CausalArchB_Pyramid100x without future reverse augmentation."""
    crit_smooth = nn.CrossEntropyLoss(label_smoothing=0.03)
    crit_bnd = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([10.0], device=device))

    if arch_kind == "A":
        model = CausalArchA_Clock100x(in_channels=n_core_ch, num_classes=config["num_classes"]).to(device)
    else:
        model = CausalArchB_Pyramid100x(in_channels=n_core_ch, num_classes=config["num_classes"]).to(device)

    epochs = 36
    opt = optim.AdamW(model.parameters(), lr=2.2e-3, weight_decay=1.5e-4)
    sched = optim.lr_scheduler.SequentialLR(
        opt,
        [optim.lr_scheduler.LinearLR(opt, 0.2, 1.0, 4), optim.lr_scheduler.CosineAnnealingLR(opt, epochs - 4, 1e-5)],
        [4],
    )
    trace_indices = list(range(len(train_tensors)))
    swa_state, swa_n = None, 0

    measure_gpu_sync()
    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        random.shuffle(trace_indices)
        for idx in trace_indices:
            x_m, y_v = train_tensors[idx]
            s_row = random.randint(0, 3) * 100
            x_aug, y_aug = x_m[:n_core_ch, s_row:], y_v[s_row:]
            yq_aug = y_aug[: math.ceil(len(y_aug) / 100) * 100 : 100]
            bnd_t = np.zeros(len(yq_aug), dtype=np.float32)
            bnd_t[1:] = (yq_aug[1:] != yq_aug[:-1]).astype(np.float32)
            opt.zero_grad()
            out_q, out_b = _forward_causal_q100(model, x_aug, n_core_ch, device)
            loss = 0.85 * crit_smooth(
                out_q, torch.tensor(yq_aug, dtype=torch.long, device=device).unsqueeze(0)
            ) + 0.15 * crit_bnd(
                out_b, torch.tensor(bnd_t, dtype=torch.float32, device=device).unsqueeze(0)
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        if ep > epochs - 6:
            swa_state, swa_n = update_swa_accumulator(model, swa_state, swa_n)

    finalize_swa_weights(model, swa_state, swa_n, device)
    measure_gpu_sync()
    tr_time = time.perf_counter() - t0

    probs_l, inf_time = [], 0.0
    for _, df_f in test_file_dfs:
        pf, dt = predict_causal_q100_backbone(model, df_f, global_scaler, device, n_core_ch=n_core_ch)
        probs_l.append(pf)
        inf_time += dt
    return {"model": model, "frame_probs": probs_l, "train_time": tr_time, "infer_time": inf_time}


def train_causal_arch_c(
    q100_train_list, q100_test_list, X_q100_tr, y_q100_tr, q100_scaler, n_q100_cols, device, config
):
    """Train CausalArchC (causal 116D frame SE-Net + uni-GRU + causal attn + GBDT)."""
    crit_smooth = nn.CrossEntropyLoss(label_smoothing=0.03)
    traces_tr = [(q100_scaler.transform(x_df.values).T.astype(np.float32), y_f) for x_df, y_f in q100_train_list]

    measure_gpu_sync()
    t0_neural = time.perf_counter()
    dl_model = CausalArchC_Quantum100Net(in_c=n_q100_cols, num_classes=config["num_classes"], d_model=160).to(device)
    epochs = 40
    opt = optim.AdamW(dl_model.parameters(), lr=2.0e-3, weight_decay=2e-4)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    idx_list = list(range(len(traces_tr)))
    swa_state, swa_n = None, 0

    for ep in range(1, epochs + 1):
        dl_model.train()
        random.shuffle(idx_list)
        for idx in idx_list:
            xm, yf = traces_tr[idx]
            xm_noisy = xm + np.random.normal(0, 0.03, xm.shape).astype(np.float32)
            opt.zero_grad()
            bx = torch.tensor(xm_noisy, dtype=torch.float32, device=device).unsqueeze(0)
            loss = crit_smooth(dl_model(bx), torch.tensor(yf, dtype=torch.long, device=device).unsqueeze(0))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(dl_model.parameters(), 1.0)
            opt.step()
        sched.step()
        if ep > epochs - 6:
            swa_state, swa_n = update_swa_accumulator(dl_model, swa_state, swa_n)
    finalize_swa_weights(dl_model, swa_state, swa_n, device)
    measure_gpu_sync()
    tr_neural = time.perf_counter() - t0_neural

    t0_gbdt = time.perf_counter()
    q100_lgb = lgb.LGBMClassifier(
        n_estimators=450, learning_rate=0.05, num_leaves=63, subsample=0.8,
        colsample_bytree=0.8, random_state=config["random_seed"], verbose=-1, n_jobs=4
    ).fit(X_q100_tr, y_q100_tr)
    q100_cat = CatBoostClassifier(
        iterations=450, learning_rate=0.07, depth=6, random_state=config["random_seed"],
        verbose=0, thread_count=4
    ).fit(X_q100_tr, y_q100_tr)
    tr_total = tr_neural + (time.perf_counter() - t0_gbdt)

    probs_l, inf_time = [], 0.0
    dl_model.eval()
    with torch.no_grad():
        for q_df, _ in q100_test_list:
            xm = q100_scaler.transform(q_df.values).T.astype(np.float32)
            measure_gpu_sync()
            t0 = time.perf_counter()
            p_dl = torch.softmax(dl_model(torch.tensor(xm, dtype=torch.float32, device=device).unsqueeze(0)), dim=1)[0].T.cpu().numpy()
            x_q = q_df.values.astype(np.float32)
            pf = 0.65 * p_dl + 0.20 * q100_lgb.predict_proba(x_q) + 0.15 * q100_cat.predict_proba(x_q)
            measure_gpu_sync()
            inf_time += time.perf_counter() - t0
            probs_l.append(pf)

    return {"dl_model": dl_model, "q100_lgb": q100_lgb, "q100_cat": q100_cat, "frame_probs": probs_l, "train_time": tr_total, "infer_time": inf_time}


def train_causal_arch_d(train_tensors, test_file_dfs, global_scaler, device, config):
    """Train CausalArchD (step-causal 24-Ch multi-dilation SE stack + uni-GRU)."""
    from torch.utils.data import DataLoader
    from .features import CachedSegmentDataset

    crit_smooth = nn.CrossEntropyLoss(label_smoothing=0.03)
    model = CausalArchD_OmniScale24Ch(in_channels=24, num_classes=config["num_classes"]).to(device)
    epochs = 24
    seg_ds = CachedSegmentDataset(train_tensors, seq_len=8192, stride=6144, n_channels=24, channels_first=True)
    seg_loader = DataLoader(seg_ds, batch_size=8, shuffle=True)

    opt = optim.AdamW(model.parameters(), lr=2.2e-3, weight_decay=1.5e-4)
    sched = optim.lr_scheduler.SequentialLR(
        opt,
        [optim.lr_scheduler.LinearLR(opt, 0.2, 1.0, 4), optim.lr_scheduler.CosineAnnealingLR(opt, epochs - 4, 1e-5)],
        [4],
    )

    measure_gpu_sync()
    t0 = time.perf_counter()
    for _ in range(epochs):
        model.train()
        for bx, by in seg_loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad()
            loss = crit_smooth(model(bx), by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
    measure_gpu_sync()
    tr_time = time.perf_counter() - t0

    row_probs_l, frame_probs_l, inf_time = [], [], 0.0
    for _, df_f in test_file_dfs:
        pr, _, dt = _predict_full_trace_causal_step(model, df_f, global_scaler, 24, device)
        row_probs_l.append(pr)
        frame_probs_l.append(pool_row_probs_to_quantum100(pr, Q=config["Q"]))
        inf_time += dt
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {"model": model, "step_probs": row_probs_l, "frame_probs": frame_probs_l, "train_time": tr_time, "infer_time": inf_time}


def evaluate_causal_model_record(
    name,
    family,
    test_file_dfs,
    unified_y_test,
    train_time_s,
    infer_time_s,
    Q=100,
    min_frames=3,
    trans_penalty=1.4,
    step_probs_list=None,
    completed_frame_probs_list=None,
    lookahead_lag=0,
    custom_step_preds_list=None,
    custom_eval_mode=None,
):
    """Evaluate causal step-level, decoded-step, or completed-frame streaming classification & segmentation."""
    t_post0 = time.perf_counter()
    if custom_step_preds_list is not None:
        raw_preds = np.concatenate([np.asarray(p, dtype=np.int64) for p in custom_step_preds_list])
        eval_mode = custom_eval_mode or "Step-Causal Post-Processed (lag=0 steps)"
        aqm_sched_mode = "step_labels"
    elif step_probs_list is not None:
        raw_preds = np.concatenate([np.argmax(pr, axis=1) for pr in step_probs_list])
        eval_mode = custom_eval_mode or "Step-Causal (lag=0 steps)"
        aqm_sched_mode = "step"
    elif completed_frame_probs_list is not None:
        # Strictly causal completed-frame decoding: frame m prediction emits at (m+1)*Q - 1;
        # for real-time row evaluation, each step uses latest decoded frame (m - 1 - lag).
        pred_chunks = []
        for idx, (_, df_f) in enumerate(test_file_dfs):
            pf = completed_frame_probs_list[idx]
            fp, _ = viterbi_fixed_lag_streaming_decode(
                pf, min_frames=min_frames, trans_penalty=trans_penalty,
                lookahead_lag=lookahead_lag, Q=Q, target_len=len(df_f),
            )
            n_f = len(df_f)
            idx_arr = np.arange(n_f)
            m_done = np.clip((idx_arr // Q) - 1 - lookahead_lag, 0, len(fp) - 1)
            shifted = fp[m_done]
            warmup_end = min(n_f, Q * (1 + lookahead_lag))
            shifted[:warmup_end] = 0
            pred_chunks.append(shifted)
        raw_preds = np.concatenate(pred_chunks)
        eval_mode = f"Frame-Causal Streaming Viterbi (lag={lookahead_lag} frames)"
        aqm_sched_mode = "frame"
    else:
        raise ValueError("Provide either step_probs_list or completed_frame_probs_list.")

    post_t = time.perf_counter() - t_post0
    acc = accuracy_score(unified_y_test, raw_preds) * 100.0
    f1 = f1_score(unified_y_test, raw_preds, average="macro") * 100.0
    reg_acc = accuracy_score(unified_y_test // 4, raw_preds // 4) * 100.0
    seg_m = compute_segmentation_metrics(unified_y_test, raw_preds, Q=Q)
    lat_ms_1k = ((infer_time_s + post_t) * 1000.0) / (len(unified_y_test) / 1000.0)

    row = {
        "Model": name,
        "Family": family,
        "Causal Mode": eval_mode,
        "Accuracy (%)": round(acc, 2),
        "3-Regime Acc (%)": round(reg_acc, 2),
        "Macro F1 (%)": round(f1, 2),
        "Segment F1 (%)": seg_m["Segment F1 (%)"],
        "Boundary F1 (%)": seg_m["Boundary F1 (%)"],
        "Pred Segments": seg_m["Pred Segments"],
        "Mean Delay (steps)": seg_m["Mean Delay (steps)"],
        "Train Time (s)": round(train_time_s, 1),
        "Causal Latency (ms/1k)": round(lat_ms_1k, 3),
        "_aqm_mode": aqm_sched_mode,
        "_lookahead_lag": lookahead_lag,
        "_step_probs": step_probs_list,
        "_step_labels": custom_step_preds_list,
        "_frame_probs": completed_frame_probs_list,
    }
    print(
        f"[{name:44s}] | Acc: {row['Accuracy (%)']:5.2f}% | Reg: {row['3-Regime Acc (%)']:5.2f}% | "
        f"SegF1: {row['Segment F1 (%)']:5.2f}% | Delay: {row['Mean Delay (steps)']:5.1f} | "
        f"Lat: {row['Causal Latency (ms/1k)']:6.3f} ms/1k"
    )
    return row


def run_aqm_closed_loop_all_models(causal_records, test_file_dfs, Q=100, artifacts_dir="."):
    """Run trace-driven closed-loop AQM evaluation across Drop-Tail, Static RED, all causal models, and Oracle."""
    trace_params = [
        infer_trace_queue_params(
            df_f["portPktIn"].values, df_f["portPktOut"].values, df_f["qSize"].values
        )
        for _, df_f in test_file_dfs
    ]

    def _agg_results(per_file_dicts):
        keys = per_file_dicts[0].keys()
        return {k: round(float(np.mean([d[k] for d in per_file_dicts])), 4) for k in keys}

    aqm_rows = []
    # 1. Baseline network queue controllers (no ML)
    for pol_name, pol_key in [("0a. Baseline: Drop-Tail (FIFO)", "drop_tail"), ("0b. Baseline: Static RED", "static_red")]:
        f_res = [
            simulate_aqm_trace(df_f["portPktIn"].values, v_cap, b_max, policy=pol_key)
            for (_, df_f), (v_cap, b_max) in zip(test_file_dfs, trace_params)
        ]
        summary = {"Controller / Model": pol_name, "Regime Source": pol_key}
        summary.update(_agg_results(f_res))
        aqm_rows.append(summary)

    # 2. Every causal ML model driving Adaptive Regime-Aware AQM
    for rec in causal_records:
        f_res = []
        for idx, ((_, df_f), (v_cap, b_max)) in enumerate(zip(test_file_dfs, trace_params)):
            if rec["_aqm_mode"] == "step":
                sched = causal_step_regime_schedule(len(df_f), step_probs=rec["_step_probs"][idx], Q=Q)
            elif rec["_aqm_mode"] == "step_labels":
                sched = causal_step_regime_schedule(len(df_f), step_labels=rec["_step_labels"][idx], Q=Q)
            else:
                sched = causal_step_regime_schedule(
                    len(df_f),
                    completed_frame_probs=rec["_frame_probs"][idx],
                    Q=Q,
                    lookahead_lag=rec.get("_lookahead_lag", 0),
                )
            f_res.append(
                simulate_aqm_trace(
                    df_f["portPktIn"].values, v_cap, b_max,
                    policy="adaptive_regime", causal_schedule=sched
                )
            )
        summary = {"Controller / Model": rec["Model"], "Regime Source": rec["Causal Mode"]}
        summary.update(_agg_results(f_res))
        aqm_rows.append(summary)

    # 3. Oracle upper bound (ground-truth causal labels)
    f_oracle = []
    for (_, df_f), (v_cap, b_max) in zip(test_file_dfs, trace_params):
        sched = causal_step_regime_schedule(len(df_f), step_labels=df_f["label"].values, Q=Q)
        f_oracle.append(
            simulate_aqm_trace(
                df_f["portPktIn"].values, v_cap, b_max,
                policy="adaptive_regime", causal_schedule=sched
            )
        )
    oracle_summary = {"Controller / Model": "Z. Oracle Ground-Truth Regime AQM", "Regime Source": "Ground Truth"}
    oracle_summary.update(_agg_results(f_oracle))
    aqm_rows.append(oracle_summary)

    df_aqm = pd.DataFrame(aqm_rows)
    df_aqm.to_csv(os.path.join(artifacts_dir, "aqm_closed_loop_benchmark.csv"), index=False)

    # Export clean causal classification table (dropping private array objects)
    clean_cols = [c for c in causal_records[0].keys() if not c.startswith("_")]
    df_causal = pd.DataFrame([{k: r[k] for k in clean_cols} for r in causal_records])
    df_causal.to_csv(os.path.join(artifacts_dir, "causal_streaming_benchmark.csv"), index=False)

    # Plot 2-panel causal AQM Pareto trade-offs (avoids X=0 collision when B_max prevents overflow)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    key_offsets = {
        "0a. Baseline: Drop-Tail (FIFO)": (-10, -14),
        "0b. Baseline: Static RED": (-10, 10),
        "9. Causal WaveNet-TCN (18-Ch)": (8, 12),
        "9c. Causal WaveNet-TCN + Hysteresis (lag=0)": (10, 4),
        "1b. LightGBM + Streaming Viterbi (lag=0)": (8, -12),
        "20. Causal Arch B (Edge Pyr-100x+Vit)": (8, 8),
        "21. Causal QD-HybNet (StreamVit lag=0)": (8, -4),
        "21. Causal QD-HybNet (StreamVit lag=2)": (-80, 12),
        "22. Causal CDASBackbone (Step-Raw 18-Ch)": (10, -10),
        "22d. Causal CDAS + BOCPD+Hyst (lag=0)": (10, 16),
        "Z. Oracle Ground-Truth Regime AQM": (8, -16),
    }

    for ax_idx, (x_col, x_scale, x_lbl, title_sfx) in enumerate([
        ("p99_queue", 1000.0, "P99 Tail Queue Length (k packets) [Lower = Better]", "(a) Mean vs. P99 Tail Queue"),
        ("early_aqm_drop_pct", 1.0, "Early AQM Marking/Drop Rate (%) [Pareto Trade-Off]", "(b) Delay vs. Early Drop Trade-Off"),
    ]):
        ax = axes[ax_idx]
        for _, r in df_aqm.iterrows():
            name = r["Controller / Model"]
            c = "red" if "Drop-Tail" in name else (
                "orange" if "Static RED" in name else (
                    "green" if "QD-HybNet" in name else (
                        "purple" if "Oracle" in name else (
                            "teal" if "WaveNet-TCN" in name else "steelblue"
                        )
                    )
                )
            )
            m = "s" if ("Drop-Tail" in name or "Static" in name) else (
                "*" if ("QD-HybNet" in name or "Oracle" in name or "WaveNet-TCN" in name) else "o"
            )
            sz = 170 if m == "*" else 70
            xv = r[x_col] / x_scale
            yv = r["mean_queue"] / 1000.0
            ax.scatter(xv, yv, color=c, marker=m, s=sz, alpha=0.85)
            if name in key_offsets:
                dx, dy = key_offsets[name]
                short_name = name.replace("Baseline: ", "").replace(" (18-Ch)", "").replace(" Ground-Truth Regime AQM", "")
                ax.annotate(
                    short_name, (xv, yv), xytext=(dx, dy), textcoords="offset points",
                    fontsize=8, arrowprops={"arrowstyle": "-", "alpha": 0.4, "lw": 0.8}
                )
        ax.set_xlabel(x_lbl)
        ax.set_ylabel("Mean Router Queue Length (k packets)")
        ax.set_title(title_sfx)
        ax.grid(True, alpha=0.3)

    fig.suptitle("Trace-Driven Closed-Loop AQM Trade-Off Across Causal Models (Hold-Out Traces)", fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(artifacts_dir, "fig_aqm_queue_vs_overflow.png"), dpi=300)
    plt.show()

    return df_causal, df_aqm