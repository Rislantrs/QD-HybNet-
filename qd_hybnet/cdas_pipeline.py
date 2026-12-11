"""Training, Optuna TPE tuning, multi-seed evaluation, AQM gating, and dataset export for CDAS."""

import glob
import json
import os
import random
import re
import time

import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader

from .aqm_core import (
    causal_step_regime_schedule,
    infer_trace_queue_params,
    simulate_aqm_trace,
)
from .causal_models import CausalWaveNetTCN
from .cdas_model import (
    CDAS_TCN_DualHead,
    CDASBackbone,
    DualHeadTemperatureScaler,
    compute_ece_and_nll,
)
from .data import seed_everything
from .evaluation import (
    compute_segmentation_metrics,
    file_level_bootstrap_ci,
    measure_gpu_sync,
    pool_row_probs_to_quantum100,
)
from .features import CORE_18_CHANNELS, CachedSegmentDataset, extract_telemetry_features
from .hsmm_core import (
    decode_hsmm_fixed_lag,
    estimate_hsmm_priors_from_labels,
    expand_frames_to_steps,
)
from .models import MS_SE_WaveUNet_BiGRU
from .streaming_decoders import apply_causal_decoder, tune_causal_decoders_on_val
from .training import average_state_dicts


def infer_cdas_full_trace(model, df_single, global_scaler, device, n_core_ch=18):
    """Run strictly causal single-pass full-trace inference returning raw (N, 12) and (N, 3) logits."""
    model.eval()
    x_2d = (
        global_scaler.transform(df_single[CORE_18_CHANNELS].fillna(0).values)
        if len(global_scaler.mean_) == n_core_ch
        else global_scaler.transform(
            np.hstack([df_single[CORE_18_CHANNELS].fillna(0).values, np.zeros((len(df_single), len(global_scaler.mean_) - n_core_ch), dtype=np.float32)])
        )[:, :n_core_ch]
    )
    x_in = x_2d.T.astype(np.float32)
    measure_gpu_sync()
    t0 = time.perf_counter()
    with torch.no_grad():
        bx = torch.tensor(x_in, dtype=torch.float32, device=device).unsqueeze(0)
        ls, lr = model(bx)
        ls_np = ls[0].T.cpu().numpy()
        lr_np = lr[0].T.cpu().numpy()
    measure_gpu_sync()
    return ls_np, lr_np, time.perf_counter() - t0


def _train_cdas_core(
    train_tensors,
    val_tensors,
    params,
    device,
    seed=42,
    epochs=28,
    seq_len=4096,
    stride=1536,
    n_core_ch=18,
):
    """Train one seed of CDASBackbone on 18-Ch causal segments with best-val Top-3 soup."""
    seed_everything(seed)
    train_18 = [(x[:n_core_ch], y) for x, y in train_tensors]
    val_18 = [(x[:n_core_ch], y) for x, y in val_tensors]

    tr_ds = CachedSegmentDataset(train_18, seq_len=seq_len, stride=stride, n_channels=n_core_ch, channels_first=True)
    va_ds = CachedSegmentDataset(val_18, seq_len=seq_len, stride=2048, n_channels=n_core_ch, channels_first=True)
    tr_loader = DataLoader(tr_ds, batch_size=24, shuffle=True)
    va_loader = DataLoader(va_ds, batch_size=24, shuffle=False)

    model = CDASBackbone(
        in_channels=n_core_ch,
        num_scenarios=12,
        num_regimes=3,
        base_c=int(params["base_c"]),
        n_dilations=int(params["n_dilations"]),
        dropout=float(params["dropout"]),
    ).to(device)

    crit_s = nn.CrossEntropyLoss(label_smoothing=0.03)
    crit_r = nn.CrossEntropyLoss(label_smoothing=0.02)
    crit_val = nn.CrossEntropyLoss()
    opt = optim.AdamW(model.parameters(), lr=float(params["lr"]), weight_decay=1.5e-4)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    lam_reg = float(params["lambda_regime"])

    top3 = []
    measure_gpu_sync()
    t0 = time.perf_counter()
    for _ in range(epochs):
        model.train()
        for bx, by in tr_loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad()
            ls, lr_out = model(bx)
            loss = crit_s(ls, by) + lam_reg * crit_r(lr_out, by // 4)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        model.eval()
        val_losses = []
        with torch.no_grad():
            for bx, by in va_loader:
                bx, by = bx.to(device), by.to(device)
                ls, lr_out = model(bx)
                vl = crit_val(ls, by) + lam_reg * crit_val(lr_out, by // 4)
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
    train_time = time.perf_counter() - t0
    return model, train_time


def tune_cdas_with_optuna(
    train_tensors, val_tensors, val_file_dfs, global_scaler, device, n_trials=8, tune_epochs=10, seed=42
):
    """Run Optuna TPE hyperparameter search strictly on validation traces."""
    print(f"=== OPTUNA TPE SYSTEMATIC SEARCH ({n_trials} Trials, {tune_epochs} Epochs/Trial, Val-Only) ===")

    def objective(trial):
        params = {
            "base_c": trial.suggest_categorical("base_c", [32, 48, 64]),
            "n_dilations": trial.suggest_categorical("n_dilations", [3, 4]),
            "dropout": trial.suggest_float("dropout", 0.06, 0.22),
            "lr": trial.suggest_float("lr", 9e-4, 3e-3, log=True),
            "lambda_regime": trial.suggest_float("lambda_regime", 0.25, 0.70),
        }
        mdl, _ = _train_cdas_core(
            train_tensors, val_tensors, params, device, seed=seed, epochs=tune_epochs
        )
        y_true_v, y_pred_s, y_pred_r = [], [], []
        for _, df_v in val_file_dfs:
            ls, lr_out, _ = infer_cdas_full_trace(mdl, df_v, global_scaler, device)
            y_true_v.append(df_v["label"].values.astype(np.int64))
            y_pred_s.append(np.argmax(ls, axis=1))
            y_pred_r.append(np.argmax(lr_out, axis=1))
        yt = np.concatenate(y_true_v)
        ys = np.concatenate(y_pred_s)
        yr = np.concatenate(y_pred_r)
        macro_f1 = f1_score(yt, ys, average="macro")
        reg_acc = accuracy_score(yt // 4, yr)
        del mdl
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return float(macro_f1 + 0.35 * reg_acc)

    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    print(f"Best Val Score: {study.best_value:.4f} | Best Params: {study.best_params}")
    return study.best_params, study


def fit_scaler_and_priors_train_only(train_files, loader_fn, seed=42):
    """Estimate HSMM structural priors (Q, D_min, transitions) and StandardScaler strictly from train files."""
    from sklearn.preprocessing import StandardScaler

    label_seqs = []
    samples = []
    for f in train_files:
        raw_df = loader_fn(f)
        feat_df = extract_telemetry_features(raw_df, include_tabular_extras=False, causal=True)
        label_seqs.append(feat_df["label"].values.astype(np.int64).tolist())
        step = max(1, len(feat_df) // 5000)
        samples.append(feat_df[CORE_18_CHANNELS].fillna(0).iloc[::step].values)

    scaler_18 = StandardScaler().fit(np.vstack(samples))
    priors = estimate_hsmm_priors_from_labels(label_seqs, num_classes=12)
    print(
        f"Train-Only MLE Structural Priors -> Q_est={priors['Q_est']} ({priors['grid_mode']}, "
        f"align={priors['alignment_ratio']*100:.2f}%), D_min_est={priors['D_min_est']} "
        f"(min_run={priors['min_run_steps']} steps)"
    )
    return scaler_18, priors


def prepare_cdas_18ch_partitions(train_files, val_files, test_files, loader_fn, scaler_18):
    """Extract strictly causal 18-Ch tensors and test DataFrames without SHAP or Q100 extras."""
    train_tensors, val_tensors, val_file_dfs, test_file_dfs, y_test_list = [], [], [], [], []
    for f in train_files:
        w_df = extract_telemetry_features(loader_fn(f), include_tabular_extras=False, causal=True)
        x_m = scaler_18.transform(w_df[CORE_18_CHANNELS].fillna(0).values).T.astype(np.float32)
        train_tensors.append((x_m, w_df["label"].values.astype(np.int64)))

    for f in val_files:
        w_df = extract_telemetry_features(loader_fn(f), include_tabular_extras=False, causal=True)
        x_m = scaler_18.transform(w_df[CORE_18_CHANNELS].fillna(0).values).T.astype(np.float32)
        val_tensors.append((x_m, w_df["label"].values.astype(np.int64)))
        val_file_dfs.append((os.path.basename(f).replace(".csv", ""), w_df))

    for f in test_files:
        df_f = extract_telemetry_features(loader_fn(f), include_tabular_extras=False, causal=True)
        test_file_dfs.append((os.path.basename(f).replace(".csv", ""), df_f))
        y_test_list.append(df_f["label"].values.astype(np.int64))

    return {
        "train_tensors": train_tensors,
        "val_tensors": val_tensors,
        "val_file_dfs": val_file_dfs,
        "test_file_dfs": test_file_dfs,
        "unified_y_test": np.concatenate(y_test_list),
    }


def calibrate_aqm_confidence_gate(val_file_dfs, val_reg_probs_list, step_labels_key="label"):
    """Select optimal Static-RED fallback threshold tau_conf strictly on validation traces."""
    trace_params = [
        infer_trace_queue_params(df["portPktIn"].values, df["portPktOut"].values, df["qSize"].values)
        for _, df in val_file_dfs
    ]
    static_queues = []
    static_ovf = []
    for (_, df_v), (v_cap, b_max) in zip(val_file_dfs, trace_params):
        res_s = simulate_aqm_trace(df_v["portPktIn"].values, v_cap, b_max, policy="static_red")
        static_queues.append(res_s["mean_queue"])
        static_ovf.append(res_s["overflow_drop_pct"])
    base_ovf = float(np.mean(static_ovf))

    best_tau, best_q = 0.55, float("inf")
    for tau in [0.40, 0.50, 0.55, 0.65, 0.75]:
        qs, ovfs = [], []
        for idx, ((_, df_v), (v_cap, b_max)) in enumerate(zip(val_file_dfs, trace_params)):
            sched = causal_step_regime_schedule(len(df_v), step_regime_probs=val_reg_probs_list[idx])
            r = simulate_aqm_trace(
                df_v["portPktIn"].values, v_cap, b_max,
                policy="adaptive_regime", causal_schedule=sched, conf_threshold=tau
            )
            qs.append(r["mean_queue"])
            ovfs.append(r["overflow_drop_pct"])
        if float(np.mean(ovfs)) <= base_ovf + 0.05 and float(np.mean(qs)) < best_q:
            best_q = float(np.mean(qs))
            best_tau = tau
    return float(best_tau)


def decode_cdas_predictions_with_mode(
    scen_probs_list,
    priors,
    file_lengths,
    grid_stride=None,
    lookahead_lag=0,
    trans_scale=1.0,
):
    """Apply strictly causal completed-frame HSMM (or offline HSMM when lag is None)."""
    q_step = int(grid_stride) if grid_stride is not None else int(priors["Q_est"])
    if grid_stride is not None and grid_stride != priors["Q_est"]:
        # Re-scale D_min proportionally when testing grid-free stride
        d_scaled = max(1, round(priors["min_run_steps"] / q_step))
        active_priors = dict(priors, Q_est=q_step, D_min_est=d_scaled)
    else:
        active_priors = priors

    step_preds = []
    for pr_s, n_f in zip(scen_probs_list, file_lengths):
        fp_q = pool_row_probs_to_quantum100(pr_s, Q=q_step)
        dec_frames = decode_hsmm_fixed_lag(fp_q, active_priors, lookahead_lag=lookahead_lag, trans_scale=trans_scale)
        raw_steps = np.asarray(expand_frames_to_steps(dec_frames, q_step, target_len=n_f), dtype=np.int64)
        if lookahead_lag is not None:
            # Causal emitted prediction shift: frame m result available only after (m + 1 + lag) * Q
            idx_arr = np.arange(n_f)
            m_avail = np.clip((idx_arr // q_step) - 1 - lookahead_lag, 0, len(dec_frames) - 1)
            causal_steps = np.asarray(dec_frames, dtype=np.int64)[m_avail]
            warmup = min(n_f, q_step * (1 + lookahead_lag))
            causal_steps[:warmup] = int(np.argmax(pr_s[0]))
            step_preds.append(causal_steps)
        else:
            step_preds.append(raw_steps)
    return step_preds


def run_cdas_5seed_experiment(
    train_tensors,
    val_tensors,
    val_file_dfs,
    test_file_dfs,
    priors,
    best_params,
    global_scaler,
    device,
    seeds=(42, 101, 202, 303, 404),
    epochs=26,
    artifacts_dir="./reproducibility_artifacts_cdas",
):
    """Run multi-seed CDAS evaluation, temperature scaling, mode comparisons, and AQM test."""
    os.makedirs(artifacts_dir, exist_ok=True)
    y_test_list = [df_f["label"].values.astype(np.int64) for _, df_f in test_file_dfs]
    file_lens = [len(y) for y in y_test_list]
    unified_y = np.concatenate(y_test_list)
    q_est = priors["Q_est"]

    seed_rows = []
    last_bundle = None

    for seed_idx, s_val in enumerate(seeds):
        if last_bundle is not None and seed_idx < len(seeds):
            last_bundle["model"] = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        mdl, tr_t = _train_cdas_core(
            train_tensors, val_tensors, best_params, device, seed=s_val, epochs=epochs
        )
        # Fit temperature scaling + confidence gate strictly on validation
        val_ls, val_lr, val_y = [], [], []
        for _, df_v in val_file_dfs:
            ls_v, lr_v, _ = infer_cdas_full_trace(mdl, df_v, global_scaler, device)
            val_ls.append(ls_v)
            val_lr.append(lr_v)
            val_y.append(df_v["label"].values.astype(np.int64))
        t_scaler = DualHeadTemperatureScaler().fit(
            np.vstack(val_ls), np.vstack(val_lr), np.concatenate(val_y)
        )
        val_scen_probs = [t_scaler.apply_softmax(lv, t_scaler.t_scen) for lv in val_ls]
        val_reg_probs = [t_scaler.apply_softmax(lr_v, t_scaler.t_reg) for lr_v in val_lr]
        tau_conf = calibrate_aqm_confidence_gate(val_file_dfs, val_reg_probs)

        # Inference on hold-out test files
        test_ls, test_lr, inf_t = [], [], 0.0
        for _, df_t in test_file_dfs:
            ls_t, lr_t, dt = infer_cdas_full_trace(mdl, df_t, global_scaler, device)
            test_ls.append(ls_t)
            test_lr.append(lr_t)
            inf_t += dt

        scen_probs = [t_scaler.apply_softmax(ls_t, t_scaler.t_scen) for ls_t in test_ls]
        reg_probs = [t_scaler.apply_softmax(lr_t, t_scaler.t_reg) for lr_t in test_lr]

        preds_l0 = decode_cdas_predictions_with_mode(scen_probs, priors, file_lens, lookahead_lag=0)
        preds_l1 = decode_cdas_predictions_with_mode(scen_probs, priors, file_lens, lookahead_lag=1)
        preds_off = decode_cdas_predictions_with_mode(scen_probs, priors, file_lens, lookahead_lag=None)
        preds_gf = decode_cdas_predictions_with_mode(scen_probs, priors, file_lens, grid_stride=20, lookahead_lag=0)

        p_l0_all = np.concatenate(preds_l0)
        p_l1_all = np.concatenate(preds_l1)
        p_off_all = np.concatenate(preds_off)
        p_gf_all = np.concatenate(preds_gf)
        r_step_all = np.concatenate([np.argmax(rp, axis=1) for rp in reg_probs])

        cal_scen = compute_ece_and_nll(np.vstack(scen_probs), unified_y)
        cal_reg = compute_ece_and_nll(np.vstack(reg_probs), unified_y // 4)
        seg_l0 = compute_segmentation_metrics(unified_y, p_l0_all, Q=q_est)
        seg_off = compute_segmentation_metrics(unified_y, p_off_all, Q=q_est)

        row = {
            "seed": s_val,
            "t_scen": round(t_scaler.t_scen, 3),
            "t_reg": round(t_scaler.t_reg, 3),
            "tau_conf": round(tau_conf, 2),
            "causal_l0_acc": round(accuracy_score(unified_y, p_l0_all) * 100, 2),
            "causal_l0_f1": round(f1_score(unified_y, p_l0_all, average="macro") * 100, 2),
            "causal_l1_acc": round(accuracy_score(unified_y, p_l1_all) * 100, 2),
            "gridfree_q20_acc": round(accuracy_score(unified_y, p_gf_all) * 100, 2),
            "offline_hsmm_acc": round(accuracy_score(unified_y, p_off_all) * 100, 2),
            "offline_hsmm_f1": round(f1_score(unified_y, p_off_all, average="macro") * 100, 2),
            "regime3_step_acc": round(accuracy_score(unified_y // 4, r_step_all) * 100, 2),
            "causal_seg_f1": seg_l0["Segment F1 (%)"],
            "causal_bnd_f1": seg_l0["Boundary F1 (%)"],
            "offline_seg_f1": seg_off["Segment F1 (%)"],
            "ece_scen": cal_scen["ece"],
            "ece_reg": cal_reg["ece"],
            "train_time_s": round(tr_t, 1),
            "infer_ms_1k": round((inf_t * 1000.0) / (len(unified_y) / 1000.0), 3),
        }
        seed_rows.append(row)
        print(
            f"[Seed {s_val}] L=0 Acc={row['causal_l0_acc']:.2f}% | Offline={row['offline_hsmm_acc']:.2f}% | "
            f"3-Reg={row['regime3_step_acc']:.2f}% | SegF1={row['causal_seg_f1']:.2f}% | "
            f"T=({row['t_scen']:.2f},{row['t_reg']:.2f}) | tau={row['tau_conf']:.2f}"
        )
        last_bundle = {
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
            "preds_l1": preds_l1,
            "preds_off": preds_off,
            "preds_gf": preds_gf,
        }

    df_seeds = pd.DataFrame(seed_rows)
    df_seeds.to_csv(os.path.join(artifacts_dir, "cdas_5seed_summary.csv"), index=False)

    print("\n=== 5-SEED SUMMARY (MEAN +/- STD ON 10 HOLD-OUT FILES) ===")
    for col in ["causal_l0_acc", "causal_l1_acc", "gridfree_q20_acc", "offline_hsmm_acc", "regime3_step_acc", "causal_seg_f1"]:
        print(f"  {col:18s}: {df_seeds[col].mean():.2f}% +/- {df_seeds[col].std():.2f}%")

    # Detailed mode comparison on final calibrated seed
    mode_specs = [
        ("CDAS Step-Raw (argmax, lag=0 steps)", [np.argmax(sp, axis=1) for sp in last_bundle["scen_probs"]]),
        ("CDAS Grid-Free Online HSMM (Q=20, lag=0)", last_bundle["preds_gf"]),
        (f"CDAS Causal Online HSMM (Q={q_est}, lag=0)", last_bundle["preds_l0"]),
        (f"CDAS Causal Online HSMM (Q={q_est}, lag=1)", last_bundle["preds_l1"]),
        (f"CDAS Causal Online HSMM (Q={q_est}, lag=2)", decode_cdas_predictions_with_mode(last_bundle["scen_probs"], priors, file_lens, lookahead_lag=2)),
        (f"CDAS Offline HSMM (Q={q_est}, Fair Comparison)", last_bundle["preds_off"]),
    ]
    mode_rows = []
    for m_name, plist in mode_specs:
        pa = np.concatenate(plist)
        sm = compute_segmentation_metrics(unified_y, pa, Q=q_est)
        mode_rows.append(
            {
                "Mode": m_name,
                "Accuracy (%)": round(accuracy_score(unified_y, pa) * 100, 2),
                "Macro F1 (%)": round(f1_score(unified_y, pa, average="macro") * 100, 2),
                "3-Regime Acc (%)": round(accuracy_score(unified_y // 4, pa // 4) * 100, 2),
                "Segment F1 (%)": sm["Segment F1 (%)"],
                "Boundary F1 (%)": sm["Boundary F1 (%)"],
                "Pred Segments": sm["Pred Segments"],
                "Mean Delay (steps)": sm["Mean Delay (steps)"],
            }
        )
    df_modes = pd.DataFrame(mode_rows)
    df_modes.to_csv(os.path.join(artifacts_dir, "cdas_mode_comparison.csv"), index=False)
    return df_seeds, df_modes, last_bundle


def run_phase_shift_robustness_cdas(last_bundle, priors, test_file_dfs):
    """Evaluate phase-offset robustness (dt = 0, +25, +50, +75) on hold-out traces."""
    q_est = priors["Q_est"]
    scen_probs = last_bundle["scen_probs"]
    offsets = [0, q_est // 4, q_est // 2, (3 * q_est) // 4]
    y_all = np.concatenate([df["label"].values.astype(np.int64) for _, df in test_file_dfs])

    rows = []
    for dt in offsets:
        preds = []
        for idx, (_, df_f) in enumerate(test_file_dfs):
            pr_s = scen_probs[idx]
            n_f = len(df_f)
            if dt > 0:
                pr_pad = np.vstack([np.repeat(pr_s[:1], dt, axis=0), pr_s])
            else:
                pr_pad = pr_s
            fp_q = pool_row_probs_to_quantum100(pr_pad, Q=q_est)
            dec_f = decode_hsmm_fixed_lag(fp_q, priors, lookahead_lag=0)
            expanded = np.asarray(expand_frames_to_steps(dec_f, q_est, target_len=len(pr_pad)), dtype=np.int64)
            preds.append(expanded[dt : dt + n_f])
        p_cat = np.concatenate(preds)
        rows.append(
            {
                "Phase Offset (steps)": f"+{dt}",
                "Causal L=0 Accuracy (%)": round(accuracy_score(y_all, p_cat) * 100.0, 2),
                "Causal L=0 Macro F1 (%)": round(f1_score(y_all, p_cat, average="macro") * 100.0, 2),
            }
        )
    return pd.DataFrame(rows)


def _annotate_non_overlapping(ax, items, all_pts, fontsize=7.5):
    """Place scatter annotations greedily without overlapping previously placed boxes."""
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    xr = max(1e-9, x1 - x0)
    yr = max(1e-9, y1 - y0)
    norm_pts = [((px - x0) / xr, (py - y0) / yr) for px, py in all_pts]

    placed = []
    # Spiral offsets in normalized (dx, dy) units
    candidates = [
        (0.025, 0.045), (-0.18, 0.055), (0.025, -0.075), (-0.18, -0.085),
        (0.05, 0.11), (-0.24, 0.11), (0.05, -0.14), (-0.24, -0.14),
        (0.09, 0.17), (-0.28, 0.17), (0.09, -0.20), (-0.28, -0.20),
        (0.14, 0.24), (-0.32, 0.24), (0.14, 0.0), (-0.34, 0.0),
    ]

    for xv, yv, label in items:
        nx, ny = (xv - x0) / xr, (yv - y0) / yr
        bw = min(0.36, 0.0085 * len(label) + 0.03)
        bh = 0.052
        best_pos = (nx + candidates[0][0], ny + candidates[0][1])
        best_penalty = float("inf")

        for dx, dy in candidates:
            tx = max(0.02, min(0.98 - bw, nx + dx))
            ty = max(0.04, min(0.93 - bh, ny + dy))
            pen = abs(dx) + abs(dy)
            # Penalize overlap with previously placed label boxes
            for bx0, by0, bx1, by1 in placed:
                ox = max(0.0, min(tx + bw, bx1) - max(tx, bx0))
                oy = max(0.0, min(ty + bh, by1) - max(ty, by0))
                if ox > 0 and oy > 0:
                    pen += 20.0 + 100.0 * ox * oy
            # Penalize covering data markers
            for px, py in norm_pts:
                if tx - 0.015 <= px <= tx + bw + 0.015 and ty - 0.02 <= py <= ty + bh + 0.02:
                    pen += 3.0
            if pen < best_penalty:
                best_penalty = pen
                best_pos = (tx, ty)
                if pen < 1.0:
                    break

        tx, ty = best_pos
        placed.append((tx, ty, tx + bw, ty + bh))
        data_x = x0 + tx * xr
        data_y = y0 + (ty + 0.015) * yr
        ax.annotate(
            label,
            (xv, yv),
            xytext=(data_x, data_y),
            textcoords="data",
            fontsize=fontsize,
            bbox={"boxstyle": "round,pad=0.16", "fc": "white", "ec": "gray", "alpha": 0.85, "lw": 0.4},
            arrowprops={"arrowstyle": "-", "color": "gray", "alpha": 0.55, "lw": 0.7},
        )


def train_noncausal_teacher(
    train_tensors,
    val_tensors,
    val_file_dfs,
    global_scaler,
    device,
    seed=42,
    epochs=16,
    seq_len=4096,
    stride=1536,
    n_core_ch=18,
):
    """Train MS_SE_WaveUNet_BiGRU non-causal teacher strictly on TRAIN_FILES (18-Ch)."""
    seed_everything(seed)
    train_18 = [(x[:n_core_ch], y) for x, y in train_tensors]
    val_18 = [(x[:n_core_ch], y) for x, y in val_tensors]
    tr_loader = DataLoader(CachedSegmentDataset(train_18, seq_len=seq_len, stride=stride, n_channels=n_core_ch, channels_first=True), batch_size=16, shuffle=True)
    va_loader = DataLoader(CachedSegmentDataset(val_18, seq_len=seq_len, stride=2048, n_channels=n_core_ch, channels_first=True), batch_size=16, shuffle=False)

    teacher = MS_SE_WaveUNet_BiGRU(in_channels=n_core_ch, num_classes=12, base_c=48).to(device)
    crit_tr = nn.CrossEntropyLoss(label_smoothing=0.03)
    crit_va = nn.CrossEntropyLoss()
    opt = optim.AdamW(teacher.parameters(), lr=1.8e-3, weight_decay=1e-4)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    top3 = []
    measure_gpu_sync()
    t0 = time.perf_counter()
    for _ in range(epochs):
        teacher.train()
        for bx, by in tr_loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad()
            loss = crit_tr(teacher(bx), by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(teacher.parameters(), 1.0)
            opt.step()
        sched.step()

        teacher.eval()
        vls = []
        with torch.no_grad():
            for bx, by in va_loader:
                vls.append(crit_va(teacher(bx.to(device)), by.to(device)).item())
        mean_vl = float(np.mean(vls))
        if len(top3) < 3 or mean_vl < top3[-1][0]:
            top3.append((mean_vl, {k: v.detach().cpu().clone() for k, v in teacher.state_dict().items()}))
            top3.sort(key=lambda x: x[0])
            top3 = top3[:3]

    if top3:
        avg_sd = average_state_dicts([sd for _, sd in top3])
        teacher.load_state_dict({k: v.to(device) for k, v in avg_sd.items()})
    measure_gpu_sync()
    tr_t = time.perf_counter() - t0

    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    val_preds, val_ys = [], []
    with torch.no_grad():
        for _, df_v in val_file_dfs:
            # Pad trace multiple of 16 for 4-stage UNet pooling
            x_v = global_scaler.transform(df_v[CORE_18_CHANNELS].fillna(0).values).T[:n_core_ch].astype(np.float32)
            n_v = x_v.shape[1]
            pad_v = (16 - (n_v % 16)) % 16
            if pad_v > 0:
                x_v = np.pad(x_v, ((0, 0), (0, pad_v)), mode="edge")
            bx = torch.tensor(x_v, dtype=torch.float32, device=device).unsqueeze(0)
            logits = teacher(bx)[:, :, :n_v]
            val_preds.append(logits[0].argmax(dim=0).cpu().numpy())
            val_ys.append(df_v["label"].values.astype(np.int64))
    vp, vy = np.concatenate(val_preds), np.concatenate(val_ys)
    val_acc = accuracy_score(vy, vp) * 100.0
    val_reg = accuracy_score(vy // 4, vp // 4) * 100.0
    print(f"Non-Causal Teacher Ready (Train-Only Weights) -> Time: {tr_t:.1f}s | Val Acc: {val_acc:.2f}% | Val 3-Reg: {val_reg:.2f}%")
    return teacher, tr_t, val_acc


def _train_cdas_tcn_student_core(
    train_tensors,
    val_tensors,
    params,
    device,
    teacher_model=None,
    seed=42,
    epochs=26,
    seq_len=4096,
    stride=1536,
    n_core_ch=18,
):
    """Train pure-convolutional CDAS_TCN_DualHead student with optional offline teacher KD."""
    seed_everything(seed)
    train_18 = [(x[:n_core_ch], y) for x, y in train_tensors]
    val_18 = [(x[:n_core_ch], y) for x, y in val_tensors]
    tr_loader = DataLoader(CachedSegmentDataset(train_18, seq_len=seq_len, stride=stride, n_channels=n_core_ch, channels_first=True), batch_size=24, shuffle=True)
    va_loader = DataLoader(CachedSegmentDataset(val_18, seq_len=seq_len, stride=2048, n_channels=n_core_ch, channels_first=True), batch_size=24, shuffle=False)

    model = CDAS_TCN_DualHead(
        in_channels=n_core_ch,
        num_scenarios=12,
        num_regimes=3,
        base_c=int(params["base_c"]),
        n_blocks=int(params["n_blocks"]),
        dropout=float(params["dropout"]),
    ).to(device)

    crit_s = nn.CrossEntropyLoss(label_smoothing=0.03)
    crit_r = nn.CrossEntropyLoss(label_smoothing=0.02)
    crit_val = nn.CrossEntropyLoss()
    opt = optim.AdamW(model.parameters(), lr=float(params["lr"]), weight_decay=1.5e-4)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    lam_reg = float(params["lambda_regime"])
    alpha_kd = float(params.get("alpha_kd", 0.0)) if teacher_model is not None else 0.0
    kd_temp = max(1.0, float(params.get("kd_temp", 2.0)))

    top3 = []
    measure_gpu_sync()
    t0 = time.perf_counter()
    for _ in range(epochs):
        model.train()
        for bx, by in tr_loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad()
            ls, lr_out = model(bx)
            ce_scen = crit_s(ls, by)
            ce_reg = crit_r(lr_out, by // 4)
            if alpha_kd > 0.0 and teacher_model is not None:
                with torch.no_grad():
                    t_logits = teacher_model(bx)
                # Per-step mean KL across classes so gradient magnitude matches CrossEntropy
                kd_loss = F.kl_div(
                    F.log_softmax(ls / kd_temp, dim=1),
                    F.softmax(t_logits / kd_temp, dim=1),
                    reduction="none",
                ).sum(dim=1).mean() * (kd_temp ** 2)
                loss = (1.0 - alpha_kd) * ce_scen + alpha_kd * kd_loss + lam_reg * ce_reg
            else:
                loss = ce_scen + lam_reg * ce_reg
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        model.eval()
        val_losses = []
        with torch.no_grad():
            for bx, by in va_loader:
                bx, by = bx.to(device), by.to(device)
                ls, lr_out = model(bx)
                vl = crit_val(ls, by) + lam_reg * crit_val(lr_out, by // 4)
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


def tune_cdas_tcn_with_optuna(
    train_tensors,
    val_tensors,
    val_file_dfs,
    global_scaler,
    device,
    teacher_model=None,
    n_trials=8,
    tune_epochs=10,
    seed=42,
):
    """Optuna TPE tuning for pure-TCN CDAS_TCN_DualHead + optional KD weight on Val only."""
    print(f"=== OPTUNA TPE TUNING: CDAS_TCN_DualHead ({n_trials} Trials, {tune_epochs} Epochs, Val-Only) ===")

    def objective(trial):
        params = {
            "base_c": trial.suggest_categorical("base_c", [64, 96, 128]),
            "n_blocks": trial.suggest_categorical("n_blocks", [6, 7]),
            "dropout": trial.suggest_float("dropout", 0.05, 0.20),
            "lr": trial.suggest_float("lr", 1e-3, 3.2e-3, log=True),
            "lambda_regime": trial.suggest_float("lambda_regime", 0.25, 0.65),
            "alpha_kd": trial.suggest_float("alpha_kd", 0.0, 0.55) if teacher_model is not None else 0.0,
            "kd_temp": trial.suggest_float("kd_temp", 1.5, 3.0) if teacher_model is not None else 2.0,
        }
        mdl, _ = _train_cdas_tcn_student_core(
            train_tensors, val_tensors, params, device,
            teacher_model=teacher_model, seed=seed, epochs=tune_epochs
        )
        y_true_v, y_pred_s, y_pred_r = [], [], []
        for _, df_v in val_file_dfs:
            ls, lr_out, _ = infer_cdas_full_trace(mdl, df_v, global_scaler, device)
            y_true_v.append(df_v["label"].values.astype(np.int64))
            y_pred_s.append(np.argmax(ls, axis=1))
            y_pred_r.append(np.argmax(lr_out, axis=1))
        yt, ys, yr = np.concatenate(y_true_v), np.concatenate(y_pred_s), np.concatenate(y_pred_r)
        macro_f1 = f1_score(yt, ys, average="macro")
        reg_acc = accuracy_score(yt // 4, yr)
        del mdl
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return float(macro_f1 + 0.35 * reg_acc)

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    print(f"Best Val Score: {study.best_value:.4f} | Best Params: {study.best_params}")
    return study.best_params, study


def run_cdas_v2_5seed_experiment(
    train_tensors,
    val_tensors,
    val_file_dfs,
    test_file_dfs,
    priors,
    best_params,
    global_scaler,
    device,
    teacher_model=None,
    seeds=(42, 101, 202, 303, 404),
    epochs=26,
    artifacts_dir="./reproducibility_artifacts_cdas_v2",
):
    """Run multi-seed evaluation for distilled pure-TCN CDAS_TCN_DualHead (~1 ms/1k)."""
    os.makedirs(artifacts_dir, exist_ok=True)
    y_test_list = [df_f["label"].values.astype(np.int64) for _, df_f in test_file_dfs]
    file_lens = [len(y) for y in y_test_list]
    unified_y = np.concatenate(y_test_list)
    q_est = priors["Q_est"]

    seed_rows = []
    last_bundle = None
    for seed_idx, s_val in enumerate(seeds):
        if last_bundle is not None and seed_idx < len(seeds):
            last_bundle["model"] = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        mdl, tr_t = _train_cdas_tcn_student_core(
            train_tensors, val_tensors, best_params, device,
            teacher_model=teacher_model, seed=s_val, epochs=epochs
        )
        val_ls, val_lr, val_y = [], [], []
        for _, df_v in val_file_dfs:
            ls_v, lr_v, _ = infer_cdas_full_trace(mdl, df_v, global_scaler, device)
            val_ls.append(ls_v)
            val_lr.append(lr_v)
            val_y.append(df_v["label"].values.astype(np.int64))
        t_scaler = DualHeadTemperatureScaler().fit(np.vstack(val_ls), np.vstack(val_lr), np.concatenate(val_y))
        val_scen_probs = [t_scaler.apply_softmax(lv, t_scaler.t_scen) for lv in val_ls]
        val_reg_probs = [t_scaler.apply_softmax(lr_v, t_scaler.t_reg) for lr_v in val_lr]
        tau_conf = calibrate_aqm_confidence_gate(val_file_dfs, val_reg_probs)

        test_ls, test_lr, inf_t = [], [], 0.0
        for _, df_t in test_file_dfs:
            ls_t, lr_t, dt = infer_cdas_full_trace(mdl, df_t, global_scaler, device)
            test_ls.append(ls_t)
            test_lr.append(lr_t)
            inf_t += dt

        scen_probs = [t_scaler.apply_softmax(ls_t, t_scaler.t_scen) for ls_t in test_ls]
        reg_probs = [t_scaler.apply_softmax(lr_t, t_scaler.t_reg) for lr_t in test_lr]
        raw_step_all = np.concatenate([np.argmax(sp, axis=1) for sp in scen_probs])
        preds_l0 = decode_cdas_predictions_with_mode(scen_probs, priors, file_lens, lookahead_lag=0)
        preds_gf = decode_cdas_predictions_with_mode(scen_probs, priors, file_lens, grid_stride=20, lookahead_lag=0)
        preds_off = decode_cdas_predictions_with_mode(scen_probs, priors, file_lens, lookahead_lag=None)

        p_l0_all = np.concatenate(preds_l0)
        p_gf_all = np.concatenate(preds_gf)
        p_off_all = np.concatenate(preds_off)
        r_step_all = np.concatenate([np.argmax(rp, axis=1) for rp in reg_probs])
        cal_scen = compute_ece_and_nll(np.vstack(scen_probs), unified_y)
        cal_reg = compute_ece_and_nll(np.vstack(reg_probs), unified_y // 4)
        seg_l0 = compute_segmentation_metrics(unified_y, p_l0_all, Q=q_est)

        row = {
            "seed": s_val,
            "t_scen": round(t_scaler.t_scen, 3),
            "t_reg": round(t_scaler.t_reg, 3),
            "tau_conf": round(tau_conf, 2),
            "step_raw_acc": round(accuracy_score(unified_y, raw_step_all) * 100, 2),
            "step_raw_f1": round(f1_score(unified_y, raw_step_all, average="macro") * 100, 2),
            "gridfree_q20_acc": round(accuracy_score(unified_y, p_gf_all) * 100, 2),
            "causal_l0_acc": round(accuracy_score(unified_y, p_l0_all) * 100, 2),
            "offline_hsmm_acc": round(accuracy_score(unified_y, p_off_all) * 100, 2),
            "regime3_step_acc": round(accuracy_score(unified_y // 4, r_step_all) * 100, 2),
            "causal_seg_f1": seg_l0["Segment F1 (%)"],
            "ece_scen": cal_scen["ece"],
            "ece_reg": cal_reg["ece"],
            "train_time_s": round(tr_t, 1),
            "infer_ms_1k": round((inf_t * 1000.0) / (len(unified_y) / 1000.0), 3),
        }
        seed_rows.append(row)
        print(
            f"[Seed {s_val}] Raw={row['step_raw_acc']:.2f}% | Q20={row['gridfree_q20_acc']:.2f}% | "
            f"Off={row['offline_hsmm_acc']:.2f}% | 3-Reg={row['regime3_step_acc']:.2f}% | "
            f"Lat={row['infer_ms_1k']:.3f} ms/1k"
        )
        last_bundle = {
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
        }

    df_seeds = pd.DataFrame(seed_rows)
    df_seeds.to_csv(os.path.join(artifacts_dir, "cdas_v2_5seed_summary.csv"), index=False)
    print("\n=== V2 PURE-TCN 5-SEED SUMMARY (MEAN +/- STD ON 10 HOLD-OUT FILES) ===")
    for col in ["step_raw_acc", "gridfree_q20_acc", "causal_l0_acc", "offline_hsmm_acc", "regime3_step_acc", "infer_ms_1k"]:
        print(f"  {col:18s}: {df_seeds[col].mean():.2f} +/- {df_seeds[col].std():.2f}")
    return df_seeds, last_bundle


def _infer_single_head_full_trace(model, df_single, global_scaler, device, n_core_ch=18):
    """Run strictly causal single-pass full-trace inference returning raw (N, C) logits."""
    model.eval()
    x_2d = (
        global_scaler.transform(df_single[CORE_18_CHANNELS].fillna(0).values)
        if len(global_scaler.mean_) == n_core_ch
        else global_scaler.transform(
            np.hstack([df_single[CORE_18_CHANNELS].fillna(0).values, np.zeros((len(df_single), len(global_scaler.mean_) - n_core_ch), dtype=np.float32)])
        )[:, :n_core_ch]
    )
    x_in = x_2d.T.astype(np.float32)
    measure_gpu_sync()
    t0 = time.perf_counter()
    with torch.no_grad():
        bx = torch.tensor(x_in, dtype=torch.float32, device=device).unsqueeze(0)
        logits_np = model(bx)[0].T.cpu().numpy()
    measure_gpu_sync()
    return logits_np, time.perf_counter() - t0


def train_wavenet_tcn_comparator(
    train_tensors,
    val_tensors,
    val_file_dfs,
    test_file_dfs,
    global_scaler,
    device,
    seed=42,
    epochs=16,
    seq_len=4096,
    stride=1536,
    n_core_ch=18,
):
    """Train CausalWaveNetTCN comparator on identical 18-Ch data with Val temperature scaling."""
    seed_everything(seed)
    train_18 = [(x[:n_core_ch], y) for x, y in train_tensors]
    val_18 = [(x[:n_core_ch], y) for x, y in val_tensors]
    tr_loader = DataLoader(CachedSegmentDataset(train_18, seq_len=seq_len, stride=stride, n_channels=n_core_ch, channels_first=True), batch_size=24, shuffle=True)
    va_loader = DataLoader(CachedSegmentDataset(val_18, seq_len=seq_len, stride=2048, n_channels=n_core_ch, channels_first=True), batch_size=24, shuffle=False)

    model = CausalWaveNetTCN(in_c=n_core_ch, num_classes=12).to(device)
    crit_tr = nn.CrossEntropyLoss(label_smoothing=0.03)
    crit_va = nn.CrossEntropyLoss()
    opt = optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    top3 = []
    measure_gpu_sync()
    t0 = time.perf_counter()
    for _ in range(epochs):
        model.train()
        for bx, by in tr_loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad()
            loss = crit_tr(model(bx), by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        model.eval()
        vls = []
        with torch.no_grad():
            for bx, by in va_loader:
                vls.append(crit_va(model(bx.to(device)), by.to(device)).item())
        mean_vl = float(np.mean(vls))
        if len(top3) < 3 or mean_vl < top3[-1][0]:
            top3.append((mean_vl, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}))
            top3.sort(key=lambda x: x[0])
            top3 = top3[:3]

    if top3:
        avg_sd = average_state_dicts([sd for _, sd in top3])
        model.load_state_dict({k: v.to(device) for k, v in avg_sd.items()})
    measure_gpu_sync()
    train_time = time.perf_counter() - t0

    val_logits = [_infer_single_head_full_trace(model, df_v, global_scaler, device, n_core_ch)[0] for _, df_v in val_file_dfs]
    val_y = np.concatenate([df_v["label"].values.astype(np.int64) for _, df_v in val_file_dfs])
    all_vl = np.vstack(val_logits)
    step = max(1, len(val_y) // 100000)
    temp_s = DualHeadTemperatureScaler._fit_one_temperature(all_vl[::step], val_y[::step])

    val_probs = [DualHeadTemperatureScaler.apply_softmax(lv, temp_s) for lv in val_logits]
    test_probs, inf_time = [], 0.0
    for _, df_t in test_file_dfs:
        lt, dt = _infer_single_head_full_trace(model, df_t, global_scaler, device, n_core_ch)
        test_probs.append(DualHeadTemperatureScaler.apply_softmax(lt, temp_s))
        inf_time += dt

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"CausalWaveNetTCN Comparator Ready -> Train: {train_time:.1f}s | Infer: {inf_time:.3f}s | T_scen={temp_s:.2f}")
    return {
        "model": model,
        "temp_scen": temp_s,
        "val_probs": val_probs,
        "test_probs": test_probs,
        "train_time_s": train_time,
        "infer_time_s": inf_time,
    }


def evaluate_decoder_suite(
    last_bundle,
    priors,
    val_file_dfs,
    test_file_dfs,
    wavenet_bundle=None,
    artifacts_dir="./reproducibility_artifacts_cdas",
    backbone_tag="CDAS",
):
    """Tune & benchmark diverse causal zero-lookahead decoders across CDAS and optional WaveNet-TCN."""
    os.makedirs(artifacts_dir, exist_ok=True)
    q_est = priors["Q_est"]
    val_labels = [df_v["label"].values.astype(np.int64) for _, df_v in val_file_dfs]
    y_test_list = [df_f["label"].values.astype(np.int64) for _, df_f in test_file_dfs]
    file_lens = [len(y) for y in y_test_list]
    unified_y = np.concatenate(y_test_list)
    n_test = len(unified_y)

    # Tune step-causal decoders strictly on VAL_FILES
    val_tuning_summary = {}
    cdas_best_cfg, cdas_val_rep = tune_causal_decoders_on_val(
        last_bundle["val_scen_probs"], val_labels, train_priors=priors
    )
    val_tuning_summary[backbone_tag] = cdas_val_rep

    rows = []
    preds_by_mode = {}
    aqm_inputs = {}

    def _record_variant(backbone_tag, dec_name, mode_tag, is_causal, preds_l, raw_infer_s, post_s, step_probs_for_aqm=None, use_labels_for_aqm=True):
        pa = np.concatenate(preds_l)
        acc = accuracy_score(unified_y, pa) * 100.0
        mf1 = f1_score(unified_y, pa, average="macro") * 100.0
        reg_acc = accuracy_score(unified_y // 4, pa // 4) * 100.0
        sm = compute_segmentation_metrics(unified_y, pa, Q=q_est)
        lat_total = ((raw_infer_s + post_s) * 1000.0) / (n_test / 1000.0)
        lat_post = (post_s * 1000.0) / (n_test / 1000.0)
        bal_score = 0.65 * mf1 + 0.35 * sm["Segment F1 (%)"]
        full_label = f"{backbone_tag} + {dec_name}"
        rows.append(
            {
                "Backbone": backbone_tag,
                "Decoder / Smoother": dec_name,
                "Mode": mode_tag,
                "Strictly Causal": is_causal,
                "Accuracy (%)": round(acc, 2),
                "Macro F1 (%)": round(mf1, 2),
                "3-Regime Acc (%)": round(reg_acc, 2),
                "Segment F1 (%)": sm["Segment F1 (%)"],
                "Boundary F1 (%)": sm["Boundary F1 (%)"],
                "Pred Segments": sm["Pred Segments"],
                "Mean Delay (steps)": sm["Mean Delay (steps)"],
                "Balanced Score": round(bal_score, 2),
                "Post Lat (ms/1k)": round(lat_post, 3),
                "Total Lat (ms/1k)": round(lat_total, 3),
            }
        )
        preds_by_mode[full_label] = preds_l
        if is_causal:
            aqm_inputs[full_label] = {
                "step_probs": None if use_labels_for_aqm else step_probs_for_aqm,
                "step_labels": preds_l if use_labels_for_aqm else None,
            }

    cdas_inf_s = float(last_bundle.get("infer_time_s", 0.0))
    step_decoder_specs = [
        ("step_raw", "Step-Raw (argmax, lag=0)", "Step-Causal (lag=0)", False),
        ("ema", "Causal EMA (Val-tuned, lag=0)", "Step-Causal (lag=0)", False),
        ("hysteresis", "Adaptive Hysteresis (Val-tuned, lag=0)", "Step-Causal (lag=0)", True),
        ("sticky_markov", "Sticky Markov Filter Q=1 (Val-tuned, lag=0)", "Step-Causal (lag=0)", True),
        ("bocpd", "BOCPD Segment Pooling (lag=0)", "Step-Causal (lag=0)", False),
        ("bocpd_hysteresis", "BOCPD + Adaptive Hysteresis (lag=0)", "Step-Causal (lag=0)", True),
    ]
    for d_key, d_title, m_tag, use_lbl_aqm in step_decoder_specs:
        t0 = time.perf_counter()
        p_l, sm_p = apply_causal_decoder(
            last_bundle["scen_probs"], d_key, cdas_best_cfg.get(d_key), train_priors=priors
        )
        post_dt = time.perf_counter() - t0
        _record_variant(backbone_tag, d_title, m_tag, True, p_l, cdas_inf_s, post_dt, step_probs_for_aqm=sm_p, use_labels_for_aqm=use_lbl_aqm)

    # HSMM causal & offline reference variants
    for d_title, m_tag, is_c, g_stride, lag_v in [
        ("Grid-Free Online HSMM (Q=20, lag=0)", "Frame-Causal (Q=20, lag=0)", True, 20, 0),
        (f"Causal Online HSMM (Q={q_est}, lag=0)", f"Frame-Causal (Q={q_est}, lag=0)", True, None, 0),
        (f"Causal Online HSMM (Q={q_est}, lag=1)", f"Frame-Causal (Q={q_est}, lag=1)", True, None, 1),
        (f"Offline HSMM (Q={q_est}, Upper Ref)", "Offline Non-Causal", False, None, None),
    ]:
        t0 = time.perf_counter()
        p_h = decode_cdas_predictions_with_mode(
            last_bundle["scen_probs"], priors, file_lens, grid_stride=g_stride, lookahead_lag=lag_v
        )
        post_dt = time.perf_counter() - t0
        _record_variant(backbone_tag, d_title, m_tag, is_c, p_h, cdas_inf_s, post_dt, use_labels_for_aqm=True)

    # Optional CausalWaveNetTCN head-to-head comparison
    if wavenet_bundle is not None:
        wn_best_cfg, wn_val_rep = tune_causal_decoders_on_val(
            wavenet_bundle["val_probs"], val_labels, train_priors=priors
        )
        val_tuning_summary["CausalWaveNetTCN"] = wn_val_rep
        wn_inf_s = float(wavenet_bundle.get("infer_time_s", 0.0))
        for d_key, d_title, m_tag, use_lbl_aqm in step_decoder_specs:
            t0 = time.perf_counter()
            p_l, sm_p = apply_causal_decoder(
                wavenet_bundle["test_probs"], d_key, wn_best_cfg.get(d_key), train_priors=priors
            )
            post_dt = time.perf_counter() - t0
            _record_variant("WaveNet-TCN", d_title, m_tag, True, p_l, wn_inf_s, post_dt, step_probs_for_aqm=sm_p, use_labels_for_aqm=use_lbl_aqm)

        # Also add Grid-Free Q=20 & Causal HSMM Q_est on WaveNet-TCN
        for d_title, m_tag, g_stride, lag_v in [
            ("Grid-Free Online HSMM (Q=20, lag=0)", "Frame-Causal (Q=20, lag=0)", 20, 0),
            (f"Causal Online HSMM (Q={q_est}, lag=0)", f"Frame-Causal (Q={q_est}, lag=0)", None, 0),
        ]:
            t0 = time.perf_counter()
            p_h = decode_cdas_predictions_with_mode(
                wavenet_bundle["test_probs"], priors, file_lens, grid_stride=g_stride, lookahead_lag=lag_v
            )
            post_dt = time.perf_counter() - t0
            _record_variant("WaveNet-TCN", d_title, m_tag, True, p_h, wn_inf_s, post_dt, use_labels_for_aqm=True)

    df_suite = pd.DataFrame(rows)
    df_suite.to_csv(os.path.join(artifacts_dir, "cdas_full_decoder_benchmark.csv"), index=False)
    with open(os.path.join(artifacts_dir, "cdas_val_decoder_tuning.json"), "w", encoding="utf-8") as ft:
        json.dump(val_tuning_summary, ft, indent=2)

    # Identify strictly causal winners
    df_causal_only = df_suite[df_suite["Strictly Causal"]].copy()
    best_bal_row = df_causal_only.sort_values("Balanced Score", ascending=False).iloc[0]
    best_acc_row = df_causal_only.sort_values("Accuracy (%)", ascending=False).iloc[0]
    best_seg_row = df_causal_only.sort_values("Segment F1 (%)", ascending=False).iloc[0]
    best_bal_name = f"{best_bal_row['Backbone']} + {best_bal_row['Decoder / Smoother']}"

    print("\n=== STRICTLY CAUSAL WINNERS SUMMARY ===")
    print(f"  Highest Accuracy      : {best_acc_row['Backbone']} + {best_acc_row['Decoder / Smoother']} ({best_acc_row['Accuracy (%)']:.2f}%, SegF1={best_acc_row['Segment F1 (%)']:.2f}%)")
    print(f"  Highest Continuity    : {best_seg_row['Backbone']} + {best_seg_row['Decoder / Smoother']} (SegF1={best_seg_row['Segment F1 (%)']:.2f}%, Delay={best_seg_row['Mean Delay (steps)']:.1f})")
    print(f"  Best Pareto Balanced  : {best_bal_name} (Bal={best_bal_row['Balanced Score']:.2f}, Acc={best_bal_row['Accuracy (%)']:.2f}%, SegF1={best_bal_row['Segment F1 (%)']:.2f}%, Delay={best_bal_row['Mean Delay (steps)']:.1f})")

    # Plot 2-panel Pareto frontier across all evaluated modes with collision-free labels
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.8))
    for ax_idx, (x_col, x_lbl, title_sfx) in enumerate([
        ("Segment F1 (%)", "Segment-Level F1 (IoU >= 0.5, %) [Higher = Better]", "(a) Classification Accuracy vs. Continuity"),
        ("Mean Delay (steps)", "Mean Transition Detection Delay (steps) [Lower = Faster]", "(b) Accuracy vs. Reaction Speed"),
    ]):
        ax = axes[ax_idx]
        all_pts, ann_items = [], []
        for _, r in df_suite.iterrows():
            c = "crimson" if not r["Strictly Causal"] else ("teal" if r["Backbone"] == "WaveNet-TCN" else "navy")
            mk = "X" if not r["Strictly Causal"] else ("^" if r["Backbone"] == "WaveNet-TCN" else "o")
            xv = r[x_col]
            yv = r["Accuracy (%)"]
            ax.scatter(xv, yv, color=c, marker=mk, s=95, alpha=0.88)
            all_pts.append((xv, yv))
            short = f"{r['Backbone']}: {r['Decoder / Smoother'].split(' (')[0]}"
            ann_items.append((xv, yv, short))
        xs_all = [p[0] for p in all_pts]
        ys_all = [p[1] for p in all_pts]
        pad_x = max(2.0, 0.12 * (max(xs_all) - min(xs_all)))
        pad_y = max(1.0, 0.14 * (max(ys_all) - min(ys_all)))
        ax.set_xlim(min(xs_all) - pad_x, max(xs_all) + pad_x)
        ax.set_ylim(min(ys_all) - pad_y, max(ys_all) + pad_y)
        _annotate_non_overlapping(ax, ann_items, all_pts, fontsize=7.0)
        ax.set_xlabel(x_lbl)
        ax.set_ylabel("Top-1 Accuracy (%)")
        ax.set_title(title_sfx)
        ax.grid(True, alpha=0.3)
    fig.suptitle("Causal Streaming Decoder Variety: Accuracy, Continuity & Delay Pareto Frontier", fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(artifacts_dir, "fig_cdas_decoder_pareto.png"), dpi=300)
    plt.show()

    return df_suite, {
        "val_tuning": val_tuning_summary,
        "preds_by_mode": preds_by_mode,
        "aqm_inputs": aqm_inputs,
        "best_balanced_name": best_bal_name,
        "best_balanced_preds": preds_by_mode[best_bal_name],
    }


def run_cdas_aqm_suite(
    last_bundle,
    priors,
    test_file_dfs,
    suite_bundle=None,
    artifacts_dir="./reproducibility_artifacts_cdas",
):
    """Evaluate closed-loop AQM across direct head, confidence gating, HSMM, and step decoders."""
    q_est = priors["Q_est"]
    tau_conf = last_bundle["tau_conf"]
    scen_probs = last_bundle["scen_probs"]
    reg_probs = last_bundle["reg_probs"]

    trace_params = [
        infer_trace_queue_params(df["portPktIn"].values, df["portPktOut"].values, df["qSize"].values)
        for _, df in test_file_dfs
    ]

    def _agg(res_list):
        keys = res_list[0].keys()
        return {k: round(float(np.mean([r[k] for r in res_list])), 4) for k in keys}

    aqm_rows = []
    for label, pol in [("0a. Drop-Tail (FIFO)", "drop_tail"), ("0b. Static RED", "static_red")]:
        res = [
            simulate_aqm_trace(df["portPktIn"].values, vc, bm, policy=pol)
            for (_, df), (vc, bm) in zip(test_file_dfs, trace_params)
        ]
        row = {"Controller": label}
        row.update(_agg(res))
        aqm_rows.append(row)

    # Step-level causal regime head (direct & confidence-gated)
    for label, tau in [("1a. CDAS Direct Regime Head (Step Lag=0)", None), (f"1b. CDAS Conf-Gated Regime (tau={tau_conf:.2f}, Lag=0)", tau_conf)]:
        res = []
        for idx, ((_, df), (vc, bm)) in enumerate(zip(test_file_dfs, trace_params)):
            sched = causal_step_regime_schedule(len(df), step_regime_probs=reg_probs[idx])
            res.append(
                simulate_aqm_trace(df["portPktIn"].values, vc, bm, policy="adaptive_regime", causal_schedule=sched, conf_threshold=tau)
            )
        row = {"Controller": label}
        row.update(_agg(res))
        aqm_rows.append(row)

    # Evaluate all newly tuned step-causal decoders (EMA, Hysteresis, Sticky Markov, BOCPD, BOCPD+Hyst, WaveNet-TCN)
    if suite_bundle is not None and "aqm_inputs" in suite_bundle:
        for mode_label, aqm_src in suite_bundle["aqm_inputs"].items():
            if "Online HSMM" in mode_label and mode_label.startswith("CDAS"):
                continue  # covered below with direct + ConfGate pair
            res_d = []
            for idx, ((_, df), (vc, bm)) in enumerate(zip(test_file_dfs, trace_params)):
                if aqm_src["step_probs"] is not None:
                    sched = causal_step_regime_schedule(len(df), step_probs=aqm_src["step_probs"][idx])
                else:
                    sched = causal_step_regime_schedule(len(df), step_labels=aqm_src["step_labels"][idx])
                res_d.append(simulate_aqm_trace(df["portPktIn"].values, vc, bm, policy="adaptive_regime", causal_schedule=sched))
            row_d = {"Controller": f"3. {mode_label}"}
            row_d.update(_agg(res_d))
            aqm_rows.append(row_d)

    # Frame-causal HSMM decoded schedules across lookahead lags L=0, 1, 2
    for lag_k in [0, 1, 2]:
        file_lens = [len(df) for _, df in test_file_dfs]
        preds_k = decode_cdas_predictions_with_mode(scen_probs, priors, file_lens, lookahead_lag=lag_k)
        res_u, res_g = [], []
        for idx, ((_, df), (vc, bm)) in enumerate(zip(test_file_dfs, trace_params)):
            sched_lbl = causal_step_regime_schedule(len(df), step_labels=preds_k[idx])
            res_u.append(simulate_aqm_trace(df["portPktIn"].values, vc, bm, policy="adaptive_regime", causal_schedule=sched_lbl))
            step_sched = causal_step_regime_schedule(len(df), step_regime_probs=reg_probs[idx])
            gated_sched = [
                sched_lbl[t] if max(step_sched[t][0]) >= tau_conf else ((1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0), 0.5)
                for t in range(len(df))
            ]
            res_g.append(
                simulate_aqm_trace(df["portPktIn"].values, vc, bm, policy="adaptive_regime", causal_schedule=gated_sched, conf_threshold=tau_conf)
            )
        row_u = {"Controller": f"2a. CDAS HSMM AQM (L={lag_k} frames)"}
        row_u.update(_agg(res_u))
        aqm_rows.append(row_u)
        row_g = {"Controller": f"2b. CDAS HSMM + ConfGate (L={lag_k}, tau={tau_conf:.2f})"}
        row_g.update(_agg(res_g))
        aqm_rows.append(row_g)

    # Oracle Ground-Truth
    oracle_res = []
    for (_, df), (vc, bm) in zip(test_file_dfs, trace_params):
        sched = causal_step_regime_schedule(len(df), step_labels=df["label"].values)
        oracle_res.append(simulate_aqm_trace(df["portPktIn"].values, vc, bm, policy="adaptive_regime", causal_schedule=sched))
    row_o = {"Controller": "Z. Oracle Ground-Truth Regime"}
    row_o.update(_agg(oracle_res))
    aqm_rows.append(row_o)

    df_aqm = pd.DataFrame(aqm_rows)
    df_aqm.to_csv(os.path.join(artifacts_dir, "cdas_aqm_benchmark.csv"), index=False)

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.8))
    key_tags = (
        "0a. Drop-Tail",
        "0b. Static RED",
        "1a. CDAS Direct",
        "2a. CDAS HSMM AQM (L=0",
        "Adaptive Hysteresis",
        "BOCPD Segment",
        "Z. Oracle",
    )
    for ax_idx, (x_col, x_scale, x_lbl, title_sfx) in enumerate([
        ("p99_queue", 1000.0, "P99 Tail Queue Length (k packets) [Lower = Better]", "(a) Mean vs. P99 Tail Queue"),
        ("early_aqm_drop_pct", 1.0, "Early AQM Marking/Drop Rate (%)", "(b) Delay vs. Early Drop Trade-Off"),
    ]):
        ax = axes[ax_idx]
        all_pts, ann_items, seen_ann = [], [], set()
        for _, r in df_aqm.iterrows():
            name = r["Controller"]
            c = "red" if "Drop-Tail" in name else (
                "orange" if "Static" in name else (
                    "green" if "Conf-Gated" in name or "ConfGate" in name else (
                        "purple" if "Oracle" in name else (
                            "teal" if "WaveNet-TCN" in name else "steelblue"
                        )
                    )
                )
            )
            mk = "s" if ("Drop-Tail" in name or "Static" in name) else (
                "*" if ("Oracle" in name or "Conf-Gated" in name or "Hysteresis" in name or "BOCPD Segment" in name) else "o"
            )
            xv = r[x_col] / x_scale
            yv = r["mean_queue"] / 1000.0
            ax.scatter(xv, yv, color=c, marker=mk, s=130 if mk == "*" else 80, alpha=0.88)
            all_pts.append((xv, yv))
            matched_tag = next((t for t in key_tags if (name.startswith(t) or t in name)), None)
            if matched_tag and matched_tag not in seen_ann:
                seen_ann.add(matched_tag)
                ann_items.append((xv, yv, name.replace("3. ", "")))
        xs_all = [p[0] for p in all_pts]
        ys_all = [p[1] for p in all_pts]
        pad_x = max(0.0004, 0.14 * (max(xs_all) - min(xs_all)))
        pad_y = max(1.0, 0.14 * (max(ys_all) - min(ys_all)))
        ax.set_xlim(min(xs_all) - pad_x, max(xs_all) + pad_x)
        ax.set_ylim(min(ys_all) - pad_y, max(ys_all) + pad_y)
        _annotate_non_overlapping(ax, ann_items, all_pts, fontsize=7.4)
        ax.set_xlabel(x_lbl)
        ax.set_ylabel("Mean Router Queue Length (k packets)")
        ax.set_title(title_sfx)
        ax.grid(True, alpha=0.3)
    fig.suptitle("CDAS Closed-Loop AQM Performance Across Causal Decoders", fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(artifacts_dir, "fig_cdas_aqm_tradeoff.png"), dpi=300)
    plt.show()
    return df_aqm


def _extract_file_num(path_str):
    m = re.search(r"(\d+)", os.path.basename(path_str))
    return int(m.group(1)) if m else 0


def export_cdas_datasets_and_zindi(
    model,
    temp_scaler,
    priors,
    global_scaler,
    all_files,
    train_files,
    val_files,
    eval_test_files,
    test_file_dfs,
    last_bundle,
    loader_fn,
    device,
    config,
    zindi_test_dir="/kaggle/input/datasets/mrislantristansyah/jaringan/Test_data",
    eval_preds_override=None,
    eval_tag="Causal HSMM L=0",
):
    """Export holdout predictions, bootstrap CI, 6-file outer pool, and optional Zindi submission CSV."""
    out_dir = config["artifacts_dir"]
    q_est = priors["Q_est"]

    # 1. Save MLE priors proof
    with open(os.path.join(out_dir, "hsmm_priors_train_mle.json"), "w", encoding="utf-8") as fp:
        json.dump(priors, fp, indent=2)

    # 2. Export holdout_test_predictions.csv (matching old notebook exact schema)
    file_trues = [df_f["label"].values.astype(np.int64) for _, df_f in test_file_dfs]
    preds_eval_list = eval_preds_override if eval_preds_override is not None else last_bundle["preds_l0"]
    boot_stats = file_level_bootstrap_ci(file_trues, preds_eval_list, n_boot=1000, seed=config["random_seed"])
    per_file_accs = {
        test_file_dfs[i][0]: round(float(accuracy_score(file_trues[i], preds_eval_list[i]) * 100.0), 4)
        for i in range(len(test_file_dfs))
    }
    with open(os.path.join(out_dir, "bootstrap_ci.json"), "w", encoding="utf-8") as fb:
        json.dump({"eval_tag": eval_tag, "boot_stats": boot_stats, "per_file_acc_pct": per_file_accs}, fb, indent=2)

    eval_records = []
    for (file_id, df_f), p_slice in zip(test_file_dfs, preds_eval_list):
        t_vals = df_f["time"].values if "time" in df_f.columns else np.arange(len(df_f))
        y_vals = df_f["label"].values
        for t_i, pred_i, true_i in zip(t_vals, p_slice, y_vals):
            eval_records.append(
                {
                    "file": file_id,
                    "time": int(t_i),
                    "true_label": int(true_i),
                    "predicted_label": int(pred_i),
                }
            )
    eval_df = pd.DataFrame(eval_records)
    eval_df.to_csv(os.path.join(out_dir, "holdout_test_predictions.csv"), index=False)
    print(f"Saved holdout_test_predictions.csv ({len(eval_df):,} rows, {eval_tag}) | Boot CI: {boot_stats['Acc 95% CI']}")

    # 3. Confirmatory 6-file outer pool
    used_set = set(train_files) | set(val_files) | set(eval_test_files)
    outer_files = [f for f in all_files if f not in used_set]
    outer_rows, outer_y_all, outer_p_all = [], [], []
    for f in outer_files:
        fid = os.path.splitext(os.path.basename(f))[0]
        df_f = extract_telemetry_features(loader_fn(f), include_tabular_extras=False, causal=True)
        y_f = df_f["label"].values.astype(np.int64)
        ls_o, _lr_o, _ = infer_cdas_full_trace(model, df_f, global_scaler, device)
        sp_o = temp_scaler.apply_softmax(ls_o, temp_scaler.t_scen)
        pred_o = decode_cdas_predictions_with_mode([sp_o], priors, [len(df_f)], lookahead_lag=0)[0]
        acc_f = accuracy_score(y_f, pred_o) * 100.0
        f1_f = f1_score(y_f, pred_o, average="macro") * 100.0
        outer_y_all.append(y_f)
        outer_p_all.append(pred_o)
        outer_rows.append({"file": fid, "rows": len(df_f), "accuracy_pct": round(acc_f, 4), "macro_f1_pct": round(f1_f, 4)})
    if outer_rows:
        y_oa, p_oa = np.concatenate(outer_y_all), np.concatenate(outer_p_all)
        o_seg = compute_segmentation_metrics(y_oa, p_oa, Q=q_est)
        pd.DataFrame(outer_rows).to_csv(os.path.join(out_dir, "outer_pool_6files_metrics.csv"), index=False)
        with open(os.path.join(out_dir, "outer_pool_summary.json"), "w", encoding="utf-8") as fo:
            json.dump(
                {
                    "rows": int(len(y_oa)),
                    "pooled_accuracy_pct": round(float(accuracy_score(y_oa, p_oa) * 100.0), 4),
                    "pooled_macro_f1_pct": round(float(f1_score(y_oa, p_oa, average="macro") * 100.0), 4),
                    "segmentation": o_seg,
                    "files": outer_rows,
                },
                fo,
                indent=2,
            )
        print(f"Saved 6-File Outer Pool Summary -> Causal L=0 Acc={accuracy_score(y_oa, p_oa)*100:.2f}%")

    # 4. Zindi Competition Test_data Submission Export (matching old Zindi notebook format)
    zindi_files = []
    if os.path.exists(zindi_test_dir):
        zindi_files = sorted(
            glob.glob(os.path.join(zindi_test_dir, "**", "*.csv"), recursive=True)
            + glob.glob(os.path.join(zindi_test_dir, "*.csv")),
            key=_extract_file_num,
        )
        zindi_files = sorted({f for f in zindi_files if not os.path.basename(f).startswith("._") and "__MACOSX" not in f}, key=_extract_file_num)
    if not zindi_files:
        scan = glob.glob("/kaggle/input/**/Test*.csv", recursive=True)
        zindi_files = sorted({f for f in scan if not os.path.basename(f).startswith("._") and "submission" not in os.path.basename(f).lower()}, key=_extract_file_num)

    if not zindi_files:
        print("Zindi Test_data not attached; skipped zindi_submission.csv export (holdout & outer-pool CSVs saved).")
        return

    sub_chunks = []
    for fpath in zindi_files:
        raw_t = pd.read_csv(fpath)
        fnum = _extract_file_num(fpath)
        feat_t = extract_telemetry_features(raw_t, include_tabular_extras=False, causal=True)
        ls_t, _, _ = infer_cdas_full_trace(model, feat_t, global_scaler, device)
        sp_t = temp_scaler.apply_softmax(ls_t, temp_scaler.t_scen)
        pred_t = decode_cdas_predictions_with_mode([sp_t], priors, [len(feat_t)], lookahead_lag=None)[0]
        t_vals = raw_t["time"].values if "time" in raw_t.columns else np.arange(len(raw_t))
        sub_chunks.append(pd.DataFrame({"ID": [f"test{fnum}_{int(tv)}" for tv in t_vals], "Target": pred_t.astype(np.int8)}))

    submission = pd.concat(sub_chunks, ignore_index=True)
    sub_matches = glob.glob("/kaggle/input/**/*SampleSubmission*.csv", recursive=True)
    if sub_matches:
        sample_sub = pd.read_csv(sub_matches[0], usecols=["ID"])
        submission = submission.set_index("ID").loc[sample_sub["ID"]].reset_index()
        assert len(submission) == len(sample_sub), "Row count mismatch with SampleSubmission.csv"

    assert submission["Target"].isna().sum() == 0, "Submission contains NaN"
    assert submission["Target"].min() >= 0 and submission["Target"].max() <= 11, "Target out of range [0, 11]"
    sub_csv = os.path.join(out_dir, "zindi_submission.csv")
    sub_gz = os.path.join(out_dir, "zindi_submission.csv.gz")
    submission.to_csv(sub_csv, index=False)
    submission.to_csv(sub_gz, index=False, compression="gzip")
    print(f"Exported Zindi submission ({len(submission):,} rows) -> {sub_csv} & .gz")