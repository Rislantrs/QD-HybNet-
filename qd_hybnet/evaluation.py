"""Constrained 36-state Viterbi decoders, pooling, segmentation metrics, statistics, and plots."""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.ndimage
import seaborn as sns
import shap
import torch
from scipy.stats import wilcoxon
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    top_k_accuracy_score,
)


def measure_gpu_sync():
    """Synchronize CUDA stream when available before wall-clock timing."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def count_params_and_mb(model):
    """Return total trainable+buffer parameter count and FP32 footprint in MB."""
    n_params = sum(p.numel() for p in model.parameters())
    mb = sum(p.numel() * p.element_size() for p in model.parameters()) / (1024**2)
    return n_params, round(mb, 2)


def pool_row_probs_to_quantum100(row_probs, Q=100):
    """Project row-level probabilities (N, C) onto frame grid (ceil(N/Q), C) in log-space."""
    n_pts, n_cls = row_probs.shape
    n_full = n_pts // Q
    rem = n_pts % Q
    frames = []
    if n_full > 0:
        log_p = (
            np.log(np.clip(row_probs[: n_full * Q], 1e-7, 1.0))
            .reshape(n_full, Q, n_cls)
            .mean(axis=1)
        )
        frames.append(log_p)
    if rem > 0:
        log_rem = np.log(np.clip(row_probs[n_full * Q :], 1e-7, 1.0)).mean(
            axis=0, keepdims=True
        )
        frames.append(log_rem)
    log_all = np.vstack(frames)
    p_frame = np.exp(log_all - log_all.max(axis=1, keepdims=True))
    return p_frame / p_frame.sum(axis=1, keepdims=True)


def _match_frame_rows(prob_mat, target_rows):
    """Pad or trim a frame probability matrix cleanly to match target_rows."""
    if len(prob_mat) == target_rows:
        return prob_mat
    if len(prob_mat) > target_rows:
        return prob_mat[:target_rows]
    pad = np.repeat(prob_mat[-1:], target_rows - len(prob_mat), axis=0)
    return np.vstack([prob_mat, pad])


def fuse_4_backbones(
    pa, pb, pc, pd_prob, weights=(0.38, 0.23, 0.20, 0.19), alpha=0.55
):
    """Combine 4 backbone probability matrices via hybrid linear + log-linear pooling."""
    target_rows = max(len(pa), len(pb), len(pc), len(pd_prob))
    pa = _match_frame_rows(pa, target_rows)
    pb = _match_frame_rows(pb, target_rows)
    pc = _match_frame_rows(pc, target_rows)
    pd_prob = _match_frame_rows(pd_prob, target_rows)
    w1, w2, w3, w4 = weights
    lin_p = w1 * pa + w2 * pb + w3 * pc + w4 * pd_prob
    geo_log = (
        w1 * np.log(np.clip(pa, 1e-7, 1.0))
        + w2 * np.log(np.clip(pb, 1e-7, 1.0))
        + w3 * np.log(np.clip(pc, 1e-7, 1.0))
        + w4 * np.log(np.clip(pd_prob, 1e-7, 1.0))
    )
    geo_p = np.exp(geo_log - geo_log.max(axis=1, keepdims=True))
    geo_p = geo_p / geo_p.sum(axis=1, keepdims=True)
    return alpha * lin_p + (1.0 - alpha) * geo_p


def _advance_viterbi_step(dp, back_c, back_d, log_p, m, D, trans_penalty):
    """Advance one frame m of the explicit-duration (c, d) Viterbi trellis."""
    C = log_p.shape[1]
    for d in range(1, D):
        dp[m, :, d] = dp[m - 1, :, d - 1] + log_p[m, :]
        back_c[m, :, d] = np.arange(C)
        back_d[m, :, d] = d - 1

    stay_scores = dp[m - 1, :, D - 1] + log_p[m, :]
    mask_stay = stay_scores > dp[m, :, D - 1]
    dp[m, mask_stay, D - 1] = stay_scores[mask_stay]
    back_c[m, mask_stay, D - 1] = np.arange(C)[mask_stay]
    back_d[m, mask_stay, D - 1] = D - 1

    prev_mature = dp[m - 1, :, D - 1]
    for c_new in range(C):
        scores = prev_mature - trans_penalty
        scores[c_new] = -1e15
        best_prev = int(np.argmax(scores))
        dp[m, c_new, 0] = scores[best_prev] + log_p[m, c_new]
        back_c[m, c_new, 0] = best_prev
        back_d[m, c_new, 0] = D - 1


def _expand_frames_to_rows(frame_preds, Q, target_len):
    """Repeat frame predictions Q times and crop or pad to target_len."""
    row_preds = np.repeat(frame_preds, Q)
    if target_len is not None:
        if len(row_preds) >= target_len:
            row_preds = row_preds[:target_len]
        else:
            row_preds = np.pad(
                row_preds, (0, target_len - len(row_preds)), mode="edge"
            )
    return row_preds


def viterbi_quantum100_decode(
    frame_probs,
    min_frames=3,
    trans_penalty=1.9,
    smooth_sigma=0.0,
    Q=100,
    target_len=None,
):
    """Exact constrained ED-HSMM Viterbi decoder allowing arbitrary tail state at m = M-1."""
    if smooth_sigma > 0:
        p = scipy.ndimage.gaussian_filter1d(frame_probs, sigma=smooth_sigma, axis=0)
        p = p / np.maximum(p.sum(axis=1, keepdims=True), 1e-8)
    else:
        p = frame_probs

    log_p = np.log(np.clip(p, 1e-7, 1.0))
    M, C = log_p.shape
    D = max(1, int(min_frames))

    dp = np.full((M, C, D), -1e15, dtype=np.float64)
    back_c = np.zeros((M, C, D), dtype=np.int32)
    back_d = np.zeros((M, C, D), dtype=np.int32)
    dp[0, :, 0] = log_p[0, :]

    for m in range(1, M):
        _advance_viterbi_step(dp, back_c, back_d, log_p, m, D, trans_penalty)

    best_c, best_d = np.unravel_index(np.argmax(dp[M - 1]), (C, D))
    best_c, best_d = int(best_c), int(best_d)

    frame_preds = np.zeros(M, dtype=np.int64)
    for m in range(M - 1, -1, -1):
        frame_preds[m] = best_c
        prev_c = back_c[m, best_c, best_d]
        prev_d = back_d[m, best_c, best_d]
        best_c, best_d = int(prev_c), int(prev_d)

    return frame_preds, _expand_frames_to_rows(frame_preds, Q, target_len)


def viterbi_fixed_lag_streaming_decode(
    frame_probs, min_frames=3, trans_penalty=1.9, lookahead_lag=2, Q=100, target_len=None
):
    """Causal fixed-lag streaming Viterbi decoder with delay = lookahead_lag * Q steps."""
    log_p = np.log(np.clip(frame_probs, 1e-7, 1.0))
    M, C = log_p.shape
    D = max(1, int(min_frames))

    dp = np.full((M, C, D), -1e15, dtype=np.float64)
    back_c = np.zeros((M, C, D), dtype=np.int32)
    back_d = np.zeros((M, C, D), dtype=np.int32)
    dp[0, :, 0] = log_p[0, :]

    frame_preds = np.zeros(M, dtype=np.int64)
    for m in range(M):
        if m > 0:
            _advance_viterbi_step(dp, back_c, back_d, log_p, m, D, trans_penalty)

        emit_idx = m - lookahead_lag
        if emit_idx >= 0:
            bc, bd = np.unravel_index(np.argmax(dp[m]), (C, D))
            bc, bd = int(bc), int(bd)
            for k in range(m, emit_idx, -1):
                bc, bd = int(back_c[k, bc, bd]), int(back_d[k, bc, bd])
            frame_preds[emit_idx] = bc

    bc, bd = np.unravel_index(np.argmax(dp[M - 1]), (C, D))
    bc, bd = int(bc), int(bd)
    for k in range(M - 1, max(-1, M - 1 - lookahead_lag), -1):
        frame_preds[k] = bc
        bc, bd = int(back_c[k, bc, bd]), int(back_d[k, bc, bd])

    return frame_preds, _expand_frames_to_rows(frame_preds, Q, target_len)


def extract_segments(seq):
    """Return contiguous (class_id, start_idx, end_idx_exclusive) tuples from label array."""
    if len(seq) == 0:
        return []
    changes = np.where(seq[1:] != seq[:-1])[0] + 1
    starts = np.concatenate([[0], changes])
    ends = np.concatenate([changes, [len(seq)]])
    return [(int(seq[s]), int(s), int(e)) for s, e in zip(starts, ends)]


def compute_segmentation_metrics(
    y_true, y_pred, Q=100, tol_frames=1, iou_thresh=0.5
):
    """Compute segment count, excess segments, Segment F1 (IoU), Boundary F1, and detection delay."""
    true_segs = extract_segments(y_true)
    pred_segs = extract_segments(y_pred)

    matched_true = set()
    tp_seg = 0
    for pc, ps, pe in pred_segs:
        best_iou, best_idx = 0.0, -1
        for idx, (tc, ts, te) in enumerate(true_segs):
            if idx in matched_true or tc != pc:
                continue
            inter = max(0, min(pe, te) - max(ps, ts))
            union = max(pe, te) - min(ps, ts)
            iou = inter / max(1, union)
            if iou > best_iou:
                best_iou, best_idx = iou, idx
        if best_iou >= iou_thresh and best_idx != -1:
            tp_seg += 1
            matched_true.add(best_idx)

    seg_prec = tp_seg / max(1, len(pred_segs))
    seg_rec = tp_seg / max(1, len(true_segs))
    seg_f1 = (2 * seg_prec * seg_rec / max(1e-8, seg_prec + seg_rec)) * 100.0

    true_bnds = np.array([s for _, s, _ in true_segs[1:]], dtype=np.int64)
    pred_bnds = np.array([s for _, s, _ in pred_segs[1:]], dtype=np.int64)
    tol_steps = tol_frames * Q
    if len(true_bnds) == 0 and len(pred_bnds) == 0:
        bnd_f1 = 100.0
    elif len(true_bnds) == 0 or len(pred_bnds) == 0:
        bnd_f1 = 0.0
    else:
        matched_tb = set()
        tp_bnd = 0
        for pb in pred_bnds:
            dists = np.abs(true_bnds - pb)
            min_i = int(np.argmin(dists))
            if dists[min_i] <= tol_steps and min_i not in matched_tb:
                tp_bnd += 1
                matched_tb.add(min_i)
        bp = tp_bnd / len(pred_bnds)
        br = tp_bnd / len(true_bnds)
        bnd_f1 = (2 * bp * br / max(1e-8, bp + br)) * 100.0

    delays = []
    for tc, ts, te in true_segs[1:]:
        window_end = min(te, ts + 5 * Q)
        hit = np.where(y_pred[ts:window_end] == tc)[0]
        if len(hit) > 0:
            delays.append(int(hit[0]))
    mean_delay = float(np.mean(delays)) if delays else float("nan")

    return {
        "True Segments": len(true_segs),
        "Pred Segments": len(pred_segs),
        "Spurious Transitions": max(0, len(pred_segs) - len(true_segs)),
        "Net Segment Delta": len(pred_segs) - len(true_segs),
        "Segment F1 (%)": round(seg_f1, 2),
        "Boundary F1 (%)": round(bnd_f1, 2),
        "Mean Delay (steps)": round(mean_delay, 1),
    }


def record_metric(
    benchmark_summary,
    model_name,
    family_group,
    feature_type,
    tuning_method,
    y_true,
    y_pred,
    train_time_s,
    infer_time_s,
    Q=100,
    extra_dict=None,
):
    """Compute unified row + segment metrics, append to benchmark_summary, and log."""
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average="macro")
    rec = recall_score(y_true, y_pred, average="macro")
    prec = precision_score(y_true, y_pred, average="macro")
    lat_per_1k = (infer_time_s * 1000.0) / (len(y_true) / 1000.0)
    seg_m = compute_segmentation_metrics(y_true, y_pred, Q=Q)

    entry = {
        "Model Architecture": model_name,
        "Family / Proposer": family_group,
        "Feature Representation": feature_type,
        "Training / Decoder": tuning_method,
        "Accuracy (%)": round(acc * 100, 2),
        "Macro F1 (%)": round(f1 * 100, 2),
        "Recall (%)": round(rec * 100, 2),
        "Precision (%)": round(prec * 100, 2),
        "Segment F1 (%)": seg_m["Segment F1 (%)"],
        "Boundary F1 (%)": seg_m["Boundary F1 (%)"],
        "Pred Segments": seg_m["Pred Segments"],
        "Train Time (s)": round(train_time_s, 1),
        "Infer Latency (ms/1k pts)": round(lat_per_1k, 3),
    }
    if extra_dict:
        entry.update(extra_dict)
    benchmark_summary.append(entry)
    print(
        f"[{model_name:44s}] | Acc: {entry['Accuracy (%)']:5.2f}% | "
        f"F1: {entry['Macro F1 (%)']:5.2f}% | SegF1: {entry['Segment F1 (%)']:5.2f}% | "
        f"Segs: {entry['Pred Segments']:4d} | Infer: {entry['Infer Latency (ms/1k pts)']:6.3f} ms/1k"
    )
    return entry


def file_level_bootstrap_ci(file_y_true_list, file_y_pred_list, n_boot=1000, seed=42):
    """Compute file-cluster bootstrap 95% confidence intervals for Accuracy and Macro F1."""
    rng = np.random.RandomState(seed)
    n_files = len(file_y_true_list)
    accs, f1s = [], []
    for _ in range(n_boot):
        idx = rng.choice(n_files, size=n_files, replace=True)
        yt = np.concatenate([file_y_true_list[i] for i in idx])
        yp = np.concatenate([file_y_pred_list[i] for i in idx])
        accs.append(accuracy_score(yt, yp) * 100.0)
        f1s.append(f1_score(yt, yp, average="macro") * 100.0)
    return {
        "Acc Mean (%)": round(float(np.mean(accs)), 2),
        "Acc 95% CI": (
            round(float(np.percentile(accs, 2.5)), 2),
            round(float(np.percentile(accs, 97.5)), 2),
        ),
        "Macro F1 Mean (%)": round(float(np.mean(f1s)), 2),
        "Macro F1 95% CI": (
            round(float(np.percentile(f1s, 2.5)), 2),
            round(float(np.percentile(f1s, 97.5)), 2),
        ),
    }


def holm_bonferroni_correction(p_values):
    """Apply step-down Holm-Bonferroni family-wise error correction."""
    m = len(p_values)
    order = np.argsort(p_values)
    adjusted = np.zeros(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        adj = min(1.0, p_values[idx] * (m - rank))
        running_max = max(running_max, adj)
        adjusted[idx] = running_max
    return adjusted


def run_wilcoxon_holm_suite(file_trues, ens_preds_list, comparators):
    """Run paired one-sided Wilcoxon signed-rank tests with Holm-Bonferroni correction."""
    qd_file_accs = np.array(
        [accuracy_score(yt, yp) * 100.0 for yt, yp in zip(file_trues, ens_preds_list)]
    )
    raw_pvals, stat_rows = [], []
    for comp_name, comp_preds in comparators.items():
        comp_accs = np.array(
            [accuracy_score(yt, yp) * 100.0 for yt, yp in zip(file_trues, comp_preds)]
        )
        diff = qd_file_accs - comp_accs
        stat_w, p_val = (
            wilcoxon(diff, alternative="greater") if np.any(diff != 0) else (0.0, 1.0)
        )
        raw_pvals.append(float(p_val))
        stat_rows.append(
            {
                "Comparator Model": comp_name,
                "Mean File Gain (pp)": round(float(np.mean(diff)), 2),
                "Wilcoxon W": round(float(stat_w), 1),
                "Raw p-value": float(p_val),
            }
        )

    adj_pvals = holm_bonferroni_correction(raw_pvals)
    for row, ap in zip(stat_rows, adj_pvals):
        row["Holm-Bonferroni p-value"] = round(float(ap), 6)
        row["Raw p-value"] = round(row["Raw p-value"], 6)
    return pd.DataFrame(stat_rows)


def compute_operational_metrics(y_true, preds_ens_all, y_q_test_all, p_q_test_all):
    """Compute multi-granularity metrics (Top-k, ROC-AUC, Adjacent +-1, 3-Regime)."""
    top1_acc = accuracy_score(y_true, preds_ens_all) * 100.0
    macro_f1 = f1_score(y_true, preds_ens_all, average="macro") * 100.0
    top2_acc = top_k_accuracy_score(y_q_test_all, p_q_test_all, k=2) * 100.0
    top3_acc = top_k_accuracy_score(y_q_test_all, p_q_test_all, k=3) * 100.0
    roc_auc = (
        roc_auc_score(y_q_test_all, p_q_test_all, multi_class="ovr", average="macro")
        * 100.0
    )

    true_regime = y_true // 4
    pred_regime = preds_ens_all // 4
    regime_acc = accuracy_score(true_regime, pred_regime) * 100.0

    true_load = y_true % 4
    pred_load = preds_ens_all % 4
    adj_load_acc = (
        np.mean((true_regime == pred_regime) & (np.abs(true_load - pred_load) <= 1))
        * 100.0
    )

    print("=" * 95)
    print(
        "  OPERATIONAL MULTI-GRANULARITY METRICS (QD-HYBNET 4-BACKBONE ON HOLD-OUT TEST SET)"
    )
    print("=" * 95)
    print(f"  1. Top-1 Fine-Grained Accuracy (12 Scenarios)         : {top1_acc:6.2f}%")
    print(f"  2. Macro F1-Score (12 Scenarios)                      : {macro_f1:6.2f}%")
    print(f"  3. Top-2 Candidate Accuracy (Pre-Viterbi Soft Probs)  : {top2_acc:6.2f}%")
    print(f"  4. Adjacent Load Accuracy (Within +/-1, Same Regime)  : {adj_load_acc:6.2f}%")
    print(f"  5. Macro One-vs-Rest ROC-AUC (Pre-Viterbi Soft Probs) : {roc_auc:6.2f}%")
    print(f"  6. Top-3 Candidate Accuracy (Pre-Viterbi Soft Probs)  : {top3_acc:6.2f}%")
    print(f"  7. 3-Regime Macro-Traffic Accuracy                    : {regime_acc:6.2f}%")
    print("=" * 95)
    return {
        "top1_acc": top1_acc,
        "macro_f1": macro_f1,
        "top2_acc": top2_acc,
        "adj_load_acc": adj_load_acc,
        "roc_auc": roc_auc,
        "top3_acc": top3_acc,
        "regime_acc": regime_acc,
    }


def plot_diagnostic_figures(
    res24_val_losses,
    chal_val_losses,
    q100_val_losses,
    penalties,
    pen_scores,
    best_pen,
    q100_lgb,
    X_q100_va,
    q100_cols,
    y_true,
    y_pred,
    num_classes,
    artifacts_dir,
):
    """Render convergence/calibration, TreeSHAP Top-15, and normalized confusion matrix."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    axes[0].plot(
        np.arange(1, len(res24_val_losses) + 1),
        res24_val_losses,
        "b-o",
        label="Model 15b (1D Res-UNet 24-Ch)",
    )
    axes[0].plot(
        np.arange(1, len(chal_val_losses) + 1),
        chal_val_losses,
        "r-s",
        label="Model 16 (MS-SE-WaveUNet-BiGRU, EarlyStop)",
    )
    axes[0].plot(
        np.arange(1, len(q100_val_losses) + 1),
        q100_val_losses,
        "g-^",
        label="Arch C (Quantum100-Hybrid Neural)",
    )
    axes[0].set_xlabel("Training Epoch")
    axes[0].set_ylabel("Validation Cross-Entropy Loss")
    axes[0].set_title("(a) Validation Loss Convergence")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(penalties, pen_scores, "m-D", linewidth=2, markersize=7)
    axes[1].axvline(
        best_pen, color="red", linestyle="--", label=f"Optimal gamma* = {best_pen}"
    )
    for px, py in zip(penalties, pen_scores):
        axes[1].annotate(
            f"{py:.2f}%",
            (px, py),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=9,
        )
    axes[1].set_xlabel("Viterbi Transition Penalty (gamma)")
    axes[1].set_ylabel("Validation Accuracy (%)")
    axes[1].set_title("(b) 36-State Viterbi Penalty Calibration")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(artifacts_dir, "fig_convergence_viterbi.png"), dpi=300)
    plt.show()

    explainer = shap.TreeExplainer(q100_lgb)
    shap_sample = pd.DataFrame(X_q100_va[:600], columns=q100_cols)
    shap_vals = explainer.shap_values(shap_sample)
    if isinstance(shap_vals, list):
        mean_abs = np.mean([np.abs(sv) for sv in shap_vals], axis=0)
    elif isinstance(shap_vals, np.ndarray) and shap_vals.ndim == 3:
        mean_abs = np.mean(np.abs(shap_vals), axis=2)
    else:
        mean_abs = np.abs(shap_vals)

    global_imp = np.mean(mean_abs, axis=0)
    top_idx = np.argsort(global_imp)[-15:]

    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    bars = ax.barh(
        [q100_cols[i] for i in top_idx],
        global_imp[top_idx],
        color="teal",
        edgecolor="black",
    )
    for bar, val in zip(bars, global_imp[top_idx]):
        ax.text(
            val + 0.005,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.3f}",
            va="center",
            fontsize=9,
        )
    ax.set_xlim(0, max(global_imp[top_idx]) * 1.15)
    ax.set_xlabel("Mean |SHAP Value| (Impact on 12-Class Quantum-100 Log-Odds)")
    ax.set_title("TreeSHAP Attribution of Top 15 Quantum-100 Physical & Regime Features")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(artifacts_dir, "fig_treeshap_top15.png"), dpi=300)
    plt.show()

    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype("float") / np.maximum(cm.sum(axis=1)[:, np.newaxis], 1)
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm_norm * 100,
        annot=True,
        fmt=".1f",
        cmap="Blues",
        xticklabels=[f"S{i}" for i in range(num_classes)],
        yticklabels=[f"S{i}" for i in range(num_classes)],
    )
    plt.title("Normalized 12x12 Confusion Matrix - QD-HybNet 4-Backbone (%)")
    plt.xlabel("Predicted Scenario")
    plt.ylabel("Actual Scenario")
    plt.tight_layout()
    plt.savefig(os.path.join(artifacts_dir, "fig_confusion_matrix.png"), dpi=300)
    plt.show()
