"""Generalized CDAS V3 inference, weighted pooling, decoder benchmark, and dual-mode export."""

import glob
import json
import os
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.ndimage
import torch
from sklearn.metrics import accuracy_score, f1_score

from .cdas_pipeline import _annotate_non_overlapping, _extract_file_num
from .evaluation import (
    compute_segmentation_metrics,
    file_level_bootstrap_ci,
    measure_gpu_sync,
    pool_row_probs_to_quantum100,
)
from .features import CDAS_30_CHANNELS, extract_telemetry_features
from .hsmm_core import decode_hsmm_fixed_lag, expand_frames_to_steps
from .streaming_decoders import apply_causal_decoder, tune_causal_decoders_on_val


def infer_cdas_v3_full_trace(model, df_single, global_scaler, device, channels=CDAS_30_CHANNELS):
    """Run strictly causal full-trace inference across an arbitrary causal channel list."""
    model.eval()
    ch_list = list(channels)
    n_ch = len(ch_list)
    x_2d = global_scaler.transform(df_single[ch_list].fillna(0).values)[:, :n_ch]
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


def pool_row_probs_weighted(row_probs, Q=100, recency_weight=0.0):
    """Pool (N, C) causal probabilities into (M, C) frames with optional causal recency ramp."""
    if abs(float(recency_weight)) < 1e-6 or Q <= 1:
        return pool_row_probs_to_quantum100(row_probs, Q=Q)
    n_pts, n_cls = row_probs.shape
    n_full = n_pts // Q
    rem = n_pts % Q
    ramp = 1.0 + float(recency_weight) * np.linspace(-0.5, 0.5, Q, dtype=np.float64)
    ramp = (ramp / np.sum(ramp)).reshape(1, Q, 1)
    frames = []
    if n_full > 0:
        log_f = np.log(np.clip(row_probs[: n_full * Q], 1e-7, 1.0)).reshape(n_full, Q, n_cls)
        frames.append(np.sum(log_f * ramp, axis=1))
    if rem > 0:
        rem_ramp = 1.0 + float(recency_weight) * np.linspace(-0.5, 0.5, rem, dtype=np.float64)
        rem_ramp = (rem_ramp / np.sum(rem_ramp)).reshape(rem, 1)
        log_rem = np.log(np.clip(row_probs[n_full * Q :], 1e-7, 1.0))
        frames.append(np.sum(log_rem * rem_ramp, axis=0, keepdims=True))
    log_all = np.vstack(frames)
    p_frame = np.exp(log_all - log_all.max(axis=1, keepdims=True))
    return p_frame / p_frame.sum(axis=1, keepdims=True)


def decode_cdas_v3_predictions(
    scen_probs_list,
    priors,
    file_lengths,
    grid_stride=None,
    lookahead_lag=0,
    trans_scale=1.0,
    smooth_sigma=0.0,
    recency_weight=0.0,
):
    """Decode scenarios in causal completed-frame HSMM or calibrated offline HSMM mode."""
    q_step = int(grid_stride) if grid_stride is not None else int(priors["Q_est"])
    if grid_stride is not None and grid_stride != priors["Q_est"]:
        d_scaled = max(1, round(priors["min_run_steps"] / q_step))
        active_priors = dict(priors, Q_est=q_step, D_min_est=d_scaled)
    else:
        active_priors = priors

    step_preds = []
    for pr_s, n_f in zip(scen_probs_list, file_lengths):
        fp_q = pool_row_probs_weighted(pr_s, Q=q_step, recency_weight=recency_weight)
        if lookahead_lag is None and float(smooth_sigma) > 0.0:
            fp_q = scipy.ndimage.gaussian_filter1d(fp_q, sigma=float(smooth_sigma), axis=0)
            fp_q = fp_q / np.maximum(fp_q.sum(axis=1, keepdims=True), 1e-8)
        dec_frames = decode_hsmm_fixed_lag(fp_q, active_priors, lookahead_lag=lookahead_lag, trans_scale=trans_scale)
        raw_steps = np.asarray(expand_frames_to_steps(dec_frames, q_step, target_len=n_f), dtype=np.int64)
        if lookahead_lag is not None:
            idx_arr = np.arange(n_f)
            m_avail = np.clip((idx_arr // q_step) - 1 - lookahead_lag, 0, len(dec_frames) - 1)
            causal_steps = np.asarray(dec_frames, dtype=np.int64)[m_avail]
            warmup = min(n_f, q_step * (1 + lookahead_lag))
            causal_steps[:warmup] = int(np.argmax(pr_s[0]))
            step_preds.append(causal_steps)
        else:
            step_preds.append(raw_steps)
    return step_preds


def evaluate_v3_decoder_suite(
    bundle,
    priors,
    val_file_dfs,
    test_file_dfs,
    artifacts_dir="./reproducibility_artifacts_cdas_v3",
    backbone_tag="CDAS-TCN-V3",
    offline_hsmm_cfg=None,
):
    """Tune step-causal decoders on VAL_FILES and benchmark alongside calibrated Offline HSMM."""
    os.makedirs(artifacts_dir, exist_ok=True)
    q_est = priors["Q_est"]
    val_labels = [df_v["label"].values.astype(np.int64) for _, df_v in val_file_dfs]
    y_test_list = [df_f["label"].values.astype(np.int64) for _, df_f in test_file_dfs]
    file_lens = [len(y) for y in y_test_list]
    unified_y = np.concatenate(y_test_list)
    n_test = len(unified_y)

    best_cfg, val_rep = tune_causal_decoders_on_val(bundle["val_scen_probs"], val_labels, train_priors=priors)
    rows, preds_by_mode, aqm_inputs = [], {}, {}

    def _rec(dec_name, mode_tag, is_c, preds_l, raw_s, post_s, sm_p=None, use_lbl=True):
        pa = np.concatenate(preds_l)
        acc = accuracy_score(unified_y, pa) * 100.0
        mf1 = f1_score(unified_y, pa, average="macro") * 100.0
        reg_acc = accuracy_score(unified_y // 4, pa // 4) * 100.0
        sm = compute_segmentation_metrics(unified_y, pa, Q=q_est)
        lat_tot = ((raw_s + post_s) * 1000.0) / (n_test / 1000.0)
        lat_post = (post_s * 1000.0) / (n_test / 1000.0)
        bal = 0.65 * mf1 + 0.35 * sm["Segment F1 (%)"]
        lbl = f"{backbone_tag} + {dec_name}"
        rows.append(
            {
                "Backbone": backbone_tag,
                "Decoder / Smoother": dec_name,
                "Mode": mode_tag,
                "Strictly Causal": is_c,
                "Accuracy (%)": round(acc, 2),
                "Macro F1 (%)": round(mf1, 2),
                "3-Regime Acc (%)": round(reg_acc, 2),
                "Segment F1 (%)": sm["Segment F1 (%)"],
                "Boundary F1 (%)": sm["Boundary F1 (%)"],
                "Pred Segments": sm["Pred Segments"],
                "Mean Delay (steps)": sm["Mean Delay (steps)"],
                "Balanced Score": round(bal, 2),
                "Post Lat (ms/1k)": round(lat_post, 3),
                "Total Lat (ms/1k)": round(lat_tot, 3),
            }
        )
        preds_by_mode[lbl] = preds_l
        if is_c:
            aqm_inputs[lbl] = {
                "step_probs": None if use_lbl else sm_p,
                "step_labels": preds_l if use_lbl else None,
            }

    inf_s = float(bundle.get("infer_time_s", 0.0))
    step_specs = [
        ("step_raw", "Step-Raw (argmax, lag=0)", "Step-Causal (lag=0)", False),
        ("ema", "Causal EMA (Val-tuned, lag=0)", "Step-Causal (lag=0)", False),
        ("hysteresis", "Adaptive Hysteresis (Val-tuned, lag=0)", "Step-Causal (lag=0)", True),
        ("sticky_markov", "Sticky Markov Filter Q=1 (Val-tuned, lag=0)", "Step-Causal (lag=0)", True),
        ("bocpd", "BOCPD Segment Pooling (lag=0)", "Step-Causal (lag=0)", False),
        ("bocpd_hysteresis", "BOCPD + Adaptive Hysteresis (lag=0)", "Step-Causal (lag=0)", True),
    ]
    for d_key, d_title, m_tag, use_lbl in step_specs:
        t0 = time.perf_counter()
        p_l, sm_p = apply_causal_decoder(bundle["scen_probs"], d_key, best_cfg.get(d_key), train_priors=priors)
        _rec(d_title, m_tag, True, p_l, inf_s, time.perf_counter() - t0, sm_p=sm_p, use_lbl=use_lbl)
    title_to_key = {d_title: d_key for d_key, d_title, _, _ in step_specs}

    off_cfg = offline_hsmm_cfg or {"trans_scale": 1.0, "smooth_sigma": 0.0, "recency_weight": 0.0}
    for d_title, m_tag, is_c, g_s, lag_v, ts_v, sig_v, rw_v in [
        ("Grid-Free Online HSMM (Q=20, lag=0)", "Frame-Causal (Q=20, lag=0)", True, 20, 0, 1.0, 0.0, 0.0),
        (f"Causal Online HSMM (Q={q_est}, lag=0)", f"Frame-Causal (Q={q_est}, lag=0)", True, None, 0, 1.0, 0.0, off_cfg.get("recency_weight", 0.0)),
        (f"Causal Online HSMM (Q={q_est}, lag=1)", f"Frame-Causal (Q={q_est}, lag=1)", True, None, 1, 1.0, 0.0, off_cfg.get("recency_weight", 0.0)),
        (f"Offline HSMM (Q={q_est}, Upper Ref)", "Offline Non-Causal", False, None, None, off_cfg.get("trans_scale", 1.0), off_cfg.get("smooth_sigma", 0.0), off_cfg.get("recency_weight", 0.0)),
    ]:
        t0 = time.perf_counter()
        p_h = decode_cdas_v3_predictions(
            bundle["scen_probs"], priors, file_lens, grid_stride=g_s, lookahead_lag=lag_v,
            trans_scale=ts_v, smooth_sigma=sig_v, recency_weight=rw_v,
        )
        _rec(d_title, m_tag, is_c, p_h, inf_s, time.perf_counter() - t0, use_lbl=True)

    df_suite = pd.DataFrame(rows)
    df_suite.to_csv(os.path.join(artifacts_dir, "cdas_full_decoder_benchmark.csv"), index=False)
    with open(os.path.join(artifacts_dir, "cdas_val_decoder_tuning.json"), "w", encoding="utf-8") as ft:
        json.dump({backbone_tag: val_rep, "offline_hsmm_val_cfg": off_cfg}, ft, indent=2)

    df_c = df_suite[df_suite["Strictly Causal"]].copy()
    best_bal = df_c.sort_values("Balanced Score", ascending=False).iloc[0]
    best_bal_name = f"{best_bal['Backbone']} + {best_bal['Decoder / Smoother']}"

    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.8))
    for ax_idx, (x_col, x_lbl, title_sfx) in enumerate([
        ("Segment F1 (%)", "Segment-Level F1 (IoU >= 0.5, %) [Higher = Better]", "(a) Classification Accuracy vs. Continuity"),
        ("Mean Delay (steps)", "Mean Transition Detection Delay (steps) [Lower = Faster]", "(b) Accuracy vs. Reaction Speed"),
    ]):
        ax = axes[ax_idx]
        all_pts, ann_items = [], []
        for _, r in df_suite.iterrows():
            c = "crimson" if not r["Strictly Causal"] else "navy"
            mk = "X" if not r["Strictly Causal"] else "o"
            xv, yv = r[x_col], r["Accuracy (%)"]
            ax.scatter(xv, yv, color=c, marker=mk, s=95, alpha=0.88)
            all_pts.append((xv, yv))
            short = (
                f"{r['Backbone']}: "
                + r["Decoder / Smoother"]
                .replace(" (Val-tuned, lag=0)", "")
                .replace(" (argmax, lag=0)", "")
                .replace(" Segment Pooling (lag=0)", "")
                .replace(" (Upper Ref)", "")
            )
            ann_items.append((xv, yv, short))
        xs, ys = [p[0] for p in all_pts], [p[1] for p in all_pts]
        ax.set_xlim(min(xs) - max(2.0, 0.12 * (max(xs) - min(xs))), max(xs) + max(2.0, 0.12 * (max(xs) - min(xs))))
        ax.set_ylim(min(ys) - max(1.0, 0.14 * (max(ys) - min(ys))), max(ys) + max(1.0, 0.14 * (max(ys) - min(ys))))
        _annotate_non_overlapping(ax, ann_items, all_pts, fontsize=7.0)
        ax.set_xlabel(x_lbl)
        ax.set_ylabel("Top-1 Accuracy (%)")
        ax.set_title(title_sfx)
        ax.grid(True, alpha=0.3)
    fig.suptitle("CDAS-TCN V3 Dual-Mode Decoder Pareto Frontier", fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(artifacts_dir, "fig_cdas_decoder_pareto.png"), dpi=300)
    plt.show()

    return df_suite, {
        "val_tuning": val_rep,
        "best_cfg": best_cfg,
        "preds_by_mode": preds_by_mode,
        "aqm_inputs": aqm_inputs,
        "best_balanced_name": best_bal_name,
        "best_balanced_key": title_to_key.get(best_bal["Decoder / Smoother"]),
        "best_balanced_preds": preds_by_mode[best_bal_name],
    }


def export_v3_datasets_and_zindi(
    bundle,
    priors,
    global_scaler,
    all_files,
    train_files,
    val_files,
    eval_test_files,
    test_file_dfs,
    loader_fn,
    device,
    config,
    suite_bundle=None,
    channels=CDAS_30_CHANNELS,
    zindi_test_dir="/kaggle/input/datasets/mrislantristansyah/jaringan/Test_data",
):
    """Export holdout predictions, 6-file outer pool (causal + offline), and Zindi CSV."""
    out_dir = config["artifacts_dir"]
    q_est = priors["Q_est"]
    off_cfg = bundle.get("offline_hsmm_cfg") or {"trans_scale": 1.0, "smooth_sigma": 0.0, "recency_weight": 0.0}
    model, temp_scaler = bundle["model"], bundle["temp_scaler"]

    with open(os.path.join(out_dir, "hsmm_priors_train_mle.json"), "w", encoding="utf-8") as fp:
        json.dump(priors, fp, indent=2)

    file_trues = [df_f["label"].values.astype(np.int64) for _, df_f in test_file_dfs]
    preds_eval = bundle["preds_off"]
    eval_tag = f"CDAS-TCN-V3 Offline HSMM (Seed {bundle['seed']})"
    boot_stats = file_level_bootstrap_ci(file_trues, preds_eval, n_boot=1000, seed=config["random_seed"])
    per_file = {
        test_file_dfs[i][0]: round(float(accuracy_score(file_trues[i], preds_eval[i]) * 100.0), 4)
        for i in range(len(test_file_dfs))
    }
    with open(os.path.join(out_dir, "bootstrap_ci.json"), "w", encoding="utf-8") as fb:
        json.dump({"eval_tag": eval_tag, "boot_stats": boot_stats, "per_file_acc_pct": per_file}, fb, indent=2)

    eval_df = pd.DataFrame(
        [
            {"file": fid, "time": int(tv), "true_label": int(yt), "predicted_label": int(yp)}
            for (fid, df_f), p_sl in zip(test_file_dfs, preds_eval)
            for tv, yp, yt in zip(df_f["time"].values if "time" in df_f.columns else np.arange(len(df_f)), p_sl, df_f["label"].values)
        ]
    )
    eval_df.to_csv(os.path.join(out_dir, "holdout_test_predictions.csv"), index=False)
    print(f"Saved holdout_test_predictions.csv ({len(eval_df):,} rows, {eval_tag}) | Boot CI: {boot_stats['Acc 95% CI']}")

    used_set = set(train_files) | set(val_files) | set(eval_test_files)
    outer_files = [f for f in all_files if f not in used_set]
    best_k = suite_bundle.get("best_balanced_key") if suite_bundle else None
    best_p = suite_bundle.get("best_cfg", {}).get(best_k) if (suite_bundle and best_k) else None

    o_rows, o_y, o_l0, o_bc, o_off = [], [], [], [], []
    for f in outer_files:
        fid = os.path.splitext(os.path.basename(f))[0]
        df_f = extract_telemetry_features(loader_fn(f), include_tabular_extras=False, causal=True, include_cdas_extras=True)
        y_f = df_f["label"].values.astype(np.int64)
        ls_o, _, _ = infer_cdas_v3_full_trace(model, df_f, global_scaler, device, channels=channels)
        sp_o = temp_scaler.apply_softmax(ls_o, temp_scaler.t_scen)
        pred_l0 = decode_cdas_v3_predictions([sp_o], priors, [len(df_f)], lookahead_lag=0, recency_weight=off_cfg.get("recency_weight", 0.0))[0]
        pred_off = decode_cdas_v3_predictions(
            [sp_o], priors, [len(df_f)], lookahead_lag=None,
            trans_scale=off_cfg.get("trans_scale", 1.0),
            smooth_sigma=off_cfg.get("smooth_sigma", 0.0),
            recency_weight=off_cfg.get("recency_weight", 0.0),
        )[0]
        pred_bc = apply_causal_decoder([sp_o], best_k, best_p, train_priors=priors)[0][0] if best_k else pred_l0
        o_y.append(y_f); o_l0.append(pred_l0); o_bc.append(pred_bc); o_off.append(pred_off)
        o_rows.append({
            "file": fid, "rows": len(df_f),
            "causal_l0_acc_pct": round(accuracy_score(y_f, pred_l0) * 100.0, 4),
            "best_causal_acc_pct": round(accuracy_score(y_f, pred_bc) * 100.0, 4),
            "offline_hsmm_acc_pct": round(accuracy_score(y_f, pred_off) * 100.0, 4),
            "offline_hsmm_f1_pct": round(f1_score(y_f, pred_off, average="macro") * 100.0, 4),
        })
    if o_rows:
        ya, pl0, pbc, poff = np.concatenate(o_y), np.concatenate(o_l0), np.concatenate(o_bc), np.concatenate(o_off)
        pd.DataFrame(o_rows).to_csv(os.path.join(out_dir, "outer_pool_6files_metrics.csv"), index=False)
        with open(os.path.join(out_dir, "outer_pool_summary.json"), "w", encoding="utf-8") as fo:
            json.dump({
                "rows": int(len(ya)),
                "causal_l0_pooled_acc_pct": round(float(accuracy_score(ya, pl0) * 100.0), 4),
                "best_causal_pooled_acc_pct": round(float(accuracy_score(ya, pbc) * 100.0), 4),
                "best_causal_pooled_f1_pct": round(float(f1_score(ya, pbc, average="macro") * 100.0), 4),
                "offline_hsmm_pooled_acc_pct": round(float(accuracy_score(ya, poff) * 100.0), 4),
                "offline_hsmm_pooled_f1_pct": round(float(f1_score(ya, poff, average="macro") * 100.0), 4),
                "offline_segmentation": compute_segmentation_metrics(ya, poff, Q=q_est),
                "files": o_rows,
            }, fo, indent=2)
        print(f"Saved 6-File Outer Pool -> BestCausal={accuracy_score(ya, pbc)*100:.2f}% | OfflineHSMM={accuracy_score(ya, poff)*100:.2f}%")

    zindi_files = []
    if os.path.exists(zindi_test_dir):
        zindi_files = sorted(glob.glob(os.path.join(zindi_test_dir, "**", "*.csv"), recursive=True) + glob.glob(os.path.join(zindi_test_dir, "*.csv")), key=_extract_file_num)
        zindi_files = sorted({f for f in zindi_files if not os.path.basename(f).startswith("._") and "__MACOSX" not in f}, key=_extract_file_num)
    if not zindi_files:
        scan = glob.glob("/kaggle/input/**/Test*.csv", recursive=True)
        zindi_files = sorted({f for f in scan if not os.path.basename(f).startswith("._") and "submission" not in os.path.basename(f).lower()}, key=_extract_file_num)
    if not zindi_files:
        print("Zindi Test_data not attached; skipped zindi_submission.csv.")
        return

    sub_chunks = []
    for fpath in zindi_files:
        raw_t = pd.read_csv(fpath)
        fnum = _extract_file_num(fpath)
        feat_t = extract_telemetry_features(raw_t, include_tabular_extras=False, causal=True, include_cdas_extras=True)
        ls_t, _, _ = infer_cdas_v3_full_trace(model, feat_t, global_scaler, device, channels=channels)
        sp_t = temp_scaler.apply_softmax(ls_t, temp_scaler.t_scen)
        pred_t = decode_cdas_v3_predictions(
            [sp_t], priors, [len(feat_t)], lookahead_lag=None,
            trans_scale=off_cfg.get("trans_scale", 1.0),
            smooth_sigma=off_cfg.get("smooth_sigma", 0.0),
            recency_weight=off_cfg.get("recency_weight", 0.0),
        )[0]
        t_vals = raw_t["time"].values if "time" in raw_t.columns else np.arange(len(raw_t))
        sub_chunks.append(pd.DataFrame({"ID": [f"test{fnum}_{int(tv)}" for tv in t_vals], "Target": pred_t.astype(np.int8)}))

    sub = pd.concat(sub_chunks, ignore_index=True)
    sub_m = glob.glob("/kaggle/input/**/*SampleSubmission*.csv", recursive=True)
    if sub_m:
        ss = pd.read_csv(sub_m[0], usecols=["ID"])
        sub = sub.set_index("ID").loc[ss["ID"]].reset_index()
        assert len(sub) == len(ss)
    assert sub["Target"].isna().sum() == 0
    sub.to_csv(os.path.join(out_dir, "zindi_submission.csv"), index=False)
    sub.to_csv(os.path.join(out_dir, "zindi_submission.csv.gz"), index=False, compression="gzip")
    print(f"Exported Zindi submission ({len(sub):,} rows) -> {out_dir}/zindi_submission.csv")
