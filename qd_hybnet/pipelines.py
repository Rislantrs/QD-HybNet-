"""Evaluation suites: equal-structure baselines, ablations, edge streaming, CV, and export."""

import json
import os
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import KFold

from .evaluation import (
    compute_segmentation_metrics,
    count_params_and_mb,
    file_level_bootstrap_ci,
    fuse_4_backbones,
    measure_gpu_sync,
    pool_row_probs_to_quantum100,
    viterbi_fixed_lag_streaming_decode,
    viterbi_quantum100_decode,
)
from .features import CHANNELS_24, extract_quantum100_frames, extract_telemetry_features, fit_scaler_on_files
from .models import RecurrentSeqClassifier
from .training import (
    evaluate_seq_model_full_test,
    predict_arch_c_frames,
    predict_clock_aligned_q100,
    predict_file_full_trace_super,
)


def calibrate_viterbi_and_eval_ensemble(
    arch_a,
    arch_b,
    arch_c,
    arch_d,
    val_files,
    val_tensors,
    q100_val_list,
    test_file_dfs,
    unified_y_test,
    benchmark_summary,
    loader_fn,
    global_scaler,
    q100_scaler,
    device,
    config,
    n_core_ch=18,
):
    """Calibrate gamma on validation files and unify single-backbone and 4-backbone results."""
    val_a = [
        predict_clock_aligned_q100(
            arch_a["model"],
            extract_telemetry_features(
                loader_fn(f), False, causal=config["causal_mode"]
            ),
            global_scaler,
            device,
            align_stride=400,
            head_weights=(0.62, 0.38),
            use_shift_tta=True,
            n_core_ch=n_core_ch,
        )[0]
        for f in val_files
    ]
    val_b = [
        predict_clock_aligned_q100(
            arch_b["model"],
            extract_telemetry_features(
                loader_fn(f), False, causal=config["causal_mode"]
            ),
            global_scaler,
            device,
            align_stride=100,
            head_weights=(0.60, 0.40),
            use_shift_tta=False,
            n_core_ch=n_core_ch,
        )[0]
        for f in val_files
    ]
    val_c = [
        predict_arch_c_frames(
            q_df,
            arch_c["dl_model"],
            q100_scaler,
            arch_c["q100_lgb"],
            arch_c["q100_cat"],
            device,
            use_gbdt=True,
        )
        for q_df, _ in q100_val_list
    ]
    val_d = [
        pool_row_probs_to_quantum100(
            predict_file_full_trace_super(
                extract_telemetry_features(
                    loader_fn(f), False, causal=config["causal_mode"]
                ),
                arch_d["model"],
                global_scaler,
                device,
                use_tta=True,
            )[0],
            Q=config["Q"],
        )
        for f in val_files
    ]
    val_y_full = np.concatenate([y for _, y in val_tensors])
    val_fused = [
        fuse_4_backbones(
            pa,
            pb,
            pc,
            pd_p,
            weights=config["ensemble_weights_4"],
            alpha=config["pooling_mix_alpha"],
        )
        for pa, pb, pc, pd_p in zip(val_a, val_b, val_c, val_d)
    ]

    penalties = [0.6, 1.0, 1.4, 1.9, 2.5]
    pen_scores = []
    for pen in penalties:
        v_preds = [
            viterbi_quantum100_decode(
                fq,
                min_frames=config["D_min"],
                trans_penalty=pen,
                smooth_sigma=config["viterbi_smooth_sigma"],
                Q=config["Q"],
                target_len=len(val_tensors[i][1]),
            )[1]
            for i, fq in enumerate(val_fused)
        ]
        pen_scores.append(accuracy_score(val_y_full, np.concatenate(v_preds)) * 100.0)

    best_pen = penalties[int(np.argmax(pen_scores))]
    print(
        f"Validation Viterbi Penalty Calibration (4-Backbone): "
        f"{dict(zip(penalties, [round(s, 2) for s in pen_scores]))} -> Optimal gamma* = {best_pen}"
    )

    ens_preds_list, ens_qprobs_list, ens_pre_vit_preds = [], [], []
    t0_fuse = time.perf_counter()
    for idx in range(len(test_file_dfs)):
        n_orig = len(test_file_dfs[idx][1])
        fq = fuse_4_backbones(
            arch_a["probs"][idx],
            arch_b["probs"][idx],
            arch_c["probs"][idx],
            arch_d["q100_probs"][idx],
            weights=config["ensemble_weights_4"],
            alpha=config["pooling_mix_alpha"],
        )
        ens_pre_vit_preds.append(np.repeat(np.argmax(fq, axis=1), config["Q"])[:n_orig])
        _, r_pred = viterbi_quantum100_decode(
            fq,
            min_frames=config["D_min"],
            trans_penalty=best_pen,
            smooth_sigma=config["viterbi_smooth_sigma"],
            Q=config["Q"],
            target_len=n_orig,
        )
        ens_preds_list.append(r_pred)
        ens_qprobs_list.append(fq)

    tr_ens_total = (
        arch_a["train_time"]
        + arch_b["train_time"]
        + arch_c["train_time"]
        + arch_d["train_time"]
    )
    inf_ens_total = (
        arch_a["infer_time"]
        + arch_b["infer_time"]
        + arch_c["infer_time"]
        + arch_d["infer_time"]
        + (time.perf_counter() - t0_fuse)
    )

    for m_lbl, p_list, target_dict in [
        ("17. Arch D (OmniScale-256x + Viterbi)", arch_d["q100_probs"], arch_d),
        ("19. Arch A (Clock-400x-SWA + Viterbi)", arch_a["probs"], arch_a),
        ("20. Arch B (Pyramid-100x-SWA + Viterbi)", arch_b["probs"], arch_b),
    ]:
        u_preds = [
            viterbi_quantum100_decode(
                pf,
                min_frames=config["D_min"],
                trans_penalty=best_pen,
                smooth_sigma=config["viterbi_smooth_sigma"],
                Q=config["Q"],
                target_len=len(test_file_dfs[i][1]),
            )[1]
            for i, pf in enumerate(p_list)
        ]
        target_dict["vit_preds"] = u_preds
        y_u = np.concatenate(u_preds)
        seg_u = compute_segmentation_metrics(unified_y_test, y_u, Q=config["Q"])
        for row in benchmark_summary:
            if row["Model Architecture"] == m_lbl:
                row["Accuracy (%)"] = round(accuracy_score(unified_y_test, y_u) * 100, 2)
                row["Macro F1 (%)"] = round(
                    f1_score(unified_y_test, y_u, average="macro") * 100, 2
                )
                row["Recall (%)"] = round(
                    recall_score(unified_y_test, y_u, average="macro") * 100, 2
                )
                row["Precision (%)"] = round(
                    precision_score(unified_y_test, y_u, average="macro") * 100, 2
                )
                row["Segment F1 (%)"] = seg_u["Segment F1 (%)"]
                row["Boundary F1 (%)"] = seg_u["Boundary F1 (%)"]
                row["Pred Segments"] = seg_u["Pred Segments"]
                row["Training / Decoder"] = f"{row['Training / Decoder']} (gamma={best_pen})"

    return {
        "penalties": penalties,
        "pen_scores": pen_scores,
        "best_pen": best_pen,
        "ens_preds_list": ens_preds_list,
        "ens_qprobs_list": ens_qprobs_list,
        "ens_pre_vit_preds": ens_pre_vit_preds,
        "preds_ens_all": np.concatenate(ens_preds_list),
        "tr_ens_total": tr_ens_total,
        "inf_ens_total": inf_ens_total,
    }


def run_equal_structure_baselines(
    dl_base_loader,
    test_file_dfs,
    unified_y_test,
    base_candidates,
    global_scaler,
    device,
    config,
    n_core_ch=18,
    dl_base_len=1024,
    epochs=16,
):
    """Train 4-seed BiGRU and evaluate all baselines after Q100 pooling + 36-state Viterbi."""
    print("=== PART A: EQUAL-STRUCTURE BASELINES (+ Quantum-100 Pooling + 36-State Viterbi) ===")
    crit_ce = nn.CrossEntropyLoss()
    probs_gru4_list = [np.zeros_like(p) for p in base_candidates["probs_gru"]]
    tr_time_gru4, inf_time_gru4 = 0.0, 0.0

    for seed in [42, 43, 44, 45]:
        torch.manual_seed(seed)
        np.random.seed(seed)
        m_g = RecurrentSeqClassifier(
            n_core_ch, num_classes=config["num_classes"], rnn_type="gru"
        ).to(device)
        o_g = optim.AdamW(m_g.parameters(), lr=2e-3, weight_decay=1e-4)
        s_g = optim.lr_scheduler.CosineAnnealingLR(o_g, T_max=epochs, eta_min=1e-5)
        measure_gpu_sync()
        t0 = time.perf_counter()
        for _ in range(epochs):
            m_g.train()
            for bx, by in dl_base_loader:
                bx, by = bx.to(device), by.to(device)
                o_g.zero_grad()
                loss = crit_ce(m_g(bx).view(-1, config["num_classes"]), by.view(-1))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m_g.parameters(), 1.0)
                o_g.step()
            s_g.step()
        measure_gpu_sync()
        tr_time_gru4 += time.perf_counter() - t0
        _, p_l, dt_g = evaluate_seq_model_full_test(
            m_g,
            test_file_dfs,
            global_scaler,
            device,
            seq_len=dl_base_len,
            n_channels=n_core_ch,
            num_classes=config["num_classes"],
            is_channels_first=False,
        )
        inf_time_gru4 += dt_g
        for fi in range(len(probs_gru4_list)):
            probs_gru4_list[fi] += p_l[fi] / 4.0

    candidates = [
        ("LightGBM (64D) + Q100 + Viterbi", base_candidates["probs_lgb"], *base_candidates["t_lgb"]),
        ("BiGRU (18-Ch) + Q100 + Viterbi", base_candidates["probs_gru"], *base_candidates["t_gru"]),
        ("4-Seed BiGRU Ensemble + Q100 + Viterbi", probs_gru4_list, tr_time_gru4, inf_time_gru4),
        ("PatchTST-1D (18-Ch) + Q100 + Viterbi", base_candidates["probs_ptst"], *base_candidates["t_ptst"]),
        ("Vanilla 1D U-Net (18-Ch) + Q100 + Viterbi", base_candidates["probs_vanilla"], *base_candidates["t_vanilla"]),
        ("Overlap U-Net Stacker (18-Ch) + Q100 + Viterbi", base_candidates["probs_mel"], *base_candidates["t_mel"]),
    ]

    best_pen = base_candidates["best_pen"]
    rows = []
    for name, b_probs_list, _, b_inf_t in candidates:
        vit_preds, t_post = [], 0.0
        for pr in b_probs_list:
            t0 = time.perf_counter()
            pf = pool_row_probs_to_quantum100(pr, Q=config["Q"])
            _, rp = viterbi_quantum100_decode(
                pf,
                min_frames=config["D_min"],
                trans_penalty=best_pen,
                smooth_sigma=0.0,
                Q=config["Q"],
                target_len=len(pr),
            )
            t_post += time.perf_counter() - t0
            vit_preds.append(rp)
        y_hat = np.concatenate(vit_preds)
        seg_m = compute_segmentation_metrics(unified_y_test, y_hat, Q=config["Q"])
        row = {
            "Model": name,
            "Accuracy (%)": round(accuracy_score(unified_y_test, y_hat) * 100, 2),
            "Macro F1 (%)": round(
                f1_score(unified_y_test, y_hat, average="macro") * 100, 2
            ),
            "Segment F1 (%)": seg_m["Segment F1 (%)"],
            "Boundary F1 (%)": seg_m["Boundary F1 (%)"],
            "Pred Segments": seg_m["Pred Segments"],
            "Infer Latency (ms/1k)": round(
                ((b_inf_t + t_post) * 1000.0) / (len(unified_y_test) / 1000.0), 3
            ),
        }
        rows.append(row)
        print(
            f"  {name:48s} | Acc: {row['Accuracy (%)']:5.2f}% | "
            f"F1: {row['Macro F1 (%)']:5.2f}% | SegF1: {row['Segment F1 (%)']:5.2f}%"
        )
    return pd.DataFrame(rows), probs_gru4_list


def run_controlled_ablations(
    arch_a,
    arch_b,
    arch_c,
    arch_d,
    ens_res,
    preds_res18,
    preds_res24,
    test_file_dfs,
    unified_y_test,
    config,
):
    """Run pre/post Viterbi, SHAP channel, GBDT removal, subset, and pooling ablations."""
    print("\n=== PART B: CONTROLLED ABLATION & ANTI-FLICKER QUANTIFICATION ===")
    best_pen = ens_res["best_pen"]
    rows = []

    def log_ablation(variant_name, y_hat):
        seg_m = compute_segmentation_metrics(unified_y_test, y_hat, Q=config["Q"])
        res = {
            "Ablation Variant": variant_name,
            "Accuracy (%)": round(accuracy_score(unified_y_test, y_hat) * 100, 2),
            "Macro F1 (%)": round(
                f1_score(unified_y_test, y_hat, average="macro") * 100, 2
            ),
            "Pred Segments": seg_m["Pred Segments"],
            "Spurious Transitions": seg_m["Spurious Transitions"],
            "Segment F1 (%)": seg_m["Segment F1 (%)"],
            "Boundary F1 (%)": seg_m["Boundary F1 (%)"],
            "Mean Delay (steps)": seg_m["Mean Delay (steps)"],
        }
        rows.append(res)
        print(
            f"  {variant_name:46s} | Acc: {res['Accuracy (%)']:5.2f}% | F1: {res['Macro F1 (%)']:5.2f}% | "
            f"Segs: {res['Pred Segments']:4d} | SegF1: {res['Segment F1 (%)']:5.2f}% | BndF1: {res['Boundary F1 (%)']:5.2f}%"
        )

    log_ablation("1a. Arch A (Pre-Viterbi Frame Argmax)", np.concatenate(arch_a["raw_preds"]))
    log_ablation("1b. Arch A (Post-Viterbi 36-State)", np.concatenate(arch_a["vit_preds"]))
    log_ablation("1c. Arch D (Pre-Viterbi Row Argmax)", np.concatenate(arch_d["raw_preds"]))
    log_ablation("1d. Arch D (Post-Viterbi 36-State)", np.concatenate(arch_d["vit_preds"]))
    log_ablation("1e. QD-HybNet (Pre-Viterbi Ensemble)", np.concatenate(ens_res["ens_pre_vit_preds"]))
    log_ablation("1f. QD-HybNet (Post-Viterbi 36-State)", ens_res["preds_ens_all"])

    log_ablation("2a. ResUNet1D Controlled (18-Ch Core)", preds_res18)
    log_ablation("2b. ResUNet1D Controlled (24-Ch SHAP)", preds_res24)

    preds_nogbdt = []
    for idx in range(len(test_file_dfs)):
        n_orig = len(test_file_dfs[idx][1])
        fq_ng = fuse_4_backbones(
            arch_a["probs"][idx],
            arch_b["probs"][idx],
            arch_c["nogbdt_probs"][idx],
            arch_d["q100_probs"][idx],
            weights=config["ensemble_weights_4"],
            alpha=config["pooling_mix_alpha"],
        )
        _, rp_ng = viterbi_quantum100_decode(
            fq_ng,
            min_frames=config["D_min"],
            trans_penalty=best_pen,
            smooth_sigma=0.0,
            Q=config["Q"],
            target_len=n_orig,
        )
        preds_nogbdt.append(rp_ng)
    log_ablation("3a. QD-HybNet WITHOUT GBDT (Neural-Only)", np.concatenate(preds_nogbdt))
    log_ablation("3b. QD-HybNet WITH GBDT (Full Cross-Paradigm)", ens_res["preds_ens_all"])

    subset_configs = [
        ("4a. Subset: Arch A Only", (1.0, 0.0, 0.0, 0.0), 0.55),
        ("4b. Subset: Arch A + B", (0.62, 0.38, 0.0, 0.0), 0.55),
        ("4c. Subset: Arch A + B + D (No Arch C)", (0.48, 0.29, 0.0, 0.23), 0.55),
        ("4d. Full A+B+C+D (Linear Pooling 1.0/0.0)", (0.38, 0.23, 0.20, 0.19), 1.0),
        ("4e. Full A+B+C+D (Geometric Pooling 0.0/1.0)", (0.38, 0.23, 0.20, 0.19), 0.0),
        ("4f. Full A+B+C+D (Hybrid Pooling 0.55/0.45)", (0.38, 0.23, 0.20, 0.19), 0.55),
    ]
    for s_name, w_tuple, alpha_val in subset_configs:
        sub_preds = []
        for idx in range(len(test_file_dfs)):
            n_orig = len(test_file_dfs[idx][1])
            fq_s = fuse_4_backbones(
                arch_a["probs"][idx],
                arch_b["probs"][idx],
                arch_c["probs"][idx],
                arch_d["q100_probs"][idx],
                weights=w_tuple,
                alpha=alpha_val,
            )
            _, rp_s = viterbi_quantum100_decode(
                fq_s,
                min_frames=config["D_min"],
                trans_penalty=best_pen,
                smooth_sigma=0.0,
                Q=config["Q"],
                target_len=n_orig,
            )
            sub_preds.append(rp_s)
        log_ablation(s_name, np.concatenate(sub_preds))

    return pd.DataFrame(rows)


def run_edge_and_sensitivity_benchmarks(
    arch_a,
    arch_b,
    arch_c,
    arch_d,
    best_pen,
    test_file_dfs,
    unified_y_test,
    global_scaler,
    q100_scaler,
    device,
    config,
    n_core_ch=18,
):
    """Run model parameter footprints, fixed-lag CPU edge benchmark, phase offsets, and Q/D_min sensitivity."""
    print("\n=== PART C: STREAMING EDGE BENCHMARK & MODEL FOOTPRINT ===")
    for m_label, m_obj in [
        ("Arch A (Clock-400x)", arch_a["model"]),
        ("Arch B (Pyramid-100x Edge)", arch_b["model"]),
        ("Arch C (Neural Branch)", arch_c["dl_model"]),
        ("Arch D (OmniScale-256x)", arch_d["model"]),
    ]:
        np_cnt, mb_sz = count_params_and_mb(m_obj)
        print(f"  {m_label:28s}: {np_cnt:,} parameters ({mb_sz:.2f} MB)")

    for lag in [0, 1, 2]:
        stream_preds = []
        for idx in range(len(test_file_dfs)):
            n_orig = len(test_file_dfs[idx][1])
            _, rp_st = viterbi_fixed_lag_streaming_decode(
                arch_b["probs"][idx],
                min_frames=config["D_min"],
                trans_penalty=best_pen,
                lookahead_lag=lag,
                Q=config["Q"],
                target_len=n_orig,
            )
            stream_preds.append(rp_st)
        y_st = np.concatenate(stream_preds)
        print(
            f"  Arch B + Fixed-Lag Streaming Viterbi (lag={lag} frames / {lag*100} steps) "
            f"-> Acc: {accuracy_score(unified_y_test, y_st)*100:.2f}% | "
            f"Macro F1: {f1_score(unified_y_test, y_st, average='macro')*100:.2f}%"
        )

    arch_b_cpu = arch_b["model"].cpu().eval()
    sample_df_edge = test_file_dfs[0][1]
    try:
        with torch.no_grad():
            t0_e2e = time.perf_counter()
            _ = extract_telemetry_features(
                sample_df_edge[["time", "portPktIn", "portPktOut", "qSize"]],
                include_tabular_extras=False,
                causal=config["causal_mode"],
            )
            x_cpu = torch.tensor(
                global_scaler.transform(sample_df_edge[CHANNELS_24].fillna(0).values).T[
                    :n_core_ch
                ],
                dtype=torch.float32,
            )
            pad_l = (100 - (x_cpu.shape[1] % 100)) % 100
            if pad_l > 0:
                x_cpu = F.pad(x_cpu, (0, pad_l), mode="replicate")
            _ = arch_b_cpu(x_cpu.unsqueeze(0))
            cpu_e2e_ms_1k = ((time.perf_counter() - t0_e2e) * 1000.0) / (
                len(sample_df_edge) / 1000.0
            )
    finally:
        arch_b["model"].to(device)
    print(
        f"  Arch B CPU End-to-End Latency (Feature Extraction + Forward Pass): {cpu_e2e_ms_1k:.3f} ms / 1,000 steps"
    )

    print("\n=== PART D: PHASE-SHIFT OFFSET & PARAMETER SENSITIVITY ROBUSTNESS ===")
    for shift_offset in [0, 25, 50, 75]:
        sh_preds, sh_trues = [], []
        for _, df_f in test_file_dfs:
            df_sh = df_f.iloc[shift_offset:].reset_index(drop=True)
            pa, _ = predict_clock_aligned_q100(
                arch_a["model"],
                df_sh,
                global_scaler,
                device,
                align_stride=400,
                head_weights=(0.62, 0.38),
                use_shift_tta=True,
                n_core_ch=n_core_ch,
            )
            pb, _ = predict_clock_aligned_q100(
                arch_b["model"],
                df_sh,
                global_scaler,
                device,
                align_stride=100,
                head_weights=(0.60, 0.40),
                use_shift_tta=False,
                n_core_ch=n_core_ch,
            )
            q_sh, _ = extract_quantum100_frames(
                df_sh, Q=config["Q"], causal=config["causal_mode"]
            )
            pc = predict_arch_c_frames(
                q_sh,
                arch_c["dl_model"],
                q100_scaler,
                arch_c["q100_lgb"],
                arch_c["q100_cat"],
                device,
                use_gbdt=True,
            )
            pd_p = pool_row_probs_to_quantum100(
                predict_file_full_trace_super(
                    df_sh, arch_d["model"], global_scaler, device, use_tta=True
                )[0],
                Q=config["Q"],
            )
            min_m = min(len(pa), len(pb), len(pc), len(pd_p))
            fq = fuse_4_backbones(
                pa[:min_m],
                pb[:min_m],
                pc[:min_m],
                pd_p[:min_m],
                weights=config["ensemble_weights_4"],
                alpha=config["pooling_mix_alpha"],
            )
            _, rp = viterbi_quantum100_decode(
                fq,
                min_frames=config["D_min"],
                trans_penalty=best_pen,
                smooth_sigma=0.0,
                Q=config["Q"],
                target_len=len(df_sh),
            )
            sh_preds.append(rp)
            sh_trues.append(df_sh["label"].values.astype(np.int64))
        y_t_sh, y_p_sh = np.concatenate(sh_trues), np.concatenate(sh_preds)
        print(
            f"  Phase Offset dt = +{shift_offset:2d} steps -> Acc: {accuracy_score(y_t_sh, y_p_sh)*100:.2f}% | "
            f"Macro F1: {f1_score(y_t_sh, y_p_sh, average='macro')*100:.2f}%"
        )

    for q_test, d_test in [(80, 3), (100, 2), (100, 3), (100, 4), (120, 3)]:
        sens_preds = []
        for idx, (_, df_f) in enumerate(test_file_dfs):
            pa_row = np.repeat(arch_a["probs"][idx], 100, axis=0)[: len(df_f)]
            pb_row = np.repeat(arch_b["probs"][idx], 100, axis=0)[: len(df_f)]
            pc_row = np.repeat(arch_c["probs"][idx], 100, axis=0)[: len(df_f)]
            pd_row = arch_d["row_probs"][idx][: len(df_f)]
            fq_q = fuse_4_backbones(
                pool_row_probs_to_quantum100(pa_row, Q=q_test),
                pool_row_probs_to_quantum100(pb_row, Q=q_test),
                pool_row_probs_to_quantum100(pc_row, Q=q_test),
                pool_row_probs_to_quantum100(pd_row, Q=q_test),
                weights=config["ensemble_weights_4"],
                alpha=config["pooling_mix_alpha"],
            )
            _, rp_q = viterbi_quantum100_decode(
                fq_q,
                min_frames=d_test,
                trans_penalty=best_pen,
                smooth_sigma=0.0,
                Q=q_test,
                target_len=len(df_f),
            )
            sens_preds.append(rp_q)
        y_pq = np.concatenate(sens_preds)
        print(
            f"  Sensitivity (Q={q_test:3d}, D_min={d_test}) -> Acc: {accuracy_score(unified_y_test, y_pq)*100:.2f}% | "
            f"Macro F1: {f1_score(unified_y_test, y_pq, average='macro')*100:.2f}%"
        )


def run_nested_5fold_cv_check(all_files, loader_fn, config):
    """Run fold-isolated scaler and TreeSHAP stability verification across 5 folds."""
    kf = KFold(n_splits=5, shuffle=True, random_state=config["random_seed"])
    files_arr = np.array(sorted(all_files))
    fold_metrics = []
    for fold_id, (tr_idx, te_idx) in enumerate(kf.split(files_arr), 1):
        f_train_all = files_arr[tr_idx].tolist()
        f_test = files_arr[te_idx].tolist()
        f_val = f_train_all[-6:]
        f_train = f_train_all[:-6]
        _ = fit_scaler_on_files(
            f_train, loader_fn, CHANNELS_24, causal=config["causal_mode"]
        )

        q_tr_dfs, q_tr_ys = [], []
        for f in f_train:
            qd, yf = extract_quantum100_frames(
                loader_fn(f), Q=config["Q"], causal=config["causal_mode"]
            )
            q_tr_dfs.append(qd)
            q_tr_ys.append(yf)
        x_ftr = pd.concat(q_tr_dfs, ignore_index=True)
        y_ftr = np.concatenate(q_tr_ys)
        fold_lgb = lgb.LGBMClassifier(
            n_estimators=200,
            learning_rate=0.06,
            random_state=config["random_seed"] + fold_id,
            verbose=-1,
            n_jobs=4,
        ).fit(x_ftr.values, y_ftr)
        exp = shap.TreeExplainer(fold_lgb)
        sv = exp.shap_values(x_ftr.iloc[:400])
        mean_abs = (
            np.mean([np.abs(s) for s in sv], axis=0)
            if isinstance(sv, list)
            else np.mean(np.abs(sv), axis=2)
        )
        top_feats = [x_ftr.columns[i] for i in np.argsort(np.mean(mean_abs, axis=0))[-6:]]
        fold_metrics.append(
            {
                "fold": fold_id,
                "n_train": len(f_train),
                "n_val": len(f_val),
                "n_test": len(f_test),
                "top6_shap_in_fold": top_feats,
            }
        )
        print(
            f"  [Nested Fold {fold_id}/5] Train={len(f_train)} | Val={len(f_val)} | "
            f"Test={len(f_test)} | Top SHAP: {top_feats[:3]}"
        )
    return pd.DataFrame(fold_metrics)


def export_reproducibility_artifacts(
    df_benchmark,
    df_fair_baselines,
    df_ablations,
    df_wilcoxon,
    test_file_dfs,
    preds_ens_all,
    file_trues,
    ens_preds_list,
    config,
):
    """Write summary CSV tables, bootstrap CI JSON, and full row-level predictions CSV."""
    out_dir = config["artifacts_dir"]
    boot_stats = file_level_bootstrap_ci(
        file_trues, ens_preds_list, n_boot=1000, seed=config["random_seed"]
    )
    qd_file_accs = np.array(
        [accuracy_score(yt, yp) * 100.0 for yt, yp in zip(file_trues, ens_preds_list)]
    )
    with open(os.path.join(out_dir, "bootstrap_ci.json"), "w", encoding="utf-8") as fb:
        json.dump(
            {
                "boot_stats": boot_stats,
                "per_file_acc_pct": {
                    test_file_dfs[i][0]: round(float(qd_file_accs[i]), 4)
                    for i in range(len(test_file_dfs))
                },
            },
            fb,
            indent=2,
        )

    df_benchmark.to_csv(os.path.join(out_dir, "table_main_benchmark.csv"), index=False)
    df_fair_baselines.to_csv(
        os.path.join(out_dir, "table_equal_structure_baselines.csv"), index=False
    )
    df_ablations.to_csv(os.path.join(out_dir, "table_controlled_ablations.csv"), index=False)
    df_wilcoxon.to_csv(os.path.join(out_dir, "table_wilcoxon_holm.csv"), index=False)

    eval_records = []
    offset = 0
    for file_id, df_f in test_file_dfs:
        n_f = len(df_f)
        p_slice = preds_ens_all[offset : offset + n_f]
        offset += n_f
        t_vals = df_f["time"].values if "time" in df_f.columns else np.arange(n_f)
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
    print(f"Exported artifacts to '{out_dir}/' ({len(eval_df):,} prediction rows).")
    return boot_stats


def evaluate_confirmatory_outer_pool(
    all_files,
    train_files,
    val_files,
    eval_test_files,
    arch_a,
    arch_b,
    arch_c,
    arch_d,
    best_pen,
    loader_fn,
    global_scaler,
    q100_scaler,
    device,
    config,
    n_core_ch=18,
):
    """Evaluate frozen QD-HybNet ensemble once on the 6 held-out confirmatory outer-pool files."""
    used_set = set(train_files) | set(val_files) | set(eval_test_files)
    outer_files = [f for f in all_files if f not in used_set]
    print(
        f"Confirmatory Outer-Pool Files ({len(outer_files)}): "
        f"{[os.path.basename(f) for f in outer_files]}"
    )

    outer_y_true, outer_pred_ens, outer_file_rows = [], [], []
    for f in outer_files:
        fid = os.path.splitext(os.path.basename(f))[0]
        df_raw = loader_fn(f)
        df_f = extract_telemetry_features(
            df_raw, include_tabular_extras=False, causal=config["causal_mode"]
        )
        y_f = df_f["label"].values.astype(np.int64)
        q_df, _ = extract_quantum100_frames(
            df_raw, Q=config["Q"], causal=config["causal_mode"]
        )

        pf_a, _ = predict_clock_aligned_q100(
            arch_a["model"],
            df_f,
            global_scaler,
            device,
            align_stride=400,
            head_weights=(0.62, 0.38),
            use_shift_tta=True,
            n_core_ch=n_core_ch,
        )
        pf_b, _ = predict_clock_aligned_q100(
            arch_b["model"],
            df_f,
            global_scaler,
            device,
            align_stride=100,
            head_weights=(0.60, 0.40),
            use_shift_tta=False,
            n_core_ch=n_core_ch,
        )
        pf_c = predict_arch_c_frames(
            q_df,
            arch_c["dl_model"],
            q100_scaler,
            arch_c["q100_lgb"],
            arch_c["q100_cat"],
            device,
            use_gbdt=True,
        )
        pr_d, _, _ = predict_file_full_trace_super(
            df_f, arch_d["model"], global_scaler, device, use_tta=True
        )
        pf_d = pool_row_probs_to_quantum100(pr_d, Q=config["Q"])

        pf_ens = fuse_4_backbones(
            pf_a,
            pf_b,
            pf_c,
            pf_d,
            weights=config["ensemble_weights_4"],
            alpha=config["pooling_mix_alpha"],
        )
        _, rp_ens = viterbi_quantum100_decode(
            pf_ens,
            min_frames=config["D_min"],
            trans_penalty=best_pen,
            smooth_sigma=0.0,
            Q=config["Q"],
            target_len=len(df_f),
        )

        acc_f = accuracy_score(y_f, rp_ens) * 100.0
        f1_f = f1_score(y_f, rp_ens, average="macro") * 100.0
        outer_y_true.append(y_f)
        outer_pred_ens.append(rp_ens)
        outer_file_rows.append(
            {
                "file": fid,
                "rows": len(df_f),
                "accuracy_pct": round(acc_f, 4),
                "macro_f1_pct": round(f1_f, 4),
            }
        )
        print(f"  [{fid}] rows={len(df_f):,} | Acc={acc_f:.2f}% | MacroF1={f1_f:.2f}%")

    y_all = np.concatenate(outer_y_true)
    p_all = np.concatenate(outer_pred_ens)
    outer_seg = compute_segmentation_metrics(y_all, p_all, Q=config["Q"])
    print("=" * 80)
    print(
        f"FROZEN 6-FILE OUTER POOL ({len(y_all):,} rows) -> Acc={accuracy_score(y_all, p_all)*100:.2f}% | "
        f"MacroF1={f1_score(y_all, p_all, average='macro')*100:.2f}% | "
        f"SegF1={outer_seg['Segment F1 (%)']:.2f}% | BndF1={outer_seg['Boundary F1 (%)']:.2f}%"
    )
    print("=" * 80)

    out_dir = config["artifacts_dir"]
    pd.DataFrame(outer_file_rows).to_csv(
        os.path.join(out_dir, "outer_pool_6files_metrics.csv"), index=False
    )
    with open(os.path.join(out_dir, "outer_pool_summary.json"), "w", encoding="utf-8") as fo:
        json.dump(
            {
                "rows": int(len(y_all)),
                "pooled_accuracy_pct": round(
                    float(accuracy_score(y_all, p_all) * 100.0), 4
                ),
                "pooled_macro_f1_pct": round(
                    float(f1_score(y_all, p_all, average="macro") * 100.0), 4
                ),
                "mean_file_accuracy_pct": round(
                    float(np.mean([r["accuracy_pct"] for r in outer_file_rows])), 4
                ),
                "mean_file_macro_f1_pct": round(
                    float(np.mean([r["macro_f1_pct"] for r in outer_file_rows])), 4
                ),
                "segmentation": outer_seg,
                "files": outer_file_rows,
            },
            fo,
            indent=2,
        )
    return outer_file_rows, outer_seg
