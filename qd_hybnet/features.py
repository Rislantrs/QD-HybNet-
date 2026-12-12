"""Multi-resolution telemetry feature extraction (18-Ch, 24-Ch, 64D tabular, 116D Q100)."""

import json
import os

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset


CORE_18_CHANNELS = [
    "vin_lin",
    "vout_lin",
    "q_lin",
    "log_vin",
    "log_vout",
    "log_q",
    "drift",
    "delta_q",
    "loss_proxy",
    "is_z_in",
    "is_z_q",
    "abs_dvin",
    "vin_mean_120",
    "rough_in_120",
    "vin_mean_600",
    "vin_std_600",
    "z_in_rate_600",
    "rough_in_600",
]

SHAP_EXTRA_6_CHANNELS = [
    "z_q_rate_600",
    "z_in_rate_1200",
    "z_q_rate_1200",
    "zq_sw_rate_200",
    "q_std_600",
    "act_vin_mean_600",
]

CHANNELS_24 = CORE_18_CHANNELS + SHAP_EXTRA_6_CHANNELS

CDAS_EXTRA_12_CHANNELS = SHAP_EXTRA_6_CHANNELS + [
    "vin_tsz",
    "q_tsz",
    "vin_mean_1800",
    "vin_mc_rate_200",
    "q_max_600",
    "loss_rate_600",
]

CDAS_30_CHANNELS = CORE_18_CHANNELS + CDAS_EXTRA_12_CHANNELS


def _time_since_zero_causal(is_zero_bool):
    """Return log1p steps elapsed since most recent zero entry (strictly causal <= t)."""
    arr = np.asarray(is_zero_bool, dtype=bool)
    idx = np.arange(len(arr), dtype=np.int32)
    last_zero = np.maximum.accumulate(np.where(arr, idx, -1))
    return np.log1p((idx - last_zero).astype(np.float32))


def extract_telemetry_features(
    df, include_tabular_extras=True, causal=False, include_cdas_extras=False
):
    """Extract row-level queue-physics and rolling descriptors (18/24/30-Ch or 64D tabular)."""
    df_out = df.copy()
    col_map = {}
    for col in df_out.columns:
        cl = col.lower().strip()
        if "pktin" in cl or "vin" in cl:
            col_map[col] = "portPktIn"
        elif "pktout" in cl or "vout" in cl:
            col_map[col] = "portPktOut"
        elif "qsize" in cl or "queue" in cl:
            col_map[col] = "qSize"
        elif "time" in cl or "step" in cl:
            col_map[col] = "time"
        elif "label" in cl or "scenario" in cl or "target" in cl:
            col_map[col] = "label"
    df_out = df_out.rename(columns=col_map)

    use_center = not causal
    raw_vin = np.maximum(0, df_out["portPktIn"].fillna(0).astype(np.float32))
    raw_vout = np.maximum(0, df_out["portPktOut"].fillna(0).astype(np.float32))
    raw_q = np.maximum(0, df_out["qSize"].fillna(0).astype(np.float32))

    df_out["vin_lin"] = raw_vin / 1e6
    df_out["vout_lin"] = raw_vout / 1e6
    df_out["q_lin"] = raw_q / 1e6
    df_out["log_vin"] = np.log1p(raw_vin)
    df_out["log_vout"] = np.log1p(raw_vout)
    df_out["log_q"] = np.log1p(raw_q)

    df_out["drift"] = df_out["log_vin"] - df_out["log_vout"]
    df_out["net_flow_lin"] = df_out["vin_lin"] - df_out["vout_lin"]
    df_out["flow_ratio"] = df_out["log_vin"] / (df_out["log_vout"] + 1e-4)
    df_out["total_traffic"] = df_out["log_vin"] + df_out["log_vout"]
    df_out["delta_q"] = df_out["log_q"].diff().fillna(0)
    df_out["dq_lin"] = df_out["q_lin"].diff().fillna(0)
    df_out["accel_q"] = df_out["delta_q"].diff().fillna(0)
    df_out["loss_proxy"] = np.maximum(0, df_out["drift"] - df_out["delta_q"])

    df_out["is_z_in"] = (raw_vin == 0).astype(np.float32)
    df_out["is_z_q"] = (raw_q == 0).astype(np.float32)
    df_out["abs_dvin"] = df_out["vin_lin"].diff().abs().fillna(0)
    df_out["abs_dvout"] = df_out["vout_lin"].diff().abs().fillna(0)

    df_out["vin_mean_120"] = (
        df_out["vin_lin"].rolling(120, min_periods=1, center=use_center).mean()
    )
    df_out["rough_in_120"] = (
        df_out["abs_dvin"].rolling(120, min_periods=1, center=use_center).mean()
    )
    df_out["vin_mean_600"] = (
        df_out["vin_lin"].rolling(600, min_periods=1, center=use_center).mean()
    )
    df_out["vin_std_600"] = (
        df_out["vin_lin"].rolling(600, min_periods=1, center=use_center).std().fillna(0)
    )
    df_out["z_in_rate_600"] = (
        df_out["is_z_in"].rolling(600, min_periods=1, center=use_center).mean()
    )
    df_out["rough_in_600"] = (
        df_out["abs_dvin"].rolling(600, min_periods=1, center=use_center).mean()
    )

    df_out["z_q_rate_600"] = (
        df_out["is_z_q"].rolling(600, min_periods=1, center=use_center).mean()
    )
    df_out["z_in_rate_1200"] = (
        df_out["is_z_in"].rolling(1200, min_periods=1, center=use_center).mean()
    )
    df_out["z_q_rate_1200"] = (
        df_out["is_z_q"].rolling(1200, min_periods=1, center=use_center).mean()
    )
    zq_sw_s = (df_out["is_z_q"].diff().fillna(0).abs() > 0).astype(np.float32)
    df_out["zq_sw_rate_200"] = (
        zq_sw_s.rolling(200, min_periods=1, center=use_center).mean()
    )
    df_out["q_std_600"] = (
        df_out["log_q"].rolling(600, min_periods=1, center=use_center).std().fillna(0)
    )
    act_cnt_600 = (
        (1.0 - df_out["is_z_in"])
        .rolling(600, min_periods=1, center=use_center)
        .sum()
        .clip(lower=1.0)
    )
    df_out["act_vin_mean_600"] = (
        df_out["vin_lin"].rolling(600, min_periods=1, center=use_center).sum()
        / act_cnt_600
    )

    if include_cdas_extras:
        df_out["vin_tsz"] = _time_since_zero_causal(raw_vin == 0)
        df_out["q_tsz"] = _time_since_zero_causal(raw_q == 0)
        df_out["vin_mean_1800"] = (
            df_out["vin_lin"].rolling(1800, min_periods=1, center=use_center).mean()
        )
        above_mean = (df_out["vin_lin"] > df_out["vin_mean_120"]).astype(np.float32)
        mc_sw = (above_mean.diff().fillna(0).abs() > 0).astype(np.float32)
        df_out["vin_mc_rate_200"] = (
            mc_sw.rolling(200, min_periods=1, center=use_center).mean()
        )
        df_out["q_max_600"] = (
            df_out["log_q"].rolling(600, min_periods=1, center=use_center).max()
        )
        df_out["loss_rate_600"] = (
            df_out["loss_proxy"].rolling(600, min_periods=1, center=use_center).mean()
        )

    if include_tabular_extras:
        for win in [30, 120, 300, 600]:
            df_out[f"vin_lmean_{win}"] = (
                df_out["vin_lin"].rolling(win, min_periods=1, center=use_center).mean()
            )
            df_out[f"vin_lstd_{win}"] = (
                df_out["vin_lin"]
                .rolling(win, min_periods=1, center=use_center)
                .std()
                .fillna(0)
            )
            df_out[f"z_in_rate_{win}"] = (
                df_out["is_z_in"].rolling(win, min_periods=1, center=use_center).mean()
            )
            df_out[f"z_q_rate_{win}"] = (
                df_out["is_z_q"].rolling(win, min_periods=1, center=use_center).mean()
            )
            df_out[f"rough_in_{win}"] = (
                df_out["abs_dvin"].rolling(win, min_periods=1, center=use_center).mean()
            )
            df_out[f"q_lmean_{win}"] = (
                df_out["log_q"].rolling(win, min_periods=1, center=use_center).mean()
            )
            df_out[f"q_lmax_{win}"] = (
                df_out["log_q"].rolling(win, min_periods=1, center=use_center).max()
            )

        for lag in [1, 3, 10, 30, 60]:
            df_out[f"vin_lag_{lag}"] = df_out["vin_lin"].shift(lag).fillna(0)
            df_out[f"q_lag_{lag}"] = df_out["log_q"].shift(lag).fillna(0)

    return df_out


def extract_quantum100_frames(df, Q=100, causal=False):
    """Aggregate a trace of N steps into M = N // Q frames with 116 spectral and distributional features."""
    n_frames = len(df) // Q
    cut = n_frames * Q
    use_center = not causal

    raw_vin = np.maximum(0, df["portPktIn"].values[:cut].astype(np.float32))
    raw_vout = np.maximum(0, df["portPktOut"].values[:cut].astype(np.float32))
    raw_q = np.maximum(0, df["qSize"].values[:cut].astype(np.float32))

    vin = (raw_vin / 1e6).reshape(n_frames, Q)
    vout = (raw_vout / 1e6).reshape(n_frames, Q)
    q = (raw_q / 1e6).reshape(n_frames, Q)

    lvin = np.log1p(raw_vin).reshape(n_frames, Q)
    lvout = np.log1p(raw_vout).reshape(n_frames, Q)
    lq = np.log1p(raw_q).reshape(n_frames, Q)

    dvin = np.abs(np.diff(vin, axis=1))
    dvout = np.abs(np.diff(vout, axis=1))
    dq = np.diff(q, axis=1)

    zin_mask = raw_vin.reshape(n_frames, Q) == 0
    zq_mask = raw_q.reshape(n_frames, Q) == 0

    f_dict = {
        "vin_mean": vin.mean(axis=1),
        "vin_std": vin.std(axis=1),
        "vin_max": vin.max(axis=1),
        "vin_min": vin.min(axis=1),
        "vin_q10": np.percentile(vin, 10, axis=1),
        "vin_q25": np.percentile(vin, 25, axis=1),
        "vin_q50": np.percentile(vin, 50, axis=1),
        "vin_q75": np.percentile(vin, 75, axis=1),
        "vin_q90": np.percentile(vin, 90, axis=1),
        "vout_mean": vout.mean(axis=1),
        "vout_std": vout.std(axis=1),
        "vout_max": vout.max(axis=1),
        "q_mean": q.mean(axis=1),
        "q_std": q.std(axis=1),
        "q_max": q.max(axis=1),
        "q_q50": np.percentile(q, 50, axis=1),
        "q_q90": np.percentile(q, 90, axis=1),
        "lvin_mean": lvin.mean(axis=1),
        "lvin_std": lvin.std(axis=1),
        "lvout_mean": lvout.mean(axis=1),
        "lq_mean": lq.mean(axis=1),
        "lq_std": lq.std(axis=1),
        "lq_max": lq.max(axis=1),
        "z_in_rate": zin_mask.mean(axis=1).astype(np.float32),
        "z_in_any": (zin_mask.sum(axis=1) > 0).astype(np.float32),
        "z_q_rate": zq_mask.mean(axis=1).astype(np.float32),
        "dvin_mean": dvin.mean(axis=1),
        "dvin_std": dvin.std(axis=1),
        "dvin_max": dvin.max(axis=1),
        "dvin_q50": np.percentile(dvin, 50, axis=1),
        "dvout_mean": dvout.mean(axis=1),
        "dq_abs_mean": np.abs(dq).mean(axis=1),
        "q_net_change": q[:, -1] - q[:, 0],
        "net_flow": (vin - vout).mean(axis=1),
        "cv_vin": vin.std(axis=1) / (vin.mean(axis=1) + 1e-4),
        "rough_ratio": dvin.mean(axis=1) / (vin.mean(axis=1) + 1e-4),
    }

    vin_centered = vin - vin.mean(axis=1, keepdims=True)
    fft_pow = np.abs(np.fft.rfft(vin_centered, axis=1)) ** 2
    fft_sum = fft_pow.sum(axis=1) + 1e-6
    f_dict["fft_low"] = fft_pow[:, 1:6].sum(axis=1) / fft_sum
    f_dict["fft_mid"] = fft_pow[:, 6:20].sum(axis=1) / fft_sum
    f_dict["fft_high"] = fft_pow[:, 20:].sum(axis=1) / fft_sum
    f_dict["fft_peak_freq"] = (
        np.argmax(fft_pow[:, 1:], axis=1).astype(np.float32) / max(1.0, (Q / 2.0))
    )

    vin_var = (vin_centered**2).mean(axis=1) + 1e-6
    for ac_lag in [1, 2, 5, 10]:
        f_dict[f"vin_ac_{ac_lag}"] = (
            vin_centered[:, :-ac_lag] * vin_centered[:, ac_lag:]
        ).mean(axis=1) / vin_var
    q_centered = q - q.mean(axis=1, keepdims=True)
    f_dict["vin_q_corr"] = (vin_centered * q_centered).mean(axis=1) / np.sqrt(
        vin_var * ((q_centered**2).mean(axis=1) + 1e-6)
    )
    f_dict["zin_switches"] = (
        (np.diff(zin_mask.astype(np.int8), axis=1) != 0)
        .mean(axis=1)
        .astype(np.float32)
    )
    f_dict["zq_switches"] = (
        (np.diff(zq_mask.astype(np.int8), axis=1) != 0)
        .mean(axis=1)
        .astype(np.float32)
    )

    active_in_cnt = np.maximum(1.0, (~zin_mask).sum(axis=1).astype(np.float32))
    active_q_cnt = np.maximum(1.0, (~zq_mask).sum(axis=1).astype(np.float32))
    act_vin_mean = (vin * (~zin_mask)).sum(axis=1) / active_in_cnt
    act_vin_sq = ((vin**2) * (~zin_mask)).sum(axis=1) / active_in_cnt
    f_dict["active_vin_mean"] = act_vin_mean
    f_dict["active_vin_std"] = np.sqrt(np.maximum(0.0, act_vin_sq - act_vin_mean**2))
    f_dict["active_q_mean"] = (q * (~zq_mask)).sum(axis=1) / active_q_cnt
    f_dict["cons_residual"] = np.abs(dq - (vin[:, 1:] - vout[:, 1:])).mean(axis=1)
    f_dict["active_cv_vin"] = f_dict["active_vin_std"] / (act_vin_mean + 1e-4)

    q_df = pd.DataFrame(f_dict)
    core_cols = [
        "vin_mean",
        "vin_std",
        "z_in_rate",
        "z_q_rate",
        "dvin_mean",
        "lq_mean",
        "q_max",
        "rough_ratio",
    ]
    for win in [3, 6, 12, 24]:
        for col in core_cols:
            q_df[f"{col}_rm{win}"] = (
                q_df[col].rolling(win, min_periods=1, center=use_center).mean()
            )
            if win in [6, 12]:
                q_df[f"{col}_rs{win}"] = (
                    q_df[col]
                    .rolling(win, min_periods=1, center=use_center)
                    .std()
                    .fillna(0)
                )

    shifts = [1, 2, 3, 4] if causal else [-2, -1, 1, 2]
    for shift_f in shifts:
        for col in ["vin_mean", "z_in_rate", "dvin_mean", "lq_mean"]:
            q_df[f"{col}_diff{shift_f}"] = (
                q_df[col] - q_df[col].shift(shift_f).bfill().ffill()
            )

    y_frames = (
        df["label"].values[:cut:Q].astype(np.int64) if "label" in df.columns else None
    )
    return q_df.fillna(0).astype(np.float32), y_frames


def fit_scaler_on_files(train_files, loader_fn, channels=CHANNELS_24, causal=False):
    """Fit StandardScaler exclusively on subsampled training trace files."""
    scaler = StandardScaler()
    samples = []
    for file_entry in train_files:
        df_tmp = extract_telemetry_features(
            loader_fn(file_entry), include_tabular_extras=False, causal=causal
        )
        step = max(1, len(df_tmp) // 5000)
        samples.append(df_tmp[channels].iloc[::step].values)
    scaler.fit(np.vstack(samples))
    return scaler


def build_tabular_dataset(file_list, loader_fn, samples_per_file=4500, causal=False):
    """Build subsampled 64D tabular feature DataFrame from a list of trace files."""
    dfs = []
    for file_entry in file_list:
        feat_df = extract_telemetry_features(
            loader_fn(file_entry), include_tabular_extras=True, causal=causal
        )
        step = max(1, len(feat_df) // samples_per_file)
        dfs.append(feat_df.iloc[::step].copy())
    return pd.concat(dfs, ignore_index=True)


def prepare_partition_datasets(
    train_files, val_files, test_files, loader_fn, global_scaler, Q=100, causal=False
):
    """Extract row-level, frame-level, and tensor datasets across train, val, and test files."""
    q100_train, q100_val, q100_test = [], [], []
    train_tensors, val_tensors = [], []

    for f in train_files:
        raw_df = loader_fn(f)
        q100_train.append(extract_quantum100_frames(raw_df, Q=Q, causal=causal))
        w_df = extract_telemetry_features(
            raw_df, include_tabular_extras=False, causal=causal
        )
        x_m = (
            global_scaler.transform(w_df[CHANNELS_24].fillna(0).values)
            .T.astype(np.float32)
        )
        train_tensors.append((x_m, w_df["label"].values.astype(np.int64)))

    for f in val_files:
        raw_df = loader_fn(f)
        q100_val.append(extract_quantum100_frames(raw_df, Q=Q, causal=causal))
        w_df = extract_telemetry_features(
            raw_df, include_tabular_extras=False, causal=causal
        )
        x_m = (
            global_scaler.transform(w_df[CHANNELS_24].fillna(0).values)
            .T.astype(np.float32)
        )
        val_tensors.append((x_m, w_df["label"].values.astype(np.int64)))

    test_file_dfs, y_test_list = [], []
    for f in test_files:
        raw_df = loader_fn(f)
        q100_test.append(extract_quantum100_frames(raw_df, Q=Q, causal=causal))
        df_feat = extract_telemetry_features(
            raw_df, include_tabular_extras=True, causal=causal
        )
        test_file_dfs.append((os.path.basename(f).replace(".csv", ""), df_feat))
        y_test_list.append(df_feat["label"].values.astype(np.int64))

    return {
        "q100_train": q100_train,
        "q100_val": q100_val,
        "q100_test": q100_test,
        "train_tensors": train_tensors,
        "val_tensors": val_tensors,
        "test_file_dfs": test_file_dfs,
        "unified_y_test": np.concatenate(y_test_list),
    }


def verify_train_only_shap(
    X_q100_tr, y_q100_tr, q100_cols, q100_scaler, artifacts_dir, seed=42
):
    """Verify top TreeSHAP frame features strictly on the training split and write JSON log."""
    clf = lgb.LGBMClassifier(
        n_estimators=120,
        learning_rate=0.06,
        num_leaves=31,
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )
    step = max(1, len(X_q100_tr) // 15000)
    clf.fit(q100_scaler.transform(X_q100_tr[::step]), y_q100_tr[::step])
    explainer = shap.TreeExplainer(clf)
    sample_x = pd.DataFrame(
        q100_scaler.transform(X_q100_tr[:: max(1, len(X_q100_tr) // 600)]),
        columns=q100_cols,
    )
    sv = explainer.shap_values(sample_x)
    if isinstance(sv, list):
        imp = np.mean([np.abs(v) for v in sv], axis=0).mean(axis=0)
    elif isinstance(sv, np.ndarray) and sv.ndim == 3:
        imp = np.mean(np.abs(sv), axis=(0, 2))
    else:
        imp = np.mean(np.abs(sv), axis=0)
    top15 = sorted(zip(q100_cols, imp), key=lambda x: -x[1])[:15]
    out_path = os.path.join(artifacts_dir, "train_only_shap_check.json")
    with open(out_path, "w", encoding="utf-8") as fp:
        json.dump(
            {"top15_train_only": [(k, round(float(v), 4)) for k, v in top15]},
            fp,
            indent=2,
        )
    print(
        "Train-Only TreeSHAP Top-5:",
        [(k, round(float(v), 3)) for k, v in top15[:5]],
    )
    return top15


class CachedSegmentDataset(Dataset):
    """Windowed PyTorch Dataset over pre-standardized full-trace tensors."""

    def __init__(
        self, trace_list, seq_len=1024, stride=768, n_channels=18, channels_first=True
    ):
        self.samples = []
        for t_idx, (x_m, _) in enumerate(trace_list):
            for st in range(0, x_m.shape[1] - seq_len + 1, stride):
                self.samples.append((t_idx, st))
        self.traces = trace_list
        self.seq_len = seq_len
        self.n_channels = n_channels
        self.channels_first = channels_first

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        t_idx, st = self.samples[idx]
        x_m, y_v = self.traces[t_idx]
        chunk = x_m[: self.n_channels, st : st + self.seq_len]
        if not self.channels_first:
            chunk = chunk.T
        return torch.tensor(chunk), torch.tensor(y_v[st : st + self.seq_len])
