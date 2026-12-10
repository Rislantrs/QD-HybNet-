"""Configuration, reproducibility seeding, data ingestion, and structural auditing."""

import glob
import json
import os
import random
import zipfile

import numpy as np
import pandas as pd
import torch


DEFAULT_CONFIG = {
    "primary_data_path": "/kaggle/input/datasets/mrislantristansyah/jaringan/Train_data",
    "random_seed": 42,
    "multi_seeds": [42, 1024, 2026],
    "num_classes": 12,
    "Q": 100,
    "D_min": 3,
    "causal_mode": False,
    "viterbi_smooth_sigma": 0.0,
    "ensemble_weights_4": (0.38, 0.23, 0.20, 0.19),
    "pooling_mix_alpha": 0.55,
    "run_multi_seed": False,
    "run_nested_5fold": True,
    "artifacts_dir": "./reproducibility_artifacts",
}


def seed_everything(seed=42):
    """Set deterministic RNG seeds for Python, NumPy, and PyTorch."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device():
    """Return the active compute device and log hardware summary."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"PyTorch Device : {device}")
    if torch.cuda.is_available():
        print(f"GPU Hardware   : {torch.cuda.get_device_name(0)}")
    print(f"CPU Cores      : {os.cpu_count()}")
    return device


def locate_and_sanitize_data(primary_path=DEFAULT_CONFIG["primary_data_path"]):
    """Locate training CSV files on disk or inside a ZIP archive, ignoring macOS metadata."""
    if os.path.exists(primary_path):
        raw_files = glob.glob(os.path.join(primary_path, "*.csv")) + glob.glob(
            os.path.join(primary_path, "**", "*.csv"), recursive=True
        )
        candidates = sorted(
            {
                f
                for f in raw_files
                if not os.path.basename(f).startswith("._") and "__MACOSX" not in f
            }
        )
        if candidates:
            print(f"Sanitized {len(candidates)} CSV files from Primary Path.")
            return "dir", candidates, None

    raw_files = glob.glob("/kaggle/input/**/Train*.csv", recursive=True)
    candidates = sorted(
        {
            f
            for f in raw_files
            if not os.path.basename(f).startswith("._") and "__MACOSX" not in f
        }
    )
    if candidates:
        print(f"Sanitized {len(candidates)} CSV files via Kaggle input scan.")
        return "dir", candidates, None

    for search_dir in ["/kaggle/input", ".", "..", "../01_Data", "/content"]:
        if os.path.exists(search_dir):
            zips = glob.glob(
                os.path.join(search_dir, "**", "*Train*.zip"), recursive=True
            ) + glob.glob(os.path.join(search_dir, "*Train*.zip"))
            if zips:
                zip_path = zips[0]
                with zipfile.ZipFile(zip_path) as zf:
                    files = sorted(
                        f
                        for f in zf.namelist()
                        if f.endswith(".csv")
                        and ("Train" in f or "train" in f)
                        and not os.path.basename(f).startswith("._")
                        and "__MACOSX" not in f
                    )
                print(f"Sanitized {len(files)} CSV files inside Zip Archive: {zip_path}")
                return "zip", files, zip_path

    print(
        "WARNING: Dataset not found on disk. Initializing synthetic fallback benchmark for verification."
    )
    return "synthetic", [f"Train{i:02d}.csv" for i in range(78)], None


def _generate_synthetic_trace(file_entry, seed=42):
    """Create a deterministic synthetic trace preserving Q=100, D_min=3, and 3-regime physics."""
    idx = int("".join(filter(str.isdigit, os.path.basename(file_entry))) or 0)
    rng = np.random.RandomState(seed + idx)
    n_frames = rng.randint(110, 140)
    labels = []
    while len(labels) < n_frames:
        dur = rng.randint(3, 18)
        cls = rng.randint(0, 12)
        labels.extend([cls] * dur)
    labels = np.array(labels[:n_frames])
    y_rows = np.repeat(labels, 100)
    n = len(y_rows)
    regime = y_rows // 4
    load = y_rows % 4
    base_in = (250000 + load * 120000 + regime * 40000).astype(np.float32)
    vin = rng.poisson(base_in).astype(np.float32)
    zero_prob = np.where(
        regime == 1, 0.0, np.where(regime == 0, 0.35 - 0.08 * load, 0.55 - 0.11 * load)
    )
    vin[rng.rand(n) < zero_prob] = 0.0
    vout = (
        np.minimum(vin + rng.normal(0, 15000, n), 650000)
        .clip(min=0)
        .astype(np.float32)
    )
    q = np.maximum(
        0,
        np.cumsum(vin - vout) * 0.05 + rng.exponential(5000 + load * 4000, n),
    ).astype(np.float32)
    return pd.DataFrame(
        {
            "time": np.arange(n),
            "portPktIn": vin,
            "portPktOut": vout,
            "qSize": q,
            "label": y_rows,
        }
    )


def load_csv_dataframe(file_entry, data_mode="dir", zip_ref_path=None, seed=42):
    """Load one telemetry trace from disk, ZIP archive, or synthetic generator."""
    if data_mode == "dir":
        return pd.read_csv(file_entry)
    if data_mode == "zip":
        with zipfile.ZipFile(zip_ref_path) as zf:
            return pd.read_csv(zf.open(file_entry))
    return _generate_synthetic_trace(file_entry, seed=seed)


def audit_dataset_statistics(
    file_list, data_mode="dir", zip_ref_path=None, seed=42, num_classes=12
):
    """Compute segment duration bounds, Q=100 boundary alignment, and 3-regime telemetry statistics."""
    total_rows = 0
    block_lengths = []
    q_aligned_transitions = 0
    total_transitions = 0
    class_counts = np.zeros(num_classes, dtype=np.int64)
    regime_stats = {c: {"zin": [], "dvin": []} for c in range(num_classes)}

    for file_entry in file_list:
        df = load_csv_dataframe(
            file_entry, data_mode=data_mode, zip_ref_path=zip_ref_path, seed=seed
        )
        y = df["label"].values.astype(np.int64)
        vin = np.maximum(0, df["portPktIn"].values.astype(np.float64))
        total_rows += len(y)
        vals, counts = np.unique(y, return_counts=True)
        class_counts[vals] += counts

        change_idx = np.where(y[1:] != y[:-1])[0] + 1
        total_transitions += len(change_idx)
        q_aligned_transitions += np.sum((change_idx % 100) == 0)

        boundaries = np.concatenate([[0], change_idx, [len(y)]])
        block_lengths.extend(np.diff(boundaries).tolist())

        for cls_id in vals:
            mask = y == cls_id
            regime_stats[cls_id]["zin"].append(np.mean(vin[mask] == 0))
            regime_stats[cls_id]["dvin"].append(np.mean(np.abs(np.diff(vin[mask]))))

    block_lengths_arr = np.array(block_lengths)
    summary = {
        "num_files": len(file_list),
        "total_rows": int(total_rows),
        "num_blocks": int(len(block_lengths_arr)),
        "min_block_len": int(block_lengths_arr.min()),
        "mean_block_len": round(float(block_lengths_arr.mean()), 2),
        "median_block_len": round(float(np.median(block_lengths_arr)), 2),
        "max_block_len": int(block_lengths_arr.max()),
        "pct_blocks_lt_300": round(float(np.mean(block_lengths_arr < 300) * 100), 4),
        "pct_q100_aligned": round(
            float(q_aligned_transitions / max(1, total_transitions) * 100), 4
        ),
    }
    print("=== EXACT DATASET STRUCTURAL AUDIT ===")
    for key, val in summary.items():
        print(f"  {key:22s}: {val}")
    return summary, block_lengths_arr, regime_stats


def create_file_partitions(all_files, seed=42):
    """Split complete trace files before windowing into train (56), val (6), and hold-out (10)."""
    rng = random.Random(seed)
    shuffled = all_files.copy()
    rng.shuffle(shuffled)
    n_split = max(2, int(len(shuffled) * 0.8))
    train_pool = sorted(shuffled[:n_split])
    test_pool = sorted(shuffled[n_split:])
    val_files = train_pool[-6:] if len(train_pool) > 10 else train_pool[-1:]
    train_files = train_pool[:-6] if len(train_pool) > 10 else train_pool[:-1]
    holdout_files = test_pool[:10]
    return train_files, val_files, holdout_files


def save_split_manifest(artifacts_dir, seed, train_files, val_files, holdout_files):
    """Persist file-level split membership to JSON for reproducibility."""
    os.makedirs(artifacts_dir, exist_ok=True)
    manifest = {
        "seed": seed,
        "train_files": [os.path.basename(f) for f in train_files],
        "val_files": [os.path.basename(f) for f in val_files],
        "holdout_test_files": [os.path.basename(f) for f in holdout_files],
    }
    out_path = os.path.join(artifacts_dir, "split_manifest.json")
    with open(out_path, "w", encoding="utf-8") as fp:
        json.dump(manifest, fp, indent=2)
    return out_path
