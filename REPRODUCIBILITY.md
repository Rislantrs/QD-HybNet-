# Reproducibility and Evaluation Guide

This repository provides the full training notebook (`qd_hybnet_experiment.ipynb`), dataset/prediction audit utility (`audit_artifacts.py`), dependency-free evaluation helpers (`experiment_tools.py`), unit tests (`test_experiment_tools.py`), and exported benchmark summaries for **QD-HybNet**.

- **Repository:** https://github.com/Rislantrs/QD-HybNet-
- **Dataset (ITU AI/ML in 5G Challenge):** https://zindi.world/competitions/network-traffic-scenario-prediction-challenge

## 1. Unit Tests

The core post-processing, segmentation metric, bootstrap confidence interval, and Holm-Bonferroni helpers in `experiment_tools.py` depend only on the Python standard library (SciPy is only imported when calling `paired_wilcoxon`). Run the unit test suite with:

```bash
python -m unittest -v test_experiment_tools.py
```

## 2. Dataset Archive & Prediction Integrity Audit

After downloading `Train_data.zip` and `Test_data.zip` from Zindi, verify archive structure, file-level split integrity (seed `42`: `56` train / `6` validation / `10` hold-out / `6` confirmatory outer-pool files), and saved hold-out row predictions using:

```bash
python audit_artifacts.py \
  --train-zip "data/Train_data.zip" \
  --test-zip "data/Test_data.zip" \
  --predictions "holdout_test_predictions.csv" \
  --seed 42 \
  --output "results/artifact_audit.json"
```

## 3. Experimental Pipeline Notes

- **Partitioning Protocol:** Files are partitioned prior to windowing (`results/split_manifest.json`). The hold-out set comprises `10` traces (`1,267,000` rows, `999` true contiguous segments), while `6` additional traces (`743,000` rows) are held aside for frozen one-shot confirmatory evaluation.
- **Viterbi Calibration:** Neural backbones (`Arch A`, `Arch B`, `Arch D`) and the 4-backbone ensemble share the validation-calibrated penalty $\gamma^* = 1.4$ at $Q = 100$ and $D_{\min} = 3$, whereas the standalone `Arch C` log records $\gamma = 1.9$ (feeding raw frame probabilities to the unified $\gamma^* = 1.4$ ensemble).
- **Segmentation Metrics:** Segment F1 uses one-to-one class-matched matching at $\text{IoU} \ge 0.5$; Boundary F1 uses a $\pm 100$-step ($1$-frame) tolerance; detection delay measures the first correct class transition within $[t_s, \min(t_e, t_s + 5Q))$.
- **Latency Measurement:** End-to-end CPU latency for `Arch B + fixed-lag` includes feature extraction and forward inference (`6.122 ms / 1,000 steps`), whereas Kaggle GPU training/inference timings in `results/table_main_benchmark.csv` reflect single-session measurements without pre-processing overhead.
- **Included vs. Excluded Artifacts:** Benchmark tables (`results/`), bootstrap confidence intervals (`results/bootstrap_ci.json`), train-only TreeSHAP checks (`results/train_only_shap_check.json`), and split manifests (`results/split_manifest.json`) are tracked cleanly; large raw ZIP archives, model `.pt` checkpoints, and full per-row prediction dumps (`holdout_test_predictions.csv`, 22.8 MB) are excluded from Git tracking.
- **Nested 5-Fold Helper:** `run_nested_5fold_cv()` in `qd_hybnet_experiment.ipynb` verifies fold-specific scaler fitting and TreeSHAP feature stability across 5 folds; full 5-fold retraining of all four deep backbones is disabled by default due to compute cost and is not claimed in the manuscript.
