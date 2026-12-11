# QD-HybNet

Official implementation and experimental reproducibility artifacts for **Klasifikasi Skenario Trafik 5G Berbasis Ensembel Multiresolusi dan Viterbi** (*5G Traffic Scenario Classification Using a Multi-Resolution Ensemble and Constrained Viterbi Decoder*).

- **Dataset:** [ITU AI/ML in 5G Challenge — Network Traffic Scenario Prediction (Zindi)](https://zindi.world/competitions/network-traffic-scenario-prediction-challenge)
- **Code Repository:** https://github.com/Rislantrs/QD-HybNet-

## Method Summary

Analysis of the `78` labelled telemetry traces (`9,658,000` rows, `7,748` scenario blocks across `12` traffic scenarios `S0`–`S11`) reveals three structural properties:
1. **Minimum Run Duration:** Every labelled scenario segment lasts at least `L >= 300` time steps (`D_min = 3` frames at `Q = 100`).
2. **Periodic Frame Alignment:** All `7,670` internal scenario transitions occur on exact multiples of `Q = 100` time steps (*Quantum-100*).
3. **Three Physical Regimes:** The `12` classes partition naturally into three `4`-class regimes by zero-arrival sparsity (`z_in`) and arrival variation (`|dv_in|`).

**QD-HybNet** combines four complementary backbones on file-level split traces (`56` train / `6` validation / `10` hold-out / `6` confirmatory outer-pool):
- **Arch A (`Clock-400x-SWA`, weight `0.38`):** 5-stage 1D Res-UNet (`5x5x4x2x2`) + BiGRU + 4-head attention on `18-Ch` waveforms with multi-task row/frame heads, SWA, and 3-way TTA.
- **Arch B (`Pyramid-100x-SWA`, weight `0.23`):** Lightweight `5x5x4 = 100x` dilated pyramid + BiGRU edge-ready branch (`2.71M` params, supports causal fixed-lag CPU streaming).
- **Arch C (`Quantum100-Hybrid`, weight `0.20`):** Hybrid frame classifier combining SE-ResUNet-BiGRU (`0.65`) with LightGBM (`0.20`) and CatBoost (`0.15`) over `116D` frame statistics.
- **Arch D (`OmniScale-256x`, weight `0.19`):** Full-trace 5-stage WaveUNet (`4x4x4x2x2 = 256x`) on `24-Ch` TreeSHAP-augmented waveforms.

Outputs are fused via mixed linear/log-linear opinion pooling (`0.55 / 0.45`) and decoded with a 36-state Explicit-Duration Hidden Semi-Markov Model (ED-HSMM) Viterbi decoder ($\gamma^* = 1.4$).

## Key Hold-Out & Confirmatory Results

| Evaluation Split | Top-1 Accuracy | Macro F1 | Segment F1 | Boundary F1 | Three-Regime Purity |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **10-File Hold-Out (`1,267,000` rows)** | **81.14%** | **81.03%** | **77.31%** | **89.61%** | **99.60%** |
| **6-File Confirmatory Outer Pool (`743,000` rows)** | **80.39%** | **78.70%** | **74.59%** | **90.32%** | — |

## Repository Structure

```text
.
├── README.md
├── REPRODUCIBILITY.md
├── config.yaml
├── requirements.txt
├── qd_hybnet/                       # Clean modular research codebase
│   ├── __init__.py
│   ├── aqm_core.py                 # Dependency-free discrete-time queue & adaptive/gated RED simulator
│   ├── aqm_pipeline.py             # Causal streaming evaluation & trace-driven AQM benchmark suite
│   ├── causal_models.py            # Strictly causal 1D Conv/RNN/Attention variants of Arch A–D & baselines
│   ├── cdas_model.py               # Single-backbone CDAS dilated-TCN + uni-GRU & temperature scaling
│   ├── cdas_pipeline.py            # Optuna TPE, 5-seed CDAS eval, AQM gating & Zindi export pipeline
│   ├── hsmm_core.py                # Train-only MLE HSMM prior estimation & fixed-lag online decoding
│   ├── data.py                     # Configuration, seeding, ingestion, structural audit & splits
│   ├── features.py                 # 18-Ch, 24-Ch SHAP, 64D tabular & 116D Q100 feature engines
│   ├── models.py                   # Baseline architectures and Arch A–D backbones
│   ├── training.py                 # Training loops, SWA, TTA, and inference helpers
│   ├── evaluation.py               # 36-state Viterbi decoders, segmentation metrics & statistics
│   └── pipelines.py                # Ablation suite, streaming benchmark, CV check & export
├── cdas_unified_causal_aqm.ipynb   # Single-backbone CDAS + MLE-HSMM + confidence-gated AQM notebook
├── qd_hybnet_experiment.ipynb      # Main end-to-end experiment runner notebook
├── qd_hybnet_aqm_causal_benchmark.ipynb # Multi-model causal online & closed-loop AQM notebook
├── experiment_tools.py             # Dependency-free evaluation utilities
├── audit_artifacts.py              # CLI integrity verification for dataset ZIPs and predictions
├── test_aqm.py                     # Standard-library unit tests for causal schedules & AQM simulation
├── test_cdas.py                    # Standard-library unit tests for MLE-HSMM priors & confidence gate
├── test_experiment_tools.py        # Standard-library unit tests
└── results/                        # Audited CSV benchmark tables and JSON summaries
    ├── artifact_audit.json
    ├── bootstrap_ci.json
    ├── outer_pool_6files_metrics.csv
    ├── split_manifest.json
    ├── table_controlled_ablations.csv
    ├── table_equal_structure_baselines.csv
    ├── table_main_benchmark.csv
    ├── table_wilcoxon_holm.csv
    └── train_only_shap_check.json
```

## Quick Start

1. Run unit tests (no external dependencies required):
   ```bash
   python -m unittest -v test_experiment_tools.py test_aqm.py test_cdas.py
   ```
2. Install training dependencies to execute `qd_hybnet_experiment.ipynb` (paper benchmarks) or `qd_hybnet_aqm_causal_benchmark.ipynb` (strictly causal online + closed-loop AQM tests):
   ```bash
   pip install -r requirements.txt
   ```
3. See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for dataset placement (`Train_data.zip` / `Test_data.zip`) and integrity auditing instructions.
