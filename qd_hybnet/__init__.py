"""QD-HybNet: Multi-resolution hybrid ensemble and constrained Viterbi decoder."""

from importlib import import_module

_EXPORTS = {
    # Data & splits
    "DEFAULT_CONFIG": (".data", "DEFAULT_CONFIG"),
    "seed_everything": (".data", "seed_everything"),
    "get_device": (".data", "get_device"),
    "locate_and_sanitize_data": (".data", "locate_and_sanitize_data"),
    "load_csv_dataframe": (".data", "load_csv_dataframe"),
    "audit_dataset_statistics": (".data", "audit_dataset_statistics"),
    "create_file_partitions": (".data", "create_file_partitions"),
    "save_split_manifest": (".data", "save_split_manifest"),
    # Features
    "CORE_18_CHANNELS": (".features", "CORE_18_CHANNELS"),
    "SHAP_EXTRA_6_CHANNELS": (".features", "SHAP_EXTRA_6_CHANNELS"),
    "CHANNELS_24": (".features", "CHANNELS_24"),
    "CDAS_EXTRA_12_CHANNELS": (".features", "CDAS_EXTRA_12_CHANNELS"),
    "CDAS_30_CHANNELS": (".features", "CDAS_30_CHANNELS"),
    "extract_telemetry_features": (".features", "extract_telemetry_features"),
    "extract_quantum100_frames": (".features", "extract_quantum100_frames"),
    "fit_scaler_on_files": (".features", "fit_scaler_on_files"),
    "build_tabular_dataset": (".features", "build_tabular_dataset"),
    "prepare_partition_datasets": (".features", "prepare_partition_datasets"),
    "verify_train_only_shap": (".features", "verify_train_only_shap"),
    "CachedSegmentDataset": (".features", "CachedSegmentDataset"),
    # Evaluation & Viterbi
    "pool_row_probs_to_quantum100": (".evaluation", "pool_row_probs_to_quantum100"),
    "viterbi_quantum100_decode": (".evaluation", "viterbi_quantum100_decode"),
    "viterbi_fixed_lag_streaming_decode": (".evaluation", "viterbi_fixed_lag_streaming_decode"),
    "extract_segments": (".evaluation", "extract_segments"),
    "compute_segmentation_metrics": (".evaluation", "compute_segmentation_metrics"),
    "measure_gpu_sync": (".evaluation", "measure_gpu_sync"),
    "fuse_4_backbones": (".evaluation", "fuse_4_backbones"),
    "file_level_bootstrap_ci": (".evaluation", "file_level_bootstrap_ci"),
    "holm_bonferroni_correction": (".evaluation", "holm_bonferroni_correction"),
    "compute_operational_metrics": (".evaluation", "compute_operational_metrics"),
    "count_params_and_mb": (".evaluation", "count_params_and_mb"),
    # Causal, HSMM & AQM simulation (pure stdlib)
    "infer_trace_queue_params": (".aqm_core", "infer_trace_queue_params"),
    "causal_step_regime_schedule": (".aqm_core", "causal_step_regime_schedule"),
    "simulate_aqm_trace": (".aqm_core", "simulate_aqm_trace"),
    "estimate_hsmm_priors_from_labels": (".hsmm_core", "estimate_hsmm_priors_from_labels"),
    "decode_hsmm_fixed_lag": (".hsmm_core", "decode_hsmm_fixed_lag"),
    "expand_frames_to_steps": (".hsmm_core", "expand_frames_to_steps"),
    # Causal step-level streaming decoders (pure stdlib + optional numpy)
    "fast_segment_f1": (".streaming_decoders", "fast_segment_f1"),
    "decode_causal_ema": (".streaming_decoders", "decode_causal_ema"),
    "decode_causal_hysteresis": (".streaming_decoders", "decode_causal_hysteresis"),
    "decode_causal_sticky_markov": (".streaming_decoders", "decode_causal_sticky_markov"),
    "decode_causal_bocpd": (".streaming_decoders", "decode_causal_bocpd"),
    "decode_causal_bocpd_hysteresis": (".streaming_decoders", "decode_causal_bocpd_hysteresis"),
    "apply_causal_decoder": (".streaming_decoders", "apply_causal_decoder"),
    "tune_causal_decoders_on_val": (".streaming_decoders", "tune_causal_decoders_on_val"),
}

__all__ = list(_EXPORTS.keys())


def __getattr__(name):
    if name in _EXPORTS:
        mod_path, attr_name = _EXPORTS[name]
        mod = import_module(mod_path, __name__)
        val = getattr(mod, attr_name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
