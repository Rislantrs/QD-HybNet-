"""Standard-library unit tests for MLE HSMM prior estimation, decoding, and AQM confidence gating."""

import unittest

from qd_hybnet.aqm_core import causal_step_regime_schedule, simulate_aqm_trace
from qd_hybnet.hsmm_core import (
    decode_hsmm_fixed_lag,
    estimate_hsmm_priors_from_labels,
    expand_frames_to_steps,
)
from qd_hybnet.streaming_decoders import (
    apply_causal_decoder,
    decode_causal_bocpd,
    decode_causal_bocpd_hysteresis,
    decode_causal_ema,
    decode_causal_hysteresis,
    decode_causal_sticky_markov,
    fast_segment_f1,
    tune_causal_decoders_on_val,
)

try:
    import numpy as np
    import pandas as pd
    import torch

    from qd_hybnet.cdas_model import CDAS_TCN_V3, verify_cdas_dual_head_causality
    from qd_hybnet.features import CDAS_30_CHANNELS, extract_telemetry_features

    HAS_ML_STACK = True
except ImportError:
    HAS_ML_STACK = False


class TestCdasCore(unittest.TestCase):
    def test_mle_estimates_grid_and_duration_without_magic_constants(self):
        # Construct deterministic training label sequences with Q=100, D_min=3 (300 steps min)
        seq_a = [0] * 300 + [4] * 400 + [8] * 300
        seq_b = [4] * 500 + [0] * 300 + [11] * 400
        priors = estimate_hsmm_priors_from_labels([seq_a, seq_b], num_classes=12)

        self.assertEqual(priors["grid_mode"], "estimated_grid")
        self.assertEqual(priors["Q_est"], 100)
        self.assertEqual(priors["min_run_steps"], 300)
        self.assertEqual(priors["D_min_est"], 3)
        self.assertGreater(priors["log_stay"][4], priors["log_trans"][4][1])

    def test_grid_free_fallback_on_non_periodic_transitions(self):
        # Transitions at 37 and 91 (coprime) should trigger grid_free mode automatically
        seq_irregular = [0] * 37 + [5] * 54 + [2] * 43
        priors = estimate_hsmm_priors_from_labels(
            [seq_irregular], num_classes=12, fallback_gridfree_stride=15
        )
        self.assertEqual(priors["grid_mode"], "grid_free")
        self.assertEqual(priors["Q_est"], 15)

    def test_hsmm_fixed_lag_suppresses_single_frame_glitch(self):
        # Multiple runs with lengths 300 and 400 -> GCD Q_est=100, D_min_est=3
        seq_1 = [1] * 300 + [6] * 400 + [1] * 300
        seq_2 = [6] * 300 + [1] * 400 + [6] * 300
        priors = estimate_hsmm_priors_from_labels([seq_1, seq_2], num_classes=12)
        self.assertEqual(priors["Q_est"], 100)
        self.assertEqual(priors["D_min_est"], 3)

        # 10 frames: frames 0..4 favor class 1 except a 1-frame spike at frame 2; frames 5..9 favor class 6
        p_c1 = [0.85 if i == 1 else 0.013 for i in range(12)]
        p_c6 = [0.85 if i == 6 else 0.013 for i in range(12)]
        p_glitch = [0.75 if i == 9 else 0.022 for i in range(12)]
        frames = [p_c1, p_c1, p_glitch, p_c1, p_c1, p_c6, p_c6, p_c6, p_c6, p_c6]

        decoded_l0 = decode_hsmm_fixed_lag(frames, priors, lookahead_lag=0)
        decoded_offline = decode_hsmm_fixed_lag(frames, priors, lookahead_lag=None)
        self.assertEqual(len(decoded_l0), 10)
        self.assertEqual(decoded_offline[:5], [1, 1, 1, 1, 1])
        self.assertEqual(decoded_offline[5:], [6, 6, 6, 6, 6])

        expanded = expand_frames_to_steps(decoded_offline, 100, target_len=950)
        self.assertEqual(len(expanded), 950)

    def test_confidence_gate_falls_back_on_uncertain_predictions(self):
        v_in = [60000.0] * 400
        v_cap, b_max = 45000.0, 400000.0
        low_conf_probs = [[0.34, 0.33, 0.33] for _ in range(400)]
        sched = causal_step_regime_schedule(400, step_regime_probs=low_conf_probs)

        res_gated = simulate_aqm_trace(
            v_in, v_cap, b_max, policy="adaptive_regime", causal_schedule=sched, conf_threshold=0.55
        )
        res_static = simulate_aqm_trace(v_in, v_cap, b_max, policy="static_red")

        self.assertEqual(res_gated["fallback_rate_pct"], 100.0)
        self.assertEqual(res_gated["mean_queue"], res_static["mean_queue"])
        self.assertEqual(res_gated["overflow_drop_pct"], res_static["overflow_drop_pct"])

    def test_streaming_decoders_suppress_flicker_and_preserve_strict_causality(self):
        def _onehot_prob(cls_id, hi=0.88):
            lo = (1.0 - hi) / 11.0
            return [hi if c == cls_id else lo for c in range(12)]

        # 60 steps of class 1 (with 3-step spurious spike to class 9 at t=20..22),
        # followed by clean transition to class 5 for 60 steps.
        probs_a = [_onehot_prob(1) for _ in range(60)] + [_onehot_prob(5) for _ in range(60)]
        for t in (20, 21, 22):
            probs_a[t] = _onehot_prob(9, hi=0.80)
        y_true = [1] * 60 + [5] * 60

        # Mutate future steps t >= 60 to class 11 -> strictly causal prefix [0:60] MUST stay identical
        probs_b = probs_a[:60] + [_onehot_prob(11, hi=0.95) for _ in range(60)]

        decoders = [
            ("ema", lambda p: decode_causal_ema(p, alpha=0.10)),
            ("hysteresis", lambda p: decode_causal_hysteresis(p, margin=0.15, k_consec=6, fast_conf=0.90, fast_k=4)),
            ("sticky_markov", lambda p: decode_causal_sticky_markov(p, switch_penalty=14.0)),
            ("bocpd", lambda p: decode_causal_bocpd(p, hazard=1.0 / 60.0, dirichlet_alpha=1.0, max_run=24)),
            ("bocpd_hyst", lambda p: decode_causal_bocpd_hysteresis(p, hazard=1.0 / 60.0, dirichlet_alpha=1.0, max_run=24, margin=0.10, k_consec=4)[0]),
        ]
        for name, fn in decoders:
            pred_a = fn(probs_a)
            pred_b = fn(probs_b)
            self.assertEqual(len(pred_a), 120, msg=name)
            self.assertEqual(pred_a[:60], pred_b[:60], msg=f"Future leakage detected in {name}")
            # Flicker at t=20..22 should be suppressed vs raw argmax (which predicts class 9)
            self.assertNotIn(9, pred_a, msg=f"{name} failed to suppress 3-step glitch")
            self.assertGreaterEqual(fast_segment_f1(y_true, pred_a), 50.0, msg=name)

    def test_tune_causal_decoders_on_val_selects_all_modes(self):
        def _onehot_prob(cls_id, hi=0.86):
            lo = (1.0 - hi) / 11.0
            return [hi if c == cls_id else lo for c in range(12)]

        val_probs = [[_onehot_prob(0) for _ in range(40)] + [_onehot_prob(4) for _ in range(40)]]
        val_probs[0][15] = _onehot_prob(7, hi=0.82)
        val_labels = [[0] * 40 + [4] * 40]
        priors = estimate_hsmm_priors_from_labels([[0] * 300 + [4] * 300], num_classes=12)

        best_cfg, report = tune_causal_decoders_on_val(val_probs, val_labels, train_priors=priors)
        for key in ("ema", "hysteresis", "sticky_markov", "bocpd", "bocpd_hysteresis"):
            self.assertIn(key, best_cfg)
            self.assertIn("val_seg_f1", report[key])
            preds_out, sm_out = apply_causal_decoder(val_probs, key, best_cfg[key], train_priors=priors)
            self.assertEqual(len(preds_out[0]), 80)
            self.assertEqual(len(sm_out[0]), 80)

    @unittest.skipUnless(HAS_ML_STACK, "Requires numpy, pandas, and torch")
    def test_cdas_v3_features_and_model_prefix_causality(self):
        n_rows, split = 2500, 1200
        rng = np.random.default_rng(7)
        df_a = pd.DataFrame(
            {
                "portPktIn": rng.integers(0, 50000, size=n_rows).astype(np.float32),
                "portPktOut": rng.integers(0, 45000, size=n_rows).astype(np.float32),
                "qSize": rng.integers(0, 120000, size=n_rows).astype(np.float32),
            }
        )
        df_b = df_a.copy()
        df_b.iloc[split:, :] = 0.0

        fa = extract_telemetry_features(df_a, include_tabular_extras=False, causal=True, include_cdas_extras=True)
        fb = extract_telemetry_features(df_b, include_tabular_extras=False, causal=True, include_cdas_extras=True)
        diff_feat = float(np.max(np.abs(fa[CDAS_30_CHANNELS].iloc[:split].values - fb[CDAS_30_CHANNELS].iloc[:split].values)))
        self.assertLess(diff_feat, 1e-6)

        mdl = CDAS_TCN_V3(in_channels=len(CDAS_30_CHANNELS), base_c=48, n_blocks=4)
        max_leak = verify_cdas_dual_head_causality(mdl, channels=len(CDAS_30_CHANNELS), seq_len=400, split_idx=200)
        self.assertLess(max_leak, 1e-5)


if __name__ == "__main__":
    unittest.main()
