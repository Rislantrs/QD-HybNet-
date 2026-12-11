"""Standard-library unit tests for MLE HSMM prior estimation, decoding, and AQM confidence gating."""

import unittest

from qd_hybnet.aqm_core import causal_step_regime_schedule, simulate_aqm_trace
from qd_hybnet.hsmm_core import (
    decode_hsmm_fixed_lag,
    estimate_hsmm_priors_from_labels,
    expand_frames_to_steps,
)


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


if __name__ == "__main__":
    unittest.main()
