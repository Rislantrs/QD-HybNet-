import unittest

from qd_hybnet.aqm_core import (
    causal_step_regime_schedule,
    infer_trace_queue_params,
    simulate_aqm_trace,
)


class AqmCoreTests(unittest.TestCase):
    def test_causal_frame_schedule_never_uses_current_incomplete_or_future_frames(self):
        frame_labels_a = [1, 6, 9, 2]
        frame_labels_b = [1, 6, 11, 0]  # differs starting at frame 2
        sched_a = causal_step_regime_schedule(400, completed_frame_labels=frame_labels_a, Q=100)
        sched_b = causal_step_regime_schedule(400, completed_frame_labels=frame_labels_b, Q=100)

        # Frame 0 steps [0..99] use neutral prior; frames 1..2 use completed frames 0..1
        # Perturbing frame 2 (steps 200..299) must NOT affect steps 0..299!
        self.assertEqual(sched_a[:300], sched_b[:300])
        self.assertNotEqual(sched_a[300], sched_b[300])

    def test_adaptive_aqm_reduces_queue_and_overflow_vs_drop_tail_under_sustained_load(self):
        # Burst + sustained Rezim II traffic exceeding capacity slightly
        v_in = [50000.0] * 100 + [120000.0] * 300 + [30000.0] * 100
        v_out = [100000.0] * len(v_in)
        q_obs = [1000.0] * 100 + [90000.0] * 300 + [1000.0] * 100
        v_cap, b_max = infer_trace_queue_params(v_in, v_out, q_obs)

        res_dt = simulate_aqm_trace(v_in, v_cap, b_max, policy="drop_tail")
        sched_r2 = [((0.0, 1.0, 0.0), 1.0)] * len(v_in)
        res_aqm = simulate_aqm_trace(
            v_in, v_cap, b_max, policy="adaptive_regime", causal_schedule=sched_r2
        )

        self.assertLess(res_aqm["mean_queue"], res_dt["mean_queue"])
        self.assertLessEqual(res_aqm["overflow_drop_pct"], res_dt["overflow_drop_pct"])
        self.assertGreater(res_aqm["early_aqm_drop_pct"], 0.0)
        self.assertLessEqual(res_aqm["goodput_pct"], 100.0)

    def test_conservation_of_flow_on_uncongested_trace(self):
        v_in = [40000.0] * 50
        res = simulate_aqm_trace(v_in, v_cap=100000.0, b_max=200000.0, policy="drop_tail")
        self.assertAlmostEqual(res["mean_queue"], 0.0, places=4)
        self.assertAlmostEqual(res["total_drop_pct"], 0.0, places=4)
        self.assertAlmostEqual(res["goodput_pct"], 100.0, places=4)


if __name__ == "__main__":
    unittest.main()
