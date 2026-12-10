import unittest

from audit_artifacts import make_split_manifest
from experiment_tools import (
    benchmark_callable,
    bootstrap_file_mean_ci,
    count_model_parameters,
    evaluate_ensemble_variants,
    expand_frame_labels,
    flicker_metrics,
    frame_q_aggregate,
    holm_bonferroni,
    postprocess_row_probabilities,
    pool_ensemble,
    robustness_grid,
    summarize_seed_metrics,
    viterbi_decode,
)


class ExperimentToolsTests(unittest.TestCase):
    def test_seeded_holdout_manifest_has_requested_file_counts(self):
        names = [f"Train{i}" for i in range(78)]
        manifest = make_split_manifest(names, seed=42, rows_by_file={name: 100 for name in names})
        self.assertEqual(len(manifest["train_files"]), 56)
        self.assertEqual(len(manifest["validation_files"]), 6)
        self.assertEqual(len(manifest["holdout_files"]), 10)
        self.assertEqual(len(manifest["unused_outer_pool_files"]), 6)
        self.assertEqual(manifest["holdout_rows"], 1000)

    def test_frame_aggregation_uses_shifted_quantum_grid(self):
        rows = [[0.9, 0.1], [0.8, 0.2], [0.2, 0.8], [0.1, 0.9]]
        frames = frame_q_aggregate(rows, quantum=2, offset=1)
        self.assertEqual(len(frames), 3)
        self.assertEqual(expand_frame_labels([0, 1, 1], 4, quantum=2, offset=1), [0, 1, 1, 1])

    def test_viterbi_blocks_switches_until_minimum_run_is_met(self):
        probabilities = (
            [[0.99, 0.01]] * 2
            + [[0.01, 0.99]] * 4
        )
        decoded = viterbi_decode(probabilities, min_frames=3, transition_penalty=0)
        self.assertEqual(decoded, [0, 0, 0, 1, 1, 1])

    def test_viterbi_supports_minimum_run_of_one(self):
        decoded = viterbi_decode([[0.9, 0.1], [0.1, 0.9]], min_frames=1, transition_penalty=0)
        self.assertEqual(decoded, [0, 1])

    def test_viterbi_rejects_short_final_segment(self):
        probabilities = [[0.99, 0.01]] * 3 + [[0.01, 0.99]]
        decoded = viterbi_decode(probabilities, min_frames=3, transition_penalty=0)
        self.assertEqual(decoded, [0, 0, 0, 0])

    def test_flicker_metrics_report_fragmentation_and_boundary_delay(self):
        result = flicker_metrics(
            [0, 0, 0, 1, 1, 1],
            [0, 1, 0, 1, 1, 1],
            boundary_tolerance=0,
        )
        self.assertEqual(result["over_segmentation_count"], 1)
        self.assertAlmostEqual(result["boundary_f1"], 0.5)
        self.assertEqual(result["detection_delay_frames_mean"], 0)

    def test_file_bootstrap_is_reproducible_and_holm_is_monotone(self):
        first = bootstrap_file_mean_ci(
            {"a": 0.7, "b": 0.8, "c": 0.9}, iterations=1000, seed=7
        )
        second = bootstrap_file_mean_ci(
            {"a": 0.7, "b": 0.8, "c": 0.9}, iterations=1000, seed=7
        )
        self.assertEqual(first, second)
        adjusted = holm_bonferroni({"a": 0.01, "b": 0.03, "c": 0.2})
        self.assertEqual(adjusted, {"a": 0.03, "b": 0.06, "c": 0.2})
        seeds = summarize_seed_metrics({1: 0.7, 2: 0.8, 3: 0.9})
        self.assertAlmostEqual(seeds["mean"], 0.8)
        self.assertAlmostEqual(seeds["std"], 0.1)

    def test_pooling_methods_return_normalized_probabilities(self):
        branches = [
            [[0.8, 0.2], [0.2, 0.8]],
            [[0.6, 0.4], [0.4, 0.6]],
        ]
        for method in ("linear", "log-linear", "mixed"):
            pooled = pool_ensemble(branches, method=method)
            self.assertEqual(len(pooled), 2)
            for row in pooled:
                self.assertAlmostEqual(sum(row), 1.0)

    def test_robustness_grid_covers_non_aligned_offsets(self):
        probabilities = [[0.9, 0.1]] * 4 + [[0.1, 0.9]] * 4
        results = robustness_grid(
            probabilities,
            [0] * 4 + [1] * 4,
            quantum_values=(4,),
            min_frames_values=(1,),
            transition_penalties=(0.5,),
            offsets=(0, 1),
            n_classes=2,
        )
        self.assertEqual([entry["offset"] for entry in results], [0, 1])
        self.assertEqual(len(results), 2)

    def test_baseline_postprocessing_and_ensemble_subsets_share_decoder(self):
        row_probabilities = [[0.9, 0.1]] * 3 + [[0.1, 0.9]] * 3
        _, _, rows = postprocess_row_probabilities(
            row_probabilities, quantum=1, min_frames=2, transition_penalty=0
        )
        self.assertEqual(rows, [0, 0, 0, 1, 1, 1])
        branches = {
            "A": [[0.9, 0.1]] * 3 + [[0.1, 0.9]] * 3,
            "B": [[0.8, 0.2]] * 3 + [[0.2, 0.8]] * 3,
        }
        results = evaluate_ensemble_variants(
            branches, [0, 0, 0, 1, 1, 1], [("A",), ("A", "B")],
            methods=("linear",), min_frames=2, transition_penalty=0, n_classes=2
        )
        self.assertEqual([entry["subset"] for entry in results], [("A",), ("A", "B")])
        self.assertTrue(all(entry["accuracy"] == 1 for entry in results))

    def test_latency_timer_and_parameter_counter_accept_callbacks(self):
        class Parameter:
            requires_grad = True

            def numel(self):
                return 3

        class Model:
            def parameters(self):
                return [Parameter(), Parameter()]

        result = benchmark_callable(
            lambda: None,
            warmup=1,
            repeats=2,
            metadata={"device": "cpu", "batch_size": 1},
            peak_memory_bytes=lambda: 123,
        )
        self.assertEqual(result["repeats"], 2)
        self.assertEqual(result["peak_memory_bytes"], 123)
        self.assertEqual(count_model_parameters(Model()), {"total": 6, "trainable": 6})


if __name__ == "__main__":
    unittest.main()
