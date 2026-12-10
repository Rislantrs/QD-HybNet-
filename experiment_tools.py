"""Reusable, dependency-free evaluation helpers for QD-HybNet experiments."""

from __future__ import annotations

import math
import random
import statistics
import time
from collections.abc import Callable, Mapping, Sequence


def _validate_probability_rows(rows: Sequence[Sequence[float]]) -> int:
    if len(rows) == 0:
        raise ValueError("probability rows must not be empty")
    n_classes = len(rows[0])
    if n_classes < 2:
        raise ValueError("at least two classes are required")
    for row in rows:
        if len(row) != n_classes:
            raise ValueError("all probability rows must have the same class count")
        if any(not math.isfinite(float(value)) or float(value) < 0 for value in row):
            raise ValueError("probabilities must be finite and non-negative")
        if sum(float(value) for value in row) <= 0:
            raise ValueError("each probability row must have positive mass")
    return n_classes


def frame_q_aggregate(
    row_probabilities: Sequence[Sequence[float]], quantum: int = 100, offset: int = 0
) -> list[list[float]]:
    """Pool row probabilities by mean log-probability on a shifted Q-step grid.

    Partial frames at either edge are retained. For offset=25 and Q=100, row 0
    belongs to the first 75-step frame and row 75 begins the next frame.
    """
    _validate_probability_rows(row_probabilities)
    if quantum <= 0 or not 0 <= offset < quantum:
        raise ValueError("quantum must be positive and offset must be in [0, quantum)")

    eps = 1e-12
    sums: list[list[float]] = []
    counts: list[int] = []
    for index, row in enumerate(row_probabilities):
        frame_id = (index + offset) // quantum
        while len(sums) <= frame_id:
            sums.append([0.0] * len(row))
            counts.append(0)
        for class_id, probability in enumerate(row):
            sums[frame_id][class_id] += math.log(max(float(probability), eps))
        counts[frame_id] += 1

    pooled: list[list[float]] = []
    for log_sums, count in zip(sums, counts):
        mean_logs = [value / count for value in log_sums]
        peak = max(mean_logs)
        unnormalized = [math.exp(value - peak) for value in mean_logs]
        total = sum(unnormalized)
        pooled.append([value / total for value in unnormalized])
    return pooled


def viterbi_decode(
    frame_probabilities: Sequence[Sequence[float]],
    min_frames: int = 3,
    transition_penalty: float = 1.9,
) -> list[int]:
    """Decode frame probabilities with a capped-duration, minimum-run constraint."""
    n_classes = _validate_probability_rows(frame_probabilities)
    if min_frames < 1:
        raise ValueError("min_frames must be at least one")
    if len(frame_probabilities) < min_frames:
        raise ValueError("sequence is shorter than the minimum duration constraint")
    if not math.isfinite(transition_penalty) or transition_penalty < 0:
        raise ValueError("transition_penalty must be finite and non-negative")

    neg_inf = float("-inf")
    # State index d-1 represents the current run length, capped at min_frames.
    scores = [[neg_inf] * min_frames for _ in range(n_classes)]
    back: list[list[list[tuple[int, int] | None]]] = []
    first = frame_probabilities[0]
    for cls in range(n_classes):
        scores[cls][0] = math.log(max(float(first[cls]), 1e-12))

    for frame in frame_probabilities[1:]:
        next_scores = [[neg_inf] * min_frames for _ in range(n_classes)]
        frame_back: list[list[tuple[int, int] | None]] = [
            [None] * min_frames for _ in range(n_classes)
        ]
        mature_index = min_frames - 1
        mature_order = sorted(
            range(n_classes),
            key=lambda cls: scores[cls][mature_index],
            reverse=True,
        )
        for cls in range(n_classes):
            log_probability = math.log(max(float(frame[cls]), 1e-12))
            if min_frames == 1:
                stay_score = scores[cls][0] + log_probability
                next_scores[cls][0] = stay_score
                frame_back[cls][0] = (cls, 0)
                previous = mature_order[1] if mature_order[0] == cls else mature_order[0]
                candidate = scores[previous][0] - transition_penalty + log_probability
                if candidate > next_scores[cls][0]:
                    next_scores[cls][0] = candidate
                    frame_back[cls][0] = (previous, 0)
                continue

            for duration_index in range(1, min_frames - 1):
                next_scores[cls][duration_index] = (
                    scores[cls][duration_index - 1] + log_probability
                )
                frame_back[cls][duration_index] = (cls, duration_index - 1)

            mature_candidates = (
                (scores[cls][mature_index - 1], mature_index - 1),
                (scores[cls][mature_index], mature_index),
            )
            previous_score, previous_duration = max(mature_candidates)
            next_scores[cls][mature_index] = previous_score + log_probability
            frame_back[cls][mature_index] = (cls, previous_duration)

            previous_class = (
                mature_order[1] if mature_order[0] == cls else mature_order[0]
            )
            switch_score = scores[previous_class][mature_index] - transition_penalty
            next_scores[cls][0] = switch_score + log_probability
            frame_back[cls][0] = (previous_class, mature_index)

        scores = next_scores
        back.append(frame_back)

    final_class = max(
        range(n_classes),
        key=lambda cls: scores[cls][min_frames - 1],
    )
    final_duration = min_frames - 1
    decoded = [0] * len(frame_probabilities)
    decoded[-1] = final_class
    for frame_index in range(len(frame_probabilities) - 2, -1, -1):
        previous = back[frame_index][final_class][final_duration]
        if previous is None:
            raise RuntimeError("decoder backpointer is missing")
        final_class, final_duration = previous
        decoded[frame_index] = final_class
    return decoded


def expand_frame_labels(
    frame_labels: Sequence[int], row_count: int, quantum: int = 100, offset: int = 0
) -> list[int]:
    """Map shifted-Q frame labels back to the original row positions."""
    if row_count < 0 or quantum <= 0 or not 0 <= offset < quantum:
        raise ValueError("row_count, quantum, or offset is invalid")
    if row_count == 0:
        return []
    expected_frames = (row_count - 1 + offset) // quantum + 1
    if len(frame_labels) != expected_frames:
        raise ValueError(
            f"expected {expected_frames} frame labels for {row_count} rows, "
            f"got {len(frame_labels)}"
        )
    return [int(frame_labels[(index + offset) // quantum]) for index in range(row_count)]


def postprocess_row_probabilities(
    row_probabilities: Sequence[Sequence[float]],
    quantum: int = 100,
    min_frames: int = 3,
    transition_penalty: float = 1.9,
    offset: int = 0,
) -> tuple[list[list[float]], list[int], list[int]]:
    """Apply the shared frame-Q pooling and Viterbi post-processing to row outputs."""
    frame_probabilities = frame_q_aggregate(row_probabilities, quantum, offset)
    frame_labels = viterbi_decode(frame_probabilities, min_frames, transition_penalty)
    row_labels = expand_frame_labels(frame_labels, len(row_probabilities), quantum, offset)
    return frame_probabilities, frame_labels, row_labels


def pool_ensemble(
    branch_probabilities: Sequence[Sequence[Sequence[float]]],
    weights: Sequence[float] | None = None,
    method: str = "mixed",
    linear_ratio: float = 0.55,
) -> list[list[float]]:
    """Pool equal-shaped model outputs using linear, log-linear, or mixed pooling."""
    if len(branch_probabilities) == 0:
        raise ValueError("at least one prediction branch is required")
    n_rows = len(branch_probabilities[0])
    n_classes = _validate_probability_rows(branch_probabilities[0])
    for branch in branch_probabilities:
        if len(branch) != n_rows or _validate_probability_rows(branch) != n_classes:
            raise ValueError("all branches must have identical row and class counts")
    if weights is None:
        weights = [1.0] * len(branch_probabilities)
    if len(weights) != len(branch_probabilities):
        raise ValueError("one weight is required for each branch")
    if any(not math.isfinite(weight) or weight < 0 for weight in weights):
        raise ValueError("weights must be finite and non-negative")
    weight_sum = sum(weights)
    if weight_sum <= 0:
        raise ValueError("at least one branch weight must be positive")
    if method not in {"linear", "log-linear", "mixed"}:
        raise ValueError("method must be 'linear', 'log-linear', or 'mixed'")
    if not 0 <= linear_ratio <= 1:
        raise ValueError("linear_ratio must be between zero and one")

    normalized_weights = [weight / weight_sum for weight in weights]
    eps = 1e-12
    result: list[list[float]] = []
    for row_index in range(n_rows):
        linear = [
            sum(
                normalized_weights[branch_index]
                * float(branch_probabilities[branch_index][row_index][class_id])
                for branch_index in range(len(branch_probabilities))
            )
            for class_id in range(n_classes)
        ]
        log_scores = [
            sum(
                normalized_weights[branch_index]
                * math.log(max(
                    float(branch_probabilities[branch_index][row_index][class_id]), eps
                ))
                for branch_index in range(len(branch_probabilities))
            )
            for class_id in range(n_classes)
        ]
        peak = max(log_scores)
        geometric = [math.exp(score - peak) for score in log_scores]
        total = sum(geometric)
        geometric = [value / total for value in geometric]
        if method == "linear":
            pooled = linear
        elif method == "log-linear":
            pooled = geometric
        else:
            pooled = [
                linear_ratio * linear[class_id] + (1 - linear_ratio) * geometric[class_id]
                for class_id in range(n_classes)
            ]
        pooled_sum = sum(pooled)
        result.append([value / pooled_sum for value in pooled])
    return result


def evaluate_ensemble_variants(
    branch_probabilities: Mapping[str, Sequence[Sequence[float]]],
    true_frame_labels: Sequence[int],
    subsets: Sequence[Sequence[str]],
    methods: Sequence[str] = ("linear", "log-linear", "mixed"),
    weights: Mapping[str, float] | None = None,
    min_frames: int = 3,
    transition_penalty: float = 1.9,
    n_classes: int = 12,
) -> list[dict[str, object]]:
    """Compare named ensemble subsets and pooling rules on frame-level outputs."""
    if len(branch_probabilities) == 0:
        raise ValueError("at least one prediction branch is required")
    if len(true_frame_labels) != len(next(iter(branch_probabilities.values()))):
        raise ValueError("frame labels and branch probabilities must have equal lengths")
    results: list[dict[str, object]] = []
    for subset in subsets:
        if not subset or any(name not in branch_probabilities for name in subset):
            raise ValueError(f"unknown or empty ensemble subset: {subset}")
        subset_weights = (
            [weights[name] for name in subset] if weights is not None
            else [1.0] * len(subset)
        )
        selected = [branch_probabilities[name] for name in subset]
        for method in methods:
            pooled = pool_ensemble(selected, subset_weights, method=method)
            decoded = viterbi_decode(pooled, min_frames, transition_penalty)
            accuracy, macro_f1 = _classification_metrics(
                true_frame_labels, decoded, n_classes
            )
            result: dict[str, object] = {
                "subset": tuple(subset),
                "pooling": method,
                "accuracy": accuracy,
                "macro_f1": macro_f1,
                "flicker": flicker_metrics(true_frame_labels, decoded),
            }
            results.append(result)
    return results


def _classification_metrics(
    true_labels: Sequence[int], predicted_labels: Sequence[int], n_classes: int
) -> tuple[float, float]:
    correct = sum(actual == predicted for actual, predicted in zip(true_labels, predicted_labels))
    confusion = [[0] * n_classes for _ in range(n_classes)]
    for actual, predicted in zip(true_labels, predicted_labels):
        confusion[actual][predicted] += 1
    f1_values: list[float] = []
    for class_id in range(n_classes):
        true_positive = confusion[class_id][class_id]
        false_positive = sum(confusion[row][class_id] for row in range(n_classes)) - true_positive
        false_negative = sum(confusion[class_id]) - true_positive
        f1_values.append(_f1(true_positive, false_positive, false_negative))
    return correct / len(true_labels), statistics.mean(f1_values)


def robustness_grid(
    row_probabilities: Sequence[Sequence[float]],
    true_labels: Sequence[int],
    quantum_values: Sequence[int] = (80, 100, 120),
    min_frames_values: Sequence[int] = (2, 3, 4),
    transition_penalties: Sequence[float] = (0.4, 0.8, 1.2, 1.9, 2.5, 3.2, 4.0),
    offsets: Sequence[int] = (0, 25, 50),
    n_classes: int = 12,
) -> list[dict[str, float | int]]:
    """Evaluate Q/D/gamma/phase-shift sensitivity using fixed row probabilities."""
    _validate_probability_rows(row_probabilities)
    if len(row_probabilities) != len(true_labels) or len(true_labels) == 0:
        raise ValueError("probabilities and labels must have equal non-zero row counts")
    if _validate_probability_rows(row_probabilities) != n_classes:
        raise ValueError("probability class count must match n_classes")
    if any(label < 0 or label >= n_classes for label in true_labels):
        raise ValueError("true label is outside n_classes")
    results: list[dict[str, float | int]] = []
    for quantum in quantum_values:
        for offset in offsets:
            pooled = frame_q_aggregate(row_probabilities, quantum, offset)
            for min_frames in min_frames_values:
                for gamma in transition_penalties:
                    decoded = viterbi_decode(pooled, min_frames, gamma)
                    row_predictions = expand_frame_labels(
                        decoded, len(true_labels), quantum, offset
                    )
                    accuracy, macro_f1 = _classification_metrics(
                        true_labels, row_predictions, n_classes
                    )
                    results.append({
                        "quantum": quantum,
                        "min_frames": min_frames,
                        "transition_penalty": gamma,
                        "offset": offset,
                        "accuracy": accuracy,
                        "macro_f1": macro_f1,
                    })
    return results


def _segments(labels: Sequence[int]) -> list[tuple[int, int, int]]:
    if len(labels) == 0:
        return []
    result: list[tuple[int, int, int]] = []
    start = 0
    for index in range(1, len(labels)):
        if labels[index] != labels[index - 1]:
            result.append((int(labels[start]), start, index))
            start = index
    result.append((int(labels[start]), start, len(labels)))
    return result


def _f1(tp: int, fp: int, fn: int) -> float:
    denominator = 2 * tp + fp + fn
    return (2 * tp / denominator) if denominator else 1.0


def flicker_metrics(
    true_labels: Sequence[int],
    predicted_labels: Sequence[int],
    boundary_tolerance: int = 0,
    segment_iou_threshold: float = 0.5,
) -> dict[str, float | int | None]:
    """Compute segment, boundary, fragmentation, and transition-delay metrics.

    Segment matches are class-matched, one-to-one IoU matches. Fragmentation
    counts extra same-class predicted pieces overlapping each true segment.
    Delay is the first predicted occurrence of the new true class after each
    boundary, measured in frames and bounded by the next true boundary.
    """
    if len(true_labels) != len(predicted_labels) or len(true_labels) == 0:
        raise ValueError("label sequences must be non-empty and have equal length")
    if boundary_tolerance < 0 or not 0 <= segment_iou_threshold <= 1:
        raise ValueError("invalid tolerance or IoU threshold")

    true_segments = _segments(true_labels)
    predicted_segments = _segments(predicted_labels)
    overlaps: list[tuple[float, int, int]] = []
    for true_index, (true_class, true_start, true_end) in enumerate(true_segments):
        for predicted_index, (pred_class, pred_start, pred_end) in enumerate(predicted_segments):
            if true_class != pred_class:
                continue
            intersection = max(0, min(true_end, pred_end) - max(true_start, pred_start))
            union = (true_end - true_start) + (pred_end - pred_start) - intersection
            iou = intersection / union if union else 0.0
            if intersection > 0 and iou >= segment_iou_threshold:
                overlaps.append((iou, true_index, predicted_index))
    matched_true: set[int] = set()
    matched_predicted: set[int] = set()
    for _, true_index, predicted_index in sorted(overlaps, reverse=True):
        if true_index not in matched_true and predicted_index not in matched_predicted:
            matched_true.add(true_index)
            matched_predicted.add(predicted_index)
    segment_tp = len(matched_true)
    segment_fp = len(predicted_segments) - segment_tp
    segment_fn = len(true_segments) - segment_tp

    true_boundaries = [index for index in range(1, len(true_labels))
                       if true_labels[index] != true_labels[index - 1]]
    predicted_boundaries = [index for index in range(1, len(predicted_labels))
                            if predicted_labels[index] != predicted_labels[index - 1]]
    boundary_pairs = sorted(
        (abs(actual - predicted), actual, predicted)
        for actual in true_boundaries
        for predicted in predicted_boundaries
        if abs(actual - predicted) <= boundary_tolerance
    )
    matched_actual: set[int] = set()
    matched_predicted_boundaries: set[int] = set()
    for _, actual, predicted in boundary_pairs:
        if actual not in matched_actual and predicted not in matched_predicted_boundaries:
            matched_actual.add(actual)
            matched_predicted_boundaries.add(predicted)
    boundary_tp = len(matched_actual)
    boundary_fp = len(predicted_boundaries) - boundary_tp
    boundary_fn = len(true_boundaries) - boundary_tp

    fragmentation_count = 0
    for true_class, true_start, true_end in true_segments:
        overlapping = sum(
            1 for predicted_class, pred_start, pred_end in predicted_segments
            if predicted_class == true_class
            and max(0, min(true_end, pred_end) - max(true_start, pred_start)) > 0
        )
        fragmentation_count += max(0, overlapping - 1)

    delays: list[int] = []
    for boundary_index, boundary in enumerate(true_boundaries):
        next_boundary = (
            true_boundaries[boundary_index + 1]
            if boundary_index + 1 < len(true_boundaries)
            else len(true_labels)
        )
        target_class = true_labels[boundary]
        for index in range(boundary, next_boundary):
            if predicted_labels[index] == target_class:
                delays.append(index - boundary)
                break

    return {
        "true_segments": len(true_segments),
        "predicted_segments": len(predicted_segments),
        "over_segmentation_count": fragmentation_count,
        "segment_f1": _f1(segment_tp, segment_fp, segment_fn),
        "boundary_f1": _f1(boundary_tp, boundary_fp, boundary_fn),
        "detection_delay_frames_mean": statistics.mean(delays) if delays else None,
        "detected_boundaries": len(delays),
        "missed_boundaries": len(true_boundaries) - len(delays),
    }


def bootstrap_file_mean_ci(
    file_values: Mapping[str, float],
    iterations: int = 1000,
    seed: int = 42,
    confidence: float = 0.95,
) -> dict[str, float | int]:
    """Percentile bootstrap CI for a file-level metric, resampling whole files."""
    if len(file_values) < 2:
        raise ValueError("at least two files are required for file-level bootstrap")
    if iterations < 1 or not 0 < confidence < 1:
        raise ValueError("iterations and confidence are invalid")
    values = [float(value) for value in file_values.values()]
    if any(not math.isfinite(value) for value in values):
        raise ValueError("file metrics must be finite")
    rng = random.Random(seed)
    n_files = len(values)
    means = [
        statistics.mean(rng.choices(values, k=n_files))
        for _ in range(iterations)
    ]
    means.sort()
    tail = (1 - confidence) / 2
    return {
        "n_files": n_files,
        "iterations": iterations,
        "mean": statistics.mean(values),
        "std": statistics.stdev(values),
        "ci_low": _percentile(means, tail),
        "ci_high": _percentile(means, 1 - tail),
    }


def summarize_seed_metrics(seed_values: Mapping[int, float]) -> dict[str, float | int]:
    """Summarize independent seed-level metrics as mean and sample standard deviation."""
    values = [float(value) for value in seed_values.values()]
    if len(values) < 2:
        raise ValueError("at least two completed random seeds are required")
    if any(not math.isfinite(value) for value in values):
        raise ValueError("seed metrics must be finite")
    return {
        "n_seeds": len(values),
        "mean": statistics.mean(values),
        "std": statistics.stdev(values),
    }


def paired_wilcoxon_by_file(
    model_scores: Mapping[str, float],
    baseline_scores: Mapping[str, float],
    alternative: str = "greater",
) -> dict[str, float | int]:
    """Run a paired file-level Wilcoxon test; requires SciPy at call time."""
    if set(model_scores) != set(baseline_scores) or len(model_scores) < 2:
        raise ValueError("paired score maps must have the same two-or-more file keys")
    if alternative not in {"two-sided", "less", "greater"}:
        raise ValueError("alternative must be 'two-sided', 'less', or 'greater'")
    model_values = [float(model_scores[name]) for name in sorted(model_scores)]
    baseline_values = [float(baseline_scores[name]) for name in sorted(baseline_scores)]
    if any(not math.isfinite(value) for value in model_values + baseline_values):
        raise ValueError("file scores must be finite")
    try:
        from scipy.stats import wilcoxon
    except ImportError as exc:
        raise RuntimeError("SciPy is required for paired Wilcoxon testing") from exc
    result = wilcoxon(
        model_values,
        baseline_values,
        alternative=alternative,
        zero_method="wilcox",
        method="auto",
    )
    return {
        "n_files": len(model_values),
        "statistic": float(result.statistic),
        "p_value": float(result.pvalue),
    }


def count_model_parameters(model: object) -> dict[str, int]:
    """Count total and trainable parameters on a torch-like model."""
    parameters = model.parameters()
    total = 0
    trainable = 0
    for parameter in parameters:
        count = int(parameter.numel())
        total += count
        if parameter.requires_grad:
            trainable += count
    return {"total": total, "trainable": trainable}


def _percentile(sorted_values: Sequence[float], quantile: float) -> float:
    position = (len(sorted_values) - 1) * quantile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return sorted_values[lower]
    weight = position - lower
    return sorted_values[lower] * (1 - weight) + sorted_values[upper] * weight


def holm_bonferroni(p_values: Mapping[str, float]) -> dict[str, float]:
    """Return Holm-adjusted p-values while retaining the input comparison names."""
    if not p_values:
        return {}
    if any(not math.isfinite(p) or p < 0 or p > 1 for p in p_values.values()):
        raise ValueError("p-values must be finite and between zero and one")
    ranked = sorted(p_values.items(), key=lambda item: item[1])
    adjusted: dict[str, float] = {}
    running_max = 0.0
    count = len(ranked)
    for rank, (name, p_value) in enumerate(ranked):
        running_max = max(running_max, (count - rank) * p_value)
        adjusted[name] = min(1.0, running_max)
    return adjusted


def benchmark_callable(
    function: Callable[[], object],
    warmup: int = 5,
    repeats: int = 30,
    synchronize: Callable[[], None] | None = None,
    reset_peak_memory: Callable[[], None] | None = None,
    peak_memory_bytes: Callable[[], int] | None = None,
    metadata: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Benchmark a complete callable; synchronization can wrap CUDA operations."""
    if warmup < 0 or repeats < 1:
        raise ValueError("warmup must be non-negative and repeats must be positive")
    sync = synchronize or (lambda: None)
    for _ in range(warmup):
        function()
    sync()
    if reset_peak_memory is not None:
        reset_peak_memory()
    durations_ms: list[float] = []
    for _ in range(repeats):
        sync()
        start = time.perf_counter_ns()
        function()
        sync()
        durations_ms.append((time.perf_counter_ns() - start) / 1_000_000)
    ordered = sorted(durations_ms)
    result: dict[str, object] = {
        "repeats": repeats,
        "mean_ms": statistics.mean(durations_ms),
        "median_ms": statistics.median(durations_ms),
        "p95_ms": _percentile(ordered, 0.95),
    }
    if peak_memory_bytes is not None:
        result["peak_memory_bytes"] = int(peak_memory_bytes())
    if metadata is not None:
        result["metadata"] = dict(metadata)
    return result
