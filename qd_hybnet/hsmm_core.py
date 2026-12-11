"""Data-driven HSMM prior estimation and online fixed-lag causal decoding."""

from __future__ import annotations

import math
from collections.abc import Sequence


def _extract_runs(labels: Sequence[int]) -> tuple[list[tuple[int, int]], list[int]]:
    """Return contiguous (class_id, length) runs and internal transition indices."""
    n = len(labels)
    if n == 0:
        return [], []
    runs: list[tuple[int, int]] = []
    change_indices: list[int] = []
    curr_cls = int(labels[0])
    start = 0
    for i in range(1, n):
        c = int(labels[i])
        if c != curr_cls:
            runs.append((curr_cls, i - start))
            change_indices.append(i)
            curr_cls = c
            start = i
    runs.append((curr_cls, n - start))
    return runs, change_indices


def estimate_hsmm_priors_from_labels(
    label_sequences: Sequence[Sequence[int]],
    num_classes: int = 12,
    min_grid_alignment: float = 0.95,
    laplace_alpha: float = 1.0,
    fallback_gridfree_stride: int = 20,
) -> dict:
    """Estimate Q, D_min, initial state, stay, and transition log-probabilities from training traces.

    Replaces manually chosen transition penalties and duration constants with MLE counts
    computed exclusively from training label sequences.
    """
    if not label_sequences:
        raise ValueError("label_sequences must not be empty.")
    if num_classes < 2:
        raise ValueError("num_classes must be at least 2.")

    all_transitions: list[int] = []
    all_runs: list[tuple[int, int]] = []
    for seq in label_sequences:
        runs, changes = _extract_runs(seq)
        all_runs.extend(runs)
        all_transitions.extend(changes)

    if not all_runs:
        raise ValueError("Training sequences contain no valid label runs.")

    if all_transitions:
        gcd_val = 0
        for idx in all_transitions:
            gcd_val = math.gcd(gcd_val, idx)
        aligned_ratio = (
            sum(1 for idx in all_transitions if gcd_val > 1 and (idx % gcd_val) == 0)
            / len(all_transitions)
        )
    else:
        gcd_val = 0
        aligned_ratio = 0.0

    if gcd_val >= 10 and aligned_ratio >= min_grid_alignment:
        q_est = int(gcd_val)
        grid_mode = "estimated_grid"
    else:
        q_est = max(1, int(fallback_gridfree_stride))
        grid_mode = "grid_free"

    min_run_steps = min(length for _, length in all_runs)
    mean_run_steps = sum(length for _, length in all_runs) / len(all_runs)
    # Use floor/max(1) so short segments still satisfy training lower duration bound
    d_min_est = max(1, min_run_steps // q_est)

    init_counts = [laplace_alpha] * num_classes
    stay_counts = [laplace_alpha] * num_classes
    trans_counts = [
        [laplace_alpha if c_to != c_from else 0.0 for c_to in range(num_classes)]
        for c_from in range(num_classes)
    ]

    for seq in label_sequences:
        n = len(seq)
        if n == 0:
            continue
        sampled = [int(seq[i]) for i in range(0, n, q_est)]
        if not sampled:
            continue
        first_c = sampled[0]
        if 0 <= first_c < num_classes:
            init_counts[first_c] += 1.0

        run_len = 1
        prev_c = sampled[0]
        for curr_c in sampled[1:]:
            if curr_c == prev_c:
                if run_len >= d_min_est:
                    stay_counts[prev_c] += 1.0
                run_len += 1
            else:
                if 0 <= prev_c < num_classes and 0 <= curr_c < num_classes:
                    trans_counts[prev_c][curr_c] += 1.0
                prev_c = curr_c
                run_len = 1

    init_total = sum(init_counts)
    log_init = [math.log(c / init_total) for c in init_counts]

    log_stay: list[float] = []
    log_trans: list[list[float]] = []
    neg_inf = -1e15
    for c_from in range(num_classes):
        row_total = stay_counts[c_from] + sum(trans_counts[c_from])
        log_stay.append(math.log(stay_counts[c_from] / row_total))
        row_logs = []
        for c_to in range(num_classes):
            if c_to == c_from:
                row_logs.append(neg_inf)
            else:
                row_logs.append(math.log(trans_counts[c_from][c_to] / row_total))
        log_trans.append(row_logs)

    return {
        "num_classes": num_classes,
        "Q_est": q_est,
        "grid_mode": grid_mode,
        "alignment_ratio": round(float(aligned_ratio), 6),
        "min_run_steps": int(min_run_steps),
        "mean_run_steps": round(float(mean_run_steps), 2),
        "D_min_est": int(d_min_est),
        "log_init": log_init,
        "log_stay": log_stay,
        "log_trans": log_trans,
    }


def _step_hsmm_trellis(
    scores: list[list[float]],
    log_obs: list[float],
    priors: dict,
    trans_scale: float = 1.0,
) -> tuple[list[list[float]], list[list[tuple[int, int]]]]:
    """Advance one frame in the (c, d) explicit-duration HSMM DP trellis."""
    c_num = priors["num_classes"]
    d_min = priors["D_min_est"]
    log_stay = priors["log_stay"]
    log_trans = priors["log_trans"]
    neg_inf = -1e15
    mature = d_min - 1

    next_scores = [[neg_inf] * d_min for _ in range(c_num)]
    frame_back: list[list[tuple[int, int]]] = [
        [(0, 0)] * d_min for _ in range(c_num)
    ]

    if d_min == 1:
        for c_new in range(c_num):
            emit = log_obs[c_new]
            best_val = scores[c_new][0] + trans_scale * log_stay[c_new]
            best_prev = c_new
            for c_prev in range(c_num):
                if c_prev == c_new:
                    continue
                cand = scores[c_prev][0] + trans_scale * log_trans[c_prev][c_new]
                if cand > best_val:
                    best_val = cand
                    best_prev = c_prev
            next_scores[c_new][0] = best_val + emit
            frame_back[c_new][0] = (best_prev, 0)
        return next_scores, frame_back

    # Pre-mature progression: deterministic continuation inside minimum duration
    for c_id in range(c_num):
        emit = log_obs[c_id]
        for d_idx in range(1, mature):
            next_scores[c_id][d_idx] = scores[c_id][d_idx - 1] + emit
            frame_back[c_id][d_idx] = (c_id, d_idx - 1)

        cand_grow = scores[c_id][mature - 1]
        cand_stay = scores[c_id][mature] + trans_scale * log_stay[c_id]
        if cand_stay >= cand_grow:
            next_scores[c_id][mature] = cand_stay + emit
            frame_back[c_id][mature] = (c_id, mature)
        else:
            next_scores[c_id][mature] = cand_grow + emit
            frame_back[c_id][mature] = (c_id, mature - 1)

    # Mature exit transitions into new class at run index d = 0
    for c_new in range(c_num):
        emit = log_obs[c_new]
        best_val = float("-inf")
        best_prev = 0 if c_new != 0 else 1
        for c_prev in range(c_num):
            if c_prev == c_new:
                continue
            if scores[c_prev][mature] <= neg_inf * 0.5:
                continue
            cand = scores[c_prev][mature] + trans_scale * log_trans[c_prev][c_new]
            if cand > best_val:
                best_val = cand
                best_prev = c_prev
        if math.isfinite(best_val):
            next_scores[c_new][0] = best_val + emit
            frame_back[c_new][0] = (best_prev, mature)
        else:
            next_scores[c_new][0] = neg_inf
            frame_back[c_new][0] = (best_prev, mature)

    return next_scores, frame_back


def decode_hsmm_fixed_lag(
    frame_probs: Sequence[Sequence[float]],
    priors: dict,
    lookahead_lag: int | None = 0,
    trans_scale: float = 1.0,
) -> list[int]:
    """Decode frame probabilities via MLE-calibrated ED-HSMM in causal fixed-lag or offline mode.

    Args:
        frame_probs: Sequence of shape (M, C) probability rows.
        priors: Dictionary produced by ``estimate_hsmm_priors_from_labels``.
        lookahead_lag: Number of future frames allowed before emitting frame m - lag.
            Set ``0`` for zero future frame lag, ``>= 1`` for bounded lag, or ``None`` for offline.
        trans_scale: Optional multiplier on learned log transition terms (default ``1.0``).
    """
    m_len = len(frame_probs)
    if m_len == 0:
        return []
    c_num = priors["num_classes"]
    d_min = priors["D_min_est"]
    log_init = priors["log_init"]
    neg_inf = -1e15
    eps = 1e-12

    scores = [[neg_inf] * d_min for _ in range(c_num)]
    first_obs = frame_probs[0]
    for c_id in range(c_num):
        scores[c_id][0] = log_init[c_id] + math.log(max(float(first_obs[c_id]), eps))

    back_history: list[list[list[tuple[int, int]]]] = []
    frame_preds = [0] * m_len

    def _best_state(sc: list[list[float]]) -> tuple[int, int]:
        best_val = neg_inf
        best_pair = (0, 0)
        for c_id in range(c_num):
            for d_idx in range(d_min):
                v = sc[c_id][d_idx]
                if v > best_val:
                    best_val = v
                    best_pair = (c_id, d_idx)
        return best_pair

    if lookahead_lag == 0:
        frame_preds[0] = _best_state(scores)[0]

    for m in range(1, m_len):
        obs_m = [math.log(max(float(p), eps)) for p in frame_probs[m]]
        scores, frame_back = _step_hsmm_trellis(scores, obs_m, priors, trans_scale=trans_scale)
        back_history.append(frame_back)

        if lookahead_lag is not None:
            emit_idx = m - lookahead_lag
            if emit_idx >= 0:
                bc, bd = _best_state(scores)
                for k in range(m, emit_idx, -1):
                    bc, bd = back_history[k - 1][bc][bd]
                frame_preds[emit_idx] = bc

    bc, bd = _best_state(scores)
    if lookahead_lag is None:
        tail_stop = 0
    else:
        tail_stop = max(0, m_len - lookahead_lag)

    for k in range(m_len - 1, tail_stop - 1, -1):
        frame_preds[k] = bc
        if k > 0:
            bc, bd = back_history[k - 1][bc][bd]

    return frame_preds


def expand_frames_to_steps(
    frame_preds: Sequence[int], step_size: int, target_len: int | None = None
) -> list[int]:
    """Expand frame predictions by repeating each entry step_size times and fitting target_len."""
    out: list[int] = []
    for pred in frame_preds:
        out.extend([int(pred)] * step_size)
    if target_len is None:
        return out
    if len(out) >= target_len:
        return out[:target_len]
    if not out:
        return [0] * target_len
    return out + [out[-1]] * (target_len - len(out))