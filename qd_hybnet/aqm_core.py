"""Trace-driven discrete-time queue and Active Queue Management (AQM) simulator."""

import math


STATIC_RED_PROFILE = (0.25, 0.70, 0.12)

REGIME_RED_PROFILES = (
    # Regime I (S0-S3): transient traffic
    (0.28, 0.72, 0.10),
    # Regime II (S4-S7): sustained high-flow (proactive bufferbloat control)
    (0.15, 0.50, 0.22),
    # Regime III (S8-S11): bursty traffic (burst-headroom tolerance)
    (0.35, 0.78, 0.08),
)


def _percentile(sorted_vals, q_pct):
    """Compute linear-interpolated percentile on a pre-sorted sequence."""
    if not sorted_vals:
        return 0.0
    pos = (len(sorted_vals) - 1) * (q_pct / 100.0)
    lo = int(math.floor(pos))
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def infer_trace_queue_params(v_in, v_out, q_obs):
    """Infer bottleneck service capacity v_cap and reference buffer size B_max from a trace."""
    congested_out = sorted(float(vo) for vo, qv in zip(v_out, q_obs) if float(qv) > 0.0)
    if congested_out:
        v_cap = max(1.0, _percentile(congested_out, 95.0))
    else:
        all_out = [float(vo) for vo in v_out]
        v_cap = max(1.0, max(all_out) if all_out else 1.0)

    q_sorted = sorted(max(0.0, float(qv)) for qv in q_obs)
    max_q = q_sorted[-1] if q_sorted else 0.0
    p99_q = _percentile(q_sorted, 99.0)
    b_max = max(1.25 * max_q, 2.5 * p99_q, 1e5)
    return float(v_cap), float(b_max)


def _regime_thresholds(regime_probs, b_max, load_ratio=0.5):
    """Blend RED thresholds smoothly from 3-regime probabilities and normalized load [0, 1]."""
    p0, p1, p2 = regime_probs
    total = p0 + p1 + p2
    if total <= 0.0:
        p0, p1, p2 = 1.0, 0.0, 0.0
    else:
        p0, p1, p2 = p0 / total, p1 / total, p2 / total

    r0, r1, r2 = REGIME_RED_PROFILES
    min_ratio = p0 * r0[0] + p1 * r1[0] + p2 * r2[0]
    max_ratio = p0 * r0[1] + p1 * r1[1] + p2 * r2[1]
    max_p = p0 * r0[2] + p1 * r1[2] + p2 * r2[2]

    # Slightly tighten early marking at higher intra-regime load (0..3)
    load_scale = 1.0 - 0.12 * max(0.0, min(1.0, float(load_ratio)))
    min_th = max(1.0, min_ratio * load_scale * b_max)
    max_th = max(min_th + 1.0, max_ratio * load_scale * b_max)
    return min_th, max_th, max_p


def _compute_red_drop_prob(q_avg, min_th, max_th, max_p):
    """Piecewise-linear Gentle RED early drop/mark probability."""
    if q_avg <= min_th:
        return 0.0
    if q_avg < max_th:
        return max_p * (q_avg - min_th) / max(1e-6, max_th - min_th)
    if q_avg < 2.0 * max_th:
        gentle = max_p + (1.0 - max_p) * (q_avg - max_th) / max(1e-6, max_th)
        return min(1.0, gentle)
    return 1.0


def _probs_from_label(label_idx):
    cls_id = int(label_idx)
    reg = max(0, min(2, cls_id // 4))
    probs = [0.0, 0.0, 0.0]
    probs[reg] = 1.0
    load_ratio = (cls_id % 4) / 3.0
    return probs, load_ratio


def _regime_from_class_probs(cls_probs):
    p_r0 = sum(float(cls_probs[c]) for c in range(0, 4))
    p_r1 = sum(float(cls_probs[c]) for c in range(4, 8))
    p_r2 = sum(float(cls_probs[c]) for c in range(8, 12))
    exp_load = sum(float(cls_probs[c]) * ((c % 4) / 3.0) for c in range(12))
    total = sum(float(x) for x in cls_probs)
    if total > 0.0:
        exp_load /= total
    return (p_r0, p_r1, p_r2), exp_load


def _normalize_regime_signal(reg_probs, load_ratio=0.5):
    p0, p1, p2 = float(reg_probs[0]), float(reg_probs[1]), float(reg_probs[2])
    total = p0 + p1 + p2
    if total <= 0.0:
        return (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0), float(load_ratio)
    return (p0 / total, p1 / total, p2 / total), float(load_ratio)


def causal_step_regime_schedule(
    n_steps,
    step_probs=None,
    step_labels=None,
    completed_frame_probs=None,
    completed_frame_labels=None,
    step_regime_probs=None,
    completed_frame_regime_probs=None,
    Q=100,
    lookahead_lag=0,
):
    """Build strictly causal per-step (regime_probs, load_ratio) signals with zero future lookahead.

    Frame-level predictions emitted after frame m completes at step (m+1)*Q - 1 are applied
    with delay ``(1 + lookahead_lag) * Q`` steps so no future sample is ever accessed.
    """
    if step_probs is not None:
        return [_regime_from_class_probs(p) for p in step_probs[:n_steps]]
    if step_regime_probs is not None:
        return [_normalize_regime_signal(p, 0.5) for p in step_regime_probs[:n_steps]]
    if step_labels is not None:
        label_cache = [_probs_from_label(c) for c in range(12)]
        return [label_cache[int(c)] for c in step_labels[:n_steps]]

    neutral = ((1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0), 0.5)
    if completed_frame_probs is not None:
        frame_signals = [_regime_from_class_probs(p) for p in completed_frame_probs]
    elif completed_frame_regime_probs is not None:
        frame_signals = [_normalize_regime_signal(p, 0.5) for p in completed_frame_regime_probs]
    elif completed_frame_labels is not None:
        frame_signals = [_probs_from_label(c) for c in completed_frame_labels]
    else:
        return [neutral] * n_steps

    warmup_steps = min(n_steps, Q * (1 + max(0, int(lookahead_lag))))
    schedule = [neutral] * warmup_steps
    n_frames_avail = len(frame_signals)
    for t_start in range(warmup_steps, n_steps, Q):
        m_prev = min((t_start // Q) - 1 - max(0, int(lookahead_lag)), n_frames_avail - 1)
        sig = frame_signals[m_prev] if m_prev >= 0 else neutral
        chunk_len = min(Q, n_steps - t_start)
        schedule.extend([sig] * chunk_len)
    return schedule


def simulate_aqm_trace(
    v_in,
    v_cap,
    b_max,
    policy="drop_tail",
    causal_schedule=None,
    ewma_w=0.05,
    bloat_fraction=0.60,
    conf_threshold=None,
):
    """Simulate a causal discrete-time router queue under Drop-Tail, Static RED, or Adaptive AQM.

    When ``conf_threshold`` is provided under ``policy="adaptive_regime"``, steps whose maximum
    predicted regime probability falls below ``conf_threshold`` fall back cleanly to Static RED.
    """
    n = len(v_in)
    if n == 0:
        raise ValueError("v_in must be non-empty.")

    q_curr = 0.0
    q_avg = 0.0
    total_arrived = 0.0
    total_served = 0.0
    total_early_dropped = 0.0
    total_tail_dropped = 0.0
    bloat_steps = 0
    fallback_steps = 0
    q_history = []
    bloat_limit = bloat_fraction * b_max
    s_min_r, s_max_r, s_max_p = STATIC_RED_PROFILE

    for t in range(n):
        arr = max(0.0, float(v_in[t]))
        total_arrived += arr
        q_avg = (1.0 - ewma_w) * q_avg + ewma_w * q_curr

        if policy == "drop_tail":
            early_p = 0.0
        elif policy == "static_red":
            early_p = _compute_red_drop_prob(
                q_avg, s_min_r * b_max, s_max_r * b_max, s_max_p
            )
        elif policy == "adaptive_regime":
            if causal_schedule is None:
                reg_p, load_r = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0), 0.5
            else:
                reg_p, load_r = causal_schedule[t]
            if conf_threshold is not None and max(reg_p) < conf_threshold:
                fallback_steps += 1
                early_p = _compute_red_drop_prob(
                    q_avg, s_min_r * b_max, s_max_r * b_max, s_max_p
                )
            else:
                min_th, max_th, max_p = _regime_thresholds(reg_p, b_max, load_ratio=load_r)
                early_p = _compute_red_drop_prob(q_avg, min_th, max_th, max_p)
        else:
            raise ValueError(f"Unknown AQM policy: {policy}")

        early_drop = arr * early_p
        admitted = arr - early_drop
        avail = q_curr + admitted
        served = min(avail, v_cap)
        q_after = avail - served
        tail_drop = max(0.0, q_after - b_max)
        q_curr = min(b_max, q_after)

        total_early_dropped += early_drop
        total_tail_dropped += tail_drop
        total_served += served
        if q_curr > bloat_limit:
            bloat_steps += 1
        q_history.append(q_curr)

    q_sorted = sorted(q_history)
    denom = max(1e-6, total_arrived)
    return {
        "mean_queue": round(sum(q_history) / n, 2),
        "p95_queue": round(_percentile(q_sorted, 95.0), 2),
        "p99_queue": round(_percentile(q_sorted, 99.0), 2),
        "overflow_drop_pct": round((total_tail_dropped / denom) * 100.0, 4),
        "early_aqm_drop_pct": round((total_early_dropped / denom) * 100.0, 4),
        "total_drop_pct": round(
            ((total_tail_dropped + total_early_dropped) / denom) * 100.0, 4
        ),
        "goodput_pct": round((total_served / denom) * 100.0, 4),
        "bloat_violation_pct": round((bloat_steps / n) * 100.0, 2),
        "fallback_rate_pct": round((fallback_steps / n) * 100.0, 2),
    }
