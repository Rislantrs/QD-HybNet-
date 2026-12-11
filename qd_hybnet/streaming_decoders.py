"""Strictly causal zero-lookahead streaming post-processors and changepoint decoders.

All decoders operate strictly causally at step resolution (no future samples accessed):
1. Causal EMA probability smoothing
2. Adaptive dual-threshold margin hysteresis
3. Continuous step-level (Q=1) sticky Markov MAP forward filter
4. Bayesian Online Change Point Detection (BOCPD; Adams & MacKay, 2007)
5. Hybrid BOCPD + adaptive margin hysteresis
"""

from __future__ import annotations

import math
from collections.abc import Sequence

try:
    import numpy as np
except ImportError:
    np = None


def _to_float_rows(probs: Sequence[Sequence[float]]) -> list[list[float]]:
    if np is not None and isinstance(probs, np.ndarray):
        return probs.tolist()
    return [[float(v) for v in row] for row in probs]


def extract_label_segments(seq: Sequence[int]) -> list[tuple[int, int, int]]:
    """Return contiguous (class_id, start_idx, end_idx_exclusive) segments."""
    n = len(seq)
    if n == 0:
        return []
    segs: list[tuple[int, int, int]] = []
    curr = int(seq[0])
    start = 0
    for i in range(1, n):
        val = int(seq[i])
        if val != curr:
            segs.append((curr, start, i))
            curr = val
            start = i
    segs.append((curr, start, n))
    return segs


def fast_segment_f1(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    iou_thresh: float = 0.5,
) -> float:
    """Compute exact Segment F1 (%) for disjoint label partitions in O(N_true + N_pred)."""
    if np is not None and isinstance(y_true, np.ndarray) and isinstance(y_pred, np.ndarray):
        n = len(y_true)
        if n == 0:
            return 100.0
        ch_t = np.flatnonzero(y_true[1:] != y_true[:-1]) + 1
        ts_arr = np.concatenate(([0], ch_t))
        te_arr = np.concatenate((ch_t, [n]))
        tc_arr = y_true[ts_arr]

        ch_p = np.flatnonzero(y_pred[1:] != y_pred[:-1]) + 1
        ps_arr = np.concatenate(([0], ch_p))
        pe_arr = np.concatenate((ch_p, [n]))
        pc_arr = y_pred[ps_arr]

        n_true = len(ts_arr)
        n_pred = len(ps_arr)
        true_segs = list(zip(tc_arr.tolist(), ts_arr.tolist(), te_arr.tolist()))
        pred_segs = list(zip(pc_arr.tolist(), ps_arr.tolist(), pe_arr.tolist()))
    else:
        true_segs = extract_label_segments(y_true)
        pred_segs = extract_label_segments(y_pred)
        n_true = len(true_segs)
        n_pred = len(pred_segs)

    if n_true == 0 and n_pred == 0:
        return 100.0
    if n_true == 0 or n_pred == 0:
        return 0.0

    # For iou_thresh >= 0.5, two-pointer sweep matches exact bipartite IoU
    tp = 0
    j = 0
    matched_true: set[int] = set()
    for pc, ps, pe in pred_segs:
        while j < n_true and true_segs[j][2] <= ps:
            j += 1
        k = j
        best_iou = 0.0
        best_idx = -1
        while k < n_true and true_segs[k][1] < pe:
            if k not in matched_true and true_segs[k][0] == pc:
                ts, te = true_segs[k][1], true_segs[k][2]
                inter = min(pe, te) - max(ps, ts)
                if inter > 0:
                    union = max(pe, te) - min(ps, ts)
                    iou = inter / max(1, union)
                    if iou > best_iou:
                        best_iou = iou
                        best_idx = k
            k += 1
        if best_iou >= iou_thresh and best_idx != -1:
            tp += 1
            matched_true.add(best_idx)

    prec = tp / max(1, n_pred)
    rec = tp / max(1, n_true)
    return round((2.0 * prec * rec / max(1e-12, prec + rec)) * 100.0, 2)


def _fast_macro_f1_pct(y_true, y_pred, num_classes: int = 12) -> float:
    """Compute unweighted Macro F1 (%) cleanly without sklearn overhead."""
    if np is not None and isinstance(y_true, np.ndarray) and isinstance(y_pred, np.ndarray):
        idx = y_true.astype(np.int64) * num_classes + y_pred.astype(np.int64)
        cm = np.bincount(idx, minlength=num_classes * num_classes).reshape(num_classes, num_classes)
        tp = np.diag(cm).astype(np.float64)
        col_sum = cm.sum(axis=0).astype(np.float64)
        row_sum = cm.sum(axis=1).astype(np.float64)
        present = row_sum > 0
        denom = 2.0 * tp + (col_sum - tp) + (row_sum - tp)
        f1s = np.where((denom > 0) & present, (2.0 * tp) / np.maximum(denom, 1e-12), 0.0)
        n_present = int(present.sum())
        return float(f1s[present].mean() * 100.0) if n_present > 0 else 0.0

    cm = [[0] * num_classes for _ in range(num_classes)]
    for yt, yp in zip(y_true, y_pred):
        cm[int(yt)][int(yp)] += 1
    f1_sum = 0.0
    n_present = 0
    for c in range(num_classes):
        tp = cm[c][c]
        row_sum = sum(cm[c])
        if row_sum == 0:
            continue
        col_sum = sum(cm[r][c] for r in range(num_classes))
        denom = col_sum + row_sum
        f1_sum += (2.0 * tp / denom) if denom > 0 else 0.0
        n_present += 1
    return (f1_sum / max(1, n_present)) * 100.0


def decode_causal_ema(
    step_probs: Sequence[Sequence[float]],
    alpha: float = 0.08,
    return_probs: bool = False,
):
    """Strictly causal exponential moving average smoothing over step probabilities."""
    a = max(1e-4, min(1.0, float(alpha)))
    one_m_a = 1.0 - a
    if np is not None and isinstance(step_probs, np.ndarray):
        n, c = step_probs.shape
        if n == 0:
            empty_p = np.zeros(0, dtype=np.int64)
            return (empty_p, np.zeros((0, c), dtype=np.float32)) if return_probs else empty_p
        # Fast Python inner row recurrence into preallocated array
        p_arr = np.asarray(step_probs, dtype=np.float64)
        out_probs = np.empty_like(p_arr)
        ema = p_arr[0].copy()
        out_probs[0] = ema
        for t in range(1, n):
            ema = a * p_arr[t] + one_m_a * ema
            out_probs[t] = ema
        preds = np.argmax(out_probs, axis=1).astype(np.int64)
        return (preds, out_probs.astype(np.float32)) if return_probs else preds

    rows = _to_float_rows(step_probs)
    if not rows:
        return ([], []) if return_probs else []
    c_num = len(rows[0])
    ema = list(rows[0])
    preds = [max(range(c_num), key=ema.__getitem__)]
    smoothed = [list(ema)] if return_probs else []
    for row in rows[1:]:
        ema = [a * row[c] + one_m_a * ema[c] for c in range(c_num)]
        preds.append(max(range(c_num), key=ema.__getitem__))
        if return_probs:
            smoothed.append(list(ema))
    return (preds, smoothed) if return_probs else preds


def decode_causal_hysteresis(
    step_probs: Sequence[Sequence[float]],
    margin: float = 0.12,
    k_consec: int = 12,
    fast_conf: float = 0.88,
    fast_k: int = 3,
    min_dwell: int = 0,
):
    """Strictly causal adaptive dual-threshold margin hysteresis state machine.

    Switches class only when a challenger exceeds the active state's probability by ``margin``
    for ``k_consec`` consecutive steps (or ``fast_k`` steps when confidence >= ``fast_conf``).
    """
    rows = _to_float_rows(step_probs)
    if not rows:
        return np.zeros(0, dtype=np.int64) if np is not None and isinstance(step_probs, np.ndarray) else []

    c_num = len(rows[0])
    curr_c = max(range(c_num), key=rows[0].__getitem__)
    cand_c = curr_c
    streak = 0
    dwell = 1
    preds = [curr_c]

    m_req = float(margin)
    k_std = max(1, int(k_consec))
    k_fast = max(1, min(k_std, int(fast_k)))
    f_conf = float(fast_conf)
    dwell_req = max(0, int(min_dwell))

    for row in rows[1:]:
        top_c = 0
        top_p = row[0]
        for c in range(1, c_num):
            val = row[c]
            if val > top_p:
                top_p = val
                top_c = c

        if top_c == curr_c or dwell < dwell_req:
            cand_c = curr_c
            streak = 0
            dwell += 1
        else:
            gap = top_p - row[curr_c]
            if gap >= m_req:
                if top_c == cand_c:
                    streak += 1
                else:
                    cand_c = top_c
                    streak = 1
                needed = k_fast if top_p >= f_conf else k_std
                if streak >= needed:
                    curr_c = cand_c
                    cand_c = curr_c
                    streak = 0
                    dwell = 1
                else:
                    dwell += 1
            else:
                cand_c = curr_c
                streak = 0
                dwell += 1
        preds.append(curr_c)

    if np is not None and isinstance(step_probs, np.ndarray):
        return np.asarray(preds, dtype=np.int64)
    return preds


def decode_causal_sticky_markov(
    step_probs: Sequence[Sequence[float]],
    switch_penalty: float = 2.5,
    log_stay: Sequence[float] | None = None,
    log_trans: Sequence[Sequence[float]] | None = None,
):
    """Strictly causal Q=1 step-level sticky Markov / forward MAP filter (lag=0 steps)."""
    eps = 1e-9
    pen = float(switch_penalty)
    if np is not None and isinstance(step_probs, np.ndarray):
        p_arr = np.clip(np.asarray(step_probs, dtype=np.float64), eps, 1.0)
        n, c_num = p_arr.shape
        if n == 0:
            return np.zeros(0, dtype=np.int64)
        log_obs = np.log(p_arr)
        stay_v = np.asarray(log_stay, dtype=np.float64) if log_stay is not None else np.zeros(c_num, dtype=np.float64)
        if log_trans is not None:
            trans_m = np.asarray(log_trans, dtype=np.float64) - pen
        else:
            trans_m = np.full((c_num, c_num), -pen, dtype=np.float64)
        np.fill_diagonal(trans_m, -1e15)

        v = log_obs[0].copy()
        v -= np.max(v)
        preds = np.empty(n, dtype=np.int64)
        preds[0] = int(np.argmax(v))
        for t in range(1, n):
            stay_cand = v + stay_v
            switch_cand = np.max(v[:, None] + trans_m, axis=0)
            v = log_obs[t] + np.maximum(stay_cand, switch_cand)
            v -= np.max(v)
            preds[t] = int(np.argmax(v))
        return preds

    rows = _to_float_rows(step_probs)
    if not rows:
        return []
    c_num = len(rows[0])
    stay_l = list(log_stay) if log_stay is not None else [0.0] * c_num
    v = [math.log(max(eps, p)) for p in rows[0]]
    v_max = max(v)
    v = [val - v_max for val in v]
    preds = [max(range(c_num), key=v.__getitem__)]

    for row in rows[1:]:
        new_v = [0.0] * c_num
        for c_to in range(c_num):
            best = v[c_to] + stay_l[c_to]
            for c_from in range(c_num):
                if c_from == c_to:
                    continue
                t_term = (log_trans[c_from][c_to] if log_trans is not None else 0.0) - pen
                cand = v[c_from] + t_term
                if cand > best:
                    best = cand
            new_v[c_to] = best + math.log(max(eps, row[c_to]))
        m_val = max(new_v)
        v = [val - m_val for val in new_v]
        preds.append(max(range(c_num), key=v.__getitem__))

    return preds


def decode_causal_bocpd(
    step_probs: Sequence[Sequence[float]],
    hazard: float = 1.0 / 1200.0,
    dirichlet_alpha: float = 1.0,
    max_run: int = 48,
    max_tail_n: float = 300.0,
    return_probs: bool = False,
):
    """Strictly causal Soft Categorical-Dirichlet BOCPD (Adams & MacKay, 2007).

    Maintains a truncated run-length distribution ``w[0..max_run-1]`` where ``max_run - 1`` acts
    as an absorbing stationary tail bucket so long steady segments pool evidence without dropping
    run-length history while sharp regime shifts immediately spawn mass at ``r = 0``.
    """
    h = max(1e-6, min(0.5, float(hazard)))
    one_m_h = 1.0 - h
    a0 = max(1e-3, float(dirichlet_alpha))
    r_cap = max(4, int(max_run))
    tail_cap = max(float(r_cap), float(max_tail_n))

    if np is not None and isinstance(step_probs, np.ndarray):
        p_arr = np.asarray(step_probs, dtype=np.float64)
        n, c_num = p_arr.shape
        if n == 0:
            empty_p = np.zeros(0, dtype=np.int64)
            return (empty_p, np.zeros((0, c_num), dtype=np.float32)) if return_probs else empty_p

        a_prior = a0 / c_num
        w = np.zeros(r_cap, dtype=np.float64)
        w[0] = 1.0
        counts = np.zeros((r_cap, c_num), dtype=np.float64)
        n_obs = np.zeros(r_cap, dtype=np.float64)

        preds = np.empty(n, dtype=np.int64)
        out_probs = np.empty((n, c_num), dtype=np.float32) if return_probs else None

        for t in range(n):
            p_t = p_arr[t]
            denom = a0 + n_obs
            pred_mat = (counts + a_prior) / denom[:, None]
            lik = pred_mat @ p_t

            joint = w * lik
            tot_j = float(joint.sum())
            if tot_j <= 1e-30:
                w.fill(0.0)
                w[0] = 1.0
                joint = w.copy()
                tot_j = 1.0

            w_new = np.empty(r_cap, dtype=np.float64)
            w_new[0] = h * tot_j
            w_new[1:-1] = one_m_h * joint[:-2]
            j_m2 = float(joint[-2])
            j_m1 = float(joint[-1])
            tail_j = j_m2 + j_m1
            w_new[-1] = one_m_h * tail_j
            w = w_new / max(1e-30, float(w_new.sum()))

            new_counts = np.empty((r_cap, c_num), dtype=np.float64)
            new_n = np.empty(r_cap, dtype=np.float64)
            new_counts[0] = p_t
            new_n[0] = 1.0
            new_counts[1:-1] = counts[:-2] + p_t
            new_n[1:-1] = n_obs[:-2] + 1.0

            if tail_j > 1e-30:
                blend = (j_m2 * counts[-2] + j_m1 * counts[-1]) / tail_j
                avg_n = (j_m2 * n_obs[-2] + j_m1 * n_obs[-1]) / tail_j
                if avg_n + 1.0 > tail_cap:
                    scale = (tail_cap - 1.0) / max(1.0, avg_n)
                    blend = blend * scale
                    avg_n = tail_cap - 1.0
                new_counts[-1] = blend + p_t
                new_n[-1] = avg_n + 1.0
            else:
                new_counts[-1] = p_t
                new_n[-1] = 1.0

            counts = new_counts
            n_obs = new_n

            post_mat = (counts + a_prior) / (a0 + n_obs)[:, None]
            post_p = w @ post_mat
            preds[t] = int(np.argmax(post_p))
            if return_probs:
                out_probs[t] = post_p

        return (preds, out_probs) if return_probs else preds

    rows = _to_float_rows(step_probs)
    if not rows:
        return ([], []) if return_probs else []
    c_num = len(rows[0])
    a_prior = a0 / c_num
    w = [0.0] * r_cap
    w[0] = 1.0
    counts = [[0.0] * c_num for _ in range(r_cap)]
    n_obs = [0.0] * r_cap
    preds = []
    out_probs_l = []

    for p_t in rows:
        lik = [0.0] * r_cap
        for r in range(r_cap):
            if w[r] <= 0.0:
                continue
            denom = a0 + n_obs[r]
            s_val = 0.0
            for c in range(c_num):
                s_val += ((counts[r][c] + a_prior) / denom) * p_t[c]
            lik[r] = s_val

        joint = [w[r] * lik[r] for r in range(r_cap)]
        tot_j = sum(joint)
        if tot_j <= 1e-30:
            joint = [1.0] + [0.0] * (r_cap - 1)
            tot_j = 1.0

        w_new = [0.0] * r_cap
        w_new[0] = h * tot_j
        for r in range(1, r_cap - 1):
            w_new[r] = one_m_h * joint[r - 1]
        j_m2 = joint[-2]
        j_m1 = joint[-1]
        tail_j = j_m2 + j_m1
        w_new[-1] = one_m_h * tail_j
        w_sum = max(1e-30, sum(w_new))
        w = [val / w_sum for val in w_new]

        new_counts = [[0.0] * c_num for _ in range(r_cap)]
        new_n = [0.0] * r_cap
        new_counts[0] = list(p_t)
        new_n[0] = 1.0
        for r in range(1, r_cap - 1):
            new_counts[r] = [counts[r - 1][c] + p_t[c] for c in range(c_num)]
            new_n[r] = n_obs[r - 1] + 1.0

        if tail_j > 1e-30:
            blend = [(j_m2 * counts[-2][c] + j_m1 * counts[-1][c]) / tail_j for c in range(c_num)]
            avg_n = (j_m2 * n_obs[-2] + j_m1 * n_obs[-1]) / tail_j
            if avg_n + 1.0 > tail_cap:
                scale = (tail_cap - 1.0) / max(1.0, avg_n)
                blend = [b * scale for b in blend]
                avg_n = tail_cap - 1.0
            new_counts[-1] = [blend[c] + p_t[c] for c in range(c_num)]
            new_n[-1] = avg_n + 1.0
        else:
            new_counts[-1] = list(p_t)
            new_n[-1] = 1.0

        counts = new_counts
        n_obs = new_n

        post_p = [0.0] * c_num
        for r in range(r_cap):
            if w[r] <= 0.0:
                continue
            denom = a0 + n_obs[r]
            wr = w[r]
            for c in range(c_num):
                post_p[c] += wr * ((counts[r][c] + a_prior) / denom)
        preds.append(max(range(c_num), key=post_p.__getitem__))
        if return_probs:
            out_probs_l.append(post_p)

    return (preds, out_probs_l) if return_probs else preds


def decode_causal_bocpd_hysteresis(
    step_probs: Sequence[Sequence[float]],
    hazard: float = 1.0 / 1200.0,
    dirichlet_alpha: float = 1.0,
    max_run: int = 48,
    margin: float = 0.08,
    k_consec: int = 6,
    fast_conf: float = 0.85,
    fast_k: int = 2,
):
    """Two-stage step-causal decoder: BOCPD posterior pooling followed by margin hysteresis."""
    _, post_probs = decode_causal_bocpd(
        step_probs,
        hazard=hazard,
        dirichlet_alpha=dirichlet_alpha,
        max_run=max_run,
        return_probs=True,
    )
    preds = decode_causal_hysteresis(
        post_probs,
        margin=margin,
        k_consec=k_consec,
        fast_conf=fast_conf,
        fast_k=fast_k,
    )
    return preds, post_probs


def apply_causal_decoder(
    probs_list: Sequence[Sequence[Sequence[float]]],
    decoder_key: str,
    params: dict | None = None,
    train_priors: dict | None = None,
):
    """Apply a named causal step-level decoder across trace probability arrays."""
    cfg = params or {}
    preds_list = []
    smooth_probs_list = []

    for pr in probs_list:
        if decoder_key == "step_raw":
            if np is not None and isinstance(pr, np.ndarray):
                pred = np.argmax(pr, axis=1).astype(np.int64)
            else:
                pred = [max(range(len(r)), key=r.__getitem__) for r in pr]
            sm = pr
        elif decoder_key == "ema":
            pred, sm = decode_causal_ema(pr, alpha=cfg.get("alpha", 0.08), return_probs=True)
        elif decoder_key == "hysteresis":
            pred = decode_causal_hysteresis(
                pr,
                margin=cfg.get("margin", 0.12),
                k_consec=cfg.get("k_consec", 12),
                fast_conf=cfg.get("fast_conf", 0.88),
                fast_k=cfg.get("fast_k", 3),
            )
            sm = pr
        elif decoder_key == "sticky_markov":
            log_stay = train_priors.get("log_stay") if train_priors else None
            log_trans = train_priors.get("log_trans") if train_priors else None
            pred = decode_causal_sticky_markov(
                pr,
                switch_penalty=cfg.get("switch_penalty", 2.5),
                log_stay=log_stay,
                log_trans=log_trans,
            )
            sm = pr
        elif decoder_key == "bocpd":
            pred, sm = decode_causal_bocpd(
                pr,
                hazard=cfg.get("hazard", 1.0 / 1200.0),
                dirichlet_alpha=cfg.get("dirichlet_alpha", 1.0),
                max_run=cfg.get("max_run", 48),
                return_probs=True,
            )
        elif decoder_key == "bocpd_hysteresis":
            pred, sm = decode_causal_bocpd_hysteresis(
                pr,
                hazard=cfg.get("hazard", 1.0 / 1200.0),
                dirichlet_alpha=cfg.get("dirichlet_alpha", 1.0),
                max_run=cfg.get("max_run", 48),
                margin=cfg.get("margin", 0.08),
                k_consec=cfg.get("k_consec", 6),
                fast_conf=cfg.get("fast_conf", 0.85),
                fast_k=cfg.get("fast_k", 2),
            )
        else:
            raise ValueError(f"Unknown decoder_key: {decoder_key}")
        preds_list.append(pred)
        smooth_probs_list.append(sm)

    return preds_list, smooth_probs_list


def _concat_seq_list(seq_list):
    if np is not None and seq_list and isinstance(seq_list[0], np.ndarray):
        return np.concatenate(seq_list)
    out = []
    for s in seq_list:
        out.extend(s)
    return out


def tune_causal_decoders_on_val(
    val_probs_list: Sequence[Sequence[Sequence[float]]],
    val_labels_list: Sequence[Sequence[int]],
    train_priors: dict | None = None,
    num_classes: int = 12,
    seg_weight: float = 0.35,
) -> tuple[dict[str, dict], dict[str, dict]]:
    """Tune all causal streaming decoders strictly on validation traces.

    Optimizes ``(1 - seg_weight) * MacroF1(%) + seg_weight * SegmentF1(%)`` on validation traces.
    """
    y_val_all = _concat_seq_list(val_labels_list)
    w_f1 = 1.0 - float(seg_weight)
    w_seg = float(seg_weight)
    base_mean_run = float(train_priors.get("mean_run_steps", 1200.0)) if train_priors else 1200.0
    base_h = 1.0 / max(100.0, base_mean_run)

    grids: dict[str, list[dict]] = {
        "ema": [{"alpha": a} for a in (0.015, 0.03, 0.06, 0.12, 0.25)],
        "hysteresis": [
            {"margin": m, "k_consec": k, "fast_conf": 0.88, "fast_k": max(2, k // 5)}
            for m in (0.12, 0.20, 0.28, 0.36)
            for k in (12, 24, 36, 48)
        ],
        "sticky_markov": [
            {"switch_penalty": sp} for sp in (10.0, 22.0, 35.0, 55.0, 80.0)
        ],
        "bocpd": [
            {"hazard": base_h * mult, "dirichlet_alpha": da, "max_run": 48}
            for mult in (0.25, 0.5, 1.5)
            for da in (1.0, 2.0, 4.0)
        ],
    }

    best_params: dict[str, dict] = {}
    val_report: dict[str, dict] = {}

    for key in ("ema", "hysteresis", "sticky_markov", "bocpd"):
        best_score = -1.0
        best_cfg: dict = {}
        best_stats: dict = {}
        for cfg in grids[key]:
            preds_l, _ = apply_causal_decoder(val_probs_list, key, cfg, train_priors=train_priors)
            p_all = _concat_seq_list(preds_l)
            mf1 = _fast_macro_f1_pct(y_val_all, p_all, num_classes=num_classes)
            sf1 = fast_segment_f1(y_val_all, p_all, iou_thresh=0.5)
            score = w_f1 * mf1 + w_seg * sf1
            if score > best_score:
                best_score = score
                best_cfg = dict(cfg)
                best_stats = {
                    "val_macro_f1": round(mf1, 2),
                    "val_seg_f1": round(sf1, 2),
                    "val_composite": round(score, 2),
                }
        best_params[key] = best_cfg
        val_report[key] = {"params": best_cfg, **best_stats}

    # Tune hybrid BOCPD + Hysteresis reusing cached BOCPD posteriors on validation traces
    b_cfg = best_params["bocpd"]
    _, cached_bocpd_probs = apply_causal_decoder(val_probs_list, "bocpd", b_cfg, train_priors=train_priors)
    hyb_grid = [
        {"margin": m, "k_consec": k, "fast_conf": 0.85, "fast_k": max(2, k // 6)}
        for m in (0.08, 0.16, 0.24, 0.32)
        for k in (8, 16, 28, 36)
    ]
    best_score = -1.0
    best_cfg = {}
    best_stats = {}
    for h_cfg in hyb_grid:
        preds_l = [
            decode_causal_hysteresis(
                sm_p,
                margin=h_cfg["margin"],
                k_consec=h_cfg["k_consec"],
                fast_conf=h_cfg["fast_conf"],
                fast_k=h_cfg["fast_k"],
            )
            for sm_p in cached_bocpd_probs
        ]
        p_all = _concat_seq_list(preds_l)
        mf1 = _fast_macro_f1_pct(y_val_all, p_all, num_classes=num_classes)
        sf1 = fast_segment_f1(y_val_all, p_all, iou_thresh=0.5)
        score = w_f1 * mf1 + w_seg * sf1
        if score > best_score:
            best_score = score
            best_cfg = {**b_cfg, **h_cfg}
            best_stats = {
                "val_macro_f1": round(mf1, 2),
                "val_seg_f1": round(sf1, 2),
                "val_composite": round(score, 2),
            }
    best_params["bocpd_hysteresis"] = best_cfg
    val_report["bocpd_hysteresis"] = {"params": best_cfg, **best_stats}

    return best_params, val_report