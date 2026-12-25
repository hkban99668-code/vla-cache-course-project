"""Frozen rule-only ASP adapter. Pure Python: no VLA/torch/simulator/GPU imports."""
from math import isfinite
from numbers import Integral
from struct import pack, unpack

DATA_COMMIT = "f76b9efbcf79cc5cf2fdf09c5f64daf6393f0f41"
REPLAY_COMMIT = "8c7bb6b5763e92198155086bdd4ab0d6351368f2"
AGE_P95 = 38.5
DRIFT_P95 = 0.023565961420536036
FEATURES = ("similarity", "attention", "cache_age", "feature_drift",
            "motion_magnitude", "gripper_state")

def f32(v):
    return unpack("<f", pack("<f", float(v)))[0]

def clip(v):
    return max(0.0, min(1.0, v))

def region(token_id):
    if isinstance(token_id, bool) or not isinstance(token_id, Integral) or not 1 <= token_id <= 256:
        raise ValueError("Expected absolute visual position 1..256")
    p = int(token_id) - 1
    return (p // 64) * 4 + (p % 16) // 4

def ids_checked(ids):
    values = list(ids)
    for i in values:
        region(i)
    values = [int(i) for i in values]
    if len(set(values)) != len(values):
        raise ValueError("Duplicate visual position")
    return values

def score_rows(rows, method):
    if method not in ("R1", "R2"):
        raise ValueError("Use frozen R1 or R2")
    rows = [list(row) for row in rows]
    if len(rows) != 16 or any(len(row) != 6 for row in rows):
        raise ValueError("Expected row-major [16,6]")
    scores = []
    for row in rows:
        vals = [float(v) for v in row]
        if not all(isfinite(v) for v in vals):
            raise ValueError("Nonfinite input")
        age, drift = vals[2], vals[3]
        if age < 0 or drift < -1e-6 or drift > 2 + 1e-6:
            raise ValueError("Invalid age/cosine drift")
        a = clip(f32(f32(age) / f32(AGE_P95)))
        d = clip(f32(f32(drift) / f32(DRIFT_P95)))
        scores.append(d if method == "R1" else f32(f32(a + d) / 2))
    return scores

def rank_legal_ids(scores, legal_ids):
    if len(scores) != 16 or not all(isfinite(float(s)) for s in scores):
        raise ValueError("Expected finite 16-region scores")
    legal = ids_checked(legal_ids)
    return sorted(legal, key=lambda i: (float(scores[region(i)]), region(i), i))

def checked_budgets(budgets, cap):
    budgets = list(budgets)
    if (len(budgets) != 32 or any(isinstance(q, bool) or not isinstance(q, Integral)
                                 or q < 0 or q > cap for q in budgets)
            or budgets[:2] != [0, 0]
            or any(a > b for a, b in zip(budgets, budgets[1:]))):
        raise ValueError("Expected nested 32-layer integer prefix quotas (first two zero)")
    return [int(q) for q in budgets]

def make_reorder(original, rows, method, trace):
    """Wrap existing candidate selection. No change to schedule/attention/cache."""
    scores = score_rows(rows, method)
    def reorder(*args, **kwargs):
        if "ordered_legal" in trace:
            raise RuntimeError("Unexpected repeated selector invocation")
        overlay, ids = original(*args, **kwargs)
        legal = ids_checked(ids)
        ranked = rank_legal_ids(scores, legal)
        trace.update(method=method, original_legal=legal, ordered_legal=ranked,
                     scores=scores)
        return overlay, ranked
    return reorder

def audit_prefix(trace, budgets, observed_order=None, actual_masks=None):
    """Checks prefix contract; explicit internal per-layer masks required for runtime proof."""
    legal, ordered = ids_checked(trace["original_legal"]), ids_checked(trace["ordered_legal"])
    if set(legal) != set(ordered) or ordered != rank_legal_ids(trace["scores"], legal):
        raise ValueError("Illegal or mis-ranked cache candidates")
    q = checked_budgets(budgets, len(legal))
    expected = [sorted(ordered[:n]) for n in q]
    if observed_order is not None:
        obs = ids_checked(observed_order)
        if obs[:max(q)] != ordered[:max(q)] or not set(obs) <= set(legal):
            raise ValueError("Runtime configured prefix disagrees with selector")
    if actual_masks is not None:
        masks = [sorted(ids_checked(ids)) for ids in actual_masks]
        if masks != expected:
            raise ValueError("Actual layer skip masks disagree with expected prefix")
    return {"budgets": q, "legal_count": len(legal), "requested_reuse": sum(q),
            "mask_evidence": ("actual_internal_masks_verified" if actual_masks is not None
                              else "configured_prefix_only" if observed_order is not None
                              else "offline_expected_only"),
            "expected_masks": expected}

def compare_same_state(a, b):
    """Same-observation/history comparison: equal original candidate sets and quotas."""
    if set(a["original_legal"]) != set(b["original_legal"]) or a["budgets"] != b["budgets"]:
        raise ValueError("Not a matched fixed-budget single-state comparison")
    return True
