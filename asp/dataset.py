"""Frame validation, episode splits and training-only calibration."""
import argparse
import csv
from dataclasses import dataclass
import hashlib
from pathlib import Path
import warnings

import numpy as np
from policy import FEATURES

SUITES = ("libero_spatial", "libero_goal", "libero_object", "libero_10")
KEYS = ["suite", "task", "state", "step", "region"]
ACT = [f"{k}_{i}" for k in ("full", "reuse") for i in range(7)]
FIELDS = KEYS + FEATURES + ACT + ["candidate_ratio", "replaced_count"]


def split(suite, task, state):
    if suite not in SUITES or not (0 <= task < 10 and 0 <= state < 50):
        raise ValueError((suite, task, state))
    if suite == "libero_10":
        return "heldout_suite"
    if task >= 8:
        return "unseen_task" if state >= 40 else "reserved"
    return "train" if state < 30 else "val" if state < 40 else "test"


def write_split(path):
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["suite", "task", "state", "split"])
        for suite in SUITES:
            for t in range(10):
                for s in range(50):
                    w.writerow([suite, t, s, split(suite, t, s)])


@dataclass
class Frame:
    key: tuple  # suite, task, state, step, run_id
    x: np.ndarray
    delta: np.ndarray
    valid: np.ndarray

    @property
    def part(self):
        return split(*self.key[:3])


def read_csv(path, *, mock=False):
    groups, versions = {}, set()
    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        cols = reader.fieldnames or []
        if len(cols) != len(set(cols)) or not set(FIELDS) <= set(cols):
            raise ValueError(f"Missing {sorted(set(FIELDS)-set(cols))} or duplicate headers")
        for n, r in enumerate(reader, 2):
            try:
                if None in r or None in r.values():
                    raise ValueError("Column count")
                source = r.get("source", "real").strip().lower()
                if source != ("mock" if mock else "real"):
                    raise ValueError("Mock and real data must stay separate")
                suite = r["suite"].strip().lower()
                suite = {"spatial":SUITES[0], "goal":SUITES[1], "object":SUITES[2],
                         "long":SUITES[3]}.get(suite, suite)
                t, s, step, rid = (int(r[k]) for k in KEYS[1:])
                split(suite, t, s)
                run = r.get("run_id", "default").strip()
                if not run or step < 0 or not 0 <= rid < 16:
                    raise ValueError("Invalid run, step or region")
                key = (suite, t, s, step, run)
                bucket = groups.setdefault(key, {})
                if rid in bucket:
                    raise ValueError(f"Duplicate region {key} {rid}")
                versions.add(tuple(r.get(k, "") for k in ("feature_version","dtype","precision")))
                # The published 4090 intervention files did not log candidate_ratio.
                missing_ratio = (not mock and r.get("feature_version")=="spatial4090-pilot257"
                                 and r["candidate_ratio"].strip()=="")
                fields = [k for k in FIELDS[5:] if not (missing_ratio and k=="candidate_ratio")]
                vals = np.array([float(r[k]) for k in fields], dtype=np.float64)
                if not np.isfinite(vals).all():
                    raise ValueError("Nonfinite value")
                ratio, count = (None if missing_ratio else vals[-2]), vals[-1]
                if not ((ratio is None or 0 <= ratio <= 1) and count >= 0 and count.is_integer()):
                    raise ValueError("Invalid candidate_ratio or replaced_count")
                if ratio == 0 and count > 0:
                    raise ValueError("No candidates but replacements reported")
                if min(vals[2:5]) < 0 or not np.isin(vals[[12,19]], [-1,0,1]).all():
                    raise ValueError("Invalid age, drift, motion or binary command")
                bucket[rid] = vals
            except (TypeError, ValueError) as e:
                raise ValueError(f"CSV line {n}: {e}") from e
    if not groups or len(versions) != 1:
        raise ValueError("Empty CSV or mixed precision / feature version")
    frames, grips = [], set()
    for key, rows in sorted(groups.items()):
        if len(rows) != 16:
            raise ValueError(f"{key} missing regions {sorted(set(range(16))-rows.keys())}")
        v = np.stack([rows[i] for i in range(16)])
        a, b = v[:,6:13], v[:,13:20]
        if not np.all(a == a[:1]):
            raise ValueError(f"{key} inconsistent full command")
        grips.update(v[:,[12,19]].ravel())
        diff = a - b
        delta = np.column_stack([np.linalg.norm(diff[:,:3], axis=1),
                                 np.linalg.norm(diff[:,3:6], axis=1), diff[:,6] != 0])
        frames.append(Frame(key, v[:,:6], delta, v[:,-1] > 0))
    if -1 in grips and 0 in grips:
        raise ValueError("Mixed gripper encodings")
    return frames


def calibrate(frames):
    if not frames or any(f.part != "train" for f in frames):
        raise ValueError("Only training episodes may fit parameters")
    x = np.concatenate([f.x[f.valid] for f in frames])
    d = np.concatenate([f.delta[f.valid] for f in frames])
    if not len(x):
        raise ValueError("No valid training rows")
    zeros = []
    def p95(a, name, nonzero=False):
        if not a.any():
            zeros.append(name)
            return None if nonzero else 1e-8
        return max(1e-8, float(np.percentile(a[a>0] if nonzero else a, 95)))
    rule = dict(age_p95=p95(x[:,2],"cache_age"), drift_p95=p95(x[:,3],"feature_drift"))
    scales = [p95(d[:,i], name, True) for i,name in enumerate(("dp","dr"))]
    if zeros:
        warnings.warn(f"All zero in training: {zeros}")
    std = x.std(axis=0)
    std[np.ptp(x,axis=0)==0] = 1
    return dict(features=FEATURES, mean=x.mean(axis=0).tolist(), std=std.tolist(),
                rule=rule, scales=scales, zero_components=zeros)


def labels(frame, cfg):
    y = frame.delta[:,2].copy()
    for i, scale in enumerate(cfg["scales"]):
        if scale is not None:
            y += frame.delta[:,i] / scale
    return np.where(frame.valid, y, np.nan)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def protocol(path):
    # read_csv has already checked that these fields are uniform within a file.
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        first = next(csv.DictReader(f))
    precisions = {first[k].strip().lower().replace("bfloat16","bf16").replace("float16","fp16")
                  for k in ("dtype", "precision") if first.get(k)}
    if len(precisions) > 1:
        raise ValueError("Conflicting precision fields")
    return dict(precision=next(iter(precisions), "unknown"),
                feature_version=first.get("feature_version","unknown"))


def checked_protocol(path, mock=False):
    """Require explicit provenance before generating official reports."""
    info = protocol(path)
    if mock:
        return info
    if info["precision"] not in ("bf16","fp16") or info["feature_version"].strip().lower() in (
            "", "unknown", "na", "none", "null"):
        raise ValueError("Declare BF16/FP16 and feature_version before using real data")
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        for i,row in enumerate(csv.DictReader(f),2):
            if row.get("source","").strip().lower()!="real" or not row.get("run_id","").strip():
                raise ValueError(f"Line {i}: explicit source=real and run_id required")
    return info


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("csv", nargs="?")
    p.add_argument("--mock", action="store_true")
    p.add_argument("--split", type=Path)
    args = p.parse_args()
    if args.split:
        write_split(args.split)
    if args.csv:
        frames = read_csv(args.csv, mock=args.mock)
        print("frames", len(frames), "valid", sum(f.valid.sum() for f in frames),
              "invalid", sum((~f.valid).sum() for f in frames), "first", frames[0].key)
