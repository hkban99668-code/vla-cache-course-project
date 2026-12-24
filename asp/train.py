"""CPU training. Synthetic inputs require explicit opt-in and a distinct output."""
import argparse
import json
from pathlib import Path
import random
import shutil

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from dataset import SUITES, calibrate, digest, labels, read_csv, checked_protocol
from policy import ASP, Policy, load_policy, order


def select(frames, suites, part, seed, per_suite=None):
    result = []
    for suite in suites:
        pool = [f for f in frames if f.key[0] == suite and f.part == part and f.valid.any()]
        if not pool:
            raise ValueError(f"No valid {part} frames for {suite}")
        if per_suite is not None:
            pool = random.Random(seed).sample(pool, per_suite)
        result.extend(pool)
    return result


def tensor_data(rows, cfg, policy):
    x = torch.tensor(np.stack([f.x for f in rows]), dtype=torch.float32)
    y = torch.tensor(np.stack([labels(f, cfg) for f in rows]), dtype=torch.float32)
    return policy.preprocess(x), y.nan_to_num(), torch.tensor(np.stack([f.valid for f in rows]))


def fit(train, val, cfg, epochs, patience):
    net = ASP(cfg["dim"])
    policy = Policy(cfg, net)
    loader = DataLoader(TensorDataset(*tensor_data(train, cfg, policy)),
                        shuffle=True, batch_size=32)
    vx, vy, mask = tensor_data(val, cfg, policy)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.001)
    best, snapshot = float("inf"), None
    for epoch in range(1, epochs + 1):
        net.train()
        for x, y, valid in loader:
            loss = (net(x).squeeze(-1)[valid] - y[valid]).square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        net.eval()
        with torch.no_grad():
            score = (net(vx).squeeze(-1)[mask] - vy[mask]).square().mean().item()
        if not np.isfinite(score):
            raise ValueError("Nonfinite validation loss")
        if score < best:
            best = score
            cfg.update(best_epoch=epoch, validation_mse=best)
            snapshot = {k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
        elif epoch - cfg["best_epoch"] >= patience:
            break
    if snapshot is None:
        raise ValueError("At least one epoch required")
    return snapshot


def train_package(csv_path, out, *, mock=False, suites=(SUITES[0],), seed=7,
                  dim=6, epochs=100, patience=10, per_suite=None, rules_only=False,
                  reference=None):
    if (not suites or len(set(suites)) != len(suites) or not set(suites) <= set(SUITES[:3])
            or dim not in (4,6) or (per_suite is not None and per_suite < 1)):
        raise ValueError("Invalid training suites, dimensions or sample size")
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    data = read_csv(csv_path, mock=mock)
    training = select(data, suites, "train", seed, per_suite)
    validation = [] if rules_only else select(data, suites, "val", seed)
    cfg = dict(version=1, source="mock" if mock else "real", model=not rules_only,
               seed=seed, train_suites=list(suites), dim=dim, sha256=digest(csv_path),
               protocol=checked_protocol(csv_path,mock),
               train_frames=len(training), validation_frames=len(validation),
               train_episodes=len({f.key[:3] for f in training}),
               train_valid_rows=int(sum(f.valid.sum() for f in training)),
               **calibrate(training))
    if reference:
        ref_path = Path(reference)/"config.json"
        ref = json.loads(ref_path.read_text(encoding="utf-8"))
        if (len(suites)<2 or SUITES[0] not in suites or ref["train_suites"]!=[SUITES[0]]
                or ref["source"]!=cfg["source"] or ref["train_frames"]!=len(training)
                or ref["sha256"]!=cfg["sha256"] or ref["seed"]!=seed):
            raise ValueError("Mixed training needs equal-size Spatial reference on same CSV")
        cfg.update(scales=ref["scales"], reference_sha256=digest(ref_path))
    if not rules_only:
        snapshot = fit(training, validation, cfg, epochs, patience)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    if not rules_only:
        torch.save(snapshot, out / "asp.pt")
    (out / "config.json").write_text(json.dumps(cfg, indent=2, allow_nan=False), encoding="utf-8")
    shutil.copyfile(Path(__file__).with_name("policy.py"), out / "policy.py")
    policy = load_policy(out, allow_mock=mock)
    x = (validation or training)[0].x.astype("float32")
    scores = policy.scores(x, "R2" if rules_only else "asp")
    np.savez(out / "example.npz", x=x, scores=scores.numpy(), order=order(scores).numpy(),
             r2=policy.scores(x,"R2").numpy(), source=cfg["source"])
    print(out, cfg["source"], cfg["train_frames"], "frames", cfg.get("best_epoch","rules"))
    return cfg


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("csv_path")
    p.add_argument("out")
    p.add_argument("--mock", action="store_true")
    p.add_argument("--rules-only", action="store_true")
    p.add_argument("--suites", nargs="+", choices=SUITES[:3], default=[SUITES[0]])
    p.add_argument("--per-suite", type=int)
    p.add_argument("--reference")
    p.add_argument("--dim", type=int, choices=[4,6], default=6)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--patience", type=int, default=10)
    train_package(**vars(p.parse_args()))
