"""4x4 refresh scoring. No VLA or simulator imports. Inputs use row-major order."""
import json
from pathlib import Path

import torch
from torch import nn

FEATURES = ["similarity", "attention", "cache_age", "feature_drift",
            "motion_magnitude", "gripper_state"]


def _input(x):
    x = torch.as_tensor(x, dtype=torch.float32)
    if x.ndim not in (2, 3) or x.shape[-2:] != (16, 6):
        raise ValueError("Expected [16,6] or [B,16,6]")
    return x


def age_drift(x, age_p95, drift_p95, drift_only=False):
    """Larger scores refresh earlier. Supports one frame or a batch."""
    x = _input(x)
    age = (x[..., 2] / max(float(age_p95), 1e-8)).clamp(0, 1)
    drift = (x[..., 3] / max(float(drift_p95), 1e-8)).clamp(0, 1)
    return drift if drift_only else (age + drift) / 2


def order(scores, *, reuse=False):
    """Return region ids. Ties keep increasing id in either direction."""
    scores = torch.as_tensor(scores)
    if scores.shape[-1:] != (16,):
        raise ValueError("Expected [...,16]")
    return torch.argsort(scores, dim=-1, descending=not reuse, stable=True)


class ASP(nn.Sequential):
    def __init__(self, dim=6):
        super().__init__(nn.Linear(dim, 64), nn.ReLU(), nn.Linear(64, 32),
                         nn.ReLU(), nn.Linear(32, 1), nn.Softplus())


class Policy(nn.Module):
    def __init__(self, cfg, model=None):
        super().__init__()
        if cfg["features"] != FEATURES or cfg["version"] != 1:
            raise ValueError("Incompatible feature order or config")
        self.model = model
        self.dim = cfg["dim"]
        self.rule = cfg["rule"]
        for key in ("mean", "std"):
            self.register_buffer(key, torch.tensor(cfg[key], dtype=torch.float32))
        if (self.std <= 0).any() or not torch.isfinite(self.std).all():
            raise ValueError("Invalid standard deviation")

    def preprocess(self, x):
        z = (_input(x).to(self.mean.device) - self.mean) / self.std
        return z[..., :self.dim]

    def forward(self, x):
        if self.model is None:
            raise ValueError("No trained model in this package")
        return self.model(self.preprocess(x))

    @torch.inference_mode()
    def scores(self, x, method="asp"):
        if method in ("R1", "R2"):
            return age_drift(_input(x).to(self.mean.device), **self.rule,
                             drift_only=method == "R1")
        if method != "asp":
            raise ValueError(method)
        return self(x).squeeze(-1)


def load_policy(folder, device="cpu", *, allow_mock=False):
    folder = Path(folder)
    cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    if cfg["source"] != "real" and not allow_mock:
        raise ValueError("Synthetic package for integration only. Use allow_mock=True for tests.")
    model = None
    if cfg["model"]:
        model = ASP(cfg["dim"])
        model.load_state_dict(torch.load(folder / "asp.pt", map_location="cpu",
                                         weights_only=True))
    return Policy(cfg, model).to(device).eval()
