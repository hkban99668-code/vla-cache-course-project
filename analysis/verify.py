"""Check downloaded experiment data without modifying the source files."""
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import tempfile
import zipfile

import compare_sample
import compare_spatial


def equivalent(a, b):
    if a == b:
        return True
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(equivalent(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(equivalent(x, y) for x, y in zip(a, b))
    try:
        return math.isclose(float(a), float(b), rel_tol=1e-12, abs_tol=1e-12)
    except (ValueError, TypeError):
        return False


def verify(src):
    print(src.name, flush=True)
    checks = {}
    for line in (src / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ")
        if not re.fullmatch(r"[\w.]+", name) or name in checks:
            raise ValueError(name)
        if hashlib.sha256((src / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"SHA-256 mismatch: {name}")
        checks[name] = digest
    spatial = src.name == "full_a10_bf16_spatial"
    runner = "full_eval.py" if spatial else "sample_eval.py"
    inputs = ["run.json", runner, "paired.py"]
    tables = ["missing.csv", "paired_episodes.csv", "summary.csv", "effects.csv", "discordant.csv"]
    if set(checks) != set(inputs + tables + ["effects.json", "episodes.zip"]):
        raise ValueError("Unexpected manifest")
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        for f in inputs:
            (work / f).write_bytes((src / f).read_bytes())
        with zipfile.ZipFile(src / "episodes.zip") as z:
            for name in z.namelist():
                if not re.fullmatch(r"t0\d_s[0-4]\d_(off|on)\.json", name):
                    raise ValueError(name)
                with (work / name).open("xb") as f:
                    f.write(z.read(name))
        (compare_spatial if spatial else compare_sample).compare(work)
        for name in tables + ["effects.json"]:
            def load(folder):
                with (folder / name).open(encoding="utf-8", newline="") as f:
                    return json.load(f) if name.endswith(".json") else list(csv.reader(f))
            if not equivalent(load(src), load(work)):
                raise ValueError(f"Recomputed result mismatch: {name}")
            print(name, "identical" if (src / name).read_bytes() == (work / name).read_bytes() else "equivalent")


if __name__ == "__main__":
    folders = sorted((Path(__file__).resolve().parents[1] / "results").glob("*_a10_bf16_*"))
    if not folders:
        raise SystemExit("No results found")
    for folder in folders:
        verify(folder)
    print("All suites verified")
