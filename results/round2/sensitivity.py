"""Append the frozen ASP-v2 sensitivity label to Goal/Object CSVs on stdout.

From repository root:
python3 results/round2/sensitivity.py results/round2/{goal,object}/*.csv > /tmp/asp_labels.csv
"""
import argparse
import csv
import json
import math
from pathlib import Path
import sys

SCALES = (0.4433838091385869, 0.1279689164229613)


def sensitivity(row):
    dp, dr, dg = (float(row[k]) for k in ("d_p", "d_r", "d_g"))
    if not (math.isfinite(dp) and math.isfinite(dr) and dp >= 0 and dr >= 0 and dg in (0, 1)):
        raise ValueError("Invalid action deviation")
    return dp / SCALES[0] + dr / SCALES[1] + dg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="+", type=Path)
    paths = parser.parse_args().csv
    cfg = Path(__file__).resolve().parent / "candidate" / "context_rank7.json"
    if tuple(json.loads(cfg.read_text(encoding="utf-8"))["scales"]) != SCALES:
        raise ValueError("Frozen scales disagree with context_rank7.json")
    writer = None
    for path in paths:
        with path.open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            fields = reader.fieldnames
            if not fields or "sensitivity" in fields:
                raise ValueError(f"Expected a raw CSV header in {path}")
            if writer is None:
                writer = csv.DictWriter(sys.stdout, fieldnames=fields + ["sensitivity"])
                writer.writeheader()
            elif fields != writer.fieldnames[:-1]:
                raise ValueError(f"CSV headers differ in {path}")
            for row in reader:
                row["sensitivity"] = sensitivity(row)
                writer.writerow(row)


if __name__ == "__main__":
    main()
