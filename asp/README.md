# ASP / region-refresh handoff (no training)

This package continues the team's 4090 Spatial intervention work. It does **not** contain trained ASP weights or held-out/closed-loop ASP results. The most recent validated immutable input snapshot for this handoff is commit `d2a42ba` (281 frames across 29 development episodes, 4,496 region rows; includes all 257 pilot frames). The collector is still producing rolling data. Do not append the pilot twice. See `results/spatial4090/overnight/README.md` for the original data protocol.

## Teammate integration

Use `handoff/spatial4090-d2a42ba/R2/` for the **real-input, provisional rule-only** example (precision remains unknown; do not call these final training parameters). The four files are self-contained with PyTorch and NumPy. The example is from task 0/state 0/step 5. In the repo root:

```bash
cd asp
python -B -m unittest -v test_no_train test_asp
cd handoff/spatial4090-d2a42ba/R2
python -B -c "import numpy as np; from policy import load_policy, order; p=load_policy('.'); e=np.load('example.npz', allow_pickle=False); s=p.scores(e['x'],'R2'); np.testing.assert_allclose(s.numpy(),e['scores'],atol=1e-6); np.testing.assert_array_equal(order(s).numpy(),e['order']); np.testing.assert_array_equal(order(s,reuse=True).numpy(),e['reuse']); print(order(s,reuse=True).tolist())"
```

For real 4090 integration, keep same feature order and coordinate mapping in `联调说明.md`; use a CUDA device only on authorized resources. The sample is a ranking/interface check, not actual KV execution. R1 is drift-only; R2 is the average of age/P95 and drift/P95, each clipped to [0,1]. This is distinct from the collector's existing `rule` (drift × (1 + age)); do not conflate their scores. Preserve the official legal token set and integer per-layer budget; a region score ranks candidates, not permission to reuse invalid tokens. The 16x6 example and exact R1/R2 scores/order are saved with the package. A separate `mock/v2/R2/` is synthetic and requires `allow_mock=True`; never report it as real.

## Data validation / reproduction

With the repository at the same source snapshot, execute from `asp/`:

```bash
python -B spatial4090.py runs/reproduced-r2
```

The builder verifies original pilot SHA-256 and rows, complete unique region keys, exact split frame counts, original raw action-derived labels and fixed pilot scales, candidate_ratio blank and replaced_count=16, and cosine similarity + drift within 1e-6. Only tiny negative drift from cosine roundoff is clipped to zero for the rule features (1,539 rows); do not infer negative motion. It re-calibrates training-only rule statistics (age P95 39.9375, drift P95 0.022309185937047005) and generates an independent example. The 34 region rows with a gripper flip are **not** 34 failed episodes. Exact source hashes are in the example config. Fresh rolling shards may produce different counts and scales; preserve the snapshot for fair comparison.

The existing `train.py`, `evaluate.py`, and `rules.py` are prepared for later phases, but **do not train or report held-out metrics yet**. The real files require explicit dtype/run_id/feature_version before formal results; `spatial4090.py --dtype bf16` or `--dtype fp16` must only be used after the collector confirms precision. There is no validation split in the present snapshot. Clarify per-layer cache accounting and collect same-state repeat controls. Use trajectory/episode splits, not random rows. The original `联调说明.md` contains the full mask contract and future Goal sampling plan, not authorization to activate GPU work.
