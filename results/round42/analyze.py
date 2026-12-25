"""Recompute the fixed pilot from exported rows, using NumPy only."""
from collections import defaultdict
import csv
import json
from pathlib import Path
import numpy as np


def fit(training, seed):
    rng = np.random.default_rng(seed)
    episodes = sorted(training)
    rows = []
    for index in rng.integers(len(episodes), size=len(episodes)):
        rows.extend(training[episodes[index]])
    x = np.array([r[0] for r in rows])
    y = np.array([r[1] for r in rows])
    mean = x.mean(0)
    std = np.maximum(x.std(0), 1e-8)
    z = (x - mean) / std
    coef = np.linalg.solve(np.einsum('ij,ik->jk', z, z) + 0.1 * len(z) * np.eye(z.shape[1]), np.einsum('ij,i->j', z, y - y.mean()))
    return lambda features: np.einsum('...j,j->...', (features - mean) / std, coef) + y.mean()


def main():
    train = defaultdict(list)
    validation = defaultdict(list)
    with open('candidates.csv') as stream:
        for row in csv.DictReader(stream):
            key = int(row['task']), int(row['state'])
            features = np.array([float(row[k]) for k in row if k.startswith('x_')])
            base = np.array([float(row['base']), int(row['base_grip'])])
            action = np.array([float(row['error']), int(row['grip'])])
            if key[1] < 8:
                if int(row['left']) >= 0:
                    train[key].append((features, base[0] - action[0]))
            else:
                assert 36 <= key[1] <= 39
                validation[key + (int(row['step']),)].append((features, base, action, int(row['left'])))
    assert len(train) == 64
    models = [fit(train, seed) for seed in (7, 17, 27)]
    results = defaultdict(list)
    for (task, state, step), rows in sorted(validation.items()):
        base = rows[0][1]
        changes = np.array([r[2] for r in rows])
        pred = np.min([model(np.array([r[0] for r in rows])) for model in models], axis=0)
        idx = int(pred.argmax())
        apply = rows[idx][3] >= 0 and pred[idx] > 0.01
        choice = changes[idx] if apply else base
        random = changes.mean(0)
        oracle = min([base, *changes], key=lambda r: r[0])
        results[task, state].append([base, choice, random, random if apply else base, oracle,
                                     [int(apply), int(choice[0] < base[0])], [int(choice[0] > base[0]), step]])
    assert sorted(results) == [(t, s) for t in range(8) for s in range(36, 40)]
    names = ['v2', 'model', 'random', 'matched', 'oracle']
    episodes = [np.array(results[k]) for k in sorted(results)]
    errors = np.array([e[:, :5, 0].mean(0) for e in episodes])
    frames = np.concatenate(episodes)
    summary = dict(episodes=len(episodes), frames=len(frames),
                   mean_error=dict(zip(names, errors.mean(0).tolist())),
                   grip_errors=dict(zip(names, frames[:, :5, 1].sum(0).tolist())),
                   swaps=int(frames[:, 5, 0].sum()), better=int(frames[:, 5, 1].sum()),
                   worse=int(frames[:, 6, 0].sum()))
    rng = np.random.default_rng(42)
    sample = rng.integers(4, size=(10000, 8, 4)) + 4 * np.arange(8)[None, :, None]
    for j in [0, 3]:
        delta = errors[:, 1] - errors[:, j]
        summary['model_minus_' + names[j]] = dict(mean=delta.mean().item(),
            ci95=np.quantile(delta[sample].mean((1, 2)), [.025, .975]).tolist(),
            better=int((delta < 0).sum()), worse=int((delta > 0).sum()))
    with open('episodes.csv', 'w') as stream:
        writer = csv.writer(stream)
        writer.writerow(['task', 'state', 'frames', *names])
        for key, episode, values in zip(sorted(results), episodes, errors):
            writer.writerow([*key, len(episode), *values])
    Path('summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(summary)


if __name__ == '__main__':
    main()
