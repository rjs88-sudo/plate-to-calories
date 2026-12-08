"""Check whether the paper's test split leaks near-duplicates the way a random
validation split does.

Plates were photographed again and again as food was added (see
data.sessions), so a held-out plate can have a near-copy in training. This
script measures, for the random validation split, the session validation split
and the paper's test split:

  * the share of held-out plates shot within two minutes of a training plate,
  * the share that come from a capture session that also has training plates,

and, for the test split, whether the final model's calorie error is lower on
test plates that do have such a near-copy (which would mean the headline
number is flattered by leakage).

Reads only models/runs/final_preds.npz and the split lists in data/raw, so it
needs neither the photos nor the features. Writes models/runs/leak_check.json.

AI attribution: this file was generated with Claude (Anthropic) and reviewed
by the authors. See ATTRIBUTION.md.

Usage: python src/leak_check.py
"""
import json

import numpy as np

from data import RUNS, sessions, split_indices

NEAR_SECONDS = 120  # "within two minutes", as in the README


def capture_times(ids):
    """Dish ids are Unix timestamps: dish_<seconds>."""
    return np.array([int(str(i).split("_")[1]) for i in ids])


def seconds_to_nearest(t, held, train):
    """For each held-out row, seconds to the closest training row in time."""
    ref = np.sort(t[train])
    pos = np.searchsorted(ref, t[held])
    before = np.abs(t[held] - ref[np.clip(pos - 1, 0, len(ref) - 1)])
    after = np.abs(ref[np.clip(pos, 0, len(ref) - 1)] - t[held])
    return np.minimum(before, after)


def overlap(ids, held, train):
    """Near-duplicate shares for one held-out set against one training set."""
    t, sess = capture_times(ids), sessions(ids)
    near = seconds_to_nearest(t, held, train) <= NEAR_SECONDS
    shared = np.isin(sess[held], sess[train])
    return near, shared


def bootstrap_diff(a, b, n_draws=5000, seed=0):
    """95% interval for mean(a) - mean(b), resampling each group separately."""
    rng = np.random.default_rng(seed)
    da = a[rng.integers(0, len(a), (n_draws, len(a)))].mean(1)
    db = b[rng.integers(0, len(b), (n_draws, len(b)))].mean(1)
    return [float(np.percentile(da - db, 2.5)), float(np.percentile(da - db, 97.5))]


def error_by_group(err, y, mask):
    """Calorie MAE for test plates with and without a near-copy in training."""
    out = {}
    for name, m in (("yes", mask), ("no", ~mask)):
        out[name] = {"n_plates": int(m.sum()), "mae": float(err[m].mean()),
                     "mae_pct": float(100 * err[m].mean() / y[m].mean())}
    out["mae_difference_yes_minus_no"] = out["yes"]["mae"] - out["no"]["mae"]
    out["difference_95pct_interval"] = bootstrap_diff(err[mask], err[~mask])
    return out


def main():
    p = np.load(RUNS / "final_preds.npz")
    ids = [str(i) for i in p["ids"]]
    report = {"near_seconds": NEAR_SECONDS, "splits": {}}

    for scheme in ("random", "session"):
        tr, va, _ = split_indices(ids, scheme=scheme)
        near, shared = overlap(ids, va, tr)
        report["splits"][f"validation ({scheme})"] = {
            "n_plates": len(va), "share_near_copy": float(near.mean()),
            "share_session_shared": float(shared.mean())}

    train, test = p["train_idx"], p["test_idx"]
    near, shared = overlap(ids, test, train)
    report["splits"]["paper test"] = {
        "n_plates": len(test), "share_near_copy": float(near.mean()),
        "share_session_shared": float(shared.mean())}

    err = np.abs(p["test"][:, 0] - p["y"][test, 0])
    y = p["y"][test, 0]
    report["test_error_by_near_copy"] = error_by_group(err, y, near)
    report["test_error_by_shared_session"] = error_by_group(err, y, shared)

    (RUNS / "leak_check.json").write_text(json.dumps(report, indent=1))
    for name, r in report["splits"].items():
        print(f"{name:22s} n={r['n_plates']:4d}  within {NEAR_SECONDS}s of a training "
              f"plate: {100 * r['share_near_copy']:5.1f}%  same session: "
              f"{100 * r['share_session_shared']:5.1f}%")
    for key in ("test_error_by_near_copy", "test_error_by_shared_session"):
        r = report[key]
        lo, hi = r["difference_95pct_interval"]
        print(f"{key}: {r['yes']['mae']:.1f} kcal (n={r['yes']['n_plates']}) vs "
              f"{r['no']['mae']:.1f} kcal (n={r['no']['n_plates']}); "
              f"difference 95% interval {lo:.1f} to {hi:.1f}")


if __name__ == "__main__":
    main()
