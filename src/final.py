"""Build the final calorie estimator and save it to models/calorie_estimator.pt.

Steps
  1. For each candidate backbone, train five heads with session-grouped
     5-fold cross-validation on the paper's training dishes, using the
     hyperparameters picked by `experiments.py tuning`. This gives an
     out-of-fold (OOF) prediction for every training dish and a 5-model
     ensemble prediction for every test dish.
  2. Greedy forward selection on OOF calorie error decides which backbones to
     average together (the test set is never used to choose).
  3. Split-conformal calibration on the OOF residuals turns each point
     estimate into a 90% range; coverage is then checked on the test set.
  4. A bank of training features is stored so the demo can warn when a photo
     looks unlike anything the model was trained on.

AI attribution: this file was generated with Claude Code (Anthropic) and
reviewed by the authors. See ATTRIBUTION.md.

Usage: python src/final.py --backbones dinov2-large dinov2-base dinov2-small clip-vit-b16 resnet50
"""
import argparse
import json
from multiprocessing import Pool

import numpy as np
import torch
from sklearn.model_selection import GroupKFold

from data import ROOT, RUNS, TARGETS, load_features, sessions, split_indices
from heads import fit, mae, report, standardise

N_FOLDS = 5
COVERAGE = 0.90


def tuned_kwargs():
    """Best head hyperparameters by validation calorie MAE from the tuning run."""
    res = json.loads((RUNS / "tuning.json").read_text())
    return json.loads(min(res, key=lambda k: res[k]["val"][0]))


def train_fold(job):
    """Train one head on one fold; return OOF + test predictions and weights."""
    torch.set_num_threads(1)
    name, k, kw = job
    ids, z, y = load_features(name)
    tr, va, te = split_indices(ids)
    train_all = np.concatenate([tr, va])
    x, mu, sd = standardise(z["rgb"], train_all)
    folds = list(GroupKFold(N_FOLDS).split(train_all, groups=sessions(ids)[train_all]))
    fit_idx, held_idx = train_all[folds[k][0]], train_all[folds[k][1]]
    r = fit(x, y, fit_idx, held_idx, seed=k, early_stop=False, return_model=True, **kw)
    return {"name": name, "fold": k, "held": held_idx, "pred": r["pred"],
            "state": {n: v.half() for n, v in r["model"].state_dict().items()},
            "scale": r["scale"], "mu": mu, "sd": sd}


def conformal(resid_scores, level=COVERAGE):
    """Finite-sample split-conformal quantile of the calibration scores."""
    n = len(resid_scores)
    return float(np.quantile(resid_scores, min(1.0, np.ceil((n + 1) * level) / n)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbones", nargs="+",
                    default=["dinov2-large", "dinov2-base", "dinov2-small", "clip-vit-b16",
                             "resnet50"])
    ap.add_argument("--workers", type=int, default=5)
    args = ap.parse_args()
    kw = tuned_kwargs()
    print("head hyperparameters:", kw)

    ids, _, y = load_features(args.backbones[0])
    tr, va, te = split_indices(ids)
    train_all = np.concatenate([tr, va])
    jobs = [(b, k, kw) for b in args.backbones for k in range(N_FOLDS)]
    with Pool(args.workers) as pool:
        rows = pool.map(train_fold, jobs, chunksize=1)

    oof, test, single, heads = {}, {}, {}, {}
    for b in args.backbones:
        rs = sorted([r for r in rows if r["name"] == b], key=lambda r: r["fold"])
        oof[b] = np.zeros_like(y)
        for r in rs:
            oof[b][r["held"]] = r["pred"][r["held"]]
        test[b] = np.mean([r["pred"][te] for r in rs], 0)
        single[b] = float(np.mean([np.abs(r["pred"][te, 0] - y[te, 0]).mean() for r in rs]))
        heads[b] = {"states": [r["state"] for r in rs], "scale": rs[0]["scale"],
                    "mu": rs[0]["mu"].astype(np.float16), "sd": rs[0]["sd"].astype(np.float16)}

    # Greedy forward selection of backbones on out-of-fold calorie MAE.
    chosen, steps = [], []
    while True:
        best = None
        for b in args.backbones:
            if b in chosen:
                continue
            m = np.abs(np.mean([oof[c] for c in chosen + [b]], 0)[train_all, 0]
                       - y[train_all, 0]).mean()
            if best is None or m < best[0]:
                best = (m, b)
        if best is None or (steps and best[0] >= steps[-1]["oof_mae"]):
            break
        chosen.append(best[1])
        t = np.mean([test[c] for c in chosen], 0)
        steps.append({"added": best[1], "oof_mae": float(best[0]),
                      "test_mae": float(np.abs(t[:, 0] - y[te, 0]).mean())})
    oof_ens = np.mean([oof[c] for c in chosen], 0)
    test_ens = np.mean([test[c] for c in chosen], 0)

    # Conformal ranges: constant width vs width that grows with the estimate.
    floor = 0.25 * y[train_all].mean(0)
    resid = np.abs(oof_ens[train_all] - y[train_all])
    q_abs = np.array([conformal(resid[:, j]) for j in range(len(TARGETS))])
    q_rel = np.array([conformal(resid[:, j] / (oof_ens[train_all, j] + floor[j]))
                      for j in range(len(TARGETS))])
    half_abs = np.broadcast_to(q_abs, test_ens.shape)
    half_rel = q_rel * (test_ens + floor)
    err = np.abs(test_ens - y[te])
    uncertainty = {
        "target_coverage": COVERAGE,
        "constant width": {"coverage": (err <= half_abs).mean(0).tolist(),
                           "mean_half_width": half_abs.mean(0).tolist(),
                           "median_half_width": np.median(half_abs, 0).tolist()},
        "width scales with estimate": {"coverage": (err <= half_rel).mean(0).tolist(),
                                       "mean_half_width": half_rel.mean(0).tolist(),
                                       "median_half_width": np.median(half_rel, 0).tolist()},
    }

    # Familiarity check for the demo: how close is a photo to its nearest
    # training photo? The warning threshold is the 1st percentile of that
    # similarity for held-out-session validation dishes.
    _, z0, _ = load_features(chosen[0])
    f = z0["rgb"] / np.linalg.norm(z0["rgb"], axis=1, keepdims=True)
    val_sim = (f[va] @ f[tr].T).max(1)
    ood = {"bank": f[train_all].astype(np.float16),
           "threshold": float(np.percentile(val_sim, 1))}

    summary = {
        "head_hyperparameters": kw,
        "familiarity_threshold": ood["threshold"],
        "per_backbone": {b: {
            "single_head_test_mae": single[b],
            "five_fold_ensemble_test_mae": float(np.abs(test[b][:, 0] - y[te, 0]).mean()),
            "oof_mae": float(np.abs(oof[b][train_all, 0] - y[train_all, 0]).mean())}
            for b in args.backbones},
        "selection_steps": steps, "chosen_backbones": chosen,
        "test_metrics": {t: report(test_ens[:, j], y[te, j]) for j, t in enumerate(TARGETS)},
        "oof_metrics": {t: report(oof_ens[train_all, j], y[train_all, j])
                        for j, t in enumerate(TARGETS)},
        "train_mean_baseline_test_mae": mae(
            np.broadcast_to(y[train_all].mean(0), y.shape), y, te).tolist(),
        "uncertainty": uncertainty,
    }
    (RUNS / "final.json").write_text(json.dumps(summary, indent=1))
    np.savez_compressed(RUNS / "final_preds.npz", ids=np.array(ids), y=y,
                        train_idx=train_all, test_idx=te, oof=oof_ens, test=test_ens,
                        half_width=half_rel,
                        **{f"test_{b}": test[b] for b in args.backbones})
    torch.save({"targets": TARGETS, "backbones": chosen, "head_kwargs": kw,
                "heads": {b: heads[b] for b in chosen},
                "conformal": {"q": q_rel, "floor": floor, "coverage": COVERAGE},
                "familiarity": ood},
               ROOT / "models" / "calorie_estimator.pt")

    for b, r in summary["per_backbone"].items():
        print(f"{b:16s} single head {r['single_head_test_mae']:.1f}  5-fold ensemble "
              f"{r['five_fold_ensemble_test_mae']:.1f}  (OOF {r['oof_mae']:.1f})")
    for s in steps:
        print(f"+ {s['added']:16s} OOF {s['oof_mae']:.1f}  test {s['test_mae']:.1f}")
    print(json.dumps(summary["test_metrics"]["calories"], indent=1))
    print(json.dumps(uncertainty, indent=1))


if __name__ == "__main__":
    main()
