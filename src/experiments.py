"""Controlled experiments on frozen features. Every experiment trains small
regression heads on features precomputed by extract_features.py, selects on
the validation split, and reports validation and test MAE (mean and standard
deviation over seeds) to models/runs/<group>.json.

Groups:
    depth       photo only vs photo + estimated depth vs photo + sensor depth
    backbones   same head on features from six pretrained backbones
    ablations   loss, multi-task vs single-task, pooling, head depth,
                regularisation (each varied alone from the default)
    tuning      random search over learning rate, width, dropout, weight decay
    quality     effect of two data-quality fixes: session-grouped validation
                (vs a leaky random split) and per-image depth-unit rescaling
    curve       learning curve: test error vs fraction of training dishes

AI attribution: this file was generated with Claude Code (Anthropic) and
reviewed by the authors. See ATTRIBUTION.md.

Usage: python src/experiments.py depth backbones ablations tuning curve quality
"""
import argparse
import json
from functools import lru_cache
from multiprocessing import Pool

import numpy as np
import torch
from sklearn.linear_model import Ridge

from data import FEATURES, RUNS, load_features, split_indices
from heads import fit, mae, pct, standardise

SEEDS = (0, 1, 2)
BACKBONE_FILES = ["resnet50", "clip-vit-b16", "dinov2-small", "dinov2-base-224",
                  "dinov2-base", "dinov2-large"]


def depth_stats(maps, sensor):
    """Hand-made summary of a depth map: how much food rises off the table.

    Sensor maps arrive scaled so the table plane is 1.0 (smaller = closer to
    the camera = taller food). Estimated maps are relative inverse depth
    (larger = closer), so they are min-max scaled per image first.
    """
    out = []
    for m in maps:
        m = m.astype(np.float32)
        if sensor:
            h = np.where(m > 0.2, np.clip(1.0 - m, 0, None), 0.0)
        else:
            m = (m - m.min()) / (m.max() - m.min() + 1e-8)
            h = np.clip(m - np.median(m), 0, None)
        c = h[8:40, 12:52]
        out.append([h.sum(), c.sum(), (h > 0.01).mean(), (h > 0.03).mean(),
                    (h > 0.06).mean(), h.max(), np.percentile(h, 90),
                    np.percentile(h, 99), c.mean(), c.std()])
    return np.array(out, dtype=np.float32)


@lru_cache(maxsize=None)
def dataset(features, scheme="session"):
    """Load one feature file once per worker process."""
    ids, z, y = load_features(features)
    tr, va, te = split_indices(ids, scheme=scheme)
    return {k: z[k] for k in z.files if k != "ids"}, y, tr, va, te


def build_x(arrays, parts):
    """Concatenate the named input parts into one feature matrix."""
    half = arrays["rgb"].shape[1] // 2
    cols = []
    for p in parts:
        if p == "cls":
            cols.append(arrays["rgb"][:, :half])
        elif p == "mean":
            cols.append(arrays["rgb"][:, half:])
        elif p == "stats_est":
            cols.append(depth_stats(arrays["map_est"], sensor=False))
        elif p == "stats_sen":
            cols.append(depth_stats(arrays["map_sen"], sensor=True))
        elif p == "depth_unit":
            cols.append(arrays["depth_unit"][:, None])
        elif p == "stats_sen_global_unit":
            # Undo the per-image rescaling: one global unit for every dish.
            unit = arrays["depth_unit"][:, None, None]
            raw = arrays["map_sen"] * unit / np.median(arrays["depth_unit"])
            cols.append(depth_stats(raw, sensor=True))
        else:
            cols.append(arrays[p])
    return np.concatenate(cols, 1).astype(np.float32)


def run_job(job):
    """Train one head for one (configuration, seed) and score it."""
    torch.set_num_threads(1)
    arrays, y, tr, va, te = dataset(job.get("features", "dinov2-base"),
                                    job.get("scheme", "session"))
    x, _, _ = standardise(build_x(arrays, job.get("parts", ["rgb"])), tr)
    if job.get("frac", 1.0) < 1.0:
        tr = tr[:int(job["frac"] * len(tr))]
    kw = job.get("kw", {})
    cols = kw.get("cols")
    yy = y if cols is None else y[:, cols]
    if job.get("ridge"):
        best = None
        for alpha in (1, 10, 100, 1000, 10000):
            p = np.clip(Ridge(alpha=alpha).fit(x[tr], y[tr]).predict(x), 0, None)
            score = mae(p, y, va)[0]
            if best is None or score < best[0]:
                best = (score, p, alpha)
        pred, extra = best[1], {"alpha": best[2]}
    else:
        r = fit(x, y, tr, va, seed=job["seed"], **kw)
        pred = r["pred"]
        extra = {"best_epoch": r["best_epoch"]}
        if job.get("keep_history"):
            extra["history"], extra["train_loss"] = r["history"], r["train_loss"]
    return {"name": job["name"], "seed": job["seed"],
            "val": mae(pred, yy, va).tolist(), "test": mae(pred, yy, te).tolist(),
            "test_pct": pct(mae(pred, yy, te), yy, te).tolist(), **extra}


def summarise(rows):
    """Group per-seed rows by configuration name: mean and std over seeds."""
    out = {}
    for name in dict.fromkeys(r["name"] for r in rows):
        rs = [r for r in rows if r["name"] == name]
        out[name] = {"n_seeds": len(rs)}
        for k in ("val", "test", "test_pct"):
            a = np.array([r[k] for r in rs])
            out[name][k], out[name][k + "_std"] = a.mean(0).tolist(), a.std(0).tolist()
        for k in ("alpha", "best_epoch", "history", "train_loss"):
            if k in rs[0]:
                out[name][k] = rs[0][k]
    return out


def seeds(name, **job):
    """One job per seed for a configuration."""
    return [{"name": name, "seed": s, **job} for s in SEEDS]


def jobs_depth():
    variants = {
        "photo only": ["rgb"],
        "photo + estimated depth features": ["rgb", "est"],
        "photo + estimated depth features + stats": ["rgb", "est", "stats_est"],
        "photo + sensor depth features": ["rgb", "sen"],
        "photo + sensor depth features + stats": ["rgb", "sen", "stats_sen"],
        "estimated depth stats only": ["stats_est"],
        "sensor depth stats only": ["stats_sen"],
    }
    return [j for n, p in variants.items() for j in seeds(n, parts=p)]


def jobs_backbones():
    jobs = []
    for f in BACKBONE_FILES:
        if (FEATURES / f"{f}.npz").exists():
            jobs += seeds(f"{f} + MLP head", features=f)
            jobs.append({"name": f"{f} + ridge", "seed": 0, "features": f, "ridge": True})
    return jobs


def jobs_ablations(features):
    f = dict(features=features)
    jobs = seeds("default (L1, 5 targets, CLS+mean, 2 hidden, dropout 0.3, wd 1e-2, "
                 "early stop)", keep_history=True, **f)
    for loss in ("mse", "huber"):
        jobs += seeds(f"loss: {loss}", kw={"loss": loss}, **f)
    jobs += seeds("targets: calories only", kw={"cols": [0]}, **f)
    jobs += seeds("pooling: CLS token only", parts=["cls"], **f)
    jobs += seeds("pooling: mean patch token only", parts=["mean"], **f)
    jobs += seeds("head: linear probe", kw={"n_hidden_layers": 0}, **f)
    jobs += seeds("head: 1 hidden layer", kw={"n_hidden_layers": 1}, **f)
    jobs += seeds("head: 3 hidden layers", kw={"n_hidden_layers": 3}, **f)
    jobs += seeds("regularisation: no dropout", kw={"dropout": 0.0}, **f)
    jobs += seeds("regularisation: no weight decay", kw={"wd": 0.0}, **f)
    jobs += seeds("regularisation: no early stopping", kw={"early_stop": False}, **f)
    jobs += seeds("regularisation: none of the three", keep_history=True,
                  kw={"dropout": 0.0, "wd": 0.0, "early_stop": False}, **f)
    return jobs


def jobs_tuning(features, n=24):
    rng = np.random.RandomState(0)
    jobs = []
    for _ in range(n):
        kw = {"lr": float(rng.choice([3e-4, 1e-3, 3e-3])),
              "d_hidden": int(rng.choice([256, 512, 1024])),
              "dropout": float(rng.choice([0.1, 0.3, 0.5])),
              "wd": float(rng.choice([1e-4, 1e-2, 1e-1]))}
        name = json.dumps(kw)
        if name not in {j["name"] for j in jobs}:
            jobs += seeds(name, features=features, kw=kw)
    return jobs


def jobs_quality():
    jobs = seeds("validation: held-out sessions (used everywhere)", scheme="session")
    jobs += seeds("validation: random dishes (leaks near-duplicates)", scheme="random")
    jobs += seeds("sensor depth stats, per-image unit (used)", parts=["stats_sen"])
    jobs += seeds("sensor depth stats, one global unit", parts=["stats_sen_global_unit"])
    jobs += seeds("camera height alone (one number per dish, no food information)",
                  parts=["depth_unit"])
    return jobs


def jobs_curve(features):
    return [j for frac in (0.1, 0.25, 0.5, 0.75, 1.0)
            for j in seeds(f"{frac:.2f}", features=features, frac=frac)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("groups", nargs="+",
                    choices=["depth", "backbones", "ablations", "tuning", "curve",
                             "quality"])
    ap.add_argument("--features", default="dinov2-base",
                    help="feature file for ablations, tuning and curve")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    RUNS.mkdir(parents=True, exist_ok=True)
    makers = {"depth": jobs_depth, "backbones": jobs_backbones,
              "quality": jobs_quality,
              "ablations": lambda: jobs_ablations(args.features),
              "tuning": lambda: jobs_tuning(args.features),
              "curve": lambda: jobs_curve(args.features)}
    for g in args.groups:
        jobs = makers[g]()
        with Pool(args.workers) as pool:
            rows = pool.map(run_job, jobs, chunksize=1)
        res = summarise(rows)
        (RUNS / f"{g}.json").write_text(json.dumps(res, indent=1))
        print(f"\n== {g} ==  (calories MAE in kcal: validation | test)")
        for name, r in sorted(res.items(), key=lambda kv: kv[1]["val"][0]):
            print(f"{r['val'][0]:6.1f} | {r['test'][0]:6.1f} ± {r['test_std'][0]:.1f}"
                  f"  ({r['test_pct'][0]:.1f}%)  {name}", flush=True)


if __name__ == "__main__":
    main()
