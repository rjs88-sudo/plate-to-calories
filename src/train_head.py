"""Train small multi-task regression heads on precomputed features to predict
calories, mass, fat, carbohydrate and protein for Nutrition5k dishes, and
compare input variants:

    rgb            photo features only (what a phone has)
    rgb+est        photo + ESTIMATED depth (monocular depth model on the photo)
    rgb+sensor     photo + SENSOR depth (RealSense; the paper's privileged input)

Split: the paper's depth_train / depth_test dish ids; 15% of train is held out
for validation and model selection. Metric: mean absolute error, and MAE as a
percent of the test-set mean (the paper's Table 3 definition).

AI attribution: this file was generated with Claude Code (Anthropic) and
reviewed by the author. See ATTRIBUTION.md.

Usage: python src/train_head.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
TARGETS = ["calories", "mass", "fat", "carb", "protein"]
PAPER = {"2D direct (RGB)": [70.6, 40.4, 5.0, 6.1, 5.5],
         "depth as 4th channel": [47.6, 40.7, 2.27, 4.6, 3.7],
         "volume scalar": [41.3, 29.4, 3.0, 4.5, 5.2]}
PAPER_PCT = {"2D direct (RGB)": [26.1, 18.8, 34.2, 31.9, 29.5],
             "depth as 4th channel": [18.8, 18.9, 18.1, 23.8, 20.9],
             "volume scalar": [16.5, 13.7, 25.5, 22.0, 31.1]}


def load_labels():
    """dish_id -> the five dish-level targets, from both cafeteria files."""
    rows = {}
    for f in ["dish_metadata_cafe1.csv", "dish_metadata_cafe2.csv"]:
        for line in (RAW / "metadata" / f).read_text().splitlines():
            p = line.split(",")
            rows[p[0]] = [float(x) for x in p[1:6]]
    return pd.DataFrame.from_dict(rows, orient="index", columns=TARGETS)


def depth_stats(maps, sensor):
    """Hand-made summary of a depth map: how much stuff rises off the table.
    Sensor maps arrive scaled so the table plane is 1.0 (smaller = closer to
    the camera = taller food). Estimated maps are relative inverse depth
    (larger = closer), so they are min-max scaled per image first."""
    out = []
    for m in maps:
        m = m.astype(np.float32)
        if sensor:
            valid = m > 0.2
            h = np.where(valid, np.clip(1.0 - m, 0, None), 0.0)
        else:
            m = (m - m.min()) / (m.max() - m.min() + 1e-8)
            h = np.clip(m - np.median(m), 0, None)
        c = h[8:40, 12:52]
        out.append([h.sum(), c.sum(), (h > 0.01).mean(), (h > 0.03).mean(),
                    (h > 0.06).mean(), h.max(), np.percentile(h, 90),
                    np.percentile(h, 99), c.mean(), c.std()])
    return np.array(out, dtype=np.float32)


class Head(nn.Module):
    """Two-hidden-layer MLP with a shared trunk and one output per target."""

    def __init__(self, d_in, d_hidden=512, p=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, d_hidden), nn.LayerNorm(d_hidden), nn.GELU(), nn.Dropout(p),
            nn.Linear(d_hidden, d_hidden), nn.GELU(), nn.Dropout(p),
            nn.Linear(d_hidden, len(TARGETS)))

    def forward(self, x):
        return self.net(x)


def fit(xtr, ytr, xva, yva, xte, seed, epochs=300, lr=1e-3, wd=1e-2):
    """Train with L1 loss on mean-scaled targets; return test predictions from
    the epoch with the best validation loss, plus the loss history."""
    torch.manual_seed(seed)
    scale = ytr.mean(0, keepdim=True)
    model = Head(xtr.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    best, best_pred, hist = 1e9, None, []
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(xtr))
        for i in range(0, len(xtr), 64):
            b = perm[i:i + 64]
            loss = (model(xtr[b]) - ytr[b] / scale).abs().mean()
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            va = (model(xva) - yva / scale).abs().mean().item()
            hist.append(va)
            if va < best:
                best, best_pred = va, (model(xte) * scale).clamp(min=0).numpy()
    return best_pred, hist


def main():
    z = np.load(ROOT / "data" / "features" / "features.npz")
    ids = [str(i) for i in z["ids"]]
    labels = load_labels().reindex(ids)
    keep = labels.notna().all(1).values
    tr_ids = set((RAW / "dish_ids/splits/depth_train_ids.txt").read_text().split())
    te_ids = set((RAW / "dish_ids/splits/depth_test_ids.txt").read_text().split())
    is_tr = np.array([i in tr_ids for i in ids]) & keep
    is_te = np.array([i in te_ids for i in ids]) & keep
    y = labels.values.astype(np.float32)
    print(f"train dishes {is_tr.sum()}, test dishes {is_te.sum()}")
    print("test means:", dict(zip(TARGETS, y[is_te].mean(0).round(1))))

    s_est = depth_stats(z["map_est"], sensor=False)
    s_sen = depth_stats(z["map_sen"], sensor=True)
    variants = {
        "rgb": [z["rgb"]],
        "rgb + est depth feats": [z["rgb"], z["est"]],
        "rgb + est depth feats+stats": [z["rgb"], z["est"], s_est],
        "rgb + sensor depth feats": [z["rgb"], z["sen"]],
        "rgb + sensor depth feats+stats": [z["rgb"], z["sen"], s_sen],
        "sensor depth stats only": [s_sen],
        "est depth stats only": [s_est],
    }

    rng = np.random.RandomState(0)
    tr_idx = np.where(is_tr)[0]
    rng.shuffle(tr_idx)
    n_va = int(0.15 * len(tr_idx))
    va_idx, tr_idx = tr_idx[:n_va], tr_idx[n_va:]
    te_idx = np.where(is_te)[0]
    yte = y[te_idx]
    te_mean = yte.mean(0)

    results = {}
    base = np.abs(yte - y[tr_idx].mean(0)).mean(0)
    results["predict train mean"] = {"mae": base.tolist(),
                                     "pct": (100 * base / te_mean).tolist()}
    for name, parts in variants.items():
        x = np.concatenate(parts, 1).astype(np.float32)
        mu, sd = x[tr_idx].mean(0), x[tr_idx].std(0) + 1e-6
        x = torch.from_numpy((x - mu) / sd)
        yt = torch.from_numpy(y)
        maes = []
        for seed in (0, 1, 2):
            pred, _ = fit(x[tr_idx], yt[tr_idx], x[va_idx], yt[va_idx], x[te_idx], seed)
            maes.append(np.abs(pred - yte).mean(0))
        maes = np.array(maes)
        results[name] = {"mae": maes.mean(0).tolist(), "mae_std": maes.std(0).tolist(),
                         "pct": (100 * maes.mean(0) / te_mean).tolist()}
        print(name, "done", flush=True)

    print(f"\n{'':34s}" + "".join(f"{t:>16s}" for t in TARGETS))
    for name, r in results.items():
        print(f"{name:34s}" + "".join(f"{m:8.1f}/{p:5.1f}% " for m, p in zip(r["mae"], r["pct"])))
    print("--- paper (Table 3; different test protocol for the RGB row) ---")
    for name in PAPER:
        print(f"{name:34s}" + "".join(f"{m:8.1f}/{p:5.1f}% "
                                      for m, p in zip(PAPER[name], PAPER_PCT[name])))
    out = ROOT / "models" / "runs"
    out.mkdir(parents=True, exist_ok=True)
    (out / "head_comparison.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
