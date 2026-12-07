"""Shared data access for the Nutrition5k calorie project: paths, labels,
ingredient lists, and the fixed train / validation / test split.

AI attribution: this file was generated with Claude Code (Anthropic) and
reviewed by the authors. See ATTRIBUTION.md.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
FEATURES = ROOT / "data" / "features"
RUNS = ROOT / "models" / "runs"
FIGURES = ROOT / "docs" / "figures"
TARGETS = ["calories", "mass", "fat", "carb", "protein"]
UNITS = ["kcal", "g", "g", "g", "g"]

# Table 3 of Thames et al., CVPR 2021 (MAE, and MAE as % of the test mean).
PAPER_MAE = {"paper: photo only (video frames)": [70.6, 40.4, 5.0, 6.1, 5.5],
             "paper: depth as 4th channel": [47.6, 40.7, 2.27, 4.6, 3.7],
             "paper: volume scalar": [41.3, 29.4, 3.0, 4.5, 5.2]}
PAPER_PCT = {"paper: photo only (video frames)": [26.1, 18.8, 34.2, 31.9, 29.5],
             "paper: depth as 4th channel": [18.8, 18.9, 18.1, 23.8, 20.9],
             "paper: volume scalar": [16.5, 13.7, 25.5, 22.0, 31.1]}


def _rows():
    """Yield the comma-split fields of every dish row in both cafeteria files."""
    for f in ["dish_metadata_cafe1.csv", "dish_metadata_cafe2.csv"]:
        for line in (RAW / "metadata" / f).read_text().splitlines():
            yield line.split(",")


def load_labels():
    """DataFrame indexed by dish id with the five dish-level targets.

    The second-cafeteria file leaves the dish totals for calories and
    macronutrients at zero, so those are summed from the ingredient rows.
    """
    rows = {}
    for p in _rows():
        tot = [float(x) for x in p[1:6]]
        if tot[0] == 0 and len(p) > 6:
            for j, col in zip((0, 2, 3, 4), (3, 4, 5, 6)):
                tot[j] = sum(float(p[k + col]) for k in range(6, len(p) - 6, 7))
        rows[p[0]] = tot
    return pd.DataFrame.from_dict(rows, orient="index", columns=TARGETS)


def load_ingredients():
    """dish id -> list of (ingredient name, grams, kcal) for that dish."""
    out = {}
    for p in _rows():
        items = []
        for k in range(6, len(p) - 6, 7):
            items.append((p[k + 1], float(p[k + 2]), float(p[k + 3])))
        out[p[0]] = items
    return out


def image_path(dish, name="rgb.png"):
    """Path of the overhead photo (or depth_raw.png) for a dish."""
    return RAW / "imagery" / dish / name


def sessions(ids, gap=300):
    """Capture-session number for every dish.

    Dish ids are Unix timestamps. Plates were photographed repeatedly as food
    was added, so dishes taken seconds apart are near-duplicates. A new
    session starts whenever more than `gap` seconds pass between photos.
    """
    t = np.array([int(str(i).split("_")[1]) for i in ids])
    order = np.argsort(t)
    sess = np.zeros(len(t), dtype=int)
    sess[order] = np.concatenate([[0], np.cumsum(np.diff(t[order]) > gap)])
    return sess


def split_indices(ids, val_frac=0.15, seed=0, scheme="session"):
    """Indices into `ids` for train / validation / test.

    Test is the paper's depth_test list and is only used for final reporting.
    Validation is about 15% of the paper's depth_train list and is what every
    model-selection decision in this project is based on.

    scheme="session" (default) holds out whole capture sessions, so no
    validation dish has a near-duplicate in training. scheme="random" holds
    out individual dishes and is kept only to measure how much that leaks
    (see the `quality` experiment). Dishes without labels are dropped, and
    the training indices come back in random order.
    """
    ids = [str(i) for i in ids]
    has_label = load_labels().reindex(ids).notna().all(1).values
    tr = set((RAW / "dish_ids/splits/depth_train_ids.txt").read_text().split())
    te = set((RAW / "dish_ids/splits/depth_test_ids.txt").read_text().split())
    tr_idx = np.array([k for k, i in enumerate(ids) if i in tr and has_label[k]])
    te_idx = np.array([k for k, i in enumerate(ids) if i in te and has_label[k]])
    rng = np.random.RandomState(seed)
    rng.shuffle(tr_idx)
    n_va = int(val_frac * len(tr_idx))
    if scheme == "random":
        return tr_idx[n_va:], tr_idx[:n_va], te_idx
    sess = sessions(ids)
    held, count = set(), 0
    for s in rng.permutation(np.unique(sess[tr_idx])):
        if count >= n_va:
            break
        held.add(s)
        count += int((sess[tr_idx] == s).sum())
    in_val = np.isin(sess[tr_idx], list(held))
    return tr_idx[~in_val], tr_idx[in_val], te_idx


def load_features(name="dinov2-base"):
    """Load a feature file written by extract_features.py.

    Returns (ids, arrays, y) where arrays is the npz mapping and y is the
    label matrix aligned with ids (NaN rows for unlabeled dishes).
    """
    z = np.load(FEATURES / f"{name}.npz")
    ids = [str(i) for i in z["ids"]]
    y = load_labels().reindex(ids).values.astype(np.float32)
    return ids, z, y
