"""Probe the finished estimator with tests that go beyond test-set error.
Results go to models/runs/probe.json and docs/figures.

    timing      seconds per photo and photos per second
    invariance  does the estimate stay put when the photo is flipped or
                turned? (it should: the plate has not changed), and does
                averaging over those views at prediction time reduce error?
    zoom        does the estimate rise when the same food is drawn larger?
                (it should: a bigger portion has more calories)
    occlusion   where in the photo do the calories come from, and does that
                agree with where the depth sensor says the food is?
    cafe2       out-of-distribution test on a second cafeteria that is in
                none of the training or test splits

AI attribution: this file was generated with Claude Code (Anthropic) and
reviewed by the authors. See ATTRIBUTION.md.

Usage: python src/probe.py
"""
import argparse
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from analysis import BLUE, GREY, ORANGE, SOFT, save
from data import RAW, RUNS, image_path, load_features, load_labels
from explain import occlusion_map, overlay, zoom
from heads import report
from predict import CalorieEstimator

ZOOMS = (0.7, 0.85, 1.0, 1.15, 1.3)


def photos(ids):
    return [Image.open(image_path(str(i))).convert("RGB") for i in ids]


def timing(est, imgs):
    """Latency for one photo at a time and throughput for a batch."""
    est.estimate(imgs[:2])  # warm-up
    t = []
    for im in imgs[:20]:
        t0 = time.time()
        est.estimate([im])
        t.append(time.time() - t0)
    t0 = time.time()
    est.estimate(imgs[:64])
    return {"device": est.device, "backbones": [m["name"] for m in est.members],
            "seconds_per_photo_median": float(np.median(t)),
            "seconds_per_photo_p95": float(np.percentile(t, 95)),
            "photos_per_second_batched": 64 / (time.time() - t0)}


def invariance(est, imgs):
    """Spread of the calorie estimate over four views: as taken, two flips, half turn."""
    ops = [None, Image.FLIP_LEFT_RIGHT, Image.FLIP_TOP_BOTTOM, Image.ROTATE_180]
    spread, rel = [], []
    for im in imgs:
        variants = [im if o is None else im.transpose(o) for o in ops]
        p, _ = est.estimate(variants)
        spread.append(p[:, 0].max() - p[:, 0].min())
        rel.append((p[:, 0].max() - p[:, 0].min()) / max(p[:, 0].mean(), 1))
    return {"n_plates": len(imgs), "transforms": "identity, 2 flips, half turn",
            "median_range_kcal": float(np.median(spread)),
            "median_range_pct_of_estimate": float(100 * np.median(rel))}


def zoom_test(est, imgs):
    """Estimated calories and mass as the plate is drawn smaller or larger."""
    ratios = []
    for im in imgs:
        p, _ = est.estimate([zoom(im, f) for f in ZOOMS])
        ratios.append(p[:, :2] / np.maximum(p[2, :2], 1e-6))
    r = np.array(ratios)
    med = np.median(r, 0)
    fig, ax = plt.subplots(figsize=(5, 3.4))
    ax.plot(ZOOMS, np.array(ZOOMS) ** 2, color=GREY, lw=1.5, ls="--",
            label="if estimate followed visible area")
    ax.fill_between(ZOOMS, np.percentile(r[:, :, 0], 25, 0), np.percentile(r[:, :, 0], 75, 0),
                    color="#cce3fd")
    ax.plot(ZOOMS, med[:, 0], color=BLUE, lw=2, marker="o", label="calories (median, IQR band)")
    ax.plot(ZOOMS, med[:, 1], color=ORANGE, lw=2, marker="s", label="mass (median)")
    ax.set_xlabel("how much larger the food is drawn (1.0 = original photo)")
    ax.set_ylabel("estimate relative to original")
    ax.set_title("A bigger-looking portion gets a bigger estimate")
    ax.yaxis.grid(True)
    ax.legend(fontsize=8)
    save(fig, "zoom_test")
    return {"n_plates": len(imgs), "zoom_factors": list(ZOOMS),
            "median_calorie_ratio": med[:, 0].tolist(), "median_mass_ratio": med[:, 1].tolist(),
            "share_of_plates_monotonic_in_calories":
                float((np.diff(r[:, :, 0], axis=1) > 0).all(1).mean())}


def occlusion_test(est, ids, imgs, depth_maps, grid=(6, 8)):
    """Occlusion maps, and how well they agree with where the food physically is.

    The depth sensor gives an independent food mask (anything rising off the
    table). For each plate we compare the mean calorie drop from hiding cells
    on the food with the drop from hiding cells off the food.
    """
    on, off, heats = [], [], []
    for im, d in zip(imgs, depth_maps):
        heat = occlusion_map(est, im, grid)
        heats.append(heat)
        height = np.where(d > 0.2, np.clip(1 - d, 0, None), 0)
        cells = height.reshape(grid[0], d.shape[0] // grid[0], grid[1],
                               d.shape[1] // grid[1]).mean((1, 3))
        food = cells > 0.01
        if food.any() and (~food).any():
            on.append(heat[food].mean())
            off.append(heat[~food].mean())
    fig, axes = plt.subplots(2, 6, figsize=(13, 3.6))
    for k in range(6):
        axes[0, k].imshow(imgs[k])
        axes[1, k].imshow(overlay(imgs[k], heats[k]))
        axes[0, k].axis("off")
        axes[1, k].axis("off")
    fig.suptitle("Top: photo. Bottom: red = hiding this area lowers the calorie estimate most",
                 x=0.02, ha="left", fontweight="bold")
    save(fig, "occlusion_examples")
    return {"n_plates": len(on), "mean_kcal_drop_hiding_a_food_cell": float(np.mean(on)),
            "mean_kcal_drop_hiding_a_table_cell": float(np.mean(off)),
            "share_of_plates_where_food_cells_matter_more":
                float((np.array(on) > np.array(off)).mean())}


def cafe2_test(est, test_familiarity):
    """Accuracy, range coverage and familiarity on the unseen cafeteria."""
    ids = (RAW / "cafe2_ids.txt").read_text().split()
    y = load_labels().reindex(ids).values.astype(np.float32)
    keep = (y[:, 1] > 0) & (y[:, 0] > 0)
    ids, y = [i for i, k in zip(ids, keep) if k], y[keep]
    p, fam = est.estimate(photos(ids))
    err = np.abs(p - y)
    inside = err <= est.half_width(p)
    flagged = fam < est.familiarity_threshold
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4), gridspec_kw={"wspace": 0.25})
    bins = np.linspace(min(fam.min(), test_familiarity.min()), 1, 30)
    axes[0].hist(test_familiarity, bins, color=BLUE, alpha=0.75, label="test plates (same cafeteria)")
    axes[0].hist(fam, bins, color=ORANGE, alpha=0.75, label="second cafeteria")
    axes[0].axvline(est.familiarity_threshold, color=SOFT, ls="--", lw=1)
    axes[0].set_xlabel("similarity to nearest training photo (dashed: warning threshold)")
    axes[0].set_ylabel("plates")
    axes[0].set_title("Second-cafeteria photos look unfamiliar")
    axes[0].legend(fontsize=8)
    order = np.argsort(fam)
    thirds = np.array_split(order, 3)
    axes[1].bar(["least familiar\nthird", "middle\nthird", "most familiar\nthird"],
                [err[t, 0].mean() for t in thirds], color=ORANGE, width=0.6)
    axes[1].set_ylabel("calorie error, kcal")
    axes[1].set_title("...but familiarity does not predict the error")
    axes[1].yaxis.grid(True)
    axes[1].set_axisbelow(True)
    save(fig, "cafe2")
    return {"n_plates": len(ids), "calories": report(p[:, 0], y[:, 0]),
            "mass": report(p[:, 1], y[:, 1]),
            "coverage_of_90pct_range_calories": float(inside[:, 0].mean()),
            "share_flagged_unfamiliar": float(flagged.mean()),
            "share_of_test_plates_flagged": float((test_familiarity
                                                   < est.familiarity_threshold).mean()),
            "mae_flagged": float(err[flagged, 0].mean()) if flagged.any() else None,
            "mae_not_flagged": float(err[~flagged, 0].mean()) if (~flagged).any() else None,
            "mae_by_familiarity_third": [float(err[t, 0].mean()) for t in thirds]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fresh", action="store_true", help="redo stages already saved")
    args = ap.parse_args()
    est = CalorieEstimator()
    preds = np.load(RUNS / "final_preds.npz")
    test_ids = preds["ids"][preds["test_idx"]]
    rng = np.random.RandomState(0)
    pick = rng.permutation(len(test_ids))
    ids_all, z, _ = load_features("dinov2-base")
    row = {i: k for k, i in enumerate(ids_all)}

    path = RUNS / "probe.json"
    out = json.loads(path.read_text()) if path.exists() and not args.fresh else {}
    sample = photos(test_ids[pick[:100]])
    occ_ids = test_ids[pick[:40]]
    stages = {
        "timing": lambda: timing(est, sample),
        "invariance": lambda: invariance(est, sample[:60]),
        "zoom": lambda: zoom_test(est, sample),
        "occlusion": lambda: occlusion_test(
            est, occ_ids, sample[:40], [z["map_sen"][row[str(i)]] for i in occ_ids]),
    }
    for name, run in stages.items():  # finished stages are kept unless --fresh
        if name not in out:
            out[name] = run()
            path.write_text(json.dumps(out, indent=1))
    # Check the saved pipeline end to end: re-predict the whole test set from
    # the photos and compare with the predictions made from cached features.
    p, fam = est.estimate(photos(test_ids))
    out["end_to_end_check"] = {
        "test_mae_from_photos": float(np.abs(p[:, 0] - preds["y"][preds["test_idx"], 0]).mean()),
        "max_abs_difference_from_cached_predictions_kcal":
            float(np.abs(p[:, 0] - preds["test"][:, 0]).max())}
    if "cafe2" not in out:
        out["cafe2"] = cafe2_test(est, fam)
    if "flip_averaging" not in out:
        # Follow-up to the invariance result: average the estimate over the
        # four flips / half turn at prediction time and see if error drops.
        y_te = preds["y"][preds["test_idx"], 0]
        flips = [Image.FLIP_LEFT_RIGHT, Image.FLIP_TOP_BOTTOM, Image.ROTATE_180]
        views = [p] + [est.estimate([im.transpose(o) for im in photos(test_ids)])[0]
                       for o in flips]
        avg = np.mean(views, 0)
        out["flip_averaging"] = {
            "test_mae_single_view": float(np.abs(p[:, 0] - y_te).mean()),
            "test_mae_average_of_4_views": float(np.abs(avg[:, 0] - y_te).mean()),
            "all_targets_single_view": np.abs(p - preds["y"][preds["test_idx"]]).mean(0).tolist(),
            "all_targets_average_of_4_views":
                np.abs(avg - preds["y"][preds["test_idx"]]).mean(0).tolist()}
    path.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
