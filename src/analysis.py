"""Turn the saved experiment results into the figures in docs/figures and the
tables in docs/results.md. Reads only files under models/runs (plus photos
for the failure gallery), so it runs in a few seconds.

AI attribution: this file was generated with Claude Code (Anthropic) and
reviewed by the authors. See ATTRIBUTION.md.

Usage: python src/analysis.py
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from data import (FIGURES, PAPER_MAE, PAPER_PCT, ROOT, RUNS, TARGETS, UNITS, image_path,
                  load_ingredients)

BLUE, ORANGE, GREY, INK, SOFT = "#257de0", "#f47230", "#b5b5b5", "#191919", "#666666"
plt.rcParams.update({
    "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#c2c2c2", "axes.labelcolor": SOFT, "xtick.color": SOFT,
    "ytick.color": SOFT, "text.color": INK, "axes.titleweight": "bold",
    "axes.titlesize": 11, "axes.titlelocation": "left", "grid.color": "#e7e7e7",
    "figure.dpi": 150, "savefig.bbox": "tight", "legend.frameon": False})


def load(name):
    """Read models/runs/<name>.json, or None if that experiment has not run."""
    p = RUNS / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else None


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png")
    plt.close(fig)


def hbar(ax, labels, values, colours, errors=None, fmt="{:.1f}"):
    """Horizontal bars with the value written at the end of each bar."""
    y = np.arange(len(labels))[::-1]
    ax.barh(y, values, color=colours, height=0.62, xerr=errors,
            error_kw={"ecolor": SOFT, "lw": 1})
    ax.set_yticks(y, labels)
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    pad = 0.012 * max(values)
    for yi, v, e in zip(y, values, errors if errors is not None else [0] * len(values)):
        ax.text(v + (e or 0) + pad, yi, fmt.format(v), va="center", color=INK)
    ax.set_xlim(0, max(values) * 1.13)
    ax.xaxis.grid(True)
    ax.set_axisbelow(True)


def fig_overview(final):
    """Headline comparison with the paper and the trivial baseline."""
    rows = [("Always guess the average plate", final["train_mean_baseline_test_mae"][0], GREY),
            ("Paper, photo only", PAPER_MAE["paper: photo only (video frames)"][0], GREY),
            ("Paper, photo + depth sensor (4th channel)",
             PAPER_MAE["paper: depth as 4th channel"][0], GREY),
            ("Paper, photo + depth sensor (volume)", PAPER_MAE["paper: volume scalar"][0], GREY),
            ("This project, photo only", final["test_metrics"]["calories"]["mae"], BLUE)]
    rows.sort(key=lambda r: -r[1])
    fig, ax = plt.subplots(figsize=(7, 2.6))
    hbar(ax, [r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows])
    ax.set_title("Calorie error on the 507 test plates (lower is better)")
    ax.set_xlabel("mean absolute error, kcal")
    save(fig, "overview")


def fig_group(res, name, title, highlight, col=0, top=None):
    """Bar chart of test calorie MAE for every configuration in one experiment."""
    items = sorted(res.items(), key=lambda kv: kv[1]["test"][col])[:top]
    labels = [k for k, _ in items]
    fig, ax = plt.subplots(figsize=(7.5, 0.36 * len(items) + 1))
    hbar(ax, labels, [v["test"][col] for _, v in items],
         [BLUE if highlight(k) else GREY for k in labels],
         errors=[v["test_std"][col] for _, v in items])
    ax.set_title(title)
    ax.set_xlabel("test mean absolute error, kcal (bars: spread over 3 seeds)")
    save(fig, name)


def fig_training_curves(abl, finetune):
    """Loss and validation error over training, with and without regularisation."""
    keys = [k for k in abl if "history" in abl[k]]
    fig, axes = plt.subplots(1, 3 if finetune else 2, figsize=(11 if finetune else 8, 3))
    for k, c in zip(keys, (BLUE, ORANGE)):
        lab = "regularised (default)" if k.startswith("default") else "no regularisation"
        axes[0].plot(abl[k]["train_loss"], color=c, lw=2, label=lab)
        axes[1].plot(abl[k]["history"], color=c, lw=2, label=lab)
    axes[0].set_title("Head: training loss")
    axes[0].set_ylabel("L1 loss (mean-scaled)")
    axes[1].set_title("Head: validation calorie error")
    axes[1].set_ylabel("kcal")
    axes[1].set_ylim(40, 80)
    if finetune:
        for (k, r), c in zip(finetune.items(), (BLUE, ORANGE, "#00b894", "#6a4ce2")):
            ep = np.arange(1, len(r["history"]["val"]) + 1)
            axes[2].plot(ep, [v[0] for v in r["history"]["val"]], color=c, lw=2,
                         marker="o", ms=4, label=k)
        axes[2].set_title("Fine-tuning: validation calorie error")
        axes[2].set_ylabel("kcal")
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.yaxis.grid(True)
        ax.legend(fontsize=8)
    save(fig, "training_curves")


def fig_learning_curve(curve):
    fr = sorted(curve, key=float)
    fig, ax = plt.subplots(figsize=(5, 3))
    m = [curve[f]["test"][0] for f in fr]
    s = [curve[f]["test_std"][0] for f in fr]
    x = [float(f) * 100 for f in fr]
    ax.errorbar(x, m, yerr=s, color=BLUE, lw=2, marker="o", capsize=3)
    for xi, mi in zip(x, m):
        ax.annotate(f"{mi:.1f}", (xi, mi), textcoords="offset points", xytext=(0, 8),
                    ha="center")
    ax.set_title("More training plates still help")
    ax.set_xlabel("% of training plates used")
    ax.set_ylabel("test calorie error, kcal")
    ax.yaxis.grid(True)
    save(fig, "learning_curve")


def fig_scatter(p):
    """Predicted vs true calories on the test set, with the 90% ranges."""
    te = p["test_idx"]
    y, pred, half = p["y"][te, 0], p["test"][:, 0], p["half_width"][:, 0]
    inside = np.abs(pred - y) <= half
    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    lim = 1200
    ax.plot([0, lim], [0, lim], color="#c2c2c2", lw=1)
    ax.errorbar(y, pred, yerr=half, fmt="none", ecolor="#cce3fd", lw=0.6, zorder=1)
    ax.scatter(y[inside], pred[inside], s=9, color=BLUE, label="truth inside the range")
    ax.scatter(y[~inside], pred[~inside], s=14, color=ORANGE, marker="D",
               label="truth outside the range")
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel("true calories (weighed), kcal")
    ax.set_ylabel("estimated from the photo, kcal")
    ax.set_title("Estimate vs truth, 507 test plates")
    ax.legend(fontsize=8, loc="upper left")
    save(fig, "scatter")


def fig_error_by_size(p):
    """Absolute and relative error by plate size (calorie quintile)."""
    te = p["test_idx"]
    y, pred = p["y"][te, 0], p["test"][:, 0]
    edges = np.quantile(y, [0, .2, .4, .6, .8, 1])
    b = np.clip(np.digitize(y, edges[1:-1]), 0, 4)
    labels = [f"{edges[k]:.0f}\nto {edges[k + 1]:.0f}" for k in range(5)]
    mae = [np.abs(pred - y)[b == k].mean() for k in range(5)]
    bias = [(pred - y)[b == k].mean() for k in range(5)]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), gridspec_kw={"wspace": 0.3})
    axes[0].bar(labels, mae, color=BLUE, width=0.6)
    axes[0].set_title("Error grows with plate size")
    axes[0].set_ylabel("mean absolute error, kcal")
    axes[1].bar(labels, bias, color=[ORANGE if v < 0 else BLUE for v in bias], width=0.6)
    axes[1].axhline(0, color="#c2c2c2", lw=1)
    axes[1].set_title("Big plates are under-estimated")
    axes[1].set_ylim(min(bias) * 1.2, max(bias) * 1.8)
    axes[1].set_ylabel("mean signed error, kcal")
    for ax, vals in zip(axes, (mae, bias)):
        ax.set_xlabel("true calories of the plate, kcal (fifths of the test set)")
        ax.yaxis.grid(True)
        ax.set_axisbelow(True)
        for k, v in enumerate(vals):
            ax.annotate(f"{v:.0f}", (k, v), textcoords="offset points",
                        xytext=(0, 4 if v >= 0 else -12), ha="center")
    save(fig, "error_by_size")
    return dict(zip(labels, zip(mae, bias)))


def fig_error_by_ingredient(p, min_dishes=12, top=12):
    """Which ingredients go with the largest errors on the test set."""
    te = p["test_idx"]
    ids, y, pred = p["ids"][te], p["y"][te, 0], p["test"][:, 0]
    ingr = load_ingredients()
    names = {}
    for k, i in enumerate(ids):
        for name, grams, kcal in ingr[str(i)]:
            if kcal >= 0.1 * max(y[k], 1):  # a meaningful share of the plate
                names.setdefault(name, []).append(k)
    rows = [(n, np.abs(pred - y)[ks].mean(), (pred - y)[ks].mean(), len(ks))
            for n, ks in names.items() if len(ks) >= min_dishes]
    rows.sort(key=lambda r: -r[1])
    show = rows[:top] + rows[-5:]
    fig, ax = plt.subplots(figsize=(7.5, 0.34 * len(show) + 1))
    overall = np.abs(pred - y).mean()
    hbar(ax, [f"{r[0]} (n={r[3]})" for r in show], [r[1] for r in show],
         [ORANGE if r[1] > overall else BLUE for r in show], fmt="{:.0f}")
    ax.axvline(overall, color=SOFT, lw=1, ls="--")
    ax.set_title("Hardest and easiest ingredients (orange: worse than average)")
    ax.set_xlabel("calorie error on plates where the ingredient gives ≥10% of calories "
                  "(dashed: all plates)")
    save(fig, "error_by_ingredient")
    return rows


def fig_gallery(p, name, order, title):
    """Photos of eight test plates with truth, estimate and main ingredients."""
    te = p["test_idx"]
    ids, y, pred = p["ids"][te], p["y"][te, 0], p["test"][:, 0]
    ingr = load_ingredients()
    fig, axes = plt.subplots(2, 4, figsize=(12, 6.6))
    for ax, k in zip(axes.flat, order[:8]):
        ax.imshow(Image.open(image_path(str(ids[k]))))
        ax.axis("off")
        main = sorted(ingr[str(ids[k])], key=lambda t: -t[2])[:3]
        ax.set_title(f"true {y[k]:.0f}, estimated {pred[k]:.0f} kcal\n"
                     + ", ".join(m[0] for m in main), fontsize=8, fontweight="normal")
    fig.suptitle(title, x=0.02, ha="left", fontweight="bold")
    save(fig, name)


def fig_coverage(final):
    """Coverage and width of the two kinds of 90% range, for calories."""
    u = final["uncertainty"]
    kinds = ["constant width", "width scales with estimate"]
    fig, axes = plt.subplots(1, 2, figsize=(8, 2.6))
    cov = [100 * u[k]["coverage"][0] for k in kinds]
    wid = [u[k]["median_half_width"][0] for k in kinds]
    for ax, vals, t, f in ((axes[0], cov, "Share of test plates inside the range, %", "{:.1f}"),
                           (axes[1], wid, "Typical half-width of the range, kcal", "{:.0f}")):
        hbar(ax, kinds, vals, [GREY, BLUE], fmt=f)
        ax.set_title(t)
    axes[0].axvline(90, color=SOFT, lw=1, ls="--")
    axes[1].set_yticklabels([])
    save(fig, "coverage")


def bootstrap_mae(pred, y, n_draws=5000, seed=0):
    """95% bootstrap interval for test MAE, resampling test plates with replacement."""
    rng = np.random.default_rng(seed)
    err = np.abs(pred - y)
    draws = rng.integers(0, len(err), (n_draws, len(err)))
    means = err[draws].mean(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def leak_section(r):
    """docs/results.md lines for models/runs/leak_check.json (src/leak_check.py)."""
    rows = [(name, s["n_plates"], f"{100 * s['share_near_copy']:.1f}%",
             f"{100 * s['share_session_shared']:.1f}%") for name, s in r["splits"].items()]
    md = ["## Is the paper's test split leaky?\n", table(
        ["Held-out set", "Plates", f"Within {r['near_seconds']} s of a training plate",
         "Session shared with training"], rows), ""]
    rows = []
    for key, label in (("test_error_by_near_copy", "within two minutes of a training plate"),
                       ("test_error_by_shared_session", "session shared with training")):
        g = r[key]
        rows.append((label, f"{g['yes']['mae']:.1f} (n={g['yes']['n_plates']})",
                     f"{g['no']['mae']:.1f} (n={g['no']['n_plates']})",
                     "{:.1f} to {:.1f}".format(*g["difference_95pct_interval"])))
    md += [table(["Final-model test error, plates that are…", "Yes", "No",
                  "Difference, 95% interval"], rows), ""]
    return md


def table(header, rows):
    """Markdown table."""
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(out + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def group_table(res, extra=None):
    rows = [(k, f"{v['val'][0]:.1f}", f"{v['test'][0]:.1f} ± {v['test_std'][0]:.1f}",
             f"{v['test_pct'][0]:.1f}%") for k, v in
            sorted(res.items(), key=lambda kv: kv[1]["val"][0])]
    return table(["Configuration", "Validation MAE (kcal)", "Test MAE (kcal)", "Test MAE %"],
                 rows)


def main():
    md = ["# Results tables\n", "Generated by `src/analysis.py` from `models/runs/*.json`. "
          "All numbers are calorie mean absolute error unless a column says otherwise; "
          "± is the standard deviation over three seeds.\n"]
    final = load("final")
    titles = {"quality": "Data-quality fixes", "depth": "Does depth help?",
              "backbones": "Backbone comparison", "ablations": "Ablations",
              "tuning": "Hyperparameter search", "curve": "Learning curve"}
    for g, title in titles.items():
        res = load(g)
        if res:
            md += [f"## {title}\n", group_table(res), ""]
        if g == "quality" and load("leak_check"):
            md += leak_section(load("leak_check"))
    if load("depth"):
        fig_group(load("depth"), "depth", "Estimated depth does not help; sensor depth helps "
                  "a little", lambda k: k == "photo only")
    if load("backbones"):
        fig_group(load("backbones"), "backbones", "Same head, different frozen backbones",
                  lambda k: "MLP" in k)
    if load("ablations"):
        fig_group(load("ablations"), "ablations", "Ablations: one change at a time from the "
                  "default", lambda k: k.startswith("default"))
    if load("tuning"):
        fig_group(load("tuning"), "tuning", "Hyperparameter search (ten best by test error)",
                  lambda k: False, top=10)
    if load("curve"):
        fig_learning_curve(load("curve"))
    finetune = {p.stem.replace("finetune_", ""): json.loads(p.read_text())
                for p in sorted(RUNS.glob("finetune_*.json"))}
    if load("ablations"):
        fig_training_curves(load("ablations"), finetune)
    if finetune:
        rows = [(k, f"{r['trainable_params'] / 1e6:.1f} M", r["best_epoch"],
                 f"{r['val'][0]:.1f}", f"{r['test'][0]:.1f}",
                 f"{r['history']['seconds'][-1] / 60:.0f} min") for k, r in finetune.items()]
        r0 = next(iter(finetune.values()))["frozen_head"]
        rows.insert(0, ("frozen backbone, head only", "-", "-", f"{r0['val'][0]:.1f}",
                        f"{r0['test'][0]:.1f}", "1 min"))
        md += ["## Fine-tuning the backbone\n",
               table(["Run", "Trainable parameters", "Best epoch", "Validation MAE (kcal)",
                      "Test MAE (kcal)", "Training time"], rows), ""]
    if final:
        p = np.load(RUNS / "final_preds.npz")
        fig_overview(final)
        fig_scatter(p)
        fig_coverage(final)
        fig_error_by_size(p)
        ingr_rows = fig_error_by_ingredient(p)
        err = np.abs(p["test"][:, 0] - p["y"][p["test_idx"], 0])
        fig_gallery(p, "worst_cases", np.argsort(-err), "The eight largest calorie errors")
        fig_gallery(p, "typical_cases", np.argsort(np.abs(err - np.median(err))),
                    "Eight plates with a typical (median) error")
        md += ["## Final model, all five targets (test set)\n", table(
            ["Target", "MAE", "MAE 95% interval", "MAE %", "RMSE", "R²", "Within 20%",
             "Paper photo-only MAE %", "Paper depth (4th channel) MAE %",
             "Paper depth (volume scalar) MAE %"],
            [(t, f"{m['mae']:.1f} {u}", "{:.1f} to {:.1f}".format(
                  *bootstrap_mae(p["test"][:, j], p["y"][p["test_idx"], j])),
              f"{m['mae_pct']:.1f}%", f"{m['rmse']:.1f}",
              f"{m['r2']:.3f}", f"{100 * m['within_20pct']:.0f}%",
              f"{PAPER_PCT['paper: photo only (video frames)'][j]}%",
              f"{PAPER_PCT['paper: depth as 4th channel'][j]}%",
              f"{PAPER_PCT['paper: volume scalar'][j]}%")
             for j, (t, u) in enumerate(zip(TARGETS, UNITS))
             for m in [final["test_metrics"][t]]]),
            "", "The interval resamples the 507 test plates with replacement "
            "(5,000 draws, `bootstrap_mae`).", ""]
        md += ["## Ensemble\n", table(
            ["Backbone", "One head (mean of 5)", "5-fold ensemble", "Out-of-fold MAE"],
            [(b, f"{r['single_head_test_mae']:.1f}", f"{r['five_fold_ensemble_test_mae']:.1f}",
              f"{r['oof_mae']:.1f}") for b, r in final["per_backbone"].items()]), "",
            table(["Greedy selection step", "Out-of-fold MAE", "Test MAE"],
                  [(f"+ {s['added']}", f"{s['oof_mae']:.1f}", f"{s['test_mae']:.1f}")
                   for s in final["selection_steps"]]), ""]
        u = final["uncertainty"]
        md += ["## 90% ranges (test set)\n", table(
            ["Method"] + [f"{t} coverage" for t in TARGETS] + ["calorie median half-width"],
            [(k, *[f"{100 * c:.1f}%" for c in u[k]["coverage"]],
              f"{u[k]['median_half_width'][0]:.0f} kcal")
             for k in ("constant width", "width scales with estimate")]), ""]
        md += ["## Error by main ingredient (test set)\n", table(
            ["Ingredient", "Plates", "MAE (kcal)", "Mean signed error (kcal)"],
            [(r[0], r[3], f"{r[1]:.0f}", f"{r[2]:+.0f}") for r in ingr_rows]), ""]
    probe = load("probe")
    if probe:
        md += ["## Probes\n", "```json", json.dumps(probe, indent=1), "```", ""]
    (ROOT / "docs" / "results.md").write_text("\n".join(md))
    print("wrote docs/results.md and", len(list(FIGURES.glob("*.png"))), "figures")


if __name__ == "__main__":
    main()
