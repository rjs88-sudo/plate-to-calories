"""Web demo: upload an overhead photo of a plate, get calories, mass and
macronutrients with 90% ranges, a familiarity warning for photos unlike the
training data, and an optional map of which regions drive the estimate.

AI attribution: this file was generated with Claude Code (Anthropic) and
reviewed by the authors. See ATTRIBUTION.md.

Usage: python src/app.py        (then open http://127.0.0.1:7860)
"""
import hashlib
import logging
import time
from collections import OrderedDict

import gradio as gr

from data import ROOT, UNITS
from explain import occlusion_map, overlay
from predict import CalorieEstimator, prepare

(ROOT / "logs").mkdir(exist_ok=True)
logging.basicConfig(filename=ROOT / "logs" / "app.log", level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)
log = logging.getLogger("plate_to_calories")
estimator = CalorieEstimator()
CACHE, CACHE_SIZE = OrderedDict(), 64
LABELS = {"calories": "Calories", "mass": "Weight", "fat": "Fat",
          "carb": "Carbohydrate", "protein": "Protein"}


def analyse(photo, explain):
    """Gradio callback: photo -> headline, table rows, optional heat map."""
    if photo is None:
        raise gr.Error("Add a photo first.")
    if min(photo.size) < 128:
        raise gr.Error("That photo is too small. Use one at least 128 pixels on each side.")
    t0 = time.time()
    key = (hashlib.md5(photo.tobytes()).hexdigest(), explain)
    if key in CACHE:
        CACHE.move_to_end(key)
        log.info("cache hit %s", key[0][:8])
        return CACHE[key]
    try:
        out, familiarity = estimator.predict(photo)
        heat = None
        if explain:
            img = prepare(photo)
            heat = overlay(img, occlusion_map(estimator, img))
    except Exception:
        log.exception("inference failed")
        raise gr.Error("Something went wrong reading that photo. Try a different one.")
    kcal, lo, hi = out["calories"]
    headline = f"## About {kcal:.0f} kcal\nLikely between {lo:.0f} and {hi:.0f} kcal"
    if familiarity < estimator.familiarity_threshold:
        headline += ("\n\n**Heads up:** this photo looks unlike the cafeteria photos the "
                     "model learned from, so treat the numbers as a rough guess.")
    rows = [[LABELS[t], f"{p:.0f} {u}", f"{a:.0f} to {b:.0f} {u}"]
            for (t, (p, a, b)), u in zip(out.items(), UNITS)]
    result = (headline, rows, heat)
    CACHE[key] = result
    if len(CACHE) > CACHE_SIZE:
        CACHE.popitem(last=False)
    log.info("photo %s kcal=%.0f familiarity=%.2f explain=%s seconds=%.2f",
             key[0][:8], kcal, familiarity, explain, time.time() - t0)
    return result


def build():
    """Assemble the interface."""
    examples = sorted(str(p) for p in (ROOT / "data" / "examples").glob("*.png"))
    with gr.Blocks(title="Plate to calories", analytics_enabled=False) as demo:
        gr.Markdown("# Plate to calories\nTake a photo of your plate from directly above "
                    "and get an estimate of what is on it. Trained on 2,754 weighed "
                    "cafeteria plates from the Nutrition5k dataset.")
        with gr.Row():
            with gr.Column():
                photo = gr.Image(type="pil", label="Photo of the plate, from above",
                                 sources=["upload", "webcam", "clipboard"])
                explain = gr.Checkbox(label="Show which parts of the photo matter "
                                            "(takes a few seconds longer)")
                go = gr.Button("Estimate", variant="primary")
                if examples:
                    gr.Examples(examples, inputs=photo, label="Example plates")
            with gr.Column():
                headline = gr.Markdown()
                table = gr.Dataframe(headers=["", "Estimate", "90% range"],
                                     interactive=False)
                heat = gr.Image(label="Red = hiding this area lowers the calorie estimate most")
        gr.Markdown("The range is built so that the true value falls inside it for about "
                    "9 plates in 10. The model only sees the photo: oil, butter and "
                    "sauces that are not visible are not counted. Not medical advice.")
        go.click(analyse, [photo, explain], [headline, table, heat])
    return demo


if __name__ == "__main__":
    build().launch()
