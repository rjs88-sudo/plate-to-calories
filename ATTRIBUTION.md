# Attribution

Project by Reilly Snyder and Krisztian Meszaros (COMPSCI 372, Duke, Fall 2026).

## Dataset

- **Nutrition5k** — Thames, Karpur, Norris, Xia, Panait, Weyand and Sim,
  "Nutrition5k: Towards Automatic Nutritional Understanding of Generic Food",
  CVPR 2021. Photos, depth images, labels and the train/test split lists come
  from the authors' public bucket (`gs://nutrition5k_dataset`), released under
  the Creative Commons Attribution 4.0 licence. The files in
  `data/raw/metadata`, `data/raw/dish_ids` and `data/examples` are copied from
  it unchanged. The paper's Table 3 numbers quoted in this repo are theirs.

## Pretrained models (downloaded from Hugging Face, weights not modified unless fine-tuned)

| Model | Used for | Source | Licence |
|---|---|---|---|
| DINOv2 small / base / large | image backbone | `facebook/dinov2-*`, Oquab et al. 2023 | Apache 2.0 |
| CLIP ViT-B/16 (vision tower) | image backbone | `openai/clip-vit-base-patch16`, Radford et al. 2021 | MIT |
| ResNet-50 | image backbone | `microsoft/resnet-50`, He et al. 2016 | Apache 2.0 |
| Depth Anything V2 Small | depth estimated from the photo | `depth-anything/Depth-Anything-V2-Small-hf`, Yang et al. 2024 | Apache 2.0 |

## Methods taken from the literature

- Low-rank adaptation (LoRA): Hu et al., ICLR 2022. Implemented from the
  paper's description in `src/finetune.py` (`LoRALinear`), no library.
- Linear-probe-then-fine-tune: Kumar et al., ICLR 2022.
- Split conformal prediction: Vovk et al. 2005; Angelopoulos and Bates 2021
  tutorial. Implemented in `src/final.py`.
- Occlusion sensitivity maps: Zeiler and Fergus, ECCV 2014. Implemented in
  `src/explain.py`.

## Libraries

PyTorch, torchvision, Hugging Face Transformers, scikit-learn (ridge
regression, grouped K-fold), NumPy, pandas, Pillow, Matplotlib, Gradio.
Versions are pinned in `requirements.txt`.

## AI development tools

This project was built with **Claude Code** (Anthropic), an agentic coding
assistant, as the course policy allows. Every file in `src/` carries a
file-level attribution comment because the code in it was AI-generated.

**What was generated.** All Python source in `src/`, the plotting code, the
Gradio demo, and first drafts of `README.md`, `SETUP.md` and this file were
written by Claude Code working from our instructions. It also ran the
experiments on a team member's laptop and produced the figures and `docs/results.md` from
the saved result files.

**What we decided.** The project choice (calories from a food photo on
Nutrition5k, picked over an alternative text-classification project after an
early feasibility run of both), the framing as "can a plain photo with a modern
backbone match the paper's depth-sensor model", and the decision to go ahead
after the estimated-depth idea came back with a null result.

**Added after the main build.** After a review of the project against the
rubric, Claude (Anthropic, claude.ai) generated, at Krisztian's request:
`src/leak_check.py` (the check that the paper's test split is not leaking
near-duplicates); the folder-to-CSV mode of `src/predict.py`; the
confidence-interval and leak-check sections of `src/analysis.py`; the
`PLATE_DEVICE` CPU override in
`src/extract_features.py`; the removal of unused code from `src/heads.py` and
`src/finetune.py`; and corrections to the headline comparison in the README
and to the commands in `SETUP.md`. Krisztian reviewed each change before
committing it.

**What had to be debugged, fixed or reworked along the way.**

- *Validation leak.* The first version held out a random 15% of training
  dishes for validation and reported 35 kcal validation error against 51 kcal
  test error. The cause was that plates were photographed repeatedly as food
  was added, so 94% of the random-validation dishes had been captured within
  two minutes of a training dish. Validation was rebuilt to hold out whole
  capture sessions (`sessions` and `split_indices` in `src/data.py`); the two
  errors then agreed (48 vs 51 kcal) and every experiment was rerun.
- *Depth units and a camera-height shortcut.* Raw sensor depth is not on one
  scale: a few early dishes use a unit ten times smaller, and the camera sat
  at two different heights. The first depth statistics looked better without
  any rescaling, which turned out to be a shortcut: the camera height alone,
  one number with no food in it, predicts calories far better than guessing
  the average, because the two camera set-ups photographed different kinds of
  plates. Each depth map is therefore rescaled by its own table-plane value
  (`extract_features.py`), and the `quality` experiment reports all three.
- *Missing and corrupt files.* Three dishes are absent from the bucket and one
  depth image cannot be decoded; extraction was changed to skip them and to
  keep the same dish list in every feature file so that models built on
  different backbones can be averaged.
- *Library change.* The fine-tuning code was first written against older
  attribute names for the DINOv2 attention layers (`attention.attention.query`)
  and failed; it was corrected to the names in the installed Transformers
  version (`attention.q_proj`, `attention.v_proj`).
- *Hardware limit.* Fine-tuning at the 448-pixel resolution used for the
  frozen features did not fit in 16 GB of memory (minutes per step once the
  machine started swapping), so fine-tuning runs use 224-pixel inputs and are
  compared against frozen features at the same 224 pixels.

**How results were checked.** The figures and the tables in
`docs/results.md` are generated from the JSON files in `models/runs` by
`src/analysis.py`. The README itself is written by hand, and its numbers are
copied from those tables. `src/probe.py` re-predicts the whole test set from the
raw photos through the saved model to confirm it matches the cached-feature
evaluation.
