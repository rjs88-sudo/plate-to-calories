# Food photo to calories — feasibility prototype (2026-12-03)

Candidate CS372 final project on Nutrition5k (Thames et al., CVPR 2021):
predict calories, mass, fat, carbohydrate and protein from one overhead photo.
Paused after a feasibility run; not yet chosen over the Fed-speak candidate
in `../fedspeak`. Code was written with Claude Code (attribution required if used).

## Results (paper's depth split: 2,754 train / 507 test dishes, 3 seeds)
Mean absolute error, with percent of the test-set mean in brackets.

| Input | Calories (kcal) | Mass (g) |
|---|---|---|
| Predict train mean | 168.7 (66.0%) | 122.1 (61.5%) |
| Photo only (frozen DINOv2-base + MLP head) | 50.3 (19.7%) | 26.5 (13.4%) |
| Photo + estimated depth (Depth Anything V2 small) | 50.9 (19.9%) | 28.1 (14.1%) |
| Photo + sensor depth | 48.0 (18.8%) | 25.7 (12.9%) |
| Paper, photo only | 70.6 (26.1%) | 40.4 (18.8%) |
| Paper, depth as 4th channel | 47.6 (18.8%) | 40.7 (18.9%) |
| Paper, volume scalar | 41.3 (16.5%) | 29.4 (13.7%) |

Full table for all five targets: `models/runs/head_comparison.json`.

Caveats: the paper's photo-only row uses a different protocol (side-angle
video frames); depth was used crudely here (depth map through the same
backbone plus hand-made height statistics, no food segmentation); seed spread
is about 0.6 kcal; 4 dishes missing (3 not downloadable, 1 corrupt depth file).

## Layout
- `src/download.py` — overhead RGB + depth images for the depth split (1.8 GB, not in git)
- `src/extract_features.py` — frozen features and depth maps to `data/features/features.npz` (119 MB, not in git; about 25 minutes on the Mac GPU)
- `src/train_head.py` — trains and compares the input variants (about 25 minutes)
- `data/raw/metadata`, `data/raw/dish_ids` — labels and the paper's splits

## To resume
The environment, images and features are still on disk, so:

    .venv/bin/python src/train_head.py

From scratch:

    uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt
    .venv/bin/python src/download.py
    .venv/bin/python src/extract_features.py
    .venv/bin/python src/train_head.py

## Not done
Fine-tuning the backbone, backbone comparison, vision-LLM comparison, error
analysis by food type, uncertainty ranges, own-meal test, web demo, README /
SETUP / ATTRIBUTION, videos, self-assessment.
