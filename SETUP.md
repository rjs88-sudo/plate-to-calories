# Setup

Tested on macOS 15 (Apple M2 Pro, 16 GB) with Python 3.12. The code picks the
Apple GPU, then CUDA, then CPU automatically. Nothing here needs an API key or
an account.

## 1. Install

```bash
git clone https://github.com/rjs88-sudo/plate-to-calories.git && cd plate-to-calories
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 2. Run the demo (no dataset needed)

The trained heads are in the repo (`models/calorie_estimator.pt`). The first
run downloads the pretrained backbones from Hugging Face (about 1.5 GB).

```bash
python src/app.py                           # web demo at http://127.0.0.1:7860
python src/predict.py data/examples/<any>.png   # same model from the command line
python src/predict.py data/examples --csv predictions.csv   # every photo in a folder
```

The CSV has one row per photo: each target's estimate with the low and high
ends of its 90% range, the familiarity score, and whether the photo was
flagged as unlike the training photos. Files that cannot be read as images are
skipped with a message.

If the app crashes on a Mac with `unrecognized selector sent to instance`, the
installed PyTorch does not support that macOS version's Apple GPU. Run on the
CPU instead (a few seconds per photo):

```bash
PLATE_DEVICE=cpu python src/app.py
```

## 3. Reproduce the results (optional, about 3 hours on the M2 Pro)

```bash
# Data: overhead photos + depth images for the paper's depth split (1.8 GB),
# and the second-cafeteria photos used as an out-of-distribution test.
python src/download.py
python src/download.py --cafe2

# Frozen features, once per backbone (5 to 25 minutes each).
python src/extract_features.py --backbone dinov2-base --depth
python src/extract_features.py --backbone dinov2-base --side 224
for b in resnet50 clip-vit-b16 dinov2-small dinov2-large; do
  python src/extract_features.py --backbone $b
done

# Experiments on frozen features (about 40 minutes on 8 CPU cores).
python src/experiments.py quality depth backbones ablations tuning curve

# Fine-tuning runs (20 to 40 minutes each on the Apple GPU).
python src/finetune.py --name blocks4 --mode blocks --n-blocks 4 --epochs 10
python src/finetune.py --name blocks4_aug --mode blocks --n-blocks 4 --aug --epochs 10
python src/finetune.py --name lora4_aug --mode lora --n-blocks 4 --aug --epochs 10

# Final model, probes, figures and tables. final.py tries all five backbones
# and keeps the combination with the lowest out-of-fold error.
python src/final.py --backbones dinov2-large dinov2-base dinov2-small clip-vit-b16 resnet50
python src/probe.py
python src/leak_check.py    # seconds; needs only models/runs/final_preds.npz
python src/analysis.py
```

Labels and the paper's train/test split lists are small and are included in
`data/raw/metadata` and `data/raw/dish_ids`.

## Notes

- Three dishes in the split are missing from the dataset bucket and one depth
  image is corrupt; the scripts skip them (3,261 dishes remain).
- The Apple GPU is not bit-for-bit deterministic, so fine-tuning numbers can
  move by a few tenths of a kcal between runs. Head training runs on the CPU
  and is repeatable.
- Set `PYTORCH_ENABLE_MPS_FALLBACK=1` if an operator is reported as missing on
  an older macOS.
