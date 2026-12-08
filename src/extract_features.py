"""Precompute frozen image features for every Nutrition5k overhead photo, once
per backbone, so that regression-head experiments run in seconds.

For each backbone the feature is the CLS token concatenated with the mean
patch token (pooled output for the ResNet). With --depth the script also
stores what the depth experiment needs:

  * an ESTIMATED depth map from the photo (Depth Anything V2, monocular)
  * features of the estimated depth map and of the SENSOR depth map
    (RealSense depth_raw.png), each rendered as a grey image
  * small low-resolution copies of both depth maps for hand-made statistics
  * the per-image depth unit (median raw sensor value) used to rescale them

AI attribution: this file was generated with Claude Code (Anthropic) and
reviewed by the authors. See ATTRIBUTION.md.

Usage:
    python src/extract_features.py --backbone dinov2-base --depth
    python src/extract_features.py --backbone resnet50
    python src/extract_features.py --backbone dinov2-base --side 224
    python src/extract_features.py --backbone dinov2-base --cafe2
"""
import argparse
import os

import numpy as np
import torch
from PIL import Image
from transformers import (AutoImageProcessor, AutoModel,
                          AutoModelForDepthEstimation, CLIPVisionModel)

from data import FEATURES, RAW, image_path

IMAGENET = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
CLIP = ([0.4815, 0.4578, 0.4082], [0.2686, 0.2613, 0.2758])
# name -> (Hugging Face id, default input side in pixels, (mean, std))
BACKBONES = {
    "resnet50": ("microsoft/resnet-50", 448, IMAGENET),
    "clip-vit-b16": ("openai/clip-vit-base-patch16", 224, CLIP),
    "dinov2-small": ("facebook/dinov2-small", 448, IMAGENET),
    "dinov2-base": ("facebook/dinov2-base", 448, IMAGENET),
    "dinov2-large": ("facebook/dinov2-large", 448, IMAGENET),
}
DEPTH_MODEL = "depth-anything/Depth-Anything-V2-Small-hf"


def pick_device():
    """PLATE_DEVICE if set (for example cpu), otherwise Apple GPU, then CUDA, then CPU."""
    if os.environ.get("PLATE_DEVICE"):
        return os.environ["PLATE_DEVICE"]
    if torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"


def to_tensor(img, side, norm):
    """PIL RGB image -> normalised 1 x 3 x side x side float tensor."""
    mean = torch.tensor(norm[0]).view(1, 3, 1, 1)
    std = torch.tensor(norm[1]).view(1, 3, 1, 1)
    a = np.asarray(img.resize((side, side), Image.BICUBIC), dtype=np.float32) / 255
    return (torch.from_numpy(a).permute(2, 0, 1)[None] - mean) / std


def grey_to_rgb(d):
    """2-D array scaled to [0, 1] -> 3-channel PIL image."""
    g = (np.clip(d, 0, 1) * 255).astype(np.uint8)
    return Image.fromarray(np.stack([g] * 3, -1))


def load_backbone(name, device):
    """Return the frozen backbone in eval mode."""
    hf_id = BACKBONES[name][0]
    cls = CLIPVisionModel if name.startswith("clip") else AutoModel
    return cls.from_pretrained(hf_id).to(device).eval()


def embed(backbone, x):
    """Batch of images -> one feature vector each (numpy, float32)."""
    out = backbone(pixel_values=x)
    h = out.last_hidden_state
    if h.dim() == 4:  # convolutional backbone: use the pooled feature map
        return out.pooler_output.flatten(1).float().cpu().numpy()
    return torch.cat([h[:, 0], h[:, 1:].mean(1)], -1).float().cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="dinov2-base", choices=BACKBONES)
    ap.add_argument("--side", type=int, default=None, help="input side in pixels")
    ap.add_argument("--depth", action="store_true", help="also store depth inputs")
    ap.add_argument("--cafe2", action="store_true",
                    help="extract the out-of-distribution second-cafeteria photos")
    args = ap.parse_args()

    device = pick_device()
    _, side, norm = BACKBONES[args.backbone]
    side = args.side or side
    tag = (args.backbone + (f"-{args.side}" if args.side else "")
           + ("-cafe2" if args.cafe2 else ""))
    FEATURES.mkdir(parents=True, exist_ok=True)
    if args.cafe2:
        ids = (RAW / "cafe2_ids.txt").read_text().split()
    else:
        ids = (RAW / "all_depth_ids.txt").read_text().split()
        ids = [i for i in ids if image_path(i).exists()
               and image_path(i, "depth_raw.png").exists()]
    print(tag, len(ids), "dishes", flush=True)

    backbone = load_backbone(args.backbone, device)
    if args.depth:
        dproc = AutoImageProcessor.from_pretrained(DEPTH_MODEL)
        dmodel = AutoModelForDepthEstimation.from_pretrained(DEPTH_MODEL).to(device).eval()

    out = {k: [] for k in ["ids", "rgb", "est", "sen", "map_est", "map_sen",
                           "depth_unit"]}
    small = lambda a: np.asarray(Image.fromarray(a).resize((64, 48), Image.BILINEAR))
    with torch.no_grad():
        for n, i in enumerate(ids):
            try:
                rgb = Image.open(image_path(i)).convert("RGB")
                if not args.cafe2:  # every run keeps the same dishes: readable depth
                    sen = np.asarray(Image.open(image_path(i, "depth_raw.png")),
                                     dtype=np.float32)
            except Exception as e:  # one depth file in the dataset is corrupt
                print("skip", i, e, flush=True)
                continue
            out["ids"].append(i)
            out["rgb"].append(embed(backbone, to_tensor(rgb, side, norm).to(device))[0])
            if args.depth:
                est = dmodel(**dproc(images=rgb, return_tensors="pt").to(device)
                             ).predicted_depth[0].float().cpu().numpy()
                est_n = (est - est.min()) / (est.max() - est.min() + 1e-8)
                # Scale so the table plane is 1.0: early dishes were recorded
                # in a unit ten times smaller than later ones.
                med = np.median(sen[sen > 0]) if (sen > 0).any() else 1.0
                sen = sen / med
                sen_n = np.clip(sen / 1.25, 0, 1)
                out["est"].append(embed(
                    backbone, to_tensor(grey_to_rgb(est_n), side, norm).to(device))[0])
                out["sen"].append(embed(
                    backbone, to_tensor(grey_to_rgb(sen_n), side, norm).to(device))[0])
                out["map_est"].append(small(est.astype(np.float32)))
                out["map_sen"].append(small(sen))
                out["depth_unit"].append(np.float32(med))
            if n % 500 == 0:
                print(n, flush=True)

    arrays = {k: np.array(v) if k == "ids" else np.stack(v)
              for k, v in out.items() if v}
    np.savez_compressed(FEATURES / f"{tag}.npz", **arrays)
    print("saved", tag, len(out["ids"]), flush=True)


if __name__ == "__main__":
    main()
