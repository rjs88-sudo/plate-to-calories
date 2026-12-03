"""Precompute everything the regression heads need from the Nutrition5k
overhead images, once, so head experiments run in seconds:

  1. frozen DINOv2 features of the RGB photo
  2. an ESTIMATED depth map from the RGB photo (Depth Anything V2, monocular)
  3. frozen DINOv2 features of the estimated depth map and of the SENSOR
     depth map (RealSense depth_raw.png), each rendered as a grey image
  4. small low-resolution copies of both depth maps for hand-made statistics

AI attribution: this file was generated with Claude Code (Anthropic) and
reviewed by the author. See ATTRIBUTION.md.

Usage: python src/extract_features.py
"""
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel, AutoModelForDepthEstimation

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "features"
BACKBONE = "facebook/dinov2-base"
DEPTH_MODEL = "depth-anything/Depth-Anything-V2-Small-hf"
SIDE = 448
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def to_tensor(img):
    """PIL RGB image -> normalised 1x3xSIDExSIDE float tensor."""
    a = np.asarray(img.resize((SIDE, SIDE), Image.BICUBIC), dtype=np.float32) / 255
    return (torch.from_numpy(a).permute(2, 0, 1)[None] - MEAN) / STD


def grey_to_rgb(d):
    """2-D array scaled to [0, 1] -> 3-channel PIL image."""
    g = (np.clip(d, 0, 1) * 255).astype(np.uint8)
    return Image.fromarray(np.stack([g] * 3, -1))


def embed(backbone, x):
    """CLS token concatenated with the mean patch token (2 x hidden)."""
    h = backbone(pixel_values=x).last_hidden_state
    return torch.cat([h[:, 0], h[:, 1:].mean(1)], -1).float().cpu().numpy()


def main():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    OUT.mkdir(parents=True, exist_ok=True)
    ids = [l.strip() for l in (RAW / "all_depth_ids.txt").read_text().split()]
    ids = [i for i in ids if (RAW / "imagery" / i / "rgb.png").exists()
           and (RAW / "imagery" / i / "depth_raw.png").exists()]
    print(len(ids), "dishes with rgb + depth", flush=True)

    backbone = AutoModel.from_pretrained(BACKBONE).to(device).eval()
    dproc = AutoImageProcessor.from_pretrained(DEPTH_MODEL)
    dmodel = AutoModelForDepthEstimation.from_pretrained(DEPTH_MODEL).to(device).eval()

    f_rgb, f_est, f_sen, m_est, m_sen, kept = [], [], [], [], [], []
    with torch.no_grad():
        for n, i in enumerate(ids):
            try:
                rgb = Image.open(RAW / "imagery" / i / "rgb.png").convert("RGB")
                sen = np.asarray(Image.open(RAW / "imagery" / i / "depth_raw.png"),
                                 dtype=np.float32)
            except Exception as e:
                print("skip", i, e, flush=True)
                continue
            est = dmodel(**dproc(images=rgb, return_tensors="pt").to(device)
                         ).predicted_depth[0].float().cpu().numpy()
            est_n = (est - est.min()) / (est.max() - est.min() + 1e-8)
            med = np.median(sen[sen > 0]) if (sen > 0).any() else 1.0
            sen = sen / med  # table plane = 1.0; early dishes use a different unit scale
            sen_n = np.clip(sen / 1.25, 0, 1)

            f_rgb.append(embed(backbone, to_tensor(rgb).to(device))[0])
            f_est.append(embed(backbone, to_tensor(grey_to_rgb(est_n)).to(device))[0])
            f_sen.append(embed(backbone, to_tensor(grey_to_rgb(sen_n)).to(device))[0])
            small = lambda a: np.asarray(Image.fromarray(a).resize((64, 48), Image.BILINEAR))
            m_est.append(small(est.astype(np.float32)))
            m_sen.append(small(sen))
            kept.append(i)
            if n % 200 == 0:
                print(n, flush=True)

    np.savez_compressed(OUT / "features.npz", ids=np.array(kept),
                        rgb=np.stack(f_rgb), est=np.stack(f_est),
                        sen=np.stack(f_sen), map_est=np.stack(m_est),
                        map_sen=np.stack(m_sen))
    print("saved", len(kept), flush=True)


if __name__ == "__main__":
    main()
