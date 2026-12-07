"""Inference with the saved calorie estimator: one photo in, five nutrition
estimates with 90% ranges out.

AI attribution: this file was generated with Claude Code (Anthropic) and
reviewed by the authors. See ATTRIBUTION.md.

Usage: python src/predict.py path/to/photo.jpg
"""
import sys
import time

import numpy as np
import torch
from PIL import Image, ImageOps

from data import ROOT, TARGETS, UNITS
from extract_features import BACKBONES, embed, load_backbone, pick_device, to_tensor
from heads import Head

MODEL_PATH = ROOT / "models" / "calorie_estimator.pt"


def prepare(img):
    """Any photo -> the 4:3 landscape framing the training photos have."""
    img = ImageOps.exif_transpose(img).convert("RGB")
    if img.height > img.width:
        img = img.rotate(90, expand=True)
    w, h = img.size
    if w / h > 4 / 3:
        new_w = int(h * 4 / 3)
        img = img.crop(((w - new_w) // 2, 0, (w - new_w) // 2 + new_w, h))
    else:
        new_h = int(w * 3 / 4)
        img = img.crop((0, (h - new_h) // 2, w, (h - new_h) // 2 + new_h))
    return img


class CalorieEstimator:
    """Frozen backbones + the ensemble of trained heads + conformal ranges."""

    def __init__(self, path=MODEL_PATH, device=None):
        self.device = device or pick_device()
        bundle = torch.load(path, weights_only=False)
        self.q = np.asarray(bundle["conformal"]["q"])
        self.floor = np.asarray(bundle["conformal"]["floor"])
        self.coverage = bundle["conformal"]["coverage"]
        self.bank = torch.as_tensor(bundle["familiarity"]["bank"].astype(np.float32))
        self.familiarity_threshold = bundle["familiarity"]["threshold"]
        self.members = []
        for name in bundle["backbones"]:
            h = bundle["heads"][name]
            heads = []
            for state in h["states"]:
                head = Head(len(h["mu"]), len(TARGETS),
                            d_hidden=bundle["head_kwargs"].get("d_hidden", 512),
                            dropout=bundle["head_kwargs"].get("dropout", 0.3))
                head.load_state_dict({k: v.float() for k, v in state.items()})
                heads.append(head.eval())
            self.members.append({
                "name": name, "backbone": load_backbone(name, self.device), "heads": heads,
                "mu": h["mu"].astype(np.float32), "sd": h["sd"].astype(np.float32),
                "scale": torch.as_tensor(h["scale"])})

    @torch.no_grad()
    def estimate(self, images, batch=16):
        """List of prepared PIL images -> (estimates (n, 5), familiarity (n,)).

        Familiarity is the cosine similarity between each photo and its
        nearest training photo in the first backbone's feature space.
        """
        preds, familiarity = [], None
        for m in self.members:
            _, side, norm = BACKBONES[m["name"]]
            feats = np.concatenate([
                embed(m["backbone"], torch.cat(
                    [to_tensor(i, side, norm) for i in images[k:k + batch]]).to(self.device))
                for k in range(0, len(images), batch)])
            if familiarity is None:
                f = torch.as_tensor(feats)
                f = f / f.norm(dim=1, keepdim=True)
                familiarity = (f @ self.bank.T).max(1).values.numpy()
            x = torch.as_tensor((feats - m["mu"]) / m["sd"])
            preds.append(torch.stack([(h(x) * m["scale"]).clamp(min=0)
                                      for h in m["heads"]]).mean(0))
        return torch.stack(preds).mean(0).numpy(), familiarity

    def half_width(self, estimates):
        """Half-width of the conformal range for an array of estimates."""
        return self.q * (estimates + self.floor)

    def predict(self, img):
        """Photo -> ({target: (estimate, low, high)}, familiarity score)."""
        p, fam = self.estimate([prepare(img)])
        p, half = p[0], self.half_width(p[0])
        out = {t: (float(p[j]), float(max(p[j] - half[j], 0)), float(p[j] + half[j]))
               for j, t in enumerate(TARGETS)}
        return out, float(fam[0])


def main():
    est = CalorieEstimator()
    img = Image.open(sys.argv[1])
    t0 = time.time()
    out, fam = est.predict(img)
    for (t, (p, lo, hi)), u in zip(out.items(), UNITS):
        print(f"{t:9s} {p:7.1f} {u:4s}  ({int(100 * est.coverage)}% range {lo:.0f} to {hi:.0f})")
    print(f"familiarity {fam:.2f} (warn below {est.familiarity_threshold:.2f})")
    print(f"inference time {time.time() - t0:.2f} s on {est.device}")


if __name__ == "__main__":
    main()
