"""Inference with the saved calorie estimator: one photo in, five nutrition
estimates with 90% ranges out. Given a folder, it estimates every photo in it
and can write the results to a CSV file.

AI attribution: this file was generated with Claude Code (Anthropic) and
reviewed by the authors; the folder and CSV mode was added with Claude
(Anthropic). See ATTRIBUTION.md.

Usage:
    python src/predict.py path/to/photo.jpg
    python src/predict.py path/to/folder --csv predictions.csv
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from data import ROOT, TARGETS, UNITS
from extract_features import BACKBONES, embed, load_backbone, pick_device, to_tensor
from heads import Head

MODEL_PATH = ROOT / "models" / "calorie_estimator.pt"
PHOTO_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".webp"}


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

    def ranges(self, p):
        """One row of estimates (5,) -> {target: (estimate, low, high)}."""
        half = self.half_width(p)
        return {t: (float(p[j]), float(max(p[j] - half[j], 0)), float(p[j] + half[j]))
                for j, t in enumerate(TARGETS)}

    def predict(self, img):
        """Photo -> ({target: (estimate, low, high)}, familiarity score)."""
        p, fam = self.estimate([prepare(img)])
        return self.ranges(p[0]), float(fam[0])


def find_photos(folder):
    """Photos directly inside a folder (not its subfolders), sorted by name."""
    return sorted(p for p in Path(folder).iterdir()
                  if p.is_file() and p.suffix.lower() in PHOTO_SUFFIXES)


def predict_many(est, paths, chunk=32):
    """Photo paths -> (list of (path, estimates, familiarity), list of (path, error)).

    Photos are read and estimated `chunk` at a time to bound memory. A file
    that cannot be read as an image is reported, not fatal.
    """
    done, failed = [], []
    for k in range(0, len(paths), chunk):
        imgs, ok = [], []
        for path in paths[k:k + chunk]:
            try:
                with Image.open(path) as im:
                    imgs.append(prepare(im))
                ok.append(path)
            except OSError as err:
                failed.append((path, str(err)))
        if imgs:
            p, fam = est.estimate(imgs)
            done += [(path, est.ranges(row), float(f)) for path, row, f in zip(ok, p, fam)]
    return done, failed


def csv_row(name, out, fam, threshold):
    """One CSV row: estimate and 90% range for each target, plus familiarity."""
    row = {"file": name}
    for (t, (p, lo, hi)), u in zip(out.items(), UNITS):
        row[f"{t}_{u}"] = f"{p:.1f}"
        row[f"{t}_low"] = f"{lo:.1f}"
        row[f"{t}_high"] = f"{hi:.1f}"
    row["familiarity"] = f"{fam:.3f}"
    row["unfamiliar"] = "yes" if fam < threshold else "no"
    return row


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description="Calorie and macronutrient estimates "
                                 "with 90% ranges from overhead food photos.")
    ap.add_argument("path", help="a photo, or a folder of photos")
    ap.add_argument("--csv", help="also write the estimates to this CSV file")
    args = ap.parse_args()
    folder = Path(args.path).is_dir()
    if folder and not find_photos(args.path):
        sys.exit(f"No photos ({', '.join(sorted(PHOTO_SUFFIXES))}) in {args.path}")
    est = CalorieEstimator()
    if not folder:
        img = Image.open(args.path)
        t0 = time.time()
        out, fam = est.predict(img)
        for (t, (p, lo, hi)), u in zip(out.items(), UNITS):
            print(f"{t:9s} {p:7.1f} {u:4s}  ({int(100 * est.coverage)}% range {lo:.0f} to {hi:.0f})")
        print(f"familiarity {fam:.2f} (warn below {est.familiarity_threshold:.2f})")
        print(f"inference time {time.time() - t0:.2f} s on {est.device}")
        if args.csv:
            write_csv(args.csv, [csv_row(Path(args.path).name, out, fam,
                                         est.familiarity_threshold)])
        return
    t0 = time.time()
    done, failed = predict_many(est, find_photos(args.path))
    for path, out, fam in done:
        kcal, lo, hi = out["calories"]
        flag = "  [unlike the training photos]" if fam < est.familiarity_threshold else ""
        print(f"{path.name}: {kcal:.0f} kcal ({int(100 * est.coverage)}% range "
              f"{lo:.0f} to {hi:.0f}){flag}")
    for path, err in failed:
        print(f"skipped {path.name}: {err}", file=sys.stderr)
    seconds = time.time() - t0
    print(f"{len(done)} photos in {seconds:.1f} s ({seconds / max(len(done), 1):.2f} s per "
          f"photo) on {est.device}")
    if args.csv and done:
        write_csv(args.csv, [csv_row(path.name, out, fam, est.familiarity_threshold)
                             for path, out, fam in done])
        print(f"wrote {args.csv}")


if __name__ == "__main__":
    main()
