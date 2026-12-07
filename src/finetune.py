"""Fine-tune the DINOv2 backbone end to end on Nutrition5k photos, instead of
training a head on frozen features.

Recipe (linear-probe-then-fine-tune): the regression head is first trained on
frozen features, then the head and part of the backbone are trained together
at a low learning rate. Two ways of adapting the backbone are supported:

    --mode blocks   unfreeze the last N transformer blocks
    --mode lora     keep every backbone weight frozen and learn low-rank
                    updates (LoRA) to the query and value projections of the
                    last N blocks

Augmentation (--aug) uses only transforms that keep the label valid for an
overhead photo: flips, quarter turns, small rotations, small shifts and mild
colour jitter. Random zoom / crop is left out on purpose because apparent
size is the main portion cue.

AI attribution: this file was generated with Claude Code (Anthropic) and
reviewed by the authors. See ATTRIBUTION.md.

Usage: python src/finetune.py --mode blocks --n-blocks 4 --aug --name blocks4_aug
"""
import argparse
import json
import math
import time

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2

from data import FEATURES, ROOT, RUNS, image_path, load_features, split_indices
from extract_features import BACKBONES, load_backbone, pick_device
from heads import fit, mae, pct, standardise


def cache_images(ids, side):
    """Resize every photo once into a uint8 memory-mapped array (n, side, side, 3)."""
    path = FEATURES / f"images_{side}.u8"
    shape = (len(ids), side, side, 3)
    if path.exists() and path.stat().st_size == int(np.prod(shape)):
        return np.memmap(path, dtype=np.uint8, mode="r", shape=shape)
    mm = np.memmap(path, dtype=np.uint8, mode="w+", shape=shape)
    for k, i in enumerate(ids):
        mm[k] = np.asarray(Image.open(image_path(i)).convert("RGB")
                           .resize((side, side), Image.BICUBIC))
    mm.flush()
    return np.memmap(path, dtype=np.uint8, mode="r", shape=shape)


class DishPhotos(Dataset):
    """Overhead dish photos with their five nutrition targets."""

    def __init__(self, images, y, idx, augment=False):
        self.images, self.y, self.idx = images, y, idx
        self.augment = v2.Compose([
            v2.RandomHorizontalFlip(),
            v2.RandomVerticalFlip(),
            v2.RandomChoice([v2.RandomRotation((a, a)) for a in (0, 90, 180, 270)]),
            v2.RandomAffine(degrees=15, translate=(0.05, 0.05)),
            v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        ]) if augment else None

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, k):
        i = self.idx[k]
        img = torch.from_numpy(np.array(self.images[i])).permute(2, 0, 1)
        if self.augment is not None:
            img = self.augment(img)
        return img, torch.from_numpy(self.y[i]), i


class LoRALinear(nn.Module):
    """A frozen linear layer plus a trainable low-rank update: W x + (B A) x * s."""

    def __init__(self, base, rank=8, alpha=16):
        super().__init__()
        self.base = base
        for p in base.parameters():
            p.requires_grad = False
        self.a = nn.Parameter(torch.randn(rank, base.in_features) / math.sqrt(rank))
        self.b = nn.Parameter(torch.zeros(base.out_features, rank))
        self.s = alpha / rank

    def forward(self, x):
        return self.base(x) + (x @ self.a.T @ self.b.T) * self.s


class CalorieNet(nn.Module):
    """DINOv2 backbone + regression head, with the first blocks kept frozen.

    The frozen prefix runs without gradients, so memory and time scale with
    the number of adapted blocks rather than the full depth.
    """

    def __init__(self, backbone, head, mu, sd, scale, n_blocks, mode, norm):
        super().__init__()
        self.backbone, self.head = backbone, head
        self.register_buffer("mu", torch.as_tensor(mu))
        self.register_buffer("sd", torch.as_tensor(sd))
        self.register_buffer("scale", torch.as_tensor(scale))
        self.register_buffer("mean", torch.tensor(norm[0]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(norm[1]).view(1, 3, 1, 1))
        for p in backbone.parameters():
            p.requires_grad = False
        layers = backbone.encoder.layer
        self.split = len(layers) - n_blocks
        for layer in layers[self.split:]:
            if mode == "lora":
                att = layer.attention
                att.q_proj, att.v_proj = LoRALinear(att.q_proj), LoRALinear(att.v_proj)
            else:
                for p in layer.parameters():
                    p.requires_grad = True
        if mode == "blocks":
            for p in backbone.layernorm.parameters():
                p.requires_grad = True

    def features(self, img_u8):
        """uint8 image batch -> CLS + mean-patch feature (same as extract_features)."""
        x = (img_u8.float() / 255 - self.mean) / self.std
        layers = self.backbone.encoder.layer
        with torch.no_grad():
            h = self.backbone.embeddings(x)
            for layer in layers[:self.split]:
                h = layer(h)
        for layer in layers[self.split:]:
            h = layer(h)
        h = self.backbone.layernorm(h)
        return torch.cat([h[:, 0], h[:, 1:].mean(1)], -1)

    def forward(self, img_u8):
        """Predictions in mean-scaled units (multiply by self.scale for kcal / g)."""
        return self.head((self.features(img_u8) - self.mu) / self.sd)


@torch.no_grad()
def predict(model, loader, device, n_rows):
    """Predictions in real units for every dish the loader yields."""
    model.eval()
    out = np.zeros((n_rows, model.scale.shape[1]), dtype=np.float32)
    for img, _, i in loader:
        p = (model(img.to(device)) * model.scale).clamp(min=0)
        out[i.numpy()] = p.float().cpu().numpy()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--backbone", default="dinov2-base")
    ap.add_argument("--mode", choices=["blocks", "lora"], default="blocks")
    ap.add_argument("--n-blocks", type=int, default=4)
    ap.add_argument("--aug", action="store_true")
    ap.add_argument("--side", type=int, default=224,
                    help="input side in pixels; 224 keeps memory within a 16 GB laptop")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=None,
                    help="backbone learning rate (default 1e-5 blocks, 2e-4 lora)")
    ap.add_argument("--head-lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save", action="store_true", help="save trained weights")
    args = ap.parse_args()
    device = pick_device()
    torch.manual_seed(args.seed)
    _, default_side, norm = BACKBONES[args.backbone]
    side = args.side
    tag = args.backbone + ("" if side == default_side else f"-{side}")

    ids, z, y = load_features(tag)
    tr, va, te = split_indices(ids)
    images = cache_images(ids, side)

    # Step 1: train the head on frozen features (the linear-probe stage).
    x, mu, sd = standardise(z["rgb"], tr)
    probe = fit(x, y, tr, va, seed=args.seed, return_model=True)
    frozen = {"val": mae(probe["pred"], y, va).tolist(),
              "test": mae(probe["pred"], y, te).tolist()}
    print("frozen head  val %.1f  test %.1f kcal" % (frozen["val"][0], frozen["test"][0]),
          flush=True)

    # Step 2: fine-tune head + backbone together.
    model = CalorieNet(load_backbone(args.backbone, "cpu"), probe["model"], mu, sd,
                       probe["scale"], args.n_blocks, args.mode, norm).to(device)
    bb = [p for n, p in model.named_parameters() if p.requires_grad and "head" not in n]
    hd = list(model.head.parameters())
    lr = args.lr or (1e-5 if args.mode == "blocks" else 2e-4)
    opt = torch.optim.AdamW([{"params": bb, "lr": lr},
                             {"params": hd, "lr": args.head_lr}], weight_decay=1e-2)
    n_train = sum(p.numel() for p in bb + hd)
    print(f"trainable parameters: {n_train / 1e6:.2f} M", flush=True)

    train_loader = DataLoader(DishPhotos(images, y, tr, args.aug), batch_size=args.batch,
                              shuffle=True, drop_last=True)
    eval_idx = np.concatenate([va, te])
    eval_loader = DataLoader(DishPhotos(images, y, eval_idx), batch_size=32)
    steps = args.epochs * len(train_loader)
    warm = len(train_loader) // 2
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * s / steps)))

    hist = {"train_loss": [], "val": [], "test": [], "seconds": []}
    best, best_pred, t0 = float("inf"), None, time.time()
    for ep in range(args.epochs):
        model.train()
        running = 0.0
        for img, target, _ in train_loader:
            img, target = img.to(device), target.to(device)
            loss = (model(img) - target / model.scale).abs().mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(bb + hd, 1.0)
            opt.step()
            sched.step()
            running += loss.item()
        pred = predict(model, eval_loader, device, len(ids))
        v, t = mae(pred, y, va), mae(pred, y, te)
        hist["train_loss"].append(running / len(train_loader))
        hist["val"].append(v.tolist())
        hist["test"].append(t.tolist())
        hist["seconds"].append(time.time() - t0)
        print(f"epoch {ep + 1}: loss {hist['train_loss'][-1]:.4f}  val {v[0]:.1f}  "
              f"test {t[0]:.1f} kcal  ({hist['seconds'][-1] / 60:.1f} min)", flush=True)
        if v[0] < best:
            best, best_pred, best_ep = v[0], pred, ep + 1
            if args.save:
                trained = {n for n, p in model.named_parameters() if p.requires_grad}
                state = {k: v_ for k, v_ in model.state_dict().items() if k in trained}
                torch.save(state, ROOT / "models" / f"finetune_{args.name}.pt")

    RUNS.mkdir(parents=True, exist_ok=True)
    result = {"args": vars(args), "trainable_params": n_train, "frozen_head": frozen,
              "best_epoch": best_ep, "val": mae(best_pred, y, va).tolist(),
              "test": mae(best_pred, y, te).tolist(),
              "test_pct": pct(mae(best_pred, y, te), y, te).tolist(), "history": hist}
    (RUNS / f"finetune_{args.name}.json").write_text(json.dumps(result, indent=1))
    np.savez_compressed(RUNS / f"finetune_{args.name}_preds.npz",
                        ids=np.array(ids)[eval_idx], pred=best_pred[eval_idx])
    print("best epoch", best_ep, "val %.1f test %.1f" % (result["val"][0], result["test"][0]))


if __name__ == "__main__":
    main()
