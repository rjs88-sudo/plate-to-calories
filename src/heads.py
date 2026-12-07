"""Regression heads that map a frozen image feature to calories, mass, fat,
carbohydrate and protein, plus the training loop and metrics they share.

AI attribution: this file was generated with Claude Code (Anthropic) and
reviewed by the authors. See ATTRIBUTION.md.
"""
import numpy as np
import torch
from torch import nn

from data import TARGETS


class Head(nn.Module):
    """MLP with a shared trunk and one output per target.

    n_hidden_layers = 0 gives a linear probe. n_aux extra outputs are logits
    for the optional ingredient-recognition auxiliary task.
    """

    def __init__(self, d_in, n_out=len(TARGETS), d_hidden=512, n_hidden_layers=2,
                 dropout=0.3, n_aux=0):
        super().__init__()
        layers, d = [], d_in
        for k in range(n_hidden_layers):
            layers.append(nn.Linear(d, d_hidden))
            if k == 0:
                layers.append(nn.LayerNorm(d_hidden))
            layers += [nn.GELU(), nn.Dropout(dropout)]
            d = d_hidden
        self.trunk = nn.Sequential(*layers)
        self.out = nn.Linear(d, n_out)
        self.aux = nn.Linear(d, n_aux) if n_aux else None

    def forward(self, x, with_aux=False):
        h = self.trunk(x)
        if with_aux:
            return self.out(h), self.aux(h)
        return self.out(h)


def regression_loss(pred, target, kind):
    """L1, squared error or Huber loss on mean-scaled targets."""
    if kind == "l1":
        return (pred - target).abs().mean()
    if kind == "mse":
        return ((pred - target) ** 2).mean()
    if kind == "huber":
        return nn.functional.huber_loss(pred, target, delta=0.5)
    raise ValueError(kind)


def standardise(x, train_idx):
    """Z-score features with statistics from the training rows only."""
    mu, sd = x[train_idx].mean(0), x[train_idx].std(0) + 1e-6
    return ((x - mu) / sd).astype(np.float32), mu, sd


def fit(x, y, tr, va, seed=0, cols=None, loss="l1", epochs=150, lr=1e-3, wd=1e-2,
        batch=64, d_hidden=512, n_hidden_layers=2, dropout=0.3,
        early_stop=True, aux=None, aux_weight=0.0, return_model=False):
    """Train one head and return predictions for every row of x.

    x: standardised features (n, d). y: targets (n, 5). tr / va: row indices.
    cols: which target columns to predict (default all five). Targets are
    divided by their training mean so one loss weights them equally.
    early_stop: keep the epoch with the lowest validation MAE (on calories
    when calories are predicted), otherwise keep the last epoch.
    aux: optional (n, k) 0/1 ingredient matrix trained with a BCE term.
    Returns a dict with 'pred' (n, len(cols)), 'history' (validation calorie
    MAE per epoch), 'train_loss' (per epoch) and 'best_epoch'.
    """
    torch.manual_seed(seed)
    cols = list(range(y.shape[1])) if cols is None else cols
    xt = torch.as_tensor(x)
    yt = torch.as_tensor(y[:, cols])
    scale = yt[tr].mean(0, keepdim=True)
    at = torch.as_tensor(aux, dtype=torch.float32) if aux is not None else None
    model = Head(x.shape[1], len(cols), d_hidden, n_hidden_layers, dropout,
                 n_aux=at.shape[1] if at is not None else 0)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    tr_t = torch.as_tensor(tr)
    best, best_pred, best_state, best_ep, hist = float("inf"), None, None, -1, []
    train_loss = []
    for ep in range(epochs):
        model.train()
        perm = tr_t[torch.randperm(len(tr_t))]
        running = 0.0
        for k in range(0, len(perm), batch):
            b = perm[k:k + batch]
            if at is not None:
                out, logits = model(xt[b], with_aux=True)
                l = regression_loss(out, yt[b] / scale, loss)
                l = l + aux_weight * nn.functional.binary_cross_entropy_with_logits(
                    logits, at[b])
            else:
                l = regression_loss(model(xt[b]), yt[b] / scale, loss)
            opt.zero_grad()
            l.backward()
            opt.step()
            running += l.item() * len(b)
        train_loss.append(running / len(perm))
        sched.step()
        model.eval()
        with torch.no_grad():
            pred = (model(xt) * scale).clamp(min=0)
            va_mae = (pred[va, 0] - yt[va, 0]).abs().mean().item()
        hist.append(va_mae)
        if (early_stop and va_mae < best) or (not early_stop and ep == epochs - 1):
            best, best_pred, best_ep = va_mae, pred.numpy(), ep
            if return_model:
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
    res = {"pred": best_pred, "history": hist, "train_loss": train_loss,
           "best_epoch": best_ep}
    if return_model:
        model.load_state_dict(best_state)
        res["model"], res["scale"] = model.eval(), scale.numpy()
    return res


def mae(pred, y, idx):
    """Per-target mean absolute error on the rows in idx."""
    return np.abs(pred[idx] - y[idx]).mean(0)


def pct(mae_values, y, idx):
    """MAE as a percent of the mean target value on idx (the paper's metric)."""
    return 100 * mae_values / y[idx].mean(0)


def report(pred, y):
    """Evaluation metrics for one target: predictions and truths as 1-D arrays.

    MAE and MAE% follow the Nutrition5k paper. R^2 says how much of the
    dish-to-dish variation is explained. 'within 20%' is the share of dishes
    whose estimate lands within 20% of the truth, which is how a person
    logging meals would judge it.
    """
    err = pred - y
    return {"mae": float(np.abs(err).mean()),
            "mae_pct": float(100 * np.abs(err).mean() / y.mean()),
            "rmse": float(np.sqrt((err ** 2).mean())),
            "r2": float(1 - (err ** 2).sum() / ((y - y.mean()) ** 2).sum()),
            "within_20pct": float((np.abs(err) <= 0.2 * np.maximum(y, 1e-6)).mean()),
            "bias": float(err.mean())}
