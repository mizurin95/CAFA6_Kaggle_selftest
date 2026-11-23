"""MLP on ESM2 embeddings for one Aspect: trainer with real-time logging.

Targets are Label sets (Label propagation) restricted to the Target vocabulary; loss is BCE.
Determinism: every random source is seeded from `seed`; no early stopping on the validation fold
(the epoch count is fixed in the config), so the validation fold never influences the model.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Callable

import numpy as np
import torch
from torch import nn

from .monitor import TrainLog, eta_seconds, vram_mib


@dataclass(frozen=True)
class MlpConfig:
    hidden: int = 1024
    dropout: float = 0.3
    epochs: int = 12
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-2
    seed: int = 0
    log_every: int = 50


class Mlp(nn.Module):
    def __init__(self, dim: int, k: int, hidden: int, dropout: float, prior: np.ndarray):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, hidden), nn.LayerNorm(hidden), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, k))
        p = np.clip(prior, 1e-6, 1 - 1e-6)
        with torch.no_grad():
            self.net[-1].bias.copy_(torch.tensor(np.log(p / (1 - p)), dtype=torch.float32))

    def forward(self, x):
        return self.net(x)


def label_matrix(label_sets, proteins: list[str], vocab: list[str]) -> np.ndarray:
    """(n_proteins, K) uint8 indicator of Label set membership restricted to the vocabulary."""
    col = {t: i for i, t in enumerate(vocab)}
    y = np.zeros((len(proteins), len(vocab)), dtype=np.uint8)
    for r, p in enumerate(proteins):
        for t in label_sets.get(p, ()):
            c = col.get(t)
            if c is not None:
                y[r, c] = 1
    return y


@torch.no_grad()
def predict_probs(model: Mlp, x: torch.Tensor, batch: int = 2048) -> np.ndarray:
    model.eval()
    out = [torch.sigmoid(model(x[i:i + batch])).cpu().numpy() for i in range(0, len(x), batch)]
    return np.concatenate(out) if out else np.zeros((0, model.net[-1].out_features), dtype=np.float32)


@torch.no_grad()
def mean_bce(model: Mlp, x: torch.Tensor, y: torch.Tensor, batch: int = 2048) -> float:
    model.eval()
    tot = 0.0
    for i in range(0, len(x), batch):
        logits = model(x[i:i + batch])
        tot += nn.functional.binary_cross_entropy_with_logits(logits, y[i:i + batch].float(), reduction="sum").item()
    return tot / (len(x) * y.shape[1])


def fit(x_train: np.ndarray, y_train: np.ndarray, x_val: np.ndarray, y_val: np.ndarray, cfg: MlpConfig,
        device: str = "cuda", log: TrainLog | None = None, aspect: str | None = None,
        subset_eval: Callable[[Mlp, torch.Tensor], dict] | None = None, mu_sd=None):
    """Train; returns (model, mu, sd, history).  `subset_eval(model, standardized x_val) -> {"macro","micro"}`
    is called every epoch (fixed validation subset, see runner); history = list of epoch records."""
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    gen = torch.Generator().manual_seed(cfg.seed)
    xt = torch.from_numpy(x_train.astype(np.float32))
    mu, sd = (xt.mean(0), xt.std(0) + 1e-6) if mu_sd is None else mu_sd
    xt = ((xt - mu) / sd).to(device)
    xv = ((torch.from_numpy(x_val.astype(np.float32)) - mu) / sd).to(device)
    yt = torch.from_numpy(y_train).to(device)
    yv = torch.from_numpy(y_val).to(device)
    model = Mlp(xt.shape[1], yt.shape[1], cfg.hidden, cfg.dropout, y_train.mean(0)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps_per_epoch = -(-len(xt) // cfg.batch_size)
    total = steps_per_epoch * cfg.epochs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=total, pct_start=0.1)
    t0 = time.time()
    step, history = 0, []
    run_loss, run_n, t_last, n_last = 0.0, 0, t0, 0
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        perm = torch.randperm(len(xt), generator=gen).to(device)
        ep_loss, ep_n = 0.0, 0
        for lo in range(0, len(xt), cfg.batch_size):
            idx = perm[lo:lo + cfg.batch_size]
            loss = nn.functional.binary_cross_entropy_with_logits(model(xt[idx]), yt[idx].float())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            step += 1
            l = loss.item()
            run_loss += l * len(idx)
            run_n += len(idx)
            ep_loss += l * len(idx)
            ep_n += len(idx)
            if log is not None and step % cfg.log_every == 0:
                now = time.time()
                log.write("step", aspect, step=step, epoch=epoch, train_loss=run_loss / run_n,
                          samples_per_s=(run_n) / max(now - t_last, 1e-9), vram_mib=vram_mib(),
                          eta_s=eta_seconds(now - t0, step, total), total_steps=total)
                run_loss, run_n, t_last = 0.0, 0, now
        rec = {"epoch": epoch, "step": step, "train_loss": ep_loss / ep_n, "val_loss": mean_bce(model, xv, yv),
               "elapsed_s": time.time() - t0}
        if subset_eval is not None:
            sc = subset_eval(model, xv)
            rec["fmax_macro"], rec["fmax_micro"] = sc["macro"], sc["micro"]
        history.append(rec)
        if log is not None:
            log.write("epoch", aspect, eta_s=eta_seconds(time.time() - t0, epoch, cfg.epochs),
                      vram_mib=vram_mib(), **rec)
    return model, mu, sd, history


def config_dict(cfg: MlpConfig) -> dict:
    return asdict(cfg)
