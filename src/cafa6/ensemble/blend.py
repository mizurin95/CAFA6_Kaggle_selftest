"""The combination rule: a per-Aspect weighted blend of Homology transfer and embedding MLPs.

For one Aspect, with weights w_h (Homology transfer) and w_m (each MLP):

* protein with at least one homology hit:  Confidence(t) = w_h * H(t) + sum_m w_m * M_m(t)
* protein without a hit (no homology rows): Confidence(t) = sum_m w_m * M_m(t) / sum_m w_m
  (the MLP alone; its Confidence is not shrunk by the missing homology weight)

A term absent from a source counts as 0 for that source.  Results are clipped to (0, 1] and sorted by
(protein, term), so the output does not depend on the input row order.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

COLUMNS = ["protein", "term", "confidence"]


@dataclass(frozen=True)
class AspectWeights:
    homology: float
    mlp: dict = field(default_factory=dict)  # source name -> weight

    def __post_init__(self):
        if self.homology < 0 or any(w < 0 for w in self.mlp.values()):
            raise ValueError("weights must be >= 0")
        if self.homology + sum(self.mlp.values()) <= 0:
            raise ValueError("at least one weight must be positive")

    def to_dict(self) -> dict:
        return {"homology": float(self.homology), "mlp": {k: float(v) for k, v in sorted(self.mlp.items())}}

    @classmethod
    def from_dict(cls, d: dict) -> "AspectWeights":
        return cls(float(d["homology"]), {k: float(v) for k, v in d["mlp"].items()})


def blend(homology: pd.DataFrame, mlp_frames: dict, weights: AspectWeights) -> pd.DataFrame:
    hit = set(homology["protein"]) if len(homology) else set()
    parts = []
    if weights.homology > 0 and len(homology):
        parts.append(homology[COLUMNS].assign(confidence=homology["confidence"].to_numpy(np.float64) * weights.homology))
    w_mlp = sum(w for n, w in weights.mlp.items() if n in mlp_frames)
    for name, w in sorted(weights.mlp.items()):
        f = mlp_frames.get(name)
        if w <= 0 or f is None or not len(f):
            continue
        has_hit = f["protein"].isin(hit).to_numpy()
        scale = np.where(has_hit, w, w / w_mlp)  # no hit: renormalise the MLP weights to sum to 1
        parts.append(f[COLUMNS].assign(confidence=f["confidence"].to_numpy(np.float64) * scale))
    if not parts:
        return pd.DataFrame({"protein": [], "term": [], "confidence": []})
    out = pd.concat(parts, ignore_index=True).groupby(["protein", "term"], sort=True, as_index=False)["confidence"].sum()
    out["confidence"] = np.clip(out["confidence"].to_numpy(), 0.0, 1.0)
    return out[out["confidence"] > 0].reset_index(drop=True)
