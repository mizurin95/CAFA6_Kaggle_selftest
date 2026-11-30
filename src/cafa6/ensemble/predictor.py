"""Predictors implementing the submission interface: `predict(proteins) -> DataFrame[protein, term, confidence]`.

`MlpPredictor`  one embedding, one MLP per Aspect (recipe of ticket 10: frequency Target vocabulary,
                BCE, fixed epochs, seeded), usable on any protein whose embedding `embed` returns.
`EnsemblePredictor`  per-Aspect blend (see blend.py) of a Homology transfer predictor and MLP
                predictors.  Its output is raw: the submission writer applies Prediction propagation
                and the 1,500-term cap (cafa6.postprocess).  Deterministic for fixed models/weights.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

import numpy as np
import pandas as pd
import torch

from cafa6.data import ASPECTS
from cafa6.training import vocab as V
from cafa6.training.mlp import Mlp, MlpConfig, config_dict, fit, label_matrix, predict_probs

from .blend import AspectWeights, blend

_EMPTY = ["protein", "term", "confidence"]


@dataclass
class AspectModel:
    terms: list[str]          # Target vocabulary
    state: dict               # MLP state_dict (CPU tensors)
    mu: torch.Tensor
    sd: torch.Tensor
    hidden: int
    dropout: float


class MlpPredictor:
    def __init__(self, name: str, models: Mapping[str, AspectModel], embed: Callable[[Sequence[str]], np.ndarray],
                 device: str = "cuda", batch: int = 4096):
        self.name, self.models, self.embed, self.device, self.batch = name, dict(models), embed, device, batch
        self._built: dict[str, Mlp] = {}

    @classmethod
    def fit(cls, name: str, ids: Sequence[str], label_sets: Mapping[str, frozenset], graph, k: Mapping[str, int],
            embed: Callable[[Sequence[str]], np.ndarray], cfg: MlpConfig | None = None,
            device: str = "cuda") -> "MlpPredictor":
        """Train one MLP per Aspect in `k` on all of `ids` (Label sets already propagated)."""
        cfg = cfg or MlpConfig()
        ids = list(ids)
        x = np.asarray(embed(ids))
        models = {}
        for aspect in sorted(k):
            terms = frozenset(t for t in graph.terms if graph.aspect(t) == aspect)
            counts = V.term_counts({p: label_sets[p] for p in ids}, terms)
            vocab = V.select_by_frequency(counts, int(k[aspect]))
            y = label_matrix(label_sets, ids, vocab)
            model, mu, sd, _ = fit(x, y, x[:1], y[:1], cfg, device=device)
            models[aspect] = AspectModel(vocab, {n: v.detach().cpu().clone() for n, v in model.state_dict().items()},
                                         mu.cpu(), sd.cpu(), cfg.hidden, cfg.dropout)
            del model
        return cls(name, models, embed, device)

    def _model(self, aspect: str) -> Mlp:
        if aspect not in self._built:
            m = self.models[aspect]
            net = Mlp(m.mu.shape[0], len(m.terms), m.hidden, m.dropout, np.full(len(m.terms), 0.5))
            net.load_state_dict(m.state)
            self._built[aspect] = net.to(self.device).eval()
        return self._built[aspect]

    def predict_probs(self, proteins: Sequence[str], aspect: str) -> np.ndarray:
        m = self.models[aspect]
        x = torch.from_numpy(np.asarray(self.embed(list(proteins)), dtype=np.float32))
        x = ((x - m.mu) / m.sd).to(self.device)
        return predict_probs(self._model(aspect), x, batch=self.batch)

    def predict_aspect(self, proteins: Sequence[str], aspect: str, min_confidence: float = 0.005) -> pd.DataFrame:
        if aspect not in self.models:
            return pd.DataFrame(columns=_EMPTY)
        proteins = list(proteins)
        p = self.predict_probs(proteins, aspect)
        r, c = np.nonzero(p >= min_confidence)
        return pd.DataFrame({"protein": np.asarray(proteins, dtype=object)[r],
                             "term": np.asarray(self.models[aspect].terms, dtype=object)[c],
                             "confidence": p[r, c].astype(np.float64)})

    def predict(self, proteins: Sequence[str]) -> pd.DataFrame:
        parts = [self.predict_aspect(proteins, a) for a in sorted(self.models)]
        return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=_EMPTY)

    def save(self, path) -> None:
        torch.save({"name": self.name, "models": {a: m.__dict__ for a, m in self.models.items()}}, path)

    @classmethod
    def load(cls, path, embed, device: str = "cuda") -> "MlpPredictor":
        d = torch.load(path, map_location="cpu", weights_only=False)
        return cls(d["name"], {a: AspectModel(**m) for a, m in d["models"].items()}, embed, device)


class EnsemblePredictor:
    """Blend of Homology transfer and MLP predictors, weights per Aspect (see `blend`)."""

    def __init__(self, graph, homology, mlps: Mapping[str, object], weights: Mapping[str, AspectWeights],
                 min_confidence: float = 0.005, batch_size: int = 2000):
        self.graph, self.homology, self.mlps = graph, homology, dict(mlps)
        self.weights = dict(weights)
        self.min_confidence, self.batch_size = min_confidence, batch_size

    def _predict_batch(self, proteins: list[str]) -> pd.DataFrame:
        h = self.homology.predict(proteins)
        if len(h):
            asp = h["term"].map(lambda t: self.graph.aspect(t) if t in self.graph else None)
        parts = []
        for aspect, w in sorted(self.weights.items()):
            hf = h[(asp == aspect).to_numpy()] if len(h) else h
            frames = {n: m.predict_aspect(proteins, aspect, self.min_confidence) for n, m in self.mlps.items()
                      if w.mlp.get(n, 0) > 0}
            parts.append(blend(hf, frames, w))
        return pd.concat(parts, ignore_index=True).sort_values(["protein", "term"], kind="stable").reset_index(drop=True)

    def predict(self, proteins: Sequence[str]) -> pd.DataFrame:
        proteins = list(proteins)
        out = [self._predict_batch(proteins[i:i + self.batch_size]) for i in range(0, len(proteins), self.batch_size)]
        return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=_EMPTY)

    def config(self) -> dict:
        return {"weights": {a: w.to_dict() for a, w in sorted(self.weights.items())},
                "mlps": sorted(self.mlps), "min_confidence": self.min_confidence}
