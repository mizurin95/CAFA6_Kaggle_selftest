"""Real-time training monitoring: per-run JSON-lines log, flushed per line.

Every line is one JSON object with `event` in {"start", "step", "epoch", "end"} and at least
`time` (unix seconds), `run`, `aspect`.  "step" lines (every `log_every` steps) carry step, epoch,
train_loss (mean since the previous line), samples_per_s, vram_mib, eta_s.  "epoch" lines add
val_loss and the Weighted F-max on the fixed validation subset (`val_subset`: size and seed), per
Aspect and averaging.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

LOG_NAME = "train_log.jsonl"


def clean(x):
    """NaN / inf -> None so every line is strict JSON (browsers reject NaN)."""
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    return x


class TrainLog:
    def __init__(self, run_dir, run_id: str):
        self.dir = Path(run_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / LOG_NAME
        self.run_id = run_id
        self._fh = open(self.path, "a", encoding="utf-8")

    def write(self, event: str, aspect: str | None = None, **fields) -> dict:
        rec = clean({"event": event, "time": time.time(), "run": self.run_id, "aspect": aspect, **fields})
        self._fh.write(json.dumps(rec, sort_keys=True, allow_nan=False) + "\n")
        self._fh.flush()  # visible to the dashboard immediately
        return rec

    def close(self) -> None:
        self._fh.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def read_log(path) -> list[dict]:
    """Parse a log; a trailing partial line (being written) is ignored."""
    out = []
    p = Path(path)
    if not p.exists():
        return out
    for line in p.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def vram_mib() -> float:
    try:
        import torch

        return torch.cuda.memory_allocated() / 2**20 if torch.cuda.is_available() else 0.0
    except Exception:
        return 0.0


def eta_seconds(elapsed: float, done: int, total: int) -> float | None:
    return elapsed / done * (total - done) if done > 0 else None
