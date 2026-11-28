"""Confidence rounding shared by the submission file and the metric frame: significant figures, plain decimals."""
from __future__ import annotations

import numpy as np


_EXP_RANGE = 1000  # exponents of values in (1e-300, 1] fit in (-500, 500)


def _digits_and_exponent(conf: np.ndarray, figures: int) -> tuple[np.ndarray, np.ndarray]:
    """Integer significand k in [10**(figures-1), 10**figures) and decimal exponent e with conf ~ k * 10**(e - figures + 1)."""
    x = np.asarray(conf, dtype=np.float64)
    if not (np.isfinite(x).all() and (x > 1e-300).all() and (x <= 1).all()):
        raise ValueError("Confidence must be finite and in (0, 1]")  # postprocess guarantees this
    e = np.floor(np.log10(x)).astype(np.int64)
    e -= (10.0 ** e.astype(np.float64) > x)  # log10 can land one above the true exponent at powers of ten
    k = np.round(x * 10.0 ** (figures - 1 - e).astype(np.float64)).astype(np.int64)
    carry = k >= 10 ** figures  # 0.9996 -> 1000 * 10**-3: renormalise to 100 * 10**-2
    return np.where(carry, k // 10, k), e + carry


def _unique(conf: np.ndarray, figures: int):
    """(significands, exponents) of the distinct rounded values and the index of each input into them.

    Rounded values form a small set (about 900 per decade), so per-value work runs once per distinct value.
    """
    k, e = _digits_and_exponent(conf, figures)
    uniq, first, inv = np.unique(k * _EXP_RANGE + (e + _EXP_RANGE // 2), return_index=True, return_inverse=True)
    return k[first].tolist(), e[first].tolist(), inv


def round_significant(conf: np.ndarray, figures: int = 3) -> np.ndarray:
    """Round positive Confidences to `figures` significant figures (monotone: x <= y -> round(x) <= round(y)).

    Inputs must be finite and > 0; the result is never 0 (there is no floor).  Each value is the double
    nearest to the decimal that format_plain writes, so file and metric frame agree exactly.
    """
    k, e, inv = _unique(conf, figures)
    value = np.array([float(f"{ki}e{ei - figures + 1}") for ki, ei in zip(k, e)], dtype=np.float64)
    return value[inv]


def format_plain(conf: np.ndarray, figures: int = 3) -> np.ndarray:
    """Plain-decimal text of `round_significant(conf, figures)`: '0.000123', never '1.23e-04'; 1.0 -> '1'."""
    k, e, inv = _unique(conf, figures)
    text = []
    for ki, ei in zip(k, e):
        digits = str(ki).rstrip("0") or "0"
        if ei >= 0:  # only 1 (the Confidence cap) reaches here
            whole = digits.ljust(ei + 1, "0")
            text.append(whole[:ei + 1] + ("." + whole[ei + 1:] if len(whole) > ei + 1 else ""))
        else:
            text.append("0." + "0" * (-ei - 1) + digits)
    return np.asarray(text, dtype=object)[inv]
