"""Internal validation metric: Weighted F-max per Aspect x Knowledge group, and Final score.

THIS IS A VALIDATION SCORE, NOT THE OFFICIAL SCORE.  The official CAFA 6 score is computed by the
organisers on Annotations that accrue after the submission deadline.  Here the caller supplies a
split into "known" Annotations (before the evaluation time) and "truth" (annotations at evaluation
time), which only approximates that.  Report numbers from this module as "validation Weighted
F-max", never as the CAFA 6 score.  Agreement with CAFA-evaluator is checked in ticket 03 (docs/research/cafaeval-cross-check.md).

Definition (Jiang et al. 2016, Genome Biol 17:184, supplement p.31, full evaluation mode):
for one Aspect and one Knowledge group, at Confidence threshold tau, with W(t) = IA(t),
  precision(tau) = mean over proteins with at least one prediction >= tau of
                   sum W(P_i(tau) & T_i) / sum W(P_i(tau))
  recall(tau)    = mean over ALL proteins of the group (those with a Label set) of
                   sum W(P_i(tau) & T_i) / sum W(T_i)
  Weighted F-max = max over tau of 2 P R / (P + R).
Final score = mean over the three Aspects per Knowledge group, then mean over NK, LK, PK (NaN if a
Knowledge group is missing, see Conventions).

Inputs (all tabular inputs are DataFrames; only `protein` and `term` columns are used, plus
`score` for predictions, so `load_annotations` output can be passed as is):
  predictions  protein, term, score.   Scores are Confidences; no 0 / NaN needed.
  truth        protein, term.   Annotations at evaluation time; may include the known ones.
  known        protein, term.   Annotations BEFORE the evaluation time.
  ia           mapping term -> IA weight (see `load_ia`).
  graph        GoGraph; Propagation follows is_a and part_of only.

Conventions (each one is a decision the caller can rely on):
* Propagation: truth and known are propagated to all ancestors (Label propagation).  Predictions
  get Prediction propagation: an ancestor takes the max Confidence of itself and its descendants
  (applied implicitly: a term is predicted at tau if it or any descendant has Confidence >= tau).
  Terms not valid in `graph` are dropped everywhere.  A term is only scored in its own Aspect.
* Knowledge group, per protein and per Aspect A, from the known Annotations: NK = no known term in
  any Aspect; LK = known in some Aspect but not in A; PK = known in all three Aspects.  A protein
  known in A but not in all three Aspects belongs to no group for A.  Only proteins in `truth`
  are evaluated.
* Known terms (propagated) are removed from both truth and predictions of that protein, so only
  new terms must be predicted.  A protein joins a group for A only if it has new truth in A with
  total IA > 0 (otherwise recall is undefined and it is skipped).
* IA: terms missing from `ia` weigh 0, as do roots (IA 0), so they never affect the score.
* Threshold grid: DEFAULT_THRESHOLDS = 0.01, 0.02, ..., 1.00 (100 values, k/100); a term counts at
  tau when its (propagated) Confidence >= tau.  Pass `thresholds=` to change it.
* No prediction above a threshold: precision at tau is averaged only over proteins that have a
  predicted term of positive IA after known removal.  If no protein of the group does, tau is
  skipped (precision undefined).  If that holds at every tau, the group's F-max is 0.0 (the group
  has Annotations but nothing was predicted).  Ties between thresholds: the smallest tau wins.
* Group with proteins but no prediction at any threshold: fmax = 0.0.  Group (Knowledge group x
  Aspect) with no evaluable protein: n_proteins = 0 and every statistic is NaN, never an error.
* Knowledge-group mean (`MetricResult.knowledge`): mean of the Aspects that have proteins; an
  Aspect with no protein is left out of that mean (it is not counted as 0), and the mean is NaN
  only if all three Aspects are empty.  A Knowledge group is "missing" exactly then.
* Final score: NaN if ANY Knowledge group is missing.  Missing groups are never skipped, because
  averaging only the present groups would silently turn it into a different quantity.
  `MetricResult.missing_groups` lists them and `final_reason` says why the Final score is NaN.
  Reports on the Cluster split (NK only) must therefore present `knowledge["NK"]` ("nk_mean"),
  never the Final score.

INTERNAL CONVENTION, NOT CONFIRMED WITH THE OFFICIAL EVALUATOR: the empty-group rules above
(NaN statistics, fmax 0.0 for no prediction, NaN Final score on a missing group) are our own
choices.  They have not been checked against what CAFA 6 does for a missing group; the pinned
CAFA-evaluator raises or drops the row for an empty group (docs/research/cafaeval-cross-check.md,
D9), so it does not decide the question.

Speed: truth and known use CSR ancestor closures; predictions are expanded to ancestors in protein
chunks and max-reduced by sorting, then binned by threshold index so each protein costs one
histogram over thresholds instead of one pass per threshold.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
import pandas as pd

from cafa6.data import ASPECTS, GoGraph

AVERAGINGS = ("macro", "micro")
GROUPS = ("NK", "LK", "PK")  # Knowledge groups; the one definition, fixed order
DEFAULT_THRESHOLDS = np.arange(1, 101) / 100.0
_CHUNK_ROWS = 300_000


@dataclass(frozen=True)
class GroupScore:
    fmax: float
    threshold: float
    precision: float
    recall: float
    n_proteins: int


@dataclass(frozen=True)
class MetricResult:
    groups: dict  # (knowledge group, aspect) -> GroupScore
    knowledge: dict  # knowledge group -> mean of Aspects that have proteins (NaN if none)
    final: float  # NaN if any Knowledge group is missing; see missing_groups / final_reason
    missing_groups: tuple = ()  # Knowledge groups without any evaluable protein, in GROUPS order

    @property
    def final_reason(self) -> str:
        """Why `final` is NaN ("" when it is defined)."""
        if not self.missing_groups:
            return ""
        return "Knowledge group(s) with no evaluable protein: " + ", ".join(self.missing_groups)


def load_ia(path) -> dict[str, float]:
    """Read IA.tsv (no header: term, weight) into a dict."""
    df = pd.read_csv(path, sep="\t", header=None, names=["term", "ia"])
    return dict(zip(df["term"], df["ia"].astype(float)))


def _member(keys: np.ndarray, sorted_arr: np.ndarray) -> np.ndarray:
    if len(sorted_arr) == 0:
        return np.zeros(len(keys), dtype=bool)
    pos = np.searchsorted(sorted_arr, keys)
    pos[pos == len(sorted_arr)] = 0
    return sorted_arr[pos] == keys


def _expand(term_idx: np.ndarray, indptr: np.ndarray, indices: np.ndarray):
    counts = indptr[term_idx + 1] - indptr[term_idx]
    rep = np.repeat(np.arange(len(term_idx)), counts)
    starts = np.repeat(indptr[term_idx], counts)
    offs = np.arange(len(rep)) - np.repeat(np.cumsum(counts) - counts, counts)
    return rep, indices[starts + offs]


def _mean(values) -> float:
    vals = [v for v in values if not np.isnan(v)]
    return float(np.mean(vals)) if vals else float("nan")


def _empty() -> GroupScore:
    nan = float("nan")
    return GroupScore(nan, nan, nan, nan, 0)


def evaluate(predictions: pd.DataFrame, truth: pd.DataFrame, known: pd.DataFrame,
             ia: Mapping[str, float], graph: GoGraph,
             thresholds: np.ndarray = DEFAULT_THRESHOLDS, averaging: str = "macro",
             remove_known: bool = True) -> MetricResult:
    """Weighted F-max for every (Knowledge group, Aspect) plus per-group means and Final score.

    averaging="macro" (default, Jiang 2016) averages precision / recall per protein;
    averaging="micro" pools the weighted sums over the proteins of the group (cafaeval's
    `f_micro_w`: P = sum TP / sum predicted, R = sum TP / sum truth).

    remove_known=False (ticket 19): `known` still decides the Knowledge group, but known terms
    stay in truth and predictions instead of being removed (the other Known-annotation treatment).
    """
    if averaging not in ("macro", "micro"):
        raise ValueError(f"averaging must be 'macro' or 'micro', got {averaging!r}")
    thr = np.asarray(thresholds, dtype=float)
    n_thr = len(thr)

    valid = graph.terms
    t_df = truth[["protein", "term"]].drop_duplicates()
    t_df = t_df[t_df["term"].isin(valid)]
    k_df = known[["protein", "term"]].drop_duplicates()
    k_df = k_df[k_df["term"].isin(valid)]
    p_df = predictions[["protein", "term", "score"]]
    p_df = p_df[p_df["term"].isin(valid)]

    proteins = pd.Index(t_df["protein"].unique())
    n_prot = len(proteins)
    seeds = set(t_df["term"]) | set(k_df["term"]) | set(p_df["term"])
    closure = {t: graph.ancestors(t) | {t} for t in seeds}
    universe = sorted(set().union(*closure.values())) if closure else []
    term_index = pd.Index(universe)
    n_terms = max(len(universe), 1)
    indptr = np.zeros(len(universe) + 1, dtype=np.int64)
    chunks = []
    for i, t in enumerate(universe):
        cl = closure.get(t)
        if cl is None:
            cl = graph.ancestors(t) | {t}
        ids = term_index.get_indexer(sorted(cl))
        chunks.append(ids)
        indptr[i + 1] = indptr[i] + len(ids)
    indices = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.int64)
    aspect_pos = {a: i for i, a in enumerate(ASPECTS)}
    term_aspect = np.array([aspect_pos[graph.aspect(t)] for t in universe], dtype=np.int64)
    ia_arr = np.array([float(ia.get(t, 0.0)) for t in universe], dtype=float)

    def propagated_keys(df: pd.DataFrame) -> np.ndarray:
        p = proteins.get_indexer(df["protein"])
        ok = p >= 0
        t = term_index.get_indexer(df["term"])[ok]
        p = p[ok]
        rep, anc = _expand(t, indptr, indices)
        return np.unique(p[rep].astype(np.int64) * n_terms + anc)

    truth_keys = propagated_keys(t_df)
    known_keys = propagated_keys(k_df)
    # Knowledge group of each protein per Aspect from its known Annotations.
    known_bits = np.zeros(n_prot, dtype=np.int64)
    if len(k_df):
        kp = proteins.get_indexer(k_df["protein"])
        ka = np.array([aspect_pos[graph.aspect(t)] for t in k_df["term"]], dtype=np.int64)
        ok = kp >= 0
        np.bitwise_or.at(known_bits, kp[ok], 1 << ka[ok])

    pp_all = proteins.get_indexer(p_df["protein"])
    pt_all = term_index.get_indexer(p_df["term"])
    ps_all = p_df["score"].to_numpy(dtype=float)
    ok = (pp_all >= 0) & (pt_all >= 0)
    pp_all, pt_all, ps_all = pp_all[ok], pt_all[ok], ps_all[ok]

    groups: dict = {}
    for a_name in ASPECTS:
        ai = aspect_pos[a_name]
        t_asp = truth_keys[term_aspect[truth_keys % n_terms] == ai] if len(truth_keys) else truth_keys
        k_asp = known_keys[term_aspect[known_keys % n_terms] == ai] if len(known_keys) else known_keys
        t_new = t_asp[~_member(t_asp, k_asp)] if remove_known else t_asp
        tw = np.bincount(t_new // n_terms, weights=ia_arr[t_new % n_terms], minlength=n_prot)
        evaluable = tw > 0
        has_a = (known_bits >> ai) & 1 == 1
        group_of = np.full(n_prot, -1)
        group_of[known_bits == 0] = 0
        group_of[(known_bits != 0) & ~has_a] = 1
        group_of[known_bits == 7] = 2
        group_of[~evaluable] = -1

        hist_pred = np.zeros(n_prot * (n_thr + 1))
        hist_tp = np.zeros(n_prot * (n_thr + 1))
        sel = (term_aspect[pt_all] == ai) & (group_of[pp_all] >= 0) if len(pt_all) else np.zeros(0, bool)
        pp, pt, ps = pp_all[sel], pt_all[sel], ps_all[sel]
        order = np.argsort(pp, kind="stable")
        pp, pt, ps = pp[order], pt[order], ps[order]
        start = 0
        while start < len(pp):
            end = min(start + _CHUNK_ROWS, len(pp))
            if end < len(pp):
                end = int(np.searchsorted(pp, pp[end - 1], side="right"))
            rep, anc = _expand(pt[start:end], indptr, indices)
            p = pp[start:end][rep].astype(np.int64)
            s = ps[start:end][rep]
            keep = term_aspect[anc] == ai
            key = p * n_terms + anc
            if remove_known:
                keep &= ~_member(key, k_asp)
            key, s = key[keep], s[keep]
            o = np.argsort(key, kind="stable")
            key, s = key[o], s[o]
            first = np.flatnonzero(np.r_[True, key[1:] != key[:-1]]) if len(key) else np.zeros(0, int)
            if len(first):
                s = np.maximum.reduceat(s, first)
                key = key[first]
                w = ia_arr[key % n_terms]
                b = np.searchsorted(thr, s, side="right")
                m = (w > 0) & (b > 0)
                key, w, b = key[m], w[m], b[m]
                flat = (key // n_terms) * (n_thr + 1) + b
                hist_pred += np.bincount(flat, weights=w, minlength=len(hist_pred))
                tp = _member(key, t_new)
                hist_tp += np.bincount(flat[tp], weights=w[tp], minlength=len(hist_tp))
            start = end

        def active(h):  # weight of terms predicted at threshold index k: bins > k
            h = h.reshape(n_prot, n_thr + 1)
            return np.cumsum(h[:, ::-1], axis=1)[:, ::-1][:, 1:]

        act_pred, act_tp = active(hist_pred), active(hist_tp)
        for g_i, g_name in enumerate(GROUPS):
            idx = np.flatnonzero(group_of == g_i)
            if len(idx) == 0:
                groups[(g_name, a_name)] = _empty()
                continue
            pw, tpw = act_pred[idx], act_tp[idx]
            has = pw > 0
            m_cnt = has.sum(axis=0)
            ok_t = m_cnt > 0
            if averaging == "micro":
                pred_sum = pw.sum(axis=0)
                prec = np.where(ok_t, tpw.sum(axis=0) / np.where(pred_sum > 0, pred_sum, 1.0), 0.0)
                rec = tpw.sum(axis=0) / tw[idx].sum()
            else:
                prec_sum = np.where(has, tpw / np.where(has, pw, 1.0), 0.0).sum(axis=0)
                rec = (tpw / tw[idx][:, None]).mean(axis=0)
                prec = None
            if not ok_t.any():
                groups[(g_name, a_name)] = GroupScore(0.0, float("nan"), 0.0, 0.0, len(idx))
                continue
            if prec is None:
                prec = np.where(ok_t, prec_sum / np.maximum(m_cnt, 1), 0.0)
            denom = prec + rec
            f = np.where(ok_t & (denom > 0), 2 * prec * rec / np.where(denom > 0, denom, 1.0), 0.0)
            f = np.where(ok_t, f, -1.0)
            k = int(np.argmax(f))
            groups[(g_name, a_name)] = GroupScore(float(f[k]), float(thr[k]), float(prec[k]),
                                                  float(rec[k]), len(idx))

    knowledge = {g: _mean(groups[(g, a)].fmax for a in ASPECTS) for g in GROUPS}
    missing = tuple(g for g in GROUPS if np.isnan(knowledge[g]))
    final = float("nan") if missing else float(np.mean([knowledge[g] for g in GROUPS]))
    return MetricResult(groups, knowledge, final, missing)
