"""python -m cafa6.submission --data-dir Data --output submission.tsv [--config cfg.json] [--no-validate]"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from cafa6.data import GoGraph, load_train_protein_ids

from .validator import validate_submission
from .writer import SubmissionConfig, write_submission


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Write a CAFA 6 submission file (frequency-prior predictor).")
    ap.add_argument("--data-dir", required=True, type=Path, help="directory with Train/ and Test/ (e.g. Data)")
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--config", type=Path, help="JSON file with SubmissionConfig keys")
    ap.add_argument("--seed", type=int, help="overrides the config seed")
    ap.add_argument("--predictor", help="MODULE:FACTORY; factory(data_dir, config_dict) returns a predictor "
                    "(default: frequency prior); config_dict is the 'predictor' key of --config")
    ap.add_argument("--check-parent-confidence", action="store_true",
                    help="also verify parent Confidence >= child Confidence in the file (slow on big files)")
    ap.add_argument("--no-validate", action="store_true", help="skip validating the written file")
    args = ap.parse_args(argv)

    raw = json.loads(args.config.read_text()) if args.config else {}
    predictor_cfg = raw.pop("predictor", {})
    cfg = SubmissionConfig.from_dict(raw)
    if args.seed is not None:
        cfg = SubmissionConfig.from_dict({**cfg.to_dict(), "seed": args.seed})
    t0 = time.time()
    predictor = None
    if args.predictor:
        import importlib

        module, _, name = args.predictor.partition(":")
        predictor = getattr(importlib.import_module(module), name)(args.data_dir, predictor_cfg)
    stats = write_submission(args.data_dir, args.output, cfg, predictor)
    print(f"wrote {stats['rows']} rows for {stats['proteins']} proteins to {args.output} in {time.time() - t0:.1f}s")
    if args.no_validate:
        return 0
    graph = GoGraph.from_obo(args.data_dir / "Train" / "go-basic.obo")
    test_ids = load_train_protein_ids(args.data_dir / "Test" / "testsuperset.fasta")
    problems = validate_submission(args.output, graph, test_ids, cfg.max_terms,
                                  check_parent_confidence=args.check_parent_confidence)
    for p in problems:
        print("INVALID:", p, file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
