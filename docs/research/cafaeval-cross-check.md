# Cross-check of `cafa6.metric.evaluate` against CAFA-evaluator (ticket 03)

Test: `tests/crosscheck/` (`make test ARGS="tests/crosscheck -q"`). This is a validation-score check, not the official CAFA 6 score.

## Reference version (pinned)

- Repository: https://github.com/BioComputingUP/CAFA-evaluator (Python package `cafaeval`, 1.3.0)
- Pinned commit: `d09ba823b15d4e8a57cd1311c73e5fec3ef1c035` (main, 2026-01-19, "Merge remote-tracking branch 'origin/main'"; tip of main on 2026-11-21).
- Cached source (pure Python, put on `sys.path`, no install): `artifacts/cafaeval/d09ba823b15d4e8a57cd1311c73e5fec3ef1c035/src` in the main checkout (`artifacts/cafaeval/PINNED_SHA` holds the SHA). To refetch: clone the repo, check out the SHA, copy `src/`, `pyproject.toml` there. If the cache is missing the tests skip with a message naming this path; the Docker image `cafa6:latest` is not modified.
- The `kaggle` and `detached` branches are 2023 snapshots and were not used.

## Does that version support PK / known annotations?

No. A grep of source and README for known / partial / benchmark finds nothing, and `cafa_eval(obo, pred_dir, gt_file, ia, no_orphans, norm, prop, max_terms, th_step, n_cpu)` takes one ground-truth file with no notion of NK/LK/PK. All knowledge-group handling (which proteins belong to NK/LK/PK, and removing known terms from truth and predictions) happens outside the tool. Our harness therefore does the following per (group, Aspect): select the group's proteins with the shared convention (see D1), parse truth and known with cafaeval's own `gt_parser` (so both are propagated by cafaeval), subtract the known matrix from the truth matrix, keep proteins with new truth of IA > 0, parse predictions with cafaeval's `pred_parser` (max propagation), zero the known columns, and run cafaeval's `evaluate_prediction`. The metric code that is compared (confusion matrices, macro / micro averaging, thresholding, F) is cafaeval's own. For NK a second test runs the unmodified `cafa_eval` entry point end to end.

## Differences and their resolution

| # | Topic | cafaeval @ pin | cafa6.metric | Resolution |
|---|---|---|---|---|
| D1 | Known annotations / PK / LK | none; truth is one file, known terms are scored like any other | known (propagated) removed from truth and predictions; NK/LK/PK per protein and Aspect | Not a bug; emulated in the harness by matrix masking (above). Hand example: truth `M2`, known `M1`, prediction only `M1` (0.9): cafaeval F = 0.5 (P = 1, R = 1/3), ours (PK) F = 0.0. Test `test_difference_known_terms_are_not_removed_by_cafaeval`. |
| D2 | Threshold grid | `np.arange(th_step, 1, th_step)`: 99 values 0.01..0.99, no 1.00 | `DEFAULT_THRESHOLDS`: 100 values 0.01..1.00 (k/100) | `evaluate(..., thresholds=np.arange(0.01, 1, 0.01))` reproduces cafaeval; the cross-check uses it. Default kept. Example: truth `M3`, predictions `M3` 1.0 and `M2` 0.99: cafaeval F = 2/3 (taus <= 0.99 also predict `M2`, `M1`), ours default F = 1.0 (tau 1.00). |
| D2b | Float grid | the arange values are not exactly k/100 for 25 of 99 points (k = 6, 7, 10, 15, 18, 21, 24, 29, 35, 36, 41, 42, 47, 48, 57, 58, 69, 70, 71, 82, 83, 84, 94, 95, 96); at 23 of them the value is slightly above k/100, so a score of exactly 0.06 is NOT counted at tau 0.06 | exact k/100, score >= tau | Only matters for scores sitting exactly on those values (submissions have <= 3 significant figures, so it can happen). Passing cafaeval's grid reproduces it bit for bit; with our default the two tools can differ by that rounding. Not changed. |
| D3 | Averaging | reports both macro (`f_w`) and micro (`f_micro_w`) | macro (Jiang 2016) by default | New option `averaging="micro"` (pooled sums: P = sum TP / sum predicted, R = sum TP / sum truth) reproduces `f_micro_w`. Example: truths `M2`,`M2`; predictions P1 `M2`; P2 `M2`,`M3`: macro F = 0.857, micro F = 0.8 (cafaeval `f_w` and `f_micro_w` give the same two numbers). The research notes (section 2) record a third-party claim that Kaggle's official score matches `f_micro_w`; section 10 says the Jiang macro formula is authoritative. Kept macro default; micro available to compare. |
| D4 | Precision denominator | proteins with weighted predicted sum > 0 at tau | same; tau with no such protein is skipped | identical, no action |
| D5 | Zero-IA truth | a protein with ground-truth terms only of IA 0 (e.g. only a root) stays in the recall denominator (counts as recall 0) | such a protein is not evaluable and is skipped (recall undefined) | Kept; documented. Example: truth P1 `M3` (predicted), P2 `M0` (root): cafaeval F = 0.667, ours 1.0 (`n_proteins` 1). Irrelevant when every evaluated protein has weighted truth; the cross-check compares on that set (cafaeval's n matches ours in every group). |
| D6 | Roots / orphans | `-no_orphans` off by default, roots included but IA 0 | roots weigh 0 | identical in effect |
| D7 | Propagation | `-prop max` default (max over children), truth propagated | Prediction propagation max, Label propagation | identical (agreement below) |
| D8 | Alternative IDs | alt_id mapped to canonical term in truth and predictions | not mapped (a term not in the graph is dropped) | Not exercised by the cross-check (Train annotations and predictions use primary IDs). Matters only if alt IDs appear in predictions; they are dropped by us and by the Kaggle checker per the submission rules. Left as is. |
| D9 | Empty group | raises / warns (`Empty matrix`) or drops the row | n_proteins 0, statistics NaN, no error | Ours is the safe superset; documented in the module docstring. Ticket 16 comparison of the empty-group rules (NaN statistics, fmax 0.0 for a group with proteins but no prediction, NaN Final score when any Knowledge group is missing): cafaeval has no Knowledge group and no Final score aggregation, it only reports per namespace and drops or errors on an empty one (the harness maps that to NaN and the agreement tests pass), so the pinned version does not define a missing-group rule. Whether it yields 0.0 for a namespace with truth but no prediction file rows was NOT run: unverified. The rules stay an internal convention, not confirmed with the official evaluator. |
| D10 | Obsolete / cross-namespace parents | obsolete terms excluded, parents of other namespaces dropped | obsolete excluded; scoring restricted to a term's own Aspect | Agreement observed on real go-basic (no difference). |
| D11 | Tie between thresholds | `idxmax` takes the first (smallest tau) | smallest tau | identical |

## Agreement numbers

Cross-check data: deterministic (seeded) proteins in NK, LK and PK style (LK: all annotations of one Aspect known; PK: about half the annotations known in every Aspect), truth = all annotations, predictions = ~70% of true terms with noisy scores + 6 random decoy terms + the known terms copied at 0.95 (to exercise known removal). Grid = cafaeval's. Tolerance: absolute 1e-9 on Weighted F-max (observed differences are float rounding only).

- Synthetic ontology (3 Aspects, DAG with a two-parent term, a part_of edge, an obsolete term, and zero-IA roots), 90 proteins: all 9 (group, Aspect) cells agree for macro and micro, and `n_proteins` agrees.
- Real `Data/Train/go-basic.obo` + `Data/IA.tsv` (annotations sampled from `train_terms.tsv`, seed 11): max |difference| = 1.1e-16 over all 9 cells, macro and micro, e.g. (macro: ours / cafaeval)

| group | Aspect | Weighted F-max (macro) | micro | n proteins |
|---|---|---|---|---|
| NK | MF / BP / CC | 0.621670863912 / 0.523024181041 / 0.687093702025 | 0.6127 / 0.5722 / 0.6366 | 46 / 43 / 39 |
| LK | MF / BP / CC | 0.686347750920 / 0.614751844708 / 0.697057906751 | 0.6497 / 0.6359 / 0.6686 | 31 / 33 / 38 |
| PK | MF / BP / CC | 0.527712138422 / 0.477755215375 / 0.693989466127 | 0.4677 / 0.5201 / 0.5614 | 21 / 35 / 28 |

(These numbers come from the first run with 60 proteins per mode; the committed test uses 40 per mode to run faster, so the printed numbers differ, the agreement does not.)
- Stock `cafa_eval` end to end (NK, synthetic ontology): `f_w` and `f_micro_w` agree with ours per Aspect.

## Remaining gaps

- The official Kaggle configuration (which averaging, grid, `-no_orphans`, known handling) is not public; the choice between macro and micro stays an open point (research notes U1) and is now a one-argument switch.
- D2b (float grid) and D5 (zero-IA proteins) are intentional differences, quantified above.
