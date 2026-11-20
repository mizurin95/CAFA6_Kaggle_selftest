# CAFA 6 (Kaggle) research notes

Compiled 2026-11-18. **Important limitation:** every `kaggle.com/competitions/cafa-6-protein-function-prediction/*` page (overview, data, rules, evaluation, discussion, leaderboard, writeups) returned only the page title to WebFetch (JavaScript-rendered), so the official CAFA 6 Overview/Evaluation/Rules/Data text could NOT be read directly. Claims that rest on the CAFA5 paper, CAFA-evaluator, or third-party CAFA6 repos are labelled as such. Anything not confirmed is in the UNVERIFIED list at the end.

## 1. Summary of verified facts

- CAFA 6 is hosted on Kaggle, announced 2025-10-16, USD 50,000 prize pool [S1][S2].
- The CAFA5 Kaggle metric was the **IA-weighted F-max, averaged over the three GO aspects (BP/MF/CC), NK and LK annotations only** (PK excluded in CAFA5; CAFA6 includes PK, see section 10) [S5, sec 2.2]. CAFA6 using the same metric is consistent with several third-party repos but is not confirmed from Kaggle's CAFA6 page (UNVERIFIED, see U1).
- The official tool is CAFA-evaluator (BioComputingUP; "official CAFA evaluation software") [S3][S4]. Weighted scores require an IA file [S3][S4].
- CAFA is prospective and time-based: predictions are frozen, then scored only on experimental annotations that accumulate in UniProt afterwards [S5 sec 1-2].
- Local `Data/sample_submission.tsv` has 3 columns for GO rows and 4 for `Text` rows (checked locally, see sec 3).
- CAFA5 top solutions: ProtT5 (+ ESM2, Ankh) embeddings, gradient boosting (Py-Boost), MLP/logreg, GCN stacking, GO-graph post-processing; 5-fold CV [S7][S8].

## 2. Q1: Exact evaluation metric

Verified (CAFA5 paper, which describes the Kaggle CAFA5 metric) [S5, sec 2.1-2.2]:
- Single ranking metric: "IA-weighted Fmax score, averaged across the three GO aspects and included only NK and LK annotations."
- Per protein i and aspect, P_i(tau) = terms with score >= tau, tau in [0,1]. Macro precision = mean over proteins with at least one prediction (m(tau)) of sum_{t in P∩T} W(t) / sum_{t in P} W(t); macro recall = mean over the n proteins with ground truth of sum_{t in P∩T} W(t) / sum_{t in T} W(t). Micro versions pool sums across proteins. W(t)=1 for unweighted, W(t)=IA(t) for weighted. F1(tau)=2/(1/pr+1/rc); Fmax = max over tau. [S5]
- Precision is averaged over proteins with >=1 prediction above tau; recall over all ground-truth proteins ("cafa" normalisation, the CAFA-evaluator default: recall normalised by ground-truth targets, precision by predicted targets) [S3][S4].
- Ground truth and predictions are propagated to the ontology root(s) (is_a, part_of, regulates, negatively/positively regulates); by default prediction scores are propagated without overwriting parents' scores, optional `-prop max` [S4][S5 sec 2.3].
- Thresholds: default 100 evenly spaced in [0,1) (the wiki/README mention step 0.01) [S3][S4].
- Namespaces are evaluated as independent ontologies [S4]. `-no_orphans` option excludes root/orphan terms (default off) [S3]; whether Kaggle used it is UNVERIFIED (U2).
- `-max_terms` option limits terms per protein per namespace [S3][S4]. A CAFA6 11th-place repo reports a cap of 500 predictions per protein [S9]; whether that is a Kaggle rule or the author's choice is UNVERIFIED (U3).
- NK = proteins with no experimental GO annotation before t0 (all aspects with new annots evaluated). LK = proteins annotated in some aspects but not others; only the previously unannotated aspects are evaluated. PK = new terms in already-annotated aspects (excluded from the CAFA5 Kaggle metric) [S5 sec 2.1].
- IA(t) = -log Pr(t | parents(t)), computed and frozen at t0 [S5 eq. 1]; original definition: Clark & Radivojac 2013 [S10]. Local `Data/IA.tsv` has 40,122 lines (term, weight); 11,828 terms have weight 0.0 (checked locally; includes roots such as GO:0000001 shown first). Hence roots/uninformative terms contribute nothing to the weighted score (this follows from the zero weights; it is a local observation, not a Kaggle statement).
- Third-party CAFA6 repos state the score is "weighted maximum F-measure over thresholds 0 to 1, IA-weighted" [S11] and run official `cafaeval` in NK/LK/PK regimes [S9][S12]. The 11th-place repo found `f_micro_w` (micro-averaged weighted F) matches official CAFA6 results: leaderboard 0.42114 vs 0.423544 on released final data [S9]. So the CAFA6 official evaluator appears to use micro-averaged weighted F (UNVERIFIED as Kaggle's exact choice, U1).

## 3. Q2: Submission format and `Text` rows

Verified locally (`Data/sample_submission.tsv`, no header, tab-separated): 20,004 lines, 10,000 distinct IDs; 20,000 GO rows `ID<TAB>GO:xxxxxxx<TAB>score` (2 per protein) and 4 `Text` rows `ID<TAB>Text<TAB>score<TAB>description` (e.g. `A0A0C5B5G6  Text  0.456  Inhibits the folate cycle ...`). Two consecutive Text rows for one protein carry a description that appears to continue a sentence ("...and the activation of ..."), so multiple Text lines per protein are evidently allowed.
- Test-superset description (secondary, from search snippet of a Kaggle notebook, which quotes the competition text): participants predict GO terms "and optionally a free-text paragraph describing the protein's functions" [S13]. So Text is optional.
- How Text is scored, max Text lines per protein, max GO terms per protein, file size and row limits: NOT verified from any primary source. See U4-U6. The CAFA5 paper has no text component [S5]; CAFA evaluator does not score text [S3].
- Practical: CAFA-evaluator input format is `target  term  score` (extra columns ignored in ground truth) [S3]; the sample suggests scores in (0,1].

## 4. Q3: Rules and timeline

- Announced 2025-10-16 by organisers (MLCSB COSI/ISCB list) [S1]; Kaggle launch tweet: entry deadline Jan 26, 2026 [S2]; a Kaggle-tracking tweet listed deadline 2026-02-02 [S14]; a search snippet of the Kaggle page lists start Oct 15, 2025 and close Jun 1, 2026 [search result only, UNVERIFIED]. Dates conflict, so see U7. The competition appears closed as of now (a student repo says "Competition closed - evaluated on a held-out split" [S12]).
- Time-based evaluation: yes. CAFA's design is to evaluate on annotations accrued after the submission deadline [S5 sec 1-2]. For CAFA5: launch 2023-04-18, deadline 2023-08-21, preliminary eval Dec 2023, final eval on UniProt 2025_03 [S5 fig 1, sec 2.3]. A third-party page states CAFA6 final evaluation May 2026 using UniProt Dec 2025/Jan 2026 [S15] (secondary, UNVERIFIED). An 11th-place repo states a "released CAFA6 final evaluation data" exists [S9].
- Leaderboard: a search snippet says the private leaderboard uses about 50% of test data (UNVERIFIED, U8). CAFA5: intermediate ground truth of 76 proteins / 2,382 annotations powered the public LB; max 5 submissions/day, final private labels arrived ~4 months after the end [S5][S7].
- Team size, daily submission limits, external data and pretrained model rules for CAFA6: UNVERIFIED (U9). The CAFA5 paper says participants could use "any computational approach and any data available up until t0" [S5 sec 2.1]; CAFA5 solutions used public pretrained pLMs freely [S7][S8].

## 5. Q4: Data details

Verified from the local files (`Data/`) and CAFA5 paper:
- `Train/train_sequences.fasta`: 82,404 sequences; `train_terms.tsv` (EntryID, term, aspect F/P/C; 10.7 MB, ~537k rows: P 250,805, C 157,770, F 128,452); `train_taxonomy.tsv`; `go-basic.obo` (data-version releases/2025-06-01) (checked locally).
- `Test/testsuperset.fasta`: 224,309 sequences, header `>UniProtID taxonID`; `testsuperset-taxon-list.tsv`: 8,453 taxa (checked locally). Species include human 9606, rat, rice.
- "Testsuperset" meaning: a larger set of target sequences, only a subset of which gain experimental annotations later and are scored; the scoring set will contain proteins from the test superset that gained experimental annotations between submission deadline and evaluation [search-result paraphrase of Kaggle text; [S13] UNVERIFIED wording, U10]. This is consistent with the CAFA5 design (target set of 141,865 proteins; final evaluation retained 24,405 with new annotations, only NK/LK/PK from those) [S5 sec 2.1, 2.3].
- Ground truth: experimentally validated GO annotations only (CAFA5 evidence codes in Appendix B.2, not re-fetched), propagated up the DAG, annotations added to UniProt after t0; proteins with changed sequence or removed from UniProt are dropped [S5 sec 2.3]. CAFA targets come from 90 species of interest [S5 sec 2.1] (CAFA5; CAFA6 species list UNVERIFIED).
- CAFA5 evaluation sets (NK 1,717 proteins; LK 2,294; PK 21,415) show how small the scoring subset is relative to targets [S5 Table 1].

## 6. Q5: Top solutions and what works

CAFA5 Kaggle (primary: team writeups/papers):
- 2nd place (ProtBoost, score 0.58240; 3rd 0.57276; 4th 0.56245): ProtT5 main embeddings (+ESM2 concatenated, taxon one-hot) -> Py-Boost (about 4,500 targets: 3,000 BP, 1,000 MF, 500 CC), GPU logistic regression, 2-layer MLP, conditional-probability models, then a GCN stacker over GO graph (29 features/node); post-process: soft parent/child passes (0.7 neighbour/0.3 own) so parent >= child; validation: GroupKFold 5-fold random + small time-based holdout; ablation: ridge baseline 0.47 -> 0.62 (CV) with GCN stacking; training took multiple GPU-days on V100 32GB [S7]. Code: github.com/btbpanda/CAFA5-protein-function-prediction-2nd-place [S7].
- 3rd place: non-experimental GOA annotations used as input features; validation treated like a time series [S8, mirror of discussion/464437].
- 4th place: ProtT5 + ESM2 + Ankh embeddings (float32, no fine-tuning), taxonomy matrix, TF-IDF of linked paper abstracts [S8, discussion/433732]. 4th-place PROTGOAT (bioRxiv 2024) also used pLMs [search result only].
- Organisers' CAFA5 analysis: top methods beat all earlier CAFA methods; non-experimental UniProt annotations are a strong baseline; ProtT5-embedding kNN baseline used; PK setting hardest [S5 sec 3].
CAFA6 Kaggle:
- 11th place (private LB 0.42114): ESM2-3B hierarchy-aware MLP, ProtT5+ESM1b MLP, ProtT5 Py-Boost, BLAST kNN (E<=1e-3, top 30/50 neighbours), naive prior, non-experimental annotations -> XGBoost learning-to-rank ensemble (GOLabeler-style) -> GO propagation, keep top 500 per protein, exclude NOT annotations; component micro-weighted F: naive 0.121, best single MLP 0.393, ensemble 0.4235 [S9]. 54th place 0.39019 [search result only]. 1st-place CAFA6 writeup NOT found.
- General: the metric is IA-weighted, so BLAST/embedding kNN, non-experimental annotations as features, and strong ensembling plus hierarchy consistency give the largest gains; score scales roughly 0.39 single model -> 0.42 ensemble in CAFA6 [S9].
- Methods papers (not re-fetched this session, cite only for model identity): ESM2 (Lin et al., Science 2023), ProtT5 (Elnaggar et al., TPAMI 2021), Ankh (Elnaggar et al., arXiv 2301.06568), DIAMOND (Buchfink et al., Nat Methods 2015), CAFA3 (Zhou et al., Genome Biol 2019) [S6, S16-S19]. Claims about them beyond identity are UNVERIFIED.

## 7. Q6: Practical notes for RTX 2070 8 GB / 11 GB RAM

Machine facts checked locally: RTX 2070 8,192 MiB, 11 GB RAM total.
- Everything below is engineering inference, not sourced, except where cited.
- Embeddings: 224k + 82k = 306k sequences. Precompute once, store float16 on disk, memory-map (np.memmap) for training; ProtT5 half-precision encoder (`prot_t5_xl_half_uniref50-enc`) was used by organisers for baseline [S5]; it fits 8 GB with batching by length and truncation (e.g. 1,024 residues). ESM2-3B in fp16 needs about 6+ GB weights, so likely tight; ESM2-650M is safer (UNVERIFIED sizing).
- Share published embeddings instead of recomputing: Kaggle datasets exist for ESM2 embeddings [S20] and for CAFA5 (ProtT5/ESM2/Ankh shared by teams [S7]); licence/applicability to CAFA6 sequences UNVERIFIED.
- Models: train per-aspect MLPs on top-N terms (CAFA5 2nd place used 3,000 BP/1,000 MF/500 CC) with batch sizes of 512 on 1024-2560 dims; Py-Boost on 8 GB works only with target sketching [S9 uses sketch_method=proj] and reduced targets; kNN on embeddings with GPU matmul in chunks.
- Use DIAMOND or BLAST kNN (CPU) for homology transfer, which was a strong component [S9].
- RAM: process the test file in chunks; the output is tens of millions of rows, so write incrementally and cap terms per protein (500 in [S9]) to stay within unverified file-size limits.
- Local evaluation: use `cafaeval` with IA.tsv; the 11th-place repo reports a fast evaluator (~55x speed-up, 84 s vs 4,591 s) [S9].

## 8. UNVERIFIED items

- U1: Exact CAFA6 Kaggle metric (IA-weighted F-max, aspect average, micro vs macro). CAFA5 stated macro-style Fmax formula [S5]; 11th-place repo matches the official result using `f_micro_w` [S9].
- U2: Root-term handling (`-no_orphans`) in Kaggle scoring; only the IA = 0 weights observed locally.
- U3: Max GO terms per protein (500 in [S9] may be the author's choice; some sources hint at a cap).
- U4: Whether/how `Text` rows are scored (no primary source found; no LLM-judge info).
- U5: Max `Text` lines per protein and max text length.
- U6: Maximum submission file size and row count.
- U7: Authoritative CAFA6 deadlines (conflicting: Jan 26, Feb 2, Jun 1 2026; final evaluation date).
- U8: Private/public leaderboard split (about 50% claim).
- U9: Team size, daily submission cap, external data/pretrained model rules for CAFA6.
- U10: Official wording of "testsuperset" and the CAFA6 species list; whether the CAFA6 ground-truth includes PK annotations.
- U11: Top CAFA6 (1st-3rd) solution details; the 11th-place and 54th-place writeups are the only CAFA6 ones located.
- U12: Details of ESM2/ProtT5/Ankh/DIAMOND papers (not re-fetched).

## 8a. Follow-up verification attempt (2026-11-18): no item newly verified

Goal was to read the Kaggle CAFA 6 pages from primary sources. Result: none of U1-U12 could be moved out of UNVERIFIED. What was tried:
- WebFetch of /overview/evaluation (also with trailing `?`) and /data: returned only the page title.
- curl (no credentials) of /overview/evaluation, /overview/description, /overview/timeline, /rules, /data: all five return an identical ~5.7 KB static shell (title and meta description "Predict the biological function of a protein"), no embedded page content. `competitions/...json` returns the Kaggle home page; `api/v1/competitions/list?search=cafa` returns HTTP 401 Unauthenticated (not pursued further, per no-credentials rule).
- Wayback Machine: the availability API lists snapshots (e.g. 2025-10-30 for /overview/evaluation), but WebFetch refuses web.archive.org, and curl got the Archive's bot-block page for /evaluation and /data; the /overview/timeline (2025-10-30) and /rules (2025-10-31) snapshots were retrieved but are again JS shells with no rules/timeline text.
- Organiser sources: the ISCB announcement (S1) says only that CAFA 6 "is now live on Kaggle" with USD 50,000 and that dates, evaluation, text prediction and rules are in a separate announcement that was not reachable; biofunctionprediction.org/cafa/ still describes CAFA 5 only (no CAFA 6 information). CAFA-evaluator GitHub documents the tool, not Kaggle's configuration.
- WebSearch for evaluation, rules, team-size, daily-limit phrases found no primary CAFA 6 text. No browser MCP tool was available in this session.
- Pages that could NOT be read from a primary source: /overview, /overview/description, /overview/evaluation, /overview/timeline, /rules, /data (all JS-rendered). A human (or a browser-capable agent) reading these six tabs once would close U1-U10.

## 8b. Implications for our plan

Since the primary rules are unread, plan defensively and treat the items below as assumptions to be checked against the Kaggle tabs before final submission:
- Optimise for IA-weighted F-max averaged over BP/MF/CC (consistent with CAFA 5 [S5] and the 11th-place repo reproducing the official score with `f_micro_w` [S9]). Build local validation with `cafaeval` + `Data/IA.tsv`, reporting both micro and macro weighted F so we are robust to either.
- Do not spend effort on root terms or zero-IA terms (they weigh 0 locally); but still propagate predictions to ancestors, as ground truth is propagated.
- Treat `Text` rows as optional and of unknown scoring: submit a complete, valid GO-only file first; add Text rows only after the rules/evaluation tab confirms how they are scored and the limits.
- Cap GO terms per protein conservatively (about 500, as in [S9]) and write the file incrementally; confirm the real term and file-size limits before generating the full 224k-protein submission.
- The competition may already be closed (secondary evidence only); confirm the deadline and whether late submissions are scored before investing in heavy compute.
- Team size, daily cap, and external data/pretrained-model rules are unknown: stay with public pretrained pLMs (ESM2, ProtT5) and public data, as in CAFA 5, and re-check the Rules tab for any restriction on non-experimental annotations or shared embeddings.

## 9. Sources

- S1 https://groups.google.com/a/iscb.org/g/mlcsb.cosi/c/Cvc_Vn8e4Jc (organiser announcement 2025-10-16)
- S2 https://x.com/kaggle/status/1978878346130784672 (launch tweet, via search snippet; page itself returned HTTP 402)
- S3 https://github.com/BioComputingUP/CAFA-evaluator (README options)
- S4 https://arxiv.org/pdf/2310.06881 (CAFA-evaluator paper; read locally) and https://academic.oup.com/bioinformaticsadvances/article/4/1/vbae043/7628618
- S5 https://www.biorxiv.org/content/10.64898/2026.04.27.716980v1.full.pdf (CAFA5 results paper, De Paolis Kaluza et al. 2026; read locally)
- S6 https://pmc.ncbi.nlm.nih.gov/articles/PMC6864930/ (Zhou et al. 2019, CAFA3; not read)
- S7 https://arxiv.org/html/2412.04529v1 (ProtBoost, CAFA5 2nd place)
- S8 https://kaggle-solutions-quartz.pages.dev/competitions/CAFA-5-Protein-Function-Prediction (mirror of CAFA5 discussions 434064, 464437, 433732; secondary)
- S9 https://github.com/T0chka/cafa6_11th_place_solution
- S10 Clark & Radivojac 2013, Bioinformatics 29:i53 (cited in S4/S5; not fetched)
- S11 https://github.com/cgtya/GROUP48_CENG313 (student repo, secondary)
- S12 same as S11 (also CAFA6 closed statement)
- S13 https://www.kaggle.com/code/abdullah0a/esm2-embeddings-cafa6/input (snippet quoting the Kaggle description; page body not readable)
- S14 https://x.com/kagoole/status/1978544000283144607 (deadline 2026-02-02; third-party bot)
- S15 https://biobenchmarks.pages.dev/benchmark-cafa6 (third-party)
- S16 ESM2 https://www.science.org/doi/10.1126/science.ade2574 (not fetched)
- S17 ProtT5 https://ieeexplore.ieee.org/document/9477085 (not fetched)
- S18 Ankh https://arxiv.org/abs/2301.06568 (not fetched)
- S19 DIAMOND https://www.nature.com/articles/nmeth.3176 (not fetched)
- S20 https://www.kaggle.com/code/abdullah0a/esm2-embeddings-cafa6/input
- Local files: /home/error-coding/Projects/Kaggle/CAFA6/Data/{sample_submission.tsv, IA.tsv, Train/*, Test/*}

## 10. Verification from the official Evaluation tab (2026-11-18, supersedes sections 1-8 where they conflict)

Source **[K-EVAL]**: text of Kaggle > CAFA 6 > Overview > Evaluation, pasted by the user from the primary page (https://www.kaggle.com/competitions/cafa-6-protein-function-prediction/overview/evaluation). Only the Evaluation tab was read; Rules, Timeline and Data tabs are still unread.

### Corrections to earlier sections
- **Partial-knowledge (PK) IS included in CAFA6.** Sections 1/2 said PK was excluded (that was CAFA5). CAFA6 scores no-knowledge (NK), limited-knowledge (LK) and PK together.
- **Final score** = for each knowledge type (NK, LK, PK): arithmetic mean of the three max F-measures (MF, BP, CC); then arithmetic mean of the three knowledge-type scores. Each F is the **maximum F1 of IA-weighted precision and recall**, full evaluation mode, formulas in Jiang et al. 2016 Genome Biol 17:184, supplement p.31.
- **Max terms per protein = 1500** (MF+BP+CC combined). The 500 in the 11th-place repo was the author's own choice (closes U3).

### Newly verified (closes U1, U2, U3, U4, U5, part of U8, part of U10)
- **Metric (U1):** IA-weighted max F1, per sub-ontology, averaged as above. Weights are provided by organisers (`Data/IA.tsv`); roots have weight 0. Precision/recall averaging follows Jiang 2016 (macro-style over proteins; precision over proteins with at least one prediction above the threshold). The 11th-place repo's finding that `f_micro_w` matched official results is a third-party observation and is NOT confirmed by [K-EVAL]; the Jiang formula is the authoritative one. Evaluation code is on a GitHub repo linked from the page (URL not in the pasted text).
- **Roots (U2):** roots carry IA = 0 so they do not affect the score.
- **Submission format:** tab-separated, no header, one `protein  GO:ID  score` per line. Score in (0, 1.000], up to 3 significant figures; 0 not allowed (omit the pair). Invalid GO IDs (not in the GO version listed on the Data page) are dropped. Unpropagated predictions are propagated automatically: each parent gets the **max score of its children**. Proteins not listed are treated as all-zero. One file for both GO and Text.
- **Text rows (U4, U5):** optional; **not evaluated during the competition, not in the leaderboard, not eligible for prizes**. Evaluated 9-12 months after the deadline (LLM judge in phase 1, human evaluation in phase 2). Up to **5 lines** per protein, ASCII 32-126 only, no tabs, **max 3,000 characters per protein** (excess truncated). Format: `ID<TAB>Text<TAB>confidence<TAB>text`. Teams may submit Text only.
- **Leaderboard (U8):** built on a relatively small set of proteins from the test superset, supplied by UniProtKB, not in any public database, and excluded from the final test set for the sub-ontologies used. Expect distribution shift; use the leaderboard only as a rough indicator. (The "50%" snippet is superseded: no percentage is given.)
- **Test superset (U10, partial):** proteins in the superset become test targets per sub-ontology if (1) they had no experimental annotation in that sub-ontology and gain one, or (2) they had experimental annotations in all three and gain more, between the submission deadline and evaluation time. Final scores are computed after the curation phase. Training proteins may also appear in the test superset.
- **Prospective competition:** final scores come only after new annotations accrue; many test proteins currently have no function.

### Still UNVERIFIED (Data tab since checked in section 11; Rules and Timeline skipped by user)
- U6 file-size/row limits (only the 1500-term cap is stated), U7 deadlines, U9 team size / daily submission cap / external data and pretrained-model rules, U10 species list and GO version, U11 top-3 CAFA6 solutions, U12 pLM paper details.

### Consequences for the plan
1. Evaluate locally with the official evaluator under NK, LK and PK regimes and report the nested mean, not only F-max per aspect. PK targets (proteins already annotated in all three aspects) matter equally, so models should predict *new* terms for well-annotated proteins, not just copy known labels.
2. Output at most 1500 terms per protein; around 500 can be a tuning choice, not a rule. Scores to 3 significant figures; omit zeros.
3. Because IA weights favour deep, rare terms and roots weigh 0, post-processing (propagation with max, per-aspect thresholds) should be tuned on weighted F, not plain F1.
4. The leaderboard is small and shifted; rely on clustered local CV rather than leaderboard chasing.
5. Text task: optional, unscored during the competition, no prize; skip it initially (at most add a cheap template/LLM text later).

## 11. Verification from the official Data tab (2026-11-18)

Source **[K-DATA]**: text of Kaggle > CAFA 6 > Data > Dataset Description, pasted by the user from the primary page. Rules and Timeline tabs were intentionally not verified (user runs on a personal machine; deadlines and team/submission rules are out of scope).

### Newly verified (closes U10, U11 partly; answers the data questions)
- **Labels:** experimental or high-throughput evidence, plus TAS (traceable author statement) and IC (inferred by curator). Annotations from the UniProtKB release of **18 June 2025**. Absence of a term does not mean the protein lacks that function (open-world labels); this matters for threshold choice and for treating negatives.
- **GO version:** `go-basic.obo` is the **2025-06-01** release (matches `data-version: releases/2025-06-01` in the local file). Roots: BPO `GO:0008150`, CCO `GO:0005575`, MFO `GO:0003674`.
- **Training set:** all Swiss-Prot proteins (2025_03 release) from the selected species with at least one qualifying annotation; eukaryotes plus 13 bacteria and 1 archaeon. Only labeled proteins are in `train_sequences.fasta`. External data is explicitly allowed by the Data tab ("welcome to use any other data available"); rules-level restrictions remain unchecked.
- **Test superset:** sequences on which predictions are required; header = UniProt accession and taxon ID (matches local `>A0A0C5B5G6 9606`). Only a small subset will gain annotations and form the test set. `testsuperset-taxon-list.tsv` lists the superset's taxon IDs. The local `sample_submission.tsv` is only a format example (10,000 ids in our copy).
- **`IA.tsv`:** the per-term weights used for weighted precision and recall (see section 10).
- **Taxonomy:** `train_taxonomy.tsv` = accession, taxon ID (two columns, no header; matches local file).
- **PK:** confirmed in the Evaluation tab (section 10); the Data tab does not change that.

### Remaining UNVERIFIED (no longer blocking for a personal run)
- Rules, timeline, team size, daily submission cap, external-data rules, file-size limits (U6, U7, U9): out of scope by user decision.
- U12 (ESM2/ProtT5/Ankh/DIAMOND paper details), top-3 CAFA6 writeups.

### Consequences for the plan
1. Training on all train proteins is consistent with the label definition; because labels are open-world, use ranking-friendly losses and tune thresholds on weighted F rather than trusting 0/1 negatives.
2. Use the GO 2025-06-01 graph for propagation; ignore obsolete terms if any appear in labels (the EDA checks this).
3. Test targets are largely proteins not yet annotated: favor sequence-embedding and homology models that generalise, and cluster-split validation.
4. External pretrained models and public data (UniProt/GOA) are permitted by the Data tab; GOA non-experimental annotations are a known strong feature but must be checked against rules before submitting for real.
