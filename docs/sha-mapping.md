# Ánh xạ SHA cũ sang mới

Lịch sử của repo được viết lại hai lần trước khi push lên GitHub: đổi tác giả (email) cho mọi commit, rồi bỏ dòng `Co-Authored-By` khỏi thông điệp commit. Nội dung file không đổi (cây của `main` giống hệt trước và sau), nhưng **mọi SHA đều đổi**.

Các tài liệu cũ (`artifacts/experiments/runs.jsonl`, `docs/experiments/*.md`, `.scratch/cafa6-pipeline/issues/*.md`) trích SHA **gốc** ở cột đầu. Bảng dưới đây ghép SHA gốc với SHA hiện có trên `main`; mỗi cặp được ghép theo thời điểm tác giả và tiêu đề commit, và có đủ 59 cặp.

| SHA gốc | SHA hiện tại | Tiêu đề |
|---|---|---|
| `79f744d` | `72ace43` | Baseline: Docker env, EDA, glossary, ADR, spec and tickets, package scaffold |
| `11776c4` | `98712f5` | Add Data loading, GO graph and Label propagation (ticket 01) |
| `8bf3321` | `d7682b1` | Add ESM2 embedding extractor with token-budget batching, OOM adaptation, disk cache and sliding-window long-sequence policy (ticket 09) |
| `eb53604` | `ad978a8` | Remove mismatched torchvision/torchaudio from the image |
| `6ffe352` | `daa5702` | Add Cluster split of the Train set (ticket 04) |
| `73f1a1f` | `78a1fb4` | Cluster split: link and verify with one sensitive search |
| `a1e676d` | `e84283f` | Prepare integration branch: worktree-safe Makefile mounts, resolve tickets 01, 04, 09 |
| `72529ec` | `151981b` | Add Weighted F-max metric evaluator (ticket 02) |
| `66dd6c2` | `9a62944` | Add Prediction propagation and per-protein term limit with named ancestor policies (ticket 05) |
| `9be0ec5` | `667d234` | Merge ticket 02: Metric evaluator |
| `9a95ea4` | `ee73caa` | Ignore agent worktrees |
| `221ffdb` | `6ceeac4` | Merge ticket 05: Prediction propagation and 1500-term cap |
| `9ba67df` | `1e8043e` | Cross-check metric evaluator against pinned CAFA-evaluator (ticket 03) |
| `96b911e` | `51a23f9` | Merge branch 'integration/cafa6-pipeline' into worktree-agent-a409dce7b88afa5c3 |
| `32621a8` | `9504da5` | Merge ticket 03: CAFA-evaluator cross-check |
| `e0b672f` | `26889d5` | Add submission writer, validator and CLI with frequency-prior predictor (ticket 06) |
| `b6a60c8` | `f39c2f7` | Merge branch 'integration/cafa6-pipeline' into worktree-agent-ab9fd3c6bf18680c3 |
| `0ef9b77` | `f1b24ee` | Merge ticket 06: Submission writer |
| `f83715a` | `6a34552` | Add baseline experiment runner and append-only log (ticket 07) |
| `37a39ec` | `0c24c29` | Ticket 07: baseline report and ticket answer |
| `071174f` | `9dcdc46` | Tickets 10, 12: require real-time training monitoring |
| `2255e51` | `22c8afe` | Merge ticket 07: Baseline end-to-end |
| `66a7b29` | `7134350` | Ticket 11: approximate PK/LK validation by Annotation holdout |
| `d6944f4` | `738bb1d` | Ticket 10: embedding MLP trainer, vocabulary selection, live monitor (WIP) |
| `a3e9b71` | `37f873e` | Ticket 11: PK/LK approximate validation report and ticket answer |
| `d139a02` | `ebd38ad` | Merge ticket 11: Approximate PK/LK validation |
| `35f8759` | `e2e4611` | Ticket 08: Homology transfer with DIAMOND on the Cluster split |
| `8672cfa` | `90e9cd0` | Merge ticket 08: Homology transfer (DIAMOND) |
| `717cde2` | `86600a5` | Ticket 10: CLI --commit alias |
| `66b403c` | `27d1f99` | Ticket 10: embedding MLP experiments report and ticket answer |
| `ded0aef` | `eecec36` | Merge integration/cafa6-pipeline into ticket 10 |
| `018d054` | `0326274` | Merge ticket 10: Embedding MLP and Target vocabulary |
| `e8b2892` | `f27d69f` | Ticket 12: ProtT5 extractor, benchmark CLI and tests |
| `a4c3ff0` | `c99ffe8` | Ticket 12: embedding concatenation helper |
| `7107790` | `7536b03` | Ticket 12: ProtT5 comparison report and ticket answer |
| `f86c4e1` | `fdec1b9` | Merge ticket 12: ProtT5 embedding and comparison |
| `a6a67c3` | `b7838e0` | Ticket 13: Ensemble of Homology transfer and embedding MLPs |
| `e45d5b6` | `51ba2c9` | Merge ticket 13: Ensemble of Homology transfer and embedding MLPs |
| `1e99304` | `13f9cdc` | Ticket 14: Test superset run (ProtT5 embeddings, DIAMOND without self-hits, ensemble submission) and report |
| `1479013` | `183e0f9` | Dashboard: show extraction progress panels |
| `efc7708` | `737ea07` | Merge ticket 14: Test superset run and submission validation |
| `f78944d` | `4920ed1` | Review fixes: shared ASPECTS/AVERAGINGS/FASTA parsing, public baseline helpers, robust diamond/extract, parent-confidence check, glossary wording, ticket checkboxes |
| `4c47896` | `dfa023e` | Merge code-review fixes |
| `ccf62e8` | `6e9f051` | Add Known annotation term, ADR 0002 (drop self-hits), tickets 15-22 from code-review grilling |
| `7cb1acf` | `26a0b1d` | Ticket 15: dedupe FASTA/GROUPS/metric frame, clearer names, Known annotation wording |
| `c432040` | `a47234c` | Ticket 15 review fixes: accession reuses header_token, rename bare train variables, fix ticket answer |
| `3d2a110` | `adf6cff` | Ticket 16: Final score is NaN when a Knowledge group is missing; nk_mean only on Cluster split |
| `095a96c` | `171319f` | Ticket 17: Round Confidence to 3 significant figures, plain decimals, no floor |
| `15507e9` | `040a860` | Ticket 17 review fixes: reject Confidence outside (0, 1] in rounding, derive key packing |
| `bde062c` | `2ca77c0` | Ticket 18: Cross-fitted ensemble weights, side by side with the pooled-OOF reference |
| `6b70d28` | `4033b73` | Ticket 18 review fixes: dedupe selected-config filter, compare mode, optimistic label in doc 13, hedge wording |
| `9187a56` | `5c485fa` | Ticket 19: self-hit experiment on PK-like validation (code and tests) |
| `8401ba6` | `df0730c` | Ticket 19: self-hit PK-like report, ADR 0002 outcome (keep dropping self-hits), ticket resolved |
| `de6db29` | `dafe3ec` | Ticket 20: make submission target and integration smoke test on synthetic proteins |
| `aa4b6b4` | `8c64aad` | Ticket 20 review fixes: drop ART variable, .PHONY, tidy smoke-test imports |
| `1281b37` | `82cd3e5` | Ticket 21: reconcile spec and experiment docs with tickets 15-20 |
| `97d592a` | `f098fb7` | Ticket 22: regenerate Test superset submission with 3 significant figures; set PYTHONPATH in make RUN so make submission runs |
| `9a20394` | `30b4565` | Retro: ruff bug-class lint + pre-commit, CLI import test for make submission, -dirty run commits, opt-in USER_FLAG; fix undefined read_fasta in homology runner |
| `ce2428e` | `e60f26c` | Retro: subagent hand-off criteria, code-review verification, running.md, CODING_STANDARDS.md, Kaggle rules checklist |

Commit mới sau khi viết lại (không có SHA gốc):

- `96b40d6` Add README
- `3bd4b4b` Merge pull request #1 from mizurin95/integration/cafa6-pipeline

Một số bản ghi trong `runs.jsonl` ghi `git_commit` có hậu tố `-wt` hoặc `worktree branch` (chạy khi mã chưa commit); các SHA đó không có trong bảng. Từ nay `current_git_commit()` ghi hậu tố `-dirty`.
