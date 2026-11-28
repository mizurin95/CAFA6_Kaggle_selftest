# 15: Dọn trùng lặp và thuật ngữ

**What to build:** Refactor thuần túy, không đổi hành vi: loại bỏ các điểm trùng lặp và lệch thuật ngữ mà code review (so với `main`) chỉ ra, để các ticket sau làm việc trên một nền gọn. Dùng đúng từ vựng trong `GLOSSARY.md`.

**Blocked by:** None (can start immediately)

**Status:** resolved

- [x] Một parser FASTA dùng chung thay cho các bản riêng ở embeddings, homology và cluster split; parser vẫn đáp ứng yêu cầu riêng của từng module (ví dụ cách lấy ID, thứ tự, lọc)
- [x] Một định nghĩa duy nhất cho `GROUPS` (cùng chỗ với `ASPECTS`/`AVERAGINGS`), mọi nơi khác import
- [x] Một helper `to_metric_frame` là nơi duy nhất đổi `confidence`→`score` (định dạng cafaeval) và áp Prediction propagation + giới hạn term; baseline, training, ensemble và homology dùng lại; ngoài ranh giới này code dùng `confidence`
- [x] Đổi tên các tên khó hiểu (`a` cho Aspect/args, `pp`, `finalize`, biến cục bộ `score` trùng tên cột) và biến `train` trần ở training/pkvalidation; dùng "Known annotation" thay "known terms" trong `pkvalidation`
- [x] Không dùng Enum cho nhóm/Aspect/averaging (quyết định ở phiên grill)
- [x] Toàn bộ test hiện có vẫn xanh (`make test`), không có thay đổi số liệu trong các báo cáo

## Answer

- FASTA: `cafa6.data.fasta` is the only parser (`iter_fasta(path, key=accession)`, `header_token`, `read_fasta`, `read_fasta_dict`); embeddings re-exports `read_fasta`, homology's copy and cluster split's `_read_ids` are gone (cluster split keeps whole `sp|ACC|NAME` ids via `key=header_token`).
- `GROUPS` now lives in `cafa6.metric` beside `AVERAGINGS`; pkvalidation imports it.
- `cafa6.postprocess.to_metric_frame` (propagation + cap + rounding + `confidence`->`score`) and `confidence_to_score` are the only rename sites; baseline `predict_fold` and `training.scoring` call `to_metric_frame`; homology, pkvalidation and ensemble post-processing reach it through `predict_fold`; ensemble `aspect_fmax` (raw blend, no propagation) uses only `confidence_to_score`. The metric's own input stays `score` (cafaeval format).
- Renames: `a` -> `args`/`aspect`/`agg`, `finalize` -> `build_record` (writer `_finalize` -> `_round_and_drop_zero`), `pp` -> `post_cfg`, local `score` -> `fmax_of`, bare `train` -> `train_labels`/`train_idx`; "Known annotation" in pkvalidation. No Enums.
- `make test`: 236 passed (was 219 + earlier tickets; new tests for `header_token`/readers and `to_metric_frame`). No numbers changed.
