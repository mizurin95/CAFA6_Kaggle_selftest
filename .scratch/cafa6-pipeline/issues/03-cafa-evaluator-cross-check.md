# 03: Đối chiếu với CAFA-evaluator

**What to build:** Số liệu của Metric evaluator trùng với CAFA-evaluator trên cùng dữ liệu, với phiên bản tham chiếu được cố định.

**Blocked by:** 02

**Status:** resolved

- [x] Pin commit SHA của CAFA-evaluator dùng làm tham chiếu và ghi lại
- [x] Kiểm tra phiên bản đó có hỗ trợ PK hay không và xử lý known annotations ra sao; ghi lại khác biệt so với bản chuẩn
- [x] Trên cùng dự đoán và nhãn, Weighted F-max từng Aspect khớp trong sai số số học đã nêu rõ
- [x] Mọi chênh lệch còn lại được giải thích và ghi vào tài liệu

## Answer

- Pinned reference: BioComputingUP/CAFA-evaluator commit `d09ba823b15d4e8a57cd1311c73e5fec3ef1c035` (cafaeval 1.3.0, 2026-01-19); source cached in `artifacts/cafaeval/<sha>/src`.
- PK: this version has NO PK / known-annotation support (one ground-truth file, known terms scored like any other). The test harness removes known terms on cafaeval's own matrices to emulate NK/LK/PK.
- Differences (full table in `docs/research/cafaeval-cross-check.md`): no known removal (emulated); grid 0.01..0.99 vs ours 0.01..1.00 (pass `thresholds=np.arange(0.01,1,0.01)`) plus a float quirk in arange; macro (`f_w`) vs micro (`f_micro_w`) (new option `averaging="micro"`); zero-IA-only proteins count in cafaeval's recall denominator; alt_ids mapped by cafaeval only; empty groups raise upstream, NaN here.
- Agreement: on real `go-basic.obo` + `IA.tsv` and on a synthetic ontology, all 9 (group, Aspect) cells match for macro and micro within 1e-9 (observed max |diff| 1.1e-16); stock `cafa_eval` matches on NK.
- Test: `make test ARGS="tests/crosscheck -q"`.
