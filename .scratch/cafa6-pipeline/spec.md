Status: ready-for-agent

# Spec: Pipeline dự đoán chức năng protein cho CAFA 6

Thuật ngữ theo `GLOSSARY.md`; quyết định validation theo ADR 0001 (Cluster split). Tên thuật ngữ giữ tiếng Anh, phần diễn giải bằng tiếng Việt.

## Problem Statement

Tôi tham gia CAFA 6 và muốn chạy hoàn toàn trên máy cá nhân (Docker, GPU RTX 2070 8 GB, 11 GB RAM). Hiện tôi chỉ có dữ liệu thô và phân tích EDA. Tôi chưa có cách đo điểm nội bộ tin cậy, chưa có pipeline tạo submission đúng định dạng, và không biết cách nào (Homology transfer, embedding + MLP, ensemble) thực sự cho điểm cao. Nếu validation bị leakage thì mọi kết luận đều sai mà tôi không biết.

## Solution

Một pipeline chạy trong container `cafa6`, gồm:
- hàm đo Weighted F-max và Final score đã đối chiếu với CAFA-evaluator;
- Cluster split làm validation chính, kèm validation bổ sung (gần đúng) cho nhóm PK;
- hai nguồn dự đoán, Homology transfer và model dựa trên embedding, rồi ensemble;
- bước hậu xử lý và ghi file submission hợp lệ.

Mỗi bước chạy lặp lại được (deterministic) và được kiểm tra bằng hai acceptance test ở hai seam, cộng các kiểm thử nhỏ cho những bất biến quan trọng.

## User Stories

1. Là người tham gia thi, tôi muốn một lệnh duy nhất tạo file submission từ dữ liệu trong `Data/`, để không phải ghép tay từng bước.
2. Là người tham gia thi, tôi muốn đo Weighted F-max cho từng Aspect trên validation, để biết model mạnh yếu ở đâu.
3. Là người tham gia thi, tôi muốn đo Weighted F-max cho từng Knowledge group và tính Final score, để so sánh với cách cuộc thi chấm.
4. Là người tham gia thi, tôi muốn số từ hàm đo của mình trùng với CAFA-evaluator trên cùng dữ liệu, để tin vào điểm nội bộ.
5. Là người tham gia thi, tôi muốn biết rõ phiên bản CAFA-evaluator dùng làm tham chiếu (bản chuẩn hay bản hỗ trợ PK), để không so sánh nhầm.
6. Là người tham gia thi, tôi muốn phân biệt rõ validation score nội bộ với official score, để không kỳ vọng sai về leaderboard cuối.
7. Là người tham gia thi, tôi muốn hàm đo xử lý được nhóm đánh giá rỗng (không có protein nào) mà không lỗi hay chia cho 0, để chạy được trên mọi lát cắt.
8. Là người tham gia thi, tôi muốn cách tính IA, ngưỡng Confidence và quy tắc xử lý precision khi không có dự đoán nào vượt ngưỡng được tài liệu hóa rõ, để kết quả tái lập được.
9. Là người tham gia thi, tôi muốn chia Train set bằng Cluster split theo sequence similarity, để validation không bị leakage từ homolog.
10. Là người tham gia thi, tôi muốn một kiểm tra tự động xác nhận không có protein cùng cụm nằm ở hai fold khác nhau, để phát hiện leakage do lỗi chia.
11. Là người tham gia thi, tôi muốn có validation bổ sung cho trường hợp protein đã có trong Train set nhận thêm Annotation mới (nhóm PK), để không chỉ tối ưu cho sequence mới.
12. Là người tham gia thi, tôi muốn validation bổ sung đó được ghi rõ là gần đúng, không phải official PK score, để không hiểu sai kết quả.
13. Là người tham gia thi, tôi muốn trích embedding từ ESM2 và ProtT5 theo batch, để chạy được trên GPU 8 GB.
14. Là người tham gia thi, tôi muốn embedding được cache ra đĩa và tái sử dụng, để không phải tính lại 224.309 sequence.
15. Là người tham gia thi, tôi muốn chuỗi dài hơn cửa sổ của model được xử lý có chủ đích (cắt hoặc sliding window), để không mất thông tin âm thầm.
16. Là người tham gia thi, tôi muốn pipeline kiểm soát RAM và VRAM (batch size tự giảm hoặc báo lỗi rõ ràng), để không bị tràn bộ nhớ giữa chừng.
17. Là người tham gia thi, tôi muốn Homology transfer bằng DIAMOND cho mỗi protein trong Test superset, để có nguồn dự đoán mạnh cho term hiếm.
18. Là người tham gia thi, tôi muốn Confidence của Homology transfer tính từ mức tương đồng, để các hit tốt có trọng số cao hơn.
19. Là người tham gia thi, tôi muốn khi đánh giá Homology transfer trên validation thì chỉ dùng protein ở các fold khác làm database, để không tự tra chính nó.
20. Là người tham gia thi, tôi muốn một model embedding + MLP riêng cho từng Aspect, để mỗi Aspect có Target vocabulary phù hợp.
21. Là người tham gia thi, tôi muốn chọn Target vocabulary theo độ phủ điểm IA, để cân bằng độ phủ và số đầu ra.
22. Là người tham gia thi, tôi muốn train bằng Label set đã Label propagation, để model học cấu trúc phân cấp.
23. Là người tham gia thi, tôi muốn ensemble nhiều nguồn dự đoán với trọng số chọn trên validation, để điểm cao hơn từng nguồn riêng lẻ.
24. Là người tham gia thi, tôi muốn Prediction propagation (cha lấy Confidence lớn nhất của các con) sau ensemble, để dự đoán nhất quán với GO graph.
25. Là người tham gia thi, tôi muốn kiểm tra giới hạn 1.500 term mỗi protein sau Prediction propagation, không chỉ trước đó, để file không vượt giới hạn của cuộc thi.
26. Là người tham gia thi, tôi muốn một chính sách rõ ràng khi giới hạn số term làm mất ancestor (giữ ancestor của term đã chọn, hoặc loại cả nhánh), để submission không tự mâu thuẫn.
27. Là người tham gia thi, tôi muốn file submission không có header, tab-separated, không có cặp (protein, GO term) trùng lặp, không có NaN hay Inf, để cuộc thi không loại dòng nào.
28. Là người tham gia thi, tôi muốn Confidence nằm trong (0, 1] với tối đa 3 chữ số có nghĩa và không có dòng 0, để đúng quy định.
29. Là người tham gia thi, tôi muốn mọi protein trong submission thuộc Test superset và mọi GO term hợp lệ trong GO 2025-06-01, để không có dòng vô nghĩa.
30. Là người tham gia thi, tôi muốn chạy lại với cùng seed và cấu hình ra cùng file, để so sánh thử nghiệm công bằng.
31. Là người tham gia thi, tôi muốn các kiểm thử nhỏ cho Cluster split, Homology transfer và propagation, để bắt lỗi mà hai acceptance test không thấy (ví dụ leakage vẫn tạo submission hợp lệ).
32. Là người tham gia thi, tôi muốn toàn bộ chạy trong một Docker image có sẵn DIAMOND, MMseqs2 và dependency cố định, để môi trường tái lập được.
33. Là người tham gia thi, tôi muốn kết quả mỗi thử nghiệm (cấu hình, Weighted F-max theo Aspect, Knowledge group) được lưu lại, để so sánh các lần chạy.
34. Là người tham gia thi, tôi muốn ba quyết định còn mở (chọn embedding, kích thước Target vocabulary, phương pháp validation cho PK) được ghi nhận kèm kết quả thử nghiệm, để chốt sau bằng số liệu.

## Implementation Decisions

**Phạm vi module (mức khái niệm, không gắn đường dẫn):**
- **Metric evaluator:** nhận dự đoán, Label set thật, IA và GO graph; trả về Weighted F-max cho từng Aspect × Knowledge group và Final score.
- **Cluster split builder:** gom protein thành cụm sequence similarity rồi gán fold sao cho cùng cụm cùng fold.
- **Embedding extractor:** trích và cache embedding theo batch cho ESM2 và ProtT5.
- **Homology transfer predictor:** chạy DIAMOND và biến hit thành dự đoán GO term.
- **Embedding-based predictor:** MLP riêng cho từng Aspect trên Target vocabulary của Aspect đó.
- **Ensembler:** kết hợp các nguồn dự đoán.
- **Post-processor:** Prediction propagation, áp giới hạn 1.500 term, chuẩn hóa Confidence.
- **Submission writer:** ghi file đúng định dạng của cuộc thi.

**Metric seam (acceptance test mức cao nhất):**
- Tính Weighted F-max theo Jiang et al. 2016 ("full evaluation mode"), mỗi Aspect × Knowledge group, rồi trung bình ba Aspect, rồi trung bình ba Knowledge group.
- Đối chiếu với CAFA-evaluator trên cùng dữ liệu. Phiên bản tham chiếu (bản chuẩn hay bản hỗ trợ PK) phải ghi rõ vì hai bản xử lý known annotations khác nhau.
- NK/LK/PK cần Annotation trước và sau thời điểm đánh giá, nên không thể xác định đúng chỉ từ Label set của một thời điểm. Do đó **validation score nội bộ không phải official score**: tài liệu và log phải gọi tên riêng và nói rõ sự khác biệt.
- Phải định nghĩa: cách tính IA, lưới ngưỡng Confidence, quy tắc precision khi không có dự đoán vượt ngưỡng (theo Jiang 2016: chỉ tính trên protein có ít nhất một dự đoán), và kết quả cho nhóm đánh giá rỗng (rõ ràng, không lỗi).
- Quy ước nhóm rỗng (ticket 16, **nội bộ, chưa xác nhận với evaluator chính thức**): nhóm có protein nhưng không có dự đoán nào cho fmax = 0.0; nhóm (Knowledge group × Aspect) không có protein cho NaN; trung bình Aspect trong một Knowledge group chỉ lấy các Aspect có protein; Final score là NaN nếu bất kỳ Knowledge group nào không có protein (không bỏ qua nhóm thiếu), kèm `missing_groups`/`final_reason`. Báo cáo trên Cluster split chỉ trình bày `nk_mean`. Việc đối chiếu quy tắc nhóm rỗng với CAFA-evaluator đã ghim: bản đó không có Knowledge group hay Final score nên không quyết định được; chưa kiểm chứng (xem `docs/research/cafaeval-cross-check.md`, D9).

**Pipeline seam (acceptance test thứ hai):**
- Một lệnh nhận thư mục dữ liệu và cấu hình, tạo file submission. Kiểm thử trên bộ dữ liệu giả rất nhỏ.
- Điều kiện của file: không header, tab-separated, không NaN/Inf, không cặp (protein, GO term) trùng lặp, Confidence trong (0, 1] tối đa 3 chữ số có nghĩa, chỉ protein thuộc Test superset, chỉ GO term hợp lệ, tối đa 1.500 term mỗi protein đo **sau** Prediction propagation.
- Khi giới hạn 1.500 làm mất ancestor: ancestor của mọi term được giữ phải được giữ theo (hoặc loại cả nhánh); chính sách cụ thể phải là một quyết định có tên, được kiểm thử, không phải hành vi ngẫu nhiên.
- Deterministic: cùng seed và cấu hình cho cùng file.

**Quyết định kỹ thuật:**
- Validation chính là Cluster split (ADR 0001). Validation bổ sung cho PK chỉ là xấp xỉ, ghi rõ không phải official PK score nếu không có dữ liệu Annotation theo thời gian.
- Label set luôn được Label propagation theo GO 2025-06-01 (quan hệ `is_a` và `part_of`) trước khi train; dự đoán luôn được Prediction propagation.
- Embedding dùng model protein language frozen, không fine-tune. Cần batch, cache và kiểm soát RAM/VRAM cho GPU 8 GB; sequence vượt cửa sổ model được xử lý có chủ đích (cắt hoặc sliding window).
- DIAMOND, MMseqs2, trọng số model và mọi dependency được quản lý trong Docker image (image hiện đã có DIAMOND và MMseqs2).
- Target vocabulary được chọn riêng cho từng Aspect, dựa trên độ phủ điểm IA (EDA: CC khoảng 1.000–1.500 term, MF 1.500–3.000, BP 3.000 trở lên là điểm xuất phát).

**Quyết định còn mở (chờ thử nghiệm, chưa ADR):**
1. Chọn embedding nào (ESM2, ProtT5, Ankh hay kết hợp).
2. Kích thước Target vocabulary cho từng Aspect.
3. Phương pháp cụ thể cho validation PK.

## Testing Decisions

- **Test tốt** chỉ kiểm tra hành vi bên ngoài (đầu ra cho đầu vào cho trước), không kiểm tra chi tiết cài đặt như model hay thư viện nào được dùng.
- **Hai acceptance test cấp cao nhất:** Metric seam (ca nhỏ tính tay, đối chiếu CAFA-evaluator) và Pipeline seam (bộ dữ liệu giả nhỏ, kiểm tra các điều kiện của file ở trên).
- **Kiểm thử nhỏ cho bất biến quan trọng, không thêm seam cấp cao:**
  - Cluster split: không protein nào cùng cụm nằm ở hai fold khác nhau (hai acceptance test không bắt được leakage vì submission vẫn hợp lệ và điểm vẫn cao).
  - Homology transfer: khi đánh giá không dùng protein cùng fold làm database.
  - Propagation: cha ≥ con sau Prediction propagation; Label propagation chỉ đi theo quan hệ hợp lệ.
  - Chính sách giữ ancestor khi cắt 1.500 term.
- **Môi trường chạy:** trong container `cafa6` (máy host chưa có pandas). Dùng pytest.
- **Prior art:** chưa có test nào trong repo; đây là bộ test đầu tiên.

## Đối chiếu sau tickets 15-20 (ticket 21)

Phần này ghi những gì đã làm so với spec ban đầu; không thay đổi acceptance criteria ở trên.

**Đáp ứng user story**
- US1 (một lệnh tạo submission từ `Data/`) được đáp ứng bằng `make submission` (ticket 20): chạy tuần tự Cluster split, trích embedding ProtT5, DIAMOND, MLP out-of-fold, `fit_final`, trọng số, DIAMOND Test superset rồi `python -m cafa6.submission --predictor ...` (tự chạy `validate_submission`). Không có module orchestrator mới. Integration smoke test (`tests/integration/test_pipeline_smoke.py`) chạy pipeline thật trên khoảng 50 protein synthetic với embedding giả, DIAMOND thật và MLP thật; việc trích embedding ProtT5 thật KHÔNG thuộc smoke test (có test extractor riêng). Target chưa chạy trên `Data/` thật (thuộc ticket 22).

**Tính năng ngoài acceptance criteria chính nhưng được giữ** (không phải yêu cầu của spec, có thể bỏ mà không vi phạm spec):
- Averaging `micro` bên cạnh `macro` (chính theo Jiang 2016); `micro` dùng để đối chiếu với cafaeval (`f_micro_w`). Chỉ so macro với macro, micro với micro.
- Ablation ancestor policy ở nhiều cap (ticket 07: 1.500, 300, 40, 15 và prior 3.500 term; ticket 13, fold 0: 1.500, 300, 100, 50). Với prior (ticket 07) hai policy `keep_ancestors` và `drop_branch` cho điểm giống hệt từng chữ số, nên dữ liệu không phân biệt được chúng; mặc định `keep_ancestors` được giữ vì bảo đảm lý thuyết (không có term mồ côi), không phải vì thắng số liệu. Với ensemble (ticket 13) chênh lệch không quá 0,0008 và không nhất quán dấu, vẫn giữ `keep_ancestors`.
- Biến thể `concat` (nối embedding ESM2 + ProtT5; ticket 12, 13): chỉ thêm khoảng 0,001 so với ProtT5 riêng, không dùng cho submission.
- Makefile an toàn với git worktree (`MAIN` lấy từ `git rev-parse --git-common-dir`, `Data/` và `artifacts/` untracked nằm ở checkout chính và được mount chung).
- PK check của ticket 13 (PK-like và LK-like, mô phỏng gần đúng của ticket 11) **chỉ là báo cáo**: trọng số ensemble được chọn trên NK và không được điều chỉnh bằng điểm PK-like/LK-like.

**Trọng số ensemble** (ticket 13, 14, 18): có hai quy trình khác nhau. Điểm báo ở ticket 13 dùng trọng số chọn trên fold selector `(k+1) mod 5` (3.000 protein) áp cho fold `k`. Trọng số triển khai cho ticket 14 (`artifacts/ensemble/weights_*.json`) chọn trên 5.000 protein OOF gộp (1.000 mỗi fold), chồng lên các fold được chấm nên không dùng để báo điểm. Ticket 18 báo thêm điểm với cross-fitted weights (nk_mean macro khác tham chiếu không quá 0,0003; micro -0,0001 đến +0,0005); đây chỉ giảm selection bias, chưa phải nested validation độc lập. Mọi điểm đó là validation nội bộ kiểu NK trên Cluster split, không phải official score.

**Quy ước nội bộ** (chưa xác nhận với evaluator chính thức):
- Ticket 16: quy ước Final score và nhóm rỗng như mô tả ở mục Metric seam (Final score NaN nếu thiếu Knowledge group; fmax 0.0 cho nhóm có protein mà không có dự đoán; NaN cho nhóm không có protein).
- Ticket 17: Confidence làm tròn 3 chữ số có nghĩa (không phải 3 chữ số thập phân), ghi dạng thập phân thường (`0.000123`, không `1.23e-04`), không đặt sàn Confidence, không có giá trị 0; làm tròn chạy sau Prediction propagation và đơn điệu nên parent >= child còn nguyên. Điểm validation của ticket 10-13 dùng làm tròn 3 chữ số thập phân cũ, nên không so sánh tuyệt đối với điểm chạy lại.

**Đã xác minh một phần (2026-11-30, `docs/research/kaggle-rules.md`):**
- Giới hạn kích thước file: giới hạn mặc định của Kaggle là 20 GB (Kaggle Staff); file Test superset 2,84 GiB (ticket 22) nằm dưới mức đó. Quy định riêng của CAFA 6 chưa xác lập được.
- Evaluator chính thức: Competition Host xác nhận CAFA-evaluator-PK, có tham số `-known` để loại Known annotation; cấu hình của lần chấm thật chưa được kiểm tra độc lập. ADR 0002 phụ thuộc vào điều này.

**ADR 0002 (loại self-hit)** sau ticket 19: vẫn `accepted`, quyết định loại self-hit được giữ nguyên. Thử nghiệm trên validation PK-like gần đúng (chỉ Homology transfer, chưa thử ensemble) cho thấy khi loại Known annotation khỏi điểm thì giữ self-hit không tăng điểm (`bitscore_vote` giảm 0,006-0,017 macro), còn khi không loại Known thì giữ self-hit tăng rất mạnh; vì vậy quyết định phụ thuộc vào điều chưa kiểm chứng ở trên. Xem `docs/experiments/19-self-hit-pk.md`.

**Quyết định còn mở** (đã có số liệu, xem tài liệu thí nghiệm): chọn embedding (ticket 12, 13: ProtT5 trước; submission ticket 14 dùng `Homology + MLP(ProtT5)`); kích thước Target vocabulary (ticket 10; ensemble dùng K MF 3.000 / BP 3.000 / CC 1.500); phương pháp validation PK (ticket 11: Annotation holdout gần đúng).

## Out of Scope

- Dự đoán `Text` (không chấm trong lúc thi, không có giải).
- Fine-tune pLM (không vừa GPU 8 GB).
- Dữ liệu ngoài như GOA hoặc annotation không thực nghiệm.
- Kiểm tra Rules, Timeline, team size, số lần nộp bài (chạy cá nhân).
- Tối ưu để đạt official PK score; chỉ có validation gần đúng.

## Further Notes

- CAFA-evaluator chuẩn và bản hỗ trợ PK khác nhau ở cách xử lý known annotations; chọn một bản tham chiếu và ghi lại phiên bản đó trước khi viết test metric.
- Nghiên cứu cho thấy giải pháp CAFA 6 hạng 11 (0.42114) dùng ensemble nhiều predictor (MLP trên ESM2-3B/ProtT5, Py-Boost, kNN kiểu BLAST, prior, annotation không thực nghiệm) cùng bước xếp hạng; chỉ là tham khảo, không phải yêu cầu.
- Tài liệu liên quan: `docs/research/cafa6-competition-research.md`, `docs/eda/data-analysis.vi.md`, ADR 0001.
