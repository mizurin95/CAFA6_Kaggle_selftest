# CAFA6 Protein Function Prediction

Ngôn ngữ chung cho dự án tham gia cuộc thi Kaggle CAFA 6: dự đoán chức năng protein dưới dạng GO term từ chuỗi amino acid. Tên thuật ngữ giữ tiếng Anh; định nghĩa bằng tiếng Việt.

## Language

### Gene Ontology

**Ontology**:
Toàn bộ Gene Ontology (GO), một đồ thị có hướng không chu trình gồm các GO term.
_Avoid_: GO tree

**GO term**:
Một nút trong Ontology, mô tả một chức năng ở mức trừu tượng nhất định.
_Avoid_: class, function label

**Aspect**:
Một trong ba nhánh của Ontology, ký hiệu MF (molecular function), BP (biological process), CC (cellular component). Mỗi GO term thuộc đúng một Aspect.
_Avoid_: subontology, namespace, BPO/CCO/MFO (trừ khi trích dẫn tài liệu chính thức hoặc tên field trong dữ liệu/API)

### Annotation và label

**Annotation**:
Cặp (protein, GO term) trong `train_terms.tsv`, có bằng chứng thuộc các evidence code mà CAFA 6 chấp nhận (experimental/high-throughput, TAS, IC).
_Avoid_: ground truth, nhãn

**Known annotation**:
Annotation của một protein đã tồn tại trước thời điểm đánh giá. Dùng để xác định Knowledge group và bị loại khỏi cả truth lẫn dự đoán của protein đó khi chấm điểm. Hai bản CAFA-evaluator (chuẩn và hỗ trợ PK) xử lý Known annotation khác nhau.
_Avoid_: known terms, known annotations (chữ thường, không có định nghĩa riêng)

**Label set**:
Tập GO term của một protein sau khi Label propagation lên các ancestor hợp lệ; dùng làm training target.
_Avoid_: ground truth (trong ngữ cảnh training), nhãn

**Target vocabulary**:
Tập K GO term mà model trực tiếp dự đoán, chọn riêng cho từng Aspect. Có thể nhỏ hơn tập GO term xuất hiện sau Prediction propagation.
_Avoid_: label space, class set, output terms

**Propagation**:
Đẩy GO term lên mọi ancestor hợp lệ trong Ontology, chỉ theo các quan hệ hợp lệ như `is_a` và `part_of`, không mặc định mọi edge.
_Avoid_: lan truyền, true-path expansion, ancestor expansion (khi đặt tên bước xử lý)

**Label propagation**:
Propagation áp dụng lên Annotation để tạo Label set.

**Prediction propagation**:
Propagation áp dụng lên dự đoán: Confidence của một ancestor bằng giá trị lớn nhất giữa Confidence của chính nó và Confidence của các descendant hợp lệ.

### Các tập protein

**Train set**:
Tập protein có Annotation, dùng để huấn luyện (`train_sequences.fasta`).
_Avoid_: "train" đứng một mình khi nói về các tập khác

**Test superset**:
Toàn bộ protein cần dự đoán trong `testsuperset.fasta`. Có thể giao với Train set.
_Avoid_: "test" đứng một mình

**Test set**:
Tập con của Test superset đủ điều kiện đánh giá nhờ có Annotation mới sau deadline nộp bài; xác định riêng cho từng Aspect và chỉ biết sau khi thi.
_Avoid_: "test" đứng một mình, private set

**Leaderboard set**:
Tập protein nhỏ do UniProt cung cấp, dùng để tính leaderboard và không thuộc Test set của đánh giá cuối.
_Avoid_: public set

**Knowledge group**:
Nhóm chấm điểm theo kiến thức trước deadline của protein, tính trên Aspect đang đánh giá và chỉ áp dụng khi protein có Annotation mới hợp lệ sau deadline ở Aspect đó. NK (No-Knowledge): chưa có Annotation ở cả ba Aspect. LK (Limited-Knowledge): đã có Annotation ở ít nhất một Aspect khác nhưng chưa có ở Aspect đang đánh giá. PK (Partial-Knowledge): đã có Annotation ở cả ba Aspect.
_Avoid_: knowledge type, regime, mode

### Dự đoán và chấm điểm

**Confidence**:
Giá trị trong (0, 1] gán cho một dự đoán (protein, GO term) trong submission.
_Avoid_: probability, prediction score

**Weighted F-max**:
Metric chấm điểm cho một Aspect trong một Knowledge group: giá trị F1 lớn nhất theo ngưỡng Confidence, tính từ precision và recall có trọng số IA.

**Information accretion (IA)**:
Trọng số thông tin bổ sung của một GO term so với parent, lưu trong `IA.tsv` và dùng để tính Weighted F-max. Root term có IA = 0; term cụ thể hơn thường có IA cao hơn.
_Avoid_: information content, weight, ic(f) (khi đặt tên thuật ngữ nội bộ)

**Final score**:
Điểm tổng hợp từ các Weighted F-max theo quy tắc CAFA 6: trung bình ba Aspect cho mỗi Knowledge group, rồi trung bình ba Knowledge group. Là NaN nếu bất kỳ Knowledge group nào không có protein nào (không bỏ qua nhóm thiếu); quy ước nội bộ, chưa xác nhận với evaluator chính thức. Validation trên Cluster split chỉ có NK nên chỉ báo `nk_mean`, không báo Final score.
_Avoid_: score (đứng một mình)

### Phương pháp và validation

**Homology transfer**:
Dự đoán GO term cho một protein bằng cách chuyển hoặc tổng hợp Label set từ các protein trong Train set có sequence tương đồng (DIAMOND/BLAST); Confidence tính từ mức tương đồng.
_Avoid_: BLAST baseline, nearest-neighbor (kNN vẫn dùng khi mô tả thuật toán cụ thể)

**Cluster split**:
Cách chia Train set thành các fold theo cụm sequence similarity (ví dụ MMseqs2), sao cho protein cùng cụm luôn nằm trong cùng fold, nhằm giảm sequence similarity leakage. Không bảo đảm loại bỏ hoàn toàn leakage.
_Avoid_: random split, stratified split (khi nói về cách chia chống leakage)
