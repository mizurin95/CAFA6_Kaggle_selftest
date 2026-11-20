# CAFA6 – Phân tích dữ liệu (bản tiếng Việt)

Số liệu đo trực tiếp trên các file trong `Data/` bằng [src/eda.py](../../src/eda.py); biểu đồ sinh bởi [src/eda_figures.py](../../src/eda_figures.py) (lưu ở `docs/eda/figures/`). Notebook tương tác: [notebooks/01_data_analysis.ipynb](../../notebooks/01_data_analysis.ipynb).

**Từ viết tắt:** aa = amino acid; GO = Gene Ontology; MF/BP/CC = chức năng phân tử / quá trình sinh học / thành phần tế bào; IA = information accretion (weight của term); PK = partial-knowledge (protein đã có label ở cả 3 aspect).

## Tóm tắt các phát hiện chính

| # | Phát hiện | Hệ quả khi train |
|---|---|---|
| 1 | 9,3% protein train và 6,0% protein test dài hơn 1022 aa | Phải cắt hoặc dùng sliding window khi trích embedding ESM2 |
| 2 | Cả 82.404 protein train đều có trong test superset (36,7% của test) | Phần còn lại, 141.905 protein (63,3%), là protein chưa có label; cần model generalize |
| 3 | Median chỉ 4 term gốc mỗi protein, sau propagation là 31; p99 = 218 | Label phải propagate lên root; 1500 term/protein là đủ rộng |
| 4 | Frequency term long tail: 8.219/16.858 term BP có dưới 5 protein | Không thể học tất cả term; phải chọn vocabulary |
| 5 | 36.775 protein (44,6%) có label đủ 3 aspect (nhóm PK) | Cần dự đoán term *mới* cho protein đã có label, không chỉ chép label cũ |
| 6 | Coverage điểm IA: top 1500 term phủ 98% (CC), 89% (MF), 76% (BP) | BP cần vocabulary lớn nhất (3000+) |
| 7 | 83% protein test thuộc loài đã có trong train, nhưng chỉ 1.381/8.453 loài | Taxonomy hữu ích cho phần lớn protein, vô dụng cho loài hiếm |

---

## 1. Sequence protein

![Độ dài sequence](figures/01_seq_length.png)

**Biểu đồ 1 – Distribution độ dài sequence (histogram, train so với test).**
- *Loại biểu đồ:* histogram chuẩn hóa theo density để so sánh hai tập có kích thước rất khác nhau (82k so với 224k protein). Hình trái dùng trục độ dài tuyến tính, cắt ở 2000 aa; hình phải dùng log10 độ dài để thấy cả long tail tới 35.210 aa.
- *Đường đứt đen:* ngưỡng 1022 aa, window tối đa của ESM2.
- *Cách đọc:* hai distribution đều lệch phải; test (cam) nghiêng về sequence ngắn hơn train (xanh).
- *Số liệu:*

| Percentile | Train (aa) | Test (aa) |
|---|---|---|
| 5 | 108 | 60 |
| 25 | 250 | 181 |
| 50 | 409 | 342 |
| 75 | 630 | 526 |
| 95 | 1318 | 1095 |
| 99 | 2375 | 2036 |
| Tối đa | 35.210 | 35.210 |

- *Kết luận:* median test (342) thấp hơn train (409) và có nhiều sequence rất ngắn hơn (percentile 5 là 60 so với 108). Sequence vượt 1022 aa chiếm 9,29% train và 5,97% test, nên cần chiến lược xử lý sequence dài (cắt đầu/cuối, hoặc mean embedding trên các window).
- *Sequence lạ:* trong 20.000 sequence train đầu tiên có 41 kí tự `U` (selenocysteine) và 6 kí tự `X` (không xác định); không đáng kể nhưng tokenizer phải xử lý được.

## 2. Label GO gốc

![Số term mỗi protein](figures/02_terms_per_protein.png)

**Biểu đồ 2 – Số term gốc mỗi protein theo aspect (histogram chồng).**
- *Loại biểu đồ:* ba histogram chồng lên nhau (MF xanh dương, BP đỏ, CC xanh lá), trục x cắt ở 40 để các giá trị rất lớn không làm méo hình.
- *Cách đọc:* đỉnh nằm ở 1–3 term; đuôi phải dài. BP có đuôi dày nhất.
- *Số liệu:* median 2 term mỗi protein cho cả ba aspect; percentile 95 là 14 (BP), 7 (CC), 6 (MF). Tổng cộng mỗi protein có mean 6,5 term gốc (tối đa 233).
- *Kết luận:* label rất sparse; hầu hết protein chỉ có vài term cụ thể. Đây là bài toán multi-label sparse.

![Frequency term theo hạng](figures/03_term_frequency_rank.png)

**Biểu đồ 3 – Frequency term theo hạng (log-log).**
- *Loại biểu đồ:* đường log-log. Trục x là hạng của term (1 là term phổ biến nhất), trục y là số protein có term đó. Hai đường ngang: gạch chấm ở 5 protein, gạch đứt ở 50 protein.
- *Cách đọc:* đồ thị giảm dốc, gần như đường thẳng trong thang log: distribution kiểu lũy thừa (long tail).
- *Số liệu:*

| Aspect | Số term | Term có < 5 protein | Term có ≥ 50 protein |
|---|---|---|---|
| BP | 16.858 | 8.219 (49%) | 978 |
| CC | 2.651 | 1.098 (41%) | 329 |
| MF | 6.616 | 3.769 (57%) | 278 |

- *Kết luận:* một nửa số term chỉ xuất hiện ở dưới 5 protein, khó học bằng mô hình thống kê; chỉ vài trăm term mỗi aspect có đủ dữ liệu. Với các term hiếm, phương pháp dựa trên homology (DIAMOND/BLAST) thường tốt hơn.

![Số aspect mỗi protein](figures/04_aspects_per_protein.png)

**Biểu đồ 4 – Số aspect có label mỗi protein (cột).**
- *Loại biểu đồ:* bar chart, mỗi cột là một nhóm protein chia theo số aspect (MF/BP/CC) mà protein có label; số ghi trên đầu cột.
- *Số liệu:* 23.332 protein có 1 aspect, 22.297 có 2, 36.775 có cả 3 (44,6%).
- *Kết luận:* cột "3 aspect" chính là nhóm partial-knowledge (PK), một trong ba nhóm được chấm điểm. Với nhóm này, điểm chỉ đến từ các term *mới* sau hạn nộp, nên model cần dự đoán thêm chứ không chỉ lặp lại label đã có.

## 3. GO graph và propagation label

- File `go-basic.obo` có 48.101 term (7.979 là obsolete). Mọi term trong train đều có trong file này; không có term obsolete hay alt id trong label train. Mọi term đã propagate cũng có trong `IA.tsv`.
- GO là đồ thị có hướng không chu trình: nếu protein có một term thì có luôn các term cha (quan hệ `is_a` và `part_of`). Cuộc thi cũng tự propagate dự đoán lên root bằng cách gán cho mỗi term cha điểm cao nhất trong các con.

![Propagation](figures/05_propagation.png)

**Biểu đồ 5 – Số term mỗi protein trước và sau propagation.**
- *Loại biểu đồ:* hai histogram chồng, trục x cắt ở 250. Đường đứt đen là percentile 99 sau propagation (218).
- *Cách đọc:* xanh (gốc) tập trung ở giá trị rất thấp; cam (sau propagation) trải rộng và dịch sang phải.
- *Số liệu:*

| | Gốc | Sau propagation |
|---|---|---|
| Median | 4 | 31 |
| Mean | 6,5 | 43,3 |
| Tối đa | 233 | 764 |
| Percentile 99 | – | 218 |

- *Kết luận:* propagation làm số label tăng khoảng 7 lần. Percentile 99 là 218, nhỏ hơn nhiều so với giới hạn nộp bài 1500 term/protein, nên giới hạn này gần như không bắt buộc phải cắt. Số term sau propagation khác nhau: 29.386 (13.173 term có ≥ 10 protein, 5.274 có ≥ 50, 1.995 có ≥ 200).

## 4. Information accretion (IA)

![IA](figures/06_ia.png)

**Biểu đồ 6 – Distribution IA và quan hệ với frequency term.**
- *Hình trái:* histogram IA của các term có IA > 0 (28.294 term). Median 3,0; tối đa 15,88.
- *Hình phải:* scatter plot (mỗi chấm là một term trong train sau propagation), trục x là số protein có term đó (log), trục y là IA.
- *Cách đọc:* đám mây dốc xuống nhẹ nhưng rất phân tán; hệ số tương quan giữa log frequency và IA chỉ là −0,20.
- *Số liệu khác:* 11.828 term có IA = 0 (gồm cả ba root), nên chúng không ảnh hưởng điểm số.
- *Kết luận:* term hiếm có xu hướng IA cao hơn nhưng không chắc chắn. Có term phổ biến mà IA vẫn cao và term hiếm mà IA thấp. Vì vậy không thể chọn vocabulary chỉ theo frequency; cần xét theo điểm IA thực.

![Coverage top-K](figures/07_ia_coverage_topk.png)

**Biểu đồ 7 – Coverage điểm IA khi chỉ giữ K term phổ biến nhất.**
- *Loại biểu đồ:* đường cumulative, trục x là K (log), trục y là tỉ lệ tổng điểm IA (tổng IA của mọi cặp protein–term) nằm trong K term phổ biến nhất của aspect đó. Đường chấm dọc đánh dấu K = 1500.
- *Cách đọc:* đường càng lên nhanh thì chỉ cần ít term để phủ phần lớn điểm. CC lên nhanh nhất, BP chậm nhất.
- *Số liệu:*

| Aspect | Top 500 | Top 1000 | Top 1500 | Top 3000 | Top 5000 | Số term |
|---|---|---|---|---|---|---|
| CC | 90,0% | 95,3% | 97,7% | 100% | 100% | 2.834 |
| MF | 76,6% | 85,1% | 89,3% | 95,2% | 98,6% | 6.955 |
| BP | 58,2% | 69,9% | 75,9% | 85,7% | 91,7% | 19.597 |

- *Kết luận:* CC chỉ cần 1000–1500 term; MF khoảng 1500–3000; BP cần từ 3000 trở lên, và nếu chỉ giữ 1500 term BP thì mất khoảng 24% điểm tối đa. Đây là cơ sở để chọn kích thước đầu ra của mô hình cho từng aspect.

## 5. Taxonomy

![Taxonomy](figures/08_taxonomy.png)

**Biểu đồ 8 – Distribution loài.**
- *Hình trái:* horizontal bar chart, 15 loài có nhiều protein nhất trong train. Chiếm hàng đầu: Homo sapiens (17.162), Mus musculus (12.508), Arabidopsis thaliana (11.863).
- *Hình phải:* so sánh loài của test với train, hai nhóm "loài đã có trong train" và "loài chưa có trong train". Cột xanh là số loài, cột cam là số protein test.
- *Số liệu:* train có 1.381 loài; 10 loài lớn nhất chiếm 81,7% protein train và 15 loài lớn nhất chiếm 88,1%. Test có 8.453 loài, trong đó chỉ 1.381 loài (16,3%) có trong train, nhưng các loài này chứa 185.798 protein test (82,8%). 7.072 loài còn lại chỉ có 38.511 protein (17,2%).
- *Kết luận:* phần lớn protein test thuộc loài đã biết nên taxonomy là một feature có giá trị, nhưng nhiều loài (84%) lại hoàn toàn mới, nên model không được phụ thuộc quá nhiều vào loài. 41,6% protein test thuộc 10 loài lớn nhất của test.

## 6. sample_submission.tsv

File mẫu có 10.000 protein khác nhau, tất cả thuộc test superset. Đây chỉ là mẫu định dạng; bài nộp thật cần dự đoán cho toàn bộ 224.309 protein.

## 7. Kết luận cho kế hoạch train

1. **Embedding:** cắt hoặc dùng sliding window cho sequence > 1022 aa (khoảng 6–9% protein).
2. **Vocabulary:** CC ~1000–1500 term, MF ~1500–3000, BP ≥ 3000 (dựa vào biểu đồ 7).
3. **Label:** propagate lên root khi train và khi dự đoán (cha ≥ con).
4. **Validation:** cluster split sequence similarity (ví dụ MMseqs2) chứ không ngẫu nhiên, vì 63% test là protein chưa có trong train và 84% số loài là mới.
5. **Term hiếm:** kết hợp tìm kiếm tương đồng (DIAMOND/BLAST) với model embedding, vì một nửa số term có dưới 5 protein.
6. **PK:** model phải dự đoán term mới cho protein đã có label (44,6% protein train); chỉ chép label cũ không tăng điểm.
7. **Metric nội bộ:** F-max có weight IA, mean theo aspect rồi theo nhóm NK/LK/PK, như đã xác nhận ở mục 10 của [báo cáo nghiên cứu](../research/cafa6-competition-research.md).
