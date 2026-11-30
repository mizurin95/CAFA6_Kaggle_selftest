# CAFA 6: dự đoán chức năng protein

Pipeline cho cuộc thi Kaggle [CAFA 6](https://www.kaggle.com/competitions/cafa-6-protein-function-prediction): dự đoán GO term cho protein từ chuỗi amino acid. Chạy hoàn toàn trong Docker trên một máy cá nhân (GPU 8 GB VRAM, 11 GB RAM).

> **Lưu ý về điểm số.** Mọi con số trong repo là *validation nội bộ* (kiểu NK trên Cluster split, hoặc PK-like gần đúng), **không phải official score** của CAFA 6. Dự án chưa nộp bài lên Kaggle.

## Pipeline

```text
Cluster split (MMseqs2) ──► validation nội bộ (Weighted F-max, đã đối chiếu CAFA-evaluator)

Homology transfer (DIAMOND) ─┐
                             ├─► Ensemble ─► Prediction propagation + giới hạn 1.500 term
Embedding ProtT5 ─► MLP ─────┘                 ─► submission.tsv ─► validate_submission
```

- **Homology transfer:** chuyển Label set từ protein tương đồng trong Train set (DIAMOND).
- **Embedding MLP:** embedding ProtT5 (`Rostlab/prot_t5_xl_half_uniref50-enc`) đưa vào MLP trên Target vocabulary từng Aspect.
- **Ensemble:** trộn hai nguồn theo trọng số từng Aspect.
- **Self-hit:** trên Test superset, mỗi protein đã có trong Train set bị loại hit với chính nó ([ADR 0002](docs/adr/0002-drop-self-hits-on-test-superset.md)).

Kết quả nội bộ trên Cluster split (`nk_mean` macro): Homology + ProtT5 MLP đạt 0,557; MLP đơn lẻ đạt 0,547. Chi tiết và giới hạn: [docs/experiments/](docs/experiments/).

## Chạy thử

Cần Docker và (tùy chọn) GPU NVIDIA. Đặt dữ liệu cuộc thi vào `Data/` (`Data/Train`, `Data/Test`, `Data/IA.tsv`); thư mục này và `artifacts/` không nằm trong git.

```bash
make build                 # dựng image cafa6:latest
make test                  # toàn bộ test trong container (khoảng 4-5 phút)
make lint                  # ruff trên host: pip install ruff
make submission            # từ Data/ tới file submission đã kiểm chứng
```

Các biến của `make submission` (`SOURCE`, `CONFIG`, `OUT`, `THREADS`) được mô tả ngay trong [Makefile](Makefile). Hướng dẫn chạy chi tiết: [docs/agents/running.md](docs/agents/running.md).

## Cấu trúc

```text
src/cafa6/
├── data/          # đọc FASTA, annotation, đồ thị GO, Label propagation
├── split/         # Cluster split
├── metric/        # Weighted F-max, Final score
├── postprocess/   # Prediction propagation, giới hạn term, làm tròn Confidence
├── homology/      # Homology transfer (DIAMOND)
├── prott5/, embeddings/, training/   # embedding và MLP
├── ensemble/      # trộn nguồn dự đoán, chọn trọng số
├── pkvalidation/  # validation PK-like gần đúng
├── submission/    # ghi và kiểm chứng file submission
└── testsuperset/  # chạy trên Test superset
docs/              # adr/, experiments/, research/
GLOSSARY.md        # ngôn ngữ chung của dự án
```

## Tài liệu

- [GLOSSARY.md](GLOSSARY.md): thuật ngữ (Aspect, Knowledge group, Known annotation, Confidence...).
- [docs/adr/](docs/adr/): quyết định kiến trúc (Cluster split; loại self-hit).
- [docs/experiments/](docs/experiments/): báo cáo từng ticket.
- [CODING_STANDARDS.md](CODING_STANDARDS.md): quy ước cho phần review.
- `.scratch/cafa6-pipeline/`: spec và các ticket.

## Điều đã và chưa xác minh

- Evaluator chính thức là CAFA-evaluator-PK (Competition Host xác nhận) và có cơ chế loại Known annotation; cấu hình của lần chấm thật chưa được kiểm tra độc lập (ADR 0002 dựa trên điều này).
- Giới hạn kích thước file submission mặc định của Kaggle là 20 GB (Kaggle Staff); file hiện tại khoảng 2,84 GiB nằm dưới mức đó. Quy định riêng của CAFA 6 chưa xác lập được.

Nguồn và ngày xác minh: [docs/research/kaggle-rules.md](docs/research/kaggle-rules.md).
