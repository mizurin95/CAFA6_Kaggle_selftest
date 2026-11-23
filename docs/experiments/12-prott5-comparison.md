# Ticket 12: Embedding ProtT5 và so sánh với ESM2

Thêm embedding thứ hai (ProtT5-XL UniRef50, chỉ encoder), đo chi phí, trích cho cả 82.404 protein Train set rồi so ESM2, ProtT5 và nối hai embedding bằng đúng MLP của ticket 10 trên cùng Cluster split.

## Đọc điểm này thế nào (giới hạn quan trọng)

- Điểm là **validation nội bộ kiểu NK** trên Cluster split, không phải official score CAFA 6 (xem `07-baseline.md`, `10-embedding-mlp.md`). Cluster split không loại hết leakage (ADR 0001) nên giá trị tuyệt đối có thể lạc quan; chỉ dùng để **so sánh tương đối** giữa ba embedding.
- Một seed (0), 5 fold. Độ nhiễu giữa fold (std) 0,002-0,005; nhưng ba cấu hình dùng **cùng fold và cùng seed**, nên so sánh theo từng fold (paired) chặt hơn so sánh std.
- Chỉ đo MLP riêng từng Aspect trên embedding. Chưa đo vai trò của embedding trong ensemble với homology/prior (ticket 13); ESM2 và ProtT5 có thể bổ sung nhau trong ensemble nhiều hơn mức đo ở đây.

## 1. Trích embedding ProtT5

`src/cafa6/prott5/`: `ProtT5Extractor` kế thừa `cafa6.embeddings.EmbeddingExtractor` (không sửa package đó) nên dùng lại nguyên cơ chế: gom lô theo ngân sách token (`plan_batches`), tự giảm lô khi hết bộ nhớ GPU và báo `EmbeddingMemoryError` rõ ràng nếu một cửa sổ đơn lẻ không vừa, cache đĩa khóa theo sha1 sequence và (model, dtype, policy), kết quả xác định. Khác ESM2:

| mục | giá trị |
|---|---|
| Mô hình | `Rostlab/prot_t5_xl_half_uniref50-enc` (T5EncoderModel, float16, 1024 chiều); trọng số ở volume `cafa6-cache` (HF_HOME) |
| Đầu vào | residue cách nhau bằng dấu cách, U/Z/O/B đổi thành X, tokenizer thêm `</s>` |
| Pooling | trung bình trên residue của lớp encoder cuối, **loại `</s>` và padding** (không có BOS nên residue r ở token r) |
| Sequence dài | chính sách có tên `sliding_window` (mặc định) hoặc `truncate`, cửa sổ 1.022 residue chồng 256, giống ESM2 (T5 dùng relative position nên không có giới hạn cứng, nhưng bộ nhớ attention tăng bậc hai theo độ dài). Mỗi residue đóng góp đúng một lần vào trung bình |
| Tokenizer | `SentencePieceTokenizer` đọc thẳng `spiece.model` bằng `sentencepiece` (28 piece, tương đương `T5Tokenizer`). Lý do: `AutoTokenizer`/`T5Tokenizer` trong transformers 5.x của image báo lỗi `tiktoken` khi đọc file này. Không cần cài gì thêm vào image |
| Ngân sách token mỗi lô | 8.192 (ESM2 dùng 16.384) |

Tiến độ: mỗi lô 256 sequence (xử lý sequence dài trước) ghi một dòng JSON vào `<out>/progress.jsonl`, stdout và (với `--dash-root`) `artifacts/training/extract-prott5-<tên>/train_log.jsonl`: `done`, `total`, `seq_per_s`, `res_per_s`, `peak_vram_gib`, `peak_ram_gib`, `oom_retries`, `eta_s` (ước tính theo số residue đã xong, vì chi phí tăng theo độ dài). Dashboard hiện ETA và trạng thái của lần trích; nó không có biểu đồ riêng cho dòng `extract` (dashboard là của ticket 10, không sửa ở đây).

## 2. Benchmark và khả thi

Benchmark trước khi trích hết: 3.000 protein Train ngẫu nhiên (seed 0), container `--memory 5g --cpus 4`, GPU chia sẻ với một tiến trình khác (khoảng 1,3 GiB lúc đo).

| đại lượng | benchmark 3.000 protein | cả 82.404 protein Train |
|---|---|---|
| Thời gian | 647 s | **14.804 s = 4,11 giờ** |
| Sequence/giây | 4,63 | 5,48 |
| Residue/giây | 2.450 | 2.927 |
| VRAM đỉnh (torch) | 4,38 GiB | 4,38 GiB |
| RAM đỉnh container | 3,36 GiB | 3,39 GiB (giới hạn 5 GiB) |
| Số lần tự giảm lô do OOM | 0 | 0 |
| Cửa sổ (window) | 3.404 | 92.232 |

Ước tính từ benchmark (4,9 giờ cho Train) cao hơn thực tế (4,11 giờ) khoảng 20%; benchmark chạy trên mẫu ngẫu nhiên 3.000 (một mẫu nhỏ, chi phí khởi động và nhóm sequence dài chiếm tỉ trọng lớn hơn), nguyên nhân chưa được tách riêng. Số thật mới là số đúng.

**Phán quyết: khả thi trên GPU 8 GB.** Không OOM ở lô 8.192 token (kể cả các sequence dài nhất, xử lý trước), VRAM 4,38 GiB cộng tiến trình khác khoảng 2,3 GiB vẫn dưới 8 GiB. Thời gian trích Train 4,1 giờ, sát ngưỡng "khoảng 4 giờ" nhưng không "vượt xa", nên ticket không dừng ở quyết định bỏ ProtT5. Chi phí là mục đáng kể: ProtT5 chậm khoảng 3,0 lần ESM2 (82,4 phút cho cùng 82.404 protein).

### Ước tính cho Test superset (224.309 protein)

Test superset có 96.280.239 residue, gấp 2,22 lần Train (43.327.058). Theo residue/giây của lần trích Train (2.927): **khoảng 9,1 giờ**. Thực tế có thể thấp hơn chút vì Test superset có ít sequence dài hơn (6,0% so với 9,3% trên 1.022 residue, nên ít chi phí cửa sổ chồng). Theo số sequence (5,48/s): 11,4 giờ. Lấy khoảng **9-11 giờ** làm ước lượng để lập kế hoạch. ESM2 một mình khoảng 4-5 giờ (ước tính ticket 04).

## 3. So sánh ESM2, ProtT5 và nối

Cùng cấu hình MLP ticket 10 (Linear-LayerNorm-ReLU-Dropout-Linear, 12 epoch, AdamW, seed 0), cùng 5 fold của `artifacts/split/folds.tsv`, cùng Target vocabulary chọn theo frequency **K = MF 3.000 / BP 3.000 / CC 1.500** cho cả ba. Embedding nối là `[ESM2 1280 | ProtT5 1024]` = 2.304 chiều (không chuẩn hóa riêng từng khối; runner đã chuẩn hóa từng cột theo mean/std fold train). Dòng ESM2 lấy từ bản ghi `final` của ticket 10 (cùng cấu hình, đã có sẵn). Nhãn trong experiment log: `cmp-prott5`, `cmp-esm2_prott5`.

### 5 fold, trung bình (+- std giữa fold)

**Weighted F-max macro**

| embedding | MF | BP | CC | nk_mean |
|---|---|---|---|---|
| ESM2 | 0.6289 +-0.0037 | 0.3834 +-0.0045 | 0.5871 +-0.0026 | 0.5332 |
| ProtT5 | 0.6322 +-0.0035 | 0.3921 +-0.0034 | 0.5999 +-0.0040 | 0.5414 |
| ESM2 + ProtT5 | **0.6326** +-0.0036 | **0.3944** +-0.0042 | **0.6003** +-0.0029 | **0.5424** |

**Weighted F-max micro**

| embedding | MF | BP | CC | nk_mean |
|---|---|---|---|---|
| ESM2 | 0.4944 +-0.0035 | 0.3235 +-0.0032 | 0.4842 +-0.0018 | 0.4340 |
| ProtT5 | 0.4993 +-0.0051 | 0.3314 +-0.0023 | 0.4994 +-0.0031 | 0.4434 |
| ESM2 + ProtT5 | **0.5015** +-0.0049 | **0.3325** +-0.0029 | **0.4994** +-0.0019 | **0.4445** |

### Fold 0 (macro / micro), đối chiếu thí nghiệm nhanh

| embedding | MF | BP | CC |
|---|---|---|---|
| ESM2 | 0.6325 / 0.4970 | 0.3820 / 0.3226 | 0.5836 / 0.4829 |
| ProtT5 | 0.6337 / 0.4985 | 0.3918 / 0.3318 | 0.5953 / 0.4959 |
| ESM2 + ProtT5 | 0.6334 / 0.5009 | 0.3921 / 0.3317 | 0.5969 / 0.4969 |

### Đọc kết quả

- **ProtT5 hơn ESM2 rõ ở BP và CC.** Chênh macro (ProtT5 trừ ESM2) theo từng fold: BP +0,010 / +0,009 / +0,008 / +0,006 / +0,010; CC +0,012 / +0,016 / +0,014 / +0,010 / +0,012. Cả 5 fold cùng dấu và lớn hơn nhiều so với độ lệch giữa fold, nên đây là khác biệt thật trong thiết lập này (+0,009 BP, +0,013 CC macro; micro CC +0,015). MF chỉ hơn +0,003 macro (+0,005 micro), trong nhiễu.
- **Nối thêm rất ít so với ProtT5 một mình**: macro +0,0004 MF, +0,002 BP, +0,0004 CC (nk_mean +0,001); micro MF +0,002. Mức này nằm trong nhiễu của một seed. Nối hơn ESM2 một mình chủ yếu vì có ProtT5.
- Số tuyệt đối của MF/CC vẫn có thể lạc quan do leakage còn lại của Cluster split (xem phần giới hạn); xếp hạng giữa ba embedding là phần đáng tin hơn.

## 4. Chi phí tính toán

| | ESM2 | ProtT5 | ESM2 + ProtT5 |
|---|---|---|---|
| Kích thước đầu vào MLP | 1.280 | 1.024 | 2.304 |
| Trích Train 82.404 protein | 1,36 giờ (4.890 s) | 4,11 giờ (14.804 s) | 5,5 giờ |
| Trích Test superset 224.309 protein (ước tính) | 4-5 giờ | 9-11 giờ | 13-16 giờ |
| VRAM đỉnh khi trích (torch) | 2,01 GiB | 4,38 GiB | 4,38 GiB (chạy lần lượt, không đồng thời) |
| RAM đỉnh khi trích | ~1,1 GiB | 3,39 GiB | 3,39 GiB |
| Ổ đĩa embedding Train (float16) | 211 MB | 169 MB | 380 MB |
| Train MLP 5 fold x 3 Aspect (cấu hình nhỏ) | 20,4 phút | 20,1 phút | 20,6 phút |
| RAM đỉnh train MLP | 2,70 GiB (ticket 10, K lớn nhất) | khoảng 2,2 GiB | khoảng 2,2 GiB |

Thời gian MLP gần như không đổi theo kích thước đầu vào (chủ yếu là chấm điểm). RAM/VRAM của MLP lấy từ `docker stats` lấy mẫu rời rạc nên chỉ là cận ước lượng; chưa đo VRAM của MLP riêng.

## 5. Kết luận: nên dùng embedding nào (câu hỏi mở 1 của spec)

1. **ProtT5 tốt hơn ESM2 trên validation** (nk_mean macro +0,008, chủ yếu BP/CC) và **nối không đáng chi phí** (+0,001 so với ProtT5 một mình, trong nhiễu, nhưng tốn thêm 4-5 giờ trích Test).
2. Khuyến nghị: **dùng ProtT5 một mình làm embedding chính cho các mô hình MLP** nếu ngân sách thời gian cho ticket 14 chấp nhận khoảng 9-11 giờ trích Test superset (khoảng 2 lần so với ESM2). Nếu thời gian là ràng buộc cứng, ESM2 một mình (4-5 giờ) mất khoảng 0,008 nk_mean macro và vẫn vượt baseline rất xa; đây là lựa chọn rẻ hơn hợp lệ.
3. Không khuyến nghị trích cả hai chỉ để nối (13-16 giờ cho +0,001). Ngoại lệ: nếu ticket 13 cho thấy ensemble hưởng lợi từ hai mô hình khác embedding (đa dạng), khi đó ESM2 (đã trích cho Train) có thể thêm vào với chi phí 4-5 giờ nữa; điều đó chưa được đo ở đây.
4. Ticket 13/14 dùng ProtT5 (hoặc ESM2) làm nguồn; ProtT5 không bị loại. Chi phí trích Test là mục phải đưa vào lịch của ticket 14: lô 8.192 token, container `--memory 5g`, chạy nền, resumable nhờ cache sha1 (khởi động lại chỉ tính phần còn thiếu).

## 6. Chạy lại

```
# benchmark (không giữ ma trận), ước tính thời gian cho Train và Test superset
docker run --rm --gpus all --memory 5g --cpus 4 --shm-size=2g -w /workspace -e PYTHONPATH=/workspace/src \
  -v $MAIN/Data:/workspace/Data:ro -v $PWD/src:/workspace/src -v $MAIN/artifacts:/workspace/artifacts -v cafa6-cache:/cache \
  cafa6:latest python -m cafa6.prott5.extract --fasta Data/Train/train_sequences.fasta --n 3000 \
  --out /workspace/artifacts/embeddings/prott5_bench --cache /workspace/artifacts/embeddings/prott5_benchcache \
  --extrapolate Data/Train/train_sequences.fasta Data/Test/testsuperset.fasta
# trích đủ Train, chạy nền; theo dõi: docker logs, <out>/progress.jsonl, hoặc dashboard (--dash-root)
docker run -d --name cafa6-prott5-extract ...(như trên)... python -m cafa6.prott5.extract \
  --fasta Data/Train/train_sequences.fasta --out /workspace/artifacts/embeddings/train_prott5 \
  --cache /workspace/artifacts/embeddings/cache --dash-root /workspace/artifacts/training
# nối embedding và chạy MLP (nhãn cmp-<tên>)
python -m cafa6.prott5.concat --a artifacts/embeddings/train_esm2 --b artifacts/embeddings/train_prott5 --out artifacts/embeddings/train_esm2_prott5
python -m cafa6.training --emb-dir artifacts/embeddings/train_prott5 --methods frequency --k MF=3000 BP=3000 CC=1500 --folds 0 1 2 3 4 --label cmp-prott5
```

Với Test superset: thay `--fasta Data/Test/testsuperset.fasta --out .../test_prott5`.

## 7. Kiểm thử (`tests/prott5/`)

Chạy bằng `make test ARGS="tests/prott5 -q"` (không cần mạng, không cần model 1,2 tỷ tham số): encoder T5 ngẫu nhiên rất nhỏ + tokenizer giả. Kiểm: định dạng đầu vào (cách dấu cách, U/Z/O/B thành X); mỗi sequence một vector đúng thứ tự và pooling đúng bằng trung bình trên residue **không gồm `</s>`** (đối chiếu độc lập); kết quả xác định và không phụ thuộc cách chia lô; U/Z/O/B bằng X; cache đĩa dùng lại, khóa theo model và policy; hai chính sách sequence dài; tự giảm lô sau OOM; lỗi rõ ràng khi một sequence đơn lẻ không vừa; tokenizer sentencepiece trên `spiece.model` thật (bỏ qua nếu không có file); `concat` nối cột đúng thứ tự và từ chối hai thư mục khác ids.
