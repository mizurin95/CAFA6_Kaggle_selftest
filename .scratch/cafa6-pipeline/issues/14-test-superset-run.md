# 14: Chạy trên Test superset và kiểm chứng submission

**What to build:** Tạo và kiểm chứng file submission cuối cho Test superset. Không mặc định rằng có thể nộp lên Kaggle.

**Blocked by:** 06, 13

**Status:** ready-for-agent

- [ ] Tính embedding và dự đoán cho toàn bộ 224.309 protein của Test superset trong giới hạn RAM/VRAM
- [ ] File submission qua mọi kiểm tra của Submission writer (định dạng, Confidence, 1.500 term sau propagation, protein và GO term hợp lệ)
- [ ] Ghi lại cấu hình, seed và phiên bản các thành phần để tái lập
- [ ] Ghi nhận rằng việc nộp lên Kaggle phụ thuộc vào việc cuộc thi còn mở; ticket này chỉ yêu cầu tạo và kiểm chứng file
