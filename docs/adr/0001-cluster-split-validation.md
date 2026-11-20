---
status: accepted
---

# Dùng Cluster split làm validation chính

Test set của CAFA 6 gồm cả protein chưa có trong Train set lẫn protein đã có trong Train set nhưng nhận thêm Annotation mới sau deadline (nhóm PK, và cả LK/NK tùy Aspect); thành phần cụ thể chỉ biết sau khi thi. Chúng ta dùng Cluster split (cụm sequence similarity, ví dụ MMseqs2) thay cho random split để giảm sequence similarity leakage giữa train và validation, vì random split làm validation score cao giả do các protein tương đồng nằm ở cả hai phía.

## Consequences

- Validation score có thể thấp hơn random split; đó là kỳ vọng, không phải lỗi.
- Cluster split chỉ đo khả năng với sequence không có homolog gần trong train. Nó không mô phỏng trường hợp protein đã có trong Train set nhận thêm Annotation mới (đặc biệt nhóm PK), nên cần một validation bổ sung cho trường hợp đó.
- Cluster split không loại bỏ hoàn toàn leakage và chưa mô phỏng đánh giá theo thời gian của CAFA 6 (chỉ Annotation mới sau deadline mới được tính).
