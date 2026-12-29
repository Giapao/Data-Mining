# Data Mining — Khai Phá Dữ Liệu

Dự án thực hành môn **Khai Phá Dữ Liệu (Data Mining)** triển khai 3 bài toán cốt lõi trên tập dữ liệu đánh giá người dùng – sản phẩm (`ratings2k.csv`): **Phân cụm phân cấp (Agglomerative Clustering)**, **Lọc cộng tác với MinHash LSH**, và **Phân rã ma trận CUR kết hợp Hồi quy tuyến tính** trên nền tảng **Python** & **PySpark**.

---

## Cấu trúc dự án

```text
.
├── task01.py                # Task 1: Agglomerative Clustering & trực quan hóa t-SNE
├── task02.py                # Task 2: User-based Collaborative Filtering với MinHash LSH (PySpark)
├── task03.py                # Task 3: Phân rã ma trận CUR & dự đoán điểm đánh giá (PySpark)
├── ratings2k.csv            # Tập dữ liệu đánh giá (2.365 bản ghi: index, user, item, rating)
├── install.sh               # Script cài đặt môi trường nhanh trên Ubuntu/Debian
├── avg_dist_chart.png       # Biểu đồ khoảng cách trung bình trong cụm (Task 1)
├── diameter_chart.png       # Biểu đồ đường kính cụm sau mỗi lần gộp (Task 1)
├── tsne_visualization.png   # Trực quan hóa phân cụm bằng t-SNE 2D (Task 1)
├── rmse_comparison.png      # So sánh RMSE theo số láng giềng N (Task 2)
└── task03_results.png       # Biểu đồ Training Loss & so sánh Train/Test RMSE (Task 3)
```

---

## Nội dung các bài toán

### 1. Task 1 — Phân cụm phân cấp (`task01.py`)
- Xây dựng ma trận người dùng – sản phẩm (`user × item`) từ `ratings2k.csv` và tính khoảng cách **Euclidean**.
- Cài đặt thuật toán **Agglomerative Clustering** (liên kết đơn – single-linkage) sử dụng hàng đợi ưu tiên (`heapq`) kết hợp cơ chế tự động xây lại heap (lazy deletion) để tối ưu tốc độ tìm cặp cụm gần nhất.
- Áp dụng **Jump Detection** (`warmup_ratio=0.4`, `jump_threshold=1.5`) để tự động dừng thuật toán khi đường kính cụm tăng đột biến.
- Xuất các biểu đồ phân tích và trực quan hóa phân cụm bằng **t-SNE**:

| Khoảng cách trung bình | Đường kính cụm khi gộp | Trực quan hóa t-SNE |
| :---: | :---: | :---: |
| ![Average Distance](avg_dist_chart.png) | ![Merge Diameter](diameter_chart.png) | ![t-SNE Visualization](tsne_visualization.png) |

---

### 2. Task 2 — Lọc cộng tác với MinHash LSH (`task02.py`)
- Triển khai hệ gợi ý **User-based Collaborative Filtering** phân tán trên **PySpark**.
- Biểu diễn lịch sử đánh giá của người dùng thành vector nhị phân (`CountVectorizer`) và dùng **MinHash LSH** (`num_hash_tables=5`, `threshold=0.9`) để lọc nhanh các cặp người dùng ứng viên theo Jaccard Distance.
- Tính độ tương đồng **Pearson Correlation có hiệu chuẩn co (Shrinkage Regularization, `alpha=10`)** nhằm giảm nhiễu với các cặp có ít sản phẩm đánh giá chung.
- Dự đoán điểm đánh giá dựa trên Top-$N$ láng giềng tương đồng nhất (có xử lý cold-start bằng trung bình toàn cục) và đánh giá **RMSE** với $N \in \{5, 10, 15, 20, 30, 50\}$.

![RMSE Comparison](rmse_comparison.png)

---

### 3. Task 3 — Phân rã ma trận CUR & Dự đoán Rating (`task03.py`)
- Cài đặt thuật toán **CUR Decomposition** phân tán trên **PySpark**:
  - Tính phân phối xác suất lấy mẫu hàng và cột theo bình phương chuẩn (norm squared).
  - Xây dựng ma trận $C$ phân tán dạng DataFrame và ma trận giao $W$ ($r \times r$).
  - Dùng `RowMatrix.computeSVD` để tính ma trận giả nghịch đảo $U^+$ và tạo vector biểu diễn giảm chiều (embedding) cho người dùng.
- Huấn luyện mô hình **Linear Regression** (`solver="l-bfgs"`, `regParam=0.01`, `maxIter=100`) để so sánh hiệu năng giữa không gian đặc trưng đầy đủ (**Full**) và không gian giảm chiều (**CUR-$r$** với $r \in \{10, 20, 50\}$).

![Task 3 Results](task03_results.png)

---

## Cài đặt & Hướng dẫn chạy

### Yêu cầu môi trường
- **Python 3.8+**
- **Java (JDK 8 / 11 / 17)** (bắt buộc cho PySpark ở Task 2 & Task 3)
- Các thư viện Python: `numpy`, `pandas`, `matplotlib`, `scikit-learn`, `scipy`, `pyspark`

### Cài đặt thư viện

Trên **Ubuntu / Debian**, bạn có thể chạy nhanh script có sẵn:
```bash
bash install.sh
pip3 install pandas scikit-learn scipy
```

Hoặc cài trực tiếp các gói Python bằng `pip`:
```bash
pip install numpy pandas matplotlib scikit-learn scipy pyspark
```

### Chạy chương trình

```bash
# Chạy Task 1: Agglomerative Clustering
python task01.py

# Chạy Task 2: Collaborative Filtering với MinHash LSH (PySpark)
python task02.py

# Chạy Task 3: CUR Decomposition & Linear Regression (PySpark)
python task03.py
```
