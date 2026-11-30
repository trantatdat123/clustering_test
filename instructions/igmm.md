# Logic & Implementation Guide: Incremental Gaussian Mixture Clustering for Data Streams

> **Tài liệu dành cho:** LLM / Coding Agent
> **Nguồn thuật toán:** *Incremental Gaussian Mixture Clustering for Data Streams* (Aniket Bhanderi & Raj Bhatnagar, arXiv:2412.07217v1, 2024)
> **Phạm vi:** Đặc tả chi tiết logic toán học, trạng thái bộ nhớ, luồng xử lý từng bước và các bẫy kỹ thuật cần tránh khi cài đặt.

---

## 1. Trạng thái hệ thống (Sketch Memory & Configuration)

Thuật toán hoạt động theo cơ chế **single-pass** (duyệt qua từng data chunk $X_t \in \mathbb{R}^{N_t \times n}$ đúng một lần rồi xóa dữ liệu thô). Toàn bộ trạng thái được duy trì trong bộ nhớ phác thảo (Sketch memory) gồm 3 thành phần logic:

### 1.1. Tham số cấu hình (Hyperparameters)
- `k_local` ($K$): Số cụm GMM chạy cục bộ trên mỗi chunk (nên chọn dư so với số cụm thực tế, ví dụ $K = 2 \times K_{\text{true}}$).
- `n_nearest_candidates`: Số cụm cơ sở gần nhất được xét để gộp (mặc định `4`).
- `min_points_large_cluster`: Ngưỡng số điểm phân biệt cụm chunk lớn và nhỏ (mặc định `10`).
- `de1_thresh_large`, `de2_thresh_large`: Ngưỡng phần trăm tăng entropy khi cụm chunk có $\ge 10$ điểm (mặc định `5.0` và `10.0`).
- `de1_thresh_small`: Ngưỡng phần trăm tăng entropy $\Delta e_1$ khi cụm chunk có $< 10$ điểm (mặc định `10.0`).
- `mahalanobis_thresh` ($\tau_m$): Ngưỡng đánh dấu điểm bất thường (mặc định `3.0`).
- `cov_reg_eps` ($\epsilon$): Hằng số chính quy hóa ma trận hiệp phương sai chống suy biến (mặc định `1e-6`).
- `random_state`: Seed cố định cho các bước có tính ngẫu nhiên (GMM và tie-breaking).

### 1.2. Chữ ký cụm cơ sở (`ClusterSignature`)
Mỗi cụm $B_i$ trong tập `base_clusters` lưu trữ:
- `cluster_id`: Định danh duy nhất (int).
- `n_points` ($N_i$): Tổng số điểm đã gộp vào cụm (int).
- `mean` ($\mu_i$): Vector tâm cụm, shape $(n,)$, kiểu `float64`.
- `cov` ($\Sigma_i$): Full covariance matrix, shape $(n, n)$, kiểu `float64`, đối xứng xác định dương.
- `created_at`: Mốc thời gian $t$ khi cụm được khởi tạo.
- `growth_history`: Bảng ánh xạ `{t: added_points}` ghi lại số điểm mới được hấp thụ ở từng mốc thời gian để theo dõi **Concept Drift**.

### 1.3. Hồ sơ điểm bất thường (`AnomalyRecord`)
Mỗi điểm bất thường trong tập `anomalies` lưu trữ:
- `anomaly_id`: Định danh duy nhất (int).
- `point` ($x$): Tọa độ điểm dữ liệu thô, shape $(n,)$, kiểu `float64`.
- `t_first`: Mốc thời gian $t$ lần đầu phát hiện.
- `associated_cluster_id`: ID của cụm cơ sở gần nhất hiện tại.
- `temporal_profile`: Danh sách `[(t, min_d_M), ...]` lưu lịch sử khoảng cách Mahalanobis nhỏ nhất theo thời gian.
- `compression_profile`: Danh sách `[(num_clusters, min_d_M), ...]` lưu lịch sử khoảng cách Mahalanobis trong quá trình nén cụm.

---

## 2. Đặc tả Toán học & Hiệu đính lỗi Paper

> **LƯU Ý BẮT BUỘC:** Paper gốc có lỗi đánh máy ở Eq. 1, Eq. 3, Eq. 5 và mâu thuẫn ở dòng 11 của Algorithm 1. **Tuyệt đối cài đặt theo các công thức đã hiệu đính dưới đây.**

### 2.1. Gộp hai chữ ký cụm ($B_i$ và $C_j \rightarrow P$)
Cho $B_i = (N_B, \mu_B, \Sigma_B)$ và $C_j = (N_C, \mu_C, \Sigma_C)$:

1. **Số lượng điểm (Eq. 2):**
   $$N_P = N_B + N_C$$

2. **Tâm cụm gộp (Eq. 3 — đã sửa lỗi thiếu chia cho $N_P$):**
   $$\mu_P = \frac{N_B \mu_B + N_C \mu_C}{N_P}$$

3. **Full Covariance Matrix gộp (Eq. 4):**
   $$\Sigma_P = \frac{N_B \Sigma_B + N_C \Sigma_C + N_B (\mu_B - \mu_P)(\mu_B - \mu_P)^T + N_C (\mu_C - \mu_P)(\mu_C - \mu_P)^T}{N_P}$$
   - **Hướng triển khai:** Với vector 1D `diff = mu_B - mu_P`, bắt buộc dùng tích ngoài `outer(diff, diff)`. Sau khi tính xong, ép đối xứng bằng $\Sigma_P \leftarrow \frac{1}{2}(\Sigma_P + \Sigma_P^T)$ để tránh sai số dấu phẩy động.

### 2.2. Differential Entropy của cụm Gaussian (Eq. 1 & Eq. 5 — đã sửa lỗi ngoặc)
Paper viết sai ngoặc thành $\frac{n}{2}\log_2((2\pi e) + \log_2|\Sigma|)$. Công thức toán học chuẩn cho phân bố chuẩn $n$-chiều (đơn vị bit) là:
$$H(\Sigma) = \frac{n}{2} \log_2(2\pi e) + \frac{1}{2} \log_2 |\Sigma + \epsilon I|$$
- **Hướng triển khai:** Không tính định thức trực tiếp bằng `det()`. Bắt buộc dùng `sign, logdet = slogdet(cov + eps * I)` để tránh tràn số khi $n$ lớn, sau đó đổi cơ số: $\log_2 |\Sigma + \epsilon I| = \frac{\text{logdet}}{\ln 2}$. Nếu `sign <= 0`, nâng lỗi hoặc tăng $\epsilon$.

### 2.3. Phần trăm thay đổi Entropy ($\Delta e_1, \Delta e_2$) — Bảo vệ chống đảo dấu
Gọi $e_1 = H(\Sigma_B)$, $e_2 = H(\Sigma_C)$, và $e = H(\Sigma_P)$. Vì differential entropy liên tục có thể **âm** khi phương sai nhỏ, việc chia trực tiếp cho $e_1 < 0$ sẽ làm đảo dấu bất đẳng thức. Cài đặt chuẩn:
$$\Delta e_1 = \frac{e - e_1}{\max(|e_1|, 10^{-8})} \times 100, \qquad \Delta e_2 = \frac{e - e_2}{\max(|e_2|, 10^{-8})} \times 100$$

### 2.4. Khoảng cách Mahalanobis
Với tập điểm $X \in \mathbb{R}^{M \times n}$ và cụm $(\mu, \Sigma)$:
$$d_M(x, \mu, \Sigma) = \sqrt{(x - \mu)^T (\Sigma + \epsilon I)^{-1} (x - \mu)}$$
- **Hướng triển khai:** Dùng phân rã Cholesky $L L^T = \Sigma + \epsilon I$. Giải hệ phương trình tam giác $L y = (x - \mu)^T$ cho toàn bộ ma trận batch $(X - \mu)^T$, khi đó $d_M = \|y\|_2 = \sqrt{\sum_i y_i^2}$. Cách này vừa nhanh vừa ổn định số học hơn nhiều so với tính nghịch đảo ma trận trực tiếp. Luôn kẹp $\max(\cdot, 0.0)$ trước khi lấy căn bậc hai.

---

## 3. Luồng Logic Thuật toán Chi tiết

### Pha 1: Phân cụm cục bộ trên Data Chunk $X_t$
1. Tăng biến đếm thời gian $t \leftarrow t + 1$.
2. Xác định số cụm GMM thực tế để tránh lỗi khi chunk nhỏ:
   $$K_{\text{eff}} = \min\big(K, \max(1, \lfloor N_t / 3 \rfloor)\big)$$
3. Fit mô hình GMM với `covariance_type='full'`, `reg_covar=eps`, `random_state=seed` trên $X_t$.
4. Lấy nhãn gán cứng `labels = predict(X_t)`.
5. Với mỗi component $j \in \{0, \dots, K_{\text{eff}}-1\}$:
   - Đếm số điểm $N_j = \sum \mathbb{I}(\text{labels} == j)$. Nếu $N_j == 0$, bỏ qua component này.
   - Tạo chữ ký cụm cục bộ $C_j = (N_j, \mu_j, \Sigma_j)$ kèm `created_at = t` và `growth_history = {t: N_j}`.
   - Lưu lại tập điểm con $X_{t, j} = \{x \in X_t \mid \text{label}(x) = j\}$ tạm thời để phục vụ Pha 3.

### Pha 2: Gộp cụm theo thời gian (Temporal Merging)
- **Trường hợp $t = 1$ (hoặc `base_clusters` đang rỗng):**
  - Toàn bộ các cụm $C_j$ từ Pha 1 trở thành `base_clusters` ban đầu.
  - Chuyển thẳng sang Pha 3 để kiểm tra anomaly trên từng cặp $(X_{1, j}, C_j)$.

- **Trường hợp $t \ge 2$:**
  - Duyệt tuần tự từng cụm cục bộ $C_j$:
    1. **Tìm ứng viên:** Tính khoảng cách **Euclidean** $\|C_j.\mu - B_i.\mu\|_2$ từ $C_j$ tới tất cả các cụm $B_i$ hiện có trong `base_clusters`. Lấy tối đa `4` cụm $B_i$ có khoảng cách nhỏ nhất.
    2. **Đánh giá ứng viên:** Với mỗi ứng viên $B_i$ trong top 4:
       - Tính cụm gộp tiềm năng $P = \text{merge}(B_i, C_j)$.
       - Tính $e_1 = H(B_i.\Sigma)$, $e_2 = H(C_j.\Sigma)$, $e = H(P.\Sigma)$, rồi tính $\Delta e_1, \Delta e_2$.
       - Kiểm tra điều kiện gộp (theo Section III-B1 của paper):
         - Nếu $C_j.\text{n\_points} \ge 10$: hợp lệ nếu $\Delta e_1 < 5.0$ **và** $\Delta e_2 < 10.0$.
         - Nếu $C_j.\text{n\_points} < 10$: hợp lệ nếu $\Delta e_1 < 10.0$.
    3. **Chọn ứng viên tốt nhất (Tie-breaking):** Trong các ứng viên hợp lệ:
       - Ưu tiên ứng viên có $\Delta e_1$ **nhỏ nhất**.
       - Nếu hòa (sai khác trong ngưỡng `1e-9`), ưu tiên ứng viên có $\Delta e_2$ **nhỏ nhất**.
       - Nếu vẫn hòa, chọn ngẫu nhiên bằng bộ sinh số cố định seed.
    4. **Cập nhật trạng thái Sketch:**
       - Nếu tìm được ứng viên tốt nhất $B_{\text{best}}$:
         - Thay thế $B_{\text{best}}$ bằng cụm gộp $P$ (giữ nguyên `cluster_id` và `created_at` của $B_{\text{best}}$).
         - Cập nhật `growth_history[t] = growth_history.get(t, 0) + C_j.n_points`.
         - Đặt `target_cluster = B_best`.
       - Nếu không có ứng viên nào hợp lệ:
         - Cấp `cluster_id` mới cho $C_j$, thêm $C_j$ vào `base_clusters`.
         - Đặt `target_cluster = C_j`.
    5. **Trích xuất anomaly cục bộ cho $C_j$:** Chạy bước trích xuất anomaly ở Pha 3.1 trên tập điểm con $X_{t, j}$ so với `target_cluster`.

### Pha 3: Quản lý & Cập nhật Bất thường (Anomaly Detection & Evolution)
1. **Bước 3.1 — Trích xuất anomaly từ chunk hiện tại:**
   - Tính khoảng cách Mahalanobis $d_M(x, \text{target\_cluster})$ cho mọi điểm $x \in X_{t, j}$.
   - Mọi điểm có $d_M > \tau_m$ (mặc định `3.0`) được tạo thành `AnomalyRecord` mới với `t_first = t`, `associated_cluster_id = target_cluster.cluster_id`, `temporal_profile = [(t, d_M)]` và thêm vào danh sách `anomalies`.
   - Các điểm có $d_M \le \tau_m$ bị bỏ qua (xóa khỏi bộ nhớ).
2. **Bước 3.2 — Hủy dữ liệu thô:**
   - Sau khi xử lý xong toàn bộ các $C_j$ trong chunk $X_t$, giải phóng hoàn toàn mảng $X_t$ và các tập con $X_{t, j}$.
3. **Bước 3.3 — Cập nhật Temporal Profile cho các anomaly cũ:**
   - Nếu `anomalies` không rỗng, gom tọa độ của **tất cả các anomaly đã tồn tại từ trước bước $t$** (hoặc cập nhật lại cho toàn bộ danh sách nhưng tránh ghi trùng mốc $t$ cho các anomaly vừa mới phát hiện ở bước 3.1) thành một ma trận $A \in \mathbb{R}^{|A| \times n}$.
   - Tính ma trận khoảng cách $D \in \mathbb{R}^{M \times |A|}$ từ mọi cụm cơ sở $B_i \in \text{base\_clusters}$ tới $A$ theo dạng batch.
   - Với mỗi anomaly $a$: tìm $d_{\min} = \min_i D_{i, a}$ và chỉ số cụm tương ứng $i^* = \arg\min_i D_{i, a}$.
   - Cập nhật `a.associated_cluster_id = base_clusters[i*].cluster_id`.
   - Nếu mục cuối của `a.temporal_profile` chưa phải mốc $t$, thêm `(t, d_min)` vào `a.temporal_profile`; nếu đã là mốc $t$ (vừa thêm ở bước 3.1), ghi đè bằng `(t, d_min)` để phản ánh trạng thái cuối chunk.

### Pha 4: Module Nén cụm (Compression Module & Compression Profile)
Chạy khi người dùng yêu cầu tóm tắt về số cụm mục tiêu `target_k`, hoặc khi số lượng `base_clusters` vượt quá giới hạn bộ nhớ.

1. **Chế độ thực thi:**
   - Nếu phục vụ truy vấn (query): sao chép sâu (`deepcopy`) danh sách `base_clusters` và `anomalies` để không phá hủy trạng thái stream đang chạy.
   - Nếu phục vụ giải phóng bộ nhớ (in-place): thao tác trực tiếp lên `base_clusters`.
2. **Ghi nhận điểm mốc ban đầu cho Compression Profile:**
   - Trước khi nén, tính $d_{\min}$ của mọi anomaly so với tập cụm hiện tại và ghi `(len(clusters), d_min)` vào `compression_profile`.
3. **Vòng lặp nới lỏng ngưỡng (Iterative Threshold Relaxation):**
   - Khởi tạo ngưỡng cho phép `thresh = 0.0` (chỉ gộp các cặp làm giảm entropy thực sự: $\Delta e_1 \le 0$ và $\Delta e_2 \le 0$) và bước tăng `step = 2.0` (có thể cấu hình).
   - Lặp `while len(clusters) > 1`:
     - Dừng nếu `target_k is not None` và `len(clusters) <= target_k`.
     - Dừng nếu `max_de_thresh is not None` và `thresh > max_de_thresh`.
     - **Tìm cặp gộp tốt nhất toàn cục ở ngưỡng hiện tại:**
       - Khởi tạo `best_pair = None`, `best_de1 = +inf`, `best_de2 = +inf`.
       - Duyệt từng cụm $B_i$ trong `clusters`, tìm tối đa 4 cụm khác $B_j$ ($j \neq i$) gần nhất theo Euclidean.
       - Để tránh tính trùng cặp không có thứ tự $(B_i, B_j)$, có thể xét đối xứng hoặc chuẩn hóa theo cả 2 chiều vì điều kiện kiểm tra là $\Delta e_1 \le \text{thresh}$ **và** $\Delta e_2 \le \text{thresh}$.
       - Tính $P = \text{merge}(B_i, B_j)$ và $\Delta e_1, \Delta e_2$.
       - Nếu $\Delta e_1 \le \text{thresh}$ và $\Delta e_2 \le \text{thresh}$: cập nhật `best_pair` nếu $(\Delta e_1, \Delta e_2)$ nhỏ hơn `(best_de1, best_de2)`.
     - **Xử lý kết quả vòng lặp:**
       - Nếu tìm được `best_pair = (B_i, B_j)`:
         - Tạo cụm gộp $P$ từ $B_i$ và $B_j$.
         - Hợp nhất lịch sử tăng trưởng: `P.growth_history[t] = B_i.growth_history.get(t, 0) + B_j.growth_history.get(t, 0)` cho mọi mốc $t$ xuất hiện ở 2 cụm; `P.created_at = min(B_i.created_at, B_j.created_at)`.
         - Xóa $B_i, B_j$ khỏi `clusters` và thêm $P$.
         - **Cập nhật Compression Profile:** Tính lại $d_{\min}$ dạng batch cho toàn bộ `anomalies` đối với tập `clusters` mới, append `(len(clusters), d_min)` vào `compression_profile` của từng anomaly.
       - Nếu **không** tìm được cặp nào ở mức `thresh`:
         - Nếu `target_k is None`: dừng vòng lặp (đã tối ưu ở mức ngưỡng hiện tại).
         - Ngược lại: tăng `thresh += step` để nới lỏng điều kiện gộp.

---

## 4. Các Bẫy Kỹ thuật & Quy tắc Ổn định Số học (Gotchas)

1. **Bẫy 1D Outer Product:** Khi tính $(\mu_B - \mu_P)(\mu_B - \mu_P)^T$ trên mảng 1 chiều shape `(n,)`, phép nhân ma trận `diff.T @ diff` sẽ trả về một số vô hướng (scalar) thay vì ma trận $(n, n)$. Luôn dùng `outer(diff, diff)`.
2. **Suy biến ma trận hiệp phương sai (Singular / Non-PSD):**
   - Xảy ra khi một cụm cục bộ chỉ có $1$ đến $n$ điểm dữ liệu (hạng ma trận $< n$).
   - **Cách xử lý:** Luôn truyền `reg_covar=eps` vào GMM, và cộng $\epsilon I$ vào $\Sigma$ trước khi gọi `slogdet` hoặc Cholesky.
3. **Đảo dấu khi Entropy âm:** Nếu dữ liệu được chuẩn hóa về $[0, 1]^n$, $|\Sigma|$ sẽ rất nhỏ làm $H(\Sigma) < 0$. Bắt buộc lấy trị tuyệt đối ở mẫu số $\max(|e_1|, 10^{-8})$ khi tính $\Delta e_1, \Delta e_2$.
4. **Rò rỉ bộ nhớ (Memory Leak):** Không lưu tham chiếu tới mảng $X_t$ hoặc nhãn `labels` trong bất kỳ thuộc tính nào của đối tượng stream sau khi kết thúc một bước xử lý chunk.
5. **Hiệu năng cập nhật Anomaly:** Nếu số lượng anomaly lớn, tuyệt đối không viết vòng lặp lồng nhau tính Mahalanobis cho từng điểm một. Phải vector hóa theo batch trên toàn bộ ma trận $A \in \mathbb{R}^{|A| \times n}$ và tái sử dụng nhân tử Cholesky $L$ của mỗi cụm cơ sở $B_i$.
6. **Tính tất định (Determinism):** Đảm bảo mọi phép chọn ngẫu nhiên (khởi tạo GMM, tie-breaking khi $\Delta e_1, \Delta e_2$ bằng nhau) đều đi qua một đối tượng random generator được khởi tạo từ `random_state`.

---

## 5. Tiêu chí Kiểm chứng Logic (Verification Checklist)

Sau khi triển khai, bắt buộc kiểm chứng thuật toán bằng 5 kịch bản kiểm thử sau:

1. **Kiểm thử chính xác đại số của phép gộp (`merge` exactness):**
   - Sinh 2 tập điểm ngẫu nhiên $A \in \mathbb{R}^{120 \times 4}$ và $B \in \mathbb{R}^{80 \times 4}$.
   - Tính mean và biased covariance (`ddof=0`) riêng cho $A$ và $B$, sau đó gộp bằng hàm gộp chữ ký.
   - Kết quả phải khớp tuyệt đối với `mean(concat(A, B))` và `cov(concat(A, B), bias=True)` với sai số `< 1e-12`.

2. **Kiểm thử bảo vệ Entropy âm:**
   - Tạo 2 cụm có phương sai rất nhỏ ($\sigma^2 = 10^{-3}$) sao cho $e_1 < 0$.
   - Kiểm chứng rằng khi cụm gộp có độ phân tán lớn hơn ($e > e_1$), giá trị $\Delta e_1$ trả về phải là **số dương ($> 0$)**.

3. **Kiểm thử ổn định số học của Mahalanobis:**
   - So sánh kết quả hàm Mahalanobis (dùng Cholesky) với hàm chuẩn trên dữ liệu 3D: sai số `< 1e-10`.
   - Đưa vào một ma trận hiệp phương sai suy biến (hạng $= 1$ trong không gian 3D) và kiểm chứng hàm không ném ngoại lệ `LinAlgError`.

4. **Kiểm thử hội tụ toàn luồng & Phát hiện Anomaly (End-to-End):**
   - Sinh dữ liệu 2D gồm 4 cụm Gaussian tách biệt (mỗi cụm 1.000 điểm) + 10 điểm ngoại lai đặt cách tâm cụm gần nhất $> 6\sigma$.
   - Xáo trộn ngẫu nhiên, chia thành 8 chunks (mỗi chunk $\sim 500$ điểm), chạy qua thuật toán với `k_local = 8`, sau đó nén xuống `target_k = 4`.
   - **Điều kiện đạt:**
     - Số cụm sau nén đúng bằng 4.
     - **Adjusted Rand Index (ARI)** giữa nhãn gán từ 4 cụm nén (gán mỗi điểm vào cụm có $d_M$ nhỏ nhất) và ground truth đạt $> 0.90$.
     - Phát hiện được tối thiểu 9/10 điểm ngoại lai, và mỗi điểm đều có lịch sử `temporal_profile` và `compression_profile` không rỗng.

5. **Kiểm thử theo dõi Concept Drift:**
   - Chunk 1–3 chỉ chứa dữ liệu từ Cụm 1 và Cụm 2; Chunk 4–6 bắt đầu xuất hiện thêm Cụm 3.
   - Kiểm chứng: tồn tại cụm cơ sở có `created_at >= 4`, và tổng giá trị của `growth_history` trên tất cả các cụm cơ sở bằng đúng tổng số điểm dữ liệu đã đi qua luồng.