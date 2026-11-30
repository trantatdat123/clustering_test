# Đặc tả Triển khai OGMC Tối ưu cho Coding LLM

> **Tài liệu dành cho:** Coding LLM / Autonomous Software Agent  
> **Nguồn thuật toán:** *Efficient Large-Scale Face Clustering Using an Online Mixture of Gaussians* (David Montero, Naiara Aginako, Basilio Sierra, Marcos Nieto — `arXiv:2103.17272v1`, 2021)  
> **Phạm vi:** Đặc tả kỹ thuật đầy đủ để triển khai thuật toán **OGMC** bằng **PyTorch thuần** từ đầu, tối ưu hóa tốc độ thời gian thực (CPU & CUDA), bộ nhớ $O(K d)$, đồng thời hiệu đính toàn bộ lỗi chế bản và lỗ hổng lưu đồ trong paper gốc.

---

## 1. Các Tối ưu hóa Cốt lõi & Hiệu đính Lỗi Paper

### 1.1. Sáu Tối ưu hóa Hệ thống Bắt buộc (Tương đương Toán học 100%)

| Hạng mục | Cài đặt theo Paper (Naive) | Cài đặt Tối ưu (Bắt buộc trong đặc tả này) | Lợi ích Hiệu năng & Độ ổn định |
| :--- | :--- | :--- | :--- |
| **Khoảng cách & So ngưỡng (`Eq. 9`)** | Tính `torch.norm(C - q, dim=1)` hoặc gọi `torch.sqrt(2*(1 - cos))` trên toàn bộ $K$ cụm ở mỗi bước | **BLAS GEMV + Squared Thresholds:** Tính `dist_sq = (2.0 - 2.0 * torch.mv(C_star, q)).clamp_min_(0.0)` và so sánh trực tiếp với `thr_f_sq`, `thr_wc_sq`, `thr_sc_sq` | Loại bỏ hoàn toàn cấp phát tensor hiệu $(K, d)$, bỏ toàn bộ phép `sqrt` trên $K$ phần tử, chống `NaN` tuyệt đối khi $q \approx C^*_j$ |
| **Tìm `minIdx` & Ứng viên lân cận** | Copy toàn bộ mảng $K$ khoảng cách từ VRAM sang CPU RAM rồi tìm min trên CPU (`Section III-E, V`) | **On-Device Reduction & Filtering:** Chạy `torch.min` (Stage 1) và `torch.nonzero(dist_sq <= max_thr_sq)` + `torch.argsort` (Stage 2) ngay trên `device`; chỉ truyền tập ứng viên nhỏ ($k_{\text{cand}} \ll K$) về CPU | Xóa bỏ cổ chai băng thông PCIe mà chính tác giả thừa nhận ở `Section V (Future Work)` |
| **Lưu trữ Tâm cụm & Tổng đặc trưng** | Lưu từng cụm rời rạc hoặc nối `torch.cat` mỗi khi tạo cụm, xóa dòng bằng slicing khi hợp nhất | **Dual Contiguous Buffers + Swap-with-Last:** Lưu cả `_centroids_buf` ($C^*$) và `_sc_buf` ($SC$) trong buffer liên tục `(capacity, d)` nhân đôi động; xóa cụm bằng **Swap-with-Last** $O(1)$ kèm ánh xạ 2 chiều `_id_to_row` / `_row_to_id` | Cập nhật & hợp nhất cụm in-place trên `device` không tốn cấp phát lại; **không bao giờ làm xô lệch `cluster_id`** trong đồ thị kết nối |
| **Đồ thị kết nối cụm (`cIdx`, `cDist`)** | Lưu hai mảng song song `cIdx: list[int]` và `cDist: list[float]`, phải quét tuyến tính khi tìm/xóa cạnh | **Symmetric Weighted Dict:** `_adj: dict[int, dict[int, float]]` trên CPU lưu `{u_id: {v_id: dist_sq}}` (vì bậc tối đa cực nhỏ: $\le nc_r \le 25$ với *robust*, $\le 1$ với *non-robust*) | Kiểm tra tồn tại cạnh, cập nhật khoảng cách và xóa cạnh đối xứng trong $O(1)$ không tốn chi phí kernel launch |
| **Trích xuất Danh tính (`Section III-E`)** | Gọi hàm đệ quy duyệt đồ thị sau **mỗi** mẫu đến | **Lazy Iterative Union-Find / BFS (`_is_dirty`):** Đánh dấu `_is_dirty = True` khi cập nhật; chỉ giải thành phần liên thông bằng vòng lặp **không đệ quy** khi truy vấn kết quả/nhãn dự đoán | Tránh lỗi tràn ngăn xếp Python (`RecursionError` khi chuỗi $> 1000$ cụm) và loại bỏ chi phí $O(M^2)$ thừa khi chạy luồng hàng triệu điểm |
| **Tính điểm BCubed khi Tune (`Eq. 10`)** | Vòng lặp đôi $O(M^2)$ so sánh từng cặp mẫu | **Contingency-Table BCubed $O(M)$:** Đếm bảng giao thoa thưa $n_{g, c} = |G_g \cap C_c|$ và tính tổng $\sum \frac{n_{g,c}^2}{|C_c|}$, $\sum \frac{n_{g,c}^2}{|G_g|}$ | Tăng tốc bước Grid Search từ hàng giờ xuống vài mili-giây trên $10^5$ mẫu |

### 1.2. Năm Lỗi Chế bản & Lỗ hổng Logic trong Paper Gốc Đã Được Hiệu đính

Coding LLM **tuyệt đối không** cài đặt mù quáng theo câu chữ lỗi của paper ở 5 điểm sau:

1. **Lỗi viết ngược bất đẳng thức ngưỡng ở `Section IV-A (trang 7)`:**
   * *Lỗi của paper:* Cuối cột 1 trang 7 viết *"thrwc must be smaller than thrf and that thrf must be smaller than thrsc"* ($thr_{wc} < thr_f < thr_{sc}$). Nếu cài như vậy, nhánh kết nối yếu trong `Fig. 6` (`dist > thr_f` và `dist <= thr_wc`) trở thành **dead code** không bao giờ chạy được!
   * *Sự thật trong toàn bộ thực nghiệm (`Section IV-B–E`, `Fig. 1, 5, 6`):* Tác giả đã dịch nhầm chiều từ *cosine similarity* sang *Euclidean distance*. Cả **5/5 bộ siêu tham số thực nghiệm** trong paper đều tuân theo thứ tự ngược lại:
     $$0 \le thr_{sc} < thr_f < thr_{wc} \le 2.0$$
     *(Ví dụ IJB-B: $0.99 < 1.01 < 1.12$; IJB-C: $1.03 < 1.04 < 1.13$; MS-Celeb-1M: $0.72 < 0.85 < 1.02$; DeepFashion: $0.49 < 0.51 < 0.58$).*
2. **Lỗi thiếu điều kiện `ns[minIdx] >= ns_r` ở nhánh `thr_sc` trong `Fig. 7 (trang 6)`:**
   * *Lỗi của paper:* Ở nhánh phải của `Fig. 7` (khi `uIdx` là *robust*), khối kiểm tra `dist[minIdx] <= thr_sc` quên kiểm tra `minIdx` có phải là *robust* hay không (sơ đồ gốc chỉ tình cờ không sai khi $thr_{sc} < thr_f$).
   * *Hiệu đính:* Bắt buộc kiểm tra tường minh `d_sq <= thr_sc_sq and m_rob` để đúng với mọi cấu hình ngưỡng.
3. **Lỗi thoát vòng lặp sớm (Premature Exit) trong `Fig. 7 (trang 6)`:**
   * *Lỗi của paper:* Khi `uIdx` là *robust*, nếu cụm gần nhất `minIdx` cũng là *robust* nhưng có khoảng cách $thr_{sc} < d \le thr_{wc}$, lưu đồ `Fig. 7` nhảy thẳng sang `Check connections -> End`, **bỏ sót** các cụm *non-robust* ở xa hơn một chút nhưng vẫn thỏa $d \le thr_{wc}$! Tương tự ở nhánh trái Stage 2 (`uIdx` là *non-robust*), nếu cụm gần nhất là *non-robust* có $thr_f < d \le thr_{wc}$, lưu đồ thoát ngay mà không xét cụm *robust* gần nhất nằm trong bán kính $thr_{wc}$. (Ngoài ra góc dưới trái `Fig. 7` in nhầm `cluster[cIdx]` thay vì `cluster[uIdx]`).
   * *Hiệu đính:* Trong Stage 2, lọc trước toàn bộ các cụm ứng viên có `dist_sq <= max_thr_sq`, sắp xếp theo khoảng cách tăng dần và duyệt tuần tự qua danh sách ứng viên đó.
4. **Khoảng trống đặc tả kế thừa kết nối khi Hợp nhất (`FuseClusters`):**
   * *Lỗi của paper:* Không nêu số phận danh sách `cIdx` của cụm `minIdx` khi bị gộp vào `uIdx`. Nếu xóa trắng `cIdx` của `minIdx` (ví dụ khi một cụm *non-robust* gộp vào một cụm *robust* đang giữ nhiều kết nối), các liên kết hợp lệ trước đó sẽ bị mất oan.
   * *Hiệu đính:* Khi hợp nhất `m_id` vào `u_id`, chuyển toàn bộ hàng xóm của `m_id` (trừ `u_id`) sang `_adj[u_id]` trước khi xóa `m_id`. Hàm `_check_connections(u_id)` chạy cuối Stage 2 sẽ tự động tính lại khoảng cách từ tâm mới $C^*_{\text{u\_id}}$ và loại bỏ mọi cạnh hết hiệu lực hoặc vượt quá bậc cho phép.
5. **Lỗi chế bản công thức Gaussian `Eq. 6 (trang 5)` & Suy biến tổng bằng $\mathbf{0}$ ở `Eq. 8`:**
   * `Eq. 6` in nhầm dấu chuyển vị thành `(S_i - \mu_j^T)` thay vì `(S_i - \mu_j)^T`.
   * Ở `Eq. 8` ($C^*_j = SC_j / \|SC_j\|_2$), nếu hai vector đối tâm cộng lại làm $\|SC_j\|_2 \le 10^{-12}$, phép chia sẽ sinh `NaN`. Bắt buộc bảo vệ bằng ngưỡng chuẩn tối thiểu `_NORM_EPS = 1e-12` (giữ nguyên tâm cũ hoặc dùng hướng của vector vừa gộp nếu chuẩn suy biến).

---

## 2. Cơ sở Toán học & Hệ Quy tắc Bất biến

### 2.1. Biểu diễn Cụm trên Mặt cầu Đơn vị $\mathbb{S}^{d-1}$
* **Chuẩn hóa đầu vào:** Mọi mẫu đầu vào $S_i \in \mathbb{R}^d$ (khi `normalize_inputs=True`, mặc định `True`) được chuẩn hóa $\ell_2$:
  $$\hat{S}_i = \frac{S_i}{\max(\|S_i\|_2, \epsilon)}$$
* **Tổng đặc trưng & Tâm chuẩn hóa (`Eq. 8`):** Với cụm $j$ chứa tập mẫu $\mathcal{C}_j$ gồm $ns_j = |\mathcal{C}_j|$ mẫu:
  $$SC_j = \sum_{S \in \mathcal{C}_j} \hat{S}, \qquad C^*_j = \frac{SC_j}{\|SC_j\|_2}$$
* **Bình phương khoảng cách Euclid từ tích vô hướng (`Eq. 9`):** Vì $\|\hat{S}_i\|_2 = \|C^*_j\|_2 = 1$:
  $$d^2(u, v) = \|u - v\|_2^2 = \max\big(0.0,\; 2.0 - 2.0 \cdot (u^T v)\big) \in [0.0, 4.0]$$
  Với mọi ngưỡng $\tau \in [0.0, 2.0]$, điều kiện $d(u, v) \le \tau$ tương đương chính xác với $d^2(u, v) \le \tau^2$.

### 2.2. Phân loại Cụm & Bảng Chân trị Tương tác (`Section III-C, III-D`, `Fig. 5`)
* Định nghĩa trạng thái bền vững (*Robustness*):
  $$\text{is\_robust}(j) \iff ns_j \ge ns_r$$
* Khi xét cặp cụm $(u, m)$ có bình phương khoảng cách $d^2 = d^2(C^*_u, C^*_m)$:

| Trạng thái cụm $u$ | Trạng thái cụm $m$ | Điều kiện **Fusion** (Hợp nhất) | Điều kiện **Connection** (Kết nối) | Ngược lại |
| :--- | :--- | :--- | :--- | :--- |
| **Non-robust** ($ns_u < ns_r$) | **Non-robust** ($ns_m < ns_r$) | $d^2 \le thr_f^2$ | *Cấm kết nối* (`Rule 1`) | Độc lập |
| **Non-robust** ($ns_u < ns_r$) | **Robust** ($ns_m \ge ns_r$) | $d^2 \le thr_f^2$ | $thr_f^2 < d^2 \le thr_{wc}^2$ | Độc lập |
| **Robust** ($ns_u \ge ns_r$) | **Non-robust** ($ns_m < ns_r$) | $d^2 \le thr_f^2$ | $thr_f^2 < d^2 \le thr_{wc}^2$ | Độc lập |
| **Robust** ($ns_u \ge ns_r$) | **Robust** ($ns_m \ge ns_r$) | *Cấm hợp nhất* (`Rule 2`) | $d^2 \le thr_{sc}^2$ | Độc lập |

### 2.3. Năm Bất biến Đồ thị (Graph Invariants)
Sau khi kết thúc bất kỳ lời gọi `update(x)` nào, trạng thái của `OGMC` phải luôn thỏa mãn đồng thời 5 bất biến sau:
1. **Tính đối xứng & không khuyên:** Với mọi $u, v$: $u \notin \text{adj}[u]$, và $v \in \text{adj}[u] \iff u \in \text{adj}[v]$ với $\text{adj}[u][v] = \text{adj}[v][u]$.
2. **Cấm cạnh Non-robust – Non-robust:** Không tồn tại cạnh $(u, v)$ nào mà cả $ns_u < ns_r$ và $ns_v < ns_r$.
3. **Giới hạn bậc:** $|\text{adj}[u]| \le 1$ nếu $ns_u < ns_r$, và $|\text{adj}[u]| \le nc_r$ nếu $ns_u \ge ns_r$.
4. **Tính hợp lệ khoảng cách hiện hành:** Với mọi cạnh $(u, v)$, khoảng cách thực tế hiện tại $d^2(C^*_u, C^*_v)$ thỏa $d^2 \le thr_{sc}^2$ (nếu cả hai đều *robust*) hoặc $d^2 \le thr_{wc}^2$ (nếu một *robust*, một *non-robust*).
5. **Bảo toàn mẫu:** Nếu `store_sample_indices=True`, họ các tập `sIdx` trên toàn bộ cụm đang hoạt động tạo thành một phân hoạch rời nhau (disjoint partition) của đúng tất cả các mẫu đã đưa vào hệ thống ($\sum_j ns_j = t$).

---

## 3. Kiến trúc & Biểu diễn Trạng thái (State Representation)

### Ràng buộc Phụ thuộc
* Chỉ sử dụng `torch` (`torch.nn.functional as F`) và thư viện chuẩn Python (`math`, `dataclasses`, `typing`, `collections`).
* Không sử dụng `networkx`, `scipy`, hay `sklearn` trong module lõi `ogmc.py` / `ogmm.py`.
* Tích hợp với hệ thống cơ sở của repo: kế thừa `BaseClusterer` và đăng ký `@ClustererFactory.register("ogmc", "ogmm")` (nếu đặt trong `clustering_test.clustering`).
* Bọc toàn bộ các phương thức tính toán tensor bằng `@torch.no_grad()`.

### Cấu trúc Biến Trạng thái trong `class OGMC`
* **Siêu tham số & Hằng số tiền tính toán:**
  * `dim: Optional[int]` *(có thể suy ra tự động ở mẫu đầu tiên nếu truyền `dim=None`)*
  * `thr_f: float`, `thr_wc: float`, `thr_sc: float` *(thuộc $[0.0, 2.0]$)*
  * `thr_f_sq: float = thr_f * thr_f`
  * `thr_wc_sq: float = thr_wc * thr_wc`
  * `thr_sc_sq: float = thr_sc * thr_sc`
  * `max_thr_sq: float = max(thr_f_sq, thr_wc_sq, thr_sc_sq)`
  * `ns_r: int` ($\ge 1$), `nc_r: int` ($\ge 1$)
  * `normalize_inputs: bool = True`
  * `store_sample_indices: bool = True`
  * `assign_noise: bool = False` *(dùng khi `predict`: nếu điểm truy vấn cách tâm gần nhất $> thr_{wc}$ thì trả nhãn `-1`)*
  * `validate_input: bool = True`
  * `initial_capacity: int = 256`
  * `device: torch.device`, `dtype: torch.dtype = torch.float32`
* **Trạng thái Online (Hybrid Tensor Buffers + Python Graph Metadata):**
  * `t: int = 0` *(tổng số mẫu đã xử lý)*
  * `_next_id: int = 0` *(bộ cấp `cluster_id` tăng đơn điệu, không bao giờ tái sử dụng ID cũ)*
  * `_n_clusters: int = 0` *(số cụm vi mô đang hoạt động $K$)*
  * `_capacity: int = initial_capacity`
  * `_centroids_buf: Optional[torch.Tensor]` *(shape `(capacity, d)`, lưu $C^*_j$ liên tục trên `device`, `dtype`)*
  * `_sc_buf: Optional[torch.Tensor]` *(shape `(capacity, d)`, lưu $SC_j$ liên tục trên `device`, `dtype`)*
  * `_id_to_row: dict[int, int]` *(ánh xạ `cluster_id -> row_idx` trong `[0, K-1]`)*
  * `_row_to_id: list[int]` *(độ dài $K$, ánh xạ `row_idx -> cluster_id`)*
  * `_ns: dict[int, int]` *(ánh xạ `cluster_id -> số lượng mẫu ns`)*
  * `_s_idx: dict[int, list[int]]` *(ánh xạ `cluster_id -> danh sách sample_id`; rỗng nếu `store_sample_indices=False`)*
  * `_adj: dict[int, dict[int, float]]` *(ánh xạ `u_id -> {v_id: dist_sq}` lưu bình phương khoảng cách hiện tại)*
* **Trạng thái Cache Pha Truy vấn / Dự đoán (`Lazy Identity Resolution`):**
  * `_is_dirty: bool = True`
  * `_identity_components: list[list[int]]` *(danh sách các thành phần liên thông của `cluster_id`, sắp xếp tất định)*
  * `_cid_to_identity: dict[int, int]` *(ánh xạ `cluster_id -> identity_label` trong `0 .. I-1`)*
  * `_row_identity_labels: Optional[torch.Tensor]` *(shape `(K,)`, kiểu `torch.long` trên `device`, khớp trực tiếp với `_centroids_buf[:K]` để `predict` chỉ mất 1 phép indexing)*

---

## 4. Đặc tả Logic Chi tiết Từng Phương thức

### 4.1. Khởi tạo & Quản lý Bộ đệm (`__init__`, `_ensure_capacity`, `_add_cluster`, `_delete_cluster`)
* **`__init__` validation:**
  * Ném `ValueError` nếu bất kỳ ngưỡng nào trong `(thr_f, thr_wc, thr_sc)` nằm ngoài `[0.0, 2.0]`.
  * Ném `ValueError` nếu `thr_wc < thr_f` (cảnh báo rõ lỗi viết ngược ở trang 7 của paper để ngăn cấu hình vô nghĩa làm chết nhánh kết nối yếu).
  * Ném `ValueError` nếu `ns_r < 1`, `nc_r < 1`, `initial_capacity < 1`, hoặc `dim is not None and dim < 1`.
* **Chuẩn hóa an toàn `_safe_normalize(v, fallback=None)`:**
  ```text
  norm = torch.linalg.norm(v)
  if norm <= 1e-12:
      return fallback.clone() if fallback is not None else v.clone()
  return v / norm
  ```
* **`_ensure_capacity()`:** Khi `_n_clusters >= _capacity`, nhân đôi `_capacity *= 2`, cấp phát buffer mới cho cả `_centroids_buf` và `_sc_buf`, chép `[:_n_clusters]` sang. Áp dụng `_maybe_shrink()` tùy chọn nếu `_capacity > initial_capacity` và `_n_clusters < _capacity // 4` sau các đợt hợp nhất lớn.
* **`_add_cluster(x_norm: torch.Tensor, sample_id: int) -> int`:**
  * Khởi tạo `_centroids_buf` và `_sc_buf` nếu đang `None` (gán `self.dim = x_norm.shape[0]`).
  * Gọi `_ensure_capacity()`.
  * Cấp `cid = self._next_id`; `self._next_id += 1`; `row = self._n_clusters`; `self._n_clusters += 1`.
  * Ghi `_centroids_buf[row] = x_norm`, `_sc_buf[row] = x_norm`.
  * Cập nhật `_id_to_row[cid] = row`, `_row_to_id.append(cid)`, `_ns[cid] = 1`, `_adj[cid] = {}`.
  * Nếu `store_sample_indices`: `_s_idx[cid] = [sample_id]`.
  * Phát sự kiện `event_bus.emit("cluster_created", {"cid": cid, "t": self.t})` (nếu có `event_bus`). Trả về `cid`.
* **`_delete_cluster(cid: int) -> None` (Swap-with-Last $O(1)$):**
  * Xóa mọi cạnh kề còn sót: `for nbr in list(_adj[cid].keys()): _remove_edge(cid, nbr)`, sau đó `del _adj[cid]`, `del _ns[cid]`, `_s_idx.pop(cid, None)`.
  * Lấy `del_row = _id_to_row.pop(cid)`, `last_row = _n_clusters - 1`, `last_cid = _row_to_id.pop()`.
  * Nếu `del_row != last_row`:
    * Chép `_centroids_buf[del_row] = _centroids_buf[last_row]`
    * Chép `_sc_buf[del_row] = _sc_buf[last_row]`
    * Cập nhật `_id_to_row[last_cid] = del_row` và `_row_to_id[del_row] = last_cid`.
  * Giảm `_n_clusters -= 1`.

### 4.2. Thao tác Cạnh & Hàm `_check_connections(u_id: int)`
* **`_set_edge(u: int, v: int, dist_sq: float)`:** Nếu `u != v`, gán `_adj[u][v] = dist_sq` và `_adj[v][u] = dist_sq`.
* **`_remove_edge(u: int, v: int)`:** `if u in _adj: _adj[u].pop(v, None)` và `if v in _adj: _adj[v].pop(u, None)`.
* **`_pair_dist_sq(u: int, v: int) -> float`:**
  * Lấy `cu = _centroids_buf[_id_to_row[u]]`, `cv = _centroids_buf[_id_to_row[v]]`.
  * Trả về `max(0.0, 2.0 - 2.0 * float(torch.dot(cu, cv).item()))`.
* **`_check_connections(u_id: int) -> None` (`Section III-C, III-E`):**
  1. Nếu `u_id not in _ns`: kết thúc.
  2. Tập các đỉnh cần kiểm tra bậc: `affected = [u_id] + list(_adj[u_id].keys())`.
  3. **Thẩm định lại hiệu lực các cạnh nối với `u_id`:**
     ```text
     u_rob = (_ns[u_id] >= self.ns_r)
     for v_id in list(_adj[u_id].keys()):
         d_sq = _pair_dist_sq(u_id, v_id)
         v_rob = (_ns[v_id] >= self.ns_r)
         valid = (u_rob and v_rob and d_sq <= self.thr_sc_sq) or (
             (u_rob != v_rob) and d_sq <= self.thr_wc_sq
         )
         if valid:
             _set_edge(u_id, v_id, d_sq)
         else:
             _remove_edge(u_id, v_id)
     ```
  4. **Cắt tỉa kết nối yếu nhất (bình phương khoảng cách lớn nhất) nếu vượt bậc tối đa:**
     * Để đảm bảo tính tất định 100% khi bằng khoảng cách, sắp xếp theo khóa `(dist_sq, nbr_id)` tăng dần và giữ lại `limit` phần tử đầu tiên:
     ```text
     for cid in affected:
         if cid not in _ns:
             continue
         limit = self.nc_r if (_ns[cid] >= self.ns_r) else 1
         nbr_map = _adj[cid]
         if len(nbr_map) > limit:
             ranked = sorted(nbr_map.items(), key=lambda kv: (kv[1], kv[0]))
             for drop_nbr_id, _ in ranked[limit:]:
                 _remove_edge(cid, drop_nbr_id)
     ```

### 4.3. Hợp nhất Hai Cụm: `_fuse_clusters(u_id: int, m_id: int) -> int`
1. Lấy `u_row = _id_to_row[u_id]`, `m_row = _id_to_row[m_id]`.
2. Cộng dồn vector tổng in-place trên `device`: `_sc_buf[u_row].add_(_sc_buf[m_row])`.
3. Chuẩn hóa lại tâm cụm (`Eq. 8`, có fallback chống vector $\mathbf{0}$):
   `_centroids_buf[u_row] = _safe_normalize(_sc_buf[u_row], fallback=_centroids_buf[u_row])`.
4. Cộng số lượng mẫu: `_ns[u_id] += _ns[m_id]`.
5. Nếu `store_sample_indices`: `_s_idx[u_id].extend(_s_idx[m_id])`.
6. **Kế thừa kết nối của `m_id`:**
   ```text
   for nbr_id, old_d_sq in list(_adj[m_id].items()):
       if nbr_id != u_id and nbr_id not in _adj[u_id]:
           _set_edge(u_id, nbr_id, old_d_sq)
   ```
7. Gọi `_delete_cluster(m_id)` và phát sự kiện `"cluster_merged"` nếu cần. Trả về `u_id`.

### 4.4. Stage 2 — Tái phân cụm Cụm vừa cập nhật: `_cluster_reclustering(u_id: int) -> None`
Thực thi đúng lưu đồ `Fig. 7` đã được vá lỗi dừng sớm và lỗi thiếu kiểm tra `m_rob`:
```text
while self._n_clusters > 1:
    fused = False
    u_row = self._id_to_row[u_id]
    u_cent = self._centroids_buf[u_row]
    active_cents = self._centroids_buf[:self._n_clusters]

    # Tính khoảng cách bình phương trên device bằng 1 lệnh GEMV
    dist_sq = (2.0 - 2.0 * torch.mv(active_cents, u_cent)).clamp_min_(0.0)
    dist_sq[u_row] = float("inf")

    # Sàng lọc các ứng viên trong bán kính max_thr_sq ngay trên device
    cand_rows = torch.nonzero(dist_sq <= self.max_thr_sq, as_tuple=False).view(-1)
    if cand_rows.numel() == 0:
        break

    cand_dists = dist_sq[cand_rows]
    order = torch.argsort(cand_dists, stable=True)
    sorted_rows = cand_rows[order].tolist()
    sorted_dists = cand_dists[order].tolist()

    u_rob = (self._ns[u_id] >= self.ns_r)

    for r, d_sq in zip(sorted_rows, sorted_dists):
        m_id = self._row_to_id[r]
        m_rob = (self._ns[m_id] >= self.ns_r)

        if not u_rob:
            # Nhánh trái Fig. 7: u_id là NON-ROBUST
            if d_sq <= self.thr_f_sq:
                u_id = self._fuse_clusters(u_id, m_id)
                fused = True
                break  # Tâm cụm đã đổi, thoát vòng for để tính lại khoảng cách từ đầu
            elif d_sq <= self.thr_wc_sq and m_rob:
                self._set_edge(u_id, m_id, d_sq)
                break  # Non-robust chỉ được có tối đa 1 kết nối -> dừng tìm thêm
        else:
            # Nhánh phải Fig. 7: u_id là ROBUST
            if d_sq <= self.thr_f_sq and not m_rob:
                u_id = self._fuse_clusters(u_id, m_id)
                fused = True
                break  # Tâm cụm đã đổi, tính lại khoảng cách từ đầu
            elif d_sq <= self.thr_sc_sq and m_rob:
                self._set_edge(u_id, m_id, d_sq)
                # Tiếp tục xét ứng viên tiếp theo
            elif d_sq <= self.thr_wc_sq and not m_rob:
                self._set_edge(u_id, m_id, d_sq)
                # Tiếp tục xét ứng viên tiếp theo

    if not fused:
        break

# Cuối Stage 2: luôn kiểm tra hiệu lực và giới hạn bậc cho u_id cùng các láng giềng
self._check_connections(u_id)
```

### 4.5. Stage 1 — Xử lý Mẫu Mới: `update(x: torch.Tensor, sample_id: Optional[int] = None) -> int`
Trả về `cluster_id` của cụm vi mô chứa mẫu vừa xử lý:
1. Chuẩn bị mẫu đầu vào `x`:
   * Đưa về 1D tensor `(d,)` trên `(device, dtype)` (chỉ gọi `.to()` nếu lệch `device`/`dtype`).
   * Nếu `validate_input`: kiểm tra `x.numel() > 0`, `torch.isfinite(x).all()`, và khớp `self.dim` (nếu đã khởi tạo); ném `ValueError` nếu sai.
   * Nếu `normalize_inputs`: chuẩn hóa $x \leftarrow \text{\_safe\_normalize}(x)$ (ném `ValueError` nếu $\|x\|_2 \le 10^{-12}$ và `validate_input=True`).
2. Tăng `self.t += 1`. Gán `sid = (self.t - 1) if sample_id is None else int(sample_id)`. Đặt `self._is_dirty = True`.
3. **Nhánh cơ sở dữ liệu rỗng (`_n_clusters == 0`):**
   * Trả về `self._add_cluster(x, sid)`.
4. **Expectation Step (trên `device`):**
   * `active_cents = self._centroids_buf[:self._n_clusters]`
   * `dist_sq = (2.0 - 2.0 * torch.mv(active_cents, x)).clamp_min_(0.0)`
   * `min_d_sq_t, min_row_t = torch.min(dist_sq, dim=0)`
   * `d_min_sq = float(min_d_sq_t.item())`, `min_row = int(min_row_t.item())`, `min_cid = self._row_to_id[min_row]`.
5. **Maximization Step (`Fig. 6`):**
   * **Nếu `d_min_sq <= self.thr_f_sq`:**
     * `_sc_buf[min_row].add_(x)`
     * `_centroids_buf[min_row] = _safe_normalize(_sc_buf[min_row], fallback=_centroids_buf[min_row])`
     * `_ns[min_cid] += 1`
     * Nếu `store_sample_indices`: `_s_idx[min_cid].append(sid)`
     * Gọi `self._cluster_reclustering(min_cid)`
     * Trả về `min_cid`.
   * **Ngược lại (`d_min_sq > self.thr_f_sq`):**
     * `new_cid = self._add_cluster(x, sid)`
     * Nếu `d_min_sq <= self.thr_wc_sq and self._ns[min_cid] >= self.ns_r`:
       * `self._set_edge(new_cid, min_cid, d_min_sq)`
       * `self._check_connections(min_cid)`
     * Trả về `new_cid`.

### 4.6. Tiện ích Luồng theo Lô: `update_batch(X: torch.Tensor, sample_ids: Optional[Sequence[int]] = None) -> None`
* Kiểm tra `X.ndim == 2` và `torch.isfinite(X).all()` **một lần duy nhất** trên toàn lô.
* Chuyển cả ma trận `X` sang `(device, dtype)` **một lần duy nhất**, và nếu `normalize_inputs=True`, chuẩn hóa $\ell_2$ toàn lô bằng `F.normalize(X, p=2.0, dim=1, eps=1e-12)` trước vòng lặp!
* Duyệt tuần tự từng hàng `for i in range(B): self._update_prepared(X_norm[i], sid_i)` (tuyệt đối không song song hóa ngang qua các mẫu vì trạng thái cụm và kết nối phụ thuộc tuần tự).

### 4.7. Pha Trích xuất Danh tính & Dự đoán (`recluster`, `get_identities`, `predict_one`, `predict_batch`)
* **`recluster(force: bool = False) -> list[list[int]]`:**
  * Nếu `not _is_dirty and not force`: trả về `_identity_components`.
  * Nếu `_n_clusters == 0`: xóa cache (`_identity_components = []`, `_cid_to_identity = {}`, `_row_identity_labels = None`), `_is_dirty = False`, trả về `[]`.
  * Duyệt tất cả `cid` đang hoạt động theo thứ tự tăng dần `sorted(_ns.keys())`. Dùng ngăn xếp lặp (**iterative DFS/BFS**, cấm đệ quy!) trên `_adj` để tìm các thành phần liên thông.
  * Sắp xếp các phần tử trong mỗi thành phần tăng dần theo `cid`, và sắp xếp danh sách thành phần tăng dần theo `comp[0]` để kết quả hoàn toàn tất định.
  * Xây dựng `_cid_to_identity` (`cid -> label 0..I-1`) và tensor `_row_identity_labels` kích thước `(_n_clusters,)` trên `device` với `label[r] = _cid_to_identity[_row_to_id[r]]`.
  * Đặt `_is_dirty = False`, trả về `_identity_components`.
* **`get_identities() -> list[list[int]]`:**
  * Yêu cầu `store_sample_indices=True` (nếu `False`, ném `RuntimeError` thông báo rõ).
  * Gọi `comps = self.recluster()`, gom và sắp xếp tăng dần các `sample_id` từ `_s_idx[cid]` cho mỗi thành phần liên thông `comp` trong `comps`.
* **`get_sample_labels() -> torch.Tensor`:**
  * Từ `get_identities()`, dựng mảng nhãn 1D `labels` kiểu `torch.long` độ dài `t` (nếu `sample_id` đánh số liên tục `0 .. t-1`) trong $O(t)$.
* **`predict_one(x: torch.Tensor) -> int` (Không làm thay đổi trạng thái mô hình):**
  * Nếu `_is_dirty`: gọi `self.recluster()`.
  * Nếu `_n_clusters == 0` hoặc `_row_identity_labels is None`: trả về `-1`.
  * Chuẩn bị và chuẩn hóa `x` giống bước 1 của `update`.
  * Tính `dist_sq = (2.0 - 2.0 * torch.mv(_centroids_buf[:_n_clusters], x)).clamp_min_(0.0)`.
  * Lấy `min_d_sq, min_row = torch.min(dist_sq, dim=0)`.
  * Nếu `self.assign_noise` và `float(min_d_sq.item()) > self.thr_wc_sq`: trả về `-1`.
  * Trả về `int(_row_identity_labels[int(min_row.item())].item())`.
* **`predict_batch(X: torch.Tensor, chunk_size: int = 4096) -> torch.Tensor`:**
  * Nếu `_is_dirty`: gọi `self.recluster()`.
  * Nếu `_n_clusters == 0`: trả về tensor toàn `-1` độ dài `X.shape[0]`.
  * Chuẩn hóa lô `X` một lần; duyệt theo từng khúc `chunk_size`, tính `dist_sq = (2.0 - 2.0 * (chunk @ active_cents.T)).clamp_min_(0.0)`, lấy `min_d_sq, nearest_row = dist_sq.min(dim=1)`, ánh xạ qua `_row_identity_labels[nearest_row]` (gán `-1` nơi `min_d_sq > thr_wc_sq` nếu `assign_noise=True`).

### 4.8. Hàm Đánh giá BCubed $O(M)$ & Tinh chỉnh Siêu tham số (`Section IV-A, Eq. 10`)
Cung cấp 2 hàm tiện ích cấp module để phục vụ thực nghiệm đúng chuẩn paper:

1. **`bcubed_fmeasure(true_labels: Sequence[int] | torch.Tensor, pred_labels: Sequence[int] | torch.Tensor) -> Tuple[float, float, float]`:**
   * Tính $(P, R, F)$ trong thời gian **$O(M)$ tuyệt đối** (không dùng ma trận $M \times M$):
     * Đếm `true_counts[g]`, `pred_counts[c]`, và `pair_counts[(g, c)]` qua 1 vòng quét (hoặc `torch.unique` trên khóa đóng gói 64-bit).
     * $$P = \frac{1}{M} \sum_{(g, c)} \frac{n_{g, c}^2}{|C_c|}, \qquad R = \frac{1}{M} \sum_{(g, c)} \frac{n_{g, c}^2}{|G_g|}, \qquad F = \frac{2 P R}{P + R + \mathbb{I}(P+R=0)}$$
2. **`tune_ogmc_grid(...)` (`Section IV-A, trang 7`):**
   * **Giai đoạn 1 (Coarse-to-Fine 4 vòng trên $thr_{sc} < thr_f < thr_{wc}$):** Cố định $ns_r = 4, nc_r = 10$; khởi tạo bước lưới `step = 0.1` trên khoảng tìm kiếm `[thr_min, thr_max]` (mặc định `[0.4, 1.4]`), sau mỗi vòng thu hẹp cửa sổ $\pm \text{step}$ quanh bộ 3 ngưỡng đạt BCubed $F$ cao nhất và chia đôi `step /= 2` trong 4 vòng (đạt độ phân giải `0.0125`).
   * **Giai đoạn 2 (Grid Search 20 ô cho $ns_r, nc_r$):** Cố định $(thr_f^*, thr_{wc}^*, thr_{sc}^*)$, quét $ns_r \in \{3, 4, 5, 6\}$ và $nc_r \in \{5, 10, 15, 20, 25\}$.

---

## 5. Phân tích Độ phức tạp & Khuyến nghị Thiết bị

| Thao tác | Thời gian Trung bình (Amortized) | Thời gian Xấu nhất (1 bước đơn lẻ) | Bộ nhớ Tạm thêm (Per Call) |
| :--- | :--- | :--- | :--- |
| `update(x)` — Stage 1 | $O(K d)$ (1 lệnh GEMV) | $O(K d + nc_r \log nc_r)$ | $O(K)$ floats (vector 1D) |
| `_cluster_reclustering` — Stage 2 | **$O(K d)$ amortized** *(vì tổng số lần fusion trên cả đời $M$ điểm $\le M-1$)* | $O(K^2 d)$ *(phản ứng dây chuyền hợp nhất hiếm gặp)* | $O(K)$ |
| `_check_connections` | $O(nc_r \cdot d + nc_r^2 \log nc_r)$ | $O(nc_r \cdot d + nc_r^2 \log nc_r)$ | $O(nc_r)$ |
| `recluster()` (Lazy DFS) | $O(K \cdot nc_r)$ | $O(K \cdot nc_r)$ | $O(K)$ |
| `predict_batch(X)` | $O(B \cdot K \cdot d)$ theo từng chunk | $O(B \cdot K \cdot d)$ | $O(\text{chunk\_size} \cdot K)$ |

### Khuyến nghị CPU vs. CUDA (`Fig. 10`, `Section IV-D`)
* **Khi $K \le 5{,}000$ và $d \le 512$:** `device="cpu"` rất nhanh nhờ không tốn độ trễ đồng bộ kernel CUDA ở từng điểm lẻ.
* **Khi $K \ge 10{,}000$ (quy mô lớn hàng trăm nghìn đến hàng triệu mẫu như IJB-C / MS1M):** `device="cuda"` vượt trội hoàn toàn (giữ độ trễ phẳng ~1–5 ms/mẫu tại $K = 80{,}000$ theo `Fig. 9, 10`), và chỉ tốn ~2.0–2.4 GB VRAM cho $10^6$ tâm cụm 512 chiều (`float32`, có lưu cả `_sc_buf` thì ~4.1 GB VRAM — nếu muốn giảm một nửa VRAM ở quy mô $>10^6$ cụm có thể tùy chọn đặt `_sc_buf` trên CPU hoặc dùng lại công thức $SC_j = \|SC_j\|_2 \cdot C^*_j$ chỉ lưu thêm 1 mảng vô hướng `_sc_norm_buf` kích thước `(capacity,)`!).
  > **Mẹo tối ưu VRAM bậc cao (Khuyến nghị áp dụng):** Vì $C^*_j = SC_j / \|SC_j\|_2$, ta có đẳng thức chính xác **$SC_j = r_j \cdot C^*_j$** với $r_j = \|SC_j\|_2 \in \mathbb{R}_{\ge 0}$! Do đó, thay vì lưu tensor `_sc_buf` kích thước `(capacity, d)` tốn gấp đôi VRAM, có thể chỉ lưu `_centroids_buf` shape `(capacity, d)` cùng vector 1D `_sc_norm_buf` shape `(capacity,)` (hoặc giữ `_sc_buf` khi cần độ chính xác cộng dồn tuyệt đối). Nếu giữ `_sc_buf`, chi phí bộ nhớ vẫn chỉ là $2 K d$ floats; nếu dùng $r_j \cdot C^*_j$, VRAM giảm đúng **50%** khớp chính xác con số ~2.4 GB / 1M cụm của paper! *(Lưu ý: giữ `_sc_buf` tránh được sai số tích lũy dấu phẩy động qua hàng vạn lần cộng; có thể bật `low_memory_sc: bool = False` nếu người dùng ưu tiên tiết kiệm 50% VRAM).*

---

## 6. Danh sách Guardrails (10 Lỗi Cấm Mắc Phải)

Coding LLM phải rà soát từng mục sau trước khi kết thúc viết code:

1. **CẤM dùng bất đẳng thức ngược của trang 7 (`thr_wc < thr_f < thr_sc`):** Phải kiểm tra `thr_f <= thr_wc` và mặc định cấu hình $thr_{sc} < thr_f < thr_{wc}$.
2. **CẤM hợp nhất hai cụm Robust (`Rule 2`):** Dù $d^2 \le thr_f^2$ (thậm chí $d^2 = 0$), nếu cả hai cụm đều có $ns \ge ns_r$, tuyệt đối không được gọi `_fuse_clusters`, mà chỉ xét kết nối mạnh qua `thr_sc_sq`.
3. **CẤM nối hai cụm Non-robust hoặc cho cụm Non-robust có $>1$ kết nối (`Rule 1`):** Cụm có $ns < ns_r$ chỉ được nối với cụm *robust* và bậc tối đa là `1`.
4. **CẤM thoát sớm Stage 2 khi gặp cụm không đủ điều kiện nối (`Fig. 7` bug):** Khi `uIdx` là *robust* gặp một cụm *robust* có $thr_{sc}^2 < d^2 \le thr_{wc}^2$, phải `continue` sang ứng viên kế tiếp trong bán kính `max_thr_sq`, tuyệt đối không `break`.
5. **CẤM dùng chỉ số dòng tensor làm ID cụm trong `_adj`:** Bắt buộc tách `cluster_id` bất biến và `row_idx` vật lý khi dùng Swap-with-Last trong `_delete_cluster`.
6. **CẤM quên kế thừa cạnh khi hợp nhất:** `_fuse_clusters(u_id, m_id)` phải chuyển các cạnh hiện có của `m_id` sang `u_id` trước khi xóa `m_id`, rồi để `_check_connections(u_id)` lọc lại ở cuối Stage 2.
7. **CẤM gọi `torch.sqrt` trên vector khoảng cách hoặc để lọt số âm do sai số `float32`:** Luôn dùng `.clamp_min_(0.0)` trên `2.0 - 2.0 * dot` và so sánh với ngưỡng bình phương.
8. **CẤM dùng hàm đệ quy (`recursion`) khi trích xuất danh tính:** Phải dùng ngăn xếp lặp (iterative DFS/BFS) hoặc Union-Find để không bao giờ gặp `RecursionError`.
9. **CẤM tính trung bình số học `SC / ns` làm tâm cụm:** Tâm cụm chuẩn của OGMC (`Eq. 8`) là **vector tổng chuẩn hóa $\ell_2$** (`SC / ||SC||_2`), không phải `SC / ns` chưa chuẩn hóa (nếu không chuẩn hóa về độ dài 1, công thức khoảng cách cosine `Eq. 9` sẽ sai hoàn toàn!).
10. **CẤM làm mất tính đối xứng của `_adj`:** Mọi thao tác thêm hoặc cắt tỉa cạnh yếu nhất trong `_check_connections` phải xóa đồng thời ở cả hai đầu mút `u` và `v`.

---

## 7. Khung Giao diện Mã nguồn (API Contract)

Triển khai lớp `OGMC` (tại `src/clustering_test/clustering/ogmm.py` hoặc `ogmc.py`, đảm bảo export `OGMC` trong `clustering/__init__.py` và đăng ký `ClustererFactory`):

```python
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple
import torch

from .base import BaseClusterer, ClustererFactory, ClusterEventBus


def bcubed_fmeasure(
    true_labels: Sequence[int] | torch.Tensor,
    pred_labels: Sequence[int] | torch.Tensor,
) -> Tuple[float, float, float]:
    """Tính (precision, recall, f_measure) theo chuẩn BCubed (Eq. 10) trong O(M)."""
    ...


@ClustererFactory.register("ogmc", "ogmm")
class OGMC(BaseClusterer):
    def __init__(
        self,
        dim: Optional[int] = None,
        thr_f: float = 1.04,
        thr_wc: float = 1.13,
        thr_sc: float = 1.03,
        ns_r: int = 5,
        nc_r: int = 5,
        normalize_inputs: bool = True,
        store_sample_indices: bool = True,
        assign_noise: bool = False,
        validate_input: bool = True,
        initial_capacity: int = 256,
        device: str = "cpu",
        dtype: torch.dtype = torch.float32,
        event_bus: Optional[ClusterEventBus] = None,
    ) -> None: ...

    @torch.no_grad()
    def update(self, x: torch.Tensor, sample_id: Optional[int] = None) -> int: ...

    @torch.no_grad()
    def update_batch(
        self, X: torch.Tensor, sample_ids: Optional[Sequence[int]] = None
    ) -> None: ...

    @torch.no_grad()
    def recluster(self, force: bool = False) -> List[List[int]]:
        """Trả về danh sách thành phần liên thông của các cluster_id."""
        ...

    @torch.no_grad()
    def get_identities(self) -> List[List[int]]:
        """Trả về danh sách các nhóm sample_id ứng với từng danh tính."""
        ...

    @torch.no_grad()
    def get_sample_labels(self) -> torch.Tensor:
        """Trả về tensor nhãn danh tính 1D shape (t,) cho các mẫu 0..t-1."""
        ...

    @torch.no_grad()
    def predict_one(self, x: torch.Tensor) -> int: ...

    @torch.no_grad()
    def predict_batch(self, X: torch.Tensor, chunk_size: int = 4096) -> torch.Tensor: ...

    @torch.no_grad()
    def process_point(self, x: torch.Tensor, predict: bool = False, **kwargs: Any) -> int:
        """Adapter tương thích BaseClusterer/OnlineClusterer cho vòng lặp streaming."""
        self.update(x)
        return self.predict_one(x) if predict else -1

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> int:
        """Alias cho predict_one(x)."""
        return self.predict_one(x)

    def get_state(self) -> Dict[str, Any]: ...

    @property
    def n_micro_clusters(self) -> int:
        """Số lượng cụm vi mô hiện tại (K)."""
        ...

    @property
    def n_connections(self) -> int:
        """Tổng số cạnh kết nối vô hướng hiện tại trong đồ thị."""
        ...

    @property
    def n_clusters(self) -> int:
        """Số lượng danh tính (connected components) hiện tại."""
        ...
```

---

## 8. Bộ Kiểm thử Nghiệm thu & Benchmark Hiệu năng

Coding LLM phải tạo tệp `tests/test_ogmc.py` (và cập nhật `tests/test_clustering.py` nếu thay thế `ogmm.py` cũ) chạy qua `pytest`, đảm bảo **10/10 bài test nghiệm thu PASS**:

### Nhóm 1: Kiểm thử Toán học, Quy tắc Đồ thị & Các ca bẫy của Paper
1. **`test_spherical_centroid_and_distance_exactness`:** Kiểm chứng cập nhật tâm cụm `Eq. 8` ($C^* = SC / \|SC\|_2$) và khoảng cách bình phương `Eq. 9` trên ví dụ số 2D tính tay ($S_5 = [\cos 30^\circ, \sin 30^\circ]$, v.v.) khớp sai số $< 10^{-6}$; kiểm tra vector gần trùng nhau không sinh `NaN`.
2. **`test_two_robust_clusters_never_fuse_but_strongly_connect` (`Rule 2`):** Tạo 2 cụm *robust* ($ns = ns_r = 3$) có khoảng cách $d \le thr_{sc} < thr_f$. Đẩy thêm điểm kéo 2 tâm vào sát nhau ($d < thr_f$). Khẳng định `n_micro_clusters == 2` (không bị hợp nhất), `n_connections == 1`, và `n_clusters == 1` (cùng 1 danh tính chứa đủ 7 mẫu).
3. **`test_non_robust_outlier_protection` (`Rule 1`, `Fig. 4`):** Đặt 2 cụm *non-robust* ($ns = 1 < ns_r = 4$) cách nhau $d \in (thr_f, thr_{wc}]$. Khẳng định `n_connections == 0`. Đặt 1 cụm *non-robust* nằm giữa 2 cụm *robust* đều trong bán kính $thr_{wc}$: khẳng định cụm *non-robust* chỉ nối với đúng **1** cụm *robust* gần hơn.
4. **`test_stage2_order_independence_recovery` (`Fig. 1` & `Table V`):** Đẩy 1 điểm ngoại lai $x_{\text{out}}$ vào **trước** (khi chưa có cụm *robust* nào), sau đó đẩy $ns_r$ điểm tâm của cùng danh tính ở khoảng cách $d \in (thr_f, thr_{wc}]$. Khẳng định nhờ Stage 2 (*Reclustering*), khi cụm chính vừa đạt $ns_r$ mẫu, nó tự động quay lại bắt kết nối yếu với $x_{\text{out}}$, gom tất cả về **1 danh tính duy nhất**.
5. **`test_fig7_premature_exit_bug_fixed`:** Khởi tạo cụm `u` (*robust*), cụm `r_mid` (*robust*) ở khoảng cách $d_1 \in (thr_{sc}, thr_{wc})$ (không thể nối mạnh), và cụm `nr_far` (*non-robust*) ở khoảng cách $d_2 \in (d_1, thr_{wc}]$ (hợp lệ để nối yếu). Khi cập nhật `u` kích hoạt Stage 2, khẳng định `u` không bị thoát sớm ở `r_mid` mà vẫn nối thành công với `nr_far`!
6. **`test_fusion_connection_inheritance_and_revalidation`:** Cụm A (*robust*) đang nối mạnh với Cụm B (*robust*). Cụm C (*non-robust*) nhận mẫu mới rồi hợp nhất với Cụm B trong Stage 2. Khẳng định sau hợp nhất, cạnh nối sang Cụm A được kế thừa nếu khoảng cách tâm mới vẫn $\le thr_{sc}$, và bị gỡ sạch nếu tâm mới trôi ra quá $thr_{sc}$.
7. **`test_degree_cap_prunes_weakest_edges_symmetrically` (`Rule 3`):** Cho 1 cụm *robust* ($nc_r = 3$) và đưa lần lượt 6 cụm *non-robust* xung quanh ở các khoảng cách khác nhau trong $(thr_f, thr_{wc}]$. Khẳng định cụm *robust* chỉ giữ đúng `3` cạnh có khoảng cách **nhỏ nhất**, và đồ thị `_adj` đối xứng 100% ở mọi đỉnh.
8. **`test_swap_with_last_id_integrity_and_graph_invariants`:** Chạy luồng 1,500 vector ngẫu nhiên trên $\mathbb{S}^{15}$ với ngưỡng gây ra hàng trăm lần tạo mới, kết nối và hợp nhất xóa cụm xen kẽ (`initial_capacity=8` để ép resize nhiều lần). Sau mỗi 50 bước, kiểm tra **cả 5 Bất biến Đồ thị** ở Mục 2.3 đều thỏa mãn tuyệt đối và `get_identities()` bảo toàn đúng tập chỉ số `0 .. t-1`.
9. **`test_deep_chain_no_recursion_error`:** Dựng chuỗi 2,500 cụm *robust* nối tiếp nhau dạng đường thẳng (`0 - 1 - 2 - ... - 2499`, vượt xa giới hạn đệ quy mặc định `1000` của Python). Khẳng định `recluster()` và `get_identities()` chạy thành công không ném `RecursionError` và gom đúng thành `1` danh tính.
10. **`test_bcubed_fmeasure_and_multi_modal_identity_clustering`:**
    * Kiểm chứng `bcubed_fmeasure` khớp tuyệt đối (sai số $< 10^{-12}$) với công thức định nghĩa từng cặp $O(M^2)$ trên tập nhãn thử nghiệm có nhiễu và cụm chồng lấp.
    * Sinh dữ liệu tổng hợp trên $\mathbb{S}^{31}$ gồm 20 danh tính, mỗi danh tính có **2 cụm con cách biệt** (mô phỏng có kính / không kính) + 2 điểm nhiễu rìa. Khẳng định `OGMC` đạt **BCubed F-Measure $\ge 0.95$** và `predict_batch` phân loại chính xác $\ge 95\%$.

### Nhóm 2: Mục tiêu Benchmark Hiệu năng (Sanity Speed Check)
Viết hàm benchmark độc lập xử lý **50,000 vector chuẩn hóa 128 chiều** (500 danh tính) qua `update_batch`:
* Ghi nhận thông lượng (**samples/sec**), độ trễ trung bình mỗi mẫu (**ms/sample**), số cụm vi mô $K$, số cạnh kết nối, và điểm BCubed F-Measure.
* Mục tiêu tham chiếu: đạt tối thiểu **2,000 – 10,000 samples/sec** trên CPU phổ thông (độ trễ $< 0.5\text{ ms/sample}$ với $K \sim 10^3$) và không rò rỉ bộ nhớ.
