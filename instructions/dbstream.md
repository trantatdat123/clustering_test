# Đặc tả Triển khai DBSTREAM Tối ưu cho Coding LLM

Tài liệu này là bản đặc tả kỹ thuật đầy đủ để triển khai thuật toán phân cụm luồng dữ liệu **DBSTREAM** (Hahsler & Bolaños, IEEE TKDE 2016) bằng **PyTorch thuần** từ đầu, được tối ưu hóa triệt để về **thời gian thực thi**, **bộ nhớ**, và **tính đúng đắn logic** (đã vá toàn bộ lỗ hổng từ pseudocode gốc của paper và bản cài đặt `river`).

---

## 1. Các Tối ưu hóa Cốt lõi (So với Cài đặt Tiêu chuẩn)

Coding LLM cần nắm rõ 6 tối ưu hóa hệ thống sau trước khi viết mã — tất cả đều **tương đương toán học 100%** với công thức của paper nhưng giảm mạnh chi phí hằng số và cấp phát bộ nhớ:

| Hạng mục | Cài đặt chuẩn (Naive) | Cài đặt Tối ưu (Bắt buộc trong đặc tả này) | Lợi ích hiệu năng & Logic |
| :--- | :--- | :--- | :--- |
| **Fading trọng số & cạnh** | Lưu `last_t` cho từng MC và từng cạnh; gọi `2^(-lambda * dt)` ở mọi lần cập nhật & recluster | **Epoch-Scaled Weights:** Lưu $\tilde{w}_i = w_i \cdot 2^{\lambda(t_i - t_0)}$ và $\tilde{s}_{ij} = s_{ij} \cdot 2^{\lambda(t_{ij} - t_0)}$; mỗi bước chỉ cộng $\text{inc} = e^{(t - t_0)\lambda \ln 2}$ | Xóa hoàn toàn mảng `last_t` và timestamp trong `S`; giảm 50% RAM đồ thị `S`; loại bỏ mọi phép `pow`/`exp` trong vòng lặp cập nhật và pha `recluster()` |
| **Fixed-Radius NN Search** | Cấp phát tensor tạm `diff = x - C` kích thước $(M, d)$ mỗi điểm đến | **Cached Squared Norms + BLAS GEMV:** Lưu $\|c_i\|_2^2$, sàng lọc bằng $\|x\|_2^2 + \|c_i\|_2^2 - 2 C x$ (chỉ 1 lệnh `torch.mv`), rồi tính khoảng cách chính xác chỉ trên tập ứng viên nhỏ | Loại bỏ hoàn toàn cấp phát tensor $(M, d)$ ở bước tìm kiếm; giữ nguyên độ chính xác Euclidean khi $x \approx c_i$ |
| **Cấu trúc đồ thị thưa `S`** | `dict[(id_i, id_j), (float, int)]` (tạo 2 tuple Python mỗi lần chạm cạnh) | **Bit-Packed Flat Dict:** `dict[int, float]` với khóa nguyên `(id_i << 40) | id_j` ($id_i < id_j$) | Không cấp phát tuple khóa/giá trị; giảm ~60% RAM và tăng ~2x tốc độ băm |
| **Thứ tự ID và Khóa cạnh** | Gọi `min(i, j), max(i, j)` cho từng cặp trong $\mathcal{N}$ | **Bất biến `_idx_to_id` tăng chặt:** Nén giữ thứ tự trong `cleanup()` + cấp ID đơn điệu đảm bảo với mọi $a < b$ trong $\mathcal{N}$ luôn có `id_a < id_b` | Bỏ toàn bộ nhánh `min/max` khi cập nhật `S` |
| **Tối ưu nhánh đơn lân cận ($|\mathcal{N}|=1$)** | Vẫn clone `old_centers` và chạy kiểm tra va chạm đôi | **Fast-path $|\mathcal{N}| = 1$:** Khi `strict_collapse=False`, bỏ qua hoàn toàn `clone()` và kiểm tra va chạm đôi | Tiết kiệm phần lớn chi phí trên các điểm chỉ rơi vào 1 MC |
| **Pha Offline `recluster()`** | Xây `adj` dạng `dict[int, list[int]]` + duyệt BFS với `deque` và `visited` | **Array-based Union-Find (DSU)** + bất đẳng thức nhân $\tilde{s}_{ij} \ge \frac{\alpha}{2}(\tilde{w}_i + \tilde{w}_j)$ | Không cấp phát danh sách kề, không chia số thực, loại bỏ hoàn toàn phép `exp` ở pha offline |

---

## 2. Cơ sở Toán học của Cơ chế Epoch-Scaled Weights

Để đảm bảo cài đặt không sai lệch một bit nào so với lazy exponential fading gốc, toàn bộ thuật toán dùng biểu diễn trọng số quy đổi theo mốc thời gian $t_0$ (*epoch origin*):

1. **Định nghĩa:** Đặt $\kappa = \lambda \ln 2 > 0$. Tại thời điểm hiện tại $t \ge t_0$, định nghĩa hệ số quy đổi:
   $$\text{inc}(t) = 2^{\lambda (t - t_0)} = \exp\big(\kappa (t - t_0)\big)$$
   Mọi trọng số MC và trọng số cạnh được lưu ở dạng đã quy đổi:
   $$\tilde{w}_i = w_i(t) \cdot \text{inc}(t), \qquad \tilde{s}_{ij} = s_{ij}(t) \cdot \text{inc}(t)$$
2. **Cập nhật khi điểm mới đến tại bước $t$:**
   $$w_i^{\text{new}}(t) = w_i(t) + 1 \iff \tilde{w}_i^{\text{new}} = \tilde{w}_i + \text{inc}(t)$$
   $$s_{ij}^{\text{new}}(t) = s_{ij}(t) + 1 \iff \tilde{s}_{ij}^{\text{new}} = \tilde{s}_{ij} + \text{inc}(t)$$
   *(Tương tự, khi tạo MC mới hoặc cạnh mới tại bước $t$, khởi tạo ngay giá trị $\tilde{w} = \text{inc}(t)$ hoặc $\tilde{s} = \text{inc}(t)$).*
3. **Ngưỡng lọc trong `recluster()` tại bước $t$:**
   * Điều kiện MC mạnh:
     $$w_i(t) \ge w_{\min} \iff \tilde{w}_i \ge w_{\min} \cdot \text{inc}(t)$$
   * Điều kiện $\alpha$-connectedness giữa hai MC mạnh $i, j$ (hệ số $\text{inc}(t)$ tự triệt tiêu ở tử và mẫu):
     $$c_{ij} = \frac{s_{ij}(t)}{(w_i(t) + w_j(t))/2} = \frac{\tilde{s}_{ij}}{(\tilde{w}_i + \tilde{w}_j)/2} \ge \alpha \iff \tilde{s}_{ij} \ge \frac{\alpha}{2} (\tilde{w}_i + \tilde{w}_j)$$
4. **Ngưỡng dọn dẹp và Chuẩn hóa lại (Renormalization) trong `cleanup()`:**
   * Ngưỡng MC yếu $w_{\text{weak}} = 2^{-\lambda t_{\text{gap}}}$ ở không gian quy đổi (gộp số mũ trước khi gọi `exp` để chống overflow/underflow):
     $$\tilde{w}_{\text{weak}}(t) = w_{\text{weak}} \cdot \text{inc}(t) = \exp\big(\kappa (t - t_0 - t_{\text{gap}})\big)$$
   * Ngưỡng cạnh yếu: $\tilde{s}_{\text{weak}}(t) = \alpha \cdot \tilde{w}_{\text{weak}}(t)$.
   * **Renormalization (chống tràn số `float64`):** Nhân toàn bộ $\tilde{w}_i$ và $\tilde{s}_{ij}$ còn sống với $\text{inv\_inc} = \exp(-\kappa (t - t_0))$ rồi đặt $t_0 \leftarrow t$. Thực hiện ngay trong vòng lặp quét của `cleanup()`, và thêm cơ chế an toàn gọi `_renormalize()` trong `update()` nếu $\lambda (t - t_0) \ge 200.0$ (xa ngưỡng tràn `float64` ở $2^{1023}$).

---

## 3. Kiến trúc & Biểu diễn Trạng thái (State Representation)

### Ràng buộc Phụ thuộc
* Chỉ sử dụng `torch` và thư viện chuẩn Python (`math`, `typing`).
* Không sử dụng wrapper bên ngoài (`river`, `sklearn`, `scipy`, `networkx`) trong module lõi.
* Bọc mọi phương thức tính toán tensor bằng `@torch.no_grad()`.

### Hằng số Bit-Packing
* `_ID_BITS = 40` (hỗ trợ tối đa $2^{40} \approx 1.09 \times 10^{12}$ MC được tạo ra trong suốt vòng đời luồng dữ liệu).
* `_ID_MASK = (1 << 40) - 1`.
* Đóng gói khóa cạnh (với $id_i < id_j$): `key = (id_i << 40) | id_j`.
* Giải nén khóa cạnh: `id_i = key >> 40; id_j = key & _ID_MASK`.

### Cấu trúc Biến Trạng thái trong `class DBSTREAM`
* **Siêu tham số đã tiền tính toán:**
  * `r: float`, `r_sq: float = r * r`
  * `screen_r_sq: float = r_sq * (1.0 + 1e-5) + 1e-7` *(biên an toàn cho bước sàng lọc GEMV)*
  * `neg_inv_two_sigma_sq: float = -4.5 / r_sq` *(vì $\sigma = r/3 \implies -\frac{1}{2\sigma^2} = -\frac{9}{2 r^2} = -\frac{4.5}{r^2}$)*
  * `decay_lambda: float`, `_lambda_ln2: float = decay_lambda * math.log(2.0)`
  * `t_gap: int`, `w_min: float`, `alpha: float`, `_half_alpha: float = 0.5 * alpha`
  * `strict_collapse: bool`, `assign_noise: bool`, `validate_input: bool`
  * `initial_capacity: int = 256`, `device: torch.device`, `dtype: torch.dtype`
* **Trạng thái Online (Hybrid Tensor + Python Scalar tối ưu cho Streaming):**
  * `t: int = 0` *(bộ đếm điểm đã xử lý; **tăng ở ĐẦU** mỗi lần gọi `update(x)` để tránh lỗi suy giảm lệch 1 bước ngay sau khi tạo MC)*
  * `_t0: int = 0` *(mốc epoch hiện tại)*
  * `_next_id: int = 0` *(bộ cấp ID tăng đơn điệu vĩnh viễn)*
  * `_n_mcs: int = 0` *(số MC đang hoạt động $M$)*
  * `_capacity: int = initial_capacity`
  * `_dim: Optional[int] = None`
  * `_centers_buf: Optional[torch.Tensor]` *(shape `(capacity, d)`, lưu liên tục trên `device`, `dtype`)*
  * `_norm_sq_buf: Optional[torch.Tensor]` *(shape `(capacity,)`, lưu $\|c_i\|_2^2$ tương ứng với `_centers_buf`)*
  * `_weights: list[float]` *(độ dài $M$, lưu $\tilde{w}_i$ ở dạng Python `float` 64-bit — tránh hoàn toàn chi phí dispatch tensor cho cập nhật $1 \dots 6$ phần tử mỗi bước)*
  * `_idx_to_id: list[int]` *(độ dài $M$, **luôn thỏa bất biến tăng chặt**)*
  * `_shared: dict[int, float]` *(ánh xạ `packed_key -> tilde_s_ij`)*
* **Trạng thái Cache pha Offline:**
  * `_is_dirty: bool = True`
  * `_macro_clusters: list[list[int]]`
  * `_mc_to_macro: dict[int, int]`
  * `_strong_centers: Optional[torch.Tensor]` *(shape `(M_strong, d)`)*
  * `_strong_norm_sq: Optional[torch.Tensor]` *(shape `(M_strong,)`)*
  * `_strong_macro_labels: Optional[torch.Tensor]` *(shape `(M_strong,)`, kiểu `torch.long`)*

---

## 4. Đặc tả Logic Chi tiết Từng Phương thức

### 4.1. Khởi tạo & Quản lý Buffer (`_ensure_capacity`, `_maybe_shrink`, `_add_mc`)
* **`__init__` validation:** Ném `ValueError` nếu `r <= 0`, `decay_lambda <= 0`, `t_gap < 1`, `w_min < 0`, `not (0.0 <= alpha <= 1.0)`, hoặc `initial_capacity < 1`.
* **`_ensure_capacity(min_size)`:** Khi `_n_mcs >= _capacity`, nhân đôi `_capacity`, cấp phát buffer mới cho `_centers_buf` và `_norm_sq_buf`, sao chép `[:_n_mcs]` sang. Không bao giờ dùng `torch.cat` cho từng điểm đơn lẻ.
* **`_maybe_shrink()` (gọi cuối `cleanup()`):** Áp dụng trễ (hysteresis) chống dao động cấp phát: chỉ thu nhỏ `_capacity` xuống `max(initial_capacity, _capacity // 2)` khi `_capacity > initial_capacity` và `_n_mcs < _capacity // 4`.
* **`_add_mc(x, x_norm_sq, inc)`:** Khởi tạo buffer nếu `_centers_buf is None`, gọi `_ensure_capacity`, ghi `x` vào `_centers_buf[_n_mcs]`, ghi `x_norm_sq` vào `_norm_sq_buf[_n_mcs]`, `append(inc)` vào `_weights`, `append(_next_id)` vào `_idx_to_id`, tăng `_next_id += 1`, `_n_mcs += 1`.

### 4.2. Chuẩn hóa Epoch (`_renormalize()`)
```text
dt = self.t - self._t0
if dt <= 0:
    return
inv_inc = math.exp(-dt * self._lambda_ln2)
self._weights = [w * inv_inc for w in self._weights]
for key in self._shared:
    self._shared[key] *= inv_inc
self._t0 = self.t
```

### 4.3. Pha Online: `update(x: torch.Tensor) -> None`
Thực thi chính xác theo 7 bước sau (mọi thao tác dưới `@torch.no_grad()`):

1. **Tăng bước thời gian & bảo vệ tràn số:**
   * `self.t += 1`
   * Nếu `(self.t - self._t0) * self.decay_lambda >= 200.0`: gọi `self._renormalize()`.
   * Tính `inc = math.exp((self.t - self._t0) * self._lambda_ln2)`.
2. **Chuẩn hóa đầu vào `x`:**
   * Đưa `x` về 1D tensor `(d,)` trên `(device, dtype)` bằng `.detach().reshape(-1)` (chỉ gọi `.to()` nếu sai `device` hoặc `dtype` để tránh copy thừa).
   * Nếu `validate_input=True`: kiểm tra `torch.isfinite(x).all()` và khớp `_dim` (nếu `_dim is not None`), ném `ValueError` nếu vi phạm.
   * Tính `x_norm_sq = torch.dot(x, x)`.
3. **Nhánh rỗng (`_n_mcs == 0`):**
   * Gọi `_add_mc(x, x_norm_sq, inc)`, đặt `_is_dirty = True`.
   * Nếu `self.t % self.t_gap == 0`: gọi `self.cleanup()`. Kết thúc.
4. **Sàng lọc lân cận 2 tầng (Zero-Allocation Screening + Exact Filtering):**
   * Lấy view hoạt động: `centers = _centers_buf[:_n_mcs]`, `norms = _norm_sq_buf[:_n_mcs]`.
   * **Tầng 1 (GEMV screening):**
     `approx_dist_sq = norms + x_norm_sq - 2.0 * torch.mv(centers, x)`
     `cand_idx = torch.nonzero(approx_dist_sq <= self.screen_r_sq, as_tuple=False).view(-1)`
   * **Tầng 2 (Exact Euclidean trên tập ứng viên nhỏ):**
     * Nếu `cand_idx.numel() == 0`: không có lân cận $\implies$ gọi `_add_mc(x, x_norm_sq, inc)`.
     * Ngược lại: tính `diff_cand = x.unsqueeze(0) - centers[cand_idx]`, `exact_dist_sq = (diff_cand * diff_cand).sum(dim=1)`.
     * Lọc chính xác: `valid_mask = exact_dist_sq <= self.r_sq`.
     * Lấy `nn_idx = cand_idx[valid_mask]`, `diff_nn = diff_cand[valid_mask]`, `dist_sq_nn = exact_dist_sq[valid_mask]`.
     * Nếu `nn_idx.numel() == 0`: gọi `_add_mc(x, x_norm_sq, inc)`.
5. **Nhánh cập nhật MC & Shared Density (`n_nn = nn_idx.numel() >= 1`):**
   * Chuyển `nn_list = nn_idx.tolist()` (chắc chắn tăng chặt vì `torch.nonzero` bảo toàn thứ tự).
   * **Fast-path cho `n_nn == 1` và `not self.strict_collapse`:**
     * Không cần `clone()` `old_centers`, không cần cập nhật `_shared`, không cần kiểm tra collapse.
     * `idx0 = nn_list[0]`
     * `h0 = torch.exp(dist_sq_nn[0] * self.neg_inv_two_sigma_sq)`
     * `new_c = centers[idx0] + h0 * diff_nn[0]`
     * Ghi `centers[idx0] = new_c`, `norms[idx0] = torch.dot(new_c, new_c)`, `_weights[idx0] += inc`.
   * **General-path (`n_nn >= 2` hoặc `self.strict_collapse`):**
     * Lưu `old_centers = centers[nn_idx].clone()`, `old_norms = norms[nn_idx].clone()`.
     * Cập nhật trọng số trên list Python: `for idx in nn_list: _weights[idx] += inc`.
     * Cập nhật tâm vector hóa:
       `h_vals = torch.exp(dist_sq_nn * self.neg_inv_two_sigma_sq).unsqueeze(1)`
       `moved = old_centers + h_vals * diff_nn`
       `centers[nn_idx] = moved`
     * **Cập nhật Shared Density Graph `S` (khi `n_nn >= 2`):**
       ```text
       nn_ids = [self._idx_to_id[idx] for idx in nn_list]   # Đã tăng chặt!
       shared = self._shared
       for a in range(n_nn):
           id_a_shifted = nn_ids[a] << 40
           for b in range(a + 1, n_nn):
               key = id_a_shifted | nn_ids[b]
               shared[key] = shared.get(key, 0.0) + inc
       ```
     * **Collapse Prevention (Vectorized & Order-Independent):**
       * Khởi tạo `reverted_mask = torch.zeros(n_nn, dtype=torch.bool, device=self.device)`.
       * Nếu `n_nn >= 2`:
         * Tính ma trận bình phương khoảng cách đôi giữa `moved` (`(n_nn, n_nn)`):
           `p_diff = moved.unsqueeze(1) - moved.unsqueeze(0)`
           `p_dist_sq = (p_diff * p_diff).sum(dim=-1)`
           `p_dist_sq.fill_diagonal_(float("inf"))`
           `reverted_mask |= (p_dist_sq < self.r_sq).any(dim=1)`
       * Nếu `reverted_mask.any()`:
         * Hoàn tác đồng thời: `centers[nn_idx[reverted_mask]] = old_centers[reverted_mask]`.
       * Cập nhật `_norm_sq_buf` cho các phần tử đã di chuyển thành công (`active_mask = ~reverted_mask`):
         * Nếu `active_mask.any()`:
           `active_idx = nn_idx[active_mask]`
           `active_centers = centers[active_idx]`
           `norms[active_idx] = (active_centers * active_centers).sum(dim=1)`
       * **Nhánh `strict_collapse=True` (tùy chọn):**
         * Nếu `active_mask.any()`: kiểm tra các tâm trong `active_idx` với toàn bộ `centers` bằng GEMM:
           `all_approx_sq = norms[active_idx].unsqueeze(1) + norms.unsqueeze(0) - 2.0 * (centers[active_idx] @ centers.T)`
           Đặt đường chéo ứng với chính các phần tử `active_idx` bằng `inf`.
           Với từng hàng $k$ có ứng viên `all_approx_sq[k] <= screen_r_sq`: kiểm tra khoảng cách chính xác tới các ứng viên đó; nếu có phần tử `< r_sq`, hoàn tác `centers[g_idx]` và `norms[g_idx]` về `old_centers`/`old_norms`.
6. **Cập nhật cờ cache & Cleanup định kỳ:**
   * `self._is_dirty = True`
   * Nếu `self.t % self.t_gap == 0`: gọi `self.cleanup()`.

### 4.4. Tiện ích luồng theo lô: `update_batch(X: torch.Tensor) -> None`
* Chuyển toàn bộ lô `X` (shape `(B, d)`) sang `(device, dtype)` **một lần duy nhất** trước vòng lặp (tránh gọi `.to()` lặp lại $B$ lần).
* Nếu `validate_input=True`: kiểm tra `X.ndim == 2`, `X.shape[1] == _dim`, và `torch.isfinite(X).all()` **một lần duy nhất** trên cả lô, sau đó duyệt từng điểm `for i in range(B): self._update_prepared(X[i])` bỏ qua bước validate lặp.
* **Cấm** tự ý xử lý song song giữa các hàng của `X` vì vị trí tâm và collapse prevention phụ thuộc chặt vào thứ tự tuần tự từng điểm.

### 4.5. Dọn dẹp & Chuẩn hóa: `cleanup() -> None`
1. Nếu `_n_mcs == 0`: đặt `_t0 = self.t`, kết thúc.
2. Tính:
   * `dt = self.t - self._t0`
   * `weak_scaled = math.exp((dt - self.t_gap) * self._lambda_ln2)`
   * `edge_scaled = self.alpha * weak_scaled`
   * `inv_inc = math.exp(-dt * self._lambda_ln2)`
3. **Lọc MC mạnh/sống và renormalize trong 1 vòng quét:**
   ```text
   keep_indices = []
   new_weights = []
   new_ids = []
   removed_ids = set()
   for idx in range(self._n_mcs):
       w = self._weights[idx]
       if w < weak_scaled:
           removed_ids.add(self._idx_to_id[idx])
       else:
           keep_indices.append(idx)
           new_weights.append(w * inv_inc)
           new_ids.append(self._idx_to_id[idx])
   ```
4. **Nén buffer bảo toàn thứ tự (giữ bất biến `_idx_to_id` tăng chặt):**
   * Nếu `removed_ids` không rỗng:
     * `new_m = len(keep_indices)`
     * Nếu `new_m > 0`: dùng `idx_t = torch.tensor(keep_indices, dtype=torch.long, device=self.device)` để nén `_centers_buf[:new_m] = _centers_buf[idx_t]` và `_norm_sq_buf[:new_m] = _norm_sq_buf[idx_t]`.
     * Gán `_n_mcs = new_m`, `_idx_to_id = new_ids`, `_is_dirty = True`.
   * Luôn gán `_weights = new_weights`.
5. **Xóa cạnh treo + Xóa cạnh yếu + Renormalize cạnh sống trong 1 vòng quét duy nhất:**
   ```text
   new_shared = {}
   mask = _ID_MASK
   if removed_ids:
       for key, s_val in self._shared.items():
           if s_val >= edge_scaled:
               id_i = key >> 40
               id_j = key & mask
               if id_i not in removed_ids and id_j not in removed_ids:
                   new_shared[key] = s_val * inv_inc
   else:
       for key, s_val in self._shared.items():
           if s_val >= edge_scaled:
               new_shared[key] = s_val * inv_inc
   if len(new_shared) != len(self._shared):
       self._is_dirty = True
   self._shared = new_shared
   ```
   *(Xây dict mới thay vì `del` lặp trên dict lớn nhanh hơn trong CPython và tự động co lại bảng băm sau khi xóa hàng loạt).*
6. Đặt `self._t0 = self.t` và gọi `self._maybe_shrink()`.

### 4.6. Pha Offline: `recluster(force: bool = False) -> list[list[int]]`
1. Nếu `not self._is_dirty and not force`: trả về `self._macro_clusters`.
2. Nếu `_n_mcs == 0`: xóa sạch cache offline (`_macro_clusters = []`, `_mc_to_macro = {}`, `_strong_centers = None`, `_strong_norm_sq = None`, `_strong_macro_labels = None`), đặt `_is_dirty = False`, trả về `[]`.
3. **Lọc Strong MCs bằng 1 ngưỡng quy đổi (Zero per-MC `exp`):**
   * `inc = math.exp((self.t - self._t0) * self._lambda_ln2)`
   * `strong_thresh = self.w_min * inc`
   * Duyệt `idx in range(self._n_mcs)`: thu thập các MC thỏa `self._weights[idx] >= strong_thresh` (bắt buộc toán tử $\ge$).
   * Lưu song song:
     * `strong_row_indices: list[int]`
     * `strong_ids: list[int]`
     * `strong_weights: list[float]`
     * `id_to_pos: dict[int, int]` (ánh xạ `mc_id -> vị trí 0..M_strong-1`).
4. **Hợp nhất bằng Array-based Union-Find (DSU) — Zero Adjacency List & Zero Division:**
   * Nếu `M_strong == 0`: làm rỗng cache offline, đặt `_is_dirty = False`, trả về `[]`.
   * Khởi tạo `parent = list(range(M_strong))` và `rank = [0] * M_strong`.
   * Định nghĩa hàm nội bộ `find(u)` (path halving: `while parent[u] != u: parent[u] = parent[parent[u]]; u = parent[u]`) và `union(u, v)` (union by rank).
   * Duyệt 1 lần duy nhất qua `self._shared.items()`:
     ```text
     half_alpha = self._half_alpha
     mask = _ID_MASK
     for key, s_val in self._shared.items():
         u = id_to_pos.get(key >> 40)
         if u is None:
             continue
         v = id_to_pos.get(key & mask)
         if v is None:
             continue
         w_sum = strong_weights[u] + strong_weights[v]
         if w_sum > 0.0 and s_val >= half_alpha * w_sum:
             union(u, v)
     ```
   * **Trích xuất thành phần liên thông tất định (Deterministic & Bảo toàn Singleton):**
     * Vì mọi strong MC đều có mặt trong `0..M_strong-1` và `strong_ids` đã tăng chặt, duyệt `u in range(M_strong)` gom `strong_ids[u]` theo `root = find(u)`.
     * Nhóm đầu tiên xuất hiện của mỗi `root` luôn có `min(comp)` nhỏ nhất theo thứ tự duyệt, nên các nhóm tự động được sắp xếp tăng dần theo `min(comp)` và mỗi nhóm đã tăng dần sẵn theo `mc_id` — **không cần gọi `sort()`**!
5. **Cập nhật Cache Dự đoán:**
   * Xây `_mc_to_macro` từ danh sách macro-clusters (`label = 0 .. K-1`).
   * Trích `_strong_centers = _centers_buf[row_idx_tensor]` (độc lập với buffer online bằng `.clone()` để tránh bị ghi đè trước lần recluster kế tiếp), `_strong_norm_sq = _norm_sq_buf[row_idx_tensor].clone()`, và `_strong_macro_labels` shape `(M_strong,)`.
   * Đặt `_is_dirty = False`, trả về `_macro_clusters`.

### 4.7. Dự đoán Bảo toàn Hình dạng Phi lồi (`predict_one`, `predict_batch`)
* **`predict_one(x: torch.Tensor) -> int`:**
  * Nếu `_is_dirty`: gọi `self.recluster()`.
  * Nếu `_strong_centers is None`: trả về `-1`.
  * Dùng GEMV với `_strong_norm_sq` để tìm `nearest_idx`:
    `dist_sq = _strong_norm_sq + torch.dot(x, x) - 2.0 * torch.mv(_strong_centers, x)`
    Lấy `idx = int(torch.argmin(dist_sq).item())`.
  * Nếu `self.assign_noise`: tính khoảng cách chính xác `exact_sq = ((x - _strong_centers[idx]) ** 2).sum().item()`; nếu `exact_sq > self.r_sq`: trả về `-1`.
  * Trả về `int(_strong_macro_labels[idx].item())`.
* **`predict_batch(X: torch.Tensor, chunk_size: int = 4096) -> torch.Tensor`:**
  * Nếu `_is_dirty`: gọi `self.recluster()`.
  * Nếu `_strong_centers is None`: trả về `torch.full((X.shape[0],), -1, dtype=torch.long, device=self.device)`.
  * Xử lý theo từng khối `chunk_size` bằng `torch.cdist(X_chunk, _strong_centers, p=2.0)` để tránh OOM khi $B \times M_{\text{strong}}$ lớn.
  * Lấy `min_dists, nearest_idx = dists.min(dim=1)` và `labels = _strong_macro_labels[nearest_idx]`.
  * Nếu `self.assign_noise`: `labels = torch.where(min_dists <= self.r, labels, -1)`.

---

## 5. Phân tích Độ phức tạp & Khuyến nghị Thiết bị

| Thao tác | Thời gian (Chiều thấp) | Thời gian (Tổng quát) | Bộ nhớ tạm thêm (Per Call) |
| :--- | :--- | :--- | :--- |
| `update(x)` (trường hợp $|\mathcal{N}|=1$) | $O(M d)$ với 1 lệnh BLAS `mv` | $O(M d)$ | $O(M)$ (chỉ vector khoảng cách 1D, **không** có $(M, d)$) |
| `update(x)` (tổng quát $|\mathcal{N}| \ge 2$) | $O(M d + |\mathcal{N}|^2 d)$ | $O(M d + |\mathcal{N}|^2 d)$ | $O(M + |\mathcal{N}|^2)$ |
| `cleanup()` (mỗi $t_{\text{gap}}$ bước) | $O(M + |E|)$ | $O(M + |E|)$ | $O(M + |E|)$ (tái tạo bảng băm gọn) |
| `recluster()` | $O(M + |E| \cdot \alpha_{\text{inv}}(M))$ | $O(M + |E| \cdot \alpha_{\text{inv}}(M))$ | $O(M_{\text{strong}})$ (không tạo adjacency list) |
| `predict_one(x)` | $O(M_{\text{strong}} d)$ | $O(M_{\text{strong}} d)$ | $O(M_{\text{strong}})$ |

### Khuyến nghị CPU vs CUDA (Rất quan trọng cho Streaming)
* **Mặc định dùng `device="cpu"`:** Với luồng xử lý từng điểm một (`update(x)`) khi $M \le 10{,}000$ và $d \le 128$, CPU luôn nhanh hơn GPU từ 5x đến 30x vì loại bỏ hoàn toàn độ trễ kernel launch và đồng bộ PCIe (`.tolist()`, `.item()`).
* **Chỉ dùng `device="cuda"` khi:** $M \cdot d$ rất lớn (hàng chục nghìn MC hoặc chiều đặc trưng lớn) hoặc khi cần chạy `predict_batch` trên hàng trăm nghìn điểm.

---

## 6. Danh sách Guardrails (Các Lỗi Cấm Mắc Phải)

Coding LLM phải kiểm tra từng mục trước khi hoàn tất mã nguồn:

1. **CẤM dùng đồ thị có hướng khi gộp cụm:** Union-Find trên cạnh vô hướng `(id_i, id_j)` giải quyết triệt để lỗi đồ thị có hướng của `river` (chữ V `0 - 2 - 1` phải gộp thành 1 cụm).
2. **CẤM bỏ qua fading ở pha `recluster()`:** Phải so sánh `_weights[idx] >= w_min * inc` (tương đương $w_i(t) \ge w_{\min}$ sau lazy fading).
3. **CẤM gộp các MC thành 1 tâm trung bình để `predict`:** Luôn dự đoán theo **strong MC gần nhất** để bảo toàn cụm lõm/đồng tâm (Cassini, DS3, DS4).
4. **CẤM để lại cạnh giá trị `0.0` hoặc cạnh treo sau `cleanup()`:** Phải loại bỏ vật lý khỏi `_shared` mọi cạnh có `s_val < edge_scaled` hoặc có đầu mút nằm trong `removed_ids`.
5. **CẤM tái sử dụng ID đã xóa hoặc dùng `max(ids) + 1`:** Luôn tăng `_next_id += 1` đơn điệu.
6. **CẤM làm vỡ bất biến `_idx_to_id` tăng chặt:** Không bao giờ dùng swap-with-last trong `cleanup()`; luôn nén giữ thứ tự để đảm bảo `id_a < id_b` cho mọi $a < b$ trong `nn_list`.
7. **CẤM trộn lẫn `>` và `>=`:** Luôn đồng nhất $\ge w_{\min}$ và $\ge \alpha$ (và `<` khi xóa trong `cleanup()` và khi kiểm tra collapse `< r`).
8. **CẤM dùng `float32` cho `_weights` hoặc `_shared`:** Bắt buộc dùng Python `float` (IEEE-754 `float64`) để tránh tràn/mất độ chính xác trong epoch scaling.
9. **CẤM lệch 1 bước thời gian:** Phải tăng `self.t += 1` ở **đầu** `update(x)` để MC vừa tạo có trọng số hiệu dụng đúng bằng `1.0` ngay sau khi `update(x)` kết thúc.
10. **CẤM chia 0 trong kiểm tra liên thông:** Dùng dạng nhân `w_sum > 0.0 and s_val >= 0.5 * alpha * w_sum`.

---

## 7. Khung Giao diện Mã nguồn (API Contract)

LLM triển khai đúng chữ ký (signature) lớp sau trong tệp `dbstream.py`:

```python
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple
import torch

_ID_BITS = 40
_ID_MASK = (1 << _ID_BITS) - 1


class DBSTREAM:
    def __init__(
        self,
        r: float,
        decay_lambda: float = 0.001,
        t_gap: int = 1000,
        w_min: float = 3.0,
        alpha: float = 0.3,
        strict_collapse: bool = False,
        assign_noise: bool = True,
        validate_input: bool = True,
        initial_capacity: int = 256,
        device: str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None: ...

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None: ...

    @torch.no_grad()
    def update_batch(self, X: torch.Tensor) -> None: ...

    @torch.no_grad()
    def cleanup(self) -> None: ...

    @torch.no_grad()
    def recluster(self, force: bool = False) -> List[List[int]]: ...

    @torch.no_grad()
    def predict_one(self, x: torch.Tensor) -> int: ...

    @torch.no_grad()
    def predict_batch(self, X: torch.Tensor, chunk_size: int = 4096) -> torch.Tensor: ...

    @torch.no_grad()
    def get_micro_clusters(self) -> Tuple[List[int], Optional[torch.Tensor], List[float]]:
        """Trả về (mc_ids, centers_copy, true_faded_weights_at_t)."""
        ...

    @property
    def n_micro_clusters(self) -> int: ...

    @property
    def n_shared_edges(self) -> int: ...

    @property
    def n_clusters(self) -> int: ...
```

---

## 8. Bộ Kiểm thử Nghiệm thu & Benchmark Hiệu năng

LLM phải tạo tệp `test_dbstream.py` chạy qua `pytest` và đảm bảo **10/10 bài test PASS**:

### Nhóm 1: Tính đúng đắn toán học & Chặn lỗi từ Paper / `river`
1. **`test_paper_fig2_exact_reproduction`:** Khởi tạo trạng thái Fig. 2 ($w = [8, 10, 15, 16]$, $s_{2,3} = 2$, $s_{3,4} = 7$, $\alpha = 0.3$, $w_{\min} = 5.0$). Khẳng định `recluster() == [[1], [2], [3, 4]]`.
2. **`test_undirected_v_shape_connected_component`:** 3 strong MCs `(0, 1, 2)` với cạnh `(0, 2)` và `(1, 2)` $\implies$ `recluster() == [[0, 1, 2]]`.
3. **`test_lazy_fading_in_recluster_and_no_off_by_one`:**
   * Đẩy 1 điểm vào `DBSTREAM(r=0.5, decay_lambda=0.01, w_min=1.0)`. Ngay sau đó `recluster()` phải trả `[[0]]` (không bị suy giảm lệch 1 bước xuống `< 1.0`).
   * Đẩy 1 MC trọng số `10.0` tại `t=0`, đặt `t=300` (`w_cur = 1.25 < w_min = 2.0`) $\implies$ `recluster() == []`.
4. **`test_epoch_renormalization_equivalence`:** So sánh kết quả của 2 mô hình cùng seed chạy 5,000 điểm với `decay_lambda=0.05` (kích hoạt `_renormalize()` nhiều lần) so với một bản reference dùng lazy fading truyền thống: khẳng định `centers`, `faded_weights`, `shared_weights`, và `recluster()` khớp nhau trong sai số $10^{-6}$.
5. **`test_cleanup_expiration_timing_exact`:** Với $\lambda = 0.01, t_{\text{gap}} = 1000, w = 10.0$ tại $t = 0$: tồn tại sau `cleanup()` ở $t = 1332$, bị xóa ở $t = 1333$.
6. **`test_cleanup_cascade_delete_and_monotonic_id`:** Tạo 4 MC, thêm cạnh `(2, 3)` trước `(0, 1)`, làm hết hạn MC `1` $\implies$ cạnh `(0, 1)` biến mất hoàn toàn khỏi `_shared`. Xóa MC `3`, thêm điểm mới $\implies$ ID mới là `4` và `_idx_to_id` vẫn tăng chặt.
7. **`test_weak_edge_physical_deletion`:** Cạnh suy giảm dưới $\alpha w_{\text{weak}}$ bị xóa hẳn khỏi `_shared` sau `cleanup()`, `n_shared_edges == 0`.
8. **`test_collapse_prevention_and_norm_cache_sync`:** Chạy 1,000 điểm 2D ngẫu nhiên với `strict_collapse=True`. Khẳng định:
   * Mọi cặp tâm phân biệt thỏa $\|c_i - c_j\|_2 \ge r - 10^{-5}$.
   * Cache `_norm_sq_buf[:_n_mcs]` khớp chính xác với `(_centers_buf[:_n_mcs] ** 2).sum(dim=1)` trong sai số $10^{-5}$.
9. **`test_non_convex_concentric_rings_prediction`:** Đĩa đặc bán kính `0.4` lồng trong vòng tròn bán kính `1.6` (2,000 điểm). Khẳng định tách đúng 2 macro-clusters, độ chính xác khớp nhãn của `predict_batch()` $\ge 95\%$, và điểm ngoại lai xa `(10.0, 10.0)` nhận nhãn `-1` khi `assign_noise=True`.
10. **`test_edge_cases_and_buffer_resize`:** Gọi `recluster()`, `predict_one()`, `predict_batch()`, `cleanup()` trên mô hình rỗng; kiểm tra mở rộng buffer (`initial_capacity=4` đẩy 200 MC) và thu nhỏ buffer sau `cleanup()`.

### Nhóm 2: Mục tiêu Benchmark Hiệu năng (Sanity Speed Check)
Viết hàm benchmark độc lập xử lý **20,000 điểm 10 chiều** ($r=0.5, \lambda=0.001, t_{\text{gap}}=1000$) trên CPU:
* Ghi nhận thông lượng (**points/sec**), thời gian trung bình cho `recluster()`, và kích thước bộ nhớ (`n_micro_clusters`, `n_shared_edges`).
* Mục tiêu tham chiếu trên CPU phổ thông: đạt tối thiểu **3,000 – 10,000 points/sec** (nhanh hơn đáng kể so với ~200–500 points/sec của bản pure-Python dict) và thời gian `recluster()` dưới **5 ms**.