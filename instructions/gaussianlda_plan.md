# Kế hoạch Triển khai Chi tiết Thuật toán Gaussian LDA

## Mô tả Mục tiêu (Goal Description)

Triển khai hoàn chỉnh, chuẩn toán học và tối ưu hiệu năng cho thuật toán **Gaussian LDA** (*"Gaussian LDA for Topic Models with Word Embeddings"*, Das, Zaheer & Dyer, ACL-IJCNLP 2015) theo đặc tả tại [gaussianlda.md](./gaussianlda.md) và sơ đồ luồng tại [algorithm_logic.md](./algorithm_logic.md).

Bản cài đặt được đóng gói thống nhất trong **1 module duy nhất** `src/clustering_test/clustering/gaussian_lda.py` (đồng bộ cấu trúc với `ogmc.py`, `dbstream.py`, `igmm.py`), kế thừa `GibbsClusterer` từ `src/clustering_test/clustering/base.py` và đăng ký vào `ClustererFactory` dưới tên `"gaussian_lda"` và `"glda"`. Module hỗ trợ:
- **Hai chế độ Collapsed Gibbs Sampling**: `sampler="cholesky"` ($O(K M^2)$) và `sampler="alias_cholesky"` ($O(K_d M^2 + S_{\text{MH}} M^2)$) dùng Vose's Alias Method kết hợp Metropolis-Hastings.
- **Đầu vào linh hoạt**: Chấp nhận cả `np.ndarray` và `torch.Tensor` (cho bảng `embeddings` đóng băng, danh sách `docs_word_ids`, hoặc danh sách ma trận vector trực tiếp `(N_d, M)`).
- **Hai chế độ suy luận/mở rộng luồng dữ liệu**: `infer_document()` (`G-LDA (fix)` giữ cố định tham số hậu nghiệm, xử lý trực tiếp từ OOV) và `partial_fit()` (`G-LDA (online)` cập nhật tiếp tham số chủ đề theo mini-batch tài liệu mới và mở rộng từ vựng động khi có vector OOV mới).

---

## Quy chuẩn Bắt buộc Khi Viết Code & Tài liệu Hàm (Function Coding Standards)

> [!IMPORTANT]
> **Quy tắc bắt buộc áp dụng cho TẤT CẢ các hàm và phương thức (cả public lẫn private) khi triển khai:**
> 1. **Type Hints đầy đủ**: Mọi tham số đầu vào và kiểu trả về phải khai báo rõ ràng bằng Python type annotations.
> 2. **Docstring / Comment ngắn gọn về tác dụng**: Ngay đầu mỗi hàm phải có docstring tóm tắt ngắn gọn tác dụng toán học/hệ thống của hàm, kích thước tensor/array đầu vào (`Input`), giá trị trả về (`Output`) và ngoại lệ có thể ném (`Raises`).
> 3. **Comment giải thích các bước logic cốt lõi**: Các bước nhạy cảm về thứ tự toán học (như downdate trước khi giảm `kappa_k`, kiểm tra hàng đợi Alias trước vòng lặp MH, bảo vệ `u == 0.0`) phải có inline comment ngắn gọn nêu rõ lý do.

> [!WARNING]
> **5 Điểm Bảo toàn Toán học & Tránh Bẫy Số học:**
> 1. **Thứ tự fallback khi `cholesky_rank1_downdate` suy biến:** Trong `TopicState.remove_vector(k, v)`, bước hạ bậc Cholesky chạy **trước** khi giảm `N_k, sum_v, sum_vvT, kappa_k, mu_k`. Tuy nhiên, nếu `diff <= 1e-12` kích hoạt fallback tính lại $\mathbf{L}_{\Psi, k}$ từ Eq. (3), phép tái tính $\boldsymbol{\Psi}_k$ bắt buộc phải thực hiện **sau** khi đã trừ thống kê của `v` khỏi `N_k, sum_v, sum_vvT` để $\mathbf{L}_{\Psi, k}$ phản ánh đúng trạng thái đã loại bỏ `v`.
> 2. **Bảo toàn Cân bằng Chi tiết (Detailed Balance) trong Metropolis-Hastings:** Chuỗi MH cho token $(d, i)$ bắt buộc khởi phát từ chủ đề cũ `k_curr = k_old`, đồng thời kiểm tra `alias_table.remaining < mh_steps` **trước** vòng lặp MH để phân phối đề xuất $q_{\text{lm}}^{\text{stale}}$ giữ cố định xuyên suốt `mh_steps` bước của cùng một token.
> 3. **Xử lý tài liệu 1 từ ($N_d = 1 \implies K_d = 0$):** Khi rút từ duy nhất của tài liệu $d$, tập `active_topics[d]` rỗng; nhánh `log_P_doc` được gán `-np.inf` và `prob_doc = 0.0` để tránh lỗi `ValueError` của `logsumexp([])`.
> 4. **Bảo vệ `rng.random() == 0.0` trong bước chấp nhận MH:** Vì `Generator.random()` thuộc nửa khoảng `[0.0, 1.0)`, kiểm tra `log_accept >= 0.0 or u == 0.0 or math.log(u) < log_accept` giúp tránh hoàn toàn `ValueError: math domain error` và `RuntimeWarning`.
> 5. **Tính `log_likelihood()` đóng dạng giải tích $O(KM + |D|K_d)$:** Tận dụng tính chất triệt tiêu vi phân giữa mật độ hậu nghiệm dự đoán Multivariate-$t$ và tích phân biên NIW–Gaussian + Dirichlet–Multinomial để tính chính xác $\log p(\mathbf{V}, \mathbf{z} \mid \boldsymbol{\alpha}, \boldsymbol{\zeta})$ từ `TopicState` mà không cần duyệt lại toàn bộ $N$ tokens.

---

## Kiến trúc Tổng thể & Luồng Dữ liệu

```mermaid
flowchart TD
    InData["Input: embeddings (V, M) & docs_word_ids<br/>hoặc docs_vecs: Sequence[(N_d, M)]<br/>(np.ndarray | torch.Tensor)"] --> Prep["Tầng 0: Chuẩn hóa sang float64/int64 contiguous<br/>& kiểm tra ràng buộc NIW prior (nu > M - 1)"]
    Prep --> State["Tầng 3: TopicState<br/>N_k, sum_v, sum_vvT, mu_k, kappa_k, nu_k, L_psi"]
    State --> Loop{"Tầng 4: Chế độ Sampler"}

    Loop -->|"cholesky"| CholMode["_sample_token_cholesky:<br/>Tính log(n_kd + alpha) + log_t_fresh<br/>cho mọi k = 0..K-1 -> logsumexp -> sample"]
    Loop -->|"alias_cholesky"| AliasMode["_sample_token_alias_cholesky:<br/>1. Rank-1 Downdate k_old (Tầng 1)<br/>2. Doc branch chính xác trên K_d active topics<br/>3. LM branch O(1) từ AliasTable[w] (Tầng 2)<br/>4. mh_steps bước Metropolis-Hastings (k_curr = k_old)<br/>5. Rank-1 Update k_new (Tầng 1)"]

    CholMode --> Drift["Mỗi recompute_every vòng lặp:<br/>recompute_cholesky() từ Eq. 3"]
    AliasMode --> Drift
    Drift --> Event["Emit EventBus 'gibbs_iteration'<br/>& lưu log_likelihood_history_"]

    Event --> OutFit["fit() / partial_fit() (G-LDA online)"]
    State --> OutFix["infer_document() (G-LDA fix, hỗ trợ OOV)<br/>& get_top_words() (vectorized BLAS dtrsm)"]
```

---

## Chi tiết Thay đổi Đề xuất & Đặc tả Toàn bộ Hàm (Proposed Changes & Function Specs)

### 1. Cấu hình Phụ thuộc Dự án

#### [MODIFY] `pyproject.toml`
Chuyển `scipy` từ nhóm tùy chọn `dev` lên `dependencies` chính thức vì `GaussianLDA` sử dụng trực tiếp `scipy.linalg.solve_triangular` và `scipy.special.{gammaln, multigammaln, logsumexp}` lúc thực thi:

```diff
 dependencies = [
     "numpy",
     "scikit-learn",
+    "scipy",
     "torch",
     "transformers",
     "tqdm",
 ]
 
 [project.optional-dependencies]
 vn = ["pyvi", "underthesea"]
 notebook = ["pandas", "jupyter"]
-dev = ["pytest", "scipy"]
+dev = ["pytest"]
```

---

### 2. Module Lõi Thuật toán Gaussian LDA

#### [NEW] `src/clustering_test/clustering/gaussian_lda.py`

Dưới đây là đặc tả đầy đủ **Tác dụng (Comment)**, **Input**, **Output**, và **Logic thực hiện** cho **từng hàm và phương thức** trong 5 tầng của module `gaussian_lda.py`:

---

#### Tầng 0: Nhóm Hàm Tiện ích Chuẩn hóa Đầu vào (`Input Validation & Conversion Helpers`)

##### 0.1. `_to_float64_2d(x: ArrayLike, *, name: str = "array", allow_empty_rows: bool = False) -> np.ndarray`
- **Comment tác dụng**: Chuyển đổi dữ liệu ma trận 2 chiều (`np.ndarray`, `torch.Tensor`, hoặc sequence lồng nhau) về mảng `np.ndarray` liên tục (`C-contiguous`) kiểu `float64` và kiểm tra tính hữu hạn số học.
- **Input**:
  - `x: ArrayLike` — Dữ liệu đầu vào kỳ vọng kích thước `(N, M)` với `M >= 1`.
  - `name: str` — Tên tham số để hiển thị rõ trong thông báo lỗi.
  - `allow_empty_rows: bool` — Nếu `False` bắt buộc `N >= 1`; nếu `True` cho phép `N == 0` (ví dụ văn bản rỗng `(0, M)`).
- **Output**:
  - `arr: np.ndarray` — Mảng 2D contiguous kiểu `np.float64`, shape `(N, M)`.
  - *Raises*: `ValueError` nếu `arr.ndim != 2`, `M < 1`, `(not allow_empty_rows and N < 1)`, hoặc có phần tử `NaN`/`Inf`.
- **Logic thực hiện**:
  1. Nếu `isinstance(x, torch.Tensor)`, tách khỏi đồ thị tính toán bằng `x = x.detach().cpu().numpy()`.
  2. Chuyển sang `arr = np.ascontiguousarray(x, dtype=np.float64)`.
  3. Kiểm tra `arr.ndim == 2`, số cột `arr.shape[1] >= 1`, điều kiện `allow_empty_rows`, và `if arr.size > 0 and not np.all(np.isfinite(arr)): raise ValueError(...)`.
  4. Trả về `arr`.

##### 0.2. `_to_float64_1d(x: ArrayLike, *, expected_dim: Optional[int] = None, name: str = "vector") -> np.ndarray`
- **Comment tác dụng**: Chuẩn hóa vector 1 chiều (như vector từ `v`, tâm tiên nghiệm `mu0`, hoặc vector `alpha`) về `np.ndarray` contiguous kiểu `float64`.
- **Input**:
  - `x: ArrayLike` — Vector 1D kỳ vọng kích thước `(D,)` với `D >= 1`.
  - `expected_dim: Optional[int]` — Số chiều bắt buộc phải khớp nếu được chỉ định.
  - `name: str` — Tên biến phục vụ báo lỗi.
- **Output**:
  - `vec: np.ndarray` — Vector 1D contiguous `np.float64`, shape `(D,)`.
  - *Raises*: `ValueError` nếu khác 1D, rỗng, lệch `expected_dim`, hoặc chứa `NaN`/`Inf`.
- **Logic thực hiện**:
  1. Nếu là `torch.Tensor`, gọi `.detach().cpu().numpy()`.
  2. Ép `vec = np.ascontiguousarray(x, dtype=np.float64)`.
  3. Kiểm tra `vec.ndim == 1`, `vec.shape[0] >= 1`, khớp `expected_dim` (nếu khác `None`), và `np.all(np.isfinite(vec))`.
  4. Trả về `vec`.

##### 0.3. `_to_word_ids_1d(doc: ArrayLike, *, vocab_size: int) -> np.ndarray`
- **Comment tác dụng**: Chuẩn hóa một tài liệu dạng danh sách chỉ số từ sang mảng 1D `int64` và xác thực toàn bộ chỉ số nằm trong phạm vi từ vựng `[0, vocab_size - 1]`.
- **Input**:
  - `doc: ArrayLike` — Mảng/danh sách/tensor 1 chiều chứa ID từ kiểu số nguyên, độ dài `N_d >= 0`.
  - `vocab_size: int` — Kích thước từ vựng hiện hành `V >= 1`.
- **Output**:
  - `ids: np.ndarray` — Mảng 1D contiguous kiểu `np.int64`, shape `(N_d,)`.
  - *Raises*: `ValueError` nếu đầu vào không phải 1D, mang kiểu boolean/số thực không nguyên, hoặc có ID `< 0` hay `>= vocab_size`.
- **Logic thực hiện**:
  1. Nếu là `torch.Tensor`, chuyển qua `.detach().cpu().numpy()`; ngược lại bọc `np.asarray(doc)`.
  2. Nếu mảng rỗng `arr.size == 0` và `arr.ndim == 1`, trả về `np.empty((0,), dtype=np.int64)`.
  3. Kiểm tra `arr.ndim == 1` và `np.issubdtype(arr.dtype, np.integer)` (chặn kiểu `bool` hoặc `float`).
  4. Chuyển sang `ids = np.ascontiguousarray(arr, dtype=np.int64)`, kiểm tra `ids.min() >= 0` và `ids.max() < vocab_size`, trả về `ids`.

---

#### Tầng 1: Toán tử Cholesky & Mật độ Multivariate-$t$ (`Cholesky & Student-t Primitives`)

##### 1.1. `cholesky_rank1_update(L: np.ndarray, u: np.ndarray) -> np.ndarray`
- **Comment tác dụng**: Tính nhân tử Cholesky tam giác dưới mới $\tilde{\mathbf{L}}$ thỏa mãn $\tilde{\mathbf{L}}\tilde{\mathbf{L}}^\top = \mathbf{L}\mathbf{L}^\top + \mathbf{u}\mathbf{u}^\top$ trong thời gian $O(M^2)$ không cần phân rã lại từ đầu.
- **Input**:
  - `L: np.ndarray` — Ma trận Cholesky tam giác dưới kích thước `(M, M)`, kiểu `float64`, đường chéo dương chặt (`L[k, k] > 0`).
  - `u: np.ndarray` — Vector cập nhật hạng-1 kích thước `(M,)`, kiểu `float64`.
- **Output**:
  - `L_out: np.ndarray` — Ma trận tam giác dưới mới kích thước `(M, M)`, kiểu `float64` (bản sao độc lập, không ghi đè `L` đầu vào).
  - *Raises*: `ValueError` nếu sai kích thước hoặc tồn tại phần tử đường chéo `L[k, k] <= 0`.
- **Logic thực hiện**:
  1. Xác thực `L.ndim == 2`, `L.shape[0] == L.shape[1] == M >= 1`, và `u.shape == (M,)`.
  2. Khởi tạo bản sao `L_out = np.array(L, dtype=np.float64, copy=True)` và vector làm việc `x = np.array(u, dtype=np.float64, copy=True)`.
  3. Duyệt `k` từ `0` đến `M - 1`:
     - Kiểm tra `l_kk = L_out[k, k] > 0.0`.
     - Tính bán kính Givens `r = math.hypot(l_kk, x[k])` (chống tràn số khi bình phương), `c = r / l_kk`, `s = x[k] / l_kk`, gán `L_out[k, k] = r`.
     - Nếu `k + 1 < M`: cập nhật cột dưới đường chéo `L_out[k + 1:, k] = (L_out[k + 1:, k] + s * x[k + 1:]) / c`, sau đó cập nhật phần dư `x[k + 1:] = c * x[k + 1:] - s * L_out[k + 1:, k]` (sử dụng `L_out[k + 1:, k]` vừa cập nhật theo công thức Seeger).
  4. Trả về `L_out`.

##### 1.2. `cholesky_rank1_downdate(L: np.ndarray, u: np.ndarray) -> np.ndarray`
- **Comment tác dụng**: Tính nhân tử Cholesky tam giác dưới mới $\tilde{\mathbf{L}}$ thỏa mãn $\tilde{\mathbf{L}}\tilde{\mathbf{L}}^\top = \mathbf{L}\mathbf{L}^\top - \mathbf{u}\mathbf{u}^\top$ trong thời gian $O(M^2)$, phát hiện sớm suy biến xác định dương.
- **Input**:
  - `L: np.ndarray` — Ma trận Cholesky tam giác dưới `(M, M)`, kiểu `float64`, `L[k, k] > 0`.
  - `u: np.ndarray` — Vector hạ bậc hạng-1 kích thước `(M,)`, kiểu `float64`.
- **Output**:
  - `L_out: np.ndarray` — Ma trận tam giác dưới mới `(M, M)`, kiểu `float64`.
  - *Raises*: `ValueError` nếu sai kích thước, `L[k, k] <= 0`, hoặc `L[k, k]**2 - x[k]**2 <= 1e-12` (mất tính xác định dương).
- **Logic thực hiện**:
  1. Xác thực kích thước `(M, M)` và `(M,)`; tạo bản sao `L_out` và `x` kiểu `float64` (nhằm đảm bảo `L` gốc không bao giờ bị biến đổi dở dang nếu ném ngoại lệ ở vòng lặp giữa).
  2. Duyệt `k` từ `0` đến `M - 1`:
     - Tính `l_kk = L_out[k, k]`, `diff = l_kk * l_kk - x[k] * x[k]`.
     - Nếu `l_kk <= 0.0` hoặc `diff <= 1e-12`: ném `ValueError("Cholesky downdate failed: matrix lost positive definiteness.")`.
     - Tính `r = math.sqrt(diff)`, `c = r / l_kk`, `s = x[k] / l_kk`, gán `L_out[k, k] = r`.
     - Nếu `k + 1 < M`: cập nhật `L_out[k + 1:, k] = (L_out[k + 1:, k] - s * x[k + 1:]) / c` rồi cập nhật `x[k + 1:] = c * x[k + 1:] - s * L_out[k + 1:, k]`.
  3. Trả về `L_out`.

##### 1.3. `log_multivariate_t(v: np.ndarray, mu_k: np.ndarray, L_psi: np.ndarray, kappa_k: float, nu_k: float) -> float`
- **Comment tác dụng**: Tính mật độ log hậu nghiệm dự đoán Multivariate Student-$t$ (Eq. 1 & 2) cho một vector từ đơn lẻ trong thời gian $O(M^2)$ trực tiếp từ $\mathbf{L}_{\Psi, k}$.
- **Input**:
  - `v: np.ndarray` — Vector nhúng từ kích thước `(M,)`, kiểu `float64`.
  - `mu_k: np.ndarray` — Tâm hậu nghiệm chủ đề $k$ kích thước `(M,)`, kiểu `float64`.
  - `L_psi: np.ndarray` — Nhân tử Cholesky tam giác dưới của $\boldsymbol{\Psi}_k$ kích thước `(M, M)`, kiểu `float64`.
  - `kappa_k: float` — Tham số co giãn tâm hậu nghiệm (`> 0`).
  - `nu_k: float` — Bậc tự do Inverse-Wishart hậu nghiệm (`> M - 1`).
- **Output**:
  - `log_pdf: float` — Giá trị mật độ log $\log t_{\nu'}(\mathbf{v} \mid \boldsymbol{\mu}_k, c_k \boldsymbol{\Psi}_k)$.
  - *Raises*: `ValueError` nếu `kappa_k <= 0` hoặc `nu_k <= M - 1`.
- **Logic thực hiện**:
  1. Lấy `M = v.shape[0]`, tính bậc tự do hiệu dụng `df = nu_k - M + 1.0`; nếu `df <= 0.0` hoặc `kappa_k <= 0.0` ném `ValueError`.
  2. Tính hệ số tỷ lệ `c_k = (kappa_k + 1.0) / (kappa_k * df)`.
  3. Tính `log_det_sigma = M * math.log(c_k) + 2.0 * float(np.sum(np.log(np.diagonal(L_psi))))` trong $O(M)$.
  4. Giải hệ tam giác dưới `x = solve_triangular(L_psi, v - mu_k, lower=True, check_finite=False)` (không copy/nhân ma trận `L_psi`), tính dạng toàn phương `quad = float(np.dot(x, x)) / c_k`.
  5. Trả về `float(gammaln(0.5 * (df + M)) - gammaln(0.5 * df) - 0.5 * M * math.log(df * math.pi) - 0.5 * log_det_sigma - 0.5 * (df + M) * math.log1p(quad / df))` (dùng hằng số thực `0.5` để tránh lỗi chia nguyên khi `M` lẻ).

##### 1.4. `log_multivariate_t_batch(V: np.ndarray, mu_k: np.ndarray, L_psi: np.ndarray, kappa_k: float, nu_k: float) -> np.ndarray`
- **Comment tác dụng**: Tính vector hóa mật độ log Multivariate Student-$t$ cho một ma trận `B` vector đối với cùng chủ đề $k$ chỉ bằng một lời gọi LAPACK `dtrsm` duy nhất.
- **Input**:
  - `V: np.ndarray` — Ma trận các vector từ kích thước `(B, M)`, kiểu `float64` (`B >= 0`).
  - `mu_k: np.ndarray` `(M,)`, `L_psi: np.ndarray` `(M, M)`, `kappa_k: float` (`> 0`), `nu_k: float` (`> M - 1`).
- **Output**:
  - `log_pdfs: np.ndarray` — Vector kết quả kích thước `(B,)`, kiểu `float64`.
- **Logic thực hiện**:
  1. Nếu `V.shape[0] == 0`, trả về `np.empty((0,), dtype=np.float64)`.
  2. Tính `df = nu_k - M + 1.0`, `c_k = (kappa_k + 1.0) / (kappa_k * df)`, `log_det_sigma = M * math.log(c_k) + 2.0 * float(np.sum(np.log(np.diagonal(L_psi))))`.
  3. Tiền tính hằng số độc lập với vector `const_term = float(gammaln(0.5 * (df + M)) - gammaln(0.5 * df) - 0.5 * M * math.log(df * math.pi) - 0.5 * log_det_sigma)`.
  4. Giải đồng thời `X = solve_triangular(L_psi, (V - mu_k).T, lower=True, check_finite=False)` (shape `(M, B)`), tính `quad = np.einsum("ij,ij->j", X, X) / c_k` (shape `(B,)`).
  5. Trả về `const_term - 0.5 * (df + M) * np.log1p(quad / df)`.

---

#### Tầng 2: Bảng Lấy mẫu Vose (`class AliasTable`)

##### 2.1. `AliasTable.__init__(self, weights: Optional[ArrayLike] = None, *, is_log: bool = False, queue_capacity: Optional[int] = None) -> None`
- **Comment tác dụng**: Khởi tạo đối tượng bảng Vose Alias lưu trữ cấu trúc lấy mẫu rời rạc $O(1)$ cùng thông tin phân phối ngôn ngữ cũ $q_{\text{lm}}^{\text{stale}}$.
- **Input**:
  - `weights: Optional[ArrayLike]` — Mảng trọng số dương hoặc log-trọng số kích thước `(K,)` nếu muốn dựng bảng ngay lúc khởi tạo.
  - `is_log: bool` — `True` nếu `weights` là log-trọng số chưa chuẩn hóa; `False` nếu là trọng số xác suất dương.
  - `queue_capacity: Optional[int]` — Sức chứa hàng đợi mẫu rút sẵn (mặc định bằng `K`).
- **Output**: `None`.
- **Logic thực hiện**: Khởi tạo các thuộc tính `K = 0`, `prob`, `alias`, `log_q_stale`, `log_Q = -math.inf`, `_queue`, `_cursor = 0`, `_queue_capacity = queue_capacity`; nếu `weights is not None` gọi `self.build(weights, is_log=is_log)`.

##### 2.2. `AliasTable.build(self, weights: ArrayLike, *, is_log: bool = False, rng: Optional[np.random.Generator] = None) -> AliasTable`
- **Comment tác dụng**: Dựng bảng `prob` và `alias` trong thời gian tuyến tính $O(K)$ theo thuật toán Vose, giữ nguyên thang đo gốc của `log_q_stale` và `log_Q`, đồng thời nạp sẵn hàng đợi mẫu nếu truyền `rng`.
- **Input**:
  - `weights: ArrayLike` — Vector trọng số kích thước `(K,)` với `K >= 1`.
  - `is_log: bool` — Cờ chỉ định `weights` đang ở miền log hay miền tuyến tính.
  - `rng: Optional[np.random.Generator]` — Bộ sinh số ngẫu nhiên để rút sẵn một lô mẫu vào hàng đợi khấu hao.
- **Output**:
  - `self: AliasTable` — Chính đối tượng đã dựng xong bảng.
  - *Raises*: `ValueError` nếu `weights` rỗng, khác 1D, chứa `NaN`/`Inf`, hoặc có trọng số âm / tổng `<= 0` (khi `is_log=False`).
- **Logic thực hiện**:
  1. Chuẩn hóa `w_arr = _to_float64_1d(weights, name="weights")`, lấy `K = w_arr.shape[0]`.
  2. Nếu `is_log=True`: lưu bản gốc chưa dịch chuyển `self.log_q_stale = w_arr.copy()`, tính `self.log_Q = float(logsumexp(w_arr))`, chuẩn hóa xác suất `p = np.exp(w_arr - self.log_Q)`. Ngược lại (`is_log=False`): kiểm tra `np.all(w_arr >= 0.0)` và `total = float(np.sum(w_arr)) > 0.0`, đặt `p = w_arr / total`, `self.log_Q = math.log(total)`, `self.log_q_stale = np.where(w_arr > 0.0, np.log(np.maximum(w_arr, 1e-300)), -np.inf)`.
  3. Khởi tạo `prob = np.zeros(K, dtype=np.float64)`, `alias = np.zeros(K, dtype=np.int64)`, nhân `scaled = p * K`.
  4. Phân hoạch chỉ số vào 2 ngăn xếp `small = [i for i, val in enumerate(scaled) if val < 1.0]` và `large = [i for i, val in enumerate(scaled) if val >= 1.0]`.
  5. Khi `small` và `large` cùng khác rỗng: pop `l = small.pop()`, `g = large.pop()`, gán `prob[l] = scaled[l]`, `alias[l] = g`, cập nhật `scaled[g] = (scaled[g] + scaled[l]) - 1.0`, đẩy `g` vào `small` nếu `scaled[g] < 1.0` ngược lại đẩy vào `large`.
  6. Với mọi chỉ số còn sót trong `large` và `small`: gán `prob[idx] = 1.0`, `alias[idx] = idx`.
  7. Nếu `rng is not None`, gọi `self.refill_queue(rng)` để rút sẵn `cap = self._queue_capacity or K` mẫu; ngược lại đặt hàng đợi rỗng. Trả về `self`.

##### 2.3. `AliasTable.sample(self, rng: np.random.Generator) -> int`
- **Comment tác dụng**: Rút trực tiếp 1 mẫu rời rạc từ bảng Alias trong thời gian hằng số $O(1)$.
- **Input**: `rng: np.random.Generator` — Bộ sinh số ngẫu nhiên.
- **Output**: `k: int` — Chỉ số chủ đề thuộc `[0, K - 1]`.
- **Logic thực hiện**: Chọn cột đều `col = int(rng.integers(0, self.K))` và tung đồng xu `u = float(rng.random())`; trả về `col` nếu `u < self.prob[col]`, ngược lại trả về `int(self.alias[col])`.

##### 2.4. `AliasTable.sample_many(self, size: int, rng: np.random.Generator) -> np.ndarray`
- **Comment tác dụng**: Rút vector hóa `size` mẫu độc lập từ bảng Alias trong một lần gọi mảng.
- **Input**: `size: int` (`>= 0`); `rng: np.random.Generator`.
- **Output**: `samples: np.ndarray` — Mảng 1D `int64` kích thước `(size,)` chứa các chỉ số trong `[0, K - 1]`.
- **Logic thực hiện**: Sinh `cols = rng.integers(0, self.K, size=size)` và `u = rng.random(size=size)`; trả về `np.where(u < self.prob[cols], cols, self.alias[cols]).astype(np.int64, copy=False)`.

##### 2.5. `AliasTable.refill_queue(self, rng: np.random.Generator) -> None`, `AliasTable.remaining` (`@property -> int`), và `AliasTable.draw_queued(self) -> int`
- **Comment tác dụng**: Quản lý hàng đợi `K` mẫu rút sẵn để phục vụ lấy mẫu khấu hao $O(1)$ không tốn chi phí gọi RNG đơn lẻ trên từng bước MH.
- **Input**: `rng: np.random.Generator` (cho `refill_queue`); không tham số cho `remaining` và `draw_queued`.
- **Output**: `refill_queue -> None`; `remaining -> int` (số mẫu còn dùng được); `draw_queued -> int` (mẫu tiếp theo trong `[0, K - 1]`, ném `RuntimeError` nếu `remaining <= 0`).
- **Logic thực hiện**: `refill_queue` gán `self._queue = self.sample_many(self._queue_capacity or self.K, rng)` và `self._cursor = 0`; `remaining` trả về `len(self._queue) - self._cursor`; `draw_queued` đọc `int(self._queue[self._cursor])` rồi tăng `_cursor += 1`.

---

#### Tầng 3: Quản lý Tham số Hậu nghiệm NIW (`class TopicState`)

##### 3.1. `TopicState.__init__(self, n_topics: int, dim: int, *, kappa0: float = 0.1, nu0: Optional[float] = None, mu0: Optional[ArrayLike] = None, Psi0: Optional[ArrayLike] = None, psi_scale: float = 3.0) -> None`
- **Comment tác dụng**: Khởi tạo bộ nhớ thống kê đủ và các tham số hậu nghiệm Normal-Inverse-Wishart (NIW) cho toàn bộ $K$ chủ đề.
- **Input**:
  - `n_topics: int` (`K >= 1`), `dim: int` (`M >= 1`).
  - `kappa0: float` (`> 0`, mặc định `0.1`), `nu0: Optional[float]` (`> M - 1`, mặc định `float(M + 2)`).
  - `mu0: Optional[ArrayLike]` shape `(M,)` (mặc định `np.zeros(M)`).
  - `Psi0: Optional[ArrayLike]` shape `(M, M)` đối xứng xác định dương (mặc định `psi_scale * np.eye(M)` với `psi_scale > 0`).
- **Output**: `None`. *Raises*: `ValueError` nếu bất kỳ siêu tham số nào vi phạm điều kiện toán học hoặc `Psi0` không SPD.
- **Logic thực hiện**:
  1. Kiểm tra `K >= 1`, `M >= 1`, `kappa0 > 0`, gán `nu0 = float(M + 2) if nu0 is None else float(nu0)` và kiểm tra `nu0 > M - 1`.
  2. Chuẩn hóa `mu0` shape `(M,)` và `Psi0` shape `(M, M)`; kiểm tra đối xứng `np.allclose(Psi0, Psi0.T, atol=1e-10)`, ép `Psi0 = 0.5 * (Psi0 + Psi0.T)`, và tính `L_psi0 = np.linalg.cholesky(Psi0)` (ném `ValueError` nếu `LinAlgError`).
  3. Tiền tính `_prior_outer = kappa0 * np.outer(mu0, mu0)` và `_kappa0_mu0 = kappa0 * mu0`.
  4. Cấp phát `N_k` `(K,) int64`, `sum_v` `(K, M) float64`, `sum_vvT` `(K, M, M) float64`, `kappa_k = np.full(K, kappa0)`, `nu_k = np.full(K, nu0)`, `mu_k = np.tile(mu0, (K, 1))`, `L_psi = np.tile(L_psi0, (K, 1, 1))`.

##### 3.2. `TopicState.reset_from_assignments(self, embeddings: np.ndarray, docs_word_ids: Sequence[np.ndarray], assignments: Sequence[np.ndarray]) -> None`
- **Comment tác dụng**: Tính gộp toàn bộ thống kê đủ (`N_k`, `sum_v`, `sum_vvT`, `mu_k`, `L_psi`) từ tập nhãn khởi tạo ban đầu bằng toán tử ma trận BLAS.
- **Input**: `embeddings: np.ndarray` `(V, M)`, `docs_word_ids: Sequence[np.ndarray]`, `assignments: Sequence[np.ndarray]` cùng số tài liệu và độ dài từng tài liệu.
- **Output**: `None` (ghi đè toàn bộ thống kê của `self`).
- **Logic thực hiện**:
  1. Đặt `N_k.fill(0)`, `sum_v.fill(0.0)`, `sum_vvT.fill(0.0)`.
  2. Nếu có ít nhất 1 token trong corpus: nối phẳng `all_words = np.concatenate(non_empty_docs)` và `all_z = np.concatenate(non_empty_z)`; với mỗi chủ đề `k = 0 .. K - 1`, lọc `w_k = all_words[all_z == k]`, nếu `len(w_k) > 0` lấy `V_k = embeddings[w_k]`, gán `N_k[k] = len(w_k)`, `sum_v[k] = V_k.sum(axis=0)`, `sum_vvT[k] = V_k.T @ V_k`.
  3. Cập nhật `kappa_k = kappa0 + N_k`, `nu_k = nu0 + N_k`, `mu_k = (_kappa0_mu0[None, :] + sum_v) / kappa_k[:, None]`, và gọi `self.recompute_cholesky()` cho mọi chủ đề.

##### 3.3. `TopicState.add_vector(self, k: int, v: np.ndarray) -> None`
- **Comment tác dụng**: Gán thêm một vector `v` vào chủ đề `k`, cập nhật thống kê hậu nghiệm và nâng bậc hạng-1 cho `L_psi[k]` (Eq. 4).
- **Input**: `k: int` (`0 <= k < K`); `v: np.ndarray` shape `(M,)`, `float64`.
- **Output**: `None`.
- **Logic thực hiện**:
  1. Tăng `N_k[k] += 1`, cộng `sum_v[k] += v` và `sum_vvT[k] += np.outer(v, v)`.
  2. Tính chính xác `kappa_new = kappa0 + N_k[k]`, `nu_new = nu0 + N_k[k]`, gán `kappa_k[k] = kappa_new`, `nu_k[k] = nu_new`, và tính `mu_k[k] = (_kappa0_mu0 + sum_v[k]) / kappa_new`.
  3. **Sau** khi đã cập nhật `kappa_k[k]` và `mu_k[k]`, tính `u = math.sqrt(kappa_new / (kappa_new - 1.0)) * (mu_k[k] - v)` và cập nhật `L_psi[k] = cholesky_rank1_update(L_psi[k], u)`.

##### 3.4. `TopicState.remove_vector(self, k: int, v: np.ndarray) -> None`
- **Comment tác dụng**: Rút một vector `v` khỏi chủ đề `k`, hạ bậc hạng-1 `L_psi[k]` (Footnote 2) kèm fallback tái phân rã an toàn từ Eq. (3) nếu gặp suy biến số học.
- **Input**: `k: int` (`0 <= k < K` đang có `N_k[k] >= 1`); `v: np.ndarray` shape `(M,)`, `float64`.
- **Output**: `None`. *Raises*: `ValueError` nếu `N_k[k] <= 0`.
- **Logic thực hiện**:
  1. Kiểm tra `N_k[k] >= 1` (đảm bảo `kappa_k[k] >= kappa0 + 1.0 > 1.0`).
  2. **Trước** khi giảm `kappa_k[k]` và `mu_k[k]`, tính `u = math.sqrt(kappa_k[k] / (kappa_k[k] - 1.0)) * (mu_k[k] - v)` và thử gọi `L_down = cholesky_rank1_downdate(L_psi[k], u)` trong khối `try...except ValueError` (ghi nhận cờ `downdate_failed`).
  3. Giảm `N_k[k] -= 1`; nếu `N_k[k] == 0` xóa sạch `sum_v[k].fill(0.0)` và `sum_vvT[k].fill(0.0)`, ngược lại cập nhật `sum_v[k] -= v` và `sum_vvT[k] -= np.outer(v, v)`.
  4. Tính lại `kappa_k[k] = kappa0 + N_k[k]`, `nu_k[k] = nu0 + N_k[k]`, `mu_k[k] = (_kappa0_mu0 + sum_v[k]) / kappa_k[k]`.
  5. Nếu `downdate_failed` hoặc `N_k[k] == 0`, gọi `self.recompute_cholesky(k)` (tính trên thống kê **đã loại bỏ** `v`); ngược lại gán `L_psi[k] = L_down`.

##### 3.5. `TopicState.compute_psi(self, k: int) -> np.ndarray`
- **Comment tác dụng**: Tính trực tiếp ma trận tỷ lệ hậu nghiệm $\boldsymbol{\Psi}_k$ từ thống kê đủ theo Eq. (3).
- **Input**: `k: int` (`0 <= k < K`).
- **Output**: `Psi_k: np.ndarray` — Ma trận đối xứng xác định dương kích thước `(M, M)`, kiểu `float64`.
- **Logic thực hiện**: Nếu `N_k[k] == 0`, trả về `Psi0.copy()`; ngược lại tính `Psi = Psi0 + sum_vvT[k] + _prior_outer - kappa_k[k] * np.outer(mu_k[k], mu_k[k])` và ép đối xứng `0.5 * (Psi + Psi.T)`.

##### 3.6. `TopicState.recompute_cholesky(self, k: Optional[int] = None) -> None`
- **Comment tác dụng**: Tái tính nhân tử Cholesky `L_psi` trực tiếp từ `compute_psi` để loại bỏ sai số trôi dấu phẩy động sau nhiều vòng lặp Gibbs.
- **Input**: `k: Optional[int] = None` — Chỉ số chủ đề cụ thể cần làm mới, hoặc `None` để làm mới toàn bộ $K$ chủ đề.
- **Output**: `None`.
- **Logic thực hiện**: Duyệt qua `[k]` (nếu `k is not None`) hoặc `range(K)`: nếu `N_k[idx] == 0` chép thẳng `mu_k[idx] = mu0.copy()`, `L_psi[idx] = L_psi0.copy()`; ngược lại tính `Psi = self.compute_psi(idx)` và gọi `np.linalg.cholesky(Psi)` (kèm lưới bảo vệ cộng `jitter * np.eye(M)` với `jitter = 1e-12 * 10**attempt` tối đa 6 lần nếu hủy số học cực đoan).

##### 3.7. `TopicState.posterior_covariance(self, k: int) -> np.ndarray`
- **Comment tác dụng**: Trả về hiệp phương sai hậu nghiệm ước lượng $\boldsymbol{\Sigma}_k = \frac{\boldsymbol{\Psi}_k}{\nu_k - M + 1}$ (Eq. 2) của chủ đề `k`.
- **Input**: `k: int` (`0 <= k < K`).
- **Output**: `Sigma_k: np.ndarray` shape `(M, M)`, kiểu `float64`.
- **Logic thực hiện**: Tính `Psi_k = L_psi[k] @ L_psi[k].T`, ép đối xứng `0.5 * (Psi_k + Psi_k.T)` và chia cho `(nu_k[k] - M + 1.0)`.

---

#### Tầng 4: Lớp Mô hình `GaussianLDA(GibbsClusterer)`

##### 4.1. `GaussianLDA.__init__(self, n_topics: int = 10, embeddings: Optional[ArrayLike] = None, *, alpha: Optional[Union[float, ArrayLike]] = None, kappa: float = 0.1, nu: Optional[float] = None, mu0: Optional[Union[Literal["zero", "mean"], ArrayLike]] = "zero", psi_scale: float = 3.0, Psi0: Optional[ArrayLike] = None, sampler: Literal["cholesky", "alias_cholesky"] = "alias_cholesky", mh_steps: int = 2, recompute_every: int = 10, seed: Optional[int] = 42, event_bus: Optional[ClusterEventBus] = None) -> None`
- **Comment tác dụng**: Khởi tạo mô hình Gaussian LDA, xác thực toàn bộ siêu tham số Bayes & MCMC, và đăng ký hệ thống sự kiện `ClusterEventBus`.
- **Input**:
  - `n_topics: int` (`K >= 1`, mặc định `10`).
  - `embeddings: Optional[ArrayLike]` — Bảng từ vựng nhúng `(V, M)` (`np.ndarray` hoặc `torch.Tensor`), có thể truyền ở đây hoặc truyền lúc `fit()`.
  - `alpha: Optional[Union[float, ArrayLike]]` — Tiên nghiệm Dirichlet (scalar dương hoặc vector `(K,)` dương; mặc định `1.0 / K`).
  - `kappa: float` (`> 0`, mặc định `0.1`), `nu: Optional[float]` (`> M - 1`, mặc định `M + 2.0`), `mu0` (`"zero"`, `"mean"`, hoặc vector `(M,)`), `psi_scale: float` (`> 0`, mặc định `3.0`), `Psi0: Optional[ArrayLike]` `(M, M)`.
  - `sampler: Literal["cholesky", "alias_cholesky"]` (mặc định `"alias_cholesky"`), `mh_steps: int` (`>= 1`, mặc định `2`), `recompute_every: int` (`>= 0`, mặc định `10`), `seed: Optional[int]` (mặc định `42`), `event_bus: Optional[ClusterEventBus]`.
- **Output**: `None`. *Raises*: `ValueError` nếu bất kỳ siêu tham số nào ngoài miền hợp lệ.
- **Logic thực hiện**: Gọi `super().__init__(event_bus=event_bus)`, kiểm tra hợp lệ các siêu tham số, chuẩn hóa `alpha_vec` shape `(K,)`, `_log_alpha = np.log(alpha_vec)`, `alpha_sum = float(alpha_vec.sum())`, khởi tạo `self.rng = np.random.default_rng(seed)`, chuẩn hóa `embeddings` nếu đã cung cấp, và đặt cờ `self.is_fitted_ = False`.

##### 4.2. `GaussianLDA._prepare_corpus(self, data: Any, *, embeddings: Optional[ArrayLike] = None, new_embeddings: Optional[ArrayLike] = None, allow_vocab_init: bool = True) -> list[np.ndarray]`
- **Comment tác dụng**: Chuẩn hóa đầu vào tài liệu đa định dạng (`docs_word_ids` hoặc danh sách ma trận vector `docs_vecs` `(N_d, M)`) về danh sách mảng ID từ `int64` thống nhất và đồng bộ bảng `self.embeddings`.
- **Input**: `data` (sequence các mảng 1D ID từ hoặc các ma trận 2D `(N_d, M)`), `embeddings: Optional[ArrayLike]`, `new_embeddings: Optional[ArrayLike]` (mở rộng từ vựng mới khi học online), `allow_vocab_init: bool`.
- **Output**: `docs_ids: list[np.ndarray]` — Danh sách mảng 1D `int64` cho từng tài liệu. *Raises*: `ValueError` nếu thiếu `embeddings` khi truyền ID từ, sai số chiều `M`, hoặc corpus rỗng.
- **Logic thực hiện**:
  1. Cập nhật `self.embeddings` nếu truyền `embeddings` (`allow_vocab_init=True`); nếu truyền `new_embeddings` thì kiểm tra khớp chiều `M`, nối `np.vstack([self.embeddings, new_emb])` và mở rộng danh sách `_alias_tables` tương ứng.
  2. Kiểm tra phần tử đầu tiên không rỗng trong `data`: nếu có dạng ma trận 2D `(N_d, M)`, tự động gom các vector vào `self.embeddings` (tạo mới hoặc nối thêm vào cuối bảng hiện có) và sinh mảng chỉ số liên tiếp `np.arange(start, start + N_d, dtype=np.int64)` cho từng tài liệu.
  3. Nếu các phần tử là mảng 1D, gọi `_to_word_ids_1d(doc, vocab_size=V)` cho từng tài liệu và trả về danh sách.

##### 4.3. `GaussianLDA._active_add(self, d: int, k: int) -> None` & `GaussianLDA._active_remove(self, d: int, k: int) -> None`
- **Comment tác dụng**: Thêm hoặc xóa chủ đề `k` khỏi danh sách chủ đề đang hoạt động (`n_kd[d, k] > 0`) của tài liệu `d` trong $O(1)$ bằng mảng hoán đổi phần tử cuối (**Swap-with-Last**) đảm bảo tính tất định.
- **Input**: `d: int` (chỉ số tài liệu), `k: int` (chỉ số chủ đề).
- **Output**: `None`.
- **Logic thực hiện**:
  - `_active_add(d, k)`: Khi `_active_pos[d, k] == -1`, lấy `idx = _active_len[d]`, gán `_active_ks[d, idx] = k`, `_active_pos[d, k] = idx`, tăng `_active_len[d] += 1`.
  - `_active_remove(d, k)`: Lấy `pos = _active_pos[d, k]`, `last_idx = _active_len[d] - 1`, `last_k = _active_ks[d, last_idx]`; chép `last_k` đè lên `pos`, cập nhật `_active_pos[d, last_k] = pos`, xóa `_active_pos[d, k] = -1`, giảm `_active_len[d] -= 1`.

##### 4.4. `GaussianLDA._get_log_t_cached(self, k: int, v: np.ndarray) -> float`
- **Comment tác dụng**: Tính hoặc đọc từ bộ nhớ đệm theo nhãn thời gian (`_token_stamp`) giá trị `log_multivariate_t` của chủ đề `k` tại vector hiện tại `v`, tránh giải lặp `solve_triangular` trong cùng một bước lấy mẫu token.
- **Input**: `k: int` (`0 <= k < K`), `v: np.ndarray` shape `(M,)`.
- **Output**: `val: float` — Mật độ log Student-$t$ hiện hành của chủ đề `k` tại `v`.
- **Logic thực hiện**: Nếu `_log_t_stamp_arr[k] == self._token_stamp` trả về ngay `float(_log_t_val_arr[k])`; ngược lại tính `val = log_multivariate_t(v, ts.mu_k[k], ts.L_psi[k], ts.kappa_k[k], ts.nu_k[k])`, lưu `_log_t_val_arr[k] = val`, `_log_t_stamp_arr[k] = self._token_stamp`, và trả về `val`.

##### 4.5. `GaussianLDA._rebuild_alias_table(self, w: int) -> AliasTable`
- **Comment tác dụng**: Xây lại `AliasTable` cho từ vựng `w` dựa trên tham số chủ đề hiện tại và rút sẵn `K` mẫu đề xuất.
- **Input**: `w: int` (`0 <= w < V`).
- **Output**: `table: AliasTable` — Bảng Alias vừa làm mới của từ `w`.
- **Logic thực hiện**: Lấy `v = self.embeddings[w]`; tính `lt = _get_log_t_cached(k, v)` và `log_q[k] = _log_alpha[k] + lt` cho mọi `k = 0 .. K - 1`; khởi tạo (nếu chưa có) và gọi `table.build(log_q, is_log=True, rng=self.rng)`, trả về `table`.

##### 4.6. `GaussianLDA._sample_token_cholesky(self, d: int, v: np.ndarray) -> int`
- **Comment tác dụng**: Bốc thăm chủ đề mới cho 1 token bằng phân phối điều kiện chính xác trên toàn bộ $K$ chủ đề (`sampler="cholesky"`, độ phức tạp $O(K M^2)$).
- **Input**: `d: int` (chỉ số tài liệu sau khi đã trừ `n_kd[d, k_old]`), `v: np.ndarray` shape `(M,)` (sau khi đã rút khỏi `topic_state`).
- **Output**: `k_new: int` — Nhãn chủ đề mới thuộc `[0, K - 1]`.
- **Logic thực hiện**:
  1. Tính mảng `log_p` độ dài `K`: `log_p[k] = math.log(self._n_kd[d, k] + self.alpha_vec[k]) + log_multivariate_t(v, ts.mu_k[k], ts.L_psi[k], ts.kappa_k[k], ts.nu_k[k])`.
  2. Chuẩn hóa bằng `probs = np.exp(log_p - logsumexp(log_p))`.
  3. Rút ngẫu nhiên theo phân phối rời rạc `u = float(self.rng.random())`, `k_new = int(np.searchsorted(np.cumsum(probs), u, side="right"))`, trả về `min(k_new, self.K - 1)`.

##### 4.7. `GaussianLDA._sample_token_alias_cholesky(self, d: int, w: int, v: np.ndarray, k_old: int) -> int`
- **Comment tác dụng**: Bốc thăm chủ đề mới cho 1 token bằng tổ hợp nhánh tài liệu thưa $K_d$ và bảng Alias + Metropolis-Hastings (`sampler="alias_cholesky"`, độ phức tạp $O(K_d M^2 + S_{\text{MH}} M^2)$).
- **Input**: `d: int` (chỉ số tài liệu), `w: int` (word ID), `v: np.ndarray` `(M,)`, `k_old: int` (nhãn chủ đề vừa rút của token).
- **Output**: `k_new: int` — Nhãn chủ đề mới thuộc `[0, K - 1]`.
- **Logic thực hiện**:
  1. Tăng `self._token_stamp += 1` để làm sạch cache mật độ `log_t` trong $O(1)$.
  2. Lấy `table = self._alias_tables[w]`; nếu `table is None` hoặc `table.remaining < self.mh_steps`, gọi `table = self._rebuild_alias_table(w)` **trước** khi vào vòng lặp MH.
  3. Lấy lát cắt các chủ đề đang xuất hiện trong tài liệu `d`: `k_d_len = self._active_len[d]`, `ks = self._active_ks[d, :k_d_len]`.
  4. Nếu `k_d_len > 0`: tính `log_p_doc[idx] = math.log(self._n_kd[d, k]) + self._get_log_t_cached(k, v)` cho từng `k` trong `ks`, tính `log_P_doc = float(logsumexp(log_p_doc))`, `doc_probs = np.exp(log_p_doc - log_P_doc)`, và xác suất chọn nhánh tài liệu `prob_doc = math.exp(log_P_doc - float(np.logaddexp(log_P_doc, table.log_Q)))`. Nếu `k_d_len == 0` (tài liệu 1 từ): đặt `prob_doc = 0.0`.
  5. Đặt trạng thái khởi đầu chuỗi MH `k_curr = k_old`. Lặp `self.mh_steps` bước:
     - Đề xuất `k_prop`: nếu `k_d_len > 0` và `self.rng.random() < prob_doc`, rút từ `ks` theo `doc_probs`; ngược lại rút `k_prop = table.draw_queued()` trong $O(1)$.
     - Nếu `k_prop != k_curr`: lấy `lt_curr = _get_log_t_cached(k_curr, v)` và `lt_prop = _get_log_t_cached(k_prop, v)`. Tính `n_curr = _n_kd[d, k_curr]`, `n_prop = _n_kd[d, k_prop]`, `log_pi_curr = math.log(n_curr + alpha_vec[k_curr]) + lt_curr`, `log_pi_prop = math.log(n_prop + alpha_vec[k_prop]) + lt_prop`, `log_q_curr = float(np.logaddexp(math.log(n_curr) + lt_curr, table.log_q_stale[k_curr])) if n_curr > 0 else float(table.log_q_stale[k_curr])`, tương tự cho `log_q_prop`.
     - Tính `log_accept = (log_pi_prop + log_q_curr) - (log_pi_curr + log_q_prop)`; sinh `u = float(self.rng.random())`, nếu `log_accept >= 0.0 or u == 0.0 or math.log(u) < log_accept` gán `k_curr = k_prop`.
  6. Trả về `k_curr`.

##### 4.8. `GaussianLDA._initialize_state(self, data: Any, **kwargs) -> None`
- **Comment tác dụng**: Khởi tạo toàn bộ cấu trúc dữ liệu corpus, tiên nghiệm `TopicState`, nhãn gán ngẫu nhiên ban đầu và bảng đếm thưa (triển khai phương thức trừu tượng của `GibbsClusterer`).
- **Input**: `data: Any` (`docs_word_ids` hoặc `docs_vecs`), `**kwargs` (hỗ trợ `embeddings`).
- **Output**: `None`.
- **Logic thực hiện**:
  1. Gọi `docs = self._prepare_corpus(data, embeddings=kwargs.get("embeddings"), allow_vocab_init=True)`.
  2. Giải quyết giá trị `mu0` thực tế (`np.zeros(M)`, `self.embeddings.mean(axis=0)` nếu `mu0 == "mean"`, hoặc vector người dùng truyền) và khởi tạo `self.topic_state = TopicState(...)`.
  3. Sinh ngẫu nhiên nhãn ban đầu `z_d = self.rng.integers(0, self.K, size=len(doc), dtype=np.int64)` cho mọi tài liệu; dựng ma trận đếm `_n_kd` shape `(|D|, K)` cùng cấu trúc active topics (`_active_ks`, `_active_pos`, `_active_len`).
  4. Gọi `self.topic_state.reset_from_assignments(self.embeddings, docs, self._assignments)`, khởi tạo `_alias_tables = [None] * V`, đặt `_n_iters_run = 0`, `is_fitted_ = True`.

##### 4.9. `GaussianLDA._gibbs_step(self, data: Any = None, *, doc_indices: Optional[Sequence[int]] = None, **kwargs) -> None`
- **Comment tác dụng**: Thực thi đúng 1 vòng quét Collapsed Gibbs Sampling qua các tài liệu được chỉ định và tự động tái tính Cholesky định kỳ chống trôi số học (triển khai phương thức trừu tượng của `GibbsClusterer`).
- **Input**: `data: Any = None` (giữ tương thích chữ ký `GibbsClusterer`), `doc_indices: Optional[Sequence[int]] = None` (danh sách chỉ số tài liệu cần quét; `None` tương ứng toàn bộ corpus).
- **Output**: `None`.
- **Logic thực hiện**:
  1. Xác định dải tài liệu `target_docs = range(len(self._docs_word_ids)) if doc_indices is None else doc_indices`.
  2. Với mỗi tài liệu `d` trong `target_docs` và vị trí từ `i` từ `0` đến `N_d - 1`:
     - Đọc `w = docs[d][i]`, `v = embeddings[w]`, `k_old = assignments[d][i]`.
     - Giảm `_n_kd[d, k_old] -= 1`; nếu về `0` gọi `_active_remove(d, k_old)`; gọi `topic_state.remove_vector(k_old, v)`.
     - Lấy mẫu `k_new` bằng `_sample_token_cholesky(d, v)` hoặc `_sample_token_alias_cholesky(d, w, v, k_old)`.
     - Gán `assignments[d][i] = k_new`; nếu `_n_kd[d, k_new] == 0` gọi `_active_add(d, k_new)`; tăng `_n_kd[d, k_new] += 1`; gọi `topic_state.add_vector(k_new, v)`.
  3. Tăng `self._n_iters_run += 1`; nếu `self.recompute_every > 0 and self._n_iters_run % self.recompute_every == 0`, gọi `self.topic_state.recompute_cholesky()`.

##### 4.10. `GaussianLDA._extract_assignments(self) -> list[np.ndarray]`
- **Comment tác dụng**: Trích xuất bản sao an toàn của danh sách nhãn chủ đề cấp độ token trên toàn tập tài liệu hiện lưu (triển khai phương thức trừu tượng của `GibbsClusterer`).
- **Input**: Không có tham số.
- **Output**: `assignments_copy: list[np.ndarray]` — Danh sách mảng 1D `int64` chứa nhãn chủ đề từng từ.
- **Logic thực hiện**: Trả về `[z.copy() for z in self._assignments]`.

##### 4.11. `GaussianLDA.fit(self, data: Any, n_iters: int = 50, *, embeddings: Optional[ArrayLike] = None, track_log_likelihood: bool = True) -> GaussianLDA`
- **Comment tác dụng**: Huấn luyện mô hình Gaussian LDA hoàn chỉnh trên tập tài liệu qua `n_iters` vòng quét Collapsed Gibbs, ghi lại đường cong hội tụ `log_likelihood_history_` và phát sự kiện tiến trình.
- **Input**:
  - `data: Any` — Tập tài liệu huấn luyện (`docs_word_ids` hoặc `docs_vecs`).
  - `n_iters: int` — Số vòng lặp Gibbs (`>= 1`, mặc định `50`).
  - `embeddings: Optional[ArrayLike]` — Bảng vector từ vựng `(V, M)` nếu chưa truyền trong `__init__`.
  - `track_log_likelihood: bool` — Có tính và lưu `log_likelihood()` sau mỗi vòng lặp hay không (mặc định `True`).
- **Output**: `self: GaussianLDA` — Đối tượng mô hình đã huấn luyện.
- **Logic thực hiện**:
  1. Kiểm tra `n_iters >= 1`; gọi `self._initialize_state(data, embeddings=embeddings)` và làm rỗng `self.log_likelihood_history_ = []`.
  2. Lặp `iteration` từ `0` đến `n_iters - 1`: gọi `self._gibbs_step()`; nếu `track_log_likelihood` tính `ll = self.log_likelihood()` và lưu vào `log_likelihood_history_` (ngược lại `ll = None`); phát sự kiện `self.event_bus.emit("gibbs_iteration", {"iteration": iteration, "log_likelihood": ll})`.
  3. Trả về `self`.

##### 4.12. `GaussianLDA.partial_fit(self, data: Any, n_iters: int = 10, *, embeddings: Optional[ArrayLike] = None, new_embeddings: Optional[ArrayLike] = None, retain_docs: bool = True) -> GaussianLDA`
- **Comment tác dụng**: Cập nhật trực tuyến tham số chủ đề trên một mini-batch tài liệu mới theo chế độ **`G-LDA (online)`** (hỗ trợ mở rộng động bảng từ vựng cho các từ OOV mới).
- **Input**:
  - `data: Any` — Mini-batch tài liệu mới (`docs_word_ids` hoặc `docs_vecs`).
  - `n_iters: int` — Số vòng quét Gibbs cục bộ trên mini-batch (`>= 1`, mặc định `10`).
  - `embeddings: Optional[ArrayLike]` — Bảng từ vựng ban đầu (chỉ dùng nếu đây là lần gọi đầu tiên khi mô hình chưa fit).
  - `new_embeddings: Optional[ArrayLike]` — Ma trận `(V_new, M)` chứa vector của các từ vựng mới cần nối thêm vào cuối bảng từ vựng hiện có.
  - `retain_docs: bool` — Nếu `True` giữ lại thống kê tài liệu của batch trong lịch sử corpus; nếu `False` chỉ cập nhật `topic_state` toàn cục rồi giải phóng bộ nhớ cấp tài liệu của batch.
- **Output**: `self: GaussianLDA` (cập nhật `self.last_batch_theta_: np.ndarray` shape `(B, K)` và `self.last_batch_assignments_: list[np.ndarray]`).
- **Logic thực hiện**:
  1. Kiểm tra `n_iters >= 1`. Nếu `not self.is_fitted_`: gọi `self.fit(data, n_iters=n_iters, embeddings=embeddings)`, gán `last_batch_theta_ = self.doc_topic_distribution()`, `last_batch_assignments_ = self._extract_assignments()`, trả về `self`.
  2. Gọi `batch_docs = self._prepare_corpus(data, new_embeddings=new_embeddings, allow_vocab_init=False)`.
  3. Ghi nhận vị trí bắt đầu `start_idx = len(self._docs_word_ids)`, nối tạm `batch_docs` vào cấu trúc `_docs_word_ids`, `_assignments`, `_n_kd`, `_active_*`; khởi tạo nhãn ngẫu nhiên cho từng token mới và cộng vector vào `self.topic_state.add_vector(k, v)`.
  4. Đặt lại `_alias_tables = [None] * len(self.embeddings)` (do `topic_state` vừa nhận thêm dữ liệu mới), chạy `n_iters` vòng `self._gibbs_step(doc_indices=range(start_idx, start_idx + len(batch_docs)))`, gọi `self.topic_state.recompute_cholesky()` cuối đợt để giữ độ chính xác số học.
  5. Trích xuất `last_batch_theta_` shape `(B, K)` và `last_batch_assignments_` cho mini-batch vừa xử lý; nếu `not retain_docs` cắt bỏ lát cắt `start_idx:` khỏi `_docs_word_ids`, `_assignments`, `_n_kd`, `_active_*` (giữ nguyên `self.topic_state`); phát sự kiện `"online_batch_updated"` trên `event_bus` và trả về `self`.

##### 4.13. `GaussianLDA.infer_document(self, doc_vecs: ArrayLike, n_iters: int = 30, burn_in: int = 10, *, seed: Optional[int] = None) -> np.ndarray`
- **Comment tác dụng**: Suy luận phân bố chủ đề hậu nghiệm $\hat{\boldsymbol{\theta}}_d$ cho một văn bản mới theo chế độ **`G-LDA (fix)`** (đóng băng hoàn toàn `topic_state`, hỗ trợ đầy đủ từ OOV).
- **Input**:
  - `doc_vecs: ArrayLike` — Ma trận vector từ `(N_d, M)` (`np.ndarray` / `torch.Tensor`, bao gồm cả vector từ OOV) **hoặc** mảng 1D `word_ids` `(N_d,)`.
  - `n_iters: int` — Tổng số vòng lấy mẫu Gibbs (`>= 1`, mặc định `30`).
  - `burn_in: int` — Số vòng khởi động bỏ qua ở đầu (`0 <= burn_in < n_iters`, mặc định `10`).
  - `seed: Optional[int]` — Seed cục bộ tùy chọn (nếu truyền sẽ tạo `default_rng(seed)` riêng để kết quả suy luận hoàn toàn tất định mà không làm thay đổi trạng thái `self.rng`).
- **Output**:
  - `theta_hat: np.ndarray` — Vector xác suất chủ đề kích thước `(K,)`, kiểu `float64`, các phần tử `> 0` và tổng bằng `1.0`.
  - *Raises*: `RuntimeError` nếu mô hình chưa fit; `ValueError` nếu `burn_in >= n_iters`, `n_iters < 1`, hoặc sai chiều `M`.
- **Logic thực hiện**:
  1. Kiểm tra `self.is_fitted_`, `n_iters >= 1`, `0 <= burn_in < n_iters`.
  2. Chuyển đổi đầu vào: nếu `doc_vecs` là mảng 1D nguyên thì ánh xạ qua `self.embeddings[_to_word_ids_1d(doc_vecs, vocab_size=V)]`; ngược lại chuẩn hóa qua `_to_float64_2d(doc_vecs, allow_empty_rows=True)` và kiểm tra cột bằng `M`.
  3. Nếu văn bản rỗng `N_d == 0`: trả về phân bố tiên nghiệm `self.alpha_vec / self.alpha_sum`.
  4. Tiền tính toán **1 lần duy nhất** ma trận `log_pred` kích thước `(N_d, K)` bằng cách gọi `log_multivariate_t_batch(V_doc, ts.mu_k[k], ts.L_psi[k], ts.kappa_k[k], ts.nu_k[k])` cho từng `k = 0 .. K - 1`.
  5. Dùng `local_rng = self.rng if seed is None else np.random.default_rng(seed)`; khởi tạo ngẫu nhiên `z_d = local_rng.integers(0, K, size=N_d)` và bảng đếm `n_d = np.bincount(z_d, minlength=K).astype(np.float64)`.
  6. Chạy `t = 0 .. n_iters - 1`: với mỗi `i = 0 .. N_d - 1`, giảm `n_d[z_d[i]] -= 1.0`, tính `log_p = np.log(n_d + self.alpha_vec) + log_pred[i]`, chuẩn hóa `probs = np.exp(log_p - logsumexp(log_p))`, rút `k_new`, tăng `n_d[k_new] += 1.0`, gán `z_d[i] = k_new`; nếu `t >= burn_in` cộng tích lũy `theta_acc += (n_d + self.alpha_vec) / (N_d + self.alpha_sum)`.
  7. Trả về `theta_acc / float(n_iters - burn_in)`.

##### 4.14. `GaussianLDA.infer_documents(self, docs: Sequence[ArrayLike], n_iters: int = 30, burn_in: int = 10, *, seed: Optional[int] = None) -> np.ndarray`
- **Comment tác dụng**: Suy luận hàng loạt phân bố chủ đề cho danh sách nhiều văn bản mới ở chế độ `G-LDA (fix)`.
- **Input**: `docs: Sequence[ArrayLike]`, `n_iters: int = 30`, `burn_in: int = 10`, `seed: Optional[int] = None`.
- **Output**: `thetas: np.ndarray` — Ma trận xác suất kích thước `(len(docs), K)`, kiểu `float64`.
- **Logic thực hiện**: Nếu `len(docs) == 0` trả về `np.empty((0, self.K), dtype=np.float64)`; khởi tạo `batch_rng` từ `seed` (nếu có) và gọi tuần tự `infer_document` cho từng tài liệu, ghép thành ma trận `(len(docs), K)`.

##### 4.15. `GaussianLDA.log_likelihood(self) -> float`
- **Comment tác dụng**: Tính chính xác hàm hợp lý biên log đã tích phân gọn $\log p(\mathbf{V}, \mathbf{z} \mid \boldsymbol{\alpha}, \boldsymbol{\zeta}) = \log p(\mathbf{z} \mid \boldsymbol{\alpha}) + \log p(\mathbf{V} \mid \mathbf{z}, \boldsymbol{\zeta})$ trong thời gian $O(KM + |D|K)$.
- **Input**: Không có tham số.
- **Output**: `ll: float` — Giá trị log-likelihood toàn cục hiện tại. *Raises*: `RuntimeError` nếu mô hình chưa fit.
- **Logic thực hiện**:
  1. Kiểm tra `self.is_fitted_`.
  2. Tính thành phần **Dirichlet–Multinomial** trên các tài liệu đang lưu: với mảng độ dài `doc_lens = self._n_kd.sum(axis=1)`, cộng `np.sum(gammaln(self.alpha_sum) - gammaln(self.alpha_sum + doc_lens)) + np.sum(gammaln(self._n_kd + self.alpha_vec[None, :]) - gammaln(self.alpha_vec[None, :]))`.
  3. Tính thành phần **NIW–Gaussian** trên $K$ chủ đề: tiền tính `log_det_Psi0 = 2.0 * np.sum(np.log(np.diagonal(ts.L_psi0)))` và `lgamma_nu0 = float(multigammaln(0.5 * ts.nu0, M))`; với mỗi `k` có `ts.N_k[k] > 0`, tính `log_det_Psik = 2.0 * float(np.sum(np.log(np.diagonal(ts.L_psi[k]))))` và cộng `-0.5 * ts.N_k[k] * M * math.log(math.pi) + 0.5 * M * math.log(ts.kappa0 / ts.kappa_k[k]) + 0.5 * ts.nu0 * log_det_Psi0 - 0.5 * ts.nu_k[k] * log_det_Psik + float(multigammaln(0.5 * ts.nu_k[k], M)) - lgamma_nu0`.
  4. Trả về tổng `float(ll_dirichlet + ll_niw)`.

##### 4.16. `GaussianLDA.get_top_words(self, topic_id: int, vocab: Sequence[str], top_n: int = 15) -> list[tuple[str, float]]`
- **Comment tác dụng**: Xếp hạng từ vựng và trả về `top_n` từ có mật độ hậu nghiệm dự đoán Student-$t$ cao nhất đối với chủ đề `topic_id`.
- **Input**:
  - `topic_id: int` — Chỉ số chủ đề cần truy vấn (`0 <= topic_id < K`).
  - `vocab: Sequence[str]` — Danh sách chuỗi từ vựng khớp kích thước `len(vocab) == V`.
  - `top_n: int` — Số lượng từ tối đa muốn lấy (`>= 1`, mặc định `15`).
- **Output**:
  - `top_words: list[tuple[str, float]]` — Danh sách `(word, log_density)` sắp xếp giảm dần theo `log_density`.
  - *Raises*: `RuntimeError` nếu chưa fit; `ValueError` nếu `topic_id` ngoài khoảng, `len(vocab) != V`, hoặc `top_n < 1`.
- **Logic thực hiện**: Xác thực đầu vào; gọi `scores = log_multivariate_t_batch(self.embeddings, ts.mu_k[topic_id], ts.L_psi[topic_id], ts.kappa_k[topic_id], ts.nu_k[topic_id])`; lấy chỉ số `top_idx = np.argsort(scores)[::-1][:min(top_n, len(vocab))]` và trả về `[(str(vocab[i]), float(scores[i])) for i in top_idx]`.

##### 4.17. `GaussianLDA.doc_topic_distribution(self) -> np.ndarray`, `GaussianLDA.predict(self, doc_vecs: ArrayLike, **kwargs) -> int`, và `GaussianLDA.get_state(self) -> Dict[str, Any]`
- **Comment tác dụng**: Cung cấp ma trận phân bố chủ đề $\hat{\boldsymbol{\Theta}}$ của tập huấn luyện, hàm dự đoán nhãn cụm chính cho văn bản bất kỳ, và từ điển trạng thái chuẩn `BaseClusterer`.
- **Input / Output / Logic thực hiện**:
  - `doc_topic_distribution(self) -> np.ndarray`: Không nhận tham số; kiểm tra `is_fitted_`; tính `doc_lens = self._n_kd.sum(axis=1, keepdims=True)` và trả về ma trận `(len(docs), K)` kiểu `float64` theo công thức `(self._n_kd + self.alpha_vec[None, :]) / (doc_lens + self.alpha_sum)`.
  - `predict(self, doc_vecs: ArrayLike, **kwargs) -> int`: Nhận `doc_vecs` (vector `(M,)` đơn lẻ hoặc ma trận `(N_d, M)` / `word_ids`); nếu là vector 1D số thực `(M,)` thì tự bọc thành `(1, M)`, gọi `theta = self.infer_document(doc_vecs, **kwargs)` và trả về chủ đề có xác suất lớn nhất `int(np.argmax(theta))`.
  - `get_state(self) -> Dict[str, Any]`: Không nhận tham số; trả về `dict` gồm `"is_fitted"`, `"n_topics"`, `"dim"`, `"vocab_size"`, `"n_docs"`, `"total_tokens"`, `"n_iters_run"`, `"sampler"`, `"topic_counts"`, `"last_log_likelihood"`, và `"params"`.

---

### 3. Xuất Module & Tài liệu

#### [MODIFY] `src/clustering_test/clustering/__init__.py`
Export đầy đủ `GaussianLDA`, `TopicState`, `AliasTable`, `cholesky_rank1_update`, `cholesky_rank1_downdate`, `log_multivariate_t`, `log_multivariate_t_batch` trong `__all__`.

#### [MODIFY] `README.md`
Cập nhật danh sách thuật toán trong `clustering_test.clustering` (thêm `GaussianLDA` bên cạnh `OGMC`, `DBSTREAM`, `IGMM`) kèm ví dụ khởi tạo qua `ClustererFactory.create("gaussian_lda", ...)`.

---

### 4. Đặc tả Chi tiết Từng Hàm Kiểm thử Tự động

#### [NEW] `tests/test_gaussian_lda.py`
Mỗi hàm test trong `tests/test_gaussian_lda.py` cũng phải có comment/docstring nêu rõ mục đích kiểm chứng:

1. **`test_cholesky_rank1_roundtrip() -> None`**:
   - *Tác dụng*: Kiểm chứng độ chính xác đại số của `cholesky_rank1_update` và `cholesky_rank1_downdate` so với `np.linalg.cholesky` chuẩn.
   - *Input / Setup*: Sinh ma trận SPD ngẫu nhiên và vector `u` với $M \in \{2, 10, 50\}$.
   - *Output / Kỳ vọng*: Sai số tuyệt đối cực đại `< 1e-10` ở cả chiều nâng bậc lẫn hạ bậc khứ hồi; xác nhận ném `ValueError` khi vector `u` quá lớn làm mất tính xác định dương.
2. **`test_log_multivariate_t_matches_scipy() -> None`**:
   - *Tác dụng*: Đối chiếu `log_multivariate_t` và `log_multivariate_t_batch` với hàm chuẩn `scipy.stats.multivariate_t.logpdf`.
   - *Input / Setup*: Sinh ngẫu nhiên `v`, `V` `(16, M)`, `mu_k`, `Psi_k`, `kappa_k`, `nu_k` trên cả số chiều lẻ và chẵn $M \in \{3, 10, 25\}$.
   - *Output / Kỳ vọng*: Khớp tuyệt đối với SciPy trong ngưỡng `atol=1e-10` (bắt trọn lỗi chia nguyên `M // 2`).
3. **`test_topic_state_invariant() -> None`**:
   - *Tác dụng*: Kiểm chứng bất biến $\mathbf{L}_{\Psi, k}\mathbf{L}_{\Psi, k}^\top = \boldsymbol{\Psi}_k$ của `TopicState` sau chuỗi thao tác thêm/rút ngẫu nhiên dài.
   - *Input / Setup*: Thực hiện 200 bước `add_vector` và `remove_vector` xen kẽ ngẫu nhiên trên $K = 4, M = 8$ (bao gồm cả lúc chủ đề giảm về 0 điểm).
   - *Output / Kỳ vọng*: Ở mọi thời điểm kiểm tra và cuối chuỗi, `L_psi[k] @ L_psi[k].T` khớp với $\boldsymbol{\Psi}_k$ tính trực tiếp từ Eq. (2)–(3) trong ngưỡng `atol=1e-9`.
4. **`test_alias_table_accuracy() -> None`**:
   - *Tác dụng*: Kiểm chứng tính không chệch thống kê của bảng lấy mẫu `AliasTable` (cả chế độ trọng số thường và `is_log=True`).
   - *Input / Setup*: Phân phối Dirichlet ngẫu nhiên $K = 20$, rút `100_000` mẫu.
   - *Output / Kỳ vọng*: Tần suất thực nghiệm khớp xác suất lý thuyết với `atol=1e-2`.
5. **`test_synthetic_recovery_and_oov() -> None`**:
   - *Tác dụng*: Kiểm chứng hội tụ toàn luồng của cả 2 sampler (`"cholesky"` và `"alias_cholesky"`) và khả năng suy luận từ OOV của `infer_document`.
   - *Input / Setup*: Sinh 40 tài liệu từ $K = 3$ cụm Gaussian tách biệt trong $\mathbb{R}^4$; tạo thêm 1 tài liệu kiểm thử chứa toàn bộ vector OOV mới sinh quanh tâm cụm 1.
   - *Output / Kỳ vọng*: `log_likelihood` cuối cao hơn đầu rõ rệt, Adjusted Rand Index (ARI) `> 0.95` cho cả 2 sampler, và `infer_document` gán xác suất `> 0.8` vào đúng chủ đề tương ứng cụm 1.
6. **`test_log_likelihood_telescoping_identity() -> None`**:
   - *Tác dụng*: Xác minh tính nhất quán toán học tuyệt đối giữa công thức đóng `log_likelihood()` và phương trình lấy mẫu điều kiện Eq. (1).
   - *Input / Setup*: Dịch chuyển 1 token bất kỳ từ chủ đề $k_1$ sang $k_2$ trên mô hình đang chạy.
   - *Output / Kỳ vọng*: Hiệu `ll_after - ll_before` khớp chính xác với `[log(n_{k2,d} + alpha_{k2}) + log_t(v | k2)] - [log(n_{k1,d} + alpha_{k1}) + log_t(v | k1)]` trong ngưỡng `atol=1e-10`.
7. **`test_torch_tensor_compatibility_and_top_words() -> None`**:
   - *Tác dụng*: Kiểm chứng tương thích đầu vào `torch.Tensor` (`float32`/`float64`, `int64`) và hàm trích xuất từ vựng `get_top_words()`.
   - *Input / Setup*: Truyền tensor PyTorch vào `fit`, `infer_document`, `predict` và gọi `get_top_words` trên bộ từ vựng giả lập gắn nhãn theo cụm.
   - *Output / Kỳ vọng*: Không phát sinh lỗi kiểu dữ liệu; các từ đầu bảng của mỗi chủ đề đều thuộc đúng nhóm cụm ngữ nghĩa đó.
8. **`test_online_partial_fit_with_oov_expansion() -> None`**:
   - *Tác dụng*: Kiểm chứng chế độ học trực tuyến `partial_fit()` (`G-LDA (online)`) qua nhiều mini-batch kèm mở rộng từ vựng `new_embeddings` và chế độ `retain_docs=False`.
   - *Input / Setup*: Chia dữ liệu thành 3 mini-batch liên tiếp, bổ sung vector OOV ở batch 2 & 3.
   - *Output / Kỳ vọng*: `vocab_size` và `topic_state.N_k` cập nhật chuẩn xác, `last_batch_theta_` phân tách đúng chủ đề (ARI `> 0.90`).
9. **`test_factory_event_bus_and_edge_cases() -> None`**:
   - *Tác dụng*: Kiểm chứng tích hợp `ClustererFactory`, `ClusterEventBus`, `get_state()`, tính tái lập theo `seed`, và các trường hợp biên ($N_d = 1$, $N_d = 0$).
   - *Input / Setup*: Tạo mô hình qua `ClustererFactory.create("gaussian_lda", ...)`, gắn observer thu sự kiện, chạy trên corpus có tài liệu dài 1 từ và suy luận trên tài liệu rỗng.
   - *Output / Kỳ vọng*: Nhận đủ sự kiện `"gibbs_iteration"`, không lỗi `logsumexp([])`, `infer_document` trên tài liệu rỗng trả đúng phân bố prior, hai lần chạy cùng `seed` cho kết quả giống hệt nhau từng bit.

#### [MODIFY] `tests/test_clustering.py`
Bổ sung kiểm tra `"gaussian_lda"` và `"glda"` có mặt trong `ClustererFactory.available()`.

---

## Kế hoạch Kiểm chứng (Verification Plan)

### Kiểm thử Tự động (Automated Tests)
Chạy bộ kiểm thử riêng của Gaussian LDA và toàn bộ test suite của repo:

```powershell
pytest tests/test_gaussian_lda.py -v
pytest -v
```

### Kiểm chứng Thủ công (Manual Verification)
- Đo thời gian chạy thực tế giữa `sampler="cholesky"` và `sampler="alias_cholesky"` khi $K = 50, K_d \le 4$ trên dữ liệu tổng hợp để xác nhận mức tăng tốc thực nghiệm và độ khớp phân phối hậu nghiệm.
