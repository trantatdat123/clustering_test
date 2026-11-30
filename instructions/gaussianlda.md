# Gaussian LDA: Giải thích Chi tiết Thuật toán & Đặc tả Triển khai cho LLM

Tài liệu tổng hợp lý thuyết, trực giác, công thức toán học và đặc tả kỹ thuật chuẩn hóa cho thuật toán **Gaussian LDA** (*"Gaussian LDA for Topic Models with Word Embeddings"*, Rajarshi Das, Manzil Zaheer & Chris Dyer, ACL-IJCNLP 2015), dùng cho cả nghiên cứu chuyên sâu lẫn làm prompt hướng dẫn LLM (Cursor, Claude Code, Copilot, Codex) triển khai chính xác không lỗi.

## Phần A: Giải thích Chi tiết Thuật toán

### 1. Bối cảnh, Động lực và Trực giác

**Bài toán:** Mô hình hóa chủ đề xác suất (probabilistic topic modeling) trên tập tài liệu $D$, nhưng thay vì coi mỗi tài liệu là chuỗi từ rời rạc trên từ vựng cố định như Multinomial LDA (Blei et al., 2003), mỗi từ $w$ được biểu diễn bằng một **continuous word embedding** $\mathbf{v}(w) \in \mathbb{R}^M$ học sẵn từ kho ngữ liệu lớn (English Wikipedia bằng `word2vec` skip-gram).

**Hai hạn chế của LDA truyền thống được khắc phục:**
- **Thiếu tiên nghiệm về ngữ nghĩa (Semantic Coherence):** Trong LDA cổ điển, mỗi từ là một chỉ số rời rạc tách biệt nên mô hình không biết *"bank"* gần nghĩa với *"loan"* hơn *"football"*.
- **Không xử lý được từ mới (Out-of-Vocabulary — OOV):** Từ chưa từng xuất hiện trong tập huấn luyện sẽ bị bỏ qua ở văn bản kiểm thử.

**Trực giác hình học:**
- Mỗi từ là một **điểm** trong không gian $\mathbb{R}^M$, nơi các từ cùng nghĩa tụ lại thành từng đám mây.
- Mỗi **chủ đề (topic $k$)** là một **quả bóng bầu dục (Multivariate Gaussian)** $\mathcal{N}(\boldsymbol{\mu}_k, \boldsymbol{\Sigma}_k)$ bao lấy một đám mây từ.
- Khi gặp một từ OOV trong văn bản mới, chỉ cần có vector embedding của nó, mô hình đo khoảng cách từ điểm đó đến các quả bóng Gaussian và gán chủ đề ngay lập tức.

### 2. Ký hiệu Toán học và Quá trình Sinh (Generative Process)

| Ký hiệu | Ý nghĩa | Kích thước / Kiểu |
| :--- | :--- | :--- |
| $D, d, N_d$ | Corpus, chỉ số văn bản, số từ trong văn bản $d$ | Số nguyên dương |
| $K, K_d$ | Tổng số chủ đề; số chủ đề đang xuất hiện trong văn bản $d$ | $K_d \ll K$ |
| $M$ | Số chiều không gian word embedding | Số nguyên dương |
| $\mathbf{v}_{d,i}$ | Embedding của từ vị trí $i$ trong văn bản $d$ | Vector thực $(M,)$ |
| $z_{d,i}$ | Nhãn chủ đề của từ $(d,i)$ | $\{0, \dots, K-1\}$ |
| $\boldsymbol{\theta}_d$ | Phân bố chủ đề của văn bản $d$ | Vector xác suất $(K,)$ |
| $\boldsymbol{\alpha}$ | Dirichlet prior đối xứng cho $\boldsymbol{\theta}_d$ | Scalar dương (hoặc vector $(K,)$) |
| $\boldsymbol{\mu}_0, \kappa_0, \boldsymbol{\Psi}_0, \nu_0$ | Tham số Normal-Inverse-Wishart (NIW) prior $\boldsymbol{\zeta}$ | $\boldsymbol{\mu}_0 \in \mathbb{R}^M$, $\kappa_0 > 0$, $\boldsymbol{\Psi}_0 \in \mathbb{R}^{M \times M}$ (SPD), $\nu_0 > M - 1$ |
| $n_{k,d}, N_k$ | Số từ thuộc topic $k$ trong văn bản $d$ / toàn corpus | Số nguyên không âm |
| $\kappa_k, \nu_k, \boldsymbol{\mu}_k, \boldsymbol{\Psi}_k, \boldsymbol{\Sigma}_k$ | Tham số hậu nghiệm của topic $k$ | Eq. (2) |
| $\mathbf{L}_{\Psi, k}$ | Nhân tử Cholesky tam giác dưới của $\boldsymbol{\Psi}_k$ | $\mathbb{R}^{M \times M}$ ($\boldsymbol{\Psi}_k = \mathbf{L}_{\Psi, k}\mathbf{L}_{\Psi, k}^\top$) |

**Quá trình sinh (Section 3):**
1. Với mỗi chủ đề $k = 1 \dots K$:
   - Sinh hiệp phương sai $\boldsymbol{\Sigma}_k \sim \mathcal{W}^{-1}(\boldsymbol{\Psi}_0, \nu_0)$.
   - Sinh tâm chủ đề $\boldsymbol{\mu}_k \sim \mathcal{N}\left(\boldsymbol{\mu}_0, \frac{1}{\kappa_0}\boldsymbol{\Sigma}_k\right)$.
2. Với mỗi văn bản $d \in D$:
   - Sinh phân bố chủ đề $\boldsymbol{\theta}_d \sim \text{Dir}(\boldsymbol{\alpha})$.
   - Với mỗi vị trí từ $i = 1 \dots N_d$:
     - Sinh nhãn chủ đề $z_{d,i} \sim \text{Categorical}(\boldsymbol{\theta}_d)$.
     - Sinh vector embedding $\mathbf{v}_{d,i} \sim \mathcal{N}(\boldsymbol{\mu}_{z_{d,i}}, \boldsymbol{\Sigma}_{z_{d,i}})$.

### 3. Suy luận Cụm, Gán Cụm theo Xác suất và Quá trình Huấn luyện

Gaussian LDA là mô hình Bayes nên **huấn luyện (train)** là chạy **Collapsed Gibbs Sampling** (không dùng SGD hay backpropagation) qua 2 giai đoạn tách rời: (1) Pre-train và đóng băng bảng word embeddings; (2) Chạy vòng lặp Gibbs trên tập corpus mục tiêu.

```mermaid
flowchart LR
    S1["Stage 1: Pre-train word2vec"] --> E["Frozen Embeddings v(w)"]
    C["Target Corpus D"] --> P["Tokenize & Map Vectors"]
    E --> P
    P --> I["Random Init z(d,i) & Cholesky L_k"]
    I --> R["Remove Token: Rank-1 Downdate"]
    R --> D["Doc Term: Exact on K_d Active Topics"]
    R --> L["LM Term: Alias Table + MH Steps"]
    D --> A["Sample k_new & Rank-1 Update"]
    L --> A
    A -->|Next Token / Sweep| R
```

**Phương trình lấy mẫu Collapsed Gibbs (Eq. 1):**
Nhờ sử dụng cặp prior liên hợp (Dirichlet–Categorical và NIW–Gaussian), ta tích phân loại bỏ $\boldsymbol{\theta}_d, \boldsymbol{\mu}_k, \boldsymbol{\Sigma}_k$ và lấy mẫu lại $z_{d,i}$ theo phân phối điều kiện:

$$p(z_{d,i} = k \mid \mathbf{z}_{-(d,i)}, \mathbf{V}, \boldsymbol{\zeta}, \boldsymbol{\alpha}) \propto \underbrace{(n_{k,d} + \alpha_k)}_{\text{Ngữ cảnh văn bản}} \times \underbrace{t_{\nu_k - M + 1}\left(\mathbf{v}_{d,i} \;\middle|\; \boldsymbol{\mu}_k, \frac{\kappa_k + 1}{\kappa_k}\boldsymbol{\Sigma}_k\right)}_{\text{Độ khớp hình học (Posterior Predictive)}}$$

Trong đó các tham số hậu nghiệm (loại trừ từ hiện tại $(d,i)$) được tính theo Eq. (2) & (3):

$$\kappa_k = \kappa_0 + N_k, \quad \nu_k = \nu_0 + N_k, \quad \boldsymbol{\mu}_k = \frac{\kappa_0 \boldsymbol{\mu}_0 + \sum_{z=k} \mathbf{v}}{\kappa_k}$$

$$\boldsymbol{\Psi}_k = \boldsymbol{\Psi}_0 + \sum_{z=k} \mathbf{v}\mathbf{v}^\top - \kappa_k \boldsymbol{\mu}_k\boldsymbol{\mu}_k^\top + \kappa_0 \boldsymbol{\mu}_0\boldsymbol{\mu}_0^\top, \quad \boldsymbol{\Sigma}_k = \frac{\boldsymbol{\Psi}_k}{\nu_k - M + 1}$$

**Mật độ log của Multivariate Student-$t$** (với $\nu' = \nu_k - M + 1$, hệ số $c_k = \frac{\kappa_k + 1}{\kappa_k \nu'}$, và $\boldsymbol{\Sigma}' = c_k \boldsymbol{\Psi}_k$):

$$\log t_{\nu'}(\mathbf{v} \mid \boldsymbol{\mu}_k, \boldsymbol{\Sigma}') = \log\Gamma\left(\frac{\nu'+M}{2}\right) - \log\Gamma\left(\frac{\nu'}{2}\right) - \frac{M}{2}\log(\nu'\pi) - \frac{1}{2}\log|\boldsymbol{\Sigma}'| - \frac{\nu'+M}{2}\log\left(1 + \frac{(\mathbf{v}-\boldsymbol{\mu}_k)^\top (\boldsymbol{\Sigma}')^{-1} (\mathbf{v}-\boldsymbol{\mu}_k)}{\nu'}\right)$$

**Cơ chế gán cụm theo xác suất ("tung xúc xắc") và gán chủ đề cho văn bản:**
1. Với mỗi từ $(d,i)$, tạm rút từ đó khỏi cụm cũ, tính xác suất rơi vào từng cụm $k$ theo Eq. (1), rồi **bốc thăm ngẫu nhiên theo phân phối xác suất đó** (không lấy `argmax` cứng để tránh kẹt cực tiểu cục bộ và giữ độ bất định ngữ nghĩa).
2. Sau khi vòng lặp Gibbs hội tụ, phân bố chủ đề của văn bản $d$ được tổng hợp từ bảng đếm $n_{k,d}$:

$$\hat{\theta}_{d,k} = \frac{n_{k,d} + \alpha_k}{N_d + \sum_{j=1}^K \alpha_j}$$

3. **Suy luận cho văn bản mới (Held-out / Test — Section 5.2):**
   - `G-LDA (fix)`: Giữ cố định bộ tham số hậu nghiệm $\{(\boldsymbol{\mu}_k, \mathbf{L}_{\Psi, k}, \kappa_k, \nu_k)\}_{k=1}^K$ đã học; tính trước ma trận mật độ $\log t(\mathbf{v}_{d_{\text{new}}, i} \mid k)$ một lần duy nhất rồi chạy Gibbs chỉ cập nhật $n_{k, d_{\text{new}}}$ và $z_{d_{\text{new}}, i}$.
   - `G-LDA (online)`: Đưa văn bản mới theo từng mini-batch và cập nhật đồng thời cả tham số chủ đề (theo Yao et al., 2009).

### 4. Hai Kỹ thuật Tăng tốc Cốt lõi

**Kỹ thuật 1 — Cholesky Rank-1 Update/Downdate (Section 4.1, giảm $O(M^3) \to O(M^2)$):**
Thay vì tính nghịch đảo và định thức $\boldsymbol{\Sigma}_k$ tốn $O(M^3)$ mỗi lần gán từ, ta duy trì nhân tử Cholesky tam giác dưới $\mathbf{L}_{\Psi, k}$ của $\boldsymbol{\Psi}_k$:
- Khi **thêm** $\mathbf{v}$ vào topic $k$ (sau khi đã tăng $\kappa_k$ và cập nhật $\boldsymbol{\mu}_k$, Eq. 4):
  $$\boldsymbol{\Psi}_k \leftarrow \boldsymbol{\Psi}_k + \frac{\kappa_k}{\kappa_k - 1}(\boldsymbol{\mu}_k - \mathbf{v})(\boldsymbol{\mu}_k - \mathbf{v})^\top$$
- Khi **rút** $\mathbf{v}$ khỏi topic $k$ (trước khi giảm $\kappa_k$ và cập nhật $\boldsymbol{\mu}_k$, Footnote 2):
  $$\boldsymbol{\Psi}_k \leftarrow \boldsymbol{\Psi}_k - \frac{\kappa_k}{\kappa_k - 1}(\boldsymbol{\mu}_k - \mathbf{v})(\boldsymbol{\mu}_k - \mathbf{v})^\top$$
- Cập nhật/hạ bậc $\mathbf{L}_{\Psi, k}$ tốn $O(M^2)$ (Stewart, 1998).
- Tính $\log|\boldsymbol{\Sigma}'| = M\log c_k + 2\sum_{j=1}^M \log(L_{\Psi, k})_{j,j}$ trong $O(M)$.
- Tính $(\mathbf{v} - \boldsymbol{\mu}_k)^\top (\boldsymbol{\Sigma}')^{-1} (\mathbf{v} - \boldsymbol{\mu}_k) = \frac{\|\mathbf{x}\|_2^2}{c_k}$ bằng giải hệ tam giác dưới $\mathbf{L}_{\Psi, k}\mathbf{x} = \mathbf{v} - \boldsymbol{\mu}_k$ (forward substitution) trong $O(M^2)$.

**Kỹ thuật 2 — Alias Sampling + Metropolis-Hastings (Section 4.2, giảm $O(KM^2) \to O(K_d M^2)$):**
Tách Eq. (1) thành hai phần:
- **Document contribution (thưa):** $p_{\text{doc}}(k) = n_{k,d} \cdot t_k(\mathbf{v})$ — chỉ khác 0 trên $K_d \ll K$ active topics của văn bản $d$, tính chính xác trong $O(K_d M^2)$.
- **Language model contribution (đặc, đổi chậm):** $q_{\text{lm}}(k) = \alpha_k \cdot t_k^{\text{stale}}(\mathbf{v})$ — xây bảng **Vose Alias Table** (lấy mẫu $O(1)$ amortized) trên phân phối hơi cũ của từng word type.
- Chạy $S_{\text{MH}}$ bước Metropolis-Hastings (Li et al., 2014) với tỉ lệ chấp nhận $\min\left(1, \frac{\pi(k_{\text{prop}}) q(k_{\text{curr}})}{\pi(k_{\text{curr}}) q(k_{\text{prop}})}\right)$ để hiệu chỉnh mẫu cũ về đúng phân phối đích hiện tại $\pi(k) = (n_{k,d} + \alpha_k) t_k(\mathbf{v})$.

### 5. Tại sao Thuật toán Hội tụ & Phân tích Độ phức tạp

**Cơ sở hội tụ:**
- **Lý thuyết MCMC:** Collapsed Gibbs tạo ra chuỗi Markov trên không gian hữu hạn $K^N$ thỏa mãn *Detailed Balance* (cân bằng chi tiết), *Irreducibility* (mật độ Student-$t$ luôn dương chặt và $\alpha_k > 0$), và *Aperiodicity* $\Rightarrow$ hội tụ về đúng phân phối dừng $p(\mathbf{z} \mid \mathbf{V})$. Ở bản A+CH, bước MH khôi phục chính xác điều kiện cân bằng chi tiết đối với phân phối hiện tại $\pi$.
- **Trực giác hội tụ nhanh:** Dao động ngẫu nhiên ban đầu phá vỡ đối xứng, tạo vòng lặp phản hồi dương giữa lực ngữ cảnh $(n_{k,d} + \alpha_k)$ và lực hình học $t_k(\mathbf{v})$, làm log-likelihood tăng vọt và ổn định sau ~10–15 vòng lặp (Figure 2).

**Độ phức tạp (mỗi token / 1 Gibbs sweep):**

| Phiên bản | Độ phức tạp thời gian / token | Tăng tốc thực nghiệm (NIPS, Section 4.2) |
| :--- | :--- | :--- |
| Naive | $O(K M^3)$ | $1\times$ |
| Cholesky (CH) | $O(K M^2)$ | $\sim 5.3\times$ |
| Alias + Cholesky (A+CH) | $O(K_d M^2)$ | **$53.1\times$ so với Naive** ($9.93\times$ so với CH) |

**Bộ nhớ:** $O(KM^2)$ cho $K$ ma trận Cholesky, $O(VM)$ cho bảng embedding, $O(N + |D|\bar{K}_d)$ cho nhãn và bảng đếm thưa, cộng thêm tối đa $O(VK)$ nếu bật Alias table.

### 6. Đối chiếu Paper vs. Mã nguồn gốc (`rajarshd/Gaussian_LDA`) & Bài học Tránh Lỗi

| Hạng mục | Paper (ACL 2015) | Code Java gốc của tác giả | Khuyến nghị khi cài đặt mới |
| :--- | :--- | :--- | :--- |
| $\boldsymbol{\mu}_0$ | $\mathbf{0}$ (Section 3) | `sampleMean(embeddings)` | Cho phép cấu hình; mặc định `sampleMean` hoặc `0` nếu đã căn tâm |
| $\boldsymbol{\Psi}_0$ | $3\mathbf{I}$ (Footnote 3) | `3 * M * I` | Đặt mặc định `3.0 * I` (hoặc cấu hình `psi_scale`) |
| $\nu_0, \kappa_0, \alpha$ | Không nêu rõ | $\nu_0 = M$, $\kappa_0 = 0.1$, $\alpha = 1/K$ | Giữ $\nu_0 \ge M$ (khuyến nghị $M + 2$), $\kappa_0 = 0.1$, $\alpha = 1/K$ |
| Bug chia nguyên | N/A | `Data.D / 2` (sai khi $M$ lẻ) | Luôn dùng `0.5 * M` (floating-point) |
| Copy ma trận $\mathbf{L}$ | N/A | Copy & scale $\mathbf{L}$ ($M \times M$) trong vòng lặp trong cùng | Giải trực tiếp trên $\mathbf{L}_{\Psi, k}$ rồi chia `dot / c_k` |
| Numerical drift | Không đề cập | Không reset Cholesky | Tính lại $\mathbf{L}_{\Psi, k}$ từ Eq. (3) mỗi 10 vòng lặp hoặc khi downdate lỗi |

## Phần B: Đặc tả Triển khai cho LLM (Copy-Paste Prompt)

```markdown
# Implementation Specification: Gaussian LDA (Das, Zaheer & Dyer, ACL 2015)

## 1. Mục tiêu
Triển khai hoàn chỉnh thuật toán **Gaussian LDA** (Collapsed Gibbs Sampling hỗ trợ 2 chế độ: `cholesky` và `alias_cholesky`) bằng Python (`numpy`, `scipy`, `pytest`), đảm bảo đúng toán học, ổn định số học, có đầy đủ `fit()`, `infer_document()`, `log_likelihood()`, `get_top_words()`, và bộ kiểm thử tự động.

## 2. Cấu trúc Package bắt buộc
```text
gaussian_lda/
├── __init__.py
├── cholesky_ops.py      # cholesky_rank1_update, cholesky_rank1_downdate, log_multivariate_t
├── alias_sampler.py     # AliasTable (Vose's algorithm: build & O(1) sample)
├── topic_state.py       # TopicState quản lý N_k, sum_v, sum_vvT, mu_k, L_psi, kappa_k, nu_k
├── model.py             # Class GaussianLDA
└── tests/
    └── test_gaussian_lda.py
```

## 3. Hợp đồng Toán học & Ràng buộc Bắt buộc

### 3.1. Tham số & Khởi tạo
- `embeddings: np.ndarray` shape `(V, M)`, kiểu `float64` (đóng băng).
- `docs_word_ids: list[np.ndarray]` chứa chỉ số từ `int` trong `[0, V-1]`.
- Priors mặc định: `alpha = 1.0 / K`, `kappa = 0.1`, `nu = float(M + 2)` (bắt buộc `assert nu > M - 1`), `mu0 = np.zeros(M)` (hoặc tùy chọn `embeddings.mean(axis=0)`), `Psi0 = psi_scale * np.eye(M)` (`psi_scale = 3.0`).
- Dùng `np.random.default_rng(seed)` xuyên suốt để đảm bảo tính tái lập.

### 3.2. Lưu trữ Cholesky của Psi_k (KHÔNG lưu của Sigma_k)
- Duy trì $\mathbf{L}_{\Psi, k}$ sao cho $\boldsymbol{\Psi}_k = \mathbf{L}_{\Psi, k}\mathbf{L}_{\Psi, k}^\top$.
- Trong `log_multivariate_t(v, mu_k, L_psi, kappa_k, nu_k)`:
  - `df = nu_k - M + 1.0`
  - `c_k = (kappa_k + 1.0) / (kappa_k * df)`
  - `log_det_sigma = M * np.log(c_k) + 2.0 * np.sum(np.log(np.diag(L_psi)))`
  - Giải `x = scipy.linalg.solve_triangular(L_psi, v - mu_k, lower=True, check_finite=False)` — TUYỆT ĐỐI không copy hay scale ma trận `L_psi`.
  - `quad = np.dot(x, x) / c_k`
  - Trả về `gammaln(0.5*(df+M)) - gammaln(0.5*df) - 0.5*M*np.log(df*np.pi) - 0.5*log_det_sigma - 0.5*(df+M)*np.log1p(quad/df)`.

### 3.3. Thứ tự bắt buộc của Rank-1 Downdate & Update
1. **`remove_vector(k, v)` (Downdate TRƯỚC khi sửa kappa_k, mu_k):**
   - `u = np.sqrt(kappa_k[k] / (kappa_k[k] - 1.0)) * (mu_k[k] - v)`
   - `L_psi[k] = cholesky_rank1_downdate(L_psi[k], u)` (nếu mất tính xác định dương với `diff <= 1e-12`, fallback tính lại `L_psi[k]` trực tiếp từ Eq. 3).
   - Sau đó mới giảm `N_k[k] -= 1`, `sum_v[k] -= v`, `sum_vvT[k] -= np.outer(v, v)`, `kappa_k[k] -= 1.0`, `nu_k[k] -= 1.0`, rồi tính lại `mu_k[k]`.
2. **`add_vector(k, v)` (Update SAU khi sửa kappa_k, mu_k):**
   - Tăng `N_k[k] += 1`, `sum_v[k] += v`, `sum_vvT[k] += np.outer(v, v)`, `kappa_k[k] += 1.0`, `nu_k[k] += 1.0`, rồi tính lại `mu_k[k]`.
   - `u = np.sqrt(kappa_k[k] / (kappa_k[k] - 1.0)) * (mu_k[k] - v)`
   - `L_psi[k] = cholesky_rank1_update(L_psi[k], u)`.
3. **Chống drift định kỳ:** Sau mỗi `recompute_every=10` vòng lặp, tái tính `L_psi[k] = np.linalg.cholesky(Psi_k)` từ `sum_vvT[k]` theo Eq. (3).

### 3.4. Hai chế độ Sampler trong `fit()`
- **`sampler="cholesky"`:** Tính `log_p[k] = np.log(n_kd[d, k] + alpha) + log_multivariate_t(...)` cho mọi $k \in \{0, \dots, K-1\}$, chuẩn hóa bằng `scipy.special.logsumexp`, lấy mẫu `k_new`.
- **`sampler="alias_cholesky"`:**
  - Duy trì tập `active_topics[d] = {k : n_kd[d, k] > 0}` kích thước $K_d$.
  - Tính chính xác `log_p_doc[k] = np.log(n_kd[d, k]) + log_t_fresh(k)` trên `active_topics[d]`, tổng ở log-space là `log_P_doc = logsumexp(...)`.
  - Với mỗi word type $w$, lưu `AliasTable[w]` chứa `log_q_lm_stale[k] = np.log(alpha) + log_t_stale(k)`, `log_Q_lm = logsumexp(log_q_lm_stale)`, và hàng đợi `K` mẫu rút sẵn (hết mẫu thì xây lại bảng).
  - Chạy `mh_steps` (mặc định `2`) bước Metropolis-Hastings:
    - Xác suất chọn nhánh doc: `prob_doc = np.exp(log_P_doc - np.logaddexp(log_P_doc, log_Q_lm))`.
    - Nếu rút nhánh doc: lấy `k_prop` từ phân phối chuẩn hóa trên `active_topics[d]`; ngược lại rút `k_prop` từ `AliasTable[w]` trong $O(1)$.
    - Tính tỉ lệ chấp nhận ở log-space (không dịch chuyển sai lệch gốc giữa `P_doc` và `Q_lm`):
      - `log_pi(k) = np.log(n_kd[d, k] + alpha) + log_t_fresh(k)`
      - `log_q(k) = np.logaddexp(np.log(n_kd[d, k]) + log_t_fresh(k), log_q_lm_stale[k])` nếu `n_kd[d, k] > 0` else `log_q_lm_stale[k]`
      - `log_accept = (log_pi(k_prop) + log_q(k_curr)) - (log_pi(k_curr) + log_q(k_prop))`
      - Chấp nhận `k_curr = k_prop` nếu `np.log(rng.random()) < log_accept`.

### 3.5. Suy luận Văn bản mới & Trích xuất Chủ đề
- `infer_document(doc_vecs: np.ndarray, n_iters: int = 30, burn_in: int = 10) -> np.ndarray`: Chế độ `G-LDA (fix)`, precompute `log_pred_matrix` shape `(N_d, K)` một lần trước vòng lặp, giữ cố định `topic_state`, trả về trung bình $\hat{\boldsymbol{\theta}}_d$ sau `burn_in`.
- `get_top_words(topic_id: int, vocab: list[str], top_n: int = 15) -> list[tuple[str, float]]`: Xếp hạng từ trong `vocab` giảm dần theo `log_multivariate_t` đối với `topic_id`.

## 4. Reference Code Mẫu cho `cholesky_ops.py`

```python
import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import gammaln


def cholesky_rank1_update(L: np.ndarray, u: np.ndarray) -> np.ndarray:
    """L_new @ L_new.T = L @ L.T + u @ u.T trong O(M^2)."""
    L = L.copy()
    x = u.copy()
    M = L.shape[0]
    for k in range(M):
        r = np.hypot(L[k, k], x[k])
        c = r / L[k, k]
        s = x[k] / L[k, k]
        L[k, k] = r
        if k + 1 < M:
            L[k + 1:, k] = (L[k + 1:, k] + s * x[k + 1:]) / c
            x[k + 1:] = c * x[k + 1:] - s * L[k + 1:, k]
    return L


def cholesky_rank1_downdate(L: np.ndarray, u: np.ndarray) -> np.ndarray:
    """L_new @ L_new.T = L @ L.T - u @ u.T trong O(M^2)."""
    L = L.copy()
    x = u.copy()
    M = L.shape[0]
    for k in range(M):
        diff = L[k, k] ** 2 - x[k] ** 2
        if diff <= 1e-12:
            raise ValueError("Cholesky downdate failed: matrix lost positive definiteness.")
        r = np.sqrt(diff)
        c = r / L[k, k]
        s = x[k] / L[k, k]
        L[k, k] = r
        if k + 1 < M:
            L[k + 1:, k] = (L[k + 1:, k] - s * x[k + 1:]) / c
            x[k + 1:] = c * x[k + 1:] - s * L[k + 1:, k]
    return L


def log_multivariate_t(
    v: np.ndarray,
    mu_k: np.ndarray,
    L_psi: np.ndarray,
    kappa_k: float,
    nu_k: float,
) -> float:
    """Log mật độ posterior predictive Multivariate-t (Eq. 1 & 2) trong O(M^2)."""
    M = v.shape[0]
    df = nu_k - M + 1.0
    c_k = (kappa_k + 1.0) / (kappa_k * df)
    log_det_sigma = M * np.log(c_k) + 2.0 * np.sum(np.log(np.diag(L_psi)))
    x = solve_triangular(L_psi, v - mu_k, lower=True, check_finite=False)
    quad = np.dot(x, x) / c_k
    return (
        gammaln(0.5 * (df + M))
        - gammaln(0.5 * df)
        - 0.5 * M * np.log(df * np.pi)
        - 0.5 * log_det_sigma
        - 0.5 * (df + M) * np.log1p(quad / df)
    )
```

## 5. Bộ Kiểm thử Bắt buộc (`pytest`)
Toàn bộ 5 bài test sau trong `tests/test_gaussian_lda.py` phải PASS trước khi bàn giao:
1. `test_cholesky_rank1_roundtrip`: Kiểm chứng `cholesky_rank1_update` và `cholesky_rank1_downdate` khớp `np.linalg.cholesky` với `atol=1e-10` trên $M \in \{2, 10, 50\}$.
2. `test_log_multivariate_t_matches_scipy`: Đối chiếu `log_multivariate_t` với `scipy.stats.multivariate_t.logpdf` trên cả chiều chẵn lẫn chiều lẻ ($M \in \{3, 10, 25\}$) với `atol=1e-10`.
3. `test_topic_state_invariant`: Thực hiện 200 bước `add_vector` / `remove_vector` xen kẽ ngẫu nhiên, xác nhận `L_psi[k] @ L_psi[k].T` khớp $\boldsymbol{\Psi}_k$ tính trực tiếp từ Eq. (2) với `atol=1e-9`.
4. `test_alias_table_accuracy`: Lấy 100,000 mẫu từ `AliasTable` trên phân phối ngẫu nhiên $K = 20$, xác nhận tần suất thực nghiệm khớp xác suất gốc với `atol=1e-2`.
5. `test_synthetic_recovery_and_oov`: Sinh 40 tài liệu từ $K = 3$ cụm Gaussian tách biệt trong $\mathbb{R}^4$; chạy cả `sampler="cholesky"` và `sampler="alias_cholesky"`, xác nhận `log_likelihood` tăng dần, Adjusted Rand Index (ARI) $> 0.95$, và `infer_document` trên văn bản mới chứa toàn vector OOV quanh cụm 1 gán xác suất $> 0.8$ cho đúng cụm đó.
```

