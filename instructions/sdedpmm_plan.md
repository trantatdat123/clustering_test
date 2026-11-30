# Kế hoạch Triển khai Chi tiết Thuật toán One-Pass SDE-DPMM

## Mô tả Mục tiêu (Goal Description)

Triển khai hoàn chỉnh, chuẩn xác toán học và tối ưu hiệu năng cho thuật toán **One-Pass Sentiment Distribution Enhanced Dirichlet Process Mixture Model (SDE-DPMM)** (*"A Sentiment Enhanced Nonparametric Model for Social Media Opinion Clustering"*, Liu Kan, Chen Yu & He Jiarui, CCL 2022) theo đặc tả tại [sdedpmm.md](./sdedpmm.md) và sơ đồ tại [algorithm_logic.md](./algorithm_logic.md).

Thuật toán được đóng gói trong **1 module duy nhất** `src/clustering_test/clustering/sde_dpmm.py` kế thừa trực tiếp `BaseClusterer` từ `src/clustering_test/clustering/base.py` và đăng ký vào `ClustererFactory` dưới hai định danh `"sde_dpmm"` và `"sdedpmm"` (đồng bộ kiến trúc với `ogmc.py`, `dbstream.py`, `igmm.py`, `gaussian_lda.py`).

---

## Điểm Cần Lưu ý & Rà soát Thiết kế (Technical Safeguards)

> [!IMPORTANT]
> **6 Chốt chặn Toán học, Hiệu năng & Kiến trúc (Đã rà soát kỹ trước khi code):**
> 1. **Hiệu đính lỗi thiếu bình phương ở Eq. (12) & vai trò phương sai của $\sigma_k^s$:** Cập nhật hậu nghiệm $\text{Ni}\chi^2$ bắt buộc dùng công thức Welford online $O(1)$ tính chính xác $M_{2,k} = \sum_{j=1}^n (s_j - \bar{s})^2$ (kẹp `max(m2_s, 0.0)` chống nhiễu âm `-1e-16`), và truyền **căn bậc hai** $\tau_n = \sqrt{(1 + \lambda_n)\max(\epsilon_n^2, \epsilon_{\min}^2) / \lambda_n}$ làm tham số `scale` cho mật độ dự đoán Student-$t$ (Eq. 11).
> 2. **Tối ưu thưa $O(\text{nnz})$ cho xác suất từ Eq. (13) & `math.lgamma` thuần C:** Tiền tính tổng nền $S_0 = \sum_{w \in W^{(t)}} [\ln\Gamma(\beta + f_d^{(w)}) - \ln\Gamma(\beta)]$ **1 lần duy nhất** cho mỗi văn bản; với từng cụm $k$, chỉ tính bù cho các từ thực sự xuất hiện trong cụm (`f_kw > 0`) bằng `math.lgamma` chuẩn C (nhanh hơn `scipy.special.gammaln` ~40x trên biến vô hướng và khớp chính xác tới `< 1e-15`). Tương tự, `log_student_t_1d` cài trực tiếp bằng `math.lgamma` + `math.log1p` nhanh hơn ~180x so với `scipy.stats.t.logpdf`.
> 3. **Cập nhật từ vựng trước khi chấm điểm & đồng bộ bộ đếm từ vựng hoạt động:** Ở luồng huấn luyện `partial_fit_predict_one`, kích thước $|V|$ bao gồm cả các từ mới trong $W^{(t)}$ trước khi tính điểm $K + 1$ ứng viên. Ở chế độ dự đoán chỉ đọc `predict_one`, tính `V_eff = len(vocab | set(W_t))` trong $O(|W^{(t)}|)$ mà **tuyệt đối không** ghi vào `self.vocab`.
> 4. **Bảo toàn định danh `cluster_id` đơn điệu & chuẩn hóa mẫu số CRP khi bật cắt tỉa cụm:** Mỗi `SDEClusterState` mang `cluster_id` tăng đơn điệu độc lập với vị trí danh sách. Mẫu số CRP tính theo tổng văn bản đang hoạt động $N_{\text{active}} + \alpha(N_{\text{active}} + 1)$: khi tắt cắt tỉa (mặc định), $N_{\text{active}} = t - 1 \implies D_{\text{crp}} = t + \alpha t - 1$ khớp 100% Eq. (9) của paper; khi bật `idle_ttl` / `max_clusters`, xác suất tiên nghiệm CRP vẫn luôn có tổng đúng bằng `1.0` và các cụm còn sống không bị trôi nhãn lịch sử.
> 5. **Tải lười (Lazy Load) NLTK VADER:** Môi trường hiện có `nltk` nhưng chưa tải gói dữ liệu `vader_lexicon`. Do đó `VaderSentimentScorer` chỉ nạp `SentimentIntensityAnalyzer` khi được khởi tạo thực sự, kèm sẵn `LexiconSentimentScorer` và `PrecomputedSentimentScorer` để mọi luồng code/test chạy offline 100%.
> 6. **Quy chuẩn bắt buộc cho toàn bộ hàm:** Mọi hàm/phương thức đều phải có đầy đủ Python type annotations, docstring ngắn gọn nêu rõ tác dụng + Input + Output + Raises, và inline comment tại các bước toán học nhạy cảm.

---

## Sơ đồ Luồng Xử lý Thuật toán (Algorithm Processing Flows)

### 1. Luồng Tổng thể One-Pass Streaming & Bảo trì Cụm (`partial_fit_predict_one`)

```mermaid
flowchart TD
    InDoc["Văn bản mới d_t: (tokens W_t, sentiment s_t) hoặc raw text"] --> Norm["Chuẩn hóa tokens -> word_counts, doc_len L"]
    Norm --> UpdV["Tăng bước thời gian t <- t + 1 & Mở rộng từ vựng V <- V U set(W_t)"]
    UpdV --> CheckFirst{"Chưa có cụm nào đang hoạt động (K == 0)?"}

    CheckFirst -->|"Đúng (t == 1 hoặc vừa prune hết)"| CreateFirst["Tạo cụm mới với cluster_id = next_id và prior Psi_0"]
    CheckFirst -->|"Sai (K >= 1)"| ScoreLoop["Tính vector log_scores kích thước (K + 1)"]

    subgraph Scoring["Chấm điểm K cụm hiện hữu + 1 cụm mới trong Log-Space"]
        ScoreLoop --> CRP["CRP Prior (Eq. 9): cụm cũ log(n_k / D_crp), cụm mới log(alpha*(N_act+1) / D_crp)"]
        ScoreLoop --> WordP["Word Predictive (Eq. 13): nền S_0 + bù thưa các từ có f_kw > 0"]
        ScoreLoop --> SentP["Sentiment Predictive (Eq. 11): sentiment_weight * log t_{v_n}(s_t | m_n, tau_n)"]
        CRP --> Combine["log_score[k] = log_crp[k] + log_word[k] + w_s * log_sent[k]"]
        WordP --> Combine
        SentP --> Combine
    end

    Combine --> SelectMode{"assignment_mode?"}
    SelectMode -->|"argmax (Table 1)"| PickMax["idx = argmax(log_scores)"]
    SelectMode -->|"sample (Gibbs)"| PickSample["probs = exp(log_scores - logsumexp) -> rút mẫu idx từ rng"]

    PickMax --> IsNew{"idx == K (chọn bàn trống)?"}
    PickSample --> IsNew

    IsNew -->|"Đúng"| AllocNew["Khởi tạo SDEClusterState mới với cluster_id = next_id"]
    IsNew -->|"Sai"| UseExisting["Lấy cụm hiện hữu clusters[idx]"]

    CreateFirst --> UpdateState["Cập nhật cụm đích: word_freq, n_words, Welford (mean_s, m2_s) & Ni-Chi2 (Eq. 12)"]
    AllocNew --> UpdateState
    UseExisting --> UpdateState

    UpdateState --> EmitAssign["Phát sự kiện EventBus 'cluster_created' (nếu mới) & 'document_assigned'"]
    EmitAssign --> CheckMaint{"Đến chu kỳ bảo trì (_should_maintain)?"}
    CheckMaint -->|"Đúng"| RunMaint["Cắt tỉa cụm quá hạn idle_ttl / vượt max_clusters & đồng bộ lại vocab"]
    CheckMaint -->|"Sai"| ReturnID["Trả về nhãn cố định cluster.cluster_id & giải phóng văn bản thô"]
    RunMaint --> ReturnID
```

### 2. Luồng Dự đoán Chỉ Đọc (`predict_one` — Read-Only Inference)

```mermaid
flowchart LR
    QIn["Truy vấn (tokens W_q, sentiment s_q)"] --> QCheck{"K == 0?"}
    QCheck -->|"Đúng"| RetNeg["Trả về -1"]
    QCheck -->|"Sai"| QVocab["Tính V_eff = |V U set(W_q)| (KHÔNG sửa self.vocab)"]
    QVocab --> QScore["Tính log_scores (K + 1) từ trạng thái hiện tại"]
    QScore --> QAllow{"allow_new_cluster?"}
    QAllow -->|"False (mặc định)"| QBestOld["idx = argmax(log_scores[:K]) -> trả clusters[idx].cluster_id"]
    QAllow -->|"True (phát hiện quan điểm lạ)"| QBestAll["idx = argmax(log_scores[:K+1]) -> trả -1 nếu idx == K, ngược lại cluster_id"]
```

### 3. Vòng đời Trạng thái Cụm (`SDEClusterState` Lifecycle)

```mermaid
stateDiagram-v2
    [*] --> PriorEmpty : Khởi tạo với prior Psi_0 = (m0, lambda0, v0, eps0^2)
    PriorEmpty --> ActiveSingle : Hấp thụ văn bản đầu tiên (n_docs = 1, đuôi Student-t dày)
    ActiveSingle --> ActiveGrowing : Hấp thụ thêm văn bản (Welford + Eq. 12 thu hẹp phương sai)
    ActiveGrowing --> ActiveGrowing : Được gán thêm văn bản cùng quan điểm (cập nhật last_updated = t)
    ActiveSingle --> IdleStale : Không nhận văn bản trong > idle_ttl bước
    ActiveGrowing --> IdleStale : Không nhận văn bản trong > idle_ttl bước (và n_docs <= min_size)
    IdleStale --> Pruned : _maintain() thu hồi cụm & giảm trừ _vocab_counts
    Pruned --> [*]
```

---

## Chi tiết Thay đổi Đề xuất & Đặc tả Toàn bộ Hàm (Proposed Changes & Function Specs)

### 1. Module Lõi Thuật toán SDE-DPMM

#### [NEW] `src/clustering_test/clustering/sde_dpmm.py`

Tổ chức module thành **5 tầng logic tách bạch** với đặc tả đầy đủ **Comment tóm tắt**, **Input**, **Output**, và **Logic xử lý** cho từng hàm/phương thức:

---

#### Tầng 0: Cấu hình & Toán tử Xác suất Cơ sở (`Config & Core Math Primitives`)

##### 0.1. `@dataclass class SDEConfig` & `SDEConfig.__post_init__(self) -> None`
- **Comment tóm tắt**: Lưu trữ và kiểm tra tính hợp lệ toàn bộ siêu tham số của mô hình SDE-DPMM (tiên nghiệm DP, Dirichlet từ vựng, $\text{Ni}\chi^2$ cảm xúc, chế độ gán cụm và chính sách bảo trì luồng).
- **Input (Fields)**:
  - `alpha: float = 0.002` (`> 0`, tham số tập trung DP).
  - `beta: float = 0.0004` (`> 0`, tham số làm mượt Dirichlet cho từ).
  - `m0: float = 0.0` ($\in \mathbb{R}$, tâm cảm xúc tiên nghiệm).
  - `lambda0: float = 1.0` (`> 0`, độ tin cậy tiên nghiệm của tâm cảm xúc).
  - `v0: float = 1.0` (`> 0`, bậc tự do tiên nghiệm $\text{Ni}\chi^2$).
  - `eps0: float = 0.01` (`> 0`, căn bậc hai tham số tỷ lệ tiên nghiệm $\epsilon_0 \implies \epsilon_0^2$).
  - `sentiment_weight: float = 1.0` (`>= 0`, trọng số điều chỉnh đóng góp nhánh cảm xúc; bằng `0.0` tương đương DPMM thuần từ vựng).
  - `assignment_mode: Literal["argmax", "sample"] = "argmax"` (chế độ gán nhãn cực đại hậu nghiệm hoặc lấy mẫu xác suất).
  - `min_eps2: float = 1e-12` (`> 0`, sàn kẹp dưới chống suy biến phương sai cảm xúc bằng `0`).
  - `idle_ttl: Optional[int] = None` (`None` hoặc `>= 1`, số bước không hoạt động tối đa trước khi xét cắt tỉa cụm).
  - `min_cluster_size_for_prune: int = 1` (`>= 1`, chỉ cắt tỉa cụm quá hạn `idle_ttl` nếu `n_docs <= min_cluster_size_for_prune`).
  - `max_clusters: Optional[int] = None` (`None` hoặc `>= 1`, giới hạn cứng số cụm đang hoạt động tối đa).
  - `maintenance_interval: int = 500` (`>= 1`, chu kỳ kiểm tra bảo trì cụm theo số văn bản).
  - `seed: Optional[int] = 42` (hạt giống ngẫu nhiên cho chế độ `"sample"`).
- **Output**: Thuộc tính dẫn xuất `self.eps0_sq = max(self.eps0 * self.eps0, self.min_eps2)`. *Raises*: `ValueError` nếu bất kỳ siêu tham số nào ngoài miền hợp lệ.
- **Logic xử lý**: Kiểm tra hữu hạn (`math.isfinite`) và dấu của từng tham số trong `__post_init__`; tính sẵn `eps0_sq = max(eps0 * eps0, min_eps2)`.

##### 0.2. `simple_tokenize(text: str, *, lowercase: bool = True, stopwords: Optional[Set[str]] = None) -> List[str]`
- **Comment tóm tắt**: Tách chuỗi văn bản ngắn thành danh sách từ đơn (hỗ trợ cả chữ cái Latinh, tiếng Việt Unicode NFC và token ghép dấu gạch dưới `_` của PhoBERT/pyvi).
- **Input**: `text: str` (văn bản thô); `lowercase: bool = True`; `stopwords: Optional[Set[str]] = None`.
- **Output**: `tokens: List[str]` — Danh sách token đã lọc rỗng và loại stopwords (có thể rỗng `[]` nếu chuỗi chỉ chứa ký tự đặc biệt).
- **Logic xử lý**: Chuẩn hóa `unicodedata.normalize("NFC", text)`, hạ chữ thường nếu `lowercase=True`, trích xuất các cụm ký tự chữ/số bằng biểu thức chính quy `\w+` (loại token chỉ toàn dấu `_`), lọc bỏ các từ nằm trong `stopwords`.

##### 0.3. `rising_log_factorial(base: float, count: int) -> float`
- **Comment tóm tắt**: Tính chính xác tổng log giai thừa tăng $\ln\Gamma(\text{base} + \text{count}) - \ln\Gamma(\text{base}) = \sum_{j=0}^{\text{count}-1} \ln(\text{base} + j)$ trong miền log mà không tràn số.
- **Input**: `base: float` (`> 0`); `count: int` (`>= 0`).
- **Output**: `val: float` (`0.0` nếu `count == 0`). *Raises*: `ValueError` nếu `base <= 0` hoặc `count < 0`.
- **Logic xử lý**: Nếu `count == 0` trả `0.0`; nếu `count == 1` trả thẳng `math.log(base)` (nhánh siêu nhanh cho từ xuất hiện 1 lần trong câu ngắn); nếu `count == 2` trả `math.log(base * (base + 1.0))`; nếu `count > 2` trả `math.lgamma(base + count) - math.lgamma(base)`.

##### 0.4. `log_student_t_1d(x: float, df: float, loc: float, scale: float) -> float`
- **Comment tóm tắt**: Tính mật độ xác suất log của phân phối Student-$t$ 1 chiều $\log t_{\nu}(x \mid \mu, \tau)$ bằng hàm C chuẩn `math.lgamma` và `math.log1p`.
- **Input**: `x: float` (điểm cảm xúc $s_i \in \mathbb{R}$); `df: float` (`> 0`, bậc tự do $v_n$); `loc: float` (tâm $m_n$); `scale: float` (`> 0`, độ lệch tỷ lệ $\tau_n$).
- **Output**: `log_pdf: float` — Khớp `scipy.stats.t.logpdf(x, df=df, loc=loc, scale=scale)` tới sai số `< 1e-14`. *Raises*: `ValueError` nếu `df <= 0`, `scale <= 0`, hoặc đầu vào không hữu hạn.
- **Logic xử lý**: Tính chuẩn hóa chuẩn tắc `z = (x - loc) / scale`, trả về `math.lgamma(0.5 * (df + 1.0)) - math.lgamma(0.5 * df) - 0.5 * math.log(df * math.pi) - math.log(scale) - 0.5 * (df + 1.0) * math.log1p((z * z) / df)`.

---

#### Tầng 1: Giao diện & Bộ Chấm điểm Cảm xúc (`Sentiment Scorers`)

##### 1.1. `@runtime_checkable class SentimentScorer(Protocol)` — `score(self, text: str) -> float`
- **Comment tóm tắt**: Giao thức chuẩn hóa mọi bộ trích xuất cường độ cảm xúc nhận văn bản thô `str` và trả về điểm số thực `float`.
- **Input / Output**: `text: str -> float` ($\in \mathbb{R}$, thông thường trong `[-1.0, 1.0]`).

##### 1.2. `class VaderSentimentScorer` — `__init__(self) -> None` & `score(self, text: str) -> float`
- **Comment tóm tắt**: Bộ chấm điểm cảm xúc dùng NLTK VADER (`polarity_scores(text)["compound"]` theo đúng Section 5.1.1 của paper), nạp lười từ điển để không gây lỗi khi import module.
- **Input / Output**: `__init__` nạp `SentimentIntensityAnalyzer()` (ném `RuntimeError` kèm hướng dẫn `nltk.download('vader_lexicon')` nếu thiếu tài nguyên local); `score(text: str) -> float` trả về điểm `compound` trong `[-1.0, 1.0]`.
- **Logic xử lý**: Kiểm tra `isinstance(text, str)`; nếu chuỗi rỗng trả `0.0`; ngược lại trả `float(self._analyzer.polarity_scores(text)["compound"])`.

##### 1.3. `class LexiconSentimentScorer` — `__init__(self, pos_words: Optional[Iterable[str]] = None, neg_words: Optional[Iterable[str]] = None, scale: float = 1.0) -> None` & `score(self, text: str) -> float`
- **Comment tóm tắt**: Bộ chấm điểm cảm xúc từ điển nhẹ chạy offline 100% (tích hợp sẵn tập từ cảm xúc cơ bản tiếng Anh & tiếng Việt + xử lý từ phủ định `not/không/chẳng`), phục vụ demo, notebook và kiểm thử độc lập không cần mạng.
- **Input / Output**: Nhận tập từ tích cực/tiêu cực tùy chỉnh; `score(text: str) -> float` trả về điểm chuẩn hóa mượt `(n_pos - n_neg) / sqrt(n_pos + n_neg + 1.0)` kẹp trong `[-scale, scale]`.
- **Logic xử lý**: Tách từ qua `simple_tokenize(text)`, đảo dấu cực tính nếu từ ngay trước là từ phủ định (`"not"`, `"no"`, `"never"`, `"không"`, `"chẳng"`, `"chưa"`), tổng hợp điểm và trả về `float`.

##### 1.4. `class PrecomputedSentimentScorer` — `__init__(self, mapping: Mapping[str, float], default: float = 0.0) -> None` & `score(self, text: str) -> float`
- **Comment tóm tắt**: Bộ tra cứu điểm cảm xúc đã tính sẵn (ví dụ từ mô hình PhoBERT sentiment bên ngoài) theo khóa văn bản.
- **Input / Output / Logic xử lý**: Nhận từ điển `mapping: Mapping[str, float]` và giá trị mặc định `default`; `score(text)` trả về `float(self._mapping.get(text, self._default))`.

---

#### Tầng 2: Hậu nghiệm Cảm xúc & Trạng thái Cụm (`SentimentPosterior` & `SDEClusterState`)

##### 2.1. `@dataclass class SentimentPosterior`
- **Comment tóm tắt**: Quản lý thống kê trực tuyến Welford (`n_docs`, `mean_s`, `m2_s`) và bộ 4 tham số hậu nghiệm $\text{Ni}\chi^2$ (`m_n`, `lambda_n`, `v_n`, `eps2_n`) cho phân phối cảm xúc của một cụm.
- **Các phương thức thành phần**:
  1. **`SentimentPosterior.from_prior(cls, m0: float, lambda0: float, v0: float, eps0_sq: float) -> SentimentPosterior`**:
     - *Tác dụng*: Tạo đối tượng hậu nghiệm khởi đầu từ tiên nghiệm $\Psi_0$ khi cụm chưa có văn bản nào (`n_docs = 0`).
     - *Input / Output*: Nhận `(m0, lambda0, v0, eps0_sq)`, trả về `SentimentPosterior(m_n=m0, lambda_n=lambda0, v_n=v0, eps2_n=eps0_sq)`.
  2. **`SentimentPosterior.predictive_scale(self, min_eps2: float = 1e-12) -> float`**:
     - *Tác dụng*: Tính độ lệch tỷ lệ dự đoán $\tau_n = \sqrt{(1 + \lambda_n)\max(\epsilon_n^2, \epsilon_{\min}^2) / \lambda_n}$ cho phân phối Student-$t$ (Eq. 11).
     - *Input / Output / Logic*: Nhận `min_eps2 > 0`, kẹp `safe_eps2 = max(self.eps2_n, min_eps2)`, trả về `math.sqrt((1.0 + self.lambda_n) * safe_eps2 / self.lambda_n)`.
  3. **`SentimentPosterior.log_predictive(self, s_i: float, min_eps2: float = 1e-12) -> float`**:
     - *Tác dụng*: Đánh giá mật độ dự đoán hậu nghiệm log $\log p(s_i \mid \Psi_n)$ theo Eq. (11).
     - *Input / Output / Logic*: Nhận `s_i: float` và `min_eps2`, gọi `log_student_t_1d(s_i, df=self.v_n, loc=self.m_n, scale=self.predictive_scale(min_eps2))`.
  4. **`SentimentPosterior.update(self, s_i: float, m0: float, lambda0: float, v0: float, eps0_sq: float, min_eps2: float = 1e-12) -> None`**:
     - *Tác dụng*: Cập nhật $O(1)$ trung bình, tổng bình phương độ lệch Welford và bộ tham số hậu nghiệm $\text{Ni}\chi^2$ theo Eq. (12) đã sửa lỗi bình phương.
     - *Input*: Điểm cảm xúc mới `s_i: float` và bộ tiên nghiệm `(m0, lambda0, v0, eps0_sq, min_eps2)`.
     - *Output*: `None` (cập nhật in-place).
     - *Logic xử lý*:
       1. Tăng `self.n_docs += 1`; tính `delta = s_i - self.mean_s`, `self.mean_s += delta / self.n_docs`, `self.m2_s = max(0.0, self.m2_s + delta * (s_i - self.mean_s))`.
       2. Đặt `n = float(self.n_docs)`, `self.lambda_n = lambda0 + n`, `self.m_n = (lambda0 * m0 + n * self.mean_s) / self.lambda_n`, `self.v_n = v0 + n`.
       3. Tính `vn_eps2 = v0 * eps0_sq + self.m2_s + (n * lambda0 / self.lambda_n) * ((m0 - self.mean_s) ** 2)` và gán `self.eps2_n = max(vn_eps2 / self.v_n, min_eps2)`.
  5. **`SentimentPosterior.clone(self) -> SentimentPosterior`**:
     - *Tác dụng / Input / Output*: Sao chép độc lập trạng thái `SentimentPosterior` (không nhận tham số, trả về bản sao mới).

##### 2.2. `@dataclass class SDEClusterState`
- **Comment tóm tắt**: Đại diện đầy đủ hồ sơ thống kê của một cụm quan điểm $z_k$, kết hợp bảng tần suất từ thưa (`word_freq`), tổng số từ (`n_words`), hậu nghiệm cảm xúc (`sentiment`), và dấu thời gian hoạt động (`created_at`, `last_updated`).
- **Các phương thức thành phần**:
  1. **`SDEClusterState.add_document(self, word_counts: Mapping[str, int], doc_len: int, sentiment_score: float, cfg: SDEConfig, timestamp: int) -> None`**:
     - *Tác dụng*: Hấp thụ một văn bản mới vào cụm, cập nhật đồng thời thống kê từ vựng Bag-of-Words và hậu nghiệm cảm xúc $\text{Ni}\chi^2$.
     - *Input*: `word_counts: Mapping[str, int]`, `doc_len: int` (`>= 0`), `sentiment_score: float`, `cfg: SDEConfig`, `timestamp: int`.
     - *Output*: `None` (cập nhật in-place).
     - *Logic xử lý*: Tăng `self.n_docs += 1`, `self.n_words += doc_len`, `self.last_updated = timestamp`; cộng dồn từng cặp `(w, cnt)` vào `self.word_freq`; gọi `self.sentiment.update(sentiment_score, cfg.m0, cfg.lambda0, cfg.v0, cfg.eps0_sq, cfg.min_eps2)`.
  2. **`SDEClusterState.top_words(self, top_n: int = 10) -> List[Tuple[str, int]]`**:
     - *Tác dụng / Input / Output / Logic*: Nhận `top_n >= 1`, trả về danh sách tối đa `top_n` cặp `(word, count)` giảm dần theo tần suất (nếu bằng tần suất thì xếp theo thứ tự từ điển tăng dần để tất định).
  3. **`SDEClusterState.clone(self) -> SDEClusterState`**:
     - *Tác dụng / Input / Output*: Trả về bản sao sâu độc lập của `SDEClusterState`.

---

#### Tầng 3: Lớp Mô hình Phân cụm Luồng `SDEDPMM(BaseClusterer)`

##### 3.1. `@ClustererFactory.register("sde_dpmm", "sdedpmm") class SDEDPMM(BaseClusterer)` — `__init__(...) -> None`
- **Comment tóm tắt**: Khởi tạo mô hình phân cụm luồng văn bản ngắn SDE-DPMM kế thừa `BaseClusterer`, hỗ trợ truyền trực tiếp `SDEConfig` hoặc truyền rời từng siêu tham số qua `ClustererFactory.create(...)`.
- **Input**:
  - `config: Optional[SDEConfig] = None` (nếu truyền sẽ dùng trực tiếp).
  - Các siêu tham số từ khóa: `alpha=0.002`, `beta=0.0004`, `m0=0.0`, `lambda0=1.0`, `v0=1.0`, `eps0=0.01`, `sentiment_weight=1.0`, `assignment_mode="argmax"`, `min_eps2=1e-12`, `idle_ttl=None`, `min_cluster_size_for_prune=1`, `max_clusters=None`, `maintenance_interval=500`, `seed=42`.
  - `sentiment_scorer: Optional[SentimentScorer] = None` (mặc định tạo `LexiconSentimentScorer()` nhẹ cho `process_text` nếu người dùng không truyền `sentiment_score`).
  - `tokenizer: Optional[Callable[[str], List[str]]] = None` (mặc định `simple_tokenize`).
  - `event_bus: Optional[ClusterEventBus] = None`.
- **Output**: `None`.
- **Logic xử lý**: Gọi `super().__init__(event_bus=event_bus)`, khởi tạo `self.cfg = config or SDEConfig(...)`, tạo `self.rng = np.random.default_rng(self.cfg.seed)`, khởi tạo trạng thái luồng rỗng: `self.clusters: List[SDEClusterState] = []`, `self.vocab: Set[str] = set()`, `self._vocab_counts: Counter[str] = Counter()`, `self.total_docs: int = 0`, `self._active_docs: int = 0`, `self._next_cluster_id: int = 0`, `self._prior_sentiment = SentimentPosterior.from_prior(...)`.

##### 3.2. `SDEDPMM._normalize_tokens(self, tokens: Sequence[Any]) -> Tuple[Counter[str], int]`
- **Comment tóm tắt**: Chuẩn hóa danh sách token đầu vào của một văn bản về bảng đếm tần suất từ `Counter[str]` và độ dài văn bản `L`.
- **Input**: `tokens: Sequence[Any]` (danh sách `str` hoặc token ID nguyên; từ chối `isinstance(tokens, (str, bytes))` để tránh lỗi truyền nhầm chuỗi chưa tách từ).
- **Output**: `(word_counts: Counter[str], doc_len: int)`. *Raises*: `TypeError` nếu truyền thẳng `str`/`bytes`.
- **Logic xử lý**: Kiểm tra không phải `str`/`bytes`; ép từng phần tử khác rỗng sang `str`, đếm vào `Counter`, tính tổng `doc_len = sum(word_counts.values())` và trả về.

##### 3.3. `SDEDPMM._compute_log_word_scores(self, word_counts: Mapping[str, int], doc_len: int, vocab_size: int) -> Tuple[List[float], float]`
- **Comment tóm tắt**: Tính đồng thời log xác suất dự đoán từ vựng (Eq. 13) cho toàn bộ $K$ cụm hiện hữu và $1$ cụm mới bằng thuật toán bù thưa trên nền $S_0$.
- **Input**: `word_counts: Mapping[str, int]`, `doc_len: int`, `vocab_size: int` ($|V|$ đã bao gồm từ của văn bản hiện tại).
- **Output**: `(existing_log_w: List[float], new_log_w: float)` — Danh sách độ dài $K$ và giá trị vô hướng cho cụm mới.
- **Logic xử lý**:
  1. Nếu `doc_len == 0` hoặc `vocab_size == 0`: trả về `([0.0] * len(self.clusters), 0.0)`.
  2. Tiền tính 1 lần cho văn bản: với mỗi `(w, cnt)` trong `word_counts`, tính `d0 = rising_log_factorial(beta, cnt)`, lưu `delta0_map[w] = d0` và cộng vào tổng nền `s0 += d0`.
  3. Tính cho cụm mới ($N_{\text{new}} = 0$): `v_beta = vocab_size * beta`, `new_log_w = s0 - rising_log_factorial(v_beta, doc_len)`.
  4. Với mỗi cụm hiện hữu `c` trong `self.clusters`: khởi tạo `log_num = s0`; duyệt `(w, cnt)` trong `word_counts`, chỉ khi `f_kw = c.word_freq.get(w, 0) > 0` mới cộng bù `rising_log_factorial(f_kw + beta, cnt) - delta0_map[w]`; tính `log_den = rising_log_factorial(c.n_words + v_beta, doc_len)` và lưu `log_num - log_den`.

##### 3.4. `SDEDPMM._score_candidates(self, word_counts: Mapping[str, int], doc_len: int, sentiment_score: float, vocab_size: int) -> np.ndarray`
- **Comment tóm tắt**: Tổng hợp điểm hậu nghiệm log chưa chuẩn hóa (Eq. 8–11, 13) cho $K$ cụm hiện hữu và ứng viên cụm mới ở vị trí chỉ số $K$.
- **Input**: `word_counts: Mapping[str, int]`, `doc_len: int`, `sentiment_score: float` (hữu hạn), `vocab_size: int`.
- **Output**: `log_scores: np.ndarray` — Mảng 1D `float64` kích thước `(K + 1,)`.
- **Logic xử lý**:
  1. Kiểm tra `math.isfinite(sentiment_score)`.
  2. Tính mẫu số CRP chuẩn hóa: `n_act = float(self._active_docs)`, `denom_crp = n_act + alpha * (n_act + 1.0)`, `log_denom = math.log(denom_crp)`.
  3. Gọi `_compute_log_word_scores(word_counts, doc_len, vocab_size)` lấy `(existing_log_w, new_log_w)`.
  4. Với mỗi cụm `idx, c` trong `enumerate(self.clusters)`:
     - `log_crp = math.log(float(c.n_docs)) - log_denom`
     - `log_s = c.sentiment.log_predictive(sentiment_score, cfg.min_eps2) if w_s > 0.0 else 0.0`
     - `log_scores[idx] = log_crp + existing_log_w[idx] + w_s * log_s`
  5. Với ứng viên cụm mới tại vị trí `K`:
     - `log_crp_new = math.log(alpha * (n_act + 1.0)) - log_denom`
     - `log_s_new = self._prior_sentiment.log_predictive(sentiment_score, cfg.min_eps2) if w_s > 0.0 else 0.0`
     - `log_scores[K] = log_crp_new + new_log_w + w_s * log_s_new`
  6. Trả về `log_scores`.

##### 3.5. `SDEDPMM._select_cluster_index(self, log_scores: np.ndarray) -> int`
- **Comment tóm tắt**: Quyết định chỉ số ứng viên thắng cuộc trong `{0, ..., K}` theo cấu hình `assignment_mode` (`"argmax"` hoặc `"sample"`).
- **Input**: `log_scores: np.ndarray` kích thước `(K + 1,)`, kiểu `float64`.
- **Output**: `chosen_idx: int` thuộc `[0, K]`.
- **Logic xử lý**: Nếu `cfg.assignment_mode == "argmax"`, trả về `int(np.argmax(log_scores))`; nếu `"sample"`, chuẩn hóa xác suất bằng `probs = np.exp(log_scores - float(logsumexp(log_scores)))`, rút số ngẫu nhiên `u = float(self.rng.random())` và trả về `min(int(np.searchsorted(np.cumsum(probs), u, side="right")), len(log_scores) - 1)`.

##### 3.6. `SDEDPMM._should_maintain(self) -> bool` & `SDEDPMM._maintain(self) -> int`
- **Comment tóm tắt**: Kiểm tra điều kiện định kỳ và thực thi bảo trì bộ nhớ cụm (cắt tỉa cụm không hoạt động quá `idle_ttl` hoặc vượt trần `max_clusters`), đồng bộ lại từ vựng và tổng số văn bản hoạt động.
- **Input / Output**: `_should_maintain() -> bool`; `_maintain() -> int` (trả về số lượng cụm vừa bị cắt tỉa).
- **Logic xử lý**:
  - `_should_maintain`: Trả về `True` nếu `(cfg.idle_ttl is not None and self.total_docs % cfg.maintenance_interval == 0)` hoặc `(cfg.max_clusters is not None and len(self.clusters) > cfg.max_clusters)`.
  - `_maintain`:
    1. Nếu `cfg.idle_ttl is not None`: lọc bỏ các cụm có `(self.total_docs - c.last_updated) > cfg.idle_ttl` **và** `c.n_docs <= cfg.min_cluster_size_for_prune`.
    2. Nếu `cfg.max_clusters is not None` và số cụm còn lại vẫn `> cfg.max_clusters`: sắp xếp ưu tiên giữ các cụm có `(c.n_docs, c.last_updated)` lớn hơn, cắt bỏ phần dư yếu nhất.
    3. Với mỗi cụm bị loại bỏ: trừ `c.n_docs` khỏi `self._active_docs`, trừ `c.word_freq` khỏi `self._vocab_counts` và xóa các từ có tổng tần suất `<= 0` khỏi `self.vocab`.
    4. Nếu có ít nhất 1 cụm bị loại, phát sự kiện `self.event_bus.emit("clusters_maintained", {"pruned": n_pruned, "remaining": len(self.clusters), "t": self.total_docs})`. Trả về `n_pruned`.

##### 3.7. `SDEDPMM.partial_fit_predict_one(self, tokens: Sequence[Any], sentiment_score: float) -> int` & `SDEDPMM.process_document(...) -> int`
- **Comment tóm tắt**: Xử lý trực tuyến một lượt (one-pass) một văn bản đã tách từ kèm điểm cảm xúc, tự động gán cụm hoặc sinh cụm mới và cập nhật hậu nghiệm ngay lập tức.
- **Input**: `tokens: Sequence[Any]` (danh sách từ của văn bản $d_t$, cho phép rỗng `[]`); `sentiment_score: float` (điểm cảm xúc thực $s_t \in \mathbb{R}$).
- **Output**: `cluster_id: int` — Định danh cụm bất biến được gán cho văn bản $d_t$. *Raises*: `TypeError` nếu `tokens` là `str`; `ValueError` nếu `sentiment_score` là `NaN`/`Inf`.
- **Logic xử lý**:
  1. Chuẩn hóa `(word_counts, doc_len) = self._normalize_tokens(tokens)` và kiểm tra `math.isfinite(sentiment_score)`.
  2. Tăng `self.total_docs += 1`; cập nhật `self.vocab.update(word_counts.keys())` **trước** khi chấm điểm (Gotcha #5).
  3. Nếu `len(self.clusters) == 0` (tài liệu đầu tiên $t = 1$ hoặc sau khi prune rỗng): đặt `chosen_idx = 0`. Ngược lại gọi `log_scores = self._score_candidates(word_counts, doc_len, sentiment_score, len(self.vocab))` và `chosen_idx = self._select_cluster_index(log_scores)`.
  4. Nếu `chosen_idx == len(self.clusters)`: cấp `cid = self._next_cluster_id`, tăng `_next_cluster_id += 1`, khởi tạo `SDEClusterState` mới từ `_prior_sentiment.clone()`, append vào `self.clusters`, đặt `is_new = True`. Ngược lại lấy `target = self.clusters[chosen_idx]`, `is_new = False`.
  5. Gọi `target.add_document(word_counts, doc_len, float(sentiment_score), self.cfg, self.total_docs)`, tăng `self._active_docs += 1` và cộng `word_counts` vào `self._vocab_counts`.
  6. Phát sự kiện `"cluster_created"` (nếu `is_new`) và `"document_assigned"` trên `self.event_bus`.
  7. Nếu `self._should_maintain()`, gọi `self._maintain()`. Trả về `target.cluster_id`. (`process_document` là bí danh gọi thẳng `partial_fit_predict_one`).

##### 3.8. `SDEDPMM.process_text(self, text: str, sentiment_score: Optional[float] = None) -> int`
- **Comment tóm tắt**: Đường ống tiện lợi đầu-cuối cho một văn bản thô: tự động tách từ qua `self.tokenizer`, chấm cảm xúc qua `self.sentiment_scorer` (nếu chưa truyền `sentiment_score`), và cập nhật phân cụm một lượt.
- **Input**: `text: str`; `sentiment_score: Optional[float] = None`.
- **Output**: `cluster_id: int`.
- **Logic xử lý**: Gọi `tokens = self.tokenizer(text)`, tính `s_val = float(self.sentiment_scorer.score(text)) if sentiment_score is None else float(sentiment_score)`, trả về `self.partial_fit_predict_one(tokens, s_val)`.

##### 3.9. `SDEDPMM.fit_predict_stream(self, stream: Iterable[Any]) -> np.ndarray`
- **Comment tóm tắt**: Chạy phân cụm một lượt trên toàn bộ dòng dữ liệu (hỗ trợ phần tử dạng `(tokens, sentiment_score)` hoặc chuỗi văn bản thô `str`) và trả về mảng nhãn cụm.
- **Input**: `stream: Iterable[Any]` — Dòng các cặp `(tokens, sentiment)` hoặc chuỗi `str`.
- **Output**: `labels: np.ndarray` — Mảng 1D `int64` kích thước `(N,)` chứa `cluster_id` của từng mẫu theo đúng thứ tự đến.
- **Logic xử lý**: Duyệt tuần tự từng phần tử trong `stream`: nếu là `str` gọi `process_text(item)`, nếu là tuple/list 2 phần tử `(first, s_val)` thì gọi `process_text(first, s_val)` (khi `first` là `str`) hoặc `partial_fit_predict_one(first, s_val)` (khi `first` là sequence token); thu thập kết quả vào `np.array(..., dtype=np.int64)`.

##### 3.10. `SDEDPMM.predict_one(self, tokens: Sequence[Any], sentiment_score: float, *, allow_new_cluster: bool = False) -> int`, `SDEDPMM.predict(...) -> int`, và `SDEDPMM.predict_batch(...) -> np.ndarray`
- **Comment tóm tắt**: Dự đoán nhãn cụm ở chế độ **chỉ đọc (read-only)** hoàn toàn không làm biến đổi `vocab`, `total_docs`, `rng` hay các cụm đang có.
- **Input**: `tokens: Sequence[Any]` (hoặc `text: str` trong `predict`), `sentiment_score: Optional[float]`, `allow_new_cluster: bool = False`.
- **Output**: `cluster_id: int` (trả về `-1` nếu chưa có cụm nào hoặc khi `allow_new_cluster=True` và ứng viên cụm mới có điểm cao nhất); `predict_batch -> np.ndarray` `(B,) int64`.
- **Logic xử lý**:
  1. Nếu `len(self.clusters) == 0`: trả về `-1`.
  2. Chuẩn hóa `(word_counts, doc_len)`; tính kích thước từ vựng hiệu dụng tạm thời `v_eff = len(self.vocab) + sum(1 for w in word_counts if w not in self.vocab)` mà **không** ghi vào `self.vocab`.
  3. Tính `log_scores = self._score_candidates(word_counts, doc_len, float(sentiment_score), v_eff)`.
  4. Nếu `allow_new_cluster`: lấy `idx = int(np.argmax(log_scores))`, trả `-1` nếu `idx == len(self.clusters)` ngược lại `self.clusters[idx].cluster_id`. Nếu `not allow_new_cluster`: lấy `idx = int(np.argmax(log_scores[:-1]))`, trả `self.clusters[idx].cluster_id`.

##### 3.11. `SDEDPMM.get_cluster_summary(self, top_n_words: int = 10) -> List[Dict[str, Any]]` & `SDEDPMM.get_state(self) -> Dict[str, Any]`
- **Comment tóm tắt**: Trích xuất báo cáo tóm tắt từng cụm quan điểm (từ khóa đặc trưng, trung bình/độ lệch cảm xúc, số văn bản) và trạng thái tổng thể theo hợp đồng `BaseClusterer.get_state()`.
- **Input / Output / Logic xử lý**:
  - `get_cluster_summary(top_n_words=10) -> List[Dict[str, Any]]`: Với mỗi cụm đang hoạt động, xuất `cluster_id`, `n_docs`, `n_words`, `mean_sentiment` (`mean_s`), `posterior_loc` (`m_n`), `posterior_df` (`v_n`), `predictive_scale`, `top_words`, `created_at`, `last_updated`.
  - `get_state() -> Dict[str, Any]`: Xuất `total_docs`, `active_docs`, `n_clusters`, `vocab_size`, `params` (`asdict(self.cfg)`), và `clusters` (`get_cluster_summary(top_n_words=5)`).

---

#### Tầng 4: Bộ Độ đo Đánh giá Phân cụm Quan điểm (`Opinion Clustering Metrics`)

##### 4.1. `clustering_accuracy(y_true: Sequence[int], y_pred: Sequence[int]) -> float`
- **Comment tóm tắt**: Tính Clustering Accuracy (Acc) bất biến với hoán vị nhãn bằng thuật toán ghép cặp cực đại Hungarian (`scipy.optimize.linear_sum_assignment`), xử lý chính xác cả khi số cụm dự đoán $K_{\text{pred}}$ khác số cụm thật $K_{\text{true}}$.
- **Input**: `y_true: Sequence[int]`, `y_pred: Sequence[int]` cùng độ dài $N \ge 0$.
- **Output**: `acc: float` thuộc `[0.0, 1.0]` (`1.0` nếu $N == 0$). *Raises*: `ValueError` nếu hai mảng khác độ dài hoặc không phải 1D.
- **Logic xử lý**: Ánh xạ các nhãn rời rạc của `y_true` và `y_pred` về chỉ số liên tục `[0, C_true - 1]` và `[0, C_pred - 1]`; dựng ma trận tần suất giao thoa `contingency` kích thước `(C_true, C_pred)` bằng `np.add.at`; giải `row_ind, col_ind = linear_sum_assignment(contingency.max() - contingency)` và trả về `float(contingency[row_ind, col_ind].sum()) / float(N)`.

##### 4.2. `evaluate_opinion_clustering(y_true: Sequence[int], y_pred: Sequence[int]) -> Dict[str, float]`
- **Comment tóm tắt**: Tính trọn bộ 5 thước đo chuẩn của bài báo CCL 2022 (NMI, Hungarian Accuracy, FMI, Homogeneity, Completeness) kèm thống kê số lượng cụm.
- **Input**: `y_true: Sequence[int]`, `y_pred: Sequence[int]` cùng độ dài $N \ge 1$.
- **Output**: `metrics: Dict[str, float]` gồm `"nmi"`, `"accuracy"`, `"fmi"`, `"homogeneity"`, `"completeness"`, `"n_clusters_pred"`, `"n_clusters_true"`.
- **Logic xử lý**: Kết hợp `clustering_accuracy` với `normalized_mutual_info_score`, `fowlkes_mallows_score`, `homogeneity_score`, `completeness_score` từ `sklearn.metrics`.

---

### 2. Xuất Module & Cập nhật Tài liệu

#### [MODIFY] `src/clustering_test/clustering/__init__.py`
Export `SDEDPMM`, `SDEConfig`, `SDEClusterState`, `SentimentPosterior`, `SentimentScorer`, `VaderSentimentScorer`, `LexiconSentimentScorer`, `PrecomputedSentimentScorer`, `clustering_accuracy`, `evaluate_opinion_clustering` trong `__all__`.

#### [MODIFY] `README.md`
Bổ sung `SDEDPMM` vào danh sách thuật toán phân cụm trực tuyến và ví dụ khởi tạo qua `ClustererFactory.create("sde_dpmm", ...)`.

---

### 3. Bộ Kiểm thử Tự động Toàn diện

#### [NEW] `tests/test_sde_dpmm.py`

Triển khai đầy đủ **8 bài kiểm thử bắt buộc** trong `instructions/sdedpmm.md` và **4 bài kiểm thử mở rộng** cho tích hợp `BaseClusterer` & bảo trì luồng:

1. **`test_welford_ni_chi2_matches_batch() -> None`**:
   - *Tác dụng*: Kiểm chứng cập nhật Welford + $\text{Ni}\chi^2$ trực tuyến khớp tuyệt đối với công thức tính gộp (batch) và khớp ví dụ số minh họa ở Section 1.3 (`s_1=0.6, s_2=0.8 -> m_2=0.4667, eps2_2=0.1189, tau_2=0.3981`).
   - *Input / Output*: Chuỗi 50 điểm cảm xúc ngẫu nhiên $\implies$ sai số `< 1e-12` cho `mean_s`, `m2_s`, `m_n`, `lambda_n`, `v_n`, `eps2_n`.
2. **`test_word_predictive_sums_to_one() -> None`**:
   - *Tác dụng*: Xác nhận tổng xác suất dự đoán từ Eq. (13) trên mọi chuỗi từ độ dài $L = 3$ thuộc $V^L$ ($|V| = 4$) bằng đúng `1.0` (`atol=1e-12`) cho cả cụm rỗng mới lẫn cụm đã có dữ liệu.
3. **`test_student_t_prior_for_new_cluster() -> None`**:
   - *Tác dụng*: Đối chiếu `log_student_t_1d` và `SentimentPosterior.log_predictive` với `scipy.stats.t.logpdf` ở cả tiên nghiệm Cauchy ($v_0 = 1$) lẫn hậu nghiệm ($v_n = 15$) trên dải `s_i` rộng (`atol=1e-12`).
4. **`test_sentiment_splits_same_topic_opposite_stances() -> None`**:
   - *Tác dụng*: Sinh dòng bình luận cùng từ vựng chủ đề (`"policy tax reform budget"`) nhưng nửa tích cực (`s ~ +0.85`) và nửa tiêu cực (`s ~ -0.85`); xác nhận `SDEDPMM` (`sentiment_weight=1.0`) tách chuẩn xác 2 cụm đối lập (Hungarian Acc `> 0.95`), trong khi tắt cảm xúc (`sentiment_weight=0.0`) gộp tất cả làm 1 cụm.
5. **`test_topic_splits_same_sentiment() -> None`**:
   - *Tác dụng*: Sinh dòng bình luận cùng mức cảm xúc tích cực (`s ~ +0.75`) nhưng khác hẳn từ vựng chủ đề (thể thao vs y tế); xác nhận mô hình tách chuẩn xác thành các cụm chủ đề riêng biệt (NMI, Acc `> 0.95`).
6. **`test_no_underflow_long_document() -> None`**:
   - *Tác dụng*: Đưa văn bản rất dài ($L = 2.500$ từ) qua mô hình và xác nhận mọi `log_scores` đều hữu hạn (`np.all(np.isfinite(log_scores))`), không xảy ra underflow về `0` hay `-inf`.
7. **`test_empty_document_and_all_neutral_scores() -> None`**:
   - *Tác dụng*: Đưa văn bản rỗng `tokens = []` và chuỗi 50 văn bản trung tính liên tiếp `s_i = 0.0`; xác nhận `min_eps2` bảo vệ an toàn không sinh `ZeroDivisionError` hay `NaN`.
8. **`test_hungarian_accuracy_permutation_invariant() -> None`**:
   - *Tác dụng*: Kiểm chứng `clustering_accuracy` cho kết quả bất biến tuyệt đối dưới mọi phép hoán vị nhãn dự đoán và xử lý đúng bảng giao thoa chữ nhật khi $K_{\text{pred}} \neq K_{\text{true}}$.
9. **`test_sampling_mode_seed_reproducibility() -> None`**:
   - *Tác dụng*: Kiểm chứng `assignment_mode="sample"` với cùng `seed` tái lập giống hệt 100% chuỗi nhãn cụm và trạng thái hậu nghiệm.
10. **`test_readonly_predict_no_state_mutation() -> None`**:
    - *Tác dụng*: Kiểm chứng `predict_one` / `predict` / `predict_batch` (kể cả khi truy vấn chứa từ OOV mới và bật `allow_new_cluster=True`) giữ nguyên tuyệt đối `vocab`, `total_docs`, và `clusters`.
11. **`test_periodic_maintenance_pruning_and_monotonic_ids() -> None`**:
    - *Tác dụng*: Kiểm chứng cơ chế cắt tỉa cụm theo `idle_ttl` và `max_clusters` thu hồi đúng cụm cũ ít điểm, giữ nguyên `cluster_id` đơn điệu không va chạm nhãn lịch sử, giữ tổng xác suất CRP bằng `1.0`, và giải phóng từ vựng mồ côi.
12. **`test_factory_event_bus_and_text_pipeline() -> None`**:
    - *Tác dụng*: Kiểm chứng khởi tạo qua `ClustererFactory.create("sde_dpmm" / "sdedpmm")`, thu nhận sự kiện `"cluster_created"` / `"document_assigned"` trên `ClusterEventBus`, chạy `process_text()` với `LexiconSentimentScorer`, `get_state()`, và `evaluate_opinion_clustering()`.

#### [MODIFY] `tests/test_clustering.py`
Bổ sung kiểm tra `"sde_dpmm"` và `"sdedpmm"` trong `ClustererFactory.available()`.

---

## Kế hoạch Kiểm chứng (Verification Plan)

### Kiểm thử Tự động (Automated Tests)
Chạy bộ kiểm thử riêng của SDE-DPMM và toàn bộ test suite của dự án:

```powershell
$env:PYTHONPATH='src'; pytest -p no:cacheprovider tests/test_sde_dpmm.py -v
$env:PYTHONPATH='src'; pytest -p no:cacheprovider -v
```

### Kiểm chứng Thủ công (Manual Verification)
- Chạy kịch bản so sánh trực tiếp ablation `sentiment_weight=0.0` (chỉ từ vựng) vs `sentiment_weight=1.0` (SDE-DPMM đầy đủ) trên dòng bình luận đa chủ đề - đa lập trường để đối chiếu trực tiếp NMI, Hungarian Accuracy, FMI và số cụm $K$ tự suy luận, sau đó cập nhật kết quả vào `walkthrough.md`.
