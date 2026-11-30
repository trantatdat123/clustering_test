# Phân tích Paper: A Sentiment Enhanced Nonparametric Model for Social Media Opinion Clustering (CCL 2022)

Tài liệu này tổng hợp toàn bộ nội dung trao đổi phân tích bài báo **“A Sentiment Enhanced Nonparametric Model for Social Media Opinion Clustering”** (Liu Kan, Chen Yu & He Jiarui, CCL 2022, tr. 716–727), bao gồm: phân tích thuật toán chuyên sâu, đặc tả cài đặt cho LLM, giải thích từng công thức toán, luồng xử lý data stream clustering, phân loại vai trò xác suất của từng công thức và giải thích trực quan cơ chế suy luận gán cụm.

## Phần 1: Phân tích chi tiết thuật toán trong paper

### 1. Bối cảnh và động lực

#### Bài toán, Input và Output
- **Bài toán (Paper nói rõ, Section 1 & 3.1):** Phân cụm dòng văn bản ngắn trên mạng xã hội (*short text stream clustering*) để gom các bình luận/bài đăng có cùng **quan điểm (opinion)** vào chung một cụm, tự động suy luận số lượng cụm khi dữ liệu tăng trưởng liên tục.
- **Input (Paper nói rõ, Section 3.1 & Table 1):**
  - Dòng văn bản ngắn vô hạn $D = \{d_1, d_2, \dots, d_\infty\}$, mỗi văn bản $d_i$ là tập từ $W^{(i)} = \{w_1^{(i)}, \dots, w_{|d_i|}^{(i)}\}$ kèm điểm cảm xúc thực $s_i \in \mathbb{R}$ trích xuất qua công cụ sentiment analysis (thực nghiệm dùng NLTK VADER, Section 5.1.1).
  - Các siêu tham số của Dirichlet Process ($\alpha$), Dirichlet prior cho từ ($\beta$), và Normal-inverse-chi-squared prior cho cảm xúc ($\Psi_0 = (m_0, \lambda_0, v_0, \epsilon_0^2)$).
- **Output (Paper nói rõ, Section 3.1 & Table 1):** Chuỗi nhãn cụm $C = \{c_1, c_2, \dots, c_\infty\}$, trong đó mỗi $d_i$ thuộc duy nhất một cụm $z_{c_i}$.

#### Hạn chế của các phương pháp trước đó (Paper nói rõ, Section 1 & 2)
1. **Phân loại cực tính (Sentiment Polarity Classification):** Chỉ chia tích cực/tiêu cực/trung tính nên quá thô, không thể hiện được nội dung quan điểm đa dạng (Section 2.1).
2. **Mô hình chủ đề cố định số cụm (ví dụ Twitter-LDA):** Phải biết trước số cụm $K$, không phù hợp với mạng xã hội nơi quan điểm mới liên tục xuất hiện (Section 1).
3. **Phân cụm dựa trên mật độ/độ tương đồng (Similarity/Threshold-based):** Phụ thuộc mạnh vào ngưỡng cố định (nhạy với phân phối dữ liệu thay đổi theo thời gian) hoặc phải chạy lại toàn bộ tập dữ liệu khi có dữ liệu mới (Section 2.1, 2.2.1).
4. **Các mô hình DPMM cho dòng văn bản ngắn hiện có (GSDPMM, MStream, OSDM, DP-BMM):** Chỉ khai thác đồng xuất hiện của từ (*word/biterm co-occurrence*) hoặc độ quan trọng từ, bỏ qua **tín hiệu cảm xúc chủ quan** vốn gắn chặt với lập trường người dùng trên mạng xã hội (Section 1, 2.2.2).

#### Ý tưởng cốt lõi (Key Insight)
Paper đề xuất phương pháp **Sentiment Distribution Enhanced (SDE)** mở rộng khung **Dirichlet Process Mixture Model (DPMM)** một lượt quét (*one-pass*): thay vì chỉ sinh văn bản từ phân phối đa thức của từ (*Multinomial*), mỗi cụm quan điểm được mô hình hóa bằng phân phối sinh đồng thời (*joint generative distribution*) gồm **Multinomial cho từ** và **Gaussian 1 chiều cho cường độ cảm xúc liên tục**. Nhờ chọn tiên nghiệm liên hợp (*conjugate prior*) là tích của $\text{Dirichlet}$ và $\text{Normal-inverse-chi-squared}$ ($\text{Ni}\chi^2$), mô hình tích phân đóng (*collapsed*) được toàn bộ tham số cụm để cho ra phân phối dự đoán hậu nghiệm dạng **Student-$t$** cho cảm xúc, giúp phân cụm trực tuyến nhanh mà không cần biết trước số cụm (Section 1, 4.1, 4.2).

### 2. Ký hiệu và định nghĩa

#### Bảng ký hiệu toán học (Paper nói rõ, Section 3, 4 & Table 2)

| Ký hiệu | Ý nghĩa | Kiểu dữ liệu / Miền giá trị | Kích thước (Shape) |
| :--- | :--- | :--- | :--- |
| $D, d_i$ | Dòng văn bản mạng xã hội; văn bản thứ $i$ | Chuỗi văn bản | $\|D\| \to \infty$; độ dài $\|d_i\|$ |
| $W^{(i)}, w_j^{(i)}$ | Tập từ của văn bản $d_i$; từ thứ $j$ trong $d_i$ | Token ID rời rạc trong $V$ | $(\|d_i\|,)$ |
| $s_i$ | Giá trị cường độ cảm xúc của $d_i$ | Số thực $\mathbb{R}$ (thực nghiệm VADER: $[-1, 1]$) | Scalar |
| $V, \|V\|$ | Tập từ vựng đã gặp tính đến thời điểm hiện tại và kích thước | Tập hợp / Số nguyên dương | $\|V\|$ tăng dần theo luồng |
| $c_i, c_{-i}$ | Nhãn cụm của $d_i$; nhãn cụm của mọi văn bản trừ $d_i$ | Số nguyên dương $\{1, \dots, K\}$ | Scalar / $(\|d\|-1,)$ |
| $z_k, \|z_{k,-i}\|$ | Cụm thứ $k$; số văn bản trong cụm $k$ không tính $d_i$ | Tập văn bản / Số nguyên $\ge 0$ | Scalar |
| $f_{d_i}^{(w)}, f_{z_k, -d_i}^{(w)}$ | Tần suất từ $w$ trong $d_i$ và trong cụm $z_k$ (trừ $d_i$) | Số nguyên $\ge 0$ | Scalar |
| $\|v\|_{z_k, -d_i}$ | Tổng số lượt từ (token count) hiện có trong cụm $z_k$ (trừ $d_i$) | Số nguyên $\ge 0$ | Scalar |
| $\pi, \xi_k$ | Trọng số trộn (*mixture weights*); tỷ lệ cắt *stick-breaking* | $\pi_k \in (0,1), \sum \pi_k = 1$; $\xi_k \in (0,1)$ | Vô hạn chiều |
| $\alpha$ | Tham số tập trung (*concentration parameter*) của DP | Số thực $> 0$ | Scalar |
| $\theta_k, \beta$ (hay $\beta_0$) | Phân phối đa thức từ của cụm $k$; siêu tham số Dirichlet | $\theta_k \in \Delta^{\|V\|-1}$; $\beta > 0$ | $(\|V\|,)$ / Scalar |
| $\mu_k^s, \sigma_k^s$ | Trung bình và tham số phân tán của Gaussian cảm xúc cụm $k$* | $\mu_k^s \in \mathbb{R}$, $\sigma_k^s > 0$ | Scalar |
| $\Phi, \phi_k$ | Tập tham số toàn bộ các cụm; tham số cụm $k$: $(\theta_k, \mu_k^s, \sigma_k^s)$ | Tuple tham số | $K$ cụm |
| $\Psi_0 = (m_0, \lambda_0, v_0, \epsilon_0^2)$ | Siêu tham số tiên nghiệm $\text{Ni}\chi^2$ | $m_0 \in \mathbb{R}$; $\lambda_0, v_0, \epsilon_0 > 0$ | 4 scalars |
| $\Psi_{k,-i} = (m_n, \lambda_n, v_n, \epsilon_n^2)$ | Tham số hậu nghiệm $\text{Ni}\chi^2$ của cụm $k$ sau $n$ mẫu | $m_n \in \mathbb{R}$; $\lambda_n, v_n, \epsilon_n > 0$ | 4 scalars / cụm |
| $n, \bar{s}$ | Số mẫu dùng cập nhật hậu nghiệm trong cụm; trung bình $s$ của cụm | $n \in \mathbb{Z}_{\ge 0}$, $\bar{s} \in \mathbb{R}$ | Scalar |

*\*Lưu ý về ký hiệu (Suy luận từ Section 4.1, 5.3.3 & Table 2):* Paper gọi $\sigma_k^s$ là **độ lệch chuẩn** (standard deviation) ở Section 4.1 và Table 2, nhưng trong công thức $\text{Ni}\chi^2(m_0, \lambda_0, v_0, \epsilon_0^2) = \mathcal{N}(\mu^s \mid m_0, \sigma^s/\lambda_0) \times \chi^{-2}(\sigma^s \mid v_0, \epsilon_0^2)$ ở Section 5.3.3 và công thức cập nhật Murphy (2012) ở Eq. (12), đại lượng $\sigma_k^s$ thực chất đóng vai trò **phương sai** (variance $\sigma^2$). Khi cài đặt cần xử lý nó như phương sai.

#### Các giả định của thuật toán
1. **Đơn cụm (Single-cluster assumption — Paper nói rõ, Section 3.1):** Mỗi văn bản ngắn chỉ thuộc đúng một cụm quan điểm ($z_i \cap z_j = \emptyset$ với $i \neq j$). Nếu bình luận dài, giả định phải tách nhỏ trước.
2. **Bag-of-Words (Paper nói rõ, Section 4.1):** Các từ trong văn bản $d_i$ được sinh độc lập từ phân phối $\text{Mult}(\cdot \mid \theta_k)$.
3. **Độc lập có điều kiện giữa từ và cảm xúc (Paper nói rõ, Section 4.2, Eq. 10):** Khi đã biết nhãn cụm $c_i = k$, tập từ $W^{(i)}$ và giá trị cảm xúc $s_i$ độc lập có điều kiện với nhau.
4. **Cảm xúc tuân theo phân phối Gaussian (Paper nói rõ, Section 4.1):** Giá trị cảm xúc liên tục $s_i \in \mathbb{R}$ trong mỗi cụm được giả định tuân theo phân phối chuẩn đơn biến.
5. **Xử lý một lượt (One-pass streaming — Paper nói rõ, Section 2.2.2, 4.2, Table 1):** Mỗi văn bản chỉ được xử lý đúng 1 lần khi đến, không lặp Gibbs sampling qua toàn bộ dữ liệu cũ.

### 3. Mô tả thuật toán từng bước

#### Sơ đồ luồng xử lý tổng quan (dựa theo Fig. 2 & Table 1)

```mermaid
flowchart LR
    A["Social Media Text Stream d_i"] --> B["Text Preprocessing -> Words W_i"]
    A --> C["Sentiment Analysis VADER -> Score s_i"]
    B --> D["Word Predictive Prob Eq. 13"]
    C --> E["Sentiment Predictive Prob Student-t Eq. 11"]
    D --> F["Joint Likelihood Eq. 10"]
    E --> F
    F --> G["Multiply CRP Prior Eq. 9 for Existing and New Clusters"]
    G --> H["Assign c_i = argmax p_k"]
    H --> I["Update Cluster Word Stats and Ni-Chi2 Posterior Eq. 12"]
```

#### Chi tiết từng bước và giải thích công thức
1. **Bước 1 — Tiền xử lý & trích xuất đặc trưng (Section 4.1, 5.1.1, Table 1):** Tách từ $W^{(i)}$ và tính cường độ cảm xúc $s_i = \text{get-sentiment-of}(d_i)$.
2. **Bước 2 — Mô hình sinh kết hợp và tiên nghiệm liên hợp (Section 4.1, Eq. 6–7):**
   $$F(d_i \mid \phi_k) = \text{Mult}(W^{(i)} \mid \theta_k)\,\mathcal{N}(s_i \mid \mu_k^s, \sigma_k^s)$$
   $$G_0(\Phi_k) = \text{Dir}(\theta_k \mid \beta_0)\,\text{Ni}\chi^2(\mu_k^s, \sigma_k^s \mid \Psi_0)$$
3. **Bước 3 — Tiên nghiệm chọn cụm CRP dòng dữ liệu (Section 4.2, Eq. 8–9):**
   $$p(c_i \mid c_{-i}, d, \Phi) \propto p(c_i \mid c_{-i}, \Phi)\,p(d_i \mid d_{-i}, c, \Phi)$$
   $$p(c_i = k \mid c_{-i}, \alpha) = \begin{cases} \dfrac{|z_{k,-i}|}{|d| + \alpha |d| - 1} & \text{nếu } k \text{ là cụm đã tồn tại} \\[8pt] \dfrac{\alpha |d|}{|d| + \alpha |d| - 1} & \text{nếu } k = K+1 \text{ là cụm mới} \end{cases}$$
4. **Bước 4 — Xác suất dự đoán hậu nghiệm của từ (Section 4.2, Eq. 13):**
   $$p(W^{(i)} \mid d_{-i}, c, \Phi) = \frac{\prod_{w \in d_i} \prod_{j=1}^{f_{d_i}^{(w)}} \left(f_{z_k, -d_i}^{(w)} + \beta + j - 1\right)}{\prod_{l=1}^{|d_i|} \left(|v|_{z_k, -d_i} + |V|\beta + l - 1\right)}$$
5. **Bước 5 — Xác suất dự đoán hậu nghiệm của cảm xúc (Section 4.2, Eq. 11):**
   $$p(s_i \mid d_{-i}, c, \Phi) = \iint \mathcal{N}(s_i \mid \mu_k^s, \sigma_k^s)\,\text{Ni}\chi^2(\mu_k^s, \sigma_k^s \mid \Psi_{k,-i})\,d\mu_k^s\,d\sigma_k^s = t_{v_n}\!\left(s_i \,\middle|\, m_n,\; \frac{(1 + \lambda_n)\epsilon_n^2}{\lambda_n}\right)$$
6. **Bước 6 — Gán cụm và cập nhật tham số hậu nghiệm (Section 4.2, Eq. 10, 12 & Table 1):**
   $$p_k = p(c_i = k \mid c_{-i}, \alpha) \cdot p(W^{(i)} \mid d_{-i}, c_i=k, \Phi) \cdot p(s_i \mid d_{-i}, c_i=k, \Phi), \quad c_i = \arg\max_k p_k$$
   $$\lambda_n = \lambda_0 + n, \qquad m_n = \frac{\lambda_0 m_0 + n\bar{s}}{\lambda_n}, \qquad v_n = v_0 + n$$
   $$v_n \epsilon_n^2 = v_0 \epsilon_0^2 + \sum_{j=1}^{n} (s_j - \bar{s})^2 + \frac{n\lambda_0}{\lambda_0 + n}(m_0 - \bar{s})^2$$

#### Ví dụ số nhỏ minh họa (Suy luận từ Eq. 9–13)
Giả sử $|V| = 10$, $\alpha = 0.5$, $\beta = 0.1$, $\Psi_0 = (m_0=0, \lambda_0=1, v_0=1, \epsilon_0=0.1 \Rightarrow \epsilon_0^2=0.01)$.
Hiện đã có $2$ văn bản nằm trong Cụm 1 ($|z_{1,-3}|=2$): tổng số từ $|v|_{z_1,-3}=4$, từ `good` và `policy` mỗi từ xuất hiện $1$ lần; điểm cảm xúc $s_1 = 0.6, s_2 = 0.8 \Rightarrow n=2, \bar{s}=0.7$.
- Tham số hậu nghiệm Cụm 1: $\lambda_2 = 3$, $m_2 \approx 0.4667$, $v_2 = 3$, $v_2 \epsilon_2^2 \approx 0.3567 \Rightarrow \epsilon_2^2 \approx 0.1189 \Rightarrow \tau_2 \approx 0.3981$.
- Văn bản mới $d_3$ đến ($|d|=3$): $W^{(3)} = \{\text{good}, \text{policy}\}$ ($|d_3|=2$), $s_3 = 0.75$:
  1. **CRP Prior (Eq. 9):** Cụm 1: $0.5714$; Cụm mới 2: $0.4286$.
  2. **Word Prob (Eq. 13):** Cụm 1: $0.04033$; Cụm mới 2: $0.005$.
  3. **Sentiment Prob (Eq. 11):** Cụm 1 ($t_3$): $0.6759$; Cụm mới 2 ($t_1$ Cauchy): $0.0773$.
  4. **Tổng hợp:** $p_1 \approx 0.01558 \gg p_2 \approx 0.000166 \Rightarrow c_3 = 1$.

#### Các chỗ paper viết mơ hồ, bỏ qua chi tiết hoặc có lỗi in ấn
1. **Lỗi toán học nghiêm trọng ở Eq. (12) (tr. 6):** Paper viết $\sum_i (s_i - \bar{s})$ **thiếu dấu bình phương** `^2`. Tổng độ lệch khỏi trung bình luôn bằng $0$; công thức đúng theo Murphy (2012) phải là $\sum_i (s_i - \bar{s})^2$.
2. **Lỗi in ấn ở Eq. (9), Eq. (13), Section 3.2 và Section 5.2.2:**
   - Eq. (9) & Table 1 viết $|z_{k_i - i}|$ thay vì $|z_{k,-i}|$.
   - Eq. (13) ở giới hạn trên của tích trong viết thiếu $f_{d_i}$.
   - Section 5.2.2 (tr. 9) viết siêu tham số Google-News cho DP-BMM-SDE là `$m_0 = 0, \epsilon_0 = 0.1, v_0 = 1, \epsilon_0 = 0.001$` — giá trị $\epsilon_0 = 0.1$ đầu tiên là lỗi in của $\lambda_0 = 0.1$.
   - Section 3.2 (tr. 4) viết $\pi_i = \xi_i \prod_{i=0}^{i-1}(1-\xi_i)$ (lặp chỉ số $i$ và bắt đầu từ $0$).
3. **Bỏ qua chi tiết tích hợp vào OSDM và DP-BMM (Paper không nói):** Section 4 trình bày Eq. (13) chuẩn của MStream/DPMM, nhưng Section 5 đánh giá `OSDM-SDE` và `DP-BMM-SDE` mà không viết công thức kết hợp cụ thể.
4. **Mơ hồ giữa Sampling và Argmax:** Văn bản gọi là *collapsed Gibbs sampling* (Section 4.2), nhưng Table 1 dùng `c_i = argmax(p_k)` (greedy MAP).
5. **Bỏ qua bước cập nhật thống kê từ vựng trong Table 1** và **không nêu rõ lấy trường `compound` của VADER**.

### 4. Pseudocode

```text
Thuật toán: One-Pass Sentiment Distribution Enhanced DPMM (SDE-DPMM)
Input:
  - D = {d_1, d_2, ...}         // Dòng văn bản ngắn đầu vào
  - alpha > 0, beta > 0         // Siêu tham số DP và Dirichlet cho từ
  - m_0, lambda_0, v_0, eps_0   // Siêu tham số tiên nghiệm Ni-Chi2 cho cảm xúc

Biến trạng thái (State variables):
  - K <- 0; V <- empty set; total_docs <- 0
  - Với mỗi cụm k in {1..K}: n_k, N_w[k], freq[k][w], mean_s[k], M2_s[k], Psi[k]

Output:
  - C = {c_1, c_2, ...}         // Nhãn cụm gán cho từng văn bản

Điều kiện dừng:
  - Kết thúc khi dòng dữ liệu D kết thúc (hoặc chạy liên tục vô hạn trong môi trường streaming).

 1: K <- 0; V <- empty set; total_docs <- 0
 2: FOR mỗi văn bản d_i đến từ dòng D DO
 3:     total_docs <- total_docs + 1
 4:     W_i <- TokenizeAndPreprocess(d_i)
 5:     s_i <- ComputeSentimentScore(d_i)
 6:     V <- V union Set(W_i)
 7:     log_probs <- empty list of size (K + 1)
 8:     FOR k = 1 TO K DO
 9:         log_crp  <- log(n_k) - log(total_docs + alpha * total_docs - 1)          // Eq. (9)
10:         log_word <- ComputeLogWordPred(W_i, freq[k], N_w[k], |V|, beta)          // Eq. (13)
11:         (m_k, lam_k, v_k, eps2_k) <- Psi[k]
12:         tau_k    <- sqrt((1 + lam_k) * eps2_k / lam_k)
13:         log_sent <- LogStudentTPDF(s_i, df=v_k, loc=m_k, scale=tau_k)            // Eq. (11)
14:         log_probs[k] <- log_crp + log_word + log_sent                            // Eq. (8, 10)
15:     END FOR
16:     log_crp_new  <- log(alpha * total_docs) - log(total_docs + alpha * total_docs - 1)
17:     log_word_new <- ComputeLogWordPred(W_i, empty_freq, 0, |V|, beta)
18:     tau_0        <- sqrt((1 + lambda_0) * (eps_0^2) / lambda_0)
19:     log_sent_new <- LogStudentTPDF(s_i, df=v_0, loc=m_0, scale=tau_0)
20:     log_probs[K + 1] <- log_crp_new + log_word_new + log_sent_new
21:     c_i <- argmax_{k in 1..(K+1)} log_probs[k]
22:     IF c_i == K + 1 THEN
23:         K <- K + 1
24:         Khởi tạo n_K <- 0, N_w[K] <- 0, freq[K] <- empty map, mean_s[K] <- 0, M2_s[K] <- 0
25:     END IF
26:     n_{c_i} <- n_{c_i} + 1; N_w[c_i] <- N_w[c_i] + |W_i|
27:     FOR mỗi từ w trong W_i DO freq[c_i][w] <- freq[c_i][w] + 1 END FOR
28:     delta <- s_i - mean_s[c_i]
29:     mean_s[c_i] <- mean_s[c_i] + delta / n_{c_i}
30:     M2_s[c_i] <- M2_s[c_i] + delta * (s_i - mean_s[c_i])                         // Welford O(1)
31:     lam_n <- lambda_0 + n_{c_i}
32:     m_n   <- (lambda_0 * m_0 + n_{c_i} * mean_s[c_i]) / lam_n
33:     v_n   <- v_0 + n_{c_i}
34:     eps2_n <- (v_0 * eps_0^2 + M2_s[c_i] + (n_{c_i} * lambda_0 / lam_n) * (m0 - mean_s[c_i])^2) / v_n
35:     Psi[c_i] <- (m_n, lam_n, v_n, eps2_n)
36:     Xuất c_i
37: END FOR
```

### 5. Phân tích độ phức tạp (Suy luận — Paper không phân tích)
- **Thời gian:** $O\!\left(\sum_{i=1}^{N} K_i L_i\right) \approx O(N \cdot \bar{K} \cdot \bar{L})$, với $\bar{K}$ là số cụm trung bình và $\bar{L}$ là độ dài văn bản trung bình. Phần SDE chỉ cộng thêm $O(K_i)$ phép tính mỗi văn bản.
- **Bộ nhớ:** $O\!\left(\sum_{k=1}^{K} |V_k| + K\right) \le O(\min(K|V|, N\bar{L}) + K)$ nếu dùng cập nhật Welford $O(1)$ cho cảm xúc.
- **Yếu tố ảnh hưởng hiệu năng:** $\alpha$ lớn / $\beta$ nhỏ làm $K$ phình to; thiếu cơ chế quên (*forgetting*) hoặc cắt tỉa cụm cũ khiến $K$ tăng đơn điệu trên luồng dài.

### 6. Tính đúng đắn và lý thuyết
- **Paper không có chứng minh lý thuyết** về hội tụ hay cận tối ưu.
- Tính đúng đắn của Eq. (11), (12), (13) kế thừa từ tính chất **liên hợp Bayesian** (Murphy 2007, 2012; Yin & Wang 2016).
- **Điều kiện & giới hạn:** Cơ chế *one-pass greedy argmax* và việc thay $\alpha$ bằng $\alpha |d|$ phá vỡ tính trao đổi được (*exchangeability*), nên thuật toán thực tế là xấp xỉ tham lam trực tuyến phụ thuộc thứ tự đến. Ngoài ra, điểm VADER bị chặn trong $[-1, 1]$ và có đỉnh tại $0$, chỉ xấp xỉ phân phối chuẩn.

### 7. Siêu tham số và chi tiết cài đặt

| Siêu tham số | Ý nghĩa | Giá trị trong paper | Độ nhạy |
| :--- | :--- | :--- | :--- |
| $\alpha$ | Tham số tập trung DP | OSDM: `0.002`; DP-BMM: `0.3` (Tweets), `0.6` (Google-News) | Cao (quyết định số cụm $K$) |
| $\beta$ ($\beta_0$) | Tham số làm mượt Dirichlet cho từ | OSDM: `0.0004`; DP-BMM: `0.02` | Trung bình–Cao |
| $m_0$ | Trung bình tiên nghiệm của $\mu^s$ | `0` | Cố định |
| $v_0$ | Bậc tự do tiên nghiệm | `1` | Cố định |
| $\lambda_0$ | Độ tin cậy tiên nghiệm trung bình ($\le 1$) | OSDM-SDE: `1`; DP-BMM-SDE: `0.8` (Tweets), `0.1` (Google-News*) | Thấp trong $[0.1, 1.0]$ (Fig. 4a) |
| $\epsilon_0$ | Tham số tỷ lệ tiên nghiệm ($\epsilon_0^2$) | OSDM-SDE: `0.01`; DP-BMM-SDE: `0.03` (Tweets), `0.001` (Google-News) | Thấp trong $[0.01, 0.10]$ (Fig. 4b) |

**Các "gotcha" dễ sai:**
1. Bắt buộc tính trong **log-space** (`gammaln`, `student_t.logpdf`) để tránh underflow.
2. Sửa lỗi thiếu bình phương ở Eq. (12) bằng Welford online.
3. Tham số `scale` của `scipy.stats.t.logpdf` là $\sqrt{(1+\lambda_n)\epsilon_n^2 / \lambda_n}$ (căn bậc hai).
4. Với $\epsilon_0$ rất nhỏ (`0.001`), mật độ Cauchy tại $m_0=0$ rất lớn, dễ tạo thiên lệch cho câu trung tính tạo cụm mới.
5. Phải cập nhật $|V|$ trước khi chấm điểm các cụm.

### 8. Thực nghiệm (Paper nói rõ, Section 5)
- **Datasets (Table 3):** `Tweets` (30.322 văn bản, 269 cụm, 12.301 từ, dài TB 7.97); `Google-News` (11.109 tiêu đề, 152 cụm, 8.110 từ, dài TB 6.23).
- **Metrics:** NMI, Accuracy (Acc), FMI (chính), Homogeneity (Ho.), Completeness (Cp.).
- **Baselines:** `OSDM` (Kumar et al., 2020) và `DP-BMM` (Chen et al., 2020, `batchsize=1`).

| Mô hình | Tweets NMI | Tweets Acc | Tweets FMI | News NMI | News Acc | News FMI |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| OSDM | 0.847 | 0.613 | 0.583 | 0.812 | 0.617 | 0.535 |
| **OSDM-SDE** | **0.852** (+0.59%) | **0.632** (+3.10%) | **0.637** (+9.26%) | **0.815** (+0.37%) | **0.618** (+0.16%) | **0.558** (+4.30%) |
| DP-BMM | 0.799 | 0.614 | 0.569 | 0.838 | 0.684 | 0.635 |
| **DP-BMM-SDE** | **0.801** (+0.25%) | **0.629** (+2.44%) | **0.578** (+1.58%) | **0.840** (+0.23%) | **0.700** (+2.34%) | **0.643** (+1.26%) |

- **Điểm mạnh thực nghiệm:** Cải thiện nhất quán trên cả 2 backbone và trên mọi mốc kích thước dữ liệu 3.000–30.000 (Table 6), đặc biệt rõ trên `Tweets` (giàu cảm xúc).
- **Thiếu sót:** Không báo cáo số cụm dự đoán $K$ và thời gian chạy; không có ablation so sánh cảm xúc rời rạc vs. Gaussian hay bộ sentiment khác; không có kiểm định thống kê qua nhiều thứ tự luồng; dùng tập topic clustering để đánh giá bài toán opinion clustering.

### 9. Đánh giá phản biện
- **Điểm mạnh:** Thanh lịch, chi phí biên $O(1)$ mỗi cụm, dễ cắm thêm (*plug-in*) vào mọi DPMM, ổn định với $(\lambda_0, \epsilon_0)$.
- **Điểm yếu:** Đếm đúp tín hiệu cảm xúc từ từ vựng cảm xúc (do giả định độc lập Eq. 10); thiếu trọng số cân bằng giữa xác suất rời rạc của từ và mật độ liên tục của cảm xúc; phụ thuộc VADER (yếu với mỉa mai và đa ngôn ngữ).
- **Failure cases:** Chuỗi dài các câu trung tính ($s_i = 0$) làm phồng mật độ Student-$t$; mỉa mai/phủ định; văn bản dài pha trộn nhiều quan điểm; concept drift trên luồng dài.
- **So sánh nhanh:**

| Tiêu chí | SDE-DPMM (2022) | MStream (2018) | OSDM (2020) | DP-BMM (2020) |
| :--- | :--- | :--- | :--- | :--- |
| **Khung mô hình** | One-pass DPMM (plug-in) | One-pass DPMM | One-pass DPMM | One-pass / Batch DPMM |
| **Đặc trưng chính** | Từ vựng + Cảm xúc Gaussian | Từ đơn (Unigram) | Từ đơn + Trọng số ngữ nghĩa | Cặp từ (Biterm) |
| **Xử lý concept drift** | Không | Có (MStreamF) | Có suy giảm theo thời gian | Theo batch |

### 10. Cài đặt mẫu phần cốt lõi (Python / NumPy / SciPy)

```python
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
from scipy.special import gammaln
from scipy.stats import t as student_t


@dataclass
class ClusterState:
    """Trạng thái thống kê của một cụm (từ vựng + cảm xúc Ni-Chi2)."""
    n_docs: int = 0
    n_words: int = 0
    word_freq: Dict[str, int] = field(default_factory=lambda: defaultdict(int))
    mean_s: float = 0.0
    m2_s: float = 0.0
    m_n: float = 0.0
    lambda_n: float = 1.0
    v_n: float = 1.0
    eps2_n: float = 1e-4

    def update(
        self,
        words: List[str],
        sentiment: float,
        m0: float,
        lambda0: float,
        v0: float,
        eps0_sq: float,
    ) -> None:
        self.n_docs += 1
        self.n_words += len(words)
        for w in words:
            self.word_freq[w] += 1

        # Welford online O(1) cho mean_s và sum (s_j - s_bar)^2
        delta = sentiment - self.mean_s
        self.mean_s += delta / self.n_docs
        self.m2_s += delta * (sentiment - self.mean_s)

        # Cập nhật hậu nghiệm Ni-Chi2 (Eq. 12, đã sửa lỗi thiếu bình phương)
        n = self.n_docs
        self.lambda_n = lambda0 + n
        self.m_n = (lambda0 * m0 + n * self.mean_s) / self.lambda_n
        self.v_n = v0 + n
        vn_eps2 = (
            v0 * eps0_sq
            + self.m2_s
            + (n * lambda0 / self.lambda_n) * ((m0 - self.mean_s) ** 2)
        )
        self.eps2_n = vn_eps2 / self.v_n


class SDEDPMM:
    """One-pass Sentiment Distribution Enhanced DPMM (Liu et al., CCL 2022)."""

    def __init__(
        self,
        alpha: float = 0.002,
        beta: float = 0.0004,
        m0: float = 0.0,
        lambda0: float = 1.0,
        v0: float = 1.0,
        eps0: float = 0.01,
    ) -> None:
        self.alpha = alpha
        self.beta = beta
        self.m0 = m0
        self.lambda0 = lambda0
        self.v0 = v0
        self.eps0_sq = eps0 ** 2
        self.clusters: List[ClusterState] = []
        self.vocab: set = set()
        self.total_docs: int = 0

    def _log_word_pred(self, word_counts: Counter, doc_len: int, cluster: Optional[ClusterState]) -> float:
        V = len(self.vocab)
        if doc_len == 0 or V == 0:
            return 0.0
        n_words_k = cluster.n_words if cluster is not None else 0
        freq_k = cluster.word_freq if cluster is not None else None
        log_num = 0.0
        for w, cnt in word_counts.items():
            base = (freq_k.get(w, 0) if freq_k is not None else 0) + self.beta
            log_num += gammaln(base + cnt) - gammaln(base)
        denom_base = n_words_k + V * self.beta
        log_den = gammaln(denom_base + doc_len) - gammaln(denom_base)
        return float(log_num - log_den)

    def _log_sentiment_pred(self, s_i: float, cluster: Optional[ClusterState]) -> float:
        if cluster is None:
            m_n, lam_n, v_n, eps2_n = self.m0, self.lambda0, self.v0, self.eps0_sq
        else:
            m_n, lam_n, v_n, eps2_n = cluster.m_n, cluster.lambda_n, cluster.v_n, cluster.eps2_n
        scale = math.sqrt((1.0 + lam_n) * eps2_n / lam_n)
        return float(student_t.logpdf(s_i, df=v_n, loc=m_n, scale=scale))

    def process_document(self, words: List[str], sentiment: float) -> int:
        self.total_docs += 1
        self.vocab.update(words)
        word_counts = Counter(words)
        doc_len = len(words)

        denom_crp = self.total_docs + self.alpha * self.total_docs - 1.0
        log_denom_crp = math.log(denom_crp) if denom_crp > 0 else 0.0

        log_scores: List[float] = []
        for cluster in self.clusters:
            log_crp = math.log(cluster.n_docs) - log_denom_crp
            log_w = self._log_word_pred(word_counts, doc_len, cluster)
            log_s = self._log_sentiment_pred(sentiment, cluster)
            log_scores.append(log_crp + log_w + log_s)

        log_crp_new = math.log(self.alpha * self.total_docs) - log_denom_crp
        log_w_new = self._log_word_pred(word_counts, doc_len, None)
        log_s_new = self._log_sentiment_pred(sentiment, None)
        log_scores.append(log_crp_new + log_w_new + log_s_new)

        best_k = int(np.argmax(log_scores))
        if best_k == len(self.clusters):
            self.clusters.append(
                ClusterState(m_n=self.m0, lambda_n=self.lambda0, v_n=self.v0, eps2_n=self.eps0_sq)
            )
        self.clusters[best_k].update(words, sentiment, self.m0, self.lambda0, self.v0, self.eps0_sq)
        return best_k
```

#### Tóm tắt 5 điểm quan trọng nhất
- **Bản chất:** SDE là module *plug-in* cho DPMM một lượt, ghép **Gaussian 1D** cho cảm xúc liên tục với **Multinomial** cho từ vựng (Eq. 6).
- **Chìa khóa toán học:** Tiên nghiệm liên hợp $\text{Ni}\chi^2(m_0, \lambda_0, v_0, \epsilon_0^2)$ cho ra phân phối dự đoán **Student-$t$** (Eq. 11) và cập nhật hậu nghiệm $O(1)$ (Eq. 12).
- **Lỗi in ấn bắt buộc phải sửa:** Eq. (12) thiếu bình phương ở $\sum_i (s_i - \bar{s})^2$; $\sigma_k^s$ thực chất là phương sai; `scale` của Student-$t$ là $\sqrt{(1+\lambda_n)\epsilon_n^2 / \lambda_n}$.
- **Hiệu quả:** Cải thiện ổn định NMI, Acc, FMI trên cả `OSDM` và `DP-BMM`, rõ nhất trên `Tweets` (+9.26% FMI cho OSDM).
- **Rủi ro thực tế:** Phải dùng log-space, cân nhắc cơ chế quên/cắt tỉa cụm cho luồng dài, và chú ý hiện tượng câu trung tính ($s_i = 0$) làm phồng mật độ Student-$t$.

## Phần 2: Đặc tả cài đặt chi tiết cho LLM (Implementation Spec)

### 1. Mục tiêu & Phạm vi
Cài đặt thuật toán **One-Pass SDE-DPMM** (Liu, Chen & He, CCL 2022) bằng Python 3.10+ (`numpy`, `scipy`, `scikit-learn`, `nltk`, `pytest`), tính toán toàn bộ trong **log-space**, kiến trúc tách rời giữa `WordModel` và `SentimentModel`.

### 2. Cấu trúc thư mục & Interface

```text
sde_dpmm/
├── config.py           # Dataclass SDEConfig và kiểm tra hợp lệ tham số
├── sentiment.py        # Protocol SentimentScorer + VaderSentimentScorer + Mock/PrecomputedScorer
├── cluster_state.py    # SentimentPosterior (Welford + Ni-Chi2) và ClusterState
├── model.py            # Lớp SDEDPMM (one-pass streaming fit/predict)
├── metrics.py          # NMI, Hungarian Accuracy, FMI, Homogeneity, Completeness, số cụm K
└── cli_example.py      # Script chạy thử trên dòng dữ liệu mẫu
tests/
└── test_sde_dpmm.py    # Bộ unit test & sanity check bắt buộc
```

- `SDEConfig`: `alpha=0.002`, `beta=0.0004`, `m0=0.0`, `lambda0=1.0`, `v0=1.0`, `eps0=0.01`, `sentiment_weight=1.0`, `assignment_mode="argmax"` (hỗ trợ `"sample"`), `min_eps2=1e-12`, `seed=42`.
- `SentimentPosterior`: `log_predictive(s_i)` và `update(s_i, ...)`.
- `ClusterState`: `add_document(word_counts, doc_len, sentiment_score, cfg)`.
- `SDEDPMM`: `partial_fit_predict_one(tokens, sentiment_score)`, `fit_predict_stream(stream)`, `get_cluster_summary()`.

### 3. Đặc tả toán học (đã sửa lỗi paper)
1. Cập nhật $V \leftarrow V \cup \text{set}(W^{(t)})$ trước khi chấm điểm.
2. Nếu $t = 1$: khởi tạo ngay cụm `0`. Nếu $t > 1$: tính log CRP với $D_{\text{crp}} = t + \alpha t - 1$.
3. Log dự đoán từ (Eq. 13) bằng `gammaln`:
   $$\log p_{\text{word}}(W^{(t)} \mid k) = \sum_{w \in \text{unique}(W^{(t)})} \Big[ \ln\Gamma(f_k^{(w)} + \beta + f_d^{(w)}) - \ln\Gamma(f_k^{(w)} + \beta) \Big] - \Big[ \ln\Gamma(N_k + |V|\beta + L) - \ln\Gamma(N_k + |V|\beta) \Big]$$
4. Log dự đoán cảm xúc (Eq. 11) bằng `student_t.logpdf(s_t, df=v_n, loc=m_n, scale=tau)` với $\tau = \sqrt{(1+\lambda_n)\max(\epsilon_n^2, \text{min\_eps2}) / \lambda_n}$.
5. Tổng hợp: $\text{score}(k) = \log p_{\text{crp}}(k) + \log p_{\text{word}}(k) + \text{sentiment\_weight} \cdot \log p_{\text{sent}}(k)$.
6. Cập nhật cụm $c_t$ bằng Welford online ($O(1)$) cho `mean_s`, `m2_s` và hậu nghiệm $\text{Ni}\chi^2$, kẹp dưới `eps2_n = max(eps2_n, min_eps2)`.

### 4. Các bẫy bắt buộc phải tránh & Bộ test kiểm thử
- Không copy nguyên Eq. (12) thiếu bình phương; không truyền phương sai vào `scale` của `student_t.logpdf`; không tính ở linear-space; xử lý an toàn `tokens == []`; dùng thuật toán Hungarian (`linear_sum_assignment`) cho Clustering Accuracy.
- 8 test bắt buộc pass bằng `pytest`: `test_welford_ni_chi2_matches_batch`, `test_word_predictive_sums_to_one`, `test_student_t_prior_for_new_cluster`, `test_sentiment_splits_same_topic_opposite_stances`, `test_topic_splits_same_sentiment`, `test_no_underflow_long_document`, `test_empty_document_and_all_neutral_scores`, `test_hungarian_accuracy_permutation_invariant`.

## Phần 3: Giải thích chi tiết từng công thức toán (Eq. 1 – Eq. 13)

### Nhóm 1: Nền tảng DPMM (Section 3.2)
- **Mô hình hỗn hợp hữu hạn & Stick-Breaking:** $p(X \mid \Phi; \pi) = \sum_{i=1}^K \pi_i F(X \mid \phi_i)$; khi $K \to \infty$, dùng $\xi_i \sim \text{Beta}(1, \alpha)$ và $\pi_i = \xi_i \prod_{j=1}^{i-1}(1-\xi_j)$ (paper in nhầm chỉ số $\prod_{i=0}^{i-1}$).
- **Eq. (1) — $G(\phi) = \sum_{k=1}^{\infty} \pi_k \delta(\phi - \phi_k)$:** Biểu diễn rời rạc của DP; nhiều văn bản có thể nhận cùng tham số nguyên tử $\phi_k$, tạo khả năng phân cụm tự động.
- **Eq. (2)–(5) — Quá trình sinh DPMM chuẩn:**
  - Eq. (2): $\pi \mid \alpha \sim \text{GEM}(1, \alpha)$ (sinh trọng số cụm).
  - Eq. (3): $c_i \mid \pi \sim \text{Mult}(\pi)$ (chọn cụm cho văn bản $d_i$).
  - Eq. (4): $\theta_k \mid \beta \sim \text{Dir}(\beta)$ (sinh phân phối từ của cụm $k$).
  - Eq. (5): $p(d_i \mid \theta_{c_i}) = \prod_{w \in d_i} \text{Mult}(w \mid \theta_{c_i})$ (sinh từng từ độc lập theo Bag-of-Words).

### Nhóm 2: Mô hình SDE-DPMM (Section 4.1)
- **Eq. (6) — $F(d_i \mid \phi_k) = \text{Mult}(W^{(i)} \mid \theta_k)\,\mathcal{N}(s_i \mid \mu_k^s, \sigma_k^s)$:** Likelihood đồng thời cho cả tập từ và điểm cảm xúc thực $s_i$.
- **Eq. (7) — $G_0(\Phi_k) = \text{Dir}(\theta_k \mid \beta_0)\,\text{Ni}\chi^2(\mu_k^s, \sigma_k^s \mid \Psi_0)$:** Tiên nghiệm liên hợp tích của Dirichlet và Normal-inverse-chi-squared:
  $$\text{Ni}\chi^2(m_0, \lambda_0, v_0, \epsilon_0^2) = \mathcal{N}(\mu^s \mid m_0, \sigma^s/\lambda_0) \times \chi^{-2}(\sigma^s \mid v_0, \epsilon_0^2)$$
  (trong đó $\sigma^s$ đóng vai trò phương sai $\sigma^2$).

### Nhóm 3: Suy luận một lượt (Section 4.2)
- **Eq. (8) — $p(c_i \mid c_{-i}, d, \Phi) \propto p(c_i \mid c_{-i}, \Phi)\,p(d_i \mid d_{-i}, c, \Phi)$:** Định lý Bayes kết hợp D-separation, tách xác suất gán cụm thành Tiên nghiệm chọn cụm $\times$ Xác suất dự đoán dữ liệu.
- **Eq. (9) — Streaming CRP:** Cụm cũ $\frac{|z_{k,-i}|}{|d| + \alpha|d| - 1}$, cụm mới $\frac{\alpha|d|}{|d| + \alpha|d| - 1}$. Nhân $\alpha$ với $|d|$ giữ xác suất tạo cụm mới ổn định quanh $\frac{\alpha}{1+\alpha}$ khi dòng dữ liệu dài vô hạn.
- **Eq. (10) — $p(d_i \mid d_{-i}, c, \Phi) \propto p(W^{(i)} \mid d_{-i}, c, \Phi)\,p(s_i \mid d_{-i}, c, \Phi)$:** Giả định độc lập có điều kiện giữa từ và cảm xúc khi đã biết cụm.
- **Eq. (11) — Student-$t$ dự đoán cảm xúc:** Tích phân bỏ $(\mu_k^s, \sigma_k^s)$ ra phân phối Student-$t$ phi chuẩn hóa bậc tự do $v_n$, tâm $m_n$, bình phương tỷ lệ $\tau_n^2 = \frac{(1+\lambda_n)\epsilon_n^2}{\lambda_n}$. Đuôi dày khi $v_n$ nhỏ (cụm ít dữ liệu) và hội tụ về Gaussian khi $v_n$ lớn.
- **Eq. (12) — Cập nhật hậu nghiệm $\text{Ni}\chi^2$:** $\lambda_n = \lambda_0 + n$, $v_n = v_0 + n$, $m_n$ là trung bình trọng số giữa $m_0$ và $\bar{s}$, còn $v_n \epsilon_n^2$ là tổng của 3 phần: tiên nghiệm $v_0 \epsilon_0^2$, phương sai nội tại cụm $\sum (s_j - \bar{s})^2$, và phạt độ lệch giữa $m_0$ và $\bar{s}$.
- **Eq. (13) — Dirichlet-Multinomial dự đoán từ:** Tỷ số các tích tăng dần (*rising factorials*) theo cơ chế bình Pólya (Pólya urn) với làm mượt Laplace $\beta$.

## Phần 4: Flow chi tiết cho Data Stream Clustering

```mermaid
flowchart LR
    A["Incoming Text Stream d_t"] --> B["Text Preprocessing -> Tokens W_t"]
    A --> C["Sentiment Scorer VADER -> Score s_t"]
    B --> D["Update Global Vocab V and Doc Count"]
    C --> D
    D --> E["Score K Existing Clusters + 1 New Cluster"]
    E --> F["Assign c_t = argmax log_score"]
    F --> G["New Cluster? Allocate State with Prior Psi_0"]
    F --> H["Update Cluster c_t Word Counts and Ni-Chi2 O(L)"]
    G --> H
    H --> I["Emit Label c_t and Drop Raw Text"]
    H --> J["Periodic Maintenance: Decay, Prune, Snapshot"]
```

| Giai đoạn | Đầu vào | Trạng thái đọc | Trạng thái ghi | Độ phức tạp / 1 văn bản |
| :--- | :--- | :--- | :--- | :--- |
| **1. Tiền xử lý & VADER** | Văn bản thô $d_t$ | Stopwords, VADER | $V$, `total_docs` | $O(L)$ |
| **2. Chấm điểm $K+1$ cụm** | $W^{(t)}, s_t, \|V\|, \|d\|$ | `word_freq[k]`, `n_words[k]`, $\Psi_k$ | Không (Read-only) | $O(K \cdot L)$ |
| **3. Gán cụm** | Vector `score[0..K]` | Không | Tạo `ClusterState` nếu $c_t=K$ | $O(K)$ |
| **4. Cập nhật cụm $c_t$** | $W^{(t)}, s_t, c_t$ | Trạng thái cụm $c_t$ | `word_freq`, `mean_s`, `m2_s`, $\Psi_{c_t}$ | $O(L)$ |
| **5. Bảo trì (mở rộng thực tế)** | Thời gian $t$, $T_{\text{idle}}$ | Danh sách $K$ cụm | Time-decay / Sliding window / Pruning | $O(K)$ mỗi chu kỳ $B$ |

## Phần 5: Phân biệt rõ mỗi công thức là xác suất gán gì vào gì

| Công thức | Là xác suất của cái gì? | Biết trước cái gì? | Có phải xác suất gán $d_i \to k$ không? |
| :--- | :--- | :--- | :--- |
| **Eq. (1), (2), (4), (7)** | Sinh **tham số cụm** ($\pi, \theta_k, \mu_k^s, \sigma_k^s$) | Siêu tham số ($\alpha, \beta, \Psi_0$) | **Không** (Tiên nghiệm tham số) |
| **Eq. (3)** | Gán **văn bản $d_i \to$ cụm $k$** (lý thuyết) | Trọng số $\pi$ | **Có** (Tiên nghiệm gán cụm) |
| **Eq. (5), (6)** | Cụm $k$ sinh ra **văn bản $d_i$** ($W^{(i)}, s_i$) | Đã gán $c_i=k$ và biết $\phi_k$ | **Không** (Likelihood chiều thuận) |
| **Eq. (8)** | **Gán văn bản $d_i \to$ cụm $k$ (cuối cùng)** | Nội dung $d_i$ + mọi văn bản cũ | **CÓ — Đây là mục tiêu cuối cùng** |
| **Eq. (9)** | **Gán văn bản $d_i \to$ cụm $k$ / cụm mới** | Chỉ biết kích thước các cụm | **Có** (Vế 1 của Eq. 8 — chưa đọc $d_i$) |
| **Eq. (10)** | Cụm $k$ sinh ra **văn bản $d_i$** (từ $\times$ cảm xúc) | Giả sử $c_i=k$ + thống kê cụm $k$ | **Không** (Vế 2 của Eq. 8 — Predictive) |
| **Eq. (11)** | Cụm $k$ sinh ra **cảm xúc $s_i$** | Giả sử $c_i=k$ + hậu nghiệm $\Psi_k$ | **Không** (Thành phần cảm xúc của Vế 2) |
| **Eq. (13)** | Cụm $k$ sinh ra **tập từ $W^{(i)}$** | Giả sử $c_i=k$ + tần suất từ cụm $k$ | **Không** (Thành phần từ vựng của Vế 2) |
| **Eq. (12)** | Cập nhật **tham số cảm xúc cụm $c_i$** | Đã gán xong $c_i$ và có $s_i$ | **Không** (Bước cập nhật trạng thái) |

## Phần 6: Giải thích trực quan quá trình suy luận và gán cụm

Hãy hình dung mỗi **cụm quan điểm** là một **bàn thảo luận** đang có sẵn người ngồi trong quán cà phê, và luôn có sẵn **1 bàn trống** cho quan điểm mới. Khi bài đăng mới $d_i$ (mang theo từ khóa và điểm cảm xúc) bước vào quán, thuật toán làm đúng 3 bước:

1. **Chấm điểm xác suất cho từng bàn ($K$ bàn cũ + $1$ bàn trống):**
   $$\text{Điểm của bàn } k = (\text{Độ đông — Eq. 9}) \times (\text{Độ hợp từ vựng — Eq. 13}) \times (\text{Độ hợp cảm xúc — Eq. 11})$$
   - Bàn càng đông người càng có sức hút cao; bàn trống có sức hút nền do $\alpha$ quyết định.
   - Bàn càng trùng nhiều từ với $d_i$ càng được điểm cao.
   - Bàn có vùng cảm xúc càng gần điểm cảm xúc của $d_i$ càng được điểm cao (Student-$t$ tự động "dễ tính" hơn khi bàn còn ít người và "khắt khe" hơn khi bàn đã đông).
2. **Gán bài đăng vào cụm:** So sánh điểm tất cả các bàn và xếp $d_i$ vào bàn có **điểm cao nhất** (`argmax`, theo Table 1). Nếu bàn trống thắng $\rightarrow$ một cụm quan điểm mới tự động được sinh ra.
3. **Cập nhật hồ sơ của bàn vừa chọn:** Cộng thêm từ vựng của $d_i$ vào bàn đó và kéo nhẹ trung bình/độ rộng cảm xúc của bàn về phía $s_i$ (Eq. 12). Bài đăng $d_i$ được xử lý xong trong đúng **1 lượt duy nhất** (*one-pass*), không quay lại sửa các bài đăng cũ.
