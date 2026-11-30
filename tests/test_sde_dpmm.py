"""Bộ kiểm thử tự động toàn diện cho thuật toán One-Pass SDE-DPMM.

Bao gồm đủ 8 bài kiểm thử bắt buộc theo đặc tả (Welford Ni-Chi2 vs batch, tổng xác suất
từ vựng bằng 1, Student-t prior vs SciPy, cảm xúc tách lập trường cùng chủ đề, từ vựng
tách chủ đề cùng cảm xúc, chống underflow văn bản dài, văn bản rỗng & điểm trung tính,
bất biến hoán vị Hungarian Accuracy) và 4 bài kiểm thử mở rộng (tái lập chế độ sample,
predict chỉ đọc không sửa trạng thái, bảo trì cắt tỉa cụm & ID đơn điệu, tích hợp
ClustererFactory / EventBus / đường ống văn bản thô).
"""

from __future__ import annotations

from collections import Counter
import itertools
import math
from typing import Dict, List, Tuple

import numpy as np
import pytest
from scipy.stats import t as scipy_student_t

from clustering_test.clustering import (
    ClusterEventBus,
    ClusterObserver,
    ClustererFactory,
    LexiconSentimentScorer,
    PrecomputedSentimentScorer,
    SDEConfig,
    SDEDPMM,
    SentimentPosterior,
    clustering_accuracy,
    evaluate_opinion_clustering,
    log_student_t_1d,
)


class _RecordingObserver(ClusterObserver):
    """Observer ghi lại toàn bộ sự kiện phát ra từ ClusterEventBus."""

    def __init__(self) -> None:
        self.events: List[Tuple[str, Dict]] = []

    def on_event(self, event_name: str, payload: Dict) -> None:
        self.events.append((event_name, payload))


# ----------------------------------------------------------------------
# Test 1: Welford + Ni-Chi2 trực tuyến khớp công thức batch & ví dụ Section 1.3
# ----------------------------------------------------------------------
def test_welford_ni_chi2_matches_batch() -> None:
    """Kiểm chứng SentimentPosterior.update khớp tuyệt đối công thức batch và ví dụ Section 1.3.

    Input / Setup:
        1) Ví dụ số nhỏ từ sdedpmm.md: m0=0, lambda0=1, v0=1, eps0=0.1; s=[0.6, 0.8].
        2) Chuỗi 50 điểm cảm xúc ngẫu nhiên từ Normal(0.25, 0.4).

    Output / Kỳ vọng:
        Mọi tham số (mean_s, m2_s, m_n, lambda_n, v_n, eps2_n, tau_n) khớp công thức gộp
        batch trong ngưỡng atol=1e-12.
    """
    # 1. Đối chiếu trực tiếp ví dụ số Section 1.3 của tài liệu
    m0, lam0, v0, eps0 = 0.0, 1.0, 1.0, 0.1
    eps0_sq = eps0 * eps0
    post_ex = SentimentPosterior.from_prior(m0, lam0, v0, eps0_sq)
    for s in (0.6, 0.8):
        post_ex.update(s, m0, lam0, v0, eps0_sq)

    assert post_ex.n_docs == 2
    assert math.isclose(post_ex.mean_s, 0.7, abs_tol=1e-12)
    assert math.isclose(post_ex.lambda_n, 3.0, abs_tol=1e-12)
    assert math.isclose(post_ex.v_n, 3.0, abs_tol=1e-12)
    assert math.isclose(post_ex.m_n, 1.4 / 3.0, abs_tol=1e-12)
    expected_vn_eps2 = 0.01 + 0.02 + (2.0 / 3.0) * (0.7 ** 2)
    assert math.isclose(post_ex.eps2_n, expected_vn_eps2 / 3.0, abs_tol=1e-12)
    assert math.isclose(post_ex.predictive_scale(), 0.3981438414926425, abs_tol=1e-6)

    # 2. Đối chiếu chuỗi 50 mẫu ngẫu nhiên với công thức tính gộp (batch)
    rng = np.random.default_rng(101)
    scores = rng.normal(loc=0.25, scale=0.4, size=50)
    m0_b, lam0_b, v0_b, eps0_sq_b = -0.1, 0.8, 2.0, 0.03 ** 2

    post = SentimentPosterior.from_prior(m0_b, lam0_b, v0_b, eps0_sq_b)
    for s in scores:
        post.update(float(s), m0_b, lam0_b, v0_b, eps0_sq_b)

    n = len(scores)
    s_bar = float(np.mean(scores))
    ss = float(np.sum((scores - s_bar) ** 2))
    lam_ref = lam0_b + n
    m_ref = (lam0_b * m0_b + n * s_bar) / lam_ref
    v_ref = v0_b + n
    eps2_ref = (
        v0_b * eps0_sq_b + ss + (n * lam0_b / lam_ref) * ((m0_b - s_bar) ** 2)
    ) / v_ref

    assert math.isclose(post.mean_s, s_bar, abs_tol=1e-12)
    assert math.isclose(post.m2_s, ss, abs_tol=1e-12)
    assert math.isclose(post.lambda_n, lam_ref, abs_tol=1e-12)
    assert math.isclose(post.m_n, m_ref, abs_tol=1e-12)
    assert math.isclose(post.v_n, v_ref, abs_tol=1e-12)
    assert math.isclose(post.eps2_n, eps2_ref, abs_tol=1e-12)


# ----------------------------------------------------------------------
# Test 2: Tổng xác suất dự đoán từ Eq. (13) trên mọi chuỗi độ dài L bằng 1.0
# ----------------------------------------------------------------------
def test_word_predictive_sums_to_one() -> None:
    """Xác nhận tổng xác suất Eq. (13) qua mọi chuỗi có thứ tự V^L bằng đúng 1.0.

    Input / Setup:
        Từ vựng V = ['a', 'b', 'c', 'd'] (|V| = 4), độ dài văn bản L = 3 (64 chuỗi).
        Kiểm tra trên cả cụm mới rỗng lẫn cụm đã chứa dữ liệu lệch tần suất.

    Output / Kỳ vọng:
        Tổng exp(log_word_pred) cho cả cụm cũ và cụm mới đều bằng 1.0 với atol=1e-12.
    """
    vocab = ["a", "b", "c", "d"]
    model = SDEDPMM(alpha=0.1, beta=0.35)
    # Nạp 2 văn bản lệch tần suất vào cụm 0 để tạo phân phối không đều
    model.partial_fit_predict_one(["a", "a", "b", "c", "d"], sentiment_score=0.2)
    model.partial_fit_predict_one(["a", "a", "a", "b"], sentiment_score=0.25)

    total_existing = 0.0
    total_new = 0.0
    for seq in itertools.product(vocab, repeat=3):
        wc = Counter(seq)
        ex_scores, new_score = model._compute_log_word_scores(wc, 3, len(vocab))
        total_existing += math.exp(ex_scores[0])
        total_new += math.exp(new_score)

    assert math.isclose(total_existing, 1.0, abs_tol=1e-12)
    assert math.isclose(total_new, 1.0, abs_tol=1e-12)


# ----------------------------------------------------------------------
# Test 3: Đối chiếu Student-t prior & posterior với scipy.stats.t.logpdf
# ----------------------------------------------------------------------
def test_student_t_prior_for_new_cluster() -> None:
    """Đối chiếu log_student_t_1d và SentimentPosterior.log_predictive với SciPy.

    Input / Setup:
        1) Tiên nghiệm Cauchy (v0=1, m0=0, lambda0=1, eps0=0.05) cho cụm mới.
        2) Hậu nghiệm sau 14 mẫu (v_n=15).
        Đánh giá trên dải s_i từ -1.5 đến +1.5.

    Output / Kỳ vọng:
        Khớp tuyệt đối scipy.stats.t.logpdf với atol=1e-12.
    """
    m0, lam0, v0, eps0 = 0.0, 1.0, 1.0, 0.05
    prior = SentimentPosterior.from_prior(m0, lam0, v0, eps0 * eps0)
    tau_prior = math.sqrt((1.0 + lam0) * (eps0 * eps0) / lam0)

    test_points = np.linspace(-1.5, 1.5, 13)
    for s in test_points:
        got = prior.log_predictive(float(s))
        ref = float(scipy_student_t.logpdf(float(s), df=v0, loc=m0, scale=tau_prior))
        assert math.isclose(got, ref, abs_tol=1e-12)
        assert math.isclose(
            log_student_t_1d(float(s), df=v0, loc=m0, scale=tau_prior),
            ref,
            abs_tol=1e-12,
        )

    # Kiểm tra tiếp sau khi cập nhật 14 mẫu cảm xúc
    post = prior.clone()
    for val in np.linspace(0.4, 0.9, 14):
        post.update(float(val), m0, lam0, v0, eps0 * eps0)
    tau_post = post.predictive_scale()
    for s in test_points:
        got = post.log_predictive(float(s))
        ref = float(scipy_student_t.logpdf(float(s), df=post.v_n, loc=post.m_n, scale=tau_post))
        assert math.isclose(got, ref, abs_tol=1e-12)


# ----------------------------------------------------------------------
# Test 4: Cảm xúc tách biệt 2 lập trường đối lập trên cùng từ vựng chủ đề
# ----------------------------------------------------------------------
def test_sentiment_splits_same_topic_opposite_stances() -> None:
    """Chứng minh nhánh cảm xúc tách đúng 2 cụm đối lập dù từ vựng chủ đề giống hệt nhau.

    Input / Setup:
        40 văn bản dùng chung từ vựng ['policy', 'tax', 'reform', 'budget', 'economy']:
        20 văn bản tích cực (s ~ +0.85) thiết lập cụm quan điểm ủng hộ, theo sau là
        20 văn bản tiêu cực (s ~ -0.85) phản đối cùng chủ đề.

    Output / Kỳ vọng:
        - SDE-DPMM (sentiment_weight=1.0) tách đúng 2 cụm với Hungarian Accuracy > 0.95.
        - Ablation thuần từ (sentiment_weight=0.0) gộp toàn bộ thành đúng 1 cụm.
    """
    rng = np.random.default_rng(7)
    topic_words = ["policy", "tax", "reform", "budget", "economy"]
    stream: List[Tuple[List[str], float]] = []
    y_true: List[int] = []
    for stance in (0, 1):
        for _ in range(20):
            y_true.append(stance)
            score = float(rng.normal(0.85 if stance == 0 else -0.85, 0.04))
            stream.append((list(topic_words), score))

    sde = SDEDPMM(
        alpha=0.1,
        beta=0.1,
        m0=0.0,
        lambda0=0.5,
        v0=1.0,
        eps0=0.05,
        sentiment_weight=1.0,
    )
    y_pred_sde = sde.fit_predict_stream(stream)
    assert sde.n_clusters == 2
    assert clustering_accuracy(y_true, y_pred_sde) > 0.95

    # Khi tắt cảm xúc (sentiment_weight=0.0), mọi văn bản cùng từ vựng gộp vào 1 cụm
    no_sent = SDEDPMM(
        alpha=0.1,
        beta=0.1,
        sentiment_weight=0.0,
    )
    no_sent.fit_predict_stream(stream)
    assert no_sent.n_clusters == 1


# ----------------------------------------------------------------------
# Test 5: Từ vựng tách biệt 2 chủ đề khác nhau dù cùng điểm cảm xúc
# ----------------------------------------------------------------------
def test_topic_splits_same_sentiment() -> None:
    """Chứng minh nhánh từ vựng tách đúng 2 chủ đề riêng biệt dù điểm cảm xúc giống nhau.

    Input / Setup:
        40 văn bản cùng mức cảm xúc tích cực (s ~ +0.75) nhưng chia 2 chủ đề từ vựng
        rời nhau hoàn toàn (thể thao vs y tế).

    Output / Kỳ vọng:
        Số cụm sinh ra đúng bằng 2, NMI và Hungarian Accuracy > 0.95.
    """
    rng = np.random.default_rng(21)
    sports_vocab = ["football", "goal", "match", "stadium", "player", "coach"]
    health_vocab = ["vaccine", "clinic", "doctor", "patient", "medicine", "hospital"]

    stream: List[Tuple[List[str], float]] = []
    y_true: List[int] = []
    for i in range(40):
        topic = i % 2
        y_true.append(topic)
        pool = sports_vocab if topic == 0 else health_vocab
        words = list(rng.choice(pool, size=4, replace=False))
        score = float(rng.normal(0.75, 0.03))
        stream.append((words, score))

    model = SDEDPMM(alpha=0.05, beta=0.01, eps0=0.05, sentiment_weight=1.0)
    y_pred = model.fit_predict_stream(stream)
    metrics = evaluate_opinion_clustering(y_true, y_pred)

    assert model.n_clusters == 2
    assert metrics["accuracy"] > 0.95
    assert metrics["nmi"] > 0.95


# ----------------------------------------------------------------------
# Test 6: Chống tràn/underflow trên văn bản rất dài (L = 2,500 tokens)
# ----------------------------------------------------------------------
def test_no_underflow_long_document() -> None:
    """Kiểm chứng tính toán hoàn toàn trong log-space không bị underflow với văn bản dài.

    Input / Setup:
        Khởi tạo 2 cụm tách biệt (mỗi cụm 5 văn bản), sau đó chấm điểm và nạp văn bản dài 2,500 từ.

    Output / Kỳ vọng:
        Toàn bộ vector log_scores đều hữu hạn (finite), không có NaN hay -inf, và gán đúng vào cụm 0.
    """
    model = SDEDPMM(alpha=0.1, beta=0.01, eps0=0.05)
    for _ in range(5):
        model.partial_fit_predict_one(["alpha", "beta", "gamma"], 0.6)
    for _ in range(5):
        model.partial_fit_predict_one(["delta", "epsilon", "zeta"], -0.6)
    assert model.n_clusters == 2

    long_tokens = ["alpha", "beta", "gamma", "alpha", "beta"] * 500  # 2,500 tokens
    wc = Counter(long_tokens)
    v_eff = len(model.vocab | set(wc.keys()))
    scores = model._score_candidates(wc, len(long_tokens), 0.55, v_eff)

    assert scores.shape == (model.n_clusters + 1,)
    assert bool(np.all(np.isfinite(scores)))
    assigned = model.partial_fit_predict_one(long_tokens, 0.55)
    assert assigned == 0


# ----------------------------------------------------------------------
# Test 7: Trường hợp biên văn bản rỗng & chuỗi dài câu trung tính (s_i = 0.0)
# ----------------------------------------------------------------------
def test_empty_document_and_all_neutral_scores() -> None:
    """Kiểm chứng xử lý an toàn tokens=[] và chuỗi 50 điểm cảm xúc trung tính liên tiếp.

    Input / Setup:
        Đưa văn bản rỗng [] ngay bước đầu, tiếp theo là 50 văn bản với s_i = 0.0 giống hệt nhau.

    Output / Kỳ vọng:
        Không phát sinh lỗi chia 0 hay NaN; eps2_n luôn >= min_eps2 và predictive_scale > 0.
    """
    min_eps2 = 1e-10
    model = SDEDPMM(alpha=0.01, beta=0.01, m0=0.0, eps0=1e-6, min_eps2=min_eps2)

    cid0 = model.partial_fit_predict_one([], 0.0)
    assert cid0 == 0
    for _ in range(50):
        cid = model.partial_fit_predict_one(["neutral", "news", "report"], 0.0)
        assert cid >= 0

    for c in model.clusters:
        assert c.sentiment.eps2_n >= min_eps2
        assert math.isfinite(c.sentiment.predictive_scale(min_eps2))
        assert math.isfinite(c.sentiment.log_predictive(0.0, min_eps2))


# ----------------------------------------------------------------------
# Test 8: Hungarian Accuracy bất biến hoán vị & ma trận chữ nhật
# ----------------------------------------------------------------------
def test_hungarian_accuracy_permutation_invariant() -> None:
    """Kiểm chứng clustering_accuracy bất biến dưới mọi hoán vị nhãn và khi K_pred != K_true.

    Input / Setup:
        Nhãn gốc 3 cụm; hoán vị nhãn dự đoán sang tập số bất kỳ (ví dụ {10, 42, 7});
        và trường hợp chia dư thành 5 cụm (K_pred > K_true).

    Output / Kỳ vọng:
        Hoán vị nhãn cho cùng độ chính xác tuyệt đối; bảng chữ nhật tính đúng ghép cặp cực đại.
    """
    y_true = [0, 0, 0, 0, 1, 1, 1, 2, 2, 2]
    y_pred_orig = [0, 0, 0, 1, 1, 1, 1, 2, 2, 0]  # 8/10 đúng
    perm_map = {0: 42, 1: 7, 2: 100}
    y_pred_perm = [perm_map[v] for v in y_pred_orig]

    acc_orig = clustering_accuracy(y_true, y_pred_orig)
    acc_perm = clustering_accuracy(y_true, y_pred_perm)
    assert math.isclose(acc_orig, 0.8, abs_tol=1e-12)
    assert math.isclose(acc_perm, acc_orig, abs_tol=1e-12)

    # Trường hợp bảng chữ nhật: cụm 0 bị tách thành 2 cụm nhỏ (nhãn 10 và 11)
    y_pred_rect = [10, 10, 10, 11, 20, 20, 20, 30, 30, 30]  # khớp tối đa 3+3+3 = 9/10
    assert math.isclose(clustering_accuracy(y_true, y_pred_rect), 0.9, abs_tol=1e-12)


# ----------------------------------------------------------------------
# Test 9: Chế độ assignment_mode="sample" tái lập 100% theo seed
# ----------------------------------------------------------------------
def test_sampling_mode_seed_reproducibility() -> None:
    """Kiểm chứng chế độ lấy mẫu xác suất assignment_mode='sample' tái lập hoàn toàn theo seed.

    Input / Setup:
        Khởi tạo 2 mô hình độc lập cùng seed=2026 và chạy qua cùng dòng 30 văn bản.

    Output / Kỳ vọng:
        Chuỗi nhãn cụm đầu ra và tóm tắt trạng thái giống nhau tuyệt đối.
    """
    stream = [
        (["policy", "tax", "good"], 0.8),
        (["policy", "tax", "bad"], -0.8),
        (["football", "goal", "win"], 0.9),
        (["vaccine", "doctor", "safe"], 0.7),
    ] * 7

    m1 = SDEDPMM(alpha=0.2, beta=0.05, assignment_mode="sample", seed=2026)
    m2 = SDEDPMM(alpha=0.2, beta=0.05, assignment_mode="sample", seed=2026)

    y1 = m1.fit_predict_stream(stream)
    y2 = m2.fit_predict_stream(stream)

    assert np.array_equal(y1, y2)
    assert m1.get_state() == m2.get_state()


# ----------------------------------------------------------------------
# Test 10: Dự đoán chỉ đọc predict_one / predict không sửa trạng thái mô hình
# ----------------------------------------------------------------------
def test_readonly_predict_no_state_mutation() -> None:
    """Kiểm chứng predict_one / predict / predict_batch giữ nguyên tuyệt đối trạng thái mô hình.

    Input / Setup:
        Huấn luyện 2 cụm rõ rệt, sau đó gọi predict với văn bản chứa nhiều từ OOV mới
        ở cả hai chế độ allow_new_cluster=False và allow_new_cluster=True.

    Output / Kỳ vọng:
        vocab, total_docs, n_clusters và thống kê từng cụm không thay đổi dù 1 bit;
        văn bản lạ hoàn toàn với allow_new_cluster=True trả về -1.
    """
    model = SDEDPMM(alpha=0.5, beta=0.01, eps0=0.05)
    assert model.predict_one(["anything"], 0.0) == -1

    for _ in range(5):
        model.partial_fit_predict_one(["policy", "tax", "budget"], 0.85)
        model.partial_fit_predict_one(["football", "goal", "match"], -0.75)

    vocab_before = set(model.vocab)
    state_before = model.get_state()

    # Truy vấn gần cụm 0 kèm từ OOV mới
    p_existing = model.predict_one(
        ["policy", "tax", "brand_new_oov_token"], 0.82, allow_new_cluster=False
    )
    assert p_existing == 0

    # Truy vấn hoàn toàn xa lạ về cả từ vựng lẫn cảm xúc với allow_new_cluster=True
    p_novel = model.predict_one(
        ["quantum", "astronomy", "telescope", "nebula", "supernova"],
        0.0,
        allow_new_cluster=True,
    )
    assert p_novel == -1

    # Batch predict
    batch_preds = model.predict_batch(
        [(["football", "match", "unseen_word"], -0.7), (["policy", "budget"], 0.8)]
    )
    assert batch_preds.tolist() == [1, 0]

    # Xác nhận 0 thay đổi lên trạng thái nội tại
    assert model.vocab == vocab_before
    assert model.get_state() == state_before


# ----------------------------------------------------------------------
# Test 11: Bảo trì cắt tỉa cụm định kỳ (idle_ttl, max_clusters) & ID đơn điệu
# ----------------------------------------------------------------------
def test_periodic_maintenance_pruning_and_monotonic_ids() -> None:
    """Kiểm chứng cắt tỉa cụm theo idle_ttl / max_clusters bảo toàn ID đơn điệu và từ vựng.

    Input / Setup:
        Tạo 1 cụm nhiễu nhỏ có từ độc quyền 'orphan_noise_word' ở t=1, sau đó nạp liên tục
        12 văn bản cho 2 cụm chính với idle_ttl=5, maintenance_interval=5, max_clusters=2.

    Output / Kỳ vọng:
        Cụm nhiễu cũ bị cắt tỉa, từ 'orphan_noise_word' được giải phóng khỏi vocab,
        cluster_id của các cụm sống giữ nguyên không trôi nhãn, và sự kiện
        'clusters_maintained' được phát ra trên EventBus.
    """
    bus = ClusterEventBus()
    obs = _RecordingObserver()
    bus.subscribe(obs)

    model = SDEDPMM(
        alpha=0.5,
        beta=0.01,
        eps0=0.05,
        idle_ttl=5,
        min_cluster_size_for_prune=1,
        max_clusters=2,
        maintenance_interval=5,
        event_bus=bus,
    )

    noise_cid = model.partial_fit_predict_one(["orphan_noise_word", "stale_tok"], 0.0)
    assert noise_cid == 0
    assert "orphan_noise_word" in model.vocab

    main_a_ids = []
    main_b_ids = []
    for step in range(6):
        main_a_ids.append(model.partial_fit_predict_one(["policy", "tax", "reform"], 0.85))
        main_b_ids.append(model.partial_fit_predict_one(["football", "match", "goal"], -0.85))

    # Cụm nhiễu id=0 đã bị cắt tỉa; 2 cụm chính vẫn giữ nguyên ID ban đầu không bị dịch chỉ số
    active_ids = [c.cluster_id for c in model.clusters]
    assert noise_cid not in active_ids
    assert len(set(main_a_ids)) == 1
    assert len(set(main_b_ids)) == 1
    assert main_a_ids[0] in active_ids and main_b_ids[0] in active_ids
    assert "orphan_noise_word" not in model.vocab
    assert model._active_docs == sum(c.n_docs for c in model.clusters)
    assert any(name == "clusters_maintained" for name, _ in obs.events)


# ----------------------------------------------------------------------
# Test 12: Tích hợp ClustererFactory, EventBus, văn bản thô & PrecomputedScorer
# ----------------------------------------------------------------------
def test_factory_event_bus_and_text_pipeline() -> None:
    """Kiểm chứng ClustererFactory, ClusterEventBus, process_text, Lexicon/PrecomputedScorer & get_state.

    Input / Setup:
        Tạo mô hình qua ClustererFactory.create('sde_dpmm') và 'sdedpmm', gắn observer,
        chạy luồng văn bản thô (tiếng Anh & tiếng Việt) cùng LexiconSentimentScorer và
        PrecomputedSentimentScorer.

    Output / Kỳ vọng:
        Nhận đủ sự kiện 'cluster_created' & 'document_assigned', phân tách đúng các quan điểm
        đối lập từ chuỗi thô, và trả về đầy đủ get_state() & evaluate_opinion_clustering().
    """
    bus = ClusterEventBus()
    obs = _RecordingObserver()
    bus.subscribe(obs)

    model = ClustererFactory.create(
        "sde_dpmm",
        alpha=0.3,
        beta=0.05,
        lambda0=0.2,
        eps0=0.05,
        sentiment_scorer=LexiconSentimentScorer(),
        event_bus=bus,
    )
    alias_model = ClustererFactory.create("sdedpmm", config=SDEConfig(alpha=0.1))
    assert isinstance(model, SDEDPMM)
    assert isinstance(alias_model, SDEDPMM)

    texts = [
        "Great tax policy reform, very helpful and fair!",
        "Excellent tax policy reform, I love and support this!",
        "Wonderful tax policy reform, positive and effective!",
        "Awesome tax policy reform, good and beneficial!",
        "Terrible tax policy reform, awful and unfair disaster!",
        "Horrible tax policy reform, I hate and oppose this!",
        "Worst tax policy reform, negative and harmful failure!",
        "Chính sách thuế rất tốt và hợp lý, tôi hoàn toàn ủng hộ!",
        "Chính sách thuế quá tệ và vô lý, tôi phản đối kịch liệt!",
    ]
    labels = model.fit_predict_stream(texts)
    assert labels.shape == (9,)
    assert len(set(labels[:4])) == 1
    assert len(set(labels[4:7])) == 1
    assert labels[0] != labels[4]

    created_events = [e for e in obs.events if e[0] == "cluster_created"]
    assigned_events = [e for e in obs.events if e[0] == "document_assigned"]
    assert len(created_events) == model.n_clusters
    assert len(assigned_events) == 9

    state = model.get_state()
    assert state["total_docs"] == 9
    assert state["n_clusters"] == model.n_clusters
    assert state["vocab_size"] == model.vocab_size

    # Kiểm chứng PrecomputedSentimentScorer
    pre_scorer = PrecomputedSentimentScorer({"custom opinion": -0.9}, default=0.0)
    assert math.isclose(pre_scorer.score("custom opinion"), -0.9, abs_tol=1e-12)
    assert math.isclose(pre_scorer.score("unknown"), 0.0, abs_tol=1e-12)
