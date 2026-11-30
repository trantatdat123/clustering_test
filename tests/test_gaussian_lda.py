"""Bộ kiểm thử tự động toàn diện cho thuật toán Gaussian LDA.

Bao gồm đầy đủ 5 bài kiểm thử bắt buộc theo đặc tả (cholesky roundtrip,
log_multivariate_t vs SciPy, bất biến TopicState, độ chính xác AliasTable,
khôi phục cụm tổng hợp & suy luận OOV) và 4 bài kiểm thử mở rộng (telescoping
log-likelihood, tương thích torch.Tensor & get_top_words, học trực tuyến
partial_fit với OOV, tích hợp ClustererFactory / EventBus / biên số học).
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pytest
from scipy.stats import multivariate_t
from sklearn.metrics import adjusted_rand_score
import torch

from clustering_test.clustering import (
    AliasTable,
    ClusterEventBus,
    ClusterObserver,
    ClustererFactory,
    GaussianLDA,
    TopicState,
    cholesky_rank1_downdate,
    cholesky_rank1_update,
    log_multivariate_t,
    log_multivariate_t_batch,
)


class _RecordingObserver(ClusterObserver):
    """Observer ghi lại toàn bộ sự kiện phát ra từ ClusterEventBus để kiểm thử."""

    def __init__(self) -> None:
        self.events: List[Tuple[str, Dict]] = []

    def on_event(self, event_name: str, payload: Dict) -> None:
        self.events.append((event_name, payload))


def _make_synthetic_corpus(
    *,
    n_docs: int = 40,
    words_per_doc: int = 20,
    dim: int = 4,
    seed: int = 123,
) -> Tuple[np.ndarray, List[np.ndarray], np.ndarray, np.ndarray]:
    """Sinh tập tài liệu tổng hợp từ K=3 cụm Gaussian tách biệt rõ trong R^dim.

    Input:
        n_docs (int): Tổng số tài liệu cần sinh.
        words_per_doc (int): Số từ trong mỗi tài liệu.
        dim (int): Số chiều embedding M.
        seed (int): Seed tái lập dữ liệu.

    Output:
        Tuple gồm:
        - embeddings (V, M): Bảng từ vựng tổng hợp.
        - docs_word_ids: Danh sách mảng chỉ số từ cho từng tài liệu.
        - doc_true_labels (n_docs,): Nhãn cụm ground-truth của từng tài liệu.
        - centers (3, M): Tọa độ 3 tâm cụm Gaussian gốc.
    """
    rng = np.random.default_rng(seed)
    centers = np.zeros((3, dim), dtype=np.float64)
    centers[0, 0] = -10.0
    centers[1, 1] = 10.0
    centers[2, 2] = -10.0
    if dim >= 4:
        centers[0, 3] = 5.0
        centers[1, 3] = -5.0
        centers[2, 3] = 5.0

    # Mỗi cụm có 30 từ vựng phân bố chặt quanh tâm (sigma = 0.5)
    words_per_cluster = 30
    emb_blocks = [
        rng.normal(loc=centers[c], scale=0.5, size=(words_per_cluster, dim))
        for c in range(3)
    ]
    embeddings = np.vstack(emb_blocks).astype(np.float64)

    docs_word_ids: List[np.ndarray] = []
    doc_true_labels = np.empty(n_docs, dtype=np.int64)
    for d in range(n_docs):
        c = d % 3
        doc_true_labels[d] = c
        start = c * words_per_cluster
        doc = rng.integers(start, start + words_per_cluster, size=words_per_doc, dtype=np.int64)
        docs_word_ids.append(doc)

    return embeddings, docs_word_ids, doc_true_labels, centers


# ----------------------------------------------------------------------
# Test 1: Độ chính xác đại số Cholesky Rank-1 Update & Downdate
# ----------------------------------------------------------------------
def test_cholesky_rank1_roundtrip() -> None:
    """Kiểm chứng cholesky_rank1_update và cholesky_rank1_downdate khớp np.linalg.cholesky.

    Input / Setup:
        Sinh ma trận SPD A và vector u ngẫu nhiên trên M in {2, 10, 50}.

    Output / Kỳ vọng:
        Khớp với np.linalg.cholesky(A + u u^T) và quay về L ban đầu với atol=1e-10;
        ném ValueError khi u quá lớn làm ma trận mất tính xác định dương.
    """
    rng = np.random.default_rng(2025)
    for M in (2, 10, 50):
        B = rng.normal(size=(M, M))
        A = B @ B.T + 2.0 * np.eye(M)
        u = rng.normal(scale=0.5, size=M)
        L = np.linalg.cholesky(A)

        # Kiểm tra chiều nâng bậc: L_up @ L_up.T == A + u u^T
        L_up = cholesky_rank1_update(L, u)
        L_up_ref = np.linalg.cholesky(A + np.outer(u, u))
        assert np.allclose(L_up, L_up_ref, atol=1e-10)
        assert np.allclose(L_up @ L_up.T, A + np.outer(u, u), atol=1e-10)

        # Kiểm tra chiều hạ bậc khứ hồi: downdate(L_up, u) == L
        L_back = cholesky_rank1_downdate(L_up, u)
        assert np.allclose(L_back, L, atol=1e-10)
        assert np.allclose(L_back @ L_back.T, A, atol=1e-10)

    # Kiểm tra ném ValueError khi vector hạ bậc phá vỡ tính xác định dương
    L_eye = np.eye(4, dtype=np.float64)
    u_too_large = np.array([2.0, 0.0, 0.0, 0.0], dtype=np.float64)
    with pytest.raises(ValueError, match="positive definiteness"):
        cholesky_rank1_downdate(L_eye, u_too_large)


# ----------------------------------------------------------------------
# Test 2: Đối chiếu log_multivariate_t (đơn & batch) với SciPy trên chiều lẻ/chẵn
# ----------------------------------------------------------------------
def test_log_multivariate_t_matches_scipy() -> None:
    """Đối chiếu log_multivariate_t và log_multivariate_t_batch với scipy.stats.multivariate_t.

    Input / Setup:
        Sinh vector v, ma trận batch V (16, M), mu_k, Psi_k SPD trên M in {3, 10, 25}.

    Output / Kỳ vọng:
        Sai số tuyệt đối so với scipy.stats.multivariate_t.logpdf < 1e-10 trên cả chiều lẻ và chẵn.
    """
    rng = np.random.default_rng(77)
    for M in (3, 10, 25):
        B = rng.normal(size=(M, M))
        Psi_k = B @ B.T + 3.0 * np.eye(M)
        L_psi = np.linalg.cholesky(Psi_k)
        mu_k = rng.normal(size=M)
        kappa_k = 12.1
        nu_k = float(M + 15)

        df = nu_k - M + 1.0
        c_k = (kappa_k + 1.0) / (kappa_k * df)
        shape_mat = c_k * Psi_k

        V = rng.normal(loc=mu_k, scale=1.5, size=(16, M))
        ref_vals = multivariate_t.logpdf(V, loc=mu_k, shape=shape_mat, df=df)

        # Kiểm chứng từng vector bằng log_multivariate_t
        single_vals = np.array(
            [log_multivariate_t(V[i], mu_k, L_psi, kappa_k, nu_k) for i in range(V.shape[0])],
            dtype=np.float64,
        )
        assert np.allclose(single_vals, ref_vals, atol=1e-10)

        # Kiểm chứng phiên bản vector hóa log_multivariate_t_batch
        batch_vals = log_multivariate_t_batch(V, mu_k, L_psi, kappa_k, nu_k)
        assert np.allclose(batch_vals, ref_vals, atol=1e-10)


# ----------------------------------------------------------------------
# Test 3: Bất biến Cholesky của TopicState qua 200 bước add/remove xen kẽ
# ----------------------------------------------------------------------
def test_topic_state_invariant() -> None:
    """Xác nhận L_psi[k] @ L_psi[k].T khớp trực tiếp Psi_k (Eq. 2 & 3) qua 200 bước ngẫu nhiên.

    Input / Setup:
        Khởi tạo TopicState với K=4, M=8; chạy 200 thao tác add_vector / remove_vector
        ngẫu nhiên xen kẽ (bao gồm cả lúc chủ đề trở về 0 điểm và fallback downdate).

    Output / Kỳ vọng:
        Ở mọi bước, L_psi[k] @ L_psi[k].T khớp với Psi_k tính trực tiếp từ danh sách vector
        thô theo Eq. (2)-(3) trong ngưỡng atol=1e-9.
    """
    rng = np.random.default_rng(999)
    K, M = 4, 8
    mu0 = rng.normal(scale=0.5, size=M)
    kappa0 = 0.1
    nu0 = float(M + 2)
    psi_scale = 3.0
    Psi0 = psi_scale * np.eye(M)

    state = TopicState(
        n_topics=K,
        dim=M,
        kappa0=kappa0,
        nu0=nu0,
        mu0=mu0,
        psi_scale=psi_scale,
    )
    members: List[List[np.ndarray]] = [[] for _ in range(K)]

    for step in range(200):
        k = int(rng.integers(0, K))
        # Xen kẽ thêm và rút (ưu tiên rút khoảng 40% khi chủ đề có phần tử)
        if members[k] and (step % 5 in (1, 3)):
            idx = int(rng.integers(0, len(members[k])))
            v = members[k].pop(idx)
            state.remove_vector(k, v)
        else:
            v = rng.normal(loc=k * 1.5, scale=2.0, size=M)
            members[k].append(v)
            state.add_vector(k, v)

        # Kiểm chứng bất biến trực tiếp từ tập vector thành viên hiện tại của chủ đề k
        vecs = members[k]
        nk = len(vecs)
        assert int(state.N_k[k]) == nk
        kappa_ref = kappa0 + nk
        if nk == 0:
            mu_ref = mu0.copy()
            psi_ref = Psi0.copy()
        else:
            V_mat = np.vstack(vecs)
            mu_ref = (kappa0 * mu0 + V_mat.sum(axis=0)) / kappa_ref
            psi_ref = (
                Psi0
                + V_mat.T @ V_mat
                + kappa0 * np.outer(mu0, mu0)
                - kappa_ref * np.outer(mu_ref, mu_ref)
            )
        assert np.allclose(state.mu_k[k], mu_ref, atol=1e-9)
        assert np.allclose(state.L_psi[k] @ state.L_psi[k].T, psi_ref, atol=1e-9)

    # Kiểm chứng thêm rút cạn 1 chủ đề về 0 và xác nhận ném lỗi khi rút trên chủ đề rỗng
    while members[0]:
        state.remove_vector(0, members[0].pop())
    assert int(state.N_k[0]) == 0
    assert np.allclose(state.L_psi[0] @ state.L_psi[0].T, Psi0, atol=1e-12)
    with pytest.raises(ValueError, match="empty topic"):
        state.remove_vector(0, np.zeros(M))


# ----------------------------------------------------------------------
# Test 4: Độ chính xác thống kê của Vose AliasTable trên 100,000 mẫu
# ----------------------------------------------------------------------
def test_alias_table_accuracy() -> None:
    """Kiểm chứng tần suất thực nghiệm của AliasTable khớp xác suất gốc với atol=1e-2.

    Input / Setup:
        Phân phối ngẫu nhiên K=20 từ Dirichlet(alpha=0.8), rút 100,000 mẫu ở cả
        chế độ trọng số thường và chế độ is_log=True (kèm hàng đợi draw_queued).

    Output / Kỳ vọng:
        Sai số tuyệt đối cực đại giữa tần suất thực nghiệm và xác suất lý thuyết < 1e-2.
    """
    rng = np.random.default_rng(2026)
    K = 20
    probs = rng.dirichlet(np.full(K, 0.8))

    # 1. Chế độ trọng số thường (sample_many)
    table = AliasTable(probs, is_log=False)
    n_samples = 100_000
    draws = table.sample_many(n_samples, rng)
    emp_probs = np.bincount(draws, minlength=K) / float(n_samples)
    assert np.allclose(emp_probs, probs, atol=1e-2)

    # 2. Chế độ log-weights chưa chuẩn hóa (dịch hằng số +12.5) + hàng đợi draw_queued
    log_weights = np.log(probs) + 12.5
    table_log = AliasTable(queue_capacity=1000).build(log_weights, is_log=True, rng=rng)
    assert np.isclose(table_log.log_Q, 12.5, atol=1e-10)
    queued_draws = np.empty(20_000, dtype=np.int64)
    for i in range(queued_draws.shape[0]):
        if table_log.remaining == 0:
            table_log.refill_queue(rng)
        queued_draws[i] = table_log.draw_queued()
    emp_log_probs = np.bincount(queued_draws, minlength=K) / float(queued_draws.shape[0])
    assert np.allclose(emp_log_probs, probs, atol=1.5e-2)


# ----------------------------------------------------------------------
# Test 5: Hội tụ tổng hợp trên cả 2 sampler (ARI > 0.95) & Suy luận OOV (> 0.8)
# ----------------------------------------------------------------------
@pytest.mark.parametrize("sampler", ["cholesky", "alias_cholesky"])
def test_synthetic_recovery_and_oov(sampler: str) -> None:
    """Kiểm chứng hội tụ log_likelihood, ARI > 0.95 và suy luận từ OOV > 0.8 cho cả 2 sampler.

    Input / Setup:
        40 tài liệu sinh từ K=3 cụm Gaussian tách biệt trong R^4; chạy 25 vòng Gibbs.
        Sau khi fit, tạo tài liệu kiểm thử gồm 15 vector OOV mới quanh tâm cụm 1.

    Output / Kỳ vọng:
        - log_likelihood cuối lớn hơn đầu rõ rệt.
        - ARI cấp tài liệu > 0.95.
        - infer_document() gán xác suất > 0.8 cho đúng chủ đề tương ứng cụm 1 và
          không làm biến đổi topic_state (chế độ G-LDA fix).
    """
    embeddings, docs_word_ids, doc_true_labels, centers = _make_synthetic_corpus(
        n_docs=40, words_per_doc=20, dim=4, seed=42
    )

    model = GaussianLDA(
        n_topics=3,
        embeddings=embeddings,
        sampler=sampler,
        mh_steps=2,
        recompute_every=10,
        seed=101,
    )
    model.fit(docs_word_ids, n_iters=25)

    # 1. Log-likelihood tăng rõ rệt từ đầu đến cuối
    assert len(model.log_likelihood_history_) == 25
    assert model.log_likelihood_history_[-1] > model.log_likelihood_history_[0]

    # 2. ARI cấp tài liệu > 0.95
    theta = model.doc_topic_distribution()
    pred_doc_labels = np.argmax(theta, axis=1)
    ari = adjusted_rand_score(doc_true_labels, pred_doc_labels)
    assert ari > 0.95, f"Expected ARI > 0.95 for sampler={sampler}, got {ari:.4f}"

    # Xác định ID chủ đề đã học tương ứng với cụm gốc 1
    cluster1_docs = pred_doc_labels[doc_true_labels == 1]
    recovered_topic_for_c1 = int(np.bincount(cluster1_docs).argmax())

    # 3. Suy luận văn bản mới chứa hoàn toàn vector OOV quanh tâm cụm 1
    assert model.topic_state is not None
    mu_before = model.topic_state.mu_k.copy()
    L_before = model.topic_state.L_psi.copy()

    oov_rng = np.random.default_rng(314)
    oov_doc = oov_rng.normal(loc=centers[1], scale=0.4, size=(15, 4))
    oov_theta = model.infer_document(oov_doc, n_iters=30, burn_in=10, seed=7)

    assert np.isclose(oov_theta.sum(), 1.0, atol=1e-10)
    assert float(oov_theta[recovered_topic_for_c1]) > 0.8

    # Đảm bảo G-LDA (fix) giữ nguyên tuyệt đối trạng thái topic_state
    assert np.array_equal(model.topic_state.mu_k, mu_before)
    assert np.array_equal(model.topic_state.L_psi, L_before)


# ----------------------------------------------------------------------
# Test 6: Tính nhất quán vi phân (Telescoping Identity) của log_likelihood()
# ----------------------------------------------------------------------
def test_log_likelihood_telescoping_identity() -> None:
    """Xác minh hiệu log_likelihood() đóng dạng khớp tuyệt đối hiệu log điều kiện Eq. (1).

    Input / Setup:
        Huấn luyện nhanh mô hình nhỏ (K=3, M=5), sau đó dịch chuyển thủ công 1 token (d, i)
        từ chủ đề k1 sang k2 != k1.

    Output / Kỳ vọng:
        (ll_after - ll_before) khớp với
        [log(n_{k2,d} + alpha_{k2}) + log_t(v | k2)] - [log(n_{k1,d} + alpha_{k1}) + log_t(v | k1)]
        trong ngưỡng atol=1e-10.
    """
    embeddings, docs_word_ids, _, _ = _make_synthetic_corpus(
        n_docs=12, words_per_doc=10, dim=5, seed=55
    )
    model = GaussianLDA(n_topics=3, embeddings=embeddings, sampler="cholesky", seed=11)
    model.fit(docs_word_ids, n_iters=5)

    assert model.topic_state is not None
    ts = model.topic_state
    d, i = 0, 0
    w = int(model._docs_word_ids[d][i])
    v = model.embeddings[w]
    k1 = int(model._assignments[d][i])
    k2 = (k1 + 1) % model.K

    ll_before = model.log_likelihood()

    # Rút token ra khỏi k1 để tính 2 mật độ điều kiện tại trạng thái z_{-(d,i)}
    model._n_kd[d, k1] -= 1
    ts.remove_vector(k1, v)

    log_cond_k1 = np.log(model._n_kd[d, k1] + model.alpha_vec[k1]) + log_multivariate_t(
        v, ts.mu_k[k1], ts.L_psi[k1], float(ts.kappa_k[k1]), float(ts.nu_k[k1])
    )
    log_cond_k2 = np.log(model._n_kd[d, k2] + model.alpha_vec[k2]) + log_multivariate_t(
        v, ts.mu_k[k2], ts.L_psi[k2], float(ts.kappa_k[k2]), float(ts.nu_k[k2])
    )

    # Gán token sang k2 và tính lại log_likelihood() đóng dạng
    model._assignments[d][i] = k2
    model._n_kd[d, k2] += 1
    ts.add_vector(k2, v)
    ll_after = model.log_likelihood()

    assert np.isclose(ll_after - ll_before, log_cond_k2 - log_cond_k1, atol=1e-10)


# ----------------------------------------------------------------------
# Test 7: Tương thích PyTorch Tensor & Trích xuất từ đại diện get_top_words()
# ----------------------------------------------------------------------
def test_torch_tensor_compatibility_and_top_words() -> None:
    """Kiểm chứng truyền trực tiếp torch.Tensor vào fit/infer_document/predict và get_top_words().

    Input / Setup:
        Chuyển bảng embedding sang torch.float32, tài liệu sang torch.int64; gắn từ vựng
        theo nhãn cụm 'c0_w*', 'c1_w*', 'c2_w*'.

    Output / Kỳ vọng:
        Chạy trơn tru không lỗi kiểu dữ liệu; 5 từ đứng đầu get_top_words của mỗi chủ đề
        đều thuộc cùng một cụm ngữ nghĩa gốc và xếp hạng điểm số giảm dần.
    """
    embeddings_np, docs_np, _, centers = _make_synthetic_corpus(
        n_docs=30, words_per_doc=18, dim=4, seed=71
    )
    vocab = [f"c{idx // 30}_w{idx % 30}" for idx in range(embeddings_np.shape[0])]

    embeddings_pt = torch.tensor(embeddings_np, dtype=torch.float32)
    docs_pt = [torch.tensor(doc, dtype=torch.int64) for doc in docs_np]

    model = GaussianLDA(
        n_topics=3,
        embeddings=embeddings_pt,
        mu0="mean",
        sampler="alias_cholesky",
        seed=7,
    )
    model.fit(docs_pt, n_iters=20)

    # Kiểm tra get_top_words cho cả 3 chủ đề
    top_prefixes = set()
    for k in range(3):
        top_words = model.get_top_words(k, vocab, top_n=5)
        assert len(top_words) == 5
        scores = [s for _, s in top_words]
        assert scores == sorted(scores, reverse=True)
        prefixes = {w.split("_")[0] for w, _ in top_words}
        assert len(prefixes) == 1
        top_prefixes.update(prefixes)
    assert top_prefixes == {"c0", "c1", "c2"}

    # Kiểm tra infer_document và predict nhận trực tiếp torch.Tensor (OOV 2D & vector đơn 1D)
    query_doc_pt = torch.tensor(
        np.tile(centers[2], (6, 1)), dtype=torch.float32
    )
    theta_pt = model.infer_document(query_doc_pt, n_iters=20, burn_in=5, seed=9)
    assert theta_pt.shape == (3,)
    assert np.isclose(theta_pt.sum(), 1.0, atol=1e-10)
    pred_single = model.predict(torch.tensor(centers[2], dtype=torch.float32), seed=9)
    assert pred_single == int(np.argmax(theta_pt))


# ----------------------------------------------------------------------
# Test 8: Chế độ học trực tuyến G-LDA (online) với partial_fit() & mở rộng OOV
# ----------------------------------------------------------------------
def test_online_partial_fit_with_oov_expansion() -> None:
    """Kiểm chứng partial_fit() qua nhiều mini-batch kèm mở rộng new_embeddings và retain_docs=False.

    Input / Setup:
        Batch 1 (word_ids trên từ vựng gốc), Batch 2 (nối thêm new_embeddings cho từ OOV mới),
        Batch 3 (truyền trực tiếp ma trận vector 2D với retain_docs=False).

    Output / Kỳ vọng:
        vocab_size và topic_state.N_k tăng chính xác sau mỗi đợt; last_batch_theta_
        phân tách đúng chủ đề với ARI > 0.90; retain_docs=False không tăng n_docs lưu trữ.
    """
    embeddings, docs_word_ids, doc_true_labels, centers = _make_synthetic_corpus(
        n_docs=36, words_per_doc=18, dim=4, seed=202
    )
    rng = np.random.default_rng(303)

    model = GaussianLDA(
        n_topics=3,
        embeddings=embeddings,
        sampler="alias_cholesky",
        seed=19,
    )

    # Batch 1: Khởi tạo bằng 18 tài liệu đầu
    model.partial_fit(docs_word_ids[:18], n_iters=20)
    assert model.is_fitted_
    assert model.vocab_size == embeddings.shape[0]
    assert model.get_state()["n_docs"] == 18

    # Batch 2: Mở rộng thêm 15 từ OOV mới quanh 3 tâm cụm + 18 tài liệu mới
    oov_embs = np.vstack(
        [rng.normal(loc=centers[c], scale=0.4, size=(5, 4)) for c in range(3)]
    )
    base_v = model.vocab_size
    batch2_docs: List[np.ndarray] = []
    batch2_labels = np.empty(18, dtype=np.int64)
    for idx in range(18):
        c = idx % 3
        batch2_labels[idx] = c
        old_part = docs_word_ids[18 + idx][:12]
        oov_start = base_v + c * 5
        oov_part = rng.integers(oov_start, oov_start + 5, size=6, dtype=np.int64)
        batch2_docs.append(np.concatenate([old_part, oov_part]))

    model.partial_fit(batch2_docs, n_iters=15, new_embeddings=oov_embs, retain_docs=True)
    assert model.vocab_size == base_v + 15
    assert model.get_state()["n_docs"] == 36
    assert model.last_batch_theta_ is not None
    ari_b2 = adjusted_rand_score(batch2_labels, np.argmax(model.last_batch_theta_, axis=1))
    assert ari_b2 > 0.90

    # Batch 3: Truyền trực tiếp danh sách ma trận vector 2D với retain_docs=False
    tokens_before = model.get_state()["total_tokens"]
    batch3_vecs = [
        rng.normal(loc=centers[c % 3], scale=0.4, size=(10, 4)) for c in range(9)
    ]
    batch3_labels = np.array([c % 3 for c in range(9)], dtype=np.int64)
    model.partial_fit(batch3_vecs, n_iters=15, retain_docs=False)

    # Bộ đếm tài liệu lưu giữ vẫn là 36, nhưng topic_state đã hấp thụ đủ 90 token mới
    assert model.get_state()["n_docs"] == 36
    assert model.get_state()["total_tokens"] == tokens_before + 90
    assert model.topic_state is not None
    assert int(model.topic_state.N_k.sum()) == tokens_before + 90
    assert model.last_batch_theta_ is not None
    ari_b3 = adjusted_rand_score(batch3_labels, np.argmax(model.last_batch_theta_, axis=1))
    assert ari_b3 > 0.90


# ----------------------------------------------------------------------
# Test 9: Tích hợp ClustererFactory, ClusterEventBus, tái lập seed & trường hợp biên
# ----------------------------------------------------------------------
def test_factory_event_bus_and_edge_cases() -> None:
    """Kiểm chứng Factory, EventBus, get_state(), tài liệu 1 từ / rỗng, và tính tái lập seed.

    Input / Setup:
        Khởi tạo 2 mô hình cùng seed=88 qua ClustererFactory.create('gaussian_lda' / 'glda'),
        gắn ClusterEventBus; truyền corpus có tài liệu dài đúng 1 từ (N_d=1 => K_d=0) và
        suy luận trên tài liệu rỗng (N_d=0).

    Output / Kỳ vọng:
        - Nhận đủ 8 sự kiện 'gibbs_iteration'.
        - Không phát sinh lỗi logsumexp([]) khi K_d == 0.
        - Tài liệu rỗng trả về phân bố tiên nghiệm chuẩn hóa.
        - Hai mô hình cùng seed cho kết quả khớp tuyệt đối từng bit.
    """
    rng = np.random.default_rng(17)
    embeddings = rng.normal(size=(12, 3))
    # Bao gồm tài liệu dài đúng 1 từ (gây K_d == 0 khi rút từ duy nhất)
    docs = [
        np.array([0], dtype=np.int64),
        np.array([1, 2, 3], dtype=np.int64),
        np.array([4], dtype=np.int64),
        np.array([5, 6, 7, 8], dtype=np.int64),
    ]

    bus = ClusterEventBus()
    observer = _RecordingObserver()
    bus.subscribe(observer)

    m1 = ClustererFactory.create(
        "gaussian_lda",
        n_topics=3,
        embeddings=embeddings,
        sampler="alias_cholesky",
        seed=88,
        event_bus=bus,
    )
    m2 = ClustererFactory.create(
        "glda",
        n_topics=3,
        embeddings=embeddings,
        sampler="alias_cholesky",
        seed=88,
    )
    assert isinstance(m1, GaussianLDA)
    assert isinstance(m2, GaussianLDA)

    m1.fit(docs, n_iters=8)
    m2.fit(docs, n_iters=8)

    # Kiểm chứng EventBus & get_state
    gibbs_events = [e for e in observer.events if e[0] == "gibbs_iteration"]
    assert len(gibbs_events) == 8
    state = m1.get_state()
    assert state["is_fitted"] is True
    assert state["n_docs"] == 4
    assert state["total_tokens"] == 9
    assert state["n_iters_run"] == 8
    assert sum(state["topic_counts"]) == 9

    # Kiểm chứng tái lập tuyệt đối khi cùng seed
    assert np.allclose(m1.log_likelihood_history_, m2.log_likelihood_history_, atol=0.0)
    assert np.array_equal(m1.doc_topic_distribution(), m2.doc_topic_distribution())
    for z1, z2 in zip(m1.assignments, m2.assignments):
        assert np.array_equal(z1, z2)

    # Kiểm chứng trường hợp biên tài liệu rỗng (N_d == 0) trả về prior
    empty_theta_1d = m1.infer_document(np.empty((0,), dtype=np.int64))
    empty_theta_2d = m1.infer_document(np.empty((0, 3), dtype=np.float64))
    expected_prior = m1.alpha_vec / m1.alpha_sum
    assert np.allclose(empty_theta_1d, expected_prior, atol=1e-12)
    assert np.allclose(empty_theta_2d, expected_prior, atol=1e-12)
