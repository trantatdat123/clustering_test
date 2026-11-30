"""Bộ kiểm thử nghiệm thu và benchmark hiệu năng cho thuật toán OGMC.

Bám sát Mục 8 trong `instructions/ogmc.md`, kiểm chứng đầy đủ:
- 5 Bất biến Đồ thị (Section 2.3) trên luồng dữ liệu dài có hợp nhất & xóa cụm liên tục.
- 10 kịch bản kiểm thử toán học, quy tắc Robust/Non-robust và các lỗi đã vá từ paper gốc.
- Các trường hợp biên (mô hình rỗng, chống NaN, `assign_noise`, `store_sample_indices=False`).
- Hàm benchmark tốc độ độc lập cho 50,000 vector 128 chiều (`python tests/test_ogmc.py --benchmark`).
"""

from __future__ import annotations

import argparse
import math
import time
from typing import Dict, List, Sequence, Tuple

import pytest
import torch

from clustering_test.clustering import (
    ClustererFactory,
    OGMC,
    bcubed_fmeasure,
    tune_ogmc_grid,
)


# ======================================================================
# Hàm phụ trợ sinh vector hình học & kiểm tra bất biến
# ======================================================================


def _unit_2d(angle_deg: float, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Sinh vector đơn vị 2D ứng với góc `angle_deg` (độ) trên đường tròn đơn vị.

    Tác dụng:
        Giúp kiểm soát chính xác khoảng cách Euclid `d = 2 * sin(|d_theta| / 2)` trong unit test.
    Input:
        angle_deg (float): Góc quay tính bằng độ.
        dtype (torch.dtype): Kiểu dữ liệu tensor.
    Output:
        torch.Tensor: Vector 1D shape `(2,)` có chuẩn L2 bằng 1.
    Logic:
        Đổi sang radian và trả về `[cos(rad), sin(rad)]`.
    """
    rad = math.radians(angle_deg)
    return torch.tensor([math.cos(rad), math.sin(rad)], dtype=dtype)


def _reference_bcubed_o_m2(
    true_labels: Sequence[int], pred_labels: Sequence[int]
) -> Tuple[float, float, float]:
    """Hàm tham chiếu tính BCubed theo định nghĩa từng cặp O(M^2) để đối chiếu độ chính xác.

    Tác dụng:
        Dùng làm chuẩn vàng (oracle) xác nhận hàm `bcubed_fmeasure` O(M) khớp tuyệt đối.
    Input:
        true_labels (Sequence[int]): Nhãn thực tế độ dài M.
        pred_labels (Sequence[int]): Nhãn dự đoán độ dài M.
    Output:
        Tuple[float, float, float]: `(precision, recall, f_measure)`.
    Logic:
        Với từng mẫu `i`, đếm số mẫu `j` cùng cụm dự đoán và số mẫu `j` cùng cụm thật
        để tính precision_i và recall_i, sau đó lấy trung bình trên toàn bộ M mẫu.
    """
    m = len(true_labels)
    if m == 0:
        return 0.0, 0.0, 0.0
    p_total = 0.0
    r_total = 0.0
    for i in range(m):
        gi, ci = true_labels[i], pred_labels[i]
        same_c = 0
        same_g = 0
        same_both = 0
        for j in range(m):
            if pred_labels[j] == ci:
                same_c += 1
            if true_labels[j] == gi:
                same_g += 1
            if pred_labels[j] == ci and true_labels[j] == gi:
                same_both += 1
        p_total += same_both / same_c
        r_total += same_both / same_g
    p = p_total / m
    r = r_total / m
    f = (2.0 * p * r / (p + r)) if (p + r) > 0.0 else 0.0
    return p, r, f


def _assert_graph_invariants(model: OGMC, tol: float = 1e-4) -> None:
    """Kiểm chứng đồng thời cả 5 Bất biến Đồ thị và tính toàn vẹn ánh xạ Swap-with-Last.

    Tác dụng:
        Đảm bảo trạng thái nội bộ của `OGMC` luôn hợp lệ tuyệt đối sau mọi chuỗi cập nhật.
    Input:
        model (OGMC): Đối tượng OGMC đang chạy.
        tol (float): Dung sai dấu phẩy động khi đối chiếu bình phương khoảng cách.
    Output:
        None (ném AssertionError nếu vi phạm bất kỳ bất biến nào).
    Logic:
        1. Kiểm tra ánh xạ 2 chiều `_id_to_row` <-> `_row_to_id` và chuẩn đơn vị của tâm cụm.
        2. Kiểm tra Bất biến 1: đồ thị `_adj` vô hướng đối xứng và không có khuyên tự nối.
        3. Kiểm tra Bất biến 2: không tồn tại cạnh nối giữa hai cụm non-robust.
        4. Kiểm tra Bất biến 3: bậc của non-robust <= 1 và bậc của robust <= nc_r.
        5. Kiểm tra Bất biến 4: mọi cạnh hiện có thỏa `d_sq <= thr_sc_sq` (robust-robust)
           hoặc `d_sq <= thr_wc_sq` (robust-non-robust) và khớp khoảng cách tâm thực tế.
        6. Kiểm tra Bất biến 5: nếu `store_sample_indices=True`, toàn bộ `sIdx` phân hoạch
           đúng tập `{0, 1, ..., t - 1}` không trùng lặp, không thiếu mẫu.
    """
    k = model.n_micro_clusters
    assert len(model._row_to_id) == k
    assert len(model._id_to_row) == k
    assert len(model._ns) == k
    assert len(model._adj) == k

    for row, cid in enumerate(model._row_to_id):
        assert model._id_to_row[cid] == row
        assert model._centroids_buf is not None
        norm = float(torch.linalg.norm(model._centroids_buf[row]).item())
        assert abs(norm - 1.0) <= 1e-4, f"Centroid của cụm {cid} không còn chuẩn đơn vị: {norm}"

    for u, nbrs in model._adj.items():
        u_rob = model._ns[u] >= model.ns_r
        # Bất biến 3: giới hạn bậc
        limit = model.nc_r if u_rob else 1
        assert len(nbrs) <= limit, f"Cụm {u} (robust={u_rob}) có bậc {len(nbrs)} > {limit}"

        for v, stored_d_sq in nbrs.items():
            # Bất biến 1: không khuyên & đối xứng
            assert u != v, f"Phát hiện cạnh khuyên tại cụm {u}"
            assert v in model._adj and u in model._adj[v], f"Cạnh ({u}, {v}) không đối xứng"
            assert abs(model._adj[v][u] - stored_d_sq) <= 1e-6

            v_rob = model._ns[v] >= model.ns_r
            # Bất biến 2: cấm cạnh non-robust <-> non-robust
            assert u_rob or v_rob, f"Phát hiện cạnh cấm giữa 2 cụm non-robust ({u}, {v})"

            # Bất biến 4: khoảng cách thực tế thỏa ngưỡng hiện hành
            actual_d_sq = model._pair_dist_sq(u, v)
            assert abs(actual_d_sq - stored_d_sq) <= tol, (
                f"Khoảng cách lưu ({stored_d_sq}) lệch thực tế ({actual_d_sq}) ở cạnh ({u}, {v})"
            )
            max_allowed = model.thr_sc_sq if (u_rob and v_rob) else model.thr_wc_sq
            assert actual_d_sq <= max_allowed + tol, (
                f"Cạnh ({u}, {v}) có d_sq={actual_d_sq} vượt ngưỡng {max_allowed}"
            )

    # Bất biến 5: bảo toàn phân hoạch mẫu
    assert sum(model._ns.values()) == model.t
    if model.store_sample_indices:
        all_sids: List[int] = []
        for group in model.get_identities():
            all_sids.extend(group)
        assert sorted(all_sids) == list(range(model.t))


# ======================================================================
# Nhóm 1: 10 bài Kiểm thử Nghiệm thu Bắt buộc (Section 8)
# ======================================================================


def test_spherical_centroid_and_distance_exactness() -> None:
    """Test #1: Kiểm chứng độ chính xác đại số Eq. 8, Eq. 9 và chống NaN khi vector suy biến.

    Input:
        Các vector đơn vị 2D tính tay (Cluster 1 robust tại ~6 độ, Cluster 2 non-robust tại
        [0.8, 0.6], mẫu S_5 tại 30 độ); thêm cặp vector trùng nhau và cặp vector đối tâm.
    Output:
        Tâm cụm chuẩn hóa và khoảng cách cạnh khớp công thức tính tay trong sai số < 1e-6,
        không phát sinh NaN.
    Logic:
        1. Nạp 3 mẫu gần nhau tạo Cluster 1 robust, kiểm tra C*_1 == SC_1 / ||SC_1||_2.
        2. Nạp [0.8, 0.6] tạo Cluster 2 nối yếu vào Cluster 1, sau đó nạp S_5 = [cos30, sin30]
           hợp nhất vào Cluster 2 và đối chiếu tâm mới + khoảng cách cạnh trong Stage 2.
        3. Kiểm tra hai vector trùng hệt và hai vector đối tâm (`thr_f=2.0`) đều hữu hạn, không NaN.
    """
    model = OGMC(
        dim=2,
        thr_sc=0.25,
        thr_f=0.30,
        thr_wc=0.65,
        ns_r=3,
        nc_r=2,
        dtype=torch.float64,
    )
    c1_samples = [_unit_2d(0.0, torch.float64), _unit_2d(6.0, torch.float64), _unit_2d(12.0, torch.float64)]
    for s in c1_samples:
        model.update(s)

    expected_sc1 = sum(c1_samples)
    expected_c1 = expected_sc1 / torch.linalg.norm(expected_sc1)

    cids, cents, counts, _ = model.get_micro_clusters()
    assert cids == [0] and counts == [3] and cents is not None
    assert torch.allclose(cents[0], expected_c1, atol=1e-6)

    v4 = torch.tensor([0.8, 0.6], dtype=torch.float64)
    model.update(v4)
    assert model.n_micro_clusters == 2
    assert model.n_connections == 1

    s5 = _unit_2d(30.0, torch.float64)
    model.update(s5)

    expected_sc2 = v4 + s5
    expected_c2 = expected_sc2 / torch.linalg.norm(expected_sc2)
    expected_dist = math.sqrt(max(0.0, 2.0 * (1.0 - float(torch.dot(expected_c1, expected_c2).item()))))

    cids, cents, counts, euclid_adj = model.get_micro_clusters()
    assert len(cids) == 2 and cents is not None
    row_c2 = cids.index(1)
    assert counts[row_c2] == 2
    assert torch.allclose(cents[row_c2], expected_c2, atol=1e-6)
    assert abs(euclid_adj[0][1] - expected_dist) < 1e-6
    _assert_graph_invariants(model)

    # Kiểm tra vector trùng nhau (float32) & vector đối tâm triệt tiêu SC == 0 không sinh NaN
    edge_model = OGMC(dim=2, thr_sc=1.0, thr_f=2.0, thr_wc=2.0, ns_r=3, nc_r=2, dtype=torch.float32)
    edge_model.update(torch.tensor([1.0, 0.0]))
    edge_model.update(torch.tensor([1.0, 0.0]))
    edge_model.update(torch.tensor([-1.0, 0.0]))
    edge_model.update(torch.tensor([-1.0, 0.0]))  # SC trở về [0, 0]
    _, e_cents, _, _ = edge_model.get_micro_clusters()
    assert e_cents is not None and bool(torch.isfinite(e_cents).all().item())
    assert abs(float(torch.linalg.norm(e_cents[0]).item()) - 1.0) < 1e-5


def test_two_robust_clusters_never_fuse_but_strongly_connect() -> None:
    """Test #2: Hai cụm Robust tuyệt đối không bao giờ hợp nhất (Rule 2) nhưng nối mạnh qua thr_sc.

    Input:
        Cụm A robust ở 0 độ (3 mẫu), Cụm B robust ở 19 độ (3 mẫu), sau đó thêm 5 mẫu ở 10 độ
        kéo tâm Cụm B tiến vào gần Cụm A dưới cả `thr_sc` và `thr_f`.
    Output:
        `n_micro_clusters == 2` (không hợp nhất), `n_connections == 1`, `n_clusters == 1` (11 mẫu).
    Logic:
        Kiểm chứng khi hai tâm đều robust ở khoảng cách d <= thr_sc < thr_f, nhánh phải Stage 2
        không gọi `_fuse_clusters` mà thiết lập cạnh nối mạnh.
    """
    model = OGMC(dim=2, thr_sc=0.25, thr_f=0.30, thr_wc=0.50, ns_r=3, nc_r=5)
    for _ in range(3):
        model.update(_unit_2d(0.0))
    for _ in range(3):
        model.update(_unit_2d(19.0))

    assert model.n_micro_clusters == 2
    assert model.n_connections == 0

    # Kéo tâm Cụm B từ 19 độ tiến về ~13.4 độ (d tới A ~ 0.233 <= thr_sc=0.25 < thr_f=0.30)
    for _ in range(5):
        model.update(_unit_2d(10.0))

    assert model.n_micro_clusters == 2
    assert model.n_connections == 1
    assert model.n_clusters == 1
    identities = model.get_identities()
    assert len(identities) == 1 and len(identities[0]) == 11
    _assert_graph_invariants(model)


def test_non_robust_outlier_protection() -> None:
    """Test #3: Bảo vệ chống chuỗi nhiễu Non-robust (Rule 1, Fig. 4).

    Input:
        (a) Hai cụm non-robust cách nhau trong (thr_f, thr_wc].
        (b) Một cụm non-robust đặt giữa hai cụm robust đều trong bán kính thr_wc.
    Output:
        (a) Không có cạnh nào được tạo (`n_connections == 0`).
        (b) Cụm non-robust chỉ giữ đúng 1 kết nối tới cụm robust gần hơn, kể cả sau khi
            cụm robust xa hơn được cập nhật kích hoạt Stage 2.
    Logic:
        Kiểm tra trực tiếp bậc của cụm non-robust và ID hàng xóm duy nhất của nó.
    """
    # Phần (a): Hai cụm non-robust không được nối nhau
    m1 = OGMC(dim=2, thr_sc=0.25, thr_f=0.30, thr_wc=0.60, ns_r=4, nc_r=5)
    m1.update(_unit_2d(0.0))
    m1.update(_unit_2d(25.0))  # d ~ 0.433 in (0.30, 0.60]
    assert m1.n_micro_clusters == 2
    assert m1.n_connections == 0
    assert m1.n_clusters == 2
    _assert_graph_invariants(m1)

    # Phần (b): Non-robust ở giữa 2 cụm robust chỉ nối đúng 1 cụm gần nhất
    m2 = OGMC(dim=2, thr_sc=0.20, thr_f=0.25, thr_wc=0.60, ns_r=3, nc_r=5)
    for _ in range(3):
        m2.update(_unit_2d(0.0))   # Robust cid=0
    for _ in range(3):
        m2.update(_unit_2d(40.0))  # Robust cid=1 (d(0, 40) ~ 0.684 > 0.60)
    outlier_cid = m2.update(_unit_2d(18.0))  # d tới cid=0 là 0.313 < d tới cid=1 là 0.382

    assert list(m2._adj[outlier_cid].keys()) == [0]

    # Cập nhật cụm robust xa hơn (cid=1) kích hoạt Stage 2: cid=1 thấy outlier trong thr_wc,
    # nhưng CheckConnections phải cắt cạnh yếu hơn và giữ nguyên kết nối tới cid=0
    m2.update(_unit_2d(40.0))
    assert list(m2._adj[outlier_cid].keys()) == [0]
    assert m2.n_clusters == 2
    _assert_graph_invariants(m2)


def test_stage2_order_independence_recovery() -> None:
    """Test #4: Stage 2 (Reclustering) khắc phục sự phụ thuộc thứ tự dữ liệu đến (Fig. 1).

    Input:
        Ngoại lai x_out (25 độ) đến TRƯỚC khi cụm chính (0 độ) hình thành; sau đó 3 mẫu
        cụm chính mới lần lượt đi vào.
    Output:
        Khi mẫu thứ 3 giúp cụm chính đạt `ns_r = 3`, Stage 2 tự động quay lại tạo kết nối yếu
        tới x_out và gom toàn bộ 4 mẫu thành 1 danh tính duy nhất.
    Logic:
        Kiểm tra trạng thái trung gian (trước và ngay sau mẫu thứ 3 của cụm chính).
    """
    model = OGMC(dim=2, thr_sc=0.25, thr_f=0.30, thr_wc=0.55, ns_r=3, nc_r=5)
    model.update(_unit_2d(25.0))  # Ngoại lai đến trước
    model.update(_unit_2d(0.0))
    model.update(_unit_2d(0.0))

    # Cụm chính mới có 2 mẫu (< ns_r=3) -> chưa thể nối với ngoại lai
    assert model.n_connections == 0
    assert model.n_clusters == 2

    # Mẫu thứ 3 đưa cụm chính lên Robust -> Stage 2 tự động bắt lại ngoại lai
    model.update(_unit_2d(0.0))
    assert model.n_micro_clusters == 2
    assert model.n_connections == 1
    assert model.n_clusters == 1
    assert model.get_identities() == [[0, 1, 2, 3]]
    _assert_graph_invariants(model)


def test_fig7_premature_exit_bug_fixed() -> None:
    """Test #5: Khẳng định lỗi thoát vòng lặp sớm của lưu đồ Fig. 7 đã được vá triệt để.

    Input:
        `nr_far` (non-robust ở -26 độ, d=0.450 <= thr_wc=0.60) đến trước;
        `r_mid` (robust ở +20 độ, d=0.347 thuộc (thr_sc=0.20, thr_wc=0.60));
        sau đó cụm `u` (ở 0 độ) nhận đủ 3 mẫu thành robust kích hoạt Stage 2.
    Output:
        Stage 2 bỏ qua `r_mid` (robust nhưng d > thr_sc) mà KHÔNG thoát vòng lặp sớm,
        tiếp tục xét và nối thành công `u` <-> `nr_far`.
    Logic:
        Kiểm tra sau khi `u` thành robust: `nr_far` nằm trong `_adj[u]` và `r_mid` không nằm.
    """
    model = OGMC(dim=2, thr_sc=0.20, thr_f=0.25, thr_wc=0.60, ns_r=3, nc_r=5)
    nr_far = model.update(_unit_2d(-26.0))  # Non-robust ở -26 độ
    r_mid = -1
    for _ in range(3):
        r_mid = model.update(_unit_2d(20.0))  # Robust ở +20 độ (cách -26 độ là 0.781 > 0.60)

    assert model.n_connections == 0

    u_cid = -1
    for _ in range(3):
        u_cid = model.update(_unit_2d(0.0))  # Robust ở 0 độ -> d(u, r_mid)=0.347 < d(u, nr_far)=0.450

    assert nr_far in model._adj[u_cid]
    assert r_mid not in model._adj[u_cid]
    assert model.n_clusters == 2  # {u, nr_far} và {r_mid}
    _assert_graph_invariants(model)


def test_fusion_connection_inheritance_and_revalidation() -> None:
    """Test #6: Kế thừa kết nối khi hợp nhất (`Fuse`) và thẩm định lại theo tâm mới.

    Input:
        Hai kịch bản cụm A (robust) đang nối mạnh với cụm B (robust), rồi cụm C (non-robust)
        nhận thêm mẫu và hợp nhất với B trong Stage 2:
        - Kịch bản A (B nặng 8 mẫu): tâm mới vẫn trong `thr_sc` với A -> giữ kết nối tới A.
        - Kịch bản B (B nhẹ 3 mẫu): tâm mới bị kéo lệch vượt `thr_sc` với A -> tự gỡ kết nối.
    Output:
        Kịch bản A có `n_connections == 1` (`n_clusters == 1`);
        Kịch bản B có `n_connections == 0` (`n_clusters == 2`).
    Logic:
        Kiểm chứng `_fuse_clusters` kế thừa tập `_adj[m_id]` sang `u_id` và `_check_connections`
        giữ/gỡ cạnh đúng theo khoảng cách sau hợp nhất.
    """
    # Kịch bản A: Tâm hợp nhất vẫn nằm trong thr_sc = 0.25 so với A -> GIỮ kết nối
    m_keep = OGMC(dim=2, thr_sc=0.25, thr_f=0.30, thr_wc=0.50, ns_r=3, nc_r=5)
    for _ in range(3):
        m_keep.update(_unit_2d(0.0))   # Cụm A (0 độ)
    for _ in range(3):
        m_keep.update(_unit_2d(19.0))  # Cụm B ban đầu (19 độ, > thr_f)
    for _ in range(10):
        m_keep.update(_unit_2d(10.0))  # Kéo Cụm B nặng về ~12.1 độ -> nối mạnh với A (d ~ 0.211 <= 0.25)
    assert m_keep.n_micro_clusters == 2 and m_keep.n_connections == 1

    # Tạo Cụm C non-robust tại 31 độ (d tới B ~ 0.328 > 0.30), rồi thêm 1 điểm 26 độ kéo C
    # về 28.5 độ (d tới B ~ 0.285 <= 0.30) -> C hợp nhất với B trong Stage 2
    m_keep.update(_unit_2d(31.0))
    m_keep.update(_unit_2d(26.0))
    assert m_keep.n_micro_clusters == 2
    assert m_keep.n_connections == 1
    assert m_keep.n_clusters == 1
    _assert_graph_invariants(m_keep)

    # Kịch bản B: Cụm B nhẹ (3 mẫu ở 12.5 độ), C (2 mẫu quanh 28 độ) hợp nhất kéo tâm B
    # lệch ra ~18.7 độ (d tới A ~ 0.325 > thr_sc = 0.25) -> GỠ kết nối
    m_drop = OGMC(dim=2, thr_sc=0.25, thr_f=0.30, thr_wc=0.50, ns_r=3, nc_r=5)
    for _ in range(3):
        m_drop.update(_unit_2d(0.0))   # Cụm A (0 độ)
    for _ in range(3):
        m_drop.update(_unit_2d(19.0))  # Cụm B ban đầu (19 độ)
    for _ in range(2):
        m_drop.update(_unit_2d(10.0))  # B có 5 mẫu tại ~15.4 độ? Chỉnh để d <= 0.25 trước khi hợp nhất:
    m_drop.update(_unit_2d(10.0))
    m_drop.update(_unit_2d(10.0))      # B có 7 mẫu tại ~13.86 độ -> d(A, B) ~ 0.241 <= 0.25
    assert m_drop.n_micro_clusters == 2 and m_drop.n_connections == 1

    # C gồm 2 mẫu gần 30 độ: tâm hợp nhất của B(7 mẫu @13.86) + C(2 mẫu @29.5) -> ~17.3 độ (d ~ 0.301 > 0.25)
    m_drop.update(_unit_2d(32.0))
    m_drop.update(_unit_2d(27.0))
    assert m_drop.n_micro_clusters == 2
    assert m_drop.n_connections == 0
    assert m_drop.n_clusters == 2
    _assert_graph_invariants(m_drop)


def test_degree_cap_prunes_weakest_edges_symmetrically() -> None:
    """Test #7: Cắt tỉa đúng các cạnh yếu nhất (khoảng cách lớn nhất) khi vượt `nc_r` (Rule 3).

    Input:
        1 cụm robust tâm `[1, 0, ..., 0]` trong R^7 (`nc_r = 3`) và 6 cụm non-robust đặt theo
        6 trục trực giao ở 6 khoảng cách khác nhau trong `(thr_f, thr_wc]`.
    Output:
        Cụm tâm giữ đúng 3 kết nối có khoảng cách NHỎ nhất, 3 cạnh xa hơn bị xóa đối xứng.
    Logic:
        Tính tọa độ trực giao theo góc `theta_k` sao cho khoảng cách tới tâm là `2*sin(theta_k/2)`
        và khoảng cách giữa các ngoại lai đều `> thr_f`.
    """
    model = OGMC(dim=7, thr_sc=0.25, thr_f=0.30, thr_wc=0.80, ns_r=3, nc_r=3)
    center = torch.zeros(7)
    center[0] = 1.0
    for _ in range(3):
        model.update(center)

    # 6 ngoại lai theo các chiều 1..6 với góc tăng dần (trộn thứ tự đẩy vào)
    angles = [36.0, 22.0, 40.0, 26.0, 32.0, 24.0]
    cid_to_angle: Dict[int, float] = {}
    for axis_idx, deg in enumerate(angles, start=1):
        vec = torch.zeros(7)
        rad = math.radians(deg)
        vec[0] = math.cos(rad)
        vec[axis_idx] = math.sin(rad)
        cid = model.update(vec)
        cid_to_angle[cid] = deg

    kept_nbrs = set(model._adj[0].keys())
    expected_top3 = {
        cid for cid, deg in sorted(cid_to_angle.items(), key=lambda kv: kv[1])[:3]
    }
    assert len(kept_nbrs) == 3
    assert kept_nbrs == expected_top3
    assert model.n_connections == 3
    _assert_graph_invariants(model)


def test_swap_with_last_id_integrity_and_graph_invariants() -> None:
    """Test #8: Tính toàn vẹn Swap-with-Last và 5 Bất biến Đồ thị trên luồng 1,500 mẫu.

    Input:
        1,500 vector ngẫu nhiên trên S^15 với `initial_capacity=8` để ép resize nhiều lần
        và kích hoạt hàng trăm lượt tạo cụm, kết nối và hợp nhất xóa cụm xen kẽ.
    Output:
        Mọi lần kiểm tra mỗi 50 bước đều thỏa cả 5 bất biến; số cụm đã tạo `_next_id` lớn hơn
        hẳn số cụm còn sống (xác nhận có rất nhiều phép Swap-with-Last).
    Logic:
        Chạy vòng lặp 1,500 bước, gọi `_assert_graph_invariants(model)` định kỳ và sau bước cuối.
    """
    gen = torch.Generator().manual_seed(123)
    X = torch.randn((1500, 16), generator=gen)
    model = OGMC(
        dim=16,
        thr_sc=0.85,
        thr_f=0.95,
        thr_wc=1.15,
        ns_r=3,
        nc_r=4,
        initial_capacity=8,
    )

    for i in range(X.shape[0]):
        model.update(X[i])
        if (i + 1) % 50 == 0:
            _assert_graph_invariants(model)

    _assert_graph_invariants(model)
    assert model._next_id > model.n_micro_clusters
    assert model._capacity >= model.n_micro_clusters


def test_deep_chain_no_recursion_error() -> None:
    """Test #9: Chuỗi 2,500 cụm nối tiếp (vượt giới hạn đệ quy Python 1000) không gây RecursionError.

    Input:
        2,500 cụm robust trên cung tròn bước góc 0.001 rad (mỗi cụm 2 mẫu giống nhau,
        khoảng cách liên tiếp ~0.001 thuộc `(thr_f=0.0005, thr_sc=0.0015]`).
    Output:
        Hình thành đúng 2,500 cụm vi mô nối thành 1 chuỗi dài 2,499 cạnh; `recluster()` và
        `get_identities()` trả về đúng 1 danh tính chứa đủ 5,000 mẫu không ném `RecursionError`.
    Logic:
        Kiểm chứng giải thành phần liên thông BFS lặp hoạt động ổn định với độ sâu > 2000.
    """
    n_chain = 2500
    model = OGMC(
        dim=2,
        thr_f=0.0005,
        thr_sc=0.0015,
        thr_wc=0.0020,
        ns_r=2,
        nc_r=2,
        dtype=torch.float64,
        initial_capacity=64,
    )
    angles = torch.arange(n_chain, dtype=torch.float64) * 0.001
    vecs = torch.stack([torch.cos(angles), torch.sin(angles)], dim=1)
    # Lặp mỗi điểm 2 lần liên tiếp để mỗi vị trí tạo thành 1 cụm robust
    stream = vecs.repeat_interleave(2, dim=0)
    model.update_batch(stream)

    assert model.n_micro_clusters == n_chain
    assert model.n_connections == n_chain - 1

    comps = model.recluster()
    assert len(comps) == 1 and len(comps[0]) == n_chain

    identities = model.get_identities()
    assert len(identities) == 1 and len(identities[0]) == 2 * n_chain


def test_bcubed_fmeasure_and_multi_modal_identity_clustering() -> None:
    """Test #10: Độ chính xác BCubed O(M), phân cụm đa phương thức 20 danh tính và `tune_ogmc_grid`.

    Input:
        (a) Tập nhãn thử nghiệm chồng lấp có nhiễu để đối chiếu `bcubed_fmeasure` vs O(M^2).
        (b) Dữ liệu tổng hợp trên S^31 gồm 20 danh tính (mỗi danh tính gồm 2 sub-modes riêng biệt
            + 2 mẫu nhiễu rìa), xáo trộn ngẫu nhiên.
        (c) Tập nhỏ 6 danh tính để kiểm thử `tune_ogmc_grid`.
    Output:
        (a) `bcubed_fmeasure` khớp oracle O(M^2) trong sai số < 1e-12.
        (b) `OGMC` đạt BCubed F-Measure >= 0.95 và `predict_batch` đạt accuracy >= 95%.
        (c) `tune_ogmc_grid` trả về bộ ngưỡng hợp lệ (`thr_sc < thr_f < thr_wc`) với F >= 0.95.
    Logic:
        Sinh các trực chuẩn trên S^31 để 20 danh tính tách biệt rõ, mỗi danh tính có 2 tâm con
        cách nhau ~0.40 (mô phỏng có kính / không kính) + 2 ngoại lai ở khoảng cách ~0.55.
    """
    # Phần (a): Đối chiếu BCubed O(M) vs O(M^2)
    y_true_toy = [0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 4]
    y_pred_toy = [10, 10, 10, 11, 11, 11, 12, 12, 12, 12, 13, 14, 14]
    p_fast, r_fast, f_fast = bcubed_fmeasure(y_true_toy, y_pred_toy)
    p_ref, r_ref, f_ref = _reference_bcubed_o_m2(y_true_toy, y_pred_toy)
    assert abs(p_fast - p_ref) < 1e-12
    assert abs(r_fast - r_ref) < 1e-12
    assert abs(f_fast - f_ref) < 1e-12
    assert bcubed_fmeasure([], []) == (0.0, 0.0, 0.0)

    # Phần (b): 20 danh tính đa phương thức trên S^31 (mỗi danh tính = 2 cụm con + 2 ngoại lai rìa)
    gen = torch.Generator().manual_seed(2025)
    dim = 32
    n_ids = 20
    # Lấy 20 hướng cơ sở trực giao nhau nhờ phân rã QR
    q_mat, _ = torch.linalg.qr(torch.randn((dim, dim), generator=gen))
    base_dirs = q_mat[:, :n_ids].T        # (20, 32)
    aux_dirs = q_mat[:, n_ids : n_ids + 12].T

    samples_list: List[torch.Tensor] = []
    labels_list: List[int] = []
    for pid in range(n_ids):
        b = base_dirs[pid]
        orth = aux_dirs[pid % aux_dirs.shape[0]]
        # Hai chế độ phụ cách nhau góc 20 độ (d ~ 0.347 <= thr_sc = 0.42)
        mode1 = b
        mode2 = math.cos(math.radians(20.0)) * b + math.sin(math.radians(20.0)) * orth
        # Ngoại lai rìa tại -29 độ: d ~ 0.501 > thr_f (0.46) nên không làm lệch tâm mode1,
        # và d <= 0.667 <= thr_wc (0.72) nên luôn được nối yếu vào cụm chính
        outlier_dir = math.cos(math.radians(29.0)) * b - math.sin(math.radians(29.0)) * orth

        for mode in (mode1, mode2):
            pts = mode.unsqueeze(0) + 0.025 * torch.randn((8, dim), generator=gen)
            samples_list.append(pts)
            labels_list.extend([pid] * 8)

        out_pts = outlier_dir.unsqueeze(0) + 0.015 * torch.randn((2, dim), generator=gen)
        samples_list.append(out_pts)
        labels_list.extend([pid] * 2)

    X_all = torch.cat(samples_list, dim=0)
    y_all = torch.tensor(labels_list, dtype=torch.long)
    perm = torch.randperm(X_all.shape[0], generator=gen)
    X_shuf = X_all[perm]
    y_shuf = y_all[perm]

    model = OGMC(dim=dim, thr_sc=0.42, thr_f=0.46, thr_wc=0.72, ns_r=4, nc_r=6)
    model.update_batch(X_shuf)
    pred_train = model.get_sample_labels()
    _, _, f_score = bcubed_fmeasure(y_shuf, pred_train)
    assert f_score >= 0.95, f"BCubed F-Measure đa phương thức quá thấp: {f_score:.4f}"

    # Kiểm tra predict_batch khớp nhãn theo ánh xạ tốt nhất >= 95%
    pred_batch = model.predict_batch(X_shuf, chunk_size=64)
    _, _, f_pred = bcubed_fmeasure(y_shuf, pred_batch)
    assert f_pred >= 0.95, f"predict_batch BCubed F quá thấp: {f_pred:.4f}"
    _assert_graph_invariants(model)

    # Phần (c): Sanity check cho tune_ogmc_grid trên tập con 6 danh tính
    sub_mask = y_shuf < 6
    tuned = tune_ogmc_grid(
        X_shuf[sub_mask],
        y_shuf[sub_mask],
        thr_range=(0.3, 0.8),
        init_step=0.1,
        n_rounds=2,
        ns_r_grid=(3, 4),
        nc_r_grid=(5,),
    )
    assert 0.0 <= tuned["thr_sc"] < tuned["thr_f"] < tuned["thr_wc"] <= 2.0
    assert tuned["best_fmeasure"] >= 0.95


# ======================================================================
# Kiểm thử bổ sung cho các trường hợp biên & xác thực đầu vào
# ======================================================================


def test_edge_cases_validation_and_noise_prediction() -> None:
    """Kiểm thử mô hình rỗng, xác thực siêu tham số (chặn ngược dấu trang 7), `assign_noise` và `store_sample_indices=False`.

    Input:
        Các cấu hình sai (thr_wc < thr_f, ngưỡng > 2.0, ns_r < 1), mô hình rỗng, và mô hình
        bật `assign_noise=True` / `store_sample_indices=False`.
    Output:
        Ném đúng ngoại lệ mong đợi; mô hình rỗng trả `-1` / `[]`; điểm xa vượt `thr_wc` nhận `-1`.
    Logic:
        Kiểm tra toàn diện các nhánh phòng vệ và API phụ trợ của `OGMC`.
    """
    # Chặn bất đẳng thức ngược của paper trang 7 (thr_wc < thr_f)
    with pytest.raises(ValueError):
        OGMC(thr_f=1.0, thr_wc=0.9, thr_sc=0.8)
    with pytest.raises(ValueError):
        OGMC(thr_f=2.1, thr_wc=2.2, thr_sc=1.0)
    with pytest.raises(ValueError):
        OGMC(ns_r=0)
    with pytest.raises(ValueError):
        OGMC(nc_r=0)

    # Mô hình rỗng
    empty = OGMC(dim=4, thr_sc=0.4, thr_f=0.5, thr_wc=0.7, assign_noise=True)
    assert empty.recluster() == []
    assert empty.get_identities() == []
    assert empty.predict_one(torch.tensor([1.0, 0.0, 0.0, 0.0])) == -1
    empty_batch = empty.predict_batch(torch.randn(5, 4))
    assert torch.equal(empty_batch, torch.full((5,), -1, dtype=torch.long))
    assert empty.n_clusters == 0

    # `assign_noise=True` trả -1 cho điểm đối tâm cách xa > thr_wc
    empty.update(torch.tensor([1.0, 0.0, 0.0, 0.0]))
    assert empty.predict_one(torch.tensor([1.0, 0.0, 0.0, 0.0])) == 0
    assert empty.predict_one(torch.tensor([-1.0, 0.0, 0.0, 0.0])) == -1

    # Chế độ tiết kiệm RAM không lưu `sIdx`
    stream_only = OGMC(dim=4, store_sample_indices=False)
    stream_only.update(torch.tensor([1.0, 0.0, 0.0, 0.0]))
    assert stream_only.n_clusters == 1
    with pytest.raises(RuntimeError):
        stream_only.get_identities()

    # Factory registration
    available = ClustererFactory.available()
    assert "ogmc" in available and "ogmm" in available


# ======================================================================
# Nhóm 2: Benchmark Hiệu năng Độc lập (50,000 vector 128 chiều)
# ======================================================================


def run_speed_benchmark(
    n_samples: int = 50_000,
    dim: int = 128,
    n_identities: int = 500,
    device: str = "cpu",
) -> Dict[str, float]:
    """Chạy benchmark thông lượng trực tuyến trên tập dữ liệu quy mô lớn (Section 8 - Nhóm 2).

    Tác dụng:
        Đo thông lượng (`samples/sec`), độ trễ trung bình (`ms/sample`), số cụm vi mô K,
        số cạnh kết nối và BCubed F-Measure trên 50,000 vector chuẩn hóa 128 chiều.
    Input:
        n_samples (int): Tổng số mẫu trong luồng (mặc định 50,000).
        dim (int): Số chiều vector đặc trưng (mặc định 128).
        n_identities (int): Số danh tính thật (mặc định 500).
        device (str): Thiết bị chạy (`"cpu"` hoặc `"cuda"`).
    Output:
        Dict[str, float]: Từ điển các chỉ số đo hiệu năng và chất lượng.
    Logic:
        1. Sinh `n_identities` tâm chuẩn hóa trong R^dim và phân bổ đều `n_samples` điểm
           có nhiễu Gaussian nhỏ quanh các tâm, sau đó xáo trộn ngẫu nhiên.
        2. Đo thời gian gọi `model.update_batch(X)` + `model.get_sample_labels()`.
        3. Tính thông lượng, độ trễ và BCubed F-Measure rồi in báo cáo.
    """
    gen = torch.Generator().manual_seed(42)
    centers = torch.randn((n_identities, dim), generator=gen)
    centers = centers / torch.linalg.norm(centers, dim=1, keepdim=True)

    y_true = torch.arange(n_samples) % n_identities
    noise = 0.045 * torch.randn((n_samples, dim), generator=gen)
    X = centers[y_true] + noise
    X = X / torch.linalg.norm(X, dim=1, keepdim=True)

    perm = torch.randperm(n_samples, generator=gen)
    X = X[perm]
    y_true = y_true[perm]

    model = OGMC(
        dim=dim,
        thr_sc=0.72,
        thr_f=0.78,
        thr_wc=0.92,
        ns_r=5,
        nc_r=10,
        normalize_inputs=False,
        validate_input=False,
        initial_capacity=1024,
        device=device,
    )

    t0 = time.perf_counter()
    model.update_batch(X)
    t_stream = time.perf_counter() - t0

    t1 = time.perf_counter()
    pred_labels = model.get_sample_labels()
    t_extract = time.perf_counter() - t1

    prec, rec, f_meas = bcubed_fmeasure(y_true, pred_labels)
    throughput = n_samples / max(t_stream, 1e-9)
    ms_per_sample = (t_stream * 1000.0) / n_samples

    stats = {
        "n_samples": float(n_samples),
        "dim": float(dim),
        "stream_sec": t_stream,
        "extract_ms": t_extract * 1000.0,
        "samples_per_sec": throughput,
        "ms_per_sample": ms_per_sample,
        "n_micro_clusters": float(model.n_micro_clusters),
        "n_connections": float(model.n_connections),
        "n_identities_pred": float(model.n_clusters),
        "bcubed_precision": prec,
        "bcubed_recall": rec,
        "bcubed_fmeasure": f_meas,
    }
    print(
        f"[OGMC Benchmark | {device.upper()}] "
        f"{n_samples:,} samples ({dim}D, {n_identities} IDs) -> "
        f"{throughput:,.1f} samples/sec ({ms_per_sample:.3f} ms/sample) | "
        f"extract={t_extract * 1000.0:.2f} ms | "
        f"K={model.n_micro_clusters}, edges={model.n_connections}, "
        f"IDs={model.n_clusters} | BCubed F={f_meas:.4f} (P={prec:.4f}, R={rec:.4f})"
    )
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="OGMC unit test & speed benchmark runner.")
    parser.add_argument("--benchmark", action="store_true", help="Chạy benchmark 50K x 128D.")
    parser.add_argument("--device", type=str, default="cpu", help="Thiết bị chạy (cpu/cuda).")
    args = parser.parse_args()
    if args.benchmark:
        run_speed_benchmark(device=args.device)
    else:
        raise SystemExit(pytest.main([__file__, "-v"]))
