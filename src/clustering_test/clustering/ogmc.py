"""Online Gaussian Mixture-based Clustering (OGMC) bằng PyTorch thuần.

Triển khai bám sát bài báo:
    David Montero, Naiara Aginako, Basilio Sierra, Marcos Nieto (2021),
    "Efficient Large-Scale Face Clustering Using an Online Mixture of Gaussians"
    (arXiv:2103.17272v1)

và bản đặc tả tối ưu `instructions/ogmc.md`, bao gồm:
- BLAS GEMV (`torch.mv`) + so sánh ngưỡng bình phương (không gọi `sqrt` trên K cụm).
- Giảm thiểu đồng bộ CPU/GPU bằng tìm `min` và lọc ứng viên ngay trên `device`.
- Bộ đệm kép liên tục (`_centroids_buf`, `_sc_buf`) với Swap-with-Last O(1).
- Hiệu đính 5 lỗi chế bản/lưu đồ từ paper gốc (ngược dấu ngưỡng trang 7, thiếu
  kiểm tra `m_rob` ở nhánh `thr_sc`, lỗi thoát sớm Fig. 7, kế thừa cạnh khi
  hợp nhất, và bảo vệ suy biến chuẩn vector 0).
- Giải thành phần liên thông lười bằng BFS lặp không đệ quy + BCubed O(M).
"""

from __future__ import annotations

from collections import defaultdict, deque
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch

from .base import BaseClusterer, ClustererFactory, ClusterEventBus

_NORM_EPS: float = 1e-12
_LabelSeq = Union[Sequence[int], torch.Tensor]


# ======================================================================
# Các hàm tiện ích đánh giá & tinh chỉnh cấp module (Section 4.8)
# ======================================================================


def _to_1d_int_list(labels: _LabelSeq, name: str) -> List[int]:
    """Chuyển chuỗi nhãn (Sequence hoặc Tensor 1D) về danh sách int Python.

    Tác dụng:
        Chuẩn hóa kiểu dữ liệu nhãn đầu vào cho `bcubed_fmeasure` và `tune_ogmc_grid`.
    Input:
        labels (Sequence[int] | torch.Tensor): Chuỗi nhãn 1D bất kỳ.
        name (str): Tên tham số dùng cho thông báo lỗi.
    Output:
        List[int]: Danh sách nhãn số nguyên Python độ dài M.
    Logic:
        1. Nếu `labels` là `torch.Tensor`: kiểm tra `ndim == 1`, tách về CPU và `.tolist()`.
        2. Ngược lại: ép từng phần tử sang `int` và trả về danh sách.
    """
    if isinstance(labels, torch.Tensor):
        if labels.ndim != 1:
            raise ValueError(
                f"{name} phải là tensor 1D, nhận được shape {tuple(labels.shape)}."
            )
        return [int(v) for v in labels.detach().cpu().tolist()]
    return [int(v) for v in labels]


def bcubed_fmeasure(
    true_labels: _LabelSeq,
    pred_labels: _LabelSeq,
) -> Tuple[float, float, float]:
    """Tính bộ chỉ số BCubed (Precision, Recall, F-Measure) trong thời gian O(M).

    Tác dụng:
        Đánh giá chất lượng phân cụm đúng theo `Eq. 10` của paper OGMC nhưng sử dụng
        bảng tần suất giao thoa thưa để đạt độ phức tạp tuyến tính O(M) thay vì O(M^2).
    Input:
        true_labels (Sequence[int] | torch.Tensor): Nhãn danh tính ground-truth 1D độ dài M.
        pred_labels (Sequence[int] | torch.Tensor): Nhãn phân cụm dự đoán 1D độ dài M.
    Output:
        Tuple[float, float, float]: Bộ `(precision, recall, f_measure)` đều thuộc [0.0, 1.0].
            Trả về `(0.0, 0.0, 0.0)` nếu tập rỗng (M == 0).
    Logic:
        1. Chuyển cả hai đầu vào thành list[int] và kiểm tra khớp độ dài M.
        2. Quét 1 vòng qua từng cặp `(g, c)` để đếm `true_counts[g]`, `pred_counts[c]`,
           và `pair_counts[(g, c)] = |G_g ∩ C_c|`.
        3. Áp dụng đẳng thức rút gọn:
           `P = (1/M) * sum(n_{g,c}^2 / |C_c|)` và `R = (1/M) * sum(n_{g,c}^2 / |G_g|)`.
        4. Tính `F = 2 * P * R / (P + R)` (hoặc `0.0` nếu `P + R == 0`).
    """
    y_true = _to_1d_int_list(true_labels, "true_labels")
    y_pred = _to_1d_int_list(pred_labels, "pred_labels")

    m = len(y_true)
    if m != len(y_pred):
        raise ValueError(
            f"true_labels và pred_labels phải cùng độ dài, nhận được {m} và {len(y_pred)}."
        )
    if m == 0:
        return 0.0, 0.0, 0.0

    true_counts: Dict[int, int] = defaultdict(int)
    pred_counts: Dict[int, int] = defaultdict(int)
    pair_counts: Dict[Tuple[int, int], int] = defaultdict(int)

    for g, c in zip(y_true, y_pred):
        true_counts[g] += 1
        pred_counts[c] += 1
        pair_counts[(g, c)] += 1

    prec_sum = 0.0
    rec_sum = 0.0
    for (g, c), n_gc in pair_counts.items():
        n_sq = float(n_gc * n_gc)
        prec_sum += n_sq / float(pred_counts[c])
        rec_sum += n_sq / float(true_counts[g])

    inv_m = 1.0 / float(m)
    precision = prec_sum * inv_m
    recall = rec_sum * inv_m
    denom = precision + recall
    f_measure = (2.0 * precision * recall / denom) if denom > 0.0 else 0.0
    return precision, recall, f_measure


def _linspace_step(low: float, high: float, step: float) -> List[float]:
    """Sinh danh sách giá trị lưới rời rạc trong đoạn [low, high] theo bước `step`.

    Tác dụng:
        Hỗ trợ sinh tọa độ tìm kiếm cho `tune_ogmc_grid` mà tránh lỗi tích lũy float.
    Input:
        low (float): Cận dưới (sẽ được kẹp vào [0.0, 2.0]).
        high (float): Cận trên (sẽ được kẹp vào [0.0, 2.0]).
        step (float): Bước nhảy dương.
    Output:
        List[float]: Danh sách các điểm lưới tăng dần, đã làm tròn 6 chữ số thập phân.
    Logic:
        1. Kẹp `[low, high]` vào đoạn hợp lệ `[0.0, 2.0]`.
        2. Tính số bước `n_steps = floor((hi - lo) / step + 1e-9)` và sinh từng điểm
           `round(lo + k * step, 6)` không vượt quá `hi`.
    """
    lo = max(0.0, float(low))
    hi = min(2.0, float(high))
    if lo > hi:
        return []
    n_steps = int(math.floor((hi - lo) / step + 1e-9))
    values: List[float] = []
    for k in range(n_steps + 1):
        v = round(lo + k * step, 6)
        if v <= hi + 1e-9:
            values.append(min(2.0, v))
    return values


@torch.no_grad()
def tune_ogmc_grid(
    X: torch.Tensor,
    true_labels: _LabelSeq,
    thr_range: Tuple[float, float] = (0.4, 1.4),
    init_step: float = 0.1,
    n_rounds: int = 4,
    ns_r_grid: Sequence[int] = (3, 4, 5, 6),
    nc_r_grid: Sequence[int] = (5, 10, 15, 20, 25),
    normalize_inputs: bool = True,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> Dict[str, Any]:
    """Tinh chỉnh 5 siêu tham số OGMC bằng Coarse-to-Fine Grid Search 2 giai đoạn.

    Tác dụng:
        Tái hiện đúng quy trình tinh chỉnh ở `Section IV-A (trang 7)` của paper (đã hiệu
        đính ràng buộc ngưỡng đúng là `thr_sc < thr_f < thr_wc`) nhằm tối ưu BCubed F-Measure.
    Input:
        X (torch.Tensor): Ma trận đặc trưng 2D shape `(M, d)`.
        true_labels (Sequence[int] | torch.Tensor): Nhãn ground-truth 1D độ dài M.
        thr_range (Tuple[float, float]): Khoảng quét ban đầu `(min_thr, max_thr)` trong [0.0, 2.0].
        init_step (float): Bước lưới vòng 1 (mặc định 0.1; chia đôi sau mỗi vòng).
        n_rounds (int): Số vòng thu hẹp lưới ở Giai đoạn 1 (mặc định 4 -> bước cuối 0.0125).
        ns_r_grid (Sequence[int]): Tập ứng viên `ns_r` cho Giai đoạn 2 (mặc định 3..6).
        nc_r_grid (Sequence[int]): Tập ứng viên `nc_r` cho Giai đoạn 2 (mặc định 5..25 bước 5).
        normalize_inputs (bool): Có chuẩn hóa L2 cho `X` trước khi tìm kiếm hay không.
        device (str): Thiết bị chạy thử nghiệm (`"cpu"` hoặc `"cuda"`).
        dtype (torch.dtype): Kiểu dấu phẩy động của tensor.
    Output:
        Dict[str, Any]: Từ điển kết quả tốt nhất gồm:
            `thr_f`, `thr_wc`, `thr_sc`, `ns_r`, `nc_r`,
            `best_fmeasure`, `best_precision`, `best_recall`.
    Logic:
        1. Kiểm tra đầu vào và tiền chuẩn hóa L2 cho `X` một lần duy nhất trên `(device, dtype)`.
        2. Giai đoạn 1: Cố định `ns_r = 4, nc_r = 10`, chạy `n_rounds` vòng với bước `step`
           giảm một nửa sau mỗi vòng, chỉ thử các bộ thỏa `0 <= thr_sc < thr_f < thr_wc <= 2`
           và thu hẹp cửa sổ về `[best - step, best + step]` quanh bộ tốt nhất.
        3. Giai đoạn 2: Cố định `(thr_f*, thr_wc*, thr_sc*)`, quét toàn bộ lưới
           `ns_r_grid x nc_r_grid` và trả về cấu hình đạt BCubed F-Measure cao nhất.
    """
    if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
        raise ValueError(f"X phải là tensor 2D khác rỗng, nhận được shape {tuple(X.shape)}.")
    y_true = _to_1d_int_list(true_labels, "true_labels")
    if len(y_true) != X.shape[0]:
        raise ValueError(
            f"Số nhãn ({len(y_true)}) không khớp số mẫu trong X ({X.shape[0]})."
        )
    if not (0.0 <= thr_range[0] < thr_range[1] <= 2.0):
        raise ValueError(f"thr_range phải thỏa 0 <= low < high <= 2, nhận được {thr_range}.")
    if init_step <= 0.0:
        raise ValueError(f"init_step phải > 0, nhận được {init_step}.")
    if n_rounds < 1:
        raise ValueError(f"n_rounds phải >= 1, nhận được {n_rounds}.")
    if not ns_r_grid or not nc_r_grid:
        raise ValueError("ns_r_grid và nc_r_grid không được rỗng.")

    dev = torch.device(device)
    X_prep = X.detach().to(device=dev, dtype=dtype)
    if not torch.isfinite(X_prep).all():
        raise ValueError("X chứa giá trị NaN hoặc Inf.")
    if normalize_inputs:
        norms = torch.linalg.norm(X_prep, dim=1, keepdim=True)
        if bool((norms <= _NORM_EPS).any().item()):
            raise ValueError("X chứa vector có chuẩn L2 bằng 0, không thể chuẩn hóa.")
        X_prep = X_prep / norms

    dim = int(X_prep.shape[1])

    # Cửa sổ tìm kiếm ban đầu cho 3 ngưỡng
    sc_bounds = (thr_range[0], thr_range[1])
    f_bounds = (thr_range[0], thr_range[1])
    wc_bounds = (thr_range[0], thr_range[1])

    best_f = -1.0
    best_p = 0.0
    best_r = 0.0
    best_thrs: Optional[Tuple[float, float, float]] = None  # (thr_sc, thr_f, thr_wc)

    step = float(init_step)
    for _ in range(n_rounds):
        sc_vals = _linspace_step(sc_bounds[0], sc_bounds[1], step)
        f_vals = _linspace_step(f_bounds[0], f_bounds[1], step)
        wc_vals = _linspace_step(wc_bounds[0], wc_bounds[1], step)

        for thr_f in f_vals:
            for thr_sc in sc_vals:
                if thr_sc >= thr_f:
                    continue
                for thr_wc in wc_vals:
                    if thr_wc <= thr_f:
                        continue
                    model = OGMC(
                        dim=dim,
                        thr_f=thr_f,
                        thr_wc=thr_wc,
                        thr_sc=thr_sc,
                        ns_r=4,
                        nc_r=10,
                        normalize_inputs=False,
                        store_sample_indices=True,
                        validate_input=False,
                        device=device,
                        dtype=dtype,
                    )
                    model.update_batch(X_prep)
                    pred = model.get_sample_labels()
                    p_val, r_val, f_val = bcubed_fmeasure(y_true, pred)
                    if f_val > best_f:
                        best_f, best_p, best_r = f_val, p_val, r_val
                        best_thrs = (thr_sc, thr_f, thr_wc)

        if best_thrs is None:
            raise ValueError(
                "Không sinh được bộ ba ngưỡng hợp lệ thỏa thr_sc < thr_f < thr_wc; "
                "hãy mở rộng thr_range hoặc giảm init_step."
            )

        b_sc, b_f, b_wc = best_thrs
        sc_bounds = (max(0.0, b_sc - step), min(2.0, b_sc + step))
        f_bounds = (max(0.0, b_f - step), min(2.0, b_f + step))
        wc_bounds = (max(0.0, b_wc - step), min(2.0, b_wc + step))
        step *= 0.5

    assert best_thrs is not None
    opt_sc, opt_f, opt_wc = best_thrs

    # Giai đoạn 2: Quét lưới (ns_r, nc_r) với 3 ngưỡng đã cố định
    best_ns_r = 4
    best_nc_r = 10
    stage2_best_f = -1.0
    stage2_best_p = 0.0
    stage2_best_r = 0.0

    for ns_r in ns_r_grid:
        for nc_r in nc_r_grid:
            model = OGMC(
                dim=dim,
                thr_f=opt_f,
                thr_wc=opt_wc,
                thr_sc=opt_sc,
                ns_r=int(ns_r),
                nc_r=int(nc_r),
                normalize_inputs=False,
                store_sample_indices=True,
                validate_input=False,
                device=device,
                dtype=dtype,
            )
            model.update_batch(X_prep)
            pred = model.get_sample_labels()
            p_val, r_val, f_val = bcubed_fmeasure(y_true, pred)
            if f_val > stage2_best_f:
                stage2_best_f, stage2_best_p, stage2_best_r = f_val, p_val, r_val
                best_ns_r, best_nc_r = int(ns_r), int(nc_r)

    return {
        "thr_f": opt_f,
        "thr_wc": opt_wc,
        "thr_sc": opt_sc,
        "ns_r": best_ns_r,
        "nc_r": best_nc_r,
        "best_fmeasure": stage2_best_f,
        "best_precision": stage2_best_p,
        "best_recall": stage2_best_r,
    }


# ======================================================================
# Lớp lõi OGMC (Montero et al., 2021)
# ======================================================================


@ClustererFactory.register("ogmc", "ogmm")
class OGMC(BaseClusterer):
    """Online Gaussian Mixture-based Clustering (OGMC) tối ưu trên PyTorch.

    Biểu diễn mỗi danh tính bằng một đồ thị các cụm vi mô (micro-clusters) chuẩn hóa L2
    trên mặt cầu đơn vị S^{d-1}, kết hợp cơ chế phân tầng Robust/Non-robust và hai giai đoạn:
    Stage 1 (Sample Clustering) và Stage 2 (Cluster Reclustering).
    """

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
    ) -> None:
        """Khởi tạo mô hình OGMC, kiểm tra siêu tham số và cấp phát trạng thái ban đầu.

        Tác dụng:
            Xác thực toàn bộ siêu tham số theo miền hợp lệ (chặn lỗi viết ngược bất đẳng
            thức ngưỡng ở trang 7 paper), tiền tính toán các ngưỡng bình phương và khởi tạo
            bộ đệm + cấu trúc đồ thị rỗng.
        Input:
            dim (Optional[int]): Số chiều đặc trưng d (nếu None sẽ tự suy ra ở mẫu đầu tiên).
            thr_f (float): Ngưỡng khoảng cách Euclid hợp nhất (Fusion), thuộc [0.0, 2.0].
            thr_wc (float): Ngưỡng kết nối yếu (Robust <-> Non-robust), phải >= thr_f và <= 2.0.
            thr_sc (float): Ngưỡng kết nối mạnh (Robust <-> Robust), thuộc [0.0, 2.0].
            ns_r (int): Số mẫu tối thiểu để phân loại cụm là Robust (>= 1).
            nc_r (int): Số kết nối tối đa của một cụm Robust (>= 1).
            normalize_inputs (bool): Tự động chuẩn hóa L2 mẫu đầu vào (mặc định True).
            store_sample_indices (bool): Có lưu danh sách `sIdx` từng mẫu hay không.
            assign_noise (bool): Khi `predict`, gán nhãn -1 nếu khoảng cách > `thr_wc`.
            validate_input (bool): Kiểm tra NaN/Inf, số chiều và vector 0 khi nhận dữ liệu.
            initial_capacity (int): Số dòng cấp phát ban đầu cho buffer tâm cụm (>= 1).
            device (str): Thiết bị tính toán (`"cpu"` hoặc `"cuda"`).
            dtype (torch.dtype): Kiểu dữ liệu dấu phẩy động của buffer tensor.
            event_bus (Optional[ClusterEventBus]): Bus phát sự kiện của framework BaseClusterer.
        Output:
            None. Ném `ValueError` nếu bất kỳ siêu tham số nào không hợp lệ.
        Logic:
            1. Xác thực tất cả miền giá trị và điều kiện `thr_wc >= thr_f`.
            2. Tiền tính toán `thr_f_sq`, `thr_wc_sq`, `thr_sc_sq`, `max_thr_sq`.
            3. Khởi tạo bộ đệm tensor rỗng, bảng ánh xạ ID <-> dòng vật lý, đồ thị `_adj`
               và bộ nhớ cache lười cho pha truy vấn/dự đoán.
        """
        if dim is not None and dim < 1:
            raise ValueError(f"dim phải >= 1 hoặc None, nhận được {dim}.")
        for name, val in (("thr_f", thr_f), ("thr_wc", thr_wc), ("thr_sc", thr_sc)):
            if not (0.0 <= float(val) <= 2.0):
                raise ValueError(f"{name} phải nằm trong [0.0, 2.0], nhận được {val}.")
        if float(thr_wc) < float(thr_f):
            raise ValueError(
                f"thr_wc ({thr_wc}) phải >= thr_f ({thr_f}) để nhánh kết nối yếu có thể "
                "hoạt động (paper trang 7 bị in ngược bất đẳng thức; thực nghiệm dùng "
                "thr_sc < thr_f < thr_wc)."
            )
        if int(ns_r) < 1:
            raise ValueError(f"ns_r phải >= 1, nhận được {ns_r}.")
        if int(nc_r) < 1:
            raise ValueError(f"nc_r phải >= 1, nhận được {nc_r}.")
        if int(initial_capacity) < 1:
            raise ValueError(f"initial_capacity phải >= 1, nhận được {initial_capacity}.")

        super().__init__(event_bus=event_bus)

        # Siêu tham số và các ngưỡng bình phương đã tiền tính toán (loại bỏ sqrt trong hot-path)
        self.dim: Optional[int] = int(dim) if dim is not None else None
        self.thr_f: float = float(thr_f)
        self.thr_wc: float = float(thr_wc)
        self.thr_sc: float = float(thr_sc)
        self.thr_f_sq: float = self.thr_f * self.thr_f
        self.thr_wc_sq: float = self.thr_wc * self.thr_wc
        self.thr_sc_sq: float = self.thr_sc * self.thr_sc
        self.max_thr_sq: float = max(self.thr_f_sq, self.thr_wc_sq, self.thr_sc_sq)

        self.ns_r: int = int(ns_r)
        self.nc_r: int = int(nc_r)
        self.normalize_inputs: bool = bool(normalize_inputs)
        self.store_sample_indices: bool = bool(store_sample_indices)
        self.assign_noise: bool = bool(assign_noise)
        self.validate_input: bool = bool(validate_input)
        self.initial_capacity: int = int(initial_capacity)
        self.device: torch.device = torch.device(device)
        self.dtype: torch.dtype = dtype

        # Trạng thái Online: Bộ đệm kép liên tục trên device + metadata đồ thị trên CPU
        self.t: int = 0
        self._next_id: int = 0
        self._n_clusters: int = 0
        self._capacity: int = self.initial_capacity

        self._centroids_buf: Optional[torch.Tensor] = None  # C* chuẩn hóa, shape (capacity, d)
        self._sc_buf: Optional[torch.Tensor] = None         # SC tổng cộng dồn, shape (capacity, d)

        # Ánh xạ hai chiều giữa cluster_id bất biến và chỉ số dòng vật lý trong buffer
        self._id_to_row: Dict[int, int] = {}
        self._row_to_id: List[int] = []
        self._ns: Dict[int, int] = {}
        self._s_idx: Dict[int, List[int]] = {}
        # Đồ thị vô hướng đối xứng: u_id -> {v_id: dist_sq}
        self._adj: Dict[int, Dict[int, float]] = {}

        # Trạng thái Cache lười cho pha trích xuất danh tính & dự đoán
        self._is_dirty: bool = True
        self._identity_components: List[List[int]] = []
        self._cid_to_identity: Dict[int, int] = {}
        self._row_identity_labels: Optional[torch.Tensor] = None

    # ------------------------------------------------------------------
    # Các hàm chuẩn hóa đầu vào & quản lý bộ đệm liên tục (Section 4.1)
    # ------------------------------------------------------------------

    @staticmethod
    def _safe_normalize(
        v: torch.Tensor,
        fallback: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Chuẩn hóa L2 một vector 1D với cơ chế bảo vệ chống suy biến vector 0.

        Tác dụng:
            Thực thi phép chiếu tâm cụm `C* = SC / ||SC||_2` (Eq. 8) an toàn tuyệt đối,
            không sinh NaN nếu hai vector đối tâm triệt tiêu nhau làm chuẩn <= 1e-12.
        Input:
            v (torch.Tensor): Vector 1D shape `(d,)` cần chuẩn hóa.
            fallback (Optional[torch.Tensor]): Vector dự phòng trả về nếu `||v||_2 <= 1e-12`.
        Output:
            torch.Tensor: Vector đơn vị shape `(d,)` (hoặc bản sao `fallback` nếu suy biến).
        Logic:
            1. Tính chuẩn L2 `norm = torch.linalg.norm(v)`.
            2. Nếu `norm <= _NORM_EPS`, trả về bản sao của `fallback` (hoặc `v`).
            3. Ngược lại trả về `v / norm`.
        """
        norm = torch.linalg.norm(v)
        if float(norm.item()) <= _NORM_EPS:
            return fallback.clone() if fallback is not None else v.clone()
        return v / norm

    def _prepare_point(self, x: torch.Tensor) -> torch.Tensor:
        """Chuẩn bị, xác thực và chuẩn hóa L2 một mẫu đầu vào đơn lẻ 1D.

        Tác dụng:
            Đưa vector `x` về `(self.device, self.dtype)`, kiểm tra tính hữu hạn và chuẩn hóa
            lên mặt cầu đơn vị S^{d-1} theo đúng giả định của Eq. 8 & Eq. 9.
        Input:
            x (torch.Tensor): Vector đặc trưng 1D shape `(d,)`.
        Output:
            torch.Tensor: Vector 1D sạch shape `(d,)` nằm trên `(self.device, self.dtype)`.
        Logic:
            1. Tách autograd; nếu `validate_input=True`, kiểm tra `ndim == 1`, `numel > 0`,
               khớp `self.dim` (nếu đã khởi tạo) và không chứa NaN/Inf.
            2. Chỉ gọi `.to()` khi lệch `device` hoặc `dtype` để tránh copy thừa.
            3. Nếu `normalize_inputs=True`, chia cho chuẩn L2 (ném `ValueError` nếu chuẩn ~ 0).
        """
        if not isinstance(x, torch.Tensor):
            x = torch.as_tensor(x, device=self.device, dtype=self.dtype)
        else:
            x = x.detach()

        if self.validate_input:
            if x.ndim != 1:
                raise ValueError(f"Mẫu đầu vào x phải là tensor 1D, nhận được shape {tuple(x.shape)}.")
            if x.numel() == 0:
                raise ValueError("Mẫu đầu vào x không được rỗng.")
            if self.dim is not None and int(x.shape[0]) != self.dim:
                raise ValueError(
                    f"Chiều mẫu đầu vào ({x.shape[0]}) không khớp dim của mô hình ({self.dim})."
                )

        if x.device != self.device or x.dtype != self.dtype:
            x = x.to(device=self.device, dtype=self.dtype)

        if self.validate_input and not bool(torch.isfinite(x).all().item()):
            raise ValueError("Mẫu đầu vào x chứa giá trị NaN hoặc Inf.")

        if self.normalize_inputs:
            norm = torch.linalg.norm(x)
            if float(norm.item()) <= _NORM_EPS:
                if self.validate_input:
                    raise ValueError("Không thể chuẩn hóa L2 cho vector có chuẩn bằng 0.")
                return x
            return x / norm
        return x

    def _prepare_batch(self, X: torch.Tensor) -> torch.Tensor:
        """Chuẩn bị, xác thực và chuẩn hóa L2 một lô mẫu 2D trong một lượt vector hóa.

        Tác dụng:
            Chuyển device/dtype và chuẩn hóa L2 toàn bộ ma trận `(B, d)` một lần duy nhất
            trước khi duyệt tuần tự (update_batch) hoặc dự đoán theo khối (predict_batch).
        Input:
            X (torch.Tensor): Ma trận đặc trưng 2D shape `(B, d)`.
        Output:
            torch.Tensor: Ma trận 2D shape `(B, d)` trên `(self.device, self.dtype)`.
        Logic:
            1. Kiểm tra `ndim == 2`, kích thước chiều `d > 0` và khớp `self.dim` (nếu đã biết).
            2. Chuyển toàn bộ ma trận sang `(self.device, self.dtype)` một lần.
            3. Nếu `validate_input=True`, kiểm tra toàn ma trận hữu hạn (không NaN/Inf).
            4. Nếu `normalize_inputs=True`, chuẩn hóa từng hàng theo chuẩn L2.
        """
        if not isinstance(X, torch.Tensor):
            X = torch.as_tensor(X, device=self.device, dtype=self.dtype)
        else:
            X = X.detach()

        if X.ndim != 2:
            raise ValueError(f"Lô dữ liệu X phải là tensor 2D, nhận được shape {tuple(X.shape)}.")
        if X.shape[1] == 0:
            raise ValueError("Số chiều đặc trưng của X phải > 0.")
        if self.validate_input and self.dim is not None and int(X.shape[1]) != self.dim:
            raise ValueError(
                f"Chiều đặc trưng của X ({X.shape[1]}) không khớp dim của mô hình ({self.dim})."
            )

        if X.device != self.device or X.dtype != self.dtype:
            X = X.to(device=self.device, dtype=self.dtype)

        if X.shape[0] == 0:
            return X

        if self.validate_input and not bool(torch.isfinite(X).all().item()):
            raise ValueError("Lô dữ liệu X chứa giá trị NaN hoặc Inf.")

        if self.normalize_inputs:
            norms = torch.linalg.norm(X, dim=1, keepdim=True)
            if self.validate_input and bool((norms <= _NORM_EPS).any().item()):
                raise ValueError("Lô dữ liệu X chứa ít nhất một vector có chuẩn bằng 0.")
            return X / norms.clamp_min(_NORM_EPS)
        return X

    def _ensure_capacity(self) -> None:
        """Nhân đôi dung lượng bộ đệm kép `_centroids_buf` và `_sc_buf` khi đầy.

        Tác dụng:
            Đảm bảo thao tác thêm cụm mới có chi phí cấp phát O(1) khấu hao (amortized),
            tránh hoàn toàn việc gọi `torch.cat` lặp lại từng điểm gây phân mảnh VRAM/RAM.
        Input:
            None (sử dụng trạng thái `_n_clusters`, `_capacity`, `dim`).
        Output:
            None (cập nhật in-place `_centroids_buf`, `_sc_buf`, `_capacity`).
        Logic:
            1. Nếu `_n_clusters < _capacity`, không làm gì.
            2. Nhân đôi `_capacity *= 2`, cấp phát hai tensor trống mới `(new_cap, dim)`.
            3. Sao chép `[:_n_clusters]` từ buffer cũ sang buffer mới.
        """
        if self._n_clusters < self._capacity:
            return
        assert self.dim is not None
        assert self._centroids_buf is not None and self._sc_buf is not None

        new_cap = self._capacity * 2
        new_cents = torch.empty((new_cap, self.dim), device=self.device, dtype=self.dtype)
        new_sc = torch.empty((new_cap, self.dim), device=self.device, dtype=self.dtype)
        new_cents[: self._n_clusters] = self._centroids_buf[: self._n_clusters]
        new_sc[: self._n_clusters] = self._sc_buf[: self._n_clusters]

        self._centroids_buf = new_cents
        self._sc_buf = new_sc
        self._capacity = new_cap

    def _maybe_shrink(self) -> None:
        """Thu gọn bộ đệm với độ trễ (hysteresis) khi số cụm giảm xuống dưới 1/4 dung lượng.

        Tác dụng:
            Giải phóng bộ nhớ dư thừa sau các đợt hợp nhất cụm hàng loạt mà không gây
            dao động cấp phát liên tục (nhờ ngưỡng trễ `< capacity // 4`).
        Input:
            None.
        Output:
            None (thu nhỏ `_centroids_buf`, `_sc_buf`, `_capacity` nếu đạt điều kiện).
        Logic:
            1. Kiểm tra `_capacity > initial_capacity` và `_n_clusters < _capacity // 4`.
            2. Giảm `_capacity` xuống `max(initial_capacity, _capacity // 2)` và chép phần sống.
        """
        if (
            self._centroids_buf is None
            or self._sc_buf is None
            or self._capacity <= self.initial_capacity
            or self._n_clusters >= self._capacity // 4
        ):
            return
        assert self.dim is not None

        new_cap = max(self.initial_capacity, self._capacity // 2)
        new_cents = torch.empty((new_cap, self.dim), device=self.device, dtype=self.dtype)
        new_sc = torch.empty((new_cap, self.dim), device=self.device, dtype=self.dtype)
        if self._n_clusters > 0:
            new_cents[: self._n_clusters] = self._centroids_buf[: self._n_clusters]
            new_sc[: self._n_clusters] = self._sc_buf[: self._n_clusters]

        self._centroids_buf = new_cents
        self._sc_buf = new_sc
        self._capacity = new_cap

    def _add_cluster(self, x_norm: torch.Tensor, sample_id: int) -> int:
        """Tạo một cụm vi mô mới từ mẫu `x_norm` và lưu vào cuối bộ đệm liên tục.

        Tác dụng:
            Khởi tạo cụm mới với `ns = 1`, `SC = C* = x_norm`, cấp `cluster_id` tăng đơn điệu
            vĩnh viễn và phát sự kiện `"cluster_created"` lên `event_bus`.
        Input:
            x_norm (torch.Tensor): Vector đặc trưng 1D shape `(d,)` đã chuẩn bị.
            sample_id (int): Chỉ số định danh mẫu được thêm vào cụm mới.
        Output:
            int: Định danh `cluster_id` mới được cấp phát.
        Logic:
            1. Cấp phát bộ đệm ban đầu nếu đây là cụm đầu tiên (tự suy `self.dim` nếu None).
            2. Gọi `_ensure_capacity()` để đảm bảo còn chỗ trống.
            3. Ghi `x_norm` vào dòng `row = _n_clusters` của cả `_centroids_buf` và `_sc_buf`.
            4. Đăng ký ánh xạ `_id_to_row`, `_row_to_id`, `_ns`, `_adj` và `_s_idx` (nếu bật).
            5. Phát sự kiện `"cluster_created"` và trả về `cid`.
        """
        if self._centroids_buf is None:
            if self.dim is None:
                self.dim = int(x_norm.shape[0])
            self._centroids_buf = torch.empty(
                (self._capacity, self.dim), device=self.device, dtype=self.dtype
            )
            self._sc_buf = torch.empty(
                (self._capacity, self.dim), device=self.device, dtype=self.dtype
            )

        self._ensure_capacity()
        assert self._centroids_buf is not None and self._sc_buf is not None

        cid = self._next_id
        self._next_id += 1
        row = self._n_clusters
        self._n_clusters += 1

        self._centroids_buf[row] = x_norm
        self._sc_buf[row] = x_norm

        self._id_to_row[cid] = row
        self._row_to_id.append(cid)
        self._ns[cid] = 1
        self._adj[cid] = {}
        if self.store_sample_indices:
            self._s_idx[cid] = [sample_id]

        self.event_bus.emit("cluster_created", {"cid": cid, "t": self.t})
        return cid

    def _delete_cluster(self, cid: int) -> None:
        """Xóa vật lý cụm `cid` trong O(1) bằng Swap-with-Last mà không làm lệch ID.

        Tác dụng:
            Giải phóng dòng vật lý của cụm bị hợp nhất bằng cách chép dòng cuối cùng đè lên,
            đồng thời cập nhật bảng ánh xạ hai chiều để mọi `cluster_id` trong đồ thị `_adj`
            vẫn giữ nguyên giá trị bất biến.
        Input:
            cid (int): Định danh cụm cần xóa.
        Output:
            None.
        Logic:
            1. Gỡ bỏ đối xứng mọi cạnh đang gắn với `cid`, sau đó xóa `cid` khỏi `_adj`, `_ns`, `_s_idx`.
            2. Lấy `del_row = _id_to_row.pop(cid)` và phần tử cuối `last_cid = _row_to_id.pop()`.
            3. Nếu `del_row != last_row`: chép dòng `last_row` đè sang `del_row` trên cả hai buffer
               và cập nhật `_id_to_row[last_cid] = del_row`, `_row_to_id[del_row] = last_cid`.
            4. Giảm `_n_clusters -= 1` và gọi `_maybe_shrink()`.
        """
        assert self._centroids_buf is not None and self._sc_buf is not None

        for nbr_id in list(self._adj[cid].keys()):
            self._remove_edge(cid, nbr_id)
        del self._adj[cid]
        del self._ns[cid]
        self._s_idx.pop(cid, None)

        del_row = self._id_to_row.pop(cid)
        last_row = self._n_clusters - 1
        last_cid = self._row_to_id.pop()

        if del_row != last_row:
            self._centroids_buf[del_row] = self._centroids_buf[last_row]
            self._sc_buf[del_row] = self._sc_buf[last_row]
            self._id_to_row[last_cid] = del_row
            self._row_to_id[del_row] = last_cid

        self._n_clusters -= 1
        self._maybe_shrink()

    # ------------------------------------------------------------------
    # Các phép toán đồ thị & thẩm định kết nối (Section 4.2)
    # ------------------------------------------------------------------

    def _set_edge(self, u: int, v: int, dist_sq: float) -> None:
        """Thêm mới hoặc cập nhật trọng số cạnh vô hướng đối xứng `(u, v)`.

        Tác dụng:
            Duy trì bất biến đồ thị vô hướng không khuyên (u != v và `_adj[u][v] == _adj[v][u]`).
        Input:
            u (int): ID cụm thứ nhất.
            v (int): ID cụm thứ hai.
            dist_sq (float): Bình phương khoảng cách Euclid giữa hai tâm cụm.
        Output:
            None.
        Logic:
            Bỏ qua nếu `u == v`; ngược lại ghi `dist_sq` cho cả hai chiều trong `_adj`.
        """
        if u == v:
            return
        self._adj[u][v] = dist_sq
        self._adj[v][u] = dist_sq

    def _remove_edge(self, u: int, v: int) -> None:
        """Xóa đối xứng cạnh `(u, v)` khỏi danh sách kề `_adj`.

        Tác dụng:
            Gỡ bỏ hoàn toàn cạnh kết nối ở cả hai đầu mút, tránh cạnh treo một chiều.
        Input:
            u (int): ID cụm thứ nhất.
            v (int): ID cụm thứ hai.
        Output:
            None.
        Logic:
            Loại bỏ `v` khỏi `_adj[u]` và `u` khỏi `_adj[v]` nếu khóa tồn tại.
        """
        adj_u = self._adj.get(u)
        if adj_u is not None:
            adj_u.pop(v, None)
        adj_v = self._adj.get(v)
        if adj_v is not None:
            adj_v.pop(u, None)

    def _pair_dist_sq(self, u: int, v: int) -> float:
        """Tính bình phương khoảng cách Euclid giữa hai tâm cụm chuẩn hóa `u` và `v`.

        Tác dụng:
            Áp dụng `Eq. 9`: `d^2(C*_u, C*_v) = max(0, 2 - 2 * <C*_u, C*_v>)` cho phép
            kiểm tra lại khoảng cách của từng cạnh trong `_check_connections`.
        Input:
            u (int): ID cụm thứ nhất.
            v (int): ID cụm thứ hai.
        Output:
            float: Bình phương khoảng cách Euclid thuộc [0.0, 4.0].
        Logic:
            Tra dòng tương ứng trong `_centroids_buf`, tính tích vô hướng `torch.dot`
            và kẹp không âm `max(0.0, 2.0 - 2.0 * cos_sim)`.
        """
        assert self._centroids_buf is not None
        cu = self._centroids_buf[self._id_to_row[u]]
        cv = self._centroids_buf[self._id_to_row[v]]
        cos_sim = float(torch.dot(cu, cv).item())
        return max(0.0, 2.0 - 2.0 * cos_sim)

    def _check_connections(self, u_id: int) -> None:
        """Thẩm định hiệu lực và cắt tỉa bậc kết nối xung quanh cụm `u_id` (Section III-C, III-E).

        Tác dụng:
            Đảm bảo 4 bất biến đồ thị sau khi tâm cụm `u_id` dịch chuyển hoặc có cạnh mới:
            (1) cập nhật khoảng cách thực tế mới, (2) xóa cạnh hết hạn hoặc vi phạm quy tắc
            robustness, và (3) cắt bỏ các kết nối yếu nhất (khoảng cách lớn nhất) nếu bậc
            của `u_id` hoặc bất kỳ hàng xóm nào vượt quá `nc_r` (robust) hoặc `1` (non-robust).
        Input:
            u_id (int): ID của cụm vừa được cập nhật, hợp nhất hoặc gắn kết nối mới.
        Output:
            None.
        Logic:
            1. Ghi nhận tập `affected = [u_id] + list(_adj[u_id].keys())` trước khi chỉnh sửa.
            2. Với mọi hàng xóm `v_id` của `u_id`: tính lại `d_sq = _pair_dist_sq(u_id, v_id)`.
               Cạnh hợp lệ <=> `(u_rob and v_rob and d_sq <= thr_sc_sq)` hoặc
               `(u_rob != v_rob and d_sq <= thr_wc_sq)`. Cập nhật hoặc xóa cạnh tương ứng.
            3. Với mọi cụm `cid` trong `affected`: nếu bậc vượt `limit` (`nc_r` nếu robust,
               `1` nếu non-robust), sắp xếp theo khóa tất định `(dist_sq, nbr_id)` tăng dần
               và xóa đối xứng tất cả các cạnh yếu nhất đứng sau vị trí `limit`.
        """
        if u_id not in self._ns:
            return

        affected = [u_id] + list(self._adj[u_id].keys())
        u_rob = self._ns[u_id] >= self.ns_r

        # Bước 1: Tính lại khoảng cách mới và loại bỏ các cạnh không còn hợp lệ
        for v_id in list(self._adj[u_id].keys()):
            d_sq = self._pair_dist_sq(u_id, v_id)
            v_rob = self._ns[v_id] >= self.ns_r
            valid = (u_rob and v_rob and d_sq <= self.thr_sc_sq) or (
                (u_rob != v_rob) and d_sq <= self.thr_wc_sq
            )
            if valid:
                self._set_edge(u_id, v_id, d_sq)
            else:
                self._remove_edge(u_id, v_id)

        # Bước 2: Cắt tỉa các cạnh có khoảng cách lớn nhất nếu vượt giới hạn bậc
        for cid in affected:
            if cid not in self._ns:
                continue
            limit = self.nc_r if (self._ns[cid] >= self.ns_r) else 1
            nbr_map = self._adj[cid]
            if len(nbr_map) > limit:
                ranked = sorted(nbr_map.items(), key=lambda kv: (kv[1], kv[0]))
                for drop_nbr_id, _ in ranked[limit:]:
                    self._remove_edge(cid, drop_nbr_id)

    # ------------------------------------------------------------------
    # Hợp nhất cụm, Stage 2 (Reclustering) & Stage 1 (Sample Clustering)
    # ------------------------------------------------------------------

    def _fuse_clusters(self, u_id: int, m_id: int) -> int:
        """Hợp nhất cụm bị hấp thụ `m_id` vào cụm đích `u_id` theo Eq. 8.

        Tác dụng:
            Gộp tổng vector đặc trưng `SC`, chuẩn hóa lại tâm `C*`, cộng số lượng mẫu `ns`,
            gộp danh sách `sIdx`, kế thừa toàn bộ kết nối hiện có của `m_id` sang `u_id`,
            xóa vật lý `m_id` và phát sự kiện `"cluster_merged"`.
        Input:
            u_id (int): ID cụm đích được giữ lại.
            m_id (int): ID cụm sẽ bị hợp nhất vào `u_id` và xóa đi.
        Output:
            int: Trả về `u_id`.
        Logic:
            1. Cộng in-place `_sc_buf[u_row] += _sc_buf[m_row]` và chuẩn hóa lại `_centroids_buf[u_row]`.
            2. Cộng `_ns[u_id] += _ns[m_id]` và nối `_s_idx[m_id]` sang `_s_idx[u_id]` (nếu bật).
            3. Chuyển các hàng xóm của `m_id` (khác `u_id` và chưa có trong `_adj[u_id]`) sang `u_id`
               để `_check_connections(u_id)` ở cuối Stage 2 thẩm định lại theo tâm mới.
            4. Gọi `_delete_cluster(m_id)` và phát sự kiện `"cluster_merged"`.
        """
        assert self._centroids_buf is not None and self._sc_buf is not None

        u_row = self._id_to_row[u_id]
        m_row = self._id_to_row[m_id]

        self._sc_buf[u_row].add_(self._sc_buf[m_row])
        self._centroids_buf[u_row] = self._safe_normalize(
            self._sc_buf[u_row], fallback=self._centroids_buf[u_row]
        )
        self._ns[u_id] += self._ns[m_id]
        if self.store_sample_indices:
            self._s_idx[u_id].extend(self._s_idx[m_id])

        # Kế thừa tập kết nối của m_id sang u_id trước khi xóa m_id
        for nbr_id, old_d_sq in list(self._adj[m_id].items()):
            if nbr_id != u_id and nbr_id not in self._adj[u_id]:
                self._set_edge(u_id, nbr_id, old_d_sq)

        self._delete_cluster(m_id)
        self.event_bus.emit(
            "cluster_merged",
            {"kept_cid": u_id, "removed_cid": m_id, "t": self.t},
        )
        return u_id

    def _cluster_reclustering(self, u_id: int) -> None:
        """Stage 2 (Cluster Reclustering): Tái phân cụm lặp cho cụm `u_id` vừa cập nhật.

        Tác dụng:
            Thực thi lưu đồ `Fig. 7` đã được hiệu đính hoàn toàn (bổ sung kiểm tra tường minh
            `m_rob` ở nhánh `thr_sc` và sửa lỗi thoát vòng lặp sớm khi gặp cụm nằm trong
            `max_thr_sq` nhưng không khớp trạng thái robustness).
        Input:
            u_id (int): ID cụm vừa nhận thêm mẫu ở Stage 1.
        Output:
            None.
        Logic:
            1. Lặp chừng nào còn ít nhất 2 cụm và còn xảy ra hợp nhất (`fused == True`):
               a. Tính khoảng cách bình phương từ `C*[u_id]` đến tất cả cụm hoạt động trên device
                  bằng `torch.mv`, đặt `dist_sq[u_row] = inf`.
               b. Lọc trên device các ứng viên có `dist_sq <= max_thr_sq` và sắp xếp tăng dần.
               c. Duyệt từng ứng viên `(m_id, d_sq)`:
                  - Nếu `u_id` non-robust: hợp nhất nếu `d_sq <= thr_f_sq` (lặp lại từ đầu);
                    ngược lại nối yếu nếu `d_sq <= thr_wc_sq and m_rob` rồi thoát vòng for.
                  - Nếu `u_id` robust: hợp nhất nếu `d_sq <= thr_f_sq and not m_rob` (lặp lại
                    từ đầu); ngược lại nối mạnh nếu `d_sq <= thr_sc_sq and m_rob`, hoặc nối yếu
                    nếu `d_sq <= thr_wc_sq and not m_rob` (tiếp tục duyệt các ứng viên sau).
            2. Kết thúc bằng `_check_connections(u_id)` để thẩm định lại khoảng cách và bậc.
        """
        assert self._centroids_buf is not None

        while self._n_clusters > 1:
            fused = False
            u_row = self._id_to_row[u_id]
            u_cent = self._centroids_buf[u_row]
            active_cents = self._centroids_buf[: self._n_clusters]

            dist_sq = (2.0 - 2.0 * torch.mv(active_cents, u_cent)).clamp_min_(0.0)
            dist_sq[u_row] = float("inf")

            cand_rows = torch.nonzero(dist_sq <= self.max_thr_sq, as_tuple=False).view(-1)
            if cand_rows.numel() == 0:
                break

            cand_dists = dist_sq[cand_rows]
            order = torch.argsort(cand_dists, stable=True)
            sorted_rows = cand_rows[order].tolist()
            sorted_dists = cand_dists[order].tolist()

            u_rob = self._ns[u_id] >= self.ns_r

            for r, d_sq in zip(sorted_rows, sorted_dists):
                m_id = self._row_to_id[r]
                m_rob = self._ns[m_id] >= self.ns_r

                if not u_rob:
                    # Nhánh trái Fig. 7: u_id là Non-robust
                    if d_sq <= self.thr_f_sq:
                        u_id = self._fuse_clusters(u_id, m_id)
                        fused = True
                        break
                    if d_sq <= self.thr_wc_sq and m_rob:
                        self._set_edge(u_id, m_id, float(d_sq))
                        break  # Non-robust chỉ nối tối đa 1 cụm robust gần nhất
                else:
                    # Nhánh phải Fig. 7: u_id là Robust
                    if d_sq <= self.thr_f_sq and not m_rob:
                        u_id = self._fuse_clusters(u_id, m_id)
                        fused = True
                        break
                    if d_sq <= self.thr_sc_sq and m_rob:
                        self._set_edge(u_id, m_id, float(d_sq))
                    elif d_sq <= self.thr_wc_sq and not m_rob:
                        self._set_edge(u_id, m_id, float(d_sq))

            if not fused:
                break

        self._check_connections(u_id)

    def _update_prepared(self, x_norm: torch.Tensor, sid: int) -> int:
        """Nhân xử lý Stage 1 + Stage 2 cho một vector đã chuẩn bị và chuẩn hóa sẵn.

        Tác dụng:
            Tách logic lõi khỏi bước validate/chuẩn hóa để `update_batch` không bị lặp lại
            chi phí kiểm tra trên từng điểm.
        Input:
            x_norm (torch.Tensor): Vector 1D shape `(d,)` đã nằm trên `(device, dtype)` và chuẩn L2.
            sid (int): Chỉ số mẫu (sample_id) cần ghi nhận.
        Output:
            int: Định danh `cluster_id` của cụm vi mô chứa mẫu `x_norm`.
        Logic:
            1. Tăng bộ đếm `self.t += 1` và đặt `self._is_dirty = True`.
            2. Nếu chưa có cụm nào (`_n_clusters == 0`), tạo cụm đầu tiên bằng `_add_cluster`.
            3. Stage 1 Expectation: tính `dist_sq` trên device bằng `torch.mv`, lấy `(min_d_sq, min_row)`.
            4. Stage 1 Maximization (Fig. 6):
               - Nếu `d_min_sq <= thr_f_sq`: cộng dồn mẫu vào `min_cid`, chuẩn hóa lại tâm cụm,
                 tăng `ns`, ghi `sIdx` và kích hoạt Stage 2 `_cluster_reclustering(min_cid)`.
               - Ngược lại: tạo cụm mới `new_cid`; nếu `d_min_sq <= thr_wc_sq` và `min_cid` là
                 robust thì nối yếu `(new_cid, min_cid)` và gọi `_check_connections(min_cid)`.
        """
        self.t += 1
        self._is_dirty = True

        if self._n_clusters == 0:
            return self._add_cluster(x_norm, sid)

        assert self._centroids_buf is not None and self._sc_buf is not None

        active_cents = self._centroids_buf[: self._n_clusters]
        dist_sq = (2.0 - 2.0 * torch.mv(active_cents, x_norm)).clamp_min_(0.0)
        min_d_sq_t, min_row_t = torch.min(dist_sq, dim=0)

        d_min_sq = float(min_d_sq_t.item())
        min_row = int(min_row_t.item())
        min_cid = self._row_to_id[min_row]

        if d_min_sq <= self.thr_f_sq:
            self._sc_buf[min_row].add_(x_norm)
            self._centroids_buf[min_row] = self._safe_normalize(
                self._sc_buf[min_row], fallback=self._centroids_buf[min_row]
            )
            self._ns[min_cid] += 1
            if self.store_sample_indices:
                self._s_idx[min_cid].append(sid)

            self._cluster_reclustering(min_cid)
            return min_cid

        new_cid = self._add_cluster(x_norm, sid)
        if d_min_sq <= self.thr_wc_sq and self._ns[min_cid] >= self.ns_r:
            self._set_edge(new_cid, min_cid, d_min_sq)
            self._check_connections(min_cid)
        return new_cid

    @torch.no_grad()
    def update(self, x: torch.Tensor, sample_id: Optional[int] = None) -> int:
        """Xử lý trực tuyến một mẫu khuôn mặt/embedding mới (Stage 1 + Stage 2).

        Tác dụng:
            Giao diện chuẩn để đẩy từng điểm một vào luồng phân cụm OGMC.
        Input:
            x (torch.Tensor): Vector đặc trưng 1D shape `(d,)`.
            sample_id (Optional[int]): Chỉ số tùy chỉnh của mẫu; nếu None tự lấy `self.t` (0-based).
        Output:
            int: Định danh `cluster_id` của cụm vi mô chứa mẫu vừa xử lý.
        Logic:
            1. Gọi `_prepare_point(x)` để xác thực và chuẩn hóa L2.
            2. Xác định `sid` và gọi `_update_prepared(x_norm, sid)`.
        """
        x_norm = self._prepare_point(x)
        sid = self.t if sample_id is None else int(sample_id)
        return self._update_prepared(x_norm, sid)

    @torch.no_grad()
    def update_batch(
        self,
        X: torch.Tensor,
        sample_ids: Optional[Sequence[int]] = None,
    ) -> None:
        """Xử lý tuần tự một lô vector 2D với bước chuẩn hóa/truyền thiết bị vector hóa 1 lần.

        Tác dụng:
            Tăng tốc đáng kể khi nạp dữ liệu theo batch (giảm chi phí gọi `.to()` và chuẩn hóa
            L2 lặp lại) trong khi vẫn bảo toàn tuyệt đối ngữ nghĩa tuần tự của thuật toán online.
        Input:
            X (torch.Tensor): Ma trận 2D shape `(B, d)`.
            sample_ids (Optional[Sequence[int]]): Danh sách B chỉ số mẫu (nếu None đánh số tự động).
        Output:
            None.
        Logic:
            1. Chuẩn bị và chuẩn hóa L2 cả ma trận `X` bằng `_prepare_batch(X)`.
            2. Kiểm tra khớp độ dài `sample_ids` nếu được cung cấp.
            3. Duyệt tuần tự `i = 0 .. B - 1` gọi `_update_prepared(X_norm[i], sid_i)`.
        """
        X_norm = self._prepare_batch(X)
        batch_size = int(X_norm.shape[0])
        if sample_ids is not None and len(sample_ids) != batch_size:
            raise ValueError(
                f"Độ dài sample_ids ({len(sample_ids)}) không khớp batch size ({batch_size})."
            )

        if sample_ids is None:
            base_sid = self.t
            for i in range(batch_size):
                self._update_prepared(X_norm[i], base_sid + i)
        else:
            for i in range(batch_size):
                self._update_prepared(X_norm[i], int(sample_ids[i]))

    # ------------------------------------------------------------------
    # Trích xuất danh tính lười (Lazy BFS) & Dự đoán (Section 4.7)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def recluster(self, force: bool = False) -> List[List[int]]:
        """Giải các thành phần liên thông của đồ thị cụm bằng BFS lặp (không đệ quy).

        Tác dụng:
            Gom các cụm vi mô có kết nối thành các danh tính (identities) hoàn toàn tất định,
            đồng thời xây dựng cache `_cid_to_identity` và `_row_identity_labels` trên device
            phục vụ `predict_one` và `predict_batch`.
        Input:
            force (bool): Nếu True, tính lại kể cả khi cờ `_is_dirty == False`.
        Output:
            List[List[int]]: Danh sách các thành phần liên thông (mỗi thành phần là danh sách
                `cluster_id` tăng dần, các thành phần sắp xếp tăng dần theo `comp[0]`).
        Logic:
            1. Trả ngay cache nếu không dirty và không force.
            2. Nếu đồ thị rỗng, xóa sạch cache và trả `[]`.
            3. Duyệt `sorted(_ns.keys())`; với mỗi đỉnh chưa thăm, dùng `deque` (BFS lặp,
               tránh `RecursionError`) gom toàn bộ thành phần liên thông rồi sắp xếp tăng dần.
            4. Ánh xạ mỗi thành phần sang nhãn `0 .. I - 1` và dựng tensor `_row_identity_labels`
               khớp trực tiếp với các dòng `0 .. _n_clusters - 1` của `_centroids_buf`.
        """
        if not self._is_dirty and not force:
            return [list(comp) for comp in self._identity_components]

        if self._n_clusters == 0:
            self._identity_components = []
            self._cid_to_identity = {}
            self._row_identity_labels = None
            self._is_dirty = False
            return []

        visited = set()
        components: List[List[int]] = []

        for start_cid in sorted(self._ns.keys()):
            if start_cid in visited:
                continue
            queue: deque[int] = deque([start_cid])
            visited.add(start_cid)
            comp: List[int] = []
            while queue:
                curr = queue.popleft()
                comp.append(curr)
                for nbr in self._adj[curr]:
                    if nbr not in visited:
                        visited.add(nbr)
                        queue.append(nbr)
            comp.sort()
            components.append(comp)

        cid_to_id: Dict[int, int] = {}
        for identity_label, comp in enumerate(components):
            for cid in comp:
                cid_to_id[cid] = identity_label

        row_labels = [cid_to_id[cid] for cid in self._row_to_id]

        self._identity_components = components
        self._cid_to_identity = cid_to_id
        self._row_identity_labels = torch.tensor(
            row_labels, dtype=torch.long, device=self.device
        )
        self._is_dirty = False
        return [list(comp) for comp in components]

    @torch.no_grad()
    def get_identities(self) -> List[List[int]]:
        """Trích xuất danh sách các nhóm `sample_id` thuộc về từng danh tính (Section III-E).

        Tác dụng:
            Hợp nhất `sIdx` của mọi cụm vi mô trong cùng một thành phần liên thông để thu được
            phân hoạch cuối cùng trên tập mẫu đã xử lý.
        Input:
            None (yêu cầu `store_sample_indices=True`).
        Output:
            List[List[int]]: Danh sách các nhóm chỉ số mẫu (mỗi nhóm đã sắp xếp tăng dần).
        Logic:
            1. Kiểm tra `store_sample_indices=True`, nếu không ném `RuntimeError`.
            2. Gọi `comps = self.recluster()`, với mỗi thành phần `comp` nối tất cả `_s_idx[cid]`
               và sắp xếp tăng dần.
        """
        if not self.store_sample_indices:
            raise RuntimeError(
                "get_identities() yêu cầu store_sample_indices=True khi khởi tạo OGMC."
            )
        comps = self.recluster()
        identities: List[List[int]] = []
        for comp in comps:
            members: List[int] = []
            for cid in comp:
                members.extend(self._s_idx[cid])
            members.sort()
            identities.append(members)
        return identities

    @torch.no_grad()
    def get_sample_labels(self) -> torch.Tensor:
        """Trả về vector nhãn danh tính 1D shape `(t,)` cho các mẫu đánh số `0 .. t - 1`.

        Tác dụng:
            Cung cấp trực tiếp mảng nhãn dự đoán để tính BCubed F-Measure / ARI / NMI.
        Input:
            None (yêu cầu `store_sample_indices=True` và `sample_id` nằm trong `0 .. t - 1`).
        Output:
            torch.Tensor: Tensor 1D kiểu `torch.long` trên CPU có shape `(self.t,)`.
        Logic:
            1. Lấy danh sách danh tính qua `get_identities()`.
            2. Khởi tạo `labels = torch.full((self.t,), -1, dtype=torch.long)` và điền
               `labels[sid] = identity_idx` cho từng mẫu.
        """
        identities = self.get_identities()
        labels = torch.full((self.t,), -1, dtype=torch.long)
        for identity_idx, sample_list in enumerate(identities):
            for sid in sample_list:
                if not (0 <= sid < self.t):
                    raise ValueError(
                        f"sample_id={sid} nằm ngoài khoảng [0, {self.t - 1}]; "
                        "hãy dùng get_identities() cho sample_id tùy chỉnh."
                    )
                labels[sid] = identity_idx
        return labels

    @torch.no_grad()
    def get_micro_clusters(
        self,
    ) -> Tuple[List[int], Optional[torch.Tensor], List[int], Dict[int, Dict[int, float]]]:
        """Xuất bản chụp an toàn toàn bộ cụm vi mô và đồ thị khoảng cách Euclid hiện tại.

        Tác dụng:
            Hỗ trợ kiểm thử, chẩn đoán và trực quan hóa tâm cụm + cạnh nối (tương tự
            `DBSTREAM.get_micro_clusters`).
        Input:
            None.
        Output:
            Tuple[List[int], Optional[torch.Tensor], List[int], Dict[int, Dict[int, float]]]:
                `(cluster_ids, centroids_copy, sample_counts, euclidean_adj)`.
        Logic:
            Nếu rỗng trả `([], None, [], {})`; ngược lại sao chép `_row_to_id`, clone lát cắt
            `_centroids_buf[:_n_clusters]`, lấy danh sách `_ns` và quy đổi `dist_sq -> sqrt(dist_sq)`.
        """
        if self._n_clusters == 0 or self._centroids_buf is None:
            return [], None, [], {}
        cids = list(self._row_to_id)
        cents = self._centroids_buf[: self._n_clusters].clone()
        counts = [self._ns[cid] for cid in cids]
        euclid_adj = {
            u: {v: math.sqrt(d_sq) for v, d_sq in nbrs.items()}
            for u, nbrs in self._adj.items()
        }
        return cids, cents, counts, euclid_adj

    @torch.no_grad()
    def predict_one(self, x: torch.Tensor) -> int:
        """Dự đoán nhãn danh tính cho một vector truy vấn mà không thay đổi trạng thái mô hình.

        Tác dụng:
            Tìm tâm cụm vi mô gần nhất bằng GEMV trên mặt cầu đơn vị và ánh xạ sang nhãn
            danh tính đã cache; trả `-1` nếu rỗng hoặc là nhiễu (khi `assign_noise=True`).
        Input:
            x (torch.Tensor): Vector đặc trưng 1D shape `(d,)`.
        Output:
            int: Nhãn danh tính (>= 0) hoặc `-1` nếu mô hình rỗng / vượt ngưỡng nhiễu `thr_wc`.
        Logic:
            1. Nếu `_is_dirty`: gọi `recluster()`. Nếu mô hình rỗng: trả `-1`.
            2. Chuẩn bị `x_norm = _prepare_point(x)` và tính `dist_sq` bằng `torch.mv`.
            3. Lấy `min_d_sq, min_row = torch.min(dist_sq, dim=0)`.
            4. Nếu `assign_noise` và `min_d_sq > thr_wc_sq`: trả `-1`; ngược lại trả nhãn tương ứng.
        """
        if self._is_dirty:
            self.recluster()
        if (
            self._n_clusters == 0
            or self._centroids_buf is None
            or self._row_identity_labels is None
        ):
            return -1

        x_norm = self._prepare_point(x)
        active_cents = self._centroids_buf[: self._n_clusters]
        dist_sq = (2.0 - 2.0 * torch.mv(active_cents, x_norm)).clamp_min_(0.0)
        min_d_sq_t, min_row_t = torch.min(dist_sq, dim=0)

        if self.assign_noise and float(min_d_sq_t.item()) > self.thr_wc_sq:
            return -1
        return int(self._row_identity_labels[int(min_row_t.item())].item())

    @torch.no_grad()
    def predict_batch(self, X: torch.Tensor, chunk_size: int = 4096) -> torch.Tensor:
        """Dự đoán nhãn danh tính cho một lô dữ liệu 2D theo từng khối tránh tràn bộ nhớ.

        Tác dụng:
            Tính khoảng cách bằng tích ma trận `(chunk @ C*^T)` theo từng khúc `chunk_size`
            để tránh cấp phát ma trận `(B, K)` khổng lồ khi `B` và `K` lớn.
        Input:
            X (torch.Tensor): Ma trận truy vấn 2D shape `(B, d)`.
            chunk_size (int): Kích thước mỗi khối xử lý (>= 1, mặc định 4096).
        Output:
            torch.Tensor: Tensor 1D shape `(B,)` kiểu `torch.long` trên `self.device`.
        Logic:
            1. Kiểm tra `chunk_size >= 1` và gọi `recluster()` nếu `_is_dirty`.
            2. Chuẩn bị `X_norm = _prepare_batch(X)`. Nếu rỗng hoặc chưa có cụm trả nhãn `-1`.
            3. Với từng khối `chunk`, tính `dist_sq = (2.0 - 2.0 * (chunk @ active_cents.T)).clamp_min_(0.0)`,
               tìm `min_d_sq, nearest_row = dist_sq.min(dim=1)`, tra `_row_identity_labels[nearest_row]`
               và gán `-1` cho các điểm vượt `thr_wc_sq` nếu `assign_noise=True`.
        """
        if chunk_size < 1:
            raise ValueError(f"chunk_size phải >= 1, nhận được {chunk_size}.")
        if self._is_dirty:
            self.recluster()

        X_norm = self._prepare_batch(X)
        n_samples = int(X_norm.shape[0])
        if n_samples == 0:
            return torch.empty((0,), dtype=torch.long, device=self.device)
        if (
            self._n_clusters == 0
            or self._centroids_buf is None
            or self._row_identity_labels is None
        ):
            return torch.full((n_samples,), -1, dtype=torch.long, device=self.device)

        active_cents = self._centroids_buf[: self._n_clusters]
        outputs: List[torch.Tensor] = []
        for start in range(0, n_samples, chunk_size):
            chunk = X_norm[start : start + chunk_size]
            dist_sq = (2.0 - 2.0 * (chunk @ active_cents.T)).clamp_min_(0.0)
            min_d_sq, nearest_row = dist_sq.min(dim=1)
            labels = self._row_identity_labels[nearest_row]
            if self.assign_noise:
                labels = torch.where(min_d_sq <= self.thr_wc_sq, labels, -1)
            outputs.append(labels)

        return outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=0)

    # ------------------------------------------------------------------
    # Adapters BaseClusterer & Properties (Section 7)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def process_point(
        self, x: torch.Tensor, predict: bool = False, **kwargs: Any
    ) -> int:
        """Adapter tương thích khung streaming `BaseClusterer` / `OnlineClusterer`.

        Tác dụng:
            Cập nhật trạng thái online với điểm `x`; không ép gọi `recluster()` trừ khi
            người gọi bật rõ `predict=True` để giữ chi phí streaming tối ưu.
        Input:
            x (torch.Tensor): Vector đặc trưng 1D shape `(d,)`.
            predict (bool): Có trả về nhãn danh tính ngay sau khi cập nhật hay không.
            **kwargs: Hỗ trợ tùy chọn `sample_id` truyền tiếp sang `update`.
        Output:
            int: Nhãn danh tính nếu `predict=True`, ngược lại trả `-1`.
        Logic:
            Gọi `self.update(x, sample_id=kwargs.get("sample_id"))`, sau đó trả
            `self.predict_one(x)` nếu `predict=True`, ngược lại `-1`.
        """
        self.update(x, sample_id=kwargs.get("sample_id"))
        return self.predict_one(x) if predict else -1

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> int:
        """Alias tương thích `OnlineClusterer.predict`, chuyển tiếp sang `predict_one(x)`.

        Tác dụng:
            Giữ tên phương thức thống nhất giữa các thuật toán trong `clustering_test`.
        Input:
            x (torch.Tensor): Vector đặc trưng 1D shape `(d,)`.
        Output:
            int: Nhãn danh tính dự đoán hoặc `-1`.
        Logic:
            Gọi trực tiếp `self.predict_one(x)`.
        """
        return self.predict_one(x)

    def get_state(self) -> Dict[str, Any]:
        """Trả về bản tóm tắt trạng thái hiện tại của mô hình OGMC.

        Tác dụng:
            Phục vụ logging, theo dõi tiến trình streaming và giao diện `BaseClusterer`.
        Input:
            None.
        Output:
            Dict[str, Any]: Từ điển gồm số mẫu `t`, `dim`, số cụm vi mô, số cụm robust,
                số cạnh kết nối, số danh tính (nếu cache sạch), dung lượng buffer và siêu tham số.
        Logic:
            Đếm nhanh số cụm robust (`ns >= ns_r`), số cạnh vô hướng và đóng gói metadata.
        """
        n_robust = sum(1 for count in self._ns.values() if count >= self.ns_r)
        return {
            "t": self.t,
            "dim": self.dim,
            "n_micro_clusters": self._n_clusters,
            "n_robust_clusters": n_robust,
            "n_connections": self.n_connections,
            "n_clusters": len(self._identity_components) if not self._is_dirty else None,
            "capacity": self._capacity,
            "is_dirty": self._is_dirty,
            "params": {
                "thr_f": self.thr_f,
                "thr_wc": self.thr_wc,
                "thr_sc": self.thr_sc,
                "ns_r": self.ns_r,
                "nc_r": self.nc_r,
                "normalize_inputs": self.normalize_inputs,
                "store_sample_indices": self.store_sample_indices,
                "assign_noise": self.assign_noise,
            },
        }

    @property
    def n_micro_clusters(self) -> int:
        """Trả về số lượng cụm vi mô đang hoạt động (K)."""
        return self._n_clusters

    @property
    def n_connections(self) -> int:
        """Trả về tổng số cạnh kết nối vô hướng hiện có trong đồ thị cụm."""
        return sum(len(nbrs) for nbrs in self._adj.values()) // 2

    @property
    def n_clusters(self) -> int:
        """Trả về tổng số danh tính (thành phần liên thông), tự động recluster nếu dirty."""
        if self._is_dirty:
            self.recluster()
        return len(self._identity_components)
