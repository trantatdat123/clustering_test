"""Pure-PyTorch Online Gaussian Mixture-based Clustering (OGMC).

Implements the algorithm from:
    David Montero, Naiara Aginako, Basilio Sierra, Marcos Nieto (2021),
    "Efficient Large-Scale Face Clustering Using an Online Mixture of Gaussians"
    (arXiv:2103.17272v1)

and the optimized specification in `instructions/ogmc.md`, including:
- BLAS GEMV (`torch.mv`) + squared threshold comparisons (no `sqrt` over K clusters).
- Minimized CPU/GPU synchronization via on-device `min` and candidate filtering.
- Dual contiguous buffers (`_centroids_buf`, `_sc_buf`) with O(1) swap-with-last deletion.
- Fixes for 5 paper/flowchart errata (inverted threshold inequality on page 7, missing
  `m_rob` guard on the `thr_sc` branch, Fig. 7 premature exit, edge inheritance on
  fusion, and zero-norm safeguard).
- Lazy non-recursive BFS connected components + O(M) contingency-table BCubed.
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
# Module-level Evaluation & Grid-Search Tuning Utilities (Section 4.8)
# ======================================================================


def _to_1d_int_list(labels: _LabelSeq, name: str) -> List[int]:
    """Convert a 1D label sequence or tensor into a Python list of ints.

    Purpose:
        Normalize label inputs for `bcubed_fmeasure` and `tune_ogmc_grid`.
    Input:
        labels (Sequence[int] | torch.Tensor): 1D label sequence.
        name (str): Parameter name for error reporting.
    Output:
        List[int]: Python list of M integer labels.
    Logic:
        1. If `labels` is a `torch.Tensor`: validate `ndim == 1`, detach to CPU, and `.tolist()`.
        2. Otherwise: coerce each element to `int`.
    """
    if isinstance(labels, torch.Tensor):
        if labels.ndim != 1:
            raise ValueError(
                f"{name} must be a 1D tensor, got shape {tuple(labels.shape)}."
            )
        return [int(v) for v in labels.detach().cpu().tolist()]
    return [int(v) for v in labels]


def bcubed_fmeasure(
    true_labels: _LabelSeq,
    pred_labels: _LabelSeq,
) -> Tuple[float, float, float]:
    """Compute BCubed (Precision, Recall, F-Measure) in O(M) time.

    Purpose:
        Evaluate clustering quality per Eq. 10 of the OGMC paper using a sparse
        contingency table for linear O(M) complexity instead of O(M^2).
    Input:
        true_labels (Sequence[int] | torch.Tensor): 1D ground-truth identity labels of length M.
        pred_labels (Sequence[int] | torch.Tensor): 1D predicted cluster labels of length M.
    Output:
        Tuple[float, float, float]: `(precision, recall, f_measure)` in [0.0, 1.0].
            Returns `(0.0, 0.0, 0.0)` when M == 0.
    Logic:
        1. Convert both inputs to list[int] and verify matching length M.
        2. Single pass over pairs `(g, c)` to accumulate `true_counts[g]`, `pred_counts[c]`,
           and `pair_counts[(g, c)] = |G_g intersect C_c|`.
        3. Apply the closed-form identities:
           `P = (1/M) * sum(n_{g,c}^2 / |C_c|)` and `R = (1/M) * sum(n_{g,c}^2 / |G_g|)`.
        4. Compute `F = 2 * P * R / (P + R)` (or `0.0` if `P + R == 0`).
    """
    y_true = _to_1d_int_list(true_labels, "true_labels")
    y_pred = _to_1d_int_list(pred_labels, "pred_labels")

    m = len(y_true)
    if m != len(y_pred):
        raise ValueError(
            f"true_labels and pred_labels must have equal length, got {m} and {len(y_pred)}."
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
    """Generate discrete grid values within [low, high] spaced by `step`.

    Purpose:
        Produce search coordinates for `tune_ogmc_grid` without floating-point accumulation drift.
    Input:
        low (float): Lower bound (clamped to [0.0, 2.0]).
        high (float): Upper bound (clamped to [0.0, 2.0]).
        step (float): Positive step size.
    Output:
        List[float]: Ascending grid values rounded to 6 decimal places.
    Logic:
        1. Clamp `[low, high]` to `[0.0, 2.0]`.
        2. Compute `n_steps = floor((hi - lo) / step + 1e-9)` and emit `round(lo + k * step, 6)`
           up to `hi`.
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
    """Tune all 5 OGMC hyperparameters via 2-stage coarse-to-fine grid search.

    Purpose:
        Reproduce the tuning protocol from Section IV-A (page 7) of the paper (with the
        corrected constraint `thr_sc < thr_f < thr_wc`) to maximize BCubed F-Measure.
    Input:
        X (torch.Tensor): 2D feature matrix of shape `(M, d)`.
        true_labels (Sequence[int] | torch.Tensor): 1D ground-truth labels of length M.
        thr_range (Tuple[float, float]): Initial search range `(min_thr, max_thr)` in [0.0, 2.0].
        init_step (float): Round-1 step size (default 0.1; halved each round).
        n_rounds (int): Number of Stage-1 refinement rounds (default 4 -> final step 0.0125).
        ns_r_grid (Sequence[int]): Candidate `ns_r` values for Stage 2 (default 3..6).
        nc_r_grid (Sequence[int]): Candidate `nc_r` values for Stage 2 (default 5..25 step 5).
        normalize_inputs (bool): Whether to L2-normalize `X` before searching.
        device (str): Target compute device (`"cpu"` or `"cuda"`).
        dtype (torch.dtype): Floating-point tensor dtype.
    Output:
        Dict[str, Any]: Best configuration dictionary with keys:
            `thr_f`, `thr_wc`, `thr_sc`, `ns_r`, `nc_r`,
            `best_fmeasure`, `best_precision`, `best_recall`.
    Logic:
        1. Validate inputs and pre-normalize `X` once on `(device, dtype)`.
        2. Stage 1: Fix `ns_r = 4, nc_r = 10`, run `n_rounds` rounds halving `step` each round
           over triples satisfying `0 <= thr_sc < thr_f < thr_wc <= 2`, narrowing bounds around
           the best triple.
        3. Stage 2: Fix `(thr_f*, thr_wc*, thr_sc*)`, sweep `ns_r_grid x nc_r_grid`, and return
           the configuration achieving the highest BCubed F-Measure.
    """
    if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
        raise ValueError(f"X must be a non-empty 2D tensor, got shape {tuple(X.shape)}.")
    y_true = _to_1d_int_list(true_labels, "true_labels")
    if len(y_true) != X.shape[0]:
        raise ValueError(
            f"Number of labels ({len(y_true)}) does not match rows in X ({X.shape[0]})."
        )
    if not (0.0 <= thr_range[0] < thr_range[1] <= 2.0):
        raise ValueError(f"thr_range must satisfy 0 <= low < high <= 2, got {thr_range}.")
    if init_step <= 0.0:
        raise ValueError(f"init_step must be > 0, got {init_step}.")
    if n_rounds < 1:
        raise ValueError(f"n_rounds must be >= 1, got {n_rounds}.")
    if not ns_r_grid or not nc_r_grid:
        raise ValueError("ns_r_grid and nc_r_grid must not be empty.")

    dev = torch.device(device)
    X_prep = X.detach().to(device=dev, dtype=dtype)
    if not torch.isfinite(X_prep).all():
        raise ValueError("X contains NaN or Inf values.")
    if normalize_inputs:
        norms = torch.linalg.norm(X_prep, dim=1, keepdim=True)
        if bool((norms <= _NORM_EPS).any().item()):
            raise ValueError("X contains a zero-norm vector and cannot be L2-normalized.")
        X_prep = X_prep / norms

    dim = int(X_prep.shape[1])

    # Initial search windows for the 3 distance thresholds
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
                "No valid threshold triple satisfied thr_sc < thr_f < thr_wc; "
                "widen thr_range or decrease init_step."
            )

        b_sc, b_f, b_wc = best_thrs
        sc_bounds = (max(0.0, b_sc - step), min(2.0, b_sc + step))
        f_bounds = (max(0.0, b_f - step), min(2.0, b_f + step))
        wc_bounds = (max(0.0, b_wc - step), min(2.0, b_wc + step))
        step *= 0.5

    assert best_thrs is not None
    opt_sc, opt_f, opt_wc = best_thrs

    # Stage 2: Sweep (ns_r, nc_r) grid with the 3 distance thresholds fixed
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
# Core OGMC Clusterer (Montero et al., 2021)
# ======================================================================


@ClustererFactory.register("ogmc", "ogmm")
class OGMC(BaseClusterer):
    """Optimized pure-PyTorch Online Gaussian Mixture-based Clustering (OGMC).

    Represents each identity as a connected graph of L2-normalized micro-clusters on
    the unit hypersphere S^{d-1}, combining Robust/Non-robust tiering with two stages:
    Stage 1 (Sample Clustering) and Stage 2 (Cluster Reclustering).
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
        """Initialize the OGMC model, validate hyperparameters, and allocate initial state.

        Purpose:
            Validate all hyperparameters (preventing the inverted inequality erratum on page 7
            of the paper), precompute squared thresholds, and initialize empty buffers and graph.
        Input:
            dim (Optional[int]): Feature dimensionality d (inferred from first sample if None).
            thr_f (float): Euclidean fusion threshold in [0.0, 2.0].
            thr_wc (float): Weak connection threshold (Robust <-> Non-robust), >= thr_f and <= 2.0.
            thr_sc (float): Strong connection threshold (Robust <-> Robust) in [0.0, 2.0].
            ns_r (int): Minimum sample count to classify a cluster as Robust (>= 1).
            nc_r (int): Maximum connections allowed for a Robust cluster (>= 1).
            normalize_inputs (bool): Automatically L2-normalize inputs (default True).
            store_sample_indices (bool): Whether to track per-cluster `sIdx` lists.
            assign_noise (bool): In `predict`, return -1 if nearest distance > `thr_wc`.
            validate_input (bool): Validate finiteness, dimensionality, and non-zero norm.
            initial_capacity (int): Initial buffer row capacity (>= 1).
            device (str): Target device (`"cpu"` or `"cuda"`).
            dtype (torch.dtype): Floating-point dtype for tensor buffers.
            event_bus (Optional[ClusterEventBus]): Event bus for BaseClusterer observers.
        Output:
            None. Raises `ValueError` if any hyperparameter is invalid.
        Logic:
            1. Validate domain constraints and `thr_wc >= thr_f`.
            2. Precompute `thr_f_sq`, `thr_wc_sq`, `thr_sc_sq`, `max_thr_sq`.
            3. Initialize empty tensor buffers, bidirectional ID <-> row maps, adjacency graph
               `_adj`, and lazy query/prediction caches.
        """
        if dim is not None and dim < 1:
            raise ValueError(f"dim must be >= 1 or None, got {dim}.")
        for name, val in (("thr_f", thr_f), ("thr_wc", thr_wc), ("thr_sc", thr_sc)):
            if not (0.0 <= float(val) <= 2.0):
                raise ValueError(f"{name} must be in [0.0, 2.0], got {val}.")
        if float(thr_wc) < float(thr_f):
            raise ValueError(
                f"thr_wc ({thr_wc}) must be >= thr_f ({thr_f}) so the weak-connection branch "
                "is reachable (page 7 of the paper inverted the inequality; experiments use "
                "thr_sc < thr_f < thr_wc)."
            )
        if int(ns_r) < 1:
            raise ValueError(f"ns_r must be >= 1, got {ns_r}.")
        if int(nc_r) < 1:
            raise ValueError(f"nc_r must be >= 1, got {nc_r}.")
        if int(initial_capacity) < 1:
            raise ValueError(f"initial_capacity must be >= 1, got {initial_capacity}.")

        super().__init__(event_bus=event_bus)

        # Hyperparameters and precomputed squared thresholds (avoids sqrt on hot paths)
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

        # Online state: dual contiguous device buffers + CPU graph metadata
        self.t: int = 0
        self._next_id: int = 0
        self._n_clusters: int = 0
        self._capacity: int = self.initial_capacity

        self._centroids_buf: Optional[torch.Tensor] = None  # Normalized C*, shape (capacity, d)
        self._sc_buf: Optional[torch.Tensor] = None         # Running sum SC, shape (capacity, d)

        # Bidirectional mapping between permanent cluster_id and physical buffer row index
        self._id_to_row: Dict[int, int] = {}
        self._row_to_id: List[int] = []
        self._ns: Dict[int, int] = {}
        self._s_idx: Dict[int, List[int]] = {}
        # Symmetric undirected graph: u_id -> {v_id: dist_sq}
        self._adj: Dict[int, Dict[int, float]] = {}

        # Lazy caches for identity extraction and prediction
        self._is_dirty: bool = True
        self._identity_components: List[List[int]] = []
        self._cid_to_identity: Dict[int, int] = {}
        self._row_identity_labels: Optional[torch.Tensor] = None

    # ------------------------------------------------------------------
    # Input Preparation & Contiguous Buffer Management (Section 4.1)
    # ------------------------------------------------------------------

    @staticmethod
    def _safe_normalize(
        v: torch.Tensor,
        fallback: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """L2-normalize a 1D vector with zero-norm degeneration protection.

        Purpose:
            Safely project centroids `C* = SC / ||SC||_2` (Eq. 8) without producing NaN
            when antipodal vectors cancel to norm <= 1e-12.
        Input:
            v (torch.Tensor): 1D vector of shape `(d,)` to normalize.
            fallback (Optional[torch.Tensor]): Fallback vector returned when `||v||_2 <= 1e-12`.
        Output:
            torch.Tensor: Unit vector of shape `(d,)` (or cloned `fallback` on degeneration).
        Logic:
            1. Compute L2 norm `norm = torch.linalg.norm(v)`.
            2. If `norm <= _NORM_EPS`, return a clone of `fallback` (or `v`).
            3. Otherwise return `v / norm`.
        """
        norm = torch.linalg.norm(v)
        if float(norm.item()) <= _NORM_EPS:
            return fallback.clone() if fallback is not None else v.clone()
        return v / norm

    def _prepare_point(self, x: torch.Tensor) -> torch.Tensor:
        """Validate, transfer, and L2-normalize a single 1D input sample.

        Purpose:
            Move `x` to `(self.device, self.dtype)`, check finiteness, and project onto
            the unit hypersphere S^{d-1} as assumed by Eq. 8 and Eq. 9.
        Input:
            x (torch.Tensor): 1D feature vector of shape `(d,)`.
        Output:
            torch.Tensor: Clean 1D vector of shape `(d,)` on `(self.device, self.dtype)`.
        Logic:
            1. Detach from autograd; if `validate_input=True`, check `ndim == 1`, non-empty,
               matching `self.dim`, and finite entries.
            2. Call `.to()` only when device or dtype differs to avoid redundant copies.
            3. If `normalize_inputs=True`, divide by L2 norm (raising `ValueError` on zero norm).
        """
        if not isinstance(x, torch.Tensor):
            x = torch.as_tensor(x, device=self.device, dtype=self.dtype)
        else:
            x = x.detach()

        if self.validate_input:
            if x.ndim != 1:
                raise ValueError(f"Input sample x must be a 1D tensor, got shape {tuple(x.shape)}.")
            if x.numel() == 0:
                raise ValueError("Input sample x must not be empty.")
            if self.dim is not None and int(x.shape[0]) != self.dim:
                raise ValueError(
                    f"Input sample dim ({x.shape[0]}) does not match model dim ({self.dim})."
                )

        if x.device != self.device or x.dtype != self.dtype:
            x = x.to(device=self.device, dtype=self.dtype)

        if self.validate_input and not bool(torch.isfinite(x).all().item()):
            raise ValueError("Input sample x contains NaN or Inf values.")

        if self.normalize_inputs:
            norm = torch.linalg.norm(x)
            if float(norm.item()) <= _NORM_EPS:
                if self.validate_input:
                    raise ValueError("Cannot L2-normalize a zero-norm vector.")
                return x
            return x / norm
        return x

    def _prepare_batch(self, X: torch.Tensor) -> torch.Tensor:
        """Validate, transfer, and L2-normalize a 2D batch in a single vectorized pass.

        Purpose:
            Transfer and L2-normalize the full `(B, d)` matrix once prior to sequential
            `update_batch` processing or chunked `predict_batch` inference.
        Input:
            X (torch.Tensor): 2D feature matrix of shape `(B, d)`.
        Output:
            torch.Tensor: 2D matrix of shape `(B, d)` on `(self.device, self.dtype)`.
        Logic:
            1. Check `ndim == 2`, `d > 0`, and match against `self.dim` (if known).
            2. Transfer the entire matrix to `(self.device, self.dtype)` once.
            3. If `validate_input=True`, verify all entries are finite.
            4. If `normalize_inputs=True`, normalize all rows along `dim=1`.
        """
        if not isinstance(X, torch.Tensor):
            X = torch.as_tensor(X, device=self.device, dtype=self.dtype)
        else:
            X = X.detach()

        if X.ndim != 2:
            raise ValueError(f"Batch X must be a 2D tensor, got shape {tuple(X.shape)}.")
        if X.shape[1] == 0:
            raise ValueError("Feature dimension of X must be > 0.")
        if self.validate_input and self.dim is not None and int(X.shape[1]) != self.dim:
            raise ValueError(
                f"Feature dim of X ({X.shape[1]}) does not match model dim ({self.dim})."
            )

        if X.device != self.device or X.dtype != self.dtype:
            X = X.to(device=self.device, dtype=self.dtype)

        if X.shape[0] == 0:
            return X

        if self.validate_input and not bool(torch.isfinite(X).all().item()):
            raise ValueError("Batch X contains NaN or Inf values.")

        if self.normalize_inputs:
            norms = torch.linalg.norm(X, dim=1, keepdim=True)
            if self.validate_input and bool((norms <= _NORM_EPS).any().item()):
                raise ValueError("Batch X contains at least one zero-norm vector.")
            return X / norms.clamp_min(_NORM_EPS)
        return X

    def _ensure_capacity(self) -> None:
        """Double capacity of the dual buffers `_centroids_buf` and `_sc_buf` when full.

        Purpose:
            Guarantee amortized O(1) cluster insertion and avoid per-point `torch.cat`
            fragmentation in RAM/VRAM.
        Input:
            None (uses `_n_clusters`, `_capacity`, and `dim`).
        Output:
            None (updates `_centroids_buf`, `_sc_buf`, and `_capacity` in-place).
        Logic:
            1. Return early if `_n_clusters < _capacity`.
            2. Allocate new buffers of size `2 * _capacity` and copy `[:_n_clusters]`.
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
        """Shrink buffers with hysteresis when active clusters drop below 1/4 of capacity.

        Purpose:
            Reclaim excess memory after heavy fusion waves while preventing allocation
            thrashing via the `< capacity // 4` hysteresis threshold.
        Input:
            None.
        Output:
            None (shrinks `_centroids_buf`, `_sc_buf`, and `_capacity` if triggered).
        Logic:
            1. Check `_capacity > initial_capacity` and `_n_clusters < _capacity // 4`.
            2. Reallocate to `max(initial_capacity, _capacity // 2)` and copy live rows.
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
        """Create a new micro-cluster from `x_norm` and append it to the contiguous buffers.

        Purpose:
            Initialize a micro-cluster with `ns = 1`, `SC = C* = x_norm`, assign a
            monotonically increasing `cluster_id`, and emit `"cluster_created"`.
        Input:
            x_norm (torch.Tensor): Prepared 1D feature vector of shape `(d,)`.
            sample_id (int): Sample index assigned to the new cluster.
        Output:
            int: Newly allocated permanent `cluster_id`.
        Logic:
            1. Allocate initial buffers if this is the first cluster (inferring `self.dim` if None).
            2. Call `_ensure_capacity()` to guarantee space.
            3. Store `x_norm` at row `_n_clusters` in both `_centroids_buf` and `_sc_buf`.
            4. Register `_id_to_row`, `_row_to_id`, `_ns`, `_adj`, and `_s_idx` (if enabled).
            5. Emit `"cluster_created"` and return `cid`.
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
        """Physically remove cluster `cid` in O(1) via swap-with-last without shifting IDs.

        Purpose:
            Compact the physical buffer by copying the last row into the deleted slot while
            updating bidirectional ID maps so every `cluster_id` in `_adj` remains invariant.
        Input:
            cid (int): Cluster ID to delete.
        Output:
            None.
        Logic:
            1. Symmetrically detach all edges incident to `cid`, then delete `cid` from
               `_adj`, `_ns`, and `_s_idx`.
            2. Pop `del_row = _id_to_row.pop(cid)` and `last_cid = _row_to_id.pop()`.
            3. If `del_row != last_row`: copy `last_row` over `del_row` in both buffers and
               update `_id_to_row[last_cid] = del_row`, `_row_to_id[del_row] = last_cid`.
            4. Decrement `_n_clusters -= 1` and call `_maybe_shrink()`.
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
    # Graph Operations & Connection Validation (Section 4.2)
    # ------------------------------------------------------------------

    def _set_edge(self, u: int, v: int, dist_sq: float) -> None:
        """Insert or update the symmetric undirected edge `(u, v)` with squared distance weight.

        Purpose:
            Maintain the loopless symmetric graph invariant (`u != v`, `_adj[u][v] == _adj[v][u]`).
        Input:
            u (int): First cluster ID.
            v (int): Second cluster ID.
            dist_sq (float): Squared Euclidean distance between centroids.
        Output:
            None.
        Logic:
            Ignore self-loops (`u == v`); otherwise write `dist_sq` to both directions in `_adj`.
        """
        if u == v:
            return
        self._adj[u][v] = dist_sq
        self._adj[v][u] = dist_sq

    def _remove_edge(self, u: int, v: int) -> None:
        """Symmetrically remove edge `(u, v)` from `_adj`.

        Purpose:
            Detach both endpoints cleanly so no one-sided dangling edges remain.
        Input:
            u (int): First cluster ID.
            v (int): Second cluster ID.
        Output:
            None.
        Logic:
            Pop `v` from `_adj[u]` and `u` from `_adj[v]` if present.
        """
        adj_u = self._adj.get(u)
        if adj_u is not None:
            adj_u.pop(v, None)
        adj_v = self._adj.get(v)
        if adj_v is not None:
            adj_v.pop(u, None)

    def _pair_dist_sq(self, u: int, v: int) -> float:
        """Compute squared Euclidean distance between normalized centroids of `u` and `v`.

        Purpose:
            Apply Eq. 9: `d^2(C*_u, C*_v) = max(0, 2 - 2 * <C*_u, C*_v>)` when revalidating
            incident edge distances inside `_check_connections`.
        Input:
            u (int): First cluster ID.
            v (int): Second cluster ID.
        Output:
            float: Squared Euclidean distance in [0.0, 4.0].
        Logic:
            Look up centroid rows in `_centroids_buf`, compute `torch.dot`, and clamp >= 0.
        """
        assert self._centroids_buf is not None
        cu = self._centroids_buf[self._id_to_row[u]]
        cv = self._centroids_buf[self._id_to_row[v]]
        cos_sim = float(torch.dot(cu, cv).item())
        return max(0.0, 2.0 - 2.0 * cos_sim)

    def _check_connections(self, u_id: int) -> None:
        """Revalidate edge distances and enforce degree caps around cluster `u_id` (Section III-C, III-E).

        Purpose:
            Maintain all graph invariants after `u_id` moves or gains new edges:
            (1) refresh actual squared distances, (2) drop stale or rule-violating edges,
            and (3) prune weakest (largest-distance) edges whenever degree exceeds `nc_r`
            (robust) or `1` (non-robust) on `u_id` or its affected neighbors.
        Input:
            u_id (int): ID of the updated, fused, or newly connected cluster.
        Output:
            None.
        Logic:
            1. Record `affected = [u_id] + list(_adj[u_id].keys())` prior to mutation.
            2. For every neighbor `v_id` of `u_id`: recompute `d_sq = _pair_dist_sq(u_id, v_id)`.
               Valid iff `(u_rob and v_rob and d_sq <= thr_sc_sq)` or
               `(u_rob != v_rob and d_sq <= thr_wc_sq)`. Update or remove accordingly.
            3. For every `cid` in `affected`: if degree exceeds `limit` (`nc_r` if robust else `1`),
               sort neighbors deterministically by `(dist_sq, nbr_id)` and remove weakest excess edges.
        """
        if u_id not in self._ns:
            return

        affected = [u_id] + list(self._adj[u_id].keys())
        u_rob = self._ns[u_id] >= self.ns_r

        # Step 1: Refresh distances and remove invalidated edges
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

        # Step 2: Prune largest-distance edges if any affected cluster exceeds its degree cap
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
    # Cluster Fusion, Stage 2 (Reclustering) & Stage 1 (Sample Clustering)
    # ------------------------------------------------------------------

    def _fuse_clusters(self, u_id: int, m_id: int) -> int:
        """Fuse absorbed cluster `m_id` into target cluster `u_id` per Eq. 8.

        Purpose:
            Sum feature accumulators `SC`, renormalize centroid `C*`, merge sample counts `ns`
            and `sIdx` lists, inherit `m_id`'s existing connections onto `u_id`, physically
            delete `m_id`, and emit `"cluster_merged"`.
        Input:
            u_id (int): Surviving target cluster ID.
            m_id (int): Cluster ID to be merged into `u_id` and deleted.
        Output:
            int: Returns `u_id`.
        Logic:
            1. Add `_sc_buf[m_row]` into `_sc_buf[u_row]` in-place and renormalize `_centroids_buf[u_row]`.
            2. Merge `_ns` and `_s_idx` (when stored).
            3. Transfer `m_id`'s neighbors (excluding `u_id` and existing edges) to `u_id` so
               `_check_connections(u_id)` at the end of Stage 2 revalidates them against the new centroid.
            4. Delete `m_id` via `_delete_cluster(m_id)` and emit `"cluster_merged"`.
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

        # Inherit m_id's connections onto u_id before deleting m_id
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
        """Stage 2 (Cluster Reclustering): iteratively recluster updated cluster `u_id`.

        Purpose:
            Execute the corrected Fig. 7 flowchart (explicit `m_rob` check on the `thr_sc`
            branch and full candidate traversal within `max_thr_sq` to avoid premature exits).
        Input:
            u_id (int): ID of the cluster updated in Stage 1.
        Output:
            None.
        Logic:
            1. Loop while `_n_clusters > 1` and a fusion occurred (`fused == True`):
               a. Compute squared distances from `C*[u_id]` to all active centroids via `torch.mv`
                  on device, masking `dist_sq[u_row] = inf`.
               b. Filter candidates with `dist_sq <= max_thr_sq` on device and sort ascending.
               c. Iterate over sorted `(m_id, d_sq)`:
                  - If `u_id` is non-robust: fuse if `d_sq <= thr_f_sq` (restart loop);
                    else weak-connect if `d_sq <= thr_wc_sq and m_rob` and break.
                  - If `u_id` is robust: fuse if `d_sq <= thr_f_sq and not m_rob` (restart loop);
                    else strong-connect if `d_sq <= thr_sc_sq and m_rob`, or weak-connect if
                    `d_sq <= thr_wc_sq and not m_rob` (continue scanning candidates).
            2. Finish with `_check_connections(u_id)` to refresh distances and enforce degree limits.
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
                    # Fig. 7 left branch: u_id is Non-robust
                    if d_sq <= self.thr_f_sq:
                        u_id = self._fuse_clusters(u_id, m_id)
                        fused = True
                        break
                    if d_sq <= self.thr_wc_sq and m_rob:
                        self._set_edge(u_id, m_id, float(d_sq))
                        break  # Non-robust connects to at most 1 nearest robust cluster
                else:
                    # Fig. 7 right branch: u_id is Robust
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
        """Core Stage 1 + Stage 2 update kernel for an already prepared and normalized vector.

        Purpose:
            Separate core clustering logic from validation/normalization so `update_batch`
            avoids redundant per-sample checks.
        Input:
            x_norm (torch.Tensor): Prepared 1D vector of shape `(d,)` on `(device, dtype)`.
            sid (int): Sample index to record.
        Output:
            int: Micro-cluster ID receiving `x_norm`.
        Logic:
            1. Increment `self.t += 1` and mark `self._is_dirty = True`.
            2. If `_n_clusters == 0`, create the first cluster via `_add_cluster`.
            3. Stage 1 Expectation: compute `dist_sq` via `torch.mv` and find `(min_d_sq, min_row)`.
            4. Stage 1 Maximization (Fig. 6):
               - If `d_min_sq <= thr_f_sq`: accumulate `x_norm` into `min_cid`, renormalize
                 centroid, increment `ns`, append `sIdx`, and trigger Stage 2 reclustering.
               - Otherwise: create `new_cid`; if `d_min_sq <= thr_wc_sq` and `min_cid` is robust,
                 weak-connect `(new_cid, min_cid)` and call `_check_connections(min_cid)`.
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
        """Process a single incoming embedding online (Stage 1 + Stage 2).

        Purpose:
            Standard streaming entry point for feeding one feature vector into OGMC.
        Input:
            x (torch.Tensor): 1D feature vector of shape `(d,)`.
            sample_id (Optional[int]): Custom sample ID; defaults to 0-based `self.t`.
        Output:
            int: Micro-cluster ID containing the processed sample.
        Logic:
            1. Validate and L2-normalize `x` via `_prepare_point(x)`.
            2. Resolve `sid` and delegate to `_update_prepared(x_norm, sid)`.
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
        """Process a 2D batch sequentially with one-shot vectorized device transfer and normalization.

        Purpose:
            Eliminate repeated `.to()` and L2-normalization overhead on batch ingestion while
            preserving exact sequential online clustering semantics.
        Input:
            X (torch.Tensor): 2D feature matrix of shape `(B, d)`.
            sample_ids (Optional[Sequence[int]]): Optional sequence of B sample IDs.
        Output:
            None.
        Logic:
            1. Prepare and normalize `X` once via `_prepare_batch(X)`.
            2. Validate `sample_ids` length if provided.
            3. Iterate `i = 0 .. B - 1` calling `_update_prepared(X_norm[i], sid_i)`.
        """
        X_norm = self._prepare_batch(X)
        batch_size = int(X_norm.shape[0])
        if sample_ids is not None and len(sample_ids) != batch_size:
            raise ValueError(
                f"Length of sample_ids ({len(sample_ids)}) does not match batch size ({batch_size})."
            )

        if sample_ids is None:
            base_sid = self.t
            for i in range(batch_size):
                self._update_prepared(X_norm[i], base_sid + i)
        else:
            for i in range(batch_size):
                self._update_prepared(X_norm[i], int(sample_ids[i]))

    # ------------------------------------------------------------------
    # Lazy Identity Extraction (Iterative BFS) & Prediction (Section 4.7)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def recluster(self, force: bool = False) -> List[List[int]]:
        """Extract connected components of the micro-cluster graph via iterative BFS.

        Purpose:
            Group connected micro-clusters into deterministic identities without risking Python
            `RecursionError`, and populate `_cid_to_identity` and `_row_identity_labels` caches.
        Input:
            force (bool): Recompute even when `_is_dirty == False`.
        Output:
            List[List[int]]: Sorted list of connected components (each sorted ascending by `cluster_id`).
        Logic:
            1. Return cached components immediately if clean and not forced.
            2. Clear caches and return `[]` if graph is empty.
            3. Traverse `sorted(_ns.keys())` using iterative `deque` BFS to collect and sort components.
            4. Map each component to identity label `0 .. I - 1` and build `_row_identity_labels`
               aligned with buffer rows `0 .. _n_clusters - 1`.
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
        """Extract grouped `sample_id` lists for every discovered identity (Section III-E).

        Purpose:
            Merge `sIdx` across all micro-clusters within each connected component to produce
            the final partition of processed samples.
        Input:
            None (requires `store_sample_indices=True`).
        Output:
            List[List[int]]: List of sorted sample ID lists per identity.
        Logic:
            1. Raise `RuntimeError` if `store_sample_indices` is False.
            2. Call `comps = self.recluster()` and union/sort `_s_idx[cid]` for each component.
        """
        if not self.store_sample_indices:
            raise RuntimeError(
                "get_identities() requires store_sample_indices=True when initializing OGMC."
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
        """Return a 1D identity label tensor of shape `(t,)` for samples indexed `0 .. t - 1`.

        Purpose:
            Provide direct predicted label arrays for BCubed F-Measure / ARI / NMI evaluation.
        Input:
            None (requires `store_sample_indices=True` and sample IDs in `0 .. t - 1`).
        Output:
            torch.Tensor: 1D CPU `torch.long` tensor of shape `(self.t,)`.
        Logic:
            1. Fetch identity groupings via `get_identities()`.
            2. Fill `labels[sid] = identity_idx` for every sample ID.
        """
        identities = self.get_identities()
        labels = torch.full((self.t,), -1, dtype=torch.long)
        for identity_idx, sample_list in enumerate(identities):
            for sid in sample_list:
                if not (0 <= sid < self.t):
                    raise ValueError(
                        f"sample_id={sid} is outside [0, {self.t - 1}]; "
                        "use get_identities() for custom sample IDs."
                    )
                labels[sid] = identity_idx
        return labels

    @torch.no_grad()
    def get_micro_clusters(
        self,
    ) -> Tuple[List[int], Optional[torch.Tensor], List[int], Dict[int, Dict[int, float]]]:
        """Return a defensive snapshot of all active micro-clusters and the Euclidean edge graph.

        Purpose:
            Support testing, diagnostics, and visualization of centroids and edges (mirroring
            `DBSTREAM.get_micro_clusters`).
        Input:
            None.
        Output:
            Tuple[List[int], Optional[torch.Tensor], List[int], Dict[int, Dict[int, float]]]:
                `(cluster_ids, centroids_copy, sample_counts, euclidean_adj)`.
        Logic:
            Return `([], None, [], {})` when empty; otherwise clone active centroids, copy counts,
            and convert stored squared distances back via `sqrt(dist_sq)`.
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
        """Predict the identity label of a single query vector without mutating model state.

        Purpose:
            Find the nearest micro-cluster via GEMV on the unit sphere and map to its cached
            identity label; return `-1` when empty or classified as noise (`assign_noise=True`).
        Input:
            x (torch.Tensor): 1D feature vector of shape `(d,)`.
        Output:
            int: Identity label (>= 0) or `-1` if empty / distance exceeds `thr_wc`.
        Logic:
            1. Refresh identity cache via `recluster()` if dirty; return `-1` if empty.
            2. Normalize `x_norm = _prepare_point(x)` and compute `dist_sq` via `torch.mv`.
            3. Return `-1` if `assign_noise` and `min_d_sq > thr_wc_sq`; else return mapped label.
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
        """Predict identity labels for a 2D batch in memory-bounded chunks.

        Purpose:
            Compute chunked matrix products `(chunk @ C*^T)` to avoid allocating giant
            `(B, K)` distance matrices when both `B` and `K` are large.
        Input:
            X (torch.Tensor): 2D query matrix of shape `(B, d)`.
            chunk_size (int): Rows per chunk (>= 1, default 4096).
        Output:
            torch.Tensor: 1D `torch.long` tensor of shape `(B,)` on `self.device`.
        Logic:
            1. Validate `chunk_size >= 1` and refresh `recluster()` if dirty.
            2. Prepare `X_norm = _prepare_batch(X)`; handle empty batch or empty model.
            3. For each chunk, compute squared distances, take row-wise argmin, look up
               `_row_identity_labels`, and mask distances > `thr_wc_sq` with `-1` if `assign_noise`.
        """
        if chunk_size < 1:
            raise ValueError(f"chunk_size must be >= 1, got {chunk_size}.")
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
    # BaseClusterer Adapters & Properties (Section 7)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def process_point(
        self, x: torch.Tensor, predict: bool = False, **kwargs: Any
    ) -> int:
        """Streaming adapter compatible with the `BaseClusterer` / `OnlineClusterer` interface.

        Purpose:
            Update online state with `x` without forcing `recluster()` unless `predict=True`,
            preserving optimal streaming throughput.
        Input:
            x (torch.Tensor): 1D feature vector of shape `(d,)`.
            predict (bool): Whether to return the identity label immediately after updating.
            **kwargs: Optional `sample_id` forwarded to `update`.
        Output:
            int: Identity label if `predict=True`, otherwise `-1`.
        Logic:
            Call `self.update(x, sample_id=kwargs.get("sample_id"))`, then return
            `self.predict_one(x)` if `predict=True`, else `-1`.
        """
        self.update(x, sample_id=kwargs.get("sample_id"))
        return self.predict_one(x) if predict else -1

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> int:
        """Alias compatible with `OnlineClusterer.predict`, forwarding to `predict_one(x)`.

        Purpose:
            Maintain a consistent prediction method name across `clustering_test` clusterers.
        Input:
            x (torch.Tensor): 1D feature vector of shape `(d,)`.
        Output:
            int: Predicted identity label or `-1`.
        Logic:
            Delegate directly to `self.predict_one(x)`.
        """
        return self.predict_one(x)

    def get_state(self) -> Dict[str, Any]:
        """Return a summary dictionary of the current OGMC model state.

        Purpose:
            Support logging, streaming diagnostics, and the `BaseClusterer` contract.
        Input:
            None.
        Output:
            Dict[str, Any]: Sample count `t`, `dim`, micro-cluster / robust / connection /
                identity counts, buffer capacity, dirty flag, and hyperparameters.
        Logic:
            Count robust micro-clusters (`ns >= ns_r`), undirected edges, and package metadata.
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
        """Return the number of active micro-clusters (K)."""
        return self._n_clusters

    @property
    def n_connections(self) -> int:
        """Return the total number of undirected edges currently in the cluster graph."""
        return sum(len(nbrs) for nbrs in self._adj.values()) // 2

    @property
    def n_clusters(self) -> int:
        """Return the total number of identities (connected components), reclustering if dirty."""
        if self._is_dirty:
            self.recluster()
        return len(self._identity_components)
