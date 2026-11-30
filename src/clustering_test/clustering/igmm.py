from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union

from sklearn.mixture import GaussianMixture
import torch
import torch.nn.functional as F

from .base import BaseClusterer, ClustererFactory, ClusterEventBus

_LOG2 = math.log(2.0)
_LOG2_2PI_E = math.log2(2.0 * math.pi * math.e)
_ENTROPY_DENOM_EPS = 1e-8
_TIE_TOL = 1e-9

ArrayLike = Union[torch.Tensor, Sequence[Any], Any]


# ----------------------------------------------------------------------
# Sketch Memory Data Structures
# ----------------------------------------------------------------------
@dataclass
class ClusterSignature:
    """Statistical sketch signature of a Gaussian cluster B_i or local cluster C_j."""

    cluster_id: int
    n_points: int
    mean: torch.Tensor
    cov: torch.Tensor
    created_at: int
    growth_history: Dict[int, int] = field(default_factory=dict)

    def clone(self) -> ClusterSignature:
        """Return an independent deep copy with cloned tensor storage."""
        return ClusterSignature(
            cluster_id=self.cluster_id,
            n_points=self.n_points,
            mean=self.mean.clone(),
            cov=self.cov.clone(),
            created_at=self.created_at,
            growth_history=dict(self.growth_history),
        )


@dataclass
class AnomalyRecord:
    """Record tracking a retained outlier point and its Mahalanobis profiles."""

    anomaly_id: int
    point: torch.Tensor
    t_first: int
    associated_cluster_id: int
    temporal_profile: List[Tuple[int, float]] = field(default_factory=list)
    compression_profile: List[Tuple[int, float]] = field(default_factory=list)

    def clone(self) -> AnomalyRecord:
        """Return an independent deep copy with cloned tensor storage."""
        return AnomalyRecord(
            anomaly_id=self.anomaly_id,
            point=self.point.clone(),
            t_first=self.t_first,
            associated_cluster_id=self.associated_cluster_id,
            temporal_profile=list(self.temporal_profile),
            compression_profile=list(self.compression_profile),
        )


# ----------------------------------------------------------------------
# Mathematical Primitives (Corrected Formulas per Bhanderi & Bhatnagar 2024)
# ----------------------------------------------------------------------
@torch.no_grad()
def merge_gaussian_stats(
    n_a: int,
    mean_a: torch.Tensor,
    cov_a: torch.Tensor,
    n_b: int,
    mean_b: torch.Tensor,
    cov_b: torch.Tensor,
) -> Tuple[int, torch.Tensor, torch.Tensor]:
    """Merge two full-covariance Gaussian summaries (Eq. 2, corrected Eq. 3, Eq. 4).

    Parameters
    ----------
    n_a, n_b : int
        Positive point counts N_B and N_C.
    mean_a, mean_b : torch.Tensor
        Cluster mean vectors of shape ``(n,)``.
    cov_a, cov_b : torch.Tensor
        Full covariance matrices of shape ``(n, n)``.

    Returns
    -------
    Tuple[int, torch.Tensor, torch.Tensor]
        Merged ``(n_p, mean_p, cov_p)`` with symmetrized ``cov_p``.
    """
    if n_a <= 0 or n_b <= 0:
        raise ValueError(f"Cluster point counts must be > 0, got n_a={n_a}, n_b={n_b}.")
    if mean_a.ndim != 1 or mean_b.ndim != 1 or mean_a.shape != mean_b.shape:
        raise ValueError(
            f"mean_a and mean_b must be 1D tensors with matching shape, "
            f"got {tuple(mean_a.shape)} and {tuple(mean_b.shape)}."
        )
    dim = mean_a.shape[0]
    if cov_a.shape != (dim, dim) or cov_b.shape != (dim, dim):
        raise ValueError(
            f"cov_a and cov_b must have shape ({dim}, {dim}), "
            f"got {tuple(cov_a.shape)} and {tuple(cov_b.shape)}."
        )

    n_p = int(n_a) + int(n_b)
    w_a = float(n_a)
    w_b = float(n_b)
    inv_n_p = 1.0 / float(n_p)

    # Eq. 3 (corrected: divide by N_P)
    mean_p = (w_a * mean_a + w_b * mean_b) * inv_n_p

    # Eq. 4 (explicit 1D outer product to avoid scalar inner-product trap)
    diff_a = mean_a - mean_p
    diff_b = mean_b - mean_p
    cov_p = (
        w_a * cov_a
        + w_b * cov_b
        + w_a * torch.outer(diff_a, diff_a)
        + w_b * torch.outer(diff_b, diff_b)
    ) * inv_n_p

    # Enforce exact symmetry against floating-point drift
    cov_p = 0.5 * (cov_p + cov_p.T)
    return n_p, mean_p, cov_p


@torch.no_grad()
def merge_cluster_signatures(
    cluster_a: ClusterSignature,
    cluster_b: ClusterSignature,
    *,
    cluster_id: int,
    created_at: Optional[int] = None,
    merged_stats: Optional[Tuple[int, torch.Tensor, torch.Tensor]] = None,
) -> ClusterSignature:
    """Create a merged ClusterSignature combining Gaussian stats and growth history."""
    if merged_stats is None:
        n_p, mean_p, cov_p = merge_gaussian_stats(
            cluster_a.n_points,
            cluster_a.mean,
            cluster_a.cov,
            cluster_b.n_points,
            cluster_b.mean,
            cluster_b.cov,
        )
    else:
        n_p, mean_p, cov_p = merged_stats

    history = dict(cluster_a.growth_history)
    for t_key, count in cluster_b.growth_history.items():
        history[t_key] = history.get(t_key, 0) + count

    return ClusterSignature(
        cluster_id=int(cluster_id),
        n_points=n_p,
        mean=mean_p,
        cov=cov_p,
        created_at=(
            min(cluster_a.created_at, cluster_b.created_at)
            if created_at is None
            else int(created_at)
        ),
        growth_history=history,
    )


@torch.no_grad()
def gaussian_entropy(cov: torch.Tensor, cov_reg_eps: float = 1e-6) -> float:
    """Compute differential entropy H(Sigma) in bits (corrected Eq. 1 & Eq. 5).

    Uses ``torch.linalg.slogdet(Sigma + eps * I)`` for numerical stability in high
    dimensions, escalating diagonal jitter if floating-point rounding causes a
    non-positive determinant.
    """
    if cov.ndim != 2 or cov.shape[0] != cov.shape[1] or cov.shape[0] < 1:
        raise ValueError(
            f"cov must be a non-empty square 2D tensor, got shape {tuple(cov.shape)}."
        )
    if cov_reg_eps <= 0.0:
        raise ValueError(f"cov_reg_eps must be > 0, got {cov_reg_eps}.")

    n = cov.shape[0]
    sym_cov = 0.5 * (cov + cov.T)
    eye = torch.eye(n, device=cov.device, dtype=cov.dtype)

    eps_cur = float(cov_reg_eps)
    for _ in range(7):
        sign, logdet = torch.linalg.slogdet(sym_cov + eps_cur * eye)
        sign_val = float(sign.item())
        logdet_val = float(logdet.item())
        if sign_val > 0.0 and math.isfinite(logdet_val):
            return 0.5 * (n * _LOG2_2PI_E + logdet_val / _LOG2)
        eps_cur *= 10.0

    raise torch.linalg.LinAlgError(
        "Covariance matrix remained non-positive-definite during entropy computation."
    )


def relative_entropy_change(
    e_merged: float,
    e_orig: float,
    denom_eps: float = _ENTROPY_DENOM_EPS,
) -> float:
    """Percentage entropy change with absolute-value denominator against negative entropy."""
    denom = max(abs(e_orig), denom_eps)
    return ((e_merged - e_orig) / denom) * 100.0


@torch.no_grad()
def _safe_cholesky(cov: torch.Tensor, cov_reg_eps: float = 1e-6) -> torch.Tensor:
    """Compute lower-triangular Cholesky factor L such that L @ L.T = Sigma + eps * I."""
    if cov.ndim != 2 or cov.shape[0] != cov.shape[1] or cov.shape[0] < 1:
        raise ValueError(
            f"cov must be a non-empty square 2D tensor, got shape {tuple(cov.shape)}."
        )
    if cov_reg_eps < 0.0:
        raise ValueError(f"cov_reg_eps must be >= 0, got {cov_reg_eps}.")

    n = cov.shape[0]
    sym_cov = 0.5 * (cov + cov.T)
    eye = torch.eye(n, device=cov.device, dtype=cov.dtype)

    eps_cur = float(cov_reg_eps)
    for _ in range(9):
        mat = sym_cov if eps_cur == 0.0 else (sym_cov + eps_cur * eye)
        L, info = torch.linalg.cholesky_ex(mat)
        if int(info.item()) == 0:
            return L
        eps_cur = 1e-12 if eps_cur == 0.0 else eps_cur * 10.0

    raise torch.linalg.LinAlgError(
        "Cholesky factorization failed even after escalating diagonal regularization."
    )


@torch.no_grad()
def mahalanobis_distances(
    X: torch.Tensor,
    mean: torch.Tensor,
    cov: torch.Tensor,
    cov_reg_eps: float = 1e-6,
    cholesky_factor: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute batch Mahalanobis distances using Cholesky triangular solve.

    Solves ``L @ Y = (X - mean).T`` via ``torch.linalg.solve_triangular`` and returns
    ``||Y[:, m]||_2`` for each point ``X[m]``.
    """
    X_2d = X.unsqueeze(0) if X.ndim == 1 else X
    if X_2d.ndim != 2:
        raise ValueError(f"X must be 1D or 2D tensor, got ndim={X.ndim}.")
    if X_2d.shape[1] != mean.shape[0]:
        raise ValueError(
            f"Feature dimension mismatch: X has {X_2d.shape[1]}, mean has {mean.shape[0]}."
        )
    if X_2d.shape[0] == 0:
        return torch.empty((0,), device=cov.device, dtype=cov.dtype)

    if X_2d.device != cov.device or X_2d.dtype != cov.dtype:
        X_2d = X_2d.to(device=cov.device, dtype=cov.dtype)
    if mean.device != cov.device or mean.dtype != cov.dtype:
        mean = mean.to(device=cov.device, dtype=cov.dtype)

    L = cholesky_factor if cholesky_factor is not None else _safe_cholesky(cov, cov_reg_eps)
    diff = X_2d - mean.unsqueeze(0)
    Y = torch.linalg.solve_triangular(L, diff.T, upper=False)
    return torch.linalg.vector_norm(Y, ord=2, dim=0)


@torch.no_grad()
def compute_mahalanobis_matrix(
    X: torch.Tensor,
    clusters: Sequence[ClusterSignature],
    cov_reg_eps: float = 1e-6,
) -> torch.Tensor:
    """Compute ``(len(clusters), len(X))`` Mahalanobis distance matrix in batch.

    Computes one Cholesky factorization per cluster and reuses it across all rows of ``X``.
    """
    X_2d = X.unsqueeze(0) if X.ndim == 1 else X
    n_clusters = len(clusters)
    n_samples = X_2d.shape[0]
    if n_clusters == 0 or n_samples == 0:
        return torch.empty((n_clusters, n_samples), device=X_2d.device, dtype=X_2d.dtype)

    ref_cov = clusters[0].cov
    if X_2d.device != ref_cov.device or X_2d.dtype != ref_cov.dtype:
        X_2d = X_2d.to(device=ref_cov.device, dtype=ref_cov.dtype)

    D = torch.empty((n_clusters, n_samples), device=ref_cov.device, dtype=ref_cov.dtype)
    for i, cluster in enumerate(clusters):
        L_i = _safe_cholesky(cluster.cov, cov_reg_eps)
        D[i] = mahalanobis_distances(
            X_2d,
            cluster.mean,
            cluster.cov,
            cov_reg_eps=cov_reg_eps,
            cholesky_factor=L_i,
        )
    return D


# ----------------------------------------------------------------------
# Incremental Gaussian Mixture Clustering (IGMM)
# ----------------------------------------------------------------------
@ClustererFactory.register("igmm")
class IGMM(BaseClusterer):
    """Incremental Gaussian Mixture Clustering for Data Streams.

    Implements Bhanderi & Bhatnagar (arXiv:2412.07217v1, 2024) with corrected
    Gaussian merging, negative-entropy-safe relative entropy changes, batched
    Cholesky Mahalanobis anomaly tracking, and iterative threshold relaxation
    compression. Uses PyTorch tensors for sketch state & linear algebra and
    ``sklearn.mixture.GaussianMixture`` for exact local full-covariance EM.
    """

    def __init__(
        self,
        k_local: int = 8,
        n_nearest_candidates: int = 4,
        min_points_large_cluster: int = 10,
        de1_thresh_large: float = 5.0,
        de2_thresh_large: float = 10.0,
        de1_thresh_small: float = 10.0,
        mahalanobis_thresh: float = 3.0,
        cov_reg_eps: float = 1e-6,
        random_state: Optional[int] = None,
        max_base_clusters: Optional[int] = None,
        compression_step: float = 2.0,
        gmm_max_iter: int = 100,
        gmm_tol: float = 1e-3,
        gmm_n_init: int = 1,
        device: str = "cpu",
        dtype: torch.dtype = torch.float64,
        validate_input: bool = True,
        normalize_inputs: bool = False,
        event_bus: Optional[ClusterEventBus] = None,
    ) -> None:
        if k_local < 1:
            raise ValueError(f"k_local must be >= 1, got {k_local}.")
        if n_nearest_candidates < 1:
            raise ValueError(
                f"n_nearest_candidates must be >= 1, got {n_nearest_candidates}."
            )
        if min_points_large_cluster < 1:
            raise ValueError(
                f"min_points_large_cluster must be >= 1, got {min_points_large_cluster}."
            )
        if mahalanobis_thresh <= 0.0:
            raise ValueError(
                f"mahalanobis_thresh must be > 0, got {mahalanobis_thresh}."
            )
        if cov_reg_eps <= 0.0:
            raise ValueError(f"cov_reg_eps must be > 0, got {cov_reg_eps}.")
        if max_base_clusters is not None and max_base_clusters < 1:
            raise ValueError(
                f"max_base_clusters must be >= 1 when set, got {max_base_clusters}."
            )
        if compression_step <= 0.0:
            raise ValueError(f"compression_step must be > 0, got {compression_step}.")
        if gmm_max_iter < 1:
            raise ValueError(f"gmm_max_iter must be >= 1, got {gmm_max_iter}.")
        if gmm_tol <= 0.0:
            raise ValueError(f"gmm_tol must be > 0, got {gmm_tol}.")
        if gmm_n_init < 1:
            raise ValueError(f"gmm_n_init must be >= 1, got {gmm_n_init}.")
        if not dtype.is_floating_point:
            raise ValueError(f"dtype must be a floating-point torch.dtype, got {dtype}.")

        super().__init__(event_bus=event_bus)

        self.k_local: int = int(k_local)
        self.n_nearest_candidates: int = int(n_nearest_candidates)
        self.min_points_large_cluster: int = int(min_points_large_cluster)
        self.de1_thresh_large: float = float(de1_thresh_large)
        self.de2_thresh_large: float = float(de2_thresh_large)
        self.de1_thresh_small: float = float(de1_thresh_small)
        self.mahalanobis_thresh: float = float(mahalanobis_thresh)
        self.cov_reg_eps: float = float(cov_reg_eps)
        self.random_state: Optional[int] = (
            None if random_state is None else int(random_state)
        )
        self.max_base_clusters: Optional[int] = (
            None if max_base_clusters is None else int(max_base_clusters)
        )
        self.compression_step: float = float(compression_step)
        self.gmm_max_iter: int = int(gmm_max_iter)
        self.gmm_tol: float = float(gmm_tol)
        self.gmm_n_init: int = int(gmm_n_init)

        self.device: torch.device = torch.device(device)
        self.dtype: torch.dtype = dtype
        self.validate_input: bool = bool(validate_input)
        self.normalize_inputs: bool = bool(normalize_inputs)

        # Single deterministic CPU RNG driving both per-chunk GMM seeds and tie-breaking
        self._rng: torch.Generator = torch.Generator(device="cpu")
        if self.random_state is not None:
            self._rng.manual_seed(self.random_state)

        # Sketch memory state (never stores raw chunks or chunk labels)
        self.t: int = 0
        self._dim: Optional[int] = None
        self.total_points: int = 0
        self.base_clusters: List[ClusterSignature] = []
        self.anomalies: List[AnomalyRecord] = []
        self._next_cluster_id: int = 0
        self._next_anomaly_id: int = 0

    # ------------------------------------------------------------------
    # Internal helpers: validation, IDs, candidate search & tie-breaking
    # ------------------------------------------------------------------
    def _allocate_cluster_id(self) -> int:
        cid = self._next_cluster_id
        self._next_cluster_id += 1
        return cid

    def _allocate_anomaly_id(self) -> int:
        aid = self._next_anomaly_id
        self._next_anomaly_id += 1
        return aid

    @torch.no_grad()
    def _prepare_tensor(self, X: ArrayLike, *, expect_2d: bool = True) -> torch.Tensor:
        t = X.detach() if isinstance(X, torch.Tensor) else torch.as_tensor(X)
        if t.device != self.device or t.dtype != self.dtype:
            t = t.to(device=self.device, dtype=self.dtype)

        if self.validate_input:
            if expect_2d:
                if t.ndim != 2:
                    raise ValueError(
                        f"Expected 2D input of shape (N, n), got ndim={t.ndim}."
                    )
                if t.shape[1] < 1:
                    raise ValueError("Input feature dimension must be >= 1.")
                if self._dim is not None and t.shape[1] != self._dim:
                    raise ValueError(
                        f"Expected feature dimension {self._dim}, got {t.shape[1]}."
                    )
            else:
                if t.ndim != 1:
                    raise ValueError(
                        f"Expected 1D input of shape (n,), got ndim={t.ndim}."
                    )
                if t.shape[0] < 1:
                    raise ValueError("Input feature vector must be non-empty.")
                if self._dim is not None and t.shape[0] != self._dim:
                    raise ValueError(
                        f"Expected feature dimension {self._dim}, got {t.shape[0]}."
                    )
            if t.numel() > 0 and not bool(torch.isfinite(t).all().item()):
                raise ValueError("Input contains NaN or Inf values.")

        if self.normalize_inputs and t.numel() > 0:
            t = F.normalize(t, p=2.0, dim=1 if expect_2d else 0, eps=1e-12)
        return t

    @torch.no_grad()
    def _find_nearest_base_indices(
        self,
        mean: torch.Tensor,
        clusters: Sequence[ClusterSignature],
        k: int,
    ) -> List[int]:
        if not clusters:
            return []
        means = torch.stack([c.mean for c in clusters], dim=0)
        dists = torch.cdist(mean.unsqueeze(0), means, p=2.0).squeeze(0)
        k_eff = min(k, len(clusters))
        _, indices = torch.topk(dists, k=k_eff, largest=False, sorted=True)
        return indices.tolist()

    @torch.no_grad()
    def _evaluate_merge_candidate(
        self,
        base_cluster: ClusterSignature,
        local_cluster: ClusterSignature,
    ) -> Tuple[bool, float, float, Tuple[int, torch.Tensor, torch.Tensor]]:
        merged_stats = merge_gaussian_stats(
            base_cluster.n_points,
            base_cluster.mean,
            base_cluster.cov,
            local_cluster.n_points,
            local_cluster.mean,
            local_cluster.cov,
        )
        e1 = gaussian_entropy(base_cluster.cov, self.cov_reg_eps)
        e2 = gaussian_entropy(local_cluster.cov, self.cov_reg_eps)
        e_merged = gaussian_entropy(merged_stats[2], self.cov_reg_eps)

        de1 = relative_entropy_change(e_merged, e1)
        de2 = relative_entropy_change(e_merged, e2)

        if local_cluster.n_points >= self.min_points_large_cluster:
            is_valid = (de1 < self.de1_thresh_large) and (de2 < self.de2_thresh_large)
        else:
            is_valid = de1 < self.de1_thresh_small

        return is_valid, de1, de2, merged_stats

    def _select_best_candidate(
        self,
        valid_candidates: List[Tuple[Any, float, float, Tuple[int, torch.Tensor, torch.Tensor]]],
        tie_tol: float = _TIE_TOL,
    ) -> Tuple[Any, float, float, Tuple[int, torch.Tensor, torch.Tensor]]:
        min_s1 = min(item[1] for item in valid_candidates)
        tied_1 = [item for item in valid_candidates if abs(item[1] - min_s1) <= tie_tol]

        min_s2 = min(item[2] for item in tied_1)
        tied_2 = [item for item in tied_1 if abs(item[2] - min_s2) <= tie_tol]

        if len(tied_2) == 1:
            return tied_2[0]

        pick = int(torch.randint(0, len(tied_2), (1,), generator=self._rng).item())
        return tied_2[pick]

    # ------------------------------------------------------------------
    # Phase 1: Local Full-Covariance GMM on Chunk X_t
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _fit_local_gmm(
        self,
        X_chunk: torch.Tensor,
        t: int,
    ) -> List[Tuple[ClusterSignature, torch.Tensor]]:
        n_samples = int(X_chunk.shape[0])
        if n_samples == 1:
            # sklearn GaussianMixture enforces ensure_min_samples=2; handle N_t=1 directly
            dim = int(X_chunk.shape[1])
            sig = ClusterSignature(
                cluster_id=-1,
                n_points=1,
                mean=X_chunk[0].clone(),
                cov=self.cov_reg_eps
                * torch.eye(dim, device=self.device, dtype=self.dtype),
                created_at=t,
                growth_history={t: 1},
            )
            return [(sig, X_chunk)]

        k_eff = min(self.k_local, max(1, n_samples // 3))
        chunk_seed = int(torch.randint(0, 2**31 - 1, (1,), generator=self._rng).item())

        X_np = X_chunk.detach().cpu().to(dtype=torch.float64).numpy()
        gmm = GaussianMixture(
            n_components=k_eff,
            covariance_type="full",
            reg_covar=self.cov_reg_eps,
            max_iter=self.gmm_max_iter,
            tol=self.gmm_tol,
            n_init=self.gmm_n_init,
            random_state=chunk_seed,
        )
        gmm.fit(X_np)
        labels_np = gmm.predict(X_np)
        labels = torch.as_tensor(labels_np, device=self.device, dtype=torch.long)

        local_items: List[Tuple[ClusterSignature, torch.Tensor]] = []
        for j in range(k_eff):
            mask = labels == j
            n_j = int(mask.sum().item())
            if n_j == 0:
                continue

            mean_j = torch.as_tensor(
                gmm.means_[j], device=self.device, dtype=self.dtype
            ).clone()
            cov_j = torch.as_tensor(
                gmm.covariances_[j], device=self.device, dtype=self.dtype
            ).clone()
            cov_j = 0.5 * (cov_j + cov_j.T)

            sig = ClusterSignature(
                cluster_id=-1,
                n_points=n_j,
                mean=mean_j,
                cov=cov_j,
                created_at=t,
                growth_history={t: n_j},
            )
            local_items.append((sig, X_chunk[mask]))

        return local_items

    # ------------------------------------------------------------------
    # Phase 3: Anomaly Extraction & Profile Updates
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _extract_chunk_anomalies(
        self,
        X_sub: torch.Tensor,
        target_cluster: ClusterSignature,
        t: int,
    ) -> int:
        if X_sub.shape[0] == 0:
            return 0

        dists = mahalanobis_distances(
            X_sub,
            target_cluster.mean,
            target_cluster.cov,
            cov_reg_eps=self.cov_reg_eps,
        )
        anom_indices = torch.nonzero(
            dists > self.mahalanobis_thresh, as_tuple=False
        ).view(-1).tolist()

        if not anom_indices:
            return 0

        has_observers = bool(self.event_bus._observers)
        for idx in anom_indices:
            aid = self._allocate_anomaly_id()
            d_val = float(dists[idx].item())
            # Must clone() to break view reference to X_chunk UntypedStorage
            record = AnomalyRecord(
                anomaly_id=aid,
                point=X_sub[idx].clone(),
                t_first=t,
                associated_cluster_id=target_cluster.cluster_id,
                temporal_profile=[(t, d_val)],
                compression_profile=[],
            )
            self.anomalies.append(record)
            if has_observers:
                self.event_bus.emit(
                    "anomaly_detected",
                    {
                        "anomaly_id": aid,
                        "cluster_id": target_cluster.cluster_id,
                        "t": t,
                        "mahalanobis": d_val,
                    },
                )

        return len(anom_indices)

    @torch.no_grad()
    def _update_anomalies_profiles(
        self,
        clusters: Sequence[ClusterSignature],
        anomalies: Sequence[AnomalyRecord],
        *,
        mode: Literal["temporal", "compression"],
        step_key: int,
    ) -> None:
        if not anomalies or not clusters:
            return

        A = torch.stack([rec.point for rec in anomalies], dim=0)
        D = compute_mahalanobis_matrix(A, clusters, cov_reg_eps=self.cov_reg_eps)
        min_dists, best_c_idx = D.min(dim=0)

        min_dists_list = min_dists.tolist()
        best_c_list = best_c_idx.tolist()

        for k, rec in enumerate(anomalies):
            d_min = float(min_dists_list[k])
            rec.associated_cluster_id = clusters[int(best_c_list[k])].cluster_id
            if mode == "temporal":
                if rec.temporal_profile and rec.temporal_profile[-1][0] == step_key:
                    rec.temporal_profile[-1] = (step_key, d_min)
                else:
                    rec.temporal_profile.append((step_key, d_min))
            elif mode == "compression":
                rec.compression_profile.append((step_key, d_min))
            else:
                raise ValueError(f"Unknown profile mode: {mode!r}.")

    # ------------------------------------------------------------------
    # Single-pass Chunk Processing (Phases 1 -> 2 -> 3)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def process_chunk(self, X_chunk: ArrayLike) -> Dict[str, Any]:
        """Process one streaming data chunk X_t of shape (N_t, n) in a single pass."""
        X = self._prepare_tensor(X_chunk, expect_2d=True)
        n_samples = int(X.shape[0])
        if n_samples == 0:
            raise ValueError("Input chunk must contain at least 1 sample.")

        if self._dim is None:
            self._dim = int(X.shape[1])

        self.t += 1
        self.total_points += n_samples
        t_cur = self.t

        # Phase 1: Local GMM clustering on X_t
        local_items = self._fit_local_gmm(X, t_cur)
        n_local = len(local_items)
        n_merged = 0
        n_created = 0
        n_new_anomalies = 0
        has_observers = bool(self.event_bus._observers)

        # Phase 2 & Phase 3.1: Temporal merging + chunk anomaly extraction
        if not self.base_clusters:
            for local_sig, X_sub in local_items:
                local_sig.cluster_id = self._allocate_cluster_id()
                self.base_clusters.append(local_sig)
                n_created += 1
                if has_observers:
                    self.event_bus.emit(
                        "cluster_created",
                        {
                            "cluster_id": local_sig.cluster_id,
                            "t": t_cur,
                            "n_points": local_sig.n_points,
                        },
                    )
                n_new_anomalies += self._extract_chunk_anomalies(X_sub, local_sig, t_cur)
        else:
            for local_sig, X_sub in local_items:
                cand_indices = self._find_nearest_base_indices(
                    local_sig.mean, self.base_clusters, self.n_nearest_candidates
                )
                valid_candidates: List[
                    Tuple[int, float, float, Tuple[int, torch.Tensor, torch.Tensor]]
                ] = []
                for idx in cand_indices:
                    is_valid, de1, de2, merged_stats = self._evaluate_merge_candidate(
                        self.base_clusters[idx], local_sig
                    )
                    if is_valid:
                        valid_candidates.append((idx, de1, de2, merged_stats))

                if valid_candidates:
                    best_idx, best_de1, best_de2, (n_p, mean_p, cov_p) = (
                        self._select_best_candidate(valid_candidates)
                    )
                    target = self.base_clusters[best_idx]
                    target.n_points = n_p
                    target.mean = mean_p
                    target.cov = cov_p
                    target.growth_history[t_cur] = (
                        target.growth_history.get(t_cur, 0) + local_sig.n_points
                    )
                    n_merged += 1
                    if has_observers:
                        self.event_bus.emit(
                            "cluster_merged",
                            {
                                "target_cluster_id": target.cluster_id,
                                "t": t_cur,
                                "added_points": local_sig.n_points,
                                "de1": best_de1,
                                "de2": best_de2,
                            },
                        )
                else:
                    local_sig.cluster_id = self._allocate_cluster_id()
                    self.base_clusters.append(local_sig)
                    target = local_sig
                    n_created += 1
                    if has_observers:
                        self.event_bus.emit(
                            "cluster_created",
                            {
                                "cluster_id": target.cluster_id,
                                "t": t_cur,
                                "n_points": target.n_points,
                            },
                        )

                n_new_anomalies += self._extract_chunk_anomalies(X_sub, target, t_cur)

        # Phase 3.2: Discard raw chunk and subsets immediately
        del local_items
        del X

        # Phase 3.3: Update temporal profiles across all base clusters
        self._update_anomalies_profiles(
            self.base_clusters, self.anomalies, mode="temporal", step_key=t_cur
        )

        # Optional memory-cap automatic in-place compression
        if (
            self.max_base_clusters is not None
            and len(self.base_clusters) > self.max_base_clusters
        ):
            self.compress(
                target_k=self.max_base_clusters,
                step=self.compression_step,
                in_place=True,
            )

        summary = {
            "t": t_cur,
            "n_samples": n_samples,
            "n_local_clusters": n_local,
            "n_merged": n_merged,
            "n_created": n_created,
            "n_new_anomalies": n_new_anomalies,
            "n_base_clusters": len(self.base_clusters),
            "n_total_anomalies": len(self.anomalies),
        }
        if has_observers:
            self.event_bus.emit("chunk_processed", summary)
        return summary

    @torch.no_grad()
    def partial_fit(self, X_chunk: ArrayLike) -> Dict[str, Any]:
        """Alias for ``process_chunk(X_chunk)``."""
        return self.process_chunk(X_chunk)

    @torch.no_grad()
    def update_batch(self, X_chunk: ArrayLike) -> Dict[str, Any]:
        """Alias for ``process_chunk(X_chunk)`` matching DBSTREAM's batch API."""
        return self.process_chunk(X_chunk)

    # ------------------------------------------------------------------
    # Phase 4: Compression Module (Iterative Threshold Relaxation)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def compress(
        self,
        target_k: Optional[int] = None,
        *,
        initial_thresh: float = 0.0,
        step: Optional[float] = None,
        max_de_thresh: Optional[float] = None,
        in_place: bool = False,
    ) -> Tuple[List[ClusterSignature], List[AnomalyRecord]]:
        """Compress base clusters via iterative entropy-threshold relaxation.

        Parameters
        ----------
        target_k : Optional[int]
            Desired number of clusters. If ``None``, stops once no pair satisfies
            ``initial_thresh``.
        initial_thresh : float
            Starting percentage entropy-increase threshold (default ``0.0``).
        step : Optional[float]
            Threshold relaxation increment (default ``self.compression_step``).
        max_de_thresh : Optional[float]
            Optional upper cap on threshold relaxation.
        in_place : bool
            If ``False`` (query mode), clones clusters & anomalies without mutating
            the streaming state. If ``True``, mutates ``self.base_clusters`` and
            ``self.anomalies`` directly.
        """
        if target_k is not None and target_k < 1:
            raise ValueError(f"target_k must be >= 1 when set, got {target_k}.")
        step_val = self.compression_step if step is None else float(step)
        if step_val <= 0.0:
            raise ValueError(f"step must be > 0, got {step_val}.")

        saved_rng_state = None if in_place else self._rng.get_state()
        try:
            if in_place:
                clusters = self.base_clusters
                anomalies = self.anomalies
            else:
                clusters = [c.clone() for c in self.base_clusters]
                anomalies = [a.clone() for a in self.anomalies]

            initial_count = len(clusters)
            if initial_count == 0:
                return clusters, anomalies

            # Record initial pre-compression checkpoint in compression_profile
            self._update_anomalies_profiles(
                clusters, anomalies, mode="compression", step_key=len(clusters)
            )

            thresh = float(initial_thresh)
            cached_evals: Optional[
                List[
                    Tuple[
                        Tuple[int, int],
                        float,
                        float,
                        bool,
                        bool,
                        Tuple[int, torch.Tensor, torch.Tensor],
                    ]
                ]
            ] = None

            while len(clusters) > 1:
                if target_k is not None and len(clusters) <= target_k:
                    break
                if max_de_thresh is not None and thresh > max_de_thresh:
                    break

                if cached_evals is None:
                    n_cur = len(clusters)
                    means = torch.stack([c.mean for c in clusters], dim=0)
                    dist_mat = torch.cdist(means, means, p=2.0)
                    dist_mat.fill_diagonal_(float("inf"))

                    k_nn = min(self.n_nearest_candidates, n_cur - 1)
                    _, topk_idx = torch.topk(
                        dist_mat, k=k_nn, dim=1, largest=False, sorted=True
                    )

                    candidate_pairs: set[Tuple[int, int]] = set()
                    for i, neighbors in enumerate(topk_idx.tolist()):
                        for j in neighbors:
                            if i < j:
                                candidate_pairs.add((i, j))
                            elif j < i:
                                candidate_pairs.add((j, i))

                    entropies = [
                        gaussian_entropy(c.cov, self.cov_reg_eps) for c in clusters
                    ]
                    cached_evals = []
                    for i, j in sorted(candidate_pairs):
                        bi = clusters[i]
                        bj = clusters[j]
                        merged_stats = merge_gaussian_stats(
                            bi.n_points,
                            bi.mean,
                            bi.cov,
                            bj.n_points,
                            bj.mean,
                            bj.cov,
                        )
                        e_merged = gaussian_entropy(merged_stats[2], self.cov_reg_eps)
                        de1 = relative_entropy_change(e_merged, entropies[i])
                        de2 = relative_entropy_change(e_merged, entropies[j])
                        i_large = bi.n_points >= self.min_points_large_cluster
                        j_large = bj.n_points >= self.min_points_large_cluster
                        cached_evals.append(
                            ((i, j), de1, de2, i_large, j_large, merged_stats)
                        )

                valid_pairs: List[
                    Tuple[Tuple[int, int], float, float, Tuple[int, torch.Tensor, torch.Tensor]]
                ] = []
                for pair_idx, de1, de2, i_large, j_large, merged_stats in cached_evals:
                    if i_large and not j_large:
                        if de1 <= thresh:
                            valid_pairs.append((pair_idx, de1, de2, merged_stats))
                    elif j_large and not i_large:
                        if de2 <= thresh:
                            valid_pairs.append((pair_idx, de2, de1, merged_stats))
                    else:
                        if de1 <= thresh and de2 <= thresh:
                            s1, s2 = (de1, de2) if de1 <= de2 else (de2, de1)
                            valid_pairs.append((pair_idx, s1, s2, merged_stats))

                if valid_pairs:
                    (idx_i, idx_j), _, _, best_merged = self._select_best_candidate(
                        valid_pairs
                    )
                    bi = clusters[idx_i]
                    bj = clusters[idx_j]
                    merged_cluster = merge_cluster_signatures(
                        bi,
                        bj,
                        cluster_id=min(bi.cluster_id, bj.cluster_id),
                        created_at=min(bi.created_at, bj.created_at),
                        merged_stats=best_merged,
                    )
                    # idx_i < idx_j is guaranteed; pop larger index first
                    clusters.pop(idx_j)
                    clusters.pop(idx_i)
                    clusters.append(merged_cluster)
                    cached_evals = None

                    self._update_anomalies_profiles(
                        clusters, anomalies, mode="compression", step_key=len(clusters)
                    )
                else:
                    if target_k is None:
                        break
                    thresh += step_val

            if self.event_bus._observers:
                self.event_bus.emit(
                    "clusters_compressed",
                    {
                        "in_place": in_place,
                        "before": initial_count,
                        "after": len(clusters),
                        "final_thresh": thresh,
                    },
                )
            return clusters, anomalies
        finally:
            if saved_rng_state is not None:
                self._rng.set_state(saved_rng_state)

    # ------------------------------------------------------------------
    # Prediction & Introspection
    # ------------------------------------------------------------------
    @torch.no_grad()
    def predict_batch(
        self,
        X: ArrayLike,
        *,
        clusters: Optional[Sequence[ClusterSignature]] = None,
        return_distances: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Assign each row of X to the cluster with smallest Mahalanobis distance."""
        X_t = self._prepare_tensor(X, expect_2d=True)
        n_samples = int(X_t.shape[0])
        target_clusters = self.base_clusters if clusters is None else clusters

        if n_samples == 0:
            empty_labels = torch.empty((0,), dtype=torch.long, device=self.device)
            if return_distances:
                return empty_labels, torch.empty((0,), dtype=self.dtype, device=self.device)
            return empty_labels

        if not target_clusters:
            empty_pred = torch.full((n_samples,), -1, dtype=torch.long, device=self.device)
            if return_distances:
                inf_dists = torch.full(
                    (n_samples,), float("inf"), dtype=self.dtype, device=self.device
                )
                return empty_pred, inf_dists
            return empty_pred

        D = compute_mahalanobis_matrix(X_t, target_clusters, cov_reg_eps=self.cov_reg_eps)
        min_dists, nearest_idx = D.min(dim=0)
        cluster_ids = torch.tensor(
            [c.cluster_id for c in target_clusters],
            dtype=torch.long,
            device=self.device,
        )
        labels = cluster_ids[nearest_idx]
        if return_distances:
            return labels, min_dists
        return labels

    @torch.no_grad()
    def predict_one(
        self,
        x: ArrayLike,
        *,
        clusters: Optional[Sequence[ClusterSignature]] = None,
    ) -> int:
        """Assign a single point x of shape (n,) to the nearest cluster by d_M."""
        x_t = self._prepare_tensor(x, expect_2d=False)
        target_clusters = self.base_clusters if clusters is None else clusters
        if not target_clusters:
            return -1
        labels = self.predict_batch(x_t.unsqueeze(0), clusters=target_clusters)
        assert isinstance(labels, torch.Tensor)
        return int(labels[0].item())

    @torch.no_grad()
    def predict(
        self,
        x: ArrayLike,
        *,
        clusters: Optional[Sequence[ClusterSignature]] = None,
    ) -> int:
        """Alias for ``predict_one(x, clusters=clusters)``."""
        return self.predict_one(x, clusters=clusters)

    @property
    def dim(self) -> Optional[int]:
        return self._dim

    @property
    def n_clusters(self) -> int:
        return len(self.base_clusters)

    @property
    def n_anomalies(self) -> int:
        return len(self.anomalies)

    def get_state(self) -> Dict[str, Any]:
        return {
            "t": self.t,
            "dim": self._dim,
            "total_points": self.total_points,
            "n_clusters": len(self.base_clusters),
            "n_anomalies": len(self.anomalies),
            "params": {
                "k_local": self.k_local,
                "n_nearest_candidates": self.n_nearest_candidates,
                "min_points_large_cluster": self.min_points_large_cluster,
                "de1_thresh_large": self.de1_thresh_large,
                "de2_thresh_large": self.de2_thresh_large,
                "de1_thresh_small": self.de1_thresh_small,
                "mahalanobis_thresh": self.mahalanobis_thresh,
                "cov_reg_eps": self.cov_reg_eps,
                "random_state": self.random_state,
                "max_base_clusters": self.max_base_clusters,
                "compression_step": self.compression_step,
                "normalize_inputs": self.normalize_inputs,
            },
            "base_clusters": [
                {
                    "cluster_id": c.cluster_id,
                    "n_points": c.n_points,
                    "created_at": c.created_at,
                    "growth_history": dict(c.growth_history),
                }
                for c in self.base_clusters
            ],
        }
