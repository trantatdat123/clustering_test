from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from .base import BaseClusterer, ClustererFactory, ClusterEventBus

_ID_BITS = 40
_ID_MASK = (1 << _ID_BITS) - 1
_RENORM_EXP_LIMIT = 200.0


def _pack_edge_key(id_i: int, id_j: int) -> int:
    """Pack an undirected MC edge key (requires 0 <= id_i < id_j < 2**40)."""
    if id_i > id_j:
        id_i, id_j = id_j, id_i
    return (id_i << _ID_BITS) | id_j


def _unpack_edge_key(key: int) -> Tuple[int, int]:
    """Unpack a bit-packed MC edge key into (id_i, id_j) with id_i < id_j."""
    return key >> _ID_BITS, key & _ID_MASK


@ClustererFactory.register("dbstream")
class DBSTREAM(BaseClusterer):
    """Pure-PyTorch optimized DBSTREAM (Hahsler & Bolaños, IEEE TKDE 2016).

    Uses epoch-scaled float64 weights, 2-stage BLAS GEMV + exact Euclidean
    fixed-radius neighbor search, bit-packed undirected shared-density edges,
    vectorized collapse prevention, and array-based Union-Find reclustering.
    """

    def __init__(
        self,
        r: float,
        decay_lambda: float = 0.001,
        t_gap: int = 1000,
        w_min: float = 3.0,
        alpha: float = 0.3,
        strict_collapse: bool = False,
        assign_noise: bool = True,
        validate_input: bool = True,
        initial_capacity: int = 256,
        device: str = "cpu",
        dtype: torch.dtype = torch.float32,
        normalize_inputs: bool = False,
        event_bus: Optional[ClusterEventBus] = None,
    ) -> None:
        if r <= 0.0:
            raise ValueError(f"r must be > 0, got {r}")
        if decay_lambda <= 0.0:
            raise ValueError(f"decay_lambda must be > 0, got {decay_lambda}")
        if t_gap < 1:
            raise ValueError(f"t_gap must be >= 1, got {t_gap}")
        if w_min < 0.0:
            raise ValueError(f"w_min must be >= 0, got {w_min}")
        if not (0.0 <= alpha <= 1.0):
            raise ValueError(f"alpha must be in [0, 1], got {alpha}")
        if initial_capacity < 1:
            raise ValueError(f"initial_capacity must be >= 1, got {initial_capacity}")

        super().__init__(event_bus=event_bus)

        # Precomputed hyperparameters
        self.r: float = float(r)
        self.r_sq: float = self.r * self.r
        self.screen_r_sq: float = self.r_sq * (1.0 + 1e-5) + 1e-7
        self.neg_inv_two_sigma_sq: float = -4.5 / self.r_sq

        self.decay_lambda: float = float(decay_lambda)
        self._lambda_ln2: float = self.decay_lambda * math.log(2.0)

        self.t_gap: int = int(t_gap)
        self.w_min: float = float(w_min)
        self.alpha: float = float(alpha)
        self._half_alpha: float = 0.5 * self.alpha

        self.strict_collapse: bool = bool(strict_collapse)
        self.assign_noise: bool = bool(assign_noise)
        self.validate_input: bool = bool(validate_input)
        self.initial_capacity: int = int(initial_capacity)
        self.device: torch.device = torch.device(device)
        self.dtype: torch.dtype = dtype
        self.normalize_inputs: bool = bool(normalize_inputs)

        # Online state (hybrid contiguous tensor buffers + Python float64 scalars)
        self.t: int = 0
        self._t0: int = 0
        self._next_id: int = 0
        self._n_mcs: int = 0
        self._capacity: int = self.initial_capacity
        self._dim: Optional[int] = None

        self._centers_buf: Optional[torch.Tensor] = None
        self._norm_sq_buf: Optional[torch.Tensor] = None
        self._weights: List[float] = []
        self._idx_to_id: List[int] = []
        self._shared: Dict[int, float] = {}

        # Offline clustering cache
        self._is_dirty: bool = True
        self._macro_clusters: List[List[int]] = []
        self._mc_to_macro: Dict[int, int] = {}
        self._strong_centers: Optional[torch.Tensor] = None
        self._strong_norm_sq: Optional[torch.Tensor] = None
        self._strong_macro_labels: Optional[torch.Tensor] = None

    # ------------------------------------------------------------------
    # Input preparation & validation
    # ------------------------------------------------------------------
    def _prepare_single(self, x: torch.Tensor) -> torch.Tensor:
        x_t = x.detach().reshape(-1)
        if x_t.device != self.device or x_t.dtype != self.dtype:
            x_t = x_t.to(device=self.device, dtype=self.dtype)

        if self.validate_input:
            if x_t.numel() == 0:
                raise ValueError("Input tensor x must be non-empty.")
            if self._dim is not None and x_t.shape[0] != self._dim:
                raise ValueError(
                    f"Expected input dimension {self._dim}, got {x_t.shape[0]}."
                )
            if not bool(torch.isfinite(x_t).all().item()):
                raise ValueError("Input tensor x contains NaN or Inf values.")

        if self.normalize_inputs:
            x_t = F.normalize(x_t, p=2.0, dim=0, eps=1e-12)
        return x_t

    def _prepare_batch(self, X: torch.Tensor) -> torch.Tensor:
        X_t = X.detach()
        if self.validate_input and X_t.ndim != 2:
            raise ValueError(f"Expected 2D tensor of shape (B, d), got ndim={X_t.ndim}.")
        if X_t.device != self.device or X_t.dtype != self.dtype:
            X_t = X_t.to(device=self.device, dtype=self.dtype)

        if self.validate_input:
            if X_t.shape[1] == 0:
                raise ValueError("Input batch feature dimension must be >= 1.")
            if self._dim is not None and X_t.shape[1] != self._dim:
                raise ValueError(
                    f"Expected feature dimension {self._dim}, got {X_t.shape[1]}."
                )
            if X_t.shape[0] > 0 and not bool(torch.isfinite(X_t).all().item()):
                raise ValueError("Input batch X contains NaN or Inf values.")

        if self.normalize_inputs and X_t.shape[0] > 0:
            X_t = F.normalize(X_t, p=2.0, dim=1, eps=1e-12)
        return X_t

    # ------------------------------------------------------------------
    # Buffer & epoch management
    # ------------------------------------------------------------------
    def _ensure_capacity(self, min_size: int) -> None:
        assert self._dim is not None
        if self._centers_buf is None:
            new_cap = max(self._capacity, min_size)
            self._capacity = new_cap
            self._centers_buf = torch.empty(
                (new_cap, self._dim), device=self.device, dtype=self.dtype
            )
            self._norm_sq_buf = torch.empty(
                (new_cap,), device=self.device, dtype=self.dtype
            )
            return

        if min_size <= self._capacity:
            return

        new_cap = self._capacity
        while new_cap < min_size:
            new_cap *= 2

        new_centers = torch.empty(
            (new_cap, self._dim), device=self.device, dtype=self.dtype
        )
        new_norms = torch.empty((new_cap,), device=self.device, dtype=self.dtype)
        if self._n_mcs > 0:
            assert self._norm_sq_buf is not None
            new_centers[: self._n_mcs] = self._centers_buf[: self._n_mcs]
            new_norms[: self._n_mcs] = self._norm_sq_buf[: self._n_mcs]

        self._centers_buf = new_centers
        self._norm_sq_buf = new_norms
        self._capacity = new_cap

    def _maybe_shrink(self) -> None:
        if (
            self._centers_buf is None
            or self._norm_sq_buf is None
            or self._dim is None
            or self._capacity <= self.initial_capacity
            or self._n_mcs >= self._capacity // 4
        ):
            return

        new_cap = max(self.initial_capacity, self._capacity // 2)
        new_centers = torch.empty(
            (new_cap, self._dim), device=self.device, dtype=self.dtype
        )
        new_norms = torch.empty((new_cap,), device=self.device, dtype=self.dtype)
        if self._n_mcs > 0:
            new_centers[: self._n_mcs] = self._centers_buf[: self._n_mcs]
            new_norms[: self._n_mcs] = self._norm_sq_buf[: self._n_mcs]

        self._centers_buf = new_centers
        self._norm_sq_buf = new_norms
        self._capacity = new_cap

    def _add_mc(self, x: torch.Tensor, x_norm_sq: torch.Tensor, inc: float) -> int:
        if self._dim is None:
            self._dim = int(x.shape[0])
        self._ensure_capacity(self._n_mcs + 1)
        assert self._centers_buf is not None and self._norm_sq_buf is not None

        mc_id = self._next_id
        self._centers_buf[self._n_mcs] = x
        self._norm_sq_buf[self._n_mcs] = x_norm_sq
        self._weights.append(inc)
        self._idx_to_id.append(mc_id)
        self._next_id += 1
        self._n_mcs += 1

        if self.event_bus._observers:
            self.event_bus.emit("mc_created", {"mc_id": mc_id, "t": self.t})
        return mc_id

    def _clear_offline_cache(self) -> None:
        self._macro_clusters = []
        self._mc_to_macro = {}
        self._strong_centers = None
        self._strong_norm_sq = None
        self._strong_macro_labels = None

    def _renormalize(self) -> None:
        dt = self.t - self._t0
        if dt <= 0:
            return
        inv_inc = math.exp(-dt * self._lambda_ln2)
        self._weights = [w * inv_inc for w in self._weights]
        shared = self._shared
        for key in shared:
            shared[key] *= inv_inc
        self._t0 = self.t

    # ------------------------------------------------------------------
    # Online streaming phase
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _update_prepared(self, x: torch.Tensor) -> None:
        self.t += 1
        if (self.t - self._t0) * self.decay_lambda >= _RENORM_EXP_LIMIT:
            self._renormalize()
        inc = math.exp((self.t - self._t0) * self._lambda_ln2)

        x_norm_sq = torch.dot(x, x)
        n_mcs = self._n_mcs

        if n_mcs == 0:
            self._add_mc(x, x_norm_sq, inc)
            self._is_dirty = True
            if self.t % self.t_gap == 0:
                self.cleanup()
            return

        assert self._centers_buf is not None and self._norm_sq_buf is not None
        centers = self._centers_buf[:n_mcs]
        norms = self._norm_sq_buf[:n_mcs]

        # Stage 1: zero-allocation BLAS GEMV screening
        approx_dist_sq = torch.addmv(norms, centers, x, beta=1.0, alpha=-2.0).add_(x_norm_sq)
        cand_idx = torch.nonzero(approx_dist_sq <= self.screen_r_sq, as_tuple=False).view(-1)

        if cand_idx.numel() == 0:
            self._add_mc(x, x_norm_sq, inc)
            self._is_dirty = True
            if self.t % self.t_gap == 0:
                self.cleanup()
            return

        # Stage 2: exact Euclidean filtering on small candidate subset
        diff_cand = x.unsqueeze(0) - centers[cand_idx]
        exact_dist_sq = (diff_cand * diff_cand).sum(dim=1)
        valid_mask = exact_dist_sq <= self.r_sq
        nn_idx = cand_idx[valid_mask]
        n_nn = int(nn_idx.numel())

        if n_nn == 0:
            self._add_mc(x, x_norm_sq, inc)
            self._is_dirty = True
            if self.t % self.t_gap == 0:
                self.cleanup()
            return

        diff_nn = diff_cand[valid_mask]
        dist_sq_nn = exact_dist_sq[valid_mask]

        # Fast-path for single neighbor when strict_collapse is disabled
        if n_nn == 1 and not self.strict_collapse:
            idx0 = int(nn_idx[0].item())
            h0 = math.exp(float(dist_sq_nn[0].item()) * self.neg_inv_two_sigma_sq)
            new_c = centers[idx0] + h0 * diff_nn[0]
            centers[idx0] = new_c
            norms[idx0] = torch.dot(new_c, new_c)
            self._weights[idx0] += inc
        else:
            nn_list = nn_idx.tolist()
            old_centers = centers[nn_idx].clone()
            old_norms = norms[nn_idx].clone()

            weights = self._weights
            for idx in nn_list:
                weights[idx] += inc

            h_vals = torch.exp(dist_sq_nn * self.neg_inv_two_sigma_sq).unsqueeze(1)
            moved = old_centers + h_vals * diff_nn
            centers[nn_idx] = moved

            # Update bit-packed undirected shared-density graph (nn_ids strictly ascending)
            if n_nn >= 2:
                id_lookup = self._idx_to_id
                nn_ids = [id_lookup[idx] for idx in nn_list]
                shared = self._shared
                for a in range(n_nn):
                    id_a_shifted = nn_ids[a] << _ID_BITS
                    for b in range(a + 1, n_nn):
                        key = id_a_shifted | nn_ids[b]
                        shared[key] = shared.get(key, 0.0) + inc

            # Vectorized, order-independent collapse prevention within N(x)
            reverted_mask = torch.zeros(n_nn, dtype=torch.bool, device=self.device)
            if n_nn >= 2:
                while True:
                    cur_nn = centers[nn_idx]
                    p_diff = cur_nn.unsqueeze(1) - cur_nn.unsqueeze(0)
                    p_dist_sq = (p_diff * p_diff).sum(dim=-1)
                    p_dist_sq.fill_diagonal_(float("inf"))
                    colliding = (p_dist_sq < self.r_sq).any(dim=1) & (~reverted_mask)
                    if not bool(colliding.any().item()):
                        break
                    reverted_mask |= colliding
                    centers[nn_idx[colliding]] = old_centers[colliding]

            active_mask = ~reverted_mask
            if bool(active_mask.any().item()):
                active_idx = nn_idx[active_mask]
                active_centers = centers[active_idx]
                norms[active_idx] = (active_centers * active_centers).sum(dim=1)

            # Optional global collapse prevention against all MCs outside N(x)
            if self.strict_collapse:
                while bool(active_mask.any().item()):
                    active_pos = torch.nonzero(active_mask, as_tuple=False).view(-1)
                    active_idx = nn_idx[active_pos]
                    active_centers = centers[active_idx]
                    all_approx_sq = (
                        norms[active_idx].unsqueeze(1)
                        + norms.unsqueeze(0)
                        - 2.0 * (active_centers @ centers.T)
                    )
                    row_arange = torch.arange(active_idx.numel(), device=self.device)
                    all_approx_sq[row_arange, active_idx] = float("inf")

                    newly_reverted_local: List[int] = []
                    for k in range(int(active_idx.numel())):
                        g_cands = torch.nonzero(
                            all_approx_sq[k] <= self.screen_r_sq, as_tuple=False
                        ).view(-1)
                        if g_cands.numel() == 0:
                            continue
                        g_diff = active_centers[k].unsqueeze(0) - centers[g_cands]
                        g_exact_sq = (g_diff * g_diff).sum(dim=1)
                        if bool((g_exact_sq < self.r_sq).any().item()):
                            newly_reverted_local.append(int(active_pos[k].item()))

                    if not newly_reverted_local:
                        break

                    rev_pos_t = torch.tensor(
                        newly_reverted_local, dtype=torch.long, device=self.device
                    )
                    rev_global_idx = nn_idx[rev_pos_t]
                    centers[rev_global_idx] = old_centers[rev_pos_t]
                    norms[rev_global_idx] = old_norms[rev_pos_t]
                    reverted_mask[rev_pos_t] = True
                    active_mask = ~reverted_mask

        self._is_dirty = True
        if self.t % self.t_gap == 0:
            self.cleanup()

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        """Process a single incoming streaming vector x of shape (d,)."""
        x_prep = self._prepare_single(x)
        self._update_prepared(x_prep)

    @torch.no_grad()
    def update_batch(self, X: torch.Tensor) -> None:
        """Process a batch X of shape (B, d) sequentially with one upfront transfer/validation."""
        X_prep = self._prepare_batch(X)
        for i in range(X_prep.shape[0]):
            self._update_prepared(X_prep[i])

    # ------------------------------------------------------------------
    # Periodic cleanup & epoch renormalization
    # ------------------------------------------------------------------
    @torch.no_grad()
    def cleanup(self) -> None:
        """Prune weak MCs, dangling/weak shared edges, renormalize epoch, and shrink if sparse."""
        if self._n_mcs == 0:
            self._t0 = self.t
            return

        dt = self.t - self._t0
        weak_scaled = math.exp((dt - self.t_gap) * self._lambda_ln2)
        edge_scaled = self.alpha * weak_scaled
        inv_inc = math.exp(-dt * self._lambda_ln2)

        keep_indices: List[int] = []
        new_weights: List[float] = []
        new_ids: List[int] = []
        removed_ids: set[int] = set()

        weights = self._weights
        idx_to_id = self._idx_to_id
        for idx in range(self._n_mcs):
            w = weights[idx]
            if w < weak_scaled:
                removed_ids.add(idx_to_id[idx])
            else:
                keep_indices.append(idx)
                new_weights.append(w * inv_inc)
                new_ids.append(idx_to_id[idx])

        if removed_ids:
            assert self._centers_buf is not None and self._norm_sq_buf is not None
            new_m = len(keep_indices)
            if new_m > 0:
                idx_t = torch.tensor(keep_indices, dtype=torch.long, device=self.device)
                self._centers_buf[:new_m] = self._centers_buf[idx_t]
                self._norm_sq_buf[:new_m] = self._norm_sq_buf[idx_t]
            self._n_mcs = new_m
            self._idx_to_id = new_ids
            self._is_dirty = True

        self._weights = new_weights

        old_shared = self._shared
        new_shared: Dict[int, float] = {}
        mask = _ID_MASK
        if removed_ids:
            for key, s_val in old_shared.items():
                if s_val >= edge_scaled:
                    if (key >> _ID_BITS) not in removed_ids and (key & mask) not in removed_ids:
                        new_shared[key] = s_val * inv_inc
        else:
            for key, s_val in old_shared.items():
                if s_val >= edge_scaled:
                    new_shared[key] = s_val * inv_inc

        if len(new_shared) != len(old_shared):
            self._is_dirty = True
        self._shared = new_shared

        self._t0 = self.t
        self._maybe_shrink()

        if self.event_bus._observers and (removed_ids or len(new_shared) != len(old_shared)):
            self.event_bus.emit(
                "cleanup",
                {
                    "t": self.t,
                    "removed_mcs": len(removed_ids),
                    "remaining_mcs": self._n_mcs,
                    "remaining_edges": len(new_shared),
                },
            )

    # ------------------------------------------------------------------
    # Offline reclustering (Array-based Union-Find)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def recluster(self, force: bool = False) -> List[List[int]]:
        """Extract macro-clusters from strong MCs and alpha-connected shared edges."""
        if not self._is_dirty and not force:
            return self._macro_clusters

        if self._n_mcs == 0:
            self._clear_offline_cache()
            self._is_dirty = False
            return self._macro_clusters

        inc = math.exp((self.t - self._t0) * self._lambda_ln2)
        strong_thresh = self.w_min * inc

        strong_row_indices: List[int] = []
        strong_ids: List[int] = []
        strong_weights: List[float] = []
        id_to_pos: Dict[int, int] = {}

        weights = self._weights
        idx_to_id = self._idx_to_id
        for idx in range(self._n_mcs):
            w = weights[idx]
            if w >= strong_thresh:
                pos = len(strong_ids)
                mc_id = idx_to_id[idx]
                strong_row_indices.append(idx)
                strong_ids.append(mc_id)
                strong_weights.append(w)
                id_to_pos[mc_id] = pos

        m_strong = len(strong_ids)
        if m_strong == 0:
            self._clear_offline_cache()
            self._is_dirty = False
            return self._macro_clusters

        # Array-based Union-Find (path halving + union by rank)
        parent = list(range(m_strong))
        rank = [0] * m_strong

        def find(u: int) -> int:
            while parent[u] != u:
                parent[u] = parent[parent[u]]
                u = parent[u]
            return u

        def union(u: int, v: int) -> None:
            ru = find(u)
            rv = find(v)
            if ru == rv:
                return
            if rank[ru] < rank[rv]:
                parent[ru] = rv
            elif rank[ru] > rank[rv]:
                parent[rv] = ru
            else:
                parent[rv] = ru
                rank[ru] += 1

        half_alpha = self._half_alpha
        mask = _ID_MASK
        for key, s_val in self._shared.items():
            u = id_to_pos.get(key >> _ID_BITS)
            if u is None:
                continue
            v = id_to_pos.get(key & mask)
            if v is None:
                continue
            w_sum = strong_weights[u] + strong_weights[v]
            if w_sum > 0.0 and s_val >= half_alpha * w_sum:
                union(u, v)

        # Deterministic component extraction (strong_ids is already strictly ascending)
        root_to_cluster_idx: Dict[int, int] = {}
        macro_clusters: List[List[int]] = []
        mc_to_macro: Dict[int, int] = {}
        strong_labels_list: List[int] = [0] * m_strong

        for u in range(m_strong):
            root = find(u)
            label = root_to_cluster_idx.get(root)
            if label is None:
                label = len(macro_clusters)
                root_to_cluster_idx[root] = label
                macro_clusters.append([])
            mc_id = strong_ids[u]
            macro_clusters[label].append(mc_id)
            mc_to_macro[mc_id] = label
            strong_labels_list[u] = label

        assert self._centers_buf is not None and self._norm_sq_buf is not None
        row_idx_t = torch.tensor(strong_row_indices, dtype=torch.long, device=self.device)
        self._macro_clusters = macro_clusters
        self._mc_to_macro = mc_to_macro
        self._strong_centers = self._centers_buf[row_idx_t].clone()
        self._strong_norm_sq = self._norm_sq_buf[row_idx_t].clone()
        self._strong_macro_labels = torch.tensor(
            strong_labels_list, dtype=torch.long, device=self.device
        )
        self._is_dirty = False
        return self._macro_clusters

    # ------------------------------------------------------------------
    # Prediction (non-convex shape preserving)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def predict_one(self, x: torch.Tensor) -> int:
        """Predict macro-cluster label for a single point (-1 if empty or noise)."""
        if self._is_dirty:
            self.recluster()
        if (
            self._strong_centers is None
            or self._strong_norm_sq is None
            or self._strong_macro_labels is None
        ):
            return -1

        x_prep = self._prepare_single(x)
        x_norm_sq = torch.dot(x_prep, x_prep)
        dist_sq = torch.addmv(
            self._strong_norm_sq, self._strong_centers, x_prep, beta=1.0, alpha=-2.0
        ).add_(x_norm_sq)
        idx = int(torch.argmin(dist_sq).item())

        if self.assign_noise:
            diff = x_prep - self._strong_centers[idx]
            exact_sq = float(torch.dot(diff, diff).item())
            if exact_sq > self.r_sq:
                return -1

        return int(self._strong_macro_labels[idx].item())

    @torch.no_grad()
    def predict_batch(self, X: torch.Tensor, chunk_size: int = 4096) -> torch.Tensor:
        """Predict macro-cluster labels for a 2D batch X of shape (B, d)."""
        if chunk_size < 1:
            raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
        if self._is_dirty:
            self.recluster()

        X_prep = self._prepare_batch(X)
        n_samples = X_prep.shape[0]
        if n_samples == 0:
            return torch.empty((0,), dtype=torch.long, device=self.device)
        if self._strong_centers is None or self._strong_macro_labels is None:
            return torch.full((n_samples,), -1, dtype=torch.long, device=self.device)

        outputs: List[torch.Tensor] = []
        for start in range(0, n_samples, chunk_size):
            chunk = X_prep[start : start + chunk_size]
            dists = torch.cdist(chunk, self._strong_centers, p=2.0)
            min_dists, nearest_idx = dists.min(dim=1)
            labels = self._strong_macro_labels[nearest_idx]
            if self.assign_noise:
                labels = torch.where(min_dists <= self.r, labels, -1)
            outputs.append(labels)

        return outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=0)

    # ------------------------------------------------------------------
    # Introspection, properties & BaseClusterer adapters
    # ------------------------------------------------------------------
    @torch.no_grad()
    def get_micro_clusters(self) -> Tuple[List[int], Optional[torch.Tensor], List[float]]:
        """Return (mc_ids, centers_copy, true_faded_weights_at_t)."""
        if self._n_mcs == 0 or self._centers_buf is None:
            return [], None, []

        inv_inc = math.exp(-(self.t - self._t0) * self._lambda_ln2)
        faded_weights = [w * inv_inc for w in self._weights]
        return (
            list(self._idx_to_id),
            self._centers_buf[: self._n_mcs].clone(),
            faded_weights,
        )

    @property
    def n_micro_clusters(self) -> int:
        return self._n_mcs

    @property
    def n_shared_edges(self) -> int:
        return len(self._shared)

    @property
    def n_clusters(self) -> int:
        if self._is_dirty:
            self.recluster()
        return len(self._macro_clusters)

    @torch.no_grad()
    def process_point(self, x: torch.Tensor, predict: bool = False, **kwargs: Any) -> int:
        """Adapter for streaming loops: updates state without forcing recluster unless predict=True."""
        self.update(x)
        return self.predict_one(x) if predict else -1

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> int:
        """Alias for predict_one(x)."""
        return self.predict_one(x)

    def get_state(self) -> Dict[str, Any]:
        return {
            "t": self.t,
            "t0": self._t0,
            "dim": self._dim,
            "n_micro_clusters": self._n_mcs,
            "n_shared_edges": len(self._shared),
            "n_clusters": len(self._macro_clusters) if not self._is_dirty else None,
            "capacity": self._capacity,
            "is_dirty": self._is_dirty,
            "params": {
                "r": self.r,
                "decay_lambda": self.decay_lambda,
                "t_gap": self.t_gap,
                "w_min": self.w_min,
                "alpha": self.alpha,
                "strict_collapse": self.strict_collapse,
                "assign_noise": self.assign_noise,
                "normalize_inputs": self.normalize_inputs,
            },
        }
