from __future__ import annotations

import argparse
import math
import time
from typing import Dict, List, Optional, Tuple

import torch

from clustering_test.clustering import ClustererFactory, DBSTREAM
from clustering_test.clustering.dbstream import _pack_edge_key, _unpack_edge_key


class _ReferenceLazyDBSTREAM:
    """Naive textbook lazy-fading DBSTREAM reference (explicit per-MC & per-edge timestamps)."""

    def __init__(
        self,
        r: float,
        decay_lambda: float = 0.001,
        t_gap: int = 1000,
        w_min: float = 3.0,
        alpha: float = 0.3,
        strict_collapse: bool = False,
    ) -> None:
        self.r = r
        self.r_sq = r * r
        self.decay_lambda = decay_lambda
        self.t_gap = t_gap
        self.w_min = w_min
        self.alpha = alpha
        self.strict_collapse = strict_collapse
        self.neg_inv_two_sigma_sq = -4.5 / self.r_sq

        self.t = 0
        self.next_id = 0
        self.mcs: Dict[int, List] = {}  # mc_id -> [center, weight, last_t]
        self.shared: Dict[Tuple[int, int], List] = {}  # (i, j) -> [s_val, last_t]

    def _fade(self, val: float, dt: int) -> float:
        return val * (2.0 ** (-self.decay_lambda * dt))

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        self.t += 1
        x = x.detach().double().reshape(-1)
        nn_ids: List[int] = []
        nn_dists_sq: List[float] = []

        for mc_id, (center, _w, _lt) in self.mcs.items():
            diff = x - center
            d2 = float(torch.dot(diff, diff).item())
            if d2 <= self.r_sq:
                nn_ids.append(mc_id)
                nn_dists_sq.append(d2)

        if not nn_ids:
            self.mcs[self.next_id] = [x.clone(), 1.0, self.t]
            self.next_id += 1
        else:
            old_centers = {mc_id: self.mcs[mc_id][0].clone() for mc_id in nn_ids}
            for mc_id, d2 in zip(nn_ids, nn_dists_sq):
                c, w, lt = self.mcs[mc_id]
                w = self._fade(w, self.t - lt) + 1.0
                h = math.exp(d2 * self.neg_inv_two_sigma_sq)
                self.mcs[mc_id] = [c + h * (x - c), w, self.t]

            for a in range(len(nn_ids)):
                for b in range(a + 1, len(nn_ids)):
                    edge = (min(nn_ids[a], nn_ids[b]), max(nn_ids[a], nn_ids[b]))
                    if edge in self.shared:
                        s_val, lt = self.shared[edge]
                        self.shared[edge] = [self._fade(s_val, self.t - lt) + 1.0, self.t]
                    else:
                        self.shared[edge] = [1.0, self.t]

            if len(nn_ids) >= 2:
                reverted = set()
                while True:
                    new_rev = set()
                    for i in range(len(nn_ids)):
                        for j in range(i + 1, len(nn_ids)):
                            id_i, id_j = nn_ids[i], nn_ids[j]
                            diff = self.mcs[id_i][0] - self.mcs[id_j][0]
                            if float(torch.dot(diff, diff).item()) < self.r_sq:
                                if id_i not in reverted:
                                    new_rev.add(id_i)
                                if id_j not in reverted:
                                    new_rev.add(id_j)
                    if not new_rev:
                        break
                    for mc_id in new_rev:
                        self.mcs[mc_id][0] = old_centers[mc_id]
                        reverted.add(mc_id)

        if self.t % self.t_gap == 0:
            self.cleanup()

    def cleanup(self) -> None:
        w_weak = 2.0 ** (-self.decay_lambda * self.t_gap)
        removed = set()
        for mc_id in list(self.mcs.keys()):
            c, w, lt = self.mcs[mc_id]
            w_cur = self._fade(w, self.t - lt)
            if w_cur < w_weak:
                removed.add(mc_id)
                del self.mcs[mc_id]
            else:
                self.mcs[mc_id] = [c, w_cur, self.t]

        edge_weak = self.alpha * w_weak
        for edge in list(self.shared.keys()):
            if edge[0] in removed or edge[1] in removed:
                del self.shared[edge]
                continue
            s_val, lt = self.shared[edge]
            s_cur = self._fade(s_val, self.t - lt)
            if s_cur < edge_weak:
                del self.shared[edge]
            else:
                self.shared[edge] = [s_cur, self.t]

    def recluster(self) -> List[List[int]]:
        strong: Dict[int, float] = {}
        for mc_id, (_c, w, lt) in self.mcs.items():
            w_cur = self._fade(w, self.t - lt)
            if w_cur >= self.w_min:
                strong[mc_id] = w_cur

        adj: Dict[int, List[int]] = {mc_id: [] for mc_id in strong}
        for (i, j), (s_val, lt) in self.shared.items():
            if i in strong and j in strong:
                s_cur = self._fade(s_val, self.t - lt)
                avg_w = 0.5 * (strong[i] + strong[j])
                if avg_w > 0.0 and s_cur / avg_w >= self.alpha:
                    adj[i].append(j)
                    adj[j].append(i)

        visited = set()
        comps: List[List[int]] = []
        for mc_id in sorted(strong.keys()):
            if mc_id in visited:
                continue
            stack = [mc_id]
            comp = []
            visited.add(mc_id)
            while stack:
                cur = stack.pop()
                comp.append(cur)
                for nxt in adj[cur]:
                    if nxt not in visited:
                        visited.add(nxt)
                        stack.append(nxt)
            comps.append(sorted(comp))
        comps.sort(key=lambda c: c[0])
        return comps


def _inject_mc_state(
    model: DBSTREAM,
    mc_ids: List[int],
    centers: torch.Tensor,
    weights: List[float],
    edges: Dict[Tuple[int, int], float],
    t: int = 0,
    t0: int = 0,
) -> None:
    """Helper to load an exact synthetic micro-cluster state into DBSTREAM."""
    n = len(mc_ids)
    dim = int(centers.shape[1])
    model._dim = dim
    model._ensure_capacity(max(n, 1))
    assert model._centers_buf is not None and model._norm_sq_buf is not None
    c = centers.to(device=model.device, dtype=model.dtype)
    model._centers_buf[:n] = c
    model._norm_sq_buf[:n] = (c * c).sum(dim=1)
    model._n_mcs = n
    model._idx_to_id = list(mc_ids)
    model._next_id = max(mc_ids) + 1 if mc_ids else 0
    model._weights = [float(w) for w in weights]
    model._shared = {_pack_edge_key(i, j): float(s) for (i, j), s in edges.items()}
    model.t = t
    model._t0 = t0
    model._is_dirty = True


# ======================================================================
# Acceptance Tests (Section 8 — 10 required tests + Factory/Norm test)
# ======================================================================


def test_paper_fig2_exact_reproduction() -> None:
    model = DBSTREAM(r=1.0, decay_lambda=0.001, t_gap=1000, w_min=5.0, alpha=0.3)
    centers = torch.tensor([[0.0, 0.0], [2.0, 0.0], [4.0, 0.0], [6.0, 0.0]])
    _inject_mc_state(
        model,
        mc_ids=[1, 2, 3, 4],
        centers=centers,
        weights=[8.0, 10.0, 15.0, 16.0],
        edges={(2, 3): 2.0, (3, 4): 7.0},
    )
    assert model.recluster() == [[1], [2], [3, 4]]


def test_undirected_v_shape_connected_component() -> None:
    model = DBSTREAM(r=1.0, decay_lambda=0.001, t_gap=1000, w_min=3.0, alpha=0.3)
    centers = torch.tensor([[0.0, 0.0], [3.0, 0.0], [1.5, 0.0]])
    _inject_mc_state(
        model,
        mc_ids=[0, 1, 2],
        centers=centers,
        weights=[10.0, 10.0, 10.0],
        edges={(0, 2): 5.0, (1, 2): 5.0},
    )
    assert model.recluster() == [[0, 1, 2]]


def test_lazy_fading_in_recluster_and_no_off_by_one() -> None:
    # Part 1: no off-by-one decay right after creating the first MC
    m1 = DBSTREAM(r=0.5, decay_lambda=0.01, w_min=1.0)
    m1.update(torch.tensor([0.0, 0.0]))
    assert m1.recluster() == [[0]]
    ids, _c, faded_w = m1.get_micro_clusters()
    assert ids == [0]
    assert math.isclose(faded_w[0], 1.0, rel_tol=1e-12, abs_tol=1e-12)

    # Part 2: MC weight 10.0 at t=0 fades to 10 * 2^(-3) = 1.25 < w_min=2.0 at t=300
    m2 = DBSTREAM(r=0.5, decay_lambda=0.01, w_min=2.0)
    _inject_mc_state(
        m2,
        mc_ids=[0],
        centers=torch.tensor([[0.0, 0.0]]),
        weights=[10.0],
        edges={},
        t=300,
        t0=0,
    )
    assert m2.recluster() == []


def test_epoch_renormalization_equivalence() -> None:
    torch.manual_seed(123)
    n_points = 5000
    dim = 4
    centers_true = torch.tensor(
        [[0.0, 0.0, 0.0, 0.0], [2.5, 0.0, 0.0, 0.0], [0.0, 2.5, 0.0, 0.0]]
    )
    labels = torch.randint(0, 3, (n_points,))
    X = centers_true[labels] + 0.35 * torch.randn(n_points, dim)

    # decay_lambda=0.05 with t_gap=10000 triggers _renormalize() every 4000 steps (>200/0.05)
    # and we use t_gap=4500 so both _renormalize() and cleanup() trigger multiple times.
    fast = DBSTREAM(
        r=0.8,
        decay_lambda=0.05,
        t_gap=4500,
        w_min=1.5,
        alpha=0.2,
        strict_collapse=False,
        dtype=torch.float64,
    )
    ref = _ReferenceLazyDBSTREAM(
        r=0.8,
        decay_lambda=0.05,
        t_gap=4500,
        w_min=1.5,
        alpha=0.2,
        strict_collapse=False,
    )

    fast.update_batch(X.double())
    for i in range(n_points):
        ref.update(X[i].double())

    fast_ids, fast_centers, fast_weights = fast.get_micro_clusters()
    ref_ids = sorted(ref.mcs.keys())
    assert fast_ids == ref_ids
    assert fast_centers is not None

    for idx, mc_id in enumerate(ref_ids):
        ref_c, ref_w, ref_lt = ref.mcs[mc_id]
        ref_faded_w = ref._fade(ref_w, ref.t - ref_lt)
        assert torch.allclose(fast_centers[idx], ref_c.double(), atol=1e-6, rtol=1e-6)
        assert math.isclose(fast_weights[idx], ref_faded_w, rel_tol=1e-6, abs_tol=1e-6)

    inv_inc = math.exp(-(fast.t - fast._t0) * fast._lambda_ln2)
    fast_edges = {_unpack_edge_key(k): v * inv_inc for k, v in fast._shared.items()}
    ref_edges = {
        edge: ref._fade(s_val, ref.t - lt) for edge, (s_val, lt) in ref.shared.items()
    }
    assert set(fast_edges.keys()) == set(ref_edges.keys())
    for edge, ref_s in ref_edges.items():
        assert math.isclose(fast_edges[edge], ref_s, rel_tol=1e-6, abs_tol=1e-6)

    assert fast.recluster() == ref.recluster()


def test_cleanup_expiration_timing_exact() -> None:
    # lambda=0.01, t_gap=1000, w=10 at t=0 -> survives at t=1332, pruned at t=1333
    m_alive = DBSTREAM(r=0.5, decay_lambda=0.01, t_gap=1000)
    _inject_mc_state(
        m_alive,
        mc_ids=[0],
        centers=torch.tensor([[0.0, 0.0]]),
        weights=[10.0],
        edges={},
        t=1332,
        t0=0,
    )
    m_alive.cleanup()
    assert m_alive.n_micro_clusters == 1

    m_dead = DBSTREAM(r=0.5, decay_lambda=0.01, t_gap=1000)
    _inject_mc_state(
        m_dead,
        mc_ids=[0],
        centers=torch.tensor([[0.0, 0.0]]),
        weights=[10.0],
        edges={},
        t=1333,
        t0=0,
    )
    m_dead.cleanup()
    assert m_dead.n_micro_clusters == 0


def test_cleanup_cascade_delete_and_monotonic_id() -> None:
    model = DBSTREAM(r=0.5, decay_lambda=0.01, t_gap=1000, alpha=0.1)
    centers = torch.tensor([[0.0, 0.0], [10.0, 0.0], [20.0, 0.0], [30.0, 0.0]])
    # Edge (2, 3) inserted before (0, 1); MC 1 expires -> edge (0, 1) must vanish
    _inject_mc_state(
        model,
        mc_ids=[0, 1, 2, 3],
        centers=centers,
        weights=[5000.0, 1e-6, 5000.0, 5000.0],
        edges={(2, 3): 5000.0, (0, 1): 5000.0},
        t=1000,
        t0=0,
    )
    model.cleanup()
    assert model._idx_to_id == [0, 2, 3]
    assert _pack_edge_key(0, 1) not in model._shared
    assert _pack_edge_key(2, 3) in model._shared

    # Expire MC 3 and add a new point -> new ID must be 4 and _idx_to_id strictly increasing
    model._weights[2] = 1e-9
    model.t = 2000
    model.cleanup()
    assert model._idx_to_id == [0, 2]
    assert model.n_shared_edges == 0

    model.update(torch.tensor([100.0, 100.0]))
    assert model._idx_to_id == [0, 2, 4]
    assert all(
        model._idx_to_id[i] < model._idx_to_id[i + 1]
        for i in range(len(model._idx_to_id) - 1)
    )


def test_weak_edge_physical_deletion() -> None:
    model = DBSTREAM(r=0.5, decay_lambda=0.01, t_gap=1000, alpha=0.3)
    # w_weak = 2^(-10) ~ 9.765e-4; edge_weak = 0.3 * w_weak ~ 2.93e-4
    # Keep both MCs alive (weight 100.0) while edge weight is tiny (1e-6)
    _inject_mc_state(
        model,
        mc_ids=[0, 1],
        centers=torch.tensor([[0.0, 0.0], [1.0, 0.0]]),
        weights=[100.0, 100.0],
        edges={(0, 1): 1e-6},
        t=1000,
        t0=0,
    )
    assert model.n_shared_edges == 1
    model.cleanup()
    assert model.n_micro_clusters == 2
    assert model.n_shared_edges == 0
    assert len(model._shared) == 0


def test_collapse_prevention_and_norm_cache_sync() -> None:
    torch.manual_seed(7)
    r = 0.25
    model = DBSTREAM(
        r=r,
        decay_lambda=0.001,
        t_gap=500,
        w_min=2.0,
        alpha=0.2,
        strict_collapse=True,
    )
    X = torch.rand(1000, 2) * 2.0
    model.update_batch(X)

    n = model.n_micro_clusters
    assert n > 1
    assert model._centers_buf is not None and model._norm_sq_buf is not None
    centers = model._centers_buf[:n]
    cached_norms = model._norm_sq_buf[:n]

    # Check pairwise distance >= r - 1e-5 for every distinct pair
    pdist = torch.cdist(centers, centers, p=2.0)
    pdist.fill_diagonal_(float("inf"))
    min_pair_dist = float(pdist.min().item())
    assert min_pair_dist >= r - 1e-5, f"Collapse detected: min_dist={min_pair_dist} < r={r}"

    # Check norm cache sync
    true_norms = (centers * centers).sum(dim=1)
    assert torch.allclose(cached_norms, true_norms, atol=1e-5, rtol=1e-5)


def test_non_convex_concentric_rings_prediction() -> None:
    torch.manual_seed(42)
    n_inner = 1000
    n_outer = 1000

    # Inner solid disk (radius <= 0.4)
    theta_in = torch.rand(n_inner) * (2.0 * math.pi)
    rad_in = 0.4 * torch.sqrt(torch.rand(n_inner))
    inner = torch.stack([rad_in * torch.cos(theta_in), rad_in * torch.sin(theta_in)], dim=1)

    # Outer ring (radius ~ 1.6)
    theta_out = torch.rand(n_outer) * (2.0 * math.pi)
    rad_out = 1.6 + 0.05 * torch.randn(n_outer)
    outer = torch.stack([rad_out * torch.cos(theta_out), rad_out * torch.sin(theta_out)], dim=1)

    X = torch.cat([inner, outer], dim=0)
    y_true = torch.cat(
        [torch.zeros(n_inner, dtype=torch.long), torch.ones(n_outer, dtype=torch.long)]
    )
    perm = torch.randperm(X.shape[0])
    X_shuf = X[perm]
    y_shuf = y_true[perm]

    model = DBSTREAM(
        r=0.4,
        decay_lambda=0.0002,
        t_gap=2000,
        w_min=5.0,
        alpha=0.15,
        assign_noise=True,
    )
    model.update_batch(X_shuf)
    clusters = model.recluster()
    assert len(clusters) == 2, f"Expected 2 macro-clusters, got {len(clusters)}"

    preds = model.predict_batch(X_shuf)
    # Match permutation of cluster labels {0, 1}
    acc_direct = float((preds == y_shuf).float().mean().item())
    acc_swapped = float((preds == (1 - y_shuf)).float().mean().item())
    best_acc = max(acc_direct, acc_swapped)
    assert best_acc >= 0.95, f"Concentric ring accuracy too low: {best_acc:.4f}"

    # Far outlier must receive noise label -1
    outlier = torch.tensor([10.0, 10.0])
    assert model.predict_one(outlier) == -1
    assert int(model.predict_batch(outlier.unsqueeze(0))[0].item()) == -1


def test_edge_cases_and_buffer_resize() -> None:
    model = DBSTREAM(r=0.5, decay_lambda=0.01, t_gap=1000, initial_capacity=4)
    # Operations on empty model
    assert model.recluster() == []
    assert model.n_clusters == 0
    assert model.predict_one(torch.tensor([1.0, 2.0])) == -1
    empty_preds = model.predict_batch(torch.randn(5, 2))
    assert empty_preds.shape == (5,)
    assert torch.all(empty_preds == -1)
    assert model.get_micro_clusters() == ([], None, [])
    model.cleanup()

    # Grow capacity from 4 to >= 200 MCs (well-separated points)
    points = torch.stack(
        [torch.arange(200, dtype=torch.float32) * 5.0, torch.zeros(200)], dim=1
    )
    model.update_batch(points)
    assert model.n_micro_clusters == 200
    assert model._capacity >= 200

    # Expire almost all MCs and verify buffer shrinks via hysteresis
    model._weights = [1e-12] * 195 + [100.0] * 5
    model.t += 1000
    cap_before = model._capacity
    model.cleanup()
    assert model.n_micro_clusters == 5
    assert model._capacity < cap_before


def test_factory_integration_and_normalize_inputs() -> None:
    assert "dbstream" in ClustererFactory.available()
    model = ClustererFactory.create(
        "dbstream",
        r=0.4,
        decay_lambda=0.001,
        t_gap=500,
        w_min=2.0,
        alpha=0.2,
        normalize_inputs=True,
    )
    assert isinstance(model, DBSTREAM)

    torch.manual_seed(0)
    # Two antipodal directions scaled by wildly different magnitudes (1x .. 100x)
    dir_a = torch.tensor([1.0, 0.0, 0.0, 0.0])
    dir_b = torch.tensor([-1.0, 0.0, 0.0, 0.0])
    scales = torch.rand(40, 1) * 99.0 + 1.0
    cluster_a = scales * (dir_a + 0.05 * torch.randn(40, 4))
    cluster_b = scales * (dir_b + 0.05 * torch.randn(40, 4))
    for x in torch.cat([cluster_a, cluster_b], dim=0):
        assert model.process_point(x) == -1

    assert model.n_clusters == 2
    assert model.predict(dir_a * 50.0) != model.predict(dir_b * 50.0)
    state = model.get_state()
    assert state["t"] == 80
    assert state["params"]["normalize_inputs"] is True


# ======================================================================
# Standalone CPU Throughput Benchmark (Section 8 — Group 2)
# ======================================================================


def run_benchmark(n_points: int = 20_000, dim: int = 10) -> Dict[str, float]:
    torch.manual_seed(42)
    n_modes = 20
    modes = torch.randn(n_modes, dim) * 2.5
    mode_idx = torch.randint(0, n_modes, (n_points,))
    X = modes[mode_idx] + 0.25 * torch.randn(n_points, dim)

    model = DBSTREAM(
        r=0.5,
        decay_lambda=0.001,
        t_gap=1000,
        w_min=3.0,
        alpha=0.3,
        strict_collapse=False,
        device="cpu",
    )

    t0 = time.perf_counter()
    model.update_batch(X)
    elapsed_update = time.perf_counter() - t0
    throughput = n_points / elapsed_update

    recluster_runs = 20
    t1 = time.perf_counter()
    for _ in range(recluster_runs):
        model.recluster(force=True)
    recluster_ms = ((time.perf_counter() - t1) / recluster_runs) * 1000.0

    stats = {
        "n_points": float(n_points),
        "dim": float(dim),
        "elapsed_sec": elapsed_update,
        "points_per_sec": throughput,
        "recluster_ms": recluster_ms,
        "n_micro_clusters": float(model.n_micro_clusters),
        "n_shared_edges": float(model.n_shared_edges),
        "n_clusters": float(model.n_clusters),
    }
    print(
        f"[DBSTREAM CPU Benchmark] {n_points:,} pts x {dim}D | "
        f"throughput={throughput:,.0f} pts/s ({elapsed_update:.2f}s) | "
        f"recluster={recluster_ms:.3f} ms | "
        f"MCs={model.n_micro_clusters}, edges={model.n_shared_edges}, clusters={model.n_clusters}"
    )
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run DBSTREAM CPU benchmark.")
    parser.add_argument("--benchmark", action="store_true", help="Run 20k x 10D CPU benchmark.")
    parser.add_argument("--n-points", type=int, default=20_000)
    parser.add_argument("--dim", type=int, default=10)
    args = parser.parse_args()
    if args.benchmark:
        run_benchmark(n_points=args.n_points, dim=args.dim)
