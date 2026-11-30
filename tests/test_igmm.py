from __future__ import annotations

import math
import unittest

import numpy as np
from scipy.linalg import inv as scipy_inv
from scipy.spatial.distance import mahalanobis as scipy_mahalanobis
from sklearn.metrics import adjusted_rand_score
import torch

from clustering_test.clustering import (
    AnomalyRecord,
    ClusterEventBus,
    ClusterObserver,
    ClusterSignature,
    ClustererFactory,
    IGMM,
)
from clustering_test.clustering.igmm import (
    compute_mahalanobis_matrix,
    gaussian_entropy,
    mahalanobis_distances,
    merge_gaussian_stats,
    relative_entropy_change,
)


class _RecordingObserver(ClusterObserver):
    def __init__(self) -> None:
        self.events: list[tuple[str, dict]] = []

    def on_event(self, event_name: str, payload: dict) -> None:
        self.events.append((event_name, payload))


class TestIGMM(unittest.TestCase):
    # ------------------------------------------------------------------
    # Checklist #1: Exact algebra of Gaussian signature merging
    # ------------------------------------------------------------------
    def test_merge_exactness(self) -> None:
        rng = np.random.default_rng(12345)
        A_np = rng.normal(loc=2.5, scale=1.7, size=(120, 4)).astype(np.float64)
        B_np = rng.normal(loc=-1.8, scale=0.9, size=(80, 4)).astype(np.float64)
        AB_np = np.vstack([A_np, B_np])

        mean_a = torch.as_tensor(A_np.mean(axis=0), dtype=torch.float64)
        cov_a = torch.as_tensor(np.cov(A_np, rowvar=False, bias=True), dtype=torch.float64)
        mean_b = torch.as_tensor(B_np.mean(axis=0), dtype=torch.float64)
        cov_b = torch.as_tensor(np.cov(B_np, rowvar=False, bias=True), dtype=torch.float64)

        n_p, mean_p, cov_p = merge_gaussian_stats(
            len(A_np), mean_a, cov_a, len(B_np), mean_b, cov_b
        )

        expected_mean = torch.as_tensor(AB_np.mean(axis=0), dtype=torch.float64)
        expected_cov = torch.as_tensor(
            np.cov(AB_np, rowvar=False, bias=True), dtype=torch.float64
        )
        expected_cov_torch = torch.cov(
            torch.as_tensor(AB_np, dtype=torch.float64).T, correction=0
        )

        self.assertEqual(n_p, 200)
        self.assertLess(float((mean_p - expected_mean).abs().max().item()), 1e-12)
        self.assertLess(float((cov_p - expected_cov).abs().max().item()), 1e-12)
        self.assertLess(float((cov_p - expected_cov_torch).abs().max().item()), 1e-12)
        self.assertEqual(float((cov_p - cov_p.T).abs().max().item()), 0.0)

    # ------------------------------------------------------------------
    # Checklist #2: Negative entropy sign protection & MVN cross-check
    # ------------------------------------------------------------------
    def test_negative_entropy_sign_protection(self) -> None:
        eps = 1e-6
        cov_small_1 = 1e-3 * torch.eye(3, dtype=torch.float64)
        cov_small_2 = 1e-3 * torch.eye(3, dtype=torch.float64)
        mean_1 = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float64)
        mean_2 = torch.tensor([0.15, -0.1, 0.05], dtype=torch.float64)

        _, _, cov_merged = merge_gaussian_stats(
            50, mean_1, cov_small_1, 50, mean_2, cov_small_2
        )

        e1 = gaussian_entropy(cov_small_1, cov_reg_eps=eps)
        e_merged = gaussian_entropy(cov_merged, cov_reg_eps=eps)

        # Cross-check entropy against PyTorch's MultivariateNormal reference
        mvn_ref = torch.distributions.MultivariateNormal(
            loc=mean_1, covariance_matrix=cov_small_1 + eps * torch.eye(3, dtype=torch.float64)
        )
        e1_ref_bits = float(mvn_ref.entropy().item()) / math.log(2.0)
        self.assertLess(abs(e1 - e1_ref_bits), 1e-12)

        # Negative entropy guard: e1 < 0 and e_merged > e1 => Delta e1 must be > 0
        self.assertLess(e1, 0.0)
        self.assertGreater(e_merged, e1)
        de1 = relative_entropy_change(e_merged, e1)
        self.assertGreater(de1, 0.0)

    # ------------------------------------------------------------------
    # Checklist #3: Mahalanobis accuracy vs SciPy & rank-1 singularity
    # ------------------------------------------------------------------
    def test_mahalanobis_accuracy_and_singular_stability(self) -> None:
        rng = np.random.default_rng(7)
        A = rng.normal(size=(3, 3))
        cov_np = A @ A.T + 0.25 * np.eye(3)
        mean_np = np.array([1.2, -0.7, 3.4], dtype=np.float64)
        X_np = rng.normal(loc=mean_np, scale=2.0, size=(50, 3)).astype(np.float64)
        eps = 1e-6

        vi = scipy_inv(cov_np + eps * np.eye(3))
        ref_dists = np.array(
            [scipy_mahalanobis(row, mean_np, vi) for row in X_np], dtype=np.float64
        )

        got_dists = mahalanobis_distances(
            torch.as_tensor(X_np, dtype=torch.float64),
            torch.as_tensor(mean_np, dtype=torch.float64),
            torch.as_tensor(cov_np, dtype=torch.float64),
            cov_reg_eps=eps,
        ).numpy()

        max_err = float(np.max(np.abs(got_dists - ref_dists)))
        self.assertLess(max_err, 1e-10)

        # Rank-1 singular covariance in 3D must not raise LinAlgError
        v = torch.tensor([1.0, -2.0, 0.5], dtype=torch.float64)
        singular_cov = torch.outer(v, v)
        self.assertEqual(int(torch.linalg.matrix_rank(singular_cov).item()), 1)

        sing_dists = mahalanobis_distances(
            torch.as_tensor(X_np, dtype=torch.float64),
            torch.as_tensor(mean_np, dtype=torch.float64),
            singular_cov,
            cov_reg_eps=eps,
        )
        self.assertEqual(sing_dists.shape, (50,))
        self.assertTrue(bool(torch.isfinite(sing_dists).all().item()))
        self.assertTrue(bool((sing_dists >= 0.0).all().item()))

    # ------------------------------------------------------------------
    # Checklist #4: End-to-End stream convergence, compression & anomalies
    # ------------------------------------------------------------------
    def test_end_to_end_stream_compression_and_anomalies(self) -> None:
        rng = np.random.default_rng(42)
        centers = np.array(
            [[-20.0, -20.0], [20.0, -20.0], [-20.0, 20.0], [20.0, 20.0]],
            dtype=np.float64,
        )
        sigma = 2.0

        inlier_parts = []
        label_parts = []
        for cid, center in enumerate(centers):
            pts = rng.normal(loc=center, scale=sigma, size=(1000, 2))
            inlier_parts.append(pts)
            label_parts.append(np.full(1000, cid, dtype=np.int64))

        X_inliers = np.vstack(inlier_parts)
        y_inliers = np.concatenate(label_parts)

        # 10 outliers each placed > 6*sigma (specifically 6.5*sigma) from nearest center
        angles = rng.uniform(0.0, 2.0 * np.pi, size=10)
        outliers = []
        for idx, ang in enumerate(angles):
            base_c = centers[idx % 4]
            offset = 6.5 * sigma * np.array([math.cos(ang), math.sin(ang)])
            pt = base_c + offset
            nearest_d = float(np.min(np.linalg.norm(centers - pt, axis=1)))
            self.assertGreater(nearest_d, 6.0 * sigma)
            outliers.append(pt)
        X_outliers = np.vstack(outliers)

        X_all = np.vstack([X_inliers, X_outliers])
        perm = rng.permutation(len(X_all))
        X_shuffled = torch.as_tensor(X_all[perm], dtype=torch.float64)

        # Split into 8 chunks (~501 points each)
        chunks = torch.tensor_split(X_shuffled, 8)
        self.assertEqual(len(chunks), 8)

        model = IGMM(k_local=8, random_state=42)
        for chunk in chunks:
            model.process_chunk(chunk)

        orig_n_clusters = model.n_clusters
        orig_n_anomalies = model.n_anomalies

        compressed_clusters, compressed_anomalies = model.compress(
            target_k=4, in_place=False
        )

        # Query-mode compression must not mutate stream state
        self.assertEqual(model.n_clusters, orig_n_clusters)
        self.assertEqual(model.n_anomalies, orig_n_anomalies)
        self.assertEqual(len(compressed_clusters), 4)

        # Evaluate ARI on the 4,000 inliers using minimum Mahalanobis assignment
        y_pred = model.predict_batch(
            torch.as_tensor(X_inliers, dtype=torch.float64),
            clusters=compressed_clusters,
        ).numpy()
        ari = adjusted_rand_score(y_inliers, y_pred)
        self.assertGreater(ari, 0.90)

        # Verify at least 9/10 injected outliers were detected with non-empty profiles
        detected_pts = (
            torch.stack([rec.point for rec in compressed_anomalies], dim=0).numpy()
            if compressed_anomalies
            else np.empty((0, 2))
        )
        matched_records: list[AnomalyRecord] = []
        for out_pt in X_outliers:
            if len(detected_pts) == 0:
                continue
            dists = np.linalg.norm(detected_pts - out_pt, axis=1)
            min_idx = int(np.argmin(dists))
            if dists[min_idx] < 1e-10:
                matched_records.append(compressed_anomalies[min_idx])

        self.assertGreaterEqual(len(matched_records), 9)
        for rec in matched_records:
            self.assertGreater(len(rec.temporal_profile), 0)
            self.assertGreater(len(rec.compression_profile), 0)
            self.assertEqual(rec.compression_profile[-1][0], 4)

    # ------------------------------------------------------------------
    # Checklist #5: Concept drift tracking & growth_history invariant
    # ------------------------------------------------------------------
    def test_concept_drift_and_growth_history_invariant(self) -> None:
        rng = np.random.default_rng(2024)
        c1 = np.array([0.0, 0.0], dtype=np.float64)
        c2 = np.array([15.0, 0.0], dtype=np.float64)
        c3 = np.array([7.5, 16.0], dtype=np.float64)

        model = IGMM(k_local=4, random_state=7)
        total_stream_points = 0

        # Chunks 1-3: Cluster 1 and Cluster 2 only
        for _ in range(3):
            pts = np.vstack(
                [
                    rng.normal(c1, 0.8, size=(150, 2)),
                    rng.normal(c2, 0.8, size=(150, 2)),
                ]
            )
            rng.shuffle(pts)
            model.process_chunk(torch.as_tensor(pts, dtype=torch.float64))
            total_stream_points += len(pts)

        # Chunks 4-6: Cluster 3 emerges (Concept Drift)
        for _ in range(3):
            pts = np.vstack(
                [
                    rng.normal(c1, 0.8, size=(120, 2)),
                    rng.normal(c2, 0.8, size=(120, 2)),
                    rng.normal(c3, 0.8, size=(120, 2)),
                ]
            )
            rng.shuffle(pts)
            model.process_chunk(torch.as_tensor(pts, dtype=torch.float64))
            total_stream_points += len(pts)

        self.assertEqual(model.t, 6)
        self.assertEqual(model.total_points, total_stream_points)
        self.assertTrue(any(c.created_at >= 4 for c in model.base_clusters))

        growth_sum = sum(
            sum(c.growth_history.values()) for c in model.base_clusters
        )
        n_points_sum = sum(c.n_points for c in model.base_clusters)
        self.assertEqual(growth_sum, total_stream_points)
        self.assertEqual(n_points_sum, total_stream_points)

        # Growth-history conservation must also hold after compression
        compressed, _ = model.compress(target_k=3, in_place=False)
        self.assertEqual(len(compressed), 3)
        self.assertTrue(any(c.created_at >= 4 for c in compressed))
        self.assertEqual(
            sum(sum(c.growth_history.values()) for c in compressed),
            total_stream_points,
        )

    # ------------------------------------------------------------------
    # Additional Engineering & Edge-Case Tests
    # ------------------------------------------------------------------
    def test_determinism_and_query_compression_rng_isolation(self) -> None:
        rng = np.random.default_rng(99)
        c1 = torch.as_tensor(rng.normal([0.0, 0.0], 1.0, size=(200, 2)), dtype=torch.float64)
        c2 = torch.as_tensor(rng.normal([8.0, 8.0], 1.0, size=(200, 2)), dtype=torch.float64)

        m1 = IGMM(k_local=6, random_state=123)
        m2 = IGMM(k_local=6, random_state=123)

        m1.process_chunk(c1)
        m2.process_chunk(c1)
        # Running read-only compress on m1 must not change its RNG state for chunk 2
        m1.compress(target_k=2, in_place=False)
        m1.process_chunk(c2)
        m2.process_chunk(c2)

        self.assertEqual(m1.n_clusters, m2.n_clusters)
        self.assertEqual(m1.n_anomalies, m2.n_anomalies)
        for b1, b2 in zip(m1.base_clusters, m2.base_clusters):
            self.assertEqual(b1.cluster_id, b2.cluster_id)
            self.assertEqual(b1.n_points, b2.n_points)
            self.assertTrue(torch.allclose(b1.mean, b2.mean, atol=1e-12))
            self.assertTrue(torch.allclose(b1.cov, b2.cov, atol=1e-12))

    def test_memory_isolation_no_raw_chunk_storage_leak(self) -> None:
        rng = np.random.default_rng(55)
        pts = rng.normal([0.0, 0.0], 1.0, size=(300, 2))
        pts[0] = np.array([10.0, 10.0])  # guaranteed outlier
        chunk = torch.as_tensor(pts, dtype=torch.float64)

        model = IGMM(k_local=2, random_state=55)
        model.process_chunk(chunk)

        self.assertGreaterEqual(model.n_anomalies, 1)
        for rec in model.anomalies:
            expected_bytes = rec.point.numel() * rec.point.element_size()
            self.assertEqual(rec.point.untyped_storage().nbytes(), expected_bytes)

        # Ensure no attribute holds the full chunk tensor
        for val in model.__dict__.values():
            self.assertIsNot(val, chunk)

    def test_factory_events_tiny_chunks_and_inplace_compression(self) -> None:
        self.assertIn("igmm", ClustererFactory.available())
        bus = ClusterEventBus()
        obs = _RecordingObserver()
        bus.subscribe(obs)

        model = ClustererFactory.create(
            "igmm",
            k_local=4,
            max_base_clusters=3,
            random_state=11,
            event_bus=bus,
        )
        self.assertIsInstance(model, IGMM)
        self.assertEqual(model.predict(torch.zeros(3)), -1)

        # Tiny chunks (N_t = 1 and N_t = 2) and numpy array input
        model.process_chunk(np.array([[0.0, 0.0, 0.0]]))
        model.process_chunk(torch.tensor([[10.0, 10.0, 10.0], [10.1, 9.9, 10.0]]))
        model.partial_fit(torch.tensor([[-10.0, 0.0, 5.0], [-10.2, 0.1, 4.9], [-9.9, -0.1, 5.1]]))
        model.update_batch(torch.tensor([[0.0, 15.0, -5.0], [0.1, 14.9, -5.1], [-0.1, 15.1, -4.9]]))

        # max_base_clusters=3 must keep base_clusters <= 3 via automatic in-place compression
        self.assertLessEqual(model.n_clusters, 3)

        pred_single = model.predict(torch.tensor([0.0, 0.0, 0.0]))
        self.assertIn(pred_single, [c.cluster_id for c in model.base_clusters])

        labels, dists = model.predict_batch(
            torch.tensor([[0.0, 0.0, 0.0], [10.0, 10.0, 10.0]]),
            return_distances=True,
        )
        self.assertEqual(labels.shape, (2,))
        self.assertEqual(dists.shape, (2,))
        self.assertTrue(bool((dists >= 0.0).all().item()))

        state = model.get_state()
        self.assertEqual(state["t"], 4)
        self.assertEqual(state["dim"], 3)
        self.assertEqual(state["total_points"], 9)
        self.assertTrue(any(name == "chunk_processed" for name, _ in obs.events))
        self.assertTrue(any(name == "clusters_compressed" for name, _ in obs.events))

        # Distance matrix shape check
        D = compute_mahalanobis_matrix(
            torch.zeros((5, 3), dtype=torch.float64), model.base_clusters
        )
        self.assertEqual(D.shape, (model.n_clusters, 5))


if __name__ == "__main__":
    unittest.main()
