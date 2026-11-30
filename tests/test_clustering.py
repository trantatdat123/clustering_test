import unittest

import torch

from clustering_test.clustering import (
    ClustererFactory,
    ClusterEventBus,
    ClusterObserver,
)


class _RecordingObserver(ClusterObserver):
    def __init__(self) -> None:
        self.events: list[tuple[str, dict]] = []

    def on_event(self, event_name: str, payload: dict) -> None:
        self.events.append((event_name, payload))


class TestClustering(unittest.TestCase):
    def test_factory_registers_ogmm_aliases(self) -> None:
        available = ClustererFactory.available()
        self.assertIn("ogmm", available)
        self.assertIn("ogmc", available)
        self.assertIn("gaussian_lda", available)
        self.assertIn("glda", available)
        self.assertIn("sde_dpmm", available)
        self.assertIn("sdedpmm", available)

    def test_ogmc_process_predict_and_state(self) -> None:
        """Kiểm thử tích hợp OGMC chuẩn paper qua ClustererFactory và ClusterEventBus."""
        torch.manual_seed(42)
        bus = ClusterEventBus()
        observer = _RecordingObserver()
        bus.subscribe(observer)

        dim = 16
        model = ClustererFactory.create(
            "ogmm",
            dim=dim,
            thr_f=0.45,
            thr_wc=0.65,
            thr_sc=0.40,
            ns_r=4,
            nc_r=5,
            normalize_inputs=True,
            event_bus=bus,
        )

        center_a = torch.randn(dim)
        center_a = center_a / torch.linalg.norm(center_a)
        center_b = -center_a
        stream_a = center_a + 0.05 * torch.randn(30, dim)
        stream_b = center_b + 0.05 * torch.randn(30, dim)

        for x in torch.cat([stream_a, stream_b], dim=0):
            model.process_point(x)

        self.assertEqual(model.n_clusters, 2)
        pred_a = model.predict(stream_a[0])
        pred_b = model.predict(stream_b[0])
        self.assertNotEqual(pred_a, pred_b)

        state = model.get_state()
        self.assertEqual(state["t"], 60)
        self.assertEqual(state["n_clusters"], model.n_clusters)
        self.assertGreaterEqual(state["n_micro_clusters"], 2)
        self.assertTrue(any(name == "cluster_created" for name, _ in observer.events))


if __name__ == "__main__":
    unittest.main()
