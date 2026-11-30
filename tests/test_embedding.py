import csv
import tempfile
import types
import unicodedata
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
import torch.nn as nn

from clustering_test.embedding import (
    ContentEmbeddingPipeline,
    normalize_vietnamese_text,
)
from clustering_test.embedding.pipeline import _should_auto_word_segment


class _DummyConfig:
    hidden_size = 16


class _DummyEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.config = _DummyConfig()
        self.emb = nn.Embedding(100, 16)

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        return types.SimpleNamespace(last_hidden_state=self.emb(input_ids))


class _DummyTokenizer:
    def __call__(self, texts, padding=True, truncation=True, max_length=256, return_tensors="pt"):
        lens = [min(max(len(t.split()), 1), max_length) for t in texts]
        max_len = max(lens)
        input_ids = torch.zeros((len(texts), max_len), dtype=torch.long)
        mask = torch.zeros((len(texts), max_len), dtype=torch.long)
        for i, length in enumerate(lens):
            input_ids[i, :length] = torch.arange(1, length + 1) % 99 + 1
            mask[i, :length] = 1
        return {"input_ids": input_ids, "attention_mask": mask}


class TestEmbedding(unittest.TestCase):
    def test_vietnamese_normalization_and_auto_segment(self) -> None:
        nfd = unicodedata.normalize("NFD", "Tiếng   Việt\n\tchuẩn  ")
        self.assertEqual(normalize_vietnamese_text(nfd), "Tiếng Việt chuẩn")
        self.assertTrue(_should_auto_word_segment("bkai-foundation-models/vietnamese-bi-encoder"))
        self.assertFalse(_should_auto_word_segment("BAAI/bge-m3"))

    @mock.patch("clustering_test.embedding.pipeline.AutoTokenizer.from_pretrained", return_value=_DummyTokenizer())
    @mock.patch("clustering_test.embedding.pipeline.AutoModel.from_pretrained", return_value=_DummyEncoder())
    def test_encode_csv_and_save_formats(self, _mock_model, _mock_tok) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            csv_path = tmp_path / "input.csv"
            with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=["id", "content"])
                writer.writeheader()
                writer.writerow({"id": "101", "content": "Thuê phòng quận Gò Vấp"})
                writer.writerow({"id": "102", "content": "."})
                writer.writerow({"id": "103", "content": "Bán điện thoại mới 100%"})

            pipe = ContentEmbeddingPipeline(
                model_name="BAAI/bge-m3",
                pooling="cls",
                batch_size=2,
                device="cpu",
                normalize=True,
            )
            ids, emb = pipe.encode_csv(csv_path, min_length=2, show_progress=False)
            self.assertEqual(ids, ["101", "103"])
            self.assertEqual(tuple(emb.shape), (2, 16))
            self.assertTrue(torch.allclose(torch.norm(emb, p=2, dim=1), torch.ones(2), atol=1e-5))

            pt_out = tmp_path / "emb.pt"
            npy_out = tmp_path / "emb.npy"
            pipe.save_embeddings(ids, emb, pt_out)
            pipe.save_embeddings(ids, emb, npy_out)

            loaded_pt = torch.load(pt_out, weights_only=False)
            self.assertEqual(loaded_pt["ids"], ids)
            self.assertEqual(loaded_pt["pooling"], "cls")
            self.assertTrue(torch.equal(loaded_pt["embeddings"], emb))

            loaded_npy = np.load(npy_out)
            self.assertEqual(loaded_npy.shape, (2, 16))
            self.assertTrue((tmp_path / "emb.ids.csv").exists())

            with self.assertRaises(ValueError):
                pipe.encode_csv(csv_path, content_col="missing_col", show_progress=False)


if __name__ == "__main__":
    unittest.main()
