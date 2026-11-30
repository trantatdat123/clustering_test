import argparse
import contextlib
import csv
import random
import re
import unicodedata
from pathlib import Path
from typing import Any, Callable, Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None

PoolingMode = Literal["mean", "cls"]

_WHITESPACE_RE = re.compile(r"\s+")


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _configure_csv_field_limit() -> None:
    limit = 2**31 - 1
    while limit > 0:
        try:
            csv.field_size_limit(limit)
            break
        except OverflowError:
            limit //= 10


def normalize_vietnamese_text(text: str) -> str:
    """Normalize Vietnamese Unicode (NFC) and collapse redundant whitespace."""
    text = unicodedata.normalize("NFC", text)
    return _WHITESPACE_RE.sub(" ", text).strip()


def _build_word_segmenter() -> Callable[[str], str]:
    try:
        from pyvi import ViTokenizer

        return ViTokenizer.tokenize
    except ImportError:
        pass

    try:
        from underthesea import word_tokenize

        return lambda text: word_tokenize(text, format="text")
    except ImportError as exc:
        raise ImportError(
            "Vietnamese word segmentation requires 'pyvi' or 'underthesea'. "
            "Install one of them or disable word segmentation (--no-word-segment)."
        ) from exc


def _should_auto_word_segment(model_name: str) -> bool:
    lower_name = model_name.lower()
    return "vietnamese-bi-encoder" in lower_name or "phobert" in lower_name


def _collate_id_text(batch: list[tuple[str, str]]) -> tuple[list[str], list[str]]:
    ids = [item[0] for item in batch]
    texts = [item[1] for item in batch]
    return ids, texts


class CSVContentDataset(Dataset):
    def __init__(
        self,
        csv_path: Path,
        content_col: str = "content",
        id_col: str = "id",
        min_length: int = 1,
        text_prefix: str = "",
        word_segment: bool = False,
    ) -> None:
        _configure_csv_field_limit()
        segmenter = _build_word_segmenter() if word_segment else None
        self.samples: list[tuple[str, str]] = []

        with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames or content_col not in reader.fieldnames:
                raise ValueError(
                    f"Column '{content_col}' not found in {csv_path}. "
                    f"Available columns: {reader.fieldnames}"
                )

            for idx, row in enumerate(reader):
                raw_text = normalize_vietnamese_text(row.get(content_col) or "")
                if len(raw_text) < min_length:
                    continue

                raw_id = row.get(id_col)
                record_id = (
                    str(raw_id).strip()
                    if raw_id is not None and str(raw_id).strip()
                    else str(idx)
                )

                processed_text = segmenter(raw_text) if segmenter is not None else raw_text
                text = f"{text_prefix}{processed_text}" if text_prefix else processed_text
                self.samples.append((record_id, text))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[str, str]:
        return self.samples[idx]


class DenseEmbedder(nn.Module):
    def __init__(
        self,
        model_name: str,
        pooling: PoolingMode = "mean",
        normalize: bool = True,
    ) -> None:
        super().__init__()
        if pooling not in ("mean", "cls"):
            raise ValueError(f"Unsupported pooling mode: {pooling!r}. Use 'mean' or 'cls'.")
        self.encoder = AutoModel.from_pretrained(model_name)
        self.pooling: PoolingMode = pooling
        self.normalize = normalize

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        inputs: dict[str, torch.Tensor] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if token_type_ids is not None:
            inputs["token_type_ids"] = token_type_ids

        outputs = self.encoder(**inputs)
        token_embeddings = outputs.last_hidden_state.float()

        if self.pooling == "cls":
            pooled = token_embeddings[:, 0]
        else:
            mask = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
            summed = torch.sum(token_embeddings * mask, dim=1)
            counts = torch.clamp(mask.sum(dim=1), min=1e-9)
            pooled = summed / counts

        if self.normalize:
            pooled = F.normalize(pooled, p=2, dim=1)
        return pooled


class MeanPoolingEmbedder(DenseEmbedder):
    def __init__(self, model_name: str, normalize: bool = True) -> None:
        super().__init__(model_name=model_name, pooling="mean", normalize=normalize)


class ContentEmbeddingPipeline:
    def __init__(
        self,
        model_name: str = "bkai-foundation-models/vietnamese-bi-encoder",
        pooling: PoolingMode = "mean",
        max_length: int = 256,
        batch_size: int = 64,
        normalize: bool = True,
        device: str | None = None,
        use_fp16: bool = True,
        num_workers: int = 0,
        seed: int = 42,
    ) -> None:
        set_seed(seed)
        self.model_name = model_name
        self.pooling: PoolingMode = pooling
        self.device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.max_length = max_length
        self.batch_size = batch_size
        self.normalize = normalize
        self.use_fp16 = use_fp16 and self.device.type == "cuda"
        self.num_workers = num_workers

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = DenseEmbedder(
            model_name=model_name,
            pooling=pooling,
            normalize=normalize,
        )
        self.model.to(self.device)
        self.model.eval()

    def _resolve_word_segment(self, word_segment: bool | None) -> bool:
        if word_segment is not None:
            return word_segment
        return _should_auto_word_segment(self.model_name)

    def _encode_batch(self, texts: list[str]) -> torch.Tensor:
        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        encoded = {k: v.to(self.device, non_blocking=True) for k, v in encoded.items()}

        amp_ctx = (
            torch.amp.autocast(device_type=self.device.type, enabled=True)
            if self.use_fp16
            else contextlib.nullcontext()
        )
        with amp_ctx:
            embeddings = self.model(
                input_ids=encoded["input_ids"],
                attention_mask=encoded["attention_mask"],
                token_type_ids=encoded.get("token_type_ids"),
            )
        return embeddings.float().cpu()

    @torch.inference_mode()
    def encode_texts(
        self,
        texts: list[str],
        text_prefix: str = "",
        word_segment: bool | None = None,
        show_progress: bool = False,
    ) -> torch.Tensor:
        if not texts:
            hidden_size = int(self.model.encoder.config.hidden_size)
            return torch.empty((0, hidden_size), dtype=torch.float32)

        use_seg = self._resolve_word_segment(word_segment)
        segmenter = _build_word_segmenter() if use_seg else None

        prepared: list[str] = []
        for raw_text in texts:
            cleaned = normalize_vietnamese_text(raw_text)
            if segmenter is not None and cleaned:
                cleaned = segmenter(cleaned)
            prepared.append(f"{text_prefix}{cleaned}" if text_prefix else cleaned)

        all_embeddings: list[torch.Tensor] = []
        indices: Any = range(0, len(prepared), self.batch_size)
        if show_progress and tqdm is not None:
            indices = tqdm(indices, desc="Encoding texts")

        for start in indices:
            batch_texts = prepared[start : start + self.batch_size]
            all_embeddings.append(self._encode_batch(batch_texts))

        return torch.cat(all_embeddings, dim=0)

    @torch.inference_mode()
    def encode_csv(
        self,
        csv_path: Path,
        content_col: str = "content",
        id_col: str = "id",
        min_length: int = 1,
        text_prefix: str = "",
        word_segment: bool | None = None,
        show_progress: bool = True,
    ) -> tuple[list[str], torch.Tensor]:
        use_seg = self._resolve_word_segment(word_segment)
        dataset = CSVContentDataset(
            csv_path=csv_path,
            content_col=content_col,
            id_col=id_col,
            min_length=min_length,
            text_prefix=text_prefix,
            word_segment=use_seg,
        )
        if len(dataset) == 0:
            hidden_size = int(self.model.encoder.config.hidden_size)
            return [], torch.empty((0, hidden_size), dtype=torch.float32)

        loader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=False,
            collate_fn=_collate_id_text,
        )

        iterator: Any = loader
        if show_progress and tqdm is not None:
            iterator = tqdm(loader, desc=f"Embedding {csv_path.name}", unit="batch")

        all_ids: list[str] = []
        all_embeddings: list[torch.Tensor] = []

        for ids, texts in iterator:
            all_ids.extend(ids)
            all_embeddings.append(self._encode_batch(texts))

        return all_ids, torch.cat(all_embeddings, dim=0)

    def save_embeddings(
        self,
        ids: list[str],
        embeddings: torch.Tensor,
        output_path: Path,
    ) -> None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        suffix = output_path.suffix.lower()
        if suffix == ".npy":
            np.save(output_path, embeddings.numpy())
            id_path = output_path.with_suffix(".ids.csv")
            with id_path.open("w", encoding="utf-8-sig", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["index", "id"])
                for idx, record_id in enumerate(ids):
                    writer.writerow([idx, record_id])
        else:
            payload: dict[str, Any] = {
                "ids": ids,
                "embeddings": embeddings,
                "model_name": self.model_name,
                "pooling": self.pooling,
                "normalize": self.normalize,
            }
            torch.save(payload, output_path)


def iter_csv_files(folder_path: Path, recursive: bool = False) -> list[Path]:
    pattern = "**/*.csv" if recursive else "*.csv"
    return sorted(path for path in folder_path.glob(pattern) if path.is_file())


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build dense embeddings for Vietnamese sentences from CSV files."
    )
    parser.add_argument(
        "-i",
        "--input",
        type=Path,
        required=True,
        help="Path to an input CSV file or a folder containing CSV files.",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        required=True,
        help="Output file (.pt or .npy) for a single CSV, or output folder when --input is a folder.",
    )
    parser.add_argument(
        "--content-col",
        type=str,
        default="content",
        help="Name of the Vietnamese text column to embed (default: content).",
    )
    parser.add_argument(
        "--id-col",
        type=str,
        default="id",
        help="Name of the ID column (default: id).",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="bkai-foundation-models/vietnamese-bi-encoder",
        help="HuggingFace model name or local path.",
    )
    parser.add_argument(
        "--pooling",
        type=str,
        choices=["mean", "cls"],
        default="mean",
        help="Dense pooling strategy: 'mean' or 'cls' (default: mean).",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=256,
        help="Maximum token length per sentence (default: 256).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Batch size for inference (default: 64).",
    )
    parser.add_argument(
        "--min-length",
        type=int,
        default=1,
        help="Skip rows whose normalized content is shorter than this length (default: 1).",
    )
    parser.add_argument(
        "--text-prefix",
        type=str,
        default="",
        help="Optional prefix prepended to each sentence (e.g. 'passage: ' for E5 models).",
    )
    parser.add_argument(
        "--word-segment",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable/disable Vietnamese word segmentation (auto-enabled for PhoBERT / vietnamese-bi-encoder).",
    )
    parser.add_argument(
        "--no-normalize",
        action="store_true",
        help="Disable L2 normalization on output dense embeddings.",
    )
    parser.add_argument(
        "--no-fp16",
        action="store_true",
        help="Disable FP16 autocast when running on CUDA.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device override (e.g. 'cuda', 'cuda:0', 'cpu'). Defaults to auto-detect.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="DataLoader worker count (default: 0).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42).",
    )
    parser.add_argument(
        "--output-format",
        type=str,
        choices=[".pt", ".npy"],
        default=".pt",
        help="Output file extension when --input is a folder (default: .pt).",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Recursively scan for CSV files when --input is a folder.",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable tqdm progress bar.",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()

    if not args.input.exists():
        raise FileNotFoundError(f"Input path does not exist: {args.input}")

    pipeline = ContentEmbeddingPipeline(
        model_name=args.model_name,
        pooling=args.pooling,
        max_length=args.max_length,
        batch_size=args.batch_size,
        normalize=not args.no_normalize,
        device=args.device,
        use_fp16=not args.no_fp16,
        num_workers=args.num_workers,
        seed=args.seed,
    )

    show_progress = not args.no_progress

    if args.input.is_file():
        ids, embeddings = pipeline.encode_csv(
            csv_path=args.input,
            content_col=args.content_col,
            id_col=args.id_col,
            min_length=args.min_length,
            text_prefix=args.text_prefix,
            word_segment=args.word_segment,
            show_progress=show_progress,
        )
        pipeline.save_embeddings(ids, embeddings, args.output)
        print(
            f"[Done] {args.input} -> {args.output} | "
            f"samples={len(ids)}, shape={tuple(embeddings.shape)}"
        )
        return

    csv_files = iter_csv_files(args.input, recursive=args.recursive)
    if not csv_files:
        print(f"[Warn] No CSV files found in {args.input}")
        return

    for csv_file in csv_files:
        rel_path = csv_file.relative_to(args.input).with_suffix(args.output_format)
        target_path = args.output / rel_path
        ids, embeddings = pipeline.encode_csv(
            csv_path=csv_file,
            content_col=args.content_col,
            id_col=args.id_col,
            min_length=args.min_length,
            text_prefix=args.text_prefix,
            word_segment=args.word_segment,
            show_progress=show_progress,
        )
        pipeline.save_embeddings(ids, embeddings, target_path)
        print(
            f"[Done] {csv_file} -> {target_path} | "
            f"samples={len(ids)}, shape={tuple(embeddings.shape)}"
        )


if __name__ == "__main__":
    main()
