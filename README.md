# clustering_test

Pipeline xử lý dữ liệu văn bản tiếng Việt quy mô lớn gồm 3 bước:
1. **Preprocessing (`clustering_test.preprocessing`)**: Streaming `JSON` → `CSV` tối ưu RAM (chỉ trích xuất `id`, `content`, hỗ trợ deduplicate bằng SQLite tạm).
2. **Dense Embedding (`clustering_test.embedding`)**: Chuẩn hóa tiếng Việt (Unicode NFC, tự động tách từ cho model gốc PhoBERT) và sinh vector dense embedding (`mean` / `cls` pooling, FP16 trên CUDA).
3. **Online Clustering (`clustering_test.clustering`)**: Framework phân cụm trực tuyến (`OnlineClusterer`, `ClustererFactory`, `OGMC`).

## Cấu trúc thư mục

```text
clustering_test/
├── data/                              # Dữ liệu gốc & CSV đã preprocess (ignored by git)
├── src/clustering_test/
│   ├── preprocessing/                 # Streaming JSON -> CSV
│   ├── embedding/                     # Vietnamese dense embedding pipeline
│   └── clustering/                    # Base framework + OGMC (+ DBStream/IGMM stubs)
├── notebooks/
│   ├── preprocess_local.ipynb         # Chạy preprocess streaming trên máy local
│   ├── colab_embedding.ipynb          # Notebook tự chứa để chạy GPU trên Google Colab
│   └── test.ipynb                     # Demo nhanh online clustering (OGMC)
└── tests/                             # Automated unit tests
```

## Cài đặt (Editable)

```bash
pip install -e . --no-build-isolation --no-deps
```

## Sử dụng nhanh

### 1. Preprocess JSON → CSV (`id`, `content`)
```bash
# Mỗi file JSON -> 1 file CSV
python -m clustering_test.preprocessing.json_to_csv -i data/data -o data/preprocessed_csv --per-file --skip-existing

# Hoặc gộp thành 1 file CSV (tự dùng SQLite dedup khi >10 file)
python -m clustering_test.preprocessing.json_to_csv -i data/data -o data/merged.csv
```

### 2. Sinh Dense Embedding tiếng Việt
```bash
# Mặc định: bkai-foundation-models/vietnamese-bi-encoder (mean pooling + auto word segmentation)
python -m clustering_test.embedding.pipeline -i data/preprocessed_csv/1.csv -o embeddings.pt --batch-size 128

# Hoặc AITeamVN/Vietnamese_Embedding / BAAI/bge-m3 (CLS pooling)
python -m clustering_test.embedding.pipeline -i data/preprocessed_csv/1.csv -o embeddings.pt \
  --model-name AITeamVN/Vietnamese_Embedding --pooling cls --max-length 512 --batch-size 64
```

### 3. Chạy Online Clustering trong Python
```python
import torch
from clustering_test.clustering import ClustererFactory, bcubed_fmeasure

model = ClustererFactory.create(
    "ogmc",
    dim=768,
    thr_f=1.04,
    thr_wc=1.13,
    thr_sc=1.03,
    ns_r=5,
    nc_r=5,
    normalize_inputs=True,
)
model.update(torch.randn(768))
identity_label = model.predict_one(torch.randn(768))
```

## Chạy kiểm thử

```bash
pytest -v
python tests/test_ogmc.py --benchmark
```
