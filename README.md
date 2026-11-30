# clustering_test

Pipeline xử lý và phân cụm dữ liệu văn bản tiếng Việt quy mô lớn gồm các bước:
1. **Preprocessing (`clustering_test.preprocessing`)**: Streaming `JSON` → `CSV` tối ưu RAM (chỉ trích xuất `id`, `content`, hỗ trợ deduplicate bằng SQLite tạm).
2. **EDA (`notebooks/eda_merged.ipynb`)**: Khám phá dữ liệu lớn (`data/preprocessed_csv/merged.csv`, >10.6 triệu dòng) bằng Polars streaming & lấy mẫu phân tầng `read_csv_batched`.
3. **Dense Embedding (`clustering_test.embedding`)**: Chuẩn hóa tiếng Việt (Unicode NFC, tự động tách từ cho model gốc PhoBERT) và sinh vector dense embedding (`mean` / `cls` pooling, FP16 trên CUDA).
4. **Online Clustering (`clustering_test.clustering`)**: Framework phân cụm trực tuyến (`OnlineClusterer`, `GibbsClusterer`, `BaseClusterer`, `ClustererFactory`) với 5 thuật toán đã triển khai đầy đủ: **`OGMC`**, **`DBSTREAM`**, **`IGMM`**, **`GaussianLDA`**, và **`SDEDPMM`**.

## Cấu trúc thư mục

```text
clustering_test/
├── data/                              # Dữ liệu gốc & CSV đã preprocess (ignored by git)
├── instructions/                      # Tài liệu đặc tả & logic thuật toán (OGMC, DBSTREAM, IGMM)
├── src/clustering_test/
│   ├── preprocessing/                 # Streaming JSON -> CSV (json_to_csv.py)
│   ├── embedding/                     # Vietnamese dense embedding pipeline (pipeline.py)
│   └── clustering/                    # Base framework + OGMC, DBSTREAM, IGMM, GaussianLDA, SDEDPMM
│       ├── base.py                    # BaseClusterer, GibbsClusterer, ClustererFactory, EventBus
│       ├── ogmc.py                    # Online Gaussian Mixture Clustering + BCubed F-measure & grid search
│       ├── dbstream.py                # Pure-PyTorch DBSTREAM (shared-density reclustering)
│       ├── igmm.py                    # Incremental Gaussian Mixture Model cho data stream
│       ├── gaussian_lda.py            # Gaussian LDA (Cholesky + Alias MH Gibbs, fix/online OOV)
│       └── sde_dpmm.py                # One-Pass SDE-DPMM (Word Dirichlet-Mult + Sentiment Student-t)
├── notebooks/
│   ├── preprocess_local.ipynb         # Chạy preprocess streaming trên máy local
│   ├── eda_merged.ipynb               # EDA file merged.csv (>10.6M dòng) bằng Polars streaming
│   ├── colab_embedding.ipynb          # Notebook tự chứa để chạy GPU trên Google Colab
│   └── test.ipynb                     # Demo nhanh online clustering
└── tests/                             # Automated unit tests
    ├── test_preprocessing.py
    ├── test_embedding.py
    ├── test_clustering.py
    ├── test_ogmc.py
    ├── test_dbstream.py
    ├── test_igmm.py
    ├── test_gaussian_lda.py
    └── test_sde_dpmm.py
```

## Cài đặt (Editable)

```bash
pip install -e . --no-build-isolation --no-deps
```

Cài đặt thêm các gói tùy chọn (tách từ tiếng Việt, notebook, dev/test) nếu cần:

```bash
pip install -e ".[vn,notebook,dev]"
# Nếu chạy notebooks/eda_merged.ipynb cần thêm:
pip install polars matplotlib seaborn
```

## Sử dụng nhanh

### 1. Preprocess JSON → CSV (`id`, `content`)
```bash
# Mỗi file JSON -> 1 file CSV
python -m clustering_test.preprocessing.json_to_csv -i data/data -o data/preprocessed_csv --per-file --skip-existing

# Hoặc gộp thành 1 file CSV (tự dùng SQLite dedup khi >10 file)
python -m clustering_test.preprocessing.json_to_csv -i data/data -o data/preprocessed_csv/merged.csv
```

### 2. EDA dữ liệu `merged.csv`
Mở và chạy [notebooks/eda_merged.ipynb](notebooks/eda_merged.ipynb) để thống kê toàn tập dữ liệu (>10.6M dòng, 3.14 GiB) bằng Polars streaming, kiểm tra tỷ lệ null/trùng lặp, phân phối độ dài (`char_len`, `word_count`), nhiễu (SĐT, URL, emoji/dấu câu) và top unigrams/bigrams.

### 3. Sinh Dense Embedding tiếng Việt
```bash
# Mặc định: bkai-foundation-models/vietnamese-bi-encoder (mean pooling + auto word segmentation)
python -m clustering_test.embedding.pipeline -i data/preprocessed_csv/1.csv -o embeddings.pt --batch-size 128

# Hoặc AITeamVN/Vietnamese_Embedding / BAAI/bge-m3 (CLS pooling)
python -m clustering_test.embedding.pipeline -i data/preprocessed_csv/1.csv -o embeddings.pt \
  --model-name AITeamVN/Vietnamese_Embedding --pooling cls --max-length 512 --batch-size 64
```

### 4. Chạy Online Clustering trong Python
`ClustererFactory` hỗ trợ khởi tạo thống nhất cho `"ogmc"`, `"dbstream"`, `"igmm"`, `"gaussian_lda"` (`"glda"`), và `"sde_dpmm"` (`"sdedpmm"`):

```python
import torch
from clustering_test.clustering import ClustererFactory, bcubed_fmeasure

# 1) OGMC
ogmc = ClustererFactory.create(
    "ogmc",
    dim=768,
    thr_f=1.04,
    thr_wc=1.13,
    thr_sc=1.03,
    ns_r=5,
    nc_r=5,
    normalize_inputs=True,
)
ogmc.update(torch.randn(768))
label = ogmc.predict_one(torch.randn(768))

# 2) DBSTREAM
dbstream = ClustererFactory.create("dbstream", r=0.6, decay_lambda=0.001, t_gap=1000)

# 3) IGMM
igmm = ClustererFactory.create("igmm", k_local=8, n_nearest_candidates=4, min_points_large_cluster=10)

# 4) Gaussian LDA (Cholesky + Alias MH, hỗ trợ OOV & online partial_fit)
glda = ClustererFactory.create("gaussian_lda", n_topics=10, sampler="alias_cholesky", seed=42)

# 5) SDE-DPMM (One-Pass phân cụm quan điểm kết hợp từ vựng + cảm xúc Student-t)
sde = ClustererFactory.create("sde_dpmm", alpha=0.002, beta=0.0004, eps0=0.01)
cid = sde.partial_fit_predict_one(["good", "policy", "tax"], sentiment_score=0.8)
```

## Chạy kiểm thử

```bash
pytest -v
python tests/test_ogmc.py --benchmark
```
