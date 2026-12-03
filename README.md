# clustering_test

Framework chuẩn bị dữ liệu Post/Comment theo chiều thời gian toàn cục, chạy embedding 1 lần lưu vào `data/`, và phân cụm trực tuyến 2 tầng (Post trước → Comment thuộc Post sau):
1. **Data & One-Time Embedding Pipeline (`clustering_test.pipeline`)**:
   - Đọc toàn bộ CSV (`post, comment1..comment20` dạng JSON), chuẩn hóa `content`, **sort tăng dần theo thời gian trên toàn bộ dataset**, xây dựng chỉ mục CSR `comment_offsets` ($O(1)$ từ Post → Comment).
   - Cung cấp interface `BaseEmbedder` (gắn service embedding trên server) và `run_one_time_embedding()` hỗ trợ ghi trực tiếp `memmap` (`.npy`), checkpoint/resume và tự động bỏ qua nếu đã embed xong.
2. **Online Clustering (`clustering_test.clustering`)**: Framework phân cụm trực tuyến (`OnlineClusterer`, `GibbsClusterer`, `BaseClusterer`, `ClustererFactory`) với 5 thuật toán: **`OGMC`**, **`DBSTREAM`**, **`IGMM`**, **`GaussianLDA`**, và **`SDEDPMM`**.

## Cấu trúc thư mục

```text
clustering_test/
├── data/                              # Dữ liệu gốc & dataset đã sort + embedding (ignored by git)
├── instructions/                      # Tài liệu đặc tả & logic thuật toán
├── src/clustering_test/
│   ├── pipeline/                      # Sort thời gian toàn cục, one-time embedding & CSR loader
│   │   ├── prepare.py                 # Đọc toàn bộ CSV, sort thời gian, xuất Parquet + CSR offsets
│   │   ├── embedder.py                # BaseEmbedder, ServerEmbedderTemplate, run_one_time_embedding
│   │   ├── dataset.py                 # PostCommentDataset (mmap, iter_post_stream, get_post_comments)
│   │   └── cli.py                     # CLI: ct-data prepare / embed / inspect
│   └── clustering/                    # Base framework + OGMC, DBSTREAM, IGMM, GaussianLDA, SDEDPMM
│       ├── base.py                    # BaseClusterer, GibbsClusterer, ClustererFactory, EventBus
│       ├── ogmc.py                    # Online Gaussian Mixture Clustering + BCubed F-measure & grid search
│       ├── dbstream.py                # Pure-PyTorch DBSTREAM (shared-density reclustering)
│       ├── igmm.py                    # Incremental Gaussian Mixture Model cho data stream
│       ├── gaussian_lda.py            # Gaussian LDA (Cholesky + Alias MH Gibbs, fix/online OOV)
│       └── sde_dpmm.py                # One-Pass SDE-DPMM (Word Dirichlet-Mult + Sentiment Student-t)
├── notebooks/
│   ├── embedding_test.ipynb           # Quy trình prepare -> embed 1 lần -> phân cụm 2 tầng (Post -> Comment)
│   ├── eda_merged.ipynb               # EDA dữ liệu lớn bằng Polars streaming
│   └── test.ipynb                     # Demo nhanh online clustering
└── tests/                             # Automated unit tests
    ├── test_post_comment_pipeline.py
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

Cài đặt thêm các gói tùy chọn (notebook, dev/test) nếu cần:

```bash
pip install -e ".[notebook,dev]"
```

## Sử dụng nhanh

### 1. Chuẩn hóa & Sort thời gian toàn cục + Chạy Embedding 1 lần lưu vào `data/`

```bash
# Bước 1: Đọc toàn bộ 31 file CSV, sort tăng dần theo thời gian toàn cục -> data/post_comments_embedded/
python -m clustering_test.pipeline.cli prepare -i data/post_comments_v2/post_comments_v2 -o data/post_comments_embedded

# Bước 2 (chạy đúng 1 lần khi gắn server embedding):
python -m clustering_test.pipeline.cli embed -d data/post_comments_embedded --endpoint-url http://your-server/embed --batch-size 128

# Kiểm tra nhanh thống kê & thứ tự thời gian:
python -m clustering_test.pipeline.cli inspect -d data/post_comments_embedded
```

Hoặc trong Python (kế thừa `BaseEmbedder` để gọi service riêng trên server):

```python
from clustering_test.pipeline import BaseEmbedder, PostCommentDataset, run_one_time_embedding

class MyServerEmbedder(BaseEmbedder):
    def embed_batch(self, texts):
        # Gọi API/gRPC service trên server và trả về mảng (len(texts), D)
        ...

# Chạy đúng 1 lần (nếu đã completed trong manifest.json sẽ tự bỏ qua)
run_one_time_embedding("data/post_comments_embedded", MyServerEmbedder(), batch_size=128)

# Các lần phân cụm sau chỉ load trực tiếp từ data/ (zero-copy mmap):
ds = PostCommentDataset.load("data/post_comments_embedded", mmap=True, require_embeddings=True)
# Tầng 1: Duyệt luồng Post theo thứ tự thời gian toàn cục
for start, end, post_vecs, post_ts in ds.iter_post_stream(batch_size=1024):
    ...
# Tầng 2: Lấy các Comment (và vector embedding) của Post thứ i trong O(1)
cmt_records, cmt_vecs = ds.get_post_comments(post_idx=42)
```

### 2. Chạy Online Clustering trong Python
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
