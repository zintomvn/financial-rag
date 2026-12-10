# plan_v1.1 — Chunking & Reranking cho RAG tài chính (FinTiMMBench · News)

> **Phiên bản:** v1.1 · **Dataset:** [lijunfeng99/FinTMMBench](https://github.com/lijunfeng99/FinTMMBench) · **Topic:** *Chunking and reranking for RAG*
> **Môi trường:** Kaggle (T4 ×2 / P100) hoặc Google Colab (T4) · **Toàn bộ model open-source, finetune được**
>
> **Trạng thái kiểm thử (đọc trước):** phần dữ liệu, chia split, chunking, retrieval, MaxP, metrics, bootstrap, latency harness, cache, metadata-filter, BM25/hybrid, dựng context và metric trả lời **đã chạy thử end-to-end trên dữ liệu thật** (News.json + QA.json) với *model giả* (hashing embedder, reranker word-overlap, tokenizer regex). Phần nạp **model thật** (Qwen3, bge, Gemma, Mistral, Nemotron), fine-tune và RAGAS **chưa được chạy trên GPU** trong môi trường soạn plan → bước đầu tiên khi chạy là `preflight()` (Cell 4) và chạy thử 20 câu hỏi. Mọi con số "kỳ vọng"/"ước lượng thời gian" bên dưới là ước lượng, **không phải kết quả đo**.

---

## 0. Tóm tắt quyết định thiết kế

| Hạng mục | Quyết định |
|---|---|
| Corpus | `data/News.json` — 3,143 bài Reuters (năm 2022) |
| Tập câu hỏi | `QA.json` lọc `type ∈ {NewsSentiment, NewsEvent}` → **1,574 câu** (977 + 597). Các loại khác (FinancialTable, StockPrice, Chart…) bị loại vì gold không phải bài báo |
| Nhãn | **Doc-level** (`source` = `News-<uuid>`); mọi câu có ≥1 gold doc, trung bình 1.4 gold/câu |
| Chunking (baseline cố định) | **Fixed-size token: 256 token, overlap 32**; 1 tokenizer chung cho mọi embedder (để chunk giống hệt nhau, không gây nhiễu so sánh) |
| Gộp chunk → doc | **MaxP** (điểm doc = điểm chunk tốt nhất) |
| Embedding (baseline) | `Qwen/Qwen3-Embedding-0.6B` (+ ablation: bge-m3, embeddinggemma-300m, nemotron-embed-1b) |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` (rẻ), `BAAI/bge-reranker-v2-m3` (cross-encoder), `Qwen/Qwen3-Reranker-0.6B` (LLM-reranker, finetune được bằng LoRA); tuỳ chọn `Qwen3-Reranker-4B`, `nvidia/llama-nemotron-rerank-1b-v2` |
| Generator (query expansion / multi-view / trả lời) | `Qwen/Qwen3-4B-Instruct-2507` (mặc định), thay thế: Gemma-3-4B-it, Mistral-7B-Instruct-v0.3, Llama-3.1-Nemotron-Nano-8B — nạp 4-bit NF4 |
| Metric | Recall@{1,3,5,10}, MRR@10 (+ Hit@k), latency (ms; mean/p50/p95) |
| Kiểm định | Paired bootstrap 10,000 lần trên per-query metric → 95% CI + p-value |
| Đánh giá sinh câu trả lời (tuỳ chọn) | EM / token-F1 / contains + LLM-judge (model ≠ generator) + **RAGAS** (Faithfulness, ContextRecall, ContextPrecision, ResponseRelevancy, FactualCorrectness) |

---

## 1. Phát hiện từ dữ liệu thật (đã kiểm tra trên file)

| # | Phát hiện | Hệ quả thiết kế |
|---|---|---|
| 1 | `News.json` có **3,143** bài (README ghi 3,133). Schema: `Text, Company(list), Date, Symbol(list), type, uuid` | Dùng số thực tế; ghi chú sai lệch trong báo cáo |
| 2 | `Text` = tiêu đề + gạch đầu dòng + thân bài **dính liền, không có dấu phân cách**; chứa **~6,131 mã RIC Reuters** (vd `nL8N2RP6BX`) ở 741 bài | Cell 2 `clean_text()` xoá RIC bằng regex + chuẩn hoá khoảng trắng |
| 3 | Độ dài bài: trung bình **1,721 từ**, median 562, p90 4,693, **max 70,390** | Bắt buộc chunking; ước lượng ~**30–35k chunk** ở 256/32 (stub đếm 25.3k chunk theo *từ*, token nhiều hơn ~1.3×) |
| 4 | Gold chỉ phủ **450/3,143 bài** → ~2,700 bài là distractor | Retrieval trên toàn corpus là hợp lý, không cần tạo distractor nhân tạo |
| 5 | Số gold/câu: 1 → 1,222 câu; 2 → 213; 3 → 82; 4 → 34; 5+ → 23 | Recall@k định nghĩa theo **tỉ lệ gold tìm thấy** (macro); báo cáo thêm Hit@k. Recall@1 tối đa < 1 khi nhiều gold |
| 6 | 1,574 câu chỉ có **227 nhóm gold liên thông**; nhóm lớn nhất 144 câu (nhiều câu cùng hỏi 1 bài, vd target price của Airbnb 16/02/2022) | **Bắt buộc group-split theo gold doc** (Cell 2) → train/val/test = 1,102/157/315, giao gold train∩test = 0 (đã kiểm tra) |
| 7 | **NewsSentiment (977 câu) là câu hỏi "rỗng nội dung"**: *"Is there any positive news regarding Financial about CDW Corporation from 2022-06-27 to 2022-09-23?"* — chỉ có công ty + chủ đề + khoảng ngày | Dense retrieval thuần ngữ nghĩa sẽ yếu ở nhóm này → **báo cáo kết quả tách theo `type`**; reranker khó cứu được ràng buộc thời gian |
| 8 | **92%** câu có tên công ty khớp doc gold; **93%** parse được ngày/khoảng ngày; lọc theo (công ty ∩ ngày) thu corpus còn **median ~9 bài** (mẫu 300 câu) | Metadata-filter là "trần" rất mạnh nhưng **ngoài phạm vi RQ** → chỉ làm ablation riêng (E7), không trộn vào kết luận chính |
| 9 | Câu hỏi NewsEvent đã có nội dung ("new target price for Airbnb by Baird on Feb 16") | Đây là nơi reranker kỳ vọng cho lợi ích lớn nhất |
| 10 | Đáp án NewsSentiment: 778/977 là "Yes", còn lại là nhãn khác (Financial, Stock, …) | Với generation eval dùng EM/F1/contains + judge, không coi là nhị phân |

---

## 2. Thiết kế thí nghiệm

### 2.1 Research Question & giả thuyết
**RQ:** Thêm cross-encoder/reranker vào pipeline dense retrieval trên chunk fixed-size có cải thiện **doc-level Recall@5** và **MRR@10** cho QA tin tài chính không, và độ trễ truy xuất tăng thêm bao nhiêu **ms**?

- **H1** — Reranker tăng Recall@5 và MRR@10 so với dense-only (paired bootstrap, p<0.05).
- **H2** — Lợi ích tăng theo N (số chunk đưa vào rerank) rồi bão hoà; chi phí latency tăng ~tuyến tính theo N.
- **H3** — LLM-reranker (Qwen3-Reranker) ≥ cross-encoder (bge/MiniLM) về chất lượng nhưng chậm hơn.
- **H4** — Lợi ích lớn ở `NewsEvent`, nhỏ ở `NewsSentiment` (câu hỏi không mang nội dung).
- **H5** — Query expansion/multi-view giúp dense nhưng phần cộng thêm giảm khi đã có reranker; chi phí latency của LLM lớn hơn reranker hàng chục–trăm lần (báo cáo riêng).

### 2.2 Pipeline

```
 question ──► [QE tuỳ chọn: HyDE / multi-query / keywords → views] ──► embed views ──► FAISS top-100 chunk
                                                                              │ (nhiều view: RRF ở mức chunk)
                                                                              ▼
                                     [Reranker tuỳ chọn: chấm top-N chunk với câu hỏi GỐC, N ∈ {10,20,50}]
                                                                              ▼
                              MaxP: chunk đầu tiên của mỗi doc → danh sách top-10 DOC ──► Recall@k / MRR@10
                                                                              ▼
                                  [tuỳ chọn] top-5 doc → best chunk/doc → Generator → EM/F1/Judge/RAGAS
```

### 2.3 Ma trận thí nghiệm

| ID | Cấu hình | Mục đích |
|---|---|---|
| **E1** | Dense (Qwen3-Emb-0.6B, 256/32) | Baseline cố định của RQ |
| **E2** | E1 + MiniLM-L6 (N=10/20/50) | Reranker rẻ |
| **E3** | E1 + bge-reranker-v2-m3 (N=10/20/50) | Cross-encoder mạnh |
| **E4** | E1 + Qwen3-Reranker-0.6B (N=10/20/50) | LLM-reranker |
| E4b | E1 + Qwen3-Reranker-4B / Nemotron-rerank-1b (chỉ trên split test, tuỳ chọn) | Trần chất lượng |
| **E5** | Query expansion: `hyde`, `multiquery`, `keywords`, `all` (± reranker) | Generator/multi-view |
| E6 | BM25 và Hybrid (dense+BM25, RRF) (± reranker) | Tham chiếu lexical |
| E7 | Metadata-filter (công ty + ngày từ câu hỏi) (± reranker) | "Trần" ngoài RQ — báo cáo riêng |
| E8 | Chunking: 128/16, 256/0, 512/64, 256/32 + header `Company | Date` | Ảnh hưởng chunking |
| E9 | Embedder: bge-m3, embeddinggemma-300m, nemotron-embed-1b | Độ nhạy theo embedder |
| E10 | Finetune embedder (bge-base-en) / reranker (Qwen3-Reranker LoRA) trên split train, đánh giá split test | Giá trị của finetune |
| E11 | RAG answer: generator ∈ {Qwen3-4B, Gemma-3-4B, Mistral-7B, Nemotron-Nano-8B} × {dense, +rerank} | Tác động xuống câu trả lời |

> **Mẹo tiết kiệm:** reranker chấm top-50 **một lần**, N=10/20 lấy bằng cách cắt (điểm theo cặp độc lập nên kết quả y hệt chấm riêng) — logic nằm trong `score_pool` + `rerank_order`.

### 2.4 Định nghĩa metric (doc-level)
- Mỗi query có tập gold doc `G`; danh sách xếp hạng top-10 doc `R` (MaxP).
- **Recall@k** = `|G ∩ R[:k]| / |G|` (macro trung bình theo query). **Hit@k** = 1 nếu `G ∩ R[:k] ≠ ∅`.
- **MRR@10** = `1/rank` của gold doc đầu tiên trong top-10, 0 nếu không có.
- Sau rerank, nếu top-N chunk chưa đủ 10 doc, **bù bằng doc từ phần đuôi danh sách dense** (để dense/rerank cùng xét 10 doc).
- Kết quả chính: **toàn bộ 1,574 câu** (zero-shot, không train) + bảng tách `type`, `n_gold`. So sánh finetune: **chỉ split test** (315 câu), kèm baseline zero-shot trên chính split test.

### 2.5 Giao thức đo latency
- `batch=1`, tuần tự (mô phỏng truy vấn online), **200 query ngẫu nhiên + 10 warmup bỏ đi**, `torch.cuda.synchronize()` trước mỗi lần đọc giờ.
- Tách giai đoạn: `embed` (query) · `search` (FAISS flat, exact) · `agg` (MaxP) · `rerank_N` (chấm điểm + sắp xếp lại).
- **Độ trễ tăng thêm của reranker = `rerank_N`** (mean, p50, p95), và tổng `total_rerank_N − dense_total`.
- Không dùng cache điểm khi đo latency. Ghi rõ **GPU, driver, fp16, batch nội bộ của reranker (16/32)** vào báo cáo; latency chỉ so sánh được trong cùng một máy.
- Latency của LLM (query expansion) đo **riêng** bằng `measure_llm_latency` — không cộng lẫn vào "latency của reranker".

### 2.6 Thống kê
`paired_bootstrap` (10k resample) cho từng cặp (cấu hình, baseline) trên Recall@5 và MRR@10 → báo cáo hiệu số, 95% CI, p. Nhiều so sánh → ghi rõ số lượng so sánh, có thể hiệu chỉnh Holm cho nhóm E2–E4.

### 2.7 Mối đe doạ tính hợp lệ (cần nêu trong báo cáo)
1. **Gold ở mức doc, không mức chunk** → Recall chunk-level không đo được; pseudo-label chunk (khi finetune) là *weak label*.
2. **Leakage khi finetune** — đã chặn bằng group-split theo gold doc; vẫn có thể có bài gần trùng nội dung (tin lặp lại "UPDATE n-…").
3. **Contamination**: Qwen/Gemma/Mistral được huấn luyện sau 2022 và có thể "biết" sự kiện 2022; QE chỉ nhìn câu hỏi, không nhìn gold.
4. **NewsSentiment không có tín hiệu nội dung** → trộn hai type làm trung bình gây hiểu nhầm; luôn báo cáo tách.
5. **Judge model** cho RAGAS/LLM-judge là model 4B → nhiễu; dùng model khác generator và kiểm tra tay ~50 mẫu.
6. Sai khác phần cứng giữa Kaggle/Colab → latency chỉ so sánh trong 1 môi trường.

---

## 3. Registry model

| Vai trò | Key | Hugging Face ID | Ước lượng VRAM (fp16/4-bit) | Finetune | Ghi chú |
|---|---|---|---|---|---|
| Embedding | `qwen3-emb-0.6b` | `Qwen/Qwen3-Embedding-0.6B` | ~1.2 GB | full / LoRA | Cần prompt instruct cho query; baseline |
| Embedding | `bge-m3` | `BAAI/bge-m3` | ~1.1 GB | full | Không cần prefix |
| Embedding | `bge-base-en` | `BAAI/bge-base-en-v1.5` | ~0.25 GB | full (khuyên dùng để finetune) | Có prefix query |
| Embedding | `embeddinggemma-300m` | `google/embeddinggemma-300m` | ~0.6 GB (**fp32**) | full | *Gated*; không dùng fp16 |
| Embedding | `nemotron-embed-1b` | `nvidia/llama-nemotron-embed-1b-v2` | ~2.5 GB | full / LoRA | `trust_remote_code`; prefix `query: ` / `passage: `; **đã xác nhận ID tồn tại** |
| Reranker | `minilm-l6` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | <0.1 GB | full | Baseline latency thấp |
| Reranker | `bge-reranker-v2-m3` | `BAAI/bge-reranker-v2-m3` | ~1.1 GB | full | Cross-encoder |
| Reranker | `qwen3-reranker-0.6b` | `Qwen/Qwen3-Reranker-0.6B` | ~1.2 GB | **LoRA (Cell 11)** | Điểm = P("yes") |
| Reranker | `qwen3-reranker-4b` | `Qwen/Qwen3-Reranker-4B` | ~8 GB | LoRA | Chậm; chỉ chạy split test |
| Reranker | `nemotron-rerank-1b` | `nvidia/llama-nemotron-rerank-1b-v2` | ~2.5 GB | full / LoRA | **ID đã xác nhận**; cách load (`AutoModelForSequenceClassification`, `trust_remote_code`) cần đối chiếu model card; license Llama 3.2 |
| Generator | `qwen3-4b` | `Qwen/Qwen3-4B-Instruct-2507` | ~3 GB (4-bit) | QLoRA | Mặc định, không "thinking" |
| Generator | `gemma3-4b` | `google/gemma-3-4b-it` | ~3 GB | QLoRA | *Gated*; nếu `AutoModelForCausalLM` lỗi, dùng `Gemma3ForConditionalGeneration` |
| Generator | `mistral-7b` | `mistralai/Mistral-7B-Instruct-v0.3` | ~5 GB | QLoRA | *Gated* |
| Generator | `nemotron-nano-8b` | `nvidia/Llama-3.1-Nemotron-Nano-8B-v1` | ~6 GB | QLoRA | Kiến trúc Llama chuẩn; tắt reasoning bằng system prompt `detailed thinking off` |
| Judge (RAGAS/LLM-judge) | – | `Qwen/Qwen3-4B-Instruct-2507` qua vLLM (fp16) | ~8 GB | – | Phải khác generator đang được chấm |
| Embedding cho RAGAS | – | `BAAI/bge-m3` | ~1.1 GB | – | Dùng cho `ResponseRelevancy` |

> Chỉ Nemotron embed/rerank được xác nhận ID bằng tra cứu trực tiếp; các ID còn lại dựa trên hiểu biết — **chạy `preflight()` để phát hiện ID sai/model gated chưa accept license** trước khi tốn GPU.

---

## 4. Môi trường & vận hành (Kaggle / Colab)

- **Kaggle:** bật Internet + GPU (T4 ×2 hoặc P100); lưu `HF_TOKEN` vào *Add-ons → Secrets*; output trong `/kaggle/working` (được giữ khi commit notebook). Dùng GPU0 cho pipeline, GPU1 cho vLLM judge (`CUDA_VISIBLE_DEVICES=1`) khi chạy RAGAS.
- **Colab:** T4 15GB; session có thể bị ngắt → trỏ `CACHE` sang Google Drive (dòng comment trong Cell 1). `HF_TOKEN` lưu ở *Secrets*.
- **T4 không có bf16** → dùng fp16 (đã cấu hình); embeddinggemma dùng fp32. Không dùng FlashAttention-2.
- Mọi bước nặng đều **cache ra đĩa** (chunk, embedding `.npy`, điểm rerank `.pkl` có checkpoint mỗi 200 query, kết quả QE `.json`) → chạy lại được sau khi session ngắt. Cache điểm rerank tự vô hiệu nếu danh sách chunk ứng viên thay đổi.
- Giải phóng VRAM giữa các model: `unload("g"|"e"|"r", key)`.
- **Ước lượng thô thời gian trên T4 (cần đo lại):** embed ~30–35k chunk với model ~0.6B: vài phút đến ~10 phút; rerank 1,574 câu × 50 chunk = 78.7k cặp: cross-encoder ~10–25 phút, Qwen3-Reranker-4B vài giờ (→ chỉ chạy trên split test 315 câu); sinh QE 1,574 câu với model 4B 4-bit: ~15–30 phút (transformers; dùng vLLM nếu cần nhanh hơn); BM25 (`rank_bm25`) ~vài phút.

---

## 5. Code (chạy lần lượt như các cell notebook)

### Cell 1 — Setup, cấu hình, tiện ích đo giờ
```python
# ===== CELL 1: SETUP =====
# !pip -q install -U sentence-transformers transformers accelerate bitsandbytes peft datasets faiss-cpu rank_bm25 pandas numpy scipy tqdm matplotlib
import os, sys, re, json, time, math, random, html, gc, pickle, hashlib, collections, urllib.request
import datetime as dt
from pathlib import Path
from dataclasses import dataclass
import numpy as np, pandas as pd
from tqdm.auto import tqdm

IN_KAGGLE = Path("/kaggle").exists()
IN_COLAB = "google.colab" in sys.modules
WORK = (Path("/kaggle/working/fintmm") if IN_KAGGLE
        else Path("/content/fintmm") if IN_COLAB else Path("./fintmm"))
for _s in ("data", "cache", "runs", "results"):
    (WORK / _s).mkdir(parents=True, exist_ok=True)
DATA_DIR, CACHE, RUNS, RESULTS = (WORK / s for s in ("data", "cache", "runs", "results"))
# Colab: mount Drive de khong mat cache khi session reset ->  from google.colab import drive; drive.mount('/content/drive'); CACHE = Path('/content/drive/MyDrive/fintmm_cache')

SEED = 42
random.seed(SEED); np.random.seed(SEED)
try:
    import torch
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(SEED)
except ImportError:
    torch, DEVICE = None, "cpu"
print("device:", DEVICE, "|", (torch.cuda.get_device_name(0) if DEVICE == "cuda" else "no GPU"))

def get_hf_token():
    try:
        if IN_KAGGLE:
            from kaggle_secrets import UserSecretsClient
            return UserSecretsClient().get_secret("HF_TOKEN")
        if IN_COLAB:
            from google.colab import userdata
            return userdata.get("HF_TOKEN")
    except Exception:
        pass
    return os.environ.get("HF_TOKEN")

HF_TOKEN = get_hf_token()
if HF_TOKEN:  # can cho model gated: gemma, mistral, llama-nemotron...
    from huggingface_hub import login
    login(HF_TOKEN)

def sync():
    if torch is not None and DEVICE == "cuda":
        torch.cuda.synchronize()

def now():           # dong ho do latency: sync GPU truoc khi doc gio
    sync(); return time.perf_counter()

def free_gpu():
    gc.collect()
    if torch is not None and DEVICE == "cuda":
        torch.cuda.empty_cache()

@dataclass
class Cfg:
    chunk_size: int = 256            # token / chunk (fixed-size)
    chunk_overlap: int = 32          # token overlap
    chunk_tokenizer: str = "Qwen/Qwen3-Embedding-0.6B"   # 1 tokenizer co dinh cho MOI embedder -> chunk giong het nhau
    meta_header: bool = False        # True: them "Company | Date" vao dau moi chunk (ablation)
    k_dense: int = 100               # so chunk lay tu dense retrieval
    rerank_pool: int = 50            # cham diem tren top-N chunk (N lon nhat)
    rerank_ns: tuple = (10, 20, 50)  # cac N de ablation (cat tu cung 1 lan cham)
    doc_topk: int = 10
    ks: tuple = (1, 3, 5, 10)
    rrf_k: int = 60

CFG = Cfg()
```

### Cell 2 — Tải dữ liệu, tiền xử lý, câu hỏi, group-split
Làm sạch RIC + khoảng trắng; chỉ giữ câu hỏi `NewsSentiment`/`NewsEvent`; `gold` = tập `source`; split theo thành phần liên thông của gold doc.
```python
# ===== CELL 2: DATA (download -> clean -> queries -> group split) =====
RAW = "https://raw.githubusercontent.com/lijunfeng99/FinTMMBench/main"
FILES = {"QA.json": f"{RAW}/QA.json", "News.json": f"{RAW}/data/News.json"}

def fetch_data():
    for name, url in FILES.items():
        dst = DATA_DIR / name
        if not dst.exists():
            print("downloading", name); urllib.request.urlretrieve(url, dst)

RIC_RE = re.compile(r"n[A-Z]\d[A-Z]\d[A-Z0-9]{5}")   # Reuters RIC code dinh lien vao text, vd nL8N2RP6BX

def clean_text(t: str) -> str:
    t = html.unescape(t)
    t = RIC_RE.sub(" ", t)                 # ~6.1k ma RIC trong 741 bai
    return re.sub(r"\s+", " ", t).strip()

def load_corpus() -> pd.DataFrame:
    raw = json.load(open(DATA_DIR / "News.json", encoding="utf-8"))
    return pd.DataFrame([dict(doc_id=n["uuid"], date=n["Date"], companies=list(n["Company"]),
                              symbols=list(n["Symbol"]), text=clean_text(n["Text"])) for n in raw])

def load_queries(doc_ids: set) -> list:
    qa = json.load(open(DATA_DIR / "QA.json", encoding="utf-8"))
    out = []
    for q in qa:
        if q["type"] not in ("NewsSentiment", "NewsEvent"):      # chi giu cau hoi chi dung news
            continue
        gold = sorted({s for a in q["answers"] for s in a["source"]})
        assert gold and all(g in doc_ids for g in gold), q["uuid"]
        out.append(dict(qid=q["uuid"], question=q["question"], gold=gold, type=q["type"],
                        answer=q["answers"][0]["answer"], explanation=q["answers"][0]["explanation"]))
    return out

def group_split(queries, ratios=(0.7, 0.1, 0.2), seed=SEED):
    """Cac cau hoi chung gold doc (hoac gold doc giao nhau) phai nam cung 1 split -> khong leak khi finetune."""
    parent = {}
    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for q in queries:
        for g in q["gold"]:
            parent[find(g)] = find(q["gold"][0])
    comp = collections.defaultdict(list)
    for i, q in enumerate(queries):
        comp[find(q["gold"][0])].append(i)
    keys = sorted(comp); random.Random(seed).shuffle(keys)
    names = ("train", "val", "test"); target = [r * len(queries) for r in ratios]; size = [0, 0, 0]
    for k in sorted(keys, key=lambda k: -len(comp[k])):          # nhom lon truoc, gan vao split dang thieu nhat
        j = max(range(3), key=lambda j: target[j] - size[j])
        for i in comp[k]:
            queries[i]["split"] = names[j]
        size[j] += len(comp[k])
    return queries

fetch_data()
DOCS = load_corpus()
DOC_IDS = set(DOCS.doc_id)
QUERIES = group_split(load_queries(DOC_IDS))
QBY = {q["qid"]: q for q in QUERIES}
print(f"docs={len(DOCS)} | queries={len(QUERIES)} | splits={collections.Counter(q['split'] for q in QUERIES)}")
print("gold docs/query:", collections.Counter(len(q['gold']) for q in QUERIES).most_common(5))
```

### Cell 3 — Fixed-size token chunking
Cắt theo token với `offset_mapping` (giữ nguyên văn bản gốc, không decode lại), stride = size − overlap, một tokenizer chung. Tuỳ chọn `meta_header` chèn `Company | Date` vào đầu chunk (E8).
```python
# ===== CELL 3: FIXED-SIZE TOKEN CHUNKING =====
def get_tokenizer(name):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(name, use_fast=True)

def chunk_text(text, tok, size, overlap):
    """Cat theo token, stride=size-overlap; tra ve [(tok_start, tok_end, text_slice)]."""
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True, truncation=False)
    offs = enc["offset_mapping"]; n = len(offs)
    if n == 0:
        return []
    stride, out, s = size - overlap, [], 0
    while True:
        e = min(s + size, n)
        out.append((s, e, text[offs[s][0]: offs[e - 1][1]]))
        if e >= n:
            break
        s += stride
    return out

def chunk_key(cfg: Cfg):
    return hashlib.md5(f"{cfg.chunk_tokenizer}|{cfg.chunk_size}|{cfg.chunk_overlap}|{cfg.meta_header}".encode()).hexdigest()[:8]

def build_chunks(docs: pd.DataFrame, cfg: Cfg, tok=None) -> pd.DataFrame:
    path = CACHE / f"chunks_{chunk_key(cfg)}.pkl"
    if path.exists():
        return pd.read_pickle(path)
    tok = tok or get_tokenizer(cfg.chunk_tokenizer)
    rows = []
    for d in tqdm(docs.itertuples(), total=len(docs), desc=f"chunk {cfg.chunk_size}/{cfg.chunk_overlap}"):
        header = f"{', '.join(d.companies)} | {d.date}\n" if cfg.meta_header else ""
        for pos, (s, e, txt) in enumerate(chunk_text(d.text, tok, cfg.chunk_size, cfg.chunk_overlap)):
            rows.append((d.doc_id, pos, e - s, txt, header + txt))
    ch = pd.DataFrame(rows, columns=["doc_id", "pos", "n_tok", "text", "embed_text"])
    ch.insert(0, "chunk_id", np.arange(len(ch)))
    ch.to_pickle(path)
    print(f"{len(ch)} chunks | mean tok={ch.n_tok.mean():.0f} | chunks/doc median={ch.groupby('doc_id').size().median():.0f}")
    return ch
```

### Cell 4 — Registry & wrapper model (embedding / reranker / generator)
`Embedder` (sentence-transformers, prefix theo model), `CEReranker` (cross-encoder), `QwenReranker` (P("yes") — chỉ tính 2 hàng `lm_head` để tiết kiệm VRAM), `SeqClsReranker` (Nemotron), `Generator` (4-bit NF4). Chạy `preflight()` đầu tiên.
```python
# ===== CELL 4: MODEL REGISTRY + WRAPPERS =====
EMBEDDERS = {   # key -> spec.  dtype fp16 cho T4 (khong co bf16)
    "qwen3-emb-0.6b": dict(hf="Qwen/Qwen3-Embedding-0.6B", dtype="fp16", max_len=512,
        q_prefix="Instruct: Given a financial news question, retrieve the news article that answers it\nQuery:", d_prefix=""),
    "bge-m3": dict(hf="BAAI/bge-m3", dtype="fp16", max_len=512, q_prefix="", d_prefix=""),
    "bge-base-en": dict(hf="BAAI/bge-base-en-v1.5", dtype="fp16", max_len=512,
        q_prefix="Represent this sentence for searching relevant passages: ", d_prefix=""),
    "embeddinggemma-300m": dict(hf="google/embeddinggemma-300m", dtype="fp32", max_len=512,   # Gemma embedding khong on dinh o fp16
        q_prefix="task: search result | query: ", d_prefix="title: none | text: "),
    "nemotron-embed-1b": dict(hf="nvidia/llama-nemotron-embed-1b-v2", dtype="fp16", max_len=512, trust=True,
        q_prefix="query: ", d_prefix="passage: "),
}
RERANKERS = {
    "minilm-l6":          dict(kind="ce",    hf="cross-encoder/ms-marco-MiniLM-L-6-v2", max_len=512),   # baseline re/nhanh
    "bge-reranker-v2-m3": dict(kind="ce",    hf="BAAI/bge-reranker-v2-m3", max_len=512),
    "qwen3-reranker-0.6b": dict(kind="qwen", hf="Qwen/Qwen3-Reranker-0.6B", max_len=640),
    "qwen3-reranker-4b":  dict(kind="qwen",  hf="Qwen/Qwen3-Reranker-4B", max_len=640),                 # cham, tuy chon
    "nemotron-rerank-1b": dict(kind="seqcls", hf="nvidia/llama-nemotron-rerank-1b-v2", max_len=512, trust=True),  # xem model card neu loi
}
GENERATORS = {   # query expansion + tra loi; load 4-bit NF4
    "qwen3-4b":   dict(hf="Qwen/Qwen3-4B-Instruct-2507"),
    "qwen2.5-7b": dict(hf="Qwen/Qwen2.5-7B-Instruct"),
    "gemma3-4b":  dict(hf="google/gemma-3-4b-it"),                   # gated
    "mistral-7b": dict(hf="mistralai/Mistral-7B-Instruct-v0.3"),     # gated
    "nemotron-nano-8b": dict(hf="nvidia/Llama-3.1-Nemotron-Nano-8B-v1", system="detailed thinking off"),
}

def preflight():
    """Kiem tra moi HF id con ton tai/truy cap duoc truoc khi chay (model gated can HF_TOKEN + da accept license)."""
    from huggingface_hub import model_info
    for reg in (EMBEDDERS, RERANKERS, GENERATORS):
        for k, s in reg.items():
            try: model_info(s["hf"]); print("OK  ", k, s["hf"])
            except Exception as ex: print("FAIL", k, s["hf"], "->", type(ex).__name__)

def _dtype(name):
    return torch.float16 if name == "fp16" else torch.float32

class Embedder:
    def __init__(self, key, bs=64):
        from sentence_transformers import SentenceTransformer
        self.key, self.spec, self.bs = key, EMBEDDERS[key], bs
        self.m = SentenceTransformer(self.spec["hf"], device=DEVICE, trust_remote_code=self.spec.get("trust", False),
                                     model_kwargs={"torch_dtype": _dtype(self.spec["dtype"])})
        self.m.max_seq_length = self.spec["max_len"]
    def _enc(self, texts, prefix, show=False):
        v = self.m.encode([prefix + t for t in texts], batch_size=self.bs, normalize_embeddings=True,
                          convert_to_numpy=True, show_progress_bar=show)
        return v.astype("float32")
    def encode_docs(self, texts):    return self._enc(texts, self.spec["d_prefix"], show=True)
    def encode_queries(self, texts): return self._enc(texts, self.spec["q_prefix"])

class CEReranker:
    """sentence-transformers CrossEncoder (MiniLM, bge-reranker-v2-m3)."""
    def __init__(self, key, bs=32):
        from sentence_transformers import CrossEncoder
        s = RERANKERS[key]; self.bs = bs
        self.m = CrossEncoder(s["hf"], max_length=s["max_len"], device=DEVICE, model_kwargs={"torch_dtype": torch.float16})
    def score(self, query, docs):
        return np.asarray(self.m.predict([(query, d) for d in docs], batch_size=self.bs, show_progress_bar=False), dtype="float32")

class QwenReranker:
    """Qwen3-Reranker: causal LM, diem = P('yes') tai token cuoi. Chi tinh 2 hang lm_head -> tiet kiem VRAM."""
    PREFIX = ('<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct '
              'provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n')
    SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    INSTR = "Given a question about financial news, judge whether the news passage contains information that answers it"
    def __init__(self, key, bs=16):
        from transformers import AutoTokenizer, AutoModelForCausalLM
        s = RERANKERS[key]; self.bs, self.max_len = bs, s["max_len"]
        self.tok = AutoTokenizer.from_pretrained(s["hf"], padding_side="left")
        self.model = AutoModelForCausalLM.from_pretrained(s["hf"], torch_dtype=torch.float16).to(DEVICE).eval()
        self.pre = self.tok.encode(self.PREFIX, add_special_tokens=False)
        self.suf = self.tok.encode(self.SUFFIX, add_special_tokens=False)
        self.yes, self.no = self.tok.convert_tokens_to_ids("yes"), self.tok.convert_tokens_to_ids("no")
    def _inputs(self, pairs):
        enc = self.tok(pairs, padding=False, truncation="longest_first", return_attention_mask=False,
                       max_length=self.max_len - len(self.pre) - len(self.suf))
        enc["input_ids"] = [self.pre + ids + self.suf for ids in enc["input_ids"]]
        enc = self.tok.pad(enc, padding=True, return_tensors="pt")
        return {k: v.to(DEVICE) for k, v in enc.items()}
    def score(self, query, docs):
        pairs = [f"<Instruct>: {self.INSTR}\n<Query>: {query}\n<Document>: {d}" for d in docs]
        out = []
        with torch.inference_mode():
            for i in range(0, len(pairs), self.bs):
                h = self.model.model(**self._inputs(pairs[i:i + self.bs])).last_hidden_state[:, -1]   # (B, H)
                W = self.model.lm_head.weight[[self.no, self.yes]]                                      # (2, H)
                p = torch.log_softmax(h @ W.T, dim=-1)[:, 1].exp()
                out.append(p.float().cpu().numpy())
        return np.concatenate(out)

class SeqClsReranker:
    """Generic AutoModelForSequenceClassification (vd nvidia/llama-nemotron-rerank-1b-v2, trust_remote_code)."""
    def __init__(self, key, bs=16):
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        s = RERANKERS[key]; self.bs, self.max_len = bs, s["max_len"]
        self.tok = AutoTokenizer.from_pretrained(s["hf"], trust_remote_code=s.get("trust", False))
        if self.tok.pad_token is None: self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForSequenceClassification.from_pretrained(
            s["hf"], torch_dtype=torch.float16, trust_remote_code=s.get("trust", False)).to(DEVICE).eval()
        self.model.config.pad_token_id = self.tok.pad_token_id
    def score(self, query, docs):
        out = []
        with torch.inference_mode():
            for i in range(0, len(docs), self.bs):
                enc = self.tok([query] * len(docs[i:i + self.bs]), docs[i:i + self.bs], padding=True, truncation="only_second",
                               max_length=self.max_len, return_tensors="pt").to(DEVICE)
                out.append(self.model(**enc).logits[:, 0].float().cpu().numpy())
        return np.concatenate(out)

class Generator:
    """HF causal LM 4-bit NF4. Dung cho query expansion, tra loi, LLM-judge."""
    def __init__(self, key, load_4bit=True):
        from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
        self.key, self.spec = key, GENERATORS[key]
        self.tok = AutoTokenizer.from_pretrained(self.spec["hf"], padding_side="left")
        if self.tok.pad_token is None: self.tok.pad_token = self.tok.eos_token
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                               bnb_4bit_compute_dtype=torch.float16) if load_4bit else None
        self.model = AutoModelForCausalLM.from_pretrained(self.spec["hf"], quantization_config=q, torch_dtype=torch.float16,
                                                          device_map={"": 0} if DEVICE == "cuda" else None).eval()
    def _prompt(self, user):
        sys_ = self.spec.get("system")
        msgs = ([{"role": "system", "content": sys_}] if sys_ else []) + [{"role": "user", "content": user}]
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    def generate(self, users, max_new_tokens=256, bs=8, max_ctx=3072):
        outs = []
        with torch.inference_mode():
            for i in range(0, len(users), bs):
                enc = self.tok([self._prompt(u) for u in users[i:i + bs]], return_tensors="pt", padding=True,
                               truncation=True, max_length=max_ctx, add_special_tokens=False).to(self.model.device)
                g = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=self.tok.pad_token_id)
                outs += self.tok.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        return [o.strip() for o in outs]

_CACHE_M = {}
def load_embedder(key):
    if ("e", key) not in _CACHE_M: _CACHE_M[("e", key)] = Embedder(key)
    return _CACHE_M[("e", key)]
def load_reranker(key):
    if ("r", key) not in _CACHE_M:
        _CACHE_M[("r", key)] = {"ce": CEReranker, "qwen": QwenReranker, "seqcls": SeqClsReranker}[RERANKERS[key]["kind"]](key)
    return _CACHE_M[("r", key)]
def load_generator(key):
    if ("g", key) not in _CACHE_M: _CACHE_M[("g", key)] = Generator(key)
    return _CACHE_M[("g", key)]
def unload(kind, key):
    _CACHE_M.pop((kind, key), None); free_gpu()
```

### Cell 5 — Index, dense retrieval, rerank, gộp doc (MaxP)
```python
# ===== CELL 5: INDEX + DENSE RETRIEVAL + RERANK + DOC AGGREGATION =====
class _NumpyIndex:
    def __init__(self, x): self.x = x
    def search(self, q, k):
        s = q @ self.x.T
        I = np.argpartition(-s, min(k, s.shape[1] - 1), axis=1)[:, :k]
        o = np.take_along_axis(s, I, 1).argsort(1)[:, ::-1]
        I = np.take_along_axis(I, o, 1); return np.take_along_axis(s, I, 1), I

def make_index(x):
    try:
        import faiss
        idx = faiss.IndexFlatIP(x.shape[1]); idx.add(x); return idx          # exact search
    except ImportError:
        return _NumpyIndex(x)

def embed_chunks(embedder, chunks, cfg):
    path = CACHE / f"emb_{embedder.key}_{chunk_key(cfg)}.npy"
    if path.exists():
        return np.load(path).astype("float32")
    t0 = time.time(); x = embedder.encode_docs(chunks.embed_text.tolist())
    np.save(path, x.astype("float16")); print(f"embedded {len(x)} chunks in {time.time() - t0:.0f}s")
    return x

def rrf(rankings, k=60):
    sc = collections.defaultdict(float)
    for r in rankings:
        for rank, i in enumerate(r):
            sc[i] += 1.0 / (k + rank + 1)
    return [i for i, _ in sorted(sc.items(), key=lambda t: -t[1])]

def docs_from_chunks(chunk_ids, doc_of, topk):
    """MaxP: chunk dau tien cua moi doc trong danh sach da sap xep = chunk diem cao nhat cua doc do."""
    seen, out = set(), []
    for c in chunk_ids:
        d = doc_of[c]
        if d not in seen:
            seen.add(d); out.append(d)
            if len(out) == topk: break
    return out

class DenseRetriever:
    def __init__(self, chunks, embedder, emb, cfg):
        self.chunks, self.embedder, self.cfg = chunks, embedder, cfg
        self.doc_of = chunks.doc_id.values; self.texts = chunks.embed_text.values   # rerank tren embed_text (co header neu bat)
        self.emb, self.index = emb, make_index(emb)
    def candidates(self, views_per_query):
        """views_per_query: list[list[str]] (>=1 view/query). Nhieu view -> RRF o muc chunk."""
        flat = [v for vs in views_per_query for v in vs]
        qv = self.embedder.encode_queries(flat)
        _, I = self.index.search(qv, self.cfg.k_dense)
        out, p = [], 0
        for vs in views_per_query:
            lists = [I[p + j].tolist() for j in range(len(vs))]; p += len(vs)
            out.append(lists[0] if len(lists) == 1 else rrf(lists, self.cfg.rrf_k))
        return out

def score_pool(reranker, queries, cand, pool, cache_name, texts):
    """Cham diem top-`pool` chunk cua moi query bang reranker (cache ra dia). Diem doc lap theo cap -> cat top-N sau do.
    Cache chi duoc dung lai neu danh sach chunk ung vien khong doi (an toan khi doi qe/hybrid/filter)."""
    path = CACHE / f"rr_{cache_name}.pkl"
    cache = pickle.load(open(path, "rb")) if path.exists() else {}
    for j, q in enumerate(tqdm(queries, desc=f"rerank {cache_name[:40]}")):
        if j and j % 200 == 0: pickle.dump(cache, open(path, "wb"))      # checkpoint (Kaggle/Colab co the bi ngat)
        ids = np.array(cand[q["qid"]][:pool])
        if q["qid"] in cache and np.array_equal(cache[q["qid"]][0], ids): continue
        cache[q["qid"]] = (ids, reranker.score(q["question"], [texts[i] for i in ids]))
    pickle.dump(cache, open(path, "wb")); return cache

def rerank_order(ids, entry, n):
    """Thu tu chunk sau rerank top-n; phan con lai (duoi top-n) giu thu tu dense (padding de du top-10 doc)."""
    if entry is None:
        return ids
    pid, ps = entry[0][:n], entry[1][:n]
    head = pid[np.argsort(-ps, kind="stable")].tolist(); hs = set(head)
    return head + [i for i in ids if i not in hs]

def make_run(queries, cand, doc_of, topk, rr=None, n=None):
    """Run = {qid: [doc_id,...]} (doc-level, MaxP)."""
    return {q["qid"]: docs_from_chunks(rerank_order(cand[q["qid"]], rr[q["qid"]] if rr else None, n), doc_of, topk)
            for q in queries}
```

### Cell 6 — Metric & kiểm định
```python
# ===== CELL 6: METRICS + PAIRED BOOTSTRAP =====
def per_query_metrics(run, queries, ks=CFG.ks):
    rows = []
    for q in queries:
        ranked, gold = run[q["qid"]], set(q["gold"])
        r = {"qid": q["qid"], "type": q["type"], "n_gold": len(gold), "split": q["split"]}
        for k in ks:
            hit = len(gold & set(ranked[:k]))
            r[f"Recall@{k}"] = hit / len(gold)          # ti le gold doc tim thay trong top-k (macro theo query)
            r[f"Hit@{k}"] = float(hit > 0)              # >=1 gold doc trong top-k
        r["MRR@10"] = next((1.0 / (i + 1) for i, d in enumerate(ranked[:10]) if d in gold), 0.0)
        rows.append(r)
    return pd.DataFrame(rows)

METRIC_COLS = [f"Recall@{k}" for k in CFG.ks] + ["MRR@10"] + [f"Hit@{k}" for k in CFG.ks]

def paired_bootstrap(a, b, n_boot=10000, seed=SEED):
    """a,b: mang metric theo query (cung thu tu). Tra ve (mean_diff, ci_lo, ci_hi, p_two_sided)."""
    d = np.asarray(a) - np.asarray(b); rng = np.random.default_rng(seed)
    means = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)])
    p = 2 * min((means <= 0).mean(), (means >= 0).mean())
    return d.mean(), *np.percentile(means, [2.5, 97.5]), min(p, 1.0)

PQ, ROWS = {}, []      # per-query dfs / bang ket qua tong hop

def log_result(name, run, queries, **extra):
    pq = per_query_metrics(run, queries); PQ[name] = pq
    ROWS.append({"name": name, "n_queries": len(pq), **pq[METRIC_COLS].mean().round(4).to_dict(), **extra})
    return pq

def compare(a, b, metric="Recall@5"):
    m, lo, hi, p = paired_bootstrap(PQ[a][metric].values, PQ[b][metric].values)
    print(f"{metric}: {a} - {b} = {m:+.4f}  95%CI[{lo:+.4f},{hi:+.4f}]  p={p:.4f}")

def by_group(name, col="type"):
    return PQ[name].groupby(col)[METRIC_COLS[:5]].mean().round(4)
```

### Cell 7 — Latency
```python
# ===== CELL 7: LATENCY (batch=1, tuan tu, do tung giai doan) =====
def pct(x, p): return float(np.percentile(x, p))

def measure_latency(ret, reranker, queries, ns=CFG.rerank_ns, n_q=200, warmup=10):
    """Moi query: embed -> search -> aggregate (dense) ; roi rerank top-N (chi tinh them cho N do). Khong dung cache diem."""
    rng = random.Random(SEED); qs = rng.sample(queries, min(n_q + warmup, len(queries)))
    rows = []
    for j, q in enumerate(tqdm(qs, desc="latency")):
        t0 = now(); qv = ret.embedder.encode_queries([q["question"]])
        t1 = now(); _, I = ret.index.search(qv, ret.cfg.k_dense); ids = I[0].tolist()
        t2 = now(); docs_from_chunks(ids, ret.doc_of, ret.cfg.doc_topk)
        t3 = now()
        r = {"embed": (t1 - t0) * 1e3, "search": (t2 - t1) * 1e3, "agg": (t3 - t2) * 1e3}
        r["dense_total"] = r["embed"] + r["search"] + r["agg"]
        if reranker is not None:
            for n in ns:
                ta = now(); s = reranker.score(q["question"], [ret.texts[i] for i in ids[:n]])
                tb = now(); order = np.array(ids[:n])[np.argsort(-s)].tolist() + ids[n:]
                docs_from_chunks(order, ret.doc_of, ret.cfg.doc_topk); tc = now()
                r[f"rerank_{n}"] = (tb - ta) * 1e3 + (tc - tb) * 1e3              # them vao pipeline = cham diem + sap xep lai
                r[f"total_rerank_{n}"] = r["dense_total"] + r[f"rerank_{n}"]
        if j >= warmup: rows.append(r)                                           # bo warmup (CUDA init, cudnn autotune)
    df = pd.DataFrame(rows)
    summ = pd.DataFrame({"mean_ms": df.mean(), "p50_ms": df.median(), "p95_ms": df.quantile(.95)}).round(1)
    return df, summ

def measure_llm_latency(gen, prompts, max_new_tokens=200, n=20):
    """Latency sinh query-expansion (batch=1) -> bao cao RIENG, vi lon hon reranker hang chuc-hang tram lan."""
    ts = []
    for p in prompts[:n]:
        t0 = now(); gen.generate([p], max_new_tokens=max_new_tokens, bs=1); ts.append((now() - t0) * 1e3)
    return {"mean_ms": float(np.mean(ts)), "p50_ms": pct(ts, 50), "p95_ms": pct(ts, 95)}
```

### Cell 8 — Query expansion / multi-view bằng generator
Một lần gọi LLM trả JSON gồm `hyde`, `multi_query`, `keywords`. Các view được nhúng riêng, gộp bằng RRF ở mức chunk; reranker luôn chấm với **câu hỏi gốc**.
```python
# ===== CELL 8: QUERY EXPANSION / MULTI-VIEW (generator) =====
QE_PROMPT = """You are a search assistant for a financial news archive (Reuters, 2022).
Rewrite the question below to help retrieve the news article(s) that answer it.

Question: {q}

Return ONLY a JSON object (no markdown) with keys:
"hyde": a 2-3 sentence hypothetical Reuters-style news passage that would answer the question (do NOT invent numbers),
"multi_query": a list of 3 alternative search queries with different wording (keep company names, dates, event type),
"keywords": a list of up to 8 keywords (company, ticker, event type, bank/analyst names)."""

def parse_qe(txt):
    m = re.search(r"\{.*\}", txt, flags=re.S)
    try:
        d = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        d = {}
    return {"hyde": str(d.get("hyde", "")).strip(),
            "multi_query": [str(x) for x in (d.get("multi_query") or []) if str(x).strip()][:3],
            "keywords": [str(x) for x in (d.get("keywords") or []) if str(x).strip()][:8]}

def generate_qe(gen_key, queries, bs=8):
    path = CACHE / f"qe_{gen_key}.json"
    cache = json.load(open(path)) if path.exists() else {}
    todo = [q for q in queries if q["qid"] not in cache]
    if todo:
        gen = load_generator(gen_key)
        for i in tqdm(range(0, len(todo), bs), desc=f"QE {gen_key}"):
            b = todo[i:i + bs]
            for q, o in zip(b, gen.generate([QE_PROMPT.format(q=q["question"]) for q in b], max_new_tokens=300, bs=bs)):
                cache[q["qid"]] = parse_qe(o)
            if (i // bs) % 20 == 0: json.dump(cache, open(path, "w"))
        json.dump(cache, open(path, "w"))
    return cache

def build_views(q, qe, mode):
    """mode: none | hyde | multiquery | keywords | all.  View dau tien luon la cau hoi goc."""
    x = qe.get(q["qid"], {}) if qe else {}
    v = [q["question"]]
    if mode in ("hyde", "all") and x.get("hyde"): v.append(x["hyde"])
    if mode in ("multiquery", "all"): v += x.get("multi_query", [])
    if mode in ("keywords", "all") and x.get("keywords"): v.append(q["question"] + " " + " ".join(x["keywords"]))
    return v
```

### Cell 9 — Orchestrator
```python
# ===== CELL 9: ORCHESTRATOR =====
def qhash(queries): return hashlib.md5("".join(q["qid"] for q in queries).encode()).hexdigest()[:6]

def build_retriever(emb_key, cfg=CFG, tok=None):
    chunks = build_chunks(DOCS, cfg, tok)
    em = load_embedder(emb_key)
    return DenseRetriever(chunks, em, embed_chunks(em, chunks, cfg), cfg)

def run_matrix(ret, emb_key, queries, rr_keys=(), qe_modes=("none",), gen_key=None, cand_fn=None, tag=""):
    """Voi moi qe_mode: dense -> (tuy chon) rerank voi tung reranker, tung N. Ghi vao ROWS/PQ. Tra ve cand de dung lai."""
    cfg = ret.cfg; qe = generate_qe(gen_key, queries) if gen_key and any(m != "none" for m in qe_modes) else None
    all_cand = {}
    for mode in qe_modes:
        if cand_fn is None:
            cl = ret.candidates([build_views(q, qe, mode) for q in queries])
        else:
            cl = cand_fn(queries)
        cand = {q["qid"]: c for q, c in zip(queries, cl)}; all_cand[mode] = cand
        base = f"{tag}{emb_key}|qe={mode}|c{cfg.chunk_size}/{cfg.chunk_overlap}{'+hdr' if cfg.meta_header else ''}"
        log_result(f"{base}|dense", make_run(queries, cand, ret.doc_of, cfg.doc_topk), queries,
                   embedder=emb_key, reranker="none", qe=mode, N=0, chunk=f"{cfg.chunk_size}/{cfg.chunk_overlap}")
        for rk in rr_keys:
            cache = score_pool(load_reranker(rk), queries, cand, cfg.rerank_pool,
                               f"{tag}{rk}__{emb_key}__{mode}__{gen_key}__{chunk_key(cfg)}__{qhash(queries)}", ret.texts)
            for n in cfg.rerank_ns:
                log_result(f"{base}|{rk}|N={n}", make_run(queries, cand, ret.doc_of, cfg.doc_topk, cache, n), queries,
                           embedder=emb_key, reranker=rk, qe=mode, N=n, chunk=f"{cfg.chunk_size}/{cfg.chunk_overlap}")
    return all_cand

def results_table(sort_by="Recall@5"):
    df = pd.DataFrame(ROWS); cols = ["name"] + METRIC_COLS[:5] + ["Hit@5", "n_queries"]
    return df[cols].sort_values(sort_by, ascending=False).reset_index(drop=True)

def save_results(fname="results.csv"):
    pd.DataFrame(ROWS).to_csv(RESULTS / fname, index=False)
    pd.concat({k: v for k, v in PQ.items()}).to_pickle(RESULTS / "per_query.pkl")
```

### Cell 10 — Chẩn đoán, metadata-filter, BM25/hybrid
`diagnose` cho biết top-k có đúng **công ty** và **khoảng ngày** không — giải thích định lượng vì sao dense thuần thất bại ở câu hỏi thời gian.
```python
# ===== CELL 10: DIAGNOSTICS, METADATA-FILTER ABLATION, BM25/HYBRID =====
ISO_RE, TXT_RE = re.compile(r"\d{4}-\d{2}-\d{2}"), re.compile(r"([A-Z][a-z]+ \d{1,2}, \d{4})")
DOC_DATE = dict(zip(DOCS.doc_id, DOCS.date)); DOC_COMP = dict(zip(DOCS.doc_id, DOCS.companies))
COMP2DOCS = collections.defaultdict(list)
for _d, _cs in DOC_COMP.items():
    for _c in _cs: COMP2DOCS[_c.lower()].append(_d)

def parse_range(question):
    iso = ISO_RE.findall(question)
    if len(iso) >= 2: return iso[0], iso[1]
    for t in TXT_RE.findall(question):
        try:
            d = dt.datetime.strptime(t, "%B %d, %Y").strftime("%Y-%m-%d"); return d, d
        except ValueError: pass
    return None

def allowed_docs(question):
    """Loc tu CHINH CAU HOI (ten cong ty + khoang ngay) - khong dung gold. None = khong loc duoc."""
    ql = question.lower(); cands = set()
    for c, ds in COMP2DOCS.items():
        if c in ql: cands.update(ds)
    if not cands: return None
    r = parse_range(question)
    if r: cands = {d for d in cands if r[0] <= DOC_DATE[d] <= r[1]}
    return cands or None

def diagnose(run, queries, k=5):
    """Top-k co dung cong ty / dung khoang ngay khong? (giai thich vi sao dense loi - thieu rang buoc thoi gian & thuc the)."""
    comp, date, n_date = [], [], 0
    for q in queries:
        top = run[q["qid"]][:k]; r = parse_range(q["question"]); ql = q["question"].lower()
        comp += [any(c.lower() in ql for c in DOC_COMP[d]) for d in top]
        if r: date += [r[0] <= DOC_DATE[d] <= r[1] for d in top]
    return {"company_match@k": round(float(np.mean(comp)), 3), "date_in_range@k": round(float(np.mean(date)), 3)}

def filtered_candidates(ret, queries, k=None):
    """Metadata-aware dense retrieval (ABLATION ngoai pham vi RQ): chi tim trong chunk cua doc thoa filter."""
    k = k or ret.cfg.k_dense
    qv = ret.embedder.encode_queries([q["question"] for q in queries]); out = []
    for q, v in zip(queries, qv):
        allow = allowed_docs(q["question"])
        if allow is None:
            out.append(ret.index.search(v[None], k)[1][0].tolist()); continue
        idx = np.flatnonzero(np.isin(ret.doc_of, list(allow)))
        out.append(idx[np.argsort(-(ret.emb[idx] @ v))[:k]].tolist())
    return out

class BM25Chunks:
    def __init__(self, texts):
        from rank_bm25 import BM25Okapi
        self.tok = lambda s: re.findall(r"\w+", s.lower()); self.bm = BM25Okapi([self.tok(t) for t in texts])
    def search(self, q, k):
        s = self.bm.get_scores(self.tok(q)); I = np.argpartition(-s, k)[:k]; return I[np.argsort(-s[I])].tolist()

def hybrid_candidates_fn(ret, bm25):
    def fn(queries):
        dense = ret.candidates([[q["question"]] for q in queries])
        return [rrf([d, bm25.search(q["question"], ret.cfg.k_dense)], ret.cfg.rrf_k)[:ret.cfg.k_dense * 2] for q, d in zip(queries, dense)]
    return fn
```

### Cell 11 (tuỳ chọn) — Finetune embedder & reranker
> Chạy **zero-shot trước**: `finetune_qwen_reranker` sửa model *tại chỗ* (nạp lại model nếu cần baseline).
```python
# ===== CELL 11 (TUY CHON): FINETUNE embedder / reranker tren split TRAIN =====
def build_training_triples(ret, train_queries, n_hard=7):
    """Gold chi o muc DOC -> positive = chunk cua gold doc co cosine cao nhat voi cau hoi (weak label).
    Hard negative = chunk dense top thuoc doc KHONG gold."""
    qv = ret.embedder.encode_queries([q["question"] for q in train_queries])
    by_doc = ret.chunks.groupby("doc_id").chunk_id.apply(np.array).to_dict(); out = []
    for q, v in zip(train_queries, qv):
        gold = set(q["gold"]); _, I = ret.index.search(v[None], 60)
        negs = [ret.texts[c] for c in I[0] if ret.doc_of[c] not in gold][:n_hard]
        for g in q["gold"]:
            ids = by_doc[g]; best = ids[np.argmax(ret.emb[ids] @ v)]
            out.append(dict(query=q["question"], pos=ret.texts[best], negs=negs))
    return out

def finetune_embedder(base_key, triples, out_dir, epochs=1, bs=32, lr=2e-5):
    """MultipleNegativesRankingLoss + hard negative. Khuyen nghi: bge-base-en (full FT, 110M). Qwen3-Embedding-0.6B: dung LoRA
    (sentence-transformers>=5: model.add_adapter(LoraConfig(task_type='FEATURE_EXTRACTION', r=16, lora_alpha=32)))."""
    from sentence_transformers import (SentenceTransformer, SentenceTransformerTrainer,
                                       SentenceTransformerTrainingArguments, losses)
    from sentence_transformers.training_args import BatchSamplers
    from datasets import Dataset
    sp = EMBEDDERS[base_key]
    model = SentenceTransformer(sp["hf"], device=DEVICE, trust_remote_code=sp.get("trust", False)); model.max_seq_length = sp["max_len"]
    rows = [(sp["q_prefix"] + t["query"], sp["d_prefix"] + t["pos"], sp["d_prefix"] + n) for t in triples for n in t["negs"][:2]]
    ds = Dataset.from_dict({"anchor": [r[0] for r in rows], "positive": [r[1] for r in rows], "negative": [r[2] for r in rows]})
    args = SentenceTransformerTrainingArguments(output_dir=str(out_dir), num_train_epochs=epochs, per_device_train_batch_size=bs,
        learning_rate=lr, warmup_ratio=0.1, fp16=(DEVICE == "cuda" and sp["dtype"] == "fp16"), batch_sampler=BatchSamplers.NO_DUPLICATES,
        logging_steps=25, save_strategy="no", report_to="none", seed=SEED)
    SentenceTransformerTrainer(model=model, args=args, train_dataset=ds, loss=losses.MultipleNegativesRankingLoss(model)).train()
    model.save(str(out_dir)); ft_key = "ft-" + base_key
    EMBEDDERS[ft_key] = dict(sp, hf=str(out_dir)); return ft_key        # -> build_retriever(ft_key)

def finetune_qwen_reranker(rr, triples, epochs=1, lr=1e-4, bs=4, accum=8, neg_per_pos=3, out_dir=None):
    """LoRA tren Qwen3-Reranker: toi uu cross-entropy giua logit 'no'/'yes' o token cuoi (dung dung cach no cham diem luc inference)."""
    from peft import LoraConfig, get_peft_model
    get_peft_model(rr.model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                                        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))   # sua tai cho, rr.model van la object cu
    rr.model.gradient_checkpointing_enable(); rr.model.enable_input_require_grads()
    rr.model.train(); rr.model.config.use_cache = False
    data = []
    for t in triples:
        data.append((t["query"], t["pos"], 1)); data += [(t["query"], n, 0) for n in random.sample(t["negs"], min(neg_per_pos, len(t["negs"])))]
    params = [p for p in rr.model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr); scaler = torch.amp.GradScaler("cuda"); rows = [rr.no, rr.yes]; step = 0
    for ep in range(epochs):
        random.shuffle(data)
        for i in tqdm(range(0, len(data), bs), desc=f"FT reranker ep{ep}"):
            b = data[i:i + bs]
            pairs = [f"<Instruct>: {rr.INSTR}\n<Query>: {q}\n<Document>: {d}" for q, d, _ in b]
            y = torch.tensor([l for *_, l in b], device=DEVICE)
            with torch.autocast("cuda", dtype=torch.float16):
                h = rr.model.model(**rr._inputs(pairs)).last_hidden_state[:, -1]
                logits = h @ rr.model.lm_head.weight[rows].T
            scaler.scale(torch.nn.functional.cross_entropy(logits.float(), y) / accum).backward(); step += 1
            if step % accum == 0:
                scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(params, 1.0); scaler.step(opt); scaler.update(); opt.zero_grad()
    rr.model.eval(); rr.model.config.use_cache = True
    if out_dir: rr.model.save_pretrained(out_dir)
    _CACHE_M[("r", "qwen3-reranker-0.6b-ft")] = rr; return "qwen3-reranker-0.6b-ft"
```

### Cell 12 (tuỳ chọn) — Sinh câu trả lời & đánh giá (EM/F1, LLM-judge, RAGAS)
```python
# ===== CELL 12 (TUY CHON): RAG GENERATION + DANH GIA CAU TRA LOI =====
ANS_PROMPT = """Answer the question using ONLY the news context below. If the context does not contain the answer, reply "Not enough information".
Answer in one short sentence.

Context:
{ctx}

Question: {q}
Answer:"""

def build_contexts(queries, cand, ret, rr=None, n=None, k=5, max_chars=1800):
    """Moi doc top-k -> chunk tot nhat cua doc do (kem cong ty + ngay)."""
    ctxs = {}
    for q in queries:
        order = rerank_order(cand[q["qid"]], rr[q["qid"]] if rr else None, n); seen, parts = set(), []
        for c in order:
            d = ret.doc_of[c]
            if d in seen: continue
            seen.add(d); parts.append(f"[{len(parts)+1}] ({', '.join(DOC_COMP[d])}, {DOC_DATE[d]})\n{ret.chunks.text.values[c][:max_chars]}")
            if len(parts) == k: break
        ctxs[q["qid"]] = parts
    return ctxs

def norm_ans(s):
    s = re.sub(r"[^\w\s$%.]", " ", s.lower()); return re.sub(r"\s+", " ", s).strip()

def token_f1(pred, gold):
    p, g = norm_ans(pred).split(), norm_ans(gold).split()
    common = collections.Counter(p) & collections.Counter(g); ns = sum(common.values())
    if not p or not g or ns == 0: return 0.0
    pr, rc = ns / len(p), ns / len(g); return 2 * pr * rc / (pr + rc)

def answer_metrics(queries, preds):
    rows = [{"qid": q["qid"], "type": q["type"], "EM": float(norm_ans(preds[q["qid"]]) == norm_ans(q["answer"])),
             "contains": float(norm_ans(q["answer"]) in norm_ans(preds[q["qid"]])), "F1": token_f1(preds[q["qid"]], q["answer"])} for q in queries]
    return pd.DataFrame(rows)

JUDGE_PROMPT = """You are grading an answer to a question about financial news.
Question: {q}
Reference answer: {gold}
Reference explanation: {expl}
Candidate answer: {pred}
Is the candidate answer consistent with the reference answer? Reply with exactly one word: CORRECT or INCORRECT."""

def llm_judge(judge_gen, queries, preds, bs=16):
    prompts = [JUDGE_PROMPT.format(q=q["question"], gold=q["answer"], expl=q["explanation"], pred=preds[q["qid"]]) for q in queries]
    outs = judge_gen.generate(prompts, max_new_tokens=4, bs=bs)
    return {q["qid"]: float(o.strip().upper().startswith("CORRECT")) for q, o in zip(queries, outs)}

def run_rag_answers(gen_key, queries, ctxs, bs=4):
    gen = load_generator(gen_key)
    prompts = [ANS_PROMPT.format(ctx="\n\n".join(ctxs[q["qid"]]), q=q["question"]) for q in queries]
    return dict(zip([q["qid"] for q in queries], gen.generate(prompts, max_new_tokens=64, bs=bs, max_ctx=3500)))

# ---- RAGAS (judge = model KHAC generator). Chay vLLM server o 1 GPU/1 session rieng (T4: dtype half) :
#   !pip -q install "ragas>=0.2,<0.3" langchain-openai langchain-huggingface vllm
#   !CUDA_VISIBLE_DEVICES=1 nohup vllm serve Qwen/Qwen3-4B-Instruct-2507 --port 8000 --dtype half --max-model-len 8192 > vllm.log 2>&1 &
def ragas_eval(queries, ctxs, preds, judge_model="Qwen/Qwen3-4B-Instruct-2507", n=200):
    from ragas import evaluate, EvaluationDataset
    from ragas.run_config import RunConfig
    from ragas.llms import LangchainLLMWrapper
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.metrics import Faithfulness, LLMContextRecall, LLMContextPrecisionWithReference, ResponseRelevancy, FactualCorrectness
    from langchain_openai import ChatOpenAI
    from langchain_huggingface import HuggingFaceEmbeddings
    llm = LangchainLLMWrapper(ChatOpenAI(model=judge_model, base_url="http://localhost:8000/v1", api_key="EMPTY", temperature=0, max_tokens=1024))
    emb = LangchainEmbeddingsWrapper(HuggingFaceEmbeddings(model_name="BAAI/bge-m3"))
    qs = random.Random(SEED).sample(queries, min(n, len(queries)))                    # RAGAS cham/ton token -> mau con
    ds = EvaluationDataset.from_list([dict(user_input=q["question"], retrieved_contexts=ctxs[q["qid"]],
                                           response=preds[q["qid"]], reference=f'{q["answer"]}. {q["explanation"]}') for q in qs])
    res = evaluate(ds, metrics=[Faithfulness(), LLMContextRecall(), LLMContextPrecisionWithReference(), ResponseRelevancy(), FactualCorrectness()],
                   llm=llm, embeddings=emb, run_config=RunConfig(timeout=300, max_workers=4))
    return res.to_pandas()
```

### Cell 13 — Chạy thí nghiệm E1–E9
```python
# ===== CELL 13: CHAY THI NGHIEM (copy tung khoi, chay lan luot) =====
EMB = "qwen3-emb-0.6b"
EVAL_Q = QUERIES                        # zero-shot: toan bo 1574 cau. (so sanh voi ban finetune: dung split 'test', xem muc 7)
RRS = ["minilm-l6", "bge-reranker-v2-m3", "qwen3-reranker-0.6b"]
LAT = {}

# ---- E1-E4: dense baseline + reranker (RQ chinh) ----
ret = build_retriever(EMB)                                    # chunk 256/32 -> embed -> index
cand = run_matrix(ret, EMB, EVAL_Q, rr_keys=RRS)              # dense + rerank N=10/20/50
BASE = f"{EMB}|qe=none|c256/32|dense"
for rk in RRS:
    for m in ("Recall@5", "MRR@10"):
        compare(f"{EMB}|qe=none|c256/32|{rk}|N=50", BASE, m)
print(results_table().to_string()); save_results()

# ---- Latency (batch=1; 200 query; bo 10 query warmup). Chay tren CUNG GPU voi luc bao cao ket qua ----
for rk in RRS:
    df, LAT[rk] = measure_latency(ret, load_reranker(rk), EVAL_Q, n_q=200)
    print(rk); print(LAT[rk].to_string())
lat_rows = []
for rk in RRS:
    for n in CFG.rerank_ns:
        r = PQ[f"{EMB}|qe=none|c256/32|{rk}|N={n}"][["Recall@5", "MRR@10"]].mean()
        lat_rows.append(dict(reranker=rk, N=n, Recall5=round(r["Recall@5"], 4), MRR10=round(r["MRR@10"], 4),
                             added_ms_mean=LAT[rk].loc[f"rerank_{n}", "mean_ms"], added_ms_p95=LAT[rk].loc[f"rerank_{n}", "p95_ms"],
                             dense_ms_mean=LAT[rk].loc["dense_total", "mean_ms"]))
print(pd.DataFrame(lat_rows).to_string()); pd.DataFrame(lat_rows).to_csv(RESULTS / "quality_vs_latency.csv", index=False)

# ---- Phan tich theo loai cau hoi + chan doan thoi gian/thuc the ----
best = f"{EMB}|qe=none|c256/32|bge-reranker-v2-m3|N=50"
print(by_group(BASE), "\n", by_group(best)); print(by_group(best, "n_gold"))
run_dense = make_run(EVAL_Q, cand["none"], ret.doc_of, 10)
run_best = make_run(EVAL_Q, cand["none"], ret.doc_of, 10, score_pool(load_reranker("bge-reranker-v2-m3"), EVAL_Q, cand["none"], CFG.rerank_pool,
            f"bge-reranker-v2-m3__{EMB}__none__None__{chunk_key(CFG)}__{qhash(EVAL_Q)}", ret.texts), 50)   # doc cache, khong cham lai
print("dense ", diagnose(run_dense, EVAL_Q)); print("rerank", diagnose(run_best, EVAL_Q))

# ---- E5: Query expansion / multi-view (generator) ----
GEN = "qwen3-4b"
run_matrix(ret, EMB, EVAL_Q, rr_keys=["bge-reranker-v2-m3"], qe_modes=("hyde", "multiquery", "keywords", "all"), gen_key=GEN)
unload("g", GEN)  # giai phong VRAM truoc khi nap model khac
# latency sinh QE: bao cao rieng -> measure_llm_latency(load_generator(GEN), [QE_PROMPT.format(q=q['question']) for q in EVAL_Q])

# ---- E6: BM25 + hybrid (tham chieu) ----
bm25 = BM25Chunks(ret.texts.tolist())
run_matrix(ret, EMB, EVAL_Q, rr_keys=["bge-reranker-v2-m3"], cand_fn=hybrid_candidates_fn(ret, bm25), tag="HYB|")

# ---- E7: Metadata-aware (loc cong ty + ngay parse tu cau hoi) - ABLATION ngoai pham vi RQ, bao cao rieng ----
run_matrix(ret, EMB, EVAL_Q, rr_keys=["bge-reranker-v2-m3"], cand_fn=lambda qs: filtered_candidates(ret, qs), tag="META|")

# ---- E8: Chunking ablation (chi doi chunk, giu embedder/reranker) ----
for size, ov, hdr in [(128, 16, False), (512, 64, False), (256, 0, False), (256, 32, True)]:
    cfg = Cfg(chunk_size=size, chunk_overlap=ov, meta_header=hdr)
    r_ = build_retriever(EMB, cfg); run_matrix(r_, EMB, EVAL_Q, rr_keys=["bge-reranker-v2-m3"]); del r_; free_gpu()

# ---- E9: Embedder ablation ----
for ek in ["bge-m3", "embeddinggemma-300m", "nemotron-embed-1b"]:
    r_ = build_retriever(ek); run_matrix(r_, ek, EVAL_Q, rr_keys=["bge-reranker-v2-m3"]); del r_; unload("e", ek)

print(results_table().to_string()); save_results("results_all.csv")
```

---

## 6. Quy trình chạy đề xuất (từng bước, có điểm dừng kiểm tra)

1. **Smoke test (≤15 phút):** Cell 1–4 → `preflight()` → `EVAL_Q = QUERIES[:20]`, chạy E1–E3 với `minilm-l6`. Kiểm tra: số chunk hợp lý (~30–35k), `Recall@k` đơn điệu tăng theo k, không lỗi OOM.
2. **E1–E4 + latency (kết quả chính của RQ)**, toàn bộ 1,574 câu.
3. **Phân tích theo `type`/`n_gold` + `diagnose`** → viết phần giải thích.
4. **E5 (QE)**, **E6 (hybrid)**, **E7 (metadata, báo cáo riêng)**.
5. **E8/E9 (ablation chunking/embedder)** — mỗi ablation 1 reranker (bge-reranker-v2-m3) để tiết kiệm GPU.
6. **E10 finetune** (mục 7), **E11 generation + RAGAS** (mục 8).
7. Xuất bảng, biểu đồ chất lượng–latency, error analysis thủ công 30–50 câu sai.

---

## 7. Giao thức finetune (E10)

```python
tr = [q for q in QUERIES if q["split"] == "train"]; te = [q for q in QUERIES if q["split"] == "test"]

# (a) Zero-shot trên TEST (baseline cho so sánh)
ret0 = build_retriever("bge-base-en")
run_matrix(ret0, "bge-base-en", te, rr_keys=["qwen3-reranker-0.6b"], tag="ZS|")

# (b) Finetune embedder: hard negative lấy từ chính ret0
triples = build_training_triples(ret0, tr)                       # (query, positive chunk, 7 hard negatives)
ft_key  = finetune_embedder("bge-base-en", triples, WORK / "ft_bge_base", epochs=1)
ret1    = build_retriever(ft_key)
run_matrix(ret1, ft_key, te, rr_keys=["qwen3-reranker-0.6b"], tag="FT-emb|")

# (c) Finetune reranker (LoRA) -> đánh giá lại với retriever ret0
ft_rr = finetune_qwen_reranker(load_reranker("qwen3-reranker-0.6b"), triples, out_dir=WORK / "ft_qwen_rr")
run_matrix(ret0, "bge-base-en", te, rr_keys=[ft_rr], tag="FT-rr|")
compare("ZS|bge-base-en|qe=none|c256/32|qwen3-reranker-0.6b|N=50", "FT-rr|bge-base-en|qe=none|c256/32|qwen3-reranker-0.6b-ft|N=50")
```
- Chỉ dùng `val` (157 câu) để chọn epoch/learning-rate; **báo cáo cuối trên `test`**.
- Kỳ vọng thận trọng: lợi ích finetune lớn nhất ở NewsEvent; NewsSentiment ít cải thiện vì thiếu tín hiệu nội dung.

---

## 8. Đánh giá sinh câu trả lời (E11, tuỳ chọn)

```python
GEN = "gemma3-4b"; te = [q for q in QUERIES if q["split"] == "test"]
cand = run_matrix(ret, EMB, te, rr_keys=["bge-reranker-v2-m3"])             # đã có cache điểm nếu chạy trước đó
rr   = score_pool(load_reranker("bge-reranker-v2-m3"), te, cand["none"], CFG.rerank_pool,
                  f"bge-reranker-v2-m3__{EMB}__none__None__{chunk_key(CFG)}__{qhash(te)}", ret.texts)
for name, (rrc, n) in {"dense": (None, None), "rerank50": (rr, 50)}.items():
    ctxs  = build_contexts(te, cand["none"], ret, rrc, n, k=5)
    preds = run_rag_answers(GEN, te, ctxs)
    print(name, answer_metrics(te, preds)[["EM", "contains", "F1"]].mean().round(3).to_dict())
    # LLM-judge bằng model KHÁC generator:  llm_judge(load_generator("qwen3-4b"), te, preds)
    # RAGAS (cần vLLM server, xem Cell 12):  ragas_eval(te, ctxs, preds, n=200)
```
- **RAGAS:** ghim `ragas>=0.2,<0.3` (API đổi giữa các phiên bản). Judge nhỏ thường trả JSON hỏng → RAGAS sẽ ra `NaN` ở một số mẫu: báo cáo số mẫu hợp lệ, chạy trên mẫu 200 câu.
- Nếu muốn judge khác: DeepEval hoặc LLM-judge tự viết (`llm_judge`) — nhẹ hơn và không phụ thuộc phiên bản.
- Đánh giá retrieval **không cần judge** vì đã có gold doc; judge chỉ dùng cho chất lượng câu trả lời/ngữ cảnh.

---

## 9. Mẫu bảng báo cáo

**Bảng 1 — Kết quả chính (1,574 câu, chunk 256/32, Qwen3-Emb-0.6B)**

| Cấu hình | R@1 | R@3 | R@5 | R@10 | MRR@10 | ΔR@5 vs dense [95% CI] | ΔMRR@10 vs dense [95% CI] |
|---|---|---|---|---|---|---|---|
| Dense | | | | | | – | – |
| + MiniLM-L6 (N=50) | | | | | | | |
| + bge-reranker-v2-m3 (N=50) | | | | | | | |
| + Qwen3-Reranker-0.6B (N=50) | | | | | | | |

**Bảng 2 — Latency (ms, batch=1, GPU = …)**

| Cấu hình | embed | search | rerank thêm (mean / p50 / p95) | tổng (mean) | Δ so với dense |
|---|---|---|---|---|---|
| Dense | | | – | | – |
| + reranker, N=10/20/50 | | | | | |

**Bảng 3 —** kết quả tách `NewsEvent` / `NewsSentiment` và theo `n_gold`; **Bảng 4 —** ablation E5–E9 (kèm `diagnose`: company_match@5, date_in_range@5); **Bảng 5 —** finetune (split test); **Hình —** Recall@5 (hoặc MRR@10) theo *added_ms* (file `quality_vs_latency.csv`).

---

## 10. Tiến độ gợi ý (≈ 2–3 tuần)

| Tuần | Công việc | Đầu ra |
|---|---|---|
| 1 | Setup, preflight, smoke test; E1–E4 + latency; phân tích theo type | Bảng 1–3, câu trả lời chính cho RQ |
| 2 | E5–E9 (QE, hybrid, metadata, chunking, embedder) | Bảng 4, đồ thị chất lượng–latency |
| 3 | E10 finetune, E11 generation + RAGAS, error analysis, viết báo cáo | Bảng 5, bản thảo hoàn chỉnh |

---

## 11. Rủi ro & cách xử lý

| Rủi ro | Cách xử lý |
|---|---|
| Model gated (Gemma, Mistral, Llama-Nemotron) chưa accept license → lỗi 401/403 | Accept trên trang model, đặt `HF_TOKEN`, chạy `preflight()` |
| OOM khi rerank/generate | Giảm `bs` (rerank 16→8, generate 8→4), giảm `max_len`, dùng 4-bit, `unload()` model không dùng |
| Session Kaggle/Colab bị ngắt | Cache theo bước; lưu `CACHE` lên Drive/Kaggle output; điểm rerank checkpoint mỗi 200 query |
| Reranker không cải thiện (vì lỗi chủ yếu là thiếu ràng buộc công ty/ngày) | Đó là một kết quả hợp lệ; dùng `diagnose` + E7 để chứng minh nguyên nhân |
| Recall@1 thấp bất thường | Do nhiều gold/câu; xem thêm Hit@k |
| JSON của QE hỏng | `parse_qe` trả rỗng → view duy nhất là câu hỏi gốc; báo cáo tỉ lệ parse thành công |
| Latency dao động | Warmup, 200 mẫu, báo cáo p50/p95; khoá GPU/driver/fp16 |
| Judge nhiễu | Judge ≠ generator, kiểm tay mẫu, báo cáo số mẫu hợp lệ |
