# SEMINAR PROJECT PLAN v1 — C4: Chunking and Reranking for RAG

> **Course:** CSC13114 — 23KTPM1  
> **Topic:** C4 — Chunking and reranking for RAG  
> **Dataset:** [FinTMMBench](https://github.com/lijunfeng99/FinTMMBench)  
> **Plan date:** 2026-12-08 (Asia/Ho_Chi_Minh)  
> **Target environments:** Google Colab / Kaggle Notebook with NVIDIA GPU  
> **Main outcome:** Reproducible **document-level** retrieval-quality and latency comparison; *not* a contest of LLM answer generation.  
> **Status:** Design + starter code; **no benchmark scores have yet been measured on real FinTMMBench**.

## 1. Tóm tắt đề tài và câu hỏi nghiên cứu

### 1.1 Research question (giữ nguyên)

> **Does adding a cross-encoder reranker or a reranker model to a fixed-size chunked dense retrieval pipeline improve document-level Recall@5 and MRR@10 for financial news question answering, and what additional retrieval latency does it introduce in milliseconds?**

**Thay đổi được kiểm soát (independent variable):** Bật/tắt second-stage reranker sau **cùng một** dense retriever, corpus, chunking, vector index, query set, pool ứng viên và GPU.

**Biến phụ thuộc:**
- Primary: document-level **Recall@5**, **MRR@10**, reranker **additional retrieval latency (ms)**.
- Secondary: Recall@1, Recall@3, Recall@10; latency end-to-end (dense + rerank) median/p95; candidate-pool recall ceiling.

**Giả thuyết H1:** Reranker có thể cải thiện thứ hạng của đúng tài liệu nằm trong candidate pool, nhưng trả giá bằng độ trễ.

**Giả thuyết H0:** Khi giữ cố định pipeline, reranker không cải thiện các metric đáng kể, hoặc chi phí độ trễ lớn hơn giá trị tăng thêm.

> **Giới hạn:** C4 hỏi về **chunking + reranking**, song RQ hiện tại **chỉ kiểm định ảnh hưởng của reranker** với kích thước chunk cố định. Thí nghiệm thay đổi chunk size là **ablation riêng**, không trộn vào baseline-vs-reranker chính.

### 1.2 Phạm vi phù hợp thời gian seminar

FinTMMBench là benchmark đa phương thức. Repository công bố **5.676** QA và **3.133** bản tin tài chính, bên cạnh dữ liệu bảng, giá và ảnh. **Không sử dụng toàn bộ các loại dữ liệu trong thí nghiệm chính**: chỉ giữ *news-only questions* có evidence từ `News-...`.

Phạm vi cụ thể:

| Thành phần | In scope (chính) | Out of scope / mở rộng |
|---|---|---|
| Corpus | Các article trong `data/News.json` | FinancialTable, StockPrice, Chart |
| Questions | `QA.json` có source hoàn toàn thuộc `News-` | QA đa nguồn / đa phương thức |
| Retrieval | Dense vector search từ fixed-size news chunks | Hybrid BM25/SQL, time filtering |
| Reranking | Cross-encoder top-30 candidate *documents* | Reranker lớn, train riêng |
| Generation | Demo RAG 1–2 câu hỏi | Đánh giá chất lượng sinh câu trả lời |
| Metrics | Recall@1/3/5/10, MRR@10, latency ms | Answer EM, F1, LLM-as-judge |

> Phải **đếm số câu hỏi thật sự thỏa điều kiện sau preprocessing**; không được mặc định 5.676 QA đều là news QA. Không đưa `answer` hoặc `explanation` vào corpus.

## 2. Bằng chứng dữ liệu và schema

### 2.1 Những gì đã xác minh

- README trong repository cho biết các tệp `QA.json`, `data/News.json`, `data/FinancialTable.json`, `data/StockPrice.json`, `data/Chart/`.
- Trích nội dung gốc đầu `QA.json` xác nhận một record dạng:

```json
{
  "question": "Is there any positive news articles ...?",
  "answers": [
    {
      "answer": "Yes",
      "explanation": "...",
      "source": ["News-4a7d0bbee201d14767274a2dc0908918"]
    }
  ],
  "uuid": "36f3eb051d82e3621a7d0c213348c0fc",
  "type": "NewsSentiment",
  "subtask": ["Sentiment"]
}
```

- `answers[]` có thể chứa nhiều evidence ID; ground truth cho mỗi câu hỏi là **hợp của các `answers[].source`**, chỉ lấy câu hỏi có **ít nhất một** source và mọi source đều bắt đầu `News-`.

### 2.2 Chỗ cần xác minh bằng code

`data/News.json` rất lớn (~34,5 MB theo giao diện GitHub), không hiển thị toàn bộ record trên web. **Tên các trường và hình dạng chính xác của article chưa được xác thực tại thời điểm tạo plan.** Vì thế:

1. `src/preprocess.py` nhận các dạng list-of-records hoặc dictionary keyed-by-ID, một số tên field thường gặp và ghi `processed/audit.json`.
2. Nếu mapping ID từ `QA.json` sang `News.json` dưới ngưỡng **98%** (ngưỡng kiểm tra do nhóm đặt ra) thì **dừng**. Không được tạo ID giả hoặc tính metric trên tập không rõ nguồn.
3. Khi chạy trên Colab/Kaggle, in **3 sample News records** (che bớt nội dung dài), đối chiếu `gold_doc_ids`, sửa adapter nếu schema khác dự đoán; chạy lại kiểm thử.
4. Ghi số lượng excluded theo lý do `not_news_only`, `missing_news_evidence`, `invalid`, `unmapped`.

## 3. Kiến trúc hệ thống và database

```text
FinTMMBench/QA.json ──> Filter news-only + qrels ───┐
                                                      │
FinTMMBench/data/News.json ──> normalize article ──> chunk 256 token / overlap 32
                                                      │
                                  ┌───────────────────┴──────────────────┐
                                  │                                      │
                            SQLite (metadata)                     FAISS IndexFlatIP
                         documents/chunks/qrels                normalized BGE embeddings
                                  │                                      │
                                  └──────────────┬───────────────────────┘
                                                 │
Question ──> Embedding ──> FAISS top-300 chunks ──> distinct top-30 *documents*
                                                 │
                             ┌───────────────────┴──────────────────┐
                             │                                      │
                A. Dense-only baseline                    B. + CrossEncoder rerank
                  Dense-ranked docs                       Score (query, best chunk)
                             │                                      │
                Recall@1/3/5/10 MRR@10                    Recall@1/3/5/10 MRR@10
                    dense latency ms                     dense + rerank latency ms
                             └───────────────────┬──────────────────┘
                                      Paired comparison × 5 runs
                                                 │
                                        results/*.jsonl,csv,json
                                                 │
                              OPTIONAL: Qwen/Gemma/Mistral/Nemotron answer demo
```

### 3.1 Nên dùng database nào?

| Thành phần | Chọn cho seminar | Vì sao | Có thay đổi trong main experiment? |
|---|---|---|---|
| **Vector index** | **FAISS `IndexFlatIP`** + normalized embeddings | Exact inner-product/cosine baseline; cài ngay trên Colab/Kaggle, không cần server | **Không** |
| **Relational DB / metadata** | **SQLite** | Chứa article metadata, parent chunk IDs, qrels, chống mất reference; ship dưới một file | **Không** |
| **Analytical DB** | DuckDB (optional) | Phân tích kết quả Parquet/CSV, không cần dịch vụ | Không |
| **Persistent vector DB** | Qdrant/Chroma (optional demo) | Nếu cần ứng dụng truy vấn/điều hành thực tế | **Không đưa vào comparison chính** |
| **Artifact storage** | `results/` trong GitHub | Red-team chạy lại và đối chiếu raw logs | Không |

**Quyết định:** **FAISS + SQLite** là stack chính. *FAISS là thư viện/index vector similarity, không phải DBMS hoàn chỉnh*; SQLite là database lưu tài liệu và nhãn. Nếu đổi backend trong A/B sẽ tạo confound về latency, không phù hợp RQ.

### 3.2 Các bảng SQLite

```sql
CREATE TABLE documents (
  doc_id TEXT PRIMARY KEY,
  title TEXT,
  published TEXT,
  text TEXT
);

CREATE TABLE chunks (
  chunk_id TEXT PRIMARY KEY,
  doc_id TEXT NOT NULL,
  chunk_index INTEGER NOT NULL,
  text TEXT NOT NULL
);

CREATE TABLE questions (
  qid TEXT PRIMARY KEY,
  question TEXT NOT NULL,
  qa_type TEXT
);

CREATE TABLE qrels (
  qid TEXT NOT NULL,
  doc_id TEXT NOT NULL,
  PRIMARY KEY (qid, doc_id)
);
```

`doc_id` luôn là nguồn thật `News-...`; `chunk_id` có dạng `News-...::c0000`. Đánh giá **theo `doc_id`**, không tính một article có 5 chunks như 5 kết quả.

## 4. Công nghệ, model và môi trường

| Vai trò | Model | Status trong nghiên cứu |
|---|---|---|
| Dense embedding (fixed) | `BAAI/bge-base-en-v1.5` | **Bắt buộc, luôn giống nhau** |
| Cross-encoder (main treatment) | `cross-encoder/ms-marco-MiniLM-L6-v2` | **Bắt buộc** |
| Reranker thứ hai | `Qwen/Qwen3-Reranker-0.6B` | Optional model-comparison, đo riêng latency |
| Nemotron reranker | `nvidia/llama-nemotron-rerank-1b-v2` | Optional GPU/compatibility study |
| RAG answer demo, tiết kiệm GPU | `Qwen/Qwen2.5-1.5B-Instruct` | Không ảnh hưởng retrieval metrics |
| RAG answer demo thay thế | `google/gemma-3-1b-it` | Có thể cần chấp nhận license/access |
| RAG answer demo thay thế | `mistralai/Mistral-7B-Instruct-v0.3` | Nên dùng 4-bit trên GPU 16GB; rủi ro OOM |
| RAG answer demo thay thế | `nvidia/Llama-3.1-Nemotron-Nano-8B-v1` | Nên dùng 4-bit; license riêng, có thể nặng |

**Lưu ý về “open source”:** các model có trọng số tải về được **không nhất thiết cùng giấy phép open-source**. Qwen2.5-1.5B và MiniLM reranker có model card Apache-2.0; Gemma và Nemotron có điều khoản riêng. Xác minh license + quyền sử dụng trên trang model trước khi tải.

**Nền tảng:** Google Colab hoặc Kaggle Notebook, ưu tiên **T4 16 GB** cho MiniLM; RAM/GPU thực cấp có thể thay đổi theo phiên, vì vậy ghi `torch.cuda.get_device_name`, VRAM, CUDA, Python, `pip freeze`, commit dataset, model revision và thời điểm test. Bật Internet khi clone/download model. Không khẳng định đã benchmark trên T4 khi chưa thực chạy.

## 5. Tiền xử lý (fixed-size chunking)

### 5.1 Nguyên tắc

1. Load `QA.json`, lấy `uuid`, `question`, `type`, `subtask`, `answers[].source`.
2. Chỉ nhận câu hỏi có nguồn **100% `News-`**, ít nhất 1 gold article. Lưu `qid`, `question`, `gold_doc_ids`.
3. Load `News.json`, giữ nội dung gốc, chuẩn hóa `doc_id`, `title`, `date`, `text`; không copy `answers`, `explanation`.
4. Chuẩn hóa whitespace ở mức tối thiểu; **không** sửa số và mốc thời gian.
5. Chunk bằng **tokenizer của embedding model**: `chunk_tokens=256`, `overlap=32`; từ ngữ đã tokenized, không dùng `len(text.split())`.
6. Giữ mapping many-to-one `chunk_id -> original News doc_id`.
7. Lưu `processed/documents.jsonl`, `chunks.jsonl`, `questions.jsonl`, `audit.json`.
8. Chỉ build index khi mapping gold-source pass kiểm tra chất lượng; phát hiện duplicate doc IDs phải fail.

**Ablation phụ:** 128/256/512 tokens hoặc overlap 0/32/64, nhưng phải giữ reranker cố định và báo cáo thành thí nghiệm khác, không gộp vào main A/B.

### 5.2 Acceptance tests cho preprocessing

- `doc_id` duy nhất, tồn tại trong News source gốc.
- Mỗi chunk có đúng một `doc_id` thuộc parent.
- `min_mapped >= 98%` hoặc phải giải thích nguyên nhân và chỉnh preprocessing trước benchmark.
- Không có `QA.answer`/`QA.explanation` nằm trong corpus do nối dữ liệu QA.
- Với cùng tokenizer, chunk size, order và dataset revision, hash các tệp output giống nhau.

## 6. Định nghĩa thí nghiệm **công bằng**

### 6.1 Baseline A — Dense only

- Encode câu hỏi bằng BGE và FAISS exact search (cosine similarity vì embeddings đã normalized).
- Tìm trước **300 chunks**, lấy **30 distinct document IDs** theo chunk có điểm dense cao nhất cho mỗi article.
- Trả về thứ tự article dense-score; tính Recall@K, MRR@10.

### 6.2 Treatment B — Dense + CrossEncoder

- **Tái sử dụng y nguyên 30 distinct docs từ A** cho từng query.
- Với mỗi doc dùng **best dense-ranked chunk** làm đại diện để tạo cặp `(question, chunk_text)`.
- MiniLM CrossEncoder chấm 30 cặp; sort giảm dần; không thêm tài liệu nào ngoài candidate pool.
- Tính lại Recall@K/MRR@10 bằng cùng qrels.
- Reranker chỉ đổi **thứ tự**, không có quyền “phát hiện” tài liệu mới ngoài pool.

### 6.3 Giữ cố định

| Control | Giá trị đề xuất |
|---|---|
| Raw corpus & dataset SHA256 | Một snapshot, ghi hash |
| Embedding model | `BAAI/bge-base-en-v1.5` |
| Chunk size/overlap | 256/32 tokens |
| FAISS backend | `IndexFlatIP` |
| `top_chunk_candidates` | 300 |
| `candidate_docs` | 30 |
| Evaluation docs | Cùng qids, qrels |
| Max reranker input | 512 tokens |
| GPU/CPU + session | Cùng runtime; record GPU |
| Experiment repeats | **5 complete runs** (minimum) |
| Seed | 42 |
| Model warmup | Có; **ngoài thời gian đo** |
| Model loading/index building | **Không nằm trong per-query retrieval latency** |

Nếu số distinct docs dưới 30, log số lượng thực tế. Nếu `candidate_recall` thấp, giải thích rằng reranking không thể khắc phục lỗi *miss* từ first-stage retrieval.

### 6.4 Điều cần tránh

- ❌ Không rerank chỉ **top-5** rồi đánh giá Recall@5: nếu chỉ xáo trộn đúng 5 docs, recall@5 **không thể thay đổi**.
- ❌ Không đếm các chunk từ cùng article thành nhiều relevant documents.
- ❌ Không đổi encoder/chunk size/backend giữa A và B.
- ❌ Không so latency khi B trên GPU và A trên CPU khác máy.
- ❌ Không dùng answers/explanations để chọn chunk/test evidence.
- ❌ Không fine-tune trên test questions rồi báo cáo kết quả test.
- ❌ Không đánh đồng **MRR@10** với MRR không giới hạn.

## 7. Metrics và latency protocol

Giả sử `G(q)` là tập gold **article IDs**; `R_k(q)` là tập article IDs độc nhất trong top-k:

**Document-level Recall@K**

\[
\mathrm{Recall@K}=\frac{1}{|Q|}\sum_{q\in Q}\frac{|R_k(q)\cap G(q)|}{|G(q)|},\quad K\in\{1,3,5,10\}.
\]

**MRR@10**

\[
\mathrm{MRR@10}=\frac{1}{|Q|}\sum_{q\in Q} \frac{1}{\mathrm{rank}_{10}(q)},
\]

với reciprocal rank = 0 nếu không có gold doc trong top 10. Mỗi query có nhiều gold docs thì MRR xét **gold doc đầu tiên**.

**Latency, milliseconds/query, online retrieval only:**

- `dense_ms`: Query embedding + FAISS search + chunk→doc dedup.
- `rerank_only_ms`: CrossEncoder forward over 30 candidate doc representatives.
- `reranked_total_ms = dense_ms + rerank_only_ms`.
- `delta_ms = reranked_total_ms - dense_ms = rerank_only_ms`.
- Synchronize CUDA trước/sau GPU timer; dùng `time.perf_counter_ns`.
- Report **median across five run-level statistics**, IQR (Q1–Q3), per-query p95; không chỉ báo một số “best run”.
- Lưu **raw per-query** (query ID, gold IDs, ranked IDs, times) của **từng run** để red-team chạy lại.
- Nếu muốn tăng độ vững kết luận, tính **paired bootstrap 95% CI** cho delta Recall@5/MRR@10 trên cùng qids (optional).

> Timing này **không bao gồm tải model, embedding/index tài liệu offline, network hosting, hay LLM generation**. Với RQ retrieval latency, định nghĩa này phù hợp; nếu thêm startup latency thì đưa thành bảng phụ với phép đo riêng.

## 8. Kịch bản thực nghiệm

| ID | Điều kiện | Primary RQ? | Ghi chú |
|---|---|---|---|
| **E0** | BGE dense retrieval only | **Có (baseline)** | Nền so sánh |
| **E1** | E0 + MiniLM CrossEncoder | **Có (treatment)** | Chỉ thêm reranker |
| E2 | E0 + Qwen3-Reranker-0.6B | Không, phân tích phụ | Không cộng chung với E1 |
| E3 | E0 + Nemotron reranker | Không, phân tích phụ | Kiểm tra đủ VRAM |
| E4 | E0/E1 với chunk 128 vs 256 vs 512 | Không, ablation phụ | Giữ những yếu tố khác |
| E5 | E0 + **fine-tuned** CrossEncoder | Không, follow-up | Dùng train/val/test source-disjoint |

**Không cần fine-tune generator để trả lời RQ.** Nếu thời gian hạn chế, hoàn tất E0/E1 và logging trước. Một demo sinh câu trả lời bằng Qwen là đủ cho phần giới thiệu RAG; **không dùng điểm câu trả lời LLM làm evidence** cho tăng Recall.

## 9. Fine-tuning — có thể làm nhưng sau khi baseline hoàn chỉnh

### 9.1 Vì sao fine-tune reranker thay vì LLM trước?

RQ đo retrieval. Fine-tune Qwen/Gemma/Mistral answer-generator sẽ thay đổi **generation**, không trực tiếp trả lời câu hỏi về Recall@5/MRR@10. Model phù hợp nhất để fine-tune theo mục tiêu là **cross-encoder reranker**.

### 9.2 Dữ liệu training

- **Split theo nhóm source article (source-disjoint)** để câu hỏi có cùng gold article không xuất hiện ở cả train/test. Nếu một câu có nhiều source IDs thì chúng thuộc cùng nhóm liên kết.
- `positive = (question, passage thuộc đúng gold News doc)`; chọn top-matched chunk trong parent article bằng **dense model** trên **train split**; ghi đây là **weak supervision**, không mặc định mọi chunk của gold article đều chứa answer.
- `hard negative = (question, top dense non-gold article chunk)`; cần review mẫu vì non-gold có thể là false negative.
- `easy negative`: bài báo khác công ty/chủ đề để cân bằng.
- Dataset của CrossEncoder BCE: `{"text1": ..., "text2": ..., "label": 1.0/0.0}` hoặc tên columns tương thích theo docs; huấn luyện 1–3 epoch; learning rate khởi điểm `2e-5`; batch 8–16.
- Huấn luyện `CrossEncoderTrainer` + `BinaryCrossEntropyLoss` (Sentence Transformers) hoặc PEFT/LoRA khi dùng reranker LLM lớn.
- Dùng validation chọn model; test duy nhất để báo cáo. So **untrained vs fine-tuned reranker** trên cùng candidate docs là nghiên cứu mở rộng E5, tách khỏi E0/E1.

**Fine-tune generator nếu cần demo nâng cao:** Qwen2.5-1.5B bằng LoRA/QLoRA trên `train` `(question + retrieved news context) -> answer`, tuyệt đối không dùng test. Gemma/Mistral/Nemotron đều có khả năng adapter-finetune tùy architecture/license/hardware, nhưng không cần cho tiêu chí điểm chính.

## 10. Codebase đề xuất và chức năng từng file

```text
financial-news-rag-c4/
├── plan_v1.md                       # tài liệu này
├── README.md                        # English, one-command setup
├── REPORT.md                        # English, <= 3 pages, create after runs
├── TALK.md                          # link recorded talk <=8 min
├── AI-LOG.md                        # thực tế Changed/Rejected entries
├── SELF_ASSESSMENT_REPORT.md        # English, evidence per criterion
├── slides.pdf
├── requirements.txt
├── requirements_generation.txt
├── src/
│   ├── preprocess.py                # QA/News parse, validate, chunk
│   ├── build_index.py               # BGE encode → FAISS
│   ├── build_sqlite.py              # documents/chunks/questions/qrels DB
│   ├── metrics.py                   # pure document-level metrics
│   ├── measure.py                   # 5 A/B runs, metrics, per-query logs
│   └── rag_demo.py                  # optional Qwen/Gemma/Mistral/Nemotron QA
├── tests/test_preprocess.py
├── processed/                        # generated (hash/audit)
├── indexes/                          # generated FAISS + SQLite
└── results/                          # each run raw + summary, COMMIT to Git
```

**Plan v1 starter code có sẵn:** `src/preprocess.py`, `build_index.py`, `build_sqlite.py`, `measure.py`, `rag_demo.py`, tests. Tập dữ liệu và checkpoints **không đóng gói vào ZIP** để tránh kích thước và bản quyền; README ghi cách download chính xác.

## 11. Hướng dẫn chạy trên Colab / Kaggle

### 11.1 Setup

Trong Colab: Runtime → Change runtime type → **T4 GPU** (nếu có). Trong Kaggle: chọn GPU accelerator và bật Internet để clone/download models.

```bash
!git clone https://github.com/lijunfeng99/FinTMMBench.git
# Upload/upload starter project zip rồi giải nén (hoặc git clone repo của nhóm).
%cd financial-news-rag-c4
!pip install -r requirements.txt
!python -m unittest discover -s tests -v
```

Nên ghi dataset revision:

```bash
!git -C FinTMMBench rev-parse HEAD
!python -V
!pip freeze > results/requirements_freeze.txt
!nvidia-smi
```

**Chú ý working directory:** `FinTMMBench` cần nằm trong project root hoặc truyền `--repo /path/to/FinTMMBench` vào preprocess. Ví dụ clone trước rồi copy/symlink vào project hoặc dùng absolute path.

### 11.2 Inspect & preprocess

```bash
!python -m src.preprocess \
  --repo /content/FinTMMBench \
  --out processed \
  --encoder BAAI/bge-base-en-v1.5 \
  --chunk-tokens 256 \
  --overlap 32 \
  --min-mapped 0.98

!cat processed/audit.json
```

Kaggle: thay `/content/FinTMMBench` bằng đường dẫn repo trên Kaggle. Nếu `audit.json` báo không map được ID, **dừng và sửa parser News**. Không hạ `--min-mapped` để che lỗi dữ liệu.

### 11.3 Build DB / index (offline)

```bash
!python -m src.build_sqlite --processed processed --out indexes/metadata.sqlite

!python -m src.build_index \
  --processed processed \
  --out indexes \
  --encoder BAAI/bge-base-en-v1.5
```

### 11.4 One-command measurement (after setup)

```bash
!python -m src.measure \
  --processed processed \
  --index-dir indexes \
  --out results \
  --runs 5 \
  --questions 0 \
  --search-chunks 300 \
  --candidate-docs 30 \
  --encoder BAAI/bge-base-en-v1.5 \
  --reranker cross-encoder/ms-marco-MiniLM-L6-v2
```

**Files sinh ra:**
- `results/per_query.jsonl`: every run × every query × gold/rank/latency.
- `results/runs.csv`: 5 dòng summary từng run.
- `results/summary.json`: median, Q1, Q3, delta vs baseline, machine/config.

Để thử nhanh tránh mất thời gian trước khi run chính, dùng `--questions 20`; run nghiên cứu báo cáo phải dùng full eligible questions hoặc giải thích rõ sampling/representativeness.

### 11.5 Optional RAG generation demo

```bash
!pip install -r requirements_generation.txt
!python -m src.rag_demo \
  --question "Is there any positive news about CDW Corporation?" \
  --model qwen \
  --candidate-docs 30
```

Các model khác: `--model gemma`, `--model mistral --four-bit`, `--model nemotron --four-bit`. Đây là **optional**; tài nguyên và quyền tải model phải được kiểm tra trước. Không chạy generator trong script `measure.py` vì sẽ làm sai latency retrieval.

## 12. Checklist test/reproducibility

- [ ] Đọc bản gốc `data/News.json`; xác nhận record keys/ID.
- [ ] Mapping QA→News >=98%, báo số coverage chính xác; không có missing ID lặng lẽ.
- [ ] Kiểm tra 20 mẫu `(question, gold IDs, title/body)`.
- [ ] Unit tests: news-only filtering, multi-gold metrics, chunk parent mapping.
- [ ] Cùng dataset revision, embedding model, FAISS index và docs candidate pool ở A/B.
- [ ] Warmup models, cùng GPU, kiểm soát network model downloading ngoài timer.
- [ ] Chạy đủ **>=5 repeats** trên full test query set, giữ raw query-level logs.
- [ ] Báo **median + IQR** của recall/MRR/latency, nêu n queries, n articles, n chunks.
- [ ] Báo thêm `candidate_recall` để giải thích giới hạn reranker.
- [ ] Đối chiếu thủ công 10 errors của reranker: improvement/regression.
- [ ] README.md fresh-clone-to-measure reproducible.
- [ ] Source/versions/model license được ghi trong REPORT.md kèm ngày truy cập.
- [ ] REPORT.md + slides số liệu **chỉ lấy từ `results/`**, không dùng ví dụ giả lập.
- [ ] AI-LOG.md có ít nhất một lỗi assistant bị phát hiện và cách sửa thực tế.
- [ ] Kết luận cả **trường hợp không nên bật reranker** (ví dụ p95 latency quá cao).

## 13. Kế hoạch công việc đến hạn nộp

Theo rubric PDF của môn, hạn hand-in **Thursday, 2026-12-17 lúc 22:00**.

| Ngày (VN) | Công việc | Deliverable / Done criteria |
|---|---|---|
| **08/12** | Audit QA & News schema; tạo skeleton | `audit.json` có coverage, xác nhận News IDs |
| **09/12** | Preprocessing/chunking + unit tests | `documents/chunks/questions.jsonl`, kiểm tra hash |
| **10/12** | SQLite + BGE + FAISS dense baseline | FAISS index, E0 chạy đúng |
| **11/12** | CrossEncoder + exact doc dedup | E1 chạy đúng, pooled candidates identical |
| **12/12** | 5 full benchmark passes | `results/per_query.jsonl`, `runs.csv`, `summary.json` |
| **13/12** | Error analysis, thống kê & plots | tables/chart so baseline/rerank, cost ms |
| **14/12** | REPORT.md, README, citations, AI-LOG | Báo cáo <=3 trang English |
| **15/12** | Optional Qwen demo, slide & recorded talk | slides.pdf; video <=8 phút |
| **16/12** | Clean clone rerun + red-team simulation | One-command test pass, logs match |
| **17/12** | Zip, self-assessment, submit trước **22:00** | GitHub public, zip bao gồm `.git` |

**Ưu tiên nếu thiếu thời gian:** bỏ E2/E3/fine-tuning/generator demo; không bỏ E0/E1, 5 runs, raw logs hay README.

## 14. Nội dung báo cáo và presentation

### REPORT.md (English, **max 3 pages**)

1. First line: link đến GitHub repository nhóm.
2. Research question; scope news-only; hypothesis.
3. Dataset and qrel construction (eligible count, ID mapping, exclusion).
4. Exact environment versions/hardware and fixed controls.
5. E0 vs E1 table: Recall@1/3/5/10, MRR@10, **latency p50/p95 ms**, median/IQR, delta.
6. Error cases: wins, regressions, candidate recall ceiling.
7. Recommendation: khi nên và không nên dùng reranker.
8. Limitations: weak evidence labels, news-only, GPU variance, top-doc representative chunk, generated QA biases.
9. Sources with access dates and commits.

### Slide/talk outline (8-minute recording)

| Slide | Nội dung | Phút |
|---|---|---:|
| 1 | RQ và headline result (điền sau benchmark) | 0:45 |
| 2 | News-only FinTMMBench, gold IDs | 0:55 |
| 3 | Baseline vs reranking architecture | 1:00 |
| 4 | Repro command + screen/log evidence | 1:10 |
| 5 | Recall@K/MRR@10 deltas | 1:10 |
| 6 | Latency p50/p95, trade-off | 1:10 |
| 7 | Failure cases + limitation | 1:10 |
| 8 | Conclusion / when not to use | 0:40 |

### Submission / rubric checklist

Rubric yêu cầu:
- Public GitHub repo + **ZIP bao gồm `.git`**;
- `README.md`, measure command + raw output trong `results/`;
- `REPORT.md` max 3 pages, `slides.pdf`, `TALK.md` ghi link video <=8 phút;
- `AI-LOG.md`, `SELF_ASSESSMENT_REPORT.md`;
- README, REPORT, slides, SELF_ASSESSMENT **viết tiếng Anh**;
- 5 lần đo, median + spread; mọi số trên slide có raw log chứng minh;
- Ngày cập nhật model/library phải tra official docs và ghi ngày;
- Review / red-team issue theo lịch Classroom.

Điểm rubric: question/baseline 15; repeatable measurement 30; findings/recommendation 20; talk 15; sources/facts 10; AI-LOG 10.

> Seminar deadline khác với **vote deadline**. Trường hợp muốn tham gia lượt vote cuối, rubric ghi last vote **Sunday, 2026-12-13**. Nộp sau mốc này nhưng trước 17/12 vẫn được chấm bài seminar theo rubric.

## 15. Phân chia việc cho nhóm (nếu có 2–3 người)

| Vai trò | Task | Definition of done |
|---|---|---|
| Member A — Data Engineer | Inspect News, QA mapping, chunking, SQLite | Audit clean, >=98% mapping, tests pass |
| Member B — ML/IR Engineer | BGE FAISS, reranker, metric correctness | Same candidates; document-level scores; 5 raw runs |
| Member C — Research/DevEx | version citations, report, slides, one-command | Clean clone reruns, English report, screen recording |
| Cả nhóm | Kiểm tra số liệu, red-team rehearsal, AI-LOG | Mọi claim có source/log |

## 16. Rủi ro và phương án giảm thiểu

| Rủi ro | Phương án |
|---|---|
| GitHub `News.json` thiếu/khác ID format dự đoán | `audit.json` + fail-fast; fix adapter trước benchmark |
| Có ít QA news-only hoặc gold coverage thấp | Báo exact eligible N; xin điều chỉnh RQ hoặc giải thích hạn chế, không giả tạo nhãn |
| Nhiều câu hỏi news yes/no với label không đầy đủ | Report dataset annotation limitations, manual validation sample |
| Reranker không cải thiện Recall@5 | Vẫn là kết quả hợp lệ; xem candidate coverage, chunk đại diện, tăng C trong **separate ablation** |
| Reranker quá chậm trên T4 | Giữ MiniLM làm E1; thử 10/20/30 candidate count như additional ablation |
| OOM với 7B/8B generator | Dùng Qwen 1.5B; generator không thuộc primary evaluation |
| Kaggle/Colab phiên bị đổi hardware | Lưu model/cache trên Drive/Kaggle output; record machine, chạy các arm trong **cùng một** session |
| Kết quả không tái lập do phiên bản library | `pip freeze`, dataset git commit, model revisions, fixed seed, raw logs |
| False negative khi fine-tune | Review hard negatives, không dùng test trong training |
| Gần hạn nộp | Prioritize E0/E1 + metric + logs + report, không ôm E2–E5 |

## 17. Sources & provenance (accessed 2026-12-08)

**Rubric, tài liệu do người dùng cung cấp:**
- `SEMINAR — brief and rubric (23KTPM1)(3).pdf`: topic C4 page 3; experimental/reproducibility rules page 4; submission page 5; red-team page 6; detailed scoring pages 6–8; deadline page 1.

**Primary dataset:**
- https://github.com/lijunfeng99/FinTMMBench — structure, counts, QA data sourcing.
- https://github.com/lijunfeng99/FinTMMBench/blob/main/QA.json — raw QA record first fields; `uuid`, `question`, `answers[].source`.
- https://github.com/lijunfeng99/FinTMMBench/blob/main/data/News.json — article corpus; **actual field-level schema pending local inspection**.
- https://doi.org/10.1145/3746027.3755723 — related FinTMMBench paper.

**Official technology/model documentation:**
- https://www.sbert.net/examples/sentence_transformer/applications/retrieve_rerank/README.html
- https://www.sbert.net/docs/cross_encoder/training_overview.html
- https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2
- https://huggingface.co/Qwen/Qwen3-Reranker-0.6B
- https://huggingface.co/nvidia/llama-nemotron-rerank-1b-v2
- https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct
- https://huggingface.co/google/gemma-3-1b-it
- https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3
- https://huggingface.co/nvidia/Llama-3.1-Nemotron-Nano-8B-v1
- https://github.com/facebookresearch/faiss

**Open issues to resolve in v2:**
1. Exact News JSON field mapping and measured qrel coverage (requires actual clone on internet-enabled Colab/Kaggle).
2. Eligible question count; distribution by `qa_type`.
3. Runtime package versions/hardware/Git SHA and official model commit pinning.
4. Five-run empirical results; whether rerank improves metrics in this dataset.
5. Whether to add separate fine-tuned reranker experiment after the main seminar deliverable is reproducible.

---

**Decision:** Ship **E0 vs E1 with FAISS + SQLite, 256-token chunks, 30-doc candidate pool, five runs** before any finetuning or multimodal expansion.
