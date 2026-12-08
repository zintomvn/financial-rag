# Model List — Chunking and Reranking for RAG (C4)

**Dataset:** [FinTMMBench / FinTiMMBench](https://github.com/lijunfeng99/FinTMMBench)  
**Course:** CSC13114 — 23KTPM1  
**Target environment:** Kaggle or Google Colab, single GPU (assume NVIDIA T4, 16 GB VRAM for planning).  
**Source review date:** 2026-12-08.  
**Status:** Model shortlist and proposed experiment; no training, latency or accuracy measurements have been performed.

## 1. Research objective

> Does adding a cross-encoder reranker or a reranker model to a fixed-size chunked dense retrieval pipeline improve document-level Recall@5 and MRR@10 for financial news question answering, and what additional retrieval latency does it introduce in milliseconds?

Main metrics: document-level Recall@1, Recall@3, Recall@5, Recall@10, MRR@10, retrieval latency (ms). Also report untruncated MRR over the returned list if required, clearly distinguishing it from MRR@10.

The seminar brief (pp. 3–4, 6–8) identifies C4 as **Chunking and reranking for RAG** and requires an isolated change, reproducible measurements, at least five runs (or an explicit justification), median and spread, raw logs, and official sources for tool facts. The proposed primary change is adding a reranker; chunking and embedding remain fixed.

## 2. Recommended shortlist

| Priority | Component | Hugging Face model ID | Why select it? |
|---|---|---|---|
| 1 | Dense retriever | `Qwen/Qwen3-Embedding-0.6B` | Small dedicated retrieval model; pairs naturally with Qwen reranker |
| 1 | Fast cross-encoder | `cross-encoder/ms-marco-MiniLM-L6-v2` | Smallest shortlisted reranker; convenient for training and latency experiments |
| 1 | Primary reranker | `Qwen/Qwen3-Reranker-0.6B` | Dedicated instruction-aware reranking model; suitable research comparison |
| 2 | Conventional cross-encoder | `BAAI/bge-reranker-base` | Alternative encoder-only architecture; straightforward supervised fine-tuning |
| 2 | Generator (optional) | `Qwen/Qwen2.5-1.5B-Instruct` | Small instruction model for an end-to-end RAG demo |

**Recommended minimal experiment:** one frozen Qwen3 embedding model, one MiniLM reranker, and optionally a fine-tuned version of that same MiniLM checkpoint. If resources permit, add Qwen3-Reranker as a separate comparison. Do not train all shortlisted models for this seminar.

## 3. Embedding models (dense retrieval)

Embedding models encode the query and each chunk separately. Document vectors are computed offline; the query vector is computed online. Fine-tuning changes the embedding space, so all stored vectors must be rebuilt if the embedding model changes. Keep the embedding model frozen in the primary experiment.

| ID / official model card | Parameters (approx.) | Embedding dimension | Fine-tuning method | Suggested starting GPU budget (inference / training) | License / notes |
|---|---:|---:|---|---|---|
| [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) | 33M | 384 | Full fine-tuning, contrastive loss | 1–2 / 2–6 GB | MIT; English; economical alternative |
| [Qwen/Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) | 0.6B | 1024 (reducible) | Contrastive learning; LoRA or small-batch full training | 2–5 / 6–14 GB (LoRA) | Apache-2.0; recommended frozen retriever |
| [google/embeddinggemma-300m](https://huggingface.co/google/embeddinggemma-300m) | ~300M | 768 (reducible) | Sentence Transformers contrastive training | 2–4 / 5–12 GB | Gemma terms; HF access approval/acceptance required; official notebook |
| [nvidia/llama-nemotron-embed-1b-v2](https://huggingface.co/nvidia/llama-nemotron-embed-1b-v2) | 1B | 2048 (smaller options available) | NVIDIA NeMo recipe; adapter training subject to compatibility | 3–6 / 8–16+ GB (adapter experiment) | NVIDIA Open Model License; see Llama 3.2 terms; custom model code |

**Training input:** `(query, positive_chunk, negative_chunk)` or `(query, positive_chunk)` with in-batch negatives. Use MultipleNegativesRankingLoss or an equivalent contrastive objective; avoid treating other known relevant documents as negatives. For Qwen and Gemma, preserve their recommended query/document formatting and pooling. For Nemotron, follow the official implementation and training recipe, rather than assuming every generic trainer is compatible.

Official references: [Sentence Transformers training](https://sbert.net/docs/sentence_transformer/training_overview.html), [Qwen embedding series](https://qwenlm.github.io/blog/qwen3-embedding/), [Google EmbeddingGemma 300M fine-tuning notebook/guide](https://ai.google.dev/gemma/docs/embeddinggemma/fine-tuning-embeddinggemma-with-sentence-transformers?hl=vi), [NVIDIA text embedding training](https://docs.nvidia.com/nemotron/nightly/nemotron/embed/text.html), [FlagEmbedding training](https://github.com/FlagOpen/FlagEmbedding/tree/master/examples/finetune/embedder).

## 4. Reranker models — primary focus

Unlike a bi-encoder, a cross-encoder processes the query and candidate text together to score relevance. Decoder-based relevance models perform the same pipeline role, but their scoring and training implementations may differ from encoder-only classifiers.

| ID / official model card | Parameters (approx.) | Architecture / scoring | Fine-tuning method | Suggested starting GPU budget (inference / training) | Priority |
|---|---:|---|---|---|---|
| [cross-encoder/ms-marco-MiniLM-L6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2) | 22.7M | Encoder-only; scalar score | Full fine-tuning using BCE or ranking loss | 1–2 / 2–5 GB | Highest for low-resource experiment |
| [BAAI/bge-reranker-base](https://huggingface.co/BAAI/bge-reranker-base) | ~0.3B | XLM-R encoder; scalar logit | Full fine-tuning or LoRA; BCE/group ranking | 2–4 / 6–12 GB | High |
| [Qwen/Qwen3-Reranker-0.6B](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B) | 0.6B | Decoder-based; yes/no relevance logits | LoRA on causal model with relevance/ranking objective | 2–5 / 6–14 GB | Highest Qwen option |
| [nvidia/llama-nemotron-rerank-1b-v2](https://huggingface.co/nvidia/llama-nemotron-rerank-1b-v2) | 1B | Bidirectional attention; cross-encoder | Official NeMo reranker training; adapter approach if supported | 3–6 / 8–16+ GB (adapter experiment) | Medium; more setup |
| [BAAI/bge-reranker-v2-gemma](https://huggingface.co/BAAI/bge-reranker-v2-gemma) | ~3B (HF rounded) | Gemma-based decoder reranker | FlagEmbedding decoder-only recipe / LoRA | 6–9 FP16 or lower quantized / 10–16+ GB (QLoRA experiment) | Optional; resource-heavy |

Licenses: MiniLM Apache-2.0; BGE base MIT; Qwen Apache-2.0; Nemotron rerank card currently states OpenMDW-1.1 and refers to Llama 3.2 terms; BGE Gemma card metadata states Apache-2.0 (also review upstream Gemma terms before redistribution). Do not assume all downloadable weights use the same license.

### Why these models?

- **MiniLM:** practical initial fine-tune on labeled relevance pairs; smallest checkpoint, useful for comparing extra latency.
- **Qwen3-Reranker:** a direct match for the desired Qwen family. Its official scoring compares `yes` and `no` token logits using its documented prompt. Do not replace this with an untrained generic classification head. The model card includes inference examples; LoRA relevance training is a proposed adaptation, not an experimentally validated recipe here.
- **BGE base:** a standard alternative for evaluating the quality/latency trade-off of a larger cross-encoder.
- **Nemotron:** official text reranking training recipe exists, but a full vendor pipeline may need more hardware than a free notebook. Treat single-T4 fine-tuning as conditional, not guaranteed.
- **BGE Gemma:** relevant if comparing a decoder-based Gemma reranker; it is not the same as Gemma's general-purpose chat model.

Training references: [Sentence Transformers CrossEncoder training](https://sbert.net/docs/cross_encoder/training_overview.html), [FlagEmbedding reranker training](https://github.com/FlagOpen/FlagEmbedding/blob/master/examples/finetune/reranker/README.md), [NVIDIA text reranker fine-tuning](https://docs.nvidia.com/nemotron/nightly/nemotron/rerank/text.html), [NVIDIA model-specific training](https://docs.nvidia.com/nemo/automodel/model-coverage/reranking-models/nvidia/llama-nemotron-rerank-1b-v2).

## 5. LLM generators (optional RAG demonstration)

These models generate answers from retrieved chunks. They are not substitutes for trained embedding/reranking checkpoints. Supervised fine-tuning (SFT) with LoRA/QLoRA can improve answer formatting or domain-specific QA, but cannot directly improve retrieval-only metrics in the proposed architecture. Keep the generator identical across experiment arms, and exclude it from retrieval latency.

| ID / official model card | Parameters (approx.) | Fine-tuning | Suggested starting GPU budget (inference / training) | License / suitability |
|---|---:|---|---|---|---|
| [Qwen/Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) | 1.5B | SFT + LoRA/QLoRA | 3–6 / 5–10 GB | Apache-2.0; easiest recommended generator |
| [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) | 1.7B | SFT + LoRA/QLoRA | 4–7 / 6–12 GB | Apache-2.0; use non-thinking mode for concise QA |
| [google/gemma-3-1b-it](https://huggingface.co/google/gemma-3-1b-it) | 1B | SFT + LoRA/QLoRA | 2–5 / 5–10 GB | Gemma terms; gated weights |
| [nvidia/Llama-3.1-Nemotron-Nano-4B-v1.1](https://huggingface.co/nvidia/Llama-3.1-Nemotron-Nano-4B-v1.1) | 4B | SFT + LoRA/QLoRA (verify backend) | 4–8 (4-bit) / 8–16+ GB | NVIDIA Open Model License; see Llama 3.1 terms; optional |
| [mistralai/Mistral-7B-Instruct-v0.3](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3) | 7B | SFT + QLoRA | 5–9 (4-bit) / 10–16+ GB | Apache-2.0; train separately, use short context |
| [mistralai/Ministral-3-3B-Instruct-2512](https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512) | 3B class | SFT + adapter training, conditional on checkpoint/backend | Hardware dependent; prefer BF16/FP16-compatible checkpoint and validate first | Apache-2.0; vision-capable; published checkpoint uses FP8; not a first choice on T4 |

Training references: [Hugging Face TRL SFTTrainer](https://huggingface.co/docs/trl/sft_trainer), [TRL PEFT integration](https://huggingface.co/docs/trl/main/peft_integration), [PEFT quantization / QLoRA](https://huggingface.co/docs/peft/developer_guides/quantization).

**Hardware notes for all tables:** budgets above are rough engineering planning ranges for short sequences, small batches, one active model and a compatible implementation; they are not measured peak VRAM or vendor guarantees. `16+` means a T4 may run out of memory. FP16 is the default suggestion on T4, not native BF16. For larger models use gradient checkpointing, gradient accumulation, 4-bit base weights where supported, and train components separately. Account for activations, optimizer states, KV cache, CUDA overhead, and vector storage. GPU availability, internet access and session limits vary by notebook/account; persistence requires saving checkpoints and index files. Do not treat two T4 GPUs as a single 32 GB GPU without an explicit parallelism strategy. Local notebook inference is possible without a paid model API; it is not guaranteed persistent production hosting.

## 6. FinTMMBench: dataset adaptation

The [official README](https://github.com/lijunfeng99/FinTMMBench) describes 5,676 QA pairs across 100 NASDAQ-100 companies, including 3,133 news articles plus tables, stock prices and charts. It identifies [QA.json](https://github.com/lijunfeng99/FinTMMBench/blob/main/QA.json) as containing QA pairs and evidence references, and [data/News.json](https://github.com/lijunfeng99/FinTMMBench/blob/main/data/News.json) as Reuters news with metadata.

Use **news-only retrieval**, not all 5,676 multimodal questions. Retain questions whose required evidence is fully supported by news and whose source references map to real article IDs. Exclude mixed-modality questions, unresolved references and ambiguous gold labels; report exclusion counts. The exact raw JSON schema, evidence mapping and eligible question count were not verified here (GitHub did not render the large QA file). Inspect downloaded JSON before implementing any field mapping; names below are your proposed normalized schema, not asserted upstream keys.

### Suggested normalized records

```json
{"doc_id":"news_001","title":"Example headline","date":"2024-01-01","text":"Example article text","source":"Reuters"}
{"query_id":"q_001","question":"Example question?","gold_doc_ids":["news_001"],"answer":"Example answer"}
{"chunk_id":"news_001:0000","doc_id":"news_001","text":"Example chunk","start_token":0,"end_token":256}
```

These records are synthetic schema illustrations, not actual dataset samples.

### Preprocessing and training preparation

1. Load the two JSON files, inspect schema, normalize Unicode and whitespace, preserve numbers, currencies, percentages, tickers, dates and article IDs. Do not remove stop words or apply aggressive stemming to model inputs.
2. Deduplicate identical articles carefully; map all referenced IDs to a canonical ID if deduplication is used. Record data and file hashes.
3. Create fixed chunks of **256 tokens, overlap 32, stride 224** using one pinned tokenizer (e.g. Qwen3 embedding tokenizer). Keep title/date treatment identical in all arms. Ensure pairs fit each reranker's token budget, including query and prompt; log truncation. Do not vary chunk size in the main study.
4. Split eligible labeled questions into train/dev/test (suggested 70/15/15, seed 42). Group by connected components of shared gold document IDs and near-duplicate questions, where feasible, so gold articles do not cross supervised splits. Report actual split sizes and any giant group constraints. A fixed full corpus may be indexed for realistic retrieval; use training queries only for mining and never use dev/test gold for training. A stricter document-disjoint corpus protocol may be a separate experiment.
5. For each train query, retrieve candidates using the frozen dense model. Pick evidence-supporting positive chunks from gold articles, and hard negatives from non-gold articles with similar dates/tickers/topics. Gold document membership does not imply every chunk is relevant; use evidence annotations if present or validate weak labels manually. Avoid labeling potentially relevant unjudged passages as negatives without review.
6. Tune hyperparameters on dev only, lock all settings, and evaluate on held-out test once per final checkpoint; repeat inference for latency measurements, not training on test.

Example proposed reranker training schema:

```json
{"query":"Example financial question","positive":"Supporting passage","negatives":["Related but non-supporting passage","Different event for same company"]}
```

For MiniLM/BGE classifier training, flatten into `(query, chunk, label)` with labels 1/0. For Qwen3 reranker, preserve its relevance prompt and train the yes/no scoring objective or a compatible group-ranking loss. For generator SFT, use `(question, verified_context, answer)` from train only; optionally add source IDs as citations.

## 7. Recommended storage and architecture

Use **Qdrant** as a local vector database (Python client local mode for notebook) and **SQLite** as a conventional text database. No separate cloud service is necessary for the primary experiment.

```text
News.json -> normalization -> fixed token chunks
                            |-> SQLite: documents + chunks + QA metadata
                            |-> embedding model -> Qdrant: vector + chunk_id + doc_id

Question -> query embedding -> Qdrant top 50 chunks -> SQLite bulk text lookup
                               |-> A: dense order -> dedup by doc_id -> top 10 docs
                               |-> B: reranker score -> dedup by doc_id -> top 10 docs
                               |-> optional generator (not timed in retrieval)
```

Store Qdrant point IDs as integers or UUIDs and keep string `chunk_id` in payload. Store raw text and metadata in SQLite using `documents(doc_id PRIMARY KEY, title, date, text)` and `chunks(chunk_id PRIMARY KEY, doc_id REFERENCES documents, text, start_token, end_token)`. Suggested cosine distance with normalized vectors, one collection per embedding checkpoint, and exact search for the small corpus if practical; otherwise pin index/search parameters. Both A and B must fetch the same candidate texts (even if A does not need them for scoring) to isolate reranker cost. Report the chosen database mode and do not extrapolate its latency to a deployed server.

Source: [Qdrant local quickstart](https://qdrant.tech/documentation/quickstart/).

## 8. Experiment matrix

| Run | Embedding (same frozen checkpoint) | Reranker | Purpose |
|---|---|---|---|
| A | Qwen3-Embedding-0.6B | None | Primary dense baseline |
| B | Qwen3-Embedding-0.6B | MiniLM-L6-v2 (pretrained) | Effect of adding a cross-encoder |
| C | Qwen3-Embedding-0.6B | MiniLM-L6-v2 (fine-tuned on train) | Incremental effect of domain tuning (compare B vs C) |
| D (optional) | Qwen3-Embedding-0.6B | Qwen3-Reranker-0.6B (pretrained) | Alternative reranker (compare A vs D) |
| E (optional) | Qwen3-Embedding-0.6B | Qwen3-Reranker-0.6B (fine-tuned) | Domain tuning for decoder-based model (compare D vs E) |

Choose A/B as the primary comparison before evaluating test. A/C also answers whether adding the tuned reranker helps; B/C isolates the effect of fine-tuning the same checkpoint. Keep corpus, candidate count, tokenizer/chunks, query list, index, hardware, retrieval settings, precision policy and timing boundaries fixed. Use model-specific correct prompts and keep them fixed within each model. If changing the embedding model in an additional experiment, rebuild the index and compare baseline/with-reranker separately within that embedding family.

### Proposed initial settings (tune on dev, not test)

```yaml
seed: 42
embedding_model: Qwen/Qwen3-Embedding-0.6B
embedding_dimension: 1024
reranker_primary: cross-encoder/ms-marco-MiniLM-L6-v2
reranker_optional: Qwen/Qwen3-Reranker-0.6B
generator_optional: Qwen/Qwen2.5-1.5B-Instruct
chunk_size_tokens: 256
chunk_overlap_tokens: 32
candidate_k_chunks: 50
return_k_documents: 10
reranker_pair_max_tokens: 512
reranker_batch_size: 8
training_epochs: 2
minilm_train_batch_size: 8
minilm_learning_rate: 2.0e-5
lora_rank: 16
lora_alpha: 32
lora_learning_rate: 1.0e-4
precision_on_t4: fp16
measurement_repeats: 5
```

These are proposed starting hyperparameters, not model-card defaults or established optima. Adjust batch size after checking peak memory; record the final configuration. LoRA settings are for optional adapter experiments, not MiniLM full fine-tuning. Validate prompt length and any required tokenizer behavior per checkpoint. Save adapters/checkpoints and immutable revision identifiers.

## 9. Evaluation protocol

For each query q with nonempty gold document set G(q), convert ranked chunks to unique document IDs in order of their best-scoring chunk (equivalent to maximum chunk score per document). Use deterministic tie-breaking. Never count duplicate chunks as separate relevant documents. If fewer than K unique documents are retrieved, leave the list short and count missing relevant documents as misses. Both arms use the identical original candidate pool; reranking cannot recover gold documents absent from that pool.

- Recall@K(q) = |top K unique predicted docs intersect G(q)| / |G(q)|. Macro-average over test queries, for K = 1, 3, 5, 10. With multiple gold documents, this differs from Hit@K.
- MRR@10 = mean reciprocal rank of the first relevant document in the top 10, or zero if absent. If reporting MRR without cutoff, specify the complete returned list and use the same definition without truncation.
- Candidate recall: proportion of gold documents present anywhere among the initial 50 chunks after mapping to document IDs. This is an upper bound on reranked document recall for that candidate pool.
- Retrieval latency (ms) = time from question entering retrieval until final document ranking is ready. Includes query tokenization/embedding, vector search, SQLite lookup, reranker tokenization/inference if used, and deduplication/sorting. Excludes index construction, model download/loading, training and answer generation.
- Additional latency = per-query latency(B) − latency(A) on matched queries, summarized across runs; report median and spread of paired deltas and absolute A/B latencies. Also report mean and p95 latency, and reranker-only time separately.

Use `time.perf_counter()` with GPU synchronization at timing boundaries (and before stopping the timer) to avoid measuring only asynchronous launch overhead. Warm up both paths equally, alternate A/B execution order, disable result caching, use the same query order, batch size policy and local load. Save raw per-query timings and predictions for each of at least five runs; summarize run medians and min/max or IQR. Report retrieval quality in proportions or percentages and gains in percentage points, not invented benchmark values.

| Metric | A: dense | B: + MiniLM | C: + tuned MiniLM | B − A |
|---|---|---|---|---|
| Recall@1 | TBD | TBD | TBD | TBD |
| Recall@3 | TBD | TBD | TBD | TBD |
| Recall@5 | TBD | TBD | TBD | TBD |
| Recall@10 | TBD | TBD | TBD | TBD |
| MRR@10 | TBD | TBD | TBD | TBD |
| Median retrieval latency (ms) | TBD | TBD | TBD | TBD |
| p95 retrieval latency (ms) | TBD | TBD | TBD | TBD |

## 10. Reproducibility and implementation checklist

- Suggested packages: PyTorch, Transformers, Sentence Transformers, Datasets, PEFT, Accelerate, bitsandbytes (only if needed), qdrant-client, SQLite (`sqlite3` standard library), NumPy. Optional FlagEmbedding, TRL or NeMo when using their corresponding models. Pin exact tested versions and CUDA/Python compatibility after running a smoke test; no untested version lockfile is claimed here.
- Record Git commit for FinTMMBench; SHA or revision for each model; preprocessing script/config, train/dev/test IDs, seeds, GPU/CPU and driver, package versions, prompt templates and data hashes. For `trust_remote_code=True`, review the code and pin its revision before execution.
- Suggested repository files: `prepare_data.py`, `build_index.py`, `train_reranker.py`, `measure.py`, `configs/experiment.yaml`, `results/`, `README.md`, `REPORT.md`, `AI-LOG.md`, `SELF_ASSESSMENT_REPORT.md`, `slides.pdf`, `TALK.md`.
- Proposed one-command interface: `python measure.py --config configs/experiment.yaml --runs 5` (illustrative; scripts are not supplied in this model-list deliverable).
- Keep every report/slide metric traceable to logs; README, REPORT, slides and self-assessment must be in English per rubric. Record genuine AI corrections/rejections in AI-LOG, not fabricated entries.
- Review dataset/news usage and redistribution rights before publishing raw Reuters content or trained artifacts. A repository MIT label does not by itself establish rights to third-party article text.

## 11. Final recommendation

For a single T4 and a short seminar, select Qwen3-Embedding-0.6B + MiniLM-L6-v2 + Qdrant + SQLite. Fine-tune MiniLM first if domain training is desired. Add Qwen3-Reranker-0.6B as a separate optional arm. Use Qwen2.5-1.5B-Instruct only for the optional QA demo. If GPU memory is insufficient, fall back to BGE-small as the frozen retriever, then rerun all arms under that same configuration.

Qwen, Gemma, Nemotron and Mistral all have downloadable model options, but their roles, licenses, architectures and hardware requirements differ. In particular, the Mistral options above are generators, not dedicated rerankers; the Gemma-based BGE reranker is a specialized model distinct from Gemma chat. No result about relative accuracy or additional milliseconds can be claimed until the experiment is run. A null or negative improvement is a valid result under the rubric.

**Sources and limitations:** official model-card and training-documentation links are placed alongside each model and method; reviewed on 2026-12-08. The course brief is the supplied PDF, pp. 3–8. Hardware ranges, experimental hyperparameters, schema and architecture choices are engineering proposals, not claims made by the source authors. Exact news-only counts, raw JSON field mapping, package versions, checkpoint revisions and runtime feasibility still need validation in the target notebook. This file intentionally delivers the requested model list and experimental guidance, not a runnable RAG notebook or trained checkpoint.

## 12. Official model download and citation index

All 15 official Hugging Face model-card pages below were reopened on **2026-12-08**. This confirms the repository identifiers and source pages, not a successful weight download or training run. For exact reproducibility, record the revision SHA after selecting a checkpoint. Use the model-card citation/BibTeX section where available for academic attribution.

| Component | Official model card (source to cite and download from) |
|---|---|
| Embedding | [Qwen/Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) |
| Embedding | [google/embeddinggemma-300m](https://huggingface.co/google/embeddinggemma-300m) |
| Embedding | [nvidia/llama-nemotron-embed-1b-v2](https://huggingface.co/nvidia/llama-nemotron-embed-1b-v2) |
| Embedding | [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) |
| Reranker | [cross-encoder/ms-marco-MiniLM-L6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2) |
| Reranker | [Qwen/Qwen3-Reranker-0.6B](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B) |
| Reranker | [BAAI/bge-reranker-base](https://huggingface.co/BAAI/bge-reranker-base) |
| Reranker | [nvidia/llama-nemotron-rerank-1b-v2](https://huggingface.co/nvidia/llama-nemotron-rerank-1b-v2) |
| Reranker | [BAAI/bge-reranker-v2-gemma](https://huggingface.co/BAAI/bge-reranker-v2-gemma) |
| Generator | [Qwen/Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) |
| Generator | [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) |
| Generator | [google/gemma-3-1b-it](https://huggingface.co/google/gemma-3-1b-it) |
| Generator | [nvidia/Llama-3.1-Nemotron-Nano-4B-v1.1](https://huggingface.co/nvidia/Llama-3.1-Nemotron-Nano-4B-v1.1) |
| Generator | [mistralai/Mistral-7B-Instruct-v0.3](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3) |
| Generator | [mistralai/Ministral-3-3B-Instruct-2512](https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512) |

### Download on Kaggle / Colab

Select a GPU runtime and enable internet access. Run the following in a notebook cell (example only; not executed here):

```python
%pip install -q huggingface_hub
```

```python
from huggingface_hub import snapshot_download, model_info

model_ids = [
    "Qwen/Qwen3-Embedding-0.6B",
    "cross-encoder/ms-marco-MiniLM-L6-v2",
    "Qwen/Qwen3-Reranker-0.6B",
    "Qwen/Qwen2.5-1.5B-Instruct",
]
for repo_id in model_ids:
    revision = model_info(repo_id).sha
    path = snapshot_download(repo_id=repo_id, revision=revision)
    print(repo_id, revision, path)
```

The default Hub cache is used. Download only the models needed for the experiment to conserve storage. For Google EmbeddingGemma and Gemma 3, log in to Hugging Face, accept the usage terms on each model page, and authenticate in the notebook via `huggingface_hub.login()` (or a securely configured HF_TOKEN secret). Never publish the token. Read each model's license before redistribution. Use the model-specific inference implementation, not a single generic loader for every architecture.

### Official supporting sources (accessed 2026-12-08)

- [Hugging Face Hub — Download files](https://huggingface.co/docs/huggingface_hub/guides/download)
- [Qwen3 Embedding and Reranker official repository](https://github.com/QwenLM/Qwen3-Embedding)
- [Sentence Transformers — CrossEncoder training](https://sbert.net/docs/cross_encoder/training_overview.html)
- [FlagEmbedding — reranker fine-tuning](https://github.com/FlagOpen/FlagEmbedding/blob/master/examples/finetune/reranker/README.md)
- [Google — EmbeddingGemma fine-tuning](https://gemma.ai/models/embeddinggemma/fine-tuning/) (check that the guide targets the chosen checkpoint generation)
- [NVIDIA — Nemotron reranker training](https://docs.nvidia.com/nemo/automodel/model-coverage/reranking-models/nvidia/llama-nemotron-rerank-1b-v2) (nightly documentation; pin the tested version)
- [Hugging Face TRL — SFT Trainer](https://huggingface.co/docs/trl/sft_trainer)
- [Hugging Face PEFT — Quantization](https://huggingface.co/docs/peft/developer_guides/quantization)
- [FinTMMBench — official dataset repository](https://github.com/lijunfeng99/FinTMMBench)

Example report reference: Qwen Team. *Qwen3-Embedding-0.6B*. Hugging Face model card. https://huggingface.co/Qwen/Qwen3-Embedding-0.6B (accessed 2026-12-08; add the revision SHA used in the experiment).
