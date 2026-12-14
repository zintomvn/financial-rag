https://github.com/zintomvn/financial-rag

# Financial News Reranking

CSC13114 / 23KTPM1, topic C4. Team: 23127166, 23127260, 23127351.

## 1. Question and baseline

Research question: Does adding BGE or Qwen reranking to dense financial-news retrieval improve document-level Recall@5 and MRR@10, and how many milliseconds does it add to p95 retrieval latency?

E0 is dense retrieval; E1 adds BGE and E2 adds Qwen. Each treatment has its own contemporaneous E0 session. Within each pair, corpus, questions, embedding revision, chunking, index, candidate pool, client, configured GPU profile and request policy are fixed. These are two paired deployments, not a simultaneous three-model benchmark.

## 2. Setup and method

FinTMMBench [1], supplies 3,143 news documents. Filtering to resolved news-only gold references leaves 1,574 of 5,676 questions and 2,162 relevance pairs. Duplicate normalized question text is grouped before the seed-42 split: 314 dev and 1,260 test questions. Deterministic hashing selects the same 200 test questions for both comparisons; five repeated runs do not mean 1,000 independent questions.

Qwen3-Embedding-0.6B [2] produces normalized 1,024-dimensional vectors for 1,024-token windows with 200 overlap: 12,582 chunks. Exact cosine search returns 300 chunks. MaxP aggregation selects 30 documents and their best chunks. E0 orders by dense score; BGE [3] or Qwen [4] scores those same representatives. We return ten documents and reject mismatched candidate fingerprints within a pair. Candidate recall is 0.668333 in both comparisons.

The recorded client used Python 3.12.13, HTTPX 0.29.0, qdrant-client/server 1.16.2 and Transformers 4.57.6, with local SQLite and Docker Qdrant. Post-run inspection identifies an Intel i7-13700H and approximately 16 GiB RAM; this is not a measurement of historical load. The configured/operator-noted GPU profile was Tesla T4 x2, one GPU per model, FP16, vLLM 0.14.0 [5], eight engine sequences and seed 42. Complete physical runtime attestation for every hosting segment is unavailable.

Runs use seeds 42–46, shuffled question order and rotating variant order, with 20 dev-query warmups per variant/run. Client concurrency is one; there is no query cache or retry, and each HTTP/1.1 request opens a fresh connection. Wall time includes embedding HTTP, exact Qdrant search, aggregation/SQLite fetch and reranking, including TCP/TLS and ngrok delay. Ingestion, warmup and generation are excluded. These are deployment latencies, not GPU-only inference times. Measurement uses no paid model API.

## 3. Result

Cells are median [IQR] across five complete runs. Recall is a fraction, MRR dimensionless, latency milliseconds. Each run summarizes 200 questions per variant. Percentiles use linear interpolation; IQR is q3 minus q1. Paired p95 differences are calculated per run before aggregation.

| Session / variant |            Recall@5 |              MRR@10 |             p95 ms |  Paired delta p95 ms |
| ----------------- | ------------------: | ------------------: | -----------------: | -------------------: |
| BGE / E0          |        0.326667 [0] |        0.238633 [0] |  967.820 [167.263] |            reference |
| BGE / E1          | 0.373750 [0.002500] |        0.288558 [0] | 11232.926 [76.330] | +10291.971 [160.897] |
| Qwen / E0         |        0.326667 [0] |        0.238633 [0] | 1203.477 [242.659] |            reference |
| Qwen / E2         |        0.449583 [0] | 0.356278 [0.002423] | 4507.767 [256.229] |   +3366.779 [59.439] |

BGE raises median Recall@5 by 4.708 percentage points and MRR@10 by 0.049925, at +10.292 seconds median paired p95 cost. Qwen raises Recall@5 by 12.292 points and MRR@10 by 0.117645, at +3.367 seconds paired p95 cost. Qwen's observed tradeoff is more favorable here; separate sessions prevent attributing the latency difference solely to model architecture.

Evidence: [BGE summary](results/financial-news-reranking-v1/20261213T095659Z-51a76390/summary.json), [Qwen summary](results/financial-news-reranking-v1/20261213T154704Z-9a4fce92/summary.json). Each directory contains a manifest, qrels, data/index manifests, environment locks and five `runs/s1024-o200/run-XX/` folders with raw requests/responses, rankings, summaries and integrity hashes. All ten runs are complete. Replay and independent headline-metric calculations agree. [Provenance notes](results/evidence/README.md) disclose removal of unused metadata. Raw measured run files remain unchanged; original source hashes refer to the archived measurement implementation.

## 4. Recommendation and limits

For this workload, rerank when relevance gains justify seconds of extra latency; Qwen is the stronger candidate for a follow-up deployment test. Avoid this tunnel configuration for sub-second interactive retrieval, or where dense retrieval already meets quality needs. We measured retrieval relevance, not answer correctness or user satisfaction.

BGE resumed across three hosting segments: runs 3 and 5 cross restarts. Qwen completed in one segment. Segment configuration/notes are recorded, but background load, tunnel routing and every segment's physical runtime were not fully captured. IQR describes these five runs, not a guaranteed interval for future Internet latency. vLLM also documents reproducibility limits across environments [6]. Failed earlier full-test attempts are retained and excluded; incomplete query pairs were rerun on resume.

Gold labels may be incomplete. Reranking cannot recover documents outside the candidate pool; one representative chunk may omit relevant text elsewhere in a document. Results cover a fixed 200-question news subset, without chunking ablations or population-level confidence intervals. Zero IQR on repeated quality metrics does not imply zero generalization uncertainty. We make no universal model ranking claim.

## 5. Reproduction

With Python 3.12+, `python reproduce.py` verifies both sessions, prints the table and writes `results/verification/study.json`, without services or keys. Replay recomputes quality and summarizes recorded timings; it does not remeasure latency. For live runs, follow README setup and run `python measure.py --treatment bge` or `python measure.py --treatment qwen` with your own authenticated host. The platform-independent `server.py` runs on a compatible CUDA host; hardware and transport changes require new paired measurements. New sessions record configured deployment conditions.

## 6. Sources

Official sources accessed 2026-12-14. Actual runtime versions are recorded in session evidence; no release-date claim is inferred from configuration.

1. [FinTMMBench](https://github.com/lijunfeng99/FinTMMBench).
2. [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B).
3. [BGE-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3).
4. [Qwen3-Reranker-0.6B](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B).
5. [vLLM 0.14 pooling/scoring](https://docs.vllm.ai/en/v0.14.0/models/pooling_models/) and [Qdrant 1.16 query API](https://api.qdrant.tech/v-1-16-x/api-reference/search/query-points).
6. [vLLM 0.14 reproducibility](https://docs.vllm.ai/en/v0.14.0/usage/reproducibility/).
