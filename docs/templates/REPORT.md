https://github.com/<owner>/<repository>

# Evaluating reranking for financial news retrieval

Draft template. Replace every placeholder with measured evidence. Keep the final report at most three pages.

## Question and controlled comparison

Does adding BGE, Qwen, or NVIDIA Nemotron reranking to fixed-size chunked dense retrieval improve document-level Recall@5 and MRR@10, and how many milliseconds does it add to p95 retrieval latency?

Baseline E0 uses dense retrieval and MaxP document ranking. E1 adds BGE. E2 adds Qwen. E3 adds NVIDIA Nemotron. The main comparison holds the corpus snapshot, query IDs, tokenizer, chunk size and overlap, embedding model, index settings, candidate pool, hardware, deployment and load fixed within each profile. Identify the paired session for each baseline if profiles differ.

## Setup and reproduction

Record the dataset commit and hashes, eligible query count, split IDs, model SHAs, package lock, GPU, CPU, RAM, CUDA, client and model-host locations. State what is included in the latency timer and how warmup, errors and network time are handled.

Measurement command: `<implemented command>`. Replay command: `<implemented command>`.

## Measurements

Fill this table from logs. Each cell reports the median across at least five complete runs and the IQR. State the percentile method. Link every reported number to raw results.

| Variant | Recall@5 | MRR@10 | p95 retrieval ms | Paired delta p95 ms | Evidence |
|---|---|---|---|---|---|
| E0 dense | TBD | TBD | TBD | reference | TBD |
| E1 + BGE | TBD | TBD | TBD | TBD | TBD |
| E2 + Qwen | TBD | TBD | TBD | TBD | TBD |
| E3 + NVIDIA Nemotron | TBD | TBD | TBD | TBD | TBD |

Describe the chunk size and overlap ablations separately. Hold one factor fixed when attributing its effect.

## Recommendation and limits

Report the quality change and its latency cost. Explain when the reranker is useful and when its cost is not justified. Discuss incomplete relevance labels, candidate recall, representative-chunk scoring, query templates, hardware and network variation. A result with no improvement is valid.

## Sources

Link official documentation and model cards with access dates. Cite actual installed versions from the runtime lock rather than inventing a tested version.
