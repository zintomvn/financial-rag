# AI assistance log

Tool: Codex. Model identifier: record the identifier shown in your client if available.

## 2026-12-10: experiment design and model-host notebook

Scope: rubric mapping, local JSON schema inspection, model documentation lookup, domain contracts, configuration draft and an unexecuted Kaggle serving notebook. The student implements and runs the experiment.

Changed:

- The generated design uses Qdrant and SQLite from the student's notes. Existing plan files instead proposed FAISS and MiniLM.
- Corrected the embedding reference to Qwen/Qwen3-Embedding-0.6B. The notes linked to the reranker card under the embedding heading.
- Separated retrieval latency from optional Groq generation and defined paired per-run p95 deltas.

Rejected or corrected:

- The assistant's first PDF extraction command assumed terminal encoding could print all PDF characters. It failed with UnicodeEncodeError. The assistant reran the read-only extraction with `python -X utf8` and read all nine pages.
- The upstream README's count of 3,133 news articles was not used as the local corpus size. Direct inspection found 3,143 rows and unique UUIDs in the local News.json snapshot. This is a source-data discrepancy, not an AI benchmark result.
- The first AI draft called a model-key-to-constructor mapping GoF Factory Method. The pstack reviewer identified it as a Simple Factory, and the design was corrected.
- The first notebook draft computed Qwen vocabulary logits at every input position before selecting the last one. A reviewer checked the official Transformers source. The corrected forward uses `logits_to_keep=1`. This change has source-backed static evidence, with no measured performance claim.

Validation boundary: no project preprocessing script, pipeline, paid API call, GPU inference, model-host execution or experiment evaluation was run by the assistant. Static artifact validation and any reviewer corrections are recorded in docs/plans/experiment_v1_review.md.

## Student review after implementation

Add actual accepted/rejected AI suggestions, the evidence you used, and any measured number or API claim you caught being wrong. Do not fabricate a mistake or a benchmark to fill this log.

## Portable vLLM refactor

Changed: moved serving under src/server, replaced custom inference and platform APIs with native vLLM, moved parameters into typed config, separated standard-library replay, and added Docker services and persistent SQLite storage.

Corrected during review: changing the root split seed could reuse a prepared split. Preparation identity is now checked before indexing and measurement. Config also admitted lower-is-better vector distances even though MaxP sorts descending; validation now accepts Cosine/Dot only.

Evidence: docs/plans/experiment_v1_review.md and experiment_v1_static_check.json. Source and YAML checks only; application, tests, inference, Docker builds and evaluation remain unexecuted. Prior log entries describe the earlier implementation, which has been replaced by this refactor.

## 2026-12-10: implementation update

The student requested an implemented first experiment, three rerankers, and Python hosting files with a thin Kaggle notebook. Codex implemented the app commands, SQLite/Qdrant adapters, document metrics, raw logs, offline replay, Groq budget wrapper and Python model host. The student approved replacing the original NVIDIA NIM model with `nvidia/llama-nemotron-rerank-1b-v2` after the official deployment and token-limit constraints were checked.

Changed:

- Replaced inline notebook implementation with `kaggle_host/` Python files and four launcher cells.
- Added E3 and paired baseline measurements within each resident-model profile.
- Tightened replay to require all run hashes, run identity, raw model revisions and reranker request identity.

Rejected or corrected:

- A first implementation filtered Groq citations against every retrieved candidate, including documents omitted from the actual prompt. Static review caught this. Citation IDs now come only from snippets actually included in the prompt.
- The design's earlier three-variant and contracts-only descriptions were updated to match the implemented four-variant source.

Validation: static parsing of 36 Python files, 75 local from-import checks, config/model identity checks and four unexecuted notebook launcher cells. No app, test, model, API, host or evaluation command was executed. The pstack review used an independent agent on the inherited OpenAI model, not a different vendor. Runtime behavior remains unverified.
