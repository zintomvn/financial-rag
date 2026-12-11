# Experiment architecture

The current implementation and commands are documented in [README](../../README.md). This document records component ownership and the experiment contract.

## Components

| Component | Owner and responsibility |
|---|---|
| Configuration | `src/config.py` parses experiment settings into dataclasses; `src/server/settings.py` parses serving settings and revision locks. |
| Domain | `src/core/entities.py` holds immutable records; `ports.py` defines small model/storage contracts. |
| Data | `src/data/` validates news and gold references, freezes grouped dev/test IDs, chunks with the pinned tokenizer and stores metadata in SQLite. |
| Models | `src/models/vllm_client.py` calls native vLLM APIs and restores results by input index. `groq_generator.py` handles the optional paid demo and its budget. |
| Retrieval | `src/retrieval/` owns Qdrant access and deterministic MaxP ranking. |
| Workflows | `src/pipelines/` composes indexing and online retrieval. |
| Measurement | `src/experiments/` owns run ordering, raw artifacts, completion hashes and replay validation. |
| Metrics | `src/evaluation/` computes document metrics and per-run summaries without model clients. |
| Serving | `src/server/` freezes model revisions and launches native vLLM in the foreground. |
| Deployment | `compose.yaml` owns GPU profiles, Qdrant, readiness checks and SQLite/cache/results persistence. |

## Dependency direction

CLI creates adapters and injects them into workflows. The domain does not import SDKs. All Python imports are at module scope. Live commands and the standard-library-only `src.replay` entrypoint are separate. Model inference uses vLLM 0.14.0 rather than a custom HTTP service.

The selected structure is ports/adapters with explicit typed configuration. A single script would couple SDKs to metrics; a generic plugin framework would add layers without a current need. Config owns selectable models and operational parameters; secrets remain environment variables.

## Experiment contract

E0 uses Qwen embedding, token chunks, exact cosine Qdrant search and MaxP. E1/E2/E3 add BGE, Qwen or NVIDIA Nemotron reranking over the same best chunk for each candidate document. Main chunking is 1024/200. Ablation crosses three sizes and four overlaps. Retrieval gets 300 chunk hits and up to 30 document candidates, returning ten unique document IDs.

Recall@k is the relevant-document fraction, not hit rate. MRR is explicitly MRR@10. Each run computes query-level p95; paired cost is the treatment p95 minus E0 p95 from that same run. Summaries report median, Q1/Q3 and range over at least five runs. Generation stays outside retrieval timing. Query errors fail a run. Replay summarizes saved timings, never claims a new measurement.

Experiment seed controls split and run order. Serving seed goes to vLLM. Model commits and custom code are pinned by `models.lock.json`. A changed split seed/fraction invalidates the prepared snapshot. Seeds do not guarantee cross-hardware numerical or latency equivalence.

## SOLID and patterns

Responsibilities are split by ownership; SDK adapters implement narrow contracts. Model/storage selection happens at boundaries, and workflows depend on their contracts. New model formatting belongs in serving config/templates rather than metric code.

Strategy applies to model/chunk contracts; Adapter to vLLM, Groq and Qdrant; Facade to workflows; Iterator to chunk batches. Bootstrap is a composition function, not GoF Factory Method. Singleton, inheritance-based factories, Visitor, Interpreter, Memento, Flyweight and the other GoF patterns are unnecessary for the current requirements. SOLID does not require implementing all 23 patterns. Adding empty classes to reach a pattern count would make this code harder to trace.

## Deployment

SQLite is embedded and uses a file. In Docker, that file resides on `sqlite-data`, mounted by the app. Qdrant is a separate Docker service on `qdrant-data`. Model services are portable Linux processes, each with a native vLLM endpoint. Native model discovery validates model names; frozen settings are declared configuration, not remote runtime attestation.

No application, model, Docker build, API call, test or evaluation was executed during this refactor. See [review](experiment_v1_review.md) for static evidence and remaining work.
