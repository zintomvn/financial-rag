# Pstack refactor review

Goal: portable Python application with native vLLM serving under `src/server`, typed configuration, explicit seeds, Docker persistence and a clear README.

## Changes

Removed the platform-specific host package, custom FastAPI inference loop, tunnel dependencies and background process manager. Native vLLM serves embedding and reranking. All imports are at module scope. Typed settings replace `settings.raw[...]`. A dedicated `python -m src.replay` imports only standard-library and pure project modules. README now has Architecture, Experiment, Set up and Reproduce sections.

Pstack skills applied: architect, refactoring, no-comments, technical-writing and unslop. Laziness Protocol removed the custom gateway rather than adding a compatibility layer. Minimize Reader Load separated live and replay entrypoints. Migrate Callers Then Delete Legacy APIs removed obsolete host modules and commands in the same refactor.

## Findings and corrections

| Source finding | Correction |
|---|---|
| Split could be reused after root seed/dev fraction changed | `load_prepared` rejects the mismatched snapshot before index/measurement. |
| Config permitted lower-is-better vector distances while MaxP sorts descending | Distance validation permits only Cosine/Dot. |
| Empty inference auth was allowed by server but rejected by client | Client sends an auth header only when a token is configured. |
| Rerank response order differs from input order | Adapter restores scores using native result indices and validates index coverage. |
| Concurrent GPU service startup can overlap memory profiling | Compose starts the reranker after embedding readiness. This is an operational precaution, not a measured failure. |

Official vLLM 0.14.0 examples were checked for original Qwen classifier overrides, NVIDIA scoring template and native API response fields. The health checker, Compose profiles and local/Docker endpoints were compared with serving config. Qdrant has a readiness check; SQLite is an embedded database on the application volume.

## Static verification

`python tools/check_v1_artifacts.py` parses source/config/notebook and checks local imports, module-scope imports, absence of raw settings access, revision/version configuration and the standard-library replay dependency graph. It never imports application code. Its current output is saved in `experiment_v1_static_check.json`.

Compose YAML was parsed separately with PyYAML: seven services, matching four model ports, valid Dockerfile paths, SQLite mount and readiness dependencies. No Docker command or application/test command was run. Existing metric and chunk behavior fixtures are retained and remain unexecuted. Native result ordering was checked by reading the adapter and the official response schema.

## Assessment

The reader can now follow parameters through typed settings, inference through one native client, and serving through one foreground command. No runtime equivalence or performance improvement is claimed. The independent reviewer supplied source findings during implementation; its final review turn ended at a usage limit, so the parent completed final static inspection. This is not a multi-vendor review.

Open checks: package resolution, container builds, GPU memory/precision, model startup, network/API behavior, tests, live measurements and replay against real completed logs. Native model-name discovery does not verify remote model commits or hardware. Keep startup logs, config, revision lock and environment evidence with the study.
