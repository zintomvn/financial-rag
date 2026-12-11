# Running the experiment

Use the current [README](../../README.md), in this order:

1. **Architecture** identifies the app, native vLLM services, Qdrant and SQLite volume.
2. **Experiment** defines variants, candidate limits, chunk grid and metrics.
3. **Set up** provides separate local and Docker paths, model revision freezing and GPU profiles.
4. **Reproduce** provides prepare/index/measure/replay commands and the seed policy.

Parameters belong in `configs/experiment_v1.json`, `configs/serving.json` and deployment settings in `compose.yaml`. Generate `configs/models.lock.json` once, then retain it with the reported study. Each paired comparison must use E0 and its treatment from the same deployment/profile.

The old custom host and its commands have been removed. The generic notebook is `notebook/model_serving.ipynb`, containing only Python command calls. It is optional; normal terminals use the same entrypoints.

Runtime checks remain for the operator: dependency installation, container builds, native vLLM startup, tests, data preparation, indexing, live measurement and replay of its actual artifacts. Static validation alone does not establish runnable model inference or study results.
