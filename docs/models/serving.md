# Model serving

See [README: Set up](../../README.md#set-up) for native Python and Docker commands. Serving code is in `src/server/`; model parameters and seed are in `configs/serving.json`. Revision commits are generated into `configs/models.lock.json` by the freeze command. The optional notebook is `notebook/model_serving.ipynb` and only invokes normal Python commands.

Official references read 2026-12-10:

- [vLLM 0.14.0 scoring examples](https://raw.githubusercontent.com/vllm-project/vllm/v0.14.0/examples/pooling/score/using_template_online.py)
- [vLLM native API](https://docs.vllm.ai/en/v0.14.0/serving/openai_compatible_server/)
- [vLLM reproducibility](https://docs.vllm.ai/en/v0.14.0/usage/reproducibility/)
- [SQLite serverless storage](https://www.sqlite.org/serverless.html)

Model loading, Docker builds and inference remain unexecuted in this work session.
