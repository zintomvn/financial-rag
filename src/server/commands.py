import importlib.metadata
import json
import os
import subprocess
from datetime import datetime, timezone

from huggingface_hub import HfApi

from src.server.settings import ServingSettings, load_model_lock


def freeze(settings: ServingSettings) -> None:
    if settings.model_lock.exists():
        raise FileExistsError("Model lock already exists; preserve it and choose a new model_lock path to freeze another snapshot")
    api = HfApi()
    models = {}
    for key, model in settings.models.items():
        revision = api.model_info(model.id).sha
        models[key] = {"id": model.id, "revision": revision, "code_revision": revision}
    payload = {"schema_version": 1, "vllm_version": settings.engine.version,
               "created_at_utc": datetime.now(timezone.utc).isoformat(), "models": models}
    settings.model_lock.parent.mkdir(parents=True, exist_ok=True)
    with settings.model_lock.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2)
        stream.write("\n")
    print(f"Frozen model revisions: {settings.model_lock}")


def command(settings: ServingSettings, model_key: str) -> list[str]:
    model = settings.models[model_key]
    locked = load_model_lock(settings)["models"][model_key]
    args = ["vllm", "serve", model.id, "--served-model-name", model.id,
            "--revision", locked["revision"], "--tokenizer-revision", locked["revision"],
            "--runner", model.runner, "--host", settings.engine.host, "--port", str(model.port),
            "--dtype", settings.engine.dtype, "--max-model-len", str(model.max_model_len),
            "--gpu-memory-utilization", str(model.gpu_memory_utilization),
            "--seed", str(settings.engine.seed), "--tensor-parallel-size", str(settings.engine.tensor_parallel_size),
            "--max-num-seqs", str(settings.engine.max_num_seqs)]
    for name in ["enforce_eager", "enable_prefix_caching", "enable_chunked_prefill"]:
        option = name.replace("_", "-")
        args.append(f"--{option}" if getattr(settings.engine, name) else f"--no-{option}")
    if model.trust_remote_code:
        args.extend(["--trust-remote-code", "--code-revision", locked["code_revision"]])
    if model.hf_overrides:
        args.extend(["--hf-overrides", json.dumps(model.hf_overrides, separators=(",", ":"))])
    if model.chat_template:
        args.extend(["--chat-template", str(settings.root / model.chat_template)])
    return args


def serve(settings: ServingSettings, model_key: str) -> None:
    installed = importlib.metadata.version("vllm")
    if installed != settings.engine.version:
        raise ValueError(f"Serving config requires vLLM {settings.engine.version}; installed {installed}")
    environment = os.environ.copy()
    token = environment.get(settings.engine.api_key_env)
    if token:
        environment["VLLM_API_KEY"] = token
    else:
        environment.pop("VLLM_API_KEY", None)
    environment["PYTHONHASHSEED"] = str(settings.engine.seed)
    subprocess.run(command(settings, model_key), env=environment, check=True)
