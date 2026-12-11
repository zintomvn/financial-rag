import json
import re
from dataclasses import dataclass
from pathlib import Path
from string import Formatter


@dataclass(frozen=True)
class EngineSettings:
    version: str
    seed: int
    host: str
    dtype: str
    tensor_parallel_size: int
    max_num_seqs: int
    enforce_eager: bool
    enable_prefix_caching: bool
    enable_chunked_prefill: bool
    api_key_env: str


@dataclass(frozen=True)
class ModelSettings:
    id: str
    port: int
    runner: str
    max_model_len: int
    gpu_memory_utilization: float
    trust_remote_code: bool
    hf_overrides: dict
    chat_template: str | None
    dimension: int | None = None
    query_instruction: str | None = None
    query_template: str | None = None


@dataclass(frozen=True)
class ServingSettings:
    root: Path
    engine: EngineSettings
    models: dict[str, ModelSettings]
    model_lock: Path


def load_settings(path: Path) -> ServingSettings:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload["schema_version"] != 1:
        raise ValueError("Unsupported serving config schema")
    root = Path(__file__).resolve().parents[2]
    engine = EngineSettings(**payload["engine"])
    models = {key: ModelSettings(**value) for key, value in payload["models"].items()}
    if type(engine.seed) is not int or engine.seed < 0:
        raise ValueError("Serving seed must be a nonnegative integer")
    if engine.tensor_parallel_size < 1 or engine.max_num_seqs < 1:
        raise ValueError("Parallelism and sequence limits must be positive")
    ports = [model.port for model in models.values()]
    if len(ports) != len(set(ports)) or any(not 0 < port < 65536 for port in ports):
        raise ValueError("Model ports must be distinct and between 1 and 65535")
    for model in models.values():
        if not model.id or model.max_model_len < 1 or not 0 < model.gpu_memory_utilization <= 1:
            raise ValueError("Invalid model ID, context limit or GPU memory allocation")
        if model.chat_template and not (root / model.chat_template).is_file():
            raise ValueError(f"Chat template does not exist: {model.chat_template}")
        if model.query_template:
            fields = {name for _, name, _, _ in Formatter().parse(model.query_template) if name is not None}
            if "query" not in fields or not fields <= {"query", "instruction"}:
                raise ValueError("Query template must contain {query} and may use {instruction}")
    return ServingSettings(root, engine, models, root / payload["model_lock"])


def load_model_lock(settings: ServingSettings) -> dict:
    payload = json.loads(settings.model_lock.read_text(encoding="utf-8"))
    if payload["schema_version"] != 1 or payload["vllm_version"] != settings.engine.version:
        raise ValueError("Model lock schema or vLLM version differs from serving config")
    if set(payload["models"]) != set(settings.models):
        raise ValueError("Model lock keys differ from serving config; freeze again")
    for key, model in settings.models.items():
        locked = payload["models"][key]
        if locked["id"] != model.id or not re.fullmatch(r"[0-9a-f]{40}", locked["revision"]):
            raise ValueError(f"Invalid frozen model identity: {key}")
        if locked["code_revision"] != locked["revision"]:
            raise ValueError(f"Custom code and weights must use the same revision: {key}")
    return payload
