import math
import os
import time
import uuid
from collections.abc import Sequence
from dataclasses import asdict, dataclass

import httpx

from src.config import Settings
from src.core.entities import Candidate
from src.core.serde import file_hash
from src.server.settings import ModelSettings, load_model_lock, load_settings as load_serving_settings


@dataclass(frozen=True)
class Model:
    key: str
    model_id: str
    revision: str
    code_revision: str
    url: str
    options: ModelSettings


class ModelClients:
    transport_policy = {
        "http_version": "HTTP/1.1", "max_connections": 1, "max_keepalive_connections": 0,
        "connection_header": "close", "retries": 0,
        "latency_includes": "fresh_connection_tcp_tls_setup_and_request",
    }

    def __init__(self, settings: Settings, keys: Sequence[str]):
        serving = load_serving_settings(settings.path(settings.serving_config))
        lock = load_model_lock(serving)
        self.models: dict[str, Model] = {}
        self.clients: dict[str, httpx.Client] = {}
        self.records = []
        self.engine = asdict(serving.engine)
        embedding = serving.models["embedding"]
        self.dimension = embedding.dimension
        self.query_instruction = embedding.query_instruction
        self.query_template = embedding.query_template
        self.templates = {
            key: file_hash(settings.path(model.chat_template))
            for key, model in serving.models.items() if model.chat_template
        }
        token = os.environ.get(self.engine["api_key_env"])
        try:
            for key in dict.fromkeys(keys):
                configured, frozen = serving.models[key], lock["models"][key]
                model = Model(key, configured.id, frozen["revision"], frozen["code_revision"],
                              settings.deployment.model_urls[key].rstrip("/"), configured)
                client = httpx.Client(
                    base_url=model.url, headers={"Connection": "close", **({"Authorization": f"Bearer {token}"} if token else {})},
                    timeout=settings.measurement.http_timeout_seconds,
                    transport=httpx.HTTPTransport(retries=0, limits=httpx.Limits(max_connections=1, max_keepalive_connections=0)),
                )
                self.clients[key], self.models[key] = client, model
                response = client.get("/v1/models")
                response.raise_for_status()
                if model.model_id not in {item["id"] for item in response.json()["data"]}:
                    raise ValueError(f"{key} endpoint is not serving {model.model_id}")
        except BaseException:
            self.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def identity(self, key: str) -> dict:
        model = self.models[key]
        return {
            "id": model.model_id, "revision": model.revision, "code_revision": model.code_revision,
            "engine": self.engine, "options": asdict(model.options),
            "template_sha256": self.templates.get(key),
        }

    def snapshot(self) -> dict:
        return {
            "configured_engine": self.engine,
            "models": {key: self.identity(key) for key in self.models},
            "endpoints": {key: model.url for key, model in self.models.items()},
            "identity_source": "frozen_config_and_native_model_ids_not_remote_runtime_attestation",
            "transport_policy": dict(self.transport_policy),
        }

    def request(self, key: str, route: str, payload: dict) -> dict:
        request_id = str(uuid.uuid4())
        started = time.perf_counter()
        try:
            response = self.clients[key].post(route, json=payload, headers={"X-Request-ID": request_id})
            response.raise_for_status()
        except httpx.HTTPError as error:
            error.add_note(f"Model request failed: model_key={key} route={route} request_id={request_id} "
                           f"elapsed_seconds={time.perf_counter() - started:.3f} retries=0")
            raise
        body = response.json()
        if not isinstance(body, dict) or body.get("model") != self.models[key].model_id:
            raise ValueError(f"Unexpected model response from {key}")
        self.records.append({"model_key": key, "revision": self.models[key].revision,
                             "route": route, "request": payload, "response": body})
        return body

    def drain(self) -> list[dict]:
        records, self.records = self.records, []
        return records

    def close(self) -> None:
        for client in self.clients.values():
            client.close()


class VLLMEmbedder:
    def __init__(self, clients: ModelClients):
        self.clients = clients

    @property
    def dimension(self) -> int:
        return self.clients.dimension

    def _encode(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        body = self.clients.request("embedding", "/v1/embeddings", {
            "model": self.clients.models["embedding"].model_id, "input": list(texts),
            "normalize": True, "truncate_prompt_tokens": None,
        })
        items = body.get("data")
        if not isinstance(items, list) or len(items) != len(texts) or {item["index"] for item in items} != set(range(len(texts))):
            raise ValueError("Embedding output must contain one unique index per input")
        vectors = [item["embedding"] for item in sorted(items, key=lambda item: item["index"])]
        for vector in vectors:
            if len(vector) != self.dimension or any(not isinstance(x, (int, float)) or not math.isfinite(x) for x in vector):
                raise ValueError("Invalid embedding vector")
            if abs(math.sqrt(sum(x * x for x in vector)) - 1) > 0.01:
                raise ValueError("Expected L2-normalized embeddings")
        return vectors

    def encode_documents(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
        return self._encode(texts)

    def encode_query(self, text: str) -> Sequence[float]:
        return self._encode([self.clients.query_template.format(instruction=self.clients.query_instruction, query=text)])[0]


class VLLMReranker:
    def __init__(self, clients: ModelClients, model_key: str):
        self.clients, self.model_key = clients, model_key

    def score(self, query: str, candidates: Sequence[Candidate]) -> Sequence[float]:
        if not candidates:
            return []
        body = self.clients.request(self.model_key, "/v1/rerank", {
            "model": self.clients.models[self.model_key].model_id,
            "query": query, "documents": [candidate.best_chunk.text for candidate in candidates],
            "top_n": len(candidates), "truncate_prompt_tokens": None,
        })
        results = body.get("results")
        if not isinstance(results, list) or len(results) != len(candidates) or {item["index"] for item in results} != set(range(len(candidates))):
            raise ValueError("Reranker must return one unique index per candidate")
        scores = [item["relevance_score"] for item in sorted(results, key=lambda item: item["index"])]
        if any(not isinstance(score, (int, float)) or not math.isfinite(score) for score in scores):
            raise ValueError("Reranker scores must be finite")
        return scores
