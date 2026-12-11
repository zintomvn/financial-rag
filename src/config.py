import math
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path

from src.core.serde import read_json


@dataclass(frozen=True)
class ChunkSpec:
    size: int
    overlap: int

    @property
    def label(self) -> str:
        return f"s{self.size}-o{self.overlap}"


@dataclass(frozen=True)
class Variant:
    variant_id: str
    reranker: str | None


@dataclass(frozen=True)
class DatasetConfig:
    news_path: str
    qa_path: str
    dev_fraction: float


@dataclass(frozen=True)
class ChunkingConfig:
    main: ChunkSpec
    sizes: tuple[int, ...]
    overlaps: tuple[int, ...]


@dataclass(frozen=True)
class StorageConfig:
    work_dir: str
    sqlite_filename: str
    qdrant_api_key_env: str
    qdrant_timeout_seconds: float
    distance: str
    exact_search: bool


@dataclass(frozen=True)
class RetrievalConfig:
    dense_top_chunks: int
    candidate_documents: int
    metric_top_documents: int


@dataclass(frozen=True)
class IndexingConfig:
    batch_size: int


@dataclass(frozen=True)
class MeasurementConfig:
    runs: int
    warmup_queries: int
    recall_k: tuple[int, ...]
    mrr_k: int
    http_timeout_seconds: float
    results_root: str
    default_variants: tuple[str, ...]


@dataclass(frozen=True)
class GenerationConfig:
    enabled: bool
    model_id: str
    api_key_env: str
    temperature: float
    seed: int
    context_documents: int
    context_max_characters: int
    max_completion_tokens: int
    max_requests: int
    max_total_tokens: int
    max_cost_usd: float | None
    pricing_verified_at: str | None
    input_usd_per_million: float | None
    output_usd_per_million: float | None
    timeout_seconds: float
    system_prompt: str
    token_overhead_reserve: int


@dataclass(frozen=True)
class DeploymentConfig:
    model_urls: dict[str, str]
    qdrant_url: str


@dataclass(frozen=True)
class Settings:
    root: Path
    experiment_id: str
    seed: int
    serving_config: str
    dataset: DatasetConfig
    chunking: ChunkingConfig
    storage: StorageConfig
    retrieval: RetrievalConfig
    indexing: IndexingConfig
    measurement: MeasurementConfig
    generation: GenerationConfig
    variants: dict[str, Variant]
    deployment: DeploymentConfig
    environment: str

    def path(self, value: str) -> Path:
        path = Path(value)
        return path if path.is_absolute() else self.root / path

    @property
    def work(self) -> Path:
        return self.path(self.storage.work_dir)

    @property
    def metadata_path(self) -> Path:
        return self.work / self.storage.sqlite_filename

    @property
    def run_seeds(self) -> tuple[int, ...]:
        return tuple(self.seed + index for index in range(self.measurement.runs))

    def chunks(self, grid: str) -> tuple[ChunkSpec, ...]:
        if grid == "main":
            return (self.chunking.main,)
        return tuple(ChunkSpec(size, overlap) for size, overlap in product(self.chunking.sizes, self.chunking.overlaps))

    def snapshot(self) -> dict:
        data = asdict(self)
        data.pop("root")
        data["run_seeds"] = self.run_seeds
        return data


def load_settings(path: str | Path, environment: str = "local") -> Settings:
    config_path = Path(path).resolve()
    data = read_json(config_path)
    if data.get("schema_version") != 2:
        raise ValueError("Expected experiment config schema_version=2")
    chunking = data["chunking"]
    measurement = data["measurement"]
    variants = {row["id"]: Variant(row["id"], row["reranker"]) for row in data["variants"]}
    settings = Settings(
        root=config_path.parent.parent,
        experiment_id=data["experiment_id"], seed=data["seed"], serving_config=data["serving_config"],
        dataset=DatasetConfig(**data["dataset"]),
        chunking=ChunkingConfig(ChunkSpec(**chunking["main"]), tuple(chunking["sizes"]), tuple(chunking["overlaps"])),
        storage=StorageConfig(**data["storage"]), retrieval=RetrievalConfig(**data["retrieval"]),
        indexing=IndexingConfig(**data["indexing"]),
        measurement=MeasurementConfig(**{**measurement, "recall_k": tuple(measurement["recall_k"]), "default_variants": tuple(measurement["default_variants"])}),
        generation=GenerationConfig(**data["generation"]), variants=variants,
        deployment=DeploymentConfig(**data["deployments"][environment]), environment=environment,
    )
    validate_settings(settings, len(data["variants"]))
    return settings


def validate_settings(settings: Settings, variant_count: int) -> None:
    if not settings.experiment_id or Path(settings.experiment_id).name != settings.experiment_id:
        raise ValueError("experiment_id must be one path component")
    if type(settings.seed) is not int or settings.seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if not 0 < settings.dataset.dev_fraction < 1:
        raise ValueError("dev_fraction must lie between zero and one")
    if not settings.chunking.sizes or not settings.chunking.overlaps:
        raise ValueError("The chunk grid must not be empty")
    for spec in settings.chunks("full") + settings.chunks("main"):
        if type(spec.size) is not int or type(spec.overlap) is not int or not 0 <= spec.overlap < spec.size:
            raise ValueError("Chunking requires integer 0 <= overlap < size")
    measurement = settings.measurement
    if measurement.runs < 5 or measurement.warmup_queries < 1 or settings.indexing.batch_size < 1:
        raise ValueError("Use at least five runs and at least one warmup query")
    if not measurement.recall_k or any(type(k) is not int or k < 1 for k in (*measurement.recall_k, measurement.mrr_k)):
        raise ValueError("Metric cutoffs must be positive integers")
    if min(settings.retrieval.candidate_documents, settings.retrieval.metric_top_documents) < max(*measurement.recall_k, measurement.mrr_k):
        raise ValueError("Candidate and result limits must cover all metric cutoffs")
    if settings.retrieval.dense_top_chunks < settings.retrieval.candidate_documents:
        raise ValueError("Dense chunk limit must cover the document candidate limit")
    if len(settings.variants) != variant_count or settings.variants.get("E0") != Variant("E0", None):
        raise ValueError("Unique variants and the dense E0 baseline are required")
    if measurement.default_variants[0] != "E0" or any(key not in settings.variants for key in measurement.default_variants):
        raise ValueError("Default variants must start with E0 and reference configured variants")
    for timeout in (measurement.http_timeout_seconds, settings.storage.qdrant_timeout_seconds, settings.generation.timeout_seconds):
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("Timeouts must be finite and positive")
    if not settings.deployment.qdrant_url or not settings.deployment.model_urls:
        raise ValueError("Deployment endpoints are required")
    if settings.storage.distance not in {"Cosine", "Dot"}:
        raise ValueError("MaxP ranking supports higher-is-better Cosine or Dot scores")
