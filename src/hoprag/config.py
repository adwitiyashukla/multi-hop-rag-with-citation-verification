from __future__ import annotations

import hashlib
import json
import os
import tomllib
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Any


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class PathsConfig:
    data_dir: str = "data"
    models_dir: str = "data/models"


@dataclass(frozen=True)
class IngestConfig:
    extensions: list[str] = field(
        default_factory=lambda: [
            ".md",
            ".markdown",
            ".txt",
            ".html",
            ".htm",
            ".pdf",
            ".json",
            ".jsonl",
        ]
    )
    max_file_mb: int = 50
    keep_versions: int = 2


@dataclass(frozen=True)
class ChunkingConfig:
    max_tokens: int = 256
    min_tokens: int = 48
    overlap_sentences: int = 1
    paragraph_break: float = 0.6
    contextual_header: bool = True


@dataclass(frozen=True)
class EmbeddingConfig:
    backend: str = "transformers"
    model: str = "BAAI/bge-small-en-v1.5"
    revision: str = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
    pooling: str = "cls"
    query_prefix: str = "Represent this sentence for searching relevant passages: "
    document_prefix: str = ""
    max_length: int = 512
    batch_size: int = 32
    hash_dim: int = 1024


@dataclass(frozen=True)
class IndexConfig:
    quantization: str = "none"
    rescore_factor: int = 4


@dataclass(frozen=True)
class BM25Config:
    k1: float = 0.9
    b: float = 0.4


@dataclass(frozen=True)
class RetrievalConfig:
    fusion: str = "rrf"
    sparse_k: int = 100
    dense_k: int = 100
    rrf_k: int = 60
    sparse_weight: float = 1.0
    dense_weight: float = 1.0
    fused_k: int = 50
    final_k: int = 10
    mmr_lambda: float = 1.0


@dataclass(frozen=True)
class RoutingConfig:
    enabled: bool = True
    use_dates: bool = True
    global_route: bool = True
    max_routes: int = 4
    merge: str = "interleave"


@dataclass(frozen=True)
class RerankerConfig:
    backend: str = "transformers"
    role: str = "confidence"
    model: str = "cross-encoder/ms-marco-MiniLM-L6-v2"
    revision: str = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
    top_n: int = 30
    max_length: int = 512
    batch_size: int = 16


@dataclass(frozen=True)
class AgentConfig:
    decompose: str = "none"
    max_subqueries: int = 3
    max_rounds: int = 2
    context_k: int = 6
    retry_context_k: int = 8
    context_tokens: int = 1800


@dataclass(frozen=True)
class GenerationConfig:
    backend: str = "transformers"
    model: str = "Qwen/Qwen3-0.6B"
    revision: str = "c1899de289a04d12100db370d81485cdf75e47ca"
    dtype: str = "float32"
    max_new_tokens: int = 96
    temperature: float = 0.0
    top_p: float = 0.95
    seed: int = 7
    api_base: str = "http://127.0.0.1:11434/v1"
    api_key_env: str = "HOPRAG_LLM_API_KEY"
    reasoning_effort: str = ""
    timeout_s: float = 120.0
    max_retries: int = 2


@dataclass(frozen=True)
class VerificationConfig:
    backend: str = "transformers"
    model: str = "cross-encoder/nli-MiniLM2-L6-H768"
    revision: str = "b95119ce93d3e065de6214e38cd4a97b0f2f2c6d"
    entail_threshold: float = 0.5
    min_support: float = 0.5
    window_sentences: int = 3
    joint_sources: int = 2
    max_length: int = 320
    batch_size: int = 16
    on_unsupported: str = "flag"


@dataclass(frozen=True)
class AbstentionConfig:
    min_confidence: float = 0.1


@dataclass(frozen=True)
class GuardConfig:
    max_query_chars: int = 2000
    injection_policy: str = "drop"
    redact_logs: bool = True


@dataclass(frozen=True)
class CacheConfig:
    enabled: bool = True
    max_entries: int = 512
    similarity: float = 0.97
    ttl_s: float = 3600.0


@dataclass(frozen=True)
class RuntimeConfig:
    threads: int = 0
    offline: bool = False
    log_queries: bool = True


@dataclass(frozen=True)
class ServerConfig:
    host: str = "127.0.0.1"
    port: int = 8000
    max_concurrency: int = 2
    queue_timeout_s: float = 30.0
    max_body_kb: int = 1024
    api_key_env: str = "HOPRAG_API_KEY"
    allow_path_ingest: bool = False


@dataclass(frozen=True)
class EvalConfig:
    seed: int = 7
    bootstrap: int = 2000
    qa_per_type: int = 50
    latency_queries: int = 200
    dev_fraction: float = 0.5
    beir_datasets: list[str] = field(default_factory=lambda: ["scifact", "nfcorpus"])


SECTIONS: dict[str, type] = {
    "paths": PathsConfig,
    "ingest": IngestConfig,
    "chunking": ChunkingConfig,
    "embedding": EmbeddingConfig,
    "index": IndexConfig,
    "bm25": BM25Config,
    "retrieval": RetrievalConfig,
    "routing": RoutingConfig,
    "reranker": RerankerConfig,
    "agent": AgentConfig,
    "generation": GenerationConfig,
    "verification": VerificationConfig,
    "abstention": AbstentionConfig,
    "guard": GuardConfig,
    "cache": CacheConfig,
    "runtime": RuntimeConfig,
    "server": ServerConfig,
    "eval": EvalConfig,
}

RULES: dict[str, tuple] = {
    "ingest.max_file_mb": (1, 2048),
    "ingest.keep_versions": (1, 20),
    "chunking.max_tokens": (16, 4096),
    "chunking.min_tokens": (0, 4096),
    "chunking.overlap_sentences": (0, 8),
    "chunking.paragraph_break": (0.0, 1.0),
    "embedding.backend": ("transformers", "hash"),
    "embedding.pooling": ("cls", "mean"),
    "embedding.max_length": (8, 8192),
    "embedding.batch_size": (1, 1024),
    "embedding.hash_dim": (16, 65536),
    "index.quantization": ("none", "int8", "binary"),
    "index.rescore_factor": (1, 100),
    "bm25.k1": (0.0, 10.0),
    "bm25.b": (0.0, 1.0),
    "retrieval.fusion": ("rrf", "weighted", "sparse", "dense"),
    "retrieval.sparse_k": (1, 10000),
    "retrieval.dense_k": (1, 10000),
    "retrieval.rrf_k": (0, 10000),
    "retrieval.sparse_weight": (0.0, 100.0),
    "retrieval.dense_weight": (0.0, 100.0),
    "retrieval.fused_k": (1, 10000),
    "retrieval.final_k": (1, 1000),
    "retrieval.mmr_lambda": (0.0, 1.0),
    "routing.max_routes": (1, 16),
    "routing.merge": ("interleave", "score"),
    "reranker.backend": ("transformers", "lexical", "none"),
    "reranker.role": ("confidence", "rank"),
    "reranker.top_n": (1, 1000),
    "reranker.max_length": (16, 8192),
    "reranker.batch_size": (1, 1024),
    "agent.decompose": ("none", "llm"),
    "agent.max_subqueries": (1, 8),
    "agent.max_rounds": (1, 3),
    "agent.context_k": (1, 50),
    "agent.retry_context_k": (1, 50),
    "agent.context_tokens": (64, 32000),
    "generation.backend": ("transformers", "openai", "extractive"),
    "generation.dtype": ("float32", "bfloat16"),
    "generation.reasoning_effort": ("", "none", "minimal", "low", "medium", "high"),
    "generation.max_new_tokens": (1, 8192),
    "generation.temperature": (0.0, 2.0),
    "generation.top_p": (0.01, 1.0),
    "generation.timeout_s": (1.0, 3600.0),
    "generation.max_retries": (0, 10),
    "verification.backend": ("transformers", "lexical", "none"),
    "verification.entail_threshold": (0.0, 1.0),
    "verification.min_support": (0.0, 1.0),
    "verification.window_sentences": (1, 10),
    "verification.joint_sources": (1, 4),
    "verification.max_length": (16, 8192),
    "verification.batch_size": (1, 1024),
    "verification.on_unsupported": ("flag", "abstain"),
    "abstention.min_confidence": (0.0, 1.0),
    "guard.max_query_chars": (16, 100000),
    "guard.injection_policy": ("drop", "flag", "off"),
    "cache.max_entries": (1, 1000000),
    "cache.similarity": (0.5, 1.0),
    "cache.ttl_s": (0.0, 31536000.0),
    "runtime.threads": (0, 512),
    "server.port": (1, 65535),
    "server.max_concurrency": (1, 64),
    "server.queue_timeout_s": (0.0, 3600.0),
    "server.max_body_kb": (1, 1048576),
    "eval.bootstrap": (100, 100000),
    "eval.qa_per_type": (1, 100000),
    "eval.latency_queries": (1, 100000),
    "eval.dev_fraction": (0.05, 0.95),
}

BEIR_NAMES = ("scifact", "nfcorpus")


def _check_value(key: str, annotation: str, value: Any) -> Any:
    if annotation == "bool":
        if not isinstance(value, bool):
            raise ConfigError(f"{key} must be true or false, got {value!r}")
        return value
    if annotation == "int":
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigError(f"{key} must be an integer, got {value!r}")
    elif annotation == "float":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigError(f"{key} must be a number, got {value!r}")
        value = float(value)
    elif annotation == "str":
        if not isinstance(value, str):
            raise ConfigError(f"{key} must be a string, got {value!r}")
    elif annotation == "list[str]":
        if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
            raise ConfigError(f"{key} must be a list of strings, got {value!r}")
        value = list(value)
    rule = RULES.get(key)
    if rule is None:
        return value
    if isinstance(rule[0], str):
        if value not in rule:
            raise ConfigError(f"{key} must be one of {', '.join(rule)}, got {value!r}")
    elif not rule[0] <= value <= rule[1]:
        raise ConfigError(f"{key} must be between {rule[0]} and {rule[1]}, got {value!r}")
    return value


def _build_section(name: str, cls: type, raw: dict[str, Any]) -> Any:
    if not isinstance(raw, dict):
        raise ConfigError(f"[{name}] must be a table")
    known = {f.name: f for f in fields(cls)}
    unknown = sorted(set(raw) - set(known))
    if unknown:
        raise ConfigError(f"unknown key(s) in [{name}]: {', '.join(unknown)}")
    values = {}
    for key, value in raw.items():
        values[key] = _check_value(f"{name}.{key}", str(known[key].type), value)
    return cls(**values)


@dataclass(frozen=True)
class Config:
    paths: PathsConfig = field(default_factory=PathsConfig)
    ingest: IngestConfig = field(default_factory=IngestConfig)
    chunking: ChunkingConfig = field(default_factory=ChunkingConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    index: IndexConfig = field(default_factory=IndexConfig)
    bm25: BM25Config = field(default_factory=BM25Config)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    routing: RoutingConfig = field(default_factory=RoutingConfig)
    reranker: RerankerConfig = field(default_factory=RerankerConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    verification: VerificationConfig = field(default_factory=VerificationConfig)
    abstention: AbstentionConfig = field(default_factory=AbstentionConfig)
    guard: GuardConfig = field(default_factory=GuardConfig)
    cache: CacheConfig = field(default_factory=CacheConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    server: ServerConfig = field(default_factory=ServerConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    root: str = "."

    def __post_init__(self) -> None:
        c = self.chunking
        if c.min_tokens >= c.max_tokens:
            raise ConfigError("chunking.min_tokens must be smaller than chunking.max_tokens")
        r = self.retrieval
        if r.fused_k < r.final_k:
            raise ConfigError("retrieval.fused_k must be at least retrieval.final_k")
        if r.final_k < self.agent.context_k or r.final_k < self.agent.retry_context_k:
            raise ConfigError(
                "retrieval.final_k must cover agent.context_k and agent.retry_context_k"
            )
        if r.fusion in ("rrf", "weighted") and r.sparse_weight + r.dense_weight <= 0:
            raise ConfigError("retrieval weights cannot both be zero")
        if self.generation.backend == "openai" and not self.generation.api_base.startswith(
            ("http://", "https://")
        ):
            raise ConfigError("generation.api_base must be an http(s) URL")
        for name in self.eval.beir_datasets:
            if name not in BEIR_NAMES:
                raise ConfigError(
                    f"eval.beir_datasets supports {', '.join(BEIR_NAMES)}, got {name!r}"
                )
        for ext in self.ingest.extensions:
            if not ext.startswith("."):
                raise ConfigError(f"ingest.extensions entries must start with a dot, got {ext!r}")

    def path(self, value: str | Path) -> Path:
        p = Path(value).expanduser()
        return p if p.is_absolute() else (Path(self.root) / p).resolve()

    @property
    def data_dir(self) -> Path:
        return self.path(self.paths.data_dir)

    @property
    def models_dir(self) -> Path:
        return self.path(self.paths.models_dir)

    @property
    def index_dir(self) -> Path:
        return self.data_dir / "index"

    @property
    def store_path(self) -> Path:
        return self.data_dir / "store.sqlite"

    @property
    def reports_dir(self) -> Path:
        return self.data_dir / "reports"

    @property
    def logs_dir(self) -> Path:
        return self.data_dir / "logs"

    @property
    def datasets_dir(self) -> Path:
        return self.data_dir / "datasets"

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data.pop("root")
        return data

    def fingerprint(self, *sections: str) -> str:
        data = self.to_dict()
        if sections:
            data = {name: data[name] for name in sections}
        blob = json.dumps(data, sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()[:16]

    def override(self, updates: dict[str, Any]) -> Config:
        grouped: dict[str, dict[str, Any]] = {}
        for dotted, value in updates.items():
            if dotted.count(".") != 1:
                raise ConfigError(f"override keys look like section.key, got {dotted!r}")
            section, key = dotted.split(".")
            if section not in SECTIONS:
                raise ConfigError(f"unknown config section {section!r}")
            grouped.setdefault(section, {})[key] = value
        changes = {}
        for section, values in grouped.items():
            current = asdict(getattr(self, section))
            current.update(values)
            changes[section] = _build_section(section, SECTIONS[section], current)
        return replace(self, **changes)


def parse_override(text: str) -> tuple[str, Any]:
    if "=" not in text:
        raise ConfigError(f"expected section.key=value, got {text!r}")
    key, raw = text.split("=", 1)
    try:
        value = tomllib.loads(f"v = {raw}")["v"]
    except tomllib.TOMLDecodeError:
        value = raw
    return key.strip(), value


def from_dict(data: dict[str, Any], root: str | Path = ".") -> Config:
    unknown = sorted(set(data) - set(SECTIONS))
    if unknown:
        raise ConfigError(f"unknown config section(s): {', '.join(unknown)}")
    sections = {
        name: _build_section(name, cls, data.get(name, {})) for name, cls in SECTIONS.items()
    }
    return Config(**sections, root=str(Path(root).resolve()))


def load_config(
    path: str | Path | None = None, overrides: list[str] | dict[str, Any] | None = None
) -> Config:
    candidate = path or os.environ.get("HOPRAG_CONFIG")
    if candidate is None and Path("config.toml").is_file():
        candidate = "config.toml"
    if candidate is None:
        cfg = from_dict({}, Path.cwd())
    else:
        file = Path(candidate).expanduser().resolve()
        if not file.is_file():
            raise ConfigError(f"config file not found: {file}")
        with file.open("rb") as fh:
            try:
                data = tomllib.load(fh)
            except tomllib.TOMLDecodeError as exc:
                raise ConfigError(f"{file}: {exc}") from exc
        cfg = from_dict(data, file.parent)
    if overrides:
        items = overrides.items() if isinstance(overrides, dict) else map(parse_override, overrides)
        cfg = cfg.override(dict(items))
    return cfg
