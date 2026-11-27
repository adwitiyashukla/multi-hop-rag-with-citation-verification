from __future__ import annotations

import os
import threading
import zlib
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Protocol

import numpy as np

from hoprag.config import Config
from hoprag.text import terms, words
from hoprag.vectors import normalize_rows

WEIGHT_PATTERNS = [
    "*.json",
    "*.safetensors",
    "*.txt",
    "*.model",
    "*.jinja",
    "tokenizer*",
    "vocab*",
    "merges*",
]


class Embedder(Protocol):
    key: str
    dim: int

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray: ...

    def embed_queries(self, texts: Sequence[str]) -> np.ndarray: ...


class Reranker(Protocol):
    name: str

    def score(self, query: str, texts: Sequence[str]) -> np.ndarray: ...

    def probability(self, scores: np.ndarray) -> np.ndarray: ...


class EntailmentModel(Protocol):
    name: str

    def entailment(self, premises: Sequence[str], hypotheses: Sequence[str]) -> np.ndarray: ...


def resolve_model(model: str, revision: str, cfg: Config) -> Path:
    local = Path(model).expanduser()
    if local.is_dir():
        return local
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    from huggingface_hub import snapshot_download

    offline = cfg.runtime.offline or os.environ.get("HF_HUB_OFFLINE") == "1"
    path = snapshot_download(
        repo_id=model,
        revision=revision or None,
        cache_dir=str(cfg.models_dir),
        allow_patterns=WEIGHT_PATTERNS,
        local_files_only=offline,
    )
    return Path(path)


def _torch_setup(cfg: Config) -> None:
    import torch

    if cfg.runtime.threads > 0 and torch.get_num_threads() != cfg.runtime.threads:
        torch.set_num_threads(cfg.runtime.threads)
    from transformers.utils import logging as hf_logging

    hf_logging.set_verbosity_error()
    hf_logging.disable_progress_bar()


def _length_order(texts: Sequence[str]) -> np.ndarray:
    return np.argsort([-len(t) for t in texts], kind="stable")


class TransformersEmbedder:
    def __init__(
        self,
        path: Path,
        key: str,
        pooling: str,
        query_prefix: str,
        document_prefix: str,
        max_length: int,
        batch_size: int,
    ) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.model = AutoModel.from_pretrained(path, dtype=torch.float32).eval()
        self.key = key
        self.pooling = pooling
        self.query_prefix = query_prefix
        self.document_prefix = document_prefix
        self.max_length = min(
            max_length, getattr(self.model.config, "max_position_embeddings", 512)
        )
        self.batch_size = batch_size
        self.dim = int(self.model.config.hidden_size)
        self._lock = threading.Lock()

    def _encode(self, texts: Sequence[str], progress: Callable[[int], None] | None = None):
        torch = self.torch
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        order = _length_order(texts)
        with self._lock, torch.inference_mode():
            for i in range(0, len(texts), self.batch_size):
                idx = order[i : i + self.batch_size]
                batch = self.tokenizer(
                    [texts[j] for j in idx],
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                hidden = self.model(**batch).last_hidden_state
                if self.pooling == "cls":
                    pooled = hidden[:, 0]
                else:
                    mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                    pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
                out[idx] = pooled.float().numpy()
                if progress:
                    progress(len(idx))
        return normalize_rows(out)

    def embed_documents(self, texts: Sequence[str], progress=None) -> np.ndarray:
        return self._encode([self.document_prefix + t for t in texts], progress)

    def embed_queries(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode([self.query_prefix + t for t in texts])


class HashEmbedder:
    def __init__(self, dim: int = 1024) -> None:
        self.dim = dim
        self.key = f"hash-{dim}"

    def _vector(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        tokens = terms(text)
        features = Counter(tokens)
        features.update(f"{a}_{b}" for a, b in zip(tokens, tokens[1:], strict=False))
        for feature, count in features.items():
            h = zlib.crc32(feature.encode())
            sign = 1.0 if (h >> 31) & 1 else -1.0
            vec[h % self.dim] += sign * (1.0 + np.log(count))
        return vec

    def embed_documents(self, texts: Sequence[str], progress=None) -> np.ndarray:
        rows = np.stack([self._vector(t) for t in texts]) if texts else np.zeros((0, self.dim))
        if progress:
            progress(len(texts))
        return normalize_rows(rows)

    def embed_queries(self, texts: Sequence[str]) -> np.ndarray:
        return self.embed_documents(texts)


class TransformersReranker:
    def __init__(self, path: Path, name: str, max_length: int, batch_size: int) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            path, dtype=torch.float32
        ).eval()
        self.name = name
        self.max_length = min(
            max_length, getattr(self.model.config, "max_position_embeddings", 512)
        )
        self.batch_size = batch_size
        self._lock = threading.Lock()

    def score(self, query: str, texts: Sequence[str]) -> np.ndarray:
        torch = self.torch
        scores = np.zeros(len(texts), dtype=np.float32)
        order = _length_order(texts)
        with self._lock, torch.inference_mode():
            for i in range(0, len(texts), self.batch_size):
                idx = order[i : i + self.batch_size]
                batch = self.tokenizer(
                    [query] * len(idx),
                    [texts[j] for j in idx],
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                logits = self.model(**batch).logits
                scores[idx] = logits[:, 0].float().numpy()
        return scores

    def probability(self, scores: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.asarray(scores, dtype=np.float64)))


class LexicalReranker:
    name = "lexical"

    def score(self, query: str, texts: Sequence[str]) -> np.ndarray:
        q = set(terms(query))
        if not q:
            return np.zeros(len(texts), dtype=np.float32)
        out = np.zeros(len(texts), dtype=np.float32)
        for i, text in enumerate(texts):
            t = terms(text)
            overlap = len(q.intersection(t)) / len(q)
            out[i] = overlap / (1.0 + 0.001 * len(t))
        return out

    def probability(self, scores: np.ndarray) -> np.ndarray:
        return np.clip(np.asarray(scores, dtype=np.float64), 0.0, 1.0)


class TransformersNLI:
    def __init__(self, path: Path, name: str, max_length: int, batch_size: int) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            path, dtype=torch.float32
        ).eval()
        labels = {int(k): v.lower() for k, v in self.model.config.id2label.items()}
        matches = [i for i, label in labels.items() if label.startswith("entail")]
        if len(matches) != 1:
            raise ValueError(f"{name} has no entailment label: {labels}")
        self.entail_index = matches[0]
        self.name = name
        self.max_length = min(
            max_length, getattr(self.model.config, "max_position_embeddings", 512)
        )
        self.batch_size = batch_size
        self._lock = threading.Lock()

    def entailment(self, premises: Sequence[str], hypotheses: Sequence[str]) -> np.ndarray:
        torch = self.torch
        probs = np.zeros(len(premises), dtype=np.float32)
        order = _length_order(premises)
        with self._lock, torch.inference_mode():
            for i in range(0, len(premises), self.batch_size):
                idx = order[i : i + self.batch_size]
                batch = self.tokenizer(
                    [premises[j] for j in idx],
                    [hypotheses[j] for j in idx],
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                logits = self.model(**batch).logits.float()
                probs[idx] = torch.softmax(logits, dim=-1)[:, self.entail_index].numpy()
        return probs


class LexicalNLI:
    name = "lexical"

    def entailment(self, premises: Sequence[str], hypotheses: Sequence[str]) -> np.ndarray:
        out = np.zeros(len(premises), dtype=np.float32)
        for i, (premise, hypothesis) in enumerate(zip(premises, hypotheses, strict=True)):
            h = set(terms(hypothesis))
            if not h:
                continue
            p = set(terms(premise))
            coverage = len(h & p) / len(h)
            negation = {"not", "no", "never"}
            flipped = bool(negation & set(words(hypothesis))) != bool(
                negation & set(words(premise))
            )
            out[i] = coverage * (0.5 if flipped else 1.0)
        return out


class ModelHub:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self._lock = threading.Lock()
        self._embedder: Embedder | None = None
        self._reranker: Reranker | None = None
        self._nli: EntailmentModel | None = None
        self._loaded_reranker = False
        self._loaded_nli = False

    def embedding_key(self) -> str:
        e = self.cfg.embedding
        if e.backend == "hash":
            return f"hash-{e.hash_dim}"
        return "|".join([e.model, e.revision, e.pooling, e.document_prefix, str(e.max_length)])

    @property
    def embedder(self) -> Embedder:
        with self._lock:
            if self._embedder is None:
                e = self.cfg.embedding
                if e.backend == "hash":
                    self._embedder = HashEmbedder(e.hash_dim)
                else:
                    _torch_setup(self.cfg)
                    path = resolve_model(e.model, e.revision, self.cfg)
                    self._embedder = TransformersEmbedder(
                        path,
                        self.embedding_key(),
                        e.pooling,
                        e.query_prefix,
                        e.document_prefix,
                        e.max_length,
                        e.batch_size,
                    )
            return self._embedder

    @property
    def reranker(self) -> Reranker | None:
        with self._lock:
            if not self._loaded_reranker:
                r = self.cfg.reranker
                if r.backend == "lexical":
                    self._reranker = LexicalReranker()
                elif r.backend == "transformers":
                    _torch_setup(self.cfg)
                    path = resolve_model(r.model, r.revision, self.cfg)
                    self._reranker = TransformersReranker(path, r.model, r.max_length, r.batch_size)
                self._loaded_reranker = True
            return self._reranker

    @property
    def nli(self) -> EntailmentModel | None:
        with self._lock:
            if not self._loaded_nli:
                v = self.cfg.verification
                if v.backend == "lexical":
                    self._nli = LexicalNLI()
                elif v.backend == "transformers":
                    _torch_setup(self.cfg)
                    path = resolve_model(v.model, v.revision, self.cfg)
                    self._nli = TransformersNLI(path, v.model, v.max_length, v.batch_size)
                self._loaded_nli = True
            return self._nli

    def warm(self) -> list[str]:
        loaded = [type(self.embedder).__name__]
        for model in (self.reranker, self.nli):
            if model is not None:
                loaded.append(type(model).__name__)
        return loaded

    def share_with(self, cfg: Config) -> ModelHub:
        hub = ModelHub(cfg)
        if self._embedder is not None and hub.embedding_key() == self.embedding_key():
            hub._embedder = self._embedder
        same_rr = (cfg.reranker.backend, cfg.reranker.model) == (
            self.cfg.reranker.backend,
            self.cfg.reranker.model,
        )
        if self._loaded_reranker and same_rr:
            hub._reranker, hub._loaded_reranker = self._reranker, True
        same_nli = (cfg.verification.backend, cfg.verification.model) == (
            self.cfg.verification.backend,
            self.cfg.verification.model,
        )
        if self._loaded_nli and same_nli:
            hub._nli, hub._loaded_nli = self._nli, True
        return hub


def download_models(cfg: Config, which: Sequence[str]) -> dict[str, str]:
    targets = {
        "embedding": (cfg.embedding.backend == "transformers", cfg.embedding),
        "reranker": (cfg.reranker.backend == "transformers", cfg.reranker),
        "verification": (cfg.verification.backend == "transformers", cfg.verification),
        "generation": (cfg.generation.backend == "transformers", cfg.generation),
    }
    done = {}
    for name in which:
        enabled, section = targets[name]
        if not enabled:
            continue
        path = resolve_model(section.model, section.revision, cfg)
        done[name] = str(path)
    return done
