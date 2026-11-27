import numpy as np
import pytest

from hoprag.llm import TransformersLLM, build_llm
from hoprag.models import (
    HashEmbedder,
    LexicalNLI,
    LexicalReranker,
    ModelHub,
    TransformersEmbedder,
    TransformersNLI,
    TransformersReranker,
    download_models,
    resolve_model,
)
from hoprag.prompts import Source, answer_prompt

pytest.importorskip("torch")

TEXTS = ["the trial of the crypto founder", "uber revenue", "storm on the coast today", "a"]


@pytest.mark.parametrize("pooling", ["cls", "mean"])
def test_transformers_embedder(tiny_models, pooling):
    embedder = TransformersEmbedder(tiny_models["embedder"], "tiny", pooling, "query: ", "", 64, 2)
    docs = embedder.embed_documents(TEXTS)
    assert docs.shape == (4, embedder.dim) and embedder.dim == 32
    assert np.allclose(np.linalg.norm(docs, axis=1), 1.0, atol=1e-5)
    single = embedder.embed_documents([TEXTS[2]])
    assert np.allclose(single[0], docs[2], atol=1e-5)
    queries = embedder.embed_queries(["uber revenue"])
    assert not np.allclose(queries[0], docs[1])
    ticks = []
    embedder.embed_documents(TEXTS, progress=ticks.append)
    assert sum(ticks) == 4


def test_transformers_reranker_is_order_independent(tiny_models):
    reranker = TransformersReranker(tiny_models["reranker"], "tiny", 64, 3)
    scores = reranker.score("crypto trial", TEXTS)
    reversed_scores = reranker.score("crypto trial", TEXTS[::-1])
    assert scores.shape == (4,)
    assert np.allclose(scores, reversed_scores[::-1], atol=1e-5)
    probs = reranker.probability(scores)
    assert ((probs > 0) & (probs < 1)).all()
    assert reranker.score("q", []).shape == (0,)


def test_transformers_nli_finds_entailment_label(tiny_models):
    nli = TransformersNLI(tiny_models["nli"], "tiny", 64, 2)
    assert nli.entail_index == 1
    probs = nli.entailment(TEXTS, ["uber made money"] * 4)
    assert probs.shape == (4,)
    assert ((probs >= 0) & (probs <= 1)).all()


def test_nli_without_entailment_label_is_rejected(tiny_models, tmp_path):
    from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

    config = AutoConfig.from_pretrained(tiny_models["nli"])
    config.id2label = {0: "a", 1: "b", 2: "c"}
    config.label2id = {"a": 0, "b": 1, "c": 2}
    model = AutoModelForSequenceClassification.from_config(config)
    model.save_pretrained(tmp_path)
    AutoTokenizer.from_pretrained(tiny_models["nli"]).save_pretrained(tmp_path)
    with pytest.raises(ValueError, match="entailment"):
        TransformersNLI(tmp_path, "broken", 64, 2)


def test_offline_backends():
    hashed = HashEmbedder(64)
    vectors = hashed.embed_documents(["uber revenue grew", "uber revenue grew", "storm"])
    assert np.allclose(vectors[0], vectors[1])
    assert vectors[0] @ vectors[2] < 0.5
    assert hashed.embed_documents([]).shape == (0, 64)
    lexical = LexicalReranker()
    scores = lexical.score("uber revenue", ["uber revenue grew", "storm"])
    assert scores[0] > scores[1] == 0
    assert lexical.score("the of", ["x"]).tolist() == [0.0]
    nli = LexicalNLI()
    probs = nli.entailment(
        ["uber revenue grew", "uber revenue did not grow"], ["uber revenue grew"] * 2
    )
    assert probs[0] == 1.0 and probs[1] < probs[0]


def test_model_hub_with_local_models(cfg, tiny_models):
    local = cfg.override(
        {
            "embedding.backend": "transformers",
            "embedding.model": tiny_models["embedder"],
            "embedding.max_length": 64,
            "reranker.backend": "transformers",
            "reranker.model": tiny_models["reranker"],
            "verification.backend": "transformers",
            "verification.model": tiny_models["nli"],
        }
    )
    hub = ModelHub(local)
    assert isinstance(hub.embedder, TransformersEmbedder)
    assert isinstance(hub.reranker, TransformersReranker)
    assert isinstance(hub.nli, TransformersNLI)
    assert hub.warm() == ["TransformersEmbedder", "TransformersReranker", "TransformersNLI"]
    shared = hub.share_with(local.override({"retrieval.final_k": 20}))
    assert shared.embedder is hub.embedder and shared.reranker is hub.reranker
    other = hub.share_with(
        local.override({"reranker.backend": "none", "embedding.pooling": "mean"})
    )
    assert other.reranker is None
    assert other.embedding_key() != hub.embedding_key()
    assert resolve_model(tiny_models["llm"], "", local).name == "llm"
    none_hub = ModelHub(cfg.override({"reranker.backend": "none", "verification.backend": "none"}))
    assert none_hub.reranker is None and none_hub.nli is None


def test_download_skips_non_transformer_backends(cfg):
    assert download_models(cfg, ["embedding", "reranker", "verification", "generation"]) == {}


def test_transformers_llm_generates_and_streams(cfg, tiny_models):
    local = cfg.override(
        {
            "generation.backend": "transformers",
            "generation.model": tiny_models["llm"],
            "generation.max_new_tokens": 8,
        }
    )
    llm = build_llm(local)
    assert isinstance(llm, TransformersLLM)
    prompt = answer_prompt(
        "who won?", [Source(1, 0, "title", "src", "2023-01-01", "the team won the game")]
    )
    assert llm.count_tokens(prompt) > 10
    text = llm.complete(prompt, 8)
    assert isinstance(text, str)
    streamed = "".join(llm.stream(prompt, 8))
    assert streamed.strip() == text.strip()
    sampled = TransformersLLM(tiny_models["llm"], "tiny", "bfloat16", 0.8, 0.9, 1)
    assert isinstance(sampled.complete(prompt, 4), str)
    first = sampled.stream(prompt, 16)
    next(first, None)
    first.close()
    assert isinstance(llm.complete(prompt, 2), str)
