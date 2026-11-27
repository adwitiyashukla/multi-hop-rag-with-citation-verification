import json

import pytest

from hoprag.guard import GuardError
from hoprag.index import IndexSnapshot
from hoprag.ingest import Ingestor
from hoprag.pipeline import Engine
from hoprag.prompts import INSUFFICIENT
from tests.conftest import FTX_QUESTION, NULL_QUESTION


class ScriptedLLM:
    name = "scripted"

    def __init__(self, replies):
        self.replies = list(replies)
        self.prompts = []

    def complete(self, prompt, max_new_tokens):
        self.prompts.append(prompt)
        return self.replies.pop(0) if self.replies else "Answer: Insufficient information"

    def stream(self, prompt, max_new_tokens):
        text = self.complete(prompt, max_new_tokens)
        for i in range(0, len(text), 5):
            yield text[i : i + 5]


def test_answer_with_citations(engine):
    result = engine.answer(FTX_QUESTION)
    assert result.answer == "Sam Bankman-Fried"
    assert not result.abstained
    assert result.citations
    assert {c.doc_id for c in result.sources[:2]} == {"tc-ftx", "verge-ftx"}
    assert result.citations[0].doc_id in {"tc-ftx", "verge-ftx"}
    assert result.verification["passed"]
    assert result.routes == ["The Verge", "TechCrunch", "global"]
    assert result.rounds == 1
    stages = {span["name"] for span in result.trace}
    assert {"embed_query", "retrieve", "generate", "verify"} <= stages
    assert result.index_version == engine.snapshot.version


def test_unanswerable_question_abstains(engine):
    result = engine.answer(NULL_QUESTION)
    assert result.abstained
    assert result.answer == INSUFFICIENT
    assert result.citations == []
    assert result.abstain_reason == "model_insufficient"
    assert result.rounds == 2


def test_low_confidence_skips_generation(indexed):
    llm = ScriptedLLM(["Answer: should not be used"])
    strict = indexed.override({"abstention.min_confidence": 0.99})
    result = Engine(strict, llm=llm).answer("What did Uber announce about safety?")
    assert result.abstained and result.abstain_reason == "low_confidence"
    assert llm.prompts == []
    assert result.sources


def test_second_round_recovers(indexed):
    llm = ScriptedLLM(
        [
            "Answer: Insufficient information",
            "Answer: 9.3 billion dollars\nWhy: Uber reported revenue of 9.3 billion dollars [1].",
        ]
    )
    result = Engine(indexed, llm=llm).answer("How much revenue did Uber report?")
    assert result.rounds == 2
    assert not result.abstained
    assert result.answer == "9.3 billion dollars"
    assert [a["insufficient"] for a in result.attempts] == [True, False]
    assert result.attempts[1]["answer"] == "9.3 billion dollars"
    assert len(llm.prompts[1].sources) >= len(llm.prompts[0].sources)


def test_citations_are_replaced_by_verified_evidence(indexed):
    question = "How much revenue did Uber report?"
    probe = ScriptedLLM(["Answer: Insufficient information"] * 2)
    Engine(indexed, llm=probe).answer(question)
    sources = probe.prompts[0].sources
    right = next(s.n for s in sources if "9.3 billion" in s.text)
    wrong = next(s.n for s in sources if s.n != right)
    reply = (
        f"Answer: 9.3 billion dollars\nWhy: Uber reported revenue of 9.3 billion dollars [{wrong}]."
    )
    result = Engine(indexed, llm=ScriptedLLM([reply])).answer(question)
    check = result.verification["sentences"][0]
    assert result.verification["passed"] and result.rounds == 1
    assert check["citations"] == [wrong] and right in check["evidence"]
    assert right in [c.n for c in result.citations]
    assert wrong not in [c.n for c in result.citations]


def test_unsupported_answer_is_flagged_or_abstained(indexed):
    reply = "Answer: Yes\nWhy: The storm destroyed the Nike factory in Ohio [1]."
    flag = Engine(indexed, llm=ScriptedLLM([reply, reply])).answer("Did Nike lose money?")
    assert not flag.abstained
    assert flag.verification["passed"] is False
    assert flag.rounds == 2
    strict = indexed.override({"verification.on_unsupported": "abstain"})
    result = Engine(strict, llm=ScriptedLLM([reply, reply])).answer("Did Nike lose money?")
    assert result.abstained and result.abstain_reason == "unsupported"


def test_single_round_setting(indexed):
    one = indexed.override({"agent.max_rounds": 1})
    llm = ScriptedLLM(["Answer: Insufficient information", "Answer: never"])
    result = Engine(one, llm=llm).answer("How much revenue did Uber report?")
    assert result.rounds == 1 and result.abstained
    assert len(llm.prompts) == 1


def test_cache_returns_same_answer(engine):
    first = engine.answer(FTX_QUESTION)
    second = engine.answer(FTX_QUESTION)
    assert second.cached and not first.cached
    assert second.answer == first.answer
    assert second.citations == first.citations
    assert second.request_id != first.request_id
    third = engine.answer(FTX_QUESTION, use_cache=False)
    assert not third.cached
    engine.reload(IndexSnapshot.load(engine.cfg.index_dir))
    assert not engine.answer(FTX_QUESTION).cached


def test_stream_events_in_order(engine):
    events = list(engine.stream(FTX_QUESTION))
    kinds = [e["event"] for e in events]
    assert kinds[0] == "sources"
    assert kinds[-1] == "done"
    assert "token" in kinds
    text = "".join(e["data"]["text"] for e in events if e["event"] == "token")
    assert text.startswith("Answer: Sam Bankman-Fried")
    assert events[-1]["data"]["answer"] == "Sam Bankman-Fried"
    cached = list(engine.stream(FTX_QUESTION))
    assert [e["event"] for e in cached] == ["sources", "done"]
    assert cached[-1]["data"]["cached"] is True


def test_stream_reports_errors(engine):
    events = list(engine.stream("   "))
    assert events == [{"event": "error", "data": {"message": "question is empty"}}]
    with pytest.raises(GuardError):
        engine.answer("")


def test_closed_book_mode(indexed):
    llm = ScriptedLLM(["Answer: Paris\nWhy: common knowledge"])
    result = Engine(indexed, llm=llm).answer("Capital of France?", mode="closed_book")
    assert result.answer == "Paris"
    assert result.sources == [] and result.routes == []
    assert "Sources" not in llm.prompts[0].messages[1]["content"]


def test_llm_decomposition_adds_subqueries(indexed):
    decompose = indexed.override({"agent.decompose": "llm"})
    llm = ScriptedLLM(
        [
            "Uber third quarter revenue report\nNike quarterly net income decrease",
            "Answer: Yes\nWhy: Uber reported revenue of 9.3 billion dollars [1].",
        ]
    )
    result = Engine(decompose, llm=llm).answer("Did Uber and Nike both report results?")
    assert result.subqueries == [
        "Uber third quarter revenue report",
        "Nike quarterly net income decrease",
    ]
    assert llm.prompts[0].task == "decompose"
    docs = {c.doc_id for c in result.sources}
    assert {"tc-uber-q3", "cnbc-nike"} <= docs


def test_flagged_chunks_are_dropped_or_marked(indexed):
    question = "What happened with the storm on the south coast?"
    dropped = Engine(indexed).answer(question)
    assert "guardian-storm" not in {c.doc_id for c in dropped.sources}
    flag_cfg = indexed.override({"guard.injection_policy": "flag"})
    llm = ScriptedLLM(["Answer: roads closed\nWhy: A storm closed several roads [1]."])
    flagged = Engine(flag_cfg, llm=llm).answer(question)
    storm = [s for s in llm.prompts[0].sources if s.row >= 0 and "storm" in s.text.lower()]
    assert storm and storm[0].text.startswith("[this source contains")
    assert "guardian-storm" in {c.doc_id for c in flagged.sources}


def test_context_budget_limits_sources(indexed):
    tight = indexed.override({"agent.context_tokens": 64})
    result = Engine(tight).answer(FTX_QUESTION)
    assert 1 <= len(result.sources) <= 2


def test_query_log_is_redacted(engine):
    engine.answer("Email me at jane@example.com about the Uber revenue")
    path = engine.cfg.logs_dir / "queries.jsonl"
    record = json.loads(path.read_text().splitlines()[-1])
    assert "[EMAIL]" in record["question"]
    assert "jane@" not in record["question"]
    assert set(record["stages"]) >= {"retrieve", "generate"}


def test_logging_can_be_disabled(indexed):
    quiet = indexed.override({"runtime.log_queries": False})
    Engine(quiet).answer(FTX_QUESTION)
    assert not (quiet.logs_dir / "queries.jsonl").exists()


def test_engine_warm_and_reload_new_documents(indexed, docs):
    engine = Engine(indexed)
    assert engine.warm() == ["HashEmbedder", "LexicalReranker", "LexicalNLI", "ExtractiveLLM"]
    extra = docs[0].__class__(
        doc_id="new-doc",
        title="Apple unveils a folding phone",
        body="Apple unveiled a folding phone called the Fold One on Monday.",
        source="The Verge",
        published_at="2023-12-01",
    )
    Ingestor(indexed).ingest([*docs, extra])
    engine.reload(IndexSnapshot.load(indexed.index_dir))
    result = engine.answer("What folding phone did Apple unveil?")
    assert "new-doc" in {c.doc_id for c in result.sources}
