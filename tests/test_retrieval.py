from datetime import date

import numpy as np
import pytest

from hoprag.index import IndexSnapshot
from hoprag.models import ModelHub
from hoprag.retrieval import Hit, Retriever, merge_routes, mmr_select, rrf_fuse, weighted_fuse
from hoprag.routing import Route, SourceMatcher, plan_routes
from tests.conftest import FTX_QUESTION

SOURCES = [
    "TechCrunch",
    "The Verge",
    "The Age",
    "The Guardian",
    "Cnbc | World Business News Leader",
    "FOX News - Health",
    "FOX News - Lifestyle",
    "The Independent - Sports",
    "The New York Times",
    "Wide World Of Sports",
]


@pytest.fixture
def matcher():
    return SourceMatcher(SOURCES)


def found(matcher, text):
    return [m.sources for m in matcher.find(text)]


def test_exact_names_and_aliases(matcher):
    assert found(matcher, "as reported by The Verge and TechCrunch") == [
        ("The Verge",),
        ("TechCrunch",),
    ]
    assert found(matcher, "the Cnbc | World Business News Leader report") == [
        ("Cnbc | World Business News Leader",)
    ]
    assert found(matcher, "a CNBC story") == [("Cnbc | World Business News Leader",)]
    assert found(matcher, "a FOX News segment") == [("FOX News - Health", "FOX News - Lifestyle")]
    assert found(matcher, "a New York Times piece and a Guardian report") == [
        ("The New York Times",),
        ("The Guardian",),
    ]
    assert found(matcher, "on Wide World of Sports") == [("Wide World Of Sports",)]


def test_common_phrases_do_not_match(matcher):
    assert found(matcher, "at the age of 30 the verge of tears") == []
    assert found(matcher, "techcrunchy snacks") == []
    assert found(matcher, "Independent voters") == []


def test_longest_match_wins(matcher):
    mentions = matcher.find("The Independent - Sports article")
    assert [m.sources for m in mentions] == [("The Independent - Sports",)]
    assert mentions[0].exact


def dates_by_source():
    oct13 = date(2023, 10, 13).toordinal()
    nov7 = date(2023, 11, 7).toordinal()
    return {"TechCrunch": {oct13, nov7}, "The Verge": {oct13 + 1}}


def test_routes_pair_dates_with_sources(matcher):
    query = (
        "Between the TechCrunch report published on October 13, 2023, and the TechCrunch "
        "report published on November 7, 2023, and The Verge story on October 13, 2023, "
        "what changed?"
    )
    routes = plan_routes(query, matcher, dates_by_source(), max_routes=4)
    labels = [r.label for r in routes]
    assert labels == [
        "TechCrunch @ 2023-10-13",
        "TechCrunch @ 2023-11-07",
        "The Verge @ 2023-10-14",
        "global",
    ]
    assert routes[-1].is_global


def test_routes_without_dates_and_repeated_mentions(matcher):
    query = "Did TechCrunch, TechCrunch again and The Verge agree?"
    routes = plan_routes(query, matcher, dates_by_source(), use_dates=False, global_route=False)
    assert [(r.sources, r.weight) for r in routes] == [
        (("TechCrunch",), 2),
        (("The Verge",), 1),
    ]


def test_route_limits_and_fallbacks(matcher):
    assert plan_routes("nothing to see", matcher, {}, global_route=False) == [Route()]
    many = "TechCrunch The Verge The Age The Guardian The New York Times"
    routes = plan_routes(many, matcher, {}, max_routes=2)
    assert len(routes) == 3 and routes[-1].is_global
    loose = plan_routes("what happened on November 7, 2023?", matcher, dates_by_source())
    assert loose[0].dates == (date(2023, 11, 7).toordinal(),)
    assert plan_routes("TechCrunch on June 1, 2020", matcher, dates_by_source())[0].dates == ()


def test_rrf_and_weighted_fusion():
    fused = rrf_fuse([(np.array([1, 2, 3]), 1.0), (np.array([3, 1]), 1.0)], k=60)
    assert fused[1] == pytest.approx(1 / 61 + 1 / 62)
    assert fused[3] == pytest.approx(1 / 63 + 1 / 61)
    assert max(fused, key=fused.get) == 1
    weighted = weighted_fuse(
        [
            (np.array([1, 2]), np.array([10.0, 0.0]), 1.0),
            (np.array([2, 3]), np.array([0.9, 0.1]), 2.0),
        ]
    )
    assert weighted == pytest.approx({1: 1.0, 2: 2.0, 3: 0.0})
    assert rrf_fuse([(np.array([1]), 0.0)], k=60) == {}


def test_mmr_prefers_diverse_items():
    similarity = np.array([[1.0, 0.99, 0.1], [0.99, 1.0, 0.1], [0.1, 0.1, 1.0]])
    relevance = np.array([1.0, 0.95, 0.6])
    assert mmr_select([10, 11, 12], relevance, similarity, 2, lam=1.0) == [0, 1]
    assert mmr_select([10, 11, 12], relevance, similarity, 2, lam=0.5) == [0, 2]
    assert mmr_select([], relevance, similarity, 2, lam=0.5) == []


class _Snap:
    def __init__(self, doc_of):
        self.doc_of = np.asarray(doc_of)


def test_interleave_merge_covers_every_route():
    snap = _Snap([0, 0, 1, 2, 3, 4])
    per_route = [
        [Hit(0, 5.0), Hit(1, 4.0)],
        [Hit(2, 9.0), Hit(3, 1.0)],
        [Hit(1, 8.0), Hit(4, 7.0), Hit(5, 6.0)],
    ]
    routes = [Route(("A",), weight=1), Route(("B",), weight=1), Route()]
    merged = merge_routes(per_route, routes, 4, snap)
    assert [h.row for h in merged] == [2, 0, 4, 3]
    merged = merge_routes(per_route, routes, 10, snap)
    assert sorted(h.row for h in merged) == [0, 1, 2, 3, 4, 5]
    assert [h.row for h in merge_routes(per_route[:1], routes[:1], 1, snap)] == [0]
    by_score = merge_routes(per_route, routes, 3, snap, mode="score")
    assert [h.row for h in by_score] == [2, 1, 0]


def test_route_weight_takes_more_from_that_route():
    snap = _Snap([0, 1, 2, 3])
    per_route = [[Hit(0, 3.0), Hit(1, 2.0), Hit(2, 1.0)], [Hit(3, 0.5)]]
    routes = [Route(("A",), weight=2), Route(("B",), weight=1)]
    assert [h.row for h in merge_routes(per_route, routes, 3, snap)] == [0, 1, 3]


def test_retriever_finds_both_sources(indexed):
    snap = IndexSnapshot.load(indexed.index_dir)
    retriever = Retriever(snap, ModelHub(indexed), indexed)
    routes = retriever.plan(FTX_QUESTION)
    assert [r.label for r in routes] == ["The Verge", "TechCrunch", "global"]
    result = retriever.search(FTX_QUESTION)
    docs = [snap.chunks[h.row].doc_id for h in result.hits]
    assert set(docs[:2]) == {"tc-ftx", "verge-ftx"}
    assert all(h.rerank is not None for h in result.hits[:2])
    assert 0 < result.confidence <= 1


def test_reranker_role_scores_or_reorders(indexed):
    snap = IndexSnapshot.load(indexed.index_dir)
    scored = Retriever(snap, ModelHub(indexed), indexed)
    plain = scored.with_config(indexed.override({"reranker.backend": "none"}))
    ranked = scored.with_config(indexed.override({"reranker.role": "rank"}))
    question = "What did prosecutors say about the FTX founder?"
    base = plain.search(question)
    kept = scored.search(question)
    sorted_hits = ranked.search(question)
    assert [h.row for h in kept.hits] == [h.row for h in base.hits]
    assert all(h.rerank is None for h in base.hits) and base.confidence == 1.0
    assert all(h.rerank is not None for h in kept.hits)
    assert [h.score for h in kept.hits] == [h.score for h in base.hits]
    assert 0 < kept.confidence < 1
    top = [h.rerank for h in sorted_hits.per_route[0][:3]]
    assert top == sorted(top, reverse=True)
    assert sorted_hits.per_route[0][0].score == sorted_hits.per_route[0][0].rerank


@pytest.mark.parametrize("fusion", ["sparse", "dense", "rrf", "weighted"])
def test_every_fusion_mode_returns_hits(indexed, fusion):
    cfg = indexed.override({"retrieval.fusion": fusion, "reranker.backend": "none"})
    snap = IndexSnapshot.load(indexed.index_dir)
    retriever = Retriever(snap, ModelHub(cfg), cfg)
    result = retriever.search("Uber revenue in the third quarter")
    assert result.hits
    assert snap.chunks[result.hits[0].row].doc_id == "tc-uber-q3"
    assert result.confidence == 1.0


def test_routing_can_be_disabled_and_broadened(indexed):
    snap = IndexSnapshot.load(indexed.index_dir)
    off = indexed.override({"routing.enabled": False})
    assert Retriever(snap, ModelHub(off), off).plan(FTX_QUESTION) == [Route()]
    narrow = indexed.override({"routing.global_route": False})
    retriever = Retriever(snap, ModelHub(narrow), narrow)
    query = "What did TechCrunch report on October 13, 2023 about Uber?"
    assert retriever.plan(query)[0].dates
    broad = retriever.plan(query, broaden=True)
    assert not broad[0].dates and broad[-1].is_global
