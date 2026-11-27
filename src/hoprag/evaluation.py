from __future__ import annotations

import math
import re
import string
from collections.abc import Sequence

import numpy as np

from hoprag.prompts import INSUFFICIENT

_ARTICLES = re.compile(r"\b(a|an|the)\b")
_PUNCT = str.maketrans("", "", string.punctuation)


def compact(text: str) -> str:
    return text.replace(" ", "").replace("\n", "")


def official_retrieval_scores(retrieved: Sequence[str], gold: Sequence[str]) -> dict[str, float]:
    gold_c = [compact(g) for g in gold]
    ret_c = [compact(r) for r in retrieved]
    hits10 = hits4 = False
    first = None
    found: list[str] = []
    ap = 0.0
    for rank, item in enumerate(ret_c[:11], start=1):
        if rank > 10 or not any(g in item for g in gold_c):
            continue
        hits10 = True
        first = first or rank
        hits4 = hits4 or rank <= 4
        fresh = 0
        for g in gold_c:
            if g in item and g not in found:
                fresh += 1
                found.append(g)
        ap += fresh / rank
    return {
        "hits@10": float(hits10),
        "hits@4": float(hits4),
        "map@10": ap / min(len(gold_c), 10) if gold_c else 0.0,
        "mrr@10": 1.0 / first if first else 0.0,
    }


def evidence_recall(ranked_docs: Sequence[str], gold_docs: set[str], k: int) -> float:
    if not gold_docs:
        return 0.0
    return len(gold_docs & set(ranked_docs[:k])) / len(gold_docs)


def full_coverage(ranked_docs: Sequence[str], gold_docs: set[str], k: int) -> float:
    return float(bool(gold_docs) and gold_docs <= set(ranked_docs[:k]))


def ndcg_at_k(ranked: Sequence[str], qrels: dict[str, int], k: int) -> float:
    dcg = sum(qrels.get(doc, 0) / math.log2(i + 2) for i, doc in enumerate(ranked[:k]))
    ideal = sorted((v for v in qrels.values() if v > 0), reverse=True)[:k]
    idcg = sum(v / math.log2(i + 2) for i, v in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0


def recall_at_k(ranked: Sequence[str], qrels: dict[str, int], k: int) -> float:
    relevant = {d for d, v in qrels.items() if v > 0}
    if not relevant:
        return 0.0
    return len(relevant & set(ranked[:k])) / len(relevant)


def mrr_at_k(ranked: Sequence[str], qrels: dict[str, int], k: int) -> float:
    for i, doc in enumerate(ranked[:k], start=1):
        if qrels.get(doc, 0) > 0:
            return 1.0 / i
    return 0.0


def normalize_answer(text: str) -> str:
    text = text.lower().translate(_PUNCT)
    return " ".join(_ARTICLES.sub(" ", text).split())


def is_abstention(text: str) -> bool:
    return normalize_answer(text).startswith(normalize_answer(INSUFFICIENT))


def answer_correct(pred: str, gold: str) -> bool:
    p, g = normalize_answer(pred), normalize_answer(gold)
    if is_abstention(gold):
        return is_abstention(pred)
    if is_abstention(pred) or not p:
        return False
    if g in ("yes", "no"):
        return p.split()[0] == g
    if p == g:
        return True
    p_tokens, g_tokens = p.split(), g.split()
    return set(g_tokens) <= set(p_tokens) and len(p_tokens) <= len(g_tokens) + 4


def official_lenient_correct(pred: str, gold: str) -> bool:
    return bool(set(pred.lower().split()) & set(gold.lower().split()))


def exact_match(pred: str, gold: str) -> bool:
    return normalize_answer(pred) == normalize_answer(gold)


def token_f1(pred: str, gold: str) -> float:
    p, g = normalize_answer(pred).split(), normalize_answer(gold).split()
    if not p or not g:
        return float(p == g)
    common = sum(min(p.count(t), g.count(t)) for t in set(p) & set(g))
    if common == 0:
        return 0.0
    precision, recall = common / len(p), common / len(g)
    return 2 * precision * recall / (precision + recall)


def bootstrap_ci(
    values: Sequence[float], samples: int = 2000, seed: int = 7, alpha: float = 0.05
) -> tuple[float, float, float]:
    data = np.asarray(values, dtype=np.float64)
    if data.size == 0:
        return 0.0, 0.0, 0.0
    rng = np.random.default_rng(seed)
    means = np.empty(samples)
    for start in range(0, samples, 256):
        stop = min(samples, start + 256)
        idx = rng.integers(0, data.size, size=(stop - start, data.size))
        means[start:stop] = data[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(data.mean()), float(lo), float(hi)


def paired_permutation_test(
    a: Sequence[float], b: Sequence[float], samples: int = 2000, seed: int = 7
) -> float:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    if diff.size == 0 or np.allclose(diff, 0):
        return 1.0
    observed = abs(diff.mean())
    rng = np.random.default_rng(seed)
    extreme = 0
    for start in range(0, samples, 256):
        n = min(256, samples - start)
        signs = rng.choice((-1.0, 1.0), size=(n, diff.size))
        extreme += int((np.abs((signs * diff).mean(axis=1)) >= observed - 1e-12).sum())
    return (extreme + 1) / (samples + 1)


def auroc(scores: Sequence[float], labels: Sequence[int]) -> float | None:
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    pos, neg = int(y.sum()), int((1 - y).sum())
    if pos == 0 or neg == 0:
        return None
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty_like(s)
    sorted_s = s[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return float((ranks[y == 1].sum() - pos * (pos + 1) / 2.0) / (pos * neg))


def percentile(values: Sequence[float], q: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=np.float64), q)) if len(values) else 0.0


def binary_prf(predicted: Sequence[bool], actual: Sequence[bool]) -> dict[str, float]:
    tp = sum(p and a for p, a in zip(predicted, actual, strict=True))
    fp = sum(p and not a for p, a in zip(predicted, actual, strict=True))
    fn = sum(a and not p for p, a in zip(predicted, actual, strict=True))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}
