# Multi-hop RAG with citation verification

`hoprag` answers questions that need facts from more than one document. It finds the evidence with hybrid search and source routing, and it refuses to answer when nothing relevant comes back. A small local LLM writes a short answer with citations, and an NLI model checks each claim in that answer against the retrieved text.

## How it works

```mermaid
flowchart TD
    Q["Question"] --> R["Router: find publishers and dates named in the question"]
    R --> S["Per route: BM25 and dense search, fused with RRF"]
    S --> M["Interleave the routes, one document at a time"]
    M --> X{"Cross-encoder confidence at least 0.1?"}
    X -- "no, second round" --> REF["Refuse to answer"]
    X -- "no, first round" --> B["Retry: broader routes, more passages"]
    X -- yes --> L["LLM writes Answer and Why with citation numbers"]
    L --> V{"NLI check: are the claims supported by the passages?"}
    V -- "no, first round" --> B
    V -- "no, second round" --> FLAG["Answer flagged as unverified"]
    V -- yes --> OUT["Answer with verified citations"]
    B --> S
```

- Ingest splits documents into passages of up to 256 tokens and indexes them twice, in a BM25 index written for this project and with `BAAI/bge-small-en-v1.5` embeddings.
- The router finds publisher names and dates in the question. Each publisher gets its own filtered search, narrowed by date when the question gives one, and one unfiltered search runs next to them.
- A cross-encoder scores the final passages, and the best score is the retrieval confidence. If it is still below 0.1 after the retry round, the pipeline refuses to answer and never calls the LLM.
- The LLM answers in two lines, a short `Answer:` and a `Why:` with citation numbers.
- The `Why:` line is split into claims, and an NLI model tests each claim against 3-sentence windows of every passage. An answer passes when at least half of its claims are supported, and a name given as the answer must also appear in the passages. A passed answer cites only the passages that support its claims.

The project also has a semantic cache, per-stage tracing, Prometheus metrics, a filter for passages that look like prompt injection, and incremental ingest with versioned indexes.

## Retrieval on MultiHop-RAG

[MultiHop-RAG](https://github.com/yixuantt/MultiHop-RAG) has 609 news articles and 2,556 questions. 2,255 of them have evidence spread over 2 to 4 articles, and the other 301 have no answer in the corpus. The table covers the 2,255 answerable questions and the top 10 of 8,967 passages. Evidence recall@10 is the share of gold evidence documents found in the top 10.

| Variant | MRR@10 | MAP@10 | Hits@4 | Hits@10 | Evidence recall@10 | p50 latency |
|---|---|---|---|---|---|---|
| bm25 | 0.632 | 0.320 | 0.768 | 0.893 | 0.734 | 0.7 ms |
| bm25+routing | 0.662 | 0.349 | 0.783 | 0.918 | 0.871 | 1.8 ms |
| dense | 0.405 | 0.192 | 0.557 | 0.753 | 0.639 | 46 ms |
| hybrid | 0.586 | 0.286 | 0.730 | 0.880 | 0.712 | 40 ms |
| **hybrid+routing (default)** | **0.643** | **0.330** | **0.756** | **0.913** | **0.868** | **45 ms** |
| hybrid+rerank | 0.574 | 0.263 | 0.684 | 0.845 | 0.632 | 1,445 ms |
| hybrid+rerank+routing | 0.606 | 0.295 | 0.710 | 0.863 | 0.829 | 2,865 ms |
| dense-int8 | 0.405 | 0.192 | 0.557 | 0.753 | 0.639 | 48 ms |
| dense-binary | 0.403 | 0.191 | 0.555 | 0.750 | 0.639 | 41 ms |

The 95% bootstrap intervals are within about 0.02 of each number, and the p-values come from paired permutation tests. Latency is the median over the first 200 questions.

- Routing is the biggest gain. It lifts evidence recall@10 from 0.712 to 0.868 and MRR@10 from 0.586 to 0.643 (both p = 0.0005).
- The cross-encoder reranker made retrieval worse. It lowers evidence recall@10 from 0.712 to 0.632 (p = 0.0005) and takes 1.4 seconds per question instead of 40 ms. So by default the cross-encoder only scores confidence, and `reranker.role = "rank"` turns reordering back on.
- BM25 is ahead of dense search here, and with routing it is slightly ahead of hybrid too (MRR@10 0.662 against 0.643). On BEIR dense search is ahead of BM25 and hybrid is the best row. Hybrid stays close to the best on all three datasets, so it is the default.
- int8 codes with float rescoring return the same top 10 as float vectors on every question and need 3.4 MB instead of 13.8 MB.
- The best row of Table 5 in the [MultiHop-RAG paper](https://arxiv.org/abs/2401.15391) (voyage-02 with bge-reranker-large) reports MRR@10 0.586, Hits@4 0.6625 and Hits@10 0.7467, against 0.643, 0.756 and 0.913 for the default row here. Its MAP@10 is higher, 0.4795 against 0.330. The chunking is different, so this is a reference point and not a strict comparison.
- The official `retrieval_evaluate.py` from the MultiHop-RAG repository gives the same four metrics on my saved top-10 lists.

## Retrieval on BEIR

This checks the search code outside of news. The numbers are nDCG@10.

| Variant | SciFact | NFCorpus |
|---|---|---|
| bm25 | 0.680 | 0.325 |
| dense | 0.713 | 0.343 |
| hybrid | 0.721 | 0.360 |
| hybrid+rerank | 0.696 | 0.357 |

The dense row matches the MTEB numbers on the `bge-small-en-v1.5` model card, 0.713 and 0.343.

## Answers on MultiHop-RAG

This benchmark uses 200 questions, 50 of each type, with `Qwen3-0.6B` served by Ollama as the LLM. For an unanswerable question only a refusal counts as correct.

| Variant | Accuracy | Inference | Comparison | Temporal | Unanswerable |
|---|---|---|---|---|---|
| **full pipeline** | **0.625 [0.555, 0.690]** | **0.62** | **0.62** | **0.44** | **0.82** |
| no routing | 0.605 [0.540, 0.665] | 0.54 | 0.62 | 0.44 | 0.82 |
| closed book (same LLM, no retrieval) | 0.365 [0.300, 0.430] | 0.02 | 0.48 | 0.44 | 0.52 |

- Retrieval takes accuracy from 0.365 to 0.625 (p = 0.0005). On inference questions, which ask for a name, it goes from 0.02 to 0.62.
- Refusing works through the retrieval confidence (AUROC 0.958). 41 of 50 unanswerable questions were refused, and 12 of 150 answerable ones were refused by mistake. The LLM refused only 2 questions on its own.
- Comparison and temporal questions are mostly yes or no, and this model answered Yes on 97 of 100. Its accuracy there is close to the share of questions whose answer is Yes (0.64 and 0.44). With 86% of their gold evidence documents in the prompt, I read this as a limit of the 0.6B model.
- The citation check passed 79 of 138 answers. Passing did not predict a correct answer (0.608 against 0.610). For the answers that passed, it shortened the citation list from 2.5 documents to 1.5 at the same precision (0.68).
- Routing raised the share of gold evidence documents in the prompt from 62% to 83%, but accuracy only moved from 0.605 to 0.625 (p = 0.40).
- An answered question takes 22.7 seconds at the median, and a refusal takes 0.6 seconds.
- I tuned the prompt and the thresholds on other samples. 31 of the 200 questions were seen during that work, and accuracy on the other 169 is 0.615.

## Setup

Python 3.11 or newer.

```
git clone https://github.com/adwitiyashukla/multi-hop-rag-with-citation-verification
cd multi-hop-rag-with-citation-verification
python -m venv .venv
.venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
```

On Linux or macOS the activate line is `source .venv/bin/activate`.

## Usage

```
hoprag download
hoprag ingest path\to\your\documents
hoprag ask "your question"
hoprag serve
```

`hoprag download` fetches the four models (about 2 GB). `hoprag serve` starts a FastAPI server with `POST /v1/query` (JSON or SSE streaming), `POST /v1/ingest`, health checks and Prometheus metrics. Every setting is in `config.toml` and is checked when the file loads, and `--set section.key=value` changes one for a single command.

The default LLM runs in-process with transformers. On a small machine an OpenAI-compatible server is much faster. On my laptop the same model ran at 20 tokens per second through Ollama and 0.65 in-process.

```
ollama pull qwen3:0.6b
set LLAMA_ARG_CACHE_RAM=0
ollama serve
```

`LLAMA_ARG_CACHE_RAM=0` stops the llama.cpp server inside Ollama from keeping old prompts in RAM. Without it the server grew by about 226 MB per prompt and filled my 8 GB laptop.

With Ollama running, three settings point `hoprag` at it. This is a real run on the MultiHop-RAG corpus, with the summary it prints at the end:

```
hoprag --set generation.backend=openai --set generation.model=qwen3:0.6b --set generation.reasoning_effort=none ask "Which company, according to TechCrunch, has invested $26.3 billion to become the default search engine on various platforms, claims its Gemini project surpasses other generative AI models like GPT-4 in architecture and performance, and is accused of using anticompetitive means to harm news publishers' revenues and readership?"

answer: Google
why: According to TechCrunch, Google paid $26.3 billion in 2021 to be the default search engine across platforms, as mentioned in [3].
verification: passed (support 1.00)
confidence: 0.977   rounds: 1
  [3] 5 things we learned so far about the Google antitrust case (TechCrunch, 2023-10-31) https://techcrunch.com/2023/10/30/5-things-we-learned-so-far-about-the-google-antitrust-case/
```

## Running the benchmarks

```
hoprag data multihop
hoprag data beir
hoprag ingest --multihop
hoprag eval retrieval
hoprag eval beir
hoprag --set generation.backend=openai --set generation.model=qwen3:0.6b --set generation.reasoning_effort=none --set generation.timeout_s=600 eval qa
```

Reports go to `data/reports`. On my laptop the retrieval benchmark takes about two hours, BEIR one hour and the QA benchmark two hours.

## Tests

```
pytest
ruff check .
```

206 tests run in about a minute and download nothing. CI runs the linter, the tests on Linux and Windows, and a Docker build.

## Data and models

MultiHop-RAG is by Yixuan Tang and Yi Yang (COLM 2024, ODC-BY license). SciFact and NFCorpus come from the BEIR benchmark. The models are `BAAI/bge-small-en-v1.5`, `cross-encoder/ms-marco-MiniLM-L6-v2`, `cross-encoder/nli-MiniLM2-L6-H768` and `Qwen/Qwen3-0.6B`. The code is under the MIT license.
