from __future__ import annotations

import json
import os
import re
import threading
import time
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Protocol

import httpx

from hoprag.config import Config
from hoprag.prompts import INSUFFICIENT, Prompt
from hoprag.text import is_yes_no_question, split_sentences, terms

_THINK = re.compile(r"<think>.*?</think>\s*", re.DOTALL)
_CAPITALIZED = re.compile(r"\b[A-Z][\w&'-]*(?:[ \t]+(?:of[ \t]+|de[ \t]+)?[A-Z][\w&'-]*)*")
_COMMON_CAPS = frozenset(
    """
    The A An In On At For And But If As It This That He She They We I His Her Their Its Our What
    Who When Which Where Why How Mr Ms Mrs Dr Monday Tuesday Wednesday Thursday Friday Saturday
    Sunday January February March April May June July August September October November December
    """.split()
)


class LLMError(RuntimeError):
    pass


class LLM(Protocol):
    name: str

    def complete(self, prompt: Prompt, max_new_tokens: int) -> str: ...

    def stream(self, prompt: Prompt, max_new_tokens: int) -> Iterator[str]: ...


def strip_think(text: str) -> str:
    text = _THINK.sub("", text)
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    return text.replace("<think>", "").strip()


class ThinkFilter:
    def __init__(self) -> None:
        self.buffer = ""
        self.inside = False

    def feed(self, piece: str) -> str:
        self.buffer += piece
        out = []
        while self.buffer:
            if self.inside:
                end = self.buffer.find("</think>")
                if end < 0:
                    self.buffer = self.buffer[-8:]
                    return "".join(out)
                self.buffer = self.buffer[end + 8 :].lstrip()
                self.inside = False
            else:
                start = self.buffer.find("<think>")
                if start < 0:
                    keep = 0
                    for i in range(1, 8):
                        if "<think>".startswith(self.buffer[-i:]):
                            keep = i
                    out.append(self.buffer[: len(self.buffer) - keep])
                    self.buffer = self.buffer[len(self.buffer) - keep :]
                    return "".join(out)
                out.append(self.buffer[:start])
                self.buffer = self.buffer[start + 7 :]
                self.inside = True
        return "".join(out)

    def flush(self) -> str:
        rest = "" if self.inside else self.buffer
        self.buffer = ""
        return rest


class TransformersLLM:
    def __init__(
        self, path: Path, name: str, dtype: str, temperature: float, top_p: float, seed: int
    ):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.name = name
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        torch_dtype = torch.bfloat16 if dtype == "bfloat16" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(path, dtype=torch_dtype).eval()
        self.temperature = temperature
        self.top_p = top_p
        self.seed = seed
        self._lock = threading.Lock()
        eos = self.model.generation_config.eos_token_id
        self.eos = eos if eos is not None else self.tokenizer.eos_token_id
        pad = self.tokenizer.pad_token_id
        self.pad = pad if pad is not None else (eos[0] if isinstance(eos, list) else eos)

    def _inputs(self, prompt: Prompt):
        return self.tokenizer.apply_chat_template(
            prompt.messages,
            add_generation_prompt=True,
            enable_thinking=False,
            return_tensors="pt",
            return_dict=True,
        )

    def _config(self, max_new_tokens: int):
        from transformers import GenerationConfig

        if self.temperature <= 0:
            return GenerationConfig(
                max_new_tokens=max_new_tokens,
                do_sample=False,
                eos_token_id=self.eos,
                pad_token_id=self.pad,
            )
        return GenerationConfig(
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=self.temperature,
            top_p=self.top_p,
            eos_token_id=self.eos,
            pad_token_id=self.pad,
        )

    def count_tokens(self, prompt: Prompt) -> int:
        return int(self._inputs(prompt)["input_ids"].shape[1])

    def complete(self, prompt: Prompt, max_new_tokens: int) -> str:
        inputs = self._inputs(prompt)
        with self._lock, self.torch.inference_mode():
            self.torch.manual_seed(self.seed)
            output = self.model.generate(**inputs, generation_config=self._config(max_new_tokens))
        new = output[0][inputs["input_ids"].shape[1] :]
        return strip_think(self.tokenizer.decode(new, skip_special_tokens=True))

    def stream(self, prompt: Prompt, max_new_tokens: int) -> Iterator[str]:
        from transformers import StoppingCriteria, StoppingCriteriaList, TextIteratorStreamer

        cancel = threading.Event()

        class _Cancel(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs) -> bool:
                return cancel.is_set()

        inputs = self._inputs(prompt)
        streamer = TextIteratorStreamer(
            self.tokenizer, skip_prompt=True, skip_special_tokens=True, timeout=600.0
        )
        failure: list[BaseException] = []

        def run() -> None:
            try:
                with self._lock, self.torch.inference_mode():
                    self.torch.manual_seed(self.seed)
                    self.model.generate(
                        **inputs,
                        generation_config=self._config(max_new_tokens),
                        streamer=streamer,
                        stopping_criteria=StoppingCriteriaList([_Cancel()]),
                    )
            except BaseException as exc:
                failure.append(exc)
                streamer.end()

        think = ThinkFilter()
        worker = threading.Thread(target=run, daemon=True)
        worker.start()
        try:
            for piece in streamer:
                visible = think.feed(piece)
                if visible:
                    yield visible
            tail = think.flush()
            if tail:
                yield tail
        finally:
            cancel.set()
            worker.join()
        if failure:
            raise LLMError(f"generation failed: {failure[0]}")


class OpenAICompatibleLLM:
    def __init__(
        self,
        api_base: str,
        model: str,
        api_key: str | None,
        timeout: float,
        max_retries: int,
        temperature: float,
        top_p: float,
        seed: int,
        reasoning_effort: str = "",
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.name = model
        self.url = api_base.rstrip("/") + "/chat/completions"
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        self.client = httpx.Client(headers=headers, timeout=timeout, transport=transport)
        self.max_retries = max_retries
        self.temperature = temperature
        self.top_p = top_p
        self.seed = seed
        self.reasoning_effort = reasoning_effort

    def _payload(self, prompt: Prompt, max_new_tokens: int, stream: bool) -> dict:
        payload = {
            "model": self.name,
            "messages": prompt.messages,
            "max_tokens": max_new_tokens,
            "temperature": self.temperature,
            "stream": stream,
            "seed": self.seed,
        }
        if self.temperature > 0:
            payload["top_p"] = self.top_p
        if self.reasoning_effort:
            payload["reasoning_effort"] = self.reasoning_effort
        return payload

    def _retry_wait(self, attempt: int, response: httpx.Response | None) -> float:
        if response is not None:
            header = response.headers.get("retry-after", "")
            if header.isdigit():
                return min(float(header), 30.0)
        return min(0.5 * 2**attempt, 8.0)

    def _send(self, payload: dict) -> httpx.Response:
        last: Exception | None = None
        for attempt in range(self.max_retries + 1):
            response = None
            try:
                response = self.client.post(self.url, json=payload)
                if response.status_code in (429, 500, 502, 503, 504):
                    raise LLMError(f"server returned {response.status_code}")
                response.raise_for_status()
                return response
            except (httpx.TransportError, LLMError) as exc:
                last = exc
                if attempt < self.max_retries:
                    time.sleep(self._retry_wait(attempt, response))
            except httpx.HTTPStatusError as exc:
                raise LLMError(f"{exc.response.status_code}: {exc.response.text[:300]}") from exc
        raise LLMError(f"request failed after {self.max_retries + 1} attempts: {last}")

    def complete(self, prompt: Prompt, max_new_tokens: int) -> str:
        data = self._send(self._payload(prompt, max_new_tokens, stream=False)).json()
        try:
            content = data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"unexpected response: {str(data)[:300]}") from exc
        return strip_think(content)

    def stream(self, prompt: Prompt, max_new_tokens: int) -> Iterator[str]:
        payload = self._payload(prompt, max_new_tokens, stream=True)
        think = ThinkFilter()
        with self.client.stream("POST", self.url, json=payload) as response:
            if response.status_code >= 400:
                response.read()
                raise LLMError(f"{response.status_code}: {response.text[:300]}")
            for line in response.iter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    delta = json.loads(data)["choices"][0].get("delta", {}).get("content")
                except (ValueError, KeyError, IndexError) as exc:
                    raise LLMError(f"bad stream chunk: {data[:200]}") from exc
                if delta:
                    visible = think.feed(delta)
                    if visible:
                        yield visible
        tail = think.flush()
        if tail:
            yield tail


class ExtractiveLLM:
    name = "extractive"

    def _best_sentence(self, prompt: Prompt) -> tuple[str, int, float]:
        q = set(terms(prompt.question))
        best = ("", 0, 0.0)
        if not q:
            return best
        for source in prompt.sources:
            header = set(terms(f"{source.title} {source.publisher} {source.date}"))
            for sentence in split_sentences(source.text):
                s = set(terms(sentence))
                if not s:
                    continue
                hits = len(q & s) + 0.5 * len((q & header) - s)
                score = hits / len(q) + 0.01 / source.n
                if score > best[2]:
                    best = (" ".join(sentence.split()), source.n, score)
        return best

    def _entity(self, prompt: Prompt) -> str:
        question = prompt.question.lower()
        counts: Counter[str] = Counter()
        for source in prompt.sources[:4]:
            text = source.text
            for match in _CAPITALIZED.finditer(text):
                parts = match.group(0).split()
                while parts and parts[0] in _COMMON_CAPS:
                    parts = parts[1:]
                phrase = " ".join(parts)
                before = text[: match.start()].rstrip()
                sentence_start = not before or before[-1] in ".!?\n"
                if len(phrase) < 3 or phrase.lower() in question:
                    continue
                if sentence_start and len(parts) == 1:
                    continue
                counts[phrase] += 1.0 / source.n + 0.05 * (len(parts) - 1)
        return counts.most_common(1)[0][0] if counts else ""

    def complete(self, prompt: Prompt, max_new_tokens: int) -> str:
        if prompt.task == "decompose":
            return ""
        if prompt.task == "closed_book" or not prompt.sources:
            return f"Answer: {INSUFFICIENT}\nWhy: No sources were provided."
        sentence, n, score = self._best_sentence(prompt)
        if score < 0.25:
            return f"Answer: {INSUFFICIENT}\nWhy: The sources do not cover the question."
        yes_no = is_yes_no_question(prompt.question)
        answer = "Yes" if yes_no else (self._entity(prompt) or sentence)
        return f"Answer: {answer}\nWhy: {sentence} [{n}]"

    def stream(self, prompt: Prompt, max_new_tokens: int) -> Iterator[str]:
        text = self.complete(prompt, max_new_tokens)
        for i, token in enumerate(text.split(" ")):
            yield token if i == 0 else " " + token


def build_llm(cfg: Config, resolve=None) -> LLM:
    g = cfg.generation
    if g.backend == "extractive":
        return ExtractiveLLM()
    if g.backend == "openai":
        return OpenAICompatibleLLM(
            g.api_base,
            g.model,
            os.environ.get(g.api_key_env),
            g.timeout_s,
            g.max_retries,
            g.temperature,
            g.top_p,
            g.seed,
            g.reasoning_effort,
        )
    from hoprag.models import _torch_setup, resolve_model

    _torch_setup(cfg)
    path = (resolve or resolve_model)(g.model, g.revision, cfg)
    return TransformersLLM(path, g.model, g.dtype, g.temperature, g.top_p, g.seed)
