from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

from hoprag import __version__
from hoprag.config import ConfigError, load_config


class _Progress:
    def __init__(self) -> None:
        self.bars: dict[str, object] = {}

    def __call__(self, label: str, done: int, total: int) -> None:
        from tqdm import tqdm

        bar = self.bars.get(label)
        if bar is None:
            bar = tqdm(total=total, desc=label, unit="it", dynamic_ncols=True, leave=True)
            self.bars[label] = bar
        bar.update(done - bar.n)
        if done >= total:
            bar.close()


def _print_json(data) -> None:
    print(json.dumps(data, indent=2, ensure_ascii=True))


def cmd_data(args, cfg) -> int:
    from hoprag.datasets import fetch_beir, fetch_multihop

    if args.dataset == "multihop":
        folder = fetch_multihop(cfg.datasets_dir)
        print(f"MultiHop-RAG ready in {folder}")
    else:
        for name in args.names or cfg.eval.beir_datasets:
            folder = fetch_beir(cfg.datasets_dir, name)
            print(f"BEIR {name} ready in {folder}")
    return 0


def cmd_download(args, cfg) -> int:
    from hoprag.models import download_models

    which = args.only or ["embedding", "reranker", "verification", "generation"]
    started = time.perf_counter()
    for name, path in download_models(cfg, which).items():
        print(f"{name}: {path}")
    print(f"done in {time.perf_counter() - started:.1f}s")
    return 0


def cmd_ingest(args, cfg) -> int:
    from hoprag.ingest import Ingestor, load_path

    if args.multihop:
        from hoprag.datasets import load_multihop

        docs, _ = load_multihop(cfg.datasets_dir / "multihop")
    elif args.path:
        docs = load_path(Path(args.path), cfg)
    else:
        print("give a path or --multihop", file=sys.stderr)
        return 2
    print(f"loaded {len(docs)} documents")
    report = Ingestor(cfg).ingest(docs, prune=args.prune, progress=_Progress())
    _print_json(report.as_dict())
    return 0


def cmd_ask(args, cfg) -> int:
    from hoprag.pipeline import Engine

    engine = Engine(cfg)
    mode = "closed_book" if args.closed_book else "rag"
    if args.json or args.no_stream or mode == "closed_book":
        result = engine.answer(args.question, use_cache=False, mode=mode)
        if args.json:
            _print_json(result.as_dict())
            return 0
        _render(result.as_dict())
        return 0
    final = None
    for item in engine.stream(args.question, use_cache=False):
        kind, data = item["event"], item["data"]
        if kind == "sources":
            print(f"\n[round {data.get('round', 1)}: {len(data['sources'])} sources]")
        elif kind == "token":
            print(data["text"], end="", flush=True)
        elif kind == "retry":
            print(f"\n\n[retrying: {data['reason']}]")
        elif kind == "error":
            print(f"\nerror: {data['message']}", file=sys.stderr)
            return 1
        elif kind == "done":
            final = data
    print()
    if final:
        _render(final)
    return 0


def _render(result: dict) -> None:
    print("\n" + "=" * 60)
    print(f"answer: {result['answer']}")
    if result.get("rationale"):
        print(f"why: {result['rationale']}")
    if result["abstained"]:
        print(f"abstained: {result['abstain_reason']}")
    verification = result.get("verification") or {}
    if verification.get("checked"):
        state = "passed" if verification["passed"] else "failed"
        print(f"verification: {state} (support {verification['support']:.2f})")
    print(f"confidence: {result['confidence']:.3f}   rounds: {result['rounds']}")
    for c in result["citations"]:
        date = c["published_at"][:10]
        print(f"  [{c['n']}] {c['title']} ({c['source']}, {date}) {c['url']}")
    stages = {}
    for span in result.get("trace", []):
        stages[span["name"]] = stages.get(span["name"], 0.0) + span["ms"]
    timing = "  ".join(f"{k} {v:.0f}ms" for k, v in stages.items())
    print(f"latency: {result['latency_ms']:.0f}ms  {timing}")


def cmd_serve(args, cfg) -> int:
    import uvicorn

    from hoprag.api import create_app

    app = create_app(cfg, warmup=args.warmup)
    uvicorn.run(app, host=args.host or cfg.server.host, port=args.port or cfg.server.port)
    return 0


def cmd_eval(args, cfg) -> int:
    from hoprag import benchmarks

    progress = _Progress()
    variants = args.variants.split(",") if args.variants else None
    if args.suite == "retrieval":
        report = benchmarks.run_retrieval(cfg, variants, args.limit, progress)
    elif args.suite == "qa":
        report = benchmarks.run_qa(cfg, variants, args.per_type, progress)
    else:
        names = args.names or None
        report = benchmarks.run_beir(cfg, names, progress)
    if args.json:
        _print_json(report)
    print(benchmarks.render_report(cfg.reports_dir))
    return 0


def cmd_report(args, cfg) -> int:
    from hoprag.benchmarks import render_report

    print(render_report(cfg.reports_dir))
    return 0


def cmd_info(args, cfg) -> int:
    from hoprag.index import IndexNotFoundError, IndexSnapshot

    info = {
        "version": __version__,
        "config_fingerprint": cfg.fingerprint(),
        "data_dir": str(cfg.data_dir),
    }
    try:
        snap = IndexSnapshot.load(cfg.index_dir)
        info["index"] = {
            "version": snap.version,
            "documents": len(snap.doc_ids),
            "chunks": len(snap),
            "sources": len(snap.sources),
            "embedding": snap.meta.get("embedding"),
            "flagged_chunks": sum(c.flagged for c in snap.chunks),
        }
    except IndexNotFoundError as exc:
        info["index"] = str(exc)
    _print_json(info)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hoprag", description="multi-hop RAG with checked citations"
    )
    parser.add_argument("--version", action="version", version=f"hoprag {__version__}")
    parser.add_argument("--config", help="path to config.toml")
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="SECTION.KEY=VALUE",
        help="override a config value, can repeat",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("data", help="download evaluation datasets")
    p.add_argument("dataset", choices=["multihop", "beir"])
    p.add_argument("--names", nargs="*", choices=["scifact", "nfcorpus"])
    p.set_defaults(func=cmd_data)

    p = sub.add_parser("download", help="download the configured models")
    p.add_argument(
        "--only", nargs="*", choices=["embedding", "reranker", "verification", "generation"]
    )
    p.set_defaults(func=cmd_download)

    p = sub.add_parser("ingest", help="index a folder, a file or the MultiHop-RAG corpus")
    p.add_argument("path", nargs="?")
    p.add_argument("--multihop", action="store_true", help="index the MultiHop-RAG news corpus")
    p.add_argument("--prune", action="store_true", help="drop documents missing from this run")
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("ask", help="answer one question")
    p.add_argument("question")
    p.add_argument("--json", action="store_true")
    p.add_argument("--no-stream", action="store_true")
    p.add_argument("--closed-book", action="store_true", help="skip retrieval")
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser("serve", help="run the HTTP API")
    p.add_argument("--host")
    p.add_argument("--port", type=int)
    p.add_argument("--warmup", action="store_true", help="load every model before serving")
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser("eval", help="run a benchmark")
    p.add_argument("suite", choices=["retrieval", "qa", "beir"])
    p.add_argument("--variants", help="comma separated variant names")
    p.add_argument("--limit", type=int, help="retrieval: only the first N questions")
    p.add_argument("--per-type", type=int, help="qa: questions per question type")
    p.add_argument("--names", nargs="*", choices=["scifact", "nfcorpus"])
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("report", help="print tables from saved reports")
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("info", help="show index and config details")
    p.set_defaults(func=cmd_info)
    return parser


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        cfg = load_config(args.config, args.overrides)
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2
    try:
        return args.func(args, cfg)
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130
    except Exception as exc:
        if args.verbose:
            raise
        print(f"error: {exc}", file=sys.stderr)
        return 1
