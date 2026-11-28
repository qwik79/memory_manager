"""Command line entry point: ``memory-manager-server`` or ``python -m memory_manager.server``."""

from __future__ import annotations

import argparse
import logging


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="memory-manager-server",
        description="OpenAI-compatible proxy that adds tiered memory to any local model server. "
        "Every option can also be set with MEMORY_<OPTION> environment variables.",
    )
    parser.add_argument("--upstream-url", help="OpenAI-compatible base URL (default: Ollama, http://127.0.0.1:11434/v1)")
    parser.add_argument("--upstream-api-key")
    parser.add_argument("--host")
    parser.add_argument("--port", type=int)
    parser.add_argument("--api-key", help="require clients to send this Bearer token")
    parser.add_argument("--db-path", help="SQLite memory database path")
    parser.add_argument("--default-session")
    parser.add_argument(
        "--context-tokens",
        type=lambda v: 0 if v.strip().lower() == "auto" else int(v),
        help="model context window in tokens (default 8192); 'auto' asks llama-server/Ollama. "
        "For llama-server use the per-slot size: -c divided by --parallel",
    )
    parser.add_argument("--reply-reserve-tokens", type=int)
    parser.add_argument("--memory-share", type=float, help="share of the prompt budget for memory (default 0.35)")
    parser.add_argument("--keep-recent", type=int)
    parser.add_argument("--memory-placement", choices=["split", "system"],
                        help="split (default): stable memory in system, per-turn recall in the last user turn")
    parser.add_argument("--trim-hysteresis", type=float)
    parser.add_argument("--no-strip-reasoning", dest="strip_reasoning", action="store_const", const=False)
    parser.add_argument("--no-calibrate-tokens", dest="calibrate_tokens", action="store_const", const=False)
    parser.add_argument("--embed-url", help="OpenAI-compatible base URL for /embeddings (enables semantic recall)")
    parser.add_argument("--embed-model")
    parser.add_argument("--embed-api-key")
    parser.add_argument("--embed-query-prefix")
    parser.add_argument("--embed-document-prefix")
    parser.add_argument("--verbose", choices=["off", "footer"], help="append a memory summary line to replies")
    parser.add_argument("--no-commands", dest="commands", action="store_const", const=False,
                        help="disable /memory chat commands")
    parser.add_argument("--metrics-log", help="append periodic JSONL metric snapshots to this file")
    parser.add_argument("--metrics-interval", type=float, help="seconds between snapshots (default 300)")
    parser.add_argument("--summarizer", choices=["heuristic", "ollama"])
    parser.add_argument("--summarizer-model")
    parser.add_argument("--summarizer-url")
    parser.add_argument("--log-level", default="info")
    args = parser.parse_args(argv)

    try:
        import uvicorn
    except ImportError:
        raise SystemExit("the memory server needs optional dependencies: pip install 'memory-manager[server]'")

    from .app import create_app
    from .config import ServerConfig

    overrides = {k: v for k, v in vars(args).items() if k != "log_level"}
    config = ServerConfig.from_env(**overrides)
    logging.basicConfig(level=args.log_level.upper())
    logging.getLogger(__name__).info(
        "memory proxy on http://%s:%s -> %s (db: %s)", config.host, config.port, config.upstream_url,
        config.db_path or "default",
    )
    uvicorn.run(create_app(config), host=config.host, port=config.port, log_level=args.log_level)


if __name__ == "__main__":
    main()
