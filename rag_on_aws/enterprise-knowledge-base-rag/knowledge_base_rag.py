"""Enterprise Knowledge RAG on AWS - entrypoint.

    python knowledge_base_rag.py api     # HTTP API on :8000 (default)
    python knowledge_base_rag.py mcp     # the knowledge base as an MCP server on :8001

Or run the ASGI app directly:  uvicorn knowledge_base_rag:app

Configuration comes from environment variables and config.yaml (see rag/config.py and
.env.example). Architecture: docs/ARCHITECTURE.md.
"""

from __future__ import annotations

import argparse
import os
import sys


def _load_dotenv() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv()


def __getattr__(name: str):  # lazy, so importing this module doesn't build AWS clients
    if name == "app":
        from rag.api import create_app

        global app
        app = create_app()
        return app
    raise AttributeError(name)


def main(argv: list[str] | None = None) -> int:
    _load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", nargs="?", default="api", choices=["api", "mcp"])
    parser.add_argument("--host", default=os.environ.get("HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")))
    args = parser.parse_args(argv)

    if args.command == "mcp":
        from rag.mcp_server import main as mcp_main

        mcp_main()
        return 0

    import uvicorn

    from rag.api import create_app

    uvicorn.run(create_app(), host=args.host, port=args.port, log_config=None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
