"""End-to-end: federated retrieval against a real MCP server over Streamable HTTP."""
import socket
import threading
import time

import uvicorn
from mcp.server import MCPServer

from rag.config import Settings
from rag.mcp_sources import MCPAuthProvider, _parse_source
from rag.models import Principal
from rag.retrievers import MCPSearchRetriever


def _serve():
    srv = MCPServer(name="fake-jira")

    @srv.tool()
    def search_issues(query: str) -> dict:
        """Search issues."""
        return {"issues": [{"key": "OPS-7", "summary": f"Result for {query}", "url": "https://jira.example/OPS-7"}]}

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    server = uvicorn.Server(uvicorn.Config(srv.streamable_http_app(stateless_http=True), port=port, log_level="error"))
    threading.Thread(target=server.run, daemon=True).start()
    for _ in range(100):
        if server.started:
            break
        time.sleep(0.05)
    return server, port


async def test_retrieve_over_mcp():
    server, port = _serve()
    try:
        src = _parse_source({"name": "jira", "url": f"http://127.0.0.1:{port}/mcp",
                             "search": {"tool": "search_issues"}, "public": True})
        s = Settings(auth_mode="disabled")
        r = MCPSearchRetriever(src, MCPAuthProvider(s), s)
        for _ in range(2):  # second call reuses the negotiated protocol mode
            [p] = await r.retrieve("outage", Principal("u", "u"))
        assert p.uri == "https://jira.example/OPS-7" and "outage" in p.text
    finally:
        server.should_exit = True
