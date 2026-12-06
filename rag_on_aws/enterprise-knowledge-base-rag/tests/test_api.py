from types import SimpleNamespace as NS

from fastapi.testclient import TestClient

from rag.api import create_app
from rag.config import Settings
from rag.conversations import InMemoryConversationStore
from rag.generation import AnswerGenerator
from rag.models import Passage
from rag.pipeline import RAGService


class FakeRetriever:
    name, label, description, weight, timeout_seconds = "knowledge_base", "KB", "docs", 1.0, None

    def entitled(self, p):
        return True

    async def retrieve(self, q, p, category=None, limit=None):
        return [Passage("knowledge_base", "KB", "Leave policy", "25 days leave.", "s3://b/leave.pdf",
                        metadata={"allowed_groups": ["everyone"]}),
                Passage("knowledge_base", "KB", "Secret", "x", "s3://b/s.pdf", metadata={"allowed_groups": ["exec"]})]


class FakeStream:
    def __init__(self, kw):
        self.kw = kw

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    def __aiter__(self):
        async def gen():
            yield NS(type="content_block_delta", delta=NS(type="text_delta", text="25 days"))
        return gen()

    async def get_final_message(self):
        blocks = [c for c in self.kw["messages"][-1]["content"] if c.get("type") == "search_result"]
        assert len(blocks) == 1  # ACL post-filter dropped the exec-only passage
        cite = NS(type="search_result_location", search_result_index=0, source=blocks[0]["source"], cited_text="25 days")
        return NS(content=[NS(type="text", text="25 days", citations=[cite])], stop_reason="end_turn", model="m", usage=None)


class FakeClient:
    def __init__(self):
        self.beta = NS(messages=NS(stream=lambda **kw: FakeStream(kw)))


def make_client():
    s = Settings(auth_mode="disabled", conversation_store="memory", dev_groups=("staff",))
    svc = RAGService(s, [FakeRetriever()], AnswerGenerator(s, client=FakeClient()), InMemoryConversationStore())
    return TestClient(create_app(settings=s, service=svc))


def test_query_returns_cited_answer_and_persists():
    c = make_client()
    r = c.post("/query", json={"question": "How much leave?"}).json()
    assert r["answer"] == "25 days[1]" and r["citations"][0]["uri"] == "s3://b/leave.pdf"
    fb = c.post("/feedback", json={"conversation_id": r["conversation_id"], "turn_id": r["turn_id"], "rating": "up"})
    assert fb.status_code == 200


def test_stream_and_errors():
    c = make_client()
    body = c.post("/query/stream", json={"question": "leave?"}).text
    assert "event: delta" in body and "event: done" in body
    assert c.post("/query", json={"question": "x", "sources": ["nope"]}).status_code == 400
    assert c.post("/query", json={"question": "x", "conversation_id": "missing1"}).status_code in (200, 404)
    assert c.post("/documents", files={"file": ("a.txt", b"x")}).status_code == 403  # not in kb-admins
