import os
import sys
from types import SimpleNamespace

os.environ.setdefault("AWS_DEFAULT_REGION", "us-east-1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi.testclient import TestClient  # noqa: E402

import app as nav_app  # noqa: E402
from langchain_core.documents import Document  # noqa: E402


class FakeMessages:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(stop_reason="end_turn",
                               content=[SimpleNamespace(type="text", text=self.replies.pop(0))])


class FakeSearch:
    def __init__(self):
        self.indexed = []

    def create_index_if_not_exists(self):
        pass

    def index_transcript(self, meeting_id, transcript, metadata, chunks):
        self.indexed.extend(chunks)

    def search(self, query, filters=None, k=5):
        return [Document(page_content=c["text"], metadata={"meeting_id": "m1", "timestamp": c["timestamp"]})
                for c in self.indexed[:k]]


class FakeDB:
    def __init__(self):
        self.actions, self.decisions, self.meta = [], [], []

    def store_meeting_metadata(self, m):
        self.meta.append(m)

    def store_action_items(self, a):
        self.actions.extend(a)

    def store_decisions(self, d):
        self.decisions.extend(d)


def test_ingest_and_query():
    fake = FakeMessages([
        '{"summary": "Budget talk.", "topics": ["budget"], "action_items": [{"description": "Prepare '
        'breakdown", "assignee": "Sarah", "due_date": "2024-01-22", "timestamp": "00:01:30", "context": '
        '"I propose"}], "decisions": [{"description": "Raise digital budget 20%", "decision_maker": '
        '"Group", "timestamp": "00:01:30", "context": "", "impact": "high"}]}',
        "They raised the digital budget by 20% [1].\nCONFIDENCE: 0.9",
    ])
    config = SimpleNamespace(region="us-east-1", s3_bucket=None)
    claude = nav_app.ClaudeClient("us-east-1", client=SimpleNamespace(messages=fake))
    db, search = FakeDB(), FakeSearch()
    nav_app._navigator = nav_app.MeetingNavigator(
        config=config, search=search, db=db, processor=nav_app.TranscriptProcessor(config, claude))
    client = TestClient(nav_app.app)

    resp = client.post("/meetings", json={
        "meeting_id": "m1", "title": "Q4 Budget", "date": "2024-01-15T14:00:00Z",
        "participants": ["Sarah"], "transcript": [
            {"timestamp": "00:01:30", "speaker": "Sarah", "text": "I propose a 20% increase."}]})
    assert resp.status_code == 201, resp.text
    assert db.actions[0].assignee == "Sarah" and db.actions[0].timestamp == 90.0
    assert db.decisions[0].impact == "high"

    answer = client.post("/query", json={"query": "What did we decide on budget?"}).json()
    assert answer["confidence"] == 0.9
    assert "20%" in answer["answer"] and answer["sources"][0]["meeting_id"] == "m1"
    assert all(c["model"] == nav_app.BEDROCK_MODEL_ID for c in fake.calls)


def test_parse_timestamp():
    assert nav_app._parse_timestamp("01:00:05") == 3605
    assert nav_app._parse_timestamp(12) == 12.0
