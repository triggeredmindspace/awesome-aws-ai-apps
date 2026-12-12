import os
import sys
from types import SimpleNamespace

os.environ.setdefault("ENABLE_AWS_PERSISTENCE", "false")
os.environ.setdefault("AWS_DEFAULT_REGION", "us-east-1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi.testclient import TestClient  # noqa: E402

import app as sentiment_app  # noqa: E402


class FakeMessages:
    def __init__(self):
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        text = ('{"results": [{"index": 0, "label": "positive", "score": 0.9, "emotion": "joy", '
                '"topics": ["launch"]}, {"index": 1, "label": "negative", "score": -0.6, '
                '"emotion": "anger", "topics": ["lag"]}], "summary": "Mostly upbeat."}')
        return SimpleNamespace(stop_reason="end_turn", content=[SimpleNamespace(type="text", text=text)])


def test_ingest_and_summary():
    fake = FakeMessages()
    sentiment_app.service.analyzer = sentiment_app.ClaudeSentimentAnalyzer(
        client=SimpleNamespace(messages=fake))
    client = TestClient(sentiment_app.app)

    resp = client.post("/streams/demo1/messages", json={"messages": ["Love this!", "So laggy"]})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert [r["label"] for r in body["results"]] == ["positive", "negative"]
    assert fake.calls[0]["model"] == sentiment_app.BEDROCK_MODEL_ID
    assert "temperature" not in fake.calls[0]

    summary = client.get("/streams/demo1/summary").json()
    assert summary["sample_count"] == 2


def test_rejects_bad_stream_id():
    client = TestClient(sentiment_app.app)
    assert client.post("/streams/bad;id/messages", json={"messages": ["x"]}).status_code in (400, 404)


def test_face_emotion_scoring():
    result = sentiment_app.score_face_emotions(
        [{"Emotions": [{"Type": "HAPPY", "Confidence": 90.0}, {"Type": "SAD", "Confidence": 10.0}]}])
    assert result["dominant_emotion"] == "HAPPY" and result["score"] > 0.5
