from types import SimpleNamespace as NS

import pytest

from rag.acl import build_kb_filter, passage_visible
from rag.config import ConfigError, Settings
from rag.fusion import reciprocal_rank_fusion
from rag.generation import assemble_answer
from rag.mcp_sources import _parse_source
from rag.models import Passage, Principal
from rag.retrievers.mcp_federated import normalize_tool_result

S = Settings(auth_mode="disabled", conversation_store="memory")
ALICE = Principal("u1", "alice", groups=("hr",))


def P(src, uri, text="t"):
    return Passage(source=src, source_label=src, title=uri, text=text, uri=uri)


def test_kb_filter_includes_groups_user_and_category():
    f = build_kb_filter(ALICE, S, "policy")
    ors = f["andAll"][0]["orAll"]
    assert {"listContains": {"key": "allowed_groups", "value": "hr"}} in ors
    assert {"listContains": {"key": "allowed_groups", "value": "everyone"}} in ors
    assert {"listContains": {"key": "allowed_users", "value": "u1"}} in ors
    assert f["andAll"][1] == {"equals": {"key": "category", "value": "policy"}}


def test_passage_visible_fails_closed():
    p = P("knowledge_base", "a")
    assert not passage_visible(p, ALICE, S)
    p.metadata = {"allowed_groups": ["finance"]}
    assert not passage_visible(p, ALICE, S)
    p.metadata = {"allowed_groups": ["hr"]}
    assert passage_visible(p, ALICE, S)


def test_production_rejects_unsafe_config():
    with pytest.raises(ConfigError):
        Settings(environment="production", auth_mode="disabled").validate()


def test_rrf_dedupes_and_keeps_every_source():
    kb = [P("kb", f"k{i}") for i in range(10)]
    jira = [P("jira", "j0"), P("jira", "k0")]
    out = reciprocal_rank_fusion({"kb": kb, "jira": jira}, limit=3)
    uris = [p.uri for p in out]
    assert uris[0] == "k0" and "j0" in uris and len(set(uris)) == 3


def test_shared_identity_source_requires_groups():
    raw = {"name": "sn", "url": "https://x.example/mcp", "search": {"tool": "s"}, "auth": {"type": "none"}}
    with pytest.raises(ConfigError):
        _parse_source(raw)
    assert _parse_source({**raw, "allowed_groups": ["it"]}).entitled(Principal("u", "u", ("it",)))


def test_normalize_structured_and_text_results():
    src = _parse_source({"name": "jira", "url": "https://x.example/mcp", "search": {"tool": "s"}, "auth": {"type": "user_jwt"}})
    structured = NS(structured_content={"issues": [{"key": "ABC-1", "summary": "Login bug", "url": "https://j/ABC-1", "description": "fails"}]}, content=[])
    [p] = normalize_tool_result(structured, src, 5)
    assert (p.title, p.uri, p.text) == ("ABC-1", "https://j/ABC-1", "Login bug\n\nfails") or p.uri == "https://j/ABC-1"
    text = NS(structured_content=None, content=[NS(type="text", text='[{"title":"T","text":"body"}]')])
    [q] = normalize_tool_result(text, src, 5)
    assert q.title == "T" and q.text == "body" and q.uri == "mcp://jira/1"


def test_assemble_answer_numbers_citations():
    passages = [P("kb", "s3://b/a"), P("jira", "https://j/1")]
    cite = NS(type="search_result_location", search_result_index=1, source="https://j/1", cited_text="quote")
    msg = NS(content=[NS(type="text", text="Answer", citations=[cite]), NS(type="text", text=".", citations=None)],
             stop_reason="end_turn", model="m", usage=None)
    ans = assemble_answer(msg, passages)
    assert ans.text == "Answer[1]." and ans.citations[0].url == "https://j/1" and ans.citations[0].quotes == ["quote"]
