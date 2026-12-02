import pytest
from huddle_desk import search
from huddle_desk.config import Settings
from huddle_desk.search import SearchError, format_documents, run_search


class Ok:
    def __init__(self, items): self.items = items
    def invoke(self, args): return self.items


class Boom:
    def invoke(self, args): raise RuntimeError("provider down")


def _settings(*providers):
    return Settings.from_env({"SEARCH_PROVIDERS": ",".join(providers)})


def test_merges_in_provider_order(monkeypatch):
    monkeypatch.setattr(search, "SEARCH_TOOLS", {"tavily": Ok([{"url": "t", "content": "T"}]), "crw": Ok([{"url": "c", "content": "C"}])})
    out = run_search("q", _settings("tavily", "crw"))
    assert [r["url"] for r in out] == ["t", "c"]


def test_one_failure_is_skipped_and_logged(monkeypatch, caplog):
    monkeypatch.setattr(search, "SEARCH_TOOLS", {"tavily": Boom(), "crw": Ok([{"url": "c", "content": "C"}])})
    with caplog.at_level("WARNING", logger="huddle_desk.search"):
        out = run_search("q", _settings("tavily", "crw"))
    assert [r["url"] for r in out] == ["c"]
    assert any("tavily" in r.getMessage() for r in caplog.records)


def test_all_failing_raises(monkeypatch):
    monkeypatch.setattr(search, "SEARCH_TOOLS", {"tavily": Boom(), "crw": Boom()})
    with pytest.raises(SearchError):
        run_search("q", _settings("tavily", "crw"))


def test_format_documents_exact_text():
    text = format_documents([{"url": "u1", "content": "c1"}, {"url": "u2", "content": "c2"}])
    assert text == '<Document href="u1"/>\nc1\n</Document>\n\n---\n\n<Document href="u2"/>\nc2\n</Document>'


def test_format_documents_empty():
    assert format_documents([]) == ""
