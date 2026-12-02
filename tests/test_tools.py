import pytest
from huddle_desk import config, tools


@pytest.fixture(autouse=True)
def _fresh_settings(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "fake")
    monkeypatch.setenv("CRW_API_KEY", "fake")
    FakeTavily.response = {"results": [{"url": "u1", "content": "c1"}]}
    FakeCrw.response = []
    FakeCrw.init_kwargs = None
    config.get_settings.cache_clear()
    yield
    config.get_settings.cache_clear()


class FakeTavily:
    response = {"results": [{"url": "u1", "content": "c1"}]}
    kwargs = None

    def __init__(self, **kwargs):
        FakeTavily.kwargs = kwargs

    def invoke(self, args):
        return FakeTavily.response


class FakeCrw:
    response = []
    init_kwargs = None

    def __init__(self, **kwargs):
        FakeCrw.init_kwargs = kwargs

    def search(self, query, limit):
        return FakeCrw.response


def test_tavily_normalizes_results(monkeypatch):
    monkeypatch.setattr(tools, "TavilySearch", FakeTavily)
    assert tools.tavily_search.invoke({"query": "q"}) == [{"url": "u1", "content": "c1"}]


def test_crw_falls_back_to_snippet(monkeypatch):
    monkeypatch.setattr(tools, "CrwClient", FakeCrw)
    FakeCrw.response = [{"url": "u2", "snippet": "s2"}]
    assert tools.crw_search.invoke({"query": "q"}) == [{"url": "u2", "content": "s2"}]


def test_zero_results_is_empty_list(monkeypatch):
    monkeypatch.setattr(tools, "TavilySearch", FakeTavily)
    monkeypatch.setattr(tools, "CrwClient", FakeCrw)
    FakeTavily.response = {"results": []}
    FakeCrw.response = []
    assert tools.tavily_search.invoke({"query": "q"}) == []
    assert tools.crw_search.invoke({"query": "q"}) == []


def test_missing_fields_do_not_raise(monkeypatch):
    monkeypatch.setattr(tools, "CrwClient", FakeCrw)
    FakeCrw.response = [{"url": "u3"}]
    assert tools.crw_search.invoke({"query": "q"}) == [{"url": "u3", "content": ""}]


def test_crw_gets_url_and_key(monkeypatch):
    monkeypatch.setenv("CRW_API_URL", "http://localhost:3000")
    config.get_settings.cache_clear()
    monkeypatch.setattr(tools, "CrwClient", FakeCrw)
    tools.crw_search.invoke({"query": "q"})
    assert FakeCrw.init_kwargs == {"api_url": "http://localhost:3000", "api_key": "fake"}


def test_registry_keys():
    assert set(tools.SEARCH_TOOLS) == {"tavily", "crw"}
