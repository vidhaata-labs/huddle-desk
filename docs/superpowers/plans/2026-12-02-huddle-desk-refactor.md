# huddle-desk Refactor Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Refactor huddle-desk so the LLM and search providers are chosen by env vars, all tunables come from env vars, logging goes to console and a daily rolling file, `load_dotenv()` runs once, the code is a `src/huddle_desk` package with the approved names, the interview memo bug is fixed, and dead code is gone.

**Architecture:** A frozen `Settings` object is built once from env vars (`config.py`), which is the only place `load_dotenv()` runs. `llm.py` builds the chosen chat model. `tools.py` holds the two search providers as `@tool` functions, and `search.py` runs the enabled ones in parallel and merges results. The three graphs move to `huddle_desk/graphs/` with the approved names.

**Tech Stack:** Python 3.13, LangGraph, LangChain (`langchain-nvidia-ai-endpoints`, `langchain-google-genai`, `langchain-groq`, `langchain-tavily`, `crw`), python-dotenv, pytest, hatchling (build backend), uv.

**Spec:** [docs/superpowers/specs/2026-12-02-huddle-desk-refactor-design.md](../specs/2026-12-02-huddle-desk-refactor-design.md). The spec's Config, Names and Bug fix sections are the source for every value and name below.

**Deviations from the spec, all decided in this plan:**
- Tests are written inside each task (TDD) rather than in one final step. The same test files result.
- The search node is named `search_web` (per the Names table). The provider fan-out function is `run_search` in `search.py`, not `search_web`, so the two names don't collide.

## Global Constraints

- Python 3.13. Dependencies stay pinned through `uv.lock`; the only additions are `pytest` (dev) and the `hatchling` build backend.
- Tests make no API calls. Tests use fake chat models and fake search tools, and set fake key values through `monkeypatch`.
- Never print or log API key values. Never read or print values from `.env` in any command output.
- `load_dotenv()` is called only inside `huddle_desk/config.py`.
- No `sys.path` manipulation and no `utils.` imports anywhere.
- Commit messages end with `Co-Authored-By: Claude Haiku 5.5 <noreply@anthropic.com>`.
- Nothing is pushed.

## Review Focus

1. **Provider names typed loosely** (`" Groq "`, `"Tavily, CRW"`) or unknown (`"bing"`, `"openai"`): names are trimmed and lower-cased, and an unknown name raises `ConfigError` naming the bad value. Test in Task 2.
2. **The chosen LLM provider has no API key:** `get_llm` raises `ConfigError` naming the env var before any network call. Test in Task 4.
3. **A search provider returns zero results or items missing `content`/`snippet`:** the result is an empty list or an empty string, never a `KeyError`. Test in Task 5.
4. **One search provider raises while another works:** the working provider's results are returned, the failure is logged at WARNING. If every provider fails, `SearchError` is raised. Test in Task 6.
5. **`LOG_LEVEL` is invalid, or `LOG_DIR` does not exist yet:** an invalid level raises `ConfigError` (Task 2); a missing directory is created (Task 3).

---

### Task 0: Branch and commit the spec and plan

**Files:**
- Create: `docs/superpowers/specs/2026-12-02-huddle-desk-refactor-design.md` (already written, commit as-is)
- Create: `docs/superpowers/plans/2026-12-02-huddle-desk-refactor.md` (this file)

**Interfaces:**
- Consumes: none.
- Produces: branch `refactor/providers-config-logging` off `main`.

- [ ] **Step 1: Create the branch**

Run: `git checkout -b refactor/providers-config-logging`
Expected: `Switched to a new branch 'refactor/providers-config-logging'`

- [ ] **Step 2: Commit the docs**

```bash
git add docs/superpowers/specs/2026-12-02-huddle-desk-refactor-design.md docs/superpowers/plans/2026-12-02-huddle-desk-refactor.md
git commit -m "docs: add huddle-desk refactor design and plan" -m "Co-Authored-By: Claude Haiku 5.5 <noreply@anthropic.com>"
```

---

### Task 1: Package scaffold and tooling

**Files:**
- Modify: `pyproject.toml`
- Modify: `.gitignore` (add a `logs/` line)
- Create: `src/huddle_desk/__init__.py`
- Test: `tests/test_package.py`

**Interfaces:**
- Consumes: none.
- Produces: importable package `huddle_desk` with `__version__ = "0.1.0"`; `pytest` available through `uv run pytest`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_package.py
def test_package_imports_with_version():
    import huddle_desk

    assert huddle_desk.__version__ == "0.1.0"
```

- [ ] **Step 2: Run it to verify it fails**

Run: `uv run pytest tests/test_package.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'huddle_desk'`, or pytest not installed).

- [ ] **Step 3: Add tooling and the package**

Run: `uv add --dev pytest`

Add to `pyproject.toml` (the project has no build system yet):

```toml
[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
packages = ["src/huddle_desk"]
```

Create `src/huddle_desk/__init__.py` with a docstring and `__version__ = "0.1.0"`.

Add `logs/` to `.gitignore`.

Run: `uv sync`

- [ ] **Step 4: Run the test to verify it passes**

Run: `uv run pytest tests/test_package.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add pyproject.toml uv.lock .gitignore src/huddle_desk/__init__.py tests/test_package.py
git commit -m "build: scaffold huddle_desk package and pytest" -m "Co-Authored-By: Claude Haiku 5.5 <noreply@anthropic.com>"
```

---

### Task 2: Settings and the single `load_dotenv()` call

**Files:**
- Create: `src/huddle_desk/config.py`
- Test: `tests/test_config.py`

**Interfaces:**
- Consumes: none.
- Produces:
  - `class ConfigError(ValueError)`
  - `@dataclass(frozen=True) class Settings`, with fields: `llm_provider: str`, `nvidia_model: str`, `google_model: str`, `groq_model: str`, `llm_temperature: float`, `section_thinking_enabled: bool`, `section_max_tokens: int`, `search_providers: tuple[str, ...]`, `search_max_results: int`, `crw_api_url: str | None`, `nvidia_api_key: str | None`, `google_api_key: str | None`, `groq_api_key: str | None`, `tavily_api_key: str | None`, `crw_api_key: str | None`, `default_max_analysts: int`, `max_turns: int`, `log_level: str`, `log_dir: Path`, `log_retention_days: int`.
  - `Settings.from_env(environ: Mapping[str, str]) -> Settings` (pure; does not load `.env`).
  - `get_settings() -> Settings`: `functools.lru_cache`d. Calls `load_dotenv()` once, then `Settings.from_env(os.environ)`. Task 3 adds the `configure_logging(settings)` call here.

Defaults are the design's Config table, exactly: `LLM_PROVIDER=nvidia`, `NVIDIA_MODEL=nvidia/nemotron-3-ultra-550b-a55b`, `GOOGLE_MODEL=gemini-3.8-flash`, `GROQ_MODEL=openai/gpt-oss-120b`, `LLM_TEMPERATURE=0`, `SECTION_THINKING_ENABLED=false`, `SECTION_MAX_TOKENS=4096`, `SEARCH_PROVIDERS=tavily,crw`, `SEARCH_MAX_RESULTS=3`, `DEFAULT_MAX_ANALYSTS=3`, `MAX_TURNS=2`, `LOG_LEVEL=INFO`, `LOG_DIR=logs`, `LOG_RETENTION_DAYS=7`. `CRW_API_URL` is unset by default.

Parsing rules: provider names are trimmed and lower-cased; `SEARCH_PROVIDERS` is split on commas, each item trimmed and lower-cased, and empty items are dropped. Booleans accept `true`/`false` in any case, otherwise `ConfigError`. `LOG_LEVEL` must be one of `DEBUG, INFO, WARNING, ERROR, CRITICAL` (case-insensitive), otherwise `ConfigError`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_config.py
import pytest
from pathlib import Path
from huddle_desk import config
from huddle_desk.config import ConfigError, Settings


def test_defaults():
    s = Settings.from_env({})
    assert s.llm_provider == "nvidia"
    assert s.nvidia_model == "nvidia/nemotron-3-ultra-550b-a55b"
    assert s.google_model == "gemini-3.8-flash"
    assert s.groq_model == "openai/gpt-oss-120b"
    assert s.llm_temperature == 0.0
    assert s.section_thinking_enabled is False
    assert s.section_max_tokens == 4096
    assert s.search_providers == ("tavily", "crw")
    assert s.search_max_results == 3
    assert s.crw_api_url is None
    assert s.default_max_analysts == 3
    assert s.max_turns == 2
    assert s.log_level == "INFO"
    assert s.log_dir == Path("logs")
    assert s.log_retention_days == 7


def test_provider_names_are_normalized():
    s = Settings.from_env({"LLM_PROVIDER": " Groq ", "SEARCH_PROVIDERS": "Tavily, CRW,"})
    assert s.llm_provider == "groq"
    assert s.search_providers == ("tavily", "crw")


def test_unknown_llm_provider_raises():
    with pytest.raises(ConfigError, match="openai"):
        Settings.from_env({"LLM_PROVIDER": "openai"})


def test_unknown_search_provider_raises():
    with pytest.raises(ConfigError, match="bing"):
        Settings.from_env({"SEARCH_PROVIDERS": "tavily,bing"})


def test_empty_search_providers_raises():
    with pytest.raises(ConfigError):
        Settings.from_env({"SEARCH_PROVIDERS": " , "})


def test_invalid_log_level_raises():
    with pytest.raises(ConfigError, match="LOUD"):
        Settings.from_env({"LOG_LEVEL": "LOUD"})


def test_numbers_and_booleans_parse():
    s = Settings.from_env({"LLM_TEMPERATURE": "0.2", "SECTION_MAX_TOKENS": "2048", "SECTION_THINKING_ENABLED": "TRUE"})
    assert s.llm_temperature == 0.2
    assert s.section_max_tokens == 2048
    assert s.section_thinking_enabled is True


def test_dotenv_loaded_once(monkeypatch):
    calls = []
    monkeypatch.setattr(config, "load_dotenv", lambda *a, **k: calls.append(1))
    monkeypatch.setattr(config, "configure_logging", lambda settings: None, raising=False)
    config.get_settings.cache_clear()
    config.get_settings()
    config.get_settings()
    assert len(calls) == 1
    config.get_settings.cache_clear()
```

- [ ] **Step 2: Run them to verify they fail**

Run: `uv run pytest tests/test_config.py -v`
Expected: FAIL (`ImportError` or `AttributeError` for `huddle_desk.config`).

- [ ] **Step 3: Implement `config.py`**

Implement the dataclass and `from_env` as specified above. Use a small helper `_get(environ, name, default)` that treats empty strings as unset. `get_settings` is `@functools.lru_cache(maxsize=1)` and does: `load_dotenv()`, then `Settings.from_env(os.environ)`. Import `load_dotenv` at module level as `from dotenv import load_dotenv`, so the test can patch `config.load_dotenv`. Do not add `configure_logging` yet. The test's `raising=False` covers that.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `uv run pytest tests/test_config.py -v`
Expected: all PASS

- [ ] **Step 5: Commit**

```bash
git add src/huddle_desk/config.py tests/test_config.py
git commit -m "feat: add Settings loaded once from env" -m "Co-Authored-By: Claude Haiku 5.5 <noreply@anthropic.com>"
```

---

### Task 3: Logging setup

**Files:**
- Create: `src/huddle_desk/logging_setup.py`
- Modify: `src/huddle_desk/config.py` (call `configure_logging(settings)` inside `get_settings`, after building the settings)
- Create: `tests/conftest.py` (fixture that removes `huddle_desk_*` handlers from the root logger after each test)
- Test: `tests/test_logging.py`

**Interfaces:**
- Consumes: `Settings` (Task 2).
- Produces: `configure_logging(settings: Settings) -> None`. Sets the root logger level to `settings.log_level`. Adds two handlers, both marked with `handler.name`:
  - `"huddle_desk_console"`: `StreamHandler` to stdout.
  - `"huddle_desk_file"`: `TimedRotatingFileHandler(settings.log_dir / "huddle-desk.log", when="midnight", backupCount=settings.log_retention_days, encoding="utf-8")`. Creates `log_dir` with `parents=True, exist_ok=True`.
  - Format: `%(asctime)s %(levelname)-8s %(name)s: %(message)s`.
  - Idempotent: a handler whose name is already on the root logger is not added again.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_logging.py
import logging
from logging.handlers import TimedRotatingFileHandler
from huddle_desk.config import Settings
from huddle_desk.logging_setup import configure_logging


def _named(name):
    return [h for h in logging.getLogger().handlers if h.name == name]


def test_creates_log_dir_and_file_handler(tmp_path):
    log_dir = tmp_path / "logs"
    configure_logging(Settings.from_env({"LOG_DIR": str(log_dir)}))
    assert log_dir.is_dir()
    assert len(_named("huddle_desk_file")) == 1


def test_writes_to_file(tmp_path):
    log_dir = tmp_path / "logs"
    configure_logging(Settings.from_env({"LOG_DIR": str(log_dir)}))
    logging.getLogger("huddle_desk.test").info("hello-from-test")
    for h in _named("huddle_desk_file"):
        h.flush()
    assert "hello-from-test" in (log_dir / "huddle-desk.log").read_text(encoding="utf-8")


def test_retention_matches_setting(tmp_path):
    configure_logging(Settings.from_env({"LOG_DIR": str(tmp_path), "LOG_RETENTION_DAYS": "7"}))
    handler = _named("huddle_desk_file")[0]
    assert isinstance(handler, TimedRotatingFileHandler)
    assert handler.backupCount == 7


def test_second_call_adds_no_handlers(tmp_path):
    settings = Settings.from_env({"LOG_DIR": str(tmp_path)})
    configure_logging(settings)
    configure_logging(settings)
    assert len(_named("huddle_desk_console")) == 1
    assert len(_named("huddle_desk_file")) == 1
```

```python
# tests/conftest.py
import logging
import pytest


@pytest.fixture(autouse=True)
def _reset_huddle_logging():
    yield
    root = logging.getLogger()
    for h in list(root.handlers):
        if h.name and h.name.startswith("huddle_desk_"):
            root.removeHandler(h)
            h.close()
```

- [ ] **Step 2: Run them to verify they fail**

Run: `uv run pytest tests/test_logging.py -v`
Expected: FAIL (`ModuleNotFoundError: huddle_desk.logging_setup`).

- [ ] **Step 3: Implement `logging_setup.py`, and call it from `config.py`**

Implement `configure_logging` as specified. Set the handler `name` attribute before adding it. In `config.py`, change `get_settings` to call `configure_logging(settings)` before returning. Do not import `config` from `logging_setup`, which avoids a cycle.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `uv run pytest tests/ -v`
Expected: all PASS (Tasks 1–3 tests).

- [ ] **Step 5: Commit**

```bash
git add src/huddle_desk/logging_setup.py src/huddle_desk/config.py tests/test_logging.py tests/conftest.py
git commit -m "feat: add console and daily rolling file logging" -m "Co-Authored-By: Claude Haiku 5.5 <noreply@anthropic.com>"
```

---

### Task 4: LLM router

**Files:**
- Create: `src/huddle_desk/llm.py`
- Test: `tests/test_llm.py`

**Interfaces:**
- Consumes: `Settings`, `ConfigError` (Task 2).
- Produces:
  - `get_llm(settings: Settings) -> BaseChatModel`, cached with `functools.lru_cache` (`Settings` is hashable). Builds:
    - `nvidia` → `ChatNVIDIA(model=settings.nvidia_model, temperature=settings.llm_temperature, api_key=settings.nvidia_api_key)`
    - `google` → `ChatGoogleGenerativeAI(model=settings.google_model, temperature=settings.llm_temperature, google_api_key=settings.google_api_key)`
    - `groq` → `ChatGroq(model=settings.groq_model, temperature=settings.llm_temperature, api_key=settings.groq_api_key)`
    - The API key for the chosen provider is checked first. If it is missing, raise `ConfigError` naming the env var (`NVIDIA_API_KEY`, `GOOGLE_API_KEY` or `GROQ_API_KEY`).
    - Before the first build, check the installed package for each class's keyword names (`grep -n "api_key\|google_api_key" .venv/Lib/site-packages/<pkg>/chat_models.py`). If a name differs, use the installed name and say so in the commit message.
  - `invoke_section(chat_model: BaseChatModel, messages: list[BaseMessage], settings: Settings) -> AIMessage`:
    - `nvidia`: `chat_model.with_thinking_mode(enabled=settings.section_thinking_enabled).bind(max_tokens=settings.section_max_tokens).invoke(messages)`
    - `groq`: `chat_model.bind(max_tokens=settings.section_max_tokens).invoke(messages)`
    - `google`: `chat_model.bind(max_output_tokens=settings.section_max_tokens).invoke(messages)`. Check the field name in the installed `langchain_google_genai` package first; use the name it defines.
    - If `section_thinking_enabled` is true for `google` or `groq`, log a WARNING and ignore it.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_llm.py
import logging
import pytest
from langchain_core.messages import AIMessage, HumanMessage
from huddle_desk.config import ConfigError, Settings
from huddle_desk import llm


class RecordingModel:
    """Fake chat model: records the calls made on it."""
    def __init__(self):
        self.calls = []

    def with_thinking_mode(self, enabled):
        self.calls.append(("thinking", enabled))
        return self

    def bind(self, **kwargs):
        self.calls.append(("bind", kwargs))
        return self

    def invoke(self, messages):
        self.calls.append(("invoke", len(messages)))
        return AIMessage(content="ok")


def test_missing_key_raises_before_building(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    settings = Settings.from_env({"LLM_PROVIDER": "groq"})
    llm.get_llm.cache_clear()
    with pytest.raises(ConfigError, match="GROQ_API_KEY"):
        llm.get_llm(settings)


def test_each_provider_builds_with_its_class(monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", "fake")
    monkeypatch.setenv("GOOGLE_API_KEY", "fake")
    monkeypatch.setenv("GROQ_API_KEY", "fake")
    from langchain_nvidia_ai_endpoints import ChatNVIDIA
    from langchain_google_genai import ChatGoogleGenerativeAI
    from langchain_groq import ChatGroq
    llm.get_llm.cache_clear()
    assert isinstance(llm.get_llm(Settings.from_env({"LLM_PROVIDER": "nvidia"})), ChatNVIDIA)
    assert isinstance(llm.get_llm(Settings.from_env({"LLM_PROVIDER": "google"})), ChatGoogleGenerativeAI)
    assert isinstance(llm.get_llm(Settings.from_env({"LLM_PROVIDER": "groq"})), ChatGroq)


def test_nvidia_section_turns_thinking_off_and_caps_tokens():
    model = RecordingModel()
    settings = Settings.from_env({"LLM_PROVIDER": "nvidia", "SECTION_MAX_TOKENS": "1234"})
    llm.invoke_section(model, [HumanMessage(content="x")], settings)
    assert ("thinking", False) in model.calls
    assert ("bind", {"max_tokens": 1234}) in model.calls


def test_thinking_requested_on_groq_logs_warning_and_is_ignored(caplog):
    model = RecordingModel()
    settings = Settings.from_env({"LLM_PROVIDER": "groq", "SECTION_THINKING_ENABLED": "true"})
    with caplog.at_level(logging.WARNING, logger="huddle_desk.llm"):
        llm.invoke_section(model, [HumanMessage(content="x")], settings)
    assert not any(c[0] == "thinking" for c in model.calls)
    assert any("thinking" in r.message.lower() for r in caplog.records)
```

- [ ] **Step 2: Run them to verify they fail**

Run: `uv run pytest tests/test_llm.py -v`
Expected: FAIL (`ModuleNotFoundError: huddle_desk.llm`).

- [ ] **Step 3: Implement `llm.py`**

Implement `get_llm` and `invoke_section` as specified. The key check and the `ConfigError` come before any class is constructed. Use `logger = logging.getLogger(__name__)`. Log at INFO once per build: provider and model name, never the key.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `uv run pytest tests/test_llm.py -v`
Expected: all PASS

- [ ] **Step 5: Commit**

```bash
git add src/huddle_desk/llm.py tests/test_llm.py
git commit -m "feat: add LLM provider router for nvidia, google and groq" -m "Co-Authored-By: Claude Haiku 5.5 <noreply@anthropic.com>"
```

---

### Task 5: Search tools

**Files:**
- Create: `src/huddle_desk/tools.py`
- Test: `tests/test_tools.py`

**Interfaces:**
- Consumes: `get_settings()` (Task 2) for the Tavily and CRW keys and `CRW_API_URL`.
- Produces:
  - `tavily_search(query: str, max_results: int = 3) -> list[dict]`, decorated with `@tool` from `langchain_core.tools`. Builds `TavilySearch(max_results=max_results, tavily_api_key=...)` from `langchain_tavily`, calls `.invoke({"query": query})`, and normalizes the raw response with `raw.get("results", raw)`. Each item becomes `{"url": item.get("url", ""), "content": item.get("content", "")}`.
  - `crw_search(query: str, max_results: int = 3) -> list[dict]`, decorated with `@tool`. Builds `CrwClient(api_url=settings.crw_api_url, api_key=settings.crw_api_key)` from `crw`, calls `.search(query, limit=max_results)`. The response is a list, or a dict with a `results` key. Each item becomes `{"url": ..., "content": item.get("content") or item.get("snippet") or item.get("description") or ""}`.
  - `SEARCH_TOOLS: dict[str, BaseTool] = {"tavily": tavily_search, "crw": crw_search}`.
  - Build the clients inside the function, not at import time, so importing `tools.py` reads no env.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_tools.py
import pytest
from huddle_desk import config, tools


@pytest.fixture(autouse=True)
def _fresh_settings(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "fake")
    monkeypatch.setenv("CRW_API_KEY", "fake")
    config.get_settings.cache_clear()
    yield
    config.get_settings.cache_clear()


class FakeTavily:
    response = {"results": [{"url": "u1", "content": "c1"}]}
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
    FakeCrw.response = []
    tools.crw_search.invoke({"query": "q"})
    assert FakeCrw.init_kwargs == {"api_url": "http://localhost:3000", "api_key": "fake"}


def test_registry_keys():
    assert set(tools.SEARCH_TOOLS) == {"tavily", "crw"}
```

- [ ] **Step 2: Run them to verify they fail**

Run: `uv run pytest tests/test_tools.py -v`
Expected: FAIL (`ModuleNotFoundError: huddle_desk.tools`).

- [ ] **Step 3: Implement `tools.py`**

Implement as specified. Get settings with `get_settings()` inside each function.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `uv run pytest tests/test_tools.py -v`
Expected: all PASS

- [ ] **Step 5: Commit**

```bash
git add src/huddle_desk/tools.py tests/test_tools.py
git commit -m "feat: add tavily and fastcrw search tools" -m "Co-Authored-By: Claude Haiku 5.5 <noreply@anthropic.com>"
```

---

### Task 6: Search fan-out and formatting

**Files:**
- Create: `src/huddle_desk/search.py`
- Test: `tests/test_search.py`

**Interfaces:**
- Consumes: `SEARCH_TOOLS` (Task 5), `Settings` (Task 2).
- Produces:
  - `class SearchError(RuntimeError)`
  - `run_search(query: str, settings: Settings) -> list[dict]`. For each name in `settings.search_providers`, in order, runs `SEARCH_TOOLS[name].invoke({"query": query, "max_results": settings.search_max_results})` concurrently with `concurrent.futures.ThreadPoolExecutor`. A provider that raises is logged at WARNING with `exc_info=True` and skipped. Results are merged in provider order. If no provider returns, raise `SearchError`.
  - `format_documents(results: list[dict]) -> str`. Each item becomes `f'<Document href="{url}"/>\n{content}\n</Document>'`, joined with `"\n\n---\n\n"`. An empty list gives `""`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_search.py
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
```

- [ ] **Step 2: Run them to verify they fail**

Run: `uv run pytest tests/test_search.py -v`
Expected: FAIL (`ModuleNotFoundError: huddle_desk.search`).

- [ ] **Step 3: Implement `search.py`**

Implement `run_search` and `format_documents` as specified. Use `logger = logging.getLogger(__name__)`. Log at INFO: providers requested and total results. Log the query at DEBUG only (`logger.debug("query=%r", query)`).

- [ ] **Step 4: Run the tests to verify they pass**

Run: `uv run pytest tests/test_search.py -v`
Expected: all PASS

- [ ] **Step 5: Commit**

```bash
git add src/huddle_desk/search.py tests/test_search.py
git commit -m "feat: run enabled search providers in parallel and merge" -m "Co-Authored-By: Claude Haiku 5.5 <noreply@anthropic.com>"
```

---

### Task 7: Move the code into the package with the approved names

**Files:**
- Create: `src/huddle_desk/objects.py`, `states.py`, `prompts.py`, `routing.py`, `nodes.py`, `graphs/__init__.py`, `graphs/analyst_review.py`, `graphs/analyst_interview.py`, `graphs/research_report.py`
- Modify: `langgraph.json`
- Delete: `src/utils/` (all files), `main.py`
- Test: `tests/test_graphs.py`

**Interfaces:**
- Consumes: `get_llm`, `invoke_section` (Task 4); `SearchQuery`, `Analyst`, `Perspectives` renamed to `AnalystPanel` in `objects.py`; `get_settings` (Task 2); `run_search`, `format_documents` (Task 6).
- Produces:
  - Modules as in the spec's Package layout.
  - `nodes.py` defines a helper `_chat_model() -> BaseChatModel` that returns `get_llm(get_settings())`. Every former `llm` call uses `_chat_model()`. Nothing is built at import time.
  - `graphs/analyst_review.py` exposes `graph`.
  - `graphs/analyst_interview.py` exposes `interview_builder` and `graph`.
  - `graphs/research_report.py` exposes `builder` and `graph`. It imports `interview_builder` from `analyst_interview`.
  - Node and edge names follow the spec's Names tables for this task: `create_analysts` → `generate_analysts`, `human_feedback` → `review_analysts`, `should_continue` → `route_after_review`, `ask_question` → `generate_question`, `answer_question` → `generate_answer`, `route_messages` → `route_interview_turn`, `conduct_interview` → `run_interview`, `initiate_all_interviews` → `dispatch_interviews`, `finalize_report` → `assemble_report`. `initiate_all_interviews` must return `Send("run_interview", ...)`.
  - `langgraph.json`: `{"graphs": {"analyst_review": "./src/huddle_desk/graphs/analyst_review.py:graph", "analyst_interview": "./src/huddle_desk/graphs/analyst_interview.py:graph", "research_report": "./src/huddle_desk/graphs/research_report.py:graph"}, "dependencies": ["."], "env": ".env", "python_version": "3.13"}`.
  - State classes renamed as in the spec's Names table: `AnalystReviewState`, `AnalystInterviewState`, `ResearchReportState`. The `search_web_1`/`search_web_2` pair stays as it is in this task and merges in Task 8. The `section` key and `save_interview` node stay in this task and change in Task 8.
  - Remove every `load_dotenv()` call and every `from utils` import.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_graphs.py
import importlib
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_langgraph_json_names_the_three_graphs():
    cfg = json.loads((ROOT / "langgraph.json").read_text(encoding="utf-8"))
    assert set(cfg["graphs"]) == {"analyst_review", "analyst_interview", "research_report"}


@pytest.mark.parametrize("module", [
    "huddle_desk.graphs.analyst_review",
    "huddle_desk.graphs.analyst_interview",
    "huddle_desk.graphs.research_report",
])
def test_graph_module_imports_without_api_keys(module, monkeypatch):
    for key in ("NVIDIA_API_KEY", "GOOGLE_API_KEY", "GROQ_API_KEY", "TAVILY_API_KEY", "CRW_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    mod = importlib.import_module(module)
    assert mod.graph is not None
```

- [ ] **Step 2: Run it to verify it fails**

Run: `uv run pytest tests/test_graphs.py -v`
Expected: FAIL (`KeyError`/`ModuleNotFoundError` for the new graph modules).

- [ ] **Step 3: Move and rename**

Move each file's content into the new location, applying the Names tables. Keep the function bodies and prompt text the same, except for the renames. Use absolute imports (`from huddle_desk.states import ...`). Delete `src/utils/` and `main.py` with `git rm`. Update `langgraph.json` as specified above.

- [ ] **Step 4: Run the test to verify it passes**

Run: `uv run pytest tests/ -v`
Expected: all PASS

- [ ] **Step 5: Commit**

```bash
git add -A src/huddle_desk langgraph.json tests/test_graphs.py
git rm -r -q src/utils main.py
git commit -m "refactor: move graphs into huddle_desk package with approved names" -m "Co-Authored-By: Claude Haiku 5.5 <noreply@anthropic.com>"
```

---

### Task 8: Interview search node, turn routing, and the memo bug fix

**Files:**
- Modify: `src/huddle_desk/nodes.py` (replace `search_web_1` and `search_web_2` with `search_web`; `save_interview` removed; `write_section` writes `memos`)
- Modify: `src/huddle_desk/routing.py` (`route_interview_turn` returns `generate_question` or `write_section`)
- Modify: `src/huddle_desk/states.py` (`AnalystInterviewState`: `search_results` and `memos` are `Annotated[list, operator.add]`; `interview` removed; `context` renamed `search_results`; `section` renamed `memos`. `ResearchReportState.sections` renamed `memos`, same reducer. Define `EXPERT_NAME = "expert"` here.)
- Modify: `src/huddle_desk/graphs/analyst_interview.py` (edges: `START → generate_question → search_web → generate_answer → route_interview_turn → (generate_question | write_section)`; `write_section → END`)
- Modify: `src/huddle_desk/graphs/research_report.py` (`dispatch_interviews` reads `memos`)
- Modify: `src/huddle_desk/nodes.py` report nodes (`write_report`, `write_introduction`, `write_conclusion`, `assemble_report`) read `memos` instead of `sections`, and `content` stays as the body key.
- Test: `tests/test_interview.py`

**Interfaces:**
- Consumes: `run_search`, `format_documents` (Task 6); `_chat_model()` and `invoke_section` (Tasks 4, 7); `get_settings` (Task 2).
- Produces:
  - `search_web(state: AnalystInterviewState) -> dict`: generates one `SearchQuery` from `state["messages"]` with `SEARCH_INSTRUCTIONS`, calls `run_search(query.query, get_settings())`, returns `{"search_results": [format_documents(results)]}`.
  - `route_interview_turn(state: AnalystInterviewState) -> Literal["generate_question", "write_section"]`: counts `AIMessage`s whose `name == EXPERT_NAME`. Returns `"write_section"` when that count is `>= state.get("max_turns", get_settings().max_turns)`, otherwise `"generate_question"`.
  - `write_section(state) -> dict` returns `{"memos": [text]}`.

This task fixes the bug: today the subgraph writes `section` and the parent reads `sections`. After this task both sides use `memos`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_interview.py
from typing import Annotated
import operator

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END, START, StateGraph

from huddle_desk import nodes, routing
from huddle_desk.config import get_settings
from huddle_desk.graphs.analyst_interview import graph as interview_graph
from huddle_desk.objects import SearchQuery
from huddle_desk.states import ResearchReportState


def test_route_stops_after_max_turns():
    expert = AIMessage(content="a", name="expert")
    state_one = {"messages": [HumanMessage(content="q"), expert], "max_turns": 2}
    assert routing.route_interview_turn(state_one) == "generate_question"
    state_two = {"messages": [expert, expert], "max_turns": 2}
    assert routing.route_interview_turn(state_two) == "write_section"


def test_route_uses_env_default_when_state_omits_max_turns(monkeypatch):
    monkeypatch.setenv("MAX_TURNS", "1")
    get_settings.cache_clear()
    state = {"messages": [AIMessage(content="a", name="expert")]}
    assert routing.route_interview_turn(state) == "write_section"
    get_settings.cache_clear()


class FakeStructured:
    def invoke(self, messages):
        return SearchQuery(query="fake query")


class FakeChat:
    def with_structured_output(self, schema):
        return FakeStructured()

    def invoke(self, messages):
        return AIMessage(content="fake answer")

    def with_thinking_mode(self, enabled):
        return self

    def bind(self, **kwargs):
        return self


def test_bug_memos_reach_the_parent_graph(monkeypatch):
    monkeypatch.setattr(nodes, "_chat_model", lambda: FakeChat())
    monkeypatch.setattr(nodes, "run_search", lambda q, s: [{"url": "u", "content": "c"}])

    builder = StateGraph(ResearchReportState)
    builder.add_node("run_interview", interview_graph)
    builder.add_edge(START, "run_interview")
    builder.add_edge("run_interview", END)
    parent = builder.compile()

    analyst = {"name": "A", "role": "R", "affiliation": "X", "description": "D"}
    out = parent.invoke({
        "topic": "t",
        "analyst": analyst,
        "messages": [HumanMessage(content="So you said you were writing an article on t.")],
    })
    assert len(out["memos"]) == 1
```

Note on the last test: the analyst dict has exactly the four `Analyst` fields. The test asserts that a parent graph whose state has `memos` receives the subgraph's `memos`.

- [ ] **Step 2: Run them to verify they fail**

Run: `uv run pytest tests/test_interview.py -v`
Expected: FAIL (`AttributeError` on `routing.route_interview_turn`, or the memos assertion fails with `KeyError: 'memos'`).

- [ ] **Step 3: Implement the changes**

Make the node, state and edge changes as listed. Remove `save_interview` and the `get_buffer_string` import. In `search_web`, call `run_search`, not the tool directly. Use `get_settings()` for `max_results` and the provider list.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `uv run pytest tests/ -v`
Expected: all PASS

- [ ] **Step 5: Commit**

```bash
git add -A src/huddle_desk tests/test_interview.py
git commit -m "fix: pass interview memos to the report graph and merge search nodes" -m "Co-Authored-By: Claude Haiku 5.5 <noreply@anthropic.com>"
```

---

### Task 9: Node-level clean-up

**Files:**
- Modify: `src/huddle_desk/nodes.py`
- Modify: `src/huddle_desk/prompts.py` (no text changes)
- Test: `tests/test_nodes.py`

**Interfaces:**
- Consumes: `invoke_section` (Task 4); `AnalystPanel` (Task 7).
- Produces:
  - `generate_analysts` uses `_chat_model().with_structured_output(AnalystPanel)`.
  - `write_section` calls `invoke_section(_chat_model(), [SystemMessage(...), HumanMessage(...)], get_settings())`. The old `llm.with_thinking_mode(...).invoke(..., max_tokens=4096)` call is gone.
  - `write_introduction` and `write_conclusion` pass `SystemMessage(content=instructions)` as the first message, not a raw string.
  - `assemble_report` removes only the `## Insights` heading prefix. It splits off `## Sources` with `str.partition` and does not use a bare `except`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_nodes.py
from langchain_core.messages import SystemMessage
from huddle_desk import nodes


def test_assemble_report_removes_only_the_heading():
    state = {
        "content": "## Insights\n\nBody [1]\n\n## Sources\n[1] x",
        "introduction": "# Intro",
        "conclusion": "## Conclusion\nEnd",
    }
    report = nodes.assemble_report(state)["final_report"]
    assert "## Insights" not in report
    assert "Body [1]" in report
    assert report.rstrip().endswith("[1] x")


def test_assemble_report_keeps_text_that_starts_with_insight_letters():
    state = {"content": "Insightful analysis of the field.", "introduction": "I", "conclusion": "C"}
    report = nodes.assemble_report(state)["final_report"]
    assert "Insightful analysis of the field." in report


class RecordingChat:
    def __init__(self):
        self.seen = None
    def bind(self, **kwargs):
        return self
    def invoke(self, messages):
        self.seen = messages
        from langchain_core.messages import AIMessage
        return AIMessage(content="intro")


def test_introduction_uses_a_system_message(monkeypatch):
    chat = RecordingChat()
    monkeypatch.setattr(nodes, "_chat_model", lambda: chat)
    nodes.write_introduction({"topic": "t", "memos": []})
    assert isinstance(chat.seen[0], SystemMessage)
```

- [ ] **Step 2: Run them to verify they fail**

Run: `uv run pytest tests/test_nodes.py -v`
Expected: `test_assemble_report_keeps_text_that_starts_with_insight_letters` FAILS with the old `strip` behaviour (`"ful analysis of the field."`). The introduction test fails because a raw string is passed.

- [ ] **Step 3: Implement the changes**

Apply the four changes listed above. The `write_introduction` and `write_conclusion` state keys are `memos` now. `assemble_report` reads `state["content"]`. Use `partition`, and keep the same output layout as today: `introduction + "\n\n---\n\n" + body + "\n\n---\n\n" + conclusion`, then the sources appended under `## Sources` when present.


- [ ] **Step 4: Run the tests to verify they pass**

Run: `uv run pytest tests/ -v`
Expected: all PASS

- [ ] **Step 5: Commit**

```bash
git add -A src/huddle_desk tests/test_nodes.py
git commit -m "fix: strip only the insights heading and use system messages for intro and conclusion" -m "Co-Authored-By: Claude Haiku 5.5 <noreply@anthropic.com>"
```

---

### Task 10: Logging statements across the code

**Files:**
- Modify: `src/huddle_desk/nodes.py`, `routing.py`, `search.py`, `llm.py`, `config.py`, `graphs/*.py`
- Test: `tests/test_logging_statements.py`

**Interfaces:**
- Consumes: `logging.getLogger(__name__)` in every module.
- Produces this log output:
  - INFO: each node start and finish, with the analyst name, memo count or search result count. Example: `generate_analysts: requested=3 produced=3`.
  - INFO: `route_interview_turn` decision with turn count and `max_turns`.
  - INFO: `run_search` providers and total results (Task 6).
  - INFO: `get_llm` provider and model (Task 4).
  - INFO: `get_settings` provider summary: LLM provider, model, search providers, log level. Never keys.
  - WARNING: a failed search provider (Task 6); thinking ignored on non-NVIDIA providers (Task 4).
  - DEBUG only: prompts, search queries and results, generated answers and memo text.
  - ERROR with `logger.exception`: a node that raises. Re-raise.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_logging_statements.py
import logging
from huddle_desk import config, nodes
from huddle_desk.search import run_search
from huddle_desk.config import Settings


def test_settings_log_summary_never_contains_keys(monkeypatch, caplog):
    monkeypatch.setenv("GROQ_API_KEY", "sekret-groq-value")
    monkeypatch.setattr(config, "load_dotenv", lambda *a, **k: None)
    config.get_settings.cache_clear()
    with caplog.at_level(logging.INFO):
        config.get_settings()
    text = caplog.text
    assert "sekret-groq-value" not in text
    config.get_settings.cache_clear()


def test_search_query_logged_only_at_debug(monkeypatch, caplog):
    class Ok:
        def invoke(self, args): return [{"url": "u", "content": "c"}]
    from huddle_desk import search
    monkeypatch.setattr(search, "SEARCH_TOOLS", {"tavily": Ok()})
    settings = Settings.from_env({"SEARCH_PROVIDERS": "tavily"})
    with caplog.at_level(logging.INFO, logger="huddle_desk.search"):
        run_search("needle-query", settings)
    assert "needle-query" not in caplog.text
    with caplog.at_level(logging.DEBUG, logger="huddle_desk.search"):
        run_search("needle-query", settings)
    assert "needle-query" in caplog.text
```

- [ ] **Step 2: Run them to verify they fail**

Run: `uv run pytest tests/test_logging_statements.py -v`
Expected: the settings test may pass already. The DEBUG test passes only if Task 6 logged the query at DEBUG. Any failure here means a missing statement to add.

- [ ] **Step 3: Add the log statements**

Add `logger = logging.getLogger(__name__)` to each module. Add the INFO, WARNING, DEBUG and ERROR statements from the list above. Use `%s` placeholders, not f-strings, in every log call. Never include a key value or the `Settings` object in a message.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `uv run pytest tests/ -v`
Expected: all PASS

- [ ] **Step 5: Commit**

```bash
git add -A src/huddle_desk tests/test_logging_statements.py
git commit -m "feat: add logger statements to nodes, routing, search and llm" -m "Co-Authored-By: Claude Haiku 5.5 <noreply@anthropic.com>"
```

---

### Task 11: `.env.example` lists every setting

**Files:**
- Modify: `.env.example`
- Test: `tests/test_env_example.py`

**Interfaces:**
- Consumes: the env var names in the spec's Config table and the API key names.
- Produces: `.env.example` with a commented entry for each name. API key values are blank. Other values are the defaults from Task 2.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_env_example.py
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

EXPECTED = {
    "LLM_PROVIDER", "NVIDIA_MODEL", "GOOGLE_MODEL", "GROQ_MODEL", "LLM_TEMPERATURE",
    "SECTION_THINKING_ENABLED", "SECTION_MAX_TOKENS", "SEARCH_PROVIDERS", "SEARCH_MAX_RESULTS",
    "CRW_API_URL", "DEFAULT_MAX_ANALYSTS", "MAX_TURNS", "LOG_LEVEL", "LOG_DIR", "LOG_RETENTION_DAYS",
    "NVIDIA_API_KEY", "GROQ_API_KEY", "GOOGLE_API_KEY", "TAVILY_API_KEY", "CRW_API_KEY",
    "LANGSMITH_TRACING", "LANGSMITH_ENDPOINT", "LANGSMITH_API_KEY", "LANGSMITH_AGENT_ID", "LANGSMITH_AGENT_ENVIRONMENT",
}


def _keys():
    return {
        line.split("=", 1)[0].strip()
        for line in (ROOT / ".env.example").read_text(encoding="utf-8").splitlines()
        if "=" in line and not line.lstrip().startswith("#")
    }


def test_every_setting_is_listed():
    assert EXPECTED <= _keys()


def test_api_key_values_are_blank():
    text = (ROOT / ".env.example").read_text(encoding="utf-8")
    for key in ("NVIDIA_API_KEY", "GROQ_API_KEY", "GOOGLE_API_KEY", "TAVILY_API_KEY", "CRW_API_KEY", "LANGSMITH_API_KEY"):
        assert f"{key}=\n" in text or text.rstrip().endswith(f"{key}=")
```

- [ ] **Step 2: Run it to verify it fails**

Run: `uv run pytest tests/test_env_example.py -v`
Expected: FAIL on `test_every_setting_is_listed` (the new names are missing).

- [ ] **Step 3: Update `.env.example`**

Keep the existing key sections and add a commented block for each new variable, with its default value and a one-line description. Keep every API key value blank.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `uv run pytest tests/ -v`
Expected: all PASS

- [ ] **Step 5: Commit**

```bash
git add .env.example tests/test_env_example.py
git commit -m "docs: list every setting in .env.example" -m "Co-Authored-By: Claude Haiku 5.5 <noreply@anthropic.com>"
```

---

### Task 12: Verification

**Files:** none changed unless a check fails.

**Interfaces:**
- Consumes: the whole package.
- Produces: evidence that the refactor works, and the one real interview run the spec asks for.

- [ ] **Step 1: Full test suite**

Run: `uv run pytest -v`
Expected: all tests PASS, with no network calls. If any test tries the network, stop and fix the test.

- [ ] **Step 2: Graphs load under their new names**

Run: `uv run python -c "from huddle_desk.graphs import analyst_review, analyst_interview, research_report; print(sorted(analyst_review.graph.get_graph().nodes), sorted(analyst_interview.graph.get_graph().nodes), sorted(research_report.graph.get_graph().nodes))"`
Expected: node lists that match the Names table. `analyst_interview` shows `generate_question`, `search_web`, `generate_answer`, `write_section`. `research_report` shows `run_interview` and `assemble_report`.

- [ ] **Step 3: Real interview run (NVIDIA, one analyst)**

Re-run the scratchpad script from the bug check, changed only to import `huddle_desk.graphs.research_report` and use `thread_id` `verify`. It calls paid APIs. The user approved this run on NVIDIA.
Expected: the output shows `memos count: 1`, where the original run showed `sections count: 0`. A `final_report` is written. Record the number of memo characters.

- [ ] **Step 4: Report the results**

Report the pytest summary line, the graph node lists, and the memo count from Step 3 to the user, with any failure output. Note whether the `Analyst` deserialization warning still appears.

---

## Self-Review Notes

- **Spec coverage:** Config table (Tasks 2, 11); LLM router (Task 4); search router and tools (Tasks 5, 6); package layout and graph names (Task 7); names (Tasks 7–9); bug fix (Task 8); `finalize_report` fix (Task 9); logging (Tasks 3, 10); tests (each task); `.env.example` (Task 11); verification (Task 12); dead code (Tasks 7, 8, 7 deletes `main.py` and `utils/`); one shared search query (Task 8).
- **Review Focus coverage:** lines 1 and 5 (Task 2), line 2 (Task 4), line 3 (Task 5), line 4 (Task 6).
- **Names check:** `run_search` is used in Tasks 6, 8 and 10. `_chat_model` is introduced in Task 7 and used in Tasks 8 and 9. `memos` is the key from Task 8 on.

---

## Execution Handoff

Plan complete and saved to `docs/superpowers/plans/2026-12-02-huddle-desk-refactor.md`. Please review the plan. Which execution approach would you prefer?

- **Subagent-driven**: a fresh subagent implements each task, and a fresh reviewer checks it before the next one starts, then a whole-branch review at the end. Most thorough, but it costs a fresh context per task and per review.
- **Native**: I implement every task myself in this session, then one fresh reviewer on the most capable model checks the whole branch. Cheapest and fastest, with no independent review until the end.

**I recommend Native.** The 13 tasks depend on each other's interfaces, but a single session keeps those interfaces in view, and a mistake in this refactor is easy to catch with the tests and the real run in Task 12. Does the plan capture what you want, and which approach should we use?
