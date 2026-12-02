# huddle-desk refactor: provider routing, config, logging, layout

Date: 2026-12-02
Status: Approved 2026-12-02

## Intent and why

huddle-desk turns a topic into analyst personas, lets a human approve them, interviews each analyst with web search, and merges the memos into a Markdown report.

It is run locally through `langgraph dev` / LangGraph Studio. The refactor makes the model and search providers swappable through env vars, makes every tunable value configurable without code edits, adds logging that can be read after a run, and moves the code into a standard Python package layout. It also removes dead code and fixes the bug found in the interview-to-report hand-off.

## Goals

1. One env var picks the LLM provider for the whole app: `LLM_PROVIDER = nvidia | google | groq`.
2. Search runs a configurable list of providers in parallel and merges their results: `SEARCH_PROVIDERS = tavily,crw`.
3. Every tunable value that is hard-coded today is read from an env var, with a default. `.env.example` lists all of them.
4. `load_dotenv()` runs exactly once, in one module, and every other module reads settings from that place.
5. Logging goes to the console and to a daily rolling file (7 days kept). Node, router and search steps are logged, and prompts, queries and answers are logged at DEBUG.
6. The code is a proper package: `src/huddle_desk/`, absolute imports, no `sys.path` tricks.
7. Dead code is removed. The section-to-sections bug is fixed and verified by a real run.
8. Unit tests cover routing, config, logging and the graphs compiling. The tests make no API calls.

## Non-goals

- No new features in the interview or report content (prompts stay as they are).
- No deployment to LangGraph Platform. Local runs only.
- No change to the approval words in `human_feedback` (`yes`, `perfect`, `continue`, `okay`).
- No automatic fallback between providers when one fails. Failures are logged and raised.

## Anti-goals

- A refactor that changes what an interview or report says, beyond the fixes listed here.
- Any call to a paid API from the test suite.
- Printing values from `.env`, which holds real keys.

## Constraints

- Python 3.13 (`.python-version`, `pyproject.toml`).
- LangGraph and LangChain are already pinned in `uv.lock`. New dependencies are pytest (dev only) and a build backend for the package.
- The LangGraph server loads `.env` itself (`langgraph.json` has `"env": ".env"`). The app's own `load_dotenv()` must not conflict with that.
- NVIDIA's client has `with_thinking_mode()`. Google and Groq clients do not. Thinking must be handled per provider.
- CRW reads `CRW_API_KEY` from the environment and accepts an optional `api_url`.
- Tavily's `TavilySearch` is already a LangChain tool (`BaseTool`).

## Approaches

**LLM routing.** Three ways were considered:

- A. One env var picks one provider and one model for every node. *(chosen)*
- B. Per-node provider settings. Flexible, but more config to get wrong, and not asked for.
- C. Per-run config through LangGraph `configurable`, so Studio can switch providers. Possible later; not asked for now.

**Search routing.** Three ways were considered:

- A. Pick one provider with an env var. Rejected: you chose a list.
- B. Run a list of providers in parallel, merge the results. *(chosen)*
- C. Keep both search nodes hard-wired in the graph. Rejected: that's today's behaviour, not a router.

**Search tools.** Three ways were considered:

- A. Each provider is a `@tool` with one shared signature. The graph calls them directly, in parallel. The LLM does not choose them. *(chosen)*
- B. Give the LLM the tools through `bind_tools` and a `ToolNode`, so it decides when and what to search. More capable, but it changes interview flow and cost.
- C. Plain functions with no decorator. Same behaviour as A without the schema and name.

## Design

### Package layout

```
src/huddle_desk/
  __init__.py
  config.py             # the only load_dotenv() call; get_settings() is cached
  logging_setup.py      # configure_logging(): console + daily rolling file
  llm.py                # get_llm(settings) -> chat model for the chosen provider
  tools.py              # tavily_search and crw_search as @tool; SEARCH_TOOLS registry
  search.py             # search_web(query): runs the enabled providers in parallel, merges
  objects.py            # Analyst, Perspectives, SearchQuery   (moved from utils/)
  states.py             # GenerateAnalystsState, InterviewState, ResearchGraphState
  prompts.py            # unchanged text
  edges.py              # routing functions
  nodes.py              # graph nodes
  graphs/
    analyst_review.py   # graph: analyst_review   (was create_analysts)
    analyst_interview.py  # graph: analyst_interview (was answer_questions)
    research_report.py  # graph: research_report  (was research_agent)
tests/
  test_config.py
  test_llm.py
  test_search.py
  test_logging.py
  test_graphs.py
```

`src/utils/` is removed. Its files move into `src/huddle_desk/`. `main.py` is deleted. `pyproject.toml` gets a build backend (hatchling, `packages = ["src/huddle_desk"]`) so `langgraph.json` can depend on `"."` alone.

### Graph names

| Today | After |
|---|---|
| `create_analysts` | `analyst_review` |
| `answer_questions` | `analyst_interview` |
| `research_agent` | `research_report` |

`langgraph.json` points to the new module paths.

### Names: nodes, edges, state, variables

Names follow the verb-object style LangGraph examples use, and each name says what the thing produces or decides. Names not listed keep their current name.

**Analyst review graph (was `create_analysts`)**

| Today | After | Kind | Why |
|---|---|---|---|
| node `create_analysts` | `generate_analysts` | node | It generates the panel; the verb says what it does |
| node `human_feedback` | `review_analysts` | node | It pauses for the human review |
| edge `should_continue` | `route_after_review` | conditional edge | Says where it routes after review |

**Analyst interview graph (was `answer_questions`)**

| Today | After | Kind | Why |
|---|---|---|---|
| node `ask_question` | `generate_question` | node | Produces one question |
| node `search_web_1` and `search_web_2` | `search_web` | node | One node; both providers run inside it |
| node `answer_question` | `generate_answer` | node | Produces one expert answer |
| node `save_interview` | removed | node | It only set the unused `interview` key |
| edge `route_messages` | `route_interview_turn` | conditional edge | Chooses between another question and writing the memo |
| `name="expert"` default argument | `EXPERT_NAME` constant | variable | No default argument; one shared value |

**Research report graph (was `research_agent`)**

| Today | After | Kind | Why |
|---|---|---|---|
| node `conduct_interview` | `run_interview` | node | Runs one interview; it is fanned out per analyst |
| node `write_report` | `write_report` | node | Kept |
| node `write_introduction` | `write_introduction` | node | Kept |
| node `write_conclusion` | `write_conclusion` | node | Kept |
| node `finalize_report` | `assemble_report` | node | It joins the parts into one document |
| edge `initiate_all_interviews` | `dispatch_interviews` | conditional edge | Fans out with `Send`, or loops back to review |

**State classes**

| Today | After | Why |
|---|---|---|
| `GenerateAnalystsState` | `AnalystReviewState` | Matches the graph it belongs to |
| `InterviewState` | `AnalystInterviewState` | Same |
| `ResearchGraphState` | `ResearchReportState` | Same |
| `Perspectives` | `AnalystPanel` | It is the list of analysts the model returns |

**State keys**

| Today | After | Why |
|---|---|---|
| `context` (interview) | `search_results` | Says what the list holds |
| `section` (interview output, the bug) | `memos` | The report prompt calls them memos; the parent key is `memos` too |
| `sections` (research parent) | `memos` | Same as above; the bug fix uses this name on both sides |
| `content` | `report_body` | Separates it from the final report |
| `interview` | removed | Dead code |

**Local variables and functions**

| Today | After |
|---|---|
| `llm` (module-level object in `models.py`) | `chat_model` (returned by `get_llm()`) |
| `data` (raw search response) | `raw_results` |
| `formatted_results` | `formatted_search_results` |
| `formatted_str_sections` | `memos_text` |
| `section` (local, from `write_section`) | `memo` |
| `search_query` | kept |
| `system_message` | kept |

**Files**

| Today | After | Why |
|---|---|---|
| `utils/edges.py` | `routing.py` | Its functions are routing decisions, not graph edges |
| `utils/nodes.py` | `nodes.py` | Kept |
| `utils/states.py` | `states.py` | Kept |
| `utils/objects.py` | `objects.py` | Kept |
| `utils/prompts.py` | `prompts.py` | Kept; prompt names stay the same |

### Config (`config.py`)

- `load_dotenv()` is called once, inside `get_settings()`, which is `functools.lru_cache`d. No other module calls `load_dotenv()`.
- `Settings` is a frozen dataclass. It is built from env vars with the defaults below. Unknown `LLM_PROVIDER` or `SEARCH_PROVIDERS` values raise at startup.

| Env var | Default | Used by |
|---|---|---|
| `LLM_PROVIDER` | `nvidia` | llm.py |
| `NVIDIA_MODEL` | `nvidia/nemotron-3-ultra-550b-a55b` | llm.py |
| `GOOGLE_MODEL` | `gemini-3.8-flash` | llm.py |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | llm.py |
| `LLM_TEMPERATURE` | `0` | llm.py |
| `SECTION_THINKING_ENABLED` | `false` | write_section (NVIDIA only; other providers log a warning and ignore it) |
| `SECTION_MAX_TOKENS` | `4096` | write_section |
| `SEARCH_PROVIDERS` | `tavily,crw` | search.py |
| `SEARCH_MAX_RESULTS` | `3` | tools.py |
| `CRW_API_URL` | unset | tools.py (optional, self-hosted CRW) |
| `DEFAULT_MAX_ANALYSTS` | `3` | analyst_review (used when the run input omits it) |
| `MAX_TURNS` | `2` | edges.py (used when the run input omits it) |
| `LOG_LEVEL` | `INFO` | logging_setup.py |
| `LOG_DIR` | `logs` | logging_setup.py |
| `LOG_RETENTION_DAYS` | `7` | logging_setup.py |

API keys keep their current names: `NVIDIA_API_KEY`, `GOOGLE_API_KEY`, `GROQ_API_KEY`, `TAVILY_API_KEY`, `CRW_API_KEY`. LangSmith vars are unchanged.

### LLM router (`llm.py`)

`get_llm(settings)` returns a LangChain chat model for `LLM_PROVIDER`:

- `nvidia` -> `ChatNVIDIA(model=NVIDIA_MODEL, temperature=...)`
- `google` -> `ChatGoogleGenerativeAI(model=GOOGLE_MODEL, temperature=...)`
- `groq` -> `ChatGroq(model=GROQ_MODEL, temperature=...)`

The model is created once per process and cached. Section writing calls a small helper, `invoke_section(llm, messages, settings)`. For NVIDIA it applies `with_thinking_mode(enabled=settings.section_thinking_enabled)`. For the others it logs a warning when thinking is requested and calls the model as is.

### Search router (`tools.py`, `search.py`)

- `tools.py` holds two `@tool` functions, `tavily_search(query)` and `crw_search(query)`. Each returns a list of `{url, content}` dicts, so the output has one shape. `SEARCH_TOOLS = {"tavily": tavily_search, "crw": crw_search}`.
- `search.py` `search_web(query)` runs the providers in `SEARCH_PROVIDERS` concurrently with `ThreadPoolExecutor` and merges the results into the same `<Document href=...>` format used today. A provider that raises is logged and skipped. If every provider fails, the node raises.

**Decided:** today each search node writes its own search query with an LLM call. The new design writes one query per turn and sends it to every enabled provider. That is one LLM call less per turn, and both providers search the same query.

### Interview search node

Today `search_web_1` and `search_web_2` are two nodes that each generate a query. They become one node, `search_web`, that writes one query and calls `search_web` from `search.py`. The graph edges change to match.

### Bug fix: section key

The interview subgraph writes `section`. The parent graph reads `sections`. In the verification run, `sections` came back with 0 items, and the report was written from no memos.

Fix: both sides use one key, `memos` (see Names). The subgraph writes `memos`, and the parent reads `memos`. The run check is repeated after the fix. The fix passes only if `memos` has one item per analyst.

### Dead code removed

- `main.py`: a hello stub with no callers.
- `src/utils/tools.py`: empty. Its file is reused for the search tools.
- `interview` state key, and `save_interview` node, which only set it. `route_messages` now goes straight to `write_section` when enough answers exist.
- `from langchain_core.messages import get_buffer_string`, used only by `save_interview`.

### Logging (`logging_setup.py`)

- `configure_logging(settings)` runs once, from `config.py`'s `get_settings()`. It is idempotent.
- Root logger at `LOG_LEVEL`. Two handlers: a `StreamHandler` to stdout, and a `TimedRotatingFileHandler` with `when="midnight"`, `backupCount=LOG_RETENTION_DAYS`, writing `LOG_DIR/huddle-desk.log`. `LOG_DIR` is created if missing.
- Format: `%(asctime)s %(levelname)-8s %(name)s: %(message)s`.
- Logger per module: `logging.getLogger(__name__)`.
- Events logged at INFO: graph node start and finish, chosen LLM provider and model, search providers used, result counts, errors with `logger.exception`.
- Content logged at DEBUG: prompts, search queries, search results, answers and section text. Off at INFO.
- `logs/` is added to `.gitignore`.

### Tests

- `pytest` as a dev dependency. Tests use fake chat models and fake search tools.
- `test_config.py`: defaults, overrides, unknown provider errors, `.env` read once.
- `test_llm.py`: each provider returns the right class; thinking is applied to NVIDIA only; unknown provider raises.
- `test_search.py`: one provider, two providers, one provider failing, all failing.
- `test_logging.py`: console handler present; file handler writes to `LOG_DIR`; retention set to `LOG_RETENTION_DAYS`; second call does not add handlers.
- `test_graphs.py`: each graph compiles and has the expected node names.

### `.env.example`

Lists every key and every env var in the table above, with a comment for each. Values are the defaults, except keys, which stay blank.

### Git

A new branch off `main`, for example `refactor/providers-config-logging`. Commits in steps, one per workstream: config and logging; LLM router; search router and tools; layout and graph rename; bug fix and dead code; tests. Nothing is pushed. Commit messages end with the `Co-Authored-By` line.

## Verification

1. `pytest` passes with no API calls.
2. `python -c "import huddle_desk.graphs.research_report"` works from the project root with the package installed.
3. `langgraph dev` starts and lists the three graphs under their new names.
4. The verification run from before (one analyst, NVIDIA) completes with `sections` holding one item.
5. A run with `LLM_PROVIDER=groq` and `GOOGLE_MODEL` set fails cleanly only if the key is missing, with a logged error.

## What's left to the builder

- Exact function signatures inside each module, following the names above.
- Fine detail in the log format beyond the format string above.
- Whether `write_introduction` and `write_conclusion` use `SystemMessage` for the instructions. Today they pass a raw string in the list. The builder should switch them to `SystemMessage`, since that is the LangChain standard, and keep the text the same.

## Open items (need your answer)

1. **Google default model** (`GOOGLE_MODEL`): resolved, `gemini-3.8-flash` (stable, from the Google models page).
2. **Groq default model** (`GROQ_MODEL`): resolved, `openai/gpt-oss-120b` (production, from the Groq models page). Structured-output support for both models is to be checked by the unit tests and the verification run.
3. **Interview threads:** resolved, accepted by you. Threads started before the rename will not resume; a fresh run after the change is the path.
4. **`finalize_report` bug.** `content.strip("## Insights")` removes any of the characters `#`, space, `I`, `n`, `s`, `i`, `g`, `h`, `t`, `e` from both ends of the text. It does not remove the prefix. Resolved: fix it. Remove only the `## Insights` heading prefix, not the characters in the set above.
5. **Search queries:** resolved, one shared query per turn, sent to every enabled provider.
