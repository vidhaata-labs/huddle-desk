# Huddle Desk

![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)
![Python 3.13+](https://img.shields.io/badge/python-3.13+-blue.svg)
![Package manager: uv](https://img.shields.io/badge/package_manager-uv-3478f6.svg)

A LangGraph research assistant that turns a topic into a panel of analyst personas, lets you approve or revise them, interviews each analyst with web search, and merges the interview memos into a final Markdown report.

The LLM provider (NVIDIA, Google or Groq) and the search providers (Tavily and fastCRW) are chosen with environment variables. Nothing in the code needs to change to switch them.

## Project Structure

```
huddle-desk/
├── pyproject.toml              # Project config, build backend and dev dependencies
├── uv.lock                     # Locked dependency versions
├── langgraph.json              # Registers the three graphs for `langgraph dev`
├── .env.example                # Template for every setting (copy to .env)
├── .env                        # Your local secrets (gitignored)
├── .python-version             # Python 3.13
├── logs/                       # Rolling log files (gitignored)
├── docs/superpowers/           # Refactor design (specs/) and implementation plan (plans/)
├── src/huddle_desk/            # Python package
│   ├── __init__.py             # Package version
│   ├── config.py               # Settings loaded once from environment variables
│   ├── logging_setup.py        # Console and daily rolling file logging
│   ├── llm.py                  # LLM router: NVIDIA, Google and Groq
│   ├── tools.py                # Search tools: Tavily and fastCRW
│   ├── search.py               # Runs the enabled search providers in parallel and merges results
│   ├── decisions.py            # The only module that imports Laya (approval, early stop, source rating)
│   ├── objects.py              # Pydantic models: Analyst, AnalystPanel, SearchQuery
│   ├── prompts.py              # Prompt templates
│   ├── states.py               # LangGraph state schemas
│   ├── routing.py              # Conditional edges and the Send fan-out
│   ├── nodes.py                # Graph nodes
│   └── graphs/
│       ├── analyst_review.py   # Graph: analyst_review
│       ├── analyst_interview.py# Graph: analyst_interview (one interview)
│       ├── report_writer.py    # Graph: report_writer (body, introduction, conclusion and assembly)
│       └── research_pipeline.py# Graph: research_pipeline (the full pipeline)
└── tests/                      # Unit tests (no API calls)
```

## Architecture

### Building blocks

| Block | Where | Responsibility |
|-------|-------|----------------|
| Graphs | `graphs/` | Four compiled LangGraph graphs. `research_pipeline` runs `analyst_review` as a subgraph, then `analyst_interview` as a subgraph once per analyst, then `report_writer` as a subgraph. `report_writer` takes only `topic` and `memos` in, and returns only `final_report`. |
| Nodes | `nodes.py` | The steps: `generate_analysts`, `review_analysts`, `generate_question`, `search_web`, `generate_answer`, `write_section`, `write_report`, `write_introduction`, `write_conclusion`, `assemble_report`. Each is wrapped by `_logged`, which logs its start, duration and failures. |
| Routing | `routing.py` | `route_after_review` (approve or revise the panel), `route_interview_turn` (ask again or write the memo), `dispatch_interviews` (fan out one interview per analyst with `Send`). |
| State | `states.py` | `AnalystReviewState`, `AnalystInterviewState` (a `MessagesState`), `ReportWriterState` with its `ReportWriterInput` and `ReportWriterOutput` schemas, and `ResearchPipelineState`. `search_results` and `memos` are reducers that append (`operator.add`). |
| Output models | `objects.py` | `AnalystPanel` (the structured output of analyst generation), `Analyst`, and `SearchQuery`. |
| LLM router | `llm.py` | `get_llm(settings)` builds the chat model for `LLM_PROVIDER` (`ChatNVIDIA`, `ChatGoogleGenerativeAI` or `ChatGroq`). `invoke_writer` applies the right token cap for each provider and NVIDIA thinking mode. |
| Search tools | `tools.py` | `tavily_search` and `crw_search`, both `@tool` functions that return `{url, content}` items. |
| Search router | `search.py` | `run_search` runs every provider in `SEARCH_PROVIDERS` concurrently, merges the results, and raises `SearchError` only if all of them fail. `format_documents` renders the results for the prompts. |
| Config | `config.py` | `Settings` (a frozen dataclass). `get_settings()` calls `load_dotenv()` once, builds the settings, configures logging, and logs a summary without any keys. Bad values raise `ConfigError`, which names the variable. |
| Logging | `logging_setup.py` | A console handler and a `TimedRotatingFileHandler` that rolls daily into `logs/huddle-desk.log`. |
| Decisions | `decisions.py` | The only module that imports `laya`. `read_approval` classifies the reviewer's reply as approve, revise or unsure. `interview_done` and `rate_sources` give yes/no probabilities for early stop and source filtering. Laya loads once with the vega engine; failures raise `LayaError`. |
| Checkpoints | `langgraph.json` | `checkpointer.serde.allowed_msgpack_modules` allowlists `Analyst`, so saved state restores without a warning. |

### LangGraph flow

The diagrams below are drawn from the compiled graphs.

**`analyst_review`** (generate and approve the panel on its own):

```mermaid
flowchart TD
    START([START]) --> GA[generate_analysts]
    GA --> RA{{review_analysts: interrupt}}
    RA -- "feedback given" --> GA
    RA -- "approved" --> END([END])
```

**`analyst_interview`** (one interview, run in parallel for each analyst):

```mermaid
flowchart TD
    START([START]) --> GQ[generate_question]
    GQ --> SW[search_web]
    SW --> GAN[generate_answer]
    GAN -- "answers < max_turns (and Laya, if LAYA_EARLY_STOP=true, says not done)" --> GQ
    GAN -- "answers >= max_turns (or Laya says done)" --> WS[write_section]
    WS --> END([END])
```

**`report_writer`** (the report subgraph, run inside `compose_report`):

```mermaid
flowchart TD
    START([START]) --> WR[write_report]
    START --> WI[write_introduction]
    START --> WC[write_conclusion]
    WR --> AR[assemble_report]
    WI --> AR
    WC --> AR
    AR --> END([END])
```

**`research_pipeline`** (the full pipeline):

```mermaid
flowchart TD
    START([START]) --> RP[[review_panel: analyst_review subgraph]]
    RP -- "approved: one Send per analyst" --> RI[[run_interview: analyst_interview subgraph]]
    RI --> CR[[compose_report: report_writer subgraph]]
    CR --> END([END])
```

### Flow Summary

1. **Panel and review** — the `analyst_review` subgraph runs `generate_analysts`, which asks the LLM for a panel of `max_analysts` analysts on the topic. Then `review_analysts` pauses the run. The reply is read by Laya, which decides whether it approves the panel or asks for changes. An approval continues the run. A change request regenerates the panel with that feedback, inside the subgraph. An unclear reply is asked again. An empty or non-text reply approves without asking Laya.
2. **Fan-out** — `dispatch_interviews` starts one `analyst_interview` per analyst. They run in parallel.
3. **Interview** — for each analyst, the expert is asked a question, `search_web` writes one search query and runs it on every provider in `SEARCH_PROVIDERS`, and `generate_answer` replies with the search results as context. If `LAYA_SOURCE_FILTER=true`, Laya first rates each result against the latest question and drops the ones below `LAYA_SOURCE_MIN_RELEVANCE`. This repeats until the expert has answered `MAX_TURNS` times, or until Laya, with `LAYA_EARLY_STOP=true`, judges the interview complete.
4. **Memo** — `write_section` turns the interview into a section memo. The memos from all analysts are collected in the report's state.
5. **Writing** — the `report_writer` subgraph runs `write_report` to write the body. `write_introduction` and `write_conclusion` run at the same time.
6. **Assembly** — `assemble_report` removes the leading `## Insights` heading and combines the introduction, body, conclusion and sources into `final_report`. The subgraph returns only `final_report` to the pipeline.

## Prerequisites

- Python 3.13+ (the version is pinned in `.python-version`)
- [uv](https://github.com/astral-sh/uv) for dependencies and running the project
- API keys for the LLM provider you use, and for the search providers you enable:

| Variable | Needed when | Get a key |
|----------|-------------|-----------|
| `NVIDIA_API_KEY` | `LLM_PROVIDER=nvidia` (the default) | https://build.nvidia.com/settings/api-keys |
| `GOOGLE_API_KEY` | `LLM_PROVIDER=google` | https://aistudio.google.com/apikey |
| `GROQ_API_KEY` | `LLM_PROVIDER=groq` | https://console.groq.com/keys |
| `TAVILY_API_KEY` | `tavily` is in `SEARCH_PROVIDERS` (the default) | https://app.tavily.com/home |
| `CRW_API_KEY` | `crw` is in `SEARCH_PROVIDERS` (the default) | https://fastcrw.com |

Laya needs no API key, but it pulls in PyTorch, and the first run downloads the model checkpoint (about 0.8 GB).

`LANGSMITH_API_KEY` is optional. Set it to send traces to LangSmith.

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/vidhaata-labs/huddle-desk.git
cd huddle-desk
```

### 2. Create your `.env` file

Copy the template and fill in the keys from the table above:

```bash
copy .env.example .env      # Windows
cp .env.example .env        # macOS / Linux
```

`.env.example` lists every setting with its default. The main ones are:

| Variable | Default | Purpose |
|----------|---------|---------|
| `LLM_PROVIDER` | `nvidia` | `nvidia`, `google` or `groq` |
| `NVIDIA_MODEL` / `GOOGLE_MODEL` / `GROQ_MODEL` | `nvidia/nemotron-3-ultra-550b-a55b` / `gemini-3.8-flash` / `openai/gpt-oss-120b` | Model for each provider |
| `LLM_TEMPERATURE` | `0` | Sampling temperature |
| `SEARCH_PROVIDERS` | `tavily,crw` | Search providers that run in parallel for each interview turn |
| `SEARCH_MAX_RESULTS` | `3` | Results requested from each provider |
| `DEFAULT_MAX_ANALYSTS` | `3` | Panel size when the run input does not set `max_analysts` |
| `MAX_TURNS` | `2` | Expert answers per interview when the run input does not set it |
| `SECTION_MAX_TOKENS` / `REPORT_MAX_TOKENS` | `4096` / `8192` | Token caps for section memos and the report body |
| `LOG_LEVEL` | `INFO` | `DEBUG` also logs prompts, search queries and answers |

### 3. Install dependencies

```bash
uv sync
```

This installs the runtime dependencies and the dev group (pytest).

## Running the Graphs

### Start the LangGraph server

```bash
uv run langgraph dev
```

This starts a local server and prints a Studio link. Open the link to run the graphs in LangGraph Studio. `langgraph.json` registers four graphs: `analyst_review`, `analyst_interview`, `report_writer` and `research_pipeline`.

### Run a research report

Start a new run on `research_pipeline` with an input like this:

```json
{
  "topic": "The benefits and risks of remote work",
  "max_analysts": 3
}
```

The run pauses at `review_analysts` and shows the proposed analysts. Resume it with:

- An approving reply (for example yes, ok, looks good, approve) or an empty reply continues the run.
- A change request regenerates the panel with that text as feedback.
- If Laya cannot tell which, the run pauses again and asks for "approve" or the changes you want.

When the run finishes, its output includes `final_report`, the Markdown report.

### Run only the analyst review

`analyst_review` runs the first two steps on their own: it generates the panel and pauses for review. Its input is the same as above.

## Laya switches

Panel approval always uses Laya. The two features below are optional and off by default.

| Variable | Default | Purpose |
|----------|---------|---------|
| `LAYA_DEVICE` | `auto` | One of `auto`, `cpu`, `cuda`, `mps`. `auto` lets Laya choose |
| `LAYA_APPROVAL_MIN_CONFIDENCE` | `0.7` | Below this, an approval reply is treated as unclear |

### Early stop for interviews

| Variable | Default | Purpose |
|----------|---------|---------|
| `LAYA_EARLY_STOP` | `false` | When `true`, after each expert answer Laya judges whether the interview already has enough, and the interview ends early if it does |
| `LAYA_EARLY_STOP_MIN_CONFIDENCE` | `0.7` | Minimum probability Laya needs before the interview stops early |

> **Warning: do not enable `LAYA_EARLY_STOP=true` yet.** In a real probe, Laya scored a full interview with specific answers at 0.76 and a lone question with no expert answer at 0.85. Both are above the 0.7 threshold, so with early stop on, an interview would stop after almost any first answer. The statement that Laya judges against has to be tuned first. Leave this switch `false` until it has been.

`MAX_TURNS` stays the hard limit: once the expert has answered `MAX_TURNS` times the memo is written and Laya is not called. At the default `MAX_TURNS=2`, early stop can only skip the second turn.

### Relevance filter for search results

| Variable | Default | Purpose |
|----------|---------|---------|
| `LAYA_SOURCE_FILTER` | `false` | When `true`, `search_web` keeps only the results Laya rates as relevant to the analyst's latest question |
| `LAYA_SOURCE_MIN_RELEVANCE` | `0.5` | Minimum probability a result needs to be kept |

> **Warning: do not enable `LAYA_SOURCE_FILTER=true` yet.** In a real probe, an on-topic search result scored 0.455, below the default threshold of 0.5, and a partly related result scored 0.523, higher than the on-topic one. With the filter on at the defaults, the on-topic source would be dropped and a partly related one kept. The relevance question has to be tuned first. Leave this switch `false` until it has been.

Kept results stay in their original order. If no result reaches the threshold, the single highest-scoring result is kept (the first one on a tie), so the expert always has some context. An empty result list never calls Laya.

## Running Tests

```bash
uv run pytest tests/ -q
```

`RUN_LAYA_TESTS=1 uv run pytest tests/test_laya_integration.py` runs the real Laya checks and downloads the model on first use. Without the variable they are skipped. (On Windows PowerShell, set the variable with `$env:RUN_LAYA_TESTS="1"` first.)

The unit tests cover configuration, logging, the LLM and search routers, the graph wiring, the interview loop and the review interrupt. They make no API calls, so they run without keys.

## Logging

Logs go to two places:

- **Console** — the level set by `LOG_LEVEL`.
- **`logs/huddle-desk.log`** — rolls over at midnight. The last `LOG_RETENTION_DAYS` files (default 7) are kept.

Each node logs its start, its duration, and any failure with a traceback. Search providers log a warning when they fail. Set `LOG_LEVEL=DEBUG` in `.env` to also log prompts, search queries and answers.

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
