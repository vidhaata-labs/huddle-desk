# Laya decisions: panel approval, early stop, source filtering

Date: 2026-12-03
Status: Approved 2026-12-03

## Amendments after measurement (2026-12-03)

These replace the matching parts of the design below. The measurements are in [the notes](../notes/2026-12-03-laya-probe.md).

- **Approval** uses two checkpoints from `LAYA_MODEL`, and both must approve. There is a third label, `unclear`. These checkpoints have no abstain or route signal, so only a low probability or the `unclear` label means unsure.
- **Both review prompts** now suggest starting a change request with "Please revise:", because Laya reads that reliably.
- **Early stop** checks whether the analyst's latest message signs off, instead of judging the whole transcript. The check runs right after `generate_question`, in `route_after_question`, so a goodbye doesn't trigger a search. `interview_done` takes only the messages.
- **The source filter** compares results with the search query, not with the analyst's full message. `LAYA_SOURCE_MIN_RELEVANCE` defaults to 0.25, not 0.5.
- **The first run** downloads about 1.6 GB.

## Intent and why

Huddle Desk makes three decisions today with fixed rules:

1. **Panel approval** ([nodes.py](../../../src/huddle_desk/nodes.py), `review_analysts`). The reviewer's reply counts as approval only if it is empty or exactly `yes`, `perfect`, `continue` or `okay`. A reply like "looks good" or "approved, go ahead" is treated as feedback, and the whole panel is regenerated. This is a bug.
2. **Interview length** ([routing.py](../../../src/huddle_desk/routing.py), `route_interview_turn`). Every interview runs exactly `MAX_TURNS` expert answers, even when the analyst already has what they need. The question prompt asks the analyst to sign off when satisfied, but nothing acts on that.
3. **Search results** ([search.py](../../../src/huddle_desk/search.py), used by `search_web` in nodes.py). Every result from every provider goes into the answer and memo prompts, including off-topic ones.

[Laya](https://github.com/NandhaKishorM/laya) is a small local model that makes typed decisions over text in one pass. The decision can be a choice of label, a score, or the probability that a statement is true. Each answer comes with calibrated confidence and an abstain or review signal. It doesn't generate text. This change uses Laya for all three decisions:

- Panel approval always uses Laya. This is required.
- Early stop and source filtering are optional. Each one is switched on or off in `.env`.

## Goals

1. Panel approval uses Laya to sort the reviewer's reply into **approve**, **revise** or **unsure**. When the result is unsure, the run pauses again and asks the reviewer to clarify. It never guesses.
2. With `LAYA_EARLY_STOP=true`, an interview ends as soon as Laya judges, with enough confidence, that the analyst has what they need. `MAX_TURNS` stays the hard upper limit.
3. With `LAYA_SOURCE_FILTER=true`, each search result is rated for relevance to the analyst's latest question. Results below a threshold are dropped before they reach the answer and memo prompts. At least one result is always kept.
4. When either optional feature is off, the code behaves exactly as it does today. It also doesn't call Laya for that feature.
5. Every Laya call goes through one module, `decisions.py`. No other module imports `laya`.
6. Every Laya decision is logged at INFO with its outcome and confidence. The text Laya was given is logged at DEBUG.
7. Tests make no network calls and download no model. They replace `decisions.py` with a fake.

## Non-goals

- No Laya server (`laya-serve`) and no HTTP client. Laya runs inside the Huddle Desk process.
- No use of Laya's own LangChain or LangGraph helpers (`LayaRouter`, `LayaGuardrail`, `LayaDecision`).
- No fine-tuning of Laya on our own labels (`agent.fit`). The checkpoint is used as shipped.
- No per-run override of the new settings through the run input or LangGraph `configurable`. Settings come from `.env` only.
- No change to what the LLM generates: prompts for questions, answers, memos and the report stay as they are.
- No de-duplication of search results across providers.
- This change replaces the earlier refactor spec's non-goal "No change to the approval words". That non-goal is superseded.

## Anti-goals

- A reviewer's unclear reply silently starts a regeneration, or silently approves the panel.
- A search turn that hands zero sources to `generate_answer` because the filter dropped all of them.
- An optional feature that is switched off but still loads the Laya model or changes behaviour.
- A test suite that downloads the Laya checkpoint or needs PyTorch to run fast.
- A Laya failure that is swallowed. If Laya cannot load or run, the error is logged and raised. This matches how provider failures are handled today.

## Constraints

- Python 3.13 (`.python-version`). Laya requires Python 3.10 or newer. Its README records a Windows crash on Python 3.14 that was fixed in 0.3.7. The developer runs Windows 11.
- Laya pulls in PyTorch and Transformers. The first run downloads the checkpoint from Hugging Face, about 0.8 GB for the English model.
- The developer's machine is a laptop. Assume CPU only. Laya's README gives roughly 110 ms per question on CPU for the English checkpoint.
- The app runs through `langgraph dev`. Laya's model is loaded at most once per process, on first use. It is never loaded at import time, so starting the server and running the tests stay fast.
- Settings follow the existing pattern in `config.py`: fields on the frozen `Settings` dataclass, values parsed in `from_env`, and bad values raise `ConfigError` naming the variable. `.env.example` lists every setting (enforced by `tests/test_env_example.py`).
- `review_analysts` uses LangGraph's `interrupt()`. When a node resumes, it runs again from the top, and earlier `interrupt()` calls return their resume values in order.
- Laya's README warns about labels: if a `choice` question uses `yes`/`no` or `true`/`false` as labels, the label words can override their descriptions. Approval labels must be words like `approve` and `revise`.
- Laya's API is described in its README, but the exact output field names (abstain flag, `route`, probabilities, `noul`) must be checked against the installed version before code is built on them.

## Approaches

Two ways of running Laya were considered:

- **A. In-process library behind a `decisions.py` module.** *(chosen)* Laya is a normal dependency. `decisions.py` loads one model on first use and exposes three plain functions. Nodes and routing call those functions, and only `decisions.py` knows Laya exists. Cost: PyTorch goes into the project environment, the model downloads on first run, and each `langgraph dev` process holds the model in memory. Benefit: there is nothing extra to start, and switching to B later means rewriting only `decisions.py`.
- **B. Separate `laya-serve` server, called over HTTP.** Keeps the app light and allows the model to run on a GPU machine. Rejected because approval is required: the server would have to be running for every use of Huddle Desk. That adds a second thing to start and a new way for a run to fail.

Rejected outright: **Laya's LangChain/LangGraph helpers** (`LayaRouter` as a conditional edge, `LayaGuardrail`). They put Laya into the graph's wiring, which works against switching features on and off. Their API was also only available to us as a summary, not the full docs.

**Unclear approval reply.** Three behaviours were considered:

- **Ask the reviewer again.** *(chosen by the developer)* Never wrong. Costs one extra round when the reply is unclear.
- Treat it as revise. Safe, but a vague approval wastes a full regeneration.
- Fall back to the four-word list. Brings back the bug.

## Design

### Decided

**Model.** The English checkpoint `convaiinnovations/laya`, loaded with `laya.load(...)`. Laya's default `laya.Agent()` uses its newer engine, which runs a 0.8B reader model and is heavier on CPU. Topics are English, so the multilingual model is not needed. The checkpoint name and device are settings, so they can be changed without code edits.

**`src/huddle_desk/decisions.py`** is the only module that imports `laya`. It holds:

- A lazily loaded, process-wide model (for example, `functools.lru_cache` on a loader, in the same style as `get_settings`). The import of `laya` itself happens inside the loader, so importing `decisions.py` stays cheap.
- `read_approval(reply: str) -> ApprovalDecision`: one of `approve`, `revise` or `unsure`, plus the confidence.
- `interview_done(analyst, messages) -> InterviewDecision`: `done: bool`, plus the probability that the interview is complete.
- `rate_sources(question: str, results: list[dict]) -> list[float]`: one relevance score in 0–1 per result, in input order, computed in one batched call.

The return types are small dataclasses or named tuples, so callers and tests don't depend on Laya's raw output shape.

**Panel approval** (`review_analysts`, required, always uses Laya):

- An empty reply, or a non-string resume value such as `None`, approves without calling Laya. The interrupt's instructions already promise this, and it doesn't need judgment.
- Any other reply goes to `read_approval`:
  - `approve`: return `{"human_feedback": None}`. The route goes to END, as today.
  - `revise`: return `{"human_feedback": reply}`. The panel regenerates, as today.
  - `unsure`: call `interrupt()` again with the same analysts. The question becomes: "I couldn't tell whether that's an approval. Reply 'approve' to continue, or describe the changes you want." Repeat until the result is approve or revise.
- The result is `unsure` whenever Laya abstains or sends the decision to review, or its confidence in the top label is below `LAYA_APPROVAL_MIN_CONFIDENCE`.
- The interrupt's `instructions` text drops the list of magic words. It becomes: "Reply to approve the panel, or describe the changes you want."
- Laya question type: `choice`, with labels `approve` ("the reviewer accepts the panel as it is and wants to continue") and `revise` ("the reviewer wants analysts added, removed or changed"). The exact wording of the descriptions is left to the builder.

**Early stop** (`route_interview_turn`, optional):

- `LAYA_EARLY_STOP=false`: behaviour is unchanged.
- `LAYA_EARLY_STOP=true`: after counting expert answers, the router does the following:
  - If the count is at least `max_turns`, it routes to `write_section` (unchanged, hard cap).
  - Otherwise it calls `interview_done(analyst, messages)`. If the result is done, it routes to `write_section` and logs that the interview ended early, including the turn number. If not, it routes to `generate_question`.
- `done` means: Laya does not abstain, and the probability that the statement is true is at least `LAYA_EARLY_STOP_MIN_CONFIDENCE`.
- Laya question type: `noul`, a yes/no probability. It is asked over the analyst's goals (`analyst.persona`) and the interview transcript. The statement says roughly: "The analyst has gathered specific, non-obvious insights that cover their goals, and needs no further questions."
- At the default `MAX_TURNS=2`, early stop can only skip the second turn. It pays off when `MAX_TURNS` is raised. The README says so.

**Source filtering** (`search_web`, optional):

- `LAYA_SOURCE_FILTER=false`: behaviour is unchanged.
- `LAYA_SOURCE_FILTER=true`:
  - After `run_search` returns the merged results, `search_web` calls `rate_sources(question, results)`. The question is the analyst's latest message.
  - Results with a score of at least `LAYA_SOURCE_MIN_RELEVANCE` are kept, in their original order.
  - If none pass, the single highest-scoring result is kept.
  - The step logs how many results came in and how many were kept.
  - `format_documents` then runs on the kept results as today.
- Laya question type: `noul` per result, asked in one batched call (`predict_batch`). The statement is roughly "This document contains information that helps answer the question." The README calls Laya's `score` type its weakest, so it is not used here.
- `run_search` itself doesn't change. Filtering is a step in the node, so `search.py` stays provider-only.

**Settings** (new fields on `Settings`, all listed in `.env.example` with comments):

| Variable | Default | Meaning |
| --- | --- | --- |
| `LAYA_MODEL` | `convaiinnovations/laya` | Hugging Face checkpoint to load |
| `LAYA_DEVICE` | `auto` | `auto`, `cpu`, `cuda` or `mps`. `auto` lets Laya choose |
| `LAYA_APPROVAL_MIN_CONFIDENCE` | `0.7` | Below this, an approval reply is unsure |
| `LAYA_EARLY_STOP` | `false` | Switch early stop on |
| `LAYA_EARLY_STOP_MIN_CONFIDENCE` | `0.7` | Probability needed to end an interview early |
| `LAYA_SOURCE_FILTER` | `false` | Switch source filtering on |
| `LAYA_SOURCE_MIN_RELEVANCE` | `0.5` | Score needed to keep a search result |

- Booleans use the existing `_bool` helper.
- Thresholds must be floats in 0–1. Any other value raises `ConfigError` naming the variable.
- `LAYA_DEVICE` must be one of the listed values.
- The settings summary logged by `get_settings()` adds `laya_early_stop=` and `laya_source_filter=`.

**Failure.** If the model fails to download, load or run, `decisions.py` logs the error and raises a `LayaError` that names `LAYA_MODEL`. The node's `_logged` wrapper logs the failure as it does for every node. There is no fallback to the keyword list or to the "off" behaviour.

**Dependency.** Add `laya` to `[project].dependencies` in `pyproject.toml` and update `uv.lock`. Pin a minimum version once the builder has confirmed which version works on Python 3.13 on Windows.

**Tests** (no network, no model download):

- `decisions.py` gets a test seam, for example a module-level loader that tests replace with a fake, as `nodes._chat_model` is replaced today.
- Unit tests:
  - Approval:
    - Empty or `None` replies approve without calling Laya.
    - Approve, revise and unsure each route correctly.
    - Unsure asks again, and the second reply decides.
  - Early stop:
    - Off: the router never calls `interview_done`.
    - On: done routes to `write_section`, and not done routes to `generate_question`.
    - The `max_turns` cap wins over Laya.
  - Source filter:
    - Off: all results are kept and Laya is not called.
    - On: results below the threshold are dropped and order is kept.
    - When all fall below, only the best one is kept.
  - Settings: defaults, parsing, and `ConfigError` for out-of-range thresholds and bad booleans.
  - `decisions.py` maps Laya's raw output to the three return types. These tests use canned dicts in Laya's output shape.
- One optional integration test runs real Laya on the approval replies from the pre-build check, with the same pass condition. It is skipped unless `RUN_LAYA_TESTS=1` is set.

**Docs.** Update the README:

- The architecture table, with a `decisions.py` row.
- The flow summary: approval, early stop and the filter step.
- Prerequisites: PyTorch, the first-run download, and its size.
- A short section on the two switches. It says early stop only helps when `MAX_TURNS` is above 2.

**Pre-build check (pass/fail).** This is the first step, before any product code is written:

1. Install Laya into the project on Python 3.13 and Windows. If it cannot be installed on this stack, stop and report back.
2. Run one `predict` and one `predict_batch`. Record the real output fields for choice probabilities, `noul`, abstain and `route`. The mapping in `decisions.py` is built from what is found.
3. Run the approval question, with the chosen label descriptions and the default `LAYA_APPROVAL_MIN_CONFIDENCE=0.7`, on this fixed list of replies:

   | Reply | Must be |
   | --- | --- |
   | `approve` | approve |
   | `yes` | approve |
   | `ok` | approve |
   | `looks good` | approve |
   | `go ahead` | approve |
   | `swap the economist for a regulator` | revise |

   **Pass:** every reply gets the expected label, with no abstain, and with confidence at or above the threshold.

   **Fail:** stop and report back with Laya's output for each reply. Do not work around a failure: no keyword shortcut, no lowered threshold, no cap on rounds. The developer decides the fallback. Rewording the label descriptions is allowed before the check is reported, as long as the final wording is recorded.

The same list becomes the optional integration test (`RUN_LAYA_TESTS=1`). Its pass condition is the one above. This check exists because "unsure" asks the reviewer again with no limit on rounds, and the clarification message tells them to reply "approve". If Laya is unsure about short replies, the reviewer could never leave the loop except with an empty reply.

### Left to the builder

- The exact wording of each Laya question and its label descriptions.
- How the transcript is given to `interview_done`, as a single text field or several. If the transcript is too long for the checkpoint, use `predict_long` or keep only the latest turns.
- Whether "ask again" is a loop of `interrupt()` calls inside `review_analysts`, or a route back to the same node. On resume, the loop form calls `read_approval` again for earlier replies. That repeat is acceptable because the calls are fast and deterministic.
- How `LAYA_DEVICE=auto` maps to Laya's `device=` argument.
- File names and layout of the new tests.
