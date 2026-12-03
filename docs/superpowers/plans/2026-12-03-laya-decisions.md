# Laya Decisions Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Use the Laya model for three decisions. Panel approval always uses it. Ending an interview early and filtering search results each use it only when switched on in `.env`.

**Architecture:** A new module, `src/huddle_desk/decisions.py`, is the only code that imports `laya`. It loads one checkpoint lazily, once per process, and exposes three functions: `read_approval`, `interview_done` and `rate_sources`. `review_analysts` (nodes.py), `route_interview_turn` (routing.py) and `search_web` (nodes.py) call those functions as `decisions.<name>(...)`, so tests can replace each one in a single place. New settings on the frozen `Settings` dataclass switch the optional features on and set the thresholds.

**Tech Stack:** Python 3.13, LangGraph (`interrupt`, `MemorySaver`), `laya` (PyTorch and Transformers come with it), pytest, uv.

**Spec:** [docs/superpowers/specs/2026-12-03-laya-decisions-design.md](../specs/2026-12-03-laya-decisions-design.md). Every value and wording below comes from it.

## Global Constraints

- Python 3.13, Windows 11, CPU only. Run commands with `uv run` from the repo root.
- `laya` is imported in exactly one place: inside the loader function in `src/huddle_desk/decisions.py`. It is never imported at module level, anywhere.
- No test downloads or loads Laya unless `RUN_LAYA_TESTS=1` is set. An autouse fixture makes any accidental load fail.
- Checkpoint: `convaiinnovations/laya`, loaded with `laya.load(...)`. Do not use `laya.Agent()`.
- Approval labels are `approve` and `revise`. Never use `yes`/`no` or `true`/`false` as labels.
- Setting defaults:
  - `LAYA_MODEL=convaiinnovations/laya`
  - `LAYA_DEVICE=auto` (one of `auto`, `cpu`, `cuda`, `mps`)
  - `LAYA_APPROVAL_MIN_CONFIDENCE=0.7`
  - `LAYA_EARLY_STOP=false`
  - `LAYA_EARLY_STOP_MIN_CONFIDENCE=0.7`
  - `LAYA_SOURCE_FILTER=false`
  - `LAYA_SOURCE_MIN_RELEVANCE=0.5`
- Thresholds are floats in 0–1, inclusive at both ends. A value at a threshold passes, because the spec says "at least". Any other value raises `ConfigError` naming the variable.
- A Laya load or prediction failure is logged and raised as `LayaError`, with a message that names `LAYA_MODEL`. There is no fallback.
- Every Laya decision is logged at INFO with its outcome and its confidence or probability. The text given to Laya is logged at DEBUG only.
- When an optional feature is off, its Laya function is never called.
- Commit messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. Nothing is pushed.

## Review Focus

1. **The review reply is only whitespace (`"   "`), or the resume value is not a string (`None`, a dict sent from Studio).** Expected: approve without calling Laya, as today. Tests in Task 4.
2. **A search turn returns no results**, because every provider succeeded with an empty list. Expected: the filter returns `[]` without calling Laya, and the "keep the best one" rule doesn't crash on an empty list. Test in Task 6.
3. **Laya abstains, or sends the decision to review.** Expected: an approval reply becomes `unsure`, and the interview is not done. This applies even when the top probability is above the threshold. Tests in Task 3.
4. **A value lands exactly on a threshold** (confidence 0.7, relevance 0.5), **or a threshold is set out of range** (`1.5`, `-0.1`, `high`). Expected: a value at the threshold passes. An out-of-range setting raises `ConfigError` naming the variable. Tests in Tasks 2, 3 and 6.
5. **The analyst arrives in the router as a plain dict**, because `Send` passes `model_dump()` output. Expected: `route_interview_turn` turns it into an `Analyst` before calling `interview_done`, the same way the nodes do. Test in Task 5.

---

### Task 1: Pre-build check (pass/fail gate)

This task writes no product code. If any step marked **GATE** fails, stop the plan, report to the developer with the evidence named in that step, and do not continue to Task 2.

**Files:**
- Modify: `pyproject.toml`, `uv.lock` (through `uv add`)
- Create: `docs/superpowers/notes/2026-12-03-laya-probe.md` (findings)
- Probe script: a throwaway file outside the repo, for example in the system temp folder. It is not committed.

**Interfaces:**
- Consumes: none.
- Produces (in the notes file, used by Tasks 3 and 7):
  - the installed `laya` version
  - the exact `laya.load` call that works, including how the `device` argument is passed or left out for `auto`
  - the raw output keys for a `choice` answer (top label, per-label probabilities), a `noul` answer (P(yes)), the abstain flag and `route`
  - whether `predict_batch` returns one result per state, in order
  - the final approval question: its `instructions` and the `criteria` descriptions for `approve` and `revise`
  - the result table for the six replies

- [ ] **Step 1: Add the dependency (GATE)**

Run: `uv add laya`
Expected: it resolves and installs on Python 3.13, then `uv run python -c "import laya; print(laya.__version__)"` prints a version.
If it fails: stop and report the error output. Do not try other Python versions.

- [ ] **Step 2: Probe the output shape**

Write a probe script that calls `laya.load("convaiinnovations/laya")` and runs these:
- one `predict` with a `choice` question and a `noul` question
- one `predict_batch` over three states with a `noul` question

Print the full raw results. Record in the notes file every item listed under **Produces**.

- [ ] **Step 3: Run the approval check (GATE)**

The approval question has `type: "choice"`. Its labels are `approve` ("the reviewer accepts the panel as it is and wants to continue") and `revise` ("the reviewer wants analysts added, removed or changed"). The state is `{"reply": <text>}`. Run it on these replies:

| Reply | Must be |
| --- | --- |
| `approve` | approve |
| `yes` | approve |
| `ok` | approve |
| `looks good` | approve |
| `go ahead` | approve |
| `swap the economist for a regulator` | revise |

**Pass:** every reply gets the expected label, with no abstain, `route` is not `review`, and the top-label probability is at least `0.7`.

You may reword the `instructions` and the two descriptions and run the check again. Record the final wording.

If it still fails: stop and report the table of Laya's raw output for each reply. Do not add a keyword shortcut, lower the threshold, or cap the rounds.

- [ ] **Step 4: Write the notes file**

Write `docs/superpowers/notes/2026-12-03-laya-probe.md` with every item listed under **Produces**, plus the pass table with probabilities.

- [ ] **Step 5: Confirm the existing suite still passes**

Run: `uv run pytest -q`
Expected: `66 passed`

- [ ] **Step 6: Commit**

```bash
git add pyproject.toml uv.lock docs/superpowers/notes/2026-12-03-laya-probe.md
git commit -m "build: add laya and record the pre-build probe" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 2: Laya settings

**Files:**
- Modify: `src/huddle_desk/config.py` (the `Settings` fields, `from_env`, a new helper, and the `get_settings` summary log)
- Modify: `.env.example` (a new `# ---- Laya ----` block after `# ---- Search ----`)
- Test: `tests/test_config.py`, `tests/test_env_example.py`, `tests/test_logging_statements.py`

**Interfaces:**
- Consumes: the existing `_bool`, `_choice` and `ConfigError`.
- Produces these new `Settings` fields:
  - `laya_model: str`
  - `laya_device: str`
  - `laya_approval_min_confidence: float`
  - `laya_early_stop: bool`
  - `laya_early_stop_min_confidence: float`
  - `laya_source_filter: bool`
  - `laya_source_min_relevance: float`
- Also produces `LAYA_DEVICES = ("auto", "cpu", "cuda", "mps")`.

- [ ] **Step 1: Write the failing tests**

In `tests/test_config.py`:

```python
def test_laya_defaults():
    s = Settings.from_env({})
    assert s.laya_model == "convaiinnovations/laya"
    assert s.laya_device == "auto"
    assert s.laya_approval_min_confidence == 0.7
    assert s.laya_early_stop is False
    assert s.laya_early_stop_min_confidence == 0.7
    assert s.laya_source_filter is False
    assert s.laya_source_min_relevance == 0.5


def test_laya_thresholds_accept_the_ends_of_the_range():
    s = Settings.from_env({"LAYA_APPROVAL_MIN_CONFIDENCE": "0", "LAYA_SOURCE_MIN_RELEVANCE": "1"})
    assert s.laya_approval_min_confidence == 0.0
    assert s.laya_source_min_relevance == 1.0


@pytest.mark.parametrize("name", [
    "LAYA_APPROVAL_MIN_CONFIDENCE", "LAYA_EARLY_STOP_MIN_CONFIDENCE", "LAYA_SOURCE_MIN_RELEVANCE",
])
@pytest.mark.parametrize("value", ["1.5", "-0.1", "high"])
def test_laya_threshold_out_of_range_raises(name, value):
    with pytest.raises(ConfigError, match=name):
        Settings.from_env({name: value})


def test_laya_switches_and_device_parse():
    s = Settings.from_env({"LAYA_EARLY_STOP": "TRUE", "LAYA_SOURCE_FILTER": "true", "LAYA_DEVICE": " CPU "})
    assert s.laya_early_stop is True and s.laya_source_filter is True and s.laya_device == "cpu"


@pytest.mark.parametrize("name,value", [("LAYA_EARLY_STOP", "maybe"), ("LAYA_DEVICE", "tpu")])
def test_bad_laya_switch_or_device_raises(name, value):
    with pytest.raises(ConfigError, match=name):
        Settings.from_env({name: value})
```

- In `tests/test_env_example.py`: add the seven `LAYA_*` names to `EXPECTED`.
- In `tests/test_logging_statements.py::test_settings_log_summary_never_contains_keys`: add `assert "laya_early_stop=" in caplog.text` and `assert "laya_source_filter=" in caplog.text`.

- [ ] **Step 2: Run the tests to verify they fail**

Run: `uv run pytest tests/test_config.py tests/test_env_example.py tests/test_logging_statements.py -q`
Expected: FAIL. The output shows `AttributeError: 'Settings' object has no attribute 'laya_model'`, the missing keys, and the missing log text.

- [ ] **Step 3: Implement**

- `config.py`:
  - Add `_unit_float(name: str, value: str) -> float`. It parses with `_number(name, value, float)` and raises `ConfigError(f"{name} must be a number from 0 to 1; got {value!r}")` when the value is outside 0–1.
  - Parse `LAYA_DEVICE` with `_choice` against `LAYA_DEVICES`.
  - Parse the switches with `_bool`.
  - Add `laya_early_stop=%s laya_source_filter=%s` to the `get_settings()` summary log line.
- `.env.example`: one commented line per setting, in the file's existing style. The comment on `LAYA_EARLY_STOP` says it only helps when `MAX_TURNS` is above 2.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `uv run pytest -q`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add src/huddle_desk/config.py .env.example tests/test_config.py tests/test_env_example.py tests/test_logging_statements.py
git commit -m "feat: add Laya settings" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 3: `decisions.py`, the only Laya module

**Files:**
- Create: `src/huddle_desk/decisions.py`
- Create: `tests/test_decisions.py`, `tests/test_laya_integration.py`
- Modify: `tests/conftest.py` (add the autouse guard)
- Modify: `README.md`:
  - a `decisions.py` row in the "Building blocks" table
  - a line in "Project Structure"
  - in "Prerequisites": PyTorch arrives with Laya, and the first run downloads the checkpoint (about 0.8 GB)

**Interfaces:**
- Consumes:
  - `get_settings()` and the Task 2 fields
  - `Analyst` from `objects.py`
  - the output keys and approval wording recorded in `docs/superpowers/notes/2026-12-03-laya-probe.md` (Task 1)
- Produces:
  - `class LayaError(RuntimeError)`
  - `@dataclass(frozen=True) class ApprovalDecision: outcome: Literal["approve", "revise", "unsure"]; confidence: float`
  - `@dataclass(frozen=True) class InterviewDecision: done: bool; probability: float`
  - `_load(model_name: str, device: str)`: `functools.lru_cache(maxsize=1)`. It imports `laya` inside the function and calls `laya.load(...)` as recorded in the notes. Tests patch this function.
  - `read_approval(reply: str) -> ApprovalDecision`
  - `interview_done(analyst: Analyst, messages: list[BaseMessage]) -> InterviewDecision`
  - `rate_sources(question: str, results: list[dict]) -> list[float]`, one score per result, in input order

Rules each function applies (thresholds are read from `get_settings()` on each call):
- `read_approval` returns `unsure` when any of these holds: Laya abstains, `route` is `review`, or the top-label probability is below `laya_approval_min_confidence`. Otherwise it returns the top label. `confidence` is the top-label probability.
- `interview_done`: `done` is true only when Laya does not abstain and the `noul` probability is at least `laya_early_stop_min_confidence`. The state Laya sees holds `analyst.persona` and the transcript. Each message becomes a line of the form `<name or role>: <content>`. If the probe in Task 1 showed that long inputs are truncated, call `predict_long` instead.
- `rate_sources`: an empty list returns `[]` without loading the model. Otherwise it makes one `predict_batch` call. Each state is `{"question": question, "document": result["content"]}`, and the `noul` statement is "This document contains information that helps answer the question." Scores are the `noul` probabilities.
- Any exception from `_load` or from a prediction is logged with `logger.exception` and re-raised as `LayaError(f"Laya failed (LAYA_MODEL={settings.laya_model}): {exc}")` from the original exception.
- Logging: INFO with the outcome and confidence for `read_approval` and `interview_done`. INFO with the count and the minimum and maximum score for `rate_sources`. The reply, transcript and documents are logged at DEBUG only.

- [ ] **Step 1: Add the guard to `tests/conftest.py`**

Add an autouse fixture. It monkeypatches `huddle_desk.decisions._load` with a function that raises `RuntimeError("tests must not load Laya; patch decisions._load or set RUN_LAYA_TESTS=1")`. It does nothing when `os.environ.get("RUN_LAYA_TESTS") == "1"`.

- [ ] **Step 2: Write the failing tests in `tests/test_decisions.py`**

Use a `FakeModel` with `predict(state, questions)` and `predict_batch(states, questions)`. It returns canned dicts in the exact shape recorded in the probe notes, and records what it was given. Patch `decisions._load` to return it.

Tests:
- `test_read_approval_returns_top_label_above_threshold`: approve with p=0.9 gives `ApprovalDecision("approve", 0.9)`. Revise with p=0.8 gives `"revise"`.
- `test_read_approval_at_threshold_is_decided`: approve with p=0.7 gives `"approve"`.
- `test_read_approval_below_threshold_is_unsure`: approve with p=0.69 gives `"unsure"`.
- `test_read_approval_abstain_or_review_is_unsure`: approve with p=0.95 and abstain set gives `"unsure"`. The same result with route=`review` also gives `"unsure"`.
- `test_read_approval_uses_approve_and_revise_labels`: the question the fake received has `criteria` keys exactly `{"approve", "revise"}`.
- `test_interview_done_true_at_threshold`: noul 0.7 gives `InterviewDecision(True, 0.7)`. noul 0.69 gives `done=False`.
- `test_interview_done_false_when_abstaining`: noul 0.99 with abstain set gives `done=False`.
- `test_interview_done_accepts_messages_and_persona`: the state the fake received contains the analyst's name and the last message's text.
- `test_rate_sources_scores_in_order_with_one_batch_call`: three results give their three noul probabilities in order, and the fake's `predict_batch` was called once.
- `test_rate_sources_empty_list_does_not_load_model`: leave the conftest guard in place. `rate_sources("q", [])` returns `[]`.
- `test_load_failure_raises_laya_error_naming_model`: `_load` raises `OSError("no network")`. `read_approval("ok")` then raises `LayaError` with `"LAYA_MODEL=convaiinnovations/laya"` in the message.
- `test_reply_text_is_not_logged_at_info`: `read_approval("needle-reply")` at INFO leaves `"needle-reply"` out of `caplog.text`. At DEBUG it is there.

- [ ] **Step 3: Run the tests to verify they fail**

Run: `uv run pytest tests/test_decisions.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'huddle_desk.decisions'`. The conftest import of `huddle_desk.decisions` fails in the same way, so implement Step 4 before running anything else.

- [ ] **Step 4: Implement `src/huddle_desk/decisions.py` to the Interfaces above**

Use the approval `instructions` and `criteria` wording recorded in the notes file, word for word.

- [ ] **Step 5: Write the optional integration test, `tests/test_laya_integration.py`**

- Module-level `pytestmark = pytest.mark.skipif(os.environ.get("RUN_LAYA_TESTS") != "1", reason="set RUN_LAYA_TESTS=1 to run real Laya")`.
- One parametrized test over the six replies from Task 1. Each checks `decisions.read_approval(reply).outcome == expected`.
- Clear the `get_settings` cache before and after, as the existing config tests do.

- [ ] **Step 6: Run the tests**

Run: `uv run pytest -q`
Expected: all pass, and the integration tests show as skipped.

Run: `$env:RUN_LAYA_TESTS="1"; uv run pytest tests/test_laya_integration.py -q; Remove-Item Env:RUN_LAYA_TESTS`
Expected: 6 passed.

- [ ] **Step 7: Update the README**, as listed under **Files**.

- [ ] **Step 8: Commit**

```bash
git add src/huddle_desk/decisions.py tests/conftest.py tests/test_decisions.py tests/test_laya_integration.py README.md
git commit -m "feat: add decisions module wrapping Laya" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 4: Panel approval reads the reply with Laya

**Files:**
- Modify: `src/huddle_desk/nodes.py`:
  - the `review_analysts` function
  - its imports: `from huddle_desk import decisions`
- Modify: `tests/conftest.py`: add a non-autouse fixture, `keyword_approval`
- Modify: `tests/test_research_pipeline.py`: the two tests that resume the review use `keyword_approval`
- Test: `tests/test_review.py` (new)
- Modify: `README.md`: "Flow Summary" step 1

**Interfaces:**
- Consumes: `decisions.read_approval(reply: str) -> ApprovalDecision` (Task 3).
- Produces these module constants in `nodes.py`, with exact copy from the spec:
  - `REVIEW_QUESTION = "Are these analysts okay for you?"`
  - `REVIEW_INSTRUCTIONS = "Reply to approve the panel, or describe the changes you want."`
  - `CLARIFY_QUESTION = "I couldn't tell whether that's an approval. Reply 'approve' to continue, or describe the changes you want."`
- Produces the `keyword_approval` fixture. It monkeypatches `decisions.read_approval` so that `"yes"` and `"approve"` give `ApprovalDecision("approve", 1.0)` and any other reply gives `ApprovalDecision("revise", 1.0)`.

`review_analysts` loop. Repeated `interrupt()` calls in one node are matched to resume values in order when the node re-runs, so the loop replays correctly:

```python
question = REVIEW_QUESTION
while True:
    reply = interrupt({"question": question, "analysts": [...as today...], "instructions": REVIEW_INSTRUCTIONS})
    if not isinstance(reply, str) or not reply.strip():
        -> log "panel approved", return {"human_feedback": None}
    decision = decisions.read_approval(reply.strip())
    approve -> return {"human_feedback": None}
    revise  -> return {"human_feedback": reply.strip()}
    unsure  -> log INFO "review_analysts: reply unclear, asking again"; question = CLARIFY_QUESTION
```

- [ ] **Step 1: Write the failing tests in `tests/test_review.py`**

Build a review graph: `analyst_builder.compile(checkpointer=MemorySaver())` from `huddle_desk.graphs.analyst_review`. Patch `nodes._chat_model` with a panel fake, as `FakePanelModel` does in `test_research_pipeline.py`. Patch `decisions.read_approval` with a scripted fake: a dict from reply to outcome that records each call.

Tests:
- `test_unclear_reply_asks_again_with_clarify_question`: the outcome for "hmm" is unsure. Resuming with "hmm" gives a result where `out["__interrupt__"][0].value["question"] == CLARIFY_QUESTION`. Resuming again with "approve" (outcome approve) gives `get_state(config).next == ()` and `generate_analysts` called once.
- `test_revise_reply_regenerates_with_feedback`: the outcome for "add a regulator" is revise. After resuming, the panel model was called twice, and its second system prompt contains "add a regulator".
- `test_approve_reply_finishes`: the outcome for "looks good" is approve. The graph ends after one panel.
- `test_whitespace_reply_approves_without_laya`: resume with `"   "`. The graph ends, and the fake has no calls.
- `test_non_string_resume_approves_without_laya`: resume with `None`, then on a fresh thread with `{"ok": True}`. Both end without calling the fake.
- `test_first_interrupt_uses_new_instructions`: the first interrupt value has `instructions == REVIEW_INSTRUCTIONS` and no `"yes/perfect"` text.

- [ ] **Step 2: Run the tests to verify they fail**

Run: `uv run pytest tests/test_review.py -q`
Expected: FAIL. `ImportError` for `CLARIFY_QUESTION`, then assertion failures.

- [ ] **Step 3: Implement the loop in `review_analysts`, and add the `keyword_approval` fixture**

Add the fixture to `test_review_feedback_loops_inside_the_subgraph_and_approval_reaches_interviews` and to `test_full_run_writes_each_memo_once_and_assembles_the_report`.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `uv run pytest -q`
Expected: all pass. No test hits the conftest guard.

- [ ] **Step 5: Update the README** "Flow Summary" step 1:
- The reply is read by Laya.
- An unclear reply is asked again.
- An empty reply approves.

- [ ] **Step 6: Commit**

```bash
git add src/huddle_desk/nodes.py tests/conftest.py tests/test_review.py tests/test_research_pipeline.py README.md
git commit -m "feat: read panel approval with Laya and ask again when unclear" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 5: Optional early stop

**Files:**
- Modify: `src/huddle_desk/routing.py`:
  - `route_interview_turn`
  - imports: `from huddle_desk import decisions` and `from huddle_desk.objects import Analyst`
- Test: `tests/test_interview.py`
- Modify: `README.md`, a new "Laya switches" section (early-stop part)

**Interfaces:**
- Consumes:
  - `decisions.interview_done(analyst, messages) -> InterviewDecision` (Task 3)
  - `Settings.laya_early_stop` (Task 2)
- Produces: no new names. The return type of `route_interview_turn` is unchanged.

Logic, after counting expert answers:
1. If `num_responses >= max_turns`, return `"write_section"`. Laya is not called.
2. If `not settings.laya_early_stop`, return `"generate_question"`.
3. Otherwise:
   - turn `state["analyst"]` into an `Analyst` if it is a dict
   - call `decisions.interview_done(analyst, messages)`
   - if done: log at INFO `route_interview_turn: ending early after %d answers (p=%.2f)` and return `"write_section"`
   - if not done: return `"generate_question"`

- [ ] **Step 1: Write the failing tests in `tests/test_interview.py`**

Use a helper that sets env vars through `monkeypatch.setenv` and clears the `get_settings` cache before and after, as in `test_route_uses_env_default_when_state_omits_max_turns`. Analyst dict: `{"affiliation": "X", "name": "A", "role": "R", "description": "D"}`.

Tests:
- `test_early_stop_off_never_calls_laya`: set `LAYA_EARLY_STOP=false` explicitly, because `get_settings()` also reads the developer's `.env`. Patch `decisions.interview_done` to raise. One answer with `max_turns=3` gives `"generate_question"`.
- `test_early_stop_on_and_done_writes_section`: `LAYA_EARLY_STOP=true` and the fake returns `InterviewDecision(True, 0.9)`. One answer with `max_turns=3` gives `"write_section"`.
- `test_early_stop_on_and_not_done_asks_again`: the fake returns `InterviewDecision(False, 0.3)`, which gives `"generate_question"`.
- `test_max_turns_cap_wins_without_calling_laya`: `LAYA_EARLY_STOP=true` and the fake raises. Two answers with `max_turns=2` give `"write_section"`.
- `test_router_turns_analyst_dict_into_analyst`: the fake records its `analyst` argument. Assert `isinstance(recorded, Analyst)`.

- [ ] **Step 2: Run the tests to verify they fail**

Run: `uv run pytest tests/test_interview.py -q`
Expected: the "on" tests FAIL, because the router never calls Laya. `test_early_stop_off_never_calls_laya` and the cap test may already pass.

- [ ] **Step 3: Implement the logic in `route_interview_turn`**

- [ ] **Step 4: Run the tests to verify they pass**

Run: `uv run pytest -q`
Expected: all pass.

- [ ] **Step 5: Update the README**

Add a "Laya switches" section covering:
- `LAYA_EARLY_STOP` and `LAYA_EARLY_STOP_MIN_CONFIDENCE`
- `MAX_TURNS` stays the hard limit
- at the default `MAX_TURNS=2`, early stop can only skip the second turn

Update the `analyst_interview` mermaid edge labels to show the optional Laya check.

- [ ] **Step 6: Commit**

```bash
git add src/huddle_desk/routing.py tests/test_interview.py README.md
git commit -m "feat: optional Laya early stop for interviews" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 6: Optional source filtering

**Files:**
- Modify: `src/huddle_desk/nodes.py`:
  - `search_web`
  - a new helper, `_filter_sources`
- Test: `tests/test_interview.py`, or `tests/test_nodes.py` if the fakes fit better there
- Modify: `README.md`:
  - "Laya switches" (filter part)
  - "Flow Summary" step 3

**Interfaces:**
- Consumes:
  - `decisions.rate_sources(question, results) -> list[float]` (Task 3)
  - `Settings.laya_source_filter`, `Settings.laya_source_min_relevance` (Task 2)
- Produces: `_filter_sources(question: str, results: list[dict], settings: Settings) -> list[dict]` in `nodes.py`.

Rules for `_filter_sources`:
- If the filter is off, or `results` is empty, return `results` unchanged. Laya is not called.
- Otherwise, keep the results whose score is at least `laya_source_min_relevance`, in their original order.
- If none pass, keep only the highest-scoring result. On a tie, keep the first.
- Log at INFO `search_web: kept %d of %d sources`.

`search_web` passes `_message_text(state["messages"][-1])` as the question. That message is the analyst's latest question, because `generate_question` runs just before `search_web`. The node then calls `format_documents(_filter_sources(...))`.

- [ ] **Step 1: Write the failing tests**

Use results `[{"url": "a", "content": "A"}, {"url": "b", "content": "B"}, {"url": "c", "content": "C"}]` and `Settings.from_env({...})` for the switches.

Tests:
- `test_filter_off_keeps_all_and_never_calls_laya`: `decisions.rate_sources` patched to raise. The result equals the input.
- `test_filter_drops_below_threshold_and_keeps_order`: scores `[0.9, 0.2, 0.5]` keep `a` and `c`, in that order. Note that 0.5 is exactly at the threshold.
- `test_filter_keeps_best_when_all_below`: scores `[0.1, 0.4, 0.3]` keep only `b`.
- `test_filter_empty_results_returns_empty_without_laya`: `rate_sources` patched to raise. With the filter on, `[]` returns `[]`.
- `test_search_web_passes_latest_question_to_filter`: patch `nodes.run_search`, `nodes._chat_model` (`FakeChat` from `test_interview.py`) and `decisions.rate_sources`, which records its `question`. Turn the filter on through env vars and a cleared settings cache. Run `nodes.search_web` with `messages=[HumanMessage("intro"), AIMessage("What drives cost?")]`. Assert the recorded question is `"What drives cost?"`. Assert the formatted output has no `href="b"` when b scored 0.1.

- [ ] **Step 2: Run the tests to verify they fail**

Run: `uv run pytest tests/test_interview.py -q`
Expected: FAIL with `AttributeError: module 'huddle_desk.nodes' has no attribute '_filter_sources'`.

- [ ] **Step 3: Implement `_filter_sources` and wire it into `search_web`**

- [ ] **Step 4: Run the tests to verify they pass**

Run: `uv run pytest -q`
Expected: all pass.

- [ ] **Step 5: Update the README**

- "Laya switches": `LAYA_SOURCE_FILTER`, `LAYA_SOURCE_MIN_RELEVANCE`, and the "keep the best one" rule.
- "Flow Summary" step 3: the optional filter.

- [ ] **Step 6: Commit**

```bash
git add src/huddle_desk/nodes.py tests/test_interview.py README.md
git commit -m "feat: optional Laya relevance filter for search results" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 7: End-to-end check with real Laya

**Files:** none changed, unless a step fails. A fix goes in the task that owns the code, with its own commit.

**Interfaces:**
- Consumes: everything above.
- Produces: a verified branch.

- [ ] **Step 1: Unit suite**

Run: `uv run pytest -q`
Expected: all pass, and the integration tests are skipped.

- [ ] **Step 2: Real Laya integration test**

Run: `$env:RUN_LAYA_TESTS="1"; uv run pytest tests/test_laya_integration.py -q; Remove-Item Env:RUN_LAYA_TESTS`
Expected: 6 passed.

- [ ] **Step 3: Import cost**

Run: `uv run python -X importtime -c "import huddle_desk.graphs.research_pipeline" 2>&1 | Select-String "laya|torch"`
Expected: no output. Importing the graphs does not import Laya or PyTorch.

- [ ] **Step 4: Live run with both switches on (needs the developer's API keys in `.env`)**

Set `LAYA_EARLY_STOP=true`, `LAYA_SOURCE_FILTER=true` and `MAX_TURNS=3` in the shell, not in `.env`. Start `uv run langgraph dev`. Run `research_pipeline` on any topic and reply `looks good` at the review.

Expected in `logs/huddle-desk.log`:
- one `read_approval` INFO line with outcome `approve`
- one `kept N of M sources` line per search turn
- `route_interview_turn` lines showing either an early end or the cap
- a `final_report` in the run output

Ask the developer before running this step, because it calls paid APIs.
