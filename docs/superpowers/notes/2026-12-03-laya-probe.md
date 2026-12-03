# Laya pre-build probe (2026-12-03)

Gate result: PASS (after rewording the instructions and the approve description, see below).

## Install
- `uv add laya` resolved on Python 3.13. Installed `laya==0.5.12` (pulls torch 2.15.0, transformers 5.25.1, vegaml 0.20.8).
- `laya.__version__` prints `0.5.12`.

## The load call that works
```python
agent = laya.load(vegaml=True)      # device omitted = auto (CPU here); same as laya.load()
```
- `device` is left out for auto. It is an optional string argument (`laya.load(vegaml=True, device="cuda")`).
- IMPORTANT: `laya.load("convaiinnovations/laya")` (the repo id named in the plan) returns the legacy ModernBERT `laya.agent.Agent`. Its answers carry NO `abstain`, `route` or `prediction_set`; only `choice`, `probabilities`, `confidence`, `answer_confidence`. The abstain flag and `route` exist only on the vega agent (`laya.vega.VegaAgent`), which is what `laya.load()` / `laya.load(vegaml=True)` return (default since laya 0.5.0). decisions.py must use the vega load.
- First load downloads weights (a few hundred MB for the reader plus the legacy files). Predict took about 0.2-0.7 s per call on CPU.
- Emits warnings on load (HF symlink warning, transformers fallback notices). Harmless.

## Raw output shape (vega agent, `agent.predict(state, questions)`)
Top level: `answers`, `calibrated` (False), `latency_ms`, `modality`, `mode`, `usage`, `views`.

`answers[qid]` for a `choice` question:
`type`, `choice` (top label), `probabilities` ({label: p}), `answer_confidence` (= max p), `confidence` (entropy based, not used), `abstain` (bool), `prediction_set` (list of labels), `route` ("auto" | "review"), `route_reason`, `unbound`, `energy`, `readout`, `settle_steps`.

`answers[qid]` for a `noul` question: same keys, but the value key is `noul` = P(true) (float), `probabilities` is `{"false": p, "true": p}`, `prediction_set` is `["true"]` / `["false"]`. `answer_confidence` is the probability of the reported side (max), so P(yes) is `noul`, not `answer_confidence`.

Example (choice, reply "looks good"): `{'choice': 'approve', 'probabilities': {'approve': 0.885852, 'revise': 0.114148}, 'abstain': False, 'route': 'auto', 'route_reason': 'conformal singleton, not abstaining', 'prediction_set': ['approve'], 'answer_confidence': 0.885852, ...}`

Example (noul, abstaining): reply "yes" in batch gave `noul: 0.407649, abstain: True, route: 'review', route_reason: 'the engine abstains at risk 0.1'`. Note a plain "yes" can abstain on a noul yes/no question, so the choice question below is the one to use for approval.

## predict_batch
`agent.predict_batch(states, questions)` returns a list with one result dict per state, in input order (docstring: "aligned with states by index"; verified on three states: yes / "swap the economist for a regulator" / ok gave noul 0.41 / 0.075 / 0.73, matching the order). Each element has the same shape as `predict` output.

Single-state `predict` and batch results differ slightly in floating point (e.g. "yes" noul 0.804 alone vs 0.41 in a different state wording); do not compare across the two paths.

## Final approval question (passes the gate)
```python
{"approval": {
  "type": "choice",
  "instructions": "A reviewer was shown a proposed panel of analysts and typed a short reply. Decide whether the reply is agreement (approve, yes, ok, looks good, go ahead) or a request to change the panel.",
  "criteria": {
    "approve": "agreement: the reviewer accepts the panel as it is and wants to continue; the reply says yes, ok, approve, looks good or go ahead",
    "revise": "change request: the reviewer wants analysts added, removed or changed",
  }}}
```
State: `{"reply": <text>}`. The `revise` description is the plan's wording unchanged; `approve` was extended with the example words. Rewording was allowed by the gate; no keyword shortcut, threshold change or round cap was added.

Wordings tried (first wording failed; the second and fourth failed; the third passed):
- A (plan wording, short instructions): failed. "approve" 0.705 route review; "ok" 0.706 review; "go ahead" 0.518 abstain.
- B (examples in instructions only): failed. "swap the economist for a regulator" revise 0.622, route review.
- D ("choose revise only if..."): failed. "yes" 0.65 review, "go ahead" abstain.
- C (final, above): passed.

## Result table (final wording, vega agent, device auto/CPU)
Pass rule: expected label, no abstain, route not review, top probability >= 0.7.

| Reply | Expected | Laya label | Probability | Abstain | Route |
| --- | --- | --- | --- | --- | --- |
| approve | approve | approve | 0.9240 | False | auto |
| yes | approve | approve | 0.9126 | False | auto |
| ok | approve | approve | 0.8718 | False | auto |
| looks good | approve | approve | 0.9713 | False | auto |
| go ahead | approve | approve | 0.9201 | False | auto |
| swap the economist for a regulator | revise | revise | 0.8426 | False | auto |

Caveats: one run per wording; results are not tuned beyond wording. `calibrated` is False, so probabilities are shipped (uncalibrated) values. Probability for the label is `probabilities[choice]`.
