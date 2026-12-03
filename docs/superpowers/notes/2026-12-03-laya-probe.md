# Laya measurements (2026-12-03)

How the questions in `src/huddle_desk/decisions.py` were chosen. This replaces the first probe, whose approval prompt contained the gate's own test replies and so passed without being reliable.

`laya==0.5.12` on Python 3.13, Windows, CPU.

## Engines compared

| Engine | Load call | Result |
| --- | --- | --- |
| Base checkpoint | `laya.load("convaiinnovations/laya")` | Used. Best at relevance and at spotting change requests |
| Typed decisions | same, `subfolder="typed-decisions"` | Used. Best at spotting real approvals and interview sign-offs |
| Vega (0.8B reader) | `laya.load(vegaml=True)` | Dropped. Approved "hmm", "maybe" and "I want more practitioners" |

Each checkpoint used is about 800 MB. The base checkpoint reads 512 tokens, of which the question gets at most 192. The typed-decisions checkpoint reads 1024, with 256 for the question. They return no `abstain` or `route`, so a low probability is what means "unsure".

Output keys: `choice` answers have `probabilities` per label, and `noul` answers have `noul`, the probability of yes. `predict_batch` returns one result per state, in order. Results were identical across processes.

## Panel approval

Approve needs "approve" at 0.7 or more from both checkpoints. Revise needs "revise" at 0.7 or more from the base checkpoint and at 0.55 or more from the other. Without that floor, "stop" and "..." regenerated the panel. Anything else asks again.

Held-out replies, not used for tuning:

| Reply type | Approved | Revised | Asked again |
| --- | --- | --- | --- |
| Approval (15) | 15 | 0 | 0 |
| Approval with a condition (12) | 0 | 0 | 12 |
| Change request (8) | 1 | 2 | 5 |
| Unclear (8) | 0 | 0 | 8 |

The wrong approval was "I need local voices". All six replies of the pre-build gate pass.

Change requests are often asked again, so both review prompts suggest starting with "Please revise:". With that prefix, all 35 change requests tried were read as revise. The prefix was chosen on those same 35.

## Early stop

Judging whether a transcript covers the analyst's goals was unreliable on every engine. Instead, Laya reads the analyst's latest message and decides whether it signs off, which `QUESTION_INSTRUCTIONS` asks the analyst to do once satisfied. Over 7 sign-offs and 23 questions, most of them from real interviews, the 0.7 threshold found 6 sign-offs and raised no false alarm. These cases were also used to choose the checkpoint, so there is no separate held-out result.

## Source filter

The search query goes in the question, not in the state. At the 0.25 threshold, on held-out pairs (12 of 17 relevant documents and 12 of 17 irrelevant ones came from real searches), 16 of 17 relevant documents were kept and 13 of 17 irrelevant ones were dropped.
