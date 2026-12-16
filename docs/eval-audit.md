# Eval audit of the first Detour release

Done with the `eval-audit` skill from
[ai-evals-course/evals-skills](https://github.com/ai-evals-course/evals-skills)
before adding route preferences, against the artifacts that existed then:
`scripts/evaluate.py`, `detour/judge.py`, `web/assets/results.json`
(500 held-out trips, 8 seeds each) and the README claims. Findings are in
order of how much they could mislead someone reading the results.

## 1. Error analysis

### Failures were counted, never looked at
**Status:** Problem exists.
The eval reported 75 failed trips out of 500 by the judge's reason
(37 broken, 24 off street, 14 endpoint missing), but no failed route was ever
drawn and reviewed, so nobody knew what "broken" looks like or whether one
cause dominates.
**Fix:** draw a diverse sample of failures and sort them into kinds from what
is seen (`error-discovery`). Done for the new model:
[failure-analysis.md](failure-analysis.md).

### The new feature had no failure categories at all
**Status:** Problem exists (for preferences).
"Did the route follow the request?" was not measured anywhere.
**Fix:** a code check per failure (`write-code-eval`): valid, followed,
too long. See `detour/checks.py`.

## 2. Evaluator design

### The route judge is binary code
**Status:** OK.
Pass/fail with exact rules (every lit pixel a street, start and end joined).
No LLM judge is needed: every route property here can be computed from the
pixels, so `write-judge-prompt` and `validate-evaluator` were not used.

### Two headline numbers are unthresholded averages
**Status:** Minor.
"Good routes still lit at step 5" and "distinct valid routes over 8 seeds"
are averages without a pass line. They describe behaviour; they are not
pass/fail checks, and the page should not present them as quality.
**Fix:** keep them as descriptions, and make the pass/fail checks
(valid, followed, too long) the headline.

### No baseline for what users care about
**Status:** Problem exists.
The README compared two diffusion models with each other. A plain shortest
path search is exact and instant for length, and a weighted one is exact for
"avoid main roads".
**Fix:** score the weighted shortest path on the same trips and report it
next to the model, including where it wins.

## 3. Judge validation

### Route judge: nothing to validate
**Status:** OK. It is code with unit tests (`tests/test_core.py::test_judge_strict`).

### Request parser labels are synthetic and unreviewed
**Status:** Problem exists (new component).
The plain-English parser is scored against 97 requests whose expected answers
I wrote. No second person labelled them.
**Fix:** treat the parser score as a smoke test; have a person relabel a
sample before trusting it as accuracy. Report the keyword baseline beside it.

## 4. Human review process

### No one reviewed traces
**Status:** Problem exists.
This is a solo portfolio project; the only reviewer is the model's author
(and here, Claude).
**Fix:** render failures as pictures (route, streets, start/end) rather than
JSON, so a reviewer can judge them in seconds. The failure contact sheet does
this; a person should still go through it.

## 5. Labeled data

### 500 trips from 5 areas, 100 per area
**Status:** Partly OK.
Overall rates are tight enough (±3 points), per-area ones are not (±7).
Only three cities were unseen.
**Fix:** 11 held-out areas (6 new whole cities across India and the US), 100
trips each, with 95% intervals on every rate.

## 6. Pipeline hygiene

### One training run per model
**Status:** Problem exists, not fixed.
Differences of a few points between two models can be run-to-run noise.
**Fix:** say so next to every comparison; retrain with more seeds if a
decision ever rests on a small gap (CPU-only training makes this slow).

### Re-run after changes
**Status:** Addressed.
The new eval script runs the first model again on the new held-out set, so
"before" and "after" use the same trips.
