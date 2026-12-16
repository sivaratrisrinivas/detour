# Where Detour fails, and one fix

All numbers come from `results/pref_eval.json`: 1,100 trips on 11 test areas the
model never trained on (two unseen Bengaluru areas, Hyderabad, Kolkata, Pune,
Philadelphia, San Francisco, Atlanta, New York, Paris, Barcelona). One training
run on CPU, one evaluation run. Brackets are 95% Wilson intervals.

## How a trip is scored

Every check is code, not a judge model (`detour/checks.py`, `detour/judge.py`).

- **Valid**: every lit pixel is a street, start and end are lit, and they are joined.
- **Followed**: only counted on *choice trips*, where the preference moves the best
  route's main-road share by at least 0.10. The route must make at least half of
  that possible move. An invalid route counts as not followed.
- **Too long**: more than 1.5 times the shortest route.

Each trip gets one label, first match wins: `off_street`, `endpoint_missing`,
`broken`, `ignored_request`, `too_long`, `ok`.

## The kinds of miss (new model, one try)

| kind | quiet (1,100 trips) | main (1,100 trips) | what it looks like |
|---|---|---|---|
| ignored request | 204 | 327 | a valid route that makes less than half the possible move |
| broken | 86 | 64 | the lit route has a gap, start and end are not joined |
| off street | 40 | 33 | some lit pixels sit off any street |
| endpoint missing | 18 | 13 | start or end is not lit |
| too long | 11 | 23 | valid, but over 1.5x the shortest |

Ignored requests are counted only on choice trips (468 for quiet, 632 for main).
"Too long" is not always a mistake: the shortest-path search itself makes 25 quiet
and 46 main routes over 1.5x, because avoiding main roads sometimes really costs
that much.

Where it breaks most: Indian metros. On one try, 79% of quiet routes are valid
there [74, 83], against 93% in the US metros [90, 95]. Most of the gap is lit
pixels off the street (24 of 300) and broken routes (36 of 300), which fits the
denser, less regular lanes of Hyderabad, Kolkata and Pune.

## What the failure sheet shows

`docs/failures-new-model.png` draws 20 failures: the trip nearest each of 12
clusters (on preference, kind, trip length, street density, main-road share),
plus 8 at random, the sampling idea from the error-discovery skill. Claude read
the sheet; no human reviewed it.

![failure sheet](failures-new-model.png)

The clearest pattern is **hedging**. The model often lights a ladder of two or
three parallel routes instead of one. The judge then takes the shortest walk
through what is lit, and that walk is often just the plain shortest route, so the
preference is lost even though a matching route is drawn. On valid choice trips,
the model lights about 1.6 to 1.8 extra pixels for every pixel of the walked route
when it follows the request, and about 2.1 to 2.2 when it ignores it.

## The fix: four tries, keep the best

Run the model with four seeds, drop routes the judge rejects, and keep the one
with the lowest cost under the asked preference (computed from the route and the
map, nothing hidden). It costs four times the compute.

| | one try | best of 4 |
|---|---|---|
| quiet followed | 40.8% [36.5, 45.3] | **67.7%** [63.4, 71.8] |
| main followed | 38.0% [34.3, 41.8] | **66.0%** [62.2, 69.6] |
| quiet valid | 86.9% | 96.8% |
| main valid | 90.0% | 97.7% |
| "any" valid | 90.8% | 98.0% |
| median length vs shortest (quiet / main) | 1.016 / 1.018 | 1.000 / 1.013 |

Ignored requests drop from 204 to 137 (quiet) and 327 to 199 (main). Broken
routes drop from 86 to 23 and 64 to 16.

For context, the first model nudged toward the preference while denoising
(subtracting 3.0 from the logits of disliked pixels) follows 30.3% (quiet) and
27.5% (main), and breaks the route far more often: 74% and 67% valid.

The weighted shortest-path search follows 100% of the time on both, by
construction, since it defines the target. The model does not beat it; best of 4
closes about two thirds of the gap.

## Two bugs found by checking the checks

1. **Counting bug in the eval.** `check_followed` compared numpy floats, which
   returns a numpy bool, and `failure_kind` tested `followed is False`. That is
   never true for `np.False_`, so every ignored request was labelled `ok`. Rates
   were unaffected; only the kind counts were wrong. Fixed in `detour/checks.py`,
   with a regression test (`test_ignored_request_counted_with_numpy_shares`) that
   fails before the fix and passes after. The summary was rebuilt from the saved
   traces with `scripts/evaluate_pref.py --resummarise`.
2. **Parser: schema-forced JSON mode.** With Cloudflare's `response_format`
   JSON-schema mode, Llama 3.3 70B answered "any" for almost every request: 36.1%
   correct on 97 test requests. The same prompt without schema mode scores 95.9%.
   Details in `evals/parser/results.md`.

## What's next

- Decode the lit pixels with the preference weights instead of the plain shortest
  walk. Hedging suggests this would recover many ignored requests cheaply. It is
  untested, so no number here.
- Train on one target route per preference instead of up to three, so the model
  has less reason to hedge.
- More Indian street data, where routes break most.
