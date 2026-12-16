# Parser test set: how it was built

Method from the `generate-synthetic-data` skill in
[ai-evals-course/evals-skills](https://github.com/ai-evals-course/evals-skills):
pick dimensions where the parser is likely to fail, cross them into tuples,
then write one request per tuple in a separate pass, with the expected answer.

## Dimensions (chosen for expected failures)

1. **Intent**: what the person wants
   `quiet`, `main`, `any` (only shortest/fastest, or doesn't care),
   `oos_implies` (asks for something the planner can't judge, like shade or
   safety, but it clearly implies quiet or main roads),
   `oos_pure` (asks only for something the planner can't judge)
2. **Phrasing**: how they say it
   `direct`, `indirect` (a complaint or a reason, e.g. "I hate honking"),
   `negated` ("not the main road"), `terse` (one or two words),
   `mixed` (two wishes that pull apart)
3. **Language**: `english`, `hinglish`, `misspelled`, `other` (Spanish,
   French, Hindi in Devanagari, Kannada)

Expected failures: negation flips, indirect complaints read as "any",
out-of-scope wishes forced into quiet/main, non-English, and mixed wishes.

## Labels

Each request has `expect` (the set of acceptable preferences; usually one)
and `in_scope` (expected flag). A mixed request whose two wishes pull apart
accepts either preference; the flag is still scored.

## Honest limits

- The tuples and requests were written by Claude, not sampled from real
  users, and the skill's step where the user reviews the first 20 tuples was
  skipped (no real users or reviewer yet). Treat the scores as a first
  check of obvious failure modes, not as real-world accuracy.
- 100 requests; the 95% interval on an accuracy near 90% is about ±6 points.
