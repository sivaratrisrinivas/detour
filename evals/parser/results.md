# Parser results (live, Dec 16 2026)

Run: GitHub Actions `eval-parser` run 49739371432 against
`POST https://detour.lowkey-srinivas.workers.dev/api/parse`
(Cloudflare Workers AI free plan, `@cf/meta/llama-3.3-70b-instruct-fp8-fast`,
temperature 0). 97 requests from `requests.jsonl`.

| System | Preference right | Out-of-scope flag right | Errors |
|---|---|---|---|
| Keyword rules (`web/rules.js`, the fallback) | 0.66 | 0.625 | 0 |
| LLM, Cloudflare schema-forced JSON mode | 0.361 | 0.521 | 0 |
| LLM, JSON asked for in the prompt (shipped) | **0.959** | **0.875** | 1 |

By slice (preference right), rules -> shipped LLM:
- intent: quiet 0.58 -> 0.96, main 0.50 -> 1.00, any 0.85 -> 0.90
- phrasing: indirect 0.53 -> 0.94, negated 0.50 -> 0.94
- language: misspelled 0.38 -> 1.00, other languages 0.36 -> 1.00, Hinglish 0.70 -> 0.90

LLM preference misses: p012, p066, p094 (said main), p090 (one call failed).
LLM flag misses: mostly requests the labels call out of scope (p069-p077,
"shade", "scenic"...) that it marked in scope; 12 of 96.

The schema-mode failure: with `response_format: json_schema` the same model
answered `{"preference":"any","in_scope":false}` for "quiet streets please"
and "take the main roads". Without it, the same prompt answers correctly.
That fix is one line and moved preference accuracy from 0.361 to 0.959.

Caveats: the 97 requests and their labels were written by Claude from the
dimensions in `dimensions.md`; nobody else reviewed them, and the prompt was
written before the set and not tuned on it. One run, temperature 0.
