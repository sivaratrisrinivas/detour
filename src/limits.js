// Per-visitor cap for POST /api/parse, used by src/worker.js and the tests.
//
// About 16 Neurons per call (Llama 3.3 70B: 26,668 per million input tokens,
// 204,805 per million output; the prompt is ~470 tokens, the answer ~15), so
// the free 10,000 Neurons/day cover roughly 600 calls. 120 keeps one visitor
// under a fifth of that and still fits the ~106 calls of the parser eval.
export const LIMIT_PER_DAY = 120;
