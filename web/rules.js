// Keyword fallback for plain-English route requests, used when the language
// model is unreachable (offline, Render-only, or the free daily limit is used
// up). It is also the baseline the model is scored against in
// evals/parser. Deliberately simple: English and a few Hinglish words only.
"use strict";
(function (root) {
  const QUIET = /\b(quiet|calm|peace(ful)?|side ?streets?|back ?(lanes?|streets?|roads?)|residential|small (roads?|streets?)|lanes?|less traffic|low traffic|gal(i|iyan|i wala)|andar)\b/i;
  const MAIN = /\b(main ?roads?|big (roads?|streets?)|bade? road|arterials?|highways?|avenues?|boulevards?|wide roads?)\b/i;
  const NEG = /\b(avoid|no|not|don'?t|never|without|skip|stay off|mat|nahi|nahin)\b/i;
  const ANY = /\b(fastest|quickest|shortest|any|whatever|doesn'?t matter|no preference|don'?t care)\b/i;

  // Is the keyword match preceded (within a few words) by a negation?
  function negated(text, re) {
    const m = text.match(re);
    if (!m) return false;
    const before = text.slice(0, m.index).split(/\s+/).slice(-4).join(" ");
    const after = text.slice(m.index + m[0].length).split(/\s+/).slice(0, 2).join(" ");
    return NEG.test(before) || /\b(mat|nahi|nahin)\b/i.test(after);
  }

  function parseRules(text) {
    const t = String(text || "").toLowerCase();
    const q = QUIET.test(t), m = MAIN.test(t);
    let pref = "any";
    if (q && !m) pref = negated(t, QUIET) ? "main" : "quiet";
    else if (m && !q) pref = negated(t, MAIN) ? "quiet" : "main";
    else if (q && m) {
      const nq = negated(t, QUIET), nm = negated(t, MAIN);
      pref = nm && !nq ? "quiet" : nq && !nm ? "main" : "any";
    }
    const in_scope = pref !== "any" || ANY.test(t);
    return { preference: pref, in_scope };
  }

  root.parseRules = parseRules;
  if (typeof module !== "undefined") module.exports = { parseRules };
})(typeof window !== "undefined" ? window : globalThis);
