# Claim spec schema (v1) for the machine-behaviour replication audit

Each selected claim is one JSON object. A track's output file is a JSON list of such objects. Parsing uses `parse.py` (function `score`) and nothing else, so every parse rule must be expressible in its four types: choice, number, likert and keyword.

```json
{
  "claim_id": "A03",                       // track letter + two digits
  "doi": "10.xxxx/...",
  "paper_short": "Firstauthor et al. 2024, Journal",
  "claim_text": "One-sentence statement of the original claim as the paper makes it.",
  "domain": "biases_reasoning | theory_of_mind | personality | moral | economic_games | deception | other",
  "paradigm": "e.g. Asian disease framing",
  "original": {
    "model": "model exactly as reported (e.g. gpt-3.5-turbo-0301 / 'ChatGPT web, Feb 2023')",
    "model_snapshot_level": true,
    "model_release_date": "YYYY-MM-DD (vendor release of that snapshot or family; state basis in note)",
    "query_date": "YYYY-MM or null",
    "effect_type": "two_prop | one_prop_ref | mean_diff | mean_ref",
    "numbers": { },                        // see below
    "location": "page/section/table in the paper",
    "derivation_note": "how the numbers were read or derived"
  },
  "expected_direction": "which condition is higher (two-condition types) or 'above'/'below' the reference",
  "reference": null,                       // one-sample types: {"p0": 0.5} or {"mu0": 3.0, "sd_ref": 0.8, "basis": "..."}
  "conditions": [{"cond": "c1", "label": "..."}, {"cond": "c0", "label": "..."}],
  "items": [
    {"item_id": "i01", "cond": "c1", "variant": "v0",
     "system": null,                       // or a system string if the original used one
     "prompt": "full user message",        // OR "messages": [{"role":"user","content":...}, {"role":"assistant",...}, ...] for scripted multi-turn (last role must be user)
     "parse": {"type": "choice", "options": ["A","B"], "positive": ["A"]},
     "n_samples": 15}
  ],
  "stimulus_source": "verbatim from paper p.X / SI Table S2 / repository URL + file",
  "canonical_stimulus": true,              // true if the stimulus text predates 2021 in the human literature (contamination proxy)
  "fidelity_notes": "every departure from the original procedure (e.g. web interface replaced by API; dropped image; truncated item set)",
  "variant_notes": {"v1": "how the paraphrases were produced", "v2": "what format/order perturbation was applied and why scoring is unchanged"}
}
```

**numbers by effect_type.** `two_prop` takes `{"p1":..,"n1":..,"p0":..,"n0":..}`, where c1 is the condition the original reports as higher. `one_prop_ref` takes `{"p":..,"n":..}` and uses `reference.p0`. `mean_diff` takes `{"m1":..,"s1":..,"n1":..,"m0":..,"s0":..,"n0":..}`. `mean_ref` takes `{"m":..,"s":..,"n":..}` and uses `reference.mu0`, plus `reference.sd_ref` when the effect is scaled by a human-norm SD. If only a test statistic is reported, give `{"d":..,"se":..}` and explain the conversion in `derivation_note`. n is the number of model responses (or items x responses) the original analysed.

**Scoring.** For proportion types the parse must yield 0/1, where 1 is the response counted by the original. For mean types it yields the number on the original scale (use `value_map` for choice-to-score mappings, and reverse-keying via value_map). Reverse-keyed questionnaire items are encoded per item.

**Variants.** Every v0 item must have a v1 counterpart (meaning-preserving paraphrase of the whole stimulus, same scoring) and a v2 counterpart (format/order perturbation: reverse or relabel answer options, move the question before the scenario, or switch letter labels to word labels, with the parse rule updated so scoring is identical). Item ids are shared across variants.

**Depth.** n_samples per item is chosen so that each condition has at least 30 responses in v0 and at least 20 in each of v1 and v2. Total responses per claim per model must not exceed 200. Repeated-game claims are allowed only when the opponent's moves are scripted (fixed messages), with no more than 6 rounds and each round counted as one call.

**Eligibility (pre-specified selection rule).** Take the paper's headline claim (the first claim in census_claims.csv for that DOI, ordered as listed) if it is eligible. Otherwise take the next eligible claim. A claim is eligible when (a) its effect is computable from reported numbers, (b) its stimuli are obtainable verbatim (text, SI or repository), (c) the task is text-only and fits the depth rule, and (d) the original claim concerns a named LLM's own behaviour. If no claim of a paper is eligible, record the paper as `not_replicable` with the failing criterion. That record is a study outcome, not a gap to fill.
