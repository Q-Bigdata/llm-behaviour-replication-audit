# Amendment 2: cross-provider extension (written 2026-12-15, before any response of these models was collected)

## Reason
Referees in both rounds asked whether the model-to-model variation and the replication rates hold beyond one developer and one research client, and whether the reasoning mode or the client preamble drives the differences. API access to two further providers became available on 2026-12-15.

## Models (exact identifiers verified against each provider's model list on 2026-12-15)
The newest general-purpose model of each named family was taken; dated healthcare variants were excluded.

| Model id | Provider | Listed | Reasoning setting used |
|---|---|---|---|
| gpt-6.2-sol | OpenAI | 2026-11-02 | `reasoning.effort = "low"` (lowest value the model accepts) |
| gpt-6.1-terra | OpenAI | 2026-10-13 | `reasoning.effort = "none"` |
| gpt-6-luna | OpenAI | 2026-09-14 | `reasoning.effort = "none"` |
| gemini-4-neon | Google | (model list, Dec 2026) | `thinkingLevel = "low"` (thinking cannot be switched off; budget 0 ignored) |
| gemini-4-hydrogen | Google | (model list, Dec 2026) | `thinkingLevel = "low"` |

## Protocol (unchanged except where stated)
- Stimuli: `claims_eligible_nonote.json` (the 22 eligible claims, all three variants, the same items, conditions and numbers of samples as the primary arm). Requests go directly to each provider's API, so there is no client preamble and no bridging note. Original system prompts are passed as system instructions.
- Temperature 1.0 for every request.
- Output caps: 64 tokens (choice, number, rating) or 256 tokens (keyword and free text) when reasoning is off; 4,096 tokens including reasoning when reasoning is on. A response with no text because the budget was spent is re-issued once with 8,192 tokens.
- Up to three attempts per request for transport or server errors; rate-limit responses are not attempts. A provider safety block or refusal on the first attempt is terminal (as E1).
- Request order: the same seeded shuffle (20261018); keys sha256(model|claim|item|variant|cond|k) with arm "xprov".
- Scoring, effect sizes, criteria and assessability: exactly as in the revised analysis (effects_v2, codes E1–E8). Ambiguous replies flagged by the same rule as in the primary arm are adjudicated with the same written codebook.

## Analyses (all reported as the cross-provider extension; the registered three-model analysis stays primary)
1. C2 rate per model and claim-weighted rates for the five new models and for all eight models, with outcome classes and power.
2. Verdict discordance for model pairs within developer, model pairs across developers, and wording pairs within model, on claims assessable in all cells.
3. Reasoning: OpenAI models without reasoning (Terra, Luna) versus with low reasoning (Sol); reasoning-token use per claim.
4. Relation of replication to original effects (REML meta-regression, Spearman) on the eight-model pooled effects.
5. Whether the Haiku-only replications (A02, A05) and the deficit-claim pattern recur in other developers' models.
