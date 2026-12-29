# Amendment 1 to the frozen analysis plan (written 2026-10-22T14:15:22Z, before any replication response was scored or analysed)

Parent plan: analysis_plan_frozen.md, SHA-256 f0b9017e9ce3ddedec34621d72997aba6771771e84f2643678c93d6bf0b60c86.

**Reason.** Primary data collection began on 2026-10-18 at 17:13 UTC with 12 parallel samplers. At about 17:20 UTC the account's shared model-usage window was exhausted, and every request failed with a usage-limit error until the window reset at about 21:00 UTC. At that point 18,162 of the 26,292 planned responses existed. Five panel models were complete and six were partial. To bound further usage, the investigators restricted the panel to the most recent model of each of the developer's three model tiers. This decision used only completion counts. No response had been scored, and no effect, rate or comparison had been computed or inspected.

**Change 1 (panel).** The primary panel is claude-opus-5-5 (released 2026-09-22), claude-sonnet-5-5 (2026-09-28) and claude-haiku-5-5 (2026-10-07). The missing requests for these three models (857, 933 and 937) are collected with the frozen request protocol and the same claim specifications. Responses already collected from the other eight models (claude-sonnet-4-5, claude-sonnet-4-6, claude-opus-4-7, claude-opus-4-8, claude-sonnet-5, claude-fable-5, claude-opus-5, claude-fable-5-1) are released as collected but are not analysed. Five of those models are complete and three are partial. Not analysing them avoids selecting models after seeing results.

**Change 2 (S1 sensitivity arm).** The no-note arm moves from claude-opus-5, which is no longer in the panel, to claude-haiku-5-5: all v0 items, without the bridging note (981 requests). The 367 S1 responses already collected from claude-opus-5 are released but not analysed.

**Change 3 (A3 time analysis).** The three panel models were released within 15 days of one another, so panel-model recency carries no usable variation. The GEE term panel_age is dropped. Analysis A3 is reinterpreted as a between-claim analysis of replication against the age of the original model (dt = panel release date minus original model release date). It is labelled exploratory, because original-model age is confounded with paradigm and publication year.

**Change 4 (decomposition).** The variance decomposition (A4) uses 3 models x 3 variants per claim. Shares are reported with this caveat.

**Change 5 (sampler).** Usage-limit error records do not count as attempts (sampler_rep.py v3, SHA-256 cba0263cc9a4b0d1053ff0c2fb582da2a776b34b143d97276b302b12e4c48de8). Responses collected after the outage were produced with identical requests. Collection time is recorded per response.

**Unchanged.** Claims, stimuli, variants, parse rules, effect sizes, criteria C1-C4, exclusion rules and analyses A1, A2, A4, A5 and A6.
