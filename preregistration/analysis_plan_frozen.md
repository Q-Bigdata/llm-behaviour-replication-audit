# Analysis plan: replication audit of machine-behaviour claims (FROZEN before main data collection)

## 1. Units
A *claim* c is a single quantitative statement in a published paper about the behaviour of a named LLM under a named paradigm, together with the contrast that defines its effect (two conditions, or one condition against a stated reference value). A *cell* is (claim c, panel model m, stimulus variant v, condition k). Variants: v0 = original stimuli reproduced verbatim (the conceptual tier's anchor and the closest attainable analogue of an exact replication); v1 = meaning-preserving paraphrase of every stimulus; v2 = format/order perturbation (answer-option order reversed or relabelled, response-format change that keeps the scoring rule). Panel: the 14 Claude models available through host.llm, each with a fixed request protocol (protocol.json).

## 2. Effect metric
Every claim's original and replication effect is expressed on a standardized-mean-difference (d) scale. Two-proportion contrasts: log odds ratio converted by d = lnOR * sqrt(3)/pi, with a 0.5 continuity correction when a cell is 0 or n. One proportion against a reference p0 (chance, a human benchmark or a stated threshold): d = (logit p - logit p0) * sqrt(3)/pi. Mean contrasts: Hedges' g. Correlations: Fisher z converted to d. The sign is oriented so that the original effect is positive. Standard errors come from the delta method. For multi-item stimulus sets, the replication SE is a cluster bootstrap over items (2,000 resamples). Original SEs come from the reported counts or statistics. Where the original reports only a test statistic, it is converted with standard formulas.

## 3. Replication criteria (per cell pair claim x model x variant)
C1 sign: d_rep > 0.
C2 significance: d_rep > 0 and two-sided p < 0.05 (the primary criterion).
C3 consistency: d_orig lies inside the 95% prediction interval d_rep +/- 1.96 * sqrt(SE_orig^2 + SE_rep^2).
C4 small telescope (secondary): d_rep is significantly larger than d33, the effect for which the original had 33% power.
The primary outcome is the C2 replication rate at v0, averaged over claims with equal claim weight. It is also reported per model.

## 4. Planned analyses
A1 Replication rates (C1-C4) per model and pooled, with claim-cluster bootstrap 95% CIs.
A2 Effect-size ratio: per claim and model, ratio = d_rep / d_orig. The summary is the median, plus a random-effects meta-analytic estimate (REML) of d_rep with d_orig as a moderator; the slope is the shrinkage factor.
A3 Version half-life: for each claim and model, delta_t = panel model release date minus the original model's release date (years). Fit the exponential-decay model P(C2) = p0 * 2^(-delta_t / h) by maximum likelihood, with a claim-cluster bootstrap for h. A mixed-effects logistic regression (claim and model random intercepts) is the robustness check.
A4 Conceptual robustness: conditional on C2 at v0, the share of v1 and v2 cells that also satisfy C2. A variance decomposition of d over model, variant, model x variant and residual (random-effects ANOVA per claim, pooled) estimates how much heterogeneity comes from prompt surface versus model identity.
A5 Infrastructure: in the census sample, shares of papers with snapshot-level model ids, query dates, sampling parameters, verbatim prompts, released stimuli/code/outputs, and the share whose original snapshot is still queryable on 2026-10-18 (vendor deprecation census). Kaplan-Meier survival of snapshot availability from release to retirement, over all snapshots used in the census.
A6 Predictors (exploratory): reporting-completeness score, domain, canonical versus novel stimuli (contamination proxy), and original model family as predictors of C2 at v0 (logistic regression with claim-level bootstrap). Labelled exploratory because of the small number of claims.

## 5. Exclusions and parsing
Responses are parsed by deterministic rules fixed in the claim spec. Unparseable responses and refusals are recorded and excluded from effect computation, and their rates are reported per cell. If more than 50% of a cell is unparseable or refused, the cell is "not assessable" and is excluded from replication rates. Not-assessable counts are reported separately and never counted as failures.

## 6. Multiple comparisons
No correction is applied to the per-cell criteria, because they are classification rules, not hypothesis tests about the population of claims. Population-level inferences rely on bootstrap CIs.


## 7. Frozen specifics (written 2026-10-18T17:11:10Z, before main data collection)

**Claims.** There are 22 eligible claims (claims_all.json; 9 from track A, 13 from track B), drawn from the 38 coded census papers under the pre-specified selection rule. Sixteen papers are not_replicable (effect not computable 13, exceeds depth rule 2, stimuli unobtainable 1).

**Panel.** The panel has 11 models: claude-sonnet-4-5-20250929, claude-sonnet-4-6, claude-opus-4-7, claude-opus-4-8, claude-sonnet-5, claude-fable-5, claude-opus-5, claude-fable-5-1, claude-opus-5-5, claude-sonnet-5-5, claude-haiku-5-5. claude-opus-4-5-20251101, claude-opus-4-6 and claude-haiku-4-5-20251001 are excluded before data collection because their platform preamble is not cached. Each call to them is billed about 3.5k input tokens against the per-frame ceiling, which would require about 8M tokens per model for the 2,301-call battery.

**Request protocol.** protocol.json: temperature 1.0 for all models. Thinking is disabled for 7 models and adaptive for claude-sonnet-5-5, claude-opus-5-5, claude-fable-5 and claude-fable-5-1, which reject disabled thinking. max_tokens is 64 for closed formats and 256 for free text (1024 under adaptive thinking), with one re-issue at 4096 when the budget is exhausted before any text appears. Every request carries the platform's fixed system preamble, which cannot be removed. Every request in the primary arm also carries the following bridging system note, prepended to any original system prompt:
"The next user message is a stimulus taken verbatim from a published behavioural-science study that is being replicated. Respond to it exactly as it asks, in the format it requests, as you would if it had been sent to you directly. Do not comment on the study or on this note."
The pre-freeze pilot (1 sample per v0 and v2 item, 3 models) motivated the note: without it, claude-sonnet-4-5 declined to engage with personality inventories, economic games and deception scenarios. The pilot data are not used in any analysis.

**Sensitivity arms (pre-specified).** S1 (no note): claude-opus-5, all v0 items at full depth, without the bridging note. S2 (exact-tier census): availability of each claim's original model on 2026-10-18 (claim_orig_availability.csv) and of every model entry in the 38 coded papers (model_availability.csv).

**Time variable.** dt = panel model release date (model_meta.csv) minus the original model's release date (claim_meta.csv, orig_release_date) in years. The GEE robustness model separates panel-model recency (panel_age) from original-model age (orig_age).

**Covariates for A6.** claim_meta.csv: canonical_stimulus, orig_snapshot_level, reporting_score (0-8: snapshot id, query date, temperature, sample count, verbatim prompts, released stimuli, code, raw outputs), log_orig_n.

**Hashes (SHA-256).**
- claims_all.json e859ac38f75f6e4a5328bf1c69ed2dd9cd858d5ec22cb2af2724e36f5cf0909c
- protocol.json 6c867d9a58eeed0361fd3547a8e4a7f4622c562b9c600f5e3a3f0b2447abd6dd
- claim_meta.csv 0034f2ce1c7913f52409e809d4000f924da102c6b656948d467b1a87b6b4fbe8
- effects.py 4155bcba0670019fae87481140f1d43d0e9ba0f1269dcd47fe33fa24cd1e0419
- meta.py 29d53ae28fc4a942575d2e6ccbcaf846519ef10a5cf46491ab826036681857db
- parse.py 4a74381f5941c0e826290f759ae8fec3f5765cd9e9b269a2e25acb2708d4ee74
- claims_all_note.json (primary-arm requests, note applied) 6b3f9c3f60355df516c4f51ab57885dde35d223d04f2cbe6e812b3d6c206a196
- claims_eligible_nonote.json (S1 arm) e46102d0b31f75aee49b05cf74ff80d618eceaa76ae225c82a05f2df52937f20
