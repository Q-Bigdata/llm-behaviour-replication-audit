# Replication Audit of Behavioural Findings About Large Language Models

Code, preregistration documents, stimulus specifications, redacted model responses, scoring adjudications, and derived tables for *A replication audit of behavioural findings about large language models*.

## Requirements

Python 3.11+ with the packages listed in `requirements.txt`:

```bash
pip install -r requirements.txt
```

## Verification and Reproduction

Run all commands from the repository root:

1. **Re-score all primary and cross-provider responses and verify headline numbers (44 checks):**

```bash
python code/analysis_v2/verify_v2.py
```

2. **Regenerate all 10 manuscript and Extended Data figures (Figs. 1–5 and Extended Data Figs. 1–5) into `outputs/`:**

```bash
python code/analysis_v2/reproduce_figures.py
```

3. **Optional re-sampling (requires provider API credentials via environment variables; not required for offline reproduction):**
   - `code/sampling/sampler_xp.py`: direct API sampler for the cross-provider panel (`OPENAI_API_KEY`, `GEMINI_API_KEY`).
   - `code/sampling/sampler_rep.py`: sampler used for the primary research-client panel.

## Repository Layout

- `code/analysis_v2/`: scoring (`effects_v2.py`, `pipeline_v2.py`), meta-analysis and discordance (`meta_v2.py`), cross-provider analysis (`xprov_analysis.py`, `xprov_figure.py`), figure reproduction (`reproduce_figures.py`), and end-to-end verification (`verify_v2.py`).
- `code/analysis_frozen/`: frozen pre-collection versions of `effects.py` and `meta.py` matching the SHA-256 digests in `preregistration/analysis_plan_frozen.md`.
- `code/sampling/`: request samplers, response parser, and specification validator.
- `preregistration/`: frozen analysis plan, Amendment 1, and Amendment 2 with SHA-256 digests (preserved verbatim for hash integrity).
- `data/frame_and_census/`: OpenAlex query log, screening decisions and audit, census coding, and model availability/deprecation records.
- `data/claims/`: claim specifications, request protocol, bridging note, selection logs, and pilot/smoke-test logs.
- `data/responses_analysed/`, `data/responses_unanalysed/`, `data/responses_xprov/`: redacted raw responses and attempt archive.
- `data/scoring/`: written-codebook adjudication labels and standardized claim labels.
- `data/results_v2/`: derived cell tables, sensitivity tables, and summary JSON files used for the manuscript and figures.

## Data Notes and Licences

- Generated contact details (emails, telephone numbers, profile URLs, and handles) in the resume task (A03) are redacted; re-scoring from the redacted files produces identical estimates.
- Verbatim item texts for the BFI-2 Agreeableness scale (B20, licensed for non-commercial research) are omitted from `data/claims/claims_all.json`, `data/claims/claims_all_note.json`, and `data/claims/claims_eligible_nonote.json` and replaced by source references (`Soto & John 2017` / OSF `2k458`); all scoring keys and parsing metadata remain intact. Consequently, the SHA-256 digests of those three released redacted JSON files differ from the pre-redaction digests recorded in `preregistration/analysis_plan_frozen.md` (all five remaining hashed inputs match their frozen digests after LF line-ending normalization).
- `preregistration/amendment2_cross_provider.md` is preserved verbatim to maintain SHA-256 integrity with `preregistration/amendment2_sha256.txt`; its opening reference to earlier rounds of review refers to internal pre-submission evaluations rather than journal peer review.
- Copyrighted full texts of audited articles are not redistributed.
- Analysis code is released under the MIT License (`LICENSE`).
