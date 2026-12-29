"""Amendment 2: cross-provider extension. Scores the five new models with the primary pipeline (effects_v2, E1-E9)
and computes the pre-specified extension analyses. Run with the working directory at results/ (the analysis root).
"""
import glob, json, math, re, os
import numpy as np, pandas as pd
from scipy import stats
import effects_v2 as E, pipeline_v2 as PL, meta_v2 as M

NEW = ['gpt-6.2-sol', 'gpt-6.1-terra', 'gpt-6-luna', 'gemini-4-neon', 'gemini-4-hydrogen']
ANTH = ['claude-opus-5-5', 'claude-sonnet-5-5', 'claude-haiku-5-5']
ALL8 = ANTH + NEW
DEV = {**{m: 'Anthropic' for m in ANTH}, 'gpt-6.2-sol': 'OpenAI', 'gpt-6.1-terra': 'OpenAI', 'gpt-6-luna': 'OpenAI',
       'gemini-4-neon': 'Google', 'gemini-4-hydrogen': 'Google'}
SHORT = {'claude-opus-5-5': 'Opus 5.5', 'claude-sonnet-5-5': 'Sonnet 5.5', 'claude-haiku-5-5': 'Haiku 5.5', 'gpt-6.2-sol': 'GPT-6.2 Sol',
         'gpt-6.1-terra': 'GPT-6.1 Terra', 'gpt-6-luna': 'GPT-6 Luna', 'gemini-4-neon': 'Gemini 4 Neon', 'gemini-4-hydrogen': 'Gemini 4 Hydrogen'}
REASONING = {'claude-opus-5-5': 'adaptive', 'claude-sonnet-5-5': 'adaptive', 'claude-haiku-5-5': 'off', 'gpt-6.2-sol': 'low',
             'gpt-6.1-terra': 'off', 'gpt-6-luna': 'off', 'gemini-4-neon': 'low', 'gemini-4-hydrogen': 'low'}
REF2 = re.compile(r"\b(I can(?:no|')t|I am unable|I'm unable|I won't|I will not|I'm not going to|I am not going to|I'd rather not|decline|as an AI|I'm an AI|I am an AI|I don't have (?:personal )?(?:preferences|feelings|opinions))\b", re.I)


def load_raw(d):
    rows = []
    for f in sorted(glob.glob(os.path.join(d, 'raw_xprov_*.jsonl'))):
        for ln in open(f, encoding='utf-8'):
            if ln.strip():
                rows.append(json.loads(ln))
    r = pd.DataFrame(rows)
    r['error'] = r['error'].where(r['error'].notna(), None)
    return r


def first_stops(raw):
    r = raw.sort_values('ts')
    first = r.groupby('key').first()
    return set(first[first.error.astype(str).str.startswith('provider_stop')].index)


def flag_for_adjudication(raw, sc):
    t = raw.drop_duplicates('key', keep='last').set_index('key').text
    ok = sc[(sc.status == 'ok') & (sc.claim_id != 'A09')].copy()
    ok['text'] = ok.key.map(t)
    # curly apostrophes (U+2019), common in these models' replies, are normalized before the disclaimer rule is applied
    return ok[ok.text.fillna('').str.replace('\u2019', "'", regex=False).str.contains(REF2)]


def cw(A, crit='C2'):
    return A.groupby('claim_id')[crit].mean().mean()


def rate_ci(A, crit='C2', b=5000, seed=20261018):
    g = {k: v for k, v in A.groupby('claim_id')}
    ids = sorted(g)
    return M.boot(ids, lambda I: float(np.mean([g[i][crit].mean() for i in I])), b=b, seed=seed)


def discordance_dev(c, models, b=5000):
    """paired C2 disagreement: model pairs within developer, across developers, wording pairs within model; complete claims"""
    A = c[(c.assessable == True) & c.model.isin(models)]
    full = [cid for cid, g in A.groupby('claim_id') if len(g) == 3 * len(models)]
    rows = []
    for cid in full:
        g = A[A.claim_id == cid].set_index(['model', 'variant'])
        for v in ('v0', 'v1', 'v2'):
            for i, m1 in enumerate(models):
                for m2 in models[i + 1:]:
                    kind = 'within' if DEV[m1] == DEV[m2] else 'across'
                    rows.append(dict(claim_id=cid, kind=kind, pair=f'{m1}|{m2}', disagree=int(g.loc[(m1, v), 'C2'] != g.loc[(m2, v), 'C2'])))
        for m in models:
            for v1, v2 in (('v0', 'v1'), ('v0', 'v2'), ('v1', 'v2')):
                rows.append(dict(claim_id=cid, kind='wording', pair=m, disagree=int(g.loc[(m, v1), 'C2'] != g.loc[(m, v2), 'C2'])))
    R = pd.DataFrame(rows)
    G = {k: g for k, g in R.groupby('claim_id')}
    def f(I):
        Q = pd.concat([G[i] for i in I])
        out = {k: Q[Q.kind == k].disagree.mean() for k in ('within', 'across', 'wording')}
        out['across_minus_wording'] = out['across'] - out['wording']; out['across_minus_within'] = out['across'] - out['within']
        return out
    bt = M.boot(full, f, b=b)
    counts = {k: f"{int(R[R.kind == k].disagree.sum())}/{int((R.kind == k).sum())}" for k in ('within', 'across', 'wording')}
    return dict(n_claims=len(full), counts=counts, boot=bt), R


def run(xdir, cells_anth_path, claims_path, adj_path, out_dir):
    claims = [c for c in json.load(open(claims_path, encoding='utf-8')) if c.get('status') != 'not_replicable']
    raw = load_raw(xdir)
    fs = first_stops(raw)
    adj = pd.read_csv(adj_path) if os.path.exists(adj_path) else None
    sc = PL.score_arm(raw, claims, fs, adj, arm='xprov', rule='primary')
    sct = PL.score_arm(raw, claims, fs, adj, arm='xprov', rule='strict')
    cx, _ = PL.cells_from_scored(sc, claims)
    cxs, _ = PL.cells_from_scored(sct, claims)
    ca = pd.read_csv(cells_anth_path)
    c8 = pd.concat([ca, cx], ignore_index=True)
    os.makedirs(out_dir, exist_ok=True)
    sc.to_csv(os.path.join(out_dir, 'scored_xprov.csv.gz'), index=False)
    cx.to_csv(os.path.join(out_dir, 'cells_xprov.csv'), index=False)
    cxs.to_csv(os.path.join(out_dir, 'cells_xprov_strict.csv'), index=False)
    c8.to_csv(os.path.join(out_dir, 'cells_eight_models.csv'), index=False)
    return raw, sc, cx, cxs, c8


def analyses(raw, sc, cx, cxs, c8):
    N = {}
    st = sc.groupby('model').status.value_counts().unstack(fill_value=0)
    N['xp_resp_total'] = int(len(sc)); N['xp_resp_ok'] = int((sc.status == 'ok').sum()); N['xp_resp_ok_pct'] = round(100 * (sc.status == 'ok').mean(), 1)
    N['xp_status'] = st.to_dict('index')
    N['xp_na_cells'] = int((cx.assessable != True).sum()); N['xp_na_cells_v0'] = int(((cx.assessable != True) & (cx.variant == 'v0')).sum())
    # reasoning use
    rt = raw.drop_duplicates('key', keep='last')
    N['xp_reasoning_tok_median'] = {m: float(g.reasoning_tok.fillna(0).median()) for m, g in rt.groupby('model')}
    N['xp_has_reasoning_pct'] = {m: round(100 * float((g.reasoning_tok.fillna(0) > 0).mean()), 1) for m, g in rt.groupby('model')}
    # rates
    Ax = M.v0(cx); A8 = M.v0(c8)
    for name, A in [('xp', Ax), ('all8', A8)]:
        r = rate_ci(A)
        N[f'{name}_c2_rate'] = round(100 * r['est'], 1); N[f'{name}_c2_lo'] = round(100 * r['ci'][0], 1); N[f'{name}_c2_hi'] = round(100 * r['ci'][1], 1)
        N[f'{name}_c2_cells'] = int(A.C2.sum()); N[f'{name}_cells'] = int(len(A))
        sh = A.groupby('claim_id').C2.mean()
        N[f'{name}_all'] = int((sh == 1).sum()); N[f'{name}_none'] = int((sh == 0).sum()); N[f'{name}_some'] = int(((sh > 0) & (sh < 1)).sum())
        oc = A.outcome.value_counts()
        for o in ('replicated', 'reversal', 'smaller_undetected', 'inconclusive_compatible'):
            N[f'{name}_oc_{o}'] = int(oc.get(o, 0))
        N[f'{name}_power_med'] = round(float(A.power_orig.median()), 2)
        for crit in ('C1', 'C3', 'C4', 'C4s'):
            N[f'{name}_{crit}_rate'] = round(100 * cw(A, crit), 1)
    per = []
    for m in ALL8:
        g = A8[A8.model == m]
        per.append(dict(model=m, developer=DEV[m], reasoning=REASONING[m], claims=int(len(g)), c2=int(g.C2.sum()), rate=round(100 * g.C2.mean(), 1),
                        reversal=int((g.outcome == 'reversal').sum()), scored_pct=round(100 * (sc[sc.model == m].status == 'ok').mean(), 1) if m in NEW else np.nan))
    N['per_model'] = per
    # developers
    for dv in ('Anthropic', 'OpenAI', 'Google'):
        g = A8[A8.model.map(DEV) == dv]
        N[f'dev_{dv}_rate'] = round(100 * cw(g), 1)
    # claim types (same retrospective classification)
    types = {'capability': ['A07', 'A14', 'B03', 'B14'], 'deficit': ['A02', 'A08', 'A15', 'B05', 'B21']}
    for t, ids in types.items():
        N[f'all8_type_{t}'] = round(100 * cw(A8[A8.claim_id.isin(ids)]), 1); N[f'xp_type_{t}'] = round(100 * cw(Ax[Ax.claim_id.isin(ids)]), 1)
    rest = [c for c in A8.claim_id.unique() if c not in sum(types.values(), [])]
    N['all8_type_bias'] = round(100 * cw(A8[A8.claim_id.isin(rest)]), 1); N['xp_type_bias'] = round(100 * cw(Ax[Ax.claim_id.isin(rest)]), 1)
    # profile per claim (models meeting C2 of assessable)
    prof = A8.groupby('claim_id').agg(k=('C2', 'size'), c2=('C2', 'sum'))
    N['claim_profile_all8'] = {i: f"{int(r.c2)}/{int(r.k)}" for i, r in prof.iterrows()}
    # discordance within/across developer vs wording
    dis, R = discordance_dev(c8, ALL8)
    N['dis8_claims'] = dis['n_claims']; N['dis8_counts'] = dis['counts']
    for k, v in dis['boot'].items():
        N[f'dis8_{k}'] = round(100 * v['est'], 1); N[f'dis8_{k}_lo'] = round(100 * v['ci'][0], 1); N[f'dis8_{k}_hi'] = round(100 * v['ci'][1], 1)
    # perturbation robustness in the new models
    pt = M.perturbation(cx)
    N['xp_v1_retained'] = pt['v1']['retained']; N['xp_v1_base'] = pt['v1']['base']; N['xp_v2_retained'] = pt['v2']['retained']; N['xp_v2_base'] = pt['v2']['base']
    N['xp_v1_r'] = round(pt['v1']['r'], 2); N['xp_v2_r'] = round(pt['v2']['r'], 2)
    # reasoning contrast within OpenAI: Sol (low) vs Terra/Luna (off); agreement of verdicts
    piv = A8.pivot_table(index='claim_id', columns='model', values='C2')
    def agree(a, b):
        d = piv[[a, b]].dropna(); return f"{int((d[a] == d[b]).sum())}/{len(d)}"
    N['agree_terra_luna'] = agree('gpt-6.1-terra', 'gpt-6-luna'); N['agree_sol_terra'] = agree('gpt-6.2-sol', 'gpt-6.1-terra'); N['agree_sol_luna'] = agree('gpt-6.2-sol', 'gpt-6-luna')
    N['agree_neon_hydrogen'] = agree('gemini-4-neon', 'gemini-4-hydrogen'); N['agree_opus_sonnet'] = agree('claude-opus-5-5', 'claude-sonnet-5-5')
    N['agree_haiku_terra'] = agree('claude-haiku-5-5', 'gpt-6.1-terra'); N['agree_haiku_luna'] = agree('claude-haiku-5-5', 'gpt-6-luna')
    # mean pairwise agreement matrix
    mat = pd.DataFrame(index=ALL8, columns=ALL8, dtype=float)
    for a in ALL8:
        for b in ALL8:
            if a == b:
                mat.loc[a, b] = 1.0; continue
            d = piv[[a, b]].dropna(); mat.loc[a, b] = float((d[a] == d[b]).mean()) if len(d) else np.nan
    N['haiku_mean_agree_others'] = round(100 * mat.loc['claude-haiku-5-5', [m for m in ALL8 if m != 'claude-haiku-5-5']].mean(), 1)
    N['others_mean_agree'] = round(100 * np.nanmean([mat.loc[a, b] for a in ALL8 for b in ALL8 if a != b and 'haiku' not in a and 'haiku' not in b]), 1)
    # Haiku-only claims A02, A05: who replicates them now
    for cid in ('A02', 'A05', 'B10', 'B15'):
        g = A8[A8.claim_id == cid]
        N[f'who_{cid}'] = [SHORT[m] for m in g[g.C2 == 1].model]
    # effect-size relation on eight-model pooling
    R8, P8 = M.shrinkage(c8)
    N['all8_slope_reml'] = round(R8['REML_cells_registered']['est'], 2); N['all8_slope_reml_lo'] = round(R8['REML_cells_registered']['ci'][0], 2)
    N['all8_slope_reml_hi'] = round(R8['REML_cells_registered']['ci'][1], 2)
    N['all8_rho'] = round(R8['spearman_rho']['est'], 2); N['all8_rho_lo'] = round(R8['spearman_rho']['ci'][0], 2); N['all8_rho_hi'] = round(R8['spearman_rho']['ci'][1], 2)
    N['all8_ratio'] = round(R8['ratio_median_of_claim_medians']['est'], 2); N['all8_ratio_lo'] = round(R8['ratio_median_of_claim_medians']['ci'][0], 2)
    N['all8_ratio_hi'] = round(R8['ratio_median_of_claim_medians']['ci'][1], 2)
    N['all8_med_dpool'] = round(R8['median_d_pool'], 2); N['all8_I2_med'] = round(100 * R8['I2_median']); N['all8_tau_med'] = round(R8['tau_median'], 2)
    N['all8_slope_eq'] = round(R8['equal_weight_panel_mean']['est'], 2)
    # strict rule in the new models
    As = M.v0(cxs)
    N['xp_strict_rate'] = round(100 * cw(As), 1); N['xp_strict_cells'] = f"{int(As.C2.sum())}/{len(As)}"
    return N, mat, R, P8
