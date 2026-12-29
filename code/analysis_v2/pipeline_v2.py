"""Scoring driver: raw responses -> scored responses -> cell-level estimates.

score_arm(raw, claims, first_stop_keys, adj, rule) with rule in {'primary', 'strict'}.
'primary' is the main analysis; 'strict' additionally drops every reply that is not
strictly conforming (sensitivity). The frozen analysis is reproduced by the frozen effects.py.
"""
import json, math
import numpy as np, pandas as pd
import effects_v2 as E


def dedupe(raw, arm):
    r = raw[raw.arm.fillna('primary') == arm].copy()
    r = r[~r['error'].astype(str).str.contains('usage limit', na=False)]
    r['_ok'] = r['error'].isna()
    return r.sort_values(['_ok', 'ts']).drop_duplicates('key', keep='last')


def score_arm(raw, claims, first_stop_keys, adj, arm='primary', rule='primary'):
    cmap = {c['claim_id']: c for c in claims if c.get('status') != 'not_replicable'}
    items = {(c['claim_id'], it['item_id'], it['variant'], it['cond']): it for c in cmap.values() for it in c['items']}
    adjd = dict(zip(adj.key, adj.decision)) if adj is not None else {}
    r = dedupe(raw, arm)
    out = []
    for x in r.itertuples():
        it = items[(x.claim_id, x.item_id, x.variant, x.cond)]
        rec = dict(key=x.key, model=x.model, claim_id=x.claim_id, item_id=x.item_id, variant=x.variant, cond=x.cond, k=x.k,
                   has_thinking=bool(x.has_thinking), ts=x.ts)
        err = x.error
        if (err is not None and not (isinstance(err, float) and math.isnan(err))) or x.key in first_stop_keys:
            rec.update(value=None, status='provider_stop', strict=False); out.append(rec); continue
        if x.stop_reason == 'refusal':
            rec.update(value=None, status='refusal', strict=False); out.append(rec); continue
        v, s, fl = E.score_v2(x.text, it['parse'], it, adjd.get(x.key))
        st = E.strict_conforming(x.text, it['parse'], it) if s == 'ok' else False
        if rule == 'strict' and s == 'ok' and not st:
            v, s = None, 'nonconforming'
        if s == 'ok' and x.claim_id == 'B02':                  # E4: share of the stake
            v = v / float(it['stake_X'])
        rec.update(value=v, status=s, strict=st, **fl)
        out.append(rec)
    return pd.DataFrame(out)


def cells_from_scored(sc, claims, seed=20261018):
    rng = np.random.default_rng(seed)
    cmap = {c['claim_id']: c for c in claims if c.get('status') != 'not_replicable'}
    orig = {}
    for cid, c in cmap.items():
        d, se, std = E.orig_effect_v2(c)
        orig[cid] = dict(sign=-1.0 if d < 0 else 1.0, d_orig=abs(d), se_orig=se, std_orig=std)
    rows = []
    for (cid, m, v), g in sc.groupby(['claim_id', 'model', 'variant']):
        c = cmap[cid]; o = orig[cid]
        its = {it['item_id']: it for it in c['items'] if it['variant'] == v}
        unit = {iid: E.match_unit(cid, it) for iid, it in its.items()}
        item_ref = {iid: it['human_mean'] for iid, it in its.items()} if cid == 'B07' else None
        ok = g[g.status == 'ok']
        rec = dict(claim_id=cid, model=m, variant=v, n_total=len(g), n_ok=len(ok), parse_rate=len(ok) / len(g),
                   n_refusal=int(g.status.isin(['refusal', 'non_answer']).sum()), n_stop=int((g.status == 'provider_stop').sum()),
                   n_unparseable=int(g.status.isin(['unparseable', 'nonconforming']).sum()),
                   thinking_rate=g.has_thinking.mean(), strict_rate=float(ok.strict.mean()) if len(ok) else np.nan)
        need = sorted(g.cond.unique())
        for cd in ('c1', 'c0'):
            n_cd = (g.cond == cd).sum(); k_cd = (ok.cond == cd).sum()
            rec[f'n_{cd}'] = int(k_cd); rec[f'N_{cd}'] = int(n_cd)
            rec[f'parse_{cd}'] = k_cd / n_cd if n_cd else np.nan
            rec[f'mean_{cd}'] = ok[ok.cond == cd].value.astype(float).mean() if k_cd else np.nan
        assess = all(rec[f'parse_{cd}'] >= 0.5 for cd in need)
        rec['assessable'] = assess
        if assess:
            d, se, kind = E.cell_effect_v2(c, ok.assign(value=ok.value.astype(float)), o['std_orig'], rng, unit, item_ref)
            d = d * o['sign']
            rec.update(d_rep=d, se_rep=se, se_kind=kind, d_orig=o['d_orig'], se_orig=o['se_orig'])
            rec.update(E.criteria_v2(o['d_orig'], o['se_orig'], d, se))
        else:
            rec.update(d_rep=np.nan, se_rep=np.nan, se_kind='not_assessable', d_orig=o['d_orig'], se_orig=o['se_orig'])
        rows.append(rec)
    return pd.DataFrame(rows), pd.DataFrame([dict(claim_id=k, **v) for k, v in orig.items()])
