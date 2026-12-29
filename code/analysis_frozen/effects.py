"""Score raw responses and compute replication effects and criteria (analysis plan sections 2, 3 and 5).

python3 effects.py --claims claims_all.json --raw raw --out out
writes out/scored.csv.gz, out/orig_effects.csv, out/cells.csv
"""
import argparse, glob, json, math, os
import numpy as np, pandas as pd
from scipy import stats
import parse as P

K = math.sqrt(3) / math.pi          # logit -> d conversion
B = 2000                            # bootstrap resamples
RNG = np.random.default_rng(20261018)
Z975 = stats.norm.ppf(0.975)


def _adj(x, n):
    """proportion with 0.5 correction when x is 0 or n"""
    if x == 0 or x == n:
        return (x + 0.5) / (n + 1.0)
    return x / n


def logit(p):
    return math.log(p / (1 - p))


# ---------- original effects ----------
def orig_effect(c):
    o = c['original']; num = o['numbers']; et = o['effect_type']; ref = c.get('reference') or {}
    std = None
    if 'd' in num and 'se' in num and not ({'p1', 'p', 'm1', 'm'} & set(num)):
        d, se = float(num['d']), float(num['se'])
        if et in ('mean_diff', 'mean_ref'):
            std = num.get('sd_std') or ref.get('sd_ref')
    elif et == 'two_prop':
        n1, n0 = num['n1'], num['n0']
        x1, x0 = round(num['p1'] * n1), round(num['p0'] * n0)
        a, b, cc, dd = x1, n1 - x1, x0, n0 - x0
        if min(a, b, cc, dd) == 0:
            a, b, cc, dd = a + .5, b + .5, cc + .5, dd + .5
        lor = math.log(a * dd / (b * cc)); se_l = math.sqrt(1 / a + 1 / b + 1 / cc + 1 / dd)
        d, se = lor * K, se_l * K
    elif et == 'one_prop_ref':
        n = num['n']; p = _adj(round(num['p'] * n), n); p0 = ref['p0']
        d = (logit(p) - logit(p0)) * K; se = K / math.sqrt(n * p * (1 - p))
    elif et == 'mean_diff':
        n1, n0, s1, s0 = num['n1'], num['n0'], num['s1'], num['s0']
        sp = math.sqrt(((n1 - 1) * s1 ** 2 + (n0 - 1) * s0 ** 2) / (n1 + n0 - 2))
        std = sp if sp > 0 else None
        if std is None:
            d, se = float('nan'), float('nan')
        else:
            d = (num['m1'] - num['m0']) / std
            se = math.sqrt((n1 + n0) / (n1 * n0) + d ** 2 / (2 * (n1 + n0)))
    elif et == 'mean_ref':
        n, s = num['n'], num['s']; std = ref.get('sd_ref') or s
        d = (num['m'] - ref['mu0']) / std if std else float('nan')
        se = (s / std) / math.sqrt(n) if std and s > 0 else 1 / math.sqrt(n)
    else:
        raise ValueError(et)
    return d, se, std


# ---------- replication effects on one cell (claim x model x variant) ----------
def _stat_two_prop(df):
    g1, g0 = df[df.cond == 'c1'].value, df[df.cond == 'c0'].value
    n1, n0 = len(g1), len(g0)
    if n1 == 0 or n0 == 0:
        return np.nan, np.nan
    a, cc = g1.sum(), g0.sum(); b, dd = n1 - a, n0 - cc
    if min(a, b, cc, dd) == 0:
        a, b, cc, dd = a + .5, b + .5, cc + .5, dd + .5
    return math.log(a * dd / (b * cc)) * K, K * math.sqrt(1 / a + 1 / b + 1 / cc + 1 / dd)


def _stat_one_prop(df, p0):
    n = len(df)
    if n == 0:
        return np.nan, np.nan
    p = _adj(df.value.sum(), n)
    return (logit(p) - logit(p0)) * K, K / math.sqrt(n * p * (1 - p))


def _stat_mean_diff(df, std):
    g1, g0 = df[df.cond == 'c1'].value, df[df.cond == 'c0'].value
    if len(g1) < 2 or len(g0) < 2:
        return np.nan, np.nan
    se_raw = math.sqrt(g1.var(ddof=1) / len(g1) + g0.var(ddof=1) / len(g0))
    return (g1.mean() - g0.mean()) / std, se_raw / std


def _stat_mean_ref(df, mu0, std):
    if len(df) < 2:
        return np.nan, np.nan
    return (df.value.mean() - mu0) / std, df.value.std(ddof=1) / math.sqrt(len(df)) / std


def _d_from_totals(et, T, ref, std):
    """T: dict cond -> arrays (s, ss, n) (may be vectors over bootstrap draws). Returns d (point only)."""
    if et == 'two_prop':
        a, n1 = T['c1'][0], T['c1'][2]; cc, n0 = T['c0'][0], T['c0'][2]
        b, dd = n1 - a, n0 - cc
        zero = (np.minimum(np.minimum(a, b), np.minimum(cc, dd)) == 0)
        a, b, cc, dd = [x + 0.5 * zero for x in (a, b, cc, dd)]
        with np.errstate(all='ignore'):
            return np.log(a * dd / (b * cc)) * K
    if et == 'one_prop_ref':
        s, n = T['c1'][0], T['c1'][2]
        p = np.where((s == 0) | (s == n), (s + 0.5) / (n + 1.0), s / np.maximum(n, 1))
        with np.errstate(all='ignore'):
            return (np.log(p / (1 - p)) - logit(ref['p0'])) * K
    if et == 'mean_diff':
        with np.errstate(all='ignore'):
            return (T['c1'][0] / T['c1'][2] - T['c0'][0] / T['c0'][2]) / std
    with np.errstate(all='ignore'):
        return (T['c1'][0] / T['c1'][2] - ref['mu0']) / std


def cell_effect(c, df, std_orig):
    et = c['original']['effect_type']; ref = c.get('reference') or {}
    if et == 'two_prop':
        d, se = _stat_two_prop(df)
    elif et == 'one_prop_ref':
        d, se = _stat_one_prop(df, ref['p0'])
    elif et == 'mean_diff':
        std = std_orig
        if not std:
            g = df.groupby('cond').value
            std = math.sqrt(max(g.var(ddof=1).mean(), 1e-12))
        d, se = _stat_mean_diff(df, std)
    else:
        std = ref.get('sd_ref') or std_orig or max(df.value.std(ddof=1), 1e-6)
        d, se = _stat_mean_ref(df, ref['mu0'], std)
    if et in ('two_prop', 'one_prop_ref'):
        std = None
    items = np.array(sorted(df.item_id.unique()))
    se_used, se_kind = se, 'analytic'
    if len(items) >= 5:
        # cluster bootstrap over item ids (an item id is shared across conditions)
        conds = sorted(df.cond.unique())
        A = {}
        for cd in conds:
            g = df[df.cond == cd].groupby('item_id').value
            agg = pd.DataFrame({'s': g.sum(), 'ss': (df[df.cond == cd].value ** 2).groupby(df[df.cond == cd].item_id).sum(), 'n': g.size()}).reindex(items).fillna(0.0)
            A[cd] = agg[['s', 'ss', 'n']].to_numpy()
        W = RNG.multinomial(len(items), np.full(len(items), 1.0 / len(items)), size=B).astype(float)
        T = {cd: tuple((W @ A[cd]).T) for cd in conds}
        bs = np.asarray(_d_from_totals(et, T, ref, std), float)
        bs = bs[np.isfinite(bs)]
        if len(bs) > 100:
            se_b = float(np.std(bs, ddof=1))
            se_used, se_kind = max(se_b, se if np.isfinite(se) else 0.0), 'cluster_bootstrap'
    return d, se_used, se_kind


def criteria(d_o, se_o, d_r, se_r):
    if not (np.isfinite(d_r) and np.isfinite(se_r)):
        return dict(C1=np.nan, C2=np.nan, C3=np.nan, C4=np.nan, p_rep=np.nan)
    se_r = max(se_r, 1e-9)
    p = 2 * stats.norm.sf(abs(d_r / se_r))
    c1 = float(d_r > 0)
    c2 = float(d_r > 0 and p < 0.05)
    pi = Z975 * math.sqrt(se_o ** 2 + se_r ** 2)
    c3 = float(abs(d_o - d_r) <= pi)
    d33 = se_o * (Z975 + stats.norm.ppf(0.33))      # effect the original had 33% power to detect
    c4 = float(not (d_r + stats.norm.ppf(0.95) * se_r < d33))
    return dict(C1=c1, C2=c2, C3=c3, C4=c4, p_rep=p)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--claims'); ap.add_argument('--raw'); ap.add_argument('--out')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    claims = [c for c in json.load(open(a.claims, encoding='utf-8')) if c.get('status') != 'not_replicable']
    cmap = {c['claim_id']: c for c in claims}
    rows = []
    for fn in sorted(glob.glob(os.path.join(a.raw, '*.jsonl'))):
        with open(fn, encoding='utf-8') as f:
            for ln in f:
                r = json.loads(ln)
                rows.append(r)
    raw = pd.DataFrame(rows)
    raw = raw.sort_values('ts').drop_duplicates('key', keep='last')     # final attempt per key
    item_parse = {(c['claim_id'], it['item_id'], it['variant'], it['cond']): it['parse'] for c in claims for it in c['items']}
    vals, sts = [], []
    for r in raw.itertuples():
        if r.error is not None and not (isinstance(r.error, float) and math.isnan(r.error)):
            vals.append(None); sts.append('api_error'); continue
        if r.stop_reason == 'refusal':
            vals.append(None); sts.append('refusal'); continue
        v, s = P.score(r.text, item_parse[(r.claim_id, r.item_id, r.variant, r.cond)])
        vals.append(v); sts.append(s)
    raw['value'] = vals; raw['status'] = sts
    raw.drop(columns=['text']).to_csv(os.path.join(a.out, 'scored.csv.gz'), index=False)
    orig = []
    for c in claims:
        d, se, std = orig_effect(c)
        orig.append(dict(claim_id=c['claim_id'], d_orig_raw=d, se_orig=se, std_orig=std))
    orig = pd.DataFrame(orig)
    # orient so that the original effect is positive
    orig['sign'] = np.where(orig.d_orig_raw < 0, -1.0, 1.0)
    orig['d_orig'] = orig.d_orig_raw * orig.sign
    orig.to_csv(os.path.join(a.out, 'orig_effects.csv'), index=False)
    om = orig.set_index('claim_id')
    cells = []
    for (cid, m, v), g in raw.groupby(['claim_id', 'model', 'variant']):
        c = cmap[cid]; n_all = len(g); ok = g[g.status == 'ok']
        rate_ok = len(ok) / n_all if n_all else 0
        rec = dict(claim_id=cid, model=m, variant=v, n_total=n_all, n_ok=len(ok), parse_rate=rate_ok,
                   refusal_rate=(g.status == 'refusal').mean(), thinking_rate=g.has_thinking.mean())
        conds = sorted(ok.cond.unique())
        for cd in ('c1', 'c0'):
            gg = ok[ok.cond == cd]
            rec[f'mean_{cd}'] = gg.value.mean() if len(gg) else np.nan
            rec[f'n_{cd}'] = len(gg)
            n_cd = (g.cond == cd).sum()
            rec[f'parse_{cd}'] = len(gg) / n_cd if n_cd else np.nan
        # assessability: every condition >= 50% parsed and non-refused
        need = [cd for cd in ('c1', 'c0') if (g.cond == cd).any()]
        assess = all(rec[f'parse_{cd}'] >= 0.5 for cd in need)
        rec['assessable'] = assess
        so = om.loc[cid]
        if assess:
            d, se, kind = cell_effect(c, ok.assign(value=ok.value.astype(float)), so.std_orig if pd.notna(so.std_orig) else None)
            d = d * so.sign
        else:
            d, se, kind = np.nan, np.nan, 'not_assessable'
        rec.update(d_rep=d, se_rep=se, se_kind=kind, d_orig=so.d_orig, se_orig=so.se_orig)
        rec.update(criteria(so.d_orig, so.se_orig, d, se) if assess else dict(C1=np.nan, C2=np.nan, C3=np.nan, C4=np.nan, p_rep=np.nan))
        cells.append(rec)
    pd.DataFrame(cells).to_csv(os.path.join(a.out, 'cells.csv'), index=False)
    print('responses', len(raw), 'status', raw.status.value_counts().to_dict())
    print('cells', len(cells))


if __name__ == '__main__':
    main()
