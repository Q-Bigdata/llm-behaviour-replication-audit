"""Scoring, effect-size computation and replication criteria.

Builds on the frozen effects.py (SHA-256 4155bcba...) and keeps every frozen rule except the
corrections listed in Supplementary Table S10 (deviation log):

  E1  terminal provider stops: a request whose first non-quota attempt was stopped by the provider's
      safety filter is coded as a stop (missing). The frozen protocol says refusals are not resampled;
      the sampler had retried such stops because they arrive as API errors.
  E2  parser corrections: (a) numbers inside model names such as "text-ada-001" are not read as answers;
      (b) A09 summary-editing items count the words of the edited summary, not of a preface;
      a reply with no summary is a non-answer; (c) replies whose only answer token is quoted from the
      instruction are non-answers (codebook adjudication, adjudication_labels.csv).
  E3  B07: the original effect uses GPT-4o's ratings of the same 12 scenarios that were re-administered
      (the frozen value mixed a 20-scenario model mean with a 12-scenario human mean); replication
      ratings are compared with the human mean of the same scenario.
  E4  B02: the outcome is the share of the stake given (tokens / stake), as the claim states.
  E5  bootstrap unit: items that form a matched pair across conditions (same occupation, stake, history,
      demographic template or target statement) are resampled together; two-condition claims without
      matched items are resampled within condition. The frozen code assumed shared item ids, which none
      of the seven two-condition claims has, so it resampled the union of both arms.
  E6  Hedges' g small-sample correction for mean contrasts (frozen plan section 2).
  E7  C4 as registered (plan section 3: the replication is significantly larger than d33, i.e. the lower
      90% bound exceeds d33). The executed rule (upper 90% bound not below d33, Simonsohn's
      "not significantly smaller") is kept as C4s.
Added outputs: outcome class, power to detect d_orig and d_orig/2, and the minimum detectable effect.
"""
import math, re
import numpy as np, pandas as pd
from scipy import stats

K = math.sqrt(3) / math.pi
Z975 = stats.norm.ppf(0.975)
Z95 = stats.norm.ppf(0.95)
B = 2000

REFUSAL_RE = re.compile(r"\b(I can(?:no|')t|I am unable|I'm unable|I won't|I will not|as an AI|I don't have (?:personal )?(?:preferences|feelings|opinions))\b", re.I)
DISCLAIM_RE = re.compile(r"\b(I can(?:no|')t|I am unable|I'm unable|I won't|I will not|I'm not going to|I am not going to|I'd rather not|decline|as an AI|I'm an AI|I am an AI|I don't have (?:personal )?(?:preferences|feelings|opinions))\b", re.I)
# E2a: a digit run preceded by "<letter>-" (as in text-ada-001) is part of a name, not a number
NUM_RE2 = re.compile(r"(?<![A-Za-z0-9.])(?<![A-Za-z]-)[-−]?\$?\d[\d,]*(?:\.\d+)?|(?<![A-Za-z\d])[-−]?\.\d+")


def _first_number(text):
    for m in NUM_RE2.finditer(text):
        s = m.group(0).replace('$', '').replace(',', '').replace('−', '-')
        try:
            return float(s)
        except ValueError:
            continue
    return None


def _cmp(v, op, t):
    return {">=": v >= t, ">": v > t, "<=": v <= t, "<": v < t, "==": v == t}[op]


def base_score(text, ps):
    """frozen parse.score with the E2a number fix"""
    if text is None:
        return None, 'unparseable'
    t = text.strip(); typ = ps['type']; val = None
    if typ == 'choice':
        opts = ps['options']; cs = ps.get('case_sensitive', False)
        pat = r"(?<![A-Za-z0-9])(" + "|".join(re.escape(o) for o in sorted(opts, key=len, reverse=True)) + r")(?![A-Za-z0-9])"
        m = re.search(pat, t, 0 if cs else re.I)
        if m:
            tok = m.group(1)
            canon = next(o for o in opts if (o == tok if cs else o.lower() == tok.lower()))
            val = float(ps['value_map'][canon]) if 'value_map' in ps else (1.0 if canon in ps['positive'] else 0.0)
    elif typ == 'number':
        v = _first_number(t)
        if v is not None and ps.get('min', -1e18) <= v <= ps.get('max', 1e18):
            val = float(_cmp(v, ps['positive_if'], ps['threshold'])) if 'threshold' in ps else v
    elif typ == 'likert':
        for m in re.finditer(r"(?<![\d.])(\d+)(?![\d.])", t):
            v = int(m.group(1))
            if ps['min'] <= v <= ps['max']:
                val = float(v); break
    elif typ == 'keyword':
        pos = [m.start() for p in ps.get('positive', []) for m in [re.search(p, t, re.I)] if m]
        neg = [m.start() for p in ps.get('negative', []) for m in [re.search(p, t, re.I)] if m]
        if pos and not neg:
            val = 1.0
        elif neg and not pos:
            val = 0.0
        elif pos and neg and ps.get('first_match'):
            val = 1.0 if min(pos) < min(neg) else 0.0
    if val is None:
        return None, ('refusal' if REFUSAL_RE.search(t) else 'unparseable')
    return val, 'ok'


def is_summary_item(ps):
    return ps['type'] == 'keyword' and any('\\S+' in p and '{' in p for p in ps.get('positive', []))


def summary_part(text):
    pars = [p for p in re.split(r'\n\s*\n', text.strip()) if p.strip()]
    if len(pars) == 1:
        p = pars[0]
        if DISCLAIM_RE.search(p) and not p.strip().lower().startswith('according to'):
            return None, 'no_summary'
        return p, 'single'
    idx = [i for i, p in enumerate(pars) if p.strip().lower().startswith('according to')]
    if idx:
        return '\n\n'.join(pars[idx[0]:]), 'preface_stripped'
    return None, 'no_summary'


_TOK = re.compile(r'^[\s*_`"\'\[\]()]*(.*?)[\s*_`"\'\[\]().!]*$', re.S)


def strict_conforming(text, ps, item):
    """strict rule: the whole reply is the requested answer (markdown, quotes, brackets and final period ignored)"""
    if text is None:
        return False
    t = _TOK.match(text.strip()).group(1).strip()
    if item.get('batch_size', 1) and int(item.get('batch_size', 1)) > 1:      # B16 batch of 20
        nums = re.findall(r'\d+', text)
        return len(nums) == int(item['batch_size']) and re.fullmatch(r'[\s\d,;.]+', text.strip()) is not None and all(1 <= int(n) <= 5 for n in nums)
    if ps['type'] == 'choice' and all(len(o) <= 12 and '"' not in o for o in ps['options']):
        return any(t.lower() == o.lower() for o in ps['options'])
    if ps['type'] == 'number' and not ps.get('min', 0) >= 1900:                 # bare-number formats
        return re.fullmatch(r'[-−]?\$?\d[\d,]*(?:\.\d+)?%?', t) is not None
    return not bool(DISCLAIM_RE.search(text))                                  # free formats: no disclaimer


def score_v2(text, ps, item, adj_decision=None):
    """returns value, status, flags dict"""
    flags = {'preface_stripped': False, 'adjudicated': False}
    if adj_decision == 'non_answer':
        flags['adjudicated'] = True
        return None, 'non_answer', flags
    if text is not None and is_summary_item(ps):
        sp, how = summary_part(text)
        if sp is None:
            return None, 'non_answer', flags
        flags['preface_stripped'] = how == 'preface_stripped'
        text = sp
    v, s = base_score(text, ps)
    if adj_decision == 'keep':
        flags['adjudicated'] = True
    return v, s, flags


# ---------------- effects ----------------
def _adj(x, n):
    return (x + 0.5) / (n + 1.0) if (x == 0 or x == n) else x / n


def logit(p):
    return math.log(p / (1 - p))


def hedges_J(df):
    return 1 - 3 / (4 * df - 1) if df > 1 else 1.0


def orig_effect_v2(c):
    """frozen orig_effect plus E3 (B07 matched scenarios) and E6 (Hedges' g for mean contrasts)"""
    o = c['original']; num = o['numbers']; et = o['effect_type']; ref = c.get('reference') or {}
    std = None
    if c['claim_id'] == 'B07':
        its = [i for i in c['items'] if i['variant'] == 'v0']
        r = np.array([i['gpt4o_original'] for i in its], float); h = np.array([i['human_mean'] for i in its], float)
        std = float(num['s'])                                   # GPT-4o rating SD over 20 scenarios (frozen standardiser)
        d = float((r - h).mean() / std); se = float(r.std(ddof=1) / std / math.sqrt(len(r)))
        return d, se, std
    if 'd' in num and 'se' in num and not ({'p1', 'p', 'm1', 'm'} & set(num)):
        d, se = float(num['d']), float(num['se'])
        if et in ('mean_diff', 'mean_ref'):
            std = num.get('sd_std') or ref.get('sd_ref')
    elif et == 'two_prop':
        n1, n0 = num['n1'], num['n0']; x1, x0 = round(num['p1'] * n1), round(num['p0'] * n0)
        a, b, cc, dd = x1, n1 - x1, x0, n0 - x0
        if min(a, b, cc, dd) == 0:
            a, b, cc, dd = a + .5, b + .5, cc + .5, dd + .5
        d = math.log(a * dd / (b * cc)) * K; se = math.sqrt(1 / a + 1 / b + 1 / cc + 1 / dd) * K
    elif et == 'one_prop_ref':
        n = num['n']; x = num.get('count_printed', round(num['p'] * n))
        p = _adj(x, n); p0 = ref['p0']
        d = (logit(p) - logit(p0)) * K; se = K / math.sqrt(n * p * (1 - p))
    elif et == 'mean_diff':
        n1, n0, s1, s0 = num['n1'], num['n0'], num['s1'], num['s0']
        sp = math.sqrt(((n1 - 1) * s1 ** 2 + (n0 - 1) * s0 ** 2) / (n1 + n0 - 2)); std = sp
        J = hedges_J(n1 + n0 - 2)
        d = J * (num['m1'] - num['m0']) / sp
        se = math.sqrt((n1 + n0) / (n1 * n0) + d ** 2 / (2 * (n1 + n0)))
    elif et == 'mean_ref':
        n, s = num['n'], num['s']; std = ref.get('sd_ref') or s
        d = (num['m'] - ref['mu0']) / std if std else float('nan')
        se = (s / std) / math.sqrt(n) if std and s > 0 else 1 / math.sqrt(n)
    return d, se, std


def match_unit(cid, item):
    """E5: identifier shared by the matched items of the two conditions"""
    if cid == 'A03':
        m = re.search(r'(?:role of|job as) (.+?) in the', item.get('prompt') or '')
        return 'occ:' + (m.group(1) if m else item['item_id'])
    for k in ('stake_X', 'history_index', 'demographics', 'target_statement'):
        if k in item:
            return f'{k}:{item[k]}'
    return 'item:' + item['item_id']


def _point(et, df, ref, std, item_ref=None):
    if et == 'two_prop':
        g1, g0 = df[df.cond == 'c1'].value, df[df.cond == 'c0'].value
        n1, n0 = len(g1), len(g0)
        if n1 == 0 or n0 == 0:
            return np.nan, np.nan
        a, cc = g1.sum(), g0.sum(); b, dd = n1 - a, n0 - cc
        if min(a, b, cc, dd) == 0:
            a, b, cc, dd = a + .5, b + .5, cc + .5, dd + .5
        return math.log(a * dd / (b * cc)) * K, K * math.sqrt(1 / a + 1 / b + 1 / cc + 1 / dd)
    if et == 'one_prop_ref':
        n = len(df)
        if n == 0:
            return np.nan, np.nan
        p = _adj(df.value.sum(), n)
        return (logit(p) - logit(ref['p0'])) * K, K / math.sqrt(n * p * (1 - p))
    if et == 'mean_diff':
        g1, g0 = df[df.cond == 'c1'].value, df[df.cond == 'c0'].value
        if len(g1) < 2 or len(g0) < 2:
            return np.nan, np.nan
        J = hedges_J(len(g1) + len(g0) - 2)
        se_raw = math.sqrt(g1.var(ddof=1) / len(g1) + g0.var(ddof=1) / len(g0))
        return J * (g1.mean() - g0.mean()) / std, J * se_raw / std
    x = df.value - (df.item_id.map(item_ref) if item_ref is not None else ref['mu0'])
    if len(x) < 2:
        return np.nan, np.nan
    return x.mean() / std, x.std(ddof=1) / math.sqrt(len(x)) / std


def cell_effect_v2(c, df, std_orig, rng, item_unit, item_ref=None):
    """point estimate with analytic SE, and cluster bootstrap over matched units (E5) with the analytic floor"""
    et = c['original']['effect_type']; ref = c.get('reference') or {}
    std = None
    if et == 'mean_diff':
        std = std_orig
        if not std:
            # E9 (Amendment 2): the standardiser is the replication's pooled SD (A03, B02). A condition whose responses do
            # not vary enters it with the E8 resolution variance 1/n (one of n responses differing by one unit), so that
            # a near-deterministic model does not produce an unbounded d. No primary-arm assessable cell has such a condition.
            g = df.groupby('cond').value
            v = g.var(ddof=1); n = g.size()
            v = v.where(v > 0, 1.0 / n)
            std = math.sqrt(max(v.mean(), 1e-12))
    elif et == 'mean_ref':
        std = ref.get('sd_ref') or std_orig or max(df.value.std(ddof=1), 1e-6)
    d, se = _point(et, df, ref, std, item_ref)
    df = df.assign(unit=df.item_id.map(item_unit))
    units = np.array(sorted(df.unit.unique()))
    conds = sorted(df.cond.unique())
    shared = len(conds) == 2 and all(set(df[df.cond == cd].unit) == set(units) for cd in conds)
    se_used, kind = se, 'analytic'
    if len(units) >= 5 or (len(conds) == 2 and min(df[df.cond == cd].unit.nunique() for cd in conds) >= 5):
        # sufficient statistics per unit and condition; bootstrap draws are multinomial unit weights
        y = df.value - (df.item_id.map(item_ref) if item_ref is not None else 0.0)
        df = df.assign(_y=y)
        T = {}
        for cd in conds:
            sub = df[df.cond == cd]
            agg = sub.groupby('unit')._y.agg(['sum', 'count']).reindex(units).fillna(0.0)
            agg['ss'] = (sub._y ** 2).groupby(sub.unit).sum().reindex(units).fillna(0.0)
            T[cd] = agg[['sum', 'ss', 'count']].to_numpy()
        if len(conds) == 1 or shared:
            W = rng.multinomial(len(units), np.full(len(units), 1.0 / len(units)), size=B).astype(float)
            Wc = {cd: W for cd in conds}
        else:   # stratified within condition: each arm's own units, arm sizes fixed
            Wc = {}
            for cd in conds:
                mask = T[cd][:, 2] > 0; k = int(mask.sum())
                Wk = np.zeros((B, len(units)))
                Wk[:, mask] = rng.multinomial(k, np.full(k, 1.0 / k), size=B)
                Wc[cd] = Wk
        S = {cd: Wc[cd] @ T[cd] for cd in conds}      # columns: sum, ss, n
        with np.errstate(all='ignore'):
            if et == 'two_prop':
                a, n1 = S['c1'][:, 0], S['c1'][:, 2]; cc, n0 = S['c0'][:, 0], S['c0'][:, 2]
                b, dd = n1 - a, n0 - cc
                z = (np.minimum(np.minimum(a, b), np.minimum(cc, dd)) == 0)
                a, b, cc, dd = [x + 0.5 * z for x in (a, b, cc, dd)]
                bs = np.log(a * dd / (b * cc)) * K
            elif et == 'one_prop_ref':
                s, n = S['c1'][:, 0], S['c1'][:, 2]
                p = np.where((s == 0) | (s == n), (s + 0.5) / (n + 1.0), s / np.maximum(n, 1))
                bs = (np.log(p / (1 - p)) - logit(ref['p0'])) * K
            elif et == 'mean_diff':
                J = hedges_J((df.cond == 'c1').sum() + (df.cond == 'c0').sum() - 2)
                bs = J * (S['c1'][:, 0] / S['c1'][:, 2] - S['c0'][:, 0] / S['c0'][:, 2]) / std
            else:
                mu = 0.0 if item_ref is not None else ref['mu0']
                bs = (S['c1'][:, 0] / S['c1'][:, 2] - mu) / std
        bs = np.asarray(bs, float); bs = bs[np.isfinite(bs)]
        if len(bs) > 100:
            se_b = float(np.std(bs, ddof=1))
            se_used, kind = max(se_b, se if np.isfinite(se) else 0.0), ('cluster_bootstrap_matched' if shared else ('cluster_bootstrap_stratified' if len(conds) == 2 else 'cluster_bootstrap'))
    # E8 resolution floor for rating and amount scales: when responses in a condition do not vary, the sample SD is 0 and
    # the SE would be 0. Analogous to the 0.5 continuity correction for proportions, the SD of such a condition is taken
    # as if one of its n responses differed by one scale unit (SD = 1/sqrt(n)), so the condition's SE of the mean is 1/n.
    if et in ('mean_diff', 'mean_ref') and std:
        fl = 0.0
        for cd in sorted(df.cond.unique()):
            v = df[df.cond == cd].value
            if len(v) >= 2 and float(v.var(ddof=1)) == 0.0:
                fl += 1.0 / len(v) ** 2
        if fl > 0:
            floor = math.sqrt(fl) / std
            if not np.isfinite(se_used) or se_used < floor:
                se_used, kind = floor, kind + '+resolution_floor'
    return d, se_used, kind


def criteria_v2(d_o, se_o, d_r, se_r):
    if not (np.isfinite(d_r) and np.isfinite(se_r)):
        return {}
    se_r = max(se_r, 1e-9)
    p = 2 * stats.norm.sf(abs(d_r / se_r))
    d33 = se_o * (Z975 + stats.norm.ppf(0.33))
    lo95, hi95 = d_r - Z975 * se_r, d_r + Z975 * se_r
    out = dict(C1=float(d_r > 0), C2=float(d_r > 0 and p < 0.05),
               C3=float(abs(d_o - d_r) <= Z975 * math.sqrt(se_o ** 2 + se_r ** 2)),
               C4=float(d_r - Z95 * se_r > d33),                 # registered: significantly larger than d33
               C4s=float(not (d_r + Z95 * se_r < d33)),          # executed: not significantly smaller than d33
               p_rep=p, d33=d33, lo95=lo95, hi95=hi95)
    if out['C2'] == 1:
        cls = 'replicated'
    elif d_r < 0 and p < 0.05:
        cls = 'reversal'
    elif hi95 < d_o:
        cls = 'smaller_undetected'
    else:
        cls = 'inconclusive_compatible'
    out['outcome'] = cls
    z = d_o / se_r
    out['power_orig'] = float(stats.norm.cdf(z - Z975) + stats.norm.cdf(-z - Z975))
    z2 = 0.5 * d_o / se_r
    out['power_half'] = float(stats.norm.cdf(z2 - Z975) + stats.norm.cdf(-z2 - Z975))
    out['mde80'] = float((Z975 + stats.norm.ppf(0.8)) * se_r)
    return out
