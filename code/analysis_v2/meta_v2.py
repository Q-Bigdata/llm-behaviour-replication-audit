"""Population-level meta-analytic and discordance analyses (plan A1-A6 and extended diagnostics).

All functions take a cell table produced by pipeline_v2.cells_from_scored (or the frozen cells.csv).
Uncertainty for population quantities comes from resampling claims (5,000 draws unless stated).
"""
import math, warnings
import numpy as np, pandas as pd
from scipy import stats, optimize

warnings.filterwarnings('ignore')
PANEL = ['claude-opus-5-5', 'claude-sonnet-5-5', 'claude-haiku-5-5']
SHORT = {'claude-opus-5-5': 'Opus', 'claude-sonnet-5-5': 'Sonnet', 'claude-haiku-5-5': 'Haiku'}


def boot(ids, fn, b=5000, seed=20261018):
    """resample claim ids; fn(list_of_ids) -> float or dict"""
    rng = np.random.default_rng(seed); ids = np.array(sorted(ids))
    est = fn(list(ids)); outs = [fn(list(rng.choice(ids, len(ids), replace=True))) for _ in range(b)]
    def ci(v):
        v = np.array(v, float); v = v[np.isfinite(v)]
        return (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if len(v) else (np.nan, np.nan)
    if isinstance(est, dict):
        return {k: dict(est=est[k], ci=ci([o[k] for o in outs])) for k in est}
    return dict(est=est, ci=ci(outs))


def cw_rate(A, crit, ids=None):
    """claim-weighted rate: mean over claims of the share of assessable models meeting crit"""
    g = A.dropna(subset=[crit]).groupby('claim_id')[crit].mean()
    if ids is not None:
        g = g.reindex(ids).dropna()
    return float(g.mean()) if len(g) else np.nan


def v0(c):
    return c[(c.variant == 'v0') & (c.assessable == True)].copy()


# ---------------- A1 rates and denominators ----------------
def rates(c, crits=('C1', 'C2', 'C3', 'C4', 'C4s')):
    out = {}
    for v in ('v0', 'v1', 'v2'):
        A = c[(c.variant == v) & (c.assessable == True)]
        g = {k: grp for k, grp in A.groupby('claim_id')}
        def f(ids, A=A, g=g):
            sub = pd.concat([g[i].assign(claim_id=f'{i}#{j}') for j, i in enumerate(ids) if i in g])
            return {k: cw_rate(sub, k) for k in crits}
        out[v] = boot(list(g), f)
    return out


def denominators(c):
    A = v0(c)
    share = A.groupby('claim_id').C2.mean(); k = A.groupby('claim_id').size()
    prof = share.map(lambda x: 'all' if x == 1 else ('none' if x == 0 else 'some'))
    na = c[(c.variant == 'v0') & (c.assessable != True)]
    # Manski bounds: unassessable v0 cells counted as failures, then as successes
    lo = c[c.variant == 'v0'].assign(C2=lambda d: np.where(d.assessable == True, d.C2, 0.0)).groupby('claim_id').C2.mean().mean()
    hi = c[c.variant == 'v0'].assign(C2=lambda d: np.where(d.assessable == True, d.C2, 1.0)).groupby('claim_id').C2.mean().mean()
    common = [i for i, kk in k.items() if kk == 3]
    per_model = {SHORT[m]: dict(all=f"{int(g.C2.sum())}/{len(g)}", common=f"{int(g[g.claim_id.isin(common)].C2.sum())}/{len(common)}") for m, g in A.groupby('model')}
    return dict(rate=float(share.mean()), cells_pass=int(A.C2.sum()), cells=int(len(A)), any=int((share > 0).sum()), all=int((share == 1).sum()),
                none=int((share == 0).sum()), none_with3=int(((share == 0) & (k == 3)).sum()), none_list=sorted(share[share == 0].index),
                all_list=sorted(share[share == 1].index), na_cells_v0=sorted(zip(na.claim_id, na.model.map(SHORT))),
                manski=[float(lo), float(hi)], common_claims=len(common), per_model=per_model, profile=prof.to_dict())


def outcome_table(c):
    A = v0(c)
    cells = A.outcome.value_counts().to_dict()
    byclaim = A.groupby('claim_id').outcome.agg(lambda s: ','.join(sorted(s)))
    none = A.groupby('claim_id').C2.max(); none = none[none == 0].index
    rev = [i for i in none if (A[A.claim_id == i].outcome == 'reversal').any()]
    comp = [i for i in none if not (A[A.claim_id == i].outcome == 'reversal').any()]
    return dict(cells=cells, none_with_reversal=rev, none_without_reversal=comp, per_claim=byclaim.to_dict(),
                power_median=float(A.power_orig.median()), power_ge80=int((A.power_orig >= 0.8).sum()),
                mde80_median=float(A.mde80.median()))


# ---------------- A2 effect sizes ----------------
def dl_pool(d, se, floor=1e-3):
    d, se = np.asarray(d, float), np.maximum(np.asarray(se, float), floor)
    w = 1 / se ** 2; mu_f = np.sum(w * d) / np.sum(w)
    Q = np.sum(w * (d - mu_f) ** 2); dfq = len(d) - 1
    C = np.sum(w) - np.sum(w ** 2) / np.sum(w)
    tau2 = max(0.0, (Q - dfq) / C) if C > 0 and dfq > 0 else 0.0
    ws = 1 / (se ** 2 + tau2); mu = np.sum(ws * d) / np.sum(ws)
    I2 = max(0.0, (Q - dfq) / Q) if Q > 0 and dfq > 0 else 0.0
    return dict(mu=float(mu), se=float(math.sqrt(1 / np.sum(ws))), tau2=float(tau2), I2=float(I2), k=len(d), Q=float(Q))


def pooled(c, floor=1e-3):
    rows = []
    for cid, g in v0(c).groupby('claim_id'):
        p = dl_pool(g.d_rep, g.se_rep, floor)
        rows.append(dict(claim_id=cid, d_orig=g.d_orig.iloc[0], se_orig=g.se_orig.iloc[0], d_pool=p['mu'], se_pool=p['se'],
                         tau2=p['tau2'], I2=p['I2'], k=p['k'], d_mean=g.d_rep.mean(), share_C2=g.C2.mean()))
    return pd.DataFrame(rows)


def wls(x, y, w):
    X = np.c_[np.ones(len(x)), x]; W = np.asarray(w, float)
    beta = np.linalg.solve(X.T @ (X * W[:, None]), X.T @ (W * np.asarray(y, float)))
    return float(beta[1]), float(beta[0])


def reml_tau2(y, X, v):
    """REML residual heterogeneity for a meta-regression (Viechtbauer 2005)"""
    def nll(lt):
        t2 = math.exp(lt); W = 1 / (v + t2)
        XtWX = X.T @ (X * W[:, None]); b = np.linalg.solve(XtWX, X.T @ (W * y)); r = y - X @ b
        return 0.5 * (np.sum(np.log(v + t2)) + math.log(np.linalg.det(XtWX)) + np.sum(W * r ** 2))
    best = optimize.minimize_scalar(nll, bounds=(-12, 6), method='bounded')
    return math.exp(best.x)


def reml_metareg(x, y, se):
    x, y, v = np.asarray(x, float), np.asarray(y, float), np.maximum(np.asarray(se, float), 1e-3) ** 2
    X = np.c_[np.ones(len(x)), x]; t2 = reml_tau2(y, X, v); W = 1 / (v + t2)
    XtWX = X.T @ (X * W[:, None]); b = np.linalg.solve(XtWX, X.T @ (W * y))
    # Knapp-Hartung adjusted SE
    r = y - X @ b; q = np.sum(W * r ** 2) / (len(y) - 2); cov = np.linalg.inv(XtWX) * max(q, 1e-12)
    se_b = math.sqrt(cov[1, 1]); tq = stats.t.ppf(0.975, len(y) - 2)
    return dict(slope=float(b[1]), intercept=float(b[0]), tau2=float(t2), ci=(float(b[1] - tq * se_b), float(b[1] + tq * se_b)))


def shrinkage(c, exclude=()):
    P = pooled(c); P = P[~P.claim_id.isin(exclude)].reset_index(drop=True)
    A = v0(c); A = A[~A.claim_id.isin(exclude)]
    ids = list(P.claim_id)
    Pi = P.set_index('claim_id')
    def f_exec(I):    # as executed: DL pooled, WLS weights 1/(se_pool^2 + 1e-6)
        Q = Pi.loc[I]; return wls(Q.d_orig, Q.d_pool, 1 / (Q.se_pool ** 2 + 1e-6))[0]
    def f_eq(I):
        Q = Pi.loc[I]; return wls(Q.d_orig, Q.d_pool, np.ones(len(Q)))[0]
    def f_eqmean(I):
        Q = Pi.loc[I]; return wls(Q.d_orig, Q.d_mean, np.ones(len(Q)))[0]
    def f_reml_claim(I):
        Q = Pi.loc[I]; return reml_metareg(Q.d_orig, Q.d_pool, Q.se_pool)['slope']
    G = {k: g for k, g in A.groupby('claim_id')}
    def f_reml_cell(I):
        Q = pd.concat([G[i] for i in I]); return reml_metareg(Q.d_orig, Q.d_rep, Q.se_rep)['slope']
    def f_rho(I):
        Q = Pi.loc[I]; return float(stats.spearmanr(Q.d_orig, Q.d_pool).correlation)
    R = {}
    for name, f in [('executed_DL_WLS', f_exec), ('equal_weight_pooled', f_eq), ('equal_weight_panel_mean', f_eqmean),
                    ('REML_KH_claims', f_reml_claim), ('REML_cells_registered', f_reml_cell), ('spearman_rho', f_rho)]:
        R[name] = boot(ids, f, b=2000)
    w = 1 / (P.se_pool ** 2 + 1e-6); P['weight_share_executed'] = w / w.sum()
    loo = {i: f_exec([j for j in ids if j != i]) for i in ids}
    loo_eq = {i: f_eq([j for j in ids if j != i]) for i in ids}
    R['loo_executed'] = dict(min=min(loo.values()), max=max(loo.values()), drop_max_weight=loo[P.loc[w.idxmax(), 'claim_id']])
    R['loo_equal'] = dict(min=min(loo_eq.values()), max=max(loo_eq.values()))
    R['max_weight_claim'] = P.loc[w.idxmax(), 'claim_id']; R['max_weight_share'] = float(P.weight_share_executed.max())
    R['reml_claims_full'] = reml_metareg(P.d_orig, P.d_pool, P.se_pool)
    R['reml_cells_full'] = reml_metareg(A.d_orig, A.d_rep, A.se_rep)
    # ratio summaries with explicit aggregation order
    A = A.assign(ratio=A.d_rep / A.d_orig)
    def r_mm(I):
        return float(pd.concat([G[i] for i in I]).assign(ratio=lambda d: d.d_rep / d.d_orig).groupby('claim_id').ratio.median().median())
    R['ratio_median_of_claim_medians'] = boot(ids, lambda I: float(pd.Series([ (G[i].d_rep / G[i].d_orig).median() for i in I]).median()), b=2000)
    R['ratio_median_cells'] = float(A.ratio.median())
    R['ratio_median_pooled'] = float((P.d_pool / P.d_orig).median())
    R['median_d_orig'] = float(P.d_orig.median()); R['median_d_pool'] = float(P.d_pool.median())
    R['n_pool_exceeds_orig'] = int((P.d_pool > P.d_orig).sum()); R['n_pool_below_zero'] = int((P.d_pool < 0).sum())
    R['I2_median'] = float(P.I2.median()); R['tau_median'] = float(np.sqrt(P.tau2).median())
    R['I2_iqr'] = [float(P.I2.quantile(.25)), float(P.I2.quantile(.75))]
    return R, P


# ---------------- A3 age ----------------
def halflife_fit(y, x):
    def nll(th):
        p0 = 1 / (1 + math.exp(-th[0])); lam = th[1]
        p = np.clip(p0 * np.power(2.0, -x * lam), 1e-6, 1 - 1e-6)
        return -np.sum(y * np.log(p) + (1 - y) * np.log(1 - p))
    best = min((optimize.minimize(nll, [0.5, l0], method='Nelder-Mead', options=dict(xatol=1e-6, fatol=1e-8, maxiter=4000)) for l0 in (-0.5, 0, 0.3, 1)), key=lambda r: r.fun)
    return dict(p0=1 / (1 + math.exp(-best.x[0])), lam=float(best.x[1]))


def age_analysis(c, claim_meta, model_meta, release_override=None, exclude=()):
    A = v0(c).merge(model_meta, on='model').merge(claim_meta[['claim_id', 'orig_release_date']], on='claim_id')
    A = A[~A.claim_id.isin(exclude)]
    if release_override:
        A['orig_release_date'] = A.apply(lambda r: release_override.get(r.claim_id, r.orig_release_date), axis=1)
    A['dt'] = (pd.to_datetime(A.rel) - pd.to_datetime(A.orig_release_date)).dt.days / 365.25
    fit = halflife_fit(A.C2.to_numpy(float), A.dt.to_numpy(float))
    G = {k: g for k, g in A.groupby('claim_id')}
    b = boot(list(G), lambda I: halflife_fit(pd.concat([G[i] for i in I]).C2.to_numpy(float), pd.concat([G[i] for i in I]).dt.to_numpy(float))['lam'], b=2000)
    try:
        import statsmodels.api as sm
        gee = sm.GEE(A.C2, sm.add_constant(A[['dt']]), groups=A.claim_id, family=sm.families.Binomial(), cov_struct=sm.cov_struct.Exchangeable()).fit()
        g = dict(OR=float(np.exp(gee.params['dt'])), p=float(gee.pvalues['dt']), ci=[float(np.exp(x)) for x in gee.conf_int().loc['dt']])
    except Exception as e:
        g = dict(error=str(e))
    return dict(lam=fit['lam'], lam_ci=b['ci'], dt_range=[float(A.dt.min()), float(A.dt.max())], gee=g, n_cells=len(A))


# ---------------- A4 perturbations and model comparison ----------------
def perturbation(c):
    A = c[c.assessable == True]
    piv = A.pivot_table(index=['claim_id', 'model'], columns='variant', values='C2')
    D = A.pivot_table(index=['claim_id', 'model'], columns='variant', values='d_rep')
    out = {}
    for v in ('v1', 'v2'):
        both = piv[['v0', v]].dropna()
        out[v] = dict(pairs=len(both), retained=int(((both.v0 == 1) & (both[v] == 1)).sum()), base=int((both.v0 == 1).sum()),
                      lost=int(((both.v0 == 1) & (both[v] == 0)).sum()), gained=int(((both.v0 == 0) & (both[v] == 1)).sum()),
                      agree=float((both.v0 == both[v]).mean()))
        dd = D[['v0', v]].dropna()
        out[v].update(r=float(np.corrcoef(dd.v0, dd[v])[0, 1]), median_abs_diff=float((dd.v0 - dd[v]).abs().median()),
                      sign_flip=int((np.sign(dd.v0) != np.sign(dd[v])).sum()), n_d=len(dd))
    return out


def discordance(c, models=PANEL):
    """paired C2 disagreement: model pairs at fixed variant vs variant pairs at fixed model, complete claims only"""
    A = c[c.assessable == True]
    full = [cid for cid, g in A.groupby('claim_id') if len(g[g.model.isin(models)]) == 3 * len(models)]
    rows = []
    for cid in full:
        g = A[(A.claim_id == cid) & A.model.isin(models)].set_index(['model', 'variant'])
        for v in ('v0', 'v1', 'v2'):
            for i, m1 in enumerate(models):
                for m2 in models[i + 1:]:
                    rows.append(dict(claim_id=cid, kind='model', pair=f'{SHORT.get(m1, m1)}-{SHORT.get(m2, m2)}', fixed=v,
                                     disagree=int(g.loc[(m1, v), 'C2'] != g.loc[(m2, v), 'C2']),
                                     absdiff=abs(g.loc[(m1, v), 'd_rep'] - g.loc[(m2, v), 'd_rep'])))
        for m in models:
            for v1, v2 in (('v0', 'v1'), ('v0', 'v2'), ('v1', 'v2')):
                rows.append(dict(claim_id=cid, kind='variant', pair=f'{v1}-{v2}', fixed=SHORT.get(m, m),
                                 disagree=int(g.loc[(m, v1), 'C2'] != g.loc[(m, v2), 'C2']),
                                 absdiff=abs(g.loc[(m, v1), 'd_rep'] - g.loc[(m, v2), 'd_rep'])))
    R = pd.DataFrame(rows)
    G = {k: g for k, g in R.groupby('claim_id')}
    def f(I):
        Q = pd.concat([G[i] for i in I])
        mm = Q[Q.kind == 'model']; vv = Q[Q.kind == 'variant']
        return dict(model_rate=mm.disagree.mean(), variant_rate=vv.disagree.mean(), diff=mm.disagree.mean() - vv.disagree.mean(),
                    model_absd=mm.absdiff.median(), variant_absd=vv.absdiff.median())
    out = dict(n_claims=len(full), model=f"{int(R[R.kind=='model'].disagree.sum())}/{int((R.kind=='model').sum())}",
               variant=f"{int(R[R.kind=='variant'].disagree.sum())}/{int((R.kind=='variant').sum())}",
               by_pair=R[R.kind == 'model'].groupby('pair').disagree.agg(['sum', 'size']).astype(int).to_dict('index'),
               variant_by_model=R[R.kind == 'variant'].groupby('fixed').disagree.agg(['sum', 'size']).astype(int).to_dict('index'),
               boot=boot(full, f, b=5000))
    return out, R


def variance_decomposition(c, models=PANEL):
    """method of moments on the 3 x 3 (models x variants) table of d_rep within a claim.
    MS_M = n_v * var(row means), MS_V = n_m * var(col means), MS_R = residual mean square.
    sigma2_M = max(0, (MS_M - MS_R)/n_v); sigma2_V = max(0, (MS_V - MS_R)/n_m);
    sigma2_MxV = max(0, MS_R - mean(se^2)); sampling = mean(se^2). Negative estimates are truncated at 0.
    Shares are each component over the sum of the four."""
    A = c[(c.assessable == True) & c.model.isin(models)]
    rows = []
    for cid, g in A.groupby('claim_id'):
        M = g.pivot_table(index='model', columns='variant', values='d_rep').dropna()
        if M.shape[0] < len(models) or M.shape[1] < 3:
            continue
        nm, nv = M.shape; gr = M.values.mean()
        ms_m = nv * ((M.mean(1) - gr) ** 2).sum() / (nm - 1); ms_v = nm * ((M.mean(0) - gr) ** 2).sum() / (nv - 1)
        ms_r = ((M.values - M.mean(1).values[:, None] - M.mean(0).values[None, :] + gr) ** 2).sum() / ((nm - 1) * (nv - 1))
        se2 = (g.se_rep ** 2).mean()
        comp = dict(model=max(0, (ms_m - ms_r) / nv), variant=max(0, (ms_v - ms_r) / nm), interaction=max(0, ms_r - se2), sampling=se2)
        tot = sum(comp.values())
        rows.append(dict(claim_id=cid, **{k: v / tot for k, v in comp.items()}, raw_variant_negative=(ms_v - ms_r) < 0))
    V = pd.DataFrame(rows)
    G = {r.claim_id: r for r in V.itertuples()}
    b = boot(list(G), lambda I: {k: float(np.median([getattr(G[i], k) for i in I])) for k in ('model', 'variant', 'interaction', 'sampling')}, b=5000)
    summ = {k: dict(median=float(V[k].median()), iqr=[float(V[k].quantile(.25)), float(V[k].quantile(.75))], ci=b[k]['ci']) for k in ('model', 'variant', 'interaction', 'sampling')}
    summ['wording_total_median'] = float((V.variant + V.interaction).median())
    summ['n_claims'] = len(V)
    return summ, V
