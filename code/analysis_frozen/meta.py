"""Population-level analyses A1-A4 and A6 of the frozen analysis plan.

python3 meta.py --cells out/cells.csv --claim_meta claim_meta.csv --model_meta model_meta.csv --out out
writes out/meta_results.json plus CSV tables.
"""
import argparse, json, math, os, warnings
import numpy as np, pandas as pd
from scipy import optimize, stats

warnings.filterwarnings('ignore')
RNG = np.random.default_rng(20261018)
BC = 5000
CRIT = ['C1', 'C2', 'C3', 'C4']


def boot_claims(df, fn, b=BC):
    """resample claims with replacement; fn(df) -> scalar or dict of scalars"""
    ids = df.claim_id.unique(); groups = {i: g for i, g in df.groupby('claim_id')}
    est = fn(df); outs = []
    for _ in range(b):
        pick = RNG.choice(ids, size=len(ids), replace=True)
        outs.append(fn(pd.concat([groups[i].assign(claim_id=f'{i}#{j}') for j, i in enumerate(pick)])))
    if isinstance(est, dict):
        res = {}
        for k in est:
            v = np.array([o[k] for o in outs], float); v = v[np.isfinite(v)]
            res[k] = dict(est=est[k], lo=float(np.percentile(v, 2.5)) if len(v) else None, hi=float(np.percentile(v, 97.5)) if len(v) else None)
        return res
    v = np.array(outs, float); v = v[np.isfinite(v)]
    return dict(est=est, lo=float(np.percentile(v, 2.5)), hi=float(np.percentile(v, 97.5)))


def claim_weighted_rate(df, col):
    """equal claim weight: mean over claims of the mean over models"""
    g = df.dropna(subset=[col]).groupby('claim_id')[col].mean()
    return float(g.mean()) if len(g) else np.nan


def dl_pool(d, se):
    d, se = np.asarray(d, float), np.asarray(se, float)
    ok = np.isfinite(d) & np.isfinite(se)
    d, se = d[ok], np.maximum(se[ok], 1e-6)
    if len(d) == 0:
        return dict(mu=np.nan, se=np.nan, tau2=np.nan, I2=np.nan, k=0)
    w = 1 / se ** 2; mu_f = np.sum(w * d) / np.sum(w)
    Q = np.sum(w * (d - mu_f) ** 2); dfq = len(d) - 1
    C = np.sum(w) - np.sum(w ** 2) / np.sum(w)
    tau2 = max(0.0, (Q - dfq) / C) if C > 0 and dfq > 0 else 0.0
    ws = 1 / (se ** 2 + tau2); mu = np.sum(ws * d) / np.sum(ws)
    I2 = max(0.0, (Q - dfq) / Q) if Q > 0 and dfq > 0 else 0.0
    return dict(mu=float(mu), se=float(math.sqrt(1 / np.sum(ws))), tau2=float(tau2), I2=float(I2), k=int(len(d)))


def halflife_fit(df):
    """P(C2)=p0*2^(-dt*lam); returns p0, lam (per year), h=1/lam"""
    y, x = df.C2.to_numpy(float), df.dt.to_numpy(float)

    def nll(th):
        p0 = 1 / (1 + math.exp(-th[0])); lam = th[1]
        p = np.clip(p0 * np.power(2.0, -x * lam), 1e-6, 1 - 1e-6)
        return -np.sum(y * np.log(p) + (1 - y) * np.log(1 - p))
    best = None
    for l0 in (-0.5, 0.0, 0.3, 1.0):
        r = optimize.minimize(nll, [0.5, l0], method='Nelder-Mead', options=dict(xatol=1e-6, fatol=1e-8, maxiter=4000))
        if best is None or r.fun < best.fun:
            best = r
    p0 = 1 / (1 + math.exp(-best.x[0])); lam = best.x[1]
    return dict(p0=p0, lam=lam, h=(1 / lam if lam > 1e-9 else np.inf))


def main():
    ap = argparse.ArgumentParser()
    for k in ('cells', 'claim_meta', 'model_meta', 'out'):
        ap.add_argument('--' + k)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    cells = pd.read_csv(a.cells); cm = pd.read_csv(a.claim_meta); mm = pd.read_csv(a.model_meta)
    mm['rel'] = pd.to_datetime(mm['released'])
    cm['orig_rel'] = pd.to_datetime(cm['orig_release_date'], errors='coerce')
    cells = cells.merge(mm[['model_id', 'rel']].rename(columns={'model_id': 'model'}), on='model', how='left')
    cells = cells.merge(cm, on='claim_id', how='left')
    cells['dt'] = (cells.rel - cells.orig_rel).dt.days / 365.25
    A = cells[cells.assessable == True].copy()
    R = {}
    R['n_claims'] = int(cells.claim_id.nunique()); R['n_models'] = int(cells.model.nunique())
    R['n_cells'] = int(len(cells)); R['n_cells_assessable'] = int(len(A))
    R['not_assessable_by_variant'] = cells[cells.assessable != True].groupby('variant').size().to_dict()

    # A1 replication rates
    rates = {}
    for v in ('v0', 'v1', 'v2'):
        sub = A[A.variant == v]
        rates[v] = boot_claims(sub, lambda d: {c: claim_weighted_rate(d, c) for c in CRIT})
    R['A1_rates'] = rates
    per_model = []
    for (m, v), g in A.groupby(['model', 'variant']):
        rec = dict(model=m, variant=v, n_claims=int(g.claim_id.nunique()))
        for c in CRIT:
            rec[c] = float(g[c].mean())
        per_model.append(rec)
    pd.DataFrame(per_model).to_csv(os.path.join(a.out, 'rates_by_model.csv'), index=False)
    # claim profile at v0
    v0 = A[A.variant == 'v0']
    prof = v0.groupby('claim_id').agg(k_models=('C2', 'size'), k_rep=('C2', 'sum'), d_orig=('d_orig', 'first'), se_orig=('se_orig', 'first')).reset_index()
    prof['share_rep'] = prof.k_rep / prof.k_models
    prof['profile'] = np.where(prof.share_rep == 1, 'all', np.where(prof.share_rep == 0, 'none', 'some'))
    R['A1_profile_counts'] = prof.profile.value_counts().to_dict()

    # A2 effect-size ratio and shrinkage
    v0 = v0.assign(ratio=v0.d_rep / v0.d_orig)
    R['A2_median_ratio'] = boot_claims(v0, lambda d: float(d.groupby('claim_id').ratio.median().median()))
    pooled = []
    for cid, g in v0.groupby('claim_id'):
        p = dl_pool(g.d_rep, g.se_rep)
        pooled.append(dict(claim_id=cid, d_rep_pool=p['mu'], se_rep_pool=p['se'], tau2_models=p['tau2'], I2_models=p['I2'], k=p['k'],
                           d_orig=g.d_orig.iloc[0], se_orig=g.se_orig.iloc[0]))
    pooled = pd.DataFrame(pooled).merge(prof[['claim_id', 'share_rep', 'profile']], on='claim_id')
    pooled.to_csv(os.path.join(a.out, 'claim_pooled.csv'), index=False)
    ok = pooled.dropna(subset=['d_rep_pool', 'se_rep_pool'])

    def shrink(d):
        """WLS of pooled replication effect on original effect (weights 1/se_rep^2)"""
        d = d.dropna(subset=['d_rep_pool', 'se_rep_pool'])
        ww = (1 / (d.se_rep_pool ** 2 + 1e-6)).to_numpy(); XX = np.c_[np.ones(len(d)), d.d_orig.to_numpy()]
        try:
            beta = np.linalg.solve(XX.T @ (XX * ww[:, None]), XX.T @ (ww * d.d_rep_pool.to_numpy()))
            return dict(intercept=float(beta[0]), slope=float(beta[1]), mean_ratio=float(d.d_rep_pool.mean() / d.d_orig.mean()))
        except np.linalg.LinAlgError:
            return dict(intercept=np.nan, slope=np.nan, mean_ratio=np.nan)
    R['A2_shrinkage'] = boot_claims(ok, shrink)
    R['A2_I2_models_median'] = float(pooled.I2_models.median())
    R['A2_tau_models_median'] = float(np.sqrt(pooled.tau2_models).median())

    # A3 version half-life
    hv = v0.dropna(subset=['dt', 'C2'])
    hl = halflife_fit(hv)
    hb = boot_claims(hv, lambda d: halflife_fit(d)['lam'], b=2000)
    R['A3_halflife'] = dict(p0=hl['p0'], lam=hl['lam'], h_years=hl['h'], lam_ci=[hb['lo'], hb['hi']],
                            dt_range=[float(hv.dt.min()), float(hv.dt.max())], n=int(len(hv)))
    try:
        import statsmodels.api as sm
        hv = hv.assign(panel_age=(hv.rel - hv.rel.min()).dt.days / 365.25,
                       orig_age=(hv.orig_rel.max() - hv.orig_rel).dt.days / 365.25)
        Xg = sm.add_constant(hv[['panel_age', 'orig_age']])
        gee = sm.GEE(hv.C2, Xg, groups=hv.claim_id, family=sm.families.Binomial(), cov_struct=sm.cov_struct.Exchangeable()).fit()
        R['A3_gee'] = {k: dict(coef=float(gee.params[k]), se=float(gee.bse[k]), p=float(gee.pvalues[k])) for k in gee.params.index}
    except Exception as e:
        R['A3_gee'] = dict(error=str(e))

    # A4 conceptual robustness and variance decomposition
    piv = A.pivot_table(index=['claim_id', 'model'], columns='variant', values='C2')
    base = piv[piv.get('v0') == 1]
    R['A4_conditional'] = {v: dict(share=float(base[v].mean()), n=int(base[v].notna().sum())) for v in ('v1', 'v2') if v in base}
    R['A4_conditional_ci'] = boot_claims(piv.reset_index(), lambda d: {v: float(d[d.v0 == 1][v].mean()) for v in ('v1', 'v2')})
    vd = []
    for cid, g in A.groupby('claim_id'):
        M = g.pivot_table(index='model', columns='variant', values='d_rep')
        M = M.dropna()
        if M.shape[0] < 3 or M.shape[1] < 3:
            continue
        nm, nv = M.shape; grand = M.values.mean()
        ss_m = nv * ((M.mean(1) - grand) ** 2).sum(); ss_v = nm * ((M.mean(0) - grand) ** 2).sum()
        ss_r = ((M.values - M.mean(1).values[:, None] - M.mean(0).values[None, :] + grand) ** 2).sum()
        ms_m, ms_v, ms_r = ss_m / (nm - 1), ss_v / (nv - 1), ss_r / ((nm - 1) * (nv - 1))
        se2 = (g.set_index(['model', 'variant']).se_rep ** 2).mean()
        comp = dict(model=max(0, (ms_m - ms_r) / nv), variant=max(0, (ms_v - ms_r) / nm), interaction=max(0, ms_r - se2), sampling=se2)
        tot = sum(comp.values())
        vd.append(dict(claim_id=cid, **{k: v / tot if tot > 0 else np.nan for k, v in comp.items()}))
    vd = pd.DataFrame(vd); vd.to_csv(os.path.join(a.out, 'variance_decomposition.csv'), index=False)
    R['A4_variance_shares_median'] = vd[['model', 'variant', 'interaction', 'sampling']].median().to_dict() if len(vd) else {}
    R['A4_variance_shares_mean'] = vd[['model', 'variant', 'interaction', 'sampling']].mean().to_dict() if len(vd) else {}

    # A6 exploratory predictors of claim-level replication share (v0, C2)
    P = prof.merge(cm, on='claim_id', how='left')
    preds = {}
    for col in ['canonical_stimulus', 'orig_snapshot_level', 'reporting_score', 'log_orig_n', 'd_orig']:
        if col not in P or P[col].nunique() < 2:
            continue
        def f(d, col=col):
            x = d[col].astype(float); y = d.share_rep.astype(float)
            if x.nunique() < 2:
                return np.nan
            return float(stats.spearmanr(x, y).correlation) if col not in ('canonical_stimulus', 'orig_snapshot_level') else float(y[x == 1].mean() - y[x == 0].mean())
        preds[col] = boot_claims(P.dropna(subset=[col]), f, b=2000)
        preds[col]['n'] = int(P[col].notna().sum())
    R['A6_predictors'] = preds
    by_dom = P.groupby('domain').agg(n=('claim_id', 'size'), share_rep=('share_rep', 'mean')).reset_index()
    by_dom.to_csv(os.path.join(a.out, 'rep_by_domain.csv'), index=False)
    prof.to_csv(os.path.join(a.out, 'claim_profile.csv'), index=False)
    json.dump(R, open(os.path.join(a.out, 'meta_results.json'), 'w'), indent=1, default=float)
    print(json.dumps(R, indent=1, default=float)[:3000])


if __name__ == '__main__':
    main()
