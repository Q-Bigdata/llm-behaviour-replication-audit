"""End-to-end verification. Run from the repository root:  python code/analysis_v2/verify_v2.py

1. Re-scores the primary arm from the released (redacted) response files and the released claim
   specifications, rebuilds every claim x model x variant cell and compares it with data/results_v2/cells_scored.csv.
2. Recomputes the headline numbers from those cells and compares them with data/results_v2/numbers_v2.json.
3. Checks that every <<key>> placeholder in the LaTeX sources has a value and that the filled sources contain none.
Writes verification/verify_v2_report.json and exits non-zero on any mismatch.
"""
import glob, json, os, re, sys
import numpy as np, pandas as pd

ROOT = os.getcwd()
sys.path.insert(0, os.path.join(ROOT, 'code', 'analysis_v2'))
import effects_v2 as E          # noqa: E402
import pipeline_v2 as PL        # noqa: E402
import meta_v2 as M             # noqa: E402

D = os.path.join(ROOT, 'data')
RES = os.path.join(D, 'results_v2')
report = {'checks': [], 'failures': []}


def check(name, got, want, tol=0.051):
    ok = (abs(float(got) - float(want)) <= tol) if isinstance(want, (int, float)) and not isinstance(want, bool) else (str(got) == str(want))
    report['checks'].append(dict(name=name, got=str(got), expected=str(want), ok=bool(ok)))
    if not ok:
        report['failures'].append(name)


# ---- 1. re-score from released responses
raw = []
for fn in sorted(glob.glob(os.path.join(D, 'responses_analysed', '*.jsonl'))):
    for ln in open(fn, encoding='utf-8'):
        if ln.strip():
            raw.append(json.loads(ln))
raw = pd.DataFrame(raw)
att = pd.read_json(os.path.join(D, 'responses_unanalysed', 'all_attempt_records.jsonl.gz'), lines=True)
pa = att[att.model.isin(['claude-opus-5-5', 'claude-sonnet-5-5', 'claude-haiku-5-5'])]
pa = pa[~pa.error.astype(str).str.contains('usage limit')].sort_values('ts')
first = pa.groupby('key').first()
FIRST_STOP = set(first[first.error.notna()].index)
claims = list({c['claim_id']: c for c in json.load(open(os.path.join(D, 'claims', 'claims_all.json'), encoding='utf-8'))}.values())
ADJ = pd.read_csv(os.path.join(D, 'scoring', 'adjudication_labels.csv'))
sc = PL.score_arm(raw, claims, FIRST_STOP, ADJ, arm='primary', rule='primary')
cells, _ = PL.cells_from_scored(sc, claims)
ref = pd.read_csv(os.path.join(RES, 'cells_scored.csv'))
mg = cells.merge(ref, on=['claim_id', 'model', 'variant'], suffixes=('', '_ref'))
check('cells: count', len(mg), len(ref), 0)
for col in ['d_rep', 'se_rep']:
    dd = (mg[col] - mg[col + '_ref']).abs().max()
    check(f'cells: max |{col} - released|', round(float(np.nan_to_num(dd)), 9), 0.0, 1e-6)
for col in ['C2', 'outcome', 'assessable']:
    a = mg[col].map(lambda x: 'NA' if pd.isna(x) else str(x)); b = mg[col + '_ref'].map(lambda x: 'NA' if pd.isna(x) else str(x))
    check(f'cells: {col} identical', int((a != b).sum()), 0, 0)

# ---- 2. headline numbers
N = json.load(open(os.path.join(RES, 'numbers_v2.json')))
A0 = cells[(cells.variant == 'v0') & (cells.assessable == True)]
cw = A0.groupby('claim_id').C2.mean()
check('c2_cells', int(A0.C2.sum()), N['c2_cells'], 0)
check('cells_v0', len(A0), N['cells_v0'], 0)
check('c2_rate', round(cw.mean() * 100, 1), N['c2_rate'])
check('c2_all', int((cw == 1).sum()), N['c2_all'], 0)
check('c2_none', int((cw == 0).sum()), N['c2_none'], 0)
for m, k in [('claude-opus-5-5', 'c2_opus_k'), ('claude-sonnet-5-5', 'c2_sonnet_k'), ('claude-haiku-5-5', 'c2_haiku_k')]:
    check(k, int(A0[A0.model == m].C2.sum()), N[k], 0)
for crit, k in [('C1', 'C1_rate'), ('C3', 'C3_rate'), ('C4', 'C4_rate'), ('C4s', 'C4s_rate')]:
    check(k, round(A0.groupby('claim_id')[crit].mean().mean() * 100, 1), N[k])
oc = A0.outcome.value_counts()
for o in ['replicated', 'reversal', 'smaller_undetected', 'inconclusive_compatible']:
    check('oc_' + o, int(oc.get(o, 0)), N['oc_' + o], 0)
check('power_ge80', int((A0.power_orig >= 0.8).sum()), N['power_ge80'], 0)
check('power_med', round(A0.power_orig.median(), 2), N['power_med'], 0.006)
for v, k in [('v1', 'c2_v1'), ('v2', 'c2_v2')]:
    Av = cells[(cells.variant == v) & (cells.assessable == True)]
    check(k, round(Av.groupby('claim_id').C2.mean().mean() * 100, 1), N[k])
dis, R = M.discordance(cells)
check('disc_model', dis['model'], N['disc_model'])
check('disc_variant', dis['variant'], N['disc_variant'])
check('resp_total', len(sc), N['resp_total'], 0)
check('resp_ok', int((sc.status == 'ok').sum()), N['resp_ok'], 0)
check('na_cells', int((cells.assessable == False).sum()), N['na_cells'], 0)

# ---- 2b. cross-provider extension (Amendment 2): re-score the released (redacted) responses of the five models
XDIR = os.path.join(D, 'responses_xprov')
if os.path.isdir(XDIR):
    import xprov_analysis as XA  # noqa: E402
    xraw = XA.load_raw(XDIR)
    xadj = pd.read_csv(os.path.join(D, 'scoring', 'adjudication_labels_xprov.csv'))
    xsc = PL.score_arm(xraw, [c for c in claims if c.get('status') != 'not_replicable'], XA.first_stops(xraw), xadj, arm='xprov', rule='primary')
    xcells, _ = PL.cells_from_scored(xsc, [c for c in claims if c.get('status') != 'not_replicable'])
    xref = pd.read_csv(os.path.join(RES, 'cells_xprov.csv'))
    xm = xcells.merge(xref, on=['claim_id', 'model', 'variant'], suffixes=('', '_ref'))
    check('xprov cells: count', len(xm), len(xref), 0)
    check('xprov cells: max |d_rep - released|', round(float(np.nan_to_num((xm.d_rep - xm.d_rep_ref).abs().max())), 9), 0.0, 1e-6)
    for col in ['C2', 'outcome']:
        a = xm[col].map(lambda x: 'NA' if pd.isna(x) else str(x)); b = xm[col + '_ref'].map(lambda x: 'NA' if pd.isna(x) else str(x))
        check(f'xprov cells: {col} identical', int((a != b).sum()), 0, 0)
    XN = json.load(open(os.path.join(RES, 'numbers_xprov.json')))
    X0 = xcells[(xcells.variant == 'v0') & (xcells.assessable == True)]
    check('xp_resp_total', len(xsc), XN['xp_resp_total'], 0)
    check('xp_resp_ok', int((xsc.status == 'ok').sum()), XN['xp_resp_ok'], 0)
    check('xp_c2_cells', int(X0.C2.sum()), XN['xp_c2_cells'], 0)
    check('xp_c2_rate', round(X0.groupby('claim_id').C2.mean().mean() * 100, 1), XN['xp_c2_rate'])
    c8 = pd.concat([cells, xcells], ignore_index=True)
    A8 = c8[(c8.variant == 'v0') & (c8.assessable == True)]
    check('all8_c2_cells', int(A8.C2.sum()), XN['all8_c2_cells'], 0)
    check('all8_c2_rate', round(A8.groupby('claim_id').C2.mean().mean() * 100, 1), XN['all8_c2_rate'])
    dis8, _ = XA.discordance_dev(c8, XA.ALL8, b=200)
    for k in ('within', 'across', 'wording'):
        check(f'dis8_{k} counts', dis8['counts'][k], XN['dis8_counts'][k])

# ---- 3. optional LaTeX placeholder check (only when latex_source/ is present)
src = os.path.join(ROOT, 'latex_source')
if os.path.isdir(os.path.join(src, 'build')) and os.path.exists(os.path.join(src, 'build', 'numbers_used.json')):
    used = json.load(open(os.path.join(src, 'build', 'numbers_used.json')))
    missing = set()
    for f in glob.glob(os.path.join(src, 'src', '*.tex')):
        for k in re.findall(r'<<([A-Za-z0-9_]+)>>', open(f, encoding='utf-8').read()):
            if k not in used:
                missing.add(k)
    check('placeholders without value', len(missing), 0, 0)
    left = sum(len(re.findall(r'<<[A-Za-z0-9_]+>>', open(f, encoding='utf-8').read())) for f in glob.glob(os.path.join(src, 'build', '*_filled.tex')))
    check('unfilled placeholders in built sources', left, 0, 0)

if '--write-report' in sys.argv:
    os.makedirs(os.path.join(ROOT, 'outputs'), exist_ok=True)
    json.dump(report, open(os.path.join(ROOT, 'outputs', 'verify_v2_report.json'), 'w'), indent=1)
print(f"{len(report['checks'])} checks, {len(report['failures'])} failures", report['failures'])
sys.exit(1 if report['failures'] else 0)
