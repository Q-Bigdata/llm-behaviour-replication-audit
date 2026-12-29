"""Regenerate all 10 manuscript and Extended Data figures from released tables.

Run from the repository root:
    python code/analysis_v2/reproduce_figures.py

Writes vector PDFs (fig1_census.pdf .. fig5_models_wording.pdf and
ed_fig1_flow.pdf .. ed_fig5_cross_provider.pdf) into outputs/ (or a custom
output directory passed as the first CLI argument).
"""
import json
import os
import re
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch
import numpy as np
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
import meta_v2 as M  # noqa: E402
import xprov_figure  # noqa: E402

NAVY = '#1B4F72'
SKY = '#7FB3D5'
CRIMSON = '#B03A2E'
AMBER = '#E69F00'
LGREY = '#D5D8DC'
DGREY = '#616A6B'
MGREY = '#A6A6A6'

PANEL = ['claude-opus-5-5', 'claude-sonnet-5-5', 'claude-haiku-5-5']
PANEL_SHORT = {'claude-opus-5-5': 'Opus 5.5', 'claude-sonnet-5-5': 'Sonnet 5.5', 'claude-haiku-5-5': 'Haiku 5.5'}
MODEL_COL = {'claude-opus-5-5': '#0072B2', 'claude-sonnet-5-5': '#D55E00', 'claude-haiku-5-5': '#009E73'}
MODEL_MK = {'claude-opus-5-5': 'o', 'claude-sonnet-5-5': 's', 'claude-haiku-5-5': '^'}


def apply_style():
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['DejaVu Sans', 'Arial', 'Helvetica'],
        'font.size': 8.5,
        'axes.labelsize': 9,
        'axes.titlesize': 9.5,
        'legend.fontsize': 8,
        'xtick.labelsize': 8,
        'ytick.labelsize': 8,
        'axes.linewidth': 0.7,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'xtick.direction': 'out',
        'ytick.direction': 'out',
        'legend.frameon': False,
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
    })


def panel_tag(ax, letter, dx=-0.18, dy=1.04):
    ax.text(dx, dy, letter, transform=ax.transAxes, fontweight='bold', fontsize=10.5, va='bottom', ha='left')


def load_km_snapshots(dep_csv, census_date='2026-10-18'):
    """Extract the 37 dated first-party API snapshots (YYYY-MM-DD / YYYYMMDD) from deprecation_census.csv."""
    dc = pd.read_csv(dep_csv)
    cdate = pd.Timestamp(census_date)
    rows = []
    for r in dc.itertuples():
        if r.vendor not in ('OpenAI', 'Anthropic'):
            continue
        m = re.search(r'(202\d)-?(\d{2})-?(\d{2})$', str(r.model_id))
        if not m:
            continue
        rel_dt = pd.Timestamp(f'{m.group(1)}-{m.group(2)}-{m.group(3)}')
        ret_dt = pd.to_datetime(str(r.retirement_date) if pd.notna(r.retirement_date) else '', errors='coerce')
        event = (r.status == 'retired') and pd.notna(ret_dt) and (ret_dt <= cdate)
        end_dt = ret_dt if event else cdate
        rows.append(dict(model_id=r.model_id, vendor=r.vendor, yrs=(end_dt - rel_dt).days / 365.25, event=int(event)))
    return pd.DataFrame(rows)


def fig1_census(data_dir, res_dir, out_dir):
    rev = json.load(open(os.path.join(res_dir, 'results_summary.json'), encoding='utf-8'))
    km_df = load_km_snapshots(os.path.join(data_dir, 'frame_and_census', 'deprecation_census.csv'))
    km_csv = pd.read_csv(os.path.join(res_dir, 'snapshot_survival_km.csv'))

    fig = plt.figure(figsize=(7.2, 6.6))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.05, 1.0], height_ratios=[1.15, 0.95], wspace=0.45, hspace=0.58)

    # a: reporting in 38 coded papers
    ax = fig.add_subplot(gs[0, 0])
    items = [
        ('snapshot_any', 'Snapshot ID, any model *'),
        ('snapshot_all', 'Snapshot ID, every model'),
        ('query_date', 'Query dates *'),
        ('temperature', 'Temperature *'),
        ('n_samples', 'Number of samples *'),
        ('prompts_verbatim', 'Prompts verbatim *'),
        ('stimuli_repository', 'Stimuli deposited *'),
        ('code', 'Code released *'),
        ('raw_outputs', 'Raw outputs released *'),
        ('preregistration', 'Preregistered'),
    ]
    rep_t = rev['reporting']['text']
    rep_s = rev['reporting']['source_verified']
    ys = np.arange(len(items))[::-1]
    for y, (key, _) in zip(ys, items):
        p, lo, hi = [100 * x for x in rep_t[key]['p']]
        ax.hlines(y, lo, hi, color=NAVY, lw=1.2, zorder=2)
        ax.scatter(p, y, color=NAVY, s=26, zorder=3)
        if rep_s[key]['k'] != rep_t[key]['k']:
            ps = 100 * rep_s[key]['p'][0]
            ax.scatter(ps, y, facecolor='white', edgecolor=CRIMSON, lw=1.1, s=28, zorder=4)
    ax.set_yticks(ys)
    ax.set_yticklabels([lab for _, lab in items])
    ax.set_xlim(0, 100)
    ax.set_xlabel('Papers reporting the item (%)')
    ax.set_title('Reporting in 38 coded papers', loc='left')
    handles_a = [
        Line2D([], [], marker='o', ls='', color=NAVY, ms=5.5, label='Coded from text'),
        Line2D([], [], marker='o', ls='', markerfacecolor='white', markeredgecolor=CRIMSON, markeredgewidth=1.1, ms=5.5, label='With source checks'),
    ]
    ax.legend(handles=handles_a, loc='upper left', bbox_to_anchor=(-0.05, -0.18), ncol=2, handletextpad=0.3, columnspacing=1.0)
    panel_tag(ax, 'a', dx=-0.72, dy=1.03)

    # b: stacked bar of 290 model entries
    gs_b = gs[0, 1].subgridspec(2, 1, height_ratios=[0.32, 0.68], hspace=0.25)
    bx = fig.add_subplot(gs_b[0])
    cen = rev['census']
    byc = cen['by_category']
    unver_req = cen['exact_text'] - cen['exact_strict']
    segs = [
        ('Re-queryable, identifier verified', cen['exact_strict'], NAVY, None),
        ('Re-queryable, identifier not verified', unver_req, SKY, None),
        ('Status unknown', cen['unknown'], 'white', '///'),
        ('Undated alias or family', byc['family_or_alias_unresolvable'], LGREY, None),
        ('Retired API snapshot', byc['api_snapshot_retired'], CRIMSON, None),
        ('Consumer chat interface', byc['web_interface_unpinnable'], AMBER, None),
        ('Closed, no API snapshot', byc['closed_weights_no_api_snapshot'], DGREY, None),
    ]
    left = 0
    leg_b = []
    for label, val, col, hatch in segs:
        bx.barh(0, val, left=left, height=0.65, color=col, edgecolor='#4D5656', lw=0.6, hatch=hatch)
        left += val
        leg_b.append(Patch(facecolor=col, edgecolor='#4D5656', lw=0.6, hatch=hatch, label=f'{label} ({val})'))
    bx.set_xlim(0, cen['entries'])
    bx.set_ylim(-0.5, 0.5)
    bx.set_yticks([])
    bx.spines['left'].set_visible(False)
    bx.set_xlabel(f"Model entries (n = {cen['entries']})")
    bx.set_title('Original versions on 18 October 2026', loc='left')
    panel_tag(bx, 'b', dx=-0.10, dy=1.12)
    bx_leg = fig.add_subplot(gs_b[1])
    bx_leg.axis('off')
    bx_leg.legend(handles=leg_b, loc='upper left', bbox_to_anchor=(-0.03, 0.85), ncol=1, handlelength=1.1, labelspacing=0.45)

    # c: availability by evidence rule (claim-level counts read from claim_orig_availability.csv)
    cx = fig.add_subplot(gs[1, 0])
    ca = pd.read_csv(os.path.join(data_dir, 'claims', 'claim_orig_availability.csv'))
    assert len(ca) == 22, f'expected 22 focal claims, got {len(ca)}'
    c_ver = int(ca['avail_verified'].sum())
    c_txt = int(ca['avail_text_coded'].sum())
    c_src = int(ca['avail_source_enriched'].sum())
    rules = [
        ('Verified identifiers', cen['none_strict'], 38, c_ver, 22),
        ('Text-coded', cen['none_text'], 38, c_txt, 22),
        ('With source evidence', cen['none_enriched'], 38, c_src, 22),
    ]
    y0 = np.arange(len(rules))[::-1]
    h = 0.34
    for y, (_, pk, pn, ck, cn) in zip(y0, rules):
        pp, cp = 100 * pk / pn, 100 * ck / cn
        cx.barh(y + h / 2, pp, height=h, color=CRIMSON, edgecolor='#4D5656', lw=0.4)
        cx.barh(y - h / 2, cp, height=h, color=NAVY, edgecolor='#4D5656', lw=0.4)
        cx.text(pp + 2, y + h / 2, f'{pk}/{pn}', va='center', fontsize=8)
        cx.text(cp + 2, y - h / 2, f'{ck}/{cn}', va='center', fontsize=8)
    cx.set_yticks(y0)
    cx.set_yticklabels([r[0] for r in rules])
    cx.set_xlim(0, 100)
    cx.set_xlabel('Share (%)')
    cx.set_title('Availability by evidence rule', loc='left')
    cx.legend(handles=[
        Patch(facecolor=CRIMSON, label='Papers with no model re-queryable'),
        Patch(facecolor=NAVY, label='Claims whose original model is'),
    ], loc='upper left', bbox_to_anchor=(-0.05, -0.26), ncol=1, handlelength=1.1)
    panel_tag(cx, 'c', dx=-0.72, dy=1.04)

    # d: Kaplan-Meier survival curve of 37 dated API snapshots
    dx = fig.add_subplot(gs[1, 1])
    t_steps = np.r_[0.0, km_csv['years'].to_numpy(), km_df['yrs'].max()]
    s_steps = np.r_[1.0, km_csv['survival'].to_numpy(), km_csv['survival'].iloc[-1]]
    dx.step(t_steps, s_steps, where='post', color=NAVY, lw=1.6, zorder=3)
    # Right-censored ticks at their step survival height
    cens = km_df[km_df['event'] == 0]['yrs'].to_numpy()
    for tc in cens:
        idx = np.searchsorted(t_steps, tc, side='right') - 1
        sc = s_steps[max(0, min(idx, len(s_steps) - 1))]
        dx.plot([tc, tc], [sc - 0.02, sc + 0.02], color=DGREY, lw=1.0, zorder=4)
    dx.axhline(0.5, color='#BBBBBB', ls=':', lw=0.9, zorder=1)
    dx.set_xlim(-0.1, 2.65)
    dx.set_ylim(0.0, 1.05)
    dx.set_xlabel('Years since snapshot release')
    dx.set_ylabel('Share still queryable')
    dx.set_title(f"API snapshots: median life {rev['km']['median_years']:.1f} years", loc='left')
    panel_tag(dx, 'd', dx=-0.24, dy=1.04)

    fig.savefig(os.path.join(out_dir, 'fig1_census.pdf'), bbox_inches='tight')
    plt.close(fig)


def fig2_forest(data_dir, res_dir, out_dir):
    cells = pd.read_csv(os.path.join(res_dir, 'cells_scored.csv'))
    pooled = pd.read_csv(os.path.join(res_dir, 'claim_pooled.csv')).sort_values('d_orig', ascending=True)
    labels = {k: str(v).replace('\u2013', '-').replace('\u2014', '--').replace('\u2019', "'").replace('\u2018', "'") for k, v in pd.read_csv(os.path.join(data_dir, 'scoring', 'claim_labels_v2.csv')).set_index('claim_id')['label'].to_dict().items()}
    v0 = cells[cells['variant'] == 'v0']

    fig, ax = plt.subplots(figsize=(7.2, 6.8))
    xmin, xmax = -3.8, 5.6
    n = len(pooled)
    for idx, row in enumerate(pooled.itertuples()):
        if (n - 1 - idx) % 2 == 1:
            ax.axhspan(idx - 0.48, idx + 0.48, color='#F2F3F4', zorder=0)
        # Original diamond + 95% CI
        olo, ohi = row.d_orig - 1.96 * row.se_orig, row.d_orig + 1.96 * row.se_orig
        ax.plot([max(olo, xmin), min(ohi, xmax)], [idx + 0.24, idx + 0.24], color='black', lw=1.2, zorder=3)
        ax.scatter(row.d_orig, idx + 0.24, marker='D', color='black', s=24, zorder=4)
        na_models = []
        offsets = [0.05, -0.12, -0.29]
        for m, dy in zip(PANEL, offsets):
            sub = v0[(v0['claim_id'] == row.claim_id) & (v0['model'] == m)]
            if not len(sub) or not bool(sub['assessable'].iloc[0]):
                na_models.append(PANEL_SHORT[m].split()[0])
                continue
            r = sub.iloc[0]
            lo, hi = float(r['lo95']), float(r['hi95'])
            c = MODEL_COL[m]
            yy = idx + dy
            ax.plot([max(lo, xmin), min(hi, xmax)], [yy, yy], color=c, lw=1.1, zorder=3)
            if lo < xmin:
                ax.annotate('', xy=(xmin, yy), xytext=(xmin + 0.22, yy), arrowprops=dict(arrowstyle='->', color=c, lw=1.0), zorder=4)
            if hi > xmax:
                ax.annotate('', xy=(xmax, yy), xytext=(xmax - 0.22, yy), arrowprops=dict(arrowstyle='->', color=c, lw=1.0), zorder=4)
            ax.scatter(np.clip(r['d_rep'], xmin, xmax), yy, marker=MODEL_MK[m], s=22,
                       facecolor=c if int(r['C2']) == 1 else 'white', edgecolor=c, lw=1.0, zorder=5)
        if na_models:
            ax.text(xmax + 0.14, idx - 0.05, f"n.a.: {', '.join(na_models)}", va='center', ha='left', fontsize=7.5, color='#666666')

    ax.axvline(0, color='#666666', lw=0.8, zorder=1)
    ax.set_yticks(range(n))
    ax.set_yticklabels([f"{labels.get(r.claim_id, r.claim_id)} ({r.claim_id})" for r in pooled.itertuples()], fontsize=7.8)
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_xticks([-2, 0, 2, 4])
    ax.set_xlabel('Effect size d (original direction positive)')
    ax.set_title('Original and replication effects with the original wording', loc='left')
    handles = [
        Line2D([], [], marker='D', color='black', lw=1.2, ms=5, label='Original (95% CI)'),
        Line2D([], [], marker='o', color=MODEL_COL['claude-opus-5-5'], lw=1.1, ms=5, label='Opus 5.5'),
        Line2D([], [], marker='s', color=MODEL_COL['claude-sonnet-5-5'], lw=1.1, ms=5, label='Sonnet 5.5'),
        Line2D([], [], marker='^', color=MODEL_COL['claude-haiku-5-5'], lw=1.1, ms=5, label='Haiku 5.5'),
        Line2D([], [], marker='o', ls='', markerfacecolor='white', markeredgecolor='#555555', markeredgewidth=1.0, ms=5, label='Open: C2 not met'),
    ]
    ax.legend(handles=handles, loc='lower right', fontsize=7.8)
    fig.savefig(os.path.join(out_dir, 'fig2_forest.pdf'), bbox_inches='tight')
    plt.close(fig)


def fig3_rates(data_dir, res_dir, out_dir):
    rev = json.load(open(os.path.join(res_dir, 'results_summary.json'), encoding='utf-8'))
    num = json.load(open(os.path.join(res_dir, 'numbers_v2.json'), encoding='utf-8'))
    cells = pd.read_csv(os.path.join(res_dir, 'cells_scored.csv'))
    sec = pd.read_csv(os.path.join(res_dir, 'secondary_models_cells.csv'))
    sens = pd.read_csv(os.path.join(res_dir, 'sensitivity_primary_rate.csv'))

    fig = plt.figure(figsize=(7.5, 6.7))
    gs = fig.add_gridspec(2, 2, height_ratios=[0.95, 1.05], width_ratios=[1.18, 0.95], wspace=0.40, hspace=0.84)

    # a: rates by criterion and stimulus variant
    ax = fig.add_subplot(gs[0, 0])
    crits = [('C1', 'C1\nsign'), ('C2', 'C2\nP<0.05'), ('C3', 'C3\nconsistent'), ('C4', 'C4\nnot small'), ('C4s', 'C4s\nnot smaller')]
    vars_ = [('v0', 'Original wording', 'o', 'black', -0.22), ('v1', 'Paraphrase', 's', '#6E6E6E', 0.0), ('v2', 'Format or order', '^', '#A6A6A6', 0.22)]
    rates = rev['primary']['rates']
    for v, vlab, mk, col, dx in vars_:
        for i, (ck, _) in enumerate(crits):
            d = rates[v][ck]
            est, lo, hi = 100 * d['est'], 100 * d['ci'][0], 100 * d['ci'][1]
            ax.vlines(i + dx, lo, hi, color=col, lw=1.2)
            ax.scatter(i + dx, est, marker=mk, color=col, s=28, label=vlab if i == 0 else None, zorder=3)
    ax.set_xticks(range(len(crits)))
    ax.set_xticklabels([lab for _, lab in crits], fontsize=7.0)
    ax.set_ylim(0, 100)
    ax.set_ylabel('Claim-weighted rate (%)')
    ax.set_title('Rates by criterion and stimulus variant', loc='left')
    ax.legend(loc='upper left', bbox_to_anchor=(-0.08, -0.32), ncol=3, handletextpad=0.2, columnspacing=0.7)
    panel_tag(ax, 'a', dx=-0.20, dy=1.04)

    # b: stacked outcome breakdown by panel model (v0)
    bx = fig.add_subplot(gs[0, 1])
    v0 = cells[cells['variant'] == 'v0']
    cats = [
        ('replicated', 'Replicated (C2)', NAVY, None, 'white'),
        ('inconclusive_compatible', 'Undetected, compatible', SKY, None, 'black'),
        ('smaller_undetected', 'Undetected, smaller', LGREY, None, 'black'),
        ('reversal', 'Significant reversal', CRIMSON, None, 'white'),
        ('na', 'Not assessable', 'white', '///', 'black'),
    ]
    ys = np.arange(len(PANEL))[::-1]
    for y, m in zip(ys, PANEL):
        sub = v0[v0['model'] == m]
        left = 0
        for key, _, col, hatch, tcol in cats:
            cnt = int((sub['assessable'] != True).sum()) if key == 'na' else int(((sub['assessable'] == True) & (sub['outcome'] == key)).sum())
            if cnt == 0:
                continue
            bx.barh(y, cnt, left=left, height=0.72, color=col, edgecolor='#4D5656', lw=0.6, hatch=hatch)
            bx.text(left + cnt / 2, y, str(cnt), ha='center', va='center', fontsize=8, color=tcol,
                    bbox=dict(facecolor='white', edgecolor='none', pad=1.0) if key == 'na' else None)
            left += cnt
    bx.set_yticks(ys)
    bx.set_yticklabels([PANEL_SHORT[m] for m in PANEL])
    bx.set_xlim(0, 22)
    bx.set_xlabel('Claims (original wording)')
    bx.set_title('What a non-replication means', loc='left')
    bx.legend(handles=[Patch(facecolor=c, edgecolor='#4D5656', lw=0.6, hatch=h, label=l) for _, l, c, h, _ in cats],
              loc='upper left', bbox_to_anchor=(-0.05, -0.30), ncol=2, handlelength=1.1, columnspacing=0.9)
    panel_tag(bx, 'b', dx=-0.20, dy=1.04)

    # c: sensitivity strip
    cx = fig.add_subplot(gs[1, :])
    all8_anth = pd.concat([sec[sec['variant'] == 'v0'], cells[cells['variant'] == 'v0']], ignore_index=True)
    all8_ok = all8_anth[all8_anth['assessable'] == True]
    eight_c2 = int(all8_ok['C2'].sum())
    eight_tot = len(all8_ok)
    eight_rate = round(all8_ok.groupby('claim_id')['C2'].mean().mean() * 100, 1)

    label_map = {
        'Cells with >=80% power at the original effect': 'Cells with \u226580% power at the original effect',
    }
    rows = []
    for r in sens.itertuples():
        disp = label_map.get(r.analysis, r.analysis)
        rows.append((disp, str(r.rate), f"{r.cells}, {int(r.claims)} claims" if pd.notna(r.cells) and str(r.cells) else ''))
    rows.append(('Eight models incl. five earlier releases (exploratory)', f'{eight_rate:.1f}', f'{eight_c2}/{eight_tot} cells, 22 claims'))

    cx.axvspan(num['c2_lo'], num['c2_hi'], color='#FADBD8', alpha=0.65, zorder=0)
    cx.axvline(num['c2_rate'], color=CRIMSON, ls='--', lw=1.0, zorder=1)
    yc = np.arange(len(rows))[::-1]
    for y, (name, rate_s, ann) in zip(yc, rows):
        if '/' in rate_s:
            lo_m, hi_m = [float(x.strip()) for x in rate_s.split('/')]
            cx.plot([lo_m, hi_m], [y, y], color=NAVY, lw=3.2, solid_capstyle='butt', zorder=3)
        else:
            val = float(rate_s)
            col = CRIMSON if name == 'Primary analysis' else NAVY
            cx.scatter(val, y, color=col, s=30, zorder=4)
        if ann:
            cx.text(61.2, y, ann, va='center', ha='left', fontsize=7.6, color='#555555')
    cx.set_yticks(yc)
    cx.set_yticklabels([r[0] for r in rows], fontsize=7.8)
    cx.set_xlim(20, 60)
    cx.set_xticks([20, 30, 40, 50, 60])
    cx.set_xlabel('Claim-weighted C2 rate, original wording (%)')
    cx.set_title('The primary rate is stable across scoring, inclusion and weighting choices', loc='left', x=-0.70, pad=10)
    panel_tag(cx, 'c', dx=-0.82, dy=1.04)
    pos = cx.get_position()
    cx.set_position([pos.x0 + 0.31, pos.y0, pos.width - 0.45, pos.height])

    fig.savefig(os.path.join(out_dir, 'fig3_rates.pdf'), bbox_inches='tight')
    plt.close(fig)


def fig4_effects(data_dir, res_dir, out_dir):
    rev = json.load(open(os.path.join(res_dir, 'results_summary.json'), encoding='utf-8'))
    P = pd.read_csv(os.path.join(res_dir, 'claim_pooled.csv'))
    sh = rev['primary']['shrink']

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(8.0, 3.8), gridspec_kw=dict(width_ratios=[1.12, 0.85], wspace=1.05))

    # a: scatter with error bars and regression lines
    ax.axhline(0, color='#CCCCCC', lw=0.8, zorder=1)
    for r in P.itertuples():
        ax.plot([r.d_orig - 1.96 * r.se_orig, r.d_orig + 1.96 * r.se_orig], [r.d_pool, r.d_pool], color='#AAAAAA', lw=0.8, zorder=2)
        ax.plot([r.d_orig, r.d_orig], [r.d_pool - 1.96 * r.se_pool, r.d_pool + 1.96 * r.se_pool], color='#AAAAAA', lw=0.8, zorder=2)
    sizes = 10 + 950 * P['weight_share_executed'].to_numpy()
    ax.scatter(P['d_orig'], P['d_pool'], s=sizes, color=NAVY, edgecolor='white', lw=0.4, zorder=4)

    xx = np.linspace(0, 3.6, 100)
    w_exec = P['weight_share_executed'].to_numpy()
    b1_exec, b0_exec = M.wls(P['d_orig'], P['d_pool'], w_exec)
    b1_reml = sh['reml_cells_full']['slope']
    b0_reml = sh['reml_cells_full']['intercept']
    ax.plot(xx, b0_exec + b1_exec * xx, color=DGREY, ls='--', lw=1.2, label=f"Fixed-weight WLS (initial; slope {sh['executed_DL_WLS']['est']:.2f})", zorder=3)
    ax.plot(xx, b0_reml + b1_reml * xx, color=CRIMSON, lw=1.8, label=f'Registered REML (slope {b1_reml:.2f})', zorder=5)
    ax.plot(xx, xx, color='black', ls=':', lw=1.0, label='Equality', zorder=2)

    offsets = {'B03': (-22, 6), 'B05': (12, -16), 'A05': (5, 7), 'B21': (8, -10), 'A08': (8, -10)}
    for cid, (dx_, dy_) in offsets.items():
        r = P[P['claim_id'] == cid].iloc[0]
        ax.annotate(cid, (r['d_orig'], r['d_pool']), xytext=(dx_, dy_), textcoords='offset points', fontsize=8)
    ax.set_xlim(-0.6, 5.2)
    ax.set_ylim(-3.5, 5.9)
    ax.set_xlabel('Original effect d')
    ax.set_ylabel('Replication effect d\n(pooled over models)')
    ax.set_title('Replication rises with original effect', loc='left')
    ax.legend(loc='upper left', bbox_to_anchor=(-0.02, -0.22), ncol=1)
    panel_tag(ax, 'a', dx=-0.20, dy=1.04)

    # b: slope estimators
    ests = [
        ('Fixed-weight WLS (initial)', sh['executed_DL_WLS']['est'], sh['executed_DL_WLS']['ci'], NAVY),
        ('without B05 (89% of weight)', sh['loo_executed']['drop_max_weight'], None, NAVY),
        ('Equal claim weights (pooled d)', sh['equal_weight_pooled']['est'], sh['equal_weight_pooled']['ci'], NAVY),
        ('Equal claim weights (panel mean)', sh['equal_weight_panel_mean']['est'], sh['equal_weight_panel_mean']['ci'], NAVY),
        ('REML meta-regression, claims', sh['REML_KH_claims']['est'], sh['REML_KH_claims']['ci'], NAVY),
        ('REML meta-regression, cells (registered)', sh['REML_cells_registered']['est'], sh['REML_cells_registered']['ci'], CRIMSON),
    ]
    yb = np.arange(len(ests))[::-1]
    bx.axvline(0, color='#666666', lw=0.8, zorder=1)
    bx.axvline(1, color='black', ls=':', lw=0.9, zorder=1)
    for y, (_, val, ci, col) in zip(yb, ests):
        if ci is not None:
            bx.hlines(y, ci[0], ci[1], color=col, lw=1.4, zorder=2)
        bx.scatter(val, y, color=col, s=34, zorder=3)
    bx.set_yticks(yb)
    bx.set_yticklabels([e[0] for e in ests], fontsize=8)
    bx.set_xlim(-0.6, 1.55)
    bx.set_xlabel('Slope')
    bx.set_title('Slope by estimator', loc='left')
    panel_tag(bx, 'b', dx=-1.02, dy=1.04)

    fig.savefig(os.path.join(out_dir, 'fig4_effects.pdf'), bbox_inches='tight')
    plt.close(fig)


def fig5_models_wording(data_dir, res_dir, out_dir):
    rev = json.load(open(os.path.join(res_dir, 'results_summary.json'), encoding='utf-8'))
    vd = pd.read_csv(os.path.join(res_dir, 'variance_decomposition.csv'))
    s1 = pd.read_csv(os.path.join(res_dir, 's1_pairs.csv'))

    fig = plt.figure(figsize=(7.5, 5.4))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.12, 1.0], height_ratios=[0.92, 1.08], wspace=0.48, hspace=0.52)

    # a: C2 verdict discordance bars
    ax = fig.add_subplot(gs[0, 0])
    disc = rev['primary']['disc']
    bars = [
        ('Opus vs Sonnet', disc['by_pair']['Opus-Sonnet']['sum'], disc['by_pair']['Opus-Sonnet']['size'], NAVY),
        ('Opus vs Haiku', disc['by_pair']['Opus-Haiku']['sum'], disc['by_pair']['Opus-Haiku']['size'], NAVY),
        ('Sonnet vs Haiku', disc['by_pair']['Sonnet-Haiku']['sum'], disc['by_pair']['Sonnet-Haiku']['size'], NAVY),
        ('Wording, Opus', disc['variant_by_model']['Opus']['sum'], disc['variant_by_model']['Opus']['size'], MGREY),
        ('Wording, Sonnet', disc['variant_by_model']['Sonnet']['sum'], disc['variant_by_model']['Sonnet']['size'], MGREY),
        ('Wording, Haiku', disc['variant_by_model']['Haiku']['sum'], disc['variant_by_model']['Haiku']['size'], MGREY),
    ]
    ya = np.arange(len(bars))[::-1]
    for y, (_, k, n, col) in zip(ya, bars):
        pct = 100 * k / n
        ax.barh(y, pct, height=0.72, color=col, edgecolor='#4D5656', lw=0.6)
        ax.text(pct + 1.0, y, f'{k}/{n}', va='center', fontsize=8)
    ax.set_yticks(ya)
    ax.set_yticklabels([b[0] for b in bars])
    ax.set_xlim(0, 45)
    ax.set_xlabel('C2 verdicts that differ (%)')
    ax.set_title('Model changes flip verdicts more than wording', loc='left')
    panel_tag(ax, 'a', dx=-0.42, dy=1.05)

    # c: sensitivity arm S1 (bottom-left)
    cx = fig.add_subplot(gs[1, 0])
    cx.plot([-5.5, 3.3], [-5.5, 3.3], color=DGREY, ls='--', lw=0.9, zorder=1)
    for r in s1.itertuples():
        filled = int(r.C2_note) == 1
        cx.scatter(r.d_nonote, r.d_note, s=26, facecolor=NAVY if filled else 'white', edgecolor=NAVY, lw=1.0, zorder=3)
    ann_s1 = {'A01': (4, 4), 'B07': (5, 4), 'B21': (5, -10), 'B10': (-22, -10), 'B15': (-22, 4)}
    for cid, (dx_, dy_) in ann_s1.items():
        r = s1[s1['claim_id'] == cid].iloc[0]
        cx.annotate(cid, (r['d_nonote'], r['d_note']), xytext=(dx_, dy_), textcoords='offset points', fontsize=8)
    cx.set_xlim(-5.5, 3.3)
    cx.set_ylim(-5.5, 3.3)
    cx.set_aspect('equal', adjustable='box')
    cx.set_xlabel('Haiku 5.5 d without note')
    cx.set_ylabel('Haiku 5.5 d with note')
    cx.set_title(f"Removing the note: {rev['s1']['agree']} of {rev['s1']['n']} verdicts kept", loc='left')
    panel_tag(cx, 'c', dx=-0.42, dy=1.05)

    # b: variance decomposition per claim (right, full height)
    bx = fig.add_subplot(gs[:, 1])
    vds = vd.sort_values(['model', 'interaction', 'variant'], ascending=[True, True, True]).reset_index(drop=True)
    yb = np.arange(len(vds))
    comps = [('model', 'Model', NAVY), ('interaction', 'Model × wording', SKY), ('variant', 'Wording', AMBER), ('sampling', 'Sampling error', LGREY)]
    left = np.zeros(len(vds))
    for col_k, lab, col in comps:
        vals = 100 * vds[col_k].to_numpy()
        bx.barh(yb, vals, left=left, height=0.72, color=col, edgecolor='white', lw=0.5, label=lab)
        left += vals
    bx.set_yticks(yb)
    bx.set_yticklabels(vds['claim_id'])
    bx.set_xlim(0, 100)
    bx.set_xlabel('Share of variance in d (%)')
    bx.set_title('Variance components per claim', loc='left')
    bx.legend(loc='upper left', bbox_to_anchor=(-0.18, -0.09), ncol=2, handlelength=1.1, columnspacing=1.0)
    panel_tag(bx, 'b', dx=-0.20, dy=1.02)

    fig.savefig(os.path.join(out_dir, 'fig5_models_wording.pdf'), bbox_inches='tight')
    plt.close(fig)


def ed_fig1_flow(data_dir, res_dir, out_dir):
    rev = json.load(open(os.path.join(res_dir, 'results_summary.json'), encoding='utf-8'))
    num = json.load(open(os.path.join(res_dir, 'numbers_v2.json'), encoding='utf-8'))
    sd = pd.read_csv(os.path.join(data_dir, 'frame_and_census', 'screening_decisions.csv'))
    exc = sd[sd['decision'] == 'EXCLUDE']['exclusion_reason'].value_counts()

    fig, ax = plt.subplots(figsize=(7.1, 6.8))
    ax.axis('off')
    ax.set_xlim(0, 11.2)
    ax.set_ylim(0, 12.2)

    def rbox(x, y, w, h, text, fc='white'):
        patch = FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.06,rounding_size=0.14', fc=fc, ec='#444444', lw=0.8)
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=6.9, linespacing=1.28)

    def arrow(x0, y0, x1, y1):
        ax.annotate('', xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle='-|>', color='#444444', lw=0.8, mutation_scale=9))

    main_boxes = [
        (11.15, 0.80, 'OpenAlex records matching the query\n(2022 to mid-2026, all journals): 8,039', 'white'),
        (9.55, 0.80, 'Records in the 22 pre-specified journals\n(primary frame): 193', 'white'),
        (7.95, 0.80, 'Included at title and abstract screening: 42', 'white'),
        (6.25, 0.90, f"Census papers coded from full text: {num['cen_papers']}\n({num['vor_n']} versions of record; {num['pre_n']} preprints\nor author manuscripts)", 'white'),
        (4.65, 0.80, 'Papers with one eligible focal claim: 22', 'white'),
        (3.05, 0.80, 'Claims re-administered to the panel: 22', 'white'),
        (0.55, 1.75, (f"Outcome profile (C2, original wording)\n"
                      f"replicated in all assessable models: {num['c2_all']}\n"
                      f"in some: {num['c2_any'] - num['c2_all']}\n"
                      f"in none: {num['c2_none']} ({num['c2_none3']} with three assessable models)"), '#EFEFEF'),
    ]
    for i, (y, h, txt, fc) in enumerate(main_boxes):
        rbox(0.20, y, 4.75, h, txt, fc=fc)
        if i > 0:
            py = main_boxes[i - 1][0]
            arrow(2.58, py - 0.06, 2.58, y + h + 0.06)

    # Side exclusion boxes
    rbox(5.70, 10.45, 5.30, 0.62, 'Outside the 22 journals: 7,846')
    arrow(2.58, 10.76, 5.64, 10.76)

    excl_txt = (
        f"Excluded at screening: {int((sd['decision'] == 'EXCLUDE').sum())}\n"
        f"model as tool or annotator {exc.get('llm_as_tool_or_annotator', 0)}\n"
        f"not about language models {exc.get('not_llm_related', 0)}; human behaviour {exc.get('human_behaviour_outcome', 0)}\n"
        f"review or commentary {exc.get('review_commentary_news', 0)}; method development {exc.get('method_or_model_development', 0)}\n"
        f"clinical {exc.get('clinical_medical', 0)}; benchmark {exc.get('nlp_benchmark_outside_behavioural', 0)}; population prediction {exc.get('silicon_sample_human_prediction', 0)}"
    )
    rbox(5.70, 8.60, 5.30, 1.45, excl_txt)
    arrow(2.58, 9.15, 5.64, 9.15)

    rbox(5.70, 7.25, 5.30, 0.92, 'Excluded at full text: 4\nmetadata duplicate 1; full text not obtained 2\ncommentary without new data 1')
    arrow(2.58, 7.55, 5.64, 7.55)

    no_elig_txt = (
        'No eligible claim: 16\n'
        'reported statistics insufficient 4\n'
        'claim type outside the four effect schemas 8\n'
        '(between-model comparison or scaling 5;\n'
        'correlation 1; rate without reference 1;\n'
        'equilibrium property 1)\n'
        'needs log-probabilities, not exposed 1\n'
        'exceeds depth rule 2; stimuli unobtainable 1'
    )
    rbox(5.70, 4.75, 5.30, 2.15, no_elig_txt)
    arrow(2.58, 5.85, 5.64, 5.85)

    fig.savefig(os.path.join(out_dir, 'ed_fig1_flow.pdf'), bbox_inches='tight')
    plt.close(fig)


def ed_fig2_coverage(data_dir, res_dir, out_dir):
    cells = pd.read_csv(os.path.join(res_dir, 'cells_scored.csv'))
    sc = pd.read_csv(os.path.join(res_dir, 'scored_primary.csv.gz'))
    claims = sorted(cells['claim_id'].unique())

    fig = plt.figure(figsize=(7.6, 6.4))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1.0], wspace=0.35)

    # a: 22 x 9 heatmap of lowest-condition scorable percentage
    ax = fig.add_subplot(gs[0])
    cols = [(m, v) for m in PANEL for v in ('v0', 'v1', 'v2')]
    mat = np.zeros((len(claims), len(cols)))
    na_mask = np.zeros_like(mat, dtype=bool)
    lookup = cells.set_index(['claim_id', 'model', 'variant'])
    for i, cid in enumerate(claims):
        for j, (m, v) in enumerate(cols):
            r = lookup.loc[(cid, m, v)]
            pmin = min(r['parse_c1'], r['parse_c0']) if pd.notna(r['parse_c0']) else r['parse_c1']
            mat[i, j] = 100 * pmin
            na_mask[i, j] = not bool(r['assessable'])

    im = ax.imshow(mat, cmap='Blues', vmin=0, vmax=100, aspect='auto')
    for i in range(len(claims)):
        for j in range(len(cols)):
            val = int(round(mat[i, j]))
            ax.text(j, i, str(val), ha='center', va='center', fontsize=7.2, color='white' if val >= 55 else 'black')
            if na_mask[i, j]:
                ax.add_patch(plt.Rectangle((j - 0.48, i - 0.48), 0.96, 0.96, fill=False, edgecolor=CRIMSON, lw=1.6, zorder=4))
    for x in (2.5, 5.5):
        ax.axvline(x, color='white', lw=2.2, zorder=3)
    ax.set_yticks(range(len(claims)))
    ax.set_yticklabels(claims, fontsize=7.8)
    ax.xaxis.tick_top()
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([v for _, v in cols], fontsize=7.8)
    for idx, m in enumerate(PANEL):
        ax.text(idx * 3 + 1, len(claims) + 0.35, PANEL_SHORT[m], ha='center', va='top', fontsize=8)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title('Coverage by cell (outlined = not assessable)', loc='left', pad=22)
    cb = fig.colorbar(im, ax=ax, orientation='horizontal', fraction=0.032, pad=0.075, aspect=25)
    cb.set_label('Scorable responses, lowest condition (%)')
    panel_tag(ax, 'a', dx=-0.18, dy=1.07)

    # b: Haiku 5.5 unscored responses by reason
    bx = fig.add_subplot(gs[1])
    hk = sc[sc['model'] == 'claude-haiku-5-5']
    reasons = [
        ('refusal', 'Refusal', CRIMSON),
        ('non_answer', 'Adjudicated non-answer', AMBER),
        ('provider_stop', 'Provider safety stop', DGREY),
        ('unparseable', 'Unparseable', SKY),
    ]
    ys = np.arange(len(claims))[::-1]
    totals = {r: int((hk['status'] == r).sum()) for r, _, _ in reasons}
    for y, cid in zip(ys, claims):
        sub = hk[hk['claim_id'] == cid]
        left = 0
        for rk, _, col in reasons:
            cnt = int((sub['status'] == rk).sum())
            if cnt:
                bx.barh(y, cnt, left=left, height=0.72, color=col, edgecolor='none')
                left += cnt
        bx.text(left + 1.5, y, f'{left}/{len(sub)}', va='center', fontsize=7.4)
    bx.set_yticks(ys)
    bx.set_yticklabels(claims, fontsize=7.8)
    bx.set_xlim(0, 135)
    bx.set_xlabel('Haiku 5.5 responses not scored')
    bx.set_title('Why Haiku 5.5 responses were not scored', loc='left', pad=22)
    bx.legend(handles=[Patch(facecolor=c, label=f'{lab} ({totals[rk]})') for rk, lab, c in reasons],
              loc='upper left', bbox_to_anchor=(-0.10, -0.09), ncol=2, handlelength=1.0, columnspacing=0.8, fontsize=7.5)
    panel_tag(bx, 'b', dx=-0.16, dy=1.07)

    fig.savefig(os.path.join(out_dir, 'ed_fig2_coverage.pdf'), bbox_inches='tight')
    plt.close(fig)


def ed_fig3_age(data_dir, res_dir, out_dir):
    rev = json.load(open(os.path.join(res_dir, 'results_summary.json'), encoding='utf-8'))
    cells = pd.read_csv(os.path.join(res_dir, 'cells_scored.csv'))
    claims = json.load(open(os.path.join(data_dir, 'claims', 'claims_all.json'), encoding='utf-8'))
    mm = pd.read_csv(os.path.join(data_dir, 'frame_and_census', 'model_meta.csv')).rename(columns={'model_id': 'model'})
    mm['rel'] = pd.to_datetime(mm['released'])

    # Midpoint release dates for pooled original studies (A08: 2020-06-11..2022-11-28; B15: 2023-11-06..2024-07-23)
    overrides = {'A08': '2021-09-04', 'B15': '2024-03-15'}
    cm = pd.DataFrame([
        dict(claim_id=c['claim_id'], orig_release_date=overrides.get(c['claim_id'], c['original']['model_release_date']))
        for c in claims if c.get('status') != 'not_replicable'
    ])
    A = M.v0(cells).merge(mm[['model', 'rel']], on='model').merge(cm, on='claim_id')
    A['dt'] = (A['rel'] - pd.to_datetime(A['orig_release_date'])).dt.days / 365.25
    fit = M.halflife_fit(A['C2'].to_numpy(float), A['dt'].to_numpy(float))

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 3.3), gridspec_kw=dict(width_ratios=[1.05, 0.92], wspace=1.08))

    # a: scatter + MLE decay curve
    g = A.groupby('claim_id').agg(dt=('dt', 'mean'), share=('C2', 'mean')).reset_index()
    rng = np.random.default_rng(20261018)
    jit = rng.uniform(-2.5, 2.5, len(g))
    ax.scatter(g['dt'], 100 * g['share'] + jit, color=NAVY, s=22, alpha=0.9, zorder=3)
    xs = np.linspace(2.1, 5.15, 100)
    ax.plot(xs, 100 * fit['p0'] * np.power(2.0, -xs * fit['lam']), color=CRIMSON, lw=1.6, zorder=4)
    ax.set_xlim(1.95, 5.3)
    ax.set_ylim(-8, 108)
    ax.set_xlabel('Original-model age at replication (years)')
    ax.set_ylabel('Panel models meeting C2 (%)')
    ax.set_title('No clear age association (exploratory)', loc='left')
    panel_tag(ax, 'a', dx=-0.18, dy=1.04)

    # b: decay rate by dating rule
    age = rev['age']
    rules = [
        ('Initial release dates', age['frozen_dates'], NAVY),
        ('Midpoint for pooled originals', age['midpoint_rule'], CRIMSON),
        ('Pooled originals excluded', age['no_pooled'], NAVY),
        ('A08 excluded', age['no_A08'], NAVY),
    ]
    yb = np.arange(len(rules))[::-1]
    bx.axvline(0, color='#666666', lw=0.8, zorder=1)
    for y, (_, d, col) in zip(yb, rules):
        bx.hlines(y, d['lam_ci'][0], d['lam_ci'][1], color=NAVY, lw=1.4, zorder=2)
        bx.scatter(d['lam'], y, color=col, s=36, zorder=3)
    bx.set_yticks(yb)
    bx.set_yticklabels([r[0] for r in rules], fontsize=8)
    bx.set_xlim(-0.65, 0.58)
    bx.set_xticks([-0.5, -0.25, 0.0, 0.25, 0.5])
    bx.set_xticklabels(['\u22120.5', '\u22120.25', '0', '0.25', '0.5'], fontsize=7.6)
    bx.set_xlabel('Decay rate \u03bb (per year)')
    bx.set_title('Decay rate by dating rule', loc='left')
    panel_tag(bx, 'b', dx=-0.55, dy=1.04)

    fig.savefig(os.path.join(out_dir, 'ed_fig3_age.pdf'), bbox_inches='tight')
    plt.close(fig)


def ed_fig4_eight_models(data_dir, res_dir, out_dir):
    rates = pd.read_csv(os.path.join(res_dir, 'secondary_models_rates.csv'))
    sec = pd.read_csv(os.path.join(res_dir, 'secondary_models_cells.csv'))
    cells = pd.read_csv(os.path.join(res_dir, 'cells_scored.csv'))

    short8 = {
        'claude-sonnet-4-6': 'Sonnet 4.6',
        'claude-opus-4-8': 'Opus 4.8',
        'claude-sonnet-5': 'Sonnet 5',
        'claude-opus-5': 'Opus 5',
        'claude-fable-5-1': 'Fable 5.1',
        'claude-opus-5-5': 'Opus 5.5',
        'claude-sonnet-5-5': 'Sonnet 5.5',
        'claude-haiku-5-5': 'Haiku 5.5',
    }
    rates['dt'] = pd.to_datetime(rates['released'])
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.8, 3.4), gridspec_kw=dict(width_ratios=[0.92, 1.12], wspace=0.52))

    # a: C2 rate vs release date
    for r in rates.itertuples():
        mk = 's' if r.thinking == 'adaptive' else 'o'
        col = NAVY if r.model in PANEL else SKY
        ax.scatter(r.dt, r.rate, marker=mk, s=52, facecolor=col, edgecolor=NAVY, lw=1.0, zorder=3)
        dx_pts, dy_pts = (5, 3)
        if r.model == 'claude-opus-5-5':
            dx_pts, dy_pts = (5, 2)
        elif r.model == 'claude-haiku-5-5':
            dx_pts, dy_pts = (4, 4)
        ax.annotate(short8[r.model], (r.dt, r.rate), xytext=(dx_pts, dy_pts), textcoords='offset points', fontsize=7.6)
    ax.set_ylim(25, 60)
    ax.set_xlim(pd.Timestamp('2026-01-20'), pd.Timestamp('2026-11-25'))
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[2, 4, 6, 8, 10]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b'))
    ax.set_xlabel('Release date (2026)')
    ax.set_ylabel('Claims meeting C2 (%)')
    ax.set_title('Similar rates across eight releases', loc='left')
    ax.legend(handles=[
        Line2D([], [], marker='o', ls='', color=DGREY, ms=6.5, label='Thinking disabled'),
        Line2D([], [], marker='s', ls='', color=DGREY, ms=6.5, label='Adaptive thinking'),
    ], loc='lower left', fontsize=7.8)
    panel_tag(ax, 'a', dx=-0.18, dy=1.04)

    # b: 8x8 C2 verdict agreement heatmap
    order8 = list(rates['model'])
    all8 = pd.concat([sec[sec['variant'] == 'v0'], cells[cells['variant'] == 'v0']], ignore_index=True)
    all8 = all8[all8['assessable'] == True]
    piv = all8.pivot_table(index='claim_id', columns='model', values='C2')
    mat = np.zeros((len(order8), len(order8)))
    for i, m1 in enumerate(order8):
        for j, m2 in enumerate(order8):
            if i == j:
                mat[i, j] = 100.0
            else:
                both = piv[[m1, m2]].dropna()
                mat[i, j] = 100.0 * (both[m1] == both[m2]).mean()
    im = bx.imshow(mat, cmap='Blues', vmin=40, vmax=100, aspect='equal')
    for i in range(len(order8)):
        for j in range(len(order8)):
            v = int(round(mat[i, j]))
            bx.text(j, i, str(v), ha='center', va='center', fontsize=7.2, color='white' if v >= 78 else 'black')
    labs8 = [short8[m] for m in order8]
    bx.set_xticks(range(len(order8)))
    bx.set_xticklabels(labs8, rotation=45, ha='right', fontsize=7.6)
    bx.set_yticks(range(len(order8)))
    bx.set_yticklabels(labs8, fontsize=7.6)
    for s in bx.spines.values():
        s.set_visible(True)
        s.set_linewidth(0.7)
    bx.set_title('Pairwise C2 agreement (assessable pairs)', loc='left')
    cb = fig.colorbar(im, ax=bx, fraction=0.046, pad=0.04)
    cb.set_label('Same C2 verdict (%)')
    panel_tag(bx, 'b', dx=-0.45, dy=1.04)

    fig.savefig(os.path.join(out_dir, 'ed_fig4_eight_models.pdf'), bbox_inches='tight')
    plt.close(fig)


def ed_fig5_xprov(data_dir, res_dir, out_dir):
    c8 = pd.read_csv(os.path.join(res_dir, 'cells_eight_models.csv'))
    N = json.load(open(os.path.join(res_dir, 'numbers_xprov.json'), encoding='utf-8'))
    labels = {k: str(v).replace('\u2013', '-').replace('\u2014', '--').replace('\u2019', "'").replace('\u2018', "'") for k, v in pd.read_csv(os.path.join(data_dir, 'scoring', 'claim_labels_v2.csv')).set_index('claim_id')['label'].to_dict().items()}
    fig = xprov_figure.draw(c8, N, None, labels, os.path.join(out_dir, 'ed_fig5_cross_provider.pdf'))
    plt.close(fig)


def main():
    root = os.getcwd()
    out_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(root, 'outputs')
    os.makedirs(out_dir, exist_ok=True)
    data_dir = os.path.join(root, 'data')
    res_dir = os.path.join(data_dir, 'results_v2')
    apply_style()

    builders = [
        ('fig1_census.pdf', fig1_census),
        ('fig2_forest.pdf', fig2_forest),
        ('fig3_rates.pdf', fig3_rates),
        ('fig4_effects.pdf', fig4_effects),
        ('fig5_models_wording.pdf', fig5_models_wording),
        ('ed_fig1_flow.pdf', ed_fig1_flow),
        ('ed_fig2_coverage.pdf', ed_fig2_coverage),
        ('ed_fig3_age.pdf', ed_fig3_age),
        ('ed_fig4_eight_models.pdf', ed_fig4_eight_models),
        ('ed_fig5_cross_provider.pdf', ed_fig5_xprov),
    ]
    for fname, fn in builders:
        fn(data_dir, res_dir, out_dir)
        print('Wrote', os.path.join(out_dir, fname))


if __name__ == '__main__':
    main()
