"""Extended Data Fig. 5: cross-provider extension (Amendment 2). Call draw(c8, N, R, path) after xprov_analysis."""
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from matplotlib.patches import Patch
from xprov_analysis import ALL8, DEV, SHORT, REASONING
import meta_v2 as M

OC_COL = {'replicated': '#1B4F72', 'inconclusive_compatible': '#AED6F1', 'smaller_undetected': '#F5CBA7', 'reversal': '#C0392B', 'na': '#FFFFFF'}
OC_LAB = {'replicated': '+ Replicated (C2)', 'inconclusive_compatible': 'Undetected, compatible', 'smaller_undetected': '< Undetected, smaller',
          'reversal': '\u2212 Significant reversal', 'na': 'Not assessable'}
OC_GLYPH = {'replicated': ('+', 'white'), 'reversal': ('\u2212', 'white'), 'smaller_undetected': ('<', '#5A3A1A')}
DEV_COL = {'Anthropic': '#7D3C98', 'OpenAI': '#117A65', 'Google': '#B9770E'}
MARK = {'off': 'o', 'low': 's', 'adaptive': '^'}


def draw(c8, N, R, labels, path, sizes=(9, 8, 7)):
    labels = {k: str(v).replace('\u2013', '-').replace('\u2014', '--').replace('\u2019', "'").replace('\u2018', "'") for k, v in labels.items()}
    v0 = c8[c8.variant == 'v0']
    order = v0.groupby('claim_id').d_orig.first().sort_values(ascending=False).index.tolist()
    fig = plt.figure(figsize=(7.15, 6.95))
    gs = fig.add_gridspec(2, 2, width_ratios=[0.95, 1], height_ratios=[1, 1], wspace=0.48, hspace=0.92,
                          left=0.36, right=0.99, top=0.95, bottom=0.18)
    # a: outcome heat map
    ax = fig.add_subplot(gs[:, 0])
    cmap_idx = {k: i for i, k in enumerate(OC_COL)}
    mat = np.full((len(order), len(ALL8)), cmap_idx['na'])
    for i, cid in enumerate(order):
        for j, m in enumerate(ALL8):
            r = v0[(v0.claim_id == cid) & (v0.model == m)]
            if len(r) and bool(r.assessable.iloc[0]):
                mat[i, j] = cmap_idx[r.outcome.iloc[0]]
    from matplotlib.colors import ListedColormap
    ax.imshow(mat, cmap=ListedColormap(list(OC_COL.values())), vmin=-0.5, vmax=len(OC_COL) - 0.5, aspect='auto')
    for i in range(len(order)):
        for j in range(len(ALL8)):
            if mat[i, j] == cmap_idx['na']:
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, hatch='///', edgecolor='#999999', lw=0))
            else:
                k = list(OC_COL)[mat[i, j]]
                if k in OC_GLYPH:
                    ax.text(j, i, OC_GLYPH[k][0], ha='center', va='center', color=OC_GLYPH[k][1], fontsize=sizes[2], fontweight='bold')
    ax.set_xticks(range(len(ALL8))); ax.set_xticklabels([SHORT[m] for m in ALL8], rotation=60, ha='right')
    for t, m in zip(ax.get_xticklabels(), ALL8):
        t.set_color(DEV_COL[DEV[m]])
    ax.set_yticks(range(len(order))); ax.set_yticklabels([f"{c}  {labels.get(c, c)}" for c in order], fontsize=sizes[2])
    for x in (2.5, 5.5):
        ax.axvline(x, color='black', lw=0.8)
    ax.set_xticks(np.arange(-0.5, len(ALL8)), minor=True); ax.set_yticks(np.arange(-0.5, len(order)), minor=True)
    ax.grid(which='minor', color='white', lw=0.6); ax.tick_params(which='minor', length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title('Outcome by claim and model', loc='left')
    ax.legend(handles=[Patch(facecolor=c, edgecolor='#999999', label=OC_LAB[k], hatch='///' if k == 'na' else None) for k, c in OC_COL.items()],
              loc='upper left', bbox_to_anchor=(-1.25, -0.22), ncol=3, frameon=False, fontsize=sizes[2], handlelength=1.2, columnspacing=1.0)
    # b: per-model rate with CI
    bx = fig.add_subplot(gs[0, 1])
    A = M.v0(c8)
    for j, m in enumerate(ALL8):
        g = A[A.model == m]
        gr = {k: v for k, v in g.groupby('claim_id')}
        bt = M.boot(sorted(gr), lambda I: float(np.mean([gr[i].C2.mean() for i in I])), b=2000)
        bx.errorbar(j, 100 * bt['est'], yerr=[[100 * (bt['est'] - bt['ci'][0])], [100 * (bt['ci'][1] - bt['est'])]], fmt=MARK[REASONING[m]],
                    color=DEV_COL[DEV[m]], ms=5, capsize=0, lw=1)
    bx.axhline(N['all8_c2_rate'], color='#6B6B6B', ls='--', lw=0.8)
    bx.set_xticks(range(len(ALL8))); bx.set_xticklabels([SHORT[m] for m in ALL8], rotation=60, ha='right')
    for t, m in zip(bx.get_xticklabels(), ALL8):
        t.set_color(DEV_COL[DEV[m]])
    bx.set_ylim(0, 100); bx.set_ylabel('Tests detecting the effect (%)')
    bx.set_title('C2 rate by model', loc='left')
    bx.legend(handles=[plt.Line2D([], [], marker=MARK[k], ls='', color='#444444', label=f'reasoning {k}') for k in ('off', 'low', 'adaptive')],
              loc='upper right', frameon=False, fontsize=sizes[2], handletextpad=0.2)
    bx.margins(x=0.06)
    # c: discordance
    cx = fig.add_subplot(gs[1, 1])
    kinds = [('within', 'Same\ndeveloper'), ('across', 'Different\ndevelopers'), ('wording', 'Wording\n(same model)')]
    for i, (k, lab) in enumerate(kinds):
        est, lo, hi = N[f'dis8_{k}'], N[f'dis8_{k}_lo'], N[f'dis8_{k}_hi']
        cx.bar(i, est, color='#1B4F72' if k != 'wording' else '#A0A0A0', width=0.6)
        cx.errorbar(i, est, yerr=[[est - lo], [hi - est]], color='black', lw=0.8, capsize=0)
        cnt = N['dis8_counts'][k]; cnt = f"{cnt[0]}/{cnt[1]}" if isinstance(cnt, (list, tuple)) else str(cnt)
        cx.text(i, hi + 2, cnt, ha='center', va='bottom', fontsize=sizes[2])
    cx.set_xticks(range(3)); cx.set_xticklabels([l for _, l in kinds], fontsize=sizes[2]); cx.set_xlabel('Pairs of models, or of wordings')
    cx.set_ylabel('C2 verdicts that differ (%)'); cx.set_ylim(0, max(N['dis8_across_hi'], N['dis8_within_hi']) + 12)
    cx.set_title(f"Verdict discordance ({N['dis8_claims']} claims)", loc='left')
    for a, l, dx in ((ax, 'a', -1.3), (bx, 'b', -0.3), (cx, 'c', -0.3)):
        a.text(dx, 1.03, l, transform=a.transAxes, fontweight='bold', fontsize=sizes[0] + 1, va='bottom')
    fig.savefig(path, bbox_inches='tight')
    return fig


if __name__ == '__main__':
    import json, os, sys
    root = os.getcwd()
    out_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(root, 'outputs', 'ed_fig5_cross_provider.pdf')
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    c8 = pd.read_csv(os.path.join(root, 'data', 'results_v2', 'cells_eight_models.csv'))
    N = json.load(open(os.path.join(root, 'data', 'results_v2', 'numbers_xprov.json'), encoding='utf-8'))
    labels = pd.read_csv(os.path.join(root, 'data', 'scoring', 'claim_labels_v2.csv')).set_index('claim_id').label.to_dict()
    draw(c8, N, None, labels, out_path)
    print('Wrote', out_path)
