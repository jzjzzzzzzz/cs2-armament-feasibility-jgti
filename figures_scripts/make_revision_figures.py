"""Figures for the JGTI revision (new experiments only). Inputs: research/jgti_revision_20261208."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

R = Path(__file__).resolve().parents[1] / 'research/jgti_revision_20261208'
OUT = Path(__file__).resolve().parents[1] / 'figures_out'; OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.family': 'STIXGeneral', 'mathtext.fontset': 'stix', 'font.size': 8,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': .6,
                     'xtick.major.width': .6, 'ytick.major.width': .6, 'pdf.fonttype': 42,
                     # reference-paper look: light dashed grid, framed legends, bold panel titles
                     'axes.grid': True, 'grid.color': '#d9d9d9', 'grid.linestyle': '--', 'grid.linewidth': .45,
                     'axes.axisbelow': True, 'legend.frameon': True, 'legend.framealpha': .92,
                     'legend.edgecolor': '#cccccc', 'legend.fancybox': False, 'axes.titleweight': 'bold'})
BLUE, ORANGE, GREY = '#2a6f97', '#d9822b', '#8a8a8a'


def fig_bundle():
    s = json.loads((R / 'e1_v1/summary.json').read_text())
    x = json.loads((R / 'e1_v1/realized.json').read_text())
    fig, ax = plt.subplots(1, 3, figsize=(7.16, 2.15), gridspec_kw=dict(width_ratios=[1.1, 1.1, 1.3]))
    # a: FFP by test, primary vs full (dev library) + leave-map-out
    tests = ['P', 'M', 'T']
    for k, (name, col, lab, off) in enumerate([('dev/primary/counts', BLUE, 'Primary only', -.2),
                                               ('dev/full/counts', ORANGE, 'Full bundle', 0),
                                               ('dev/full/counts/flash2', GREY, 'Full, 2 flashes', .2)]):
        for i, t in enumerate(tests):
            v = s['ffp'][name][t]
            ax[0].errorbar(i + off, 100 * v['estimate'], yerr=[[100 * (v['estimate'] - v['interval'][0])], [100 * (v['interval'][1] - v['estimate'])]],
                           fmt='o', ms=3.5, color=col, capsize=1.5, lw=.8, label=lab if i == 0 else None)
    ax[0].set_yscale('log'); ax[0].set_xticks(range(3)); ax[0].set_xticklabels(['$P$', '$M$', '$T$'])
    ax[0].set_ylabel('Series-balanced FFP (%)'); ax[0].set_title('a  False-feasible proportion', loc='left', fontsize=8)
    ax[0].legend(fontsize=6.5, loc='lower left')
    # b: pooled FFP by realized buy type
    types = ['pistol', 'eco', 'force', 'full']
    for name, col, off, lab in [('dev/primary/counts', BLUE, -.15, 'Primary only'), ('dev/full/counts', ORANGE, .15, 'Full bundle')]:
        for i, t in enumerate(types):
            v = x['ffp'][name]['P'][t]
            ax[1].bar(i + off, 100 * v['estimate'], width=.3, color=col, label=lab if i == 0 else None)
            ax[1].text(i + off, 100 * v['estimate'] + .4, f"{100 * v['estimate']:.1f}", ha='center', va='bottom', fontsize=5.2)
    ax[1].set_xticks(range(4)); ax[1].set_xticklabels(['Pistol', 'Eco', 'Force', 'Full']); ax[1].grid(axis='x', visible=False)
    ax[1].set_ylabel('Pooled-money FFP (%)'); ax[1].set_title('b  $P$ errors by realized buy', loc='left', fontsize=8)
    ax[1].legend(fontsize=6.5)
    # c: attainable share with and without gifting, full bundle
    for i, t in enumerate(types):
        o, n = x['ffp']['dev/full/counts']['O_N_share_' + t]
        po, pn = x['ffp']['dev/primary/counts']['O_N_share_' + t]
        ax[2].plot([i - .12, i - .12], [100 * pn, 100 * po], color=BLUE, lw=1.6)
        ax[2].plot([i + .12, i + .12], [100 * n, 100 * o], color=ORANGE, lw=1.6)
        ax[2].plot(i - .12, 100 * po, 'o', color=BLUE, ms=3.5); ax[2].plot(i - .12, 100 * pn, 's', color=BLUE, ms=3, mfc='white')
        ax[2].plot(i + .12, 100 * o, 'o', color=ORANGE, ms=3.5); ax[2].plot(i + .12, 100 * n, 's', color=ORANGE, ms=3, mfc='white')
    ax[2].plot([], [], 'ko', ms=3.5, label='With gifting ($O$)'); ax[2].plot([], [], 'ks', ms=3, mfc='white', label='No gifting ($N$)')
    ax[2].set_xticks(range(4)); ax[2].set_xticklabels(['Pistol', 'Eco', 'Force', 'Full']); ax[2].set_ylim(0, 105)
    ax[2].set_ylabel('Attainable target mass (%)'); ax[2].set_title('c  Value of transfers', loc='left', fontsize=8)
    ax[2].legend(fontsize=6.5, loc='lower right')
    fig.tight_layout(w_pad=1.2)
    fig.savefig(OUT / 'fig7_bundle.pdf', metadata={'CreationDate': None, 'ModDate': None})


def fig_training():
    s = json.loads((R / 'e2e3_v1/summary.json').read_text())
    c = s['e3_curves']
    fig, ax = plt.subplots(1, 2, figsize=(7.16, 1.95))
    for obj, col in [('independent', BLUE), ('feasible', ORANGE)]:
        tr = c[f'{obj}/train_cond_nll'] if obj == 'feasible' else c[f'{obj}/train_indep_nll']
        te = c[f'{obj}/test_cond_nll']
        ep = [int(e) for e in te if int(e) >= 10]
        ax[0].plot(ep, [tr[str(e)] for e in ep], color=col, lw=.9, ls='--', label=f'{obj.capitalize()}: own training loss')
        ax[1].plot(ep, [te[str(e)] for e in ep], color=col, lw=1.1, label=f'{obj.capitalize()} objective')
    for a in ax:
        a.axvline(300, color=GREY, lw=.6, ls=':')
        a.axvspan(30, 90, color=GREY, alpha=.15, lw=0)
        a.set_xlabel('Epoch')
    ax[0].set_yscale('log'); ax[1].set_ylim(.17, .30)
    ax[1].text(95, .292, 'early-stop epochs', fontsize=6.5, color='#555555')
    ax[1].text(305, .175, 'fixed budget', fontsize=6.5, color='#555555')
    ax[0].set_ylabel('nats / unit'); ax[0].set_title('a  Training loss (own objective)', loc='left', fontsize=8)
    ax[1].set_ylabel('Held-out conditional NLL'); ax[1].set_title('b  Held-out map folds (diagnostic only)', loc='left', fontsize=8)
    ax[0].legend(fontsize=6.5); ax[1].legend(fontsize=6.5)
    fig.tight_layout(w_pad=1.5)
    fig.savefig(OUT / 'fig8_training.pdf', metadata={'CreationDate': None, 'ModDate': None})


if __name__ == '__main__':
    fig_bundle()
    if (R / 'e2e3_v1/summary.json').exists() and 'e3_curves' in json.loads((R / 'e2e3_v1/summary.json').read_text()):
        fig_training()
    print('ok')
