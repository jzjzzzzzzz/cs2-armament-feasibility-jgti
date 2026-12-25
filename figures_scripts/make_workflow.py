"""Five-stage workflow figure (Fig. 1) for the JGTI revision."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch, Rectangle  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / 'figures_out'; OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 6, 'pdf.fonttype': 42})

NAVY, PANEL, EDGE, INK = '#1d3557', '#e6eef7', '#9db4cf', '#1b1b1b'
BLUE, ORANGE, RED, GREEN = '#2a6f97', '#d9822b', '#c0392b', '#3c8d5a'

STAGES = [
    ('Demo Collection\n& Parsing',
     ['30 source series', '6 per map, 5 maps', 'Patch 1.41.4.1 demos', 'External: 7 IEM +', '16 new-label series'],
     '1,293 retained\nside-round starts'),
    ('Wallet, Item &\nLedger Extraction',
     ['Per player: cash $c_i$,', 'primary, pistol, nades,', 'armor, helmet, kit', 'Buy/drop ledger', '→ registered payers'],
     'States + payer\nlabels'),
    ('Reference Targets\n& Query Building',
     ['Dev library (Mirage)', 'Leave-map-out library', 'Match side + cash band', 'Primary or full bundle', 'Helmet pricing $L$ / $D$'],
     '24,613 primary /\n57,940 bundle queries'),
    ('Feasibility\nTesting',
     ['Necessary tests', '$P \\supseteq M \\supseteq T \\supseteq W,C$', 'Exact allocation $O$', '(DFS + MILP check)', 'No-gift matching $N$'],
     'FFP, attainable\nmass by round type'),
    ('Funding Prediction\n& Downstream Use',
     ['Rules, logistic, MLP', 'Decoders $U,A,G,J$', 'Independent vs.', 'feasible loss', 'Pre-buy round-win model'],
     'Payer accuracy,\nNLL, log loss'),
]


def box(ax, x, y, w, h, fc, ec, r=1.2, lw=.6, z=1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={r}',
                                fc=fc, ec=ec, lw=lw, zorder=z))


def arrow(ax, x0, y0, x1, y1, c=NAVY):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle='-|>', mutation_scale=7,
                                 color=c, lw=1.0, zorder=3))


def mini_files(ax, cx, cy):
    for k in range(3):
        x, y = cx - 4 + 1.3 * k, cy - 2.2 + .9 * k
        ax.add_patch(Rectangle((x, y), 4.2, 4.4, fc='white', ec=NAVY, lw=.5, zorder=4 + k))
        for t in range(3):
            ax.plot([x + .6, x + 3.4], [y + 3.4 - t, y + 3.4 - t], color=EDGE, lw=.5, zorder=4 + k)
    ax.text(cx + 3.4, cy - .2, '.dem', fontsize=5.5, color=NAVY, weight='bold', ha='left', va='center')


def mini_wallets(ax, cx, cy):
    cash = [4.1, 1.2, 0.6, 3.0, 2.2]
    for k, c in enumerate(cash):
        x = cx - 5.2 + 2.2 * k
        ax.add_patch(Rectangle((x, cy - 2.6), 1.5, c * 1.2, fc=BLUE, ec='none', zorder=4))
        ax.add_patch(Circle((x + .75, cy - 3.5), .55, fc='white', ec=NAVY, lw=.5, zorder=4))
    ax.text(cx, cy + 2.9, 'five private wallets', fontsize=5, color=NAVY, ha='center', va='center')


def mini_targets(ax, cx, cy):
    rows = [['AK', 'AK', 'AWP', 'M4', '–'], ['AK', 'Mac', 'AK', '–', '–']]
    for r, row in enumerate(rows):
        for k, v in enumerate(row):
            x, y = cx - 5.5 + 2.2 * k, cy + .4 - 2.4 * r
            ax.add_patch(Rectangle((x, y), 2.1, 2.1, fc='white', ec=NAVY, lw=.4, zorder=4))
            ax.text(x + 1.05, y + 1.05, v, fontsize=3.8, ha='center', va='center', color=INK, zorder=5)
    ax.text(cx, cy + 3.6, 'reference endpoints', fontsize=5, color=NAVY, ha='center', va='center')


def mini_nested(ax, cx, cy):
    cy = cy - .6
    for k, (lab, rad, fc) in enumerate([('P', 4.6, '#f2d7bf'), ('M', 3.5, '#f7e6b8'), ('T', 2.4, '#cfe3cf'), ('O', 1.3, '#bcd4e6')]):
        ax.add_patch(Circle((cx - 1.5, cy), rad, fc=fc, ec=NAVY, lw=.4, zorder=4 + k))
        ax.text(cx - 1.5, cy + rad - (.6 if lab != 'O' else 1.3), lab, fontsize=5, ha='center', va='center',
                color=NAVY, weight='bold', zorder=9, style='italic')
    ax.add_patch(Circle((cx + 2.55, cy - 1.0), .35, fc=RED, ec='none', zorder=9))
    ax.annotate('false-\nfeasible', (cx + 2.7, cy - .8), (cx + 5.3, cy + 3.4), fontsize=4.6, color=RED,
                ha='center', va='center', zorder=9,
                arrowprops=dict(arrowstyle='-', color=RED, lw=.4))


def mini_payers(ax, cx, cy):
    ys = [2.6, 1.3, 0, -1.3, -2.6]
    for y in ys:
        ax.add_patch(Circle((cx - 4, cy + y), .55, fc=BLUE, ec='none', zorder=5))
    for y in ys[:3]:
        ax.add_patch(Circle((cx + 4, cy + y * 1.2), .55, fc=ORANGE, ec='none', zorder=5))
    for a, b, c in [(0, 0, NAVY), (3, 1, RED), (1, 2, NAVY)]:
        ax.plot([cx - 3.4, cx + 3.4], [cy + ys[a], cy + ys[b] * 1.2], color=c, lw=.7 if c == RED else .5, zorder=4)
    ax.text(cx - 4, cy + 4.1, 'payers', fontsize=4.6, ha='center', color=NAVY)
    ax.text(cx + 4, cy + 4.1, 'requested', fontsize=4.6, ha='center', color=NAVY)


MINIS = [mini_files, mini_wallets, mini_targets, mini_nested, mini_payers]


def main():
    fig = plt.figure(figsize=(7.16, 2.75))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 40)
    ax.axis('off')
    w, gap, x0 = 17.2, 3.0, 1.0
    for k, (title, bullets, output) in enumerate(STAGES):
        x = x0 + k * (w + gap)
        ax.text(x + w / 2, 38.4, f'STAGE {k + 1}', fontsize=6.5, weight='bold', ha='center', va='center', color=NAVY)
        box(ax, x, 31.0, w, 6.2, NAVY, NAVY)
        ax.text(x + w / 2, 34.1, title, fontsize=6.3, weight='bold', ha='center', va='center', color='white',
                linespacing=1.1)
        box(ax, x, 7.6, w, 22.6, PANEL, EDGE)
        for j, b in enumerate(bullets):
            ax.text(x + 1.0, 28.6 - 2.15 * j, b, fontsize=5.6, ha='left', va='center', color=INK)
        MINIS[k](ax, x + w / 2, 13.0)
        box(ax, x + 1.2, .6, w - 2.4, 5.4, NAVY, NAVY, r=.8)
        ax.text(x + w / 2, 3.3, output, fontsize=5.6, weight='bold', ha='center', va='center', color='white',
                linespacing=1.1)
        arrow(ax, x + w / 2, 7.5, x + w / 2, 6.1)
        if k < 4:
            arrow(ax, x + w + .2, 34.1, x + w + gap - .2, 34.1)
            arrow(ax, x + w + .2, 18.9, x + w + gap - .2, 18.9, c=EDGE)
    fig.savefig(OUT / 'fig0_workflow.pdf', metadata={'CreationDate': None, 'ModDate': None})


if __name__ == '__main__':
    main()
