"""Figures 2, 3, 6 and 7 from archived estimates. File numbering follows the original study."""
import json
import os
from pathlib import Path

os.environ.setdefault('MPLBACKEND', 'Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.text import Text
import numpy as np

REV = Path(__file__).resolve().parents[1]
OUT = REV / 'figures_out'
FONT = 'STIXGeneral'
BLUE, ORANGE, TEAL, PURPLE, GRAY = '#0072B2', '#D55E00', '#009E73', '#7C5198', '#656B70'
COLORS = dict(P=BLUE, M=ORANGE, T=TEAL, WC='#56B4E9', O=PURPLE, N=GRAY)
AUDIT = {}


def read(name):
    return json.loads((REV / 'data/figures' / name).read_text())


def style(grid=True):
    plt.rcParams.update({'font.family': FONT, 'font.size': 8, 'mathtext.fontset': 'stix',
        'axes.labelsize': 8, 'axes.titlesize': 8, 'axes.linewidth': .65,
        'axes.spines.top': False, 'axes.spines.right': False,
        'xtick.labelsize': 8, 'ytick.labelsize': 8, 'xtick.major.size': 2.5,
        'ytick.major.size': 2.5, 'legend.fontsize': 8, 'legend.frameon': False,
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
        'svg.hashsalt': 'CS2-feasibility-v8', 'savefig.facecolor': 'white'})



    plt.rcParams.update({'axes.grid': grid, 'axes.grid.axis': 'x', 'grid.color': '#d9d9d9',
                         'grid.linestyle': '--', 'grid.linewidth': .45, 'axes.axisbelow': True,
                         'legend.frameon': True, 'legend.framealpha': .92, 'legend.edgecolor': '#cccccc',
                         'legend.fancybox': False})


def save(fig, name):
    fig.savefig(OUT / (name + '.pdf'), metadata={'Author': None, 'CreationDate': None, 'ModDate': None})
    plt.close(fig)


def fig2():
    values = read('manuscript_values.json')['primary']['original']['accepted']
    capacity = next(r for r in read('capacity_validation.json')['metrics'] if
                    (r['cohort'], r['scenario'], r['schedule']) ==
                    ('original', 'categories/armor_kit_counts/matched_context', 'L'))
    fig, ax = plt.subplots(figsize=(3.5, 1.95))
    fig.subplots_adjust(left=.10, right=.83, bottom=.31, top=.84)
    labels = ['P', 'M', 'T', 'WC', 'O', 'N']
    bars = [capacity['metrics']['W']['accepted'] if k == 'WC' else values['L_' + k] for k in labels]
    assert capacity['metrics']['W'] == capacity['metrics']['C']
    ax.barh(range(6), bars, color=[COLORS[k] for k in labels], height=.61)
    ax.set_yticks(range(6), ['P', 'M', 'T', 'W/C', 'O', 'N'])
    ax.invert_yaxis()
    ax.set_xlim(0, 22500)
    ax.set_xticks([0, 10000, 20000], ['0', '10,000', '20,000'])
    ax.set_xlabel('Accepted queries (unweighted count)', labelpad=3)
    ax.spines['left'].set_visible(False)
    ax.tick_params(axis='y', length=0)
    for i, value in enumerate(bars):
        ax.text(value + 250, i, f'{value:,}', va='center')
    fig.text(.50, .965, r'$N\subseteq O\subseteq C\subseteq W\subseteq T\subseteq M\subseteq P$', ha='center', va='top', fontsize=10)
    fig.text(.50, .035, r'$T\setminus W$: 3     $W\setminus O$: 54     $O\setminus N$: 833', ha='center')
    save(fig, 'fig2_hierarchy')


def fig3():
    records = read('series_rates.json')
    extra=read('new_configuration_series.json')
    ext=next(r for r in read('new_configuration.json') if r['scenario']=='categories/armor_kit_counts/matched_context')
    primary = read('manuscript_values.json')['primary']
    maps = ['de_ancient', 'de_dust2', 'de_inferno', 'de_mirage', 'de_nuke', 'de_anubis', 'de_overpass']
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.95), sharey=True)
    fig.subplots_adjust(left=.12, right=.985, bottom=.16, top=.83, wspace=.26)
    for ax, key, title, letter in zip(axes, 'PMT', ['Pooled money', 'Per-type', 'Cumulative capacity'], 'abc'):
        col = COLORS[key]
        max_v = 0.
        for y, m in enumerate(maps):
            rs = sorted([r for r in records if r['map_name'] == m and r['cohort'] == 'original'], key=lambda r: r['demo_id'])
            if rs:
                vals = [100 * r[f'L_{key}_FFP'] for r in rs]
                ax.scatter(vals, y + np.linspace(-.18, .18, len(rs)), s=15, c=col, edgecolors='none', zorder=3)
                max_v = max(max_v, *vals)
            for r in records:
                if r['map_name'] == m and r['cohort'] == 'iem_rio':
                    v = 100 * r[f'L_{key}_FFP']
                    ax.scatter([v], [y + .29], marker='D', s=24, facecolors='white', edgecolors='black', linewidths=.75, zorder=4, clip_on=False)
                    max_v = max(max_v, v)
            rr=sorted([r for r in extra if r['map_name']==m],key=lambda r:r['demo_id'])
            for offset,r in zip(np.linspace(-.38,-.23,len(rr)),rr):
                v=100*r[f'L_{key}_FFP'];max_v=max(max_v,v)
                ax.scatter(v,y+offset,marker='^',s=22,facecolor='white',edgecolor=col,linewidth=.8,zorder=4,clip_on=False)
        stat = primary['original']['FFP'][key]
        lo, hi = np.array(stat['interval']) * 100
        mean = stat['estimate'] * 100
        ax.errorbar(mean, 7.45, xerr=[[mean - lo], [hi - mean]], fmt='o', color=col, ms=4, capsize=2.5, lw=1)
        ax.scatter(primary['iem_rio']['FFP'][key]['estimate'] * 100, 8.30, marker='D', s=26, facecolor='white', edgecolor='black', zorder=4)
        ax.scatter(ext[f'L_{key}_FFP']['event_balanced']*100,9.15,marker='^',s=27,facecolor='white',edgecolor=col,zorder=4)
        lim = 25 if key == 'P' else (max(3., np.ceil(max_v * 2) / 2) if key == 'M' else max(1.6, np.ceil(max_v * 5) / 5))
        ax.set_xlim(-lim * .025, lim * 1.025)
        ax.set_xticks(np.arange(0, lim + .001, 5 if key == 'P' else (2 if key == 'M' else .5)))
        ax.set_ylim(9.65, -.6)
        ax.set_xlabel('Accepted-query FFP (%)')
        ax.set_yticks(list(range(7)) + [7.45, 8.30,9.15], [m[3:].capitalize() for m in maps] + ['Source mean', 'IEM mean','New-label mean'])
        ax.tick_params(axis='y', length=0)
        ax.spines['left'].set_visible(False)
        ax.set_title(f'{letter}   {key}: {title}', loc='left', pad=9, fontweight='bold')
    handles = [Line2D([], [], marker='o', lw=0, color=GRAY, ms=4, label='Source: 30 series'),
               Line2D([], [], marker='D', lw=0, mfc='white', mec='black', ms=4, label='IEM: 7 series'),
               Line2D([], [], marker='^',lw=0,mfc='white',mec=GRAY,ms=4,label='New labels: 16 series')]
    fig.legend(handles=handles, ncol=3, loc='upper center', bbox_to_anchor=(.54, 1.01), columnspacing=1.5)
    save(fig, 'fig3_series_maps')


def fig5():
    trace=[]
    learned, challenge = read('payer_learning.json'), read('payer_challenge.json')
    lookup = {(r['cohort'], r['model']): r for r in learned['summaries'] if r['decoder'] == 'J'}
    lookup.update({(r['cohort'], r['rule']): r for r in challenge['summaries']})
    neural=read('paired_neural.json')
    lookup.update({(r['cohort'],'paired_'+r['model']):r for r in neural['summaries'] if r['decoder']=='J'})
    for row in read('new_funding.json'):
        if row['decoder'] not in ['J','H']:continue
        model=row['model'].removeprefix('original_').removeprefix('rule/')
        lookup['new',model]={m:{'estimate':row[m]['event_balanced'],'interval':None} for m in ['unit_accuracy','whole_plan_agreement','transfer_edge_f1']}
    for row in read('new_probabilities.json'):
        lookup['new',row['model']]['conditional_nll']={'estimate':row['conditional_nll']['event_balanced'],'interval':None}
    for row in read('donor_summary.json'):
        if row['model'] in ['donor2','donor4']:
            lookup['new' if row['cohort']=='multievent' else row['cohort'],row['model']]=row
    for row in read('linear_summaries.json'):
        if row['model'].startswith('linear_'):
            lookup['new' if row['cohort']=='multievent' else row['cohort'],row['model']]=row
    models=['min_gifts_then_spare','logistic/request_wallets','mlp/request_wallets',
            'donor4','linear_independent','linear_feasible','paired_independent','paired_feasible']
    names=['Spare-donor rule*','BCE linear / wallets','BCE MLP / wallets','4-param donor',
           'Conditional linear / I','Conditional linear / F','Categorical MLP / I','Categorical MLP / F']
    colors=[GRAY,BLUE,ORANGE,BLUE,PURPLE,TEAL,PURPLE,TEAL]
    fig=plt.figure(figsize=(7.16,3.00))
    axes=[fig.add_axes(rect) for rect in [[.18,.20,.215,.63],[.46,.20,.215,.63],[.79,.20,.195,.63]]]
    def points(ax,model,y,color,metric,scale):
        for cohort,offset in [('original',-.17),('iem_rio',0),('new',.17)]:
            stat=lookup[cohort,model][metric];v=scale*stat['estimate']
            trace.append(dict(cohort=cohort,model=model,metric=metric,scale=scale,
                              estimate=stat['estimate'],interval=stat['interval']))
            if cohort=='original':
                lo,hi=np.array(stat['interval'])*scale
                ax.errorbar(v,y+offset,xerr=[[v-lo],[hi-v]],fmt='o',color=color,ms=3.7,lw=.8,capsize=2)
            else:
                ax.scatter(v,y+offset,marker='D' if cohort=='iem_rio' else '^',s=23,
                           facecolor='white',edgecolor=color,linewidth=.9,zorder=3)
    for ax,metric,title,letter,limits,ticks in zip(axes[:2],['unit_accuracy','transfer_edge_f1'],
            ['Payer accuracy','Transfer-edge F1'],'ab',[(89.5,96),(30,71)],[[90,92,94,96],[30,40,50,60,70]]):
        for y,(model,color) in enumerate(zip(models,colors)):points(ax,model,y,color,metric,100)
        ax.set_ylim(7.55,-.55);ax.set_xlim(*limits);ax.set_xticks(ticks)
        ax.set_yticks(range(8),names if ax is axes[0] else ['']*8)
        ax.spines['left'].set_visible(False);ax.set_xlabel('Balanced mean (%)')
        ax.set_title(f'{letter}   {title}',loc='left',pad=9,fontweight='bold')
    ax=axes[2]
    for y,(model,color) in enumerate(zip(['donor2','donor4','linear_independent','linear_feasible','paired_independent','paired_feasible'],[BLUE,BLUE,PURPLE,TEAL,PURPLE,TEAL])):
        points(ax,model,y,color,'conditional_nll',1)
    ax.set_ylim(5.55,-.55);ax.set_xlim(.17,.33);ax.set_xticks([.18,.22,.26,.30])
    ax.set_yticks(range(6),['2-param','4-param','Linear / I','Linear / F','MLP / I','MLP / F'])
    ax.spines['left'].set_visible(False);ax.set_xlabel('Nats / requested unit')
    ax.set_title('c   Conditional NLL',loc='left',pad=9,fontweight='bold')
    fig.legend(handles=[Line2D([],[],marker='o',color=GRAY,lw=0,ms=4,label='Original: mean + interval'),
                        Line2D([],[],marker='D',mfc='white',mec=GRAY,lw=0,ms=4,label='IEM'),
                        Line2D([],[],marker='^',mfc='white',mec=GRAY,lw=0,ms=4,label='New labels')],
               loc='upper center',bbox_to_anchor=(.57,1.01),ncol=3)
    fig.text(.57,.035,'* Post-outcome rule; I/F contrasts hold the scorer family fixed',ha='center',fontsize=8)
    save(fig,'fig5_funding')
    (OUT/'funding_plot_values.json').write_text(json.dumps(trace,indent=2)+'\n')


def fig6():
    data = {r['scenario']: r for r in read('factorial_rates.json')}
    capacity = {r['scenario']: r for r in read('capacity_validation.json')['metrics']
                if r['cohort'] == 'original' and r['schedule'] == 'L'}
    specs = [('categories', 'armor_kit_counts', 'Families / body + kit'),
             ('exact_weapons', 'armor_kit_counts', 'Exact / body + kit'),
             ('merged_assault', 'armor_kit_counts', 'Merged / body + kit'),
             ('categories', 'private_bundles', 'Families / private profiles'),
             ('exact_weapons', 'private_bundles', 'Exact / private profiles'),
             ('merged_assault', 'private_bundles', 'Merged / private profiles'),
             ('categories', 'none', 'Families / no private gear'),
             ('exact_weapons', 'none', 'Exact / no private gear'),
             ('merged_assault', 'none', 'Merged / no private gear')]
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.70), sharey=True)
    fig.subplots_adjust(left=.285, right=.985, bottom=.22, top=.82, wspace=.20)
    for ax, context, title, letter in zip(axes, ['matched_context', 'ALL'], ['Cash-band matched', 'Unconditional'], 'ab'):
        arr = np.array([[100 * capacity[f'{v}/{p}/{context}']['metrics'][b]['estimate'] for b in 'PMTWC'] for v, p, _ in specs])
        for row, (v, p, _) in enumerate(specs):
            assert np.allclose(arr[row, :3], [100 * data[f'{v}/{p}/{context}'][f'L_{b}_FFP']['estimate'] for b in 'PMT'], atol=1e-12, rtol=0)
        # Per-column color scaling improves contrast; numbers carry the common percentage units.
        normalized = arr / np.array([20., 3., .65, .65, .65])
        ax.imshow(normalized, vmin=0, vmax=1, cmap='Blues', aspect='auto', interpolation='none')
        for row in range(9):
            for col in range(5):
                ax.text(col, row, f'{arr[row, col]:.2f}', ha='center', va='center', fontsize=8,
                        color='white' if normalized[row, col] > .58 else 'black')
        ax.set_xticks(range(5), list('PMTWC'))
        ax.set_yticks(range(9), [s[2] for s in specs])
        ax.tick_params(length=0, pad=5)
        ax.set_title(f'{letter}   {title}', loc='left', pad=10, fontweight='bold')
        ax.set_xlabel('')
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.text(.64, .965, '18 settings; optimistic private-profile prices', ha='center', va='top')
    fig.text(.64, .105, 'Series-balanced FFP (%)', ha='center', fontsize=8)
    fig.text(.64, .025, 'Color ranges: P 0-20%; M 0-3%; T/W/C 0-0.65%', ha='center', fontsize=8)
    save(fig, 'fig6_sensitivity')



if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    for draw, grid in [(fig2, True), (fig3, True), (fig5, True), (fig6, False)]:
        style(grid)
        draw()
