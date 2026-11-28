"""Figures of the analysis. Every figure is drawn from a tab-separated table written by the tool of its analysis.

    eer           EER of every attacker and system with its confidence interval (table of eer_statistics.py).
                  Bars: 90 % confidence interval (bootstrap over the enrollment speakers); the gray band marks
                  chance (50 %) +- 5 points. Marks above a point: ``≈`` EER equivalent to chance (TOST, Holm):
                  the defense holds; ``*`` EER significantly below 50 % (Holm): the attack works. A hollow marker
                  has neither: the result is inconclusive.
    fusion        EER reduction by the fusion of the attackers over the best single attacker, and the reduction
                  if the attackers were unrelated (table of fusion.py), one panel per set of attackers
    scatter       scores of two attackers on the trials both scored, one panel per system. --values is here the
                  list of runs (system, attacker, trials, scores) with two attackers per system; the scores are in
                  units of the standard deviation of the nontarget scores, r is the Pearson correlation
    association   rho_dc of two attackers per system for the pretrained and the fine-tuned (semi-informed) ASV
                  model (columns system, language, pretrained, fine_tuned; the row of the system ``original``
                  gives the dashed line), one panel per language

Rows are drawn in the order of the table.

Example:
    python -m evaluation.privacy.analysis.visualization eer --values eer.tsv --out eer.png
"""
from argparse import ArgumentParser, RawDescriptionHelpFormatter

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

from .scores import read_scores

COLORS = ['#0072b2', '#d55e00', '#009e73', '#e69f00', '#56b4e9', '#cc79a7']
MARKERS = ['o', 's', '^', 'D', 'v', 'P']
LANGUAGES = {'libri': 'English (LibriSpeech)', 'en': 'English', 'de': 'German', 'es': 'Spanish', 'fr': 'French'}
PRETRAINED, FINE_TUNED = '#2a6fb0', '#d9661f'
ALPHA = 0.05


def plot_eer(values, out_file, label='Anonymization system'):
    systems = list(dict.fromkeys(values['system']))
    attackers = list(dict.fromkeys(values['attacker']))
    width = 0.6 / max(len(attackers) - 1, 1)

    fig, ax = plt.subplots(figsize=(1.6 + 1.25 * len(systems), 4.6))
    ax.axhspan(45, 55, color='#e0e0e0', zorder=0, label='Chance ±5')
    ax.axhline(50, color='#5d6675', lw=1, ls='--', zorder=1)
    for j, attacker in enumerate(attackers):
        color, marker = COLORS[j % len(COLORS)], MARKERS[j % len(MARKERS)]
        ax.scatter([], [], s=70, color=color, marker=marker, label=attacker)
        for row in values[values['attacker'] == attacker].itertuples():
            x = systems.index(row.system) + (j - (len(attackers) - 1) / 2) * width
            equivalent, below = row.p_equivalent < ALPHA, row.p_below < ALPHA
            ax.errorbar(x, row.EER, yerr=[[row.EER - row.ci_low], [row.ci_high - row.EER]], color=color, capsize=3,
                        lw=1.5, zorder=2)
            ax.scatter(x, row.EER, s=70, marker=marker, edgecolor=color, linewidth=1.5, zorder=3,
                       color=color if equivalent or below else 'white')
            ax.text(x, row.ci_high + 1, '≈' * equivalent + '*' * below, ha='center', fontsize=11)
    ax.set_xticks(range(len(systems)), systems, fontsize=12)
    ax.set_ylim(0, 62)
    ax.set_xlabel(label, fontsize=12)
    ax.set_ylabel('EER (%)  [higher = harder to link]', fontsize=12)
    for spine in ('top', 'right'):
        ax.spines[spine].set_visible(False)
    ax.legend(ncol=len(attackers) + 1, loc='lower center', bbox_to_anchor=(0.5, 1.0), frameon=False, fontsize=11)
    fig.text(0.01, 0.01, 'Bars: 90% speaker-bootstrap CI.  ≈: equivalent to chance (TOST, Holm).  '
                         '*: EER significantly < 50% (Holm).  Hollow: inconclusive.', fontsize=9)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out_file, dpi=200)


def plot_fusion(values, out_file, label='EER reduction (points)'):
    systems = list(dict.fromkeys(values['system']))
    sets = list(dict.fromkeys(values['attackers']))
    gain = (values['single'] - values['fused']).clip(lower=0)
    possible = (values['single'] - values['unrelated']).clip(lower=0)

    fig, axes = plt.subplots(1, len(sets), figsize=(3.6 * len(sets), 1.5 + 0.48 * len(systems)), sharex=True,
                             sharey=True, squeeze=False)
    for ax, attacker_set in zip(axes[0], sets):
        rows = values['attackers'] == attacker_set
        y = [systems.index(system) for system in values['system'][rows]]
        ax.barh(y, possible[rows], height=0.6, color='white', edgecolor='#5d6675', linewidth=1.2,
                label='if the attackers were unrelated')
        ax.barh(y, gain[rows], height=0.6, color=COLORS[0], label='of the fusion over the best single attacker')
        for i, row, end in zip(y, values[rows].itertuples(), pd.concat([gain, possible], axis=1).max(axis=1)[rows]):
            ax.text(end + 0.15, i, f'{row.best} {row.single:.1f} → {row.fused:.1f}', va='center', fontsize=9,
                    color='#3c4350')
        ax.set_title(attacker_set, fontsize=12, loc='left')
        ax.grid(axis='x', color='#e6e8ec')
        ax.set_axisbelow(True)
        ax.tick_params(axis='y', length=0)
        for spine in ('top', 'right', 'left'):
            ax.spines[spine].set_visible(False)
    axes[0][0].set_xlim(0, possible.max() + 3.5)
    axes[0][0].set_yticks(range(len(systems)), systems, fontsize=12)
    axes[0][0].invert_yaxis()
    fig.supxlabel(label, fontsize=12)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles[::-1], labels[::-1], ncol=2, loc='upper center', frameon=False, fontsize=11,
               title='EER reduction', title_fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.savefig(out_file, dpi=200)


def plot_scatter(runs, out_file, label=None, nontargets=4000):
    systems = list(dict.fromkeys(runs['system']))
    fig, axes = plt.subplots(1, len(systems), figsize=(3.6 * len(systems), 4.0), squeeze=False)
    for ax, system in zip(axes[0], systems):
        a, b = runs[runs['system'] == system].itertuples()
        trials = read_scores(a.trials, a.scores, name='a').merge(read_scores(b.trials, b.scores, name='b'))
        target = trials['label'] == 'target'
        for name in ('a', 'b'):  # in units of the standard deviation of the nontarget scores
            trials[name] = (trials[name] - trials[name][~target].mean()) / trials[name][~target].std()
        r = [trials[rows][['a', 'b']].corr().iloc[0, 1] for rows in (target, ~target)]
        for rows, color, name in ((~target, '#9aa1ab', 'nontarget'), (target, COLORS[1], 'target')):
            points = trials[rows].sample(min(nontargets, rows.sum()), random_state=0)
            ax.scatter(points['a'], points['b'], s=5, color=color, alpha=0.5, linewidths=0, label=name)
        ax.set_title(f'{system}\nr = {r[0]:.2f} (target), {r[1]:.2f} (nontarget)', fontsize=11)
        ax.set_xlabel(f'{a.attacker} score', fontsize=11)
        ax.set_ylabel(f'{b.attacker} score', fontsize=11)
        for spine in ('top', 'right'):
            ax.spines[spine].set_visible(False)
    axes[0][0].legend(frameon=False, fontsize=10, markerscale=3, loc='upper left')
    fig.tight_layout()
    fig.savefig(out_file, dpi=200)


def plot_association(values, out_file, label=r'Association of the two attackers ($\rho_{\mathrm{dc}}$)', baselines=0):
    original = values[values['system'] == 'original'].set_index('language')['pretrained']
    values = values[values['system'] != 'original']
    systems = list(dict.fromkeys(values['system']))
    languages = list(dict.fromkeys(values['language']))

    upper = max(0.40, values[['pretrained', 'fine_tuned']].max().max() + 0.04)
    fig, axes = plt.subplots(1, len(languages), figsize=(max(7, 3.25 * len(languages)), 1.4 + 0.39 * len(systems)),
                             sharey=True, squeeze=False)
    for ax, language in zip(axes[0], languages):
        rows = values[values['language'] == language].set_index('system')
        for i, system in enumerate(systems):
            pretrained, fine_tuned = rows.loc[system, 'pretrained'], rows.loc[system, 'fine_tuned']
            ax.plot([pretrained, fine_tuned], [i, i], color='#b8bec7', lw=2.2, zorder=1)
            ax.scatter(pretrained, i, s=62, color=PRETRAINED, marker='o', edgecolor='white', linewidth=0.8, zorder=2,
                       label='Pretrained' if i == 0 else None)
            ax.scatter(fine_tuned, i, s=58, color=FINE_TUNED, marker='s', edgecolor='white', linewidth=0.8, zorder=3,
                       label='Fine-tuned' if i == 0 else None)
        if language in original:
            ax.axvline(original[language], color='#5d6675', lw=1, ls='--', zorder=0)
        if baselines:
            ax.axhline(baselines - 0.5, color='#d0d4da', lw=1)
        ax.set_title(LANGUAGES.get(language, language), fontsize=13)
        ax.set_xlim(-0.06, upper)
        ax.set_xticks([x / 10 for x in range(int(upper * 10) + 1)])
        ax.grid(axis='x', color='#e6e8ec')
        ax.set_axisbelow(True)
        for spine in ('top', 'right', 'left'):
            ax.spines[spine].set_visible(False)
        ax.tick_params(axis='y', length=0)
    axes[0][0].set_yticks(range(len(systems)), systems, fontsize=12)
    axes[0][0].invert_yaxis()
    fig.supxlabel(label, fontsize=12)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=2, loc='upper center', frameon=False, fontsize=12, bbox_to_anchor=(0.55, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out_file, dpi=200)


PLOTS = {'eer': plot_eer, 'fusion': plot_fusion, 'scatter': plot_scatter, 'association': plot_association}

if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__, formatter_class=RawDescriptionHelpFormatter)
    parser.add_argument('plot', choices=list(PLOTS))
    parser.add_argument('--values', required=True, help='tab-separated table of the analysis (scatter: list of runs)')
    parser.add_argument('--out', required=True, help='figure file, e.g. figure.png or figure.pdf')
    parser.add_argument('--label', default=None, help='label of the value axis or of the systems')
    args = parser.parse_args()

    kwargs = {'label': args.label} if args.label else {}
    PLOTS[args.plot](pd.read_csv(args.values, sep='\t'), args.out, **kwargs)
    print(f'Wrote {args.out}')
