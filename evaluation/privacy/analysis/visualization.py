"""Figures of the analysis, drawn from a tab-separated table (eer, association) or from the list of runs (scatter).

    eer           EER of every attacker and system with its confidence interval (table of eer_statistics.py).
                  Bars: 90 % confidence interval (bootstrap over the enrollment speakers); the gray band marks
                  chance (50 %) +- 5 points. Marks above a point: ``≈`` EER equivalent to chance (TOST, Holm):
                  the defense holds; ``*`` EER significantly below 50 % (Holm): the attack works. A hollow marker
                  has neither: the result is inconclusive.
    scatter       scores of every pair of attackers on the trials all of them scored, one row per pair and one
                  column per system. --values is here the list of runs (system, attacker, trials, scores). Gray:
                  density of the nontarget trials; points: target trials; dotted lines: EER threshold of each
                  attacker; ellipses: a Gaussian fitted to the nontarget and to the target trials (solid 1 sigma,
                  dashed 2 sigma); r is the Pearson correlation of each cloud
    association   rho_dc of two attackers per system for the pretrained and the fine-tuned (semi-informed) ASV
                  model (a table put together from two tables of association.py: system, language, pretrained, fine_tuned; the row of the system ``original``
                  gives the dashed line), one panel per language

Rows are drawn in the order of the table.

Example:
    python -m evaluation.privacy.analysis.visualization eer --values eer.tsv --out eer.png
"""
from argparse import ArgumentParser, RawDescriptionHelpFormatter
from itertools import combinations

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Ellipse

from .scores import eer_and_threshold, read_scores

COLORS = ['#0072b2', '#d55e00', '#009e73', '#e69f00', '#56b4e9', '#cc79a7']
MARKERS = ['o', 's', '^', 'D', 'v', 'P']
LANGUAGES = {'libri': 'English (LibriSpeech)', 'en': 'English', 'de': 'German', 'es': 'Spanish', 'fr': 'French'}
PRETRAINED, FINE_TUNED = '#2a6fb0', '#d9661f'
# scatter: nontarget density in light grays, target trials in the blue of the color-blind safe palette above
NONTARGET, TARGET = LinearSegmentedColormap.from_list('nontarget', ['#f0f0f0', '#8a8a8a']), COLORS[0]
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


def gaussian(ax, x, y, color):
    """Gaussian fitted to one cloud of trials: mean, 1 sigma (solid) and 2 sigma (dashed) ellipse."""
    size, axes = np.linalg.eigh(np.cov(x, y))
    for k, style in ((1, '-'), (2, '--')):
        ax.add_patch(Ellipse((x.mean(), y.mean()), 2 * k * np.sqrt(size[1]), 2 * k * np.sqrt(size[0]),
                             angle=np.degrees(np.arctan2(axes[1, 1], axes[0, 1])), facecolor='none', edgecolor=color,
                             lw=1.2, ls=style, zorder=4))
    ax.plot(x.mean(), y.mean(), marker='+', color=color, ms=6, mew=1.2, zorder=5)


def plot_scatter(runs, out_file, label='trial score'):
    systems = list(dict.fromkeys(runs['system']))
    pairs = list(combinations(dict.fromkeys(runs['attacker']), 2))
    fig, axes = plt.subplots(len(pairs), len(systems), figsize=(2.5 * len(systems), 2.6 * len(pairs)), sharex=True,
                             sharey=True, squeeze=False)
    for column, system in enumerate(systems):
        trials = None
        for run in runs[runs['system'] == system].itertuples():
            scores = read_scores(run.trials, run.scores, name=run.attacker)
            trials = scores if trials is None else trials.merge(scores)
        target = (trials['label'] == 'target').values
        for ax, (a, b) in zip(axes[:, column], pairs):
            x, y = trials[b].values, trials[a].values
            ax.hexbin(x[~target], y[~target], gridsize=45, bins='log', cmap=NONTARGET, mincnt=1, linewidths=0,
                      extent=(-0.5, 1, -0.5, 1))
            ax.scatter(x[target], y[target], s=2.5, alpha=0.6, color=TARGET, linewidths=0)
            ax.axvline(eer_and_threshold(x, target)[1], color='#333333', lw=0.8, ls=':')
            ax.axhline(eer_and_threshold(y, target)[1], color='#333333', lw=0.8, ls=':')
            gaussian(ax, x[~target], y[~target], 'black')
            gaussian(ax, x[target], y[target], TARGET)
            r = [np.corrcoef(x[rows], y[rows])[0, 1] for rows in (~target, target)]
            ax.text(0.03, 0.97, f'r nontarget {r[0]:.2f}\nr target {r[1]:.2f}', transform=ax.transAxes, va='top',
                    fontsize=8)
            ax.set_xlabel(f'{b} {label}', fontsize=9)
            ax.set_ylabel(f'{a} {label}' if column == 0 else None, fontsize=9)
            ax.tick_params(labelsize=7)
        axes[0, column].set_title(system, fontsize=12)
    axes[0, 0].set_xlim(-0.5, 1)
    axes[0, 0].set_ylim(-0.5, 1)
    fig.tight_layout()
    fig.savefig(out_file, dpi=150)


def plot_association(values, out_file, label=r'Association of the two attackers ($\rho_{\mathrm{dc}}$)'):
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


PLOTS = {'eer': plot_eer, 'scatter': plot_scatter, 'association': plot_association}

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
