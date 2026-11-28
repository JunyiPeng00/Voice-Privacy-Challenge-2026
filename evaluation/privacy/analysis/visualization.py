"""Figures of the analysis. Every figure is drawn from a tab-separated table written by the tool of its analysis.

    eer           EER of every attacker and system with its confidence interval (table of eer_statistics.py).
                  Bars: 90 % confidence interval (bootstrap over the enrollment speakers); the gray band marks
                  chance (50 %) +- 5 points. Marks above a point: ``~`` EER equivalent to chance (TOST, Holm):
                  the defense holds; ``*`` EER significantly below 50 % (Holm): the attack works. A hollow marker
                  has neither: the result is inconclusive.
    overlap       target trials of every system by the attackers that link them (table of overlap.py)
    pairs         rho_dc of every pair of attackers, one group per system (table of association.py)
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

COLORS = ['#0072b2', '#d55e00', '#009e73', '#e69f00', '#56b4e9', '#cc79a7']
MARKERS = ['o', 's', '^', 'D', 'v', 'P']
# overlap: by the number of attackers in the set (none, one, two, all)
SET_COLORS = {0: ['#d9d9d9'], 1: COLORS[:4], 2: ['#7a5ba8', '#4c9f8e', '#a6761d', '#999999'], 3: ['#333333']}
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
            ax.text(x, row.ci_high + 1, '≈' if equivalent else '*' if below else '', ha='center', fontsize=11)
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


def plot_overlap(shares, out_file, label='Target trials (%) by the attackers that link them'):
    columns = list(shares.columns[2:])
    used = {n: 0 for n in SET_COLORS}
    fig, ax = plt.subplots(figsize=(9, 1.3 + 0.5 * len(shares)))
    left = pd.Series(0.0, index=shares.index)
    for column in columns:
        size = 0 if column == 'none' else column.count('+') + 1
        color = SET_COLORS[min(size, 3)][used[min(size, 3)] % len(SET_COLORS[min(size, 3)])]
        used[min(size, 3)] += 1
        ax.barh(shares['system'], shares[column], left=left, color=color, edgecolor='white', label=column)
        for y, (start, value) in enumerate(zip(left, shares[column])):
            if value >= 4:
                ax.text(start + value / 2, y, f'{value:.0f}', ha='center', va='center', fontsize=9,
                        color='black' if size == 0 else 'white')
        left += shares[column]
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel(label, fontsize=12)
    ax.tick_params(axis='y', length=0, labelsize=12)
    for spine in ('top', 'right', 'left'):
        ax.spines[spine].set_visible(False)
    ax.legend(ncol=4, loc='lower center', bbox_to_anchor=(0.5, 1.0), frameon=False, fontsize=10)
    fig.tight_layout()
    fig.savefig(out_file, dpi=200)


def plot_pairs(values, out_file, label='Anonymization system'):
    values = values.set_index(values.columns[0])
    width = 0.5 / max(len(values.columns) - 1, 1)

    fig, ax = plt.subplots(figsize=(1.6 + 1.25 * len(values), 4.0))
    ax.axhline(0, color='#5d6675', lw=1, ls='--', zorder=1)
    for j, pair in enumerate(values.columns):
        x = [i + (j - (len(values.columns) - 1) / 2) * width for i in range(len(values))]
        ax.scatter(x, values[pair], s=70, color=COLORS[j % len(COLORS)], marker=MARKERS[j % len(MARKERS)],
                   edgecolor='white', linewidth=0.8, zorder=3, label=pair)
    ax.set_xticks(range(len(values)), values.index, fontsize=12)
    ax.set_xlabel(label, fontsize=12)
    ax.set_ylabel(r'Association ($\rho_{\mathrm{dc}}$)', fontsize=12)
    ax.grid(axis='y', color='#e6e8ec')
    ax.set_axisbelow(True)
    for spine in ('top', 'right'):
        ax.spines[spine].set_visible(False)
    ax.legend(ncol=len(values.columns), loc='lower center', bbox_to_anchor=(0.5, 1.0), frameon=False, fontsize=11)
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


PLOTS = {'eer': plot_eer, 'overlap': plot_overlap, 'pairs': plot_pairs, 'association': plot_association}

if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__, formatter_class=RawDescriptionHelpFormatter)
    parser.add_argument('plot', choices=list(PLOTS))
    parser.add_argument('--values', required=True, help='tab-separated table of the analysis')
    parser.add_argument('--out', required=True, help='figure file, e.g. figure.png or figure.pdf')
    parser.add_argument('--label', default=None, help='label of the value axis or of the systems')
    args = parser.parse_args()

    kwargs = {'label': args.label} if args.label else {}
    PLOTS[args.plot](pd.read_csv(args.values, sep='\t'), args.out, **kwargs)
    print(f'Wrote {args.out}')
