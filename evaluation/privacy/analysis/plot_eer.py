"""Plot the EER of several attackers against several anonymization systems.

One group per system, one marker per attacker; the gray band marks chance (50 %) +- 5 points. The values are read
from the tab-separated file written by eer_statistics.py (columns system, attacker, EER, ci_low, ci_high, p_below,
p_equivalent). Bars: 90 % confidence interval (bootstrap over the enrollment speakers). Marks above a point:
    ~   EER equivalent to chance (TOST, Holm-corrected): the defense holds against this attacker
    *   EER significantly below 50 % (Holm-corrected): the attack works
A hollow marker has neither: the result is inconclusive. Systems and attackers are drawn in the order of the file.

Example:
    python -m evaluation.privacy.analysis.plot_eer --values eer.tsv --out eer.png
"""
from argparse import ArgumentParser, RawDescriptionHelpFormatter

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

COLORS = ['#0072b2', '#d55e00', '#009e73', '#e69f00', '#56b4e9', '#cc79a7']
MARKERS = ['o', 's', '^', 'D', 'v', 'P']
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


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__, formatter_class=RawDescriptionHelpFormatter)
    parser.add_argument('--values', required=True, help='tab-separated file written by eer_statistics.py')
    parser.add_argument('--out', required=True, help='figure file, e.g. eer.png or eer.pdf')
    parser.add_argument('--label', default='Anonymization system', help='label of the x axis')
    args = parser.parse_args()

    plot_eer(pd.read_csv(args.values, sep='\t'), args.out, label=args.label)
    print(f'Wrote {args.out}')
