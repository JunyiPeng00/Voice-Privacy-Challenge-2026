"""Plot the EER of several attackers against several anonymization systems.

One group per system, one marker per attacker; the gray band marks chance (50 %) +- 5 points. The values are read
from a tab-separated file with the header
    system  attacker  EER
Systems and attackers are drawn in the order of the file.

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


def plot_eer(values, out_file, label='Anonymization system'):
    systems = list(dict.fromkeys(values['system']))
    attackers = list(dict.fromkeys(values['attacker']))
    width = 0.6 / max(len(attackers) - 1, 1)

    fig, ax = plt.subplots(figsize=(1.6 + 1.25 * len(systems), 4.4))
    ax.axhspan(45, 55, color='#e0e0e0', zorder=0, label='Chance ±5')
    ax.axhline(50, color='#5d6675', lw=1, ls='--', zorder=1)
    for j, attacker in enumerate(attackers):
        rows = values[values['attacker'] == attacker].set_index('system')['EER']
        x = [systems.index(system) + (j - (len(attackers) - 1) / 2) * width for system in rows.index]
        ax.scatter(x, rows.values, s=70, color=COLORS[j % len(COLORS)], marker=MARKERS[j % len(MARKERS)],
                   edgecolor='white', linewidth=0.8, zorder=3, label=attacker)
    ax.set_xticks(range(len(systems)), systems, fontsize=12)
    ax.set_ylim(0, 60)
    ax.set_xlabel(label, fontsize=12)
    ax.set_ylabel('EER (%)  [higher = harder to link]', fontsize=12)
    for spine in ('top', 'right'):
        ax.spines[spine].set_visible(False)
    ax.legend(ncol=len(attackers) + 1, loc='lower center', bbox_to_anchor=(0.5, 1.0), frameon=False, fontsize=11)
    fig.tight_layout()
    fig.savefig(out_file, dpi=200)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__, formatter_class=RawDescriptionHelpFormatter)
    parser.add_argument('--values', required=True, help='tab-separated file: system, attacker, EER')
    parser.add_argument('--out', required=True, help='figure file, e.g. eer.png or eer.pdf')
    parser.add_argument('--label', default='Anonymization system', help='label of the x axis')
    args = parser.parse_args()

    plot_eer(pd.read_csv(args.values, sep='\t'), args.out, label=args.label)
    print(f'Wrote {args.out}')
