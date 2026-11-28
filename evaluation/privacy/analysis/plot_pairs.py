"""Plot the association (rho_dc, see association.py) of every pair of attackers for several datasets.

One group per dataset, one marker per pair of attackers. The values are read from a tab-separated file whose first
column is ``dataset`` and whose other columns are the pairs, e.g.
    dataset  ASV-text  ASV-timing  text-timing

Example:
    python -m evaluation.privacy.analysis.plot_pairs \
        --values evaluation/privacy/analysis/tables/association_original_test.tsv --out pairs.png
"""
from argparse import ArgumentParser, RawDescriptionHelpFormatter

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

COLORS = ['#0072b2', '#d55e00', '#009e73', '#e69f00', '#56b4e9', '#cc79a7']
MARKERS = ['o', 's', '^', 'D', 'v', 'P']


def plot_pairs(values, out_file, label='Dataset'):
    values = values.set_index('dataset')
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


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__, formatter_class=RawDescriptionHelpFormatter)
    parser.add_argument('--values', required=True, help='tab-separated file: dataset, then one column per pair')
    parser.add_argument('--out', required=True, help='figure file, e.g. pairs.png or pairs.pdf')
    parser.add_argument('--label', default='Dataset', help='label of the x axis')
    args = parser.parse_args()

    plot_pairs(pd.read_csv(args.values, sep='\t'), args.out, label=args.label)
    print(f'Wrote {args.out}')
