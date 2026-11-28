"""Which attackers link the same target trials?

Every attacker accepts a target trial when its score is above the attacker's EER threshold. For every system, the
target trials that all attackers scored are divided by the set of attackers that accept them: none, one attacker
alone, two, or all. Trials linked by one attacker alone are what this attacker adds to the others; the trials linked
by none are what is left to a defense once the attackers are combined.

The runs are listed as for eer_statistics.py (tab-separated: system, attacker, trials, scores). Writes a table with
one row per system and one column per set of attackers (share of the target trials in percent), and a figure.

Example:
    python -m evaluation.privacy.analysis.overlap --runs runs.tsv --out overlap.tsv --figure overlap.png
"""
from argparse import ArgumentParser, RawDescriptionHelpFormatter
from itertools import combinations

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

from .eer_statistics import eer_and_threshold, read_scores
from utils import write_table

COLORS = {0: ['#d9d9d9'], 1: ['#0072b2', '#d55e00', '#009e73', '#e69f00'], 2: ['#7a5ba8', '#4c9f8e', '#a6761d', '#999999'],
          3: ['#333333']}


def overlap(runs):
    """Share (%) of the target trials of every system by the set of attackers that accept them."""
    attackers = list(dict.fromkeys(runs['attacker']))
    sets = [c for n in range(len(attackers) + 1) for c in combinations(attackers, n)]
    rows = []
    for system, system_runs in runs.groupby('system', sort=False):
        trials = None
        for run in system_runs.itertuples():
            scores = read_scores(run.trials, run.scores, name=run.attacker)
            trials = scores if trials is None else trials.merge(scores)
        target = (trials['label'] == 'target').values
        accepted = pd.DataFrame({a: trials[a].values > eer_and_threshold(trials[a].values, target)[1] for a in attackers})
        accepted = accepted[target]
        row = {'system': system, 'target_trials': int(target.sum())}
        for attacker_set in sets:
            inside = accepted[list(attacker_set)].all(axis=1) if attacker_set else True
            outside = ~accepted[[a for a in attackers if a not in attacker_set]].any(axis=1)
            row[' + '.join(attacker_set) or 'none'] = round(100 * (inside & outside).mean(), 2)
        rows.append(row)
    return pd.DataFrame(rows)


def plot_overlap(shares, out_file):
    columns = list(shares.columns[2:])
    used = {n: 0 for n in COLORS}
    fig, ax = plt.subplots(figsize=(9, 1.3 + 0.5 * len(shares)))
    left = pd.Series(0.0, index=shares.index)
    for column in columns:
        size = 0 if column == 'none' else column.count('+') + 1
        color = COLORS[min(size, 3)][used[min(size, 3)] % len(COLORS[min(size, 3)])]
        used[min(size, 3)] += 1
        ax.barh(shares['system'], shares[column], left=left, color=color, edgecolor='white', label=column)
        for y, (start, value) in enumerate(zip(left, shares[column])):
            if value >= 4:
                ax.text(start + value / 2, y, f'{value:.0f}', ha='center', va='center', fontsize=9,
                        color='black' if size == 0 else 'white')
        left += shares[column]
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel('Target trials (%) by the attackers that link them', fontsize=12)
    ax.tick_params(axis='y', length=0, labelsize=12)
    for spine in ('top', 'right', 'left'):
        ax.spines[spine].set_visible(False)
    ax.legend(ncol=4, loc='lower center', bbox_to_anchor=(0.5, 1.0), frameon=False, fontsize=10)
    fig.tight_layout()
    fig.savefig(out_file, dpi=200)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__, formatter_class=RawDescriptionHelpFormatter)
    parser.add_argument('--runs', required=True, help='tab-separated file: system, attacker, trials, scores')
    parser.add_argument('--out', required=True, help='tab-separated file with the shares')
    parser.add_argument('--figure', required=True, help='figure file, e.g. overlap.png or overlap.pdf')
    args = parser.parse_args()

    shares = overlap(pd.read_csv(args.runs, sep='\t'))
    print(shares)
    write_table(args.out, shares, sep='\t', save_header=True)
    plot_overlap(shares, args.figure)
    print(f'Wrote {args.out} and {args.figure}')
