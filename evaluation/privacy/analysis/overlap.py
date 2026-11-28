"""Which attackers link the same target trials?

Every attacker accepts a target trial when its score is above the attacker's EER threshold (on all trials the
attacker scored). For every system, the target trials that all attackers scored are divided by the set of attackers
that accept them: none, one attacker alone, two, or all. Trials linked by one attacker alone are what this attacker
adds to the others; the trials linked by none are what is left to a defense once the attackers are combined.

The runs are listed as for eer_statistics.py (tab-separated: system, attacker, trials, scores). Writes a table with
one row per system and one column per set of attackers (share of the target trials in percent).

Example:
    python -m evaluation.privacy.analysis.overlap --runs runs.tsv --out overlap.tsv
"""
from argparse import ArgumentParser, RawDescriptionHelpFormatter
from itertools import combinations

import pandas as pd

from .scores import eer_and_threshold, read_scores
from utils import write_table


def overlap(runs):
    attackers = list(dict.fromkeys(runs['attacker']))
    sets = [c for n in range(len(attackers) + 1) for c in combinations(attackers, n)]
    rows = []
    for system, system_runs in runs.groupby('system', sort=False):
        trials = None
        for run in system_runs.itertuples():
            scores = read_scores(run.trials, run.scores)
            threshold = eer_and_threshold(scores['score'].values, (scores['label'] == 'target').values)[1]
            scores = scores.assign(**{run.attacker: scores['score'] > threshold}).drop(columns='score')
            trials = scores if trials is None else trials.merge(scores)
        accepted = trials[trials['label'] == 'target']
        row = {'system': system, 'target_trials': len(accepted)}
        for attacker_set in sets:
            inside = accepted[list(attacker_set)].all(axis=1)
            outside = ~accepted[[a for a in attackers if a not in attacker_set]].any(axis=1)
            row[' + '.join(attacker_set) or 'none'] = round(100 * (inside & outside).mean(), 2)
        rows.append(row)
    return pd.DataFrame(rows)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__, formatter_class=RawDescriptionHelpFormatter)
    parser.add_argument('--runs', required=True, help='tab-separated file: system, attacker, trials, scores')
    parser.add_argument('--out', required=True, help='tab-separated file with the shares')
    args = parser.parse_args()

    shares = overlap(pd.read_csv(args.runs, sep='\t'))
    print(shares)
    write_table(args.out, shares, sep='\t', save_header=True)
