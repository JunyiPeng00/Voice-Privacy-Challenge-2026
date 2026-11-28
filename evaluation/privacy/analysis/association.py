"""Association of the scores of two attackers: do they confuse the same nontarget trials?

rho_dc is the Spearman correlation between the scores of two attackers on the nontarget trials both scored, after
the mean of each enrollment speaker and of each trial utterance has been removed from both (double centering), so
that speakers or utterances that score high against everything do not count as agreement.

The runs are listed as for eer_statistics.py (tab-separated: system, attacker, trials, scores). Writes a table with
one row per system and one column per pair of attackers.

Example:
    python -m evaluation.privacy.analysis.association --runs runs.tsv --out association.tsv
"""
from argparse import ArgumentParser, RawDescriptionHelpFormatter
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .scores import read_scores
from utils import write_table


def double_center(scores, enrol, utt):
    """Remove the enrollment-speaker and the trial-utterance mean from the scores."""
    scores = scores.copy()
    groups = [np.unique(group, return_inverse=True)[1] for group in (enrol, utt)]
    for _ in range(10):  # alternating means converge fast
        for index in groups:
            scores -= (np.bincount(index, scores) / np.bincount(index))[index]
    return scores


def association(runs):
    rows = []
    for system, system_runs in runs.groupby('system', sort=False):
        row = {'system': system}
        for a, b in combinations(system_runs.itertuples(), 2):
            trials = read_scores(a.trials, a.scores, name='a').merge(read_scores(b.trials, b.scores, name='b'))
            nontarget = trials[trials['label'] == 'nontarget']
            centered = [double_center(nontarget[name].values, nontarget['enrol'].values, nontarget['utt'].values)
                        for name in ('a', 'b')]
            row[f'{a.attacker}-{b.attacker}'] = round(spearmanr(*centered)[0], 3)
        rows.append(row)
    return pd.DataFrame(rows)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__, formatter_class=RawDescriptionHelpFormatter)
    parser.add_argument('--runs', required=True, help='tab-separated file: system, attacker, trials, scores')
    parser.add_argument('--out', required=True, help='tab-separated file with rho_dc of every pair of attackers')
    args = parser.parse_args()

    values = association(pd.read_csv(args.runs, sep='\t'))
    print(values)
    write_table(args.out, values, sep='\t', save_header=True)
