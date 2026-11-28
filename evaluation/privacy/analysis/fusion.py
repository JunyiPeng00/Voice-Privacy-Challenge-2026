"""What does a second attacker add, and how much of it is lost because the attackers use the same information?

For every system and every set of two or more attackers, on the trials all attackers of the system scored:

    single      EER of the best attacker of the set
    fused       EER of the linear fusion of their scores (Fisher discriminant, fitted on the evaluated trials)
    unrelated   EER of the same fusion after the scores of each attacker have been paired at random within the
                target and within the nontarget trials: every attacker keeps its EER, their relation is removed

single - fused is what the other attackers add to the best one; fused - unrelated is what is lost because the
attackers rely on the same information.

The runs are listed as for eer_statistics.py (tab-separated: system, attacker, trials, scores). Writes a table with
one row per system and set of attackers.

Example:
    python -m evaluation.privacy.analysis.fusion --runs runs.tsv --out fusion.tsv
"""
from argparse import ArgumentParser, RawDescriptionHelpFormatter
from itertools import combinations

import numpy as np
import pandas as pd

from .scores import eer_and_threshold, read_scores
from utils import write_table


def fused_eer(scores, target):
    within = np.cov(scores[target], rowvar=False) + np.cov(scores[~target], rowvar=False)
    weights = np.linalg.solve(within, scores[target].mean(axis=0) - scores[~target].mean(axis=0))
    return eer_and_threshold(scores @ weights, target)[0]


def unrelated(scores, target, rng):
    scores = scores.copy()
    for column in range(1, scores.shape[1]):
        for label in (target, ~target):
            scores[label, column] = rng.permutation(scores[label, column])
    return scores


def fusion(runs, shuffles=5):
    rng = np.random.default_rng(0)
    rows = []
    for system, system_runs in runs.groupby('system', sort=False):
        trials = None
        for run in system_runs.itertuples():
            scores = read_scores(run.trials, run.scores, name=run.attacker)
            trials = scores if trials is None else trials.merge(scores)
        target = (trials['label'] == 'target').values
        attackers = list(system_runs['attacker'])
        eer = {a: eer_and_threshold(trials[a].values, target)[0] for a in attackers}
        for attacker_set in (c for n in range(2, len(attackers) + 1) for c in combinations(attackers, n)):
            scores = trials[list(attacker_set)].values
            best = min(attacker_set, key=eer.get)
            rows.append({'system': system, 'attackers': ' + '.join(attacker_set), 'best': best,
                         'single': round(eer[best], 3), 'fused': round(fused_eer(scores, target), 3),
                         'unrelated': round(np.mean([fused_eer(unrelated(scores, target, rng), target)
                                                     for _ in range(shuffles)]), 3)})
    return pd.DataFrame(rows)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__, formatter_class=RawDescriptionHelpFormatter)
    parser.add_argument('--runs', required=True, help='tab-separated file: system, attacker, trials, scores')
    parser.add_argument('--out', required=True, help='tab-separated file with the EERs')
    args = parser.parse_args()

    values = fusion(pd.read_csv(args.runs, sep='\t'))
    print(values)
    write_table(args.out, values, sep='\t', save_header=True)
