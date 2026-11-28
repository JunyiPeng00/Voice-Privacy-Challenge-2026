"""EER of several attackers against several anonymization systems, with the statistics of the EER overview figure.

For every run (one attacker against one system) the scores file is read and the following are computed:
    EER               equal error rate in percent
    ci_low, ci_high   90 % confidence interval, bootstrap over the enrollment speakers
    p_below           one-sided bootstrap test of EER < 50 %: does the attack work?
    p_equivalent      TOST of 45 % < EER < 55 %: is the EER equivalent to chance, i.e. does the defense hold?
Both p-values are Holm-corrected over the runs. A difference from chance that is not significant is not evidence of
equivalence to chance; that is what the equivalence test is for.

The runs are listed in a tab-separated file with the header
    system  attacker  trials  scores
where ``trials`` is the trial list and ``scores`` the scores file of the ASV evaluation, the text attacker or the
timing attacker.

Example:
    python -m evaluation.privacy.analysis.eer_statistics --runs runs.tsv --out eer.tsv
"""
from argparse import ArgumentParser, RawDescriptionHelpFormatter

import numpy as np
import pandas as pd

from .scores import eer_and_threshold, read_scores
from utils import write_table

CHANCE, MARGIN = 50, 5


def bootstrap_eer(trials, samples=2000, seed=0):
    """EERs of ``samples`` resamplings of the enrollment speakers with replacement."""
    scores, target = trials['score'].values, (trials['label'] == 'target').values
    by_speaker = list(trials.groupby('enrol').indices.values())
    rng = np.random.default_rng(seed)
    eers = np.empty(samples)
    for n in range(samples):
        index = np.concatenate([by_speaker[i] for i in rng.integers(len(by_speaker), size=len(by_speaker))])
        eers[n] = eer_and_threshold(scores[index], target[index])[0]
    return eers


def holm(p):
    """Holm-corrected p-values."""
    order = np.argsort(p)
    corrected = np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p))))
    return np.minimum(corrected, 1)[np.argsort(order)]


def eer_statistics(runs, samples=2000):
    rows = []
    for run in runs.itertuples():
        trials = read_scores(run.trials, run.scores)
        eer = eer_and_threshold(trials['score'].values, (trials['label'] == 'target').values)[0]
        eers = bootstrap_eer(trials, samples)
        # +1: the smallest p-value a bootstrap of this size can give
        p_below = (np.sum(eers >= CHANCE) + 1) / (samples + 1)
        p_equivalent = (max(np.sum(eers <= CHANCE - MARGIN), np.sum(eers >= CHANCE + MARGIN)) + 1) / (samples + 1)
        rows.append({'system': run.system, 'attacker': run.attacker, 'EER': round(eer, 3),
                     'ci_low': round(np.quantile(eers, 0.05), 3), 'ci_high': round(np.quantile(eers, 0.95), 3),
                     'p_below': p_below, 'p_equivalent': p_equivalent})
        print(rows[-1])
    results = pd.DataFrame(rows)
    return results.assign(p_below=holm(results['p_below'].values).round(4),
                          p_equivalent=holm(results['p_equivalent'].values).round(4))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__, formatter_class=RawDescriptionHelpFormatter)
    parser.add_argument('--runs', required=True, help='tab-separated file: system, attacker, trials, scores')
    parser.add_argument('--out', required=True, help='tab-separated file with the statistics of every run')
    parser.add_argument('--samples', type=int, default=2000, help='number of bootstrap samples')
    args = parser.parse_args()

    write_table(args.out, eer_statistics(pd.read_csv(args.runs, sep='\t'), args.samples), sep='\t', save_header=True)
