"""Association of two attackers: do they confuse the same nontarget trials?

rho_dc is the Spearman correlation between the scores of two attackers on the nontarget trials, after the mean of
each enrollment speaker and of each trial utterance has been removed from both (double centering), so that speakers
or utterances that score high against everything do not count as agreement. The score files are the ``scores`` files
written by the ASV evaluation, the text attacker and the timing attacker.

Example:
    python -m evaluation.privacy.analysis.association --trials data/en_test_trials_mixed/trials \
        --scores exp/asv_ssl/en_test_enrolls-en_test_trials_mixed/scores \
                 exp/text_attacker/results/track2/en_test_enrolls-en_test_trials_mixed/scores
"""
from argparse import ArgumentParser, RawDescriptionHelpFormatter

import numpy as np
from scipy.stats import spearmanr

from utils.data_io import read_table


def double_center(scores, enrol, utt):
    """Remove the enrollment-speaker and the trial-utterance mean from the scores."""
    scores = scores.copy()
    groups = [np.unique(group, return_inverse=True)[1] for group in (enrol, utt)]
    for _ in range(10):  # alternating means converge fast
        for index in groups:
            scores -= (np.bincount(index, scores) / np.bincount(index))[index]
    return scores


def score_association(scores_file_a, scores_file_b, trials_file):
    """rho_dc of two score files on the nontarget trials of a trial list that both attackers scored."""
    trials = read_table(trials_file, names=['enrol', 'utt', 'label'], dtype=str)
    trials = trials.drop_duplicates(['enrol', 'utt'], keep='last')
    for name, scores_file in (('a', scores_file_a), ('b', scores_file_b)):
        trials = trials.merge(read_table(scores_file, names=['enrol', 'utt', name], dtype=[str, str, float]))
    nontarget = trials[trials['label'] == 'nontarget']
    a = double_center(nontarget['a'].values, nontarget['enrol'].values, nontarget['utt'].values)
    b = double_center(nontarget['b'].values, nontarget['enrol'].values, nontarget['utt'].values)
    return spearmanr(a, b)[0]


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__, formatter_class=RawDescriptionHelpFormatter)
    parser.add_argument('--trials', required=True, help='trial list')
    parser.add_argument('--scores', required=True, nargs=2, help='scores files of the two attackers')
    args = parser.parse_args()

    print(f'rho_dc={score_association(args.scores[0], args.scores[1], args.trials):.3f}')
