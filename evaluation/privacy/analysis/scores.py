"""Scored trials of an attacker and their EER.

The ``scores`` files of the ASV evaluation, the text attacker and the timing attacker have one line per scored
trial, ``<enrollment speaker> <trial utterance> <score>``.
"""
import numpy as np

from utils.data_io import read_table


def read_scores(trials_file, scores_file, name='score'):
    """Scored trials as a DataFrame with the columns enrol, utt, label and the score."""
    trials = read_table(trials_file, names=['enrol', 'utt', 'label'], dtype=str)
    trials = trials.drop_duplicates(['enrol', 'utt'], keep='last')
    return trials.merge(read_table(scores_file, names=['enrol', 'utt', name], dtype=[str, str, float]))


def eer_and_threshold(scores, target):
    """EER in percent and its threshold; a trial is accepted when its score is above the threshold.

    The EER of speechbrain used by the ASV evaluation compares every score with every threshold, which is too
    slow for a bootstrap; this one sorts the scores once. Trials with equal scores are accepted together.
    """
    order = np.argsort(-scores)
    scores, target = scores[order], target[order]
    last = np.flatnonzero(np.r_[scores[1:] != scores[:-1], True])  # last trial of every group of equal scores
    false_accept = np.cumsum(~target)[last] / (~target).sum()
    false_reject = 1 - np.cumsum(target)[last] / target.sum()
    difference = np.abs(false_accept - false_reject)
    i = len(difference) - 1 - np.argmin(difference[::-1])  # of equal minima the lowest threshold, as speechbrain
    threshold = scores[last[i] + 1] if last[i] + 1 < len(scores) else -np.inf
    return 50 * (false_accept[i] + false_reject[i]), threshold
