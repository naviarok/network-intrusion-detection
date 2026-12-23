"""Threshold selection from pooled out-of-fold scores."""
import numpy as np


def choose_threshold(y_true, p_attack, max_false_alarm_rate=0.05, step=0.01):
    """Lowest alarm threshold whose false alarm rate stays at or under the limit.

    The false alarm rate is the share of normal flows (y_true == 0) whose attack
    probability is >= the threshold. A lower threshold catches more attacks, so the
    lowest acceptable one gives the best detection rate under the limit.
    Returns None when even a threshold of 1.0 flags too many normal flows: this happens
    with a fully grown tree, whose probabilities are almost all exactly 0 or 1.
    """
    p_normal = np.asarray(p_attack)[np.asarray(y_true) == 0]
    for t in np.round(np.arange(step, 1 + step / 2, step), 2):  # step, 2*step, ..., 1.0
        if (p_normal >= t).mean() <= max_false_alarm_rate:
            return float(t)
    return None
