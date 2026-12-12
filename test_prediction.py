"""Check the one-bit predictive state in RECURRENCE.md by direct enumeration."""

from collections import Counter, defaultdict
from math import log2
import unittest


def binary_entropy(p):
    return -p * log2(p) - (1 - p) * log2(1 - p)


def enumerate_loss(window, blank, flip, observe):
    # Reveal the initial fair bit and then 'window' more symbols. Group by
    # the information the predictor sees, before computing optimal log loss.
    histories = {"0": 0.5, "1": 0.5}
    joint = defaultdict(Counter)
    for step in range(window + 1):
        after = {}
        for prefix, prob in histories.items():
            last = prefix.rstrip(".")[-1]
            other = "1" if last == "0" else "0"
            for token, p in ((".", blank), (last, (1-blank)*(1-flip)), (other, (1-blank)*flip)):
                if step == window:
                    joint[observe(prefix)][token] += prob * p
                else:
                    after[prefix + token] = prob * p
        histories = after
    return -sum(p * log2(p / group.total()) for group in joint.values() for p in group.values())


class PredictionTests(unittest.TestCase):
    def test_optimal_one_bit_and_window_losses(self):
        for c, e in [(0.75, 0.1), (0.4, 0.3)]:
            optimum = binary_entropy(c) + (1 - c) * binary_entropy(e)
            for w in range(1, 7):
                full = enumerate_loss(w, c, e, lambda x: x)
                state = enumerate_loss(w, c, e, lambda x: x.rstrip(".")[-1])
                recent = enumerate_loss(w, c, e, lambda x: x[-w:])
                self.assertAlmostEqual(state, optimum)
                self.assertAlmostEqual(full, state)
                self.assertAlmostEqual(recent - state, (1-c) * c**w * (1-binary_entropy(e)))
                self.assertGreater(recent, state)
