import unittest
from fractions import Fraction as F
from itertools import product

from recall import accuracy_ceiling, attention, optimal_log_loss, shift_register, trial


class RecallTests(unittest.TestCase):
    def test_known_boundaries(self):
        for n in range(1, 17):
            bounds = [accuracy_ceiling(n, b) for b in range(n + 1)]
            self.assertEqual(bounds, sorted(bounds))
            self.assertEqual(bounds[0], F(1, 2))
            self.assertEqual(bounds[-1], 1)
            self.assertLess(bounds[-2], 1)
        self.assertEqual(accuracy_ceiling(8, 4), F(53, 64))

    def test_enumerate_all_one_bit_encoders_and_decoders(self):
        strings = list(product((0, 1), repeat=2))
        best = max(sum(lookup[2 * enc[i] + j] == x[j]
                       for i, x in enumerate(strings) for j in range(2))
                   for enc in product((0, 1), repeat=4)
                   for lookup in product((0, 1), repeat=4))
        self.assertEqual(best, 6)
        self.assertEqual(accuracy_ceiling(2, 1), F(best, 8))

    def test_recurrence_and_attention(self):
        for n in range(1, 9):
            for b in {0, n // 2, n}:
                row = trial(n, b)
                self.assertEqual(row["attention_correct"], row["queries"])
                self.assertEqual(row["register_correct"], (n+b) * 2**(n-1))
                self.assertEqual(row["minimum_log_loss_bits"], F(n-b, n))
        self.assertEqual(shift_register([1, 1, 0, 1], 3), 5)

    def test_attention_adversarial(self):
        for j in [1, 10_000, 20_000]:
            x = [0] * 20_000
            x[j-1] = 1
            self.assertGreater(attention(x, j), 0.45)
            self.assertLess(attention([1-b for b in x], j), -0.45)

    def test_skewed_query(self):
        self.assertEqual(optimal_log_loss([1, 7, 2], 1), F(3, 10))
        self.assertEqual(optimal_log_loss([1, 7, 2], 3), 0)
