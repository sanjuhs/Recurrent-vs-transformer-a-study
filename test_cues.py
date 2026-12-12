import unittest
from fractions import Fraction as F
from itertools import product

try:
    from cues import Node, bucket_count, bucket_loss, cue_tree, raw_bit_loss, solve
except ModuleNotFoundError as exc:
    if exc.name not in {"scipy", "numpy"}:
        raise
    raise unittest.SkipTest("install NumPy and SciPy for cue tests") from exc


class CueTests(unittest.TestCase):
    def test_optimal_rates(self):
        for k in (2, 3, 4):
            for timing in ("early", "middle", "late"):
                loss, plan = solve(cue_tree(k, timing), 2)
                expected = (k - (0.5 if timing == "late" else 1)) / (k+2)
                self.assertAlmostEqual(loss, expected)
                if timing == "middle":
                    for x in plan[0].values():
                        self.assertAlmostEqual(x, 1/k)

    def test_integral_solver_against_closed_form(self):
        for k in (2, 3):
            for d in range(1, 2*k + 1):
                loss, _ = solve(cue_tree(k, "middle"), 2, packet_bits=d)
                self.assertAlmostEqual(loss, float(raw_bit_loss(k, d)))
                self.assertEqual(raw_bit_loss(k, d) == F(k-1, k+2), d % k == 0)
        self.assertEqual(raw_bit_loss(2, 1), F(7, 24))

    def test_packed_buckets(self):
        for k in range(2, 7):
            for d in range(1, 65):
                m = bucket_count(k, d)
                self.assertLessEqual(m**k, 2**d)
                self.assertGreater((m+1)**k, 2**d)
                self.assertGreaterEqual(bucket_loss(k, d) + 1e-12, (k-1)/(k+2))
                if d % k == 0:
                    self.assertAlmostEqual(bucket_loss(k, d), (k-1)/(k+2))
        self.assertLess(bucket_loss(2, 7), float(raw_bit_loss(2, 7)))

    def test_two_bit_construction_on_every_input(self):
        # Encode four top bits. After the cue, save two of them and both Y bits.
        # Measure *joint* log loss from empirical conditional distributions.
        from collections import Counter
        from itertools import combinations
        from math import log2
        for i, j in combinations(range(4), 2):
            counts = Counter()
            state_counts = Counter()
            for seq in product(range(4), repeat=5):
                prefix = tuple(x >> 1 for x in seq[:4])
                state = (prefix[i], prefix[j], seq[4])
                state_counts[state] += 1
                for q in (i, j, 4):
                    counts[state, q, seq[q]] += 1
            self.assertEqual(len(state_counts), 16)
            loss = sum(n * (-log2(n / state_counts[s])) * (2 if q == 4 else 1)
                       for (s, q, x), n in counts.items()) / (4 * 2 * 4**5)
            self.assertAlmostEqual(loss, 0.25)

    def test_nonuniform_multilevel_and_validation(self):
        tree = [Node(None, ("a", "b")), Node(0, (), 0.8), Node(0, (), 0.2, {"a": 1}),
                Node(1, ("c",), 0.5, {"b": 1}), Node(1, ("c",), 0.5, {"c": 1})]
        self.assertAlmostEqual(solve(tree, 1)[0], 0.2)
        for bad in ([Node(None, ("a",)), Node(0, ("a",), 1, {"a": 1})],
                    [Node(None, ("a",), 1, {"b": 1})], [Node(None, ())]):
            with self.assertRaises(ValueError):
                solve(bad, 1)
