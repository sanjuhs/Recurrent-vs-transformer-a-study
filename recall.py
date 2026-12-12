"""Exact finite-state bounds and a constructive example. Standard library only."""

import csv
from fractions import Fraction
from itertools import product
from math import comb, exp, fsum
from pathlib import Path


def accuracy_ceiling(n: int, bits: int) -> Fraction:
    """Hamming-ball bound for uniform INDEX. It need not be tight."""
    if n < 1 or bits < 0:
        raise ValueError("Need n >= 1 and bits >= 0")
    if bits >= n:
        return Fraction(1)
    # At most 2**bits decoded strings. Sum the lower bounds on P(distance > r).
    volume = missed = 0
    for radius in range(n):
        volume += comb(n, radius)
        missed += max(0, 2**n - 2**bits * volume)
        if volume * 2**bits >= 2**n:
            break
    return 1 - Fraction(missed, n * 2**n)


def optimal_log_loss(weights, bits: int) -> Fraction:
    """Minimum expected log loss (bits) for independent fair bits and known query weights."""
    weights = list(map(Fraction, weights))
    if bits < 0 or any(q < 0 for q in weights) or not sum(weights):
        raise ValueError("Need nonnegative budget and weights with positive total")
    return sum(sorted(weights, reverse=True)[bits:]) / sum(weights)


def attention(xs, j: int) -> float:
    """One scaled softmax read, with 1-based positions and a zero-valued query token."""
    if not 1 <= j <= len(xs):
        raise IndexError(j)
    # q=(8j,-4,0,0), k_i=(i,i*i,0,0), sqrt(head width)=2.
    # i=0 denotes the query token's own key. Subtract the largest score.
    scores = [(8*j*i - 4*i*i) // 2 for i in range(len(xs) + 1)]
    peak = max(scores)
    weights = [exp(score - peak) for score in scores]
    return fsum(w * (2*x - 1) for w, x in zip(weights[1:], xs)) / fsum(weights)


def shift_register(xs, bits: int) -> int:
    """A streaming recurrence with at most 2**bits states."""
    state = 0
    mask = (1 << bits) - 1
    for x in xs:
        state = ((state << 1) | x) & mask
    return state


def trial(n: int, bits: int):
    """Check every string and every query. O(n^2 2^n) time."""
    if not 1 <= n <= 16 or bits < 0:
        raise ValueError("Exhaustive test requires 1 <= n <= 16 and bits >= 0")
    register_hits = attention_hits = 0
    for xs in product((0, 1), repeat=n):
        state = shift_register(xs, bits)
        for j, x in enumerate(xs, 1):
            # Unstored bits are guessed as 0 for accuracy and as fair for log loss.
            register_hits += ((state >> (n - j)) & 1) == x
            attention_hits += (attention(xs, j) > 0) == x
    total = n * 2**n
    return dict(n=n, bits=bits, queries=total, register_correct=register_hits,
                attention_correct=attention_hits, accuracy_ceiling=accuracy_ceiling(n, bits),
                minimum_log_loss_bits=optimal_log_loss([1] * n, bits))


def main():
    rows = [trial(n, b) for n, b in [(2, 1), (2, 2), (4, 2), (8, 4), (8, 8), (12, 4)]]
    Path("results").mkdir(exist_ok=True)
    with open("results/recall.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
