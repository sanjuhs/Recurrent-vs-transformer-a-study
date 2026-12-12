"""Optimize memory when information about a future query arrives in stages."""

import csv
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
from math import comb, isclose, log2
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix


@dataclass
class Node:
    """The public event is observed before this node's fresh records arrive."""

    parent: int | None
    arrivals: tuple[str, ...]
    probability: float = 1.0  # conditional on visiting the parent
    query: dict[str, float] | None = None  # only at leaves


def solve(nodes: list[Node], capacity: int, *, packet_bits: int | None = None):
    """Return (normalized loss, retained fractions by node and record).

    Default: solve the information relaxation. With packet_bits=d, optimize
    over policies storing integer numbers of raw bits of each d-bit record.
    Positions and routing depend only on public events. No value-dependent
    metadata is transmitted for free.
    """
    if capacity < 0 or (packet_bits is not None and packet_bits < 1) or not nodes:
        raise ValueError("Invalid capacity, record length, or tree")
    scale = packet_bits or 1
    paths, columns, objective = [], [], []
    branch_mass = [0.0] * len(nodes)
    rows, cols, data, upper = [], [], [], []

    def constraint(terms, rhs):
        for j, coeff in terms:
            rows.append(len(upper))
            cols.append(j)
            data.append(coeff)
        upper.append(rhs)

    for v, node in enumerate(nodes):
        parent = node.parent
        if not (0 < node.probability <= 1):
            raise ValueError("Branch probabilities must be in (0, 1]")
        if v == 0:
            if parent is not None or node.probability != 1:
                raise ValueError("First node must be the root with probability one")
            old, prob = {}, 1.0
        else:
            if parent is None or not 0 <= parent < v:
                raise ValueError("Parents must precede their children")
            branch_mass[parent] += node.probability
            old, prob = columns[parent], paths[parent] * node.probability
        paths.append(prob)
        current = {}
        for key in (*old, *node.arrivals):
            if key in current:
                raise ValueError("Each record can arrive only once along any path")
            col = len(objective)
            current[key] = col
            objective.append(-prob * (node.query or {}).get(key, 0))
            if key in old:
                constraint([(col, 1), (old[key], -1)], 0)
        constraint([(j, 1) for j in current.values()], scale * capacity)
        columns.append(current)
        if node.query is not None:
            q = node.query
            if q.keys() - current.keys() or not isclose(sum(q.values()), 1) or min(q.values()) < 0:
                raise ValueError("Expected a query distribution over observed records")

    for node, mass in zip(nodes, branch_mass):
        if node.query is None and not isclose(mass, 1):
            raise ValueError("Internal nodes need a full distribution over children")
        if node.query is not None and mass > 0:
            raise ValueError("Only leaves can have queries")

    matrix = coo_matrix((data, (rows, cols)), shape=(len(upper), len(objective)))
    sol = milp(objective, integrality=int(packet_bits is not None), bounds=Bounds(0, scale),
               constraints=LinearConstraint(matrix, -np.inf, upper),
               options={"mip_rel_gap": 0.0})
    if not sol.success:
        raise RuntimeError(sol.message)
    plan = [{key: float(sol.x[j] / scale) for key, j in idx.items()} for idx in columns]
    return 1 + sol.fun / scale, plan


def cue_tree(k: int, timing: str) -> list[Node]:
    """The same independent records and same cue, at three different times."""
    if k < 2 or timing not in ("early", "middle", "late"):
        raise ValueError("Use k >= 2 and early, middle or late")
    prefix = tuple(f"X{i}" for i in range(2*k))
    records = prefix + ("Y",)
    seen = {"early": 0, "middle": len(prefix), "late": len(records)}[timing]
    nodes = [Node(None, records[:seen])]
    for subset in combinations(prefix, k):
        query = {key: 1 / (k + 2) for key in subset}
        query["Y"] = 2 / (k + 2)
        nodes.append(Node(0, records[seen:], 1 / comb(2*k, k), query))
    return nodes


def raw_bit_loss(k: int, d: int) -> Fraction:
    """Exact best middle-cue loss among fixed raw-bit allocations, see paper."""
    if k < 2 or d < 1:
        raise ValueError("Use k >= 2 and d >= 1")
    r = d % k
    shortfall = sum((r - t) * comb(2*r, t) * comb(2*k - 2*r, k-t) for t in range(r))
    return (k - 1 + Fraction(shortfall, d * comb(2*k, k))) / (k + 2)


def bucket_count(k: int, d: int) -> int:
    """Largest integer m with m**k <= 2**d, using exact arithmetic."""
    if k < 2 or d < 1:
        raise ValueError("Use k >= 2 and d >= 1")
    low, high = 1, 1 << (d // k + 1)
    while low + 1 < high:
        mid = (low + high) // 2
        if mid**k <= 2**d:
            low = mid
        else:
            high = mid
    return low


def bucket_loss(k: int, d: int) -> float:
    """Achievable loss by packing balanced bucket IDs, without bit alignment."""
    m = bucket_count(k, d)
    # Each ID floor(x*m/2**d) leaves a uniform posterior on q or q+1 inputs.
    q, extra = divmod(2**d, m)
    entropy = ((m - extra)*q*log2(q) + extra*(q+1)*log2(q+1)) / 2**d
    return k * entropy / ((k + 2) * d)


def main():
    path = Path("results/cues.csv")
    path.parent.mkdir(exist_ok=True)
    with path.open("w", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["k", "record_bits", "early_optimum", "middle_lower_bound",
                      "middle_raw_bit_optimum", "middle_bucket_loss", "late_optimum"])
        for k in range(2, 6):
            early, middle, late = [solve(cue_tree(k, t), 2)[0]
                                   for t in ("early", "middle", "late")]
            if not (isclose(early, (k-1)/(k+2)) and isclose(middle, early)
                    and isclose(late, (k-0.5)/(k+2))):
                raise ArithmeticError("LP disagrees with the timing theorem")
            for d in range(1, 17):
                raw = raw_bit_loss(k, d)
                out.writerow([k, d, Fraction(k-1, k+2), Fraction(k-1, k+2),
                              raw, f"{bucket_loss(k, d):.10f}", Fraction(2*k-1, 2*k+4)])
    print(f"Wrote {path} after checking 12 timing LPs.")


if __name__ == "__main__":
    main()
