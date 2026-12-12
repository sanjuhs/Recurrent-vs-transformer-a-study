"""Follow each 32-bit, width-8 INDEX reader for eight times the original budget."""

import argparse
import csv
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
from torch.nn import functional as F

from learn import KINDS, SEEDS, STEPS, evaluation_bits, training_path

CHECKPOINTS = (0, 5, 10, 20, 40, 60, 80, 100, 125, 150, 200, 250, 300, STEPS,
               450, 550, 700, 900, 1100, 1400, 1750, 2100, 2450, 2800)


@torch.no_grad()
def metrics(reader, signs):
    # Evaluate both signs symmetrically in double precision. This avoids
    # cancellation for correctly predicted zeros at very small losses.
    scores = torch.cat([reader(block) for block in signs.split(128)]).double()
    loss = F.softplus(-signs * scores).mean().item() / math.log(2)
    errors = int(((scores > 0) != (signs > 0)).sum())
    return loss, errors


def curve(job):
    kind, seed = job
    torch.set_num_threads(1)
    n, width = 32, 8
    signs = 2 * evaluation_bits(n) - 1
    rows = []
    for step, reader in training_path(n, width, kind, seed, CHECKPOINTS):
        loss, errors = metrics(reader, signs)
        rows.append(dict(reader=kind, n=n, width=width, seed=seed, steps=step,
                         log_loss_bits=loss, errors=errors, queries=signs.numel()))
    print(f"{kind:<10} seed {seed}   final {loss:.6g} bits   {errors} errors", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", type=Path, default=Path("results/curves.csv"))
    args = parser.parse_args()
    jobs = [(kind, seed) for kind in KINDS for seed in SEEDS]
    if args.workers == 1:
        data = [curve(job) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            data = list(pool.map(curve, jobs))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=data[0][0], lineterminator="\n")
        writer.writeheader()
        for rows in data:
            writer.writerows(rows)


if __name__ == "__main__":
    main()
