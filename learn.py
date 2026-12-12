"""Train four small associative readers on INDEX. See LEARNING.md for scope."""

import argparse
import csv
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

SETTINGS = ((4, 8), (12, 8), (32, 8), (32, 32))
SEEDS = (1, 2, 3)
STEPS = 350
KINDS = ("delta", "tied", "bilinear", "attention")


def project(signs, weights):
    """A linear map of [one_hot(position), signed_bit] without materializing it."""
    return weights[:-1] + signs.unsqueeze(-1) * weights[-1]


def update(state, unit_key, erase, decay, value, write_key):
    """Eq. (17) of Peng et al. (2025), implemented as two outer products."""
    prediction = state @ unit_key.unsqueeze(-1)
    return (
        state * decay.unsqueeze(1)
        - prediction * erase.unsqueeze(1)
        + value.unsqueeze(-1) * write_key.unsqueeze(1)
    )


class Reader(nn.Module):
    """A single read from the prefix, with independent queries batched together."""

    def __init__(self, n, width, kind):
        super().__init__()
        if kind not in KINDS:
            raise ValueError(kind)
        self.kind = kind
        self.width = width
        self.key = nn.Parameter(torch.randn(n + 1, width) / math.sqrt(width))
        self.value = nn.Parameter(torch.randn(n + 1, width) / math.sqrt(width))
        self.queries = nn.Parameter(torch.randn(n, width) / math.sqrt(width))
        if kind == "bilinear":
            self.query_out = nn.Parameter(torch.randn(n, width) / math.sqrt(width))
        else:
            self.out = nn.Linear(width, 1, bias=False)
        if kind != "attention":
            self.rate = nn.Parameter(torch.zeros(n + 1, width))
            self.decay = nn.Parameter(
                torch.cat((torch.full((n, width), -3.0), torch.zeros(1, width)))
            )
            self.xi = nn.Parameter(torch.ones(width))
            self.alpha = nn.Parameter(torch.full((width,), 0.5))

    def encode(self, signs):
        """No query available. Precompute token-local features to speed up training."""
        k = project(signs, self.key)
        v = project(signs, self.value)
        if self.kind == "attention":
            return k, v

        unit_key = F.normalize(k * self.xi, dim=-1)
        rate = project(signs, self.rate).sigmoid()
        decay = torch.exp(-math.exp(-0.5) * project(signs, self.decay).sigmoid())
        write_key = k * (1 + self.alpha * (rate - 1))
        features = (unit_key, rate * unit_key, decay, v, write_key)
        state = k.new_zeros((len(signs), self.width, self.width))
        for token in zip(*(x.unbind(1) for x in features)):
            state = update(state, *token)
        return state

    def read(self, state, positions=slice(None)):
        if isinstance(positions, int):
            positions = [positions]
        queries = self.queries[positions]
        if self.kind == "attention":
            keys, values = state
            # All keys belong to the past. Queries never see one another.
            x = F.scaled_dot_product_attention(queries, keys, values)
        else:
            x = (state @ queries.T).transpose(1, 2)
        if self.kind == "tied":
            # The last row projects the sign. Only reuse the positional rows here.
            output = self.value[:-1][positions] + self.out.weight[0]
            return (x * output).sum(dim=-1)
        if self.kind == "bilinear":
            return (x * self.query_out[positions]).sum(dim=-1)
        return self.out(x).squeeze(-1)

    def forward(self, signs):
        return self.read(self.encode(signs))


def evaluation_bits(n):
    if n <= 12:
        numbers = torch.arange(2**n).unsqueeze(-1)
        return ((numbers >> torch.arange(n)) & 1).float()
    gen = torch.Generator().manual_seed(2025)
    return torch.randint(2, (4096, n), generator=gen).float()


@torch.no_grad()
def evaluate(model, bits):
    logits = torch.cat([model(2 * block - 1) for block in bits.split(128)])
    correct = (logits > 0).eq(bits).sum().item()
    bce = F.binary_cross_entropy_with_logits(logits, bits).item()
    return correct, bce / math.log(2)


def training_path(n, width, kind, seed, checkpoints):
    """Yield the same live reader at each checkpoint, without restarting Adam."""
    checkpoints = tuple(checkpoints)
    if not checkpoints or checkpoints[0] < 0 or sorted(set(checkpoints)) != list(checkpoints):
        raise ValueError("Use strictly increasing nonnegative checkpoints")
    torch.manual_seed(seed)
    model = Reader(n, width, kind)
    train = torch.Generator().manual_seed(10_000 + seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.025)
    if checkpoints[0] == 0:
        yield 0, model
    for step in range(1, checkpoints[-1] + 1):
        bits = torch.randint(2, (64, n), generator=train).float()
        loss = F.binary_cross_entropy_with_logits(model(2 * bits - 1), bits)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step in checkpoints:
            yield step, model


def run(n, width, kind, seed, steps=STEPS):
    _, model = next(training_path(n, width, kind, seed, [steps]))
    test = evaluation_bits(n)
    correct, loss_bits = evaluate(model, test)
    return dict(
        reader=kind, n=n, width=width, seed=seed, steps=steps,
        parameters=sum(p.numel() for p in model.parameters()),
        prefix_floats=width**2 if kind != "attention" else 2 * n * width,
        correct=correct, queries=test.numel(), accuracy=correct / test.numel(),
        log_loss_bits=loss_bits,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/learn.csv"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    rows = []
    for n, width in SETTINGS:
        for kind in KINDS:
            results = [run(n, width, kind, seed) for seed in SEEDS]
            rows.extend(results)
            mean = sum(row["accuracy"] for row in results) / len(SEEDS)
            print(f"n={n:2}  width={width:2}  {kind:9}  mean {mean:.4%}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
