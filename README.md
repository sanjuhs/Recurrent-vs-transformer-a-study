# Can a recurrent model match a Transformer?

**A one-bit recurrent state can match a predictor that sees the entire history on some streams.** For example, a model tracking whether a switch is on can remember its last setting across an arbitrary stretch of unrelated events. The practical question is how much predictive information a model can keep and use at a given training and memory budget.

[Positive results and loss curves](RECURRENCE.md) · [Six-page research draft](paper/study.pdf) · [Retrieval proofs](FOUNDATIONS.md) · [Training protocol](LEARNING.md) · [Prior work](RELATED.md)

## How much can longer training help?

We trained the 32-bit readers for eight times the original budget. The tied recurrent reader's test loss dropped about **420-fold**. By step 2,800 it matched the full attention reader's **100% sampled accuracy** while storing one eighth as many floats. Attention retained a small lead in log loss. These readers are simplified mechanisms trained from scratch.

[![Log loss for the four readers during extended training](results/curves.png)](RECURRENCE.md#what-happened-with-eight-times-the-training)

The [new study note](RECURRENCE.md) explains when a Transformer is itself a recurrence, why a finite-state predictor can approach optimal average loss on a fixed stationary source, and why the required state size matters. The [research draft](paper/study.pdf) studies a different question about the timing of partial clues and reports the original 350-step experiment.

## When does exact recall require more state?

Read two random bits. Keep **one bit** of memory. Only then learn whether to report the first or second bit.

Four possible inputs must fit into two states, so some different inputs share a state. Ask about a bit where they disagree. The answer must be wrong on at least one of them. Over uniform inputs and questions, the best possible average accuracy is **75%**. The [test](test_recall.py) checks all 256 encoder and decoder combinations. A two-bit recurrent shift register and attention with both bits available each get **100%**.

For arbitrary strings of length *n*, exactly the same counting argument requires at least *n* bits for perfect recall. More training cannot remove that requirement. Full attention usually spends memory on a growing cache or rereads the input. Any architecture limited to the same fixed total state faces the same counting argument.

RWKV-7 Goose carries a fixed-size collection of matrices and token shifts during recurrent inference. Its state can be large. A task with compressible structure may need very little of it. A sufficiently large general RNN can even imitate a Transformer on a bounded vocabulary and horizon by storing a table of prefixes, at potentially exponential cost. None of this guarantees that a specific architecture or training run will match another on language modeling.

## What if the question comes in stages?

The [working paper](paper/study.pdf) asks when a partial clue arrives too late. You have room for two complete records. Read four independent random records. A clue names a uniformly chosen pair that might matter. A fifth record arrives. The final question asks about the new record half the time and each of the two selected records a quarter of the time. The public clue remains visible.

![With four bits of memory, keep one bit of each of four codes, then keep the selected bits and both bits of the new code.](paper/timing.png)

The score is expected negative log probability of the requested record in bits, divided by its bit length. Lower is better. Each column has the same capacity relative to record size.

| When the same clue appears | One-bit records, two state bits | Two-bit records, four state bits |
|---|---:|---:|
| Before any records | 1/4 | 1/4 |
| After the four old records, before the new one | **7/24** | **1/4** |
| After all five records | 3/8 | 3/8 |

These are exact optima, including for nonlinear encoders. The middle-left result uses an [integer search over 171,798,901 partitions](ENUMERATION.md). With two-bit records, storing half of each old record meets the information bound. More generally, if a clue names *k* of *2k* old records with the weights in Theorem 2, the middle clue matches the early one exactly when *k* divides the number of bits per record. The [solver](cues.py) also handles more general trees of public events.

This is a candidate research contribution. Priority is unverified. The basic retrieval separation, fractional caching, and selective recall all have [direct precedents](RELATED.md).

## What did the models learn in the first 350 steps?

A separate CPU experiment trains small readers on the original bit question, with no intermediate clue. Three readers use the generalized delta update from [RWKV-7, Eq. (17)](https://arxiv.org/abs/2503.14456v2). They differ in the output vector used to read the state. A fourth reader uses one full softmax attention head. These are isolated mechanisms trained from scratch.

| Input bits | Width | Shared output | Tied output | Separate output per query | Attention |
|---:|---:|---:|---:|---:|---:|
| 4 | 8 | 100% | 100% | 100% | 100% |
| 12 | 8 | 91.27% | 100% | 100% | 100% |
| 32 | 8 | 65.28% | **99.998%** | 99.982% | 100% |
| 32 | 32 | 99.68% | 100% | 99.985% | 100% |

**The tied reader reuses the position weights it already learned for writing.** It uses them to select which part of memory to read for the question. With 32 input bits and width 8, the shared and tied variants start with identical weights, use the same 1,336 parameters and train separately. The tied reader made just six errors across 393,216 test decisions. Its query never sees the original input bit.

Each score averages three seeds. At length 32 each seed answers 131,072 questions. The recurrent state holds 64 floats at width 8, compared with 512 floats in the attention cache at length 32. A float is much larger than a bit. The information bound alone cannot explain errors here. [The readout proof and protocol](LEARNING.md) give the exact conditions for perfect classification in these simplified readers. [Raw runs](results/learn.csv) include loss, counts, parameters and memory.

For a real-model reference, [Peng et al., Table 3](https://arxiv.org/abs/2503.14456v2) report English benchmark averages of **71.5** for RWKV7-World3-2.9B and **71.4** for Qwen2.5-3B. On MMLU they report **55.0** and **65.7** respectively. Different training mixtures and budgets make this an illustration of task dependence. We did not train or evaluate those checkpoints.

## Reproduce

The basic experiment needs only Python 3.10 or newer.

```sh
python3 recall.py
python3 -m unittest test_recall
```

The full run used Python 3.12 on Linux, CPU PyTorch, GNU Make and a C++17 compiler. No dataset or model download is needed. From the repository root, run the following.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
make check
make learn
```

- `make check` runs the tests, regenerates [recall](results/recall.csv) and [clue timing](results/cues.csv) results, then compiles and checks the [integer certificate](results/enumeration.txt). The neural tests skip if PyTorch is absent.
- `make learn` writes a fresh `build/learn.csv` for comparison with the committed runs. Other hardware and library versions can change floating-point results.
- `make paper` builds the [manuscript source](paper/study.tex) and figure using ReportLab, pdfLaTeX and Poppler. A TeX Live installation with recommended fonts and extra LaTeX packages is sufficient.
