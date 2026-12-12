# How much of a recurrent state can a query use?

Read a random bit string, then answer a question about one position. We train four small readers from scratch. Three use the matrix recurrence in [RWKV-7, Eq. (17)](https://arxiv.org/abs/2503.14456v2) with different output layers. The fourth uses a scaled dot-product softmax head over the entire prefix. None is a complete language model.

## Results

| Bits $n$ | Width $d$ | Shared | Tied | Bilinear | Attention | Recurrent state (floats) | Attention cache (floats) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 8 | 100% | 100% | 100% | 100% | 64 | 64 |
| 12 | 8 | 91.27% | 100% | 100% | 100% | 64 | 192 |
| 32 | 8 | 65.28% | 99.998% | 99.982% | 100% | 64 | 512 |
| 32 | 32 | 99.68% | 100% | 99.985% | 100% | 1,024 | 2,048 |

At length 32 and width 8, the shared and tied readers each used **1,336 learned parameters and 64 floats of state**. Reusing the value projection to give each query a distinct output vector raised mean accuracy from 65.28% to 99.998%. The tied reader made six errors across 393,216 decisions pooled over three seeds (3, 3 and 0 errors respectively). Both readers start with exactly the same weights and then train end to end, so they can learn different encodings.

Each accuracy is the mean across three training seeds. The [raw CSV](results/learn.csv) includes counts, log loss in bits per query, trainable parameter counts and memory sizes. Rows labeled delta, tied, bilinear and attention correspond to the four accuracy columns in order. At lengths 4 and 12 evaluation covers every string and query, including examples encountered in training. At length 32 it covers all 32 questions on each of 4,096 independently drawn strings, using a fixed test generator. A perfect sampled score gives no guarantee on unseen strings.

## Two exact limits for these particular decoders

A width-8 state here has 64 float32 numbers, or 2,048 bits of storage. The longest input has only 32 random bits. The general finite-memory impossibility theorem cannot explain these errors by itself. **How the query reads that state also matters.**

Let $S$ denote the final $d \times d$ matrix, $q_j$ the query for position $j$, and $z_j$ its output logit. The value projection at position $j$ is $v_j=b_j+x_j b_\ast$ for a learned positional vector $b_j$, signed bit $x_j$, and learned sign projection $b_\ast$. The tied output uses only the learned positional vector and the shared output vector. It never reads the original bit or its input-dependent value at query time. The bilinear variant learns an independent output vector $u_j$ for each address, adding $(n-1)d$ parameters.

We predict 1 if $z_j>0$ and 0 otherwise. In exact real arithmetic, each of these results is necessary and sufficient for perfect classification of every string.

| Reader | Logit | Condition for perfect recall |
|---|---|---|
| Shared output | $u^\top S q_j$ | $n \le d$ |
| Tied output | $(u+b_j)^\top S q_j$ | $n \le d^2$ |
| Bilinear output | $u_j^\top S q_j$ | $n \le d^2$ |

**Necessity.** Write all $n$ logits as $z=My$ with fixed weights and a vector $y$ that depends on the string.

- For shared output, $y=S^\top u$ has dimension $d$ and row $j$ of $M$ is $q_j^\top$.
- For tied and bilinear outputs, flatten $S$ into $y$ of dimension $d^2$. Each logit is linear in these entries, with coefficients from $u_j q_j^\top$ flattened in the same order. For the tied reader set $u_j=u+b_j$.

If $n$ exceeds the dimension of $y$, there is a nonzero vector $c$ with $c^\top M=0$. Choose its sign so at least one entry is positive. Set the target bits to 1 wherever $c_i>0$ and 0 elsewhere. Correct classification would imply $c^\top z>0$, contradicting $c^\top M=0$.

**Shared output construction.** For $n \le d$, let $e_i$ denote basis vector $i$. At step $i$ use key $k_i=e_i$, value $v_i=x_i e_1$ for signed bit $x_i$, query $q_i=e_i$ and output vector $u=e_1$. Set $\xi$ to ones, $\alpha$ to zeros and gate projections to zero. This makes the decay a positive scalar $w$ on every coordinate. Column $i$ is zero before its first write, so the erase term vanishes. Each later write only decays that column. The final logit is $w^{n-i}x_i$, which has the correct sign.

**Bilinear output construction.** For $n \le d^2$, assign each address $i$ a distinct matrix cell $(r,c)$. Use $k_i=q_i=e_c$, $v_i=u_i=e_r$, $\xi=1$ and $\alpha=2$ in every channel. Zero the decay projection and set the rate projection to $x_i \ln 2$ in every channel. These choices give

$$
w=\exp(-e^{-1/2}/2)>2/3,\qquad
a=\sigma(x_i\ln 2) \in \{1/3,2/3\},\qquad
\tilde k_i=(2a-1)e_c=x_i e_c/3.
$$

The transition scales column $c$ by $w-a>0$ and all others by $w>0$. The write adds $x_i/3$ only to the chosen cell, which starts at zero. Later steps preserve its sign because they write to other cells and all scale factors are positive. Query $i$ reads that cell directly.

**Tied output construction.** Use the same cell assignment and gates as for the bilinear output. Set $b_i=e_r$, $b_\ast=0$ and $u=0$. Then $v_i=e_r$ and $u+b_i=e_r$ as required for both the write and the read. The sign enters through the rate gate.

Unit tests instantiate all three constructions. Very long decay chains can underflow in finite precision. These proofs give no precise average accuracy and apply only to the simplified readouts. Full RWKV-7 includes nonlinear processing. At $n=d=32$ the shared construction attains 100%, while its learned weights fall a little short. Existence and finding the weights are different questions.

## Protocol

- Each length and width gets a fresh model. At position $i$ all four readers receive a one-hot address and one sign $x_i \in \{-1,+1\}$. All four use identical initial weights for keys $k$, values $v$ and queries $q_j$. Attention, shared and tied readers start with the same shared output vector. Bilinear delta initializes each entry of $u_j$ independently from a normal distribution with variance $1/d$. Address tables grow with $n$. We do not test extrapolation to new lengths.
- After processing the prefix, we ask every possible question in parallel. Each answer depends only on the saved prefix and its own query. This averages the loss over a uniformly random query exactly. The attention reader computes $\operatorname{softmax}(q_j^\top K^\top / \sqrt{d}) V$ with all prefix rows visible. Each recurrent reader computes $S q_j$.
- All three recurrent readers use learned vectors $\xi, \alpha$, independent linear gate projections $A,D$ of the same inputs and $S_0=0$. At each step the following equations update the state using pointwise gates and a normalized removal key $p$.

$$
a=\sigma(A),\quad w=\exp(-e^{-1/2}\sigma(D)),\quad
p=\operatorname{normalize}(k \odot \xi),\quad
\tilde k=k \odot (1+\alpha \odot (a-1))
$$

$$
S_t=S_{t-1}\bigl[\operatorname{diag}(w)-p(a \odot p)^\top\bigr]+v\tilde k^\top.
$$

- These computations isolate a recurrent update and an attention read. They omit token shifts, normalization of the head output, feed-forward layers and other blocks. The persistent prefix tensors occupy $d^2$ floats for each recurrent variant or $2nd$ for cached attention. These are the actual inference representations used here. They exclude weights, known position, training activations and temporary work space. An implementation could also recompute the keys and values from saved inputs. The shared and tied readers have equal parameter counts. The four models differ in computational cost.
- Each run draws 64 random strings per step for 350 steps, with matched training data across methods and widths for each length and seed. Optimization uses mean binary cross entropy with logits, Adam with learning rate 0.025, default moments, no weight decay and gradient norm clipped at 1. We evaluate the final weights of all three seeds (1, 2, 3). This is a small experiment with a single training budget and no hyperparameter sweep.

## Reproduce

From the repository root with a Python virtual environment activated, run the following. The recorded run used Python 3.12 and PyTorch 2.8.0+cpu with one CPU thread. Other systems and library versions can change floating-point results.

```sh
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m unittest discover -p test_learn.py
python learn.py --output results/rerun.csv
```
