# When can recurrence match attention?

Suppose the model reads a password and you ask for one character. It matters whether you ask **before** or **after** it has read the password. If you tell it which position matters ahead of time, it can save that character. If you wait, it has to prepare for every question.

## A one-pass impossibility result

The **INDEX** problem gives the model a fresh string $x$ of $n$ bits, followed by an index $j$ from 1 through $n$. Its answer should be $x_j$. Fix its trained weights. Before the question arrives, all input-dependent information available later must fit into one of at most $2^B$ states. There is no second pass.

**Perfect recall on every string requires $B \ge n$.** When $B<n$, the $2^n$ strings outnumber the states. Two strings end in the same state. Ask about a position where they differ. From the same state and the same question, a decoder cannot always give two different answers. Randomization cannot give zero error either. On a finite problem one can fix the coins of an almost surely perfect strategy.

This argument allows arbitrary nonlinear computation. More training can change which inputs collide. It cannot prevent every collision at this budget.

- Count all recurrent layers, token shifts, auxiliary caches and any scratchpad that can be reread. A hybrid with retrieval has more memory. An input-independent position clock is harmless.
- A fixed number of exact real coordinates need not have a finite bit budget. For instance, $s_t=(s_{t-1}+x_t)/2$ with $s_0=0$ has $2^n$ distinct exact values after $n$ steps. Resolving them needs increasing precision.
- Full-context attention typically keeps keys and values for each position or rereads the prompt. A fixed-window Transformer that permanently discards everything else also faces a finite-state limit.
- Goose uses fixed-size matrix states and token shifts at recurrent inference. [Peng et al., Table 15](https://arxiv.org/abs/2503.14456v2) list 5,242,880 matrix entries plus 163,840 token-shift entries for RWKV7-World3-2.9B. At a hypothetical 32 bits each, that is 20.625 MiB per stream. Constant in length can still mean large. Physical storage gives an upper bound on information, with no guarantee that the model uses every bit.

## A full-attention witness

For each supported length, supply the data positions $i,i^2$ and a query token carrying $j$. Map a bit to value $v_i=2x_i-1$. In a scaled dot-product head of width four choose

$$
k_i=(i,i^2,0,0),\qquad q_j=(8j,-4,0,0).
$$

The query token itself has zero key and zero value. For earlier data positions the score is

$$
q_j^\top k_i / 2 = 2j^2 - 2(i-j)^2.
$$

Subtract the maximum before taking exponentials. The wanted value has weight 1. The sum of all competing data weights is at most

$$
2\sum_{r=1}^{\infty}\exp(-2r^2)\le \frac{2}{e^2-1}<1.
$$

So the sign of the softmax output recovers the right bit even when every other bit disagrees. The self token contributes zero to the numerator. The output threshold gives exact classification. Finite logits still incur positive log loss.

This is a constructive family using explicit positional features and a growing cache. Positions and integer scores require $O(\log n)$ bits. The proof uses ideal arithmetic. The [implementation](recall.py) uses Python integers for scores followed by stable floating-point exponentials. It does not assert unlimited context with a deployed model's fixed positional scheme. See also [Wen, Dang and Lyu, Theorem 4.6](https://arxiv.org/abs/2402.18510v4).

## Two positive results for recurrence

**For exactly $n$ input bits**, an $n$-cell shift register solves the same task. A ReLU RNN on binary inputs can shift left and append the current bit, since its coordinates are nonnegative. With a one-hot question $q$ it reads the saved string $h$ via $\sum_i \mathrm{ReLU}(h_i+q_i-1)$. There is no gap at sufficient memory. A task like reporting whether the number of ones is odd needs only a two-state XOR update for arbitrary lengths.

**For any finite vocabulary and fixed context limit $L$**, give a sufficiently large RNN one state coordinate per possible prefix. Start with the empty prefix active. From a prefix $p$ and token $a$, set the coordinate of $pa$ to $\mathrm{ReLU}(h_p + \mathbf{1}[x=a] - 1)$ and reset the empty coordinate. A linear output table can store the target Transformer's logits for each prefix. This construction can be exponential in $L$. It proves representability by a general RNN. It offers no efficient training method and makes no claim that a particular RWKV checkpoint realizes this table. For continuous inputs on a compact domain see [Song et al., Theorem 5](https://arxiv.org/abs/2211.13866v2).

## Average performance on random bits

Let the input bits be independent and fair. Sample the question independently from a known distribution $q$. Denote the final state by $S$. All entropies below use base two.

### Log loss

The minimum expected negative log probability is the conditional entropy. Define $a_i=I(X_i;S)$. Each $a_i$ lies in $[0,1]$, and independence plus conditional subadditivity gives

$$
\sum_i a_i \le I(X;S) \le H(S) \le B.
$$

The Bayes loss is $1-\sum_i q_i a_i$. Therefore the optimum for integer $B$ is **one minus the sum of the largest $\min(B,n)$ query probabilities**. Keep those bits. On an unknown bit, predict a fair coin. For uniform questions this gives $\max(0,1-B/n)$ bits per query. For weights 70%, 20%, 10%, storing just the most likely bit achieves 0.30 bits per query. This static allocation is closely related to [Wang, Lim and Gastpar, Proposition 1](https://arxiv.org/abs/1504.00553v2).

### Classification accuracy

For uniform questions, each state defines an $n$-bit string of answers. The fraction of inputs within Hamming distance $r$ of even one of these strings is at most $2^{B-n}\sum_{k=0}^r {n \choose k}$. The error probability is the expected Hamming distance divided by $n$. Sum the lower bounds on the probabilities of distance greater than $r$ to obtain

$$
p_{\rm err} \ge \frac{1}{n}\sum_{r=0}^{n-1}
\max\left(0,1-2^{B-n}\sum_{k=0}^r {n \choose k}\right).
$$

Fixing independent random coins first and averaging preserves this bound. A complementary asymptotic bound is $h_2(p_{\rm err})\ge 1-B/n$ for the optimal decoder. Indeed $H(X_j\mid S,j)$ averaged over the question is at most the entropy of the binary error indicator. At fixed $B$ the best uniform accuracy therefore approaches 50% as $n$ grows.

| Input bits | State bits | Shift register | Accuracy ceiling for any such state | Full attention | Minimum state log loss |
|---:|---:|---:|---:|---:|---:|
| 2 | 1 | 75% | 75% | 100% | 1/2 |
| 4 | 2 | 75% | 81.25% | 100% | 1/2 |
| 8 | 4 | 75% | 82.8125% | 100% | 1/2 |
| 8 | 8 | 100% | 100% | 100% | 0 |
| 12 | 4 | 66.67% | 78.03% | 100% | 2/3 |

The ceiling can be loose. The attention column has access to all positions. Run **python recall.py** to regenerate [the exact counts](results/recall.csv) and **python -m unittest test_recall** to check the two-bit optimum over all 256 encoder/decoder pairs. The [learned readers](LEARNING.md) have separate precision and readout constraints.
