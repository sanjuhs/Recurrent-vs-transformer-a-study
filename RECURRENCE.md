# How much of the past does prediction actually need?

A sequence can be too long to copy and still be easy to predict. The useful quantity is the information about the future that survives in memory. This gives us a positive question to test. **How close can a learned recurrent state get to the best possible next-token loss at a given memory and training budget?**

[Training curves](#what-happened-with-eight-times-the-training) · [One-bit example](#one-bit-can-match-the-entire-history) · [Approximation theorem](#how-far-can-a-finite-state-predictor-go)

## In what sense does recurrence encompass attention?

Any standard causal Transformer can run as a state update. Let the state contain position and all layers' key and value caches. On an incoming token, execute each layer, append its keys and values, and emit the next-token distribution. This is exactly the recurrent form

$$
(S_t,p_t)=F_\theta(S_{t-1},x_t).
$$

The caches can grow with context. With a fixed maximum context, there is also an exact finite-horizon simulation by a general prefix-state RNN, though its size can be exponential. See the [construction](FOUNDATIONS.md#two-positive-results-for-recurrence).

Some full attention calculations have much smaller recurrent summaries. Suppose a head has only $M$ distinct possible keys $\kappa_m$ after position transforms. Let $c_m$ be a running count for key $m$ and $u_m$ the running sum of the associated values. With a full causal prefix, a scaled query $q$, and scores given by the dot product alone, the exact output is

$$
\frac{\sum_{m=1}^{M} e^{q^\top\kappa_m}u_m}
     {\sum_{m=1}^{M} e^{q^\top\kappa_m}c_m}.
$$

This follows by grouping identical terms in softmax. The number of scalar slots stays fixed, though exact counts and sums can need growing precision. Position-dependent biases or distinct keys at every position can destroy the saving. These constructions describe general recurrence. They give no inclusion theorem for a specific fixed-size RWKV-7 network.

There is a complementary strength in state tracking. [Peng et al., Appendix D, Theorem 3](https://arxiv.org/abs/2503.14456v2) construct a four-layer RWKV-7 recognizer for each regular language. Model width can depend on the language. Their construction uses idealized normalization and precision assumptions, including rescaling discussed in Appendix D.3. The proof concerns representability, and makes no prediction about a particular trained checkpoint.

## One bit can match the entire history

Start with a fair bit. At each step emit a blank with probability $c$. Otherwise repeat the last nonblank bit with probability $1-e$ or flip it with probability $e$, with $0<c<1$ and $0<e<1/2$.

A recurrent predictor needs exactly one bit after initialization. On a blank, leave the state alone. On a bit, overwrite it. The remembered bit lets the predictor produce the exact full-history distribution forever, even across arbitrarily many blanks. With $h_2$ the binary entropy function, its optimal next-token loss is

$$
L_{\text{state}} = h_2(c)+(1-c)h_2(e).
$$

A predictor seeing only the most recent $W$ raw symbols can do just as well whenever that window contains a bit. Once the initial bit falls outside the window, all $W$ symbols are blank with probability $c^W$. In that case the missing bit is fair by symmetry, so the best window predictor pays

$$
L_{\text{window}}-L_{\text{state}}=(1-c)c^W[1-h_2(e)]>0.
$$

For $c=0.75$, $e=0.10$ and $W=4$, the one-bit predictor scores **0.92853** bits per token, against **0.97053** for the best four-symbol predictor. The [test](test_prediction.py) groups all possible histories by what each model can observe, computes posterior losses directly and checks the formula. Full-history attention also has the necessary information. An architecture with contextualized features reaching beyond $W$ need not obey this raw-window bound.

## How far can a finite-state predictor go?

**For every fixed stationary source on a finite vocabulary, and every tolerance $\varepsilon>0$, some finite-state recurrent predictor attains expected next-token log loss within $\varepsilon$ bits of the full-history optimum.** This is a standard consequence of conditional entropy convergence. The comparison assumes the same source of information for both predictors.

Use base-two entropy and consider prediction in steady operation. Let $H_W=H(X_0\mid X_{-W},\ldots,X_{-1})$. As $W$ grows, $H_W$ decreases to $H_\infty$, the conditional entropy given the entire past. To see why, apply bounded martingale convergence to each token's conditional probability as more past is revealed. Entropy is continuous and bounded on the finite probability simplex, so expected entropies converge too.

Choose $W$ with $H_W-H_\infty<\varepsilon/2$. A shift register holding the latest $W$ symbols has at most $|\mathcal V|^W$ states in steady operation. A table gives the next-token distribution conditional on each state. The exact table achieves $H_W$. With finitely many rows, we can smooth and approximate them to finite precision for less than $\varepsilon/2$ additional loss. The existence claim follows. A full-history Transformer cannot do better than $H_\infty$ in expectation on that same source.

**What training can buy.** If the source is also ergodic, at a fixed $W$ the empirical frequencies of all positive-probability contexts and their successors converge almost surely along a sufficiently long sample. Thus a smoothed frequency table with fixed pseudocounts approaches $H_W$ on an independent stream in the limit. The table may be enormous. This proof allows the memory budget to depend on the source and the desired accuracy. It supplies neither a rate nor a guarantee about gradient descent in one fixed model. Actual text can also shift distribution.

**What compression buys.** The shift register is only a worst-case construction. Histories that imply the same distribution over every finite future can share a state. After observing any possible next symbol, their updated future laws still agree by conditioning. This is why the one-bit example works. See [Shalizi & Crutchfield on predictive states](https://arxiv.org/abs/cond-mat/9907176v2).

For a deterministic learned state $S=f(H)$ of history $H$, target token $Y$, and readout $Q$, the excess expected log loss in bits decomposes exactly as

$$
\mathbb E[-\log_2 Q(Y\mid S)]-H(Y\mid H)
=I(Y;H\mid S)+\mathbb E_S D_{\rm KL}\big(P(Y\mid S)\Vert Q(Y\mid S)\big).
$$

Insert and subtract $H(Y\mid S)$ to obtain the identity, using base-two KL. The first term measures predictive information that the state has lost. The second measures how well the readout uses what survives. Training the whole system may reduce both terms. A better decoder alone cannot recover information already discarded. This identity motivates the experiment below. We do not separately estimate the terms from trained models.

## What happened with eight times the training?

![Test loss across 2,800 optimizer steps for three recurrent readouts and full attention](results/curves.png)

We extended the [32-bit INDEX experiment](LEARNING.md) at width 8 from 350 to 2,800 steps. All readers train on the same random strings within each seed. Each is initialized from scratch once per seed. We evaluate every possible question on the same 4,096 independently drawn strings at every checkpoint. The test set is reused across runs. It is possible for a training draw to repeat a test string.

| Mean test loss in bits per question | 350 steps | 2,800 steps | Final errors over 393,216 decisions |
|---|---:|---:|---:|
| Shared recurrent | 0.7209 | 0.7024 | 136,551 |
| Tied recurrent | 0.0002473 | 0.0000005883 | 0 |
| Bilinear recurrent | 0.001087 | 0.000001795 | 0 |
| Full attention | 0.000007957 | 0.0000003008 | 0 |

The tied reader's loss fell about **420-fold**. The ratio of its mean loss to the attention reader’s mean loss fell from about **31 to 2**. At the final checkpoint both had perfect sampled accuracy, with a small remaining difference in confidence. Improvement was uneven. The tied reader made 6 errors at step 350, 100 at step 1,750 and 0 at step 2,800. The shared reader remained near 65% accuracy. Its readout has an [exact rank constraint](LEARNING.md#two-exact-limits-for-these-particular-decoders).

The tied model and shared model both have 1,336 parameters and store 64 floats. The attention baseline has 792 parameters and caches 512 floats. The comparison matches updates and training strings. Compute, parameter counts and memory differ across architectures. The three seeds share test strings, so the pooled decisions are not independent trials. This is a test of simplified memory mechanisms at one length. Extrapolating these curves to language models or inferring an eventual crossover would require further evidence.

### Evidence from language modeling

[Peng et al., Table 5](https://arxiv.org/abs/2503.14456v2) compare RWKV-7 2.9B and Qwen2.5-3B on text compression, where lower is better. Goose does better on English Wikipedia (8.47% vs 8.96%) and worse on GitHub Python (5.16% vs 4.15%). Their seven-domain averages are 7.74% and 7.66%. Different training histories preclude attributing these differences to training duration.

Two other recurrent architectures provide useful evidence about the broader claim.

- [Beck et al., *xLSTM Scaling Laws*, ICLR 2026](https://arxiv.org/abs/2510.02228v2) report lower validation cross-entropy for xLSTM at matched estimated compute across the budgets they studied. The best models at each budget can have different sizes. This supports the possibility of a recurrent advantage on language modeling. It does not show that training a single RWKV model longer will produce a crossover.
- [Dao & Gu, *Transformers are SSMs*, Table 3](https://arxiv.org/abs/2405.21060v1) report Pile validation perplexities of **6.09** for Mamba-2, **6.13** for Transformer++ and **5.95** for a hybrid with six attention layers. These runs used 2.7B parameters and 300B training tokens. This is one endpoint, with a small difference between the pure models.

### Reproduce the curves

After the [main setup](README.md#reproduce), run the commands below. The experiment uses 12 training runs, the original Adam settings and 24 evaluations per run. To preserve very small losses we evaluate the signed logit loss with double-precision softplus. This differs slightly from float32 binary cross entropy in the original CSV. Classification counts at step 350 agree exactly across all 12 runs. Shading shows the range across seeds. The script omits step zero from the log-scaled chart and keeps it in the [data](results/curves.csv).

~~~sh
python curves.py --workers 3
python -m pip install matplotlib==3.10.8
python plot_curves.py
~~~
