# What the literature already establishes

This reading list focuses on the closest results we found. Links use specific arXiv versions so that the section and theorem numbers remain stable. Some are recent preprints. The absence of an identical theorem in these papers does not establish priority.

## What can recurrence express?

| Source | Result and relevance |
|---|---|
| [Wen, Dang & Lyu, *RNNs Are Not Transformers (Yet)*](https://arxiv.org/abs/2402.18510v4) | Definition 4.2 and Theorem 4.6 cover INDEX and related retrieval tasks. Their separation uses explicit resource assumptions, including how memory and precision scale. This directly precedes the basic question in this repository. |
| [Jelassi et al., *Repeat After Me*](https://arxiv.org/abs/2402.01032v2) | Theorem 2.7 and Corollary 2.8 bound the probability of copying a uniformly random string with limited state. Predicting one requested bit and reproducing a whole string are different scoring problems. |
| [Song et al., *Minimal Width for Universal Property of Deep RNN*](https://arxiv.org/abs/2211.13866v2) | Theorem 5 gives approximation of continuous past-dependent maps on a compact domain at fixed sequence length. Depth and learned weights may depend on the target, length and error tolerance. This is compatible with growing memory requirements. |
| [Peng et al., *RWKV-7 “Goose” with Expressive Dynamic State Evolution*](https://arxiv.org/abs/2503.14456v2) | Section 4.1, Eq. (17) gives the matrix update. Table 15 counts stored entries. Table 3 reports competitive averages and different per-task scores. Section 7.3 and Table 6 study multi-query associative recall as state size and model width vary. Appendix D studies regular languages under explicit assumptions. |

## What information can be used?

| Source | Relevance |
|---|---|
| [Chen et al., *The Capability Convergence Hypothesis*](https://arxiv.org/abs/2607.14144v2) | Theorem 1 gives the uniform random-binding entropy bound with total accessible memory counted before the question. |
| [Bang & Pawłowski, *Neural Information Causality*](https://arxiv.org/abs/2605.09316v2) | Theorem 3 and Proposition 4 distinguish information retained in a representation from information that the query can extract. Our small readout experiment illustrates that distinction. |
| [No & Weissman, *Universality of Logarithmic Loss in Lossy Compression*](https://arxiv.org/abs/1709.00134v1) | Section II explains optimal posterior prediction under logarithmic loss. This is why our score in the delayed-clue experiment has an entropy interpretation. |
| [Wang, Lim & Gastpar, *Information-Theoretic Caching*](https://arxiv.org/abs/1504.00553v2) | Proposition 1 treats independent files and independent requests with known popularities. Their cache/update-rate result is a close precedent for storing the most likely records at a single decision. |
| [Goseling & Simeone, *Soft-TTL*](https://arxiv.org/abs/1807.03537v1) | Studies decreasing fractions of files over time with an average memory constraint. Fractional retention has a substantial prior literature. |
| [Yang, Piantanida & Gündüz, *The Multi-layer Information Bottleneck Problem*](https://arxiv.org/abs/1711.05102v1) | Studies successive descriptions of an initial source and relevance at multiple layers. Our tree also introduces fresh independent records along a path. |

## Which tests are closest?

[Park & Yang, *When Less Memory Helps*](https://arxiv.org/abs/2611.40596v1), particularly Figure 4, examine cues before a list and selective recall in recurrent models including RWKV-7. [Lindqvist & Orvieto, *Eliciting the Recall Capacity of Linear Attention*](https://arxiv.org/abs/2611.32969v1) study state scaling and show that changes to training can improve recall. There is already strong motivation to separate what a model could store from what it learns to retrieve.

## What might be worth publishing?

The most specific candidate is the **finite divisibility result** in [Theorem 2](paper/study.pdf). A clue names a subset of old records just before a fresh, high-priority record arrives. The question distribution stays fixed across timing conditions. The result identifies when *any* encoding into a fixed number of states can attain the early-clue optimum. An exact [certificate](ENUMERATION.md) covers the smallest case.

Before treating this as a conference contribution, we would want to do the following.

1. Check for equivalent results under sequential source coding, caching with side information, successive refinement, random access codes and bounded-memory communication. Seek independent review of the equality argument and finite search.
2. Test the **same delayed-clue protocol** with full recurrent blocks, softmax attention and memory-matched cache policies. Count all saved activations, model-dependent metadata and accessible inputs. Quantize persistent states if claiming a hard bit budget.
3. Compare equal training compute, equal parameter count and equal memory in separate controls. Vary the time of the clue while keeping records, cue content and questions paired. Include a simple storage policy and a Bayes decoder as controls.
4. Report excess log loss above the optimum, per-seed uncertainty, out-of-distribution lengths, and whether a similar effect predicts recall in less artificial data. The current neural runs test ordinary INDEX with a simplified reader. They establish no such transfer.
