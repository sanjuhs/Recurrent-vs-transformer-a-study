# The exact one-bit optimum on the four-vertex example

**The minimum expected log loss is $7/24$ bits per query.** This holds even if a recurrent model can compute an arbitrary two-bit summary of all four prefix bits in one step. The [C++ certificate](enumeration.cpp) checks the lower bound. A simple streaming policy achieves it.

## Experiment

1. Four independent fair bits $X_1,\ldots,X_4$ arrive. The reader keeps a two-bit state $S$.
2. A uniformly random edge $e=\{i,j\}$ of the complete graph on four vertices is revealed. An independent fair bit $Y$ arrives. The reader updates its two-bit state to $T_e=f_e(S,Y)$.
3. The reader learns the question. Given $e$, the query asks for $X_i$, $X_j$, or $Y$ with probabilities $1/4,1/4,1/2$ independently of the bits. The decoder knows $e$ and sees only $T_e$ and the question.

Logarithms are base two. An optimal decoder predicts each bit's conditional distribution. Its expected loss on edge $e$ is

$$
L_e=\frac{1}{4}\left[H(X_i\mid T_e)+H(X_j\mid T_e)+2H(Y\mid T_e)\right].
$$

We average over all six edges. Randomized strategies cannot beat the best deterministic one. Fixing their independent random tapes yields deterministic strategies, and the randomized loss is an average of their losses. Optimizing the decoder again for each fixed tape can only help.

**Achievability.** Save $X_1,X_2$ and then keep $Y$ plus one saved endpoint when possible. Five edges touch the saved pair. On these, only one endpoint is unknown, giving loss $1/4$. The sixth edge has two unknown endpoints, giving loss $1/2$. The mean is $7/24$. For comparison, two-bit records and a four-bit state let the reader keep one bit of each prefix record, then one bit of each endpoint and both bits of $Y$. This achieves $1/4$ per requested bit.

## Reproduce

From the repository root, run the following with a C++17 compiler.

```sh
g++ -std=c++17 -O3 -Wall -Wextra -pedantic enumeration.cpp -o /tmp/k4-enumeration
/tmp/k4-enumeration > /tmp/k4-enumeration.txt
diff -u results/enumeration.txt /tmp/k4-enumeration.txt
```

The [recorded run](results/enumeration.txt) used GCC 14.2. The program requires only the C++ standard library and 32-bit or wider unsigned masks. It exits with status 1 if either partition count is wrong or the check fails. **All comparisons use integers.** There are no floating-point tolerances.

## Why the search covers every encoder

A deterministic prefix map groups the 16 equally likely inputs into at most four cells. State labels are arbitrary. Splitting a cell can only help because every downstream map can ignore the distinction. We can therefore enumerate partitions into exactly four nonempty cells, even when a candidate was originally using fewer states. The same argument applies to the eight possible $(S,Y)$ pairs for each final map. The prefix map is shared by all six edges. Given that map, each edge can optimize its final map independently.

The function `partitions` chooses each next cell to contain the least remaining input. It enumerates all nonempty remainders by walking their bit masks. This gives one ordering per partition. The number of partitions of $m$ inputs into four nonempty unlabeled cells is

$$
\frac{4^m-4\cdot 3^m+6\cdot 2^m-4}{24}.
$$

The counts are 171,798,901 for $m=16$ and 1,701 for $m=8$. No graph symmetries are needed.

## An integer lower bound on entropy

For a cell containing $n$ equally likely outcomes of which $k$ have a 1 in the bit of interest, put $r=\min(k,n-k)$. The function `mass` uses

$$
5n\,h_2(k/n)\ \ge\ \min(16r,3n+4r).
$$

Here $h_2$ is binary entropy, and empty cells contribute zero. To prove the bound, use symmetry to restrict to $p=r/n\in[0,1/2]$. Concavity gives a lower bound by the two line segments joining $(0,0)$, $(1/4,4/5)$ and $(1/2,1)$. The middle point is below the true curve since $h_2(1/4)=2-(3/4)\log_2 3>4/5$ by $3^5<2^8$. Multiplication by $5n$ gives the integer expression.

Summing these masses for a bit over the cells and dividing by five times the total number of equally likely outcomes gives a lower bound on its conditional entropy.

## Why pruning is safe

For each edge, two lower bounds apply to $4L_e$.

* By data processing, $H(X_i\mid T_e)\ge H(X_i\mid S)$ because $Y$ is fresh and independent. The same holds for $j$. Thus $4L_e\ge H(X_i\mid S)+H(X_j\mid S)$.
* Three independent bits have entropy three, and $T_e$ has at most two bits. Hence $4L_e\ge H(X_i,X_j,Y\mid T_e)\ge1$ by conditional subadditivity.

Let $u_i$ be the sum of prefix masses for bit $i$, so $u_i/80\le H(X_i\mid S)$. The function `pruned` first tests $3\sum_i u_i\ge7\cdot80$, since each vertex occurs on three edges. If that fails, it tests the stronger condition

$$
\sum_{\{i,j\}}\max(80,u_i+u_j)\ge 7\cdot80.
$$

Either condition proves $\sum_e 4L_e\ge7$, which certifies average loss at least $7/24$.

The remaining 10,080 prefix partitions each need six searches over 1,701 final partitions. For these, `final_bound` counts the **32 equally likely strings** $(X_1,X_2,X_3,X_4,Y)$ behind the eight possibly unequal-probability inputs $(S,Y)$. It sums the two endpoint masses plus twice the new-bit mass over all final cells. For each edge it minimizes this integer over the final partitions. Summing the six minima and dividing by $6\cdot4\cdot5\cdot32=3840$ lower-bounds the achievable loss for that prefix map.

The smallest lower bound in this last group is $1290/3840$, above the target $1120/3840$. The pruned group includes the matching streaming policy. Together these checks certify the exact optimum.
