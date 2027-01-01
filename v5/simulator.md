# From projected points to win probability

Given the expected margin, total, possessions per team and scoring volatility, the simulator calculates the probability of every possible regulation margin under a discrete scoring model. The same inputs always give the same answer. There is no random sampling. The calculation is exact for the specified model, up to floating-point arithmetic. The assumptions about football remain approximations.

## Inputs

| Input | Meaning |
| --- | --- |
| margin | Expected first-team score minus second-team score in points. Include any venue adjustment before calling. |
| total | Expected combined score in points. |
| drives | Expected regulation possessions **per team**, clipped to 6–20. |
| volatility | Multiplier on the reference variance of points per drive. One is the reference. Higher values increase the share of empty drives and touchdowns until the largest feasible variance is reached. |

For example, a five-point margin and a 51-point total imply 28 points for the first team and 23 for the second. At 11.5 drives, both teams get 11 possessions half the time and 12 the other half. Their mean scoring rates remain 28/11.5 and 23/11.5 points per drive in both cases. The teams share the drive count. Drawing their counts independently would add a source of scoring imbalance.

For a general pace $d$, each team gets $\lfloor d\rfloor$ drives, with one additional drive for both teams with probability $d-\lfloor d\rfloor$. For either team, divide its projected score by $d$ and bound the resulting per-drive mean $\mu$ to $[0,7]$. This preserves each projected score whenever feasible. Extreme inputs can imply negative scores or more than seven points on every possession. Only the infeasible team scores are clipped. The realized expected margin and total can then differ from the inputs.

## One possession

A possession scores zero, three or seven. We treat a touchdown as seven points. There are no safeties, separate defensive scores, unusual conversions, end-of-game strategy or simulated overtime. Given the drive count, all possessions are independent draws with each team's specified probabilities. Regulation ties count as half a win for each side.

At a fixed mean, mixing just the two adjacent scores produces the smallest possible variance. Mixing only zero and seven produces the largest.

$$
L=\begin{cases}
\mu(3-\mu)&0\leq\mu\leq3\\
(\mu-3)(7-\mu)&3<\mu\leq7
\end{cases}
\qquad H=\mu(7-\mu).
$$

The reference distribution is an 85% share of the high-variance law and 15% of the low-variance law. For positive means up to three points per drive, roughly 71% of scoring drives are touchdowns under this reference. The mix is a modeling assumption. It is fixed across teams and seasons.

Set $V$ to the requested volatility times $0.85H+0.15L$, clipped to $[L,H]$. Multiplying the variance by 1.1 raises it by 10% unless that would exceed the maximum. The multiplier applies to variance, so the standard deviation changes by the square root of that factor. At $\mu=2.5$, the reference variance is 9.75 and the maximum is 11.25. Multipliers above 1.154 therefore all yield the same law at that mean.

The mean and variance determine all three probabilities. With $X$ the drive score, $E[X(7-X)]=12p_3=H-V$, giving

$$
p_3=(H-V)/12,\quad p_7=(\mu-3p_3)/7,\quad p_0=1-p_3-p_7.
$$

## Two exact calculations

The browser uses the probability polynomial $G(z)=p_0+p_3z^3+p_7z^7$. After $n$ drives, the coefficient of $z^s$ in $G(z)^n$ is the chance of scoring $s$ points. At each possible shared count the browser multiplies the first team's score distribution by the reversed second team's distribution to obtain the full margin distribution. It then mixes those conditional distributions. Multiplying the two already mixed score distributions would incorrectly give the teams independent possession counts.

The NumPy batch evaluator only needs the probability of winning. Let $D$ be the signed score difference. Half credit for ties makes the desired probability $(1+E[\operatorname{sign}D])/2$. Take $M=7\lceil d\rceil+1$, or any larger integer. Then $|D|<M$. The periodic sign function on $2M$ integers has a finite sine series. For odd $j$ from 1 through $M-1$ let $\theta_j=\pi j/M$ and $u_j=G_A(e^{i\theta_j})G_B(e^{-i\theta_j})$. With $n=\lfloor d\rfloor$ and $f=d-n$,

$$
P(A)=\frac12+
\frac1M\sum_{j\ \mathrm{odd},\,j<M}
\cot(\theta_j/2)\,\operatorname{Im}\left[u_j^n(1-f+fu_j)\right].
$$

This sums every relevant frequency of a finite distribution. It avoids enumerating all score pairs for the full field. Swapping teams conjugates the terms, so the two probabilities add to one. Two identical projected team scores give a win probability of exactly one half.

## Interfaces and checks

- <code>v5.simulator.probability(margin, total, drives, volatility)</code> accepts finite scalars or NumPy-broadcastable arrays. Use it for the field-wide comparison. It does not add home advantage.
- [v5-sim.js](../v5-sim.js) exports <code>window.v5Probability</code> with the same four scalar inputs. <code>window.v5Distribution</code> also returns <code>left[s]</code> and <code>right[s]</code> for regulation score probabilities, <code>difference[offset + k]</code> for signed margin $k$, <code>offset</code>, <code>tie</code> for regulation draws, and <code>win</code> including half credit. The scalar path uses cumulative probabilities to skip the full histogram.
- Run <code>python -m unittest v5.test_simulator</code> from the repository root. The tests construct the extremal distributions independently, convolve their polynomials, and check margins, ties, per-team means, fractional drive counts and extreme cases. Node.js enables the JavaScript parity test. No season data enters these checks.
