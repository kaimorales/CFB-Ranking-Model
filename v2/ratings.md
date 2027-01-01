# Fixed rating specifications

Each call to <code>ratings(season, through, variant)</code> takes one decoded season snapshot, fits from scratch using weeks up to and including <code>through</code>, and returns every FBS team’s unrounded score in descending order. To evaluate week $w$, pass $w-1$. No model reads AP ranks. Only the wins-first benchmark uses the Coaches Poll or conference membership. These specifications use no preceding-season results.

Given no observations for a team, its rating is zero. Before the season all ratings are tied. A tie in numerical ratings carries no directional information. Indexing teams by their ESPN string IDs keeps the matrix order and display order deterministic. The wins-first benchmark also breaks exact ties by average opponent quality. Compare scores within a model and season. They are neither probabilities nor calibrated betting lines.

## Margin ratings

For each game $g$, let $h$ and $a$ denote the listed home and away teams, $m_g$ the signed home score minus away score, and $H_g$ three points at a home field or zero at a neutral site. Each team has one coefficient $r_i$. We minimize

$$
\sum_g w_g\left[(r_h-r_a)-y_g\right]^2+3\sum_i r_i^2.
$$

The default target and weight are

$$
y_g=28\tanh\left(\frac{m_g-H_g}{28}\right),\qquad w_g=1.
$$

The venue adjustment comes before the smooth cap. A three-point home win has target zero. A one-point home win gives a negative target. Extreme blowouts approach a magnitude of 28. The rating difference compares two teams on a neutral field. The model fits each opponent simultaneously, so a given margin against a stronger opponent generally earns a higher rating.

For a row of $X$ with $+1$ at $h$, $-1$ at $a$ and zeros elsewhere, and diagonal weight matrix $W$, the code accumulates and solves

$$
(X^\mathsf{T}WX+3I)r=X^\mathsf{T}Wy.
$$

The penalty keeps the system positive definite even when teams have yet to play or schedules are disconnected. With just one game, the home and away ratings are $y/5$ and $-y/5$. The zero center for disconnected schedules comes from this penalty. There may be little direct evidence comparing teams from different groups early in a season.

| Variant | Fixed change from the default |
| --- | --- |
| <code>strength</code> | The exploratory model in [strength.py](../experiments/strength.py). |
| <code>wins</code> | Target is the sign of the observed margin, +1 or −1, with zero for ties. No venue adjustment. |
| <code>raw</code> | Use the venue-adjusted scoring margin directly, without the smooth cap. |
| <code>neutral</code> | Set the home adjustment to zero at every site, retaining the smooth cap. |
| <code>recent</code> | Weight each game by $2^{-(t-w)/6}$ at cutoff $t$ for game week $w$. A game six weeks old receives half weight. The penalty stays fixed. |

The variants change the historical data entering the loss function. They do not add a home advantage to the returned team ratings.

## Offensive and defensive units

The <code>units</code> specification fits points per team per game, with an unpenalized scoring intercept $\mu$. Positive attack $o_i$ means scoring more, and positive defense $d_i$ means conceding fewer points. For the two observed scores $P_h,P_a$, minimize

$$
\begin{aligned}
&\sum_g \left[P_h-H_g/2-(\mu+o_h-d_a)\right]^2 \\
&+\sum_g \left[P_a+H_g/2-(\mu+o_a-d_h)\right]^2 \\
&+3\sum_i(o_i^2+d_i^2).
\end{aligned}
$$

The API <code>units(season, through)</code> returns a dictionary of (attack, defense) pairs and the fitted intercept separately. With unequal schedule lengths the intercept may differ from the sample mean. With no games it returns zero for both components and a placeholder zero for the unidentified intercept.

The combined score $r_i=o_i+d_i$ is algebraically identical to <code>raw</code>. To see why, let $s_i=o_i-d_i$. The difference between the two score residuals is $m_g-H_g-(r_h-r_a)$, while their sum depends only on $s_h+s_a$ and the intercept. The two squared residuals sum to half the squared difference plus half the squared sum. The penalty becomes $\tfrac32\sum_i(r_i^2+s_i^2)$. The part involving $r$ is therefore one half of the raw-margin objective, with the same minimizer. This supplies a numerical cross-check. It does not count as a second independent model comparison. The two components reflect all points scored, including defensive and special-teams scores, with no possession or pace correction.

## Corrected wins-first benchmark

The <code>v1</code> benchmark freezes the [corrected scoring rules](../model.py) used for the 2026 regular season. It scores each game twice, once from each team's perspective. Historical replays use each season’s FBS membership and the same fixed conference rules as the current site. This is a reconstruction, so earlier published tables with different inputs can differ.

For a ranked opponent with Coaches rank $r$ and poll points $p$, set $q=1-(r-1)/24$ and $Q=0.8q+0.2p/p_{\max}$. The denominator is the highest vote total in the same poll. For an opponent outside that poll, set $q=0$ and $Q=0.25+0.5f$, where $f$ is the opponent’s FBS win fraction through the end of that game’s week. A tied game contributes half a win to this fraction. Each prior week retains its own $Q$. No season-end SRS is used.

The location factor $L$ is 1.04 away, 1 at neutral sites and 0.985 at home. Let $b$ be the absolute margin capped at 14. The win and loss factors $(s,k)$ equal $(1,1)$ for ranked opponents, $(0.85,1.05)$ for unranked SEC, Big Ten, ACC, Big 12 or Notre Dame opponents, and $(0.40,1.30)$ for all other unranked opponents. The signed game values are

$$
\begin{aligned}
V_W&=(1+0.60Q)L(1+0.008b)s(1+0.70q),\\
V_L&=-(0.90+0.30Q)L\max(0.70,1-0.01(14-b))k(1-0.40q),\\
V_T&=0.30(1+0.40Q)L.
\end{aligned}
$$

The corrected loss factor gives smaller penalties to close losses. Let $\bar Q$ average all opponents, $n$ count unranked wins, $R$ count ranked wins and $\bar Q_R$ average the ranked opponents defeated. Set $C=0.90$ when $R=0$ and $\bar Q<0.55$, and $C=1$ otherwise. The score is

$$
C\left[(0.50+1.10\bar Q)\,0.93^{\max(0,n-1)}\sum_gV_g+
0.30R(0.70+0.30\bar Q_R)\right].
$$

When $R=0$ the last term is zero. The discount for unranked wins applies to the entire sum of game values.

## Reproduction

Run <code>python -m unittest v2.test_ratings</code> from the repository root with NumPy and the local season snapshots available. Tests check the time boundary, shrinkage, home adjustment, half-life, a direct least-squares solution, attack and defense signs, the raw-margin identity, and agreement with the published 2026 wins-first Top 25 to twelve decimal places. No network access or fitting to evaluation results is required.
