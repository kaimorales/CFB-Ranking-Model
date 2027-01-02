# V10.1 · Three isolated tests

January 1, 2027. These specifications were written before running the three challengers. The sample has already informed earlier experiments. All three tests are retrospective.

## Common starting line

Each trial starts each season with the same V10.1 opening strengths. Only the treatment of games within that season changes. This keeps a changed opening rating from a prior experiment from affecting the comparison. None of the three trial ratings enters another trial. No parameters will be selected from these results.

Use the [V10.1 conversions](../v10/CALIBRATION.md) estimated on preceding seasons only, with both factors equal to one in 2015. Call them $a,b$. The opening vector is $p=0.75(aS+bP)/2$, with $S,P$ the previous season's unscaled score and play ratings by program ID, zero for new teams. Get the common prior history from the [original replay](../v10/replay.py), including score-only warmup from 2011 through 2014.

For each completed week, each game contributes a row $x$ with +1 for home, −1 for away. Let $m$ be the signed home score margin less three points at a true home field. Let $q$ be the [V10 play-only measurement](../v10/model.py) with the same home correction. With missing coverage set $q=m$. Use $d=(am+bq)/2$. Given all earlier rows $X$, the comparison graph has Laplacian $L=X^TX$. Write $A=4I+L$. By linearity, the original V10.1 rating is

$$r=A^{-1}(4p+X^Td).$$

Verify each V10.1 gap against the existing game ledger within 1e-9. All reported gaps use home minus away neutral ratings, before the first game of that week. Test Weeks 6–14 of 2015–26 on all 5,660 FBS games and the unchanged 1,879 AP decisions. No poll, quoted odds or upcoming opponent enters a rating. Only the separate venue forecast adds a home advantage for the upcoming game.

## Soft · Diminishing returns

Replace the score component $m$ with $28\tanh(m/28)$, including its use as the fallback for missing play data. Keep any observed play measurement unchanged. The curve is symmetric and nearly linear near zero, and its magnitude approaches four converted touchdowns. It softens one game's score margin, even when the model expected a blowout.

## Network · Schedule connectivity

Start with the original rating. Discount its movement from opening strength in directions where the schedule offers little information.

$$r_{network}=p+(I-4A^{-1})(r-p).$$

For a graph direction with Laplacian eigenvalue $\lambda$, the retained movement is $\lambda/(\lambda+4)$. A direction separating disconnected groups gets no new evidence. A weak bridge contributes less than many independent links. The baseline already shrinks toward the opening rating. This trial asks whether extra shrinkage helps. It keeps a single rating per team, with no opponent-specific reranking.

## Adaptive · Persistent surprises

Use the same prior mean $p$ and a covariance $C=I/4$ in units of one game's observation variance. For each team about to contribute a completed game, take its signed prediction errors in its two most recent active weeks of this season. Let $z=\max(0,e_{-2}e_{-1})$, or zero without two active weeks. Add

$$Q_{ii}=\frac{1}{4}\frac{z}{15^2+z}$$

to that team's variance once before updating. The 15-point scale comes from the [existing forecast convention](../v3/metrics.md). A team that beats its rating or falls short twice in a row becomes more responsive. Opposite signs add no variance. An idle week adds no variance and consumes no history.

For just the completed week's rows $B$ and measurements $d_w$, use the same pre-week ratings for every surprise. With $D=C+Q$, compute

$$e=d_w-Br,\quad K=DB^T(I+BDB^T)^{-1},\quad r\leftarrow r+Ke,\quad C\leftarrow D-KBD.$$

The visitor's error has the opposite sign. If a team appears twice in a week, record the mean signed error as a single observation for future weeks. Neither the target week's outcomes nor its participants can change the already frozen rating. With variance additions disabled the sequential update reproduces the common baseline.
