# What was that win worth?

[Interactive rankings](../v9.html) · [Precommitted comparison](PROTOCOL.md) · [Model](model.py) · [Results](../data/v9/report.json)

A game gives the team a grade in points. Add its opponent's current rating to its signed margin, taking three points off at home or adding three on the road. On a neutral field the margin stands.

$$
R_i=\frac{3P_i+\sum_{g\in G_i}\big(R_{o(g)}+m_{ig}\big)}{4+|G_i|}
$$

Here $P_i$ is last season's final rating, $G_i$ contains games completed by the cutoff, $o(g)$ is the opponent and $m_{ig}$ is the adjusted margin. Think of four opening entries, three copies of last year's final and one zero. Before the first game this gives the same 75% carry as V8. With 12 games played, actual games account for 12 of 16 entries. The choices of four entries and three home points were fixed before scoring.

**A real example.** Georgia beat Oklahoma 41–13 at home in 2026. Its adjusted margin was 25. After Week 5, Oklahoma was +10.55, so Georgia got a grade of +35.55. By the last regular-season game Oklahoma was +12.46, raising that same grade to +37.46. Every past snapshot stays as it was. Only the new ranking reflects the new evidence.

## Why the arithmetic works

Each team depends on the others, so solve the whole field together. Equivalently, find the ratings minimizing

$$
\sum_{g=(i,j)}(R_i-R_j-m_{ig})^2+4\sum_i(R_i-0.75P_i)^2.
$$

Each game appears once in the objective. Setting each derivative to zero gives the average above. The second term makes the solution unique, even in disconnected schedules. The browser repeatedly averages the grades until they settle. Each team's total dependence on other ratings is at most $n_i/(4+n_i)<1$, so the iteration converges. Python solves the linear system directly.

## What changed

| Neutral ordering | AP sample | Both ranked | 2023–26 AP | All FBS |
|---|---:|---:|---:|---:|
| Games | 1,879 | 352 | 641 | 5,660 |
| V9 | 1,446 | 250 | 498 | 4,002 |
| Opponents frozen at kickoff week | 1,442 | 245 | 496 | 4,013 |
| Everyone starts at zero | 1,425 | 232.5 | 488 | 3,979.5 |
| Downweight unusual margins | 1,440 | 247 | 498 | 3,982 |
| V8 | 1,435 | 243 | 494 | 4,011 |
| V7 | 1,458 | 253 | 501 | 4,075 |
| AP | 1,417 | 222 | 488 | — |

On games with an AP preference, V9 corrected 39 V8 misses and gave up 28 correct picks. V9 beat AP 102–73 in disagreements. The 95% paired whole-season bootstrap intervals are +0.05 to +1.20 percentage points versus V8 and +0.17 to +2.93 versus AP. Across all FBS games the difference versus V8 was −0.16 points with an interval from −0.50 to +0.18. The advantage depends on the schedule. Of the 29 picks gained against AP, 28 came when both teams were ranked. V9 remains 58 wins short of the 80% target.

The isolated change from freezing to revisiting opponents gained four AP picks with an interval from −0.27 to +0.70 points. The rest of the net improvement over V8 came from the different averaging rule and its history. The robust control reduced the weight on large residuals using the scale in the protocol. The main model counts every point. These comparisons reuse the same seasons, so uncertainty from repeated experimentation is absent from the intervals. A fresh test requires publishing each weekly ranking before kickoff.

Adding three points for the upcoming home team separately produced 1,460 correct venue forecasts for both V9 and V7 on AP games. On all FBS games V9 got 4,051 versus 4,049 for V8 and 4,115 for V7. Their mean absolute errors were 12.78, 12.81 and 12.48 points respectively. Probability diagnostics use the [existing 15-point normal error assumption](../v3/metrics.py).

## Reproduce

Use the [repository environment](../README.md). Run from the project root.

```sh
.venv/bin/python -m v9.replay
.venv/bin/python -m unittest -q
```

The [replay](replay.py) starts from zero in 2011, matches returning programs by ESPN ID and rebuilds from local FBS regular-season results. Conference championships count. Bowls and playoffs do not. V8 supplies the [browser score sheet](../data/v8/scores.js) and the ledger for comparison. The page ignores V8's opening ratings and loads [V9's prior finals](../data/v9/previous.js). With Node installed, tests compare all 120 cutoffs against Python and check that altering a later score leaves earlier predictions unchanged.

The [weekly ratings](../data/v9/ratings.csv) cover the end of Weeks 5–13 and the final regular-season game. The [game ledger](../data/v9/games.csv) gives pre-week neutral home-minus-away rating gaps and AP credit where available. A model tie within 1e-9 receives half credit. V2 stays official.
