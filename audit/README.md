# When the rankings disagree

[Game explorer](https://cfbrank.org/mistakes.html) · [Measurement plan](PROTOCOL.md) · [Equations](TRIALS.md) · [Pregame data dictionary](CONTEXT.md) · [2027 procedure](../v10/forward.md)

V2 remains the official Top 25. The experiment tests how well pregame ratings order teams by strength. In the 1,879 regular-season games with an AP preference, adaptive updates beat AP by 46 picks. The advantage over either V7 or V10.1 was five picks. We have used these seasons to develop multiple models, so a separate [2027 record](https://cfbrank.org/2027.html) will test the two frozen formulas on new games.

## What went wrong

V7 and V10.1 both got 1,414 right, both missed 377 and each won 44 of the [88 disagreements](../data/audit/disagreements.csv). In 72 disagreements both neutral gaps were within three points. Accounting for venue led to 79 identical picks. When both teams were ranked, V7 won 19–11. With one ranked, V10.1 won 33–25. Even perfect selection between the two rankings would yield 1,502 correct, two short of 80%. Reaching that goal requires getting some shared misses right.

- [USC at UCLA](https://cfbrank.org/mistakes.html#g401858543) shows why rankings and venue picks differ. V10.1 gave UCLA a 0.18-point edge and V7 gave USC 1.22. Both picked UCLA at home. USC won 45–10.
- [Wake Forest vs. Miami](https://cfbrank.org/mistakes.html#g401858318) shows where a faster update helped. Wake Forest’s recent grades improved by 11.69 points. Adaptive reversed two Miami picks and Wake Forest won 34–31.
- [Arizona vs. Texas Tech](https://cfbrank.org/mistakes.html#g401856842) shows the risk. Arizona improved by 21.87 points and adaptive moved it ahead. Texas Tech won 34–26.

We tested each explanation separately on the full field, controlling for predicted gap and home field. A ten-point advantage in recent improvement predicted an extra 0.75 points of margin across 5,164 eligible games (95% range 0.44 to 1.02). It held in both six-season periods and excluding the 88 disagreements. Five points of advantage from preseason history predicted a shortfall of 1.81 points, yet removing history cost 18 net picks on 124 AP reversals. Schedule strength and routs of weaker opponents had intervals spanning zero. Conference comparisons use sparse late-season interconference games. These exploratory relationships can reflect other factors. Target-game efficiency and final margin are hindsight only.

## Three changes to V10.1

Each trial starts from identical preseason ratings. The first two columns count winners ranked higher. Close picks use venue forecasts on one common set of 1,049 games where V2 projected a margin of three or less. Errors use all 5,660 games.

| Model | AP games | All FBS | Close picks | Margin MAE | Brier |
|---|---:|---:|---:|---:|---:|
| V7 | 1,458 | 4,075 | 636 | 12.479 | 0.17998 |
| V10.1 | 1,458 | 4,043 | 618 | 12.702 | 0.18389 |
| Softer margins | 1,446 | 4,011 | 608 | 12.793 | 0.18513 |
| Connectivity | 1,437 | 3,963 | 589 | 13.082 | 0.19006 |
| Adaptive | 1,463 | 4,046 | 623 | 12.668 | 0.18322 |

Only adaptive passed the [checks](PROTOCOL.md) against V10.1. It corrected 31 picks and lost 26. Against AP it gained 125 and lost 79, leading in ten seasons (paired advantage +2.45 percentage points, 95% interval +0.96 to +3.75). Against V7 the interval is −0.68 to +1.16. V7 still led by 29 across all FBS games and by three in 641 recent AP decisions (2023–26). Even on close games, adaptive improved venue picks by five against V10.1 while losing eight neutral picks. The 20,000 paired resamples draw 12 whole seasons with replacement and pool the games. These intervals omit uncertainty from repeated experimentation.

## Reproduction

Install the [repository dependencies](../requirements.txt) and run from the repository root.

```sh
python -m audit.diagnose
python -m unittest audit.test_context audit.test_trials audit.test_benchmark v10.test_forward
```

The historical audit runs offline on the checked-in ESPN [season files](../data/seasons), [SportsDataverse play aggregates](../v3/plays.md) and published forecast ledgers including [V7](../v7/README.md). It verifies matchup identities, weekly cutoffs and V10.1 gap reconstructions. The [full ledger](../data/audit/ledger.csv) includes forecasts, postgame scores and observed play statistics. AP and V1 columns record credit. V5 ranks in round-robin units and uses its separate matchup margin. Other point gaps use home minus away before venue. The [benchmark](../data/audit/benchmark.json) contains season totals, paired intervals and reliability bins. The [diagnostics](../data/audit/diagnostics.json) include period splits, eligibility counts and the conference results. The [browser data](../data/audit/study.js) rounds individual observations to six decimals for display.
