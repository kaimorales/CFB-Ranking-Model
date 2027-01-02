# V10 · Beyond the final score

[Interactive study](../v10.html) · [Frozen plan](PROTOCOL.md) · [Formula](model.py) · [Primary results](../data/v10/report.json) · [Follow-ups](../data/v10/followups.json)

V10 ranked 1,457 of 1,879 winners higher. V7 got 1,458 and AP got 1,417. V10 fixed 46 V7 misses and gave back 47. Its −0.05 percentage point difference from V7 has a paired 95% interval of −0.76 to +0.67. Against AP it gained 121 picks and lost 81, a +2.13 point advantage with an interval of +0.60 to +3.42. The intervals resample whole seasons together 20,000 times. They omit the effects of repeated work on this history.

## One change to V9

Give equal weight to points and play efficiency. For a team in game $g$, use its signed score margin $M_g$, advantage in play success in percentage points $S_g$, and advantage in capped yards per play $Y_g$. Take $H_g$ as 3 at home, −3 away and zero at a neutral site.

$$
D_g = \frac{2M_g + S_g + 10Y_g}{4}-H_g,
\qquad R_i = \frac{3P_i + \sum_{g\in G_i}(R_{o(g)} + D_g)}{4+|G_i|}.
$$

The opponent's current rating and adjusted margin give one game grade. Add three copies of last year's rating $P_i$ and one zero, then average. Recompute simultaneously from only completed weeks. The [V9 derivation](../v9/README.md) still applies. The point conversions and weights are fixed modeling assumptions. A team can lose on the scoreboard and still post a positive adjusted margin.

A successful play gains at least 50%, 70%, 100% or 100% of the yards needed on downs one through four. Limit each gain to −10 through +20 yards and count a turnover as zero yards and a failure. See [play eligibility and coverage](../v3/plays.md). The existing [SportsDataverse play data](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_pbp) adapted under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) cover 8,545 of 8,659 FBS games in 2015–26. Use just the scoreboard and venue for the other 114 and the 2011–14 warmup. All methods start from zero in 2011. Carry by ESPN team ID.

## Matched results

| Neutral ordering | AP games | Both ranked | 2023–26 AP | All FBS |
|---|---:|---:|---:|---:|
| Games | 1,879 | 352 | 641 | 5,660 |
| V7 | 1,458 | 253 | 501 | 4,075 |
| V9, scores only | 1,446 | 250 | 498 | 4,002 |
| Half score, half success | 1,452 | 252 | 502 | 4,038 |
| Half score, half capped yards | 1,456 | 243 | 498 | 4,036 |
| Efficiency alone where available | 1,430 | 239 | 489 | 3,977 |
| **V10** | **1,457** | **244** | **501** | **4,042** |
| AP | 1,417 | 222 | 488 | — |

V10 gained eight picks on V7 when just one opponent was AP-ranked and lost nine when both were ranked. For **game forecasts**, add three points at home separately. V10 beat V7 by three on AP games, 1,463 to 1,460. Across all FBS games V7 led 4,115 to 4,086 and had lower mean absolute margin error, 12.48 versus 12.79. Both figures matter when interpreting that narrow win.

## Follow-ups after seeing V10

[Calibration](CALIBRATION.md) changes units. [Season memory](MEMORY.md) changes how evidence ages and where the preseason rating starts. The main study remains fixed.

| Follow-up | AP games | Both ranked | 2023–26 AP | All FBS |
|---|---:|---:|---:|---:|
| V10.1, calibrated | 1,458 | 245 | 500 | 4,043 |
| Conference prior alone | 1,455 | 245 | 497 | 4,044 |
| Six-week half-life alone | 1,453 | 249 | 494 | 4,051 |
| V10.2, both changes | 1,452 | 248 | 494 | 4,055 |

V10.1 converted 44 misses and gave back 44 correct calls against V7. Its interval is −0.65 to +0.69 percentage points. For each season we fit two slopes through zero using earlier FBS seasons only. The score rating and play rating have the same linear opponent adjustment. Their unscaled average recovers V10, so the play rating also equals twice V10 minus V9. The page uses this identity for opening values, and applies current-season factors to both opening and game terms. The forecast adds home advantage after the neutral calculation. These exploratory results need a new season with public pregame timestamps. V2 remains official.

## Reproduce

From the repository root, install the [project dependencies](../README.md) and use the checked-in data.

```sh
.venv/bin/python -m v10.replay
.venv/bin/python -m v10.followups
.venv/bin/python -m unittest -q
```

[Games](../data/v10/games.csv) stores neutral home-minus-away gaps, with AP credit blank for games the poll could not order. [Original](../data/v10/ratings.csv) and [calibrated rankings](../data/v10/calibrated.csv) cover 120 cutoffs, through Weeks 5–13 and regular-season finals. Conference championships count. Bowls, playoff games and FCS opponents are excluded. Ties within 1e-9 get half credit. [Follow-up gaps](../data/v10/followups.csv) and [memory rankings](../data/v10/memory.csv) retain all trials. With Node available, tests check both browser formulas against Python. The replay also reconstructs the V9 baseline for every graded game.
