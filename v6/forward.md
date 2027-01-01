# V6 prospective test · 2027

This is a manual test for regular-season Weeks 6–14. No command schedules a job or publishes a submission. Keep these results separate from the [historical study](PROTOCOL.md).

## Before the first kickoff each week

1. Use the [repository environment](../README.md) and commit the frozen code, reports and inputs. Keep the [V6 parameters](../data/v6/report.json) under `next` fixed all season. Follow the [V5 procedure](../v5/forward.md) for V2 through V5. Publish each baseline as soon as it is ready. Leave time for one more download, calculation and publication.
2. Run `python -m v6.forward lock 6`, substituting the current week. Review `data/v6/forward/2027/week-06.json`. The lock contains the V5 file digest, earliest kickoff, source revision, fitted parameters, [luck adjustments](luck.md), coverage, team estimates, order and predictions. Each baseline links to its predecessors. The command checks the deadline again after calculation and refuses to replace a file.
3. **Commit and publicly publish the unchanged lock before the earliest kickoff.** Preserve the exact commit URL and independent host-generated evidence of its publication time tied to that commit, such as a push event or CI receipt. Save proof for every baseline too. The commands do not verify these receipts. Neither a local timestamp nor a digest proves public availability.

V6 rebuilds the V5 point rating before matchup interactions using the frozen weights, V4 features and V5 game extracts. The filter uses the three prior seasons, recruiting history, V3 plays, V4 situation and early-down evidence, and a fresh 2027 SportsDataverse file filtered to completed games on the V2 schedule. The luck adjustment is zero for games missing from the extract. Review and disclose omitted IDs. If the file is unavailable or publication misses the deadline, preserve earlier submissions and report the missing week. Never backfill a forecast.

## After the games

Run `python -m v6.forward grade 6` from the original checkout and environment with the published lock files present. It reconstructs the estimates from frozen evidence, checks the baseline chain and uses V5 grading to verify the fixtures, AP poll and final scores. It prints JSON and leaves the submissions intact. Investigate discrepancies before reporting. Exclude weeks missing timely publication evidence.

- Compare `primary.v6.higher`, `primary.v5.higher`, `primary.scalarCorrect` and `apCorrect` across the same AP decisions. V6 uses the neutral rating gap, with half credit for gaps smaller than 1e-9 in absolute value. The scalar comparator uses V5’s underlying point ratings.
- The `fbs` group covers all matched FBS games. The `venue` count, Brier score and log loss use the home win probability `win6`. Forecasts include a three-point home advantage except on neutral fields. The `intervals` counts measure how often the actual home margin falls inside the 80% and 95% prediction ranges using `sd6`. A team's filter uncertainty `sd` is distinct from the spread of a game outcome.
- The game log preserves baseline fields and adds `v6HomeRank`, `v6AwayRank`, `v6Pick` and the signed neutral gaps `v6` and `scalar`. Pool games across eligible weeks before computing rates. Disclose coverage and all exclusions.

Run `python -m unittest v6.test_forward` for offline tests with temporary synthetic submissions.
