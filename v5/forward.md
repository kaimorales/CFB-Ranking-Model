# Optional 2027 V5 forecast

This manual trial covers regular-season Weeks 6–14. Keep prospective results separate from the [historical experiment](PROTOCOL.md). No submission is scheduled or published automatically.

## Before kickoff

1. Use Python 3.12 with NumPy, pandas and PyArrow. Commit the code and frozen reports before the first forecast. Keep the [V3 weights](../data/v3/report.json), [V5 weights and reduced V4 coefficients](../data/v5/report.json) and baseline inputs fixed for the season.
2. Follow the [V2](../v2/forward.md), [V3](../v3/forward.md) and [V4](../v4/forward.md) instructions in order. Publish each submission as soon as it is ready. Allow time for another download, calculation and review before the earliest kickoff.
3. Run `python -m v5.forward lock 6` for Week 6, substituting the target week thereafter. Review `data/v5/forward/2027/week-06.json` for the three baseline digests, times, coverage, team order and game forecasts. The command checks the deadline again after the calculation and refuses to overwrite a file.
4. **Commit and publicly publish the unchanged lock before the first kickoff.** Preserve a link to each exact commit and independent host-generated timestamp tied to its SHA, such as a push or CI event. Keep proof for each of V2–V5. A local lock time, Git author date or digest alone cannot establish timely publication. This command does not verify receipts. Exclude submissions without that proof and document missing weeks. Never backdate or replace a lock.

V5 checks the first eight V4 feature columns against the V3 scores. It averages V3 and the reduced V4 score with all five player coefficients fixed at zero. It uses the V2 schedule of completed prior games to extract [offensive splits](style.md) and [special teams](special.md) from the 2027 SportsDataverse play file. The lock includes these aggregates, the matched counts and omitted game IDs. Missing observations contribute no additional evidence. Check and disclose sparse coverage. If the file is unavailable or the deadline passes, leave V5 missing and preserve the other submissions.

## After final scores

Run `python -m v5.forward grade 6` with the same source, environment, reports and original locks. The command checks the chain of submissions, reconstructs V5 from frozen inputs and uses the V4 grading process to check fixtures, scores and the AP poll. It prints JSON without rewriting submissions or downloading new play data. Investigate any discrepancy before reporting a week.

Compare `primary.v5.higher` against `primary.v3.higher`, `primary.v4.higher`, `v2Correct` and `apCorrect` on the same AP decisions. The `fbs` section covers every scheduled FBS matchup. Pool matched games across all nine weeks and disclose omissions.

- **Higher** counts wins by the team with the greater neutral round-robin mean. A difference below 1e-9 in absolute value earns half credit. Multiply a team's rating by 12 for expected wins per 12 games.
- **Direct** counts wins by the favorite in the individual neutral matchup. Its pick can differ from the ranking.
- **Venue** uses the [simulator](simulator.md) with three points added for the host except at neutral sites. Brier score and log loss use this win probability. Margin errors use the adjusted point forecast.

Run `python -m unittest v5.test_forward` for offline checks with temporary synthetic submissions and a partial Parquet feed.
