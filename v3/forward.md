# Optional 2027 challenger

The [v2 test](../v2/forward.md) stands alone. Run this companion manually for regular-season Weeks 6–14 only. It never edits v2, publishes files, schedules jobs or promotes a candidate.

## Before kickoff

1. Commit the frozen v3 source, 2024–26 season inputs and `data/v3/report.json`. Use Python 3.12 with the project packages, pandas and PyArrow. Follow the v2 instructions first, including independent proof of publication. Do not delay v2 for play data.
2. After creating the weekly v2 lock, run `python -m v3.forward lock 6` for Week 6. The command reads that lock, downloads the [SportsDataverse annual parquet](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_pbp) and selects only the declared columns and earlier FBS game IDs. It uses the report’s frozen `nextWeights` and three completed seasons of program history. All current scores come from v2’s locked prior weeks.
3. Review `data/v3/forward/2027/week-06.json` alongside the original v2 file. Check the first kickoff, full slate, ratings, neutral picks, point forecasts, probabilities, matched play counts and omitted IDs. Commit and **publish the unchanged v3 lock before the earliest kickoff**. Preserve independent host-timestamped proof for both commits, such as public CI events identifying each SHA. Local timestamps and Git author dates alone cannot prove publication. There is no automatic publication or verification of the host timestamp.
4. Repeat weekly. If the annual file is unavailable, the schema changes, or the publication deadline passes, disclose that week as missing. Never backfill or replace a submission. If publication is late, disclose it and exclude it from prospective claims even if the local command succeeded.

## After final scores

Run `python -m v3.forward grade 6` with the same source and historical data. The JSON report goes to standard output. The grader checks the original v2 file against its saved SHA-256 digest, reconstructs the forecasts from locked game aggregates and weights, then delegates final-score and fixture checks to v2. It never refreshes postgame play data. Changed schedules, edits or late locks can stop grading. Preserve and disclose discrepancies.

The lock stores paired offense counts as CSV and lists uncovered prior games. Mismatched team IDs show the participant IDs observed in omitted games. Missing or incomplete plays contribute no play signal. Even with zero matches, all scores and predictions remain. Report coverage for every submission and disclose shortfalls. The annual release can lag games or be revised, so these aggregates document what was actually available at lock time.

Compare neutral `primary.higher` with `v2Correct` and `apCorrect` on the same AP decisions. The `fbs` block covers every game. See [metrics](metrics.md) for the separate venue, margin and probability measures. Report all nine weeks, including misses and missing submissions. The prospective set requires externally verified timely publication.

Run `python -m unittest v3.test_forward` for a synthetic offline test using temporary files.
