# Optional 2027 V4 forecast

Follow the [frozen V2 process](../v2/forward.md) and the [V3 companion](../v3/forward.md) first. This is a separate, manually published submission for Weeks 6–14 of the 2027 regular season. It never changes either baseline or schedules a run.

## Before kickoff

1. Use Python 3.12, NumPy, pandas and PyArrow. Commit the model, the 2024–26 seasons, 2026 player boxes, recruiting data, frozen [context table](../data/context/next.json) and [V4 report](../data/v4/report.json) before issuing a forecast. Keep those inputs and the report's `nextWeights` fixed all season.
2. Publish the V2 and V3 files without waiting for V4. Leave time for the annual play and player downloads, review and publication. Run `python -m v4.forward lock 6` for Week 6, replacing 6 with the current week thereafter.
3. Review `data/v4/forward/2027/week-06.json`. Check both baseline digests, timestamps, matchup list, neutral ratings, venue-adjusted predictions and coverage. The tool checks the clock again after downloading and fitting. It refuses to overwrite a lock.
4. **Commit and publicly publish the unchanged file before the first kickoff.** Keep a link to the exact SHA and a public host-generated timestamp tied to that SHA, such as a push or CI event. Record separate proof for V2, V3 and V4. The local lock time, Git author date and file digests alone cannot prove publication. This tool does not publish, verify receipts or recover a missed window.

V4 uses V2’s prior schedule and the exact V3 play aggregates. It reads [SportsDataverse play data](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_pbp) and [player boxes](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_player_box) only for prior game IDs. It derives contextual success, competitive early-down control and roster features using the same rules as the replay. It saves team features and per-feed coverage, including omitted game IDs. Individual athlete records stay out of the public lock. Missing observations contribute no new signal. Every scheduled FBS matchup still receives a forecast.

A delayed annual release can leave a feed sparse or unavailable. Inspect the counts and report partial coverage. If a file cannot be read or a submission is late or missing, disclose the affected week and preserve the other submissions. Never replace, backdate or silently fill a missing lock.

## After final scores

Run `python -m v4.forward grade 6` with the same code and original files. It prints JSON and leaves all three locks untouched. It verifies the baseline digests, deadline and V4 forecasts against the saved features and weights. V2 checks final scores, fixtures and AP rankings. Grading never reloads play data, recruits, athlete boxes or future outcomes to update a pick. Document changed schedules and unresolved discrepancies.

Compare `primary.v4.higher` and `primary.v3.higher` with `v2Correct` and `apCorrect` on the same AP decisions. The `fbs` section covers all games. Keep [venue-adjusted forecasts and losses](../v3/metrics.md) separate from the ranking test. Pool matched games, report all nine weeks and exclude any submission lacking independent proof of timely publication.

Run `python -m unittest v4.test_forward` for synthetic offline checks in temporary directories.
