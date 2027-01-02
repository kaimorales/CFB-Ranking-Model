# 2027 prospective test

This manual workflow covers regular-season Weeks 6–14 under the [frozen protocol](PROTOCOL.md). It reads public ESPN data, writes one local file per week and prints grades to standard output. It has no scheduler or publishing step. The retrospective results are separate.

## Before the first kickoff

1. Run from the repository root using Python 3.12 with the project dependencies installed. Commit the protocol and source first. Keep the same frozen [strength model](ratings.md) all season. Confirm the 2027 FBS membership count independently and use it for `FBS_COUNT` below.
2. Wait for the week's AP Top 25 and all previous results. Allow time to inspect and publish the snapshot **before the earliest kickoff**. For Week 6, run

   ```sh
   python -m v2.forward lock 6 --teams "$FBS_COUNT"
   ```

3. Verify the AP ranks, source revision, cutoff, field and full fixture list in `data/forward/2027/week-06.json`. Commit that **unchanged file** and publish it to a public Git remote before kickoff. Retain a link to the exact commit and independent evidence of the host’s receipt time, such as a public, server-timestamped push or CI event tied to that SHA. The local UTC timestamp and user-controlled Git author and committer dates alone cannot establish timely publication.
4. Repeat for each subsequent week through Week 14. Never rerun a lock after a missed deadline or overwrite a published file. Disclose late or missing weeks, changed fixtures and failed submissions in the final report. Preserve the original submission even when it cannot be graded.

The lock records the full prior FBS game inputs, unrounded ratings, team order, AP ranks and poll date, scheduled matchups, the two methods’ picks and the source revision. Team ratings use only earlier regular-season weeks, starting with Week 1. The model chooses the higher neutral rating without another home adjustment. An absolute difference below 1e-9 records a null model pick for half credit. A null AP pick means equal AP ranks or two unranked teams.

## After all games are final

Use the original snapshot and the same frozen code. For Week 6, run

```sh
python -m v2.forward grade 6
```

Save the JSON output separately if needed. The grader checks the snapshot against the AP list, FBS field, final fixtures and predictions reproduced from the stored pregame inputs. It uses the locked picks to score the actual winners. The `primary` sample contains exactly the games where AP ordered the teams. The report also includes all FBS games, matched Top 25 and venue samples, plus game-level decisions. Only nonempty samples appear. For each sample, divide total correct credit by `n` for accuracy. Pool counts across all eligible weeks before comparing percentages. Report coverage and missing weeks alongside the scores.

To update the public tracker, use the same lock in the [manual publication workflow](../v10/forward.md). Record the host receipt and grade the week there. The public counts come from these official picks.

## Limits and checks

- The tool rejects duplicate local files, incomplete polls, missing weeks, duplicate games, unexpected game states, late locks and changed or incomplete submissions. It cannot prove local file history or independently detect every omission in a provider’s feed. Check the slate against a second schedule and confirm the clock before submitting.
- Canceled games are skipped. Postponed, suspended, in-progress or rescheduled games can block locking or grading. A changed kickoff time, field, AP list or matchup also stops automatic grading. Document the discrepancy and retain the original record. Do not edit picks to force a match.
- Team names, IDs and schedule metadata must remain stable. The shared ESPN endpoints and schemas may change. No network credentials are needed.
- Run `python -m unittest v2.test_forward` for a fully offline dry run with 2026 data, mocked ESPN responses, a simulated clock and a temporary output directory. The test creates no 2027 submission.
