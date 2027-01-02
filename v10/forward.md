# 2027 prospective study · V10.1 and the adaptive challenger

Weeks 6–14 of the FBS regular season. The primary outcome is how often the higher neutral rating wins where the AP orders the two teams. Also score all FBS games and venue forecasts separately. Use the same games for comparisons, give ties within 1e-9 half credit and pool counts across eligible weeks. Keep the 2015–26 replay separate.

## Frozen specification

The [model](model.py) and [calibration](calibration.py) are fixed all season. The two slopes are 1.0153230467299177 for scores and 1.4558235934412906 for plays. The [tests](test_forward.py) recover them from the 5,660 pre-week FBS predictions in the [V10 ledger](../data/v10/games.csv). The [lock script](forward.py) checks the archived V9 and V10 ratings against their original digests. Twice V10 minus V9 gives the previous efficiency rating. Returning programs match by ESPN ID. New teams start at zero.

Each week the V2 snapshot supplies completed scores, fixtures and the AP poll. The V3 snapshot supplies only prior play counts. V10.1 fits both neutral ratings using the [V9 solver](../v9/model.py), falls back to scores when play evidence is missing, then averages the rescaled ratings. Upcoming venue enters only the game forecast. Its probability uses the historical 15-point normal residual assumption. V7 is optional and contributes no inputs.

Each lock contains two complete rankings and two forecasts per fixture. The [adaptive challenger](../audit/trials.py) uses exactly the same opening ratings and game observations. Each completed week updates the field as a batch. Two successive errors in the same direction increase uncertainty for the next game. A bye preserves that history. The reference disables that increase, reproducing the V10.1 simultaneous average. Both models are frozen before the season. Keep results for both regardless of which leads.

## Before kickoff

Use the repository environment and committed model sources. Repeat the example for each week. Create the [V2](../v2/forward.md) and [V3](../v3/forward.md) locks once. Use the existing files if those commands already ran. Confirm the FBS membership count for 2027 before the first lock.

```sh
python -m v2.forward lock 6 --teams "$FBS_COUNT"
python -m v3.forward lock 6
python -m v10.forward lock 6
```

Check the fixture list, first kickoff, play coverage and predictions in `data/v10/forward/2027/week-06.json`. Publish the original three locks before the earliest kickoff, keeping the revision and an independent public host receipt tied to the exact published files. A server-timestamped push or CI event is suitable. A local timestamp or commit author date alone is insufficient. If comparing with V7, follow its [submission procedure](../v7/forward.md) separately and keep its raw quote file private.

After checking that the host receipt covers the exact published locks, record its HTTPS URL and timezone-aware ISO 8601 timestamp. For separate publications use the last receipt and retain evidence for all earlier files.

```sh
python -m v10.forward record 6 "$RECEIPT_URL" "$RECEIVED_AT"
```

The software checks dates and the local file chain. A human must verify the linked host evidence. The receipt can be entered later if publication actually preceded kickoff. Skip late or unverifiable submissions and disclose missing weeks. Never reconstruct a missed lock after kickoff.

## After final scores

Choose **one** command. Include V7 when its publication and private evidence are available.

```sh
python -m v10.forward grade 6 --v7-receipt "$V7_RECEIPT_URL" "$V7_RECEIVED_AT"
# Without a timely V7 submission
python -m v10.forward grade 6
```

The grader recomputes the locked forecast, checks current final fixtures and AP ranks via V2 and stores `result-06.json`. The optional V7 command verifies the earlier chain and protected local evidence through the V7 grader. If the schedule or locked inputs differ, preserve the files and document the discrepancy. Missing V7 observations do not count as V7 losses.

Lock, receipt and result files are write-once. Recording and grading rebuild the [tracker](../data/v10/forward/2027/tracker.js). Use `python -m v10.forward tracker` to regenerate that display from stored files. The public tracker shows only the official CFB Rank picks from the first lock and the AP. Publish the receipt, result, generated `results-06.csv` (using the current week) and tracker updates alongside the unchanged locks. The other comparisons remain in the research files. These commands never publish or schedule anything. Run `python -m unittest v10.test_forward` for the offline rehearsal.
