# V7 prospective test · 2027

These commands cover regular-season Weeks 6–14. They never schedule or publish a submission. Keep the results separate from the [historical study](PROTOCOL.md).

## Before each week's first kickoff

1. Install the [repository dependencies](../README.md). Commit the frozen code and reports. Follow the [V6 instructions](../v6/forward.md) for V2 through V6. Publish each forecast before the weekly deadline and allow time for the additional V7 check.
2. Run `python -m v7.forward lock 6` from the repository root for Week 6, substituting the target week thereafter. Check the earliest kickoff, teams, predictions, coverage counts and omitted IDs.
3. **Publish only the unchanged public file** at `data/v7/forward/2027/week-06.json` before the first kickoff. Retain the commit URL and an independent timestamp tied to its SHA, such as a push or CI event. Keep that evidence for all baseline submissions. The code does not verify public receipts. A local timestamp or digest alone cannot establish timely publication.
4. **Keep the matching input file private** at `data/lines/forward/2027/week-06.json`. Keep a secure local backup. Do not force-add the ignored directory. The public lock includes its SHA-256 digest, calculated on the UTF-8 JSON object with sorted keys, compact separators and one trailing newline. A retry after an interrupted write reuses the existing local evidence. The command refuses to overwrite a public lock.

The lock verifies the V6 forecast and its chain of earlier submissions. It takes V6 point ratings, V3 plays and V4 context and early-down data from the frozen submissions. The [extractor](lines.py) reads spread metadata only for completed prior game IDs in the V2 schedule from the in-season SportsDataverse play-by-play file. Missing quotes contribute no pairwise comparison. The model never requests a target-week line. The historical FPI and same-game spread benchmarks are excluded. If the feed is unavailable or a deadline passes, preserve prior submissions and document the missing week. Never backfill predictions.

## After the games

Run `python -m v7.forward grade 6` with the original checkout, environment, submission chain and private input file. The command checks the input digest and rebuilds the V7 forecast before using the baseline grading chain to validate final scores, fixtures and AP information. It prints JSON and leaves the locks unchanged.

Compare `primary.v7.higher` with `apCorrect` and earlier versions on the same AP decisions. Use `fbs.v7` for the full set of FBS matchups. Both groups report the neutral ranking count, the blind and frozen control counts, and venue forecasts including winner count, margin errors, Brier score and log loss. Only the forecast adds three points to a true host. Neutral gaps smaller than 1e-9 in absolute value receive half credit. Pool counts over eligible weeks, disclose coverage and exclude untimely submissions.

Use `python -m unittest v7.test_forward` for the synthetic offline checks.
