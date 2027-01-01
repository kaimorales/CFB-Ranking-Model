# Shrinking volatile scoring events

A team can force a fumble and still lose the scramble for the loose ball. The [game extracts](../data/luck/) estimate the portion of the scoring margin that might reverse on a replay. Positive points favor the designated home team, including at neutral sites. Subtract the net adjustment once from the observed home-minus-away margin. The original score and winner remain the evaluation targets.

These are fixed modeling assumptions. They cannot tell us how lucky a particular team really was. Kicking ability, ball security, field position, the ability to force turnovers and return skill all matter. The correction deliberately retains part of each event's impact.

## Three adjustments

- **Recovery**. Start with a four-point swing between keeping and losing a possession and a 50% chance for each team to recover. Keep a quarter of the deviation in the margin. That gives the recovering team a 1.5-point adjustment. Count explicit recovery events on scrimmage downs one through three. Fourth down can change possession regardless of the recovery. Skip ambiguous fumbles and require agreement with the team in possession at the end of the play.
- **Returns**. Give the returning team three points of adjustment for a touchdown on an interception, opponent fumble, kickoff or punt. That is half the value of the touchdown before conversion. A fumble returned for a score can count for both the possession change and the return, for a combined 4.5 points. Ordinary interceptions receive no adjustment. Require the endpoint to agree with the returning team.
- **Kicking**. Use the same fixed distance curve as [V5](../v5/special.md). For an ordinary field goal attempt from 15 to 75 yards, set the reference make probability to $p(d)=1/(1+\exp((d-48)/8))$. The kicking team's adjustment is $1.5(\mathbf{1}_{\mathrm{made}}-p(d))$, half the three-point residual. This preserves some credit for beating the distance benchmark. Blocked kicks are excluded.

Each component is signed home minus away. Round the components to six decimals, sum to $s$, and store $9\tanh(s/9)$ to six decimals in the net column. This limits the influence of several unusual events in one game. For example, a home recovery and a missed 48-yard field goal by the visiting team produce $1.5 + 0.75 = 2.25$ before compression, or about 2.20 points to subtract from the home margin.

## Coverage and reproduction

The extracts adapt the [SportsDataverse contributors’ ESPN play-by-play files](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_pbp) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Feed corrections can affect a later rebuild. The calculation uses observed plays only. It ignores polls, betting odds, expected points and provider win probabilities.

Keep regulation plays from the completed FBS games in the supplied schedule. Remove plays flagged as penalties, no-plays, negated plays, two-point attempts, fake kicks or onside kicks. Require 20 scrimmage plays on downs one through four for each team. This covers 8,547 of 8,659 games in 2015–26, including all 775 in 2026. A missing game gets no adjustment. A measured zero remains distinguishable from missing coverage in the CSV.

With the [annual files](../v3/plays.md#reproduce) saved as YEAR.parquet in a local directory, run the following from the repository root.

```sh
.venv/bin/python -m v6.luck --cache /tmp/pbp3
.venv/bin/python -m unittest v6.test_luck
```

For a live forecast, call `v6.luck.from_games(path, games, teams)` with the available partial Parquet file, only completed games before the cutoff, and the team mapping. For the replay, `v6.luck.load(year)` returns the same mapping from ESPN game ID strings to net points. Select earlier games by ID before updating ratings.
