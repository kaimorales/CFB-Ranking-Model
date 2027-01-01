# Opponent-adjusted yards per play

This exploratory comparison measures how efficiently teams gain and prevent yards. It gives each game equal weight. It uses no scores, rankings, preseason estimates or previous seasons. It was specified before comparing its results with other methods and does not enter the rule for choosing the default model.

## Calculation

For each game, divide each team's total offensive yards by its rushing attempts plus pass attempts. Subtract the visiting team's yards per play from the home team's. For a prediction in week *w*, fit only games through week *w − 1* in the same season. Predict this differential with a team rating difference and a shared home-field term. Fit all teams simultaneously to adjust for their opponents.

$$
\min_{r,b}\;
\sum_{g}\big[y_g-(r_{h_g}-r_{a_g}+b\,I_{g})\big]^2
+3\left(\sum_i r_i^2 + b^2\right).
$$

Here $I_g$ equals one for true home games and zero at neutral sites. The fixed penalty of three stabilizes early ratings and shrinks teams with no games to zero. The comparison uses the higher neutral rating $r_i$ without adding home field again. See the [evaluation plan](PROTOCOL.md) for matched games, cutoffs and the separate 2020 results.

This measure includes all offensive plays in the official totals, including late snaps in lopsided games. It ignores field position, turnovers, special teams and the value of an individual down. Historical box scores may include later statistical corrections. These are retrospective reconstructions.

## Data and attribution

The [SportsDataverse contributors](https://github.com/sportsdataverse/sportsdataverse-data) distribute annual [ESPN college football team box scores](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_team_box) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The adapted files in [data/efficiency](../data/efficiency/) retain only regular-season FBS matchups in the corresponding [schedule snapshots](../data/seasons/), join each side by ESPN game and team IDs, and store total yards and calculated play counts. All 7,935 games in 2016–26 have both sides, including 508 games in 2020. The source's total yards sometimes differ from the sum of the rushing and net passing fields. The calculation consistently uses the reported total.

Two games needed official school records because ESPN had missing or zero play counts.

- [Army at Duke, October 8, 2016, final game book p. 2](https://static.goduke.com/custompages/stats/2016-17/football/final_book_1000816_army.pdf#page=2). Duke gained 189 yards on 66 plays. Army gained 214 on 54.
- [Army–Navy, December 13, 2025, official team stats](https://goarmywestpoint.com/game-center/17651). Navy gained 272 yards on 66 plays. Army gained 202 on 44. This week falls after the evaluation window.

Run `python -m v2.efficiency` from the project root to rebuild the extracts from the 11 annual CSVs. Supply one or more years to refresh a subset. The replay itself runs offline. Verify ID coverage, the training cutoff, source parsing and the two corrections with `python -m unittest v2.test_efficiency`.
