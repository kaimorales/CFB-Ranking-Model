# What the model knew before kickoff

[Pregame replay](context.py) reconstructs each [V10.1](../v10/README.md) rating from scores and play extracts. It starts with zero ratings in 2011. Each week’s entire field uses only completed earlier weeks. Calibration uses historical pregame gaps and results from earlier seasons’ Weeks 6–14. The current matchup identifies which teams to compare. Its score and play statistics become eligible for rating updates only after the whole week is recorded.

The 5,660 records use ESPN game IDs. Each pair of fields beginning with `home` and `away` describes the named side, even at a neutral site. Every point difference below is home minus away.

## Team measurements

| Suffix | Interpretation |
|---|---|
| Conference | This season’s FBS affiliation. Independents can share an affiliation label without playing in a league. |
| Games | Number of earlier FBS games in this season. |
| Rating | V10.1 neutral rating at this cutoff. |
| Opening | 75% of the preceding final ratings, converted with this season’s two scale factors. A program missing from the previous active field starts at zero. |
| Season | Refit the entire field using four zero opening entries for everyone, with the same scales. |
| Prior | Rating minus Season, including the effect of opponents’ opening values. A negative number means history is holding this team down. |
| SOS | Average current rating of every opponent faced so far, counting repeat games. This is descriptive. Earlier results affect both teams’ ratings. Zero is a placeholder when Games is zero. |
| Blowouts | Wins by at least 28 scoreboard points against a below-average team. Remove that particular result from the field and solve again to classify the opponent. Otherwise the rout could make its own opponent look weak. |
| Trend | Average grade over the last three FBS games minus the average over all earlier games this season. Grades use the current cutoff’s opponent ratings and calibrated, venue-adjusted margins. Compare trends only when both sides have at least four games. Zero is a placeholder when there are too few games. |

Trend measures how much the team’s performances differ over time. It does not distinguish a genuine change in strength from noise. A single earlier game can anchor the comparison early in a season. Both blowout and trend thresholds are diagnostic choices.

## Reading a disagreement

The four terms ending in `Part` add to `baseGap`, the V10.1 neutral gap. For each team, divide each contribution below by four plus Games, then subtract the visitor’s corresponding contribution from the home team’s.

- `priorPart` uses four times Opening.
- `opponentPart` uses the sum of current opponent ratings.
- `scorePart` uses the total signed score margin, adjusted for the site of each past game, multiplied by half the season’s score scale.
- `playPart` uses the equivalent sum for play efficiency and half the play scale. Missing play data falls back to the scoreboard under the [V10 rules](../v10/PROTOCOL.md).

This is an accounting identity. Each opposing rating also contains earlier scores, plays and program history. To check whether prior history actually flips the pick, compare the sign of `baseGap` with the sign of `homeSeason - awaySeason`. Subtracting `priorPart` alone leaves historical information in the opponent ratings.

## Schedule support

Treat teams as nodes and each previous game as an undirected edge. Repeated games count separately for the matrix. `common` counts distinct shared opponents. `path` counts the shortest chain of games between the teams. One means a previous meeting. Zero means there is no chain.

Let $L$ be the prior games’ graph Laplacian, $Q=(L+4I)^{-1}$ and $x=e_h-e_a$. The field uses four opening entries per team. The same four units of support give a finite regularized effective resistance $x^TQx$ for every pair, including disconnected teams. This is the `resistance` field, between zero and 0.5. Large values indicate weaker support. It is sensitive to both network structure and the number of games played, so an early versus late season split can confound an apparent connectivity effect.

For the blowout check, let $r$ be the current ratings and $d$ a past game’s calibrated, neutralized margin. Removing its edge and result yields $r_{-g}=r-Qx(d-x^Tr)/(1-x^TQx)$. Here $x$ refers to the past game. The opponent qualifies if its new rating is below −1e−9. This calculation leaves the year’s scale factors untouched.

Run `python -m unittest audit.test_context` from the project root. [Tests](test_context.py) cover same-week isolation, the four-term sum, all archived V10.1 gaps, opponent classification, graph support and indirect prior effects.
