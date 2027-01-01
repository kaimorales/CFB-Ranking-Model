# Historical results for the program prior

The [v3 protocol](PROTOCOL.md) uses three previous regular seasons of FBS scores. The 2015 replay starts with 2012–14. The 2011 snapshot supplies one additional year for replication checks. These files contain no ratings, odds, polls, bowl games, playoff results or future-season features. In a game record, `ap` means away points and `hp` means home points.

Use the ESPN team ID for the cross-season join. Each season keeps its own names and conference membership. Among the 2015 field, Charlotte alone has no earlier FBS record in these snapshots. Teams with limited history have only the seasons they played.

| Year | FBS teams | Weeks | FBS matchups | Last game | Matched against second extract |
| --- | ---: | ---: | ---: | --- | ---: |
| 2011 | 120 | 15 | 680 | Dec 10 | 680 |
| 2012 | 124 | 15 | 704 | Dec 8 | 697 |
| 2013 | 125 | 16 | 702 | Dec 14 | 702 |
| 2014 | 128 | 16 | 721 | Dec 13 | 721 |

## Sources and checks

Each snapshot uses ESPN’s [season standings](https://site.api.espn.com/apis/v2/sports/football/college-football/standings?season=2012&group=80) and [weekly regular-season scoreboard](https://site.api.espn.com/apis/site/v2/sports/football/college-football/scoreboard?dates=2012&groups=80&limit=300&seasontype=2&week=14). Only completed FBS matchups count. Conference championships are included. Every schedule ends with Army–Navy. The 2014 opening feed has an empty object, which the loader skips.

The audit checks against a [pinned cfbfastR schedule extract](https://github.com/sportsdataverse/cfbfastR-data/tree/248c72448152204dcd9d4460a11b4e1dcc88cbb2/schedules/csv). Both datasets use ESPN identifiers and may share upstream sources. All 2,800 reference games agree on game ID, participants, home and away scores, and neutral-site status. The secondary extract supplies two membership corrections.

- The ESPN standings omit the Western Athletic Conference in 2011 and 2012. The loader restores eight and seven teams respectively using their IDs in the corresponding FBS schedule.
- ESPN lists Old Dominion as an independent in 2013. The reference classifies the Monarchs outside FBS that year. Following [the school’s transition timeline](https://odusports.com/news/2013/01/23/monarchs-eligible-to-compete-for-conference-usa-title-in-2014-1), the first season counted here is 2014.

ESPN includes seven completed 2012 games missing from the reference. The loader keeps [Temple at Army](https://www.espn.com/college-football/game/_/gameId/400368353) and the [MAC](https://www.espn.com/college-football/game/_/gameId/400433825), [Pac-12](https://www.espn.com/college-football/game/_/gameId/400434781), [Conference USA](https://www.espn.com/college-football/game/_/gameId/400434775), [SEC](https://www.espn.com/college-football/game/_/gameId/400434780), [ACC](https://www.espn.com/college-football/game/_/gameId/400434085) and [Big Ten](https://www.espn.com/college-football/game/_/gameId/400434615) championship games.

## Reproduction

Run from the project root with Python 3.12. The first command fetches fresh ESPN results and audits them before writing each year. The second runs offline against the saved snapshots.

```sh
python -m v3.prior_data --audit
python -m unittest v3.test_prior_data
```
