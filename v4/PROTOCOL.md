# V4 research plan · 2027-01-01

Can we update an estimate of team strength faster when the people playing for a team change? Keep V2 and V3 frozen. All past results are retrospective, including 2026. Commit the plan and primary formula before grading it. Leave the official list alone during this experiment.

## Test

Use the exact 5,660 FBS games in the V3 replay. The primary test remains the same 1,879 games with an AP preference in Weeks 6–14 of 2015–26. Higher neutral rating wins with half credit for a tie within 1e-9. Retain 2020, missed data and all misses. Give no home adjustment to a ranking pick. Apply three points for home field only in the separate matchup forecast. All data stop at the last regular-season game, including conference championships and excluding bowls, playoff and FCS games.

Report matched AP, V2, V3, V4 results, all FBS comparisons, both ranked, one ranked, both lists picking, disagreements, site splits, 2019–26, 2023–26 and every season. Include paired 95% intervals resampling seasons 20,000 times, leave-one-season-out, point error and probability scores. Examine games following a shift in a team's leading passer, with heavy imported offensive workloads, and matchups V4 changes relative to V3. These are diagnostics. Count every game for the primary comparison.

Keep the stretch target of three percentage points over AP with a positive lower interval bound. Seek an improvement on V3 overall and in both recent windows, and lower mean absolute point error across FBS. Do not change the formula or promote a different variant after comparing results. Only publicly locked predictions before kickoff in a future season could provide prospective evidence.

## Inputs and training

- Rebuild V3’s same-season score, play, drive and three-year program inputs. Use prior regular-season weeks exclusively, with no AP, odds, team-specific parameters or current-week statistics.
- Follow player IDs across prior FBS game logs and into completed games this season. Estimate returning production and newly imported experience from current offensive workload. Represent passer quality with previous and observed passing efficiency shrunk toward average, and detect recent changes in pass attempts. Use no end-of-year roster, future starts, retroactive portal list or injury assumptions.
- Include a preseason recruiting prior only if trustworthy historical inputs can be obtained from older recruiting classes. Disclose incomplete coverage or exclusion. Omit unavailable signals without dropping the game.
- Estimate play success relative to down, distance and field position, learning the baseline and the value of success exclusively from earlier seasons. Add a separate measure of control during competitive play. Account for opponents in the team fits.
- Fit one team ranking using both neutralized scoring margins and actual game winners with venue accounted for in training. Regularize toward fixed initial weights, use 2015 as a cold start, refit on all previous seasons once per year. The training target includes all FBS games in the evaluation weeks independent of AP coverage.
- Refit with the player, recruiting and play-context inputs removed separately, and compare the two training objectives. Publish the results even if the simpler models outperform the full one. No retrospective hyperparameter search.
