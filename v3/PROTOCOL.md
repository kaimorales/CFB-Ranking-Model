# V3 research plan · 2027-01-01

This is a challenger. Leave [v2](../v2/PROTOCOL.md) and its 2027 test frozen. AP results and v2 results for all 12 seasons have already been seen. This plan precedes scoring v3. There is no untouched historical test here.

## Question and comparison

Can a team ranking that measures sustained offense, defense and program history predict subsequent winners materially better than both AP and v2? Use exactly the 1,879 pregame AP decisions in the v2 replay for 2015–26, regular-season FBS against FBS, Weeks 6–14. A ranked team outranks an unranked team. Include all 5,660 games as a secondary check against v2. Use the unrounded neutral order with half credit for ties within 1e-9. Do not give the home team extra points in the ranking comparison. No poll, betting line, future game, current-week result or full-sample EPA in the inputs.

- Report the complete period, 2015–18 startup, 2019–26 rolling results, 2023–26, every individual year, both AP ranked, direct disagreements, venues and the overlap of both Top 25 lists. Retain the disrupted 2020 season. Separate home-adjusted predictions, margin error and probability scores from neutral ranking accuracy.
- Compare v3 with each baseline using paired 95% intervals from 20,000 whole-season bootstrap samples. Also remove each season in turn. An ambitious benchmark is +3 percentage points over AP with the lower interval bound above zero, plus positive leads over both rivals in 2019–26 and 2023–26. Report the actual gap regardless. This benchmark is a research target, not permission to change the default.
- Only results recorded before kickoff in a future season can establish forward performance. Publish this retrospective study separately with all failures. No tuning or swapping candidates based on these results.

## One primary algorithm

Fit all teams jointly by ridge regression for each signal from prior weeks of the same season. Use a penalty of 4. Subtract three home points on the scoreboard and soften large margins with 42 tanh(x/42). For other signals use observed scrimmage success rate, capped yards per play, yards per possession, scoring opportunities per possession and points per possession. Use a common fitted home effect per non-score signal. Control for starting field position where available. Omit unavailable play data from those signal fits only. Always retain the score and prediction. No externally fitted expected-points values.

Use three prior FBS regular seasons of score-based program strength matched by ESPN ID. Missing history defaults to average. Carry the prior through the same penalized team system so current results can displace it. Separate last season from the average of the two preceding seasons.

Combine the signals with a single league-wide ridge regression predicting neutralized point margins in all Weeks 6–14 FBS matchups from strictly earlier seasons. Refit once each offseason on the expanding history starting in 2015. Fixed coefficient prior and penalty for the first and subsequent seasons. Record the exact fixed scales and weights in source before evaluating. No team, conference or poll-specific terms. Refit with the same rule for ablations that remove the prior, the plays or both. Calibrate v2 to point units with one positive slope on earlier seasons solely for the secondary game-prediction comparisons.
