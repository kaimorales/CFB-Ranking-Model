# V5 experiment · January 1, 2027

Estimate how often a team would beat the entire FBS field on neutral ground. Matchups can be nontransitive. No team sees its actual future schedule. A uniform round robin based on any strictly increasing function of a single scalar gap would just reproduce the scalar ranking. Test whether football interactions actually help.

## One primary candidate

- Blend the earlier V3 and V4 without player history scores equally as an anchor. This is an informed choice after seeing V4. V3 and V4 are frozen. Retain the prior recruiting data caveat from V4. No AP, odds or current-week data enter a team fit.
- Jointly estimate rushing, passing, pressure and explosive-play offense and defense against each past opponent. Use each offense’s observed propensity to run and indirect evidence about its likely matchups. Add regularized special teams performance. Estimate scoring environment and pace from prior games.
- Learn regularized adjustments to neutral point margin and total points from all prior seasons’ FBS evaluation games. Include team differences and antisymmetric interactions. Freeze the model annually starting from fixed assumptions for 2015. Commit the exact specifications before evaluating. Use completed earlier weeks of that season for every snapshot.
- Calculate each unique pairing's regulation scoring distribution from drives worth 0, 3 or 7 points, with pace and volatility varying by matchup. Split ties evenly. Rank the field by mean win probability against every other FBS team. This gives identical order to a common opponent pool with 50% versus a copy of oneself. Report performance as expected wins per 12 games. Exclude inactive members from the season-end publication.
- Diagnose separately the anchor, the fitted single-number strength before interactions, round robin with matchup terms removed, and direct neutral head-to-head predictions. Show how often rank and direct predictions disagree. Compare venue-adjusted forecasts from the same model against V3 and V4. No selecting a different winner or adjusting the formula after seeing how these perform.

## Evaluation

The unchanged primary sample has 1,879 AP decisions in regular-season Weeks 6–14 of 2015–26. All 5,660 FBS games in those weeks form a separate comparison. Verify exact agreement with the prior replay on game IDs, AP and V3/V4 predictions. Higher neutral round-robin order earns one point if it wins, ties within 1e-9 in mean probability earn half. No second home adjustment in the ranking test. Forecasts add three points to the host except at neutral sites. Final tables include the entire regular season and conference title games, excluding bowls, playoffs and FCS opponents.

Include every season, 2019–26, 2023–26, both AP ranked, one AP ranked, both lists picking, venue splits and disagreements. Use 20,000 paired whole-season bootstrap draws, leave-one-season-out checks, win probability scoring, calibration and margin errors. Keep the stretch target of three percentage points above AP with a positive lower interval bound and gains over V3 and V4 in both recent periods. Leave the official ranking unchanged. These seasons have been seen many times. Only genuinely pregame, publicly timestamped forecasts on future games can provide a new prospective test.
