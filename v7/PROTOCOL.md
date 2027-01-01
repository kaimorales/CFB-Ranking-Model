# V7 · Reconstructing the field from expectations

January 1, 2027. Kai's target is strictly above 80% accuracy on the same 1,879 AP decisions. That takes 1,504 outright correct picks. A tie earns half credit. Count every game. The target stays fixed if the model misses it.

## Primary ranking

Treat each earlier game's archived pregame spread as a measurement of the strength difference at that time. Neutralize venue. Move the observation forward based on how both teams have performed relative to expectations since then. Infer the entire field simultaneously using the comparison network, with shrinkage toward V6. Use only games from completed weeks. No AP data, target-week spread, target opponent or score enters a team's ranking. Freeze all coefficients in code before grading. No changing the candidate after seeing any results.

## Separate comparisons

- Remove the performance updates. Also test a blind model using only anonymous pairings, venue flags and earlier spreads, with a common zero prior. It sees no results, AP, program reputation, recruiting, previous seasons or opponent statistics.
- Record V6, V5, its point rating, V4, V3 and AP on matched games. Separately add three points at a true home site for game predictions. Test the archived spread for the target game itself as an information benchmark. It is unavailable to our weekly model. For missing target quotes report counts, matched results and V7 fallback separately.
- Measure actual winner accuracy, margin error and probability error, season splits, recent performance, both ranked, disagreements, results by venue and 20,000 paired season resamples. Keep target-week information out of all primary and control ratings. Audit a diagnostic subset of stronger forecasts using a fixed 60% minimum venue win probability, and show both sides of the cutoff. Never count an abstention as a success.
- Use the 2015–26 regular-season Weeks 6–14 archive. Verify IDs, AP decisions and V6 order. Test the full 5,660 FBS games separately. Rank the final field through the last regular-season game including conference championships, without bowls or playoffs. No FCS games. V2 remains official.

The archive has been reused and updated. The line is historical and lacks independently verified timestamps. Use past lines only after a full week has ended. Treat results as retrospective and require publicly time-stamped submissions for future validation.

## Secondary benchmarks added before scoring

The historical ESPN FPI archive is available. Test the previous week's power rating alone and a 50/50 blend with V7 as additional benchmarks, subject to a chronology and coverage audit. They do not change the ranking or enter the 2027 submission. Use neutral point gaps for ordering. Use an extra three points for the host in forecasts. All probability conversions here use a fixed Gaussian residual standard deviation of 15 points. The blind model has no anchor except a common zero, the no-update control keeps V6 as its anchor, and V7 also advances old expectations by the accumulated surprises. Exact constants and formulas are in model.py.
