# How to judge the next rating

January 1, 2027. This is a retrospective diagnostic on an already studied schedule. Keep V2 official. V10.1 is the simple reference and V7 is the main competitor. No switching models based on the 88 known disagreements. Evaluate each proposed change alone, with the same inputs available before kickoff. Never fit an outcome to AP order.

## Matched samples and five measures

Use the fixed 2015–26 regular-season Weeks 6–14 FBS ledger. Primary ranking sample is all 1,879 AP decisions. Also report all 5,660 games, both-ranked, one-ranked, neither-ranked, 2023–26, and near-even games. Define near-even before kickoff as at most three points apart on the official V2 forecast including venue. Every model gets the same subset. AP has no probability or spread. No guesses for unranked pairs.

1. Credit a neutral ranking for ordering the actual winner higher, ½ within 1e-9. Report venue winner picks separately.
2. Mean absolute margin error and RMSE with three home points unless neutral.
3. Score venue probabilities with Brier loss, log loss and a reliability table. Use the existing V5 and V6 probabilities and the project 15-point normal scale for the other point forecasts. Retain V5's neutral order and distinct matchup forecast.
4. Report forecast accuracy on the fixed close sample. A close final score is a separate hindsight description.
5. Show each season, paired seasons won, tied and lost, variability and paired whole-season bootstrap intervals. Compare challengers to V10.1 and V7 on identical games. Require a gain on the AP sample, no loss on the full field or close forecast count, no worse full-field MAE or Brier loss, and more seasons ahead than behind before recommending a replacement. A fresh season is still needed.

## Error diagnosis

Partition the AP schedule into both right, both wrong, V7 alone and V10.1 alone. Show every split and all shared misses. Check how much simply including venue changes, who had the better margin forecast and which side won the observed efficiency comparison. Target-game stats and scores are for explanation only. Use pregame summaries to check schedule difficulty, big wins over weak opponents, recent performance, preseason influence, conference differences and connectivity. Look for similar patterns away from the 88-game subset.

Test directional error on all FBS games, including agreements, by regressing actual minus predicted venue margin on the home-minus-away differences of each diagnostic, controlling for V10.1 neutral gap and home field. Compare signs across 2015–20 and 2021–26. Show season-resampled uncertainty. These associations are descriptive and can be confounded. Conference estimates use only interconference games. Do not infer a causal story from one loss or a small subgroup.

Freeze V10.1 for a separate 2027 forward record. No future fixtures or kickoff receipts are assumed. Public evidence of each original forecast is required for prospective claims.
