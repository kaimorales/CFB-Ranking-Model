# CFB Rank v2 · evaluation plan · January 1, 2027

The candidate is the original strength prototype. Its 3-point home adjustment, 28-point soft cap and ridge penalty of 3 are frozen. No fitting to the AP or selecting a winner from multiple variants. No preseason or interseason carryover. The full ranking estimates relative strength on a neutral field.

## Evaluation

- Use completed FBS vs. FBS games from ESPN regular-season weeks 6–14. Train from the opening week through the prior week, including earlier conference title games if applicable. Never update within the target week. Require the current AP poll to predate kickoff. Rank all FBS teams. Use the higher neutral rating, without another location adjustment for the upcoming game. A rating tie within 1e-9 earns half credit.
- Primary sample: every game in which the AP Top 25 orders the two teams. A ranked team outranks an unranked one. Exclude two unranked teams or a poll tie. Use this same set for all full-field methods, even if neither team makes a model's Top 25. This conditions the test on AP coverage. Report the overlap of both Top 25 lists, two AP-ranked teams, all FBS games, and week and venue breakdowns separately.
- Earlier development years 2016–19 and 2021–22. Report 2020 separately because of the disrupted schedule. Validation 2023–25. These scores have already been inspected in the prototype. Report 2026 separately after fixing the design. Its results are known from v1, so it is also retrospective. Reserve 2027 for a prospective locked test.
- Count correct winners, disagreements, coverage and percentage-point differences on matched games. For the nine historical seasons through 2025, resample whole seasons with replacement 20,000 times, pooling correct counts and games on each draw. Report a paired 95% percentile interval and leave-one-season-out range. Nine clusters give limited precision. No claims of conclusive superiority.
- Compare the existing corrected wins-first recipe rebuilt with historical inputs, a result-only model, raw margins, no home correction, a six-week half-life, and separate offense/defense estimates. Additional efficiency data are exploratory only if reliable and available. No changes to the frozen candidate based on these comparisons.
- Make strength the default ranking if it beats v1 on the primary historical and validation samples and beats AP on the historical primary and mutual Top 25 samples. Keep v1 accessible. Report every year including losses. Do not use 2026 to select the default or alter parameters.

## Forward test

Before Week 6 of 2027, lock dated predictions and a source revision before the first kickoff each week. Store the exact pregame AP list, the model order and input cutoff for Weeks 6–14. Score once games are final. Late or missing submissions must be disclosed and never silently backfilled. Assess the full season before changing the model. No forecast is published by this plan alone.
