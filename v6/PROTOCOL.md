# V6 · January 1, 2027

Can an uncertain, moving estimate of football strength outperform both AP and V5? This is a retrospective test. The V5 scalar's 1,459 correct AP picks and the other historical results informed the design. A separate future test will require publication before kickoff.

## One ranking

1. Start with the last three regular seasons and the four preceding recruiting classes. Update a joint Gaussian team state in weekly batches. Learn from the margin, play and drive evidence, early downs, and situation-adjusted success. Discount part of fumble recovery, return touchdowns and field goal surprises. Let uncertainty grow between weeks, particularly when surprises persist in the same direction. Let schedule links transmit information about opponents. Downweight unreliable observations.
2. Blend the moving estimate with the fixed V5 underlying point rating. Fit the blend toward a fixed starting point once per year using earlier seasons' pregame features, margins and winners. Freeze the exact code before grading. AP, betting data and a team's future schedule play no role. The V4 recruiting archive may contain historical revisions.
3. Rank by the resulting neutral strength. For a separate game forecast add three points to the home side at a true home site. Combine game noise calibrated on earlier predictions with uncertainty in the two ratings. Check whether the margins land in prescribed 80% and 95% ranges and whether the games flagged as more uncertain really are harder.
4. Keep controls for removing drift, removing luck adjustments, using only the dynamic estimator, the V5 scalar alone and full V5. Hold the fitted blend fixed when removing individual mechanisms. Publish even unfavorable results. Never substitute a control after grading.

## Scorecard

Use the same 1,879 AP decisions, prior weeks only, regular-season Weeks 6–14, 2015–26. Verify all 5,660 game IDs and outcomes against V5. Give ties within 1e-9 half credit. Include every year, 2019–26, 2023–26, two ranked, one ranked, mutual coverage, disagreements, home/away balance and neutral fields. Compare paired differences with 20,000 season resamples, sensitivity to omitting a season, forecast loss and accuracy. All final snapshots run through the last regular-season game including conference championships, excluding bowls, CFP and FCS games.

Stretch goal is at least +3 percentage points over the AP with the lower 95% season bootstrap bound above zero, beating V5 and its scalar overall and beating V5 in both recent windows. Treat improvements over earlier iterations as descriptive. Keep V2 official pending a prospective test.
