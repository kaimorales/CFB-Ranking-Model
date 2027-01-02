# One rule for every game

[Open the study](../v8.html) · [Frozen protocol](PROTOCOL.md) · [Rating code](model.py) · [Results](../data/v8/report.json)

For a team rated $R$ facing an opponent rated $S$, let $M$ be points scored minus points allowed. Use $H=3$ at home, $-3$ away and zero on neutral fields.

$$R_{new} = R + \frac{M-(R-S+H)}{8}.$$

Eight points above expectation gains one rating point, transferred from the opponent. That's one quarter of the error split between the teams. The rule treats an unexpectedly close loss and an unexpectedly big win symmetrically. Expected margin comes from these ratings alone. A large blowout has no cap.

The teams use their ratings at the start of the week. All changes post together. A bye has no effect. Each season begins at 75% of the previous final rating for returning active programs, matched by ESPN ID. Everyone else starts at zero. The replay starts from zero in [2011](../v3/prior_data.md). Neither poll positions nor recruiting, play data or betting lines enter the formula.

## What the simplicity costs

| Sample | Games | V8 | AP | V2 | V7 |
|---|---:|---:|---:|---:|---:|
| AP decisions | 1,879 | 1,435 | 1,417 | 1,433 | 1,458 |
| Both ranked | 352 | 243 | 222 | 234.5 | 253 |
| 2023–26 | 641 | 494 | 488 | 498 | 501 |
| All FBS | 5,660 | 4,011 | — | 3,983.5 | 4,075 |

V8 gained 18 picks versus AP. The 95% paired whole-season bootstrap interval for the difference is −0.32 to +2.29 percentage points. Against V7 it's −2.21 to −0.32. The historical sample has been studied repeatedly. The intervals omit that selection uncertainty. V8 missed 80% and remains an experiment. Keep V2 official.

Without opponent ratings V8 got 1,423 correct on AP games. Without offseason carry it got 1,428. Removing the three-point adjustment in updates got 1,437, but dropped the full FBS result from 4,011 to 4,009. The frozen model remains unchanged. For actual game predictions we add the upcoming venue adjustment separately. V8 called 4,049 of 5,660 correctly with a 12.81-point mean absolute margin error.

## Replay

Run from the project root after installing the [project dependencies](../README.md).

```sh
.venv/bin/python -m v8.replay
.venv/bin/python -m unittest -q
```

[Games](../data/v8/games.csv) stores pre-week neutral home-minus-away gaps for V8, its controls and V7. AP and V2 columns are winner credits. A blank AP cell means no preference. Ratings tied within 1e-9 earn half. [Rankings](../data/v8/ratings.csv) cover the end of Weeks 5–13 and the last regular-season game, including conference championships. FCS, bowls and playoffs are excluded. The [page](../v8.html) replays the [score sheet](../data/v8/scores.js) locally. With Node available the test suite checks every displayed ranking against Python. For a fresh test, publish weekly ratings before kickoff in 2027 without changing the formula.
