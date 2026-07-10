# Case Study: Two Extreme Events, One Honest Scorecard

All probabilities below are out-of-sample: the model predicting each
month was trained only on earlier data, and the operating threshold
(0.65) was frozen on the first half of the evaluation period.

## Event 1: January 2026 cold event (programmatic pick)

Selected as the 5-day window with the highest mean real-time LMP in the
evaluation period. Peak price $637/MWh at
Jan 25 17:00 UTC; 114 spike hours.

|            |   max_lmp |   spike_hours |   max_prob |   alarms |
|:-----------|----------:|--------------:|-----------:|---------:|
| 2026-01-24 |    568.84 |            24 |       0.99 |       24 |
| 2026-01-25 |    637.31 |            24 |       1    |       24 |
| 2026-01-26 |    432.54 |            23 |       1    |       24 |
| 2026-01-27 |    528.39 |            20 |       1    |       24 |
| 2026-01-28 |    548.95 |            22 |       1    |       24 |
| 2026-01-29 |    207.76 |             1 |       1    |        1 |

Scorecard: caught 114 of 114 spike hours
(100% recall) with 7 false alarms.
Probability at the single worst hour: 0.98.

Why it worked: this was a sustained cold event. The drivers the model
leans on (regional forecast load, cold 24h temperature extremes, prior
day gas price, hydro dispatch footprint) were all visible the afternoon
before, and they stayed elevated for days. This is the shape of event a
day-ahead information set can fully anticipate.

![event 1](figures/phase3_case_study.png)

## Event 2: June 2025 heat wave (kept because it is the failure mode)

The week PJM set its 160.5 GW demand record. Peak PSEG price
$1,986/MWh; 47 spike hours.

|            |   max_lmp |   spike_hours |   max_prob |   alarms |
|:-----------|----------:|--------------:|-----------:|---------:|
| 2025-06-22 |    731.87 |             3 |       0.28 |        0 |
| 2025-06-23 |   1370.13 |            11 |       0.75 |        4 |
| 2025-06-24 |   1985.85 |            17 |       0.75 |        4 |
| 2025-06-25 |    922.9  |            12 |       0.94 |       10 |
| 2025-06-26 |    123.86 |             4 |       0.87 |       10 |
| 2025-06-27 |     34.71 |             0 |       0.58 |        0 |
| 2025-06-28 |     74.2  |             0 |       0.73 |        2 |
| 2025-06-29 |     48.24 |             0 |       0.29 |        0 |

Scorecard: caught 19 of 47 spike hours
(40% recall) with 11 false alarms.
Max probability reached 0.94, so the model did see
stress, but at the frozen threshold it fired on only part of the event.

Why it struggled, honestly: June 2025 was the FIRST out-of-sample month
of the evaluation window, so the model had never seen a demand record
of that scale in training (this is exactly how it would have been
positioned in production). Second, several spike hours were driven by
intra-day dynamics (evening ramp scarcity after the thermal peak) that
day-ahead features cannot see; the load model's worst week of the whole
backtest was this same week, under-forecasting peaks by ~500 MW. The
with_dalmp variant recovers part of the gap because the cleared DA
price already embeds the market's own alarm. A rare-event model on
day-ahead information is a risk dial, not an oracle; the DART notebook
shows the dial only needs to concentrate attention on the right
afternoons to carry its economic weight, and even in its worst event it
flagged the two highest-price days.

![event 2](figures/phase3_case_study_heatwave.png)
