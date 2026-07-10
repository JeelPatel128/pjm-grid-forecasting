# DART Virtual Bid Backtest (stretch)

Rule: 1 MW increment (buy DA, sell RT) whenever the strict spike
probability >= 0.65. Gross PnL, no transaction costs, no
bid rejection modeling: an upper bound used to test whether the
signal carries economic content, not a strategy claim.

- Hours evaluated: 9,649
- Hours traded: 1,101 (11.4%)
- Gross PnL: $-5,346 per MW of bid size
- Hit rate (RT > DA when traded): 36.6%
- Mean PnL per traded hour: $-4.86
- Worst single hour: $-537
- Losing months: 6 of 14

## Monthly PnL ($ per MW)

| timestamp_utc       |   pnl_usd |
|:--------------------|----------:|
| 2025-06-01 00:00:00 |      3521 |
| 2025-07-01 00:00:00 |     -2396 |
| 2025-08-01 00:00:00 |       764 |
| 2025-09-01 00:00:00 |         0 |
| 2025-10-01 00:00:00 |       -24 |
| 2025-11-01 00:00:00 |      -192 |
| 2025-12-01 00:00:00 |       614 |
| 2026-01-01 00:00:00 |    -25266 |
| 2026-02-01 00:00:00 |      4329 |
| 2026-03-01 00:00:00 |       -17 |
| 2026-04-01 00:00:00 |         0 |
| 2026-05-01 00:00:00 |      -240 |
| 2026-06-01 00:00:00 |      2468 |
| 2026-07-01 00:00:00 |     11093 |

## Honest reading

The rule loses money, and that is the finding. The classifier
predicts real-time capacity stress, and it does that well, but in
the hours it flags, the day-ahead market has usually priced the
same stress already (the with_dalmp variant's strength as a
feature is this trade's weakness as an edge). Beating DA-vs-RT
requires forecasting the market's ERROR, not the stress itself.
The classifier's economic value is where Phase 3 put it: hedging
and operational readiness for the load side, not virtual bidding.