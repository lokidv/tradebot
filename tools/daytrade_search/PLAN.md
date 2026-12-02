# Day-trade search — plan fixed before any result was computed (2026-12-02)

Question: is there a rule on BTC, ETH, BNB, SOL, TRX that enters and exits within about a day (at most three days
for the channel family), nets more than its cost, and whose winners are large?

Data: Binance spot 5m bars from the public archive, 2021-01-01 .. 2025-12-31. No 2026 bar is read in this search:
2026-01..08 is the project's sealed holdout and 2026-09.. is the forward window.

Split, fixed now:
  discovery   entries 2021-01-30 .. 2023-12-31   (all selection happens here)
  validation  entries 2024-01-01 .. 2025-12-31   (computed once, only for the variants selected on discovery)

Cost 0.14% of notional per round trip (the project's figure); 0.20% as a sensitivity for stop entries.
R = net % / stop distance %. Stop wins ties. A stop entry counts its entry bar's adverse extreme against it.
Trades with a stop closer than 0.30% are skipped. One open trade per coin per variant.
Day = UTC day. ATR = mean true range of the previous 14 days. Trend = sign of the 28-day change at the last close.

Families and grids (206 variants in total):
  F1 opening-range breakout: range {00-01h, 00-04h, 08-13h UTC}; stop {opposite side, 0.5 ATR}; target {none, 2R};
     trend {off, aligned}; relative volume of the range {off, >= 1.5}; exit at day end.                      48
  F2 channel breakout by stop order: channel {1, 5, 20 days}; stop {0.5, 1.0 ATR}; target {none, 2R};
     exit {end of entry day, end of next day, end of day+3}; trend {off, aligned}.                          72
  F3 intraday continuation: at {04, 08, 12, 16h} if the move since 00:00 is >= {0.5, 1.0} ATR, go with it;
     stop {0.25, 0.5 ATR}; trend {off, aligned}; exit at day end.                                           32
  F4 intraday reversal: same trigger, opposite side; stop 0.5 ATR; target {day open, none};
     trend {off, aligned with the fade}; exit at day end.                                                   32
  F7 big 1h bar (range >= 3x the mean true range of the previous 24 1h bars): {follow, fade} x target {none, 2R},
     plus the long-wick rejection bar x target {none, 2R}; stop 0.5 ATR; exit after 24h.                     6
  F8 strong daily close: previous day's open-to-close move >= {1.0, 1.5} ATR; {follow, fade};
     stop {0.5, 1.0 ATR}; exit {end of day, end of next day}; entry at 00:00.                               16

Selection on discovery: n >= 150, week-clustered t >= 2.5, mean R > 0 in at least 4 of 5 coins and in at least
2 of 3 years. At most 5 go to validation, the best of each family+setting group first.
Validation passes at week-clustered t >= 2.33 (one-sided p < 0.01, five tests).
With 206 variants the best discovery t is expected near 3 by chance alone; only validation counts as evidence.
A null check (random entries, same stops) must come out at about minus the cost.
