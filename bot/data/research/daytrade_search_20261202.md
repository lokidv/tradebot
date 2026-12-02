# Day-trade rule search, 2026-12-02

The user asked for signals with which a profit of at least 5% can be taken within a day, and asked for a harder
search. Until now only the bot's own matrix rule (and its v3 filter) had been tested. This search tested rule
families built for the purpose, on a 5-minute path.

## What was done

- Data: Binance spot 5m bars from the public archive, 2021-01-01..2025-12-31, BTC ETH BNB SOL TRX
  (525,675 of 525,888 bars per coin; the 213 missing bars are exchange outages). **No 2026 bar was read**: 2026-01..08
  is the sealed holdout and 2026-09.. is the forward window.
- The plan, the six families, the 206 variants, the split and the pass rules were written before any result
  (`tools/daytrade_search/PLAN.md`).
- Cost 0.14% per round trip. R = net % / stop distance %. Stop wins ties; a stop entry counts its entry bar's
  adverse extreme against it.
- Checks before any result (`selftest.py`): synthetic paths; corrupting the future does not change any past trade in
  any of the 206 variants; random entries come out at gross -0.001%, net -0.141%.
- Selection only on entries of 2021-01-30..2023-12-31 (discovery). What passed was then computed once on
  2024-01-01..2025-12-28 (validation).

## Discovery: five families lose, one does not

| family | variants | median mean R | best | share above zero |
|---|---|---|---|---|
| F1 opening-range breakout | 48 | +0.008 | +0.293 | 58% |
| F2 channel breakout by stop order | 72 | +0.066 | +0.544 | 86% |
| F3 intraday continuation | 32 | -0.057 | +0.184 | 25% |
| F4 intraday reversal | 32 | -0.092 | +0.102 | 9% |
| F7 big 1h bar, follow / fade / wick | 6 | -0.106 | +0.028 | 17% |
| F8 strong daily close, follow / fade | 16 | -0.039 | +0.010 | 19% |

Five variants passed the discovery rule, all of them channel breakouts aligned with the 28-day trend.

## Validation: all five stay positive, none reaches the bar

| variant | discovery n, mean R, t | validation n, mean R, t (bar: 2.33) |
|---|---|---|
| 20-day channel, stop 0.5 ATR, no target, exit end of day+3 (**A**) | 542, +0.544, 2.94 | 352, +0.293, 1.72 |
| same, exit end of entry day (**B**) | 935, +0.195, 2.73 | 605, +0.141, 1.57 |
| same as B with a 2R target | 935, +0.127, 2.62 | 605, +0.099, 1.71 |
| 20-day channel, stop 1.0 ATR, exit end of day+3 | 467, +0.312, 2.53 | 302, +0.145, 1.26 |
| 5-day channel, stop 1.0 ATR, exit end of day+3 | 743, +0.223, 2.52 | 489, +0.122, 1.39 |

**Verdict by the rule fixed in advance: not confirmed.** The effect kept its sign in every variant, in both validation
years and in all five coins for A, at about half its discovery size. That is suggestive, not proof.

## What the follow-up shows (exploratory, after the verdict)

Rule A, `daytrade_search_20261202_robustness.txt` and `_detail.txt`:

- **Ten other coins** (XRP ADA DOGE LTC LINK DOT BCH AVAX ATOM ETC), same rule, nothing changed: +0.223R in 2021-23
  (t 1.45), +0.083R in 2024-25 (t 0.55). Pooled over all 15 coins: +0.156R in 2024-25 (t 1.12), +0.263R over
  2021-25 (t 2.72). The five coins the user trades were among the strongest trenders of 2021, which flatters them.
- **The profit is a few large trades.** 68% of trades stop out, the median trade is -1.05R, and without the best 5%
  of trades the mean is -0.03R (five coins) and -0.36R (ten others). Missing the rare large trade removes the edge.
- **Longs carry it**: five coins +0.563R long, +0.231R short; in 2024-25 +0.443R and +0.014R.
- **Real funding** (Binance USD-M history) costs 0.12% per trade on average: +0.411R over 2021-25 (t 3.15),
  +0.271R in 2024-25 (t 1.60).
- **Cost and fill**: at 0.40% per round trip the 2024-25 mean is still +0.147R; entering one bar late gives +0.305R.
- **An account at 1% risk per trade, after funding**: 2024-25 x2.31 with a 29% drawdown, a run of 32 losers and
  14 of 24 months up; 2021-23 x11.9 with a 34% drawdown.
- **Rule B, the same-day exit, does not replicate**: +0.009R and +0.043R on the ten other coins, and about zero on
  the five coins at 0.40% cost. There is no evidence of an edge that opens and closes within a day.

## What this means for "5% in a day"

- No rule tested earns 5% a day on average, and none of the same-day families has an edge after cost.
- The closest thing with any support is the multi-day trend breakout A: about 15 trades a month over the five
  coins, 7 in 10 lose about 1R, and the winners average +6.5% (2024-25) to +11% (2021-23) of price. A net move of
  5% or more happened in 14.5% of trades in 2024-25.
- At 1% risk per trade the 2024-25 account had 21 days with +5% or more in two years, roughly one a month.

## What was registered

`prereg_breakout_v1.json` registers rule A as a forward test, under the same discipline as signal v3. Because the
author already knew that 2026-09..11 contained a sharp fall, that window is shown but excluded from the judgement;
the judged record starts 2026-12-03.

## After the registration (2026-12-02, 21:08 UTC)

- `bot/breakout.py` was written after the registration and reproduces the search engine's rule A on the design data:
  2,625 of 2,626 trades over the 15 coins are identical in entry bar, exit bar and R. The one difference
  (DOGE, 2021-09-24) is a stop that falls exactly on a price tick, where the two ways of summing the ATR differ in
  the 16th digit and the exit lands one 5m bar apart at the same price.
- First look, run once (`breakout_forward_20261202_211750.json`): 2026-09-01..2026-12-02, 45 trades, +0.293R
  (week-clustered 95% interval -0.49..+1.08), 37.8% winners, shorts 34 at +0.36R and longs 11 at +0.09R;
  +0.258R after settled KuCoin funding; +0.188R at 0.30% cost. As registered, this window is not judged: the fall
  of October and November was known before the registration.
- The 5m bars fetched from the API for October 2026 equal the public archive bar for bar (BTC, SOL, TRX), and seven
  of the 45 trades recomputed with plain loops match.

## Reproduce

```
python tools/daytrade_search/parse.py <dir of archive zips> <out dir>
python tools/daytrade_search/selftest.py tools/daytrade_search <out dir>
python tools/daytrade_search/scan.py tools/daytrade_search <out dir> discovery.json
python tools/daytrade_search/validate.py tools/daytrade_search <out dir> discovery.json validation.json
```
