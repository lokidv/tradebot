# -*- coding: utf-8 -*-
"""شکستِ روند v1 (prereg_breakout_v1.json): قاعده، برابری با موتورِ جست‌وجو، کارنامه، ترمز، حکم، انبارِ کندل."""
import datetime as dt
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "bot"))
import _hermetic  # noqa: E402,F401  — پیش از هر ماژولِ ربات: داده به پوشهٔ موقت

sys.path.insert(0, os.path.join(ROOT, "tools", "daytrade_search"))
import breakout as B  # noqa: E402
import dtlib as L  # noqa: E402

DAY, BAR = B.DAY_MS, B.BAR_MS
D2021 = int(dt.datetime(2021, 1, 1, tzinfo=dt.timezone.utc).timestamp() * 1000)


def ms(y, m, d):
    return int(dt.datetime(y, m, d, tzinfo=dt.timezone.utc).timestamp() * 1000)


def synth(seed, days, t0):
    """مسیرِ ۵ دقیقه‌ایِ ساختگی با رژیم‌های رونددار؛ قیمت پیوسته است تا برابریِ دقیق با یک سطح رخ ندهد."""
    rng = np.random.default_rng(seed)
    n = days * B.BARS
    drift = np.repeat(rng.normal(0, 0.00006, size=days // 10 + 1), 10 * B.BARS)[:n]
    c = 100.0 * np.exp(np.cumsum(drift + rng.normal(0, 0.0012, size=n)))
    o = np.concatenate([[100.0], c[:-1]])
    h = np.maximum(o, c) * (1 + np.abs(rng.normal(0, 0.0004, size=n)))
    l = np.minimum(o, c) * (1 - np.abs(rng.normal(0, 0.0004, size=n)))
    return {"t": t0 + np.arange(n, dtype=np.int64) * BAR, "o": o, "h": h, "l": l, "c": c}


def daily_of(m5):
    d = len(m5["t"]) // B.BARS
    r = lambda k: m5[k][:d * B.BARS].reshape(d, B.BARS)                              # noqa: E731
    return {"t": m5["t"][:d * B.BARS:B.BARS].copy(), "h": r("h").max(1), "l": r("l").min(1), "c": r("c")[:, -1].copy()}


def flat_daily(day_ms, n=40, hi=101.0, lo=99.0, close=100.0, first_close=None):
    """n کندلِ روزانهٔ پیش از ``day_ms``؛ ``first_close`` بستهٔ ۲۹ روز پیش را عوض می‌کند (جهتِ روند)."""
    t = day_ms - DAY * np.arange(n, 0, -1, dtype=np.int64)
    c = np.full(n, close)
    if first_close is not None:
        c[n - B.NEED_DAYS] = first_close
    return {"t": t, "h": np.full(n, hi), "l": np.full(n, lo), "c": c}


def path(day_ms, days, base=100.0):
    n = days * B.BARS
    return {"t": day_ms + np.arange(n, dtype=np.int64) * BAR, "o": np.full(n, base), "h": np.full(n, base + 0.2),
            "l": np.full(n, base - 0.2), "c": np.full(n, base)}


class RegisteredConstants(unittest.TestCase):
    def test_dates_and_thresholds(self):
        self.assertEqual(B.T0_MS, ms(2026, 9, 1))
        self.assertEqual(B.JUDGED_FROM_MS, ms(2026, 12, 3))
        self.assertEqual([(k["cutoff_ms"], k["due_ms"], k["alpha"], k["futility"]) for k in B.LOOKS],
                         [(ms(2027, 12, 3), ms(2027, 12, 10), 0.01, True), (ms(2028, 12, 3), ms(2028, 12, 10), 0.04, False)])
        self.assertEqual((B.CHANNEL_DAYS, B.ATR_DAYS, B.MOM_DAYS, B.STOP_ATR, B.HOLD_DAYS), (20, 14, 28, 0.5, 3))
        self.assertEqual((B.MIN_RISK_PCT, B.COST_PCT, B.BARS), (0.30, 0.14, 288))
        self.assertEqual((B.BRAKE_RECENT_N, B.BRAKE_RECENT_MEAN, B.BRAKE_DD_R, B.BOOT_N, B.BOOT_SEED), (60, -0.30, 40.0, 10000, 20261202))

    def test_matches_the_committed_preregistration(self):
        p = B.check_prereg(os.path.join(ROOT, "bot", "data", "research", B.PREREG))
        self.assertEqual(p["registered_at_utc"], "2026-12-02")
        with mock.patch.object(B, "STOP_ATR", 0.5), mock.patch.object(B, "SYMBOLS", ("BTCUSDT",)):
            self.assertRaises(ValueError, B.check_prereg, os.path.join(ROOT, "bot", "data", "research", B.PREREG))


class Levels(unittest.TestCase):
    def test_levels_from_the_29_days_before(self):
        rng = np.random.default_rng(3)
        D = ms(2026, 9, 10)
        n = 45
        t = D - DAY * np.arange(n, 0, -1, dtype=np.int64)
        c = 100 + np.cumsum(rng.normal(0, 1, n)); h = c + rng.uniform(0.5, 2, n); l = c - rng.uniform(0.5, 2, n)
        lv = B.day_levels({"t": t, "h": h, "l": l, "c": c}, D)
        tr = [max(h[k] - l[k], abs(h[k] - c[k - 1]), abs(l[k] - c[k - 1])) for k in range(n - 14, n)]
        self.assertAlmostEqual(lv["atr"], float(np.mean(tr)), places=12)
        self.assertEqual(lv["hh"], float(h[n - 20:].max()))
        self.assertEqual(lv["ll"], float(l[n - 20:].min()))
        self.assertEqual(lv["trend"], int(np.sign(c[n - 1] - c[n - 29])))
        self.assertAlmostEqual(lv["mom_pct"], (c[n - 1] / c[n - 29] - 1) * 100, places=10)
        # کندلِ همان روز و بعدش هیچ اثری ندارد
        t2 = np.concatenate([t, [D, D + DAY]]); ext = lambda x: np.concatenate([x, [1e9, 1e9]])               # noqa: E731
        self.assertEqual(B.day_levels({"t": t2, "h": ext(h), "l": ext(l), "c": ext(c)}, D), lv)

    def test_no_levels_without_29_contiguous_days(self):
        D = ms(2026, 9, 10)
        d = flat_daily(D, n=28)
        self.assertIsNone(B.day_levels(d, D))
        d = flat_daily(D, n=40); d["t"] = np.delete(d["t"], 30); d["h"] = np.delete(d["h"], 30); d["l"] = np.delete(d["l"], 30); d["c"] = np.delete(d["c"], 30)
        self.assertIsNone(B.day_levels(d, D))                      # یک روز جا افتاده
        self.assertIsNone(B.day_levels(flat_daily(D + DAY, n=40), D + 2 * DAY))     # دیروز هنوز بسته نشده

    def test_regular_carries_missing_bars_flat(self):
        t = B.T0_MS + BAR * np.array([0, 1, 4, 5], dtype=np.int64)
        m = B.regular({"t": t, "o": [1, 2, 5, 6.0], "h": [1.5, 2.5, 5.5, 6.5], "l": [0.5, 1.5, 4.5, 5.5], "c": [1.2, 2.2, 5.2, 6.2]})
        self.assertEqual(m["gaps"], 2)
        self.assertEqual(list(m["t"]), [B.T0_MS + BAR * i for i in range(6)])
        for k in "ohlc":
            self.assertEqual(list(m[k][2:4]), [2.2, 2.2])
        self.assertRaises(ValueError, B.regular, {"t": t[::-1], "o": [1] * 4, "h": [1] * 4, "l": [1] * 4, "c": [1] * 4})


class Rule(unittest.TestCase):
    """روندِ صعودی: بستهٔ ۲۹ روز پیش 90، بستهٔ دیروز 100. سقفِ ۲۰ روزه 101، کف 99، ATR = 2 ⇒ حدضرر 1.
    مسیرِ پایه برای لانگ 100.5±0.2 است (بالای حدضررِ 100) و برای شورت 99.5±0.2 (زیرِ حدضررِ 100)."""

    def setUp(self):
        self.D = ms(2026, 9, 10)
        self.daily = flat_daily(self.D, first_close=90.0)

    def run_(self, m5, daily=None, now=None):
        return B.replay(m5, daily or self.daily, start_ms=self.D, now_ms=now)

    def test_long_breakout_entry_stop_and_time_exit(self):
        m = path(self.D, 5, base=100.5)
        m["h"][10] = 101.3                                                           # نخستین لمسِ سقف
        m["c"][4 * B.BARS - 1] = 103.0                                               # بستهٔ آخرین کندلِ روزِ d+3
        r = self.run_(m)
        self.assertEqual(len(r["trades"]), 1)
        x = r["trades"][0]
        self.assertEqual((x["side"], x["t"], x["entry"], x["sl"], x["outcome"]), ("long", self.D + 10 * BAR, 101.0, 100.0, "time"))
        self.assertEqual(x["exit_t"], self.D + 4 * DAY)
        self.assertAlmostEqual(x["risk_pct"], 1 / 101 * 100, places=12)
        self.assertAlmostEqual(x["net_pct"], (103 - 101) / 101 * 100 - 0.14, places=12)
        self.assertAlmostEqual(x["net_r"], x["net_pct"] / x["risk_pct"], places=12)
        self.assertAlmostEqual(x["gross_r"] - x["net_r"], 0.14 / x["risk_pct"], places=12)
        self.assertTrue(x["matured"])
        self.assertFalse(x["judged"])

    def test_entry_at_the_open_when_the_bar_opens_beyond_the_level(self):
        m = path(self.D, 5, base=100.5); m["o"][7] = 101.4; m["h"][7] = 101.6; m["l"][7] = 101.2; m["c"][7:] = 101.5; m["o"][8:] = 101.5; m["h"][8:] = 101.7; m["l"][8:] = 101.3
        x = self.run_(m)["trades"][0]
        self.assertEqual((x["entry"], x["sl"]), (101.4, 100.4))

    def test_stop_in_the_entry_bar_and_gap_through_the_stop(self):
        m = path(self.D, 5, base=100.5); m["h"][10] = 101.3; m["l"][10] = 99.9                   # کفِ همان کندل علیهِ معامله شمرده می‌شود
        x = self.run_(m)["trades"][0]
        self.assertEqual((x["outcome"], x["exit"], x["exit_t"], x["bars_held"]), ("stop", 100.0, self.D + 11 * BAR, 1))
        self.assertAlmostEqual(x["net_r"], -1 - 0.14 / x["risk_pct"], places=12)
        m = path(self.D, 5, base=100.5); m["h"][10] = 101.3; m["o"][30] = 99.5; m["l"][30] = 99.4       # کندلی که زیرِ حدضرر باز می‌شود
        x = self.run_(m)["trades"][0]
        self.assertEqual((x["outcome"], x["exit"], x["exit_t"]), ("stop", 99.5, self.D + 31 * BAR))

    def test_touch_against_the_trend_first_cancels_the_day(self):
        m = path(self.D, 5, base=100.5); m["l"][5] = 98.9; m["h"][40] = 101.3                    # اول کف، بعد سقف
        r = self.run_(m)
        self.assertEqual(r["trades"], [])
        m = path(self.D, 1, base=100.5); m["l"][5] = 98.9; m["h"][5] = 101.3                     # هر دو در یک کندل
        r = self.run_(m)
        self.assertEqual((r["trades"], r["today"]["state"], r["today"]["touch"]), ([], "cancelled", "both"))

    def test_short_side_and_flat_trend(self):
        down = flat_daily(self.D, first_close=110.0)
        m = path(self.D, 5, base=99.5); m["l"][5] = 98.7
        x = self.run_(m, daily=down)["trades"][0]
        self.assertEqual((x["side"], x["entry"], x["sl"], x["outcome"]), ("short", 99.0, 100.0, "time"))
        m = path(self.D, 5, base=99.5); m["o"][5] = 98.6; m["l"][5] = 98.5; m["h"][5] = 98.8      # باز زیرِ کف
        self.assertEqual(self.run_(m, daily=down)["trades"][0]["entry"], 98.6)
        m = path(self.D, 1, base=100.5); m["h"][5] = 101.3
        r = self.run_(m, daily=flat_daily(self.D))                                  # روندِ صفر
        self.assertEqual((r["trades"], r["today"]["state"]), ([], "flat"))

    def test_one_open_trade_per_coin_and_one_entry_per_day(self):
        m = path(self.D, 6, base=100.5)
        m["h"][10] = 101.3                                                           # ورود روزِ اول، تا پایانِ روزِ چهارم باز می‌ماند
        for d in (1, 2, 3):
            m["h"][d * B.BARS + 20] = 102.0                                          # لمس‌های بعدی وقتی معامله باز است
        more = self.D + DAY * np.arange(6, dtype=np.int64)                           # کندل‌های روزانهٔ همان روزها، تا سطحِ فردا ساخته شود
        daily = {"t": np.concatenate([self.daily["t"], more]), "h": np.concatenate([self.daily["h"], np.full(6, 101.3)]),
                 "l": np.concatenate([self.daily["l"], np.full(6, 99.0)]), "c": np.concatenate([self.daily["c"], np.full(6, 100.5)])}
        r = self.run_(m, daily=daily)
        self.assertEqual([x["t"] for x in r["trades"]], [self.D + 10 * BAR])
        free = {k: v.copy() for k, v in m.items()}; free["h"][10] = 100.7              # بی‌معاملهٔ روزِ اول، همان لمسِ روزِ دوم ورود می‌شود
        self.assertEqual([x["t"] for x in self.run_(free, daily=daily)["trades"]][:1], [self.D + DAY + 20 * BAR])
        m = path(self.D, 2, base=100.5); m["h"][10] = 101.3; m["l"][12] = 99.5; m["h"][50] = 101.4       # همان روز پس از حدضرر دوباره سقف
        r = self.run_(m)
        self.assertEqual(len(r["trades"]), 1)

    def test_stop_closer_than_the_floor_is_skipped(self):
        d = flat_daily(self.D, hi=100.2, lo=99.9, first_close=90.0)                   # ATR 0.3 ⇒ حدضرر 0.15 ≈ ۰٫۱۵٪
        m = path(self.D, 1); m["h"][:] = 100.1; m["l"][:] = 99.95; m["h"][9] = 100.25
        r = self.run_(m, daily=d)
        self.assertEqual((r["trades"], r["today"]["state"], r["today"]["why"]), ([], "skipped", "risk"))

    def test_open_trade_and_maturity(self):
        m = path(self.D, 2, base=100.5); m["h"][10] = 101.3; m["c"][-1] = 102.0
        r = self.run_(m)
        self.assertEqual(r["trades"], [])
        self.assertEqual((r["open"]["entry"], r["open"]["sl"], r["today"]["state"]), (101.0, 100.0, "in_trade"))
        self.assertAlmostEqual(r["open"]["unrealized_r"], ((102 - 101) / 101 * 100 - 0.14) / (1 / 101 * 100), places=12)
        m = path(self.D, 2, base=100.5); m["h"][10] = 101.3; m["l"][20] = 99.0                   # حدضرر خورده، ولی روزِ سوم هنوز نگذشته
        x = self.run_(m)["trades"][0]
        self.assertFalse(x["matured"])
        self.assertTrue(self.run_(m, now=self.D + 4 * DAY)["trades"][0]["matured"])

    def test_no_lookahead(self):
        m = synth(11, 120, D2021); d = daily_of(m)
        a = B.replay(m, d, start_ms=D2021 + 30 * DAY)["trades"]
        cut = 80 * B.BARS
        m2 = {k: v.copy() for k, v in m.items()}
        for k in "ohlc":
            m2[k][cut:] *= 1.7
        b = B.replay(m2, daily_of(m2), start_ms=D2021 + 30 * DAY)["trades"]
        lim = D2021 + 79 * DAY
        self.assertEqual([x for x in a if x["exit_t"] <= lim], [x for x in b if x["exit_t"] <= lim])
        self.assertTrue(any(x["exit_t"] <= lim for x in a))


class SameAsTheSearchEngine(unittest.TestCase):
    """قاعدهٔ ثبت‌شده همان گونهٔ «F2|ch=20|f=0.5|tp=None|exit=D3|trend=with» از tools/daytrade_search است."""

    def test_trade_for_trade(self):
        total = 0
        with tempfile.TemporaryDirectory() as tmp:
            for seed in (1, 2, 3, 4):
                m = synth(seed, 400, D2021)
                np.savez(os.path.join(tmp, f"S{seed}_5m.npz"), o=m["o"], h=m["h"], l=m["l"], c=m["c"], v=np.ones(len(m["c"])))
                X = L.load(tmp, f"S{seed}")
                v = [x for x in L.variants() if x["id"] == "F2|ch=20|f=0.5|tp=None|exit=D3|trend=with"][0]
                L._GEN.clear()
                a = L.run_variant(X, L.entries(X, v["gen"]), v["stop_mode"], v["f"], v["target"], v["exit_days"], v["trend"],
                                  d_lo=L.D_FIRST, d_hi=X["D"] - 4)
                b = [x for x in B.replay(m, daily_of(m), start_ms=D2021 + L.D_FIRST * DAY)["trades"] if x["day_ms"] < D2021 + (X["D"] - 4) * DAY]
                self.assertEqual(len(b), len(a["g"]))
                self.assertEqual([(x["t"] - D2021) // BAR for x in b], list(a["g"]))
                self.assertEqual([(x["exit_t"] - D2021) // BAR - 1 for x in b], list(a["g"] + a["hold"] - 1))
                self.assertEqual([1 if x["side"] == "long" else -1 for x in b], list(a["side"]))
                np.testing.assert_allclose([x["net_r"] for x in b], a["R"], rtol=1e-9, atol=1e-9)
                np.testing.assert_allclose([x["entry"] for x in b], a["entry"], rtol=1e-12)
                total += len(b)
        self.assertGreater(total, 60)


def trade(i, r, judged=True, sym="BTCUSDT", day=None):
    day = B.JUDGED_FROM_MS + i * DAY if day is None else day
    return {"sym": sym, "side": "long", "t": day + 3600_000, "day_ms": day, "exit_t": day + 2 * DAY + i, "net_r": r, "gross_r": r + 0.05,
            "risk_pct": 2.0, "outcome": "stop" if r < 0 else "time", "matured": True, "judged": judged, "entry": 100.0, "sl": 98.0,
            "exit": 100.0, "net_pct": r * 2.0, "bars_held": 10}


class RecordBrakeJudgement(unittest.TestCase):
    def test_brake_needs_60_trades_then_follows_the_latest_60(self):
        self.assertFalse(B.brake([trade(i, -1.0) for i in range(39)])["muted"])                     # ۳۹ باخت: هنوز هیچ‌کدام
        b = B.brake([trade(i, -0.31) for i in range(60)])
        self.assertEqual((b["muted"], b["code"], b["recent_mean"]), (True, "recent_drop", -0.31))
        b = B.brake([trade(i, -1.0) for i in range(30)] + [trade(30 + i, 0.5) for i in range(60)])
        self.assertEqual((b["muted"], b["recent_mean"]), (False, 0.5))                               # با بهترشدن برمی‌گردد
        self.assertFalse(B.brake([trade(i, -0.25) for i in range(60)])["muted"])                     # بالای آستانه: نه

    def test_brake_on_a_drawdown_of_40r_from_the_peak(self):
        tr = [trade(i, 10.0) for i in range(3)] + [trade(3 + i, -1.0) for i in range(39)]
        self.assertFalse(B.brake(tr)["muted"])
        b = B.brake(tr + [trade(50, -1.0)])
        self.assertEqual((b["muted"], b["code"], b["drawdown_r"]), (True, "drawdown", 40.0))
        self.assertEqual(B.brake([trade(i, -1.0) for i in range(40)])["code"], "drawdown")           # اوج از صفر شمرده می‌شود
        self.assertFalse(B.brake(tr + [trade(50, -1.0), trade(51, 5.0)])["muted"])

    def test_only_matured_trades_count_and_in_exit_order(self):
        tr = [trade(i, -1.0) for i in range(45)]
        for x in tr[:10]:
            x["matured"] = False
        self.assertEqual((B.brake(tr)["n"], B.brake(tr)["muted"]), (35, False))
        a, b = trade(0, 1.0), trade(1, -2.0)
        b["exit_t"] = a["exit_t"] - 1
        self.assertEqual([x["net_r"] for x in B.matured([a, b])], [-2.0, 1.0])

    def test_judge_uses_only_judged_days_before_the_cutoff(self):
        look = B.LOOKS[0]
        good = [trade(i * 3, 1.0 + (i % 5) * 0.1) for i in range(100)]
        old = [trade(0, -50.0, judged=False, day=B.JUDGED_FROM_MS - 5 * DAY) for _ in range(20)]     # نگاهِ اول داوری نمی‌شود
        late = [trade(0, -50.0, day=look["cutoff_ms"] + DAY) for _ in range(20)]
        j = B.judge(look, good + old + late)
        self.assertEqual((j["result"], j["n"]), ("pass", 100))
        self.assertEqual(B.judge(look, [trade(i * 3, -0.2) for i in range(100)])["result"], "fail")
        mixed = [trade(i * 3, 3.0 if i % 9 == 0 else -0.33) for i in range(100)]
        j = B.judge(look, mixed)
        self.assertGreater(j["mean"], 0)
        self.assertEqual(j["result"], "continue" if j["p"] > 0.01 else "pass")
        self.assertEqual(B.judge(B.LOOKS[1], [])["result"], "fail")

    def test_looks_are_due_in_order_and_recorded_once(self):
        self.assertIsNone(B.due_look([], B.LOOKS[0]["due_ms"] - 1))
        self.assertEqual(B.due_look([], B.LOOKS[0]["due_ms"])["name"], "look_1")
        self.assertIsNone(B.due_look([{"look": "look_1", "result": "pass"}], B.LOOKS[1]["due_ms"]))
        self.assertIsNone(B.due_look([{"look": "look_1", "result": "continue"}], B.LOOKS[1]["due_ms"] - 1))
        self.assertEqual(B.due_look([{"look": "look_1", "result": "continue"}], B.LOOKS[1]["due_ms"])["name"], "look_2")
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "j.jsonl")
            cells = [{"trades": [trade(i * 3, 1.0 + (i % 5) * 0.1) for i in range(100)]}]
            self.assertIsNone(B.record_judgement(cells, B.LOOKS[0]["due_ms"] - 1, path=p))
            row = B.record_judgement(cells, B.LOOKS[0]["due_ms"], path=p)
            self.assertEqual((row["look"], row["result"], row["prereg"]), ("look_1", "pass", B.PREREG))
            self.assertIsNone(B.record_judgement(cells, B.LOOKS[0]["due_ms"] + DAY, path=p))
            self.assertEqual(len(B.read_judgements(p)), 1)


def world(days_after_t0, seed=5):
    """دادهٔ ساختگی از ۴۰ روز پیش از T0؛ ``loader`` همان چیزی را می‌دهد که انبار می‌دهد."""
    full = synth(seed, 40 + days_after_t0, B.T0_MS - 40 * DAY)
    daily = daily_of(full)
    m5 = {k: v[40 * B.BARS:] for k, v in full.items()}

    def loader(sym, now_ms):
        k = int((int(now_ms) - B.T0_MS) // BAR)
        if sym == "FAIL":
            raise RuntimeError("no data")
        dn = int((int(now_ms) - int(daily["t"][0])) // DAY)
        return {a: b[:k] for a, b in m5.items()}, {a: b[:dn] for a, b in daily.items()}
    return loader


class BuildAndView(unittest.TestCase):
    def setUp(self):
        for k in ("snap",):
            B._cache[k] = None
        B._cache["tried"] = 0.0
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        for name in ("SNAPSHOT_PATH", "JUDGEMENT_PATH"):
            p = mock.patch.object(B, name, os.path.join(self.tmp.name, name))
            p.start(); self.addCleanup(p.stop)

    def test_build_has_a_view_for_every_coin_and_a_record(self):
        now = B.T0_MS + 100 * DAY + 7 * 3600_000
        snap = B.build(world(101), now)
        self.assertTrue(snap["complete"])
        self.assertEqual(set(snap["coins"]), set(B.SYMBOLS))
        rec = snap["record"]
        self.assertGreater(rec["all"]["n"], 10)
        self.assertEqual(rec["all"]["n"], rec["first_look"]["n"] + rec["judged"]["n"])
        self.assertEqual(rec["judged"]["n"], sum(1 for x in snap["recent_trades"] if x["judged"] and x["matured"]) if rec["all"]["n"] <= B.RECENT_TRADES else rec["judged"]["n"])
        self.assertEqual(rec["outcomes"]["stop"] + rec["outcomes"]["time"], rec["all"]["n"])
        self.assertLess(rec["cost30"]["mean"], rec["cost20"]["mean"])
        self.assertLess(rec["cost20"]["mean"], rec["all"]["mean"])
        for sym, c in snap["coins"].items():
            v = c["view"]
            self.assertIn(v["state"], B.STATE_FA)
            self.assertEqual(c["bars"]["last_t"], B.expected_last(now))
            if v["state"] == "armed":
                s = 1 if v["side"] == "long" else -1
                self.assertEqual(v["trigger"], v["levels"]["hh"] if s > 0 else v["levels"]["ll"])
                self.assertAlmostEqual(v["sl"], v["trigger"] - s * 0.5 * v["levels"]["atr"], places=9)
                self.assertGreater(v["dist_pct"], 0)                                 # ماشه هنوز لمس نشده
                self.assertEqual((v["valid_until"], v["time_stop_t"]), (v["day_ms"] + DAY, v["day_ms"] + 4 * DAY))
            if v["state"] == "in_trade":
                self.assertIn("unrealized_r", v)
        self.assertEqual([s["state"] for s in snap["signals"]], sorted((s["state"] for s in snap["signals"]), key=["in_trade", "armed"].index))
        ts = [x["t"] for x in snap["recent_trades"]]
        self.assertEqual(ts, sorted(ts, reverse=True))                               # تازه‌ترین ورود اول
        self.assertLessEqual(len(ts), B.RECENT_TRADES)
        json.dumps(snap)

    def test_a_coin_without_data_makes_the_record_incomplete(self):
        now = B.T0_MS + 50 * DAY + 3600_000
        with mock.patch.object(B, "SYMBOLS", ("BTCUSDT", "FAIL")):
            snap = B.build(world(51), now)
        self.assertFalse(snap["complete"])
        self.assertIn("FAIL", snap["errors"])

    def test_store_must_start_at_t0(self):
        ld = world(30)
        m5, daily = ld("BTCUSDT", B.T0_MS + 20 * DAY)
        self.assertRaises(ValueError, B.build_coin, "BTCUSDT", {k: v[5:] for k, v in m5.items()}, daily, B.T0_MS + 20 * DAY)

    def test_view_is_actionable_only_when_complete_and_fresh(self):
        ld = world(60)
        now = (B.T0_MS + 50 * DAY + 3 * 3600_000 + 20_000) / 1000.0                  # ۲۰ ثانیه پس از بسته‌شدنِ یک کندل
        v = B.view(loader=ld, now=now)
        self.assertEqual((v["complete"], v["current"], v["actionable"]), (True, True, True))
        calls = []
        counting = lambda s, n: (calls.append(s), ld(s, n))[1]                       # noqa: E731
        self.assertTrue(B.view(loader=counting, now=now + 60)["current"])            # همان کندل: ساختِ دوباره لازم نیست
        self.assertEqual(calls, [])
        v = B.view(loader=counting, now=now + 300)                                   # کندلِ بعدی بسته شد
        self.assertEqual((len(calls), v["current"]), (len(B.SYMBOLS), True))

        def down(sym, now_ms):
            raise RuntimeError("network")
        v = B.view(loader=down, now=now + 600)
        self.assertEqual((v.get("stale"), v["current"], v["actionable"]), (True, False, True))      # تا ۱۵ دقیقه هنوز قابلِ استفاده
        v = B.view(loader=down, now=now + 300 + B.FRESH_SEC + 400)
        self.assertEqual((v["current"], v["actionable"]), (False, False))

    def test_first_build_failure_raises_and_an_incomplete_build_never_replaces_a_complete_one(self):
        def down(sym, now_ms):
            raise RuntimeError("network")
        now = (B.T0_MS + 50 * DAY + 20_000) / 1000.0
        v = B.view(loader=down, now=now)
        self.assertEqual((v["complete"], v["actionable"]), (False, False))
        B._cache.update(snap=None, tried=0.0)
        ld = world(60)
        good = B.snapshot(loader=ld, now=now)
        self.assertTrue(good["complete"])

        def partial(sym, now_ms):
            if sym == "SOLUSDT":
                raise RuntimeError("no data")
            return ld(sym, now_ms)
        s = B.snapshot(loader=partial, now=now + 300)
        self.assertEqual((s["stale"], s["complete"], s["built_at"]), (True, True, good["built_at"]))
        self.assertIn("SOLUSDT", s["build_error"])

    def test_muted_views_and_final_fail(self):
        now = B.T0_MS + 100 * DAY + 3600_000
        cells = B.build(world(101), now, keep_cells=True)["_cells"]
        bad = [dict(trade(i, -1.0, judged=False, day=B.T0_MS + i * DAY), sym="BTCUSDT") for i in range(60)]
        cells[0]["trades"] = bad
        for c in cells[1:]:
            c["trades"] = []
        snap = B.assemble(cells, now)
        self.assertEqual((snap["brake"]["muted"], snap["brake"]["code"]), (True, "recent_drop"))
        self.assertTrue(all(c["view"]["muted"] for c in snap["coins"].values()))
        cells[0]["trades"] = []
        snap = B.assemble(cells, now, judgements=[{"look": "look_1", "result": "fail"}])
        self.assertEqual((snap["status"], snap["brake"]["muted"], snap["brake"]["code"]), ("failed", True, "failed_test"))
        self.assertEqual(B.assemble(cells, now, judgements=[{"look": "look_1", "result": "pass"}])["status"], "passed")


class Store(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        for name, val in (("STORE_DIR", self.tmp.name), ("PAGE", 500)):
            p = mock.patch.object(B, name, val)
            p.start(); self.addCleanup(p.stop)
        B._m5.clear(); B._daily.clear(); B._saved.clear()
        self.addCleanup(B._m5.clear); self.addCleanup(B._daily.clear); self.addCleanup(B._saved.clear)
        self.calls = []

    def get(self, path, params):
        """بایننسِ ساختگی: از startTime به بعد، حداکثر limit کندل، آخرین کندل هنوز باز است."""
        self.calls.append(dict(params))
        step = BAR if params["interval"] == "5m" else DAY
        k0 = -(-(params["startTime"] - B.T0_MS) // step)
        last = (self.now - B.T0_MS) // step                                         # کندلِ در حالِ شکل‌گیری هم برمی‌گردد
        ks = [k for k in range(k0, last + 1) if k not in self.missing][:params["limit"]]
        return [[B.T0_MS + k * step, "1.0", "2.0", "0.5", str(1.0 + k % 7), "9"] for k in ks]

    def test_backfill_then_only_the_tail(self):
        self.missing = {700, 701}
        self.now = B.T0_MS + 1234 * BAR + 60_000
        d = B.load_m5("BTCUSDT", self.now, get=self.get)
        self.assertEqual((int(d["t"][0]), int(d["t"][-1]), len(d["t"])), (B.T0_MS, B.T0_MS + 1233 * BAR, 1232))
        self.assertEqual([c["startTime"] for c in self.calls], [B.T0_MS, B.T0_MS + 500 * BAR, B.T0_MS + 1002 * BAR])
        self.assertEqual(B.regular(d)["gaps"], 2)
        self.calls.clear()
        B.load_m5("BTCUSDT", self.now + 30_000, get=self.get)                        # هنوز کندلِ تازه‌ای نبسته
        self.assertEqual(self.calls, [])
        self.now += 2 * BAR
        d = B.load_m5("BTCUSDT", self.now, get=self.get)
        self.assertEqual([c["startTime"] for c in self.calls], [B.T0_MS + 1234 * BAR])
        self.assertEqual(int(d["t"][-1]), B.T0_MS + 1235 * BAR)
        B._m5.clear(); self.calls.clear()                                            # راه‌اندازیِ دوباره: از دیسک + فقط دنبالهٔ ننوشته
        d2 = B.load_m5("BTCUSDT", self.now, get=self.get)
        self.assertEqual(([c["startTime"] for c in self.calls], len(d2["t"])), ([B.T0_MS + 1234 * BAR], len(d["t"])))
        np.testing.assert_array_equal(d2["c"], d["c"])
        self.now += 12 * BAR                                                         # یک ساعت بعد: روی دیسک نوشته می‌شود
        d3 = B.load_m5("BTCUSDT", self.now, get=self.get)
        B._m5.clear(); self.calls.clear()
        self.assertEqual(len(B.load_m5("BTCUSDT", self.now, get=self.get)["t"]), len(d3["t"]))
        self.assertEqual(self.calls, [])

    def test_a_damaged_store_is_rebuilt_and_a_missing_head_is_an_error(self):
        self.missing = set()
        self.now = B.T0_MS + 50 * BAR
        with open(B._store_path("ETHUSDT"), "wb") as f:
            f.write(b"not an npz")
        d = B.load_m5("ETHUSDT", self.now, get=self.get)
        self.assertEqual(len(d["t"]), 50)
        self.missing = {0}
        self.assertRaises(RuntimeError, B.load_m5, "SOLUSDT", self.now, get=self.get)

    def test_daily_bars_are_fetched_once_a_day_and_only_closed(self):
        self.missing = set()
        self.now = B.T0_MS + 10 * DAY + 3600_000
        d = B.load_daily("BTCUSDT", self.now, get=self.get)
        self.assertEqual((int(d["t"][0]), int(d["t"][-1])), (B.T0_MS - 40 * DAY, B.T0_MS + 9 * DAY))
        n = len(self.calls)
        B.load_daily("BTCUSDT", self.now + 3600_000, get=self.get)
        self.assertEqual(len(self.calls), n)
        self.now += DAY
        self.assertEqual(int(B.load_daily("BTCUSDT", self.now, get=self.get)["t"][-1]), B.T0_MS + 10 * DAY)


if __name__ == "__main__":
    unittest.main()
