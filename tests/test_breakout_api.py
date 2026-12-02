# -*- coding: utf-8 -*-
"""شکستِ روند در main و صفحه: ‎/api/breakout، دورِ پس‌زمینهٔ جدا، و سیم‌کشیِ پنل.

همه چیز stub است: هیچ درخواستِ شبکه و هیچ فایلِ bot/data واقعی.
"""
import inspect
import os
import re
import sys
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "bot"))
import _hermetic  # noqa: E402,F401  — پیش از هر ماژولِ ربات: داده به پوشهٔ موقت

from fastapi.testclient import TestClient  # noqa: E402

import breakout  # noqa: E402
import main  # noqa: E402
import signal_v3  # noqa: E402

HTML = os.path.join(ROOT, "bot", "static", "index.html")


class EndpointTests(unittest.TestCase):
    def setUp(self):
        self.c = TestClient(main.app)               # بی‌context manager ⇒ رویدادِ startup اجرا نمی‌شود

    def test_endpoint_is_sync_and_returns_the_view(self):
        self.assertFalse(inspect.iscoroutinefunction(main.breakout_view))
        fake = {"version": 1, "signals": [], "actionable": True, "record": {}, "coins": {}}
        with mock.patch.object(breakout, "view", return_value=fake) as v:
            r = self.c.get("/api/breakout")
            self.c.get("/api/breakout?force=true")
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.json(), fake)
        self.assertEqual([c.kwargs for c in v.call_args_list], [{"force": False}, {"force": True}])

    def test_no_data_is_a_persian_503_never_a_guess(self):
        with mock.patch.object(breakout, "view", side_effect=RuntimeError("down")):
            r = self.c.get("/api/breakout")
        self.assertEqual(r.status_code, 503)
        self.assertIn("شکستِ روند", r.json()["detail"])


class BackgroundTests(unittest.TestCase):
    def test_tick_counts_levels_and_swallows_errors(self):
        with mock.patch.object(breakout, "snapshot", return_value={"signals": [1, 2]}):
            self.assertEqual(main._breakout_tick(), 2)
        with mock.patch.object(breakout, "snapshot", side_effect=RuntimeError("no network")):
            self.assertIsNone(main._breakout_tick())

    def test_the_two_records_do_not_wait_for_each_other(self):
        # پرکردنِ نخستینِ کندل‌های ۵ دقیقه نباید کارنامهٔ v3 را معطل کند و برعکس: دو نخِ جدا
        with mock.patch.object(breakout, "snapshot") as bk, mock.patch.object(signal_v3, "snapshot", return_value={"signals": []}) as sg:
            main._signals_tick()
        self.assertFalse(bk.called)
        self.assertTrue(sg.called)
        src = inspect.getsource(main._startup)
        self.assertIn('target=_breakout_loop, name="breakout-v1"', src)
        self.assertIn('target=_signals_loop, name="signals-v3"', src)

    def test_the_rule_never_reaches_the_gates_or_the_autotrader(self):
        with open(os.path.join(ROOT, "bot", "breakout.py"), encoding="utf-8") as f:
            code = "\n".join(ln for ln in f.read().split('"""', 2)[2].splitlines() if not ln.strip().startswith("#"))
        for word in ("gates", "autotrader", "exec_real", "trend_exec"):
            self.assertNotIn(word, code)
        for mod in ("autotrader.py", "gates.py", "trend_exec.py"):
            with open(os.path.join(ROOT, "bot", mod), encoding="utf-8") as f:
                self.assertNotIn("breakout", f.read(), mod)


class PageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(HTML, encoding="utf-8") as f:
            cls.html = f.read()

    def test_panel_is_wired(self):
        html = self.html
        self.assertIn('id="bkWrap"', html)
        self.assertLess(html.index('id="bkWrap"'), html.index('id="sgWrap"'))
        self.assertIn("loadBreakout(); loadSignals(); loadDecisions();", html)
        self.assertIn("setInterval(() => loadBreakout(), 60000);", html)
        self.assertIn('jfetch("/api/breakout"', html)

    def test_no_level_is_shown_from_a_muted_stale_or_old_record(self):
        body = self.html[self.html.index("function renderBreakout(){"):self.html.index("async function bkSizeAll(){")]
        self.assertIn("show = fresh && !b.muted", body)
        self.assertIn("const live = show ? (B.signals || []) : [];", body)
        self.assertIn("function bkFresh(B){ return !!(B && B.actionable && Date.now() - BK_AT < BK_MAX_AGE_MS); }", self.html)

    def test_the_panel_says_it_is_unproven_and_how_often_it_loses(self):
        banner = self.html[self.html.index("function bkBanner(B){"):self.html.index("function bkChips(B){")]
        self.assertIn("اثبات‌نشده", banner)
        self.assertIn("از هر ۱۰ معامله حدودِ ۷ تا با حدضرر بسته می‌شود", banner)
        self.assertIn("بیشتر از ۱٪ پیشنهاد نمی‌شود", self.html)

    def test_evidence_numbers_on_the_page_match_the_research_files(self):
        import json
        res = os.path.join(ROOT, "bot", "data", "research")
        with open(os.path.join(res, "daytrade_search_20261202.json"), encoding="utf-8") as f:
            d = json.load(f)
        top = "F2|ch=20|f=0.5|tp=None|exit=D3|trend=with"
        disc = [x for x in d["discovery"] if x["id"] == top][0]
        val = [x for x in d["validation"] if x["id"] == top][0]
        self.assertEqual((round(disc["meanR"], 3), round(val["meanR"], 3), val["pass"]), (0.544, 0.293, False))
        passed = [x for x in d["discovery"] if x["id"] in d["passed_discovery"]]
        self.assertEqual((len(passed), max(passed, key=lambda x: x["t_week"])["id"]), (5, top))     # برترینِ دورهٔ کشف ثبت شد
        self.assertIn("میانگین ${bR(0.544)} بود", self.html)
        self.assertIn("${bR(0.293)} شد و به معیارِ ازپیش‌تعیین‌شده نرسید", self.html)
        with open(os.path.join(res, "daytrade_search_20261202_robustness.txt"), encoding="utf-8") as f:
            rob = f.read()
        self.assertRegex(rob, r"TEN OTHER coins 2024-25\s+n=\s*666 meanR=\+0\.083")
        self.assertIn("${bR(0.083)} بود", self.html)
        self.assertEqual(len(re.findall(r"bR\(0\.\d+\)", self.html[self.html.index("function renderBreakout(){"):])), 4)


if __name__ == "__main__":
    unittest.main()
