# -*- coding: utf-8 -*-
"""شکستِ روند v1 — شکستِ کانالِ ۲۰ روزه با سفارشِ توقف، هم‌جهت با روندِ ۲۸ روزه (``research/prereg_breakout_v1.json``؛ الزام‌آور).

جست‌وجوی ۲۰۶ گونهٔ «معاملهٔ همان روز» روی کندل‌های ۵ دقیقه‌ایِ ۲۰۲۱ تا ۲۰۲۵ (``research/daytrade_search_20261202.md``)
نشان داد هر خانواده‌ای که در همان روز باز و بسته می‌شود پس از کارمزد زیان‌ده یا سربه‌سر است؛ تنها خانواده‌ای که
نبود همین است. بهترین گونه‌اش در دورهٔ کشف، در دو سالِ دیده‌نشده مثبت ماند ولی به معیارِ ازپیش‌تعیین‌شده نرسید
(+۰٫۲۹R، t=۱٫۷۲ در برابرِ ۲٫۳۳). پس این یک **فرضیهٔ در حالِ آزمون** است، نه سیگنالِ اثبات‌شده:

  • هر روزِ UTC از کندل‌های روزانهٔ بسته‌شدهٔ قبل: ATR = میانگینِ دامنهٔ واقعیِ ۱۴ روز، روند = علامتِ تغییرِ ۲۸ روزه،
    سقف/کفِ ۲۰ روزه.
  • روندِ صعودی: سفارشِ خریدِ توقف روی سقف. روندِ نزولی: فروشِ توقف روی کف. فقط نخستین برخورد با یکی از دو سرِ
    کانال در آن روز حساب است؛ اگر سرِ خلافِ روند اول لمس شود (یا هر دو در یک کندلِ ۵ دقیقه)، آن روز معامله‌ای نیست.
  • حدضرر ۰٫۵×ATR از ورود و ثابت. هدف ندارد. خروجِ زمانی: بستهٔ آخرین کندلِ روزِ سوم پس از روزِ ورود.
  • ۷ از ۱۰ معامله با حدضرر بسته می‌شود؛ کلِ سودِ گذشته در ۵٪ بهترین معامله‌ها بوده است.

کارنامه بازپخشِ قطعیِ همین تابع روی کندل‌های بسته‌شدهٔ اسپاتِ بایننس از ``T0_MS`` است؛ نمایش، ترمز و آزمون هر سه از
همین یک مسیر می‌خوانند. چون نویسنده پیش از ثبت می‌دانست بازار در پاییزِ ۲۰۲۶ ریخته، پنجرهٔ T0 تا ۲۰۲۶-۱۲-۰۲ فقط
«نگاهِ اول» است و داوری از ``JUDGED_FROM_MS`` شروع می‌شود.

اختیار: هرگز به gates.json نمی‌نویسد و autotrader آن را نمی‌خواند.
"""
import json
import os
import threading
import time

import numpy as np

import log
import paths
import signal_v3 as s3

# ───────────────────────── ثابت‌های پیش‌ثبت (تغییر پس از دیدنِ نتیجه ممنوع) ─────────────────────────
SYMBOLS = ("BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "TRXUSDT")
CHANNEL_DAYS = 20
ATR_DAYS = 14
MOM_DAYS = 28
STOP_ATR = 0.5
HOLD_DAYS = 3                       # خروجِ زمانی: پایانِ روزِ سوم پس از روزِ ورود
MIN_RISK_PCT = 0.30
COST_PCT = 0.14
DAY_MS = 86_400_000
BAR_MS = 300_000
BARS = DAY_MS // BAR_MS             # 288
T0_MS = 1_788_220_800_000           # 2026-09-01 00:00 UTC: نخستین روزِ ورودِ بازپخش
JUDGED_FROM_MS = 1_796_256_000_000  # 2026-12-03 00:00 UTC: نخستین روزِ ورودِ داوری‌شونده
NEED_DAYS = MOM_DAYS + 1            # ۲۹ کندلِ روزانهٔ پیش از هر روز
BRAKE_RECENT_N = 60
BRAKE_RECENT_MEAN = -0.30
BRAKE_DD_R = 40.0
BOOT_N = 10000
BOOT_SEED = 20261202
LOOKS = (
    {"name": "look_1", "cutoff_ms": 1_827_792_000_000, "due_ms": 1_828_396_800_000, "alpha": 0.01, "futility": True},
    {"name": "look_2", "cutoff_ms": 1_859_414_400_000, "due_ms": 1_860_019_200_000, "alpha": 0.04, "futility": False},
)
PREREG = "prereg_breakout_v1.json"
VERSION = 1
VENUE = "binance-spot"
ENTRY_TOL_R = 0.25                  # راهنمای اجرا (بیرون از قراردادِ آزمون): ورودِ دیرتر فقط تا این فاصله از ماشه
RECENT_TRADES = 40
_BIG = 10 ** 12

SIDE_FA = {"long": "خرید (لانگ)", "short": "فروش (شورت)"}
STATE_FA = {"armed": "سفارشِ شرطی", "in_trade": "معاملهٔ باز", "closed_today": "امروز بسته شد",
            "cancelled": "امروز لغو شد", "skipped": "امروز رد شد", "flat": "بی‌روند", "no_levels": "بی‌داده"}


# ───────────────────────── قاعده (تابعِ خالص) ─────────────────────────
def day_levels(daily, day_ms, index=None):
    """سطح‌های روزِ ``day_ms`` از ۲۹ کندلِ روزانهٔ بسته‌شدهٔ قبلش، یا ``None`` اگر یکی نباشد.

    خروجی: ``{"hh", "ll", "atr", "trend", "mom_pct", "prev_close"}``.
    """
    t = daily["t"]
    idx = index if index is not None else {int(x): i for i, x in enumerate(t)}
    i1 = idx.get(int(day_ms) - DAY_MS)
    if i1 is None or i1 - (NEED_DAYS - 1) < 0 or int(t[i1 - (NEED_DAYS - 1)]) != int(day_ms) - NEED_DAYS * DAY_MS:
        return None
    h, l, c = daily["h"], daily["l"], daily["c"]
    a = i1 - ATR_DAYS + 1
    pc = c[a - 1:i1]
    tr = np.maximum(h[a:i1 + 1] - l[a:i1 + 1], np.maximum(np.abs(h[a:i1 + 1] - pc), np.abs(l[a:i1 + 1] - pc)))
    k = i1 - CHANNEL_DAYS + 1
    c0, c1 = float(c[i1 - MOM_DAYS]), float(c[i1])
    out = {"hh": float(h[k:i1 + 1].max()), "ll": float(l[k:i1 + 1].min()), "atr": float(tr.mean()),
           "trend": int(np.sign(c1 - c0)), "mom_pct": (c1 / c0 - 1.0) * 100.0 if c0 > 0 else None, "prev_close": c1}
    return out if all(np.isfinite(out[x]) for x in ("hh", "ll", "atr")) and out["atr"] > 0 else None


def regular(rows):
    """کندل‌های ۵ دقیقهٔ خام → شبکهٔ کامل از نخستین کندل؛ کندلِ نبوده با بستهٔ قبل تخت پر می‌شود (مثلِ جست‌وجو)."""
    t = np.asarray(rows["t"], dtype=np.int64)
    if len(t) == 0:
        raise ValueError("کندلِ ۵ دقیقه‌ای نیست")
    if np.any(np.diff(t) <= 0) or np.any((t - t[0]) % BAR_MS):
        raise ValueError("کندل‌های ۵ دقیقه نامرتب یا بیرون از شبکه‌اند")
    n = int((t[-1] - t[0]) // BAR_MS) + 1
    pos = ((t - t[0]) // BAR_MS).astype(np.int64)
    out = {"t": t[0] + np.arange(n, dtype=np.int64) * BAR_MS, "gaps": int(n - len(t))}
    have = np.zeros(n, dtype=bool); have[pos] = True
    last = np.maximum.accumulate(np.where(have, np.arange(n), -1))
    cl = np.empty(n); cl[pos] = np.asarray(rows["c"], dtype=float); cl = cl[last]
    for k in ("o", "h", "l"):
        x = np.empty(n); x[pos] = np.asarray(rows[k], dtype=float)
        out[k] = np.where(have, x, cl)
    out["c"] = cl
    return out


def replay(m5, daily, start_ms=T0_MS, now_ms=None):
    """بازپخشِ قاعده روی یک ارز از روزِ ``start_ms``. ``m5`` شبکهٔ کاملِ ۵ دقیقه است که از بازِ یک روزِ UTC شروع می‌شود.

    خروجی: ``{"trades": [...], "open": dict|None, "today": dict}``. ``trades`` همهٔ معامله‌های بسته‌شده است (هر کدام با
    ``matured`` و ``judged``)؛ ``today`` وضعیتِ روزِ آخرین کندل است.
    """
    t, o, h, l, c = (np.asarray(m5[k]) for k in ("t", "o", "h", "l", "c"))
    n = len(t)
    day0 = int(t[0])
    if day0 % DAY_MS or day0 > int(start_ms):
        raise ValueError("کندل‌های ۵ دقیقه باید از بازِ یک روزِ UTC و نه دیرتر از شروعِ بازپخش آغاز شوند")
    now_ms = int(t[-1]) + BAR_MS if now_ms is None else int(now_ms)
    idx = {int(x): i for i, x in enumerate(daily["t"])}
    trades, open_tr, busy, today = [], None, -1, None
    last_day = (int(t[-1]) // DAY_MS) * DAY_MS
    for D in range(int(start_ms), last_day + 1, DAY_MS):
        a = (D - day0) // BAR_MS
        b = min(a + BARS, n)
        lv = day_levels(daily, D, idx)
        info = {"day_ms": D, "levels": lv, "state": "no_levels", "touch": None, "trade": None}
        if D == last_day:
            today = info
        if lv is None:
            continue
        hh, ll, atr, trend = lv["hh"], lv["ll"], lv["atr"], lv["trend"]
        hl, hs = h[a:b] >= hh, l[a:b] <= ll
        jl = int(hl.argmax()) if hl.any() else _BIG
        js = int(hs.argmax()) if hs.any() else _BIG
        if jl == js:
            info["state"] = "cancelled" if jl < _BIG else ("flat" if trend == 0 else "armed")
            info["touch"] = "both" if jl < _BIG else None
            continue
        side = 1 if jl < js else -1
        j = min(jl, js)
        info["touch"] = "long" if side > 0 else "short"
        if side != trend:
            info["state"] = "flat" if trend == 0 else "cancelled"
            continue
        i0 = a + j
        entry = max(hh, float(o[i0])) if side > 0 else min(ll, float(o[i0]))
        stop = entry - side * STOP_ATR * atr
        risk = abs(entry - stop) / entry * 100.0
        if not risk >= MIN_RISK_PCT:
            info["state"] = "skipped"; info["why"] = "risk"
            continue
        if i0 <= busy:
            info["state"] = "skipped"; info["why"] = "busy"
            continue
        ix = a + (HOLD_DAYS + 1) * BARS - 1                       # آخرین کندلِ روزِ d+3
        end = min(ix, n - 1)
        hit = (l[i0:end + 1] <= stop) if side > 0 else (h[i0:end + 1] >= stop)
        tr = {"side": "long" if side > 0 else "short", "t": int(t[i0]), "day_ms": D, "entry": entry, "sl": stop,
              "risk_pct": risk, "atr": atr, "time_stop_t": D + (HOLD_DAYS + 1) * DAY_MS, "trigger": hh if side > 0 else ll,
              "mom_pct": lv["mom_pct"], "judged": D >= JUDGED_FROM_MS}
        if hit.any():
            f = int(hit.argmax()); xi = i0 + f
            px = stop if f == 0 else (min(stop, float(o[xi])) if side > 0 else max(stop, float(o[xi])))
            outcome = "stop"
        elif end == ix:
            xi, px, outcome = ix, float(c[ix]), "time"
        else:
            xi = None
        if xi is None:
            last = float(c[-1])
            tr.update(bars_held=int(n - i0), last=last, last_t=int(t[-1]),
                      unrealized_r=(side * (last - entry) / entry * 100.0 - COST_PCT) / risk)
            open_tr, busy = tr, _BIG
            info["state"] = "in_trade"; info["trade"] = tr
            continue
        gross = side * (px - entry) / entry * 100.0
        tr.update(exit=px, exit_t=int(t[xi]) + BAR_MS, outcome=outcome, bars_held=int(xi - i0 + 1),
                  gross_pct=gross, net_pct=gross - COST_PCT, gross_r=gross / risk, net_r=(gross - COST_PCT) / risk,
                  matured=now_ms >= D + (HOLD_DAYS + 1) * DAY_MS)
        trades.append(tr)
        busy = xi
        info["state"] = "closed_today"; info["trade"] = tr
    if today is not None and open_tr is not None and today["state"] != "in_trade":
        today = dict(today, state="in_trade", trade=open_tr)      # معاملهٔ روزهای قبل هنوز باز است
    return {"trades": trades, "open": open_tr, "today": today}


# ───────────────────────── کارنامه، ترمز، آزمون ─────────────────────────
def matured(trades):
    """معامله‌هایی که کارنامه می‌شمرد (پایانِ روزِ سوم‌شان گذشته)، به ترتیبِ خروج."""
    order = {s: i for i, s in enumerate(SYMBOLS)}
    return sorted((x for x in trades or [] if x.get("matured")),
                  key=lambda x: (x["exit_t"], x["t"], order.get(x.get("sym"), 99)))


def brake(trades):
    """ترمز از معامله‌های matured از T0 (پنج ارز با هم، به ترتیبِ خروج). بی‌حافظه: هر بار از نو حساب می‌شود."""
    rs = np.asarray([x["net_r"] for x in matured(trades)], dtype=float)
    n = len(rs)
    recent = float(rs[-BRAKE_RECENT_N:].mean()) if n >= BRAKE_RECENT_N else None
    cum = np.concatenate([[0.0], np.cumsum(rs)])
    dd = float(cum.max() - cum[-1])
    code = None
    if recent is not None and recent < BRAKE_RECENT_MEAN:
        code = "recent_drop"
    elif dd >= BRAKE_DD_R:
        code = "drawdown"
    return {"muted": code is not None, "code": code, "n": int(n), "recent_mean": round(recent, 4) if recent is not None else None,
            "recent_n": BRAKE_RECENT_N, "recent_floor": BRAKE_RECENT_MEAN, "drawdown_r": round(dd, 2), "drawdown_limit": BRAKE_DD_R,
            "total_r": round(float(rs.sum()), 2), "armed": n >= BRAKE_RECENT_N}


def judge(look, trades):
    """حکمِ یک نگاه از معامله‌های matured با روزِ ورود در ``[JUDGED_FROM, cutoff)``."""
    tr = [x for x in matured(trades) if JUDGED_FROM_MS <= x["day_ms"] < look["cutoff_ms"]]
    bt = s3.bootstrap(tr, JUDGED_FROM_MS, look["cutoff_ms"], n_boot=BOOT_N, seed=BOOT_SEED)
    mean, p = bt["mean"], bt["p"]
    if mean is not None and mean > 0 and p is not None and p <= look["alpha"]:
        result = "pass"
    elif look["futility"] and mean is not None and mean > 0:
        result = "continue"
    else:
        result = "fail"
    return {"look": look["name"], "result": result, "alpha": look["alpha"], "cutoff_ms": look["cutoff_ms"], "n": bt["n"],
            "mean": mean, "p": p, "ci_lo": bt["ci_lo"], "ci_hi": bt["ci_hi"], "weeks": bt["weeks"], "n_boot": bt["n_boot"], "seed": bt["seed"]}


def check_prereg(path=None):
    """ثابت‌های این ماژول با فایلِ پیش‌ثبت یکی‌اند؛ وگرنه ``ValueError``."""
    path = path or paths.data("research", PREREG)
    with open(path, "r", encoding="utf-8") as f:
        p = json.load(f)
    sp = p["spec"]
    ok = (tuple(sp["coins"]) == SYMBOLS and str(T0_MS) in p["data"]["t0"] and "2026-12-03" in p["judged_window"]
          and "0.5 x ATR" in sp["stop"] and "d-20..d-1" in sp["levels"] and "d-14..d-1" in sp["levels"] and "d-29" in sp["levels"]
          and "day d+3" in sp["exit"] and "0.30%" in sp["entry"] and "0.14%" in sp["cost"]
          and "p <= 0.01" in p["judgement"]["look_1"] and "p <= 0.04" in p["judgement"]["look_2"]
          and "latest 60 is below -0.30" in p["brake"]["rule"] and "40R" in p["brake"]["rule"] and str(BOOT_SEED) in p["test"])
    if not ok:
        raise ValueError("ثابت‌های breakout با prereg_breakout_v1.json یکی نیستند")
    return p


# ───────────────────────── برنامهٔ معامله برای نمایش ─────────────────────────
def _plan_armed(sym, lv, last, last_t, day_ms):
    side = "long" if lv["trend"] > 0 else "short"
    s = 1 if side == "long" else -1
    trig = lv["hh"] if s > 0 else lv["ll"]
    stop = trig - s * STOP_ATR * lv["atr"]
    risk = abs(trig - stop) / trig * 100.0
    r = abs(trig - stop)
    return {"sym": sym, "state": "armed", "state_fa": STATE_FA["armed"], "side": side, "side_fa": SIDE_FA[side],
            "trigger": trig, "entry": trig, "sl": stop, "risk_pct": round(risk, 3), "atr": lv["atr"],
            "atr_pct": round(lv["atr"] / lv["prev_close"] * 100.0, 3), "mom_pct": round(lv["mom_pct"], 2) if lv["mom_pct"] is not None else None,
            "last": last, "last_t": last_t, "dist_pct": round(s * (trig - last) / last * 100.0, 3) if last else None,
            "dist_r": round(s * (trig - last) / r, 3) if r > 0 else None,
            "valid_until": day_ms + DAY_MS, "time_stop_t": day_ms + (HOLD_DAYS + 1) * DAY_MS,
            "cost_r": round(COST_PCT / risk, 3) if risk > 0 else None, "tradable": risk >= MIN_RISK_PCT}


def _plan_open(sym, tr, now_ms):
    s = 1 if tr["side"] == "long" else -1
    r = abs(tr["entry"] - tr["sl"])
    out = {"sym": sym, "state": "in_trade", "state_fa": STATE_FA["in_trade"], "side": tr["side"], "side_fa": SIDE_FA[tr["side"]],
           "trigger": tr["trigger"], "entry": tr["entry"], "sl": tr["sl"], "risk_pct": round(tr["risk_pct"], 3), "atr": tr["atr"],
           "mom_pct": round(tr["mom_pct"], 2) if tr["mom_pct"] is not None else None, "entry_t": tr["t"],
           "time_stop_t": tr["time_stop_t"], "last": tr["last"], "last_t": tr["last_t"], "unrealized_r": round(tr["unrealized_r"], 3),
           "bars_held": tr["bars_held"], "cost_r": round(COST_PCT / tr["risk_pct"], 3),
           "age_min": round((int(now_ms) - tr["t"]) / 60000.0, 1),
           "chase_limit": tr["entry"] + s * ENTRY_TOL_R * r, "judged": tr["judged"]}
    out["chase_ok"] = bool(s * (tr["last"] - out["chase_limit"]) <= 0 and s * (tr["last"] - tr["sl"]) > 0)
    return out


_TRADE_KEYS = ("sym", "side", "t", "day_ms", "entry", "sl", "exit", "exit_t", "outcome", "risk_pct", "gross_r", "net_r",
               "net_pct", "bars_held", "matured", "judged")


def _compact(tr):
    out = {k: tr.get(k) for k in _TRADE_KEYS}
    for k in ("risk_pct", "gross_r", "net_r", "net_pct"):
        out[k] = round(float(out[k]), 4)
    return out


def build_coin(sym, m5raw, daily, now_ms):
    """بازپخشِ یک ارز → ``{"trades", "open", "view", "bars"}``."""
    m5 = regular(m5raw)
    if int(m5["t"][0]) != T0_MS:
        raise ValueError(f"کندل‌های ۵ دقیقهٔ {sym} از {T0_MS} شروع نمی‌شوند")
    rp = replay(m5, daily, T0_MS, now_ms)
    for x in rp["trades"]:
        x["sym"] = sym
    last, last_t = float(m5["c"][-1]), int(m5["t"][-1])
    td = rp["today"] or {"state": "no_levels", "levels": None, "day_ms": (last_t // DAY_MS) * DAY_MS}
    lv, day_ms = td["levels"], td["day_ms"]
    if td["state"] == "in_trade":
        view = _plan_open(sym, rp["open"], now_ms)
    elif td["state"] == "armed":
        view = _plan_armed(sym, lv, last, last_t, day_ms)
        if not view["tradable"]:
            view.update(state="skipped", state_fa=STATE_FA["skipped"], why="risk")
    else:
        view = {"sym": sym, "state": td["state"], "state_fa": STATE_FA[td["state"]], "side": None, "last": last, "last_t": last_t,
                "why": td.get("why") or td.get("touch"), "valid_until": day_ms + DAY_MS,
                "mom_pct": round(lv["mom_pct"], 2) if lv and lv["mom_pct"] is not None else None}
        if td.get("trade") and td["state"] == "closed_today":
            view["closed"] = _compact(dict(td["trade"], sym=sym))
    if lv:
        view["levels"] = {"hh": lv["hh"], "ll": lv["ll"], "atr": lv["atr"], "trend": lv["trend"]}
    view["day_ms"] = day_ms
    return {"sym": sym, "trades": rp["trades"], "open": rp["open"], "view": view,
            "bars": {"n": int(len(m5["t"])), "last_t": last_t, "gaps": m5["gaps"]}}


def _stats(trades, cost=None):
    if cost is not None:                                      # همان معامله‌ها با هزینهٔ دیگر (فقط گزارشی)
        trades = [dict(x, net_r=x["gross_r"] - cost / x["risk_pct"]) for x in trades]
    return s3.stats(trades)


def assemble(cells, now_ms, judgements=None, errors=None):
    """کارنامه، ترمز و فهرستِ سطح‌ها از خانه‌های ساخته‌شده."""
    judgements = list(judgements or [])
    done = [j for j in judgements if j.get("result") in ("pass", "fail")]
    status = {"pass": "passed", "fail": "failed"}[done[-1]["result"]] if done else "testing"
    alltr = [x for c in cells for x in c["trades"]]
    mt = matured(alltr)
    first = [x for x in mt if not x["judged"]]
    judged = [x for x in mt if x["judged"]]
    bk = brake(alltr)
    if status == "failed":
        bk = dict(bk, muted=True, code="failed_test")
    day_end = (int(now_ms) // DAY_MS + 1) * DAY_MS
    test = s3.bootstrap(judged, JUDGED_FROM_MS, max(day_end, JUDGED_FROM_MS + DAY_MS), n_boot=BOOT_N, seed=BOOT_SEED)
    views = []
    for c in cells:
        v = dict(c["view"], muted=bk["muted"])
        views.append(v)
    order = {"in_trade": 0, "armed": 1}
    signals = sorted((v for v in views if v["state"] in order),
                     key=lambda v: (order[v["state"]], abs(v.get("dist_pct") or 0.0), SYMBOLS.index(v["sym"])))
    by_coin = {s: _stats([x for x in mt if x["sym"] == s]) for s in SYMBOLS}
    recent = sorted(alltr, key=lambda x: (x["t"], SYMBOLS.index(x["sym"])))[-RECENT_TRADES:][::-1]     # تازه‌ترین ورود اول
    return {"version": VERSION, "built_at": round(int(now_ms) / 1000, 3), "now_ms": int(now_ms), "t0_ms": T0_MS,
            "judged_from_ms": JUDGED_FROM_MS, "venue": VENUE, "cost_pct": COST_PCT, "prereg": PREREG, "status": status,
            "symbols": list(SYMBOLS), "coins": {c["sym"]: dict(view=v, bars=c["bars"]) for c, v in zip(cells, views)},
            "record": {"all": _stats(mt), "first_look": _stats(first), "judged": _stats(judged), "test": test, "by_coin": by_coin,
                       "cost20": _stats(mt, 0.20), "cost30": _stats(mt, 0.30),
                       "pending": sum(1 for x in alltr if not x["matured"]),
                       "outcomes": {"stop": sum(1 for x in mt if x["outcome"] == "stop"), "time": sum(1 for x in mt if x["outcome"] == "time")}},
            "brake": bk, "signals": signals, "recent_trades": [_compact(x) for x in recent],
            "judgements": judgements, "looks": [dict(look) for look in LOOKS], "errors": dict(errors or {})}


def build(loader, now_ms, judgements=None, symbols=None, keep_cells=False):
    """کارنامهٔ کامل از ``loader(sym, now_ms) -> (m5raw, daily)``. خانه‌ای که داده‌اش نیاید در ``errors`` می‌آید و
    ``complete`` نادرست می‌شود."""
    symbols = SYMBOLS if symbols is None else symbols
    cells, errors = [], {}
    for sym in symbols:
        try:
            m5raw, daily = loader(sym, now_ms)
            cells.append(build_coin(sym, m5raw, daily, now_ms))
        except Exception as e:  # noqa: BLE001 — یک ارزِ بی‌داده بقیه را نمی‌اندازد
            errors[sym] = str(e) or type(e).__name__
    snap = assemble(cells, now_ms, judgements=judgements, errors=errors)
    snap["complete"] = not errors and len(cells) == len(symbols)
    if keep_cells:
        snap["_cells"] = cells
    return snap


# ───────────────────────── داده: انبارِ ۵ دقیقه (روی دیسک) و کندلِ روزانه ─────────────────────────
SNAPSHOT_PATH = paths.data("breakout_forward.json")
JUDGEMENT_PATH = paths.data("breakout_judgement.jsonl")
STORE_DIR = paths.data("hist")
FRESH_SEC = 900.0                 # کارنامه‌ای که بیش از این از آخرین کندلِ بسته عقب است مبنای نمایش نیست
RETRY_SEC = 30.0
PAGE = 1000
PERSIST_MS = 3_600_000            # انبار هر ساعت یک‌بار روی دیسک نوشته می‌شود؛ پس از راه‌اندازیِ دوباره فقط همین یک ساعت از نو می‌آید
_lock = threading.Lock()
_build_lock = threading.Lock()
_cache = {"snap": None, "tried": 0.0}
_m5 = {}
_saved = {}                       # sym -> آخرین کندلی که روی دیسک است
_daily = {}


def fetch_range(sym, interval, start_ms, now_ms, step_ms, get=None):
    """کندل‌های **بسته‌شدهٔ** اسپاتِ بایننس از ``start_ms`` به بعد، رو به جلو صفحه‌بندی‌شده. فقط میزبان‌های بایننس."""
    if get is None:
        import market
        get = market._binance_json
    rows, cur = {}, int(start_ms)
    for _ in range(2000):
        chunk = get("/api/v3/klines", {"symbol": sym, "interval": interval, "startTime": cur, "limit": PAGE})
        if not chunk:
            break
        for r in chunk:
            ts = int(r[0])
            if ts >= int(start_ms) and ts + step_ms <= int(now_ms):
                rows[ts] = (ts, float(r[1]), float(r[2]), float(r[3]), float(r[4]))
        last = int(chunk[-1][0])
        if len(chunk) < PAGE or last + step_ms > int(now_ms):
            break
        cur = last + step_ms
    out = [rows[k] for k in sorted(rows)]
    return {k: np.array([r[i] for r in out], dtype=np.int64 if k == "t" else float) for i, k in enumerate(("t", "o", "h", "l", "c"))}


def _store_path(sym):
    return os.path.join(STORE_DIR, f"breakout_{sym}_5m.npz")


def _read_store(sym):
    try:
        with np.load(_store_path(sym)) as z:
            d = {k: np.asarray(z[k]) for k in ("t", "o", "h", "l", "c")}
        t = d["t"].astype(np.int64)
        if len(t) and int(t[0]) == T0_MS and not np.any(np.diff(t) <= 0) and not np.any((t - T0_MS) % BAR_MS):
            d["t"] = t
            return d
    except (OSError, ValueError, KeyError):
        pass
    return None


def _write_store(sym, d):
    try:
        os.makedirs(STORE_DIR, exist_ok=True)
        tmp = _store_path(sym) + ".tmp.npz"
        np.savez_compressed(tmp, **{k: d[k] for k in ("t", "o", "h", "l", "c")})
        os.replace(tmp, _store_path(sym))
    except OSError:
        log.exc("breakout store")


def load_m5(sym, now_ms, get=None):
    """کندل‌های ۵ دقیقهٔ بسته‌شده از T0؛ فقط دنبالهٔ تازه از شبکه گرفته و به انبار افزوده می‌شود."""
    with _lock:
        cur = _m5.get(sym)
    if cur is None:
        cur = _read_store(sym)
        _saved[sym] = int(cur["t"][-1]) if cur is not None else None
    start = int(cur["t"][-1]) + BAR_MS if cur is not None else T0_MS
    if start + BAR_MS <= int(now_ms):
        new = fetch_range(sym, "5m", start, now_ms, BAR_MS, get)
        if len(new["t"]):
            if cur is None and int(new["t"][0]) != T0_MS:
                raise RuntimeError(f"کندلِ ۵ دقیقهٔ {sym} از آغازِ پنجره نیامد")
            cur = new if cur is None else {k: np.concatenate([cur[k], new[k]]) for k in cur}
            if _saved.get(sym) is None or int(cur["t"][-1]) - _saved[sym] >= PERSIST_MS:
                _write_store(sym, cur)
                _saved[sym] = int(cur["t"][-1])
    if cur is None:
        raise RuntimeError(f"کندلِ ۵ دقیقهٔ {sym} دریافت نشد")
    with _lock:
        _m5[sym] = cur
    return cur


def load_daily(sym, now_ms, get=None):
    """کندل‌های روزانهٔ بسته‌شده از ۴۰ روز پیش از T0 (سطح‌های نخستین روزها)؛ هر روز یک‌بار گرفته می‌شود."""
    day = int(now_ms) // DAY_MS
    with _lock:
        hit = _daily.get(sym)
    if hit and hit[0] == day:
        return hit[1]
    d = fetch_range(sym, "1d", T0_MS - 40 * DAY_MS, now_ms, DAY_MS, get)
    if not len(d["t"]):
        raise RuntimeError(f"کندلِ روزانهٔ {sym} دریافت نشد")
    with _lock:
        _daily[sym] = (day, d)
    return d


def market_loader(sym, now_ms):
    return load_m5(sym, now_ms), load_daily(sym, now_ms)


# ───────────────────────── حکم، تازگی، کش ─────────────────────────
def read_judgements(path=None):
    return s3.read_judgements(path or JUDGEMENT_PATH)


def due_look(judgements, now_ms):
    done = {j["look"]: j for j in judgements}
    for look in LOOKS:
        j = done.get(look["name"])
        if j is None:
            return look if int(now_ms) >= look["due_ms"] else None
        if j.get("result") != "continue":
            return None
    return None


def record_judgement(cells, now_ms, path=None):
    """اگر موعدِ نگاهی رسیده، حکمش را یک‌بار و برای همیشه می‌نویسد."""
    path = path or JUDGEMENT_PATH
    look = due_look(read_judgements(path), now_ms)
    if look is None:
        return None
    row = dict(judge(look, [x for c in cells for x in c["trades"]]), at=round(int(now_ms) / 1000, 3), prereg=PREREG, venue=VENUE)
    with _lock:
        if any(j["look"] == look["name"] for j in read_judgements(path)):
            return None
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return row


def expected_last(now_ms):
    """بازِ آخرین کندلِ ۵ دقیقهٔ بسته‌شده از روی ساعت."""
    return (int(now_ms) // BAR_MS) * BAR_MS - BAR_MS


def last_bar(snap):
    ts = [int((c.get("bars") or {}).get("last_t") or 0) for c in (snap.get("coins") or {}).values()]
    return min(ts) if ts else 0


def is_current(snap, now_ms):
    """کارنامه کامل است و آخرین کندلِ ۵ دقیقهٔ بستهٔ هر ارز را دارد."""
    return (isinstance(snap, dict) and snap.get("version") == VERSION and bool(snap.get("complete"))
            and len(snap.get("coins") or {}) == len(SYMBOLS) and last_bar(snap) >= expected_last(now_ms))


def _persist(snap):
    try:
        os.makedirs(os.path.dirname(SNAPSHOT_PATH), exist_ok=True)
        tmp = SNAPSHOT_PATH + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(snap, f, ensure_ascii=False)
        os.replace(tmp, SNAPSHOT_PATH)
    except OSError:
        log.exc("breakout persist")


def _load_persisted():
    try:
        with open(SNAPSHOT_PATH, "r", encoding="utf-8") as f:
            snap = json.load(f)
        return snap if isinstance(snap, dict) and snap.get("version") == VERSION else None
    except (OSError, ValueError):
        return None


def snapshot(force=False, loader=None, now=None):
    """کارنامهٔ جاری؛ فقط وقتی کندلِ ۵ دقیقهٔ تازه‌ای بسته شده (یا ``force``) از نو ساخته می‌شود. ساختِ ناموفق یا ناقص
    آخرین کارنامهٔ کامل را با ``stale`` برمی‌گرداند."""
    now = time.time() if now is None else now
    now_ms = int(now * 1000)
    with _lock:
        snap, tried = _cache["snap"], _cache["tried"]
    if snap is None:
        snap = _load_persisted()
    if not force and snap is not None and (is_current(snap, now_ms) or abs(now - tried) < RETRY_SEC):
        with _lock:
            _cache["snap"] = snap
        return snap
    with _build_lock:
        with _lock:
            again, tried = _cache["snap"], _cache["tried"]
        if not force and again is not None and (is_current(again, now_ms) or abs(now - tried) < RETRY_SEC):
            return again
        with _lock:
            _cache["tried"] = now
        try:
            fresh = build(loader or market_loader, now_ms, judgements=read_judgements(), keep_cells=True)
            cells = fresh.pop("_cells")
            if fresh["complete"] and record_judgement(cells, now_ms) is not None:
                fresh = assemble(cells, now_ms, judgements=read_judgements())
                fresh["complete"] = True
        except Exception as e:  # noqa: BLE001 — کارنامهٔ قبلی می‌ماند
            log.exc("breakout build")
            if snap is None:
                raise
            return dict(snap, stale=True, build_error=str(e) or type(e).__name__)
        if not fresh["complete"] and snap is not None and snap.get("complete"):
            return dict(snap, stale=True, build_error="؛ ".join(f"{k}: {v}" for k, v in fresh["errors"].items()))
        with _lock:
            _cache["snap"] = fresh
        _persist(fresh)
        return fresh


def view(force=False, loader=None, now=None):
    """خروجیِ ``GET /api/breakout``. ``actionable`` فقط وقتی درست است که کارنامه کامل باشد و از آخرین کندلِ بسته بیش از
    ``FRESH_SEC`` عقب نباشد؛ وگرنه صفحه هیچ سطح یا معامله‌ای را به‌عنوانِ پیشنهاد نشان نمی‌دهد."""
    now = time.time() if now is None else now
    snap = dict(snapshot(force=force, loader=loader, now=now))
    lag = now - (last_bar(snap) + BAR_MS) / 1000.0
    snap["age_sec"] = round(now - float(snap.get("built_at") or 0), 1)
    snap["lag_sec"] = round(lag, 1)
    snap["current"] = bool(is_current(snap, int(now * 1000)))
    snap["actionable"] = bool(snap.get("complete") and lag <= FRESH_SEC)
    snap["now_ms"] = int(now * 1000)
    return snap
