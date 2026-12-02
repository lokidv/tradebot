# -*- coding: utf-8 -*-
"""کارنامهٔ رو-به-جلوی «شکستِ روند» (bot/breakout.py؛ پیش‌ثبت: bot/data/research/prereg_breakout_v1.json).

همان مسیری که سرور می‌سازد: بازپخشِ قطعی روی کندل‌های بسته‌شدهٔ اسپاتِ بایننس از ۲۰۲۶-۰۹-۰۱ (سطح‌ها از کندلِ روزانه،
مسیر از کندلِ ۵ دقیقه). این ابزار همان را با همهٔ معامله‌ها و با فاندینگِ تسویه‌شدهٔ کوکوین (فقط گزارشی) می‌نویسد:

  research/breakout_forward_<UTC>.json

اجرا:
  python tools/breakout_forward.py              # گزارشِ کامل
  python tools/breakout_forward.py --no-write   # فقط چاپ
"""
import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "bot"))

import breakout as B  # noqa: E402
import paths  # noqa: E402
import signal_v3 as s3  # noqa: E402

for _s in (sys.stdout, sys.stderr):          # کنسولِ ویندوز (cp1252) متنِ فارسی را نمی‌پذیرد
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass


def _utc(ms):
    return time.strftime("%Y-%m-%d %H:%M", time.gmtime(int(ms) / 1000))


def _f(x, d=3):
    return "—" if x is None else f"{x:+.{d}f}"


def funding(trades, now_ms):
    """فاندینگِ تسویه‌شدهٔ کوکوین بینِ ورود و خروجِ هر معامله (لانگ نرخِ مثبت را می‌پردازد). ``None`` اگر نیاید."""
    import market
    out = {}
    try:
        for sym in B.SYMBOLS:
            rows = market.kucoin_funding_pages(market.kucoin_contract(sym), B.T0_MS, now_ms)
            out[sym] = rows
    except Exception as e:  # noqa: BLE001 — فقط گزارشی
        return None, str(e) or type(e).__name__
    adj = []
    for x in trades:
        s = 1 if x["side"] == "long" else -1
        f = sum(r for tp, r in out[x["sym"]] if x["t"] < tp <= x["exit_t"]) * 100.0 * s
        adj.append(dict(x, funding_pct=round(f, 4), net_r=x["net_r"] - f / x["risk_pct"]))
    return adj, None


def line(tag, st):
    return (f"{tag:26s} n={st['n']:3d} mean={_f(st['mean'])} CI[{_f(st['ci_lo'])},{_f(st['ci_hi'])}] win={st['win_pct']}٪ total={st['total_r']:+.1f}R "
            f"| long {st['long_n']}/{_f(st['long_mean'])} short {st['short_n']}/{_f(st['short_mean'])}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-write", action="store_true")
    args = ap.parse_args()
    B.check_prereg()
    now_ms = int(time.time() * 1000)
    snap = B.build(B.market_loader, now_ms, judgements=B.read_judgements(), keep_cells=True)
    cells = snap.pop("_cells")
    trades = sorted((x for c in cells for x in c["trades"]), key=lambda x: (x["t"], B.SYMBOLS.index(x["sym"])))
    rec, bk = snap["record"], snap["brake"]
    print(f"از {_utc(B.T0_MS)} تا {_utc(now_ms)} — {snap['venue']}، هزینه {snap['cost_pct']}٪، کامل: {snap['complete']}، خطا: {snap['errors'] or 'ندارد'}")
    print(line("همهٔ matured از T0", rec["all"]))
    print(line("نگاهِ اول (تا ۲۰۲۶-۱۲-۰۲)", rec["first_look"]))
    print(line("داوری‌شونده (از ۲۰۲۶-۱۲-۰۳)", rec["judged"]))
    print(f"خروج‌ها: حدضرر {rec['outcomes']['stop']}، زمانی {rec['outcomes']['time']} | بسته‌شده و هنوز نشمرده: {rec['pending']} | "
          f"هزینهٔ ۰٫۲۰٪: {_f(rec['cost20']['mean'])}، ۰٫۳۰٪: {_f(rec['cost30']['mean'])}")
    for sym in B.SYMBOLS:
        print("  " + line(sym, rec["by_coin"][sym]))
    mt = B.matured(trades)
    adj, err = funding(mt, now_ms)
    fund = None
    if adj is not None:
        fund = {"all": s3.stats(adj), "first_look": s3.stats([x for x in adj if not x["judged"]]),
                "mean_funding_pct": round(sum(x["funding_pct"] for x in adj) / len(adj), 4) if adj else None}
        print(f"پس از فاندینگِ کوکوین (گزارشی): mean={_f(fund['all']['mean'])}، فاندینگِ هر معامله {_f(fund['mean_funding_pct'])}٪")
    else:
        print("فاندینگِ کوکوین نیامد:", err)
    print(f"ترمز: {'خاموش ' + str(bk['code']) if bk['muted'] else 'باز'} | میانگینِ ۶۰ تای آخر: {_f(bk['recent_mean'])} | افت از اوج: {bk['drawdown_r']}R از {bk['drawdown_limit']}R")
    print("وضعیتِ امروز:")
    for sym in B.SYMBOLS:
        v = (snap["coins"].get(sym) or {}).get("view") or {}
        if v.get("state") == "armed":
            print(f"  {sym}: {v['side_fa']} اگر به {v['trigger']:g} برسد | حدضرر {v['sl']:g} ({v['risk_pct']:.2f}٪) | فاصله تا ماشه {v['dist_pct']:.2f}٪ | آخرین {v['last']:g} | حرکتِ ۲۸ روزه {v['mom_pct']}٪")
        elif v.get("state") == "in_trade":
            print(f"  {sym}: معاملهٔ باز {v['side_fa']} از {_utc(v['entry_t'])} | ورود {v['entry']:g} حدضرر {v['sl']:g} | تا این لحظه {_f(v['unrealized_r'], 2)}R | خروجِ زمانی {_utc(v['time_stop_t'])}")
        else:
            print(f"  {sym}: {v.get('state_fa')} ({v.get('why')})")
    rows = [dict(B._compact(x), utc=_utc(x["t"]), exit_utc=_utc(x["exit_t"]), trigger=x["trigger"], atr=x["atr"],
                 mom_pct=round(x["mom_pct"], 2) if x["mom_pct"] is not None else None) for x in trades]
    rep = dict(snap, run_utc=_utc(now_ms), trades=rows, funding=fund,
               note="بازپخش از T0؛ پنجرهٔ T0 تا ۲۰۲۶-۱۲-۰۲ «نگاهِ اول» است و داوری نمی‌شود (prereg_breakout_v1.json).")
    if not args.no_write:
        name = "breakout_forward_" + time.strftime("%Y%m%d_%H%M%S", time.gmtime(now_ms / 1000)) + ".json"
        path = paths.data("research", name)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(rep, f, ensure_ascii=False, indent=1)
        print("نوشته شد:", path)
    return 0 if snap["complete"] else 1


if __name__ == "__main__":
    sys.exit(main())
