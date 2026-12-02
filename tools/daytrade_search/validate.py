# -*- coding: utf-8 -*-
"""مرحلهٔ تأیید: فقط گونه‌هایی که از قاعدهٔ کشف گذشتند، یک بار، روی ورودهای 2024-01-01 .. 2025-12-28."""
import sys, json, numpy as np
sys.path.insert(0, sys.argv[1]); import dtlib as L
NPZ, DISC, OUT = sys.argv[2], sys.argv[3], sys.argv[4]
disc = json.load(open(DISC))
ok = sorted([s for s in disc if s["n"] >= 150 and s["t_week"] >= 2.5 and s["coins_pos"] >= 4 and s["years_pos"] >= 2], key=lambda x: -x["t_week"])[:5]
ids = [s["id"] for s in ok]
XS = [L.load(NPZ, s) for s in L.SYMS]
V = {v["id"]: v for v in L.variants()}
out = []
print(f"{'id':46s} {'n':>4s} {'meanR':>7s} {'win%':>5s} {'net%':>6s} {'stop%':>5s} {'t_wk':>5s} {'t_day':>5s}  verdict | by year | by coin | long/short | meanR at cost 0.20 / 0.30")
for i in ids:
    T = L.run(XS, V[i], d_lo=L.D_2024, d_hi=L.D_2026 - 3)
    s = L.summarize(T); s["id"] = i
    s["cost20"] = float(L.run(XS, V[i], d_lo=L.D_2024, d_hi=L.D_2026 - 3, cost=0.20)["R"].mean())
    s["cost30"] = float(L.run(XS, V[i], d_lo=L.D_2024, d_hi=L.D_2026 - 3, cost=0.30)["R"].mean())
    s["pass"] = bool(s["t_week"] >= 2.33)
    out.append(s)
    print(f"{i:46s} {s['n']:4d} {s['meanR']:+7.3f} {s['win']:5.1f} {s['net']:+6.2f} {s['risk']:5.2f} {s['t_week']:+5.2f} {s['t_day']:+5.2f}  {'PASS' if s['pass'] else 'fail'} | "
          f"{ {k: round(v,3) for k,v in s['by_year'].items()} } | {[round(x,3) for x in s['by_coin']]} | {round(s['longR'],3)}/{round(s['shortR'],3)} (long n={s['long_n']}) | {s['cost20']:+.3f} / {s['cost30']:+.3f}")
json.dump(out, open(OUT, "w"), indent=0)
