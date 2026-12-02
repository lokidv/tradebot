# -*- coding: utf-8 -*-
"""مرحلهٔ کشف: هر ۲۰۶ گونه فقط روی ورودهای 2021-01-30 .. 2023-12-31."""
import sys, json, time, numpy as np
sys.path.insert(0, sys.argv[1]); import dtlib as L
NPZ, OUT = sys.argv[2], sys.argv[3]
XS = [L.load(NPZ, s) for s in L.SYMS]
t0 = time.time(); res = []
for v in L.variants():
    T = L.run(XS, v, d_lo=L.D_FIRST, d_hi=L.D_2024)
    s = L.summarize(T); s.update(id=v["id"], fam=v["fam"], grp=v["grp"])
    res.append(s)
json.dump(res, open(OUT, "w"), ensure_ascii=False, indent=0)
print(f"{len(res)} variants in {time.time()-t0:.0f}s")
fams = {}
for s in res:
    fams.setdefault(s["fam"], []).append(s)
print("\nfamily   variants  median meanR   best meanR   share>0   median n   median win%   median stop%")
for f, xs in fams.items():
    m = np.array([x["meanR"] for x in xs])
    print(f"{f:8s} {len(xs):6d}   {np.median(m):+10.3f}   {m.max():+9.3f}   {np.mean(m>0)*100:6.0f}%   {int(np.median([x['n'] for x in xs])):7d}   {np.median([x['win'] for x in xs]):9.1f}   {np.median([x['risk'] for x in xs]):9.2f}")
print("\ntop 25 by week-clustered t (discovery):")
print(f"{'id':52s} {'n':>5s} {'meanR':>7s} {'win%':>5s} {'net%':>6s} {'gross%':>6s} {'stop%':>5s} {'hold_h':>6s} {'t_wk':>5s} {'coins+':>6s} {'yrs+':>4s}  long/short R")
for s in sorted(res, key=lambda x: -x["t_week"])[:25]:
    print(f"{s['id']:52s} {s['n']:5d} {s['meanR']:+7.3f} {s['win']:5.1f} {s['net']:+6.2f} {s['gross']:+6.2f} {s['risk']:5.2f} {s['hold_h']:6.1f} {s['t_week']:+5.2f} {s['coins_pos']:6d} {s['years_pos']:4d}  {s['longR'] if s['longR'] is None else round(s['longR'],3)}/{s['shortR'] if s['shortR'] is None else round(s['shortR'],3)}")
print("\nbottom 5:")
for s in sorted(res, key=lambda x: x["t_week"])[:5]:
    print(f"{s['id']:52s} {s['n']:5d} {s['meanR']:+7.3f} {s['win']:5.1f} t={s['t_week']:+5.2f}")
ok = [s for s in res if s["n"] >= 150 and s["t_week"] >= 2.5 and s["coins_pos"] >= 4 and s["years_pos"] >= 2]
print(f"\npass the discovery rule (n>=150, t_week>=2.5, coins+>=4, years+>=2): {len(ok)} of {len(res)}")
best = {}
for s in sorted(ok, key=lambda x: -x["t_week"]):
    best.setdefault(s["grp"], s)
sel = sorted(best.values(), key=lambda x: -x["t_week"])[:5]
for s in sel:
    print("  SELECTED:", s["id"], f"n={s['n']} meanR={s['meanR']:+.3f} t_week={s['t_week']:.2f} by_year={ {k: round(v,3) for k,v in s['by_year'].items()} } by_coin={[round(x,3) for x in s['by_coin']]}")
json.dump([s["id"] for s in sel], open(OUT.replace(".json", "_selected.json"), "w"))
ts = np.array([s["t_week"] for s in res])
print(f"\ndistribution of t over the 206: mean {ts.mean():+.2f}, sd {ts.std():.2f}, share t>2 {np.mean(ts>2)*100:.0f}%, share t<-2 {np.mean(ts<-2)*100:.0f}%")
