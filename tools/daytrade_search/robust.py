# -*- coding: utf-8 -*-
"""پس از تأیید (اکتشافی، نه آزمونِ اصلی): همان دو گونهٔ برتر روی ۱۰ ارزِ دیگر، با لغزشِ ورود، ورودِ دیرتر، و سهمِ دُم."""
import sys, json, numpy as np
sys.path.insert(0, sys.argv[1]); import dtlib as L
NPZ, NPZ2 = sys.argv[2], sys.argv[3]
OTHERS = "XRPUSDT,ADAUSDT,DOGEUSDT,LTCUSDT,LINKUSDT,DOTUSDT,BCHUSDT,AVAXUSDT,ATOMUSDT,ETCUSDT".split(",")
V = {v["id"]: v for v in L.variants()}
A = V["F2|ch=20|f=0.5|tp=None|exit=D3|trend=with"]; B = V["F2|ch=20|f=0.5|tp=None|exit=D0|trend=with"]
XS = [L.load(NPZ, s) for s in L.SYMS]; YS = [L.load(NPZ2, s) for s in OTHERS]
PER = {"2021-23": (L.D_FIRST, L.D_2024), "2024-25": (L.D_2024, L.D_2026 - 3), "all": (L.D_FIRST, L.D_2026 - 3)}
def line(tag, T):
    s = L.summarize(T)
    R = np.sort(T["R"])[::-1]; k1 = max(1, len(R)//100); k5 = max(1, len(R)//20)
    return (f"{tag:34s} n={s['n']:5d} meanR={s['meanR']:+.3f} median={np.median(T['R']):+.2f} win={s['win']:4.1f}% net={s['net']:+.2f}% stop={s['risk']:.2f}% t_wk={s['t_week']:+.2f} "
            f"coins+={s['coins_pos']}/{len(s['by_coin'])} | long {s['longR']:+.3f} (n={s['long_n']}) short {s['shortR']:+.3f} | without top1%: {R[k1:].mean():+.3f}, without top5%: {R[k5:].mean():+.3f}")
for name, v in (("A = exit end of day+3", A), ("B = exit end of entry day", B)):
    print("=== " + name)
    for per, (lo, hi) in PER.items():
        print(line(f"five coins {per}", L.run(XS, v, d_lo=lo, d_hi=hi)))
    for per, (lo, hi) in PER.items():
        T = L.run(YS, v, d_lo=lo, d_hi=hi)
        print(line(f"TEN OTHER coins {per}", T))
        if per != "all":
            s = L.summarize(T); print("      by coin:", {o[:-4]: round(x, 2) for o, x in zip(OTHERS, s["by_coin"])}, "| by year:", {k: round(x, 2) for k, x in s["by_year"].items()})
    for c in (0.20, 0.30, 0.40):
        print(f"   five coins, cost {c:.2f}%: 2021-23 {L.run(XS, v, d_hi=L.D_2024, cost=c)['R'].mean():+.3f} | 2024-25 {L.run(XS, v, d_lo=L.D_2024, d_hi=L.D_2026-3, cost=c)['R'].mean():+.3f} | others 2024-25 {L.run(YS, v, d_lo=L.D_2024, d_hi=L.D_2026-3, cost=c)['R'].mean():+.3f}")
    # ورودِ دیرتر: بازِ کندلِ بعد از کندلِ شکست
    def late(Xs, lo, hi):
        parts = []
        for X in Xs:
            E = dict(L.entries(X, v["gen"]))
            g = E["d"] * L.BARS + E["j"] + 1
            ok = g < X["N"] - 4 * L.BARS
            E2 = {k: (val[ok] if isinstance(val, np.ndarray) else val) for k, val in E.items()}
            E2["j"] = E2["j"] + 1; E2["entry"] = X["o"][g[ok]]; E2["in_bar"] = False
            parts.append(L.run_variant(X, E2, v["stop_mode"], v["f"], v["target"], v["exit_days"], v["trend"], d_lo=lo, d_hi=hi))
        return L.cat(parts)
    for per, (lo, hi) in list(PER.items())[:2]:
        print(line(f"  late entry, five coins {per}", late(XS, lo, hi)))
        print(line(f"  late entry, ten others {per}", late(YS, lo, hi)))
    # همان قاعده بدونِ فیلترِ روند
    v2 = dict(v, trend="off")
    for per, (lo, hi) in list(PER.items())[:2]:
        print(line(f"  no trend filter, five {per}", L.run(XS, v2, d_lo=lo, d_hi=hi)))
