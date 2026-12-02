# -*- coding: utf-8 -*-
"""جزئیاتِ قاعدهٔ A (شکستِ ۲۰ روزه هم‌جهت با روند، حدضرر ۰٫۵ATR، خروج پایانِ روزِ سوم) و B (خروج پایانِ همان روز):
فاندینگِ واقعی، توزیعِ نتیجه، و شبیه‌سازیِ حساب. اکتشافی است؛ آزمونِ اصلی همان validate.py بود."""
import sys, json, numpy as np, datetime as dt
sys.path.insert(0, sys.argv[1]); import dtlib as L
NPZ = sys.argv[2]
T0 = int(dt.datetime(2021, 1, 1, tzinfo=dt.timezone.utc).timestamp() * 1000)
V = {v["id"]: v for v in L.variants()}
A = V["F2|ch=20|f=0.5|tp=None|exit=D3|trend=with"]; B = V["F2|ch=20|f=0.5|tp=None|exit=D0|trend=with"]
XS = [L.load(NPZ, s) for s in L.SYMS]
FUND = [np.load(f"{NPZ}/{s}_fund.npz") for s in L.SYMS]
def with_funding(T):
    t_in = T0 + T["g"] * 300000; t_out = T0 + (T["g"] + T["hold"]) * 300000
    f = np.zeros(len(T["R"]))
    for i in range(len(L.SYMS)):
        m = T["coin"] == i
        ft, fr = FUND[i]["t"], FUND[i]["rate"]
        cs = np.concatenate([[0.0], np.cumsum(fr)])
        a = np.searchsorted(ft, t_in[m], side="right"); b = np.searchsorted(ft, t_out[m], side="right")
        f[m] = (cs[b] - cs[a]) * 100.0 * T["side"][m]            # لانگ نرخِ مثبت را می‌پردازد
    T = dict(T); T["fund"] = f; T["net_f"] = T["net"] - f; T["R_f"] = T["net_f"] / T["risk"]
    return T
def wk(T): return (T["d"] + 4) // 7
def block(name, v, lo, hi):
    T = with_funding(L.run(XS, v, d_lo=lo, d_hi=hi))
    R, Rf, net = T["R"], T["R_f"], T["net_f"]
    win = net > 0
    yrs = (hi - lo) / 365.25
    print(f"--- {name}: n={len(R)} ({len(R)/yrs/12:.1f} per month over five coins)")
    print(f"    mean R: before funding {R.mean():+.3f} (t_wk {L.tstat(R, wk(T)):+.2f}) | after funding {Rf.mean():+.3f} (t_wk {L.tstat(Rf, wk(T)):+.2f}) | funding per trade {T['fund'].mean():+.3f}% (long {T['fund'][T['side']>0].mean():+.3f}%, short {T['fund'][T['side']<0].mean():+.3f}%)")
    print(f"    outcome: stop {np.mean(T['kind']=='s')*100:.0f}% | time exit {np.mean(T['kind']=='x')*100:.0f}% | winners {win.mean()*100:.0f}% | mean winner {net[win].mean():+.2f}% | mean loser {net[~win].mean():+.2f}% | stop distance {T['risk'].mean():.2f}% | hold {T['hold'].mean()*5/60:.0f}h (winners {T['hold'][win].mean()*5/60:.0f}h)")
    print("    share of trades with net move >= : " + " | ".join(f"+{x}%: {np.mean(net >= x)*100:.1f}%" for x in (2.5, 5, 10, 20)) + f" | best {net.max():+.1f}% | in R: >=2R {np.mean(Rf>=2)*100:.1f}%, >=5R {np.mean(Rf>=5)*100:.1f}%, >=10R {np.mean(Rf>=10)*100:.1f}%")
    by = {L.SYMS[i][:-4]: round(float(Rf[T['coin']==i].mean()), 2) for i in range(5)}
    yr = L.year_of(T["d"]); print("    after funding by coin:", by, "| by year:", {int(y): round(float(Rf[yr==y].mean()), 2) for y in np.unique(yr)}, f"| long {Rf[T['side']>0].mean():+.3f} short {Rf[T['side']<0].mean():+.3f}")
    # حساب: ریسکِ ثابتِ r از موجودی در هر معامله؛ ترتیبِ خروج
    order = np.argsort(T["g"] + T["hold"], kind="stable")
    cum = np.cumsum(Rf[order]); dd_R = float((np.maximum.accumulate(np.concatenate([[0], cum])) - np.concatenate([[0], cum])).max())
    streak = 0; worst = 0
    for x in Rf[order]:
        streak = streak + 1 if x <= 0 else 0; worst = max(worst, streak)
    line = f"    account: worst run of losers {worst} | deepest drawdown {dd_R:.1f}R | "
    for r in (0.01, 0.02):
        eq = np.cumprod(1 + r * Rf[order]); peak = np.maximum.accumulate(np.concatenate([[1.0], eq])); mdd = float(((peak - np.concatenate([[1.0], eq])) / peak).max())
        day = (T["g"] + T["hold"])[order] // L.BARS
        pnl_day = np.bincount(day - day.min(), weights=r * Rf[order] * 100)            # تقریب: درصدِ حساب در روزِ خروج
        month = np.array([(L.DAY0 + dt.timedelta(days=int(x))).strftime("%Y-%m") for x in day]); ms = {}
        for mth, x in zip(month, r * Rf[order] * 100): ms[mth] = ms.get(mth, 0.0) + x
        mv = np.array(list(ms.values())); nm = round(yrs * 12)
        line += f"risk {r*100:.0f}%: x{eq[-1]:.2f} in {yrs:.1f}y ({(eq[-1]**(1/yrs)-1)*100:+.0f}%/yr), max drawdown {mdd*100:.0f}%, months up {int((mv>0).sum())}/{nm}, worst month {mv.min():+.0f}%, days >=+5% of account: {int((pnl_day>=5).sum())}, days <=-5%: {int((pnl_day<=-5).sum())} | "
    print(line)
    return T
for name, v in (("A (hold to end of day+3)", A), ("B (exit end of entry day)", B)):
    print("=========", name)
    block("2021-2023 discovery", v, L.D_FIRST, L.D_2024)
    block("2024-2025 validation", v, L.D_2024, L.D_2026 - 3)
    block("2021-2025 all", v, L.D_FIRST, L.D_2026 - 3)
