# -*- coding: utf-8 -*-
"""پیش از هر نتیجه: شبیه‌ساز روی مسیرِ ساختگی درست است، آینده را نمی‌بیند، و ورودِ تصادفی حدودِ منفیِ کارمزد می‌دهد."""
import sys, numpy as np
sys.path.insert(0, sys.argv[1]); import dtlib as L
NPZ = sys.argv[2]
# 1) مسیرِ ساختگی
N = 40
X = dict(N=N, o=np.full(N, 100.0), h=np.full(N, 100.5), l=np.full(N, 99.5), c=np.full(N, 100.0))
X["h"][5] = 103.0                      # هدفِ لانگ در کندل ۵
X["l"][8] = 96.0; X["o"][8] = 97.0     # شکاف زیرِ حدضرر در کندل ۸
g = np.array([0, 0, 6, 0, 3]); side = np.array([1, -1, 1, 1, 1]); entry = np.full(5, 100.0)
stop = np.array([98.0, 102.0, 98.0, 98.0, 98.0]); tp = np.array([102.0, 98.0, 102.0, np.inf, np.inf]); gx = np.array([20, 20, 20, 4, 6])
px, xi, kind = L.simulate(X, g, side, entry, stop, tp, gx, False)
assert list(kind) == ["t", "s", "s", "x", "x"], kind
assert list(px) == [102.0, 102.0, 97.0, 100.0, 100.0], px             # شورت در کندل ۵ حدضرر می‌خورد؛ لانگِ سوم با شکاف 97
assert list(xi) == [5, 5, 8, 4, 6], xi
X2 = dict(X); X2["h"] = X["h"].copy(); X2["l"] = X["l"].copy(); X2["h"][2] = 103.0; X2["l"][2] = 97.0       # هر دو در یک کندل → حدضرر
px, xi, kind = L.simulate(X2, np.array([0]), np.array([1]), np.array([100.0]), np.array([98.0]), np.array([102.0]), np.array([20]), False)
assert (kind[0], px[0], xi[0]) == ("s", 98.0, 2)
assert list(L.no_overlap(np.array([0, 3, 10, 9]), np.array([5, 8, 12, 9]))) == [True, False, True, True]
print("synthetic path: ok")
# 2) داده: سطح‌ها فقط از گذشته
XS = [L.load(NPZ, s) for s in L.SYMS]
X = XS[0]
d = 500
assert abs(X["atr"][d] - np.mean([max(X["dH"][k] - X["dL"][k], abs(X["dH"][k] - X["dC"][k-1]), abs(X["dL"][k] - X["dC"][k-1])) for k in range(d-14, d)])) < 1e-9
assert X["trend"][d] == np.sign(X["dC"][d-1] - X["dC"][d-29])
E = L.gen_channel(X, 20); i = int(np.flatnonzero(E["d"] >= d)[0]); dd = E["d"][i]
assert E["hi"][i] == X["dH"][dd-20:dd].max() and E["lo"][i] == X["dL"][dd-20:dd].min()
j = E["j"][i]
if E["side"][i] > 0:
    assert X["h2"][dd, j] >= E["hi"][i] and (X["h2"][dd, :j] < E["hi"][i]).all() and (X["l2"][dd, :j] > E["lo"][i]).all()
else:
    assert X["l2"][dd, j] <= E["lo"][i] and (X["l2"][dd, :j] > E["lo"][i]).all() and (X["h2"][dd, :j] < E["hi"][i]).all()
# آینده‌نگری: دادهٔ پس از روزِ 700 را خراب می‌کنیم؛ معامله‌هایی که تا روزِ 690 بسته شده‌اند نباید عوض شوند
V = L.variants()
assert len(V) == 206 and len({v["id"] for v in V}) == 206, len(V)
import copy
rng = np.random.default_rng(1)
Xb = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in np.load(NPZ + "/BTCUSDT_5m.npz").items()}
cut = 700 * L.BARS
for k in ("o", "h", "l", "c"):
    Xb[k][cut:] = Xb[k][cut:] * rng.uniform(0.5, 1.5, size=len(Xb[k]) - cut)
import tempfile, os
tmp = tempfile.mkdtemp(); np.savez(os.path.join(tmp, "BTCUSDT_5m.npz"), **Xb)
Xc = L.load(tmp, "BTCUSDT")
bad = 0
for v in V:
    a = L.run_variant(X, L.entries(X, v["gen"]), v["stop_mode"], v["f"], v["target"], v["exit_days"], v["trend"], rv_min=v.get("rv_min"), hold_bars=v.get("hold_bars"), d_lo=L.D_FIRST, d_hi=690)
    L._GEN.clear()
    b = L.run_variant(Xc, L.entries(Xc, v["gen"]), v["stop_mode"], v["f"], v["target"], v["exit_days"], v["trend"], rv_min=v.get("rv_min"), hold_bars=v.get("hold_bars"), d_lo=L.D_FIRST, d_hi=690)
    L._GEN.clear()
    ma = (a["g"] + a["hold"]) < cut - L.BARS; mb = (b["g"] + b["hold"]) < cut - L.BARS
    if not (ma.sum() == mb.sum() and np.array_equal(a["g"][ma], b["g"][mb]) and np.allclose(a["R"][ma], b["R"][mb])):
        bad += 1; print("LOOKAHEAD?", v["id"], ma.sum(), mb.sum())
print("no-lookahead over all 206 variants:", "ok" if bad == 0 else f"{bad} FAILED")
# 3) ورودِ تصادفی: خالص ≈ منفیِ کارمزد
tot = []
for X in XS:
    D = X["D"]; ar = np.arange(L.D_FIRST, L.D_2024)
    for seed in range(4):
        r = np.random.default_rng(100 + seed)
        E = dict(d=ar, j=r.integers(0, 200, size=len(ar)), side=r.choice([-1, 1], size=len(ar)), in_bar=False)
        E["entry"] = X["o2"][E["d"], E["j"]]
        for tg in (None, 2.0):
            T = L.run_variant(X, E, "atr", 0.5, tg, 0, "off")
            tot.append((T["gross"].mean(), T["net"].mean(), T["R"].mean(), T["risk"].mean(), len(T["R"])))
a = np.array(tot)
print(f"random entries (n={int(a[:,4].sum())}): gross {a[:,0].mean():+.4f}% | net {a[:,1].mean():+.4f}% | mean R {a[:,2].mean():+.4f} | stop distance {a[:,3].mean():.2f}% | cost/stop = {L.COST/a[:,3].mean():.3f}R")
