# -*- coding: utf-8 -*-
"""موتورِ جست‌وجوی معاملهٔ روزانه روی مسیرِ ۵ دقیقه‌ای. همهٔ سطح‌ها فقط از کندل‌های بسته‌شدهٔ قبلی ساخته می‌شوند."""
import os, itertools, datetime as dt
import numpy as np

SYMS = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "TRXUSDT"]
BARS = 288
COST = 0.14
MIN_RISK = 0.30
DAY0 = dt.date(2021, 1, 1)
D_FIRST = 29                                    # 2021-01-30: ATR و روندِ ۲۸ روزه آماده‌اند
D_2024 = (dt.date(2024, 1, 1) - DAY0).days
D_2026 = (dt.date(2026, 1, 1) - DAY0).days
BIG = 10**9


def load(npz_dir, sym):
    z = np.load(os.path.join(npz_dir, sym + "_5m.npz"))
    X = {k: np.asarray(z[k], dtype=np.float64) for k in ("o", "h", "l", "c", "v")}
    N = len(X["c"]); D = N // BARS
    X.update(N=N, D=D, sym=sym)
    for k in ("o", "h", "l", "c", "v"):
        X[k + "2"] = X[k][:D * BARS].reshape(D, BARS)
    dO, dH, dL, dC = X["o2"][:, 0], X["h2"].max(1), X["l2"].min(1), X["c2"][:, -1]
    prevC = np.concatenate([[dC[0]], dC[:-1]])
    tr = np.maximum(dH - dL, np.maximum(np.abs(dH - prevC), np.abs(dL - prevC)))
    tr[0] = dH[0] - dL[0]
    cs = np.concatenate([[0.0], np.cumsum(tr)])                 # cs[k] = sum tr[0..k-1]
    atr = np.full(D, np.nan)
    atr[14:] = (cs[14:D] - cs[0:D - 14]) / 14.0                 # روزهای d-14..d-1
    trend = np.zeros(D)
    trend[29:] = np.sign(dC[28:-1] - dC[:-29])                  # dC[d-1] - dC[d-29]
    X.update(dO=dO, dH=dH, dL=dL, dC=dC, atr=atr, trend=trend, atr_pct=atr / prevC * 100.0)
    return X


def simulate(X, g, side, entry, stop, tp, gx, in_bar, chunk=4000):
    """خروجِ هر معامله روی مسیرِ ۵ دقیقه. in_bar: ورود با سفارشِ توقف درونِ همان کندل (کفِ کندل علیهِ معامله شمرده می‌شود)."""
    n = len(g)
    px = np.empty(n); xi = np.empty(n, dtype=np.int64); kind = np.empty(n, dtype="U1")
    if n == 0:
        return px, xi, kind
    N = X["N"]
    for a in range(0, n, chunk):
        s_ = slice(a, a + chunk)
        gg, ee = g[s_], gx[s_]
        H = int((ee - gg).max()) + 1
        rows = gg[:, None] + np.arange(H)[None, :]
        live = rows <= ee[:, None]
        rc = np.minimum(rows, N - 1)
        hi, lo, op = X["h"][rc], X["l"][rc], X["o"][rc]
        lg = (side[s_] > 0)[:, None]
        st, tg = stop[s_][:, None], tp[s_][:, None]
        hs = np.where(lg, lo <= st, hi >= st) & live
        ht = np.where(lg, hi >= tg, lo <= tg) & live
        fs = np.where(hs.any(1), hs.argmax(1), BIG)
        ft = np.where(ht.any(1), ht.argmax(1), BIG)
        k = np.where((fs <= ft) & (fs < BIG), "s", np.where(ft < BIG, "t", "x"))
        m = len(gg); ar = np.arange(m)
        fi = np.where(k == "s", fs, np.where(k == "t", ft, ee - gg))
        o_at = op[ar, np.minimum(fi, H - 1)]
        st1, tg1, lg1 = stop[s_], tp[s_], side[s_] > 0
        gap_px = np.where(lg1, np.minimum(st1, o_at), np.maximum(st1, o_at))       # باز شدن آن‌سوی حدضرر
        p = np.where(k == "s", np.where(fi > 0, gap_px, st1), np.where(k == "t", tg1, X["c"][np.minimum(ee, N - 1)]))
        px[s_], xi[s_], kind[s_] = p, gg + fi, k
    return px, xi, kind


def no_overlap(g, xi):
    """یک معاملهٔ باز برای هر ارز: ورودی که پیش از خروجِ قبلی است حذف می‌شود."""
    keep = np.zeros(len(g), dtype=bool); last = -1
    for i in np.argsort(g, kind="stable"):
        if g[i] > last:
            keep[i] = True; last = xi[i]
    return keep


# ───────────── تولیدِ ورودها (برای هر روز یک ورودِ ممکن) ─────────────
def gen_channel(X, n):
    D = X["D"]; HH = np.full(D, np.nan); LL = np.full(D, np.nan)
    wh = np.lib.stride_tricks.sliding_window_view(X["dH"], n).max(1)     # wh[i] = max dH[i..i+n-1]
    wl = np.lib.stride_tricks.sliding_window_view(X["dL"], n).min(1)
    HH[n:] = wh[:D - n]; LL[n:] = wl[:D - n]
    return _first_break(X, HH, LL, 0)


def _first_break(X, HH, LL, a1, extra=None):
    D = X["D"]; ar = np.arange(D)
    hl = X["h2"][:, a1:] >= HH[:, None]; hs = X["l2"][:, a1:] <= LL[:, None]
    jl = np.where(hl.any(1), hl.argmax(1), 999); js = np.where(hs.any(1), hs.argmax(1), 999)
    ok = (jl != js) & (np.minimum(jl, js) < 999) & (ar >= D_FIRST) & np.isfinite(X["atr"])
    side = np.where(jl < js, 1, -1)
    j = np.minimum(np.minimum(jl, js), BARS - 1 - a1) + a1
    o_at = X["o2"][ar, j]
    entry = np.where(side > 0, np.maximum(HH, o_at), np.minimum(LL, o_at))
    E = dict(d=ar[ok], j=j[ok], side=side[ok], entry=entry[ok], in_bar=True, hi=HH[ok], lo=LL[ok])
    if extra:
        E.update({k: v[ok] for k, v in extra.items()})
    return E


def gen_orb(X, a0, a1):
    RH = X["h2"][:, a0:a1].max(1); RL = X["l2"][:, a0:a1].min(1)
    vol = X["v2"][:, a0:a1].sum(1)
    cs = np.concatenate([[0.0], np.cumsum(vol)])
    base = np.full(X["D"], np.nan); base[14:] = (cs[14:X["D"]] - cs[:X["D"] - 14]) / 14.0
    with np.errstate(divide="ignore", invalid="ignore"):
        rv = np.where(base > 0, vol / base, np.nan)
    return _first_break(X, RH, RL, a1, extra=dict(rv=rv))


def gen_intraday(X, b, theta):
    D = X["D"]; ar = np.arange(D)
    ret = (X["c2"][:, b - 1] / X["dO"] - 1.0) * 100.0
    thr = theta * X["atr_pct"]
    side = np.where(ret >= thr, 1, np.where(ret <= -thr, -1, 0))
    ok = (side != 0) & (ar >= D_FIRST) & np.isfinite(thr)
    return dict(d=ar[ok], j=np.full(ok.sum(), b), side=side[ok], entry=X["o2"][ok, b], in_bar=False, day_open=X["dO"][ok])


def gen_dayclose(X, theta):
    D = X["D"]; ar = np.arange(D)
    mv = np.full(D, np.nan); thr = np.full(D, np.nan)
    mv[1:] = (X["dC"][:-1] / X["dO"][:-1] - 1.0) * 100.0
    thr[1:] = theta * X["atr_pct"][:-1]
    side = np.where(mv >= thr, 1, np.where(mv <= -thr, -1, 0))
    ok = (side != 0) & (ar >= D_FIRST + 1) & np.isfinite(thr)
    return dict(d=ar[ok], j=np.zeros(ok.sum(), dtype=np.int64), side=side[ok], entry=X["dO"][ok], in_bar=False)


def gen_bigbar(X, mode):
    K = X["N"] // 12
    o1 = X["o"][:K * 12:12]; c1 = X["c"][11:K * 12:12]
    h1 = X["h"][:K * 12].reshape(K, 12).max(1); l1 = X["l"][:K * 12].reshape(K, 12).min(1)
    pc = np.concatenate([[c1[0]], c1[:-1]])
    tr = np.maximum(h1 - l1, np.maximum(np.abs(h1 - pc), np.abs(l1 - pc)))
    cs = np.concatenate([[0.0], np.cumsum(tr)])
    a = np.full(K, np.nan); a[24:] = (cs[24:K] - cs[:K - 24]) / 24.0
    rng = h1 - l1
    big = (rng >= 3.0 * a) & (rng > 0)
    if mode == "wick":
        with np.errstate(divide="ignore", invalid="ignore"):
            lw = (np.minimum(o1, c1) - l1) / rng; uw = (h1 - np.maximum(o1, c1)) / rng; loc = (c1 - l1) / rng
        side = np.where(big & (lw >= 0.5) & (loc >= 2 / 3), 1, np.where(big & (uw >= 0.5) & (loc <= 1 / 3), -1, 0))
    else:
        side = np.where(big, np.sign(c1 - o1), 0).astype(np.int64)
        if mode == "fade":
            side = -side
    k = np.flatnonzero(side != 0)
    g = (k + 1) * 12
    k, g = k[g + BARS < X["N"]], g[g + BARS < X["N"]]
    d = g // BARS
    ok = (d >= D_FIRST) & np.isfinite(X["atr"][d])
    k, g, d = k[ok], g[ok], d[ok]
    return dict(d=d, j=g - d * BARS, side=side[k], entry=X["o"][g], in_bar=False)


# ───────────── یک گونه = ورودها + حدضرر/هدف/خروج/فیلتر ─────────────
def run_variant(X, E, stop_mode, f, target, exit_days, trend, rv_min=None, hold_bars=None, d_lo=D_FIRST, d_hi=D_2024, cost=COST):
    d, j, side, entry = E["d"], E["j"], E["side"].astype(np.int64), E["entry"]
    m = (d >= d_lo) & (d < d_hi)
    tr_s = X["trend"][d]
    if trend == "with":
        m &= (tr_s == side)
    if rv_min is not None:
        m &= (E["rv"] >= rv_min)
    atr = X["atr"][d]
    if stop_mode == "atr":
        stop = entry - side * f * atr
    elif stop_mode == "range":
        stop = np.where(side > 0, E["lo"], E["hi"])
    risk = np.abs(entry - stop) / entry * 100.0
    m &= np.isfinite(risk) & (risk >= MIN_RISK)
    d, j, side, entry, stop, risk = d[m], j[m], side[m], entry[m], stop[m], risk[m]
    if target is None:
        tp = np.where(side > 0, np.inf, -np.inf)
    elif target == "open":
        tp = E["day_open"][m]
    else:
        tp = entry + side * target * np.abs(entry - stop)
    g = d * BARS + j
    gx = (g + hold_bars - 1) if hold_bars else (d + exit_days + 1) * BARS - 1
    gx = np.minimum(gx, X["N"] - 1)
    px, xi, kind = simulate(X, g, side, entry, stop, tp, gx, E["in_bar"])
    keep = no_overlap(g, xi)
    gross = side * (px - entry) / entry * 100.0
    net = gross - cost
    return dict(d=d[keep], side=side[keep], R=(net / risk)[keep], net=net[keep], gross=gross[keep], risk=risk[keep],
                kind=kind[keep], hold=(xi - g + 1)[keep], g=g[keep], entry=entry[keep], stop=stop[keep], px=px[keep])


def cat(parts):
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    out["coin"] = np.concatenate([np.full(len(p["R"]), i) for i, p in enumerate(parts)])
    return out


def tstat(R, cluster):
    n = len(R)
    if n < 2:
        return 0.0
    mu = R.mean()
    _, inv = np.unique(cluster, return_inverse=True)
    s = np.bincount(inv, weights=R - mu)
    se = np.sqrt((s ** 2).sum()) / n
    return float(mu / se) if se > 0 else 0.0


def year_of(d):
    return np.array([(DAY0 + dt.timedelta(days=int(x))).year for x in np.unique(d)])[np.unique(d, return_inverse=True)[1]]


def summarize(T):
    R = T["R"]; n = len(R)
    if n == 0:
        return dict(n=0)
    week = (T["d"] + 4) // 7                                      # 2021-01-01 جمعه است
    yrs = year_of(T["d"])
    by_coin = [float(R[T["coin"] == i].mean()) if (T["coin"] == i).any() else None for i in range(int(T["coin"].max()) + 1)]
    by_year = {int(y): float(R[yrs == y].mean()) for y in np.unique(yrs)}
    return dict(n=int(n), meanR=float(R.mean()), win=float((R > 0).mean() * 100), net=float(T["net"].mean()), gross=float(T["gross"].mean()),
                risk=float(T["risk"].mean()), hold_h=float(T["hold"].mean() * 5 / 60), t_week=tstat(R, week), t_day=tstat(R, T["d"]),
                coins_pos=int(sum(1 for x in by_coin if x is not None and x > 0)), years_pos=int(sum(1 for v in by_year.values() if v > 0)),
                by_coin=by_coin, by_year=by_year, long_n=int((T["side"] > 0).sum()),
                longR=float(R[T["side"] > 0].mean()) if (T["side"] > 0).any() else None,
                shortR=float(R[T["side"] < 0].mean()) if (T["side"] < 0).any() else None)


def variants():
    """همان ۲۰۶ گونهٔ PLAN.md، به ترتیبِ ثابت."""
    V = []
    for (w, a0, a1), sm, tg, tr, rv in itertools.product([("00-01", 0, 12), ("00-04", 0, 48), ("08-13", 96, 156)], ["range", "atr"], [None, 2.0], ["off", "with"], [None, 1.5]):
        V.append(dict(id=f"F1|{w}|stop={sm}|tp={tg}|trend={tr}|rv={rv}", fam="F1", grp=f"F1|{w}", gen=("orb", a0, a1), stop_mode=sm, f=0.5, target=tg, exit_days=0, trend=tr, rv_min=rv))
    for n, f, tg, ex, tr in itertools.product([1, 5, 20], [0.5, 1.0], [None, 2.0], [0, 1, 3], ["off", "with"]):
        V.append(dict(id=f"F2|ch={n}|f={f}|tp={tg}|exit=D{ex}|trend={tr}", fam="F2", grp=f"F2|ch={n}", gen=("channel", n), stop_mode="atr", f=f, target=tg, exit_days=ex, trend=tr))
    for hr, th, f, tr in itertools.product([4, 8, 12, 16], [0.5, 1.0], [0.25, 0.5], ["off", "with"]):
        V.append(dict(id=f"F3|h={hr}|th={th}|f={f}|trend={tr}", fam="F3", grp=f"F3|h={hr}", gen=("intraday", hr * 12, th, 1), stop_mode="atr", f=f, target=None, exit_days=0, trend=tr))
    for hr, th, tg, tr in itertools.product([4, 8, 12, 16], [0.5, 1.0], ["open", None], ["off", "with"]):
        V.append(dict(id=f"F4|h={hr}|th={th}|tp={tg}|trend={tr}", fam="F4", grp=f"F4|h={hr}", gen=("intraday", hr * 12, th, -1), stop_mode="atr", f=0.5, target=tg, exit_days=0, trend=tr))
    for mode, tg in itertools.product(["follow", "fade", "wick"], [None, 2.0]):
        V.append(dict(id=f"F7|{mode}|tp={tg}", fam="F7", grp=f"F7|{mode}", gen=("bigbar", mode), stop_mode="atr", f=0.5, target=tg, exit_days=0, trend="off", hold_bars=BARS))
    for th, mode, f, ex in itertools.product([1.0, 1.5], ["follow", "fade"], [0.5, 1.0], [0, 1]):
        V.append(dict(id=f"F8|th={th}|{mode}|f={f}|exit=D{ex}", fam="F8", grp=f"F8|{mode}", gen=("dayclose", th, 1 if mode == "follow" else -1), stop_mode="atr", f=f, target=None, exit_days=ex, trend="off"))
    return V


_GEN = {}
def entries(X, gen):
    key = (X["sym"],) + tuple(gen)
    if key not in _GEN:
        kind = gen[0]
        if kind == "orb":
            E = gen_orb(X, gen[1], gen[2])
        elif kind == "channel":
            E = gen_channel(X, gen[1])
        elif kind == "intraday":
            E = dict(gen_intraday(X, gen[1], gen[2]))
            if gen[3] < 0:
                E["side"] = -E["side"]
        elif kind == "bigbar":
            E = gen_bigbar(X, gen[1])
        elif kind == "dayclose":
            E = dict(gen_dayclose(X, gen[1]))
            if gen[2] < 0:
                E["side"] = -E["side"]
        _GEN[key] = E
    return _GEN[key]


def run(XS, v, d_lo=D_FIRST, d_hi=D_2024, cost=COST):
    parts = [run_variant(X, entries(X, v["gen"]), v["stop_mode"], v["f"], v["target"], v["exit_days"], v["trend"],
                         rv_min=v.get("rv_min"), hold_bars=v.get("hold_bars"), d_lo=d_lo, d_hi=d_hi, cost=cost) for X in XS]
    return cat(parts)
