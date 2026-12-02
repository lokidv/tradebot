# -*- coding: utf-8 -*-
"""zipهای ماهانهٔ ۵ دقیقه‌ای → یک آرایهٔ کامل روی شبکهٔ ۵ دقیقه برای هر ارز (فقط در حافظه خوانده می‌شوند)."""
import sys, os, io, zipfile, datetime as dt
import numpy as np, pandas as pd
RAW, OUT = sys.argv[1], sys.argv[2]
SYMS = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "TRXUSDT"]
STEP = 300_000
T0 = int(dt.datetime(2021, 1, 1, tzinfo=dt.timezone.utc).timestamp() * 1000)
T1 = int(dt.datetime(2026, 1, 1, tzinfo=dt.timezone.utc).timestamp() * 1000)          # انحصاری: هیچ کندلی از ۲۰۲۶
N = (T1 - T0) // STEP
for sym in SYMS:
    parts = []
    for name in sorted(f for f in os.listdir(RAW) if f.startswith(sym + "-5m-") and f.endswith(".zip")):
        with zipfile.ZipFile(os.path.join(RAW, name)) as z:
            members = [m for m in z.namelist() if m.endswith(".csv")]
            assert len(members) == 1, (name, z.namelist())
            raw = z.read(members[0])
        df = pd.read_csv(io.BytesIO(raw), header=None, usecols=[0, 1, 2, 3, 4, 5, 9], dtype=str)
        if not df.iloc[0, 0].isdigit():
            df = df.iloc[1:]
        a = df.to_numpy(dtype=np.float64)
        t = a[:, 0].astype(np.int64)
        t = np.where(t > 10**14, t // 1000, t)                                          # آرشیوِ ۲۰۲۵ به بعد میکروثانیه است
        parts.append((t, a[:, 1:]))
    t = np.concatenate([p[0] for p in parts]); x = np.concatenate([p[1] for p in parts])
    order = np.argsort(t, kind="stable"); t, x = t[order], x[order]
    keep = np.concatenate([[True], np.diff(t) > 0]); dup = int((~keep).sum()); t, x = t[keep], x[keep]
    ok = (t >= T0) & (t < T1) & ((t - T0) % STEP == 0); off = int((~ok).sum()); t, x = t[ok], x[ok]
    idx = ((t - T0) // STEP).astype(np.int64)
    o = np.full(N, np.nan); h = o.copy(); l = o.copy(); c = o.copy(); v = np.zeros(N); tb = np.zeros(N)
    o[idx], h[idx], l[idx], c[idx], v[idx], tb[idx] = x[:, 0], x[:, 1], x[:, 2], x[:, 3], x[:, 4], x[:, 5]
    gap = np.isnan(c)
    first = int(np.argmax(~gap))
    # شکاف: آخرین بسته به جلو کشیده می‌شود (کندلِ تخت، بی‌حجم) و علامت می‌خورد
    last = np.where(~gap, np.arange(N), -1); last = np.maximum.accumulate(last)
    fill = gap & (last >= 0)
    for arr in (o, h, l, c):
        arr[fill] = c[last[fill]]
    flat = (~gap) & (h == l) & (v == 0)
    bad = (~gap) & ((h < np.maximum(o, c) - 1e-12) | (l > np.minimum(o, c) + 1e-12) | (l <= 0))
    np.savez_compressed(os.path.join(OUT, sym + "_5m.npz"), t0=T0, step=STEP, o=o, h=h, l=l, c=c, v=v, tb=tb, gap=gap, first=first)
    g = np.flatnonzero(gap[first:]) + first
    runs = np.split(g, np.flatnonzero(np.diff(g) > 1) + 1) if len(g) else []
    big = [(dt.datetime.fromtimestamp((T0 + r[0] * STEP) / 1000, dt.timezone.utc).strftime("%Y-%m-%d %H:%M"), len(r) * 5) for r in runs if len(r) >= 6]
    print(f"{sym}: rows={len(t)} of {N} | first bar {dt.datetime.fromtimestamp((T0 + first*STEP)/1000, dt.timezone.utc):%Y-%m-%d %H:%M} | dup={dup} off-grid={off} | "
          f"missing={int(gap[first:].sum())} in {len(runs)} runs | frozen={int(flat.sum())} | bad-ohlc={int(bad.sum())} | last close {c[-1]}")
    print("   gaps >= 30 min (start, minutes):", big[:14])
