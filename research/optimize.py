"""Breakout trend strategy: settings purane data par chuno, naye data par ek baar jaancho."""
import io
import itertools
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

COINS = [c + "USDT" for c in
         "BTC ETH SOL BNB XRP DOGE ADA TRX BCH ZEC LINK AAVE NEAR HBAR ALGO UNI CKB".split()]
BASE = "https://data.binance.vision/data/futures/um/monthly/klines"
START, END = "2023-01", "2026-11"
# selection sirf TRAIN + VALID par; TEST sirf final report ke liye
PERIODS = {"train": ("2023-03-01", "2025-07-01"), "valid": ("2025-07-01", "2026-04-01"),
           "test": ("2026-04-01", "2026-12-01")}
MARGIN, LEV = 1000.0, 5.0
FEE, SLIP, FUND_8H = 0.0005, 0.0005, 0.0001   # per side, per side, per 8 ghante (hamesha kharch maana)


def month(symbol, m):
    url = f"{BASE}/{symbol}/1h/{symbol}-1h-{m}.zip"
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                blob = r.read()
            break
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            if attempt == 3:
                raise
        except urllib.error.URLError:
            if attempt == 3:
                raise
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        raw = pd.read_csv(z.open(z.namelist()[0]), header=None).iloc[:, :5]
    raw.columns = ["time", "open", "high", "low", "close"]
    return raw[pd.to_numeric(raw.time, errors="coerce").notna()].astype(float)


def download():
    months = [str(m) for m in pd.period_range(START, END, freq="M")]
    out = {}
    with ThreadPoolExecutor(8) as pool:
        for s in COINS:
            parts = [p for p in pool.map(lambda m: month(s, m), months) if p is not None]
            if not parts:
                print("skip", s, flush=True)
                continue
            d = pd.concat(parts)
            unit = "us" if d.time.iloc[0] > 1e14 else "ms"
            d.index = pd.to_datetime(d.pop("time").astype("int64"), unit=unit, utc=True)
            out[s] = d.sort_index()
            print(s, len(d), d.index[0].date(), d.index[-1].date(), flush=True)
    return out


def prepare(d, btc):
    pc = d.close.shift()
    tr = pd.concat([d.high - d.low, (d.high - pc).abs(), (d.low - pc).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    trend = np.sign(btc.close - btc.close.ewm(span=200, adjust=False, min_periods=200).mean())
    p = dict(t=d.index, o=d.open.to_numpy(), h=d.high.to_numpy(), l=d.low.to_numpy(), c=d.close.to_numpy(),
             atr=atr.to_numpy(), body=((d.close - d.open) / atr).to_numpy(),
             z=((d.close - d.close.rolling(20).mean()) / d.close.rolling(20).std()).to_numpy(),
             btc=trend.reindex(d.index).fillna(0).to_numpy())
    for n in (24, 48, 96):
        p[f"hi{n}"] = d.high.rolling(n).max().shift().to_numpy()
        p[f"lo{n}"] = d.low.rolling(n).min().shift().to_numpy()
    return p


def signals(p, n, body, z, btc, longs_only):
    with np.errstate(invalid="ignore"):
        up = (p["c"] > p[f"hi{n}"]) & (p["body"] >= body) & (p["z"] >= z)
        dn = (p["c"] < p[f"lo{n}"]) & (-p["body"] >= body) & (-p["z"] >= z)
    if btc:
        up &= p["btc"] > 0
        dn &= p["btc"] < 0
    s = np.where(up, 1, np.where(dn, -1, 0))
    return np.where(s > 0, 1, 0) if longs_only else s, np.where(up, 1, np.where(dn, -1, 0))


@njit(cache=False)
def simulate(o, h, l, c, atr, sig, rev, k_stop, k_trail, max_sl=1.0):
    """Signal candle band hone ke baad agli open par entry. ATR stop, ATR trailing, ulta signal."""
    n = len(o)
    ein = np.empty(n, np.int64)
    eout = np.empty(n, np.int64)
    sides = np.empty(n, np.int64)
    gross = np.empty(n)
    count = 0
    side = 0
    px = stop = best = risk = 0.0
    start = 0
    for i in range(1, n):
        if side != 0 and rev[i - 1] == -side:
            ein[count], eout[count], sides[count], gross[count] = start, i, side, side * (o[i] / px - 1)
            count += 1
            side = 0
        if side == 0:
            if sig[i - 1] == 0 or not atr[i - 1] > 0:
                continue
            side, px, start, risk = sig[i - 1], o[i], i, atr[i - 1]
            # liquidation se door stop bekaar hai: max_sl par position khatam
            stop = px - side * min(k_stop * risk, max_sl * px)
            best = px
        out = 0.0
        if side > 0 and l[i] <= stop:
            out = min(stop, o[i])
        elif side < 0 and h[i] >= stop:
            out = max(stop, o[i])
        elif i == n - 1:
            out = c[i]
        if out != 0.0:
            ein[count], eout[count], sides[count], gross[count] = start, i, side, side * (out / px - 1)
            count += 1
            side = 0
            continue
        # trailing sirf band candle ke close se, agli candle par lagu
        if side > 0:
            best = max(best, c[i])
            stop = max(stop, best - k_trail * atr[i])
        else:
            best = min(best, c[i])
            stop = min(stop, best + k_trail * atr[i])
    return ein[:count], eout[:count], sides[:count], gross[:count]


def run(data, cfg, lev=LEV, max_sl=1.0):
    frames = []
    for sym, p in data.items():
        sig, rev = signals(p, cfg["n"], cfg["body"], cfg["z"], cfg["btc"], cfg["longs_only"])
        a, b, side, gross = simulate(p["o"], p["h"], p["l"], p["c"], p["atr"], sig, rev,
                                     cfg["k_stop"], cfg["k_trail"], max_sl)
        if len(a):
            entry, exit_ = p["t"][a], p["t"][b]
            hours = (exit_ - entry).total_seconds().to_numpy() / 3600
            net = gross - 2 * (FEE + SLIP) - FUND_8H * hours / 8
            frames.append(pd.DataFrame(dict(symbol=sym, side=side, entry=entry, exit=exit_, net=net)))
    t = pd.concat(frames, ignore_index=True)
    t["rs"] = np.maximum(t.net * lev * MARGIN, -MARGIN)
    return t


def cut(t, period):
    a, b = (pd.Timestamp(x, tz="UTC") for x in PERIODS[period])
    return t[(t.entry >= a) & (t.entry < b)]


def stats(t):
    if len(t) == 0:
        return dict(trades=0, win=0.0, total=0.0, pf=0.0, dd=0.0, score=-9.0)
    t = t.sort_values("exit")
    eq = t.rs.cumsum()
    dd = float((eq.cummax().clip(lower=0) - eq).max())
    loss = -t.rs[t.rs < 0].sum()
    weekly = t.set_index("exit").rs.resample("W").sum()
    score = float(weekly.mean() / weekly.std() * np.sqrt(52)) if len(weekly) > 8 and weekly.std() > 0 else -9.0
    return dict(trades=len(t), win=float((t.rs > 0).mean()), total=float(t.rs.sum()),
                pf=float(t.rs[t.rs > 0].sum() / loss) if loss else 0.0, dd=dd, score=score)


def table(rows):
    df = pd.DataFrame(rows)
    head = "| " + " | ".join(map(str, df.columns)) + " |\n|" + "---|" * len(df.columns)
    return head + "\n" + "\n".join("| " + " | ".join(map(str, r)) + " |" for r in df.itertuples(index=False))


def row(name, t):
    s = stats(t)
    return {"period": name, "trades": s["trades"], "win %": round(s["win"] * 100, 1), "P/L ₹": round(s["total"]),
            "PF": round(s["pf"], 2), "max DD ₹": round(s["dd"])}


def peak_open(t):
    ev = sorted([(x, 1) for x in t.entry] + [(x, -1) for x in t.exit])
    cur = top = 0
    for _, v in ev:
        cur += v
        top = max(top, cur)
    return top


def report(raw):
    frames = {"1h": raw, "4h": {s: d.resample("4h").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last"}).dropna() for s, d in raw.items()}}
    data = {tf: {s: prepare(d, x["BTCUSDT"]) for s, d in x.items()} for tf, x in frames.items()}
    keys = ["tf", "n", "body", "z", "btc", "longs_only", "k_stop", "k_trail"]
    grid = itertools.product(["1h", "4h"], [24, 48, 96], [0.5, 1.0, 1.5], [0.0, 2.0], [False, True],
                             [False, True], [1.5, 2.0, 3.0], [3.0, 4.0, 6.0])
    results = []
    for values in grid:
        cfg = dict(zip(keys, values))
        t = run(data[cfg["tf"]], cfg)
        a, b, c = (stats(cut(t, p)) for p in PERIODS)
        results.append(dict(cfg=cfg, train=a, valid=b, test=c))
    ok = [r for r in results if r["train"]["trades"] >= 100 and r["valid"]["trades"] >= 30
          and r["train"]["total"] > 0 and r["valid"]["total"] > 0]
    out = ["# Breakout strategy search", f"₹{MARGIN:.0f} margin per trade, {LEV:.0f}x, fees+slippage+funding ke baad.",
           f"{len(results)} settings, {len(data['1h'])} coins. Periods: {PERIODS}", ""]
    share = lambda p: 100 * np.mean([r[p]["total"] > 0 for r in results])
    out.append(f"Kitni % settings munafe mein: train {share('train'):.0f}%, valid {share('valid'):.0f}%, "
               f"test {share('test'):.0f}%")
    out.append(f"Train aur valid dono mein munafa wali settings: {len(ok)}")
    if not ok:
        out.append("\n**VERDICT: koi setting dono periods mein munafa nahi deti. Trade mat karo.**")
        return "\n".join(out), None
    ok.sort(key=lambda r: -min(r["train"]["score"], r["valid"]["score"]))
    out.append(f"Un mein se test mein bhi munafa: {100 * np.mean([r['test']['total'] > 0 for r in ok]):.0f}%")
    top = [{**r["cfg"], "train ₹": round(r["train"]["total"]), "valid ₹": round(r["valid"]["total"]),
            "test ₹": round(r["test"]["total"]), "test PF": round(r["test"]["pf"], 2),
            "test DD ₹": round(r["test"]["dd"])} for r in ok[:10]]
    out.append("\n## Top 10 (train+valid se chuni, test sirf dikhane ke liye)\n\n" + table(top))

    best = ok[0]["cfg"]
    t = run(data[best["tf"]], best)
    test = cut(t, "test").sort_values("exit")
    out.append(f"\n## Chuni hui setting\n`{best}`\n\n" + table([row(p, cut(t, p)) for p in PERIODS]))
    if len(test):
        weekly = [g.rs.to_numpy() for _, g in test.groupby(test.entry.dt.strftime("%G-%V"))]
        rng = np.random.default_rng(0)
        boot = [np.concatenate([weekly[i] for i in rng.integers(0, len(weekly), len(weekly))]).mean()
                for _ in range(5000)]
        lo, hi = np.percentile(boot, [2.5, 97.5])
        streak = worst = 0
        for x in test.rs:
            streak = streak + 1 if x < 0 else 0
            worst = max(worst, streak)
        x = test.rs.sort_values(ascending=False)
        out.append(f"\n## Test period\nAvg ₹/trade: {test.rs.mean():.0f} (95% range {lo:.0f} se {hi:.0f})  ")
        out.append(f"Top 5 trades hata kar P/L ₹: {x.iloc[5:].sum():.0f}  ")
        out.append(f"Sabse lambi haar ki line: {worst} | ek waqt mein max khule trades: {peak_open(test)}  ")
        g = test.groupby(test.entry.dt.strftime("%Y-%m")).rs
        out.append("\n" + table([{"mahina": k, "trades": len(v), "P/L ₹": round(v.sum())} for k, v in g]))
        s = stats(test)
        good = s["pf"] >= 1.15 and lo > 0 and x.iloc[5:].sum() > 0
        weak = s["total"] > 0
        out.append("\n**VERDICT: " + ("test pass. Pehle paper trade karo.**" if good else
                   "test mein munafa hai par pakka nahi. Sirf paper trade.**" if weak else
                   "test FAIL. Is par paisa mat lagao.**"))
    rows = []
    for lev in (5, 10):
        liq = 1 / lev - 0.005          # isolated margin, 0.5% maintenance maana
        x = run(data[best["tf"]], best, lev, liq)
        for p in PERIODS:
            y = cut(x, p)
            rows.append({"leverage": f"{lev}x", **row(p, y), "avg haar ₹": round(y.rs[y.rs < 0].mean()),
                         "poora margin gaya (≤ -900)": int((y.rs <= -900).sum()), "max khule": peak_open(y)})
    out.append("\n## Chuni hui setting: 5x vs 10x (liquidation ke saath)\n\n" + table(rows))
    return "\n".join(out), t


def main():
    text, t = report(download())
    Path("results").mkdir(exist_ok=True)
    Path("results/OPTIMIZE.md").write_text(text + "\n", encoding="utf-8")
    if t is not None:
        t.to_csv("results/chosen_trades.csv", index=False)
    print(text)


if __name__ == "__main__":
    main()
