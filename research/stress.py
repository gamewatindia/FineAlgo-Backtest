"""Chuni hui setting ko bina badle todne ki koshish: zyada coins, asli funding, slippage, late entry."""
import io
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import optimize as O
import portfolio as P

# 2023 ki shuruaat ke chalu coins; inmein se kai baad mein bahut gire ya band hue
EXTRA = [c + "USDT" for c in
         "LTC DOT MATIC AVAX ATOM ETC FIL APT ARB OP SAND MANA APE GMT FTM EOS XLM VET ICP AXS THETA EGLD "
         "FLOW CHZ CRV LDO SNX DYDX GALA XTZ ZIL KAVA WAVES LUNA2".split()]
FUND_URL = "https://data.binance.vision/data/futures/um/monthly/fundingRate"


def fund_month(symbol, m):
    url = f"{FUND_URL}/{symbol}/{symbol}-fundingRate-{m}.zip"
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
        raw = pd.read_csv(z.open(z.namelist()[0]), header=None).iloc[:, [0, 2]]
    raw.columns = ["time", "rate"]
    return raw[pd.to_numeric(raw.time, errors="coerce").notna()].astype(float)


def funding(symbols):
    months = [str(m) for m in pd.period_range(O.START, O.END, freq="M")]
    out = {}
    with ThreadPoolExecutor(8) as pool:
        for s in symbols:
            parts = [p for p in pool.map(lambda m: fund_month(s, m), months) if p is not None]
            if parts:
                d = pd.concat(parts)
                unit = "us" if d.time.iloc[0] > 1e14 else "ms"
                out[s] = pd.Series(d.rate.to_numpy(),
                                   index=pd.to_datetime(d.time.astype("int64"), unit=unit, utc=True)).sort_index()
    return out


def candidates(data, coins, fund=None, slip=O.SLIP, delay=0, skip_night=False):
    out, missing = [], 0
    for sym in coins:
        if sym not in data:
            continue
        p = data[sym]
        sig, rev = O.signals(p, P.CFG["n"], P.CFG["body"], P.CFG["z"], P.CFG["btc"], P.CFG["longs_only"])
        for k in np.flatnonzero(sig > 0):
            i = k + 1 + delay
            if i >= len(p["o"]) or not p["atr"][i - 1] > 0:
                continue
            # 20:00 aur 00:00 UTC = raat 01:30 aur subah 05:30 IST
            if skip_night and p["t"][i].hour in (20, 0):
                continue
            j, gross, risk = P.outcome(p, i, rev, None, 0.0)
            entry, exit_ = p["t"][i], p["t"][j]
            cost = 2 * (O.FEE + slip)
            estimate = O.FUND_8H * (exit_ - entry).total_seconds() / 3600 / 8
            if fund is None:
                cost += estimate
            elif sym in fund:
                f = fund[sym]
                cost += f[(f.index > entry) & (f.index <= exit_)].sum()
            else:
                cost += estimate
                missing += 1
            out.append(dict(symbol=sym, entry=entry, exit=exit_, strength=p["body"][k],
                            rs=max((gross - cost) * P.LEV * O.MARGIN, -O.MARGIN)))
    if missing:
        print("funding data nahi, andaza laga:", missing, flush=True)
    return pd.DataFrame(out)


def interval(t):
    weeks = [g.rs.to_numpy() for _, g in t.groupby(t.entry.dt.strftime("%G-%V"))]
    rng = np.random.default_rng(0)
    boot = [np.concatenate([weeks[i] for i in rng.integers(0, len(weeks), len(weeks))]).mean() for _ in range(5000)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return f"{lo:.0f} se {hi:.0f}"


def report(raw, fund):
    four = {s: d.resample("4h").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
            for s, d in raw.items()}
    data = {s: O.prepare(d, four["BTCUSDT"]) for s, d in four.items()}
    base, extra = O.COINS, [s for s in EXTRA if s in data]
    every = base + extra
    hard = dict(fund=fund, slip=0.002)
    scenarios = [
        ("0. Jaisa pehle tha (17 coins)", base, {}),
        (f"1. Sab coins ({sum(s in data for s in every)})", every, {}),
        (f"2. Sirf naye coins ({len(extra)})", extra, {}),
        ("3. Asli funding + 0.2% slippage (17)", base, hard),
        ("4. Entry 4 ghante late (17)", base, dict(delay=1)),
        ("5. Raat 01:30 / 05:30 IST ke signal chhode (17)", base, dict(skip_night=True)),
        ("6. Priority ulti: chhoti candle pehle (17)", base, {}),
        ("7. Sab ek saath: sab coins + funding + slippage + late", every, dict(delay=1, **hard)),
    ]
    rows = []
    for name, coins, kw in scenarios:
        c = candidates(data, coins, **kw)
        if name.startswith("6."):
            c["strength"] = -c["strength"]
        t = P.portfolio(c, P.SLOTS)
        for period in O.PERIODS:
            x = O.cut(t, period)
            top5 = x.rs.sort_values(ascending=False).iloc[5:].sum()
            rows.append({"jaanch": name, **O.row(period, x), "top5 hata kar ₹": round(top5),
                         "avg ₹ 95% range": interval(x) if len(x) else "-"})
        print(name, "done", flush=True)
    return "# Stress test\n5x, ₹1000, max 5 positions. Setting bilkul wahi.\n\n" + O.table(rows) + "\n\nEND"


def main():
    O.COINS = O.COINS + EXTRA
    raw = O.download()
    O.COINS = O.COINS[:-len(EXTRA)]
    text = report(raw, funding(list(raw)))
    Path("results").mkdir(exist_ok=True)
    Path("results/STRESS.md").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
