"""Chuni hui breakout setting: 5x, max 5 positions, alag-alag target plan."""
from pathlib import Path

import numpy as np
import pandas as pd

import optimize as O

CFG = dict(n=96, body=1.5, z=2.0, btc=True, longs_only=True, k_stop=2.0, k_trail=4.0)
LEV, SLOTS = 5.0, 5
# naam: (target R mein, us target par kitna hissa book). R = entry se stop ki doori.
PLANS = {"Target nahi, sirf trailing": (None, 0.0),
         "Poora exit 2R par": (2.0, 1.0),
         "Poora exit 3R par": (3.0, 1.0),
         "50% 2R par, baaki trailing": (2.0, 0.5),
         "50% 3R par, baaki trailing": (3.0, 0.5)}


def outcome(p, i, rev, target, frac):
    """Candle i ke open par long. Return (exit index, gross price return, stop doori)."""
    o, h, l, c, atr = p["o"], p["h"], p["l"], p["c"], p["atr"]
    px = o[i]
    risk = min(CFG["k_stop"] * atr[i - 1], (1 / LEV - 0.005) * px)
    stop, best, left, booked = px - risk, px, 1.0, 0.0
    for j in range(i, len(o)):
        if j > i and rev[j - 1] == -1:
            return j, booked + left * (o[j] / px - 1), risk / px
        if l[j] <= stop:  # ek hi candle mein dono aaye to stop pehle
            return j, booked + left * (min(stop, o[j]) / px - 1), risk / px
        if target and left == 1.0 and h[j] >= px + target * risk:
            booked = frac * target * risk / px
            left -= frac
            if left <= 0:
                return j, booked, risk / px
        best = max(best, c[j])
        stop = max(stop, best - CFG["k_trail"] * atr[j])
    return len(o) - 1, booked + left * (c[-1] / px - 1), risk / px


def candidates(data, target, frac):
    out = []
    for sym, p in data.items():
        sig, rev = O.signals(p, CFG["n"], CFG["body"], CFG["z"], CFG["btc"], CFG["longs_only"])
        for i in np.flatnonzero(sig[:-1] > 0) + 1:
            if not p["atr"][i - 1] > 0:
                continue
            j, gross, risk = outcome(p, i, rev, target, frac)
            entry, exit_ = p["t"][i], p["t"][j]
            net = gross - 2 * (O.FEE + O.SLIP) - O.FUND_8H * (exit_ - entry).total_seconds() / 3600 / 8
            out.append(dict(symbol=sym, entry=entry, exit=exit_, strength=p["body"][i - 1], risk=risk,
                            rs=max(net * LEV * O.MARGIN, -O.MARGIN)))
    return pd.DataFrame(out)


def portfolio(cands, slots):
    """Waqt ke order mein: coin khali ho aur slot bacha ho tabhi lo. Ek saath kai signal to badi candle pehle."""
    open_, taken = {}, []
    for r in cands.sort_values(["entry", "strength"], ascending=[True, False]).itertuples():
        open_ = {s: x for s, x in open_.items() if x >= r.entry}
        if r.symbol not in open_ and len(open_) < slots:
            open_[r.symbol] = r.exit
            taken.append(r.Index)
    return cands.loc[taken]


def report(raw):
    four = {s: d.resample("4h").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
            for s, d in raw.items()}
    data = {s: O.prepare(d, four["BTCUSDT"]) for s, d in four.items()}
    out = ["# Portfolio test", f"₹{O.MARGIN:.0f} x {LEV:.0f}x, max {SLOTS} positions. Setting: {CFG}", ""]
    for name, (target, frac) in PLANS.items():
        t = portfolio(candidates(data, target, frac), SLOTS)
        rows = []
        for period in O.PERIODS:
            x = O.cut(t, period)
            top5 = x.rs.sort_values(ascending=False).iloc[5:].sum()
            rows.append({**O.row(period, x), "avg haar ₹": round(x.rs[x.rs < 0].mean()),
                         "top5 hata kar ₹": round(top5), "max khule": O.peak_open(x)})
        out.append(f"\n## {name}\n\n" + O.table(rows))
        if target is None:
            x = O.cut(t, "test").sort_values("exit")
            streak = worst = 0
            for v in x.rs:
                streak = streak + 1 if v < 0 else 0
                worst = max(worst, streak)
            out.append(f"\nTest: lambi haar ki line {worst}, stop doori median {100 * x.risk.median():.1f}%")
    out.append("\nEND")
    return "\n".join(out)


def main():
    text = report(O.download())
    Path("results").mkdir(exist_ok=True)
    Path("results/PORTFOLIO.md").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
