#!/usr/bin/env python3
"""/Makes the return files for the full SPY fit (Spy_run.py) on two more stocks, so
the SPY result can be checked on other series. The paper's simulations and n crooss-section
already show the ES muss isn't specific to SPY, but the full Bayesian fit had only been run
on real SPY data. These files run the same fit on the two real stocks where , and they show 
that ES still mises on both and that the size of the miss follows n. Among the stocks in
B6_mine_by_asset.csv with all 2512 days, it takes the one with the highest R at
tau = 0.05 (where the AL does best) and the one with the lowest (where it does worst).

It writes, in the folder stock_check:
    - <TICKER>/<TICKER>_returns.csv for each of the two stocks: daily simple returns
      from the prices in B6_mine_panel.csv, on the SPY dates

Then Spy_run.py is run from inside each folder, so its results files land there
with the same names as the SPY ones (the commands are in the README).

usage:  python3 make_stock_data.py/
"""

import os

import pandas as pd

from experiment_b6 import simple_returns

OUT = "stock_check"


def main():
    # ---- pick the two stocks ----
    res = pd.read_csv("B6_mine_by_asset.csv")
    res = res[(res["asset"] != "SPY") & (res["n"] == res["n"].max())]
    hi = res.loc[res["R_0.05"].idxmax()]
    lo = res.loc[res["R_0.05"].idxmin()]

    # ---- returns from the saved prices ----
    px = pd.read_csv("B6_mine_panel.csv", index_col=0)
    for row in (hi, lo):
        t = row["asset"]
        p = px[t].dropna()
        p = p[p > 0]
        r = simple_returns(p)
        os.makedirs(os.path.join(OUT, t), exist_ok=True)
        pd.DataFrame({"Date": p.index[1:], "return": r}).to_csv(
            os.path.join(OUT, t, f"{t}_returns.csv"), index=False)
        print(f"{t}: R_0.05 = {row['R_0.05']:.4f}, n = {r.size}, "
              f"{p.index[1]} to {p.index[-1]}")


if __name__ == "__main__":
    main()
