#!/usr/bin/env python3
"""/Makes data from the AL so every program in the paper can be run on data where
the AL really is the model. This was Prof. Zheng's idea (22 Nov 2026): if the theory
and the code are right, the programs should find nothing wrong on this data.

It writes, in the folder al_check:
    - al_returns.csv: 2512 returns from AL(omega_hat, sigma_hat, 0.05), where
      omega_hat and sigma_hat are the AL fit to SPY (the same AL as the AL design in
      experiment_a.py), on the SPY dates
    - al_panel.csv: for each of the 492 series that experiment_b6.py uses, the same
      number of returns from the AL fitted to that series, saved as prices so
      experiment_b6.py reads it the same way as B6_mine_panel.csv
    - al_data.json: the AL parameters

Then the programs are run from inside al_check, so their results files land there
with the same names as the SPY ones (the commands are in the README).

usage:  python3 make_al_data.py/
"""

import json
import os

import numpy as np
import pandas as pd

import kkgibs as K
from experiment_b6 import simple_returns

TAU = 0.05
SEED = 20261122
MIN_OBS = 750
OUT = "al_check"


def main():
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(SEED)

    # ---- SPY-sized series ----
    spy = pd.read_csv("spy_returns_2015_2025.csv")
    fit = K.al_mle(spy["return"].to_numpy(), TAU)
    om, sg = fit["omega_hat"], fit["sigma_hat"]
    y = K.al_rvs(len(spy), om, sg, TAU, rng)
    pd.DataFrame({"Date": spy["Date"], "return": y}).to_csv(
        os.path.join(OUT, "al_returns.csv"), index=False)
    print(f"al_returns.csv: n = {y.size} from AL({om:.6f}, {sg:.7f}, {TAU})")

    # ---- panel, one AL per series ----
    px = pd.read_csv("B6_mine_panel.csv", index_col=0)
    cols = {}
    for c in px.columns:
        p = px[c]
        r = simple_returns(p.dropna())
        if r.size < MIN_OBS:
            continue
        f = K.al_mle(r, TAU)
        r_al = K.al_rvs(r.size, f["omega_hat"], f["sigma_hat"], TAU, rng)
        # /prices with the same start and the same days as the real series/
        new = np.full(len(p), np.nan)
        new[np.flatnonzero(p.notna().to_numpy())] = p.dropna().iloc[0] * np.cumprod(
            np.concatenate(([1.0], 1.0 + r_al)))
        cols[c] = new
    out = pd.DataFrame(cols, index=px.index)
    out.to_csv(os.path.join(OUT, "al_panel.csv"))
    print(f"al_panel.csv: {out.shape[1]} series")

    info = {"seed": SEED, "tau": TAU, "omega": om, "sigma": sg, "n": int(y.size),
            "n_series": int(out.shape[1])}
    with open(os.path.join(OUT, "al_data.json"), "w") as fh:
        json.dump(info, fh, indent=1)


if __name__ == "__main__":
    main()
