#!/usr/bin/env python3
"""/Prof. Zheng's second check (22 Nov 2026): fit the quantile regression, take the
residuals, and see whether they look like the AL errors the model assumes.

- The QR fit is the usual linear programme. Its beta is also the AL maximum-likelihood
  estimate, and the mean check loss of the residuals is the AL maximum-likelihood
  sigma_hat, so the AL drawn over the histogram is the fitted AL.
- The model is the volatility model of experiment_c.py (2492 returns, same covariates),
  fitted to the SPY returns and to the AL returns from make_al_data.py.
- Saved: sigma_hat, the mean of the negative residuals, and the AL's value for that
  mean, -sigma_hat/(1-tau).
- Figure: histogram of the residuals with the fitted AL density, SPY on the left and the
  AL data on the right.

usage:  python3 residual_hist.py/
"""

import json
import sys

import numpy as np

import kkgibs as K
from experiment_c import build_design, qr_fit

TAU = 0.05
FILES = {"SPY": "spy_returns_2015_2025.csv",
         "Data drawn from the AL": "al_check/al_returns.csv"}


def al_pdf(e, sigma, tau):
    return tau * (1 - tau) / sigma * np.exp(-K.rho_tau(e, tau) / sigma)


def main():
    out, fig_data = {}, {}
    for name, path in FILES.items():
        y, X, _, _ = build_design(path)
        b = qr_fit(X, y, TAU)
        e = y - X @ b
        s = float(np.mean(K.rho_tau(e, TAU)))
        out[name] = {"n": int(e.size), "sigma_hat": s, "beta": [float(v) for v in b],
                     "mean_below_0": float(e[e < 0].mean()),
                     "al_mean_below_0": -s / (1 - TAU)}
        fig_data[name] = (e, s)

    print(f"\n{'':<24}{'n':>6}{'sigma_hat':>11}{'mean e<0':>11}{'AL':>10}")
    for k, v in out.items():
        print(f"{k:<24}{v['n']:>6}{v['sigma_hat']:>11.7f}"
              f"{v['mean_below_0']:>11.6f}{v['al_mean_below_0']:>10.6f}")
    with open("residual_results.json", "w") as fh:
        json.dump(out, fh, indent=1)

    # ---- figure ----
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams["pdf.fonttype"] = 42
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for ax, (name, (e, s)) in zip(axes, fig_data.items()):
        lo, hi = np.percentile(e, [0.2, 99.5])
        bins = np.linspace(lo, hi, 70)
        ax.hist(e, bins=bins, density=True, color="0.75", edgecolor="0.45", lw=0.4,
                label="residuals")
        x = np.linspace(lo, hi, 2000)
        ax.plot(x, al_pdf(x, s, TAU), color="k", lw=1.2, label="AL density the model assumes")
        ax.set_title(name, fontsize=10)
        ax.set_xlabel("residual (return minus fitted VaR)")
        ax.tick_params(labelsize=8)
    axes[0].set_ylabel("density")
    axes[0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig("residual_hist.pdf")
    print("\nwrote residual_results.json and residual_hist.pdf")
    return 0


if __name__ == "__main__":
    sys.exit(main())
