import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import brentq
from scipy.special import ndtr
from matplotlib.ticker import PercentFormatter
from datetime import date
from pathlib import Path


rng = np.random.default_rng(42)

# save figures and numerical tables in the homework directory.
output_dir = Path(__file__).resolve().parent / "results"
output_dir.mkdir(parents=True, exist_ok=True)

# ======= PROBLEM 1 ======

mu = 0.5
sigma = 3.0
X0 = 1.0
T = 1.0

n_fine = 2**16
dw_fine = rng.normal(0.0, np.sqrt(1.0 / n_fine), n_fine)
print("\nProblem 1: Ito formula (derivation in comments above)")
print("dY = [2(1+t)cos(X) - .5X(1+t)^2 sin(X)"
      " - 4.5X^2(1+t)^2 cos(X)]dt - 3X(1+t)^2 sin(X)dW")
print("X(0)=1, T=1; same Brownian path at every resolution.")
print("    steps          dt       path RMS error       max error")
records = []
for steps in (2**10, 2**12, 2**14, n_fine):
    dw = dw_fine.reshape(steps, n_fine // steps).sum(axis=1)
    dt = T / steps
    t = np.linspace(0, T, steps + 1)
    x_em = np.empty(steps + 1)
    y_em = np.empty(steps + 1)
    x_em[0] = X0
    y_em[0] = np.cos(X0)

    # euler-maruyama uses the left endpoint for both x and y
    for n in range(steps):
        x = x_em[n]
        factor = (1 + t[n])**2

        drift = (
            2 * (1 + t[n]) * np.cos(x)
            - mu * x * factor * np.sin(x)
            - 0.5 * sigma**2 * x**2 * factor * np.cos(x)
        )
        diffusion = -sigma * x * factor * np.sin(x)

        y_em[n + 1] = y_em[n] + drift * dt + diffusion * dw[n]
        x_em[n + 1] = x + mu * x * dt + sigma * x * dw[n]
    w = np.r_[0.0, np.cumsum(dw)]
    x_exact = X0 * np.exp((mu - 0.5 * sigma**2) * t + sigma * w)
    y_exact = (1.0 + t)**2 * np.cos(x_exact)
    error = y_em - y_exact
    rms, maximum = np.sqrt(np.mean(error**2)), np.max(np.abs(error))
    records.append((steps, 1.0 / steps, rms, maximum))
    print(f"{steps:9d}  {1.0 / steps:10.3g}  {rms:19.6g}  {maximum:14.6g}")
np.savetxt(output_dir / "problem1_errors.csv", records, delimiter=",",
           header="steps,dt,path_rms_error,max_error", comments="")
fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True,
                         layout="constrained")
axes[0].plot(t, y_exact, label=r"Exact $(1+t)^2\cos(X(t))$", lw=2)
axes[0].plot(t, y_em, "--", label="Euler-Maruyama for (X,Y)", lw=1.3)
axes[0].set(ylabel="Y(t)", title="Problem 1: numerical verification of Ito's formula")
axes[0].legend()
axes[1].plot(t, error, label="EM minus exact F")
axes[1].axhline(0.0, color="black", lw=0.7)
axes[1].set(xlabel="Time t", ylabel="Pathwise error")
for ax in axes:
    ax.grid(alpha=0.25)
fig.savefig(output_dir / "problem1_ito.png", dpi=160)


# ======= PROBLEM 2 ======

CALL_QUOTES = np.array([
    (242.5, 11.85, 12.25),
    (245.0, 9.75, 10.10),
    (247.5, 7.80, 8.25),
    (250.0, 6.05, 6.35),
    (252.5, 4.45, 4.75),
    (255.0, 3.10, 3.35),
    (257.5, 2.21, 2.35),
    (260.0, 1.42, 1.55),
    (262.5, 0.84, 0.92),
    (265.0, 0.47, 0.53),
    (267.5, 0.26, 0.30),
    (270.0, 0.15, 0.17),
    (272.5, 0.08, 0.10),
])


def black_scholes_call(spot, strike, maturity, rate, volatility):
    """Non-dividend call, continuously compounded rate and annualized sigma."""
    if spot <= 0 or strike <= 0 or maturity <= 0 or volatility < 0:
        raise ValueError("Require S,K,T > 0 and sigma >= 0.")
    discounted_strike = strike * np.exp(-rate * maturity)
    if volatility == 0:
        return max(spot - discounted_strike, 0.0)
    scaled_vol = volatility * np.sqrt(maturity)
    d1 = (np.log(spot / strike) + rate * maturity) / scaled_vol + scaled_vol / 2
    d2 = d1 - scaled_vol
    return float(spot * ndtr(d1) - discounted_strike * ndtr(d2))


def implied_volatility(price, spot, strike, maturity, rate):
    """Invert BS using a bracketed root; reject arbitrage-inconsistent prices."""
    lower = black_scholes_call(spot, strike, maturity, rate, 0.0)
    if not np.isfinite(price) or price < lower or price >= spot:
        raise ValueError(f"Price {price} outside call bounds [{lower}, {spot}).")
    if price == lower:
        return 0.0
    upper_sigma = 1.0
    while black_scholes_call(spot, strike, maturity, rate, upper_sigma) < price:
        upper_sigma *= 2
        if upper_sigma > 1024:
            raise ValueError("Could not bracket a finite implied volatility.")
    return brentq(lambda sigma: black_scholes_call(
        spot, strike, maturity, rate, sigma) - price,
        0.0, upper_sigma, xtol=1e-12)


spot, historical_vol = 253.52, 0.4475
quote_date, expiry = date(2026, 11, 20), date(2026, 11, 23)
days = (expiry - quote_date).days
maturity = days / 365.0

node_days = np.array([1.0, 7.0])
bill_yields = np.array([0.03888, 0.03930])
log_discounts = -np.log1p(bill_yields * node_days / 365.0)
rate = -np.interp(days, node_days, log_discounts) / maturity
rows = []
print("\nProblem 2: AMZN calls, quote 2026-11-20, expiry 2026-11-23")
print(f"Snapshot spot=${spot:.2f}; T={maturity:.8f} years; zero rate={rate:.4%}")
print(f"Looked-up 30-day historical volatility: {historical_vol:.2%}")
print("Timing: assumed 16:00 ET; fitted bill curve dated 2026-11-19.")
print("Asynchronous feeds and short maturity limit IV precision (see comments above).")
print(" Strike      bid      ask      mid       IV(mid)")
for strike, bid, ask in CALL_QUOTES:
    if not 0 < bid <= ask:
        raise ValueError("Invalid or crossed bid/ask quote.")
    mid = (bid + ask) / 2
    iv_bid, iv_mid, iv_ask = [implied_volatility(
        price, spot, strike, maturity, rate) for price in (bid, mid, ask)]
    repriced = black_scholes_call(spot, strike, maturity, rate, iv_mid)
    if abs(repriced - mid) > 1e-8:
        raise ArithmeticError("Implied-volatility repricing failed.")
    rows.append((strike, bid, ask, mid, iv_bid, iv_mid, iv_ask))
    print(f"{strike:7.2f} {bid:8.3f} {ask:8.3f} {mid:8.3f} {iv_mid:12.2%}")
table = np.array(rows)
np.savetxt(output_dir / "problem2_implied_volatility.csv", table,
           delimiter=",", comments="",
           header="strike,bid,ask,mid,iv_bid,iv_mid,iv_ask")
fig, ax = plt.subplots(figsize=(10, 6), layout="constrained")
ax.plot(table[:, 0], table[:, 5], "o-", label="Call midpoint implied volatility")
ax.fill_between(table[:, 0], table[:, 4], table[:, 6], alpha=0.2,
                label="Bid/ask implied volatility range")
ax.axvline(spot, color="black", ls="--", label=f"Snapshot spot: ${spot:.2f}")
ax.axhline(historical_vol, color="tab:red", ls=":", lw=2,
           label=f"30-day historical volatility: {historical_vol:.2%}")
ax.set(xlabel="Strike price K (USD)", ylabel="Annualized volatility",
       title=("Problem 2: AMZN call implied volatility\n"
              f"Quote {quote_date} | expiry {expiry} | T={days} calendar days | r={rate:.3%}"))
ax.yaxis.set_major_formatter(PercentFormatter(1.0))
ax.grid(alpha=0.25)
ax.legend(fontsize=9)
fig.savefig(output_dir / "problem2_implied_volatility.png", dpi=160)


# ===== PROBLEM 3 ====

# Independent random streams for each time step.
seed = 43
n_paths = 60000

dts = np.array([0.01, 0.0025, 0.000625])
streams = np.random.SeedSequence(seed).spawn(len(dts))
records = []
print(f"\nProblem 3: first exit of W from (-1,1), {n_paths:,} paths per grid")
print("       dt       E[tau]    SE(mean)    Var(tau)     SE(var)")
for dt, stream in zip(dts, streams):
    rng_exit = np.random.default_rng(stream)
    active = np.arange(n_paths)
    positions = np.zeros(n_paths)
    hits = np.empty(n_paths)
    step = 0

    while active.size:
        step += 1
        positions += rng_exit.normal(0, np.sqrt(dt), size=active.size)
        exited = np.abs(positions) >= 1
        hits[active[exited]] = step * dt
        active = active[~exited]
        positions = positions[~exited]

    mean, variance = hits.mean(), hits.var(ddof=1)
    mean_se = np.sqrt(variance / n_paths)
    variance_se = np.std((hits - mean)**2, ddof=1) / np.sqrt(n_paths)
    records.append((dt, mean, mean_se, variance, variance_se))
    print(f"{dt:9.6f} {mean:12.6f} {mean_se:11.6f}"
          f" {variance:12.6f} {variance_se:11.6f}")
table = np.array(records)
np.savetxt(output_dir / "problem3_exit_moments.csv", table, delimiter=",",
           comments="", header="dt,mean,mean_se,variance,variance_se")
design = np.column_stack((np.ones(len(dts)), np.sqrt(dts)))
intercept_weights = np.linalg.pinv(design)[0]
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
for ax, column, se_column, target, name in (
    (axes[0], 1, 2, 1.0, "Mean exit time"),
    (axes[1], 3, 4, 2.0 / 3.0, "Variance of exit time"),
):
    coefficients = np.linalg.lstsq(design, table[:, column], rcond=None)[0]
    estimate = coefficients[0]

    standard_error = np.sqrt(np.sum(
        intercept_weights**2 * table[:, se_column]**2))
    print(f"Zero-step extrapolated {name.lower()}: {estimate:.6f}"
          f" +/- {1.96 * standard_error:.6f} (approx. 95% MC interval)")
    xx = np.linspace(0.0, np.sqrt(dts.max()), 100)
    ax.errorbar(np.sqrt(dts), table[:, column],
                yerr=1.96 * table[:, se_column], fmt="o", capsize=4,
                label="Simulation, 95% MC intervals")
    ax.plot(xx, coefficients[0] + coefficients[1] * xx,
            label=r"Linear fit in $\sqrt{\Delta t}$")
    ax.axhline(target, color="black", ls="--", label=f"Exact check: {target:.6f}")
    ax.set(xlabel=r"$\sqrt{\Delta t}$", ylabel=name, title=name)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
fig.suptitle("Problem 3: Brownian exit-time moments and grid refinement")
fig.savefig(output_dir / "problem3_exit_time.png", dpi=160)
print("Theoretical check: E[tau]=1; E[tau^2]=5/3; Var(tau)=2/3.")
print("MC intervals exclude residual grid bias; extrapolation is approximate.")

print(f"\nFigures and CSV tables saved to {output_dir}")

plt.show()
