import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm

MU = 0.3
SIGMA = 0.5
S0 = 1.0
T = 1.0
K = 11
N = 2**K
M = 4000
rng = np.random.default_rng(42)
t = np.linspace(0, T, N + 1)


def gbm(mu, sigma, size):
    dt = T / N
    dW = np.sqrt(dt) * rng.standard_normal((size, N))
    W = np.concatenate((np.zeros((size, 1)), np.cumsum(dW, axis=1)), axis=1)
    return S0 * np.exp((mu - sigma**2 / 2) * t + sigma * W)

def estimate(prices):
    r = np.diff(np.log(prices), axis=-1)
    dt = T / r.shape[-1]
    sigma2 = np.var(r, axis=-1) / dt
    return np.mean(r, axis=-1) / dt + sigma2 / 2, np.sqrt(sigma2)

ns = 2**np.arange(K + 1)
strides = N // ns
sample_points = ns + 1
offsets = np.cumsum(ns) - ns
steps = np.repeat(strides, ns)
starts = (np.arange(ns.sum()) - np.repeat(offsets, ns)) * steps
ends = starts + steps


def estimate_all(prices):
    log_prices = np.log(prices)
    r = log_prices[..., ends] - log_prices[..., starts]
    total = log_prices[..., -1] - log_prices[..., 0]
    mean_r = total[..., None] / ns
    np.square(r, out=r)
    mean_r2 = np.add.reduceat(r, offsets, axis=-1) / ns
    var_r = np.maximum(mean_r2 - mean_r**2, 0.0)
    sigma2 = var_r / (T / ns)
    mu_hat = total[..., None] / T + sigma2 / 2
    return mu_hat, np.sqrt(sigma2)


# ===== Part (a) ====

# Parameter estimation from a single GBM path
path = gbm(MU, SIGMA, 1)[0]
mu_a, sigma_a = estimate_all(path)
mu_hat, sigma_hat = mu_a[-1], sigma_a[-1]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
ax1.semilogx(sample_points, mu_a, "o-", label="Estimated mu")
ax1.axhline(MU, linestyle="--", color="black", label="True mu")
ax1.set(xlabel="Number of sample points", ylabel="mu", title="(a) Drift")
ax1.legend()
ax2.semilogx(sample_points, sigma_a, "o-", label="Estimated sigma")
ax2.axhline(SIGMA, linestyle="--", color="black", label="True sigma")
ax2.set(xlabel="Number of sample points", ylabel="sigma", title="(a) Volatility")
ax2.legend()
fig.tight_layout()

print("(a) Single-path estimates:")
print(f"mu_hat = {mu_hat:.5f}, sigma_hat = {sigma_hat:.5f}")
# As the sampling grid gets finer on a fixed interval, quadratic variation gives a consistent estimator of sigma. However, the drift estimate retains
# the random term sigma*W(T)/T; denser sampling does not remove this error.
print("Sigma converges to the true volatility; mu need not converge to true mu when only the sampling frequency increases on a fixed interval.")

# ===== Part (b) ====

# Mean and standard deviation of estimates over a large ensemble
ensemble = gbm(MU, SIGMA, M)
mu_b, sigma_b = estimate_all(ensemble)
del ensemble

mean_mu = np.mean(mu_b, axis=0)
mean_sigma = np.mean(sigma_b, axis=0)
std_mu = np.std(mu_b, axis=0, ddof=1)
std_sigma = np.std(sigma_b, axis=0, ddof=1)
std_sigma_theory = mean_sigma / np.sqrt(2 * ns)
std_mu_limit = SIGMA / np.sqrt(T)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
ax1.loglog(ns, mean_mu, "o-", label="Mean of mu estimates")
ax1.loglog(ns, std_mu, "s-", label="Std of mu estimates")
ax1.axhline(MU, color="black", linestyle="--", label="True mu")
ax1.axhline(std_mu_limit, color="gray", linestyle=":", label="sigma/sqrt(T)")
ax1.set(
    xlabel="Number of sub-intervals N",
    ylabel="Mean / standard deviation",
    title="(b) Ensemble: drift"
)
ax1.legend()
ax2.loglog(ns[1:], mean_sigma[1:], "o-", label="Mean of sigma estimates")
ax2.loglog(ns[1:], std_sigma[1:], "s-", label="Std of sigma estimates")
ax2.loglog(ns[1:], std_sigma_theory[1:], "--", label="Theory: E(sigma_hat)/sqrt(2N)")
ax2.axhline(SIGMA, color="black", linestyle=":", label="True sigma")
ax2.set(
    xlabel="Number of sub-intervals N",
    ylabel="Mean / standard deviation",
    title="(b) Ensemble: volatility"
)
ax2.legend()
fig.tight_layout()

print("\n(b) Ensemble statistics at finest resolution:")
print(f"Mean mu: {mean_mu[-1]:.5f}, std mu: {std_mu[-1]:.5f}")
print(f"Mean sigma: {mean_sigma[-1]:.5f}, std sigma: {std_sigma[-1]:.5f}")
print(f"Empirical Var(sigma_hat): {std_sigma[-1]**2:.8f}")
print(f"Predicted Var(sigma_hat): {std_sigma_theory[-1]**2:.8f}")
print(f"Ratio empirical/theoretical: {(std_sigma[-1]/std_sigma_theory[-1])**2:.4f}")
print(f"Empirical Var(mu_hat): {std_mu[-1]**2:.5f}")
print(f"Limiting Var(mu_hat): {SIGMA**2/T:.5f}")
# The volatility variance decreases approximately as 1/N (std as 1/sqrt(N)).
# The drift variance instead tends to sigma^2/T, which is nonzero.
# More independent paths or a longer observation interval can improve drift
# estimation, but sampling a single fixed-duration path more densely cannot.


# ===== Part (c) ====

bootstrap = gbm(mu_hat, sigma_hat, M)
mu_c, sigma_c = estimate(bootstrap)
del bootstrap
mu_c_mean, sigma_c_mean = np.mean(mu_c), np.mean(sigma_c)
mu_c_std, sigma_c_std = np.std(mu_c, ddof=1), np.std(sigma_c, ddof=1)

def bootstrap_hist(ax, values, mean, std, true_value, fitted_value, name):
    ax.hist(values, bins=45, density=True, alpha=0.65, label="Bootstrap estimates")
    ax.axvspan(mean - std, mean + std, alpha=0.15, color="gray", label="Mean +/- 1 std")
    ax.axvline(mean, color="black", linestyle=":", label="Bootstrap mean")
    ax.axvline(true_value, color="red", linestyle="--", label="Original true value")
    ax.axvline(fitted_value, color="green", linestyle="-.", label="Estimate from (a)")
    ax.set(xlabel=name, ylabel="Density", title=f"(c) Bootstrap: {name}")
    ax.legend(fontsize=8)


fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
bootstrap_hist(ax1, mu_c, mu_c_mean, mu_c_std, MU, mu_hat, "mu")
bootstrap_hist(ax2, sigma_c, sigma_c_mean, sigma_c_std, SIGMA, sigma_hat, "sigma")
fig.tight_layout()

print("\n(c) Parametric bootstrap:")
print(f"mu: mean = {mu_c_mean:.5f}, std = {mu_c_std:.5f}")
print(f"sigma: mean = {sigma_c_mean:.5f}, std = {sigma_c_std:.5f}")

# ===== Part (d) ====

noise_std = 0.02
amplitude = 0.06
frequency = 173
path_gauss = path + rng.normal(0, noise_std, N + 1)
path_periodic = path + amplitude * np.sin(2 * np.pi * frequency * t / T)

paths_d = np.stack((path, path_gauss, path_periodic))
if np.any(paths_d <= 0):
    raise ValueError("Nonpositive observed price; reduce the noise amplitude.")

mu_d, sigma_d = estimate_all(paths_d)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
ax1.semilogx(sample_points, mu_d[0], "o-", label="Original")
ax1.semilogx(sample_points, mu_d[1], "s-", label="Gaussian noise")
ax1.semilogx(sample_points, mu_d[2], "^-", label="Periodic perturbation")
ax1.axhline(MU, color="black", linestyle="--", label="True mu")
ax1.set(xlabel="Number of sample points", ylabel="mu", title="(d) Drift")
ax1.legend()
ax2.semilogx(sample_points, sigma_d[0], "o-", label="Original")
ax2.semilogx(sample_points, sigma_d[1], "s-", label="Gaussian noise")
ax2.semilogx(sample_points, sigma_d[2], "^-", label="Periodic perturbation")
ax2.axhline(SIGMA, color="black", linestyle="--", label="True sigma")
ax2.set(xlabel="Number of sample points", ylabel="sigma", title="(d) Volatility")
ax2.legend()
fig.tight_layout()

print("\n(d) Estimates with perturbations at finest resolution:")
print("Original, Gaussian, periodic (in this order):")
print("mu:   ", np.round(mu_d[:, -1], 5))
print("sigma:", np.round(sigma_d[:, -1], 5))
# Independent observation noise introduces increments of approximately fixed variance as dt shrinks. Dividing by dt inflates the estimated volatility.
# A periodic perturbation can also inflate volatility at finite resolutions; its effect depends on sampling frequency (including aliasing).
# Unlike white observation noise, a smooth sinusoid has finite variation, so its own direct contribution to quadratic variation vanishes with sufficiently fine sampling.
# Inflation of sigma_hat^2 also increases mu_hat through the drift correction.


# ===== Part (e) ====

returns = np.diff(np.log(paths_d), axis=1)

standardized = (
    (returns - returns.mean(axis=1, keepdims=True))
    / returns.std(axis=1, keepdims=True)
)
ordered = np.sort(standardized, axis=1)
probabilities = (np.arange(N) + 0.5) / N
normal_quantiles = norm.ppf(probabilities)

fig, ax = plt.subplots(figsize=(7, 6))
ax.plot(normal_quantiles, ordered[0], ".", markersize=3, label="Original")
ax.plot(normal_quantiles, ordered[1], ".", markersize=3, label="Gaussian noise")
ax.plot(normal_quantiles, ordered[2], ".", markersize=3, label="Periodic perturbation")
ax.plot(normal_quantiles, normal_quantiles, "k--", label="Normal reference")
ax.set(
    xlabel="Theoretical standard normal quantiles",
    ylabel="Empirical standardized quantiles",
    title="(e) Normal QQ plot"
)
ax.legend()
fig.tight_layout()

qq_rmse = np.sqrt(np.mean((ordered - normal_quantiles)**2, axis=1))
print("\n(e) QQ deviation (RMSE from reference line):", np.round(qq_rmse, 5))
# The GBM returns should lie close to the normal reference. Gaussian observation noise may preserve approximate marginal normality, but taking logs of noisy prices does
# not exactly preserve a normal distribution.
# Periodic perturbations can alter the shape and tails, because they add an oscillating component.
# A QQ plot examines marginal distributions, not independence of the returns.
# The original returns have the smallest deviation from normality (RMSE = 0.02668), followed by the periodic perturbation (0.07695) and Gaussian observation noise (0.11263).

# ===== Part (f) ====

# Autocorrelation functions for the three log-return series
def autocorrelation(series, max_lag):
    centered = series - series.mean(axis=-1, keepdims=True)
    fft = np.fft.rfft(centered, n=2 * centered.shape[-1], axis=-1)
    cov = np.fft.irfft(fft * fft.conj(), n=2 * centered.shape[-1], axis=-1)
    return cov[..., :max_lag + 1] / cov[..., :1]


max_lag = 80
lags = np.arange(max_lag + 1)
acf = autocorrelation(returns, max_lag)

fig, ax = plt.subplots(figsize=(10, 4.5))
ax.plot(lags, acf[0], "o-", markersize=3, label="Original")
ax.plot(lags, acf[1], "s-", markersize=3, label="Gaussian noise")
ax.plot(lags, acf[2], "^-", markersize=3, label="Periodic perturbation")
ax.axhline(0, color="black", linewidth=0.8)
ax.axhline(
    1.96 / np.sqrt(N),
    color="gray",
    linestyle="--",
    label="White-noise 95% bounds"
)
ax.axhline(-1.96 / np.sqrt(N), color="gray", linestyle="--")
ax.set(
    xlabel="Lag (sample intervals)",
    ylabel="Autocorrelation",
    title="(f) Autocorrelation of log-returns"
)
ax.legend()
fig.tight_layout()

print("\n(f) Lag-1 autocorrelation (original, Gaussian, periodic):")
print("   ", np.round(acf[:, 1], 5))
print(f"    Approximate oscillation period: {N/frequency:.2f} sample intervals.")
# Independent GBM log-returns have autocorrelation close to zero at nonzero lags.
# Differencing independent observation noise gives adjacent returns a shared noise term with opposite signs, causing negative lag-1 autocorrelation.
# The periodic perturbation introduces oscillating autocorrelation, with a
# period corresponding to the frequency of the added sine wave.
# The original returns have near-zero lag-1 autocorrelation (0.03286).
# Gaussian observation noise produces negative autocorrelation (-0.44525), while the periodic perturbation produces strong positive lag-1 autocorrelation (0.77217) and an oscillating pattern across lags.

plt.show()
