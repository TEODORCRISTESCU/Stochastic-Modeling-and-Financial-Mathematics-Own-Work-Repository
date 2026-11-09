
import numpy as np
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from scipy.stats import norm


rng = np.random.default_rng(42)

# ======= PROBLEM 1 ====

N = 600
M = 5000
T = 1.0

dt = T / N
t = np.linspace(0, T, N + 1)

dW = rng.normal(0, np.sqrt(dt), size=(M, N))
W = np.column_stack((np.zeros(M), np.cumsum(dW, axis=1)))

mean_W = np.mean(W, axis=0)
std_W = np.std(W, axis=0)

plt.figure(figsize=(10, 6))

for i in range(10):
    plt.plot(t, W[i], alpha=0.5, linewidth=1)

plt.plot(t, mean_W, color="black", linewidth=2,
         label="Empirical mean")
plt.plot(t, std_W, color="red", linewidth=2,
         label="Empirical standard deviation")
plt.plot(t, -std_W, color="red", linestyle="--",
         label="Negative standard deviation")

plt.plot(t, np.sqrt(t), color="blue", linestyle=":",
         label="Theoretical standard deviation")

plt.xlabel("Time")
plt.ylabel("W(t)")
plt.title("Problem 1: Standard Brownian Motion")
plt.legend()
plt.grid(True)
plt.tight_layout()


# ======= PROBLEM 2 ====

#a)

N_gbm = 500
M = 5000
mu = 0.7
sigma = 0.4

dt_gbm = T / N_gbm
t_gbm = np.linspace(0, T, N_gbm + 1)

dW_gbm = rng.normal(
    0, np.sqrt(dt_gbm), size=(M, N_gbm)
)

W_gbm = np.column_stack((
    np.zeros(M),
    np.cumsum(dW_gbm, axis=1)
))

S_gbm = np.exp(
    (mu - 0.5 * sigma**2) * t_gbm
    + sigma * W_gbm
)

mean_gbm = np.mean(S_gbm, axis=0)
std_gbm = np.std(S_gbm, axis=0)

plt.figure(figsize=(10, 6))

for i in range(6):
    plt.plot(t_gbm, S_gbm[i], alpha=0.5)

plt.plot(t_gbm, mean_gbm, color="black",
         linewidth=2, label="Empirical mean")
plt.plot(t_gbm, std_gbm, color="red",
         linewidth=2, label="Empirical standard deviation")

plt.xlabel("Time")
plt.ylabel("Stock price")
plt.title("Problem 2(a): Geometric Brownian Motion")
plt.legend()
plt.grid(True)
plt.tight_layout()

# b)
N_bin = 600
dt_bin = T / N_bin
t_bin = np.linspace(0, T, N_bin + 1)

r = mu

u = np.exp(sigma * np.sqrt(dt_bin))
d = np.exp(-sigma * np.sqrt(dt_bin))

p = (np.exp(r * dt_bin) - d) / (u - d)

up_moves = rng.random((M, N_bin)) < p

factors = np.where(up_moves, u, d)

S_bin = np.column_stack((
    np.ones(M),
    np.cumprod(factors, axis=1)
))

mean_bin = np.mean(S_bin, axis=0)
std_bin = np.std(S_bin, axis=0)

plt.figure(figsize=(10, 6))

for i in range(6):
    plt.plot(t_bin, S_bin[i], alpha=0.5)

plt.plot(t_bin, mean_bin, color="black",
         linewidth=2, label="Empirical mean")
plt.plot(t_bin, std_bin, color="red",
         linewidth=2, label="Empirical standard deviation")

plt.xlabel("Time")
plt.ylabel("Stock price")
plt.title("Problem 2(b): Binomial Stock Price Paths")
plt.legend()
plt.grid(True)
plt.tight_layout()

# c)

plt.figure(figsize=(10, 6))

plt.plot(t_gbm, mean_gbm, color="blue",
         label="GBM mean")
plt.plot(t_bin, mean_bin, color="red", linestyle="--",
         label="Binomial mean")

plt.plot(t_gbm, std_gbm, color="green",
         label="GBM standard deviation")
plt.plot(t_bin, std_bin, color="orange", linestyle="--",
         label="Binomial standard deviation")

plt.xlabel("Time")
plt.ylabel("Value")
plt.title("Problem 2(c): GBM vs Binomial Model")
plt.legend()
plt.grid(True)
plt.tight_layout()

# ======= PROBLEM 3 ====

mu = 0.3
sigma = 0.7
r = mu
K = 0.8
T = 1.0
S0 = 1.0

d1 = (
    np.log(S0 / K)
    + (r + 0.5 * sigma**2) * T
) / (sigma * np.sqrt(T))

d2 = d1 - sigma * np.sqrt(T)

C_BS = (
    S0 * norm.cdf(d1)
    - K * np.exp(-r * T) * norm.cdf(d2)
)

M_max = 200000

Z = rng.normal(size=M_max)

S_T = S0 * np.exp(
    (mu - 0.5 * sigma**2) * T
    + sigma * np.sqrt(T) * Z
)

payoffs = np.exp(-r * T) * np.maximum(S_T - K, 0)

sample_sizes = np.unique(
    np.logspace(2, np.log10(M_max), 40).astype(int)
)

cumulative_payoffs = np.cumsum(payoffs)

MC_prices = (
    cumulative_payoffs[sample_sizes - 1]
    / sample_sizes
)

errors = np.abs(MC_prices - C_BS)

payoff_std = np.std(payoffs)
reference = payoff_std / np.sqrt(sample_sizes)

plt.figure(figsize=(10, 6))

plt.loglog(sample_sizes, errors, "o-",
           label="Absolute Monte Carlo error")
plt.loglog(sample_sizes, reference, "k--",
           label=r"Reference: $M^{-1/2}$")

plt.xlabel("Number of samples M")
plt.ylabel("Absolute error")
plt.title("Problem 3: Monte Carlo Convergence")
plt.legend()
plt.grid(True, which="both")
plt.tight_layout()

print("Problem 3:")
print(f"Black-Scholes price: {C_BS:.6f}")
print(f"Monte Carlo price:   {MC_prices[-1]:.6f}")
print(f"Absolute error:      {errors[-1]:.6f}")
print("Theoretical convergence rate: O(M^(-1/2))")

# ======= PROBLEM 4 ====

# a)
N = 10000
T = 1.0

dt = T / N
t = np.linspace(0, T, N + 1)

dW = rng.normal(0, np.sqrt(dt), size=N)

W = np.concatenate((
    [0.0], np.cumsum(dW)
))

ito = np.concatenate((
    [0.0],
    np.cumsum(W[:-1] * dW)
))

W_mid = 0.5 * (W[:-1] + W[1:])

stratonovich = np.concatenate((
    [0.0],
    np.cumsum(W_mid * dW)
))

plt.figure(figsize=(10, 6))

plt.plot(t, W, label="Brownian motion W(t)", alpha=0.7)
plt.plot(t, ito, label="Ito integral")
plt.plot(t, stratonovich, label="Stratonovich integral")

plt.xlabel("Time")
plt.ylabel("Value")
plt.title("Problem 4(a): Ito and Stratonovich Integrals")
plt.legend()
plt.grid(True)
plt.tight_layout()


# b)
difference = stratonovich - ito

plt.figure(figsize=(10, 6))

plt.plot(t, difference, label="Numerical difference")
plt.plot(t, 0.5 * t, "k--",
         label="Theoretical difference t/2")

plt.xlabel("Time")
plt.ylabel("Stratonovich - Ito")
plt.title("Problem 4(b): Difference Between Integrals")
plt.legend()
plt.grid(True)
plt.tight_layout()

print("\nProblem 4:")
print(f"Ito integral at T=1:          {ito[-1]:.6f}")
print(f"Stratonovich integral at T=1: {stratonovich[-1]:.6f}")
print(f"Difference:                   {difference[-1]:.6f}")
print(f"Theoretical difference:       {T / 2:.6f}")

plt.show()
