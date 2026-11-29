import numpy as np
import matplotlib.pyplot as plt
from math import erf


def main():
    ## Parameters
    T = 1.0
    N = 1000
    M = 3000

    dt = T / N
    t = np.linspace(0, T, N + 1)

    mu = 0.5
    sigma = 0.4
    X0 = 1.0

    # Use the same Brownian increments for both c values
    rng = np.random.default_rng(42)

    dW = rng.normal(
        loc=0.0,
        scale=np.sqrt(dt),
        size=(M, N)
    )
    # Simulation function + plots the paths

    for c in (0.0, 1.0):
        X = np.empty((M, N + 1))
        X[:, 0] = X0

        for i in range(N):
            current_X = X[:, i]

            drift = (
                mu
                * (1 - c * np.log(current_X))
                * current_X
            )

            diffusion = sigma * current_X

            X[:, i + 1] = (
                current_X
                + drift * dt
                + diffusion * dW[:, i]
            )

        # Empirical statistics across all paths
        Xmean = np.mean(X, axis=0)
        Xstd = np.std(X, axis=0)

        # Plot ten sample paths
        plt.figure(figsize=(10, 6))

        for path in range(10):
            plt.plot(
                t,
                X[path, :],
                color="gray",
                linestyle=":",
                alpha=0.8,
                label="10 sample paths" if path == 0 else None
            )

        # Empirical mean
        plt.plot(
            t,
            Xmean,
            color="blue",
            linewidth=2,
            label="Empirical mean"
        )

        # Mean plus/minus one standard deviation
        plt.plot(
            t,
            Xmean + Xstd,
            color="red",
            linestyle="--",
            linewidth=2,
            label="Mean ± standard deviation"
        )

        plt.plot(
            t,
            Xmean - Xstd,
            color="red",
            linestyle="--",
            linewidth=2
        )

        plt.xlabel("Time")
        plt.ylabel("X(t)")

        plt.title(
            "Exponential Ornstein-Uhlenbeck process "
            f"with c = {c}"
        )

        plt.grid(True)
        plt.legend()
        plt.tight_layout()

        # Save the plot for submission
        plt.savefig(
            f"exponential_ou_c_{c}.png",
            dpi=300
        )

        plt.show()

    # Problem 1 plots

    # When c = 0, the SDE becomes just normal geometric Brownian motion => there is no mean-reverting term, so the simulated paths can move increasingly more far apart

    S0 = 100.0
    K = 100.0
    T = 1.0
    r = 0.05
    sigma = 0.20
    x_min = np.log(K) - 2.0
    x_max = np.log(K) + 2.0
    normal_cdf = np.vectorize(lambda z: 0.5 * (1.0 + erf(z / np.sqrt(2.0))))

    d1 = (np.log(S0 / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    exact_price = S0 * normal_cdf(d1) - K * np.exp(-r * T) * normal_cdf(d2)

    explicit_results = {}
    for name, nt in (("stable", 400), ("unstable", 20)):
        nx = 201
        x = np.linspace(x_min, x_max, nx)
        dx = x[1] - x[0]
        dt = T / nt
        stock = np.exp(x)
        value = np.maximum(stock - K, 0.0)
        a = 0.5 * sigma**2
        b = r - 0.5 * sigma**2
        left = dt * (a / dx**2 - b / (2.0 * dx))
        centre = 1.0 - dt * (2.0 * a / dx**2 + r)
        right = dt * (a / dx**2 + b / (2.0 * dx))

        for step in range(nt):
            tau = (step + 1) * dt
            next_value = value.copy()
            next_value[1:-1] = (
                left * value[:-2]
                + centre * value[1:-1]
                + right * value[2:]
            )
            next_value[0] = 0.0
            next_value[-1] = np.exp(x_max) - K * np.exp(-r * tau)
            value = next_value

        explicit_results[name] = (
            stock,
            value,
            np.interp(np.log(S0), x, value),
            dx,
            dt,
            sigma**2 * dt / dx**2,
        )

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for axis, name, title in zip(
        axes,
        ("stable", "unstable"),
        ("Stable explicit mesh", "Unstable explicit mesh"),
    ):
        stock, value = explicit_results[name][0:2]
        d1 = (np.log(stock / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)
        exact = stock * normal_cdf(d1) - K * np.exp(-r * T) * normal_cdf(d2)
        axis.plot(stock, exact, "k--", label="Black--Scholes")
        axis.plot(stock, value, label=f"Explicit: {400 if name == 'stable' else 20} time steps")
        axis.set_title(title)
        axis.set_xlim(40.0, 180.0)
        axis.set_xlabel("Stock price S")
        axis.set_ylabel("Call value")
        axis.grid(alpha=0.3)
        axis.legend()

    fig.tight_layout()
    fig.savefig("problem3_explicit_stability.png", dpi=180)
    plt.close(fig)

    mesh_sizes = np.array([50, 100, 200, 400])
    errors = []
    final_stock = None
    final_value = None
    implicit_price = None

    for n in mesh_sizes:
        nx = n + 1
        nt = n
        x = np.linspace(x_min, x_max, nx)
        dx = x[1] - x[0]
        dt = T / nt
        stock = np.exp(x)
        value = np.maximum(stock - K, 0.0)
        a = 0.5 * sigma**2
        b = r - 0.5 * sigma**2
        lower_value = -dt * (a / dx**2 - b / (2.0 * dx))
        diagonal_value = 1.0 + dt * (2.0 * a / dx**2 + r)
        upper_value = -dt * (a / dx**2 + b / (2.0 * dx))
        size = nx - 2
        lower = np.full(size - 1, lower_value)
        upper = np.full(size - 1, upper_value)
        original_diagonal = np.full(size, diagonal_value)

        for step in range(nt):
            tau = (step + 1) * dt
            rhs = value[1:-1].copy()
            rhs[-1] -= upper_value * (np.exp(x_max) - K * np.exp(-r * tau))
            diagonal = original_diagonal.copy()

            for i in range(1, size):
                factor = lower[i - 1] / diagonal[i - 1]
                diagonal[i] -= factor * upper[i - 1]
                rhs[i] -= factor * rhs[i - 1]

            interior = np.empty(size)
            interior[-1] = rhs[-1] / diagonal[-1]
            for i in range(size - 2, -1, -1):
                interior[i] = (rhs[i] - upper[i] * interior[i + 1]) / diagonal[i]

            value[0] = 0.0
            value[-1] = np.exp(x_max) - K * np.exp(-r * tau)
            value[1:-1] = interior

        numerical_price = np.interp(np.log(S0), x, value)
        errors.append(abs(numerical_price - exact_price))
        final_stock = stock
        final_value = value
        implicit_price = numerical_price

    d1 = (
        np.log(final_stock / K) + (r + 0.5 * sigma**2) * T
    ) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    exact = final_stock * normal_cdf(d1) - K * np.exp(-r * T) * normal_cdf(d2)

    plt.figure(figsize=(7, 4.5))
    plt.plot(final_stock, exact, "k--", label="Black--Scholes")
    plt.plot(final_stock, final_value, label="Implicit finite difference")
    plt.xlim(40.0, 180.0)
    plt.xlabel("Stock price S")
    plt.ylabel("Call value")
    plt.title("Implicit finite-difference price")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("problem3_implicit.png", dpi=180)
    plt.close()

    errors = np.asarray(errors)
    h = 1.0 / mesh_sizes
    order = np.polyfit(np.log(h), np.log(errors), 1)[0]

    plt.figure(figsize=(6.5, 4.5))
    plt.loglog(h, errors, "o-", label="Observed error")
    plt.loglog(h, errors[-1] * h / h[-1], "k--", label="First-order reference")
    plt.xlabel("Mesh size proportional to 1/N")
    plt.ylabel("Absolute error at S0")
    plt.title(f"Implicit convergence: estimated order {order:.2f}")
    plt.grid(which="both", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("problem3_convergence.png", dpi=180)
    plt.close()

    stable = explicit_results["stable"]
    unstable = explicit_results["unstable"]
    print(f"Black--Scholes price:       {float(exact_price):.6f}")
    print(f"Stable explicit price:     {stable[2]:.6f}")
    print(f"Implicit price:            {implicit_price:.6f}")
    print(f"Stable ratio:              {stable[5]:.3f}")
    print(f"Unstable ratio:            {unstable[5]:.3f}")
    print(f"Unstable minimum:          {np.min(unstable[1]):.3e}")
    print(f"Unstable maximum:          {np.max(unstable[1]):.3e}")
    print(f"Estimated convergence:     {order:.3f}")


if __name__ == "__main__":
    main()
