import numpy as np
import matplotlib.pyplot as plt
from scipy.special import binom, factorial, gammaln
from scipy.stats import norm

# ==== Problem 1 ====

def black_scholes_call(spot, strike, volatility, maturity, rate):
    d1 = (np.log(spot / strike) + (rate + volatility ** 2 / 2) * maturity) / (
        volatility * np.sqrt(maturity)
    )
    d2 = d1 - volatility * np.sqrt(maturity)
    return spot * norm.cdf(d1) - strike * np.exp(-rate * maturity) * norm.cdf(d2)


def binomial_call(spot, strike, volatility, maturity, rate, steps):
    dt = maturity / steps
    up = np.exp(volatility * np.sqrt(dt))
    down = np.exp(-volatility * np.sqrt(dt))
    probability_up = (np.exp(rate * dt) - down) / (up - down)
    discount = np.exp(-rate * dt)

    j = np.arange(steps + 1)
    terminal_prices = spot * up ** j * down ** (steps - j)
    option_values = np.maximum(terminal_prices - strike, 0.0)

    for _ in range(steps):
        option_values = discount * (
            probability_up * option_values[1:]
            + (1.0 - probability_up) * option_values[:-1]
        )
    return option_values[0]


def problem_1():
    spot, strike, volatility, maturity, rate = 1.0, 1.2, 0.5, 1.0, 0.03
    black_scholes_price = black_scholes_call(
        spot, strike, volatility, maturity, rate
    )

    steps = np.arange(20, 2001)
    tree_prices = np.array(
        [binomial_call(spot, strike, volatility, maturity, rate, n) for n in steps]
    )
    errors = np.abs(tree_prices - black_scholes_price)

    # fit each parity separately because lattice prices can alternate around the limit.
    even = steps % 2 == 0
    odd = ~even
    even_slope, even_intercept = np.polyfit(np.log(steps[even]), np.log(errors[even]), 1)
    odd_slope, odd_intercept = np.polyfit(np.log(steps[odd]), np.log(errors[odd]), 1)

    print("Problem 1")
    print(f"Black-Scholes call price: {black_scholes_price:.6f}")
    print(f"Estimated convergence exponent (even n): {even_slope:.4f}")
    print(f"Estimated convergence exponent (odd n):  {odd_slope:.4f}")
    print("The two nearly linear log-log branches show an error that is approximately O(1/n).")

    plt.figure(figsize=(8, 5))
    plt.loglog(steps[even], errors[even], ".", markersize=3, label="even n errors")
    plt.loglog(steps[odd], errors[odd], ".", markersize=3, label="odd n errors")
    plt.loglog(
        steps[even],
        np.exp(even_intercept) * steps[even] ** even_slope,
        "-",
        label=f"even fit (slope {even_slope:.3f})",
    )
    plt.loglog(
        steps[odd],
        np.exp(odd_intercept) * steps[odd] ** odd_slope,
        "-",
        label=f"odd fit (slope {odd_slope:.3f})",
    )
    plt.title("Problem 1: Binomial-tree error versus number of steps")
    plt.xlabel("Number of binomial steps, n")
    plt.ylabel("Absolute error relative to Black-Scholes")
    plt.legend()
    plt.grid(True, which="both", alpha=0.3)

    return black_scholes_price, even_slope, odd_slope


# ==== Problem 2 ====

def stirling_approximation(n):
    """Return sqrt(2*pi*n) * (n/e)^n for a positive integer n."""
    return np.sqrt(2.0 * np.pi * n) * (n / np.e) ** n


def stirling_relative_error(n):
    """Return (n! - Stirling(n)) / Stirling(n), without overflow for large n."""
    if n <= 170:
        exact_value = factorial(n, exact=False)
        approximate_value = stirling_approximation(n)
        return (exact_value - approximate_value) / approximate_value

    log_exact = gammaln(n + 1)
    log_stirling = 0.5 * np.log(2.0 * np.pi * n) + n * (np.log(n) - 1.0)
    return np.expm1(log_exact - log_stirling)


def problem_2():
    values = np.arange(1, 1001)
    relative_errors = np.array([stirling_relative_error(n) for n in values])

    fit_values = values[values >= 20]
    fit_errors = relative_errors[values >= 20]
    slope, intercept = np.polyfit(np.log(fit_values), np.log(fit_errors), 1)

    print("\nProblem 2")
    print(f"Relative error at n = 10:   {stirling_relative_error(10):.6e}")
    print(f"Relative error at n = 1000: {stirling_relative_error(1000):.6e}")
    print(f"Estimated log-log slope: {slope:.4f}")
    print("The slope is close to -1, supporting the leading correction 1/(12n).")

    plt.figure(figsize=(8, 5))
    plt.loglog(values, relative_errors, label="relative error")
    plt.loglog(
        fit_values,
        np.exp(intercept) * fit_values ** slope,
        "--",
        label=f"fit for n >= 20 (slope {slope:.3f})",
    )
    plt.loglog(values, 1.0 / (12.0 * values), ":", label="1/(12n)")
    plt.title("Problem 2: Relative error of Stirling's approximation")
    plt.xlabel("n")
    plt.ylabel("(n! - Stirling(n)) / Stirling(n)")
    plt.legend()
    plt.grid(True, which="both", alpha=0.3)

    return slope

# ==== Problem 3 ====


def rescaled_binomial(n, probability):
    q = 1.0 - probability
    j = np.arange(n + 1)
    probabilities = binom(n, j) * probability ** j * q ** (n - j)
    scale = np.sqrt(n * probability * q)
    x_values = (j - n * probability) / scale
    y_values = scale * probabilities
    return x_values, y_values


def problem_3():
    for probability in (0.2, 0.5):
        plt.figure(figsize=(8, 5))
        for n, marker in ((10, "o"), (100, "s")):
            x_values, y_values = rescaled_binomial(n, probability)
            plt.plot(
                x_values,
                y_values,
                marker,
                markersize=4,
                linestyle="None",
                label=f"rescaled binomial, n = {n}",
            )

        smooth_x = np.linspace(-4.5, 4.5, 600)
        plt.plot(smooth_x, norm.pdf(smooth_x), "k-", label="standard Gaussian density")
        plt.title(f"Problem 3: Gaussian approximation of Binomial(n, p={probability})")
        plt.xlabel(r"$x_j = (j - np) / \sqrt{np(1-p)}$")
        plt.ylabel(r"$y_j = \sqrt{np(1-p)}\, b(j,n;p)$")
        plt.legend()
        plt.grid(True, alpha=0.3)

    print("\nProblem 3")
    print("For n = 100 the rescaled points are closer to the Gaussian curve than for n = 10.")
    print("p = 0.5 is symmetric; p = 0.2 is skewed, especially when n is small.")

# ==== Problem 4 =====


def problem_4():
    sample_count, n, probability = 10_000, 100, 0.5
    np.random.seed(2026)  # fixed seed to make the result reproducible.
    binomial_samples = np.random.binomial(n, probability, sample_count)
    sample_mean = np.mean(binomial_samples)
    sample_std = np.std(binomial_samples)
    standardized_binomial = (binomial_samples - sample_mean) / sample_std
    normal_samples = np.random.normal(0.0, 1.0, sample_count)

    sorted_normal = np.sort(normal_samples)
    sorted_binomial = np.sort(standardized_binomial)

    print("\nProblem 4")
    print(f"Binomial sample mean: {sample_mean:.6f}")
    print(f"Binomial sample standard deviation: {sample_std:.6f}")
    print("The QQ points are near the diagonal, while horizontal steps reveal the discrete binomial values.")

    plt.figure(figsize=(6.5, 6.5))
    plt.plot(sorted_normal, sorted_binomial, ".", markersize=2, alpha=0.45, label="QQ points")
    limits = np.array([min(sorted_normal[0], sorted_binomial[0]), max(sorted_normal[-1], sorted_binomial[-1])])
    plt.plot(limits, limits, "r-", linewidth=2, label="y = x")
    plt.title("Problem 4: QQ plot, standardized binomial vs. normal")
    plt.xlabel("Sorted standard normal samples")
    plt.ylabel("Sorted standardized binomial samples")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.axis("equal")


def main():
    black_scholes_price, even_slope, odd_slope = problem_1()
    stirling_slope = problem_2()
    problem_3()
    problem_4()

    print("\nSummary")
    print(f"1. The tree approaches Black-Scholes ({black_scholes_price:.6f}); parity-fit exponents are {even_slope:.3f} and {odd_slope:.3f}.")
    print(f"2. Stirling's relative-error slope is {stirling_slope:.3f}, close to -1.")
    print("3. The standardized binomial distribution becomes more Gaussian as n increases.")
    print("4. The QQ plot is near y = x, with discrete steps from the binomial support.")

    # Problem 1: CRR prices converge approximately as O(1/n), with parity oscillations
    # Problem 2: the leading relative error is approximately 1/(12n)
    # Problem 3: the central limit theorem improves the Gaussian approximation as n grows
    # Problem 4: standardized Binomial(100, 0.5) is close to normal but remains discrete
    plt.show()


if __name__ == "__main__":
    main()
