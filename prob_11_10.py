"""
Problem 11.10 - Numerical Methods for Engineers (Chapra & Canale)
=================================================================
Repeat Problem 11.9, but use Jacobi iteration instead of
Gauss-Seidel. Stop when εs = 5%.

System (reactor concentrations):
  15c1 -  3c2 -  c3 = 3800
  -3c1 + 18c2 - 6c3 = 1200
  -4c1 + 10c2 +12c3 = 2350
"""

import numpy as np
import matplotlib.pyplot as plt


def jacobi_iteration(A, b, x0=None, es=5.0, max_iter=200):
    """
    Jacobi iterative method.

    Parameters
    ----------
    A       : coefficient matrix
    b       : RHS vector
    x0      : initial guess (default zeros)
    es      : stopping criterion in percent
    max_iter: maximum iterations

    Returns
    -------
    x       : solution
    n_iter  : number of iterations performed
    history : list of x per iteration
    ea_hist : list of max approximate errors per iteration
    """
    n = len(b)
    x = np.zeros(n) if x0 is None else np.array(x0, dtype=float)
    history = [x.copy()]
    ea_hist = []

    for it in range(1, max_iter + 1):
        x_new = np.zeros(n)
        # Jacobi: use ONLY old values for all updates
        for i in range(n):
            sigma = sum(A[i, j] * x[j] for j in range(n) if j != i)
            x_new[i] = (b[i] - sigma) / A[i, i]

        errors = [abs((x_new[i] - x[i]) / x_new[i]) * 100
                  for i in range(n) if abs(x_new[i]) > 1e-12]
        ea = max(errors) if errors else 0.0
        ea_hist.append(ea)

        x = x_new.copy()
        history.append(x.copy())

        print(f"  Iter {it:3d}: c1={x[0]:9.4f}, c2={x[1]:9.4f}, c3={x[2]:9.4f}  |  εa={ea:.4f}%")

        if ea < es:
            return x, it, history, ea_hist

    return x, max_iter, history, ea_hist


def gauss_seidel(A, b, es=5.0, max_iter=200):
    """Gauss-Seidel for comparison."""
    n = len(b)
    x = np.zeros(n)
    history = [x.copy()]
    ea_hist = []

    for it in range(1, max_iter + 1):
        x_old = x.copy()
        for i in range(n):
            sigma = sum(A[i, j] * x[j] for j in range(n) if j != i)
            x[i] = (b[i] - sigma) / A[i, i]

        errors = [abs((x[i] - x_old[i]) / x[i]) * 100
                  for i in range(n) if abs(x[i]) > 1e-12]
        ea = max(errors) if errors else 0.0
        ea_hist.append(ea)
        history.append(x.copy())

        if ea < es:
            return x, it, history, ea_hist

    return x, max_iter, history, ea_hist


def main():
    print("=" * 60)
    print("Problem 11.10 — Jacobi vs Gauss-Seidel")
    print("         Reactor Concentration System")
    print("=" * 60)

    A = np.array([
        [ 15, -3,  -1],
        [ -3, 18,  -6],
        [ -4, 10,  12]
    ], dtype=float)
    b = np.array([3800.0, 1200.0, 2350.0])

    x_exact = np.linalg.solve(A, b)
    print(f"\nExact solution: c1={x_exact[0]:.4f}, c2={x_exact[1]:.4f}, c3={x_exact[2]:.4f}")

    print("\n--- Jacobi Iteration (εs = 5%) ---")
    x_j, n_j, hist_j, ea_j = jacobi_iteration(A, b, es=5.0)
    print(f"\nJacobi solution after {n_j} iterations:")
    for i, ci in enumerate(x_j, 1):
        print(f"  c{i} = {ci:.4f} g/m³")

    print("\n--- Gauss-Seidel (εs = 5%, for comparison) ---")
    x_gs, n_gs, hist_gs, ea_gs = gauss_seidel(A, b, es=5.0)
    print(f"\nGauss-Seidel solution after {n_gs} iterations:")
    for i, ci in enumerate(x_gs, 1):
        print(f"  c{i} = {ci:.4f} g/m³")

    print(f"\nComparison: Jacobi={n_j} iters, Gauss-Seidel={n_gs} iters")

    # Convergence plot
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle("Problem 11.10 — Jacobi vs Gauss-Seidel Convergence", fontsize=13)

    axes[0].semilogy(range(1, len(ea_j)+1), ea_j, 'b-o', label=f'Jacobi ({n_j} iters)')
    axes[0].semilogy(range(1, len(ea_gs)+1), ea_gs, 'r-s', label=f'Gauss-Seidel ({n_gs} iters)')
    axes[0].axhline(5.0, color='green', linestyle='--', label='εs = 5%')
    axes[0].set_xlabel("Iteration")
    axes[0].set_ylabel("Max Approximate Error (%)")
    axes[0].set_title("Convergence Comparison")
    axes[0].legend()
    axes[0].grid(True)

    # Solution trajectory for c1
    axes[1].plot([h[0] for h in hist_j], 'b-o', label='Jacobi c1')
    axes[1].plot([h[0] for h in hist_gs], 'r-s', label='G-S c1')
    axes[1].axhline(x_exact[0], color='gray', linestyle='--', label='Exact c1')
    axes[1].set_xlabel("Iteration")
    axes[1].set_ylabel("c1 value")
    axes[1].set_title("c1 Convergence Trajectory")
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()
    plt.savefig("prob_11_10_comparison.png", dpi=120)
    plt.show()
    print("\nPlot saved as prob_11_10_comparison.png")


if __name__ == "__main__":
    main()
