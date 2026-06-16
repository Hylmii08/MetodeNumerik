"""
Problem 11.9 - Numerical Methods for Engineers (Chapra & Canale)
================================================================
Recall from Problem 10.8 that the following system of equations
is designed to determine concentrations (the c's in g/m³) in a
series of coupled reactors (the right-hand sides are amounts of
mass input to each reactor in g/d):

  15c1 - 3c2 - c3           = 3800
  -3c1 + 18c2 - 6c3         = 1200
       -4c1 + 10c2 + 12c3   = 2350

Solve this problem using the Gauss-Seidel method to εs = 5%.
"""

import numpy as np
import matplotlib.pyplot as plt


def gauss_seidel(A, b, x0=None, es=5.0, lam=1.0, max_iter=100):
    """
    Gauss-Seidel iterative method with optional relaxation.

    Parameters
    ----------
    A       : coefficient matrix
    b       : RHS vector
    x0      : initial guess
    es      : stopping criterion in percent (e.g., 5.0 for 5%)
    lam     : relaxation parameter
    max_iter: maximum iterations

    Returns
    -------
    x       : solution
    n_iter  : number of iterations
    history : list of solution vectors per iteration
    ea_hist : list of max approximate errors per iteration
    """
    n = len(b)
    x = np.zeros(n) if x0 is None else np.array(x0, dtype=float)
    history = [x.copy()]
    ea_hist = []

    for it in range(1, max_iter + 1):
        x_old = x.copy()

        for i in range(n):
            sigma = sum(A[i, j] * x[j] for j in range(n) if j != i)
            x_gs = (b[i] - sigma) / A[i, i]
            x[i] = lam * x_gs + (1.0 - lam) * x_old[i]

        # Approximate percent relative errors
        errors = [abs((x[i] - x_old[i]) / x[i]) * 100
                  for i in range(n) if abs(x[i]) > 1e-12]
        ea = max(errors) if errors else 0.0
        ea_hist.append(ea)
        history.append(x.copy())

        print(f"  Iter {it:2d}: c1={x[0]:9.4f}, c2={x[1]:9.4f}, c3={x[2]:9.4f}  |  εa={ea:.4f}%")

        if ea < es:
            return x, it, history, ea_hist

    return x, max_iter, history, ea_hist


def main():
    print("=" * 60)
    print("Problem 11.9 — Gauss-Seidel: Reactor Concentration System")
    print("=" * 60)

    # Note: rearrange rows so diagonal is dominant
    # Original system:
    #  15c1 -  3c2 -  1c3 = 3800  (|15| > |-3|+|-1| = 4 ✓)
    #  -3c1 + 18c2 -  6c3 = 1200  (|18| > |-3|+|-6| = 9 ✓)
    #  -4c1 + 10c2 + 12c3 = 2350  (|12| > |-4|+|10| = 14 ✗ — NOT dominant!)
    # Rearrange row 3: swap with an available row (already ordered best we can)

    A = np.array([
        [ 15, -3,  -1],
        [ -3, 18,  -6],
        [ -4, 10,  12]   # Note: not strictly diagonally dominant
    ], dtype=float)
    b = np.array([3800.0, 1200.0, 2350.0])

    print("\n[A] =")
    print(A)
    print("{b} =", b)

    print("\nDiagonal dominance check:")
    for i in range(3):
        off = sum(abs(A[i, j]) for j in range(3) if j != i)
        dom = "✓ dominant" if abs(A[i, i]) > off else "✗ NOT dominant"
        print(f"  Row {i+1}: |{A[i,i]:.0f}| vs {off:.0f}  → {dom}")

    print("\n--- Gauss-Seidel Iteration (εs = 5%) ---")
    x, n_iter, history, ea_hist = gauss_seidel(A, b, es=5.0)

    print(f"\nSolution after {n_iter} iterations:")
    for i, ci in enumerate(x, 1):
        print(f"  c{i} = {ci:.4f} g/m³")

    # Exact solution
    x_exact = np.linalg.solve(A, b)
    print("\nExact solution (numpy):")
    for i, ci in enumerate(x_exact, 1):
        print(f"  c{i} = {ci:.4f} g/m³")

    # Plot convergence
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle("Problem 11.9 — Gauss-Seidel Convergence", fontsize=14)

    iters = range(1, len(history))
    for i, lbl in enumerate(['c1', 'c2', 'c3']):
        vals = [history[it][i] for it in iters]
        axes[0].plot(iters, vals, marker='o', label=lbl)
    axes[0].axhline(x_exact[0], color='gray', linestyle='--', alpha=0.5)
    axes[0].set_xlabel("Iteration")
    axes[0].set_ylabel("Concentration (g/m³)")
    axes[0].set_title("Concentration vs Iteration")
    axes[0].legend()
    axes[0].grid(True)

    axes[1].semilogy(range(1, len(ea_hist)+1), ea_hist, marker='s', color='tomato')
    axes[1].axhline(5.0, color='green', linestyle='--', label='εs = 5%')
    axes[1].set_xlabel("Iteration")
    axes[1].set_ylabel("Max Approximate Error (%)")
    axes[1].set_title("Convergence Error")
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()
    plt.savefig("prob_11_09_convergence.png", dpi=120)
    plt.show()
    print("\nPlot saved as prob_11_09_convergence.png")


if __name__ == "__main__":
    main()
