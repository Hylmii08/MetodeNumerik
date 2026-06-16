"""
Problem 11.12 - Numerical Methods for Engineers (Chapra & Canale)
=================================================================
Use the Gauss-Seidel method:
  (a) without relaxation
  (b) with relaxation (λ = 0.95)

to solve the following system to a tolerance of εs = 5%.
If necessary, rearrange the equations to achieve convergence:

  -3x1 + 12x2          = 50
   6x1 -  x2 -  x3     = 3
         -x2 + 9x3     = 40
"""

import numpy as np
import matplotlib.pyplot as plt


def gauss_seidel(A, b, x0=None, es=5.0, lam=1.0, max_iter=100):
    """Gauss-Seidel iterative method with optional relaxation."""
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
    print("Problem 11.12 — Gauss-Seidel with/without Relaxation")
    print("=" * 60)

    # Original system (may need rearranging)
    # -3x1 + 12x2        = 50
    #  6x1 -  x2 -  x3   = 3
    #        -x2 +  9x3  = 40

    A_orig = np.array([
        [-3, 12,  0],
        [ 6, -1, -1],
        [ 0, -1,  9]
    ], dtype=float)
    b_orig = np.array([50.0, 3.0, 40.0])

    print("\nOriginal system [A]:")
    print(A_orig)

    print("\nDiagonal dominance check (original):")
    for i in range(3):
        off = sum(abs(A_orig[i, j]) for j in range(3) if j != i)
        status = "✓" if abs(A_orig[i, i]) >= off else "✗ NOT dominant"
        print(f"  Row {i+1}: |{A_orig[i,i]}| vs {off:.2f}  {status}")

    # Rearrange: swap rows 1 and 2 for better diagonal dominance
    A = np.array([
        [ 6, -1, -1],
        [-3, 12,  0],
        [ 0, -1,  9]
    ], dtype=float)
    b = np.array([3.0, 50.0, 40.0])

    print("\nRearranged system [A] (for diagonal dominance):")
    print(A)
    print("\nDiagonal dominance check (rearranged):")
    for i in range(3):
        off = sum(abs(A[i, j]) for j in range(3) if j != i)
        status = "✓" if abs(A[i, i]) >= off else "✗"
        print(f"  Row {i+1}: |{A[i,i]}| vs {off:.2f}  {status}")

    x_exact = np.linalg.solve(A, b)
    print(f"\nExact solution: {np.round(x_exact, 4)}")

    # (a) Without relaxation
    print("\n--- (a) Without Relaxation (λ = 1.0) ---")
    x_a, n_a, hist_a, ea_a = gauss_seidel(A, b, es=5.0, lam=1.0)
    print(f"Solution: {np.round(x_a, 4)} in {n_a} iterations")

    # (b) With relaxation λ = 0.95
    print("\n--- (b) With Relaxation (λ = 0.95) ---")
    x_b, n_b, hist_b, ea_b = gauss_seidel(A, b, es=5.0, lam=0.95)
    print(f"Solution: {np.round(x_b, 4)} in {n_b} iterations")

    print(f"\nComparison: λ=1.0 → {n_a} iters, λ=0.95 → {n_b} iters")

    # Plot
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.semilogy(range(1, len(ea_a)+1), ea_a, 'b-o', label=f'λ=1.0 (no relax), {n_a} iters')
    ax.semilogy(range(1, len(ea_b)+1), ea_b, 'r-s', label=f'λ=0.95 (under-relax), {n_b} iters')
    ax.axhline(5.0, color='green', linestyle='--', label='εs = 5%')
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Max Approximate Error (%)")
    ax.set_title("Problem 11.12 — Convergence with/without Relaxation")
    ax.legend()
    ax.grid(True)
    plt.tight_layout()
    plt.savefig("prob_11_12_relaxation.png", dpi=120)
    plt.show()
    print("\nPlot saved as prob_11_12_relaxation.png")


if __name__ == "__main__":
    main()
