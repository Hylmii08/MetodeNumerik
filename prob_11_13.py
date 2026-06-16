"""
Problem 11.13 - Numerical Methods for Engineers (Chapra & Canale)
=================================================================
Use the Gauss-Seidel method:
  (a) without relaxation
  (b) with relaxation (λ = 1.2)

to solve the following system to a tolerance of εs = 5%.
If necessary, rearrange the equations to achieve convergence:

  -2x1 -  6x2 -  x3 = -38
  -3x1 -  x2 + 7x3  = -34
  -8x1 -  x2 - 2x3  = -20
"""

import numpy as np
import matplotlib.pyplot as plt


def gauss_seidel(A, b, x0=None, es=5.0, lam=1.0, max_iter=200):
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
    print("Problem 11.13 — Gauss-Seidel with/without Relaxation (λ=1.2)")
    print("=" * 60)

    # Original system:
    # -2x1 - 6x2 -  x3 = -38
    # -3x1 -  x2 + 7x3 = -34
    # -8x1 -  x2 - 2x3 = -20

    A_orig = np.array([
        [-2, -6, -1],
        [-3, -1,  7],
        [-8, -1, -2]
    ], dtype=float)
    b_orig = np.array([-38.0, -34.0, -20.0])

    print("\nOriginal system [A]:")
    print(A_orig)

    print("\nDiagonal dominance check (original):")
    for i in range(3):
        off = sum(abs(A_orig[i, j]) for j in range(3) if j != i)
        status = "✓" if abs(A_orig[i, i]) >= off else "✗ NOT dominant"
        print(f"  Row {i+1}: |{A_orig[i,i]}| vs {off:.2f}  {status}")

    # Rearrange so each pivot has largest |value| in its column
    # Best arrangement: row3→row1, row2→row2, row1→row3
    # Row with |-8| for x1, row with |7| for x3, row with |-6| for x2
    A = np.array([
        [-8, -1, -2],   # dominant for x1
        [-2, -6, -1],   # dominant for x2
        [-3, -1,  7],   # dominant for x3
    ], dtype=float)
    b = np.array([-20.0, -38.0, -34.0])

    print("\nRearranged system:")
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
    print(f"x = {np.round(x_a, 4)}, iterations = {n_a}")

    # (b) With overrelaxation λ = 1.2
    print("\n--- (b) With Overrelaxation (λ = 1.2) ---")
    x_b, n_b, hist_b, ea_b = gauss_seidel(A, b, es=5.0, lam=1.2)
    print(f"x = {np.round(x_b, 4)}, iterations = {n_b}")

    print(f"\nComparison: λ=1.0 → {n_a} iters, λ=1.2 → {n_b} iters")

    # Plot
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.semilogy(range(1, len(ea_a)+1), ea_a, 'b-o', label=f'λ=1.0 (no relax), {n_a} iters')
    ax.semilogy(range(1, len(ea_b)+1), ea_b, 'r-s', label=f'λ=1.2 (over-relax), {n_b} iters')
    ax.axhline(5.0, color='green', linestyle='--', label='εs = 5%')
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Max Approximate Error (%)")
    ax.set_title("Problem 11.13 — Convergence (λ=1.0 vs λ=1.2)")
    ax.legend()
    ax.grid(True)
    plt.tight_layout()
    plt.savefig("prob_11_13_relaxation.png", dpi=120)
    plt.show()
    print("\nPlot saved as prob_11_13_relaxation.png")


if __name__ == "__main__":
    main()
