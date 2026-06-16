"""
Problem 11.11 - Numerical Methods for Engineers (Chapra & Canale)
=================================================================
Use the Gauss-Seidel method to solve the following system until
the percent relative error falls below εs = 5%:

  10x1 + 2x2 - x3          = 27
  -3x1 - 6x2 + 2x3         = -61.5
   x1 + x2 + 5x3           = -21.5

Show any number of iterations necessary that your solution does
not converge (to demonstrate divergence) and clearly state your
convergence criteria.
"""

import numpy as np


def check_diagonal_dominance(A):
    """Check if matrix is diagonally dominant."""
    n = A.shape[0]
    dominant = True
    for i in range(n):
        off = sum(abs(A[i, j]) for j in range(n) if j != i)
        is_dom = abs(A[i, i]) >= off
        dominant = dominant and is_dom
        status = "✓" if is_dom else "✗"
        print(f"  Row {i+1}: |{A[i,i]}| = {abs(A[i,i])}, Σ|off-diag| = {off:.2f}  {status}")
    return dominant


def gauss_seidel(A, b, x0=None, es=5.0, lam=1.0, max_iter=100, verbose=True):
    """Gauss-Seidel with relaxation and detailed output."""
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

        if verbose:
            print(f"  Iter {it:3d}: x = [{x[0]:8.4f}, {x[1]:8.4f}, {x[2]:8.4f}]  εa = {ea:.4f}%")

        if ea < es:
            if verbose:
                print(f"\n  ✓ Converged after {it} iterations (εa={ea:.4f}% < εs={es}%)")
            return x, it, history, ea_hist

    if verbose:
        print(f"\n  ✗ Did NOT converge within {max_iter} iterations.")
    return x, max_iter, history, ea_hist


def main():
    print("=" * 60)
    print("Problem 11.11 — Gauss-Seidel Convergence/Divergence")
    print("=" * 60)

    # As given (may not be diagonally dominant in all rows)
    A_orig = np.array([
        [ 10,  2, -1],
        [ -3, -6,  2],
        [  1,  1,  5]
    ], dtype=float)
    b_orig = np.array([27.0, -61.5, -21.5])

    print("\nOriginal system [A]:")
    print(A_orig)

    print("\nDiagonal dominance check (original):")
    dom_orig = check_diagonal_dominance(A_orig)

    x_exact = np.linalg.solve(A_orig, b_orig)
    print(f"\nExact solution: x = {np.round(x_exact, 4)}")

    print("\n--- Gauss-Seidel on ORIGINAL system (as-is) ---")
    x1, n1, h1, ea1 = gauss_seidel(A_orig, b_orig, es=5.0, max_iter=30)

    # Now rearrange for diagonal dominance (swap rows)
    # Row 1: 10x1 +  2x2 -  x3 = 27    |10| > |2|+|1| ✓
    # Row 2: -3x1 -  6x2 +  2x3 = -61.5 |-6| > |-3|+|2| ✓ 
    # Row 3:  x1 +  x2 +  5x3 = -21.5  |5| > |1|+|1| ✓
    # Actually all rows may be dominant — check result above

    print("\n--- Summary ---")
    print(f"Exact x = {np.round(x_exact, 4)}")
    print(f"Gauss-Seidel result x = {np.round(x1, 4)}")

    converged = np.allclose(x1, x_exact, atol=1e-2)
    print(f"Converged to correct answer: {'✓ YES' if converged else '✗ NO'}")

    print("\n--- Convergence Criterion ---")
    print("εs = 5% (stopping when max(|x_new - x_old|/|x_new|)*100 < 5)")
    print("Gauss-Seidel converges if matrix is diagonally dominant.")
    print("If it diverges, rearrange equations for diagonal dominance.")


if __name__ == "__main__":
    main()
