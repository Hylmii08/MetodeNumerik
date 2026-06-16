"""
Problem 11.8 - Numerical Methods for Engineers (Chapra & Canale)
================================================================
Use the Gauss-Seidel method to solve the tridiagonal system from
Problem 11.1 (εs = 5%). Use overrelaxation with λ = 1.2.

System:
  0.8 x1 - 0.4 x2             = 41
 -0.4 x1 + 0.8 x2 - 0.4 x3   = 25
         -0.4 x2 + 0.8 x3     = 105
"""

import numpy as np


def gauss_seidel(A, b, x0=None, es=0.05, lam=1.0, max_iter=100):
    """
    Gauss-Seidel iterative method with optional overrelaxation.

    Parameters
    ----------
    A       : coefficient matrix (n x n)
    b       : right-hand side (n,)
    x0      : initial guess (default zeros)
    es      : stopping criterion (percent relative error, fraction)
    lam     : relaxation parameter (1.0 = no relaxation)
    max_iter: maximum iterations

    Returns
    -------
    x       : solution array
    iterations : number of iterations performed
    history : list of x arrays per iteration
    """
    n = len(b)
    x = np.zeros(n) if x0 is None else np.array(x0, dtype=float)
    history = [x.copy()]

    for it in range(1, max_iter + 1):
        x_old = x.copy()
        for i in range(n):
            sigma = sum(A[i, j] * x[j] for j in range(n) if j != i)
            x_new_i = (b[i] - sigma) / A[i, i]
            # Apply relaxation
            x[i] = lam * x_new_i + (1.0 - lam) * x_old[i]

        history.append(x.copy())

        # Check convergence (percent relative error on all elements)
        errors = []
        for i in range(n):
            if abs(x[i]) > 1e-14:
                errors.append(abs((x[i] - x_old[i]) / x[i]) * 100)
        ea = max(errors) if errors else 0.0

        print(f"  Iter {it:3d}: x = {np.round(x, 6)}, max εa = {ea:.4f}%")

        if ea < es * 100:
            print(f"\n  Converged in {it} iterations (εa = {ea:.4f}% < εs = {es*100:.1f}%)")
            return x, it, history

    print(f"\n  Did NOT converge in {max_iter} iterations!")
    return x, max_iter, history


def main():
    print("=" * 60)
    print("Problem 11.8 — Gauss-Seidel with Overrelaxation (λ=1.2)")
    print("=" * 60)

    A = np.array([
        [ 0.8, -0.4,  0.0],
        [-0.4,  0.8, -0.4],
        [ 0.0, -0.4,  0.8]
    ])
    b = np.array([41.0, 25.0, 105.0])

    # Check diagonal dominance
    print("\nDiagonal dominance check:")
    for i in range(len(b)):
        off = sum(abs(A[i, j]) for j in range(len(b)) if j != i)
        status = "✓" if abs(A[i, i]) >= off else "✗"
        print(f"  Row {i+1}: |A[{i+1},{i+1}]| = {abs(A[i,i]):.3f}, "
              f"sum off-diag = {off:.3f}  {status}")

    # Without overrelaxation (λ=1.0)
    print("\n--- Without Relaxation (λ = 1.0) ---")
    x1, it1, _ = gauss_seidel(A, b, es=0.05, lam=1.0)
    print(f"\nSolution: {np.round(x1, 6)} in {it1} iterations")

    # With overrelaxation (λ=1.2)
    print("\n--- With Overrelaxation (λ = 1.2) ---")
    x2, it2, _ = gauss_seidel(A, b, es=0.05, lam=1.2)
    print(f"\nSolution: {np.round(x2, 6)} in {it2} iterations")

    # Exact solution
    x_exact = np.linalg.solve(A, b)
    print(f"\nExact solution (numpy): {np.round(x_exact, 6)}")


if __name__ == "__main__":
    main()
