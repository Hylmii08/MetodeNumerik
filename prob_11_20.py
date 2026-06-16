"""
Problem 11.20 - Numerical Methods for Engineers (Chapra & Canale)
=================================================================
Repeat Problem 11.19, but for the case of a Vandermonde matrix
(see Prob. 10.17) where x1 = 4, x2 = 3, x3 = 2, x4 = 1, x5 = 10.

The Vandermonde matrix V is defined as:
  V[i,j] = x_i^(n-j)  for i,j = 1..n

Solve the system and analyze the condition number.
"""

import numpy as np


def vandermonde_matrix(x):
    """
    Build Vandermonde matrix from vector x.
    V[i,j] = x[i]^(n-1-j) for standard form,
    or equivalently np.vander(x) gives [x^(n-1), x^(n-2), ..., x^0]
    """
    return np.vander(x)  # shape (n, n)


def main():
    print("=" * 60)
    print("Problem 11.20 — Vandermonde Matrix System")
    print("=" * 60)

    # x values as given: x1=4, x2=3, x3=2, x4=1, x5=10
    x = np.array([4.0, 3.0, 2.0, 1.0, 10.0])
    n = len(x)

    V = vandermonde_matrix(x)

    print(f"\nx = {x}")
    print(f"\nVandermonde matrix V ({n}×{n}):")
    print("V[i,j] = x[i]^(n-1-j)")
    print(V)

    # RHS: sum of each row
    b = np.sum(V, axis=1)
    print(f"\nRHS b (sum of each row): {b}")
    print("Expected solution: all x_i = 1 (if b = V * [1,1,...,1])")

    # Solve
    x_sol = np.linalg.solve(V, b)
    print(f"\nSolution x: {np.round(x_sol, 6)}")
    print(f"Expected:   {np.ones(n)}")

    error = x_sol - np.ones(n)
    print(f"Error:      {np.round(error, 8)}")
    print(f"Max |error|: {np.max(np.abs(error)):.6e}")

    # Condition numbers
    cond_2   = np.linalg.cond(V, 2)
    cond_inf = np.linalg.cond(V, np.inf)

    print(f"\nCondition Numbers:")
    print(f"  Cond (2-norm):    {cond_2:.6e}")
    print(f"  Cond (∞-norm):    {cond_inf:.6e}")

    digits_lost = np.log10(cond_2)
    print(f"\nExpected digits lost: log10(cond₂) ≈ {digits_lost:.1f}")

    # Inverse
    V_inv = np.linalg.inv(V)
    print(f"\nV⁻¹ (first 3 rows, 3 cols):")
    print(np.round(V_inv[:3, :3], 6))

    # Sensitivity analysis
    print("\n--- Sensitivity to RHS Perturbation ---")
    b_pert = b.copy()
    b_pert[0] += 1e-4
    x_pert = np.linalg.solve(V, b_pert)
    delta_x = x_pert - x_sol
    print(f"δb[0] = 1e-4  →  max|δx| = {np.max(np.abs(delta_x)):.4e}")

    print("\n--- Summary ---")
    print(f"Vandermonde matrix (n={n}) condition number: {cond_2:.4e}")
    print(f"Digits of precision lost: ≈{digits_lost:.1f}")
    if cond_2 > 1e10:
        print("⚠ Matrix is ILL-CONDITIONED — results may be unreliable!")
    else:
        print("Matrix is relatively well-conditioned.")


if __name__ == "__main__":
    main()
