"""
Problem 11.19 - Numerical Methods for Engineers (Chapra & Canale)
=================================================================
Use MATLAB or Mathcad software to determine the scaled condition
number for a 10-dimensional Hilbert matrix. How many digits of
precision are expected to be lost due to ill-conditioning?
Determine the solution for this system when each element of the
right-hand side {b} consists of the summation of the coefficients
in its row. Solve for the case where errors = one, compare the
resulting errors with those expected based on the condition number.
"""

import numpy as np
from scipy.linalg import hilbert


def scaled_condition_number(A):
    """
    Compute scaled condition number.
    Scale: divide each row by its maximum element.
    Then cond = ||A_scaled||_∞ * ||A_scaled^{-1}||_∞
    """
    n = A.shape[0]
    # Scale each row by its max absolute value
    scale = np.max(np.abs(A), axis=1)
    A_scaled = A / scale[:, np.newaxis]

    A_inv_scaled = np.linalg.inv(A_scaled)
    norm_A = np.max(np.sum(np.abs(A_scaled), axis=1))
    norm_Ainv = np.max(np.sum(np.abs(A_inv_scaled), axis=1))

    return norm_A * norm_Ainv, A_scaled


def main():
    print("=" * 60)
    print("Problem 11.19 — 10×10 Hilbert Matrix Condition Number")
    print("=" * 60)

    n = 10
    H = hilbert(n)

    print(f"\nHilbert matrix H[{n}x{n}]:")
    print(f"H[i,j] = 1/(i+j-1),  i,j = 1..{n}")
    print(f"\nFirst 4 rows:")
    print(np.round(H[:4, :4], 6))

    # Condition numbers
    cond_2    = np.linalg.cond(H, 2)
    cond_inf  = np.linalg.cond(H, np.inf)
    cond_1    = np.linalg.cond(H, 1)
    cond_sc, H_sc = scaled_condition_number(H)

    print(f"\nCondition Numbers:")
    print(f"  Cond (2-norm / spectral):   {cond_2:.6e}")
    print(f"  Cond (∞-norm / row-sum):    {cond_inf:.6e}")
    print(f"  Cond (1-norm / col-sum):    {cond_1:.6e}")
    print(f"  Cond (scaled ∞-norm):       {cond_sc:.6e}")

    digits_lost = np.log10(cond_2)
    print(f"\nExpected digits of precision lost: log10(cond) ≈ {digits_lost:.1f}")
    print(f"If using double precision (~15 digits), reliable digits ≈ {15 - digits_lost:.1f}")

    # RHS: each element = sum of row coefficients
    b = np.sum(H, axis=1)
    print(f"\nRHS b (sum of each row): {np.round(b, 6)}")
    print("Expected solution: all x_i = 1")

    x = np.linalg.solve(H, b)
    print(f"\nNumerical solution x:")
    print(np.round(x, 6))

    error = x - np.ones(n)
    print(f"\nError (x - 1):")
    print(np.round(error, 6))
    print(f"Max absolute error: {np.max(np.abs(error)):.6e}")

    print("\n--- Perturbation Analysis ---")
    # Add small perturbation to b
    b_pert = b + 1e-6 * np.random.randn(n)
    x_pert = np.linalg.solve(H, b_pert)
    err_pert = np.max(np.abs(x_pert - np.ones(n)))
    print(f"After perturbing b by ~1e-6, max error in x: {err_pert:.6e}")
    print(f"Error amplification factor: {err_pert / 1e-6:.4e}")

    # Comparison: well-conditioned matrix
    A_well = np.eye(n) * 2 + np.diag(np.ones(n-1), 1) * (-1) + np.diag(np.ones(n-1), -1) * (-1)
    cond_well = np.linalg.cond(A_well, 2)
    print(f"\nFor comparison, tridiagonal matrix condition number: {cond_well:.4f}")

    print("\n--- Summary ---")
    print(f"The 10×10 Hilbert matrix is extremely ill-conditioned.")
    print(f"Condition number ≈ {cond_2:.2e}")
    print(f"This means ≈{digits_lost:.0f} digits of the 15-digit double precision are lost.")


if __name__ == "__main__":
    main()
