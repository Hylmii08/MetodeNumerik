"""
Problem 11.4 - Numerical Methods for Engineers (Chapra & Canale)
================================================================
Confirm the validity of the Cholesky decomposition from Example 11.2
by substituting the results into Eq. (11.2) to see if the product
[L][L]^T yields [A].

Example 11.2 uses the symmetric positive-definite system:
  [A] = [ 6   15   55 ]
        [15   55  225 ]
        [55  225  979 ]
"""

import numpy as np


def cholesky_decomp(A):
    """
    Manual Cholesky decomposition: A = L * L^T
    Returns lower triangular matrix L.
    """
    n = A.shape[0]
    L = np.zeros((n, n))

    for i in range(n):
        for j in range(i + 1):
            s = sum(L[i, k] * L[j, k] for k in range(j))
            if i == j:
                val = A[i, i] - s
                if val <= 0:
                    raise ValueError(f"Matrix not positive definite at ({i},{i}): val={val}")
                L[i, j] = np.sqrt(val)
            else:
                L[i, j] = (A[i, j] - s) / L[j, j]

    return L


def main():
    print("=" * 60)
    print("Problem 11.4 — Cholesky Decomposition Validation")
    print("=" * 60)

    # Symmetric positive-definite matrix from Example 11.2
    A = np.array([
        [  6,  15,   55],
        [ 15,  55,  225],
        [ 55, 225,  979]
    ], dtype=float)

    print("\nMatrix [A]:")
    print(A)

    # Compute Cholesky decomposition manually
    L = cholesky_decomp(A)
    print("\n[L] (Cholesky factor, manual):")
    print(np.round(L, 6))

    # Validate: [L][L]^T should equal [A]
    A_reconstructed = L @ L.T
    print("\n[L][L]^T (reconstructed [A]):")
    print(np.round(A_reconstructed, 6))

    print("\nOriginal [A]:")
    print(A)

    diff = np.abs(A - A_reconstructed)
    print(f"\nMax absolute difference: {diff.max():.2e}")

    print("\n✓ [L][L]^T = [A] confirmed!" if np.allclose(A_reconstructed, A)
          else "✗ Reconstruction failed!")

    # Compare with scipy
    from scipy.linalg import cholesky
    L_scipy = cholesky(A, lower=True)
    print("\n[L] (SciPy reference):")
    print(np.round(L_scipy, 6))
    print("\n✓ Manual matches SciPy!" if np.allclose(L, L_scipy)
          else "✗ Manual vs SciPy mismatch!")


if __name__ == "__main__":
    main()
