"""
Problem 11.7 - Numerical Methods for Engineers (Chapra & Canale)
================================================================
Compute the Cholesky decomposition of:

  [A] = [ 0   0   0 ]
        [ 0  25   0 ]
        [ 0   0   4 ]

Do your results make sense in terms of Eqs. (11.3) and (11.4)?
"""

import numpy as np


def cholesky_decomp(A, tol=1e-12):
    """
    Cholesky decomposition: A = L * L^T
    Raises an error if matrix is not positive definite.
    """
    n = A.shape[0]
    L = np.zeros((n, n))

    for i in range(n):
        for j in range(i + 1):
            s = sum(L[i, k] * L[j, k] for k in range(j))
            if i == j:
                val = A[i, i] - s
                if val < -tol:
                    raise ValueError(
                        f"Matrix is NOT positive definite: diagonal element {val:.4f} < 0"
                    )
                elif val < 0:
                    val = 0.0  # numerical noise correction
                L[i, j] = np.sqrt(val)
            else:
                if abs(L[j, j]) < tol:
                    L[i, j] = 0.0
                else:
                    L[i, j] = (A[i, j] - s) / L[j, j]

    return L


def main():
    print("=" * 60)
    print("Problem 11.7 — Cholesky of Diagonal/Sparse Matrix")
    print("=" * 60)

    A = np.array([
        [0,  0, 0],
        [0, 25, 0],
        [0,  0, 4]
    ], dtype=float)

    print("\n[A] =")
    print(A)

    # Check eigenvalues
    eigs = np.linalg.eigvalsh(A)
    print(f"\nEigenvalues: {eigs}")
    print("Note: A has a zero eigenvalue → it is POSITIVE SEMI-DEFINITE (not strictly PD)")

    try:
        L = cholesky_decomp(A)
        print("\n[L] (Cholesky factor):")
        print(np.round(L, 6))
        print("\n[L]^T:")
        print(np.round(L.T, 6))
        print("\n[L][L]^T =")
        print(np.round(L @ L.T, 6))

        # Interpretation
        print("\n--- Interpretation ---")
        print("Since A is diagonal: A = diag(0, 25, 4)")
        print("L = diag(sqrt(0), sqrt(25), sqrt(4)) = diag(0, 5, 2)")
        print("This confirms L[i,i] = sqrt(A[i,i]) for diagonal matrices.")
        print("The zero diagonal entry means the system is singular (det = 0).")

    except ValueError as e:
        print(f"\nError: {e}")

    # Verify using SciPy (will raise for singular)
    try:
        from scipy.linalg import cholesky
        L_scipy = cholesky(A, lower=True)
        print("\nSciPy [L]:")
        print(np.round(L_scipy, 6))
    except Exception as e:
        print(f"\nSciPy Cholesky failed (expected for singular matrix): {e}")


if __name__ == "__main__":
    main()
