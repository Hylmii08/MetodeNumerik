"""
Problem 11.6 - Numerical Methods for Engineers (Chapra & Canale)
================================================================
Perform a Cholesky decomposition by hand for the following
symmetric system:

  [  8   20   15 ] [x1]   [ 50 ]
  [ 20   80   50 ] [x2] = [250 ]
  [ 15   50   60 ] [x3]   [100 ]

Show step-by-step computation of each element of L.
"""

import numpy as np


def cholesky_by_hand(A, verbose=True):
    """
    Cholesky decomposition with detailed step-by-step output.
    A = L * L^T  (A must be symmetric positive-definite)
    """
    n = A.shape[0]
    L = np.zeros((n, n))

    for i in range(n):
        for j in range(i + 1):
            s = sum(L[i, k] * L[j, k] for k in range(j))
            if i == j:
                val = A[i, i] - s
                L[i, j] = np.sqrt(val)
                if verbose:
                    print(f"  L[{i+1},{j+1}] = sqrt(A[{i+1},{j+1}] - sum) "
                          f"= sqrt({A[i,i]:.4f} - {s:.4f}) = {L[i,j]:.6f}")
            else:
                L[i, j] = (A[i, j] - s) / L[j, j]
                if verbose:
                    print(f"  L[{i+1},{j+1}] = (A[{i+1},{j+1}] - sum) / L[{j+1},{j+1}] "
                          f"= ({A[i,j]:.4f} - {s:.4f}) / {L[j,j]:.6f} = {L[i,j]:.6f}")

    return L


def forward_sub(L, b):
    n = len(b)
    y = np.zeros(n)
    for i in range(n):
        y[i] = (b[i] - np.dot(L[i, :i], y[:i])) / L[i, i]
    return y


def back_sub(U, y):
    n = len(y)
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (y[i] - np.dot(U[i, i+1:], x[i+1:])) / U[i, i]
    return x


def main():
    print("=" * 60)
    print("Problem 11.6 — Cholesky Decomposition By Hand")
    print("=" * 60)

    A = np.array([
        [ 8, 20, 15],
        [20, 80, 50],
        [15, 50, 60]
    ], dtype=float)

    b = np.array([50.0, 250.0, 100.0])

    print("\nMatrix [A]:")
    print(A)
    print("\nRHS {b} =", b)

    # Check symmetry and positive-definiteness
    eigenvalues = np.linalg.eigvalsh(A)
    print(f"\nEigenvalues of A: {eigenvalues}")
    print("Positive-definite:", all(ev > 0 for ev in eigenvalues))

    print("\n--- Step-by-Step Cholesky Decomposition ---")
    L = cholesky_by_hand(A, verbose=True)

    print("\n[L]:")
    print(np.round(L, 6))
    print("\n[L]^T:")
    print(np.round(L.T, 6))

    # Validate
    print("\nValidation [L][L]^T:")
    print(np.round(L @ L.T, 6))

    # Solve the system
    y = forward_sub(L, b)
    x = back_sub(L.T, y)

    print("\nSolution:")
    for i, xi in enumerate(x, 1):
        print(f"  x{i} = {xi:.6f}")

    # NumPy reference
    x_ref = np.linalg.solve(A, b)
    print("\nNumPy reference:")
    for i, xi in enumerate(x_ref, 1):
        print(f"  x{i} = {xi:.6f}")

    print("\n✓ Match!" if np.allclose(x, x_ref) else "✗ Mismatch!")


if __name__ == "__main__":
    main()
