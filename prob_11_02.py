"""
Problem 11.2 - Numerical Methods for Engineers (Chapra & Canale)
================================================================
Determine the matrix inverse for Example 11.1 based on the
LU decomposition and unit vectors.

Example 11.1 uses the tridiagonal system from Prob 11.1:
  [  0.8  -0.4   0  ]
  [ -0.4   0.8  -0.4]
  [  0    -0.4   0.8]
"""

import numpy as np


def lu_doolittle(A):
    """
    Doolittle LU decomposition: A = L * U
    Returns L and U matrices.
    """
    n = A.shape[0]
    L = np.eye(n)
    U = A.copy().astype(float)

    for k in range(n - 1):
        for i in range(k + 1, n):
            if U[k, k] == 0:
                raise ValueError("Zero pivot encountered — pivoting needed")
            factor = U[i, k] / U[k, k]
            L[i, k] = factor
            U[i, :] -= factor * U[k, :]

    return L, U


def forward_substitution(L, b):
    """Solve Ly = b (L lower triangular with unit diagonal)."""
    n = len(b)
    y = np.zeros(n)
    for i in range(n):
        y[i] = b[i] - np.dot(L[i, :i], y[:i])
    return y


def back_substitution(U, y):
    """Solve Ux = y (U upper triangular)."""
    n = len(y)
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (y[i] - np.dot(U[i, i+1:], x[i+1:])) / U[i, i]
    return x


def matrix_inverse_lu(A):
    """Compute matrix inverse using LU decomposition + unit vectors."""
    n = A.shape[0]
    L, U = lu_doolittle(A)
    A_inv = np.zeros((n, n))

    for j in range(n):
        # Unit vector e_j
        e = np.zeros(n)
        e[j] = 1.0
        # Solve L y = e
        y = forward_substitution(L, e)
        # Solve U x = y
        x = back_substitution(U, y)
        A_inv[:, j] = x

    return L, U, A_inv


def main():
    print("=" * 60)
    print("Problem 11.2 — Matrix Inverse via LU Decomposition")
    print("=" * 60)

    A = np.array([
        [ 0.8, -0.4,  0.0],
        [-0.4,  0.8, -0.4],
        [ 0.0, -0.4,  0.8]
    ])

    print("\nMatrix A:")
    print(A)

    L, U, A_inv = matrix_inverse_lu(A)

    print("\nL (lower triangular):")
    print(np.round(L, 6))

    print("\nU (upper triangular):")
    print(np.round(U, 6))

    print("\nA⁻¹ (computed via LU + unit vectors):")
    print(np.round(A_inv, 6))

    # Verify: A * A_inv should equal I
    product = A @ A_inv
    print("\nVerification — A × A⁻¹:")
    print(np.round(product, 6))

    # Compare with NumPy
    A_inv_np = np.linalg.inv(A)
    print("\nA⁻¹ (numpy reference):")
    print(np.round(A_inv_np, 6))

    print("\n✓ Results match NumPy!" if np.allclose(A_inv, A_inv_np)
          else "✗ Discrepancy detected!")


if __name__ == "__main__":
    main()
